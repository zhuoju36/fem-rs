//! 线性静力的 WASM 批量入口。
//!
//! 这里不复用 `prepareStatic` / `solveStaticFactored` 的“调用方逐次改荷载”模型：
//! 那要求批量对象在回代后重新取得每个工况的单元荷载状态，而 WASM 侧的
//! `FemModel` 不能克隆。于是要求调用方为每个工况各提供一个**结构相同、荷载
//! 不同**的 `FemModel`：内核只接受第一个模型的刚度基分解，但 RHS 与端力恢复
//! 逐工况使用各自的模型。代价是 JS 侧要为每个工况建一份模型；换来的是
//! 多列 RHS 一次回代，以及无须把内核的荷载 op 再实现一遍。

use fem_core::analysis::Loads;
use fem_core::analysis::{assemble_and_factor_for_cases, FactorSolver, LinearCase};
use fem_core::model::Model;
use wasm_bindgen::prelude::*;

use crate::{static_result_to_js, to_js_error, FemModel};

/// 批量中的一个工况：模型本身已经带着该工况的节点 / 单元荷载与自重密度。
struct BatchCase {
    inner: Model,
    loads: Loads,
    gravity: f64,
    gravity_elements: Option<Vec<u32>>,
}

/// 线性静力多工况批量。
///
/// 用法：
///
/// 1. 为每个工况建一个 `FemModel`（结构必须一致，荷载可以不同）；
/// 2. `new FemStaticBatch()` 后逐个 `addCase(model, gravity, gravityElements?)`；
/// 3. `solve()` 一次性回代，返回 `StaticResult` 数组。
///
/// `addCase` 会**取走** `FemModel` 的所有权；调用后不能再使用该 JS 对象。
/// 批量对象是一次性的：`solve()` 成功后释放内部模型，再次调用会显式失败。
#[wasm_bindgen]
pub struct FemStaticBatch {
    cases: Vec<BatchCase>,
    solved: bool,
}

#[wasm_bindgen]
impl FemStaticBatch {
    #[wasm_bindgen(constructor)]
    pub fn new() -> FemStaticBatch {
        FemStaticBatch {
            cases: Vec::new(),
            solved: false,
        }
    }

    /// 加入一个工况。`gravity` 为重力加速度（m/s²，0 = 无自重）；
    /// `gravityElements` 缺省 = 全部单元参与自重/质量，空数组 = 全部不参与。
    ///
    /// 未知单元号会在 `solve()` 时由内核显式拒绝，不在加入时静默丢弃。
    #[wasm_bindgen(js_name = addCase)]
    pub fn add_case(
        &mut self,
        model: FemModel,
        gravity: f64,
        gravity_elements: Option<Vec<u32>>,
    ) -> Result<(), wasm_bindgen::JsError> {
        if self.solved {
            return Err(to_js_error(fem_core::FemError::Invalid(
                "FemStaticBatch 已完成求解，不能再加入工况；请重新创建批量对象".into(),
            )));
        }
        self.cases.push(BatchCase {
            inner: model.inner,
            loads: model.loads,
            gravity,
            gravity_elements,
        });
        Ok(())
    }

    /// 生成工况数量；尚未加入时为 0。
    #[wasm_bindgen(getter, js_name = caseCount)]
    pub fn case_count(&self) -> u32 {
        self.cases.len() as u32
    }

    /// 一次分解、多列 RHS 回代全部工况，返回与加入顺序一致的 `StaticResult` 数组。
    ///
    /// 与逐工况 `solveStatic` / `solveStaticFactored` 的数值结果逐位一致；
    /// 结构不相同、含 MPC / 悬链线、或任一工况荷载非法时**整体失败**，不会返回
    /// 一部分结果。
    #[wasm_bindgen(js_name = solve)]
    pub fn solve(&mut self) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        if self.solved {
            return Err(to_js_error(fem_core::FemError::Invalid(
                "FemStaticBatch 已完成求解，不能重复调用 solve；请重新创建批量对象".into(),
            )));
        }
        // 一次性语义：开始求解后无论成功失败都不能再往这个对象里加工况或重试，
        // 避免失败的批量被误当成"还可以继续"。
        self.solved = true;
        let results = solve_cases_in_batch(&self.cases);
        // 求解结束即释放内部模型：成功后 JS 侧结果已拷贝，失败后也不应让
        // 一个半成品批量继续占据大块 WASM 内存。
        self.cases.clear();
        let results = results.map_err(to_js_error)?;

        let out = js_sys::Array::new();
        for result in results {
            out.push(&JsValue::from(static_result_to_js(result)));
        }
        Ok(out)
    }
}

impl Default for FemStaticBatch {
    fn default() -> Self {
        Self::new()
    }
}

/// 批量核心：一次分解、多列 RHS 回代、逐工况恢复。`solve()` 与 native 测试共用。
fn solve_cases_in_batch(
    cases: &[BatchCase],
) -> fem_core::Result<Vec<fem_core::analysis::LinearResult>> {
    if cases.is_empty() {
        return Ok(Vec::new());
    }
    let first = cases
        .first()
        .expect("empty Cases already handled; the slice is not mutated");
    let system = assemble_and_factor_for_cases(&first.inner, FactorSolver::Direct)?;
    let mut batch = system.linear_batch()?;
    let linear_cases: Vec<LinearCase<'_>> = cases
        .iter()
        .map(|case| LinearCase {
            loads: &case.loads,
            gravity: case.gravity,
            gravity_elements: case.gravity_elements.as_deref(),
        })
        .collect();
    for (case, linear_case) in cases.iter().zip(linear_cases.iter()) {
        batch.push_case(&case.inner, linear_case)?;
    }
    batch.solve()?;
    let mut results = Vec::with_capacity(cases.len());
    for (index, (case, linear_case)) in cases.iter().zip(linear_cases.iter()).enumerate() {
        results.push(batch.recover_case(index, &case.inner, linear_case)?);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fem_core::analysis::{solve_linear_with, LinearResult};

    fn cantilever(length: f64, load: f64, gravity: f64, udl: Option<(f64, f64)>) -> BatchCase {
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, length, 0.0, 0.0).unwrap();
        m.add_frame3d(
            1,
            1,
            2,
            210e9,
            0.01,
            1e-4,
            2e-4,
            1e-4,
            false,
            false,
            None,
            None,
            Some(7850.0),
            Some(0.3),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        if load != 0.0 {
            m.add_load(2, 1, load).unwrap();
        }
        if let Some((q1, q2)) = udl {
            m.set_frame_load(1, "y", q1, q2).unwrap();
        }
        BatchCase {
            inner: m.inner,
            loads: m.loads,
            gravity,
            gravity_elements: None,
        }
    }

    fn assert_linear_bits_eq(a: &LinearResult, b: &LinearResult) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.displacements), bits(&b.displacements));
        assert_eq!(bits(&a.reactions), bits(&b.reactions));
        assert_eq!(bits(&a.spring_forces), bits(&b.spring_forces));
        assert_eq!(bits(&a.mpc_forces), bits(&b.mpc_forces));
        assert_eq!(bits(&a.mass), bits(&b.mass));
        assert_eq!(a.element_forces.len(), b.element_forces.len());
        for (x, y) in a.element_forces.iter().zip(b.element_forces.iter()) {
            assert_eq!(x.element_id, y.element_id);
            assert_eq!(bits(&x.local), bits(&y.local));
        }
        assert_eq!(
            bits(
                &a.auto_local_axes
                    .iter()
                    .flat_map(|axis| axis.axes)
                    .flatten()
                    .collect::<Vec<_>>()
            ),
            bits(
                &b.auto_local_axes
                    .iter()
                    .flat_map(|axis| axis.axes)
                    .flatten()
                    .collect::<Vec<_>>()
            )
        );
    }

    #[test]
    fn batch_matches_independent_solve_static_for_two_cases() {
        let cases = [
            cantilever(3.0, -1000.0, 0.0, None),
            cantilever(3.0, 250.0, 9.81, Some((-100.0, -200.0))),
        ];
        let results = solve_cases_in_batch(&cases).unwrap();
        for (case, result) in cases.iter().zip(results.iter()) {
            let expected = solve_linear_with(&case.inner, &case.loads, case.gravity).unwrap();
            assert_linear_bits_eq(result, &expected);
        }
    }

    #[test]
    fn batch_rejects_structurally_different_models() {
        let cases = [
            cantilever(3.0, -1000.0, 0.0, None),
            cantilever(4.0, -1000.0, 0.0, None),
        ];
        let err = solve_cases_in_batch(&cases).expect_err("结构不同必须整体失败");
        assert!(
            matches!(err, fem_core::FemError::Invalid(_)),
            "结构不同应报 INVALID_MODEL：{err:?}"
        );
    }

    #[test]
    fn batch_rejects_unknown_gravity_element() {
        let mut case = cantilever(3.0, -1000.0, 0.0, None);
        case.gravity_elements = Some(vec![999]);
        let err = solve_cases_in_batch(&[case]).expect_err("未知重力过滤单元必须显式失败");
        assert!(
            matches!(err, fem_core::FemError::Invalid(_)),
            "未知单元号应报 INVALID_MODEL：{err:?}"
        );
    }
}
