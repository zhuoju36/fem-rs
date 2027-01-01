//! `fem-wasm` —— JS/TS 绑定层。
//!
//! 原则（见 `ROADMAP.md` §7）：
//! * 内核不感知 JS，跨界只传 `Float64Array` / `Uint32Array` / `serde` 结构；
//! * 结果以**拷贝**方式返回（wasm 内存增长会让 JS 侧视图失效，拷贝最安全）；
//! * 错误映射为带**稳定错误码**的 JS 异常，便于前端分支处理。

use fem_core::analysis::{
    assemble_and_factor_for_cases, solve_linear_with, FactorSolver, FactoredSystem, LinearCase,
    Loads,
};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::{Hex8, Quad4, Tet4, Tri3};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::link::Link;
use fem_core::element::link_nonlinear::LinkLawType;
use fem_core::element::link_params::{LinkExParams, NonlinearLinkParams};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::material::{BimodularElastic1D, Orthotropic2D, Orthotropic3D, PlaneKind};
use fem_core::modal::{
    solve_modal, solve_modal_with_forces, ModalForces, ModalOptions, ModalResult,
};
use fem_core::model::Model;
use fem_core::nonlinear_transient::{solve_nonlinear_transient, NonlinearTransientOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::steady_state::{solve_steady_state, SteadyStateOptions};
use fem_core::transient::{
    solve_transient, GroundMotion, LoadPattern, TimeSeries, TransientOptions,
};
use js_sys::{Float64Array, Uint32Array};
use wasm_bindgen::prelude::*;

mod bench;
mod helpers;
mod results;
mod staged;
mod static_batch;
mod step_recovery;

#[cfg(test)]
mod tests;

pub use bench::{bench, bench_ex, bench_ldlt, version};
pub use results::{
    ArcLengthResultJs, BucklingResultJs, ModalForcesJs, ModalParticipationJs, ModalResultJs,
    NonlinearResultJs, PDeltaResultJs, StaticResult, SteadyStateResultJs, TransientResultJs,
};
pub use staged::{StagedFemModel, StagedNonlinearResultJs};
pub use static_batch::FemStaticBatch;
pub use step_recovery::StepRecoveryResultJs;

use helpers::{
    auto_axes_flat, check_load_dof, check_load_value, closed_form_series, influence_lines_to_js,
    js_set, moving_envelope_to_js, parse_convoy, parse_influence_responses, parse_nodes,
    shell_stress_point_to_js, solid_stress_point_to_js, to_js_error, unsupported,
};
use results::nonlinear_to_js;

/// 模态求解的可配置收敛参数（B-06）。
///
/// 只给**显式请求参数**的调用方使用（`solveModalWithOptions` /
/// `solveModalWithForcesWithOptions`）；既有 `solveModal` /
/// `solveModalWithForces` 仍走 `ModalOptions::default()`，逐位不变。
fn modal_options_with(
    num_modes: f64,
    tolerance: f64,
    max_iter: f64,
    subspace_extra: f64,
) -> Result<ModalOptions, wasm_bindgen::JsError> {
    if !num_modes.is_finite()
        || num_modes.trunc() != num_modes
        || num_modes < 1.0
        || num_modes > u32::MAX as f64
    {
        return Err(to_js_error(fem_core::FemError::InvalidOptions(format!(
            "modal numModes must be an integer in [1, {}], got {num_modes}",
            u32::MAX
        ))));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(to_js_error(fem_core::FemError::InvalidOptions(format!(
            "modal tolerance must be a positive finite number, got {tolerance}"
        ))));
    }
    // 用 f64 接收而不是 u32：JS 传 -1 时若先按 u32 转换会卷成 4294967295，
    // 变成巨型循环 / 子空间回绕。这里显式校验有限、整数、范围。
    if !max_iter.is_finite()
        || max_iter.trunc() != max_iter
        || max_iter < 1.0
        || max_iter > u32::MAX as f64
    {
        return Err(to_js_error(fem_core::FemError::InvalidOptions(format!(
            "modal maxIter must be an integer in [1, {}], got {max_iter}",
            u32::MAX
        ))));
    }
    if !subspace_extra.is_finite()
        || subspace_extra.trunc() != subspace_extra
        || subspace_extra < 0.0
        || subspace_extra > u32::MAX as f64
    {
        return Err(to_js_error(fem_core::FemError::InvalidOptions(format!(
            "modal subspaceExtra must be an integer in [0, {}], got {subspace_extra}",
            u32::MAX
        ))));
    }
    Ok(ModalOptions {
        num_modes: num_modes as usize,
        tol: tolerance,
        max_iter: max_iter as usize,
        subspace_extra: subspace_extra as usize,
        ..Default::default()
    })
}

/// 把内核线性静力结果转成 JS 侧 `StaticResult`。
///
/// `solveStatic` / `solveStaticWithGravity` 与批量路径 `solveStaticFactored`
/// 共用本函数：字段、顺序与数值路径完全一致，只是分解是否复用不同。
fn static_result_to_js(r: fem_core::analysis::LinearResult) -> StaticResult {
    // 端力按单元顺序拼接成扁平数组，配套 offsets（长度 = 单元数+1）与 ids，
    // 跨 wasm 边界只做 3 次 TypedArray 拷贝（单元数量级远小于自由度）。
    let mut flat: Vec<f64> = Vec::new();
    let mut offsets: Vec<u32> = Vec::with_capacity(r.element_forces.len() + 1);
    let mut ids: Vec<u32> = Vec::with_capacity(r.element_forces.len());
    offsets.push(0);
    for ef in &r.element_forces {
        flat.extend_from_slice(&ef.local);
        offsets.push(flat.len() as u32);
        ids.push(ef.element_id);
    }
    // 端部位移（含释放端回代 u_b）同样扁平化，offsets 与端力一一对应
    let mut ed_flat: Vec<f64> = Vec::new();
    let mut ed_offsets: Vec<u32> = Vec::with_capacity(r.element_end_displacements.len() + 1);
    ed_offsets.push(0);
    for ed in &r.element_end_displacements {
        ed_flat.extend_from_slice(&ed.local);
        ed_offsets.push(ed_flat.len() as u32);
    }
    StaticResult {
        displacements: Float64Array::from(&r.displacements[..]),
        reactions: Float64Array::from(&r.reactions[..]),
        spring_forces: Float64Array::from(&r.spring_forces[..]),
        mpc_forces: Float64Array::from(&r.mpc_forces[..]),
        element_forces: Float64Array::from(&flat[..]),
        element_force_offsets: Uint32Array::from(&offsets[..]),
        element_end_displacements: Float64Array::from(&ed_flat[..]),
        element_end_displacement_offsets: Uint32Array::from(&ed_offsets[..]),
        element_ids: Uint32Array::from(&ids[..]),
        mass: Float64Array::from(&r.mass[..]),
        auto_constrained: Uint32Array::from(
            &r.auto_constrained
                .iter()
                .map(|&d| d as u32)
                .collect::<Vec<u32>>()[..],
        ),
        auto_local_axis_nodes: Uint32Array::from(
            &r.auto_local_axes
                .iter()
                .map(|a| a.node)
                .collect::<Vec<u32>>()[..],
        ),
        auto_local_axes: Float64Array::from(&auto_axes_flat(&r.auto_local_axes)[..]),
        n_dofs: r.n_dofs as u32,
        n_system_dofs: r.n_system_dofs as u32,
    }
}

/// 把内核模态结果（以及可选的逐模端力 / 反力）转成 JS 结果对象。
///
/// `solveModal` 传 `None`（既有字段逐个不变，逐模力字段为空且 `included = false`）；
/// `solveModalWithForces` 传 `Some`，字段布局与 sidecar v2 的
/// `modeElementForces` / `modeReactions` 等列同一语义。
fn modal_result_to_js(r: &ModalResult, forces: Option<&ModalForces>) -> ModalResultJs {
    let modes = js_sys::Array::new();
    for m in &r.modes {
        modes.push(&Float64Array::from(&m[..]));
    }
    let (pf, pem, pcr, pcrs, ptm, pnm, pnd) = match &r.participation {
        Some(p) => {
            let n_modes = p.factors.len() / 3;
            let mut table = vec![0.0f64; n_modes * 3];
            for d in 0..3 {
                let mut sum = 0.0;
                for k in 0..n_modes {
                    sum += p.effective_mass[k * 3 + d];
                    table[k * 3 + d] = if p.total_mass[d] > 0.0 {
                        sum / p.total_mass[d]
                    } else {
                        0.0
                    };
                }
            }
            (
                Float64Array::from(&p.factors[..]),
                Float64Array::from(&p.effective_mass[..]),
                Float64Array::from(&p.cumulative_ratio[..]),
                Float64Array::from(&table[..]),
                Float64Array::from(&p.total_mass[..]),
                n_modes as u32,
                3u32,
            )
        }
        None => (
            Float64Array::new_with_length(0),
            Float64Array::new_with_length(0),
            Float64Array::new_with_length(0),
            Float64Array::new_with_length(0),
            Float64Array::new_with_length(0),
            0,
            3,
        ),
    };
    let packed = forces.map(results::pack_modal_forces);
    let (
        mode_element_forces,
        mode_element_force_offsets,
        element_force_offsets,
        element_ids,
        mode_reactions,
        reaction_dofs,
        omitted_reaction_dofs,
        included,
        mode_forces_num_modes,
        element_forces_available,
        reactions_available,
        omitted,
    ) = match packed {
        Some(p) => {
            let omitted_arr = js_sys::Array::new();
            for (quantity, reason) in &p.omitted {
                let obj = js_sys::Object::new();
                let _ = js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("quantity"),
                    &JsValue::from_str(quantity),
                );
                let _ = js_sys::Reflect::set(
                    &obj,
                    &JsValue::from_str("reason"),
                    &JsValue::from_str(reason),
                );
                omitted_arr.push(&obj);
            }
            (
                Float64Array::from(&p.mode_element_forces[..]),
                Uint32Array::from(&p.mode_element_force_offsets[..]),
                Uint32Array::from(&p.element_force_offsets[..]),
                Uint32Array::from(&p.element_ids[..]),
                Float64Array::from(&p.mode_reactions[..]),
                Uint32Array::from(&p.reaction_dofs[..]),
                Uint32Array::from(&p.omitted_reaction_dofs[..]),
                p.included,
                p.num_modes,
                p.element_forces_available,
                p.reactions_available,
                omitted_arr,
            )
        }
        None => (
            Float64Array::new_with_length(0),
            Uint32Array::new_with_length(0),
            Uint32Array::new_with_length(0),
            Uint32Array::new_with_length(0),
            Float64Array::new_with_length(0),
            Uint32Array::new_with_length(0),
            Uint32Array::new_with_length(0),
            false,
            0,
            false,
            false,
            js_sys::Array::new(),
        ),
    };
    ModalResultJs {
        frequencies: Float64Array::from(&r.frequencies[..]),
        eigenvalues: Float64Array::from(&r.eigenvalues[..]),
        modes,
        iterations: r.iterations as u32,
        converged: r.converged,
        participation_factors: pf,
        participation_effective_mass: pem,
        participation_cumulative_ratio: pcr,
        participation_cumulative_ratios: pcrs,
        participation_total_mass: ptm,
        participation_num_modes: pnm,
        participation_num_dirs: pnd,
        auto_constrained: Uint32Array::from(
            &r.auto_constrained
                .iter()
                .map(|&d| d as u32)
                .collect::<Vec<u32>>()[..],
        ),
        auto_local_axis_nodes: Uint32Array::from(
            &r.auto_local_axes
                .iter()
                .map(|a| a.node)
                .collect::<Vec<u32>>()[..],
        ),
        auto_local_axes: Float64Array::from(&auto_axes_flat(&r.auto_local_axes)[..]),
        mode_element_forces,
        mode_element_force_offsets,
        element_force_offsets,
        element_ids,
        mode_reactions,
        reaction_dofs,
        omitted_reaction_dofs,
        mode_forces_included: included,
        mode_forces_num_modes,
        mode_element_forces_available: element_forces_available,
        mode_reactions_available: reactions_available,
        mode_force_omitted: omitted,
    }
}

/// 有限元模型（JS 侧对象）。
#[wasm_bindgen]
pub struct FemModel {
    pub(crate) inner: Model,
    pub(crate) loads: Loads,
    pub(crate) patterns: Vec<LoadPattern>,
    /// 由 [`Self::prepare_static`] 构造的纯刚度基分解；逐工况
    /// [`Self::solve_static_factored`] 复用它（结构签名由内核校验）。
    pub(crate) prepared_static: Option<FactoredSystem>,
    /// 地面运动（基底加速度，一致激励）；`None` = 无地面运动。
    pub(crate) ground_motion: Option<GroundMotion>,
    /// 上一次 `solveNonlinear` / `solveNonlinearIncremental` 收敛构形的**完整
    /// 位移向量**（长度 = 总自由度数）。供 `solveNonlinearIncremental` 暖启动，
    /// 使往复/循环加载沿真实路径推进（见该方法文档）。
    pub(crate) last_displacements: Vec<f64>,
    /// 逐单元类型与端力参照系（同 sidecar `elementTypes` / `elementBases`）。
    pub(crate) element_records: std::collections::HashMap<u32, (&'static str, &'static str)>,
}

impl FemModel {
    fn add_element_with_meta(
        &mut self,
        el: Box<dyn fem_core::element::Element>,
        element_type: &'static str,
        force_basis: &'static str,
    ) -> Result<(), wasm_bindgen::JsError> {
        let id = el.id();
        self.inner.add_element(el).map_err(to_js_error)?;
        self.element_records.insert(id, (element_type, force_basis));
        Ok(())
    }
}

#[wasm_bindgen]
impl FemModel {
    /// 新建模型。`ndf` = **每节点自由度个数**（旧兼容入口）。
    ///
    /// * 1D 杆 `ndf = 1`；2D 桁架 `ndf = 2`；3D 桁架 `ndf = 3`；
    /// * 2D 框架（`u,v,θz`）`ndf = 3`；3D 框架 / 壳（`u,v,w,θx,θy,θz`）`ndf = 6`。
    ///
    /// 几何空间维数 `dim` 按 `min(ndf, 3)` **推导**（`ndf = 6 → 3`、`ndf = 3 → 3`），
    /// 与改造前逐位一致。`ndf = 3` 的"3D 桁架 / 2D 框架"歧义保持原样：
    /// `addTruss` 按 **3D 桁架** 取分量 `[0,1,2]`。
    ///
    /// ⚠️ **2D 框架 + 桁架支撑**的模型请改用 [`FemModel::new_with_dim`]`(3, 2)`
    /// 声明 2D 几何，否则桁架会按 3D 处理、把自重落到 `θz`（详见
    /// [`FemModel::add_truss`]）。
    ///
    /// 注意：wasm ABI 不支持 `usize`，跨界一律用 `u32`。
    #[wasm_bindgen(constructor)]
    pub fn new(ndf: u32) -> FemModel {
        FemModel {
            inner: Model::new(ndf as usize),
            loads: Loads::new(),
            patterns: Vec::new(),
            prepared_static: None,
            ground_motion: None,
            last_displacements: Vec::new(),
            element_records: std::collections::HashMap::new(),
        }
    }

    /// 新建模型并**显式声明几何空间维数**：`ndf` = 每节点自由度个数，
    /// `dim` = 几何空间维数（1 / 2 / 3）。
    ///
    /// `dim` 与 `ndf` 独立：`dim = 2, ndf = 3` 是 2D 框架（`u,v,θz`），
    /// `dim = 3, ndf = 3` 是 3D 桁架（`u,v,w`）。`addTruss` /
    /// `addTrussCorotational` 按 `dim` 取平动分量
    /// （`min(ndf, dim)` 个，`dim = 2` 时 `comps = [0,1]`，**不碰 `θz`**）。
    ///
    /// # 校验（失败抛 `INVALID_MODEL`）
    ///
    /// * `dim ∈ {1, 2, 3}`；
    /// * `dim <= ndf`（1D 模型至少要有 1 个自由度）。
    ///
    /// ```js
    /// const m = FemModel.newWithDim(3, 2); // 2D 框架 + 桁架支撑：桁架只用 [0,1]
    /// m.dim;                              // 2（只读）
    /// ```
    ///
    /// JS 里是静态构造：`FemModel.newWithDim(ndf, dim)`（不是构造器重载，
    /// 因为 wasm-bindgen 每个类型只支持一个 `constructor`）。
    #[wasm_bindgen(js_name = newWithDim)]
    pub fn new_with_dim(ndf: u32, dim: u32) -> Result<FemModel, wasm_bindgen::JsError> {
        let inner = Model::new_with_dim(ndf as usize, dim as usize).map_err(to_js_error)?;
        Ok(FemModel {
            inner,
            loads: Loads::new(),
            patterns: Vec::new(),
            prepared_static: None,
            ground_motion: None,
            last_displacements: Vec::new(),
            element_records: std::collections::HashMap::new(),
        })
    }

    /// 几何空间维数（只读，1/2/3）。
    ///
    /// 由 [`FemModel::new_with_dim`] 显式声明，或由 [`FemModel::new`] 按
    /// `min(ndf, 3)` 推导。桁架类单元按它取平动分量；`ndf = 3` 时它与
    /// `ndf` 相等，不能反推"3D 桁架还是 2D 框架"——要靠本属性区分。
    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> u32 {
        self.inner.dim() as u32
    }

    /// 添加节点。
    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(
        &mut self,
        id: u32,
        x: f64,
        y: f64,
        z: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner.add_node(id, [x, y, z]).map_err(to_js_error)
    }

    /// 添加**轴向杆（桁架）单元**（1D/2D/3D 通用）。
    ///
    /// 单元只使用每节点前 `min(ndf, dim)` 个**平动**自由度分量 `[0]` / `[0,1]` /
    /// `[0,1,2]`（`dim` = 模型几何空间维数，见 [`FemModel::new_with_dim`]），
    /// 没有转角自由度：
    ///
    /// | 模型 | 桁架分量 |
    /// |---|---|
    /// | `ndf = 1/2` | `[0]` / `[0,1]` |
    /// | `ndf = 3, dim = 3`（3D 桁架） | `[0,1,2]`（`u,v,w`） |
    /// | **`ndf = 3, dim = 2`（2D 框架）** | **`[0,1]`（`u,v`）——不碰 `θz`** |
    /// | `ndf = 6, dim = 3`（3D 框架） | `[0,1,2]`（转角 `3..5` 不参与） |
    /// | `ndf = 6, dim = 2` | `[0,1]` |
    ///
    /// `ndf = 0`（非法模型）时返回 `INVALID_MODEL`；几何长度为零的杆在求解时
    /// 返回 `DEGENERATE_ELEMENT`。
    ///
    /// ⚠️ **2D 框架 + 桁架支撑必须声明 `dim = 2`**（`FemModel.newWithDim(3, 2)`）：
    /// `ndf = 3` 既可能是 3D 桁架、也可能是 2D 框架（`u,v,θz`），只看 `ndf`
    /// 无法区分。若用 `new FemModel(3)`（未声明，按 3D 处理），桁架会占用分量 2，
    /// 而它在 2D 框架模型里是 **`θz`**：
    ///
    /// * 自重沿 `-z` 落到 `θz` 上 → 支反力变成力矩量纲、竖向反力缺失；
    /// * 集中质量被摊到含 `θz` 的 3 个分量；
    /// * `θz` 被标记"已使用" → 纯桁架节点未约束时 `SingularMatrix`。
    ///
    /// 声明 `dim = 2` 后桁架只用 `[0,1]`，三个问题都消失。单位置契约不变。
    ///
    /// * `density` —— 材料密度（kg/m³，可选；`> 0` 时参与自重与集中质量，
    ///   `0`/省略 = 无质量）。旧调用 `addTruss(id, n1, n2, e, a)` 仍然有效
    ///   （末尾可选参数省略即 0）。
    #[wasm_bindgen(js_name = addTruss)]
    pub fn add_truss(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        // 桁架是**平动**单元：空间维数最多 3。取 min(ndf, dim)：
        //  - ndf = 6 → 最多 3（绝不把 3 转动当维数传进内核）；
        //  - ndf = 3, dim = 2 → 2（2D 框架里不碰 θz）；
        //  - ndf = 3, dim = 3 / ndf = 6, dim = 3 → 3（旧行为不变）。
        // 与 addTrussCorotational 保持同一口径。
        let ndim = self.inner.ndf.min(self.inner.dim());
        let mut el = Truss::new(id, [n1, n2], e, a, ndim);
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 早失败：ndf = 0 等非法维数在 addTruss 时就报 INVALID_MODEL
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "truss", "global")
    }

    /// **扩展线性 Link**（`addLinkEx`）：JSON 参数，支持 6×6 耦合刚度/阻尼、
    /// 局部轴/`beta`、质量/转动惯量、自重、`fixed`（模型 MPC）与频变属性。
    ///
    /// `paramsJson` 形如
    /// `{ "k":[6], "c":[6], "beta":0, "axes":[[x,y,z],[x,y,z],[x,y,z]],
    ///    "mass":0, "rotInertia":[3], "weight":0, "pDelta":[4],
    ///    "coupledStiffness":[36], "coupledDamping":[36],
    ///    "fixed":[6] 或 ["U1",...],
    ///    "frequencyDependent":{"frequencies":[...],"stiffness":[[36]],"damping":[[36]]} }`
    ///
    /// `coupledStiffness`/`coupledDamping` 为局部系行主序 6×6 对称矩阵，
    /// 全局刚度 `K_global = Rᵀ K_local R`。`pDelta` 为四项
    /// `[PDM2I,PDM2J,PDM3I,PDM3J]`，本版本未实现几何刚度，非零时抛
    /// `NOT_IMPLEMENTED`。`fixed` 用模型 MPC 实现（不是大刚度）；模型 MPC
    /// 在不支持 MPC 的分析（模态/瞬态/非线性）中会显式拒绝。
    #[wasm_bindgen(js_name = addLinkEx)]
    pub fn add_link_ex(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        params_json: &str,
    ) -> Result<(), wasm_bindgen::JsError> {
        let p = LinkExParams::from_json(params_json).map_err(to_js_error)?;
        let link = p.build(id, n1, n2).map_err(to_js_error)?;
        self.inner.add_link_ex(link).map_err(to_js_error)?;
        self.element_records.insert(id, ("link", "local"));
        Ok(())
    }

    /// **非线性 Link**（`addNonlinearLink`）：`type` 为契约类型字符串，
    /// `paramsJson` 含 `directions`（`U1..R3`，字段同 `LinkDirectionalProps`）
    /// 以及 `mass` / `rotInertia` / `beta` / `axes` / `pDelta` / `weight`。
    ///
    /// 线性分析按 `effectiveStiffness`/`effectiveDamping` 使用；非线性分析
    /// （`solveNonlinear` / `solveNonlinearIncremental` / `solveNonlinearTransient`）
    /// 按逐自由度本构。类型支持：`multi-linear-elastic`、`multi-linear-plastic`
    /// （kinematic）、`gap`、`hook`、`damper`、`plastic-wen`、`rubber-isolator`、
    /// `high-damping-rubber-isolator`、`friction-isolator`、`tc-friction-isolator`。
    #[wasm_bindgen(js_name = addNonlinearLink)]
    pub fn add_nonlinear_link(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        law_type: &str,
        params_json: &str,
    ) -> Result<(), wasm_bindgen::JsError> {
        let ty = LinkLawType::parse(law_type).map_err(to_js_error)?;
        let p = NonlinearLinkParams::from_json(params_json).map_err(to_js_error)?;
        let link = p.build(id, n1, n2, ty).map_err(to_js_error)?;
        self.inner.add_nonlinear_link(link).map_err(to_js_error)?;
        self.element_records.insert(id, ("link", "local"));
        Ok(())
    }

    /// 添加**一维双模量（拉压不同弹性模量）桁架单元**（`TrussPlastic + BimodularElastic1D`）。
    ///
    /// * `eTension` —— 受拉弹性模量 `E_t > 0`（Pa）；
    /// * `eCompression` —— 受压弹性模量 `E_c > 0`（Pa）；
    /// * `a` —— 截面积 `A > 0`（m²）。
    ///
    /// 须通过 `solveNonlinear` / `solveNonlinearIncremental` / `solveArcLength` 求解。
    #[wasm_bindgen(js_name = addTrussBimodular)]
    pub fn add_truss_bimodular(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e_tension: f64,
        e_compression: f64,
        a: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !a.is_finite() || a <= 0.0 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] addTrussBimodular: 截面积 A 必须是正的有限值，实际 {a}"
            )));
        }
        let mat = BimodularElastic1D::try_new(e_tension, e_compression).map_err(to_js_error)?;
        let ndim = self.inner.ndf.min(self.inner.dim());
        let el = TrussPlastic::new(id, [n1, n2], a, Box::new(mat), ndim);
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "truss-bimodular", "global")
    }

    /// 添加**平面框架单元**（2 节点，每节点 3 自由度 u/v/θz）。
    ///
    /// ⚠️ 只适用于 **`ndf = 3` 且几何为 2D**（`FemModel.newWithDim(3, 2)`）的
    /// 平面模型：本单元 `comps = [0,1,2]` 表示 `(u, v, θz)`，而 6 自由度（3D）
    /// 模型里分量 2 是平动 `w`、`θz` 在分量 5。
    ///
    /// * `ndf ≠ 3` → 显式失败（`INVALID_MODEL`，消息说明 θz 的错位），
    ///   不会静默算错；3D 模型请用 `addFrame3D`；
    /// * `ndf = 3` 且模型**显式声明** `dim = 3`（`newWithDim(3, 3)`）→ 同样
    ///   显式失败，消息指引改用 `newWithDim(3, 2)` 或 `addFrame3D`；
    /// * 旧的 `new FemModel(3)`（`dim` 未声明，推导为 3）保持可用（向后兼容），
    ///   但该模型里加桁架会按 3D 处理 —— 混合模型请显式声明 `dim = 2`。
    ///
    /// * `hinge1` / `hinge2` —— 端部是否铰接（释放弯矩）
    /// * `udl` —— 局部 y 方向均布荷载（力/长度，可选）
    /// * `density` —— 材料密度（kg/m³，可选；>0 时参与自重与质量）
    #[wasm_bindgen(js_name = addFrame2D)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame2d(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        i: f64,
        hinge1: bool,
        hinge2: bool,
        udl: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let mut el = Frame2D::new(id, [n1, n2], e, a, i).with_releases(
            if hinge1 {
                Releases2D::hinge()
            } else {
                Releases2D::fixed()
            },
            if hinge2 {
                Releases2D::hinge()
            } else {
                Releases2D::fixed()
            },
        );
        if let Some(w) = udl {
            el = el.with_udl(w);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        self.add_element_with_meta(Box::new(el), "frame2d", "local")
    }

    /// 添加**四边形平面单元**（平面应力/应变，2 自由度/节点）。
    #[wasm_bindgen(js_name = addQuad4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quad4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        plane_strain: bool,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("addQuad4", nodes)?;
        let plane = if plane_strain {
            PlaneKind::Strain
        } else {
            PlaneKind::Stress
        };
        self.add_element_with_meta(
            Box::new(Quad4::new(id, n, e, nu, thickness, plane)),
            "quad4",
            "global",
        )
    }

    /// 添加**三角形平面单元**（常应变）。
    #[wasm_bindgen(js_name = addTri3)]
    pub fn add_tri3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        plane_strain: bool,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 3] = parse_nodes("addTri3", nodes)?;
        let plane = if plane_strain {
            PlaneKind::Strain
        } else {
            PlaneKind::Stress
        };
        self.add_element_with_meta(
            Box::new(Tri3::new(id, n, e, nu, thickness, plane)),
            "tri3",
            "global",
        )
    }

    /// 添加**三角形平壳单元**（3 节点，6 自由度/节点：u,v,w,θx,θy,θz）。
    ///
    /// 膜为 CST 常应变三角，弯曲为 DKT 离散 Kirchhoff 三角（Batoz 1980），
    /// 钻孔 `θz` 加人工小刚度。自由度布局与 `addShell4` 逐位相同，可在同一模型
    /// 里混用。
    ///
    /// * `e` / `nu` —— 弹性模量与泊松比；
    /// * `thickness` —— 板厚（弯曲刚度按 `t³/12`）；
    /// * `density` —— 材料密度（自重/集中质量用）；不要时传 0；
    /// * `pressure` —— **法向均布压力**（力/面积，`Option<f64>`，旧调用可省略）。
    ///   正 `pressure` 沿单元法向（节点 1→2→3 右手定则），符号约定与
    ///   `addShell4` 相同。
    ///
    /// 与 `addShell4` 对齐的能力：面内牵引走 [`Self::set_shell_membrane_load`]，
    /// 温度（均匀 / 梯度）走 [`Self::set_element_temperature`]，面内初应变走
    /// [`Self::set_element_initial_strain_2d`]，屈曲 / P-Δ 走几何刚度
    /// [`Self::solve_buckling`] / [`Self::solve_p_delta`]；非线性 / 弧长用
    /// [`Self::add_shell3_corotational`]。
    ///
    /// 局部系与符号约定见内核 `shell3` 模块文档。
    #[wasm_bindgen(js_name = addShell3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: Option<f64>,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 3] = parse_nodes("addShell3", nodes)?;
        let mut el = Shell3::new(id, n, e, nu, thickness).with_density(density.unwrap_or(0.0));
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "shell3", "global")
    }

    /// 添加**共旋三角壳单元 `Shell3Corotational`**（3 节点，每节点 6 自由度；
    /// 大位移、大转动、小应变；CST 膜 + DKT 弯曲 + 钻孔）。
    ///
    /// 参数与 [`Self::add_shell4_corotational`] 同口径：`id, nodes[3], e, nu,
    /// thickness, density, pressure?`。局部单元与 [`Self::add_shell3`] 同一套
    /// CST/DKT 刚度；外层是共旋框架。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]；
    /// * 线性静力（`solveStatic`）在零构形取切线，等价于线性 `addShell3`；
    /// * 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 → 显式 `NOT_IMPLEMENTED`；
    /// * 温度 → `NOT_IMPLEMENTED`（共旋下客观热应变未实现，与共旋四边形壳一致）；
    /// * **膜荷载**：[`Self::set_shell_membrane_load`] 支持（与线性 `addShell3` 同口径）；
    /// * **压力**：死荷载（沿初始局部法向）；
    /// * 质量 / 自重：按参考面积（`ρtA/3`）。
    #[wasm_bindgen(js_name = addShell3Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell3_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::shell3_corotational::Shell3Corotational;
        let n: [u32; 3] = parse_nodes("addShell3Corotational", nodes)?;
        let mut el = Shell3Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "shell3-corotational", "global")
    }

    /// 添加**平壳单元**（4 节点，6 自由度/节点：u,v,w,θx,θy,θz）。
    ///
    /// 膜（Q4）+ 板弯曲（MITC4，无剪切锁死）+ 钻孔自由度。
    ///
    /// * `density` —— 材料密度（自重/集中质量用）；不要时传 0。
    /// * `pressure` —— **法向均布压力**（力/面积，`Option<f64>`，旧调用可省略）。
    ///   `None`/`undefined` 表示无面荷载，行为与旧版逐位一致。
    ///
    /// **压力方向约定**：局部 z（单元法向）由节点 **1→2→3→4 右手定则**决定，
    /// **正 `pressure` 沿 +n**。要"向下压"水平板（−全局 Z）传**负值**。
    ///
    /// ⚠️ 内核只认沿单元法向的标量。若 bio 侧拿到的是**全局方向**面荷载
    /// （如 `SurfaceLoad.global-Z = p`），先由调用方投影：
    ///
    /// ```text
    ///   q = p · n_z        // 水平板 n_z = +1 → q = p（向下压取 p 的符号）
    /// ```
    ///
    /// 其中 `n_z` 是节点 1→2→3→4 右手定则法向的全局 Z 分量；斜板/墙用
    /// `q = p_vec · n`（p_vec 为单位面积荷载向量，n 为单元法向单位向量）。
    /// 需要 `n` 的 JS 侧算法：`n = normalize((p3−p1) × (p4−p2))` 再按右手定则
    /// 校验方向（与内核 `local_frame` 一致）。内核不做全局→局部投影 —— 一个
    /// 全局方向荷载投影到翘曲单元后不是常数分布，属建模层决策。
    #[wasm_bindgen(js_name = addShell4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("addShell4", nodes)?;
        let mut el = Shell4::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "shell4", "global")
    }

    /// 添加 **P4.1 纯板单元 `Plate4`**（4 节点，每节点 6 自由度）。
    ///
    /// 纯板**只有弯曲 + 横向剪切**：局部 `u/v` 与 `θz` 刚度为**精确 0**
    /// （不是乘小系数）。被抑制的全局分量由内核的**零刚度自动约束**处理：
    /// 轴对齐面上 `diag(K) == 0`、无弹簧/MPC、且无外荷载/等效荷载时隐式固定；
    /// 有荷载则报 `INVALID_MODEL`（点名节点/分量/单元）。
    ///
    /// ## 能力边界（ADR-0029 / P4.1 + P4.2 倾斜面）
    ///
    /// * 面朝向：**任意平面**（P4.2）。倾斜/竖直面的结点由内核按面法向自动生成
    ///   局部基，零刚度方向在**局部基**下判定；同一结点两个不同法向的纯板/纯膜
    ///   → `INVALID_MODEL`（点名节点与单元）。**翘曲**（非平面）四边形仍拒绝
    ///   （`INCLINED_SURFACE_NOT_SUPPORTED`）。倾斜面的自动基不要求用户输入，
    ///   也**不接受**用户 `setNodeAxes` 同时存在（显式拒绝，不静默覆盖）；
    /// * `fixNode` / `setConstraint` 的分量在**倾斜结点**按内核自动局部基解释
    ///   （局部 `0/1/2` = 面内 `e1/e2`/法向），轴对齐结点仍是全局分量；
    ///   零约束（全固定边）在基变换下不变，可照旧使用；
    /// * 荷载：只接受法向压力 `pressure`（`q3`，正沿 +n）；`setShellMembraneLoad`
    ///   （面内牵引 q1/q2）→ `INVALID_MODEL`；
    /// * 温度：只接受梯度 `ΔT_g`；`setElementTemperature` 给非零均匀升温 →
    ///   `INVALID_MODEL`；面内非均匀温度（结点温度场）→ `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`（倾斜面两者都支持）；非线性/屈曲/
    ///   P-Δ/时程 → `NOT_IMPLEMENTED`（几何非线性用 `addPlate4Corotational`）；
    /// * 质量：同 `addShell4`（平动集中质量 `ρtA/4`，无转动惯量）；
    /// * 结果：`solveStatic().autoConstrained` / `solveModal().autoConstrained`
    ///   列出被内核隐式固定的全局自由度；倾斜结点用
    ///   `autoLocalAxisNodes` / `autoLocalAxes` 给出对应的自动局部基
    ///   （每结点 9 个数，行主序 `e1/e2/e3`）。轴对齐模型这两个数组为空。
    ///
    /// 参数与 [`Self::add_shell4`] 同口径：`id, nodes, e, nu, thickness,
    /// density, pressure`。
    #[wasm_bindgen(js_name = addPlate4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("addPlate4", nodes)?;
        let mut el = Plate4::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "plate4", "global")
    }

    /// 添加 **P4.1 纯膜单元 `Membrane4`**（4 节点，每节点 6 自由度）。
    ///
    /// 纯膜**只有面内（膜）刚度**：局部 `w/θx/θy/θz` 刚度为**精确 0**。被抑制的
    /// 全局分量由内核零刚度自动约束处理（规则同 `addPlate4`）。
    ///
    /// * 面朝向：**任意平面**（P4.2 自动结点局部基，规则同 `addPlate4`）；
    ///   翘曲面 → `INCLINED_SURFACE_NOT_SUPPORTED`；
    /// * 荷载：用 [`Self::set_shell_membrane_load`] 施加面内牵引 `q1/q2`；
    ///   法向压力（`addMembrane4` 没有 pressure 参数）→ 纯膜无横向刚度，非法；
    /// * 温度：只接受均匀升温 `Δt`；非零梯度 → `INVALID_MODEL`（无弯曲自由度）；
    ///   面内非均匀温度（结点温度场）→ `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`（倾斜面两者都支持）；其它路径 →
    ///   `NOT_IMPLEMENTED`（面内大位移用 `addMembrane4Corotational`）；
    /// * 质量：同 `addShell4`；
    /// * 结果：`autoConstrained` 列出隐式固定的全局自由度（倾斜结点按
    ///   `autoLocalAxes` 的局部基解释）。
    #[wasm_bindgen(js_name = addMembrane4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("addMembrane4", nodes)?;
        let el = Membrane4::new(id, n, e, nu, thickness).with_density(density);
        self.add_element_with_meta(Box::new(el), "membrane4", "global")
    }

    /// 添加 **P4.2 共旋纯板 `Plate4Corotational`**（4 节点，只弯曲 + 横向剪切，
    /// 几何非线性）。
    ///
    /// 局部仍用 `Shell4` 的 MITC4 弯曲/剪切（膜与钻孔精确 0），外层是
    /// `Shell4Corotational` 的共旋框架。与线性 [`Self::add_plate4`] 的区别：
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]；
    /// * 线性静力（`solveStatic`）在零构形取切线，等价于线性 `addPlate4`；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`（消息点名共旋）；
    /// * 温度 → `NOT_IMPLEMENTED`（共旋下客观热应变未实现）；
    /// * 倾斜/竖直面：由内核自动结点局部基处理（与线性 `addPlate4` 同一套），
    ///   结点局部 `u/v/θz` 零刚度分量隐式固定；
    /// * 质量/自重：同 `addShell4`（按参考投影面积）。
    ///
    /// 参数与 [`Self::add_plate4`] 同口径：`id, nodes, e, nu, thickness,
    /// density, pressure`。压力是**死荷载**（沿初始局部法向）。
    #[wasm_bindgen(js_name = addPlate4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Plate4Corotational;
        let n: [u32; 4] = parse_nodes("addPlate4Corotational", nodes)?;
        let mut el = Plate4Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "plate4-corotational", "global")
    }

    /// 添加 **P4.2 共旋纯膜 `Membrane4Corotational`**（4 节点，只有面内刚度，
    /// 几何非线性）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]
    ///   （大位移膜、面内大位移；小应变假定）；
    /// * 面内牵引：用 [`Self::set_shell_membrane_load`]（与 `addMembrane4` 同口径）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `w/θx/θy/θz` 隐式固定）；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`；温度 → `NOT_IMPLEMENTED`；
    /// * 质量：同 `addShell4`。
    ///
    /// 参数与 [`Self::add_membrane4`] 同口径：`id, nodes, e, nu, thickness, density`。
    #[wasm_bindgen(js_name = addMembrane4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Membrane4Corotational;
        let n: [u32; 4] = parse_nodes("addMembrane4Corotational", nodes)?;
        let el = Membrane4Corotational::new(id, n, e, nu, thickness).with_density(density);
        self.add_element_with_meta(Box::new(el), "membrane4-corotational", "global")
    }

    /// 添加 **P4.2b 纯三角板 `Plate3`**（3 节点，每节点 6 自由度，只 DKT 弯曲）。
    ///
    /// 与 [`Self::add_plate4`] 的关系：同一条"完整壳去掉膜 + 钻孔"的纯板路线，
    /// 局部刚度换成 **DKT 离散 Kirchhoff 三角**（Batoz 1980，3 点积分；无横向
    /// 剪切，薄板不锁死）。参数与 `addPlate4` **同口径**：`id, nodes, E, nu, t,
    /// density, pressure`。
    ///
    /// * 刚度：只有弯曲；局部 `u/v/θz` 为**精确 0**，由内核零刚度自动约束隐式
    ///   固定（`autoConstrained` 列出；倾斜结点按 `autoLocalAxes` 的局部基解释）；
    /// * 面朝向：**任意平面**（P4.2 自动结点局部基）；三角形恒为平面，无翘曲；
    /// * 荷载：只接受法向压力 `pressure`（`q3`，正沿 +n）；`setShellMembraneLoad`
    ///   → `INVALID_MODEL`（纯板没有膜刚度）；
    /// * 温度：只接受梯度 `ΔT_g`（`setElementTemperature`）；非零均匀升温 →
    ///   `INVALID_MODEL`；面内非均匀温度 → `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`；非线性/屈曲/P-Δ/时程/施工阶段 →
    ///   `NOT_IMPLEMENTED`（几何非线性用 [`Self::add_plate3_corotational`]）；
    /// * 质量：平动集中质量 `ρtA/3`（无转动惯量）。
    #[wasm_bindgen(js_name = addPlate3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane::Plate3;
        let n: [u32; 3] = parse_nodes("addPlate3", nodes)?;
        let mut el = Plate3::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "plate3", "global")
    }

    /// 添加 **P4.2b 纯三角膜 `Membrane3`**（3 节点，每节点 6 自由度，只 CST 面内）。
    ///
    /// 与 [`Self::add_membrane4`] 的关系：同一条"完整壳去掉弯曲 + 钻孔"的纯膜
    /// 路线，局部刚度换成 **CST 常应变三角**（1 点积分）。参数与 `addMembrane4`
    /// **同口径**：`id, nodes, E, nu, t, density`。
    ///
    /// * 刚度：只有面内；局部 `w/θx/θy/θz` 为**精确 0**，由内核零刚度自动约束
    ///   隐式固定（倾斜结点按 `autoLocalAxes` 的局部基解释）；
    /// * 荷载：用 [`Self::set_shell_membrane_load`] 施加面内牵引 `q1/q2`；法向
    ///   压力（本入口没有 pressure 参数）→ 纯膜无横向刚度，非法；
    /// * 温度：只接受均匀升温 `Δt`；非零梯度 → `INVALID_MODEL`；
    /// * 分析：`solveStatic` / `solveModal`；面内大位移用
    ///   [`Self::add_membrane3_corotational`]；
    /// * 质量：平动集中质量 `ρtA/3`。
    #[wasm_bindgen(js_name = addMembrane3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane::Membrane3;
        let n: [u32; 3] = parse_nodes("addMembrane3", nodes)?;
        let el = Membrane3::new(id, n, e, nu, thickness).with_density(density);
        self.add_element_with_meta(Box::new(el), "membrane3", "global")
    }

    /// 添加 **P4.2b 共旋三角板 `Plate3Corotational`**（3 节点，只 DKT 弯曲，
    /// 几何非线性）。
    ///
    /// 局部仍用 `Plate3` 的 DKT 弯曲（膜与钻孔精确 0），外层是与 P4.2 共旋四边形
    /// 壳**同一套**的共旋框架（参考系 + 节点旋转四元数平均 + 矩阵对数）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]；
    /// * 线性静力（`solveStatic`）在零构形取切线，等价于线性 `addPlate3`；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`（消息点名共旋）；
    /// * 温度 → `NOT_IMPLEMENTED`（共旋下客观热应变未实现）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `u/v/θz` 隐式固定）；
    /// * 质量/自重：按参考面积（`ρtA/3`）。
    ///
    /// 参数与 [`Self::add_plate3`] 同口径：`id, nodes, E, nu, t, density,
    /// pressure`。压力是**死荷载**（沿初始局部法向）。
    #[wasm_bindgen(js_name = addPlate3Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate3_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Plate3Corotational;
        let n: [u32; 3] = parse_nodes("addPlate3Corotational", nodes)?;
        let mut el = Plate3Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "plate3-corotational", "global")
    }

    /// 添加 **P4.2b 共旋三角膜 `Membrane3Corotational`**（3 节点，只有面内刚度，
    /// 几何非线性）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]
    ///   （大位移膜、面内大位移；小应变假定）；
    /// * 面内牵引：用 [`Self::set_shell_membrane_load`]（与 `addMembrane3` 同口径）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `w/θx/θy/θz` 隐式固定）；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`；温度 → `NOT_IMPLEMENTED`；
    /// * 质量：按参考面积（`ρtA/3`）。
    ///
    /// 参数与 [`Self::add_membrane3`] 同口径：`id, nodes, E, nu, t, density`。
    #[wasm_bindgen(js_name = addMembrane3Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane3_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Membrane3Corotational;
        let n: [u32; 3] = parse_nodes("addMembrane3Corotational", nodes)?;
        let el = Membrane3Corotational::new(id, n, e, nu, thickness).with_density(density);
        self.add_element_with_meta(Box::new(el), "membrane3-corotational", "global")
    }

    /// 添加 **P4-B 张拉膜 `tension_membrane4`**（只拉 + 预张力 + 几何非线性）。
    ///
    /// 4 结点平面膜，每结点 **3 个平动自由度**（`comps = [0,1,2]`）；TL 格式
    /// （Green–Lagrange 应变 + 第二 Piola 应力），显式装**几何刚度**。几何刚度
    /// 正是预张力给横向位移提供刚度的来源：没有它，平的膜在风压下是机构。
    ///
    /// ## 与 `addMembrane4Corotational` 的区别
    ///
    /// | | `membrane4_corotational` | `tension_membrane4` |
    /// |---|---|---|
    /// | 自由度 | 6 / 结点（含转动，转动被隐式固定） | **3 平动 / 结点** |
    /// | 横向荷载 | ❌ 无传力路径（`pressure` 直接拒绝） | ✅ 靠预张力几何刚度 |
    /// | 只拉 | ✅ 有（整块膜只对**面内**方向只拉；无横向承载路径） | ✅ 有（元素级 active set） |
    /// | 分析路径 | 非线性静力 / 弧长 | **只有非线性静力** |
    ///
    /// ## 参数
    ///
    /// * `id` / `nodes` —— 单元编号与 4 个结点（沿周边顺序）；
    /// * `e` / `nu` / `thickness` —— 材料与厚度（`thickness > 0`）；
    /// * `density` —— 材料密度（kg/m³，自重/质量；`0` = 不计）；
    /// * `pressure` —— 法向均布压力 `q3`（N/m²，**正沿初始局部 `+n`**，死荷载）；
    /// * `prestrain_x` / `prestrain_y` / `prestrain_xy` —— 面内**初始（无应力）**
    ///   应变（无量纲）。**负值 = 预张**（与 `addCable` 的 `eps0` 同号），
    ///   `prestrain_xy` 是**工程剪应变**。省略 = 0。
    ///   等双轴预张 `εx₀ = εy₀ = −ε` 时单位宽度预张力 `N₀ = E·t·ε/(1−ν)`。
    ///
    /// ## 只拉语义（元素级）
    ///
    /// 每个 2×2 Gauss 点算 `S = D(E − E₀)` 与主应力；**所有**积分点的最大主应力
    /// 都 ≤ 0 时整块膜判松弛：`f_int = 0`（不产生压力、预张力消失），切线退化到
    /// `ratio·K_mat + 小对角正则`（避免奇异）。只要还有一个积分点在拉，就按张紧
    /// 处理。**这是元素级松弛，不是褶皱（wrinkle）模型**：双向拉压混合时受压
    /// 方向不会被单独卸掉。
    ///
    /// ## 分析路径
    ///
    /// 只接入 [`Self::solve_nonlinear`]（及增量入口）。线性静力 / 模态 / 屈曲 /
    /// P-Δ / 时程 / 施工阶段 / 弧长法显式 `NOT_IMPLEMENTED`
    /// （`Model::ensure_no_tension_membrane`）。
    ///
    /// ## 结果
    ///
    /// [`Self::tension_membrane_results`] 输出每个单元的元素级代表值
    /// `Nx / Ny / Nxy`（N/m，第二 Piola 应力合力 = `S·t`）+ `slack` 标记。
    ///
    /// 参数：`id, nodes[4], e, nu, thickness, density, pressure?, prestrainX?,
    /// prestrainY?, prestrainXY?`。
    #[wasm_bindgen(js_name = addTensionMembrane4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tension_membrane4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
        prestrain_x: Option<f64>,
        prestrain_y: Option<f64>,
        prestrain_xy: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::tension_membrane::TensionMembrane4;
        let n: [u32; 4] = parse_nodes("addTensionMembrane4", nodes)?;
        let mut el = TensionMembrane4::new(id, n, e, nu, thickness)
            .with_density(density)
            .with_prestrain(
                prestrain_x.unwrap_or(0.0),
                prestrain_y.unwrap_or(0.0),
                prestrain_xy.unwrap_or(0.0),
            );
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "tension-membrane4", "global")
    }

    /// 恢复所有**张拉膜**单元（`addTensionMembrane4`）的结果。
    ///
    /// 入参 `disp` 是 [`Self::solve_nonlinear`] 等返回的**全局位移向量**
    /// （长度 = `nDofs()`）。返回一个 JS 数组，每个元素对应一个张拉膜单元
    /// （其余单元跳过；顺序 = 单元添加顺序）：
    ///
    /// ```text
    ///   { element, nx, ny, nxy,            // N/m，第二 Piola 应力合力（拉为正）
    ///     sigmaX, sigmaY, tauXY,           // Pa，元素级面积加权平均
    ///     principalMax, principalMin,      // Pa
    ///     slack,                           // true = 只拉判据判为松弛，N = 0
    ///     area }                           // 参考面积 m²
    /// ```
    ///
    /// 元素级代表值：2×2 Gauss 点按 `detJ` 面积加权平均。松弛单元所有应力分量
    /// 与膜力恒为 0（不产生压力，也不保留预张力）。
    #[wasm_bindgen(js_name = tensionMembraneResults)]
    pub fn tension_membrane_results(
        &self,
        disp: &[f64],
    ) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let results = self
            .inner
            .tension_membrane_results(disp)
            .map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for r in &results {
            let obj = js_sys::Object::new();
            js_set(&obj, "element", &JsValue::from_f64(r.element as f64))?;
            js_set(&obj, "nx", &JsValue::from_f64(r.nx))?;
            js_set(&obj, "ny", &JsValue::from_f64(r.ny))?;
            js_set(&obj, "nxy", &JsValue::from_f64(r.nxy))?;
            js_set(&obj, "sigmaX", &JsValue::from_f64(r.sigma_x))?;
            js_set(&obj, "sigmaY", &JsValue::from_f64(r.sigma_y))?;
            js_set(&obj, "tauXY", &JsValue::from_f64(r.tau_xy))?;
            js_set(&obj, "principalMax", &JsValue::from_f64(r.principal[0]))?;
            js_set(&obj, "principalMin", &JsValue::from_f64(r.principal[1]))?;
            js_set(&obj, "slack", &JsValue::from_bool(r.slack))?;
            js_set(&obj, "area", &JsValue::from_f64(r.area))?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 恢复模型中所有**弹性悬链线索单元**（`CatenaryCable`）的端力、张力与松弛状态。
    ///
    /// `loadFactor` 为可选载荷因子（缺省 `1.0`；用于弧长法末态等 `λ ≠ 1` 状态）。
    /// 返回对象数组（按单元添加顺序）：
    /// `{ element, endForce1, endForce2, tension1, tension2, minTension, slack }`
    #[wasm_bindgen(js_name = catenaryResults)]
    pub fn catenary_results(
        &self,
        disp: &[f64],
        load_factor: Option<f64>,
    ) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        use fem_core::element::catenary::CatenaryState;
        let results = match load_factor {
            Some(lam) => self.inner.catenary_results_at(disp, lam),
            None => self.inner.catenary_results(disp),
        }
        .map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for item in &results {
            let r = &item.response;
            let obj = js_sys::Object::new();
            let f1 = Float64Array::from(&r.end_force_1[..]);
            let f2 = Float64Array::from(&r.end_force_2[..]);
            js_set(&obj, "element", &JsValue::from_f64(item.element as f64))?;
            js_set(&obj, "endForce1", &f1.into())?;
            js_set(&obj, "endForce2", &f2.into())?;
            js_set(&obj, "tension1", &JsValue::from_f64(r.tension_1))?;
            js_set(&obj, "tension2", &JsValue::from_f64(r.tension_2))?;
            js_set(&obj, "minTension", &JsValue::from_f64(r.min_tension))?;
            js_set(
                &obj,
                "slack",
                &JsValue::from_bool(r.state == CatenaryState::Slack),
            )?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 沿指定 `CatenaryCable` 单元的无应力弧长等距采样 `nPoints` 个空间坐标点
    /// （返回扁平 `Float64Array` `[x0, y0, z0, x1, y1, z1, ...]`，用于绘制真实悬链线垂度）。
    ///
    /// `loadFactor` 为可选载荷因子（缺省 `1.0`；用于弧长法末态等 `λ ≠ 1` 状态）。
    #[wasm_bindgen(js_name = sampleCatenaryPoints)]
    pub fn sample_catenary_points(
        &self,
        id: u32,
        disp: &[f64],
        n_points: usize,
        load_factor: Option<f64>,
    ) -> Result<Float64Array, wasm_bindgen::JsError> {
        let pts = match load_factor {
            Some(lam) => self
                .inner
                .sample_catenary_points_at(id, disp, n_points, lam),
            None => self.inner.sample_catenary_points(id, disp, n_points),
        }
        .map_err(to_js_error)?;
        let mut flat = Vec::with_capacity(pts.len() * 3);
        for p in pts {
            flat.extend_from_slice(&p);
        }
        Ok(Float64Array::from(&flat[..]))
    }

    /// 添加**共旋 MITC4 壳单元**（几何非线性：大位移、大转动、小应变）。
    ///
    /// 参数与 [`Self::add_shell4`] **同口径**：`id, nodes, e, nu, thickness,
    /// density, pressure`。局部单元仍是现有 MITC4 线性壳（膜 Q4 + MITC4 弯曲 +
    /// 钻孔），外层包一层共旋框架（见 `fem_core::element::shell4_corotational`
    /// 模块文档）。
    ///
    /// ## 用法
    ///
    /// * **必须**用 [`Self::solve_nonlinear`]：唯一在**当前构形**上迭代的入口；
    /// * [`Self::solve_static`] / `solveStaticWithGravity`：在**零构形**取一次
    ///   切线，等价于线性 MITC4 壳——小位移下与 `addShell4` 一致，大位移下结果
    ///   无意义（与 `addFrame3DCorotational` 的既有约定相同）；
    /// * [`Self::solve_modal`]：`density > 0` 时有集中质量；质量与切线取初始构形；
    /// * [`Self::solve_buckling`]：未实现几何刚度 → `NOT_IMPLEMENTED`
    ///   （几何刚度已在一致切线里，屈曲请用增量加载 `solveNonlinear`）；
    /// * **温度**：不支持。`setShellTemperature` / `setElementTemperature` 会显式
    ///   报 `NOT_IMPLEMENTED`（共旋框架下温度自由曲率的客观性未实现）；
    /// * **膜荷载**：`setShellMembraneLoad` 支持（与 `addShell4` 同一约定）；
    /// * **压力**：`pressure` 参数与 `addShell4` 同一符号约定（正沿单元法向，
    ///   死荷载，按**初始**构形计算）；
    /// * **端部释放 / 截面偏移 / 塑性 / MPC**：不支持（与线性壳一致；非线性
    ///   路径对 MPC 仍整体显式拒绝）。
    ///
    /// ## 数值约定
    ///
    /// * 每节点 6 自由度 `[u,v,w,θx,θy,θz]`，**转动自由度是旋转向量**（弧度）；
    /// * 内力/切线由"能量精确梯度 + 数值微分几何项"给出（见内核模块文档）；
    /// * `elementForces` 的 `local` 是**全局节点分量**（共旋壳没有独立的局部
    ///   转角坐标；注意共旋**梁柱/桁架**现在按目标构形局部轴输出，与此不同）。
    #[wasm_bindgen(js_name = addShell4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::shell4_corotational::Shell4Corotational;
        let n: [u32; 4] = parse_nodes("addShell4Corotational", nodes)?;
        let mut el = Shell4Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.add_element_with_meta(Box::new(el), "shell4-corotational", "global")
    }

    /// 添加**六面体实体单元 `hex8`**（8 节点三线性，2×2×2 Gauss 完全积分）。
    ///
    /// ## 结点顺序（右手系，与内核 `Hex8` 一致）
    ///
    /// * **底面**：结点 `1-2-3-4` 依次围成四边形，**自底面外法向看逆时针**；
    /// * **顶面**：结点 `5-6-7-8` 与底面**同名结点沿厚度方向一一对应**
    ///   （`5` 在 `1` 的正上方、`6` 在 `2` 的正上方，依此类推）；
    /// * 底面结点编号在前、顶面在后。顺序反了会导致负 Jacobian，装配/应力恢复
    ///   显式报 `DEGENERATE_ELEMENT`（不静默得到负体积）。
    ///
    /// ## P5.1 能力边界（只交付**线性静力 + 模态**）
    ///
    /// | 能力 | hex8 | 说明 |
    /// |---|---|---|
    /// | 线性静力 `solveStatic` | ✅ | 3 自由度/结点（u,v,w） |
    /// | 模态 `solveModal` | ✅ | 需要 `density > 0`；集中质量 `ρV/8`/结点 |
    /// | 自重 | ✅ | 需要 `density > 0`，`solveStaticWithGravity` |
    /// | 应力恢复 | ✅ | `solidStresses(disp)`：2×2×2 Gauss + 单元重心 |
    /// | 面压力 / 温度 / 初始应变 | ❌ | 无对应入口（P5.2） |
    /// | 几何非线性 | ❌ | 本单元是**线性**单元；几何非线性用 `hex8_tl`（P5.2） |
    /// | 材料非线性 | ❌ | 材料非线性用 `hex8_j2`（P5.2b，`addHex8J2`） |
    /// | 非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 实体-框架共结点 = **铰接**
    ///
    /// 实体结点本身**没有转动自由度**（`comps = [0,1,2]`）。在 `ndf = 6` 的混合
    /// 模型里，未被任何框架/壳连接的实体结点，其转动分量 `[3,4,5]` 由内核按
    /// P4.1 规则**隐式固定**并列入 `autoConstrained`；一旦该结点同时连接框架，
    /// 框架提供转动刚度，内核不自动约束它 —— 这表示实体与框架在结点处**铰接**
    /// （实体不传递弯矩）。**刚接**需要刚性连接/MPC，归 P5.2，不能用共结点近似。
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 8 个结点号（顺序见上）；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量（与 `addShell4` 同语义：
    ///   只影响自重与集中质量，不影响刚度）。
    #[wasm_bindgen(js_name = addHex8)]
    pub fn add_hex8(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = parse_nodes("addHex8", nodes)?;
        self.add_element_with_meta(
            Box::new(Hex8::new(id, n, e, nu).with_density(density)),
            "hex8",
            "global",
        )
    }

    /// 添加**四面体实体单元 `tet4`**（4 节点常应变，1 点积分，重心即积分点）。
    ///
    /// ## 结点顺序（右手系，与内核 `Tet4` 一致）
    ///
    /// * **基面**：结点 `1-2-3` 自顶点 `4` 看**逆时针**（基面外法向背离顶点 4）；
    /// * **顶点**：结点 `4` 与基面 `1-2-3` 构成右手四面体（体积为正）。
    ///
    /// ## P5.1 能力边界（只交付**线性静力 + 模态**）
    ///
    /// | 能力 | tet4 | 说明 |
    /// |---|---|---|
    /// | 线性静力 `solveStatic` | ✅ | 3 自由度/结点（u,v,w） |
    /// | 模态 `solveModal` | ✅ | 需要 `density > 0`；集中质量 `ρV/4`/结点 |
    /// | 自重 | ✅ | 需要 `density > 0` |
    /// | 应力恢复 | ✅ | `solidStresses(disp)`：常应变 1 点（重心）+ 单元重心 |
    /// | 面压力 / 温度 / 初始应变 | ❌ | 无对应入口（P5.2） |
    /// | 几何 / 材料非线性 | ❌ | 几何非线性用 `hex8_tl`（P5.2）；材料非线性用 `hex8_j2`（P5.2b） |
    /// | 非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 实体-框架共结点 = **铰接**（同 `addHex8`）
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 4 个结点号（顺序见上）；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量。
    #[wasm_bindgen(js_name = addTet4)]
    pub fn add_tet4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("addTet4", nodes)?;
        self.add_element_with_meta(
            Box::new(Tet4::new(id, n, e, nu).with_density(density)),
            "tet4",
            "global",
        )
    }

    /// 添加**几何非线性六面体实体单元 `hex8_tl`**（8 节点，总 Lagrangian /
    /// Green–Lagrange 应变，线性弹性材料）。
    ///
    /// ## 结点顺序（与内核 `Hex8` / `Hex8TL` 完全一致）
    ///
    /// 同 [`Self::add_hex8`]：底面 `1-2-3-4` 自底面外法向看逆时针，顶面
    /// `5-6-7-8` 与底面同名结点一一对应。
    ///
    /// ## 能力边界（P5.2）
    ///
    /// | 能力 | hex8_tl | 说明 |
    /// |---|---|---|
    /// | 非线性静力 `solveNonlinear` | ✅ | 大位移 / 大转动 / 有限应变；Newton + 载荷增量 |
    /// | 弧长法 `solveArcLength` | ✅ | 越过极限点跟踪完整路径 |
    /// | 线性静力 `solveStatic` | ✅ | 零构形切线 = 线性 `hex8`（小变形极限） |
    /// | 面压力 `setHex8FacePressure` | ✅ | 6 个面，按**初始构形**面积（死荷载） |
    /// | 自重 / 集中质量 | ✅ | 按初始体积 `ρV₀`（`density > 0`） |
    /// | 温度 / 材料非线性 | ❌ | 温度用 `hex8`；材料非线性用 `hex8_j2`（P5.2b） |
    /// | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 为什么必须用 `hex8_tl` 而不是线性 `hex8`
    ///
    /// 线性 `hex8` 用**小应变张量**：刚体转动会虚假产生应变与应力，大位移下
    /// 结果无意义。`hex8_tl` 用 **Green–Lagrange 应变**（客观），刚体转动零内力，
    /// 且切线包含**几何刚度**（`∫GᵀSG`），能捕捉大变形下的软化/硬化。
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 8 个结点号；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量（只影响自重/集中质量）。
    #[wasm_bindgen(js_name = addHex8TL)]
    pub fn add_hex8_tl(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = parse_nodes("addHex8TL", nodes)?;
        self.add_element_with_meta(
            Box::new(Hex8TL::new(id, n, e, nu).with_density(density)),
            "hex8-tl",
            "global",
        )
    }

    /// 添加**J2 弹塑性六面体 `hex8_j2`**（8 节点，2×2×2 Gauss，小应变材料非线性；
    /// P5.2b）。
    ///
    /// ## 结点顺序（与 `hex8` / `hex8_tl` 完全一致）
    ///
    /// 同 [`Self::add_hex8`]：底面 `1-2-3-4` 自底面外法向看逆时针，顶面
    /// `5-6-7-8` 与底面同名结点一一对应。
    ///
    /// ## 能力边界（P5.2b）
    ///
    /// | 能力 | hex8_j2 | 说明 |
    /// |---|---|---|
    /// | 非线性静力 `solveNonlinear` | ✅ | Newton + 载荷增量；每步 commit/rollback 塑性状态 |
    /// | 增量非线性 `solveNonlinearIncremental` | ✅ | 循环加载必须用它（见 [`Self::solve_nonlinear_incremental`]） |
    /// | 弧长法 `solveArcLength` | ✅ | 越过极限点跟踪完整路径 |
    /// | 应力恢复 `solidStresses` | ✅ | 已提交塑性状态的 σ[6] + von Mises + `equivalentPlasticStrain` |
    /// | 线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` 并点名 `hex8_j2` |
    /// | 与 `hex8_tl` 混用 | ❌ | 几何+材料耦合未实现，显式拒绝 |
    /// | 面压力 / 温度 | ❌ | 无对应入口（需要时用 `hex8` / `hex8_tl` 的线性/几何路径） |
    /// | 自重 / 集中质量 | ✅ | `density > 0` 时按初始体积 `ρV/8`/结点 |
    ///
    /// ## 材料参数（单位）
    ///
    /// * `e` —— 弹性模量 `E`（Pa）；
    /// * `nu` —— 泊松比 `ν`（−1 < ν < 0.5）；
    /// * `fy` —— **初始屈服应力**（Pa，von Mises，> 0）；
    /// * `h` —— **等向硬化模量** `H`（Pa，省略 = 0 = 理想塑性；硬化比 = `H/E`）；
    /// * `density` —— 质量密度（kg/m³，省略 = 0 = 无质量）。
    ///
    /// 屈服函数：`q ≤ fy + H·εp`（`q` = von Mises 等效应力，`εp` = 等效塑性应变）。
    /// 只支持**各向同性线性硬化**；随动硬化/混合硬化未实现（见
    /// `docs/solid-elements.md` §9）。
    ///
    /// ## 用法
    ///
    /// ```js
    /// m.addHex8J2(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 235e6, 2e9, 7850.0);
    /// const r = m.solveNonlinear(10, 30, 1e-8);
    /// const stresses = m.solidStresses(r.displacements);
    /// // stresses[0].points[0].equivalentPlasticStrain >= 0
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addHex8J2)]
    pub fn add_hex8_j2(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        fy: f64,
        h: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = parse_nodes("addHex8J2", nodes)?;
        self.inner
            .add_hex8_j2_with_density(id, n, e, nu, fy, h.unwrap_or(0.0), density.unwrap_or(0.0))
            .map_err(to_js_error)?;
        self.element_records.insert(id, ("hex8-j2", "global"));
        Ok(())
    }

    /// **恢复所有实体单元（hex8 / tet4 / hex8_j2）的应力**（P5.1 / P5.2b）。
    ///
    /// `disp` 是 [`Self::solve_static`] / [`Self::solve_static_with_gravity`] 等
    /// 线性静力结果的 `displacements`（长度必须 = 模型总自由度数；否则
    /// `DIMENSION_MISMATCH`）。返回 **JS 数组**，顺序 = 单元添加顺序，只含
    /// 实体单元；字段为驼峰命名：
    ///
    /// ```js
    /// const r = m.solveStatic();
    /// const list = m.solidStresses(r.displacements);
    /// // list[i] = {
    /// //   element: 1,                 // 单元编号
    /// //   kind: "hex8",               // "hex8" | "tet4" | "hex8_j2"
    /// //   points: [                   // 积分点
    /// //     { xi, eta, zeta,          // 参数坐标（hex8 系 ∈ [-1,1]；
    /// //       sigma: [σxx,σyy,σzz,τxy,τyz,τzx], // Pa，拉为正
    /// //       vonMises,               // Pa
    /// //       equivalentPlasticStrain, // εp（无量纲）；线弹性单元为 null
    /// //       plastic },              // εp > 0；线弹性单元 false
    /// //     ...
    /// //   ],
    /// //   centroid: { xi:0, eta:0, zeta:0, sigma, vonMises, equivalentPlasticStrain, plastic },
    /// // };
    /// ```
    ///
    /// ## 积分点
    ///
    /// * `hex8`：`points.length === 8`，`2×2×2` Gauss（**与刚度积分同一套点与
    ///   顺序**），非均匀应力下逐点不同；
    /// * `tet4`：`points.length === 1`，常应变，参数坐标取体积重心
    ///   `(1/4, 1/4, 1/4)`；
    /// * `hex8_j2`：`points.length === 8`（同一套 2×2×2 Gauss），但 σ 来自
    ///   **已提交塑性状态**的返回映射（不是弹性预测 `D·ε`），并带
    ///   `equivalentPlasticStrain` / `plastic`。`disp` 必须是
    ///   `solveNonlinear` / `solveNonlinearIncremental` / `solveArcLength` 的
    ///   **收敛位移**（塑性应力路径相关，传别的位移是从已提交状态出发的增量预测）。
    ///
    /// `centroid` 是**另在参数原点 `(0,0,0)` 计算**的代表应力点；tet4 因常应变
    /// 与积分点值相同。
    ///
    /// ## 分量与符号
    ///
    /// `sigma = [σxx, σyy, σzz, τxy, τyz, τzx]`，与材料矩阵的工程应变顺序
    /// `[εx, εy, εz, γxy, γyz, γzx]` 一一对应；**拉为正**，单位 Pa（与 `e` 相同）。
    /// von Mises：`√[½((σx−σy)²+(σy−σz)²+(σz−σx)²)+3(τxy²+τyz²+τzx²)]`。
    ///
    /// 退化 Jacobian（零/负体积、结点顺序写反）→ `DEGENERATE_ELEMENT`，点名单元；
    /// 不静默返回 0 应力。
    #[wasm_bindgen(js_name = solidStresses)]
    pub fn solid_stresses(&self, disp: &[f64]) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let stresses = self.inner.solid_stresses(disp).map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for es in &stresses {
            let obj = js_sys::Object::new();
            js_set(&obj, "element", &JsValue::from_f64(es.element as f64))?;
            js_set(&obj, "kind", &JsValue::from_str(es.kind.as_str()))?;
            let points = js_sys::Array::new();
            for p in &es.points {
                points.push(&solid_stress_point_to_js(p)?);
            }
            js_set(&obj, "points", points.as_ref())?;
            js_set(&obj, "centroid", &solid_stress_point_to_js(&es.centroid)?)?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 列出模型中**不能由 `solidStresses` 恢复应力**的实体单元（目前为 `hex8-tl`）。
    ///
    /// 每项返回 `{ element, kind, reason }`，与 sidecar `solidStressesSkipped` /
    /// `query("solid-stresses").meta.skipped*` 同口径：显式标明跳过原因，而非当作零应力。
    #[wasm_bindgen(js_name = solidStressesSkipped)]
    pub fn solid_stresses_skipped(&self) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let out = js_sys::Array::new();
        for element in &self.inner.elements {
            if let Some(kind) = element.solid_stress_skip_kind() {
                let skip = fem_core::solid_stress::SolidStressSkip {
                    element: element.id(),
                    kind,
                };
                let obj = js_sys::Object::new();
                js_set(&obj, "element", &JsValue::from_f64(skip.element as f64))?;
                js_set(&obj, "kind", &JsValue::from_str(skip.kind))?;
                js_set(&obj, "reason", &JsValue::from_str(skip.reason()))?;
                out.push(&obj);
            }
        }
        Ok(out)
    }

    /// 由全局位移向量恢复所有普通壳/板/膜单元的**局部面内应力**。
    ///
    /// 覆盖 `shell4` / `shell3` / `plate4` / `plate3` / `membrane4` / `membrane3`
    /// 及其共旋版本，与 sidecar `query("shell-stresses")` 同内核口径。
    /// 每项返回：
    /// `{ element, kind, thickness, localAxes: [[3],[3],[3]], hasMembrane, hasBending, points, centroid }`；
    /// 每个点含 `{ xi, eta, membrane, membraneForces, bendingMoments, sigmaTop, sigmaBottom, vonMisesTop, vonMisesBottom }`
    /// （纯板 `membrane`/`membraneForces` 为 `null`，纯膜 `bendingMoments` 为 `null`）。
    ///
    /// 模型没有壳/板/膜单元或位移长度不符时显式抛错。
    #[wasm_bindgen(js_name = shellStresses)]
    pub fn shell_stresses(&self, disp: &[f64]) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let stresses = self.inner.shell_stresses(disp).map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for es in &stresses {
            let obj = js_sys::Object::new();
            js_set(&obj, "element", &JsValue::from_f64(es.element as f64))?;
            js_set(&obj, "kind", &JsValue::from_str(es.kind.as_str()))?;
            js_set(&obj, "thickness", &JsValue::from_f64(es.thickness))?;
            let axes = js_sys::Array::new();
            for row in es.local_axes {
                let r = js_sys::Array::new();
                for v in row {
                    r.push(&JsValue::from_f64(v));
                }
                axes.push(&r);
            }
            js_set(&obj, "localAxes", axes.as_ref())?;
            js_set(&obj, "hasMembrane", &JsValue::from_bool(es.has_membrane))?;
            js_set(&obj, "hasBending", &JsValue::from_bool(es.has_bending))?;
            let points = js_sys::Array::new();
            for p in &es.points {
                points.push(&shell_stress_point_to_js(p)?);
            }
            js_set(&obj, "points", points.as_ref())?;
            js_set(&obj, "centroid", &shell_stress_point_to_js(&es.centroid)?)?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 添加**空间框架单元**（2 节点，每节点 6 自由度）。
    ///
    /// 局部 x 轴沿杆轴，局部 y 轴取全局 x–y 平面内与杆轴垂直的方向。
    ///
    /// ## 端部释放（每端 6 个独立开关，共 12 个）
    ///
    /// * `hinge1` / `hinge2` —— **旧语义**：`true` = 该端球铰（释放 `ry + rz`，
    ///   轴力/剪力/扭矩仍传递）。行为与旧版完全一致；
    /// * `release_i` / `release_j` —— **可选**的每端位掩码（`u32`），
    ///   bit 0..5 对应局部自由度 `ux, uy, uz, rx, ry, rz`：
    ///
    ///   ```text
    ///     bit 0 = ux（轴力 N）        bit 1 = uy（局部 y 向剪力 V_y）
    ///     bit 2 = uz（局部 z 向剪力 V_z）  bit 3 = rx（扭矩 T）
    ///     bit 4 = ry（绕 y 弯矩 M_y）      bit 5 = rz（绕 z 弯矩 M_z）
    ///   ```
    ///
    ///   例：`0x30` = 球铰（`ry+rz`）、`0x39` = 销轴（`ux+rx+ry+rz`）、
    ///   `0x10` = 只释放绕 y 弯矩。与 `hinge1/hinge2` **同时给出时取并集**。
    ///   省略（`undefined`）时行为与旧版逐位一致。
    ///
    /// **机构限制**（内核显式报 `INVALID_MODEL`，不静默接受）：
    ///
    /// * 两端同时释放**同一平动分量**（`ux/uy/uz`）或**扭转** `rx` → 构件可
    ///   刚体平移/扭转，是机构（请只释放一端，或改用桁架单元/拆节点）；
    /// * 两端同时释放**弯曲**（`ry/rz`）允许（标准两端铰接）；
    /// * 非法位（≥ bit 6）→ `INVALID_MODEL`。
    ///
    /// 释放端的**实际端位移/转角**（含被凝聚掉的内部 `u_b`）用
    /// `solveStatic().elementEndDisplacements` 读取；`displacements` 上被释放的
    /// 节点自由度恒为 0（铰接节点的节点转角不是物理量）。
    ///
    /// 添加后也可用 [`Self::set_frame3d_releases`]（JS `setFrame3DReleases`）
    /// 修改释放。
    ///
    /// **默认 Timoshenko（含剪切变形）**：剪切面积 `A_s = κ·A`（矩形截面
    /// `κ = 5/6`，见 `fem_core::element::frame3d::SHEAR_FACTOR_RECT`），
    /// 剪切模量 `G = E/(2(1+ν))`；**扭转刚度 `GJ` 也用同一个 `G`**。
    ///
    /// * `udl_y` / `udl_z` —— 局部 y / z 方向**均布**荷载（力/长度）。这里只收均布；
    ///   需要三角形/梯形（线性变化）分布荷载、或局部轴向（`"x"`）分布荷载时，
    ///   添加单元后调用 [`Self::set_frame_load`]`(id, "x"|"y"|"z", q1, q2)`
    ///   （`"x"` 是局部轴向，没有 add 位置的参数）。
    /// * `density` —— 材料密度（kg/m³，可选；>0 时参与自重与质量）
    /// * `nu` —— 泊松比。`None` → **0.3**。⚠️ 0.3 只是**本 wasm 绑定层**的缺省，
    ///   内核 `Frame3D::new` 要求调用方必填 ν（不再写死 0.3）。
    /// * `as_y` / `as_z` —— 局部 y / z 向剪切面积。`None` → `κ·A`。
    ///   `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    ///   传 JS `Number.POSITIVE_INFINITY`（Rust `f64::INFINITY`）即该方向退化为
    ///   Euler–Bernoulli，可作为与经典梁理论对拍的开关。
    /// * `iyz` —— **惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标，单位 m⁴）。
    ///   `None` / `0` → 主惯性轴（两向弯曲解耦，与旧版**逐位一致**）。
    ///   非零时弯曲刚度取 `E·[[Iy, Iyz],[Iyz, Iz]]`（Timoshenko `φ` 按精确解形式处理），
    ///   `Iyz` 让两个弯曲平面耦合：单独施加 `M_y` 会产生 `κ_z`。
    ///   ⚠️ **符号**：`+∫y·z dA`。截面绕杆轴转 β 时按
    ///   `Iyz = s·c·(I_y0 − I_z0)`（`y = y0c + z0s`、`z = −y0s + z0c`）换算；
    ///   喂错符号会得到**镜像的耦合方向**（结果看起来正常，但耦合反了）。
    ///   要求 `Iy·Iz > Iyz²`，否则 `INVALID_MODEL`。
    /// * `oi_x/oi_y/oi_z` —— 构件 **i 端端面相对节点的刚臂偏移（全局坐标，m）**；
    ///   `oj_*` 同理为 j 端。全部省略（或全 0）即无偏移，与旧版**逐位一致**。
    ///   语义与限制见内核 `frame3d` 模块文档"端部刚域偏移"：
    ///   * `K_node = Aᵀ·K_member·A`，`A₆ = [[I, −skew(r)],[0, I]]`（`u_m = u_n + θ×r`）；
    ///   * `elementForces` 报的是**构件端面**的力（`M_member = M_node − r×F`），
    ///     刚臂内部不输出内力；
    ///   * 节点侧关系为 `M_node = M_member + r × F_member`（偏心会带来附加节点弯矩）；
    ///   * 端部释放作用在**构件端面**（凝聚先于刚臂）；
    ///   * 自重/`udl` 经同一 `Aᵀ` 变换到节点（会得到附加节点弯矩）；
    ///   * **偏移不缩短构件**：构件弹性长度仍是节点间距。要建真实缩短的构件，
    ///     请在偏移点建节点（此时偏移为 0，模型完全精确）。
    ///
    /// ## 温度梯度用的截面高度 `h`（不在本方法参数里）
    ///
    /// [`Self::set_element_temperature`] 的温度梯度按 `κ0 = α·ΔT_g/h` 换算成曲率，
    /// 需要**沿局部 z 的截面高度** `h`。本方法没有 `h` 参数，所以：
    ///
    /// * 未显式给出 → 内核按**矩形等效** `h = sqrt(12·Iy/A)` 反算
    ///   （矩形截面**精确**；H 型钢 / 箱形 / 圆管等**偏**，温度弯矩按比例错）；
    /// * 非矩形截面请在添加单元后调用
    ///   [`Self::set_frame_section_depth`]（JS `setFrameSectionDepth`）给出
    ///   **真实外轮廓高度**；
    /// * **不要**改用缩放 `ΔTg` 来补偿错误的 `h`（那是本入口缺失时的补丁，
    ///   数学等价但不是物理输入）。
    #[wasm_bindgen(js_name = addFrame3D)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        hinge1: bool,
        hinge2: bool,
        udl_y: Option<f64>,
        udl_z: Option<f64>,
        density: Option<f64>,
        nu: Option<f64>,
        as_y: Option<f64>,
        as_z: Option<f64>,
        iyz: Option<f64>,
        oi_x: Option<f64>,
        oi_y: Option<f64>,
        oi_z: Option<f64>,
        oj_x: Option<f64>,
        oj_y: Option<f64>,
        oj_z: Option<f64>,
        release_i: Option<u32>,
        release_j: Option<u32>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::frame3d::{Releases3D, SHEAR_FACTOR_RECT};
        // 0.3 仅是 wasm 层的兼容缺省；内核不假定 ν
        let nu = nu.unwrap_or(0.3);
        // 释放：`hinge1/hinge2` 是旧语义（球铰 = ry+rz）；`release_i/release_j`
        // 是每端 6 位的**独立开关**位掩码（bit 0..5 = ux,uy,uz,rx,ry,rz）。
        // 两者同时给出时取**并集**（不静默忽略 hinge），非法位显式报错。
        let mut r1 = if hinge1 {
            Releases3D::hinge()
        } else {
            Releases3D::fixed()
        };
        let mut r2 = if hinge2 {
            Releases3D::hinge()
        } else {
            Releases3D::fixed()
        };
        if let Some(bits) = release_i {
            r1 = r1.union(Releases3D::from_bits(bits).map_err(to_js_error)?);
        }
        if let Some(bits) = release_j {
            r2 = r2.union(Releases3D::from_bits(bits).map_err(to_js_error)?);
        }
        let mut el = Frame3D::new(id, [n1, n2], e, nu, a, iy, iz, j).with_releases(r1, r2);
        // 只在显式给出剪切面积时覆盖，缺省方向仍用 κ·A（矩形截面）
        if as_y.is_some() || as_z.is_some() {
            el = el.with_shear_areas(
                as_y.unwrap_or(SHEAR_FACTOR_RECT * a),
                as_z.unwrap_or(SHEAR_FACTOR_RECT * a),
            );
        }
        if let Some(w) = udl_y {
            el = el.with_udl(w, udl_z.unwrap_or(0.0));
        } else if let Some(w) = udl_z {
            el = el.with_udl(0.0, w);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 惯性积 Iyz（尾部可选参数，缺省 0 ⇒ 与旧版逐位一致）
        if let Some(v) = iyz {
            el = el.with_iyz(v);
        }
        // 端部刚域偏移（全局坐标，全部省略即零偏移 ⇒ 与旧版逐位一致）
        if oi_x.is_some()
            || oi_y.is_some()
            || oi_z.is_some()
            || oj_x.is_some()
            || oj_y.is_some()
            || oj_z.is_some()
        {
            el = el.with_offsets(
                [
                    oi_x.unwrap_or(0.0),
                    oi_y.unwrap_or(0.0),
                    oi_z.unwrap_or(0.0),
                ],
                [
                    oj_x.unwrap_or(0.0),
                    oj_y.unwrap_or(0.0),
                    oj_z.unwrap_or(0.0),
                ],
            );
        }
        self.add_element_with_meta(Box::new(el), "frame3d", "local")
    }

    /// **修改已添加**的 `addFrame3D` 单元的两端端部释放（每端 6 位独立开关）。
    ///
    /// 位掩码（**两端各一个 u32**，bit 0..5 对应局部自由度）：
    ///
    /// ```text
    ///   bit 0 = ux（轴力 N）      bit 1 = uy（局部 y 向剪力 V_y）
    ///   bit 2 = uz（局部 z 向剪力 V_z）  bit 3 = rx（扭矩 T）
    ///   bit 4 = ry（绕 y 弯矩 M_y）      bit 5 = rz（绕 z 弯矩 M_z）
    /// ```
    ///
    /// 例：只释放 j 端绕 z 弯矩 → `setFrame3DReleases(id, 0, 0b100000)`；
    /// 旧"球铰"等价于 `0b110000`（ry+rz）。
    ///
    /// ## 机构限制（与内核一致，失败不改变原状态）
    ///
    /// * 两端同时释放**同一平动分量**（`ux/uy/uz`）或**扭转** `rx` → `INVALID_MODEL`
    ///   （刚体平移/扭转，机构）；两端同时释放弯曲（`ry/rz`）允许；
    /// * 非法位（≥ bit 6）→ `INVALID_MODEL`（不静默截断）；
    /// * 单元不是 `frame3d` → `NOT_IMPLEMENTED`。
    ///
    /// 已有算例中把 j 端由固接改为铰接：`setFrame3DReleases(id, 0, 0b110000)`。
    #[wasm_bindgen(js_name = setFrame3DReleases)]
    pub fn set_frame3d_releases(
        &mut self,
        id: u32,
        release_i: u32,
        release_j: u32,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setFrame3DReleases: 未知单元 {id}"
                ))
            })?;
        el.set_release_bits(release_i, release_j)
            .map_err(to_js_error)
    }

    /// 添加**集中塑性铰空间框架单元**（弹性 Timoshenko 梁柱 + 两端双线性塑性铰）。
    ///
    /// 抗震 Pushover / 强柱弱梁塑性铰机制的最小模型：**材料非线性、小位移**。
    /// 弹性部分与 [`Self::add_frame3d`] **逐位一致**（Timoshenko，`G = E/(2(1+ν))`，
    /// 剪切面积 `κ·A`）；塑性铰只在 `|M| > My` 后才起作用。
    ///
    /// ## 参数
    ///
    /// * `e / a / iy / iz / j / nu` —— 与 `addFrame3D` 同义；
    /// * `my_i / mz_i / my_j / mz_j` —— i / j 端绕局部 y / z 的**截面塑性弯矩**
    ///   `My = W·fy`（单位 `N·m`；`W` 为塑性截面模量）。`≤ 0` 表示该端该轴不屈服。
    ///   柱（局部 x 沿柱轴）的平面内弯曲通常用 `mz`，梁（局部 x 沿梁轴）用 `my`；
    ///   请按单元的局部坐标轴给，不确定时两轴都给同一容量；
    /// * `alpha` —— **硬化比**（屈服后刚度 `= α·K_e`，`K_e` 为有效弹性转动刚度）。
    ///   传 `0`（或负）取**默认 0.02**。`0.02 ~ 0.05` 是工程常用范围。
    ///
    /// ## 用法与能力边界
    ///
    /// * **必须**用 [`Self::solve_nonlinear`] 做非线性分析；`solveStatic` 里它退化为
    ///   纯弹性（不屈服时与 `addFrame3D` **逐位一致**，可用来验证建模）。
    /// * 骨架：`|M| ≤ My` 时铰刚性（`θ_p = 0`）；屈服后 `M = s·My + H·θ_p`
    ///   （**线性随动硬化**，`H = α·K_e`）。状态量每端每轴
    ///   `{ θ_p（塑性转角）, β = H·θ_p（背应力）, W_p（累计耗散能）, max|M| }`；
    ///   弹性区间的上下屈服面为 `β ± My`。
    /// * 一致切线由**静力凝聚**给出：`K_t = K − K·B·(BᵀK B + H)⁻¹·BᵀK`，
    ///   Newton 收敛为超线性（实测阶数 ≈ 1.9）。
    /// * **显式不支持**（不静默忽略）：
    ///   - `Iyz ≠ 0`、端部刚域偏移 —— 本绑定不暴露参数；内核会报 `NOT_IMPLEMENTED`；
    ///   - 端部释放与塑性铰**互斥**（释放端弯矩恒为零，铰不可能屈服）——内核报
    ///     `INVALID_MODEL`；铰接处请拆节点；
    ///   - 双轴相关屈服面 —— 4 个铰按**单轴独立**屈服（`|M| ≤ My`），双向弯矩同时
    ///     接近屈服时会高估承载力；
    ///   - 分布荷载 / 自重 / 质量 —— 本单元返回零，请用等效节点力或其它单元承担；
    ///   - 共旋 / 大位移 / P-Δ —— 本单元是**小位移**材料非线性；几何非线性请用
    ///     [`Self::add_frame3d_corotational`]（但目前没有塑性铰）。
    /// * **往复/循环加载（滞回）**：支持！卸载沿弹性刚度回弹、反向在
    ///   `β − My` 处提前屈服（**包辛格效应**），等幅循环给出稳定滞回环
    ///   （环面积 = `4·My·θ_p,max`）。请用
    ///   [`Self::solve_nonlinear_incremental`] 从上一构形**暖启动**逐点驱动；
    ///   **不要**反复调用从零位移开始的 `solveNonlinear`（会得到错误的滞回环）。
    ///   **没有**捏拢（pinching）、强度/刚度退化、低周疲劳断裂。
    /// * 动力时程 `solveTransient` 不能直接用于塑性单元：该路径是**线性**的
    ///   （`K` 只装配一次）且本单元质量为零；抗震滞回请用位移控制的增量
    ///   静力分析。
    /// * **不适合**：局部屈曲、节点核心区/剪切破坏。
    ///
    /// ## 输出
    ///
    /// `solveNonlinear().elementForces` 给出与 `addFrame3D` 同口径的 **12 元组**
    /// 局部端力；塑性铰位置用 `|M| / My` 判断（各端 `mz_i/my_i/mz_j/my_j`）。
    #[wasm_bindgen(js_name = addFrame3DPlastic)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d_plastic(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        nu: f64,
        my_i: f64,
        mz_i: f64,
        my_j: f64,
        mz_j: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        // alpha = 0（或负）→ 默认 0.02；内核里 alpha=0 表示理想弹塑（残余 1e-6），
        // 但 wasm API 按任务书约定把 0 解释为"未给出"，取常用默认值。
        let alpha = if alpha > 0.0 { alpha } else { 0.02 };
        let el = Frame3DPlastic::new(id, [n1, n2], e, nu, a, iy, iz, j)
            .with_hinges(my_i, mz_i, my_j, mz_j)
            .with_hardening(alpha);
        self.add_element_with_meta(Box::new(el), "frame3d-plastic", "local")
    }

    /// 施加位移约束。
    #[wasm_bindgen(js_name = fixNode)]
    pub fn fix_node(&mut self, node: u32, comps: &[u32]) -> Result<(), wasm_bindgen::JsError> {
        let comps: Vec<usize> = comps.iter().map(|&c| c as usize).collect();
        self.inner.fix(node, &comps).map_err(to_js_error)
    }

    /// 施加**非零指定位移**（沉降 / 强制位移 / 给定位形）。
    ///
    /// 与 `fixNode` 的区别只是"约束值非零"。在 `solveNonlinear` 里，指定位移
    /// 与荷载走**同一条 λ 路径**：第 k 个载荷步取 `λ_k·value`，λ=0 时模型未变形。
    /// 线性入口 `solveStatic` 也支持（一次性施加到 `value`）。
    #[wasm_bindgen(js_name = prescribeNode)]
    pub fn prescribe_node(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .prescribe(node, comp as usize, value)
            .map_err(to_js_error)
    }

    /// 设置结点的**局部坐标轴**（3×3，行优先 9 个数）。
    ///
    /// `axes = [x'x, x'y, x'z,  y'x, y'y, y'z,  z'x, z'y, z'z]`：三行分别是
    /// 局部 `x / y / z` 轴在**全局**坐标系中的方向（单位、两两正交、右手系，
    /// 容差 `1e-9`）。
    ///
    /// 设置后该结点的 `fixNode` / `prescribeNode` 的**分量按局部系**解释，
    /// 例如"45° 斜面的滚动支座"（约束局部 `x'` 即斜面法向）：
    ///
    /// ```js
    /// const c = Math.SQRT1_2;
    /// m.setNodeAxes(2, [c, c, 0,  -c, c, 0,  0, 0, 1]);
    /// m.fixNode(2, [0]);          // u·x' = 0：沿 45° 斜面的滚动支座
    /// m.addLoad(2, 1, -P);        // 结点荷载仍按**全局**分量
    /// const r = m.solveStatic();  // 位移/反力仍按**全局**分量输出
    /// ```
    ///
    /// # 错误
    ///
    /// * 长度 ≠ 9 → `[INVALID_MODEL]`；
    /// * 非单位 / 非正交 / 左手系 / 非有限值 → `[INVALID_MODEL]`（消息含结点号与原因）；
    /// * 未知结点 → `[UNKNOWN_NODE]`；
    /// * 模型 `ndf ∉ {2, 3, 6}` → `[INVALID_MODEL]`。
    ///
    /// # 能力边界（fail-closed）
    ///
    /// **只支持线性静力**（`solveStatic` / `solveStaticWithGravity`）。模态
    /// `solveModal`、屈曲 `solveBuckling`、瞬态 `solveTransient`、非线性
    /// `solveNonlinear`、弧长、施工阶段、P-Δ、影响线/移动荷载在检测到任一结点
    /// 有局部轴时显式抛 `[NOT_IMPLEMENTED]`，绝不静默按全局轴算错。
    #[wasm_bindgen(js_name = setNodeAxes)]
    pub fn set_node_axes(&mut self, node: u32, axes: &[f64]) -> Result<(), wasm_bindgen::JsError> {
        if axes.len() != 9 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setNodeAxes 需要 9 个数（3×3 行优先：局部 x / y / z 轴在全局中的方向），\
                 实际传入 {} 个",
                axes.len()
            )));
        }
        let m = [
            [axes[0], axes[1], axes[2]],
            [axes[3], axes[4], axes[5]],
            [axes[6], axes[7], axes[8]],
        ];
        self.inner.set_node_axes(node, m).map_err(to_js_error)
    }

    /// 清除结点的**局部坐标轴**（恢复全局坐标轴）。幂等；未知结点抛
    /// `[UNKNOWN_NODE]`。
    #[wasm_bindgen(js_name = clearNodeAxes)]
    pub fn clear_node_axes(&mut self, node: u32) -> Result<(), wasm_bindgen::JsError> {
        self.inner.clear_node_axes(node).map_err(to_js_error)
    }

    /// 添加**共旋 3D 梁柱单元**（几何非线性：大位移 / 大转动、小应变）。
    ///
    /// ## 参数
    ///
    /// 参数表与 [`Self::add_frame3d`] **逐位一致**（尾部可选参数向后兼容），
    /// 便于 bio 侧两套单元共用同一个单元定义对象：
    /// `(id, n1, n2, e, a, iy, iz, j, hinge1, hinge2, udl_y, udl_z, density, nu,
    ///   as_y, as_z, iyz, oi_x, oi_y, oi_z, oj_x, oj_y, oj_z)`。
    /// 尾部新增的 `iyz` 与 6 个偏移参数在共旋单元上**一律显式报 `NOT_IMPLEMENTED`**
    /// （非零时），绝不静默忽略。
    ///
    /// ## 与线性 `addFrame3D` 的**能力差异**（不支持的一律显式报错，不静默忽略）
    ///
    /// | 参数 | 共旋单元 | 原因 / bio 侧改法 |
    /// |------|----------|-------------------|
    /// | `nu` | ✅ 支持 | 只进扭转刚度 `G = E/(2(1+ν))`；`None` → 0.3（wasm 层缺省）|
    /// | `hinge1/hinge2` | ❌ 报 `NOT_IMPLEMENTED` | 共旋局部刚度没有做静力凝聚；铰接处**拆节点**建模 |
    /// | `udl_y/udl_z` | ❌ 报 `NOT_IMPLEMENTED` | 随动/死荷载的分布力在共旋构形下要单独定义；改用 `addLoad` 施加等效节点力（端弯矩也要加）|
    /// | `density` | ❌ 报 `NOT_IMPLEMENTED` | 非线性求解目前没有重力项；自重改用 `addLoad` 等效节点力 |
    /// | `as_y/as_z` | ⚠️ 只接受 `Infinity`/省略 | 共旋单元局部刚度是 **Euler–Bernoulli**（无剪切变形）；传有限值会报错 |
    /// | `iyz` | ❌ 报 `NOT_IMPLEMENTED` | 共旋应变能的弯曲项是**对角**的 `EIy/EIz`（见 `frame3d_corotational` 模块文档）；要耦合弯曲请用线性 `addFrame3D`，或先按主轴建单元 |
    /// | `oi_*` / `oj_*` | ❌ 报 `NOT_IMPLEMENTED` | 共旋应变能按两节点连线定义构件几何，刚臂会改变运动学；请在偏移点建节点 + `addLink` 刚性连接 |
    ///
    /// ## 数值约定
    ///
    /// * 每节点 6 自由度 `[u, v, w, θx, θy, θz]`，**转动自由度是旋转向量**（弧度，
    ///   不是小角度近似的线性化量）；大转动下 `θ` 可达 O(1)。
    /// * 单元内力/切线由**应变能数值微分**给出（见
    ///   `fem_core::element::frame3d_corotational` 的模块文档），客观性由
    ///   `solveNonlinear` 的刚体旋转验收保证。
    /// * 结果里的 `elementForces` 为**目标构形（变形后）局部坐标系**下的 12
    ///   元组（局部 `u` 轴沿当前弦，`v/w` 随共旋刚性三轴旋转），分量顺序和
    ///   符号与线性 `addFrame3D` 相同（`N = −local[0] = +local[6]`，拉为正）；
    ///   反向变换回全局为 `f_global = Tᵀ·f_local`（`T` 的每行是变形后局部轴）。
    /// ## 与其它入口的关系
    ///
    /// * `solveNonlinear` —— **唯一**正确的用法（当前构形上迭代）；
    /// * `solveStatic` / `solveStaticWithGravity` —— 会在**零构形**取一次切线，
    ///   等价于一根线性 Euler–Bernoulli 梁；小位移下可用，大位移下结果无意义；
    /// * `solveModal` —— 共旋单元没有集中质量（`lumped_mass` 为 0），质量矩阵会奇异；
    /// * `solveBuckling` —— 共旋单元未实现 `geometric_stiffness`，会显式报
    ///   `NOT_IMPLEMENTED`（几何刚度已经在单元切线里，用 `solveNonlinear` 做
    ///   增量加载即可看到失稳）；
    /// * `solveTransient` —— 无质量，不支持。
    ///
    /// ## 重复求解的状态语义
    ///
    /// 共旋单元是**无状态**的（应变能只由当前位移决定），同一个模型对象连续调用
    /// `solveNonlinear` 互不影响。若模型里混入了有状态单元（如塑性单元），后一次
    /// 求解会**接着**上一次的已提交状态继续（与 native 内核一致）。
    #[wasm_bindgen(js_name = addFrame3DCorotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d_corotational(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        hinge1: bool,
        hinge2: bool,
        udl_y: Option<f64>,
        udl_z: Option<f64>,
        density: Option<f64>,
        nu: Option<f64>,
        as_y: Option<f64>,
        as_z: Option<f64>,
        iyz: Option<f64>,
        oi_x: Option<f64>,
        oi_y: Option<f64>,
        oi_z: Option<f64>,
        oj_x: Option<f64>,
        oj_y: Option<f64>,
        oj_z: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::frame3d_corotational::Frame3DCorotational;
        if hinge1 || hinge2 {
            return Err(unsupported(
                "共旋单元不支持端部释放（hinge1/hinge2）",
                "铰接处请拆成两个节点（各自建模），或用带释放的线性 addFrame3D（仅小位移）",
            ));
        }
        if udl_y.is_some_and(|w| w != 0.0) || udl_z.is_some_and(|w| w != 0.0) {
            return Err(unsupported(
                "共旋单元不支持 udl（局部均布荷载）",
                "请用 addLoad 施加等效节点力（两端剪力 + 端弯矩），见报告里的等效公式",
            ));
        }
        if density.is_some_and(|r| r > 0.0) {
            return Err(unsupported(
                "共旋单元不支持 density（自重 / 集中质量）",
                "非线性求解没有重力项；自重请用 addLoad 施加等效节点力",
            ));
        }
        for (v, name) in [(as_y, "as_y"), (as_z, "as_z")] {
            if let Some(v) = v {
                if v.is_finite() {
                    return Err(unsupported(
                        &format!("共旋单元局部刚度是 Euler–Bernoulli，不支持有限剪切面积 {name}"),
                        "请省略该参数或传 Number.POSITIVE_INFINITY（Euler–Bernoulli 等价）",
                    ));
                }
            }
        }
        if iyz.is_some_and(|v| v != 0.0) {
            return Err(unsupported(
                "共旋单元不支持惯性积 Iyz（局部应变能只有对角弯曲刚度 EIy/EIz）",
                "斜交截面的耦合弯曲只能用线性 addFrame3D（小位移）；                 或先用主轴方向建单元（Iyz = 0）再用 addFrame3DCorotational",
            ));
        }
        for (v, name) in [
            (oi_x, "oi_x"),
            (oi_y, "oi_y"),
            (oi_z, "oi_z"),
            (oj_x, "oj_x"),
            (oj_y, "oj_y"),
            (oj_z, "oj_z"),
        ] {
            if v.is_some_and(|e| e != 0.0) {
                return Err(unsupported(
                    &format!("共旋单元不支持端部刚域偏移 {name}"),
                    "共旋应变能按两节点连线定义构件，刚臂需另行建模：                     在偏移点建节点 + 用 addLink/addTruss 刚性连接，或改用线性 addFrame3D",
                ));
            }
        }
        let nu = nu.unwrap_or(0.3);
        let el = Frame3DCorotational::new(id, [n1, n2], e, nu, a, iy, iz, j);
        self.add_element_with_meta(Box::new(el), "frame3d-corotational", "local")
    }

    /// 添加**共旋桁架单元**（几何非线性：大位移、小应变；张力刚化 / 压杆失稳）。
    ///
    /// * 参数：`id, n1, n2, e, a`，末尾可选 `density`。
    /// * 自由度：取 `min(model.ndf, model.dim)` 个**平动**分量（共旋桁架没有
    ///   转角自由度，在 6 自由度模型里也能直接与共旋梁柱混用）。与 `addTruss`
    ///   同一口径：**2D 框架模型（`newWithDim(3, 2)`）里只取 `[0,1]`，不碰 `θz`**；
    ///   `dim` 未声明（`new FemModel(3)`）时按 3D 取 `[0,1,2]`。
    /// * `density` 目前**不支持**（报 `NOT_IMPLEMENTED`）：非线性求解没有重力项，
    ///   自重请用 `addLoad` 加等效节点力。
    /// * 结果里的 `elementForces` 为**目标构形局部坐标系**下的 `2·ndim` 元组
    ///   （局部 `u` 轴沿当前弦；`ndim=2/3` 的 `v/w` 见内核模块文档），轴向
    ///   符号 `N = −local[0] = +local[ndim]`（拉为正）；共旋桁架在结果表中
    ///   标 `local`（`elementForceBases`）。
    #[wasm_bindgen(js_name = addTrussCorotational)]
    pub fn add_truss_corotational(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::truss_corotational::TrussCorotational;
        if density.is_some_and(|r| r > 0.0) {
            return Err(unsupported(
                "共旋桁架不支持 density（自重 / 集中质量）",
                "非线性求解没有重力项；自重请用 addLoad 施加等效节点力",
            ));
        }
        // 与 addTruss 同口径：平动单元，空间维数取 min(ndf, dim)（≤ 3）。
        let ndim = self.inner.ndf.min(self.inner.dim());
        let el = TrussCorotational::new(id, [n1, n2], e, a, ndim);
        // 早失败：ndf = 0 等非法维数在添加时就报 INVALID_MODEL（与 addTruss 一致）
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "truss-corotational", "local")
    }

    /// 添加**只受拉索单元**（几何非线性 + 初始应变/预应力）。
    ///
    /// ## 参数
    ///
    /// * `id, n1, n2, e, a` —— 单元号、两节点、弹性模量（Pa）、截面面积（m²）；
    /// * `eps0` —— 可选**均匀初始（无应力）应变**（无量纲）。`eps0 < 0` = 预张
    ///   （无应力长度更短，索被拉紧）；省略 / `0` = 无预应力。等价于添加后再调
    ///   `setElementInitialStrain(id, eps0)`；
    /// * `density` —— 可选材料密度（kg/m³，参与线性路径的自重/集中质量；
    ///   非线性求解没有重力项，自重请用 `addLoad` 加等效节点力）。
    ///
    /// ## 自由度
    ///
    /// 索是**平动**单元：空间维数取 `min(ndf, dim)`（≤ 3）。与 `addTruss` 同一
    /// 口径——**2D 框架模型（`newWithDim(3, 2)`）里只取 `[0,1]`，不碰 `θz`**；
    /// `dim` 未声明（`new FemModel(3)`）时按 3D 取 `[0,1,2]`。
    ///
    /// ## 力学语义（与 `addTruss` 的区别）
    ///
    /// * **只受拉**：`εm = (l−L₀)/L₀ − ε0 > 0` 时 `N = EA·εm`；否则**松弛**，
    ///   `N = 0`、不产生压力；松弛时保留极小的正则刚度避免整体方程奇异；
    /// * **几何非线性**：张紧切线含几何刚度 `(N/l)(I − n⊗n)`（张力刚化），
    ///   大位移下与闭式解对拍（见 `scripts/smoke-prestress.mjs`）；
    /// * **初应变是内力**：松弛时预应力自然消失。因此索的初应变**必须**用
    ///   非线性求解（`solveNonlinear` / `solveNonlinearFrom`）才能真正追踪
    ///   张紧-松弛切换；`solveLinear` 只按 `u = 0` 状态线性化（不追踪松弛）。
    ///
    /// 错误：参数非有限、`e/a` 非正、`ndim` 非法 → `INVALID_MODEL`（不静默）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCable)]
    pub fn add_cable(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        eps0: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::cable::Cable;
        let ndim = self.inner.ndf.min(self.inner.dim());
        let mut el = Cable::new(id, [n1, n2], e, a, ndim);
        if let Some(eps0) = eps0 {
            el = el.with_initial_strain(eps0);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 早失败：非法 ndim / 非正 E、A / 非有限 eps0 在添加时就报错
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "cable", "global")
    }

    /// 添加**带分布荷载的二维/三维弹性悬链线索单元**（`CatenaryCable`，ADR-0001）。
    ///
    /// * `unstressedLength` —— 索的无应力原长 `L_s > 0`（m）；
    /// * `density` —— 材料密度 kg/m³（可选，默认 0）；
    /// * `wx, wy, wz` —— 沿无应力弧长的比例均布荷载分量（N/m，可选，默认 0）。
    ///
    /// 只接入非线性静力（`solveNonlinear` / `solveNonlinearFrom`）；其余分析入口显式报 `NOT_IMPLEMENTED`。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryCable)]
    pub fn add_catenary_cable(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        unstressed_length: f64,
        density: Option<f64>,
        wx: Option<f64>,
        wy: Option<f64>,
        wz: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::CatenaryCable;
        let ndim = self.inner.ndf.min(self.inner.dim());
        let mut el = CatenaryCable::new(id, [n1, n2], e, a, unstressed_length, ndim)
            .with_distributed_load([wx.unwrap_or(0.0), wy.unwrap_or(0.0), wz.unwrap_or(0.0)]);
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "catenary-cable", "global")
    }

    /// 由参考坐标几何弦长与均匀初应变 `eps0` 构造弹性悬链线索单元（`L_s = L₀·(1 + eps0)`）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryCableFromStrain)]
    pub fn add_catenary_cable_from_strain(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        eps0: f64,
        density: Option<f64>,
        wx: Option<f64>,
        wy: Option<f64>,
        wz: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::CatenaryCable;
        let ndim = self.inner.ndf.min(self.inner.dim());
        let p1 = self.inner.node_pos(n1).map_err(to_js_error)?;
        let p2 = self.inner.node_pos(n2).map_err(to_js_error)?;
        let coords = [self.inner.node(p1).xyz, self.inner.node(p2).xyz];
        let mut el = CatenaryCable::from_initial_strain(id, [n1, n2], e, a, eps0, ndim, coords)
            .map_err(to_js_error)?
            .with_distributed_load([wx.unwrap_or(0.0), wy.unwrap_or(0.0), wz.unwrap_or(0.0)]);
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "catenary-cable", "global")
    }

    /// 设置或覆盖 `CatenaryCable` 单元的全局均布荷载 `[wx, wy, wz]`（N/m）。
    ///
    /// `proportional = true`（缺省）为随 `λ` 缩放的比例荷载；`false` 为恒定死荷载（如自重）。
    #[wasm_bindgen(js_name = setCatenaryDistributedLoad)]
    pub fn set_catenary_distributed_load(
        &mut self,
        id: u32,
        wx: f64,
        wy: f64,
        wz: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .set_catenary_distributed_load(id, [wx, wy, wz], proportional.unwrap_or(true))
            .map_err(to_js_error)
    }

    /// 清空 `CatenaryCable` 单元的梯形 / 局部线荷载（随后用 `addCatenaryLineLoad` 追加）。
    #[wasm_bindgen(js_name = clearCatenaryLineLoads)]
    pub fn clear_catenary_line_loads(&mut self, id: u32) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法清空悬链线线荷载"
                ))
            })?;
        el.clear_catenary_line_loads().map_err(to_js_error)
    }

    /// 给 `CatenaryCable` 追加一条梯形 / 三角形线荷载（`start` 在节点 1 端、
    /// `end` 在节点 2 端，单位 N/m，沿无应力弧长）。
    ///
    /// `local = true` 时 `start/end` 分量沿参考弦线局部基 `[e1,e2,e3]`
    ///（见内核 `CatenaryCable` 模块文档）；`false` 为全局 `[x,y,z]`。
    /// `proportional` 缺省 `true`。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryLineLoad)]
    pub fn add_catenary_line_load(
        &mut self,
        id: u32,
        local: bool,
        s0x: f64,
        s0y: f64,
        s0z: f64,
        s1x: f64,
        s1y: f64,
        s1z: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::{CatenaryLineLoad, CatenaryLoadFrame};
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法添加悬链线线荷载"
                ))
            })?;
        el.add_catenary_line_load(CatenaryLineLoad {
            frame: if local {
                CatenaryLoadFrame::Local
            } else {
                CatenaryLoadFrame::Global
            },
            start: [s0x, s0y, s0z],
            end: [s1x, s1y, s1z],
            proportional: proportional.unwrap_or(true),
        })
        .map_err(to_js_error)
    }

    /// 清空 `CatenaryCable` 单元的索内集中荷载。
    #[wasm_bindgen(js_name = clearCatenaryPointLoads)]
    pub fn clear_catenary_point_loads(&mut self, id: u32) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法清空悬链线集中荷载"
                ))
            })?;
        el.clear_catenary_point_loads().map_err(to_js_error)
    }

    /// 给 `CatenaryCable` 追加一条沿无应力弧长内部位置（`atFraction ∈ (0,1)`）
    /// 的集中荷载（N）。`local = true` 时 `force` 沿参考弦线局部基。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryPointLoad)]
    pub fn add_catenary_point_load(
        &mut self,
        id: u32,
        at_fraction: f64,
        local: bool,
        fx: f64,
        fy: f64,
        fz: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::{CatenaryLoadFrame, CatenaryPointLoad};
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法添加悬链线集中荷载"
                ))
            })?;
        el.add_catenary_point_load(CatenaryPointLoad {
            frame: if local {
                CatenaryLoadFrame::Local
            } else {
                CatenaryLoadFrame::Global
            },
            at_fraction,
            force: [fx, fy, fz],
            proportional: proportional.unwrap_or(true),
        })
        .map_err(to_js_error)
    }

    /// 给 `CatenaryCable` 设置均匀温度荷载（`deltaT`、线膨胀系数 `alpha`）。
    #[wasm_bindgen(js_name = setCatenaryTemperature)]
    pub fn set_catenary_temperature(
        &mut self,
        id: u32,
        delta_t: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法设置悬链线温度荷载"
                ))
            })?;
        el.set_catenary_temperature(delta_t, alpha)
            .map_err(to_js_error)
    }

    /// 给 `CatenaryCable` 设置独立的均匀初始应变荷载 `eps`（区别于构造 prestrain）。
    #[wasm_bindgen(js_name = setCatenaryInitialStrainLoad)]
    pub fn set_catenary_initial_strain_load(
        &mut self,
        id: u32,
        eps: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] 单元 {id} 不存在，无法设置悬链线初始应变荷载"
                ))
            })?;
        el.set_catenary_initial_strain_load(eps)
            .map_err(to_js_error)
    }

    /// **几何非线性静力分析**（Newton–Raphson + 载荷增量 + 自动折半）。
    ///
    /// ## 参数
    ///
    /// * `load_steps` —— 载荷增量步数（`0` → 缺省 10）。荷载 `addLoad` 与指定位
    ///   移 `prescribeNode` 一起按 λ = 1/N, 2/N, …, 1 线性加载；
    /// * `max_iter` —— 每个增量步最大 Newton 迭代次数（`0` → 缺省 50）；
    /// * `tolerance` —— 残差**相对**容差（`0` → 缺省 1e-8），基准是当前载荷水平
    ///   `‖λF‖`。实际生效的门槛是 `max(tolerance·‖λF‖, 机器精度地板)`，
    ///   地板由单元刚度与几何尺度估算（共旋单元约 `ε·EA` 量级），避免为了
    ///   追求不可达的残差而空转。**实际达到的残差**见 `residualHistory`。
    ///
    /// ## 返回
    ///
    /// [`NonlinearResultJs`]：位移、端力（CSR 三件套）、反力、**弹簧力**
    /// （`springForces = k·u`，节点弹簧已纳入 Newton 装配）、每步迭代数与
    /// 残差历史、是否收敛、最终载荷因子，以及**稳定性诊断**
    /// （`negativePivots` / `instabilityDetected` / `snapThroughSuspected` /
    /// `warning`）。
    ///
    /// ⚠️ **bio 侧必须读取 `snapThroughSuspected`**：载荷控制下给定荷载超过
    /// 极限荷载时，求解器默认仍返回 `Ok`（向后兼容），但结果可能落在跳跃后的
    /// 分支。此时 `snapThroughSuspected === true`（且通常带 `warning`），
    /// 静力设计结果应判为不可用。是否需要改成 `Err` 由调用方决定。
    ///
    /// ## 载荷步语义（bio 侧必须知道的约定）
    ///
    /// * 载荷因子 `load_factor` 只会是 1（收敛）或报错 —— 力控制下不会停在中间；
    /// * 荷载**方向**在加载过程中不变（死荷载，非随动）；力矩同理；
    /// * 荷载=0 的工况（纯指定位移，如刚体旋转验收）只需求给定构形下的内力，
    ///   此时 `steps` = 1、`iterations` = 0。
    ///
    /// ## 往复/循环加载
    ///
    /// 本方法每次都从**未变形构形**开始，只适合单调加载。要做循环滞回（先推
    /// 后拉、等幅三角波），请改用 [`Self::solve_nonlinear_incremental`]：
    /// 它从上一收敛构形暖启动，才能保持塑性铰状态的加载历史一致。
    #[wasm_bindgen(js_name = solveNonlinear)]
    pub fn solve_nonlinear(
        &mut self,
        load_steps: u32,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<NonlinearResultJs, wasm_bindgen::JsError> {
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
        let opts = NonlinearOptions {
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            // wasm 只暴露一个容差：关掉能量判据，迭代次数/残差历史只反映残差判据
            energy_tol: 0.0,
            load_steps: if load_steps == 0 {
                10
            } else {
                load_steps as usize
            },
            max_cutbacks: 8,
        };
        let r = solve_static_nonlinear(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        self.last_displacements.clone_from(&r.displacements);
        Ok(nonlinear_to_js(r))
    }

    /// **增量（暖启动）非线性静力分析**：从**上一次** `solveNonlinear` /
    /// `solveNonlinearIncremental` 的收敛构形出发，把当前 `prescribeNode`
    /// 指定位移加载到目标值。
    ///
    /// ## 用途：往复 / 循环加载（滞回）
    ///
    /// `solveNonlinear` 每次都从**未变形构形**（`u = 0`）开始。对塑性铰单元
    /// 这种有状态单元而言，`u = 0` 配上已存储的塑性转角不构成任何物理加载
    /// 路径上的构形，反复调用会在零位移处产生虚假的反向塑性流动，**滞回环
    /// 面积与逐循环峰值力都是错的**。本方法保留上一次的收敛位移作为起点，
    /// 于是每次调用只推进 `上一构形 → 新目标` 这一段：
    ///
    /// ```js
    /// m.addFrame3DPlastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, my, 1e12, 1e12, 0.02);
    /// m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    /// m.prescribeNode(2, 0, 0.0);
    /// let u = [0, 0.3, 0.6, 0.3, 0, -0.3, -0.6, -0.3, 0]; // 三角波
    /// let path = [];
    /// for (const d of u) {
    ///   m.prescribeNode(2, 0, d);
    ///   const r = m.solveNonlinearIncremental(4, 60, 1e-10);
    ///   path.push([d, r.reactions[6]]);   // (位移, 侧向力) → 滞回环
    /// }
    /// ```
    ///
    /// ## 语义
    ///
    /// * 指定位移沿载荷因子 `λ` 从**上一构形值**线性过渡到新目标；
    /// * 外荷载（`addLoad`）仍按 `λ` 从 0 加到 1——纯位移控制的循环加载请
    ///   不要 `addLoad`；
    /// * 若模型在两次调用之间被修改（自由度总数变化），自动退化为从零位移
    ///   开始（等价于 `solveNonlinear`），并仍返回结果；
    /// * 返回结构与 `solveNonlinear` **完全一致**。
    #[wasm_bindgen(js_name = solveNonlinearIncremental)]
    pub fn solve_nonlinear_incremental(
        &mut self,
        load_steps: u32,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<NonlinearResultJs, wasm_bindgen::JsError> {
        use fem_core::nonlinear::{
            solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions,
        };
        let opts = NonlinearOptions {
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            energy_tol: 0.0,
            load_steps: if load_steps == 0 {
                10
            } else {
                load_steps as usize
            },
            max_cutbacks: 8,
        };
        let n = self.inner.n_dofs();
        let r = if self.last_displacements.len() == n {
            // 取出后无论求解成功与否都放回（错误时也保留上一收敛构形，便于重试）
            let u0 = std::mem::take(&mut self.last_displacements);
            let res = solve_static_nonlinear_from(&self.inner, &self.loads, &u0, &opts);
            self.last_displacements = u0;
            res.map_err(to_js_error)?
        } else {
            solve_static_nonlinear(&self.inner, &self.loads, &opts).map_err(to_js_error)?
        };
        self.last_displacements.clone_from(&r.displacements);
        Ok(nonlinear_to_js(r))
    }

    /// **逐步恢复**：不重新求解，只从已保存的最小单元状态恢复某一步/帧的
    /// 端力、反力与弹簧力。与 native sidecar 的 `analysis: "step-recovery"`
    /// 同语义、同选项字段（camelCase JSON 字符串）。
    ///
    /// `optionsJson` 形如：
    ///
    /// ```js
    /// // 非线性静力：第 k 步（步号 0 起；initialState 是结果第 0 帧，
    /// // previousState 是该步开始前的状态帧，即第 k 帧）
    /// m.stepRecovery(JSON.stringify({
    ///   kind: "nonlinear-static",
    ///   displacements: stepDisplacements.slice(k * ndof, (k + 1) * ndof),
    ///   loadFactor: stepLoadFactors[k],
    ///   initialState: sliceStateFrame(res, 0),
    ///   previousState: sliceStateFrame(res, k),
    /// }));
    /// ```
    ///
    /// * `nonlinear-static`：需要 `loadFactor`、`initialState`、`previousState`；
    ///   返回 `displacements` / `reactions` / `springForces` / 端力 CSR / `elementTypes` / `elementBases`；
    /// * `transient`：需要 `velocities`、`time`（可选 `rayleighMass` /
    ///   `rayleighStiffness`，缺省 0）；返回上述字段 + `velocities`；
    /// * `nonlinear-transient`：需要 `velocities`、`previousState`、`time`、`alpha`
    ///   （严格 HHT-α 反力；可选 `initialFrame`、`previousFrame`、`rayleighMass` /
    ///   `rayleighStiffness`；非首帧且 `alpha ≠ 0` 必须传 `previousFrame`）；
    ///   返回上述字段 + `velocities`。
    ///
    /// `initialState` / `previousState` 是
    /// `{elementIds, valueOffsets, values}` 对象，可直接由
    /// `stepStateElementIds` / `stepStateValueOffsets` / `stepStateValues` 与
    /// `stepStateFrameOffsets` 切出。错误码与 sidecar 一致（`INVALID_OPTIONS`
    /// 等）。恢复结束时通过 RAII 自动还原模型单元状态，不污染模型上既有求解结果。
    #[wasm_bindgen(js_name = stepRecovery)]
    pub fn step_recovery(
        &self,
        options_json: &str,
    ) -> Result<StepRecoveryResultJs, wasm_bindgen::JsError> {
        let opts = step_recovery::parse_step_recovery_options(options_json).map_err(to_js_error)?;
        let outcome = step_recovery::recover_step(
            &self.inner,
            &self.loads,
            &self.patterns,
            self.ground_motion.as_ref(),
            &opts,
        )
        .map_err(to_js_error)?
        .with_element_meta(&self.element_records);
        Ok(outcome.into())
    }

    /// **弧长法静力分析**（Crisfield 球面弧长）：跟踪越过极限点的**完整**平衡路径。
    ///
    /// ## 与 `solveNonlinear` 的本质区别
    ///
    /// * `solveNonlinear`：**载荷控制**——载荷因子 λ 是给定的，必须走到 1；给定荷载
    ///   超过极限荷载时主路径上无解，Newton 可能静默跳到"跳跃后"的分支
    ///   （`snapThroughSuspected === true`），位移/路径都是错的；
    /// * `solveArcLength`：把 λ 也当未知量，用弧长约束补一个方程。因此 λ 可以
    ///   **下降、甚至反号**，能连续跟踪极限点、下降段与二次上升段，不会换支。
    ///
    /// ## 参数
    ///
    /// * `max_steps` —— 最大增量步数（`0` → 缺省 100）；
    /// * `max_iter` —— 每步最大 Newton 迭代（`0` → 缺省 50）；
    /// * `tolerance` —— 残差相对容差（`0` → 缺省 1e-8）；
    /// * `psi` —— **首个增量步的载荷因子**（`≤0` 或非有限 → 缺省 0.1）。
    ///   初始弧长 `Δs₀ = psi·ψ·√2`（`ψ = ‖K₀⁻¹F_ref‖`），于是首步预测恰好
    ///   `Δλ = psi`、`‖Δu‖ = psi·ψ`。经验值 `0.05–0.2`。
    ///
    /// `addLoad` 给出的是**参考荷载** `F_ref`：路径点上的实际荷载 = `λ·F_ref`。
    /// `λ = 0` 对应未变形状态（`loadFactors[0] === 0`）。
    ///
    /// ## 返回
    ///
    /// [`ArcLengthResultJs`]：**扁平化**路径（`displacements` 按点行主序拼接，
    /// 每点 `dofsPerPoint` 个分量）+ `loadFactors` + `displacementNorms`，
    /// 以及末态的完整结果（位移/反力/端力 CSR）。
    ///
    /// 跨 wasm 边界**不**返回 `Float64Array[]`：100 步 × 数千自由度的
    /// `Vec<Vec<f64>>` 会变成上百个 `js_sys::Array` 小数组（GC 压力大、
    /// 每次读取都要跨边界拷贝），扁平 + offset 与端力 CSR 同风格。
    ///
    /// ## 错误
    ///
    /// 与内核一致：无自由自由度、参考荷载在自由自由度上恒为 0、**非零指定位移**
    /// （`prescribeNode` 非 0）—— 弧长法要求比例加载的单一参考荷载向量；
    /// 初始切线奇异（机构）。某步折半重试仍不收敛时**不抛错**，返回
    /// `converged === false` + 已收敛路径 + `failure` 文案。
    #[wasm_bindgen(js_name = solveArcLength)]
    pub fn solve_arc_length(
        &mut self,
        max_steps: u32,
        max_iter: u32,
        tolerance: f64,
        psi: f64,
    ) -> Result<ArcLengthResultJs, wasm_bindgen::JsError> {
        use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
        let opts = ArcLengthOptions {
            max_steps: if max_steps == 0 {
                100
            } else {
                max_steps as usize
            },
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            psi: if psi.is_finite() && psi > 0.0 {
                psi
            } else {
                0.1
            },
            adaptive: true,
        };
        let r = solve_arc_length(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let ndof = self.inner.n_dofs();
        // ---- 路径：扁平化（point-major）+ 摘要数组 ----
        let mut flat: Vec<f64> = Vec::with_capacity(r.path.len() * ndof);
        let mut lams: Vec<f64> = Vec::with_capacity(r.path.len());
        let mut norms: Vec<f64> = Vec::with_capacity(r.path.len());
        let mut point_iters: Vec<u32> = Vec::with_capacity(r.path.len());
        let mut point_np: Vec<u32> = Vec::with_capacity(r.path.len());
        for p in &r.path {
            flat.extend_from_slice(&p.displacements);
            lams.push(p.load_factor);
            let mut s = 0.0f64;
            for v in &p.displacements {
                s += v * v;
            }
            norms.push(s.sqrt());
            point_iters.push(p.iterations as u32);
            point_np.push(u32::try_from(p.negative_pivots).unwrap_or(u32::MAX));
        }
        // ---- 末态完整结果（位移/反力/端力 CSR）----
        let last = r.path.last().expect("弧长法路径至少含初始点");
        let mut ef: Vec<f64> = Vec::new();
        let mut ef_off: Vec<u32> = Vec::with_capacity(last.element_forces.len() + 1);
        let mut ef_ids: Vec<u32> = Vec::with_capacity(last.element_forces.len());
        ef_off.push(0);
        for e in &last.element_forces {
            ef.extend_from_slice(&e.local);
            ef_off.push(ef.len() as u32);
            ef_ids.push(e.element_id);
        }
        Ok(ArcLengthResultJs {
            point_count: r.path.len() as u32,
            dofs_per_point: ndof as u32,
            load_factors: Float64Array::from(&lams[..]),
            displacements: Float64Array::from(&flat[..]),
            displacement_norms: Float64Array::from(&norms[..]),
            point_iterations: Uint32Array::from(&point_iters[..]),
            negative_pivots: Uint32Array::from(&point_np[..]),
            arc_lengths: Float64Array::from(&r.arc_lengths[..]),
            arc_scale: r.arc_scale,
            initial_radius: r.initial_radius,
            limit_points: Uint32Array::from(
                &r.limit_points
                    .iter()
                    .map(|&k| u32::try_from(k).unwrap_or(u32::MAX))
                    .collect::<Vec<u32>>()[..],
            ),
            final_displacements: Float64Array::from(&last.displacements[..]),
            final_reactions: Float64Array::from(&last.reactions[..]),
            final_spring_forces: Float64Array::from(&r.final_spring_forces[..]),
            final_element_forces: Float64Array::from(&ef[..]),
            final_element_force_offsets: Uint32Array::from(&ef_off[..]),
            final_element_ids: Uint32Array::from(&ef_ids[..]),
            steps: r.steps as u32,
            converged: r.converged,
            instability_detected: r.instability_detected,
            failed_attempts: r.failed_attempts as u32,
            retried_steps: r.retried_steps as u32,
            total_iterations: r.total_iterations as u32,
            total_ms: r.total_ms,
            failure: r.failure.clone(),
        })
    }

    /// 添加**节点集中荷载**（节点号 + 自由度分量），语义是**累加** `F += value`。
    ///
    /// ## 与 [`Self::set_load`] 的区别（务必分清）
    ///
    /// * `addLoad` —— **累加**：同一 `(node, comp)` 多次调用，荷载相加，
    ///   `F_total = Σ value`；
    /// * `setLoad` —— **覆盖**：同一 `(node, comp)` 只保留最后一次设置的值。
    ///
    /// ## 为什么 `addLoad` 必须累加
    ///
    /// 内核装配集中荷载时就是 `f_applied[d] += value`
    /// （`fem_core::analysis::assemble`），"同一自由度上多个来源的荷载相加"
    /// 是线弹性分析的基本前提：分布荷载折算出的等效节点力会落到同一自由度、
    /// 荷载组合、逐条施加的工况都依赖它。若 `addLoad` 用 `HashMap::insert`
    /// 覆盖，第二次数值会**静默替换**第一次，内核与调用方都不报错。
    ///
    /// ## 实测教训（bio 侧 4 单元悬臂）
    ///
    /// bio 侧把竖向分布荷载逐条折算成节点力、对同一 `(node, comp)` 多次调用
    /// `addLoad`。旧实现（覆盖）只保留最后一条：**竖向反力从正确的 400 静默
    /// 变成 250**（位移只有正确值的 70%），既没有错误码也没有警告。改为累加后
    /// 反力恢复 400。**任何"逐条施加"的调用方都依赖累加语义**；需要重置某条
    /// 荷载时请显式改用 [`Self::set_load`]。
    ///
    /// ## 参数校验（失败抛带稳定错误码的异常）
    ///
    /// * `node` 不存在 → `UNKNOWN_NODE`；
    /// * `comp >= ndf`（每节点自由度数）→ `DIMENSION_MISMATCH`；
    /// * `value` 非有限（NaN / ±Infinity）→ `INVALID_MODEL`。
    ///
    /// 校验发生在**施加荷载时**（而不是拖到 `solveStatic`），越界自由度不会
    /// 静默插进一个永远用不到的位置；校验失败时**不修改**已有荷载。
    ///
    /// ```js
    /// m.addLoad(2, 1, -100); // F_y(2) = −100
    /// m.addLoad(2, 1,  -50); // F_y(2) = −150（累加）
    /// ```
    #[wasm_bindgen(js_name = addLoad)]
    pub fn add_load(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        check_load_dof(&self.inner, node, comp)?;
        check_load_value(node, comp, value)?;
        *self.loads.entry((node, comp as usize)).or_insert(0.0) += value;
        Ok(())
    }

    /// **覆盖**节点集中荷载：把 `(node, comp)` 的荷载**设为** `value`（不是累加）。
    ///
    /// 这是 [`Self::add_load`] 的显式"重置/替换"入口，供需要先清零再施加、
    /// 或替换某条既有荷载的调用方使用：
    ///
    /// ```js
    /// m.addLoad(2, 1, -100); // F_y(2) = −100
    /// m.addLoad(2, 1,  -50); // F_y(2) = −150（累加）
    /// m.setLoad(2, 1, -300); // F_y(2) = −300（覆盖）
    /// ```
    ///
    /// 参数校验与 [`Self::add_load`] 完全一致（未知节点 → `UNKNOWN_NODE`，
    /// `comp >= ndf` → `DIMENSION_MISMATCH`，非有限值 → `INVALID_MODEL`），
    /// 校验失败时不修改已有荷载。
    ///
    /// 注意：`setLoad(..., 0)` 是把荷载**设为 0**（数值上等价于不施加），
    /// 不是删除记录；被设为 0 的自由度仍会像 `addLoad(..., 0)` 一样参与装配。
    #[wasm_bindgen(js_name = setLoad)]
    pub fn set_load(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        check_load_dof(&self.inner, node, comp)?;
        check_load_value(node, comp, value)?;
        self.loads.insert((node, comp as usize), value);
        Ok(())
    }

    /// **清除全部荷载**：清空节点集中荷载 `self.loads`，并清除所有单元的
    /// 单元级荷载状态（分布荷载、壳/板压力、膜荷载、温度、初始应变、实体面压、
    /// 悬链线索荷载等，见内核 [`fem_core::element::Element::clear_loads`]）。
    ///
    /// ## 语义与安全性
    ///
    /// * 节点荷载：与 [`Self::add_load`] / [`Self::set_load`] 写入的 `loads`
    ///   是同一份集合，清空后等价于从未施加；
    /// * 单元荷载：对每个单元调用 `clear_loads`，**不是**只清节点荷载；
    /// * **不留半状态**：先对全部单元做只读预检，再执行清除；任一单元拒绝
    ///   清除（`NOT_IMPLEMENTED` 等）时返回错误，且节点荷载与任何单元的荷载
    ///   都保持调用前状态。当前内核所有带荷载的内置单元都能清除，因此正常
    ///   模型不会失败；
    /// * 只清荷载，不清模型结构/材料属性（截面、释放、MPC、密度、节点约束、
    ///   荷载模式 `patterns`、地面运动等均保留）。
    ///
    /// ## 这不是 `resetState`（重要边界）
    ///
    /// `clearLoads` **只清荷载**，不是求解状态重置：
    ///
    /// * **不清自重**：`solveStaticWithGravity(g)` 仍会按单元密度产生自重；
    ///   `g` 是求解参数，不是荷载状态，要清掉重力请传 `g = 0`；
    /// * 不清 `lastDisplacements` / 非线性求解历史、塑性/损伤内变量、施工阶段
    ///   状态（这些由 `reset_state` / `clear_staged_state` 或阶段入口处理）；
    /// * 不清悬链线的 `committed_a` / `trial_a` / `staged_born` / 安装原长
    ///   `staged_l_s`（安装原长属于结构状态；阶段入口会重置临时状态）；
    /// * 不清荷载模式 `patterns`、地面运动 `ground_motion`。
    ///
    /// ## 当前支持清除的单元
    ///
    /// `addFrame2D` / `addFrame3D` / `addShell3` / `addShell4` / `addPlate3` /
    /// `addPlate4` / `addMembrane3` / `addMembrane4` 及共旋版本
    /// （`addShell3Corotational` / `addShell4Corotational` /
    /// `addPlate3Corotational` / `addPlate4Corotational` /
    /// `addMembrane3Corotational` / `addMembrane4Corotational`）、
    /// `addTensionMembrane4`、`addTruss` / `addCable`、`addHex8` / `addTet4` /
    /// `addHex8TL`、`addCatenaryCable`。显式无荷载（no-op）的单元：
    /// `addLink`、`addQuad4` / `addTri3`、共旋框架、塑性铰单元、`addHex8J2`。
    /// 其它新增单元若漏实现清零，内核默认 fail-closed 会显式报
    /// `NOT_IMPLEMENTED`，不会静默保留旧荷载。
    ///
    /// 典型用途：BiO 逐工况复用同一次刚度分解时，在每个新工况前安全清掉上一
    /// 工况的全部荷载，再施加本工况荷载；比"手工把每个 setter 置 0"更不易漏项。
    ///
    /// 错误：任一元件的清除预检/清除失败 → 带稳定错误码的异常。
    #[wasm_bindgen(js_name = clearLoads)]
    pub fn clear_loads(&mut self) -> Result<(), wasm_bindgen::JsError> {
        // 先让内核做"全有或全无"的单元级清除（内部先预检、再清除）。若失败，
        // 节点荷载也保持不动。
        self.clear_loads_inner().map_err(to_js_error)
    }

    /// 设置/覆盖**壳/板单元的法向均布压力**（N/m²，正沿单元局部 `+n`）。
    ///
    /// 等价于内核 [`fem_core::element::Element::set_pressure`]：与建模时
    /// `addShell4(... pressure)` / `addPlate4(... pressure)` / `addShell3` /
    /// `addPlate3` 及共旋版本的 `pressure` 参数**逐位一致**；重复调用**覆盖**
    /// （不是累加）。`pressure = 0` 等价于无压力（`Some(0.0)`）。
    ///
    /// 支持：`addShell4` / `addShell3` / `addPlate4` / `addPlate3` 以及
    /// `addShell4Corotational` / `addShell3Corotational` /
    /// `addPlate4Corotational` / `addPlate3Corotational` 和
    /// `addTensionMembrane4`（后者只用于非线性张拉膜路径）。
    /// 纯膜（`addMembrane4` / `addMembrane3` 及共旋版）没有横向刚度 → 显式
    /// `INVALID_MODEL`，面内荷载请用 [`Self::set_shell_membrane_load`]。
    /// 实体、框架、杆索等不支持 → `NOT_IMPLEMENTED`；实体面压请用
    /// [`Self::set_hex8_face_pressure`] / [`Self::set_tet4_face_pressure`]。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；`pressure` 非有限 → `INVALID_MODEL`
    /// （且不修改既有压力）。**错误优先级与内核一致：先判断单元是否存在**
    /// （未知 `id` + 非有限压力 → `UNKNOWN_ELEMENT`），再校验压力值/类型。
    #[wasm_bindgen(js_name = setElementPressure)]
    pub fn set_element_pressure(
        &mut self,
        id: u32,
        pressure: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_pressure_inner(id, pressure)
            .map_err(to_js_error)
    }

    /// 清除**单个单元**的全部单元级荷载状态（见 [`Self::clear_loads`]）；
    /// 不影响节点集中荷载 `loads`、其它单元或结构/材料属性。
    ///
    /// 与 [`Self::clear_loads`] 相同协议：先只读预检再清除；预检失败时该单元
    /// 不被修改。未知/未实现清除的单元在修改任何状态前被拒绝。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；单元拒绝清除 →
    /// `NOT_IMPLEMENTED`（当前内置单元均可清除）。
    #[wasm_bindgen(js_name = clearElementLoad)]
    pub fn clear_element_load(&mut self, id: u32) -> Result<(), wasm_bindgen::JsError> {
        self.clear_element_load_inner(id).map_err(to_js_error)
    }

    /// `clearLoads` 的内核主体（与 JsError 解耦，native 测试可直接验证
    /// “单元清除失败时节点 loads 不变”）。先单元、后节点荷载，保证原子性。
    fn clear_loads_inner(&mut self) -> fem_core::Result<()> {
        self.inner.clear_all_element_loads()?;
        self.loads.clear();
        Ok(())
    }

    /// `clearElementLoad` 的内核主体（先预检、后清除）。
    fn clear_element_load_inner(&mut self, id: u32) -> fem_core::Result<()> {
        self.inner.clear_element_loads(id)
    }

    /// `setElementPressure` 的内核主体：先由内核定位单元（未知单元优先），
    /// 再由单元校验压力有限性/类型。
    fn set_element_pressure_inner(&mut self, id: u32, pressure: f64) -> fem_core::Result<()> {
        self.inner.set_element_pressure(id, pressure)
    }

    /// 设置框架单元的**局部线性分布荷载**（三角形 / 梯形）。
    ///
    /// 与 [`Self::add_load`]（节点集中荷载）平行：本接口把分布荷载直接设在
    /// **单元**上，在 `addFrame2D` / `addFrame3D` 之后按单元号调用。
    ///
    /// * `id` —— 单元号（`addFrame*` 的第一个参数）；
    /// * `comp` —— 局部平动方向：`"y"` 或 `"z"`（2D 框架只有 `"y"`）；
    /// * `q1` / `q2` —— 两端集度（N/m，沿局部 **+x / +y / +z**）：`q1` 在节点 1
    ///   （`s = 0`）、`q2` 在节点 2（`s = L`），中间按
    ///   `q(s) = q1 + (q2 − q1)·s/L` 线性变化。三角形荷载取 `q1 = 0`（或 `q2 = 0`）；
    ///   `q1 == q2` 即均布，与 `addFrame*` 的 `udl_*` 路径**逐位一致**（`x` 只走本入口；
    ///   `addFrame3D` 没有轴向分布荷载参数）。
    ///
    /// 一致节点荷载闭式（剪力 + 端弯矩）与符号约定见内核 `frame3d` 模块文档
    /// "分布荷载的形函数与符号约定"。重复调用**覆盖**该方向此前的设置
    /// （含 `addFrame*` 的 `udl_*`）；只覆盖被点名的方向。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；方向非法 → `INVALID_MODEL`；
    /// 单元类型不支持分布荷载 → `NOT_IMPLEMENTED`（不静默忽略）。
    #[wasm_bindgen(js_name = setFrameLoad)]
    pub fn set_frame_load(
        &mut self,
        id: u32,
        comp: &str,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let c = match comp {
            "x" => 0usize,
            "y" => 1usize,
            "z" => 2usize,
            other => {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] setFrameLoad 的 comp 只能是 \"x\"、\"y\" 或 \"z\"，实际 \"{other}\""
                )))
            }
        };
        self.inner
            .set_element_local_distributed_load(id, c, q1, q2)
            .map_err(to_js_error)
    }

    /// 设置单元的**温度荷载状态**：均匀升温、温度梯度与线膨胀系数。
    ///
    /// 温度产生的是**约束应变（初应变）**，**不是外力**：受约束时才有内力，
    /// 自由时内力为零。内核按单元类型分派（`addFrame2D` / `addFrame3D` /
    /// `addShell4` / `addShell3` / `addPlate3` / `addPlate4` / `addMembrane3` /
    /// `addMembrane4` 支持；共旋壳 / 膜与其它单元显式报 `NOT_IMPLEMENTED`）。
    ///
    /// * `id` —— 单元号（`addFrame2D` / `addFrame3D` / `addShell4` / `addShell3` 的第一个参数）；
    /// * `dtUniform` —— 均匀升温 `Δt`（K，沿截面 / 板厚常数）；
    /// * `dtGradient` —— 温度梯度（K）。各单元约定：
    ///   - `addFrame3D`：`T(+局部 z) − T(−局部 z)`（沿截面高度，绕 y 弯曲）；
    ///   - `addFrame2D`：`T(+局部 y) − T(−局部 y)`（沿截面高度，绕 z 弯曲）；
    ///   - `addShell4` / `addShell3`：`T(+法向) − T(−法向)`（沿板厚）；
    ///   **正值 = 正侧更热**。梯度会产生自由曲率：`κ = −α·ΔT_g/h`（框架）/
    ///   `κ = α·ΔT_g/t`（壳），受约束时产生热弯矩。
    /// * `alpha` —— **线膨胀系数** `α`（1/K），由调用方按材料给出（内核不查表）。
    ///
    /// ## 梯度用的截面高度 `h`（框架）
    ///
    /// 温度梯度按 `κ0 = α·ΔT_g/h` 换算成曲率，所以需要**截面高度** `h`：
    ///
    /// 1. **优先**用 [`Self::set_frame_section_depth`]（JS `setFrameSectionDepth`）
    ///    给出**真实**高度——H 型钢/箱形/圆管等非矩形截面**必须**给，
    ///    因为矩形等效 `h = sqrt(12·I/A)` 只对矩形精确；
    /// 2. 未给出时内核按**矩形等效** `h = sqrt(12·I/A)` 反算；
    /// 3. **不要**在 JS 侧缩放 `ΔT_g` 去抵消错误的 `h`：`ΔT_g' = ΔT_g·h/h_real`
    ///    虽然数学等价，但那是本入口缺失时的补偿补丁，现在不需要了。
    ///
    /// 壳的温度梯度沿**板厚**，板厚已在 `addShell4` / `addShell3` 里给出，无需此参数。
    ///
    /// 重复调用**覆盖**此前的温度状态（含 α）。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；
    /// 单元类型不支持温度 → `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setElementTemperature)]
    pub fn set_element_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setElementTemperature: 未知单元 {id}"
                ))
            })?;
        el.set_thermal_expansion(alpha).map_err(to_js_error)?;
        el.set_temperature(dt_uniform, dt_gradient)
            .map_err(to_js_error)
    }

    /// [`Self::set_element_temperature`] 的**框架专用别名**（语义完全相同）。
    ///
    /// 提供它是为了让建模层按单元类型写出自解释的调用；内核仍按单元类型分派，
    /// 不会因为别名而放宽校验。
    #[wasm_bindgen(js_name = setFrameTemperature)]
    pub fn set_frame_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_temperature(id, dt_uniform, dt_gradient, alpha)
    }

    /// [`Self::set_element_temperature`] 的**壳专用别名**（语义完全相同）。
    ///
    /// 壳的温度梯度沿板厚 `t`，不需要额外的截面高度参数。
    #[wasm_bindgen(js_name = setShellTemperature)]
    pub fn set_shell_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_temperature(id, dt_uniform, dt_gradient, alpha)
    }

    /// 设置**实体单元（hex8 / hex8_tl）的面压力**（P5.2）：`face` 从 **1** 开始，
    /// `q` 的**正方向是该面的外法向**（压力从单元内部指向外部）；单位与 `e` 一致
    /// （力/面积，如 Pa = N/m²）。
    ///
    /// ## 面编号（`hex8` / `hex8_tl`，6 个面）
    ///
    /// `n0..n7` 是**单元结点数组的下标**（0 基，添加时 `nodes` 的顺序），不是节点号：
    ///
    /// | face | 参数面 | 结点（下标） | 外法向 |
    /// |---|---|---|---|
    /// | 1 | ζ = −1（底面） | `n0, n3, n2, n1` | −ζ |
    /// | 2 | ζ = +1（顶面） | `n4, n5, n6, n7` | +ζ |
    /// | 3 | η = −1 | `n0, n1, n5, n4` | −η |
    /// | 4 | η = +1 | `n3, n7, n6, n2` | +η |
    /// | 5 | ξ = −1 | `n0, n4, n7, n3` | −ξ |
    /// | 6 | ξ = +1 | `n1, n2, n6, n5` | +ξ |
    ///
    /// 每个面的结点顺序都满足右手定则 ⇒ 外法向（与前文 `addHex8` 的结点顺序一致）。
    ///
    /// ## 等效结点荷载
    ///
    /// `f_i = ∫_face N_i·q·(外法向面积向量)`：`hex8` 用 2×2 Gauss（双线性面精确到
    /// 几何精度；**平面矩形面上恰为每结点 `q·A/4`**，合力 `= q·A` 沿外法向、
    /// 作用线过面心），`hex8_tl` 按**初始构形**（死荷载）。退化面 / 零面积显式报
    /// `DEGENERATE_ELEMENT`（不静默给零荷载）。
    ///
    /// 重复调用**覆盖**该面的压力；`q = 0` 等价于清除该面。错误：单元不存在 →
    /// `UNKNOWN_ELEMENT`；面编号越界 / 非有限 `q` → `INVALID_MODEL`；单元不支持
    /// 面压力（框架/壳/板…）→ `NOT_IMPLEMENTED`。
    ///
    /// 例（立方体 x=1 面 1 MPa 外压 → 合力 +1e6 N 沿 +x）：
    ///
    /// ```js
    /// m.addHex8(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 0.0);
    /// m.setHex8FacePressure(1, 6, 1e6);   // 面 6 = ξ=+1 面
    /// ```
    #[wasm_bindgen(js_name = setHex8FacePressure)]
    pub fn set_hex8_face_pressure(
        &mut self,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_face_pressure_impl("setHex8FacePressure", id, face, q)
    }

    /// 设置 **`tet4` 的面压力**（P5.2）：`face` 从 **1** 开始，正 `q` 沿该面
    /// **外法向**。
    ///
    /// ## 面编号（`tet4`，4 个面；面 `i` 的对顶点是结点 `i`）
    ///
    /// `n0..n3` 是**单元结点数组的下标**（0 基）：
    ///
    /// | face | 对顶点 | 结点（下标） | 外法向 |
    /// |---|---|---|---|
    /// | 1 | n0 | `n1, n2, n3` | 背离 n0 |
    /// | 2 | n1 | `n0, n3, n2` | 背离 n1 |
    /// | 3 | n2 | `n0, n1, n3` | 背离 n2 |
    /// | 4 | n3 | `n0, n2, n1` | 背离 n3 |
    ///
    /// 常应变四面体的面是平面三角形：等效结点荷载 `= q·A/3` 每结点沿外法向，
    /// 合力 `= q·A`。退化面（零面积）→ `DEGENERATE_ELEMENT`；重复调用**覆盖**。
    #[wasm_bindgen(js_name = setTet4FacePressure)]
    pub fn set_tet4_face_pressure(
        &mut self,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_face_pressure_impl("setTet4FacePressure", id, face, q)
    }

    /// 设置**实体单元（hex8 / tet4）的均匀温度荷载**（P5.2）：`Δt = dtUniform`（K）
    /// 与线膨胀系数 `alpha`（1/K）。**只支持均匀升温**（实体没有唯一的温度梯度
    /// 方向 / 截面高度）。
    ///
    /// ## 物理语义（与 `setElementTemperature` 完全一致）
    ///
    /// 温度是**约束应变（初应变）**而不是外力：自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`，
    /// 等效结点荷载 `f = ∫ Bᵀ·D·ε0 dV`。
    ///
    /// * **自由膨胀**：内力 / 应力为 0（`solidStresses` 已扣掉 `ε0`）；
    /// * **全约束**：`σxx = σyy = σzz = −E·α·Δt/(1−2ν)`（三向应力状态）；
    /// * **单轴约束**（只固定一个方向）：`σ = −E·α·Δt`（单轴应力）。
    ///
    /// 与 [`Self::set_element_temperature`] 的差别只是**没有 `dtGradient` 参数**：
    /// 实体不支持梯度；若走 `setElementTemperature(id, Δt, ΔT_g≠0, α)` 会显式报
    /// `INVALID_MODEL`（点名单元与"只支持均匀升温"），绝不静默忽略梯度。
    ///
    /// 重复调用**覆盖**此前的温度状态（含 `alpha`）。错误：单元不存在 →
    /// `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；单元类型不支持温度
    /// （`hex8_tl` / 框架以外的单元…）→ `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setSolidTemperature)]
    pub fn set_solid_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !dt_uniform.is_finite() || !alpha.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setSolidTemperature: dtUniform = {dt_uniform},                  alpha = {alpha} 必须都是有限值"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] setSolidTemperature: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_temperature(id, dt_uniform, 0.0, alpha)
            .map_err(to_js_error)
    }

    /// 设置单元的**均匀初始（无应力）应变** `ε0`（无量纲），即**预应力**。
    ///
    /// 语义与温度荷载的均匀分量力学等价（`ε0 ↔ α·Δt`），但**不经过线膨胀
    /// 系数**：`α` 可以保持 0，因此"预应力工况"与"温度工况"在模型层可区分，
    /// 且量纲正确（应变无量纲，不是温度）。两者可**共存**，等效节点荷载相加。
    ///
    /// * `id` —— 单元号（`addFrame2D` / `addFrame3D` / `addTruss` / `addCable`
    ///   的第一个参数）；
    /// * `eps0` —— 无应力应变（无量纲）。`ε0 < 0` = **预张**（无应力长度更短，
    ///   轴力 `N > 0`）；`ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    ///
    /// 只支持**沿杆长常数**的均匀初始应变（梯度是曲率，不属于初应变）。
    /// 内核按单元类型分派（Frame2D / Frame3D / Truss / Cable 支持；其它单元
    /// 显式报 `NOT_IMPLEMENTED`，不静默忽略）。重复调用**覆盖**。
    ///
    /// **膜/壳的面内初应变不要用本方法**：它需要三个分量 `(εx0, εy0, γxy0)`，
    /// 请用 [`Self::set_element_initial_strain_2d`]（JS
    /// `setElementInitialStrain2D`）。对膜/壳调用本方法会返回
    /// `NOT_IMPLEMENTED`，错误消息点名 `setElementInitialStrain2D`。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；
    /// 单元类型不支持 → `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setElementInitialStrain)]
    pub fn set_element_initial_strain(
        &mut self,
        id: u32,
        eps0: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !eps0.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setElementInitialStrain: eps0 必须是有限值，实际 {eps0}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setElementInitialStrain: 未知单元 {id}"
                ))
            })?;
        el.set_initial_strain(eps0).map_err(to_js_error)
    }

    /// 设置膜/壳单元的**面内（膜）初始（无应力）应变** `(εx0, εy0, γxy0)`，
    /// 即"面应变荷载"/面内预应力。
    ///
    /// 三个分量都是**单元局部坐标**下的量（`e1`/`e2` 约定见 `addShell4` /
    /// `addMembrane4` 的局部系说明），无量纲；`γxy0` 是**工程剪应变**。`ε0`
    /// 是无应力应变：机械应变 = 总应变 − 温度自由应变 − `ε0`，等效节点荷载
    /// 按 `∫ Bmᵀ·Dm·ε0 dA` 组装（与温度荷载同一套积分/局部→全局变换）。
    /// 因此**自由**膜/壳只产生 `u = ε0·x` 型一致应变、应力为零；**受约束**
    /// 时才有内力。与温度荷载**独立累加**（`α` 可保持 0，预应力工况可与温度
    /// 工况区分）。
    ///
    /// 支持：`addShell4` / `addShell3`（完整壳）与 `addMembrane4` /
    /// `addMembrane3`（纯膜）。`addPlate4` / `addPlate3`（纯弯，没有膜自由度）
    /// 显式报 `INVALID_MODEL` 并说明原因。重复调用**覆盖**此前的 `ε0`。
    ///
    /// 错误：参数非有限 → `INVALID_MODEL`；单元不存在 → `UNKNOWN_ELEMENT`；
    /// 单元类型不支持（纯板 / 框架 / 实体等）→ `INVALID_MODEL` 或
    /// `NOT_IMPLEMENTED`（消息说明原因）。
    #[wasm_bindgen(js_name = setElementInitialStrain2D)]
    pub fn set_element_initial_strain_2d(
        &mut self,
        id: u32,
        ex: f64,
        ey: f64,
        gxy: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setElementInitialStrain2D: 面内初始应变必须是有限值\
                 （无量纲），实际 ex = {ex}, ey = {ey}, gxy = {gxy}"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] setElementInitialStrain2D: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_initial_strain_2d(id, ex, ey, gxy)
            .map_err(to_js_error)
    }

    /// [`Self::set_element_initial_strain`] 的**桁架/索专用别名**（语义完全相同）。
    ///
    /// 提供它是为了让建模层按单元类型写出自解释的调用（预应力筋/索的初应变）；
    /// 内核仍按单元类型分派，不会因为别名而放宽校验。
    #[wasm_bindgen(js_name = addTrussStrain)]
    pub fn add_truss_strain(&mut self, id: u32, eps0: f64) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_initial_strain(id, eps0)
    }

    /// 设置**壳 / 膜单元的面内（膜）均布牵引** `(q1, q2)`（N/m²）。
    ///
    /// 支持 `addShell4` / `addShell4Corotational` / `addShell3` /
    /// `addShell3Corotational`（完整壳）、`addMembrane4` / `addMembrane3` 等带膜
    /// 刚度的单元；纯板（`addPlate4` / `addPlate3` 及共旋版）显式拒绝。
    ///
    /// 与 [`Self::add_shell4`] 的法向压力 `pressure` **相互独立**：两者可同时
    /// 存在，一致节点力相加；膜荷载只影响**面内（膜）**变形，压力只影响面外
    /// （板弯曲）。重复调用**覆盖**此前的膜荷载（含 `(0,0)` ⇒ 等价于清除）。
    ///
    /// ## 方向约定（`q1/q2` 到底沿哪里）
    ///
    /// * `q1` 沿局部 **`e1`**：节点 **1→2** 边的方向；
    /// * `q2` 沿局部 **`e2` = `e3 × e1`**，其中 `e3` 是节点 1→2→3→4（三角壳
    ///   1→2→3）右手定则的法向（与 `pressure` 同一个 `e3`）；
    /// * **正值沿该局部轴正向**。分量是**局部轴**下的量，不是全局 X/Y：
    ///   斜板/墙要用全局方向时，调用方先投影到该单元的 `(e1, e2)`：
    ///   `q1 = p_vec·e1`、`q2 = p_vec·e2`（`p_vec` 为单位面积牵引向量）。
    ///
    /// 注意：交换节点顺序（法向反号）时 `e2 = e3×e1` 也反号，因此 `q1` 的物理
    /// 方向不变、`q2` 反号——面内荷载**不随法向翻转**，这与压力不同。
    ///
    /// ## 一致节点力
    ///
    /// 4 节点双线性形函数下 `f_i = ∫ N_i·(q1 e1 + q2 e2) dA`；平面矩形退化为
    /// `f_i = (A/4)(q1 e1 + q2 e2)`，一般四边形用 2×2 Gauss，翘曲单元用**投影
    /// 面积**；三角壳（3 节点 CST）退化为 `f_i = (A/3)(q1 e1 + q2 e2)`。
    ///
    /// 错误：
    /// * 参数非有限 → `INVALID_MODEL`（不把可疑数值带进单元状态）；
    /// * 单元不存在 → `UNKNOWN_ELEMENT`；
    /// * 单元不支持膜荷载（纯板 / 框架 / 实体等）→ `INVALID_MODEL` / `NOT_IMPLEMENTED`
    ///   （不静默忽略）。
    #[wasm_bindgen(js_name = setShellMembraneLoad)]
    pub fn set_shell_membrane_load(
        &mut self,
        id: u32,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        // 参数边界先于定位：与 setFrameSectionDepth 一致，任何单元类型下
        // 非有限值都先报 INVALID_MODEL。
        if !q1.is_finite() || !q2.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setShellMembraneLoad: 面内牵引必须是有限值（N/m²），\
                 实际 q1 = {q1}, q2 = {q2}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setShellMembraneLoad: 未知单元 {id}"
                ))
            })?;
        // 不支持膜荷载的单元由各自的 Element 实现显式报错。
        el.set_membrane_load(q1, q2).map_err(to_js_error)
    }

    /// 设置 **`addFrame3D` 单元的截面高度** `h`（米），用于温度梯度换算
    /// `κ0 = α·ΔTg/h`。
    ///
    /// ## 为什么需要它
    ///
    /// [`Self::set_element_temperature`] 的 `dtGradient` 要变成曲率
    /// `κ0 = α·ΔT_g/h`，就必须知道**沿局部 z 的截面高度** `h`。不调用本方法时
    /// 内核按**矩形等效** `h = sqrt(12·Iy/A)` 反算——这对矩形截面**精确**，
    /// 但对 H 型钢 / 箱形 / 圆管等截面偏大或偏小（`I/A` 不反映真实外轮廓高度），
    /// 温度弯矩会按 `h_real/h_eq` 的比例错。
    ///
    /// 给出**真实外轮廓高度**后，温度结果不再需要补偿：
    ///
    /// ```text
    ///   旧（无此 API）：ΔTg_kernel = ΔTg_真实 · h_eq / h_真实   ← 下游补丁
    ///   新（本 API）  ：setFrameSectionDepth(id, h_真实) + ΔTg_真实
    /// ```
    ///
    /// 两者数学等价（`κ0` 相同），但**只有后者是物理输入**；新代码请直接用本入口，
    /// **不要**再缩放 `ΔTg`。
    ///
    /// ## 参数与边界
    ///
    /// * `id` —— `addFrame3D` 的单元号；
    /// * `depth` —— 截面高度 `h`（m），必须**正的有限值**：`≤ 0` / `NaN` /
    ///   `±Infinity` → `INVALID_MODEL`（不给出可疑数值）。
    ///
    /// 只对 **`addFrame3D`** 有效（单元级状态，重复调用覆盖）：
    /// * 对 `addShell4` 调用 → `NOT_IMPLEMENTED`：壳的温度梯度沿**板厚**，
    ///   板厚已在 `addShell4` 的参数里给出，不需要也不应该走这个入口；
    /// * 对 `addTruss` / `addFrame2D` / 其它单元调用 → `NOT_IMPLEMENTED`（同一入口
    ///   只有 `Frame3D` 的"沿局部 z 的弯曲温度梯度"需要 `h`）；
    /// * 未知单元 → `UNKNOWN_ELEMENT`。
    ///
    /// 语义与内核 builder `Frame3D::with_section_depth` **完全相同**；本方法只写
    /// 单元状态，**不改**温度实现，因此对 `dtGradient = 0` 的模型结果无影响。
    #[wasm_bindgen(js_name = setFrameSectionDepth)]
    pub fn set_frame_section_depth(
        &mut self,
        id: u32,
        depth: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        // 参数边界先于定位：不把可疑数值带进单元状态（对任何单元类型一致）
        if !depth.is_finite() || depth <= 0.0 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setFrameSectionDepth: 截面高度必须是正的有限值（米），\
                 实际 {depth}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setFrameSectionDepth: 未知单元 {id}"
                ))
            })?;
        // 非 Frame3D 单元由 Element 的默认实现显式报 NOT_IMPLEMENTED（含壳/桁架说明）
        el.set_section_depth(depth).map_err(to_js_error)
    }

    /// 设置 **`addFrame3D` 单元的正交解耦剪切模量** `(G_y, G_z, G_torsion)`（Pa）。
    ///
    /// 分别控制局部 `v(y)` 向弯曲剪变形、局部 `w(z)` 向弯曲剪变形与绕 `u` 轴扭转刚度。
    #[wasm_bindgen(js_name = setFrame3DOrthoShear)]
    pub fn set_frame3d_ortho_shear(
        &mut self,
        id: u32,
        g_y: f64,
        g_z: f64,
        g_torsion: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self.find_element_mut("setFrame3DOrthoShear", id)?;
        el.set_frame_ortho_shear(g_y, g_z, g_torsion)
            .map_err(to_js_error)
    }

    /// 显式覆盖 **`addFrame3D` / `addFrame3DCorotational` 的独立剪切模量** `G`（Pa）。
    #[wasm_bindgen(js_name = setElementShearModulus)]
    pub fn set_element_shear_modulus(
        &mut self,
        id: u32,
        g: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self.find_element_mut("setElementShearModulus", id)?;
        el.set_shear_modulus(g).map_err(to_js_error)
    }

    /// 为二维实体/壳/板/膜/张拉膜单元设置**正交各向异性材料 `Orthotropic2D`**。
    ///
    /// * `matAngleRad` —— 材料主轴 1 相对单元局部 `e1`（2D 实体为全局 `+X`）的逆时针旋转角（弧度）；
    /// * 可选面外参数 `(e3, nu13, nu23)`：用于 `PlaneKind::Strain`（平面应变）；给出其中任意一项时必须三项齐全；
    /// * 可选热膨胀 `(alpha1, alpha2)`（1/K）；
    /// * 可选横向剪切 `(g13, g23)`（Pa，仅 `Shell4`/`Plate4`/对应共旋单元支持，须成对给出）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = setElementOrthotropic2D)]
    pub fn set_element_orthotropic_2d(
        &mut self,
        id: u32,
        e1: f64,
        e2: f64,
        nu12: f64,
        g12: f64,
        mat_angle_rad: f64,
        e3: Option<f64>,
        nu13: Option<f64>,
        nu23: Option<f64>,
        alpha1: Option<f64>,
        alpha2: Option<f64>,
        g13: Option<f64>,
        g23: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let mut ortho = Orthotropic2D::new(e1, e2, nu12, g12);
        match (e3, nu13, nu23) {
            (Some(v_e3), Some(v_nu13), Some(v_nu23)) => {
                ortho = ortho.with_out_of_plane(v_e3, v_nu13, v_nu23);
            }
            (None, None, None) => {}
            _ => {
                return Err(wasm_bindgen::JsError::new(
                    "[INVALID_MODEL] setElementOrthotropic2D: 面外参数 e3 / nu13 / nu23 必须同时给出或同时省略",
                ));
            }
        }
        if alpha1.is_some() || alpha2.is_some() {
            ortho = ortho.with_thermal(alpha1.unwrap_or(0.0), alpha2.unwrap_or(0.0));
        }
        let transverse_shear = match (g13, g23) {
            (Some(v13), Some(v23)) => Some((v13, v23)),
            (None, None) => None,
            _ => {
                return Err(wasm_bindgen::JsError::new(
                    "[INVALID_MODEL] setElementOrthotropic2D: 横向剪切模量 g13 / g23 必须同时给出或同时省略",
                ));
            }
        };
        let el = self.find_element_mut("setElementOrthotropic2D", id)?;
        el.set_orthotropic_2d(ortho, mat_angle_rad, transverse_shear)
            .map_err(to_js_error)
    }

    /// 为三维实体单元（`addHex8` / `addTet4` / `addHex8TL`）设置**正交各向异性材料 `Orthotropic3D`**。
    ///
    /// * `localAngles` —— 可选 SAP2000 欧拉角 `[A, B, C]`（长度 3，弧度，绕 `Z → Y′ → X″`）；
    /// * `matAxes` —— 可选显式右手单位正交材料基 `[e1x,e1y,e1z, e2x,e2y,e2z, e3x,e3y,e3z]`（长度 9）；
    /// * 可选热膨胀 `(alpha1, alpha2, alpha3)`（1/K）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = setElementOrthotropic3D)]
    pub fn set_element_orthotropic_3d(
        &mut self,
        id: u32,
        e1: f64,
        e2: f64,
        e3: f64,
        nu12: f64,
        nu23: f64,
        nu13: f64,
        g12: f64,
        g23: f64,
        g13: f64,
        local_angles: Option<Vec<f64>>,
        mat_axes: Option<Vec<f64>>,
        alpha1: Option<f64>,
        alpha2: Option<f64>,
        alpha3: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let mut ortho = Orthotropic3D::new(e1, e2, e3, nu12, nu23, nu13, g12, g23, g13);
        if alpha1.is_some() || alpha2.is_some() || alpha3.is_some() {
            ortho = ortho.with_thermal(
                alpha1.unwrap_or(0.0),
                alpha2.unwrap_or(0.0),
                alpha3.unwrap_or(0.0),
            );
        }
        let parsed_angles = match local_angles {
            Some(v) => {
                if v.len() != 3 {
                    return Err(wasm_bindgen::JsError::new(&format!(
                        "[INVALID_MODEL] setElementOrthotropic3D: localAngles 长度必须为 3，实际 {}",
                        v.len()
                    )));
                }
                Some([v[0], v[1], v[2]])
            }
            None => None,
        };
        let parsed_axes = match mat_axes {
            Some(v) => {
                if v.len() != 9 {
                    return Err(wasm_bindgen::JsError::new(&format!(
                        "[INVALID_MODEL] setElementOrthotropic3D: matAxes 长度必须为 9，实际 {}",
                        v.len()
                    )));
                }
                Some([[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
            }
            None => None,
        };
        let el = self.find_element_mut("setElementOrthotropic3D", id)?;
        el.set_orthotropic_3d(ortho, parsed_angles, parsed_axes)
            .map_err(to_js_error)
    }

    fn find_element_mut(
        &mut self,
        api: &str,
        id: u32,
    ) -> Result<&mut Box<dyn fem_core::element::Element>, wasm_bindgen::JsError> {
        self.inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!("[UNKNOWN_ELEMENT] {api}: 未知单元 {id}"))
            })
    }

    /// 总自由度数。
    #[wasm_bindgen(getter, js_name = nDofs)]
    pub fn n_dofs(&self) -> u32 {
        self.inner.n_dofs() as u32
    }

    /// 添加**时程荷载模式**（瞬态分析用）。
    ///
    /// `kind`：`"const"`（a=值）｜`"linear"`（a=初值, b=斜率）｜`"trig"`（a=幅值, b=周期, c=相位）
    #[wasm_bindgen(js_name = addPattern)]
    pub fn add_pattern(
        &mut self,
        node: u32,
        comp: u32,
        kind: &str,
        a: f64,
        b: f64,
        c: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = closed_form_series(kind, a, b, c)?;
        self.patterns.push(LoadPattern {
            node,
            comp: comp as usize,
            series,
        });
        Ok(())
    }

    /// 添加**表格波形**的节点力时程模式（真实地震记录 / 任意离散波形）。
    ///
    /// * `times` —— 时间点（s），**严格递增**；
    /// * `values` —— 对应幅值（与 `times` 等长）。
    ///
    /// 校验在 Rust 侧（失败抛 `INVALID_OPTIONS`）：长度相等、至少 2 点、
    /// ≤ 10000 点（超出请先重采样）、时间严格递增、全部有限。
    /// 求值用**线性插值**；`t` 在 `[times[0], times[last]]` 外取**端点值**（不外推）。
    ///
    /// ```js
    /// // 例：0.02 s 采样的加速度记录
    /// m.addPatternTable(2, 0, times, values); // 节点 2、UX 方向
    /// m.solveTransient(0.01, 2000, 0.0, 0.0);
    /// ```
    #[wasm_bindgen(js_name = addPatternTable)]
    pub fn add_pattern_table(
        &mut self,
        node: u32,
        comp: u32,
        times: &[f64],
        values: &[f64],
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = TimeSeries::table(times.to_vec(), values.to_vec()).map_err(to_js_error)?;
        self.patterns.push(LoadPattern {
            node,
            comp: comp as usize,
            series,
        });
        Ok(())
    }

    /// 设置**地面运动**（基底加速度，一致激励）。每个时间步的荷载：
    ///
    /// ```text
    /// f_eff(t) = f_nodal(t) − M·r·a_g(t)      r = comp 方向平动自由度 = 1
    /// ```
    ///
    /// * `comp` —— 0=UX、1=UY、2=UZ（只支持平动；转动方向抛 `INVALID_OPTIONS`）；
    /// * `kind` —— 闭式波形，口径同 [`Self::add_pattern`]：
    ///   `"const"`（a=值）｜`"linear"`（a=初值, b=斜率）｜`"trig"`（a=幅值, b=周期, c=相位）。
    ///
    /// 与节点力时程（`addPattern` / `addPatternTable`）**同时生效**。
    /// 需要质量矩阵：模型必须由材料密度或 `addNodalMass` 给出质量，否则
    /// `solveTransient` 抛 `INVALID_MODEL`（不会当 0 静默计算）。
    #[wasm_bindgen(js_name = setGroundMotion)]
    pub fn set_ground_motion(
        &mut self,
        comp: u32,
        kind: &str,
        a: f64,
        b: f64,
        c: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = closed_form_series(kind, a, b, c)?;
        self.ground_motion = Some(GroundMotion::new(comp as usize, series).map_err(to_js_error)?);
        Ok(())
    }

    /// 设置**表格波形**的地面运动（真实地震加速度记录）。
    ///
    /// `comp` 口径同 [`Self::set_ground_motion`]；`times` / `values` 口径同
    /// [`Self::add_pattern_table`]（线性插值、端点钳位、Rust 侧校验 + 上限 10000 点）。
    #[wasm_bindgen(js_name = setGroundMotionTable)]
    pub fn set_ground_motion_table(
        &mut self,
        comp: u32,
        times: &[f64],
        values: &[f64],
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = TimeSeries::table(times.to_vec(), values.to_vec()).map_err(to_js_error)?;
        self.ground_motion = Some(GroundMotion::new(comp as usize, series).map_err(to_js_error)?);
        Ok(())
    }

    /// 清除地面运动（回到 `ground_motion = None`，结果与旧实现逐位一致）。
    #[wasm_bindgen(js_name = clearGroundMotion)]
    pub fn clear_ground_motion(&mut self) {
        self.ground_motion = None;
    }

    /// **线性特征值屈曲分析**：在当前 `loads`（参考工况）的应力状态上求解
    /// `(K + λK_g)φ = 0`，返回屈曲因子（临界荷载 = 因子 × 参考荷载）。
    #[wasm_bindgen(js_name = solveBuckling)]
    pub fn solve_buckling_js(
        &self,
        num_modes: u32,
    ) -> Result<BucklingResultJs, wasm_bindgen::JsError> {
        let opts = BucklingOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        let r = solve_buckling(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let modes = js_sys::Array::new();
        for m in &r.modes {
            modes.push(&Float64Array::from(&m[..]));
        }
        Ok(BucklingResultJs {
            factors: Float64Array::from(&r.factors[..]),
            modes,
            iterations: r.iterations as u32,
            converged: r.converged,
        })
    }

    /// **瞬态动力分析**（Newmark-β 平均加速度法 + Rayleigh 阻尼）。
    ///
    /// ⚠️ 本路径是**线性**的：刚度 `K` 只在 `t = 0` 装配一次。**不能**用于
    /// 弹塑性时程——`addFrame3DPlastic` 单元的质量为零、刚度随塑性状态变化，
    /// 放进时会按常刚度处理（滞回耗能被静默丢弃）。抗震滞回请改用位移控制的
    /// 增量静力 [`Self::solve_nonlinear_incremental`]。
    #[wasm_bindgen(js_name = solveTransient)]
    pub fn solve_transient_js(
        &self,
        dt: f64,
        steps: u32,
        rayleigh_mass: f64,
        rayleigh_stiffness: f64,
    ) -> Result<TransientResultJs, wasm_bindgen::JsError> {
        let opts = TransientOptions {
            dt,
            steps: steps as usize,
            rayleigh_mass,
            rayleigh_stiffness,
            ground_motion: self.ground_motion.clone(),
            ..Default::default()
        };
        let r = solve_transient(&self.inner, &self.patterns, &opts).map_err(to_js_error)?;
        let to_arr = |h: &Vec<Vec<f64>>| {
            let arr = js_sys::Array::new();
            for v in h {
                arr.push(&Float64Array::from(&v[..]));
            }
            arr
        };
        Ok(TransientResultJs {
            time: Float64Array::from(&r.time[..]),
            displacements: to_arr(&r.displacements),
            velocities: to_arr(&r.velocities),
            accelerations: to_arr(&r.accelerations),
            spring_forces: to_arr(&r.spring_forces),
            energy: Float64Array::from(&r.energy[..]),
            link_forces: js_sys::Array::new(),
            link_element_ids: Uint32Array::new_with_length(0),
            link_kinds: js_sys::Array::new(),
            cutbacks: 0,
            alpha: None,
            // 线性时程不做路径内变量演化，没有逐步状态快照；CSR offsets 均以 0 哨兵起头。
            step_state_values: Float64Array::new_with_length(0),
            step_state_frame_offsets: Uint32Array::from(&[0u32][..]),
            step_state_element_ids: Uint32Array::new_with_length(0),
            step_state_value_offsets: Uint32Array::from(&[0u32][..]),
        })
    }

    /// **非线性瞬态动力分析**（HHT-α + Newton–Raphson，时间子步二分）。
    ///
    /// 参数：`dt`、`steps`、Rayleigh 质量/刚度系数、`alpha`（HHT-α，缺省
    /// -0.05；`alpha=0` 退化为梯形 Newmark）、`maxIter`、`tolerance`。
    /// 荷载复用 `addPattern*` / `setGroundMotion*`；模型含非线性 Link 时
    /// 必须走本入口（线性 `solveTransient` 不会调用本构）。
    ///
    /// 返回结构与 `solveTransient` 兼容，`linkForces` 追加每步 Link 的
    /// 12 个局部端力 + 6 个局部相对变形（展平，每个 Link 18 个值）。
    #[wasm_bindgen(js_name = solveNonlinearTransient)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_nonlinear_transient_js(
        &self,
        dt: f64,
        steps: u32,
        rayleigh_mass: f64,
        rayleigh_stiffness: f64,
        alpha: f64,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<TransientResultJs, wasm_bindgen::JsError> {
        let opts = NonlinearTransientOptions {
            dt,
            steps: steps as usize,
            rayleigh_mass,
            rayleigh_stiffness,
            alpha,
            max_iter: max_iter as usize,
            tolerance,
            ground_motion: self.ground_motion.clone(),
            ..Default::default()
        };
        let r =
            solve_nonlinear_transient(&self.inner, &self.patterns, &opts).map_err(to_js_error)?;
        let to_arr = |h: &Vec<Vec<f64>>| {
            let arr = js_sys::Array::new();
            for v in h {
                arr.push(&Float64Array::from(&v[..]));
            }
            arr
        };
        let link_kinds = js_sys::Array::new();
        for kind in &r.link_kinds {
            link_kinds.push(&JsValue::from_str(kind));
        }
        let step_states = crate::results::pack_step_states(&r.step_states);
        Ok(TransientResultJs {
            time: Float64Array::from(&r.time[..]),
            displacements: to_arr(&r.displacements),
            velocities: to_arr(&r.velocities),
            accelerations: to_arr(&r.accelerations),
            spring_forces: to_arr(&r.spring_forces),
            energy: Float64Array::from(&r.energy[..]),
            link_forces: to_arr(&r.link_forces),
            link_element_ids: Uint32Array::from(&r.link_element_ids[..]),
            link_kinds,
            cutbacks: r.cutbacks as u32,
            alpha: Some(r.alpha),
            step_state_values: Float64Array::from(&step_states.values[..]),
            step_state_frame_offsets: Uint32Array::from(&step_states.frame_offsets[..]),
            step_state_element_ids: Uint32Array::from(&step_states.element_ids[..]),
            step_state_value_offsets: Uint32Array::from(&step_states.value_offsets[..]),
        })
    }

    /// **稳态谐波（频域）求解**：对 `frequencies`（Hz）求
    /// `(K(ω)−ω²M+iωC(ω))U = F(ω)` 的复位移/速度/加速度幅值。
    ///
    /// `optionsJson` 形如 `{ "rayleighMass":0, "rayleighStiffness":0 }`
    /// （可省略 / 空字符串）。荷载使用 `loads`（同相位实幅值）与
    /// `addPattern*`（`Constant` 各频率同相位；`Trig` 仅在其自振频率处生效）、
    /// `setGroundMotion*`（基底加速度复幅值）。返回各频率的实部/虚部、幅值与
    /// 相位。
    #[wasm_bindgen(js_name = solveSteadyState)]
    pub fn solve_steady_state_js(
        &self,
        frequencies: &[f64],
        options_json: &str,
    ) -> Result<SteadyStateResultJs, wasm_bindgen::JsError> {
        let mut opts = SteadyStateOptions::default();
        if !options_json.trim().is_empty() {
            let v: serde_json::Value = serde_json::from_str(options_json).map_err(|e| {
                to_js_error(fem_core::FemError::InvalidOptions(format!(
                    "稳态谐波 optionsJson 解析失败：{e}"
                )))
            })?;
            let obj = v.as_object().ok_or_else(|| {
                to_js_error(fem_core::FemError::InvalidOptions(
                    "稳态谐波 optionsJson 必须是 JSON 对象".into(),
                ))
            })?;
            for (k, val) in obj {
                match k.as_str() {
                    "rayleighMass" => {
                        opts.rayleigh_mass = val.as_f64().ok_or_else(|| {
                            to_js_error(fem_core::FemError::InvalidOptions(
                                "rayleighMass 必须为数字".into(),
                            ))
                        })?;
                    }
                    "rayleighStiffness" => {
                        opts.rayleigh_stiffness = val.as_f64().ok_or_else(|| {
                            to_js_error(fem_core::FemError::InvalidOptions(
                                "rayleighStiffness 必须为数字".into(),
                            ))
                        })?;
                    }
                    other => {
                        return Err(to_js_error(fem_core::FemError::InvalidOptions(format!(
                            "稳态谐波 optionsJson 包含未知字段 '{other}'（仅支持 rayleighMass / rayleighStiffness）"
                        ))));
                    }
                }
            }
        }
        let r = solve_steady_state(
            &self.inner,
            &self.loads,
            &self.patterns,
            self.ground_motion.as_ref(),
            frequencies,
            &opts,
        )
        .map_err(to_js_error)?;
        let to_arr = |h: &Vec<Vec<f64>>| {
            let arr = js_sys::Array::new();
            for v in h {
                arr.push(&Float64Array::from(&v[..]));
            }
            arr
        };
        let mut freq = Vec::with_capacity(r.points.len());
        let mut dr = Vec::with_capacity(r.points.len());
        let mut di = Vec::with_capacity(r.points.len());
        let mut vr = Vec::with_capacity(r.points.len());
        let mut vi = Vec::with_capacity(r.points.len());
        let mut ar = Vec::with_capacity(r.points.len());
        let mut ai = Vec::with_capacity(r.points.len());
        let mut amp = Vec::with_capacity(r.points.len());
        let mut ph = Vec::with_capacity(r.points.len());
        for p in r.points {
            freq.push(p.frequency);
            dr.push(p.displacement_real);
            di.push(p.displacement_imag);
            vr.push(p.velocity_real);
            vi.push(p.velocity_imag);
            ar.push(p.acceleration_real);
            ai.push(p.acceleration_imag);
            amp.push(p.displacement_amplitude);
            ph.push(p.displacement_phase);
        }
        Ok(SteadyStateResultJs {
            frequencies: Float64Array::from(&freq[..]),
            displacements: to_arr(&dr),
            displacements_imag: to_arr(&di),
            velocities: to_arr(&vr),
            velocities_imag: to_arr(&vi),
            accelerations: to_arr(&ar),
            accelerations_imag: to_arr(&ai),
            displacement_amplitude: to_arr(&amp),
            displacement_phase: to_arr(&ph),
        })
    }

    /// **模态分析**：返回前 `num_modes` 阶自振频率与振型。
    ///
    /// 质量来自材料密度（自重）与 `addNodalMass` 指定的节点集中质量。
    ///
    /// 同时返回参与系数 / 有效模态质量（[`ModalResultJs::participation`]）：
    /// * `factors` —— 每阶每方向参与系数，展平 `[mode][dir]`（`dir: 0=X,1=Y,2=Z`）；
    /// * `effectiveMass` —— 有效模态质量（kg），布局同上；
    /// * `cumulativeRatio` —— 各方向累计质量参与比（长度 3，当前阶数下的最终值）；
    /// * `cumulativeRatios` —— **逐阶**累计质量参与比（`[mode][dir]`），
    ///   用于判断“取多少阶够”（工程上通常要求 ≥ 0.9）；
    /// * `totalMass` —— 各方向总质量（自由自由度，长度 3）。
    ///
    /// 请求阶数超过有质量自由度数时只返回 `rank(M)` 阶（其余为无限频率）。
    ///
    /// 本入口**不**恢复逐模端力 / 反力（保持既有结果与开销）；需要时用
    /// [`Self::solve_modal_with_forces_js`]（JS 名 `solveModalWithForces`）。
    #[wasm_bindgen(js_name = solveModal)]
    pub fn solve_modal_js(&self, num_modes: u32) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = ModalOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        let r = solve_modal(&self.inner, &opts).map_err(to_js_error)?;
        Ok(modal_result_to_js(&r, None))
    }

    /// **模态分析 + 逐模端力 / 支座反力恢复**（ADR-0075 决策 3）。
    ///
    /// 返回与 [`Self::solve_modal_js`] 完全相同的模态字段（频率 / 振型 / 参与系数），
    /// 额外在 `modeForces` 上给出**逐模态**（未做 SRSS / CQC / ABS 组合）的：
    ///
    /// * `modeElementForces` —— 逐模单元局部端力，CSR 布局与 `solveStatic()` 的
    ///   `elementForces` 一致（`elementIds` / `elementForceOffsets` 同口径），
    ///   另加 `modeElementForceOffsets` 按模态切分；
    /// * `modeReactions` —— 逐模支座反力（`模态数 × nDofs` 展平），只对
    ///   `reactionDofs` 中的显式约束自由度有效；
    /// * `omitted` —— 显式未提供的量（壳/实体应力、von Mises、弹簧支座反力等），
    ///   以及因体积上限整表省略的说明；**不会补零冒充完整结果**。
    ///
    /// 逐模端力是 `K_t(u_ref)·φ_j` 的**线性化增量**（不含自重 / 参考构形静力
    /// 内力），按 `q_j = Γ_j·S_a(T_j)/ω_j²` 缩放后才得到物理响应。谱组合与方向
    /// 组合在 TS 侧完成，内核不做。
    ///
    /// 单位 / 符号与 `solveStatic().elementForces` 相同；2D/3D 框架（含共旋
    /// 梁柱/共旋桁架）为局部坐标（共旋单元是目标构形局部系），线性桁架 / 索 /
    /// 壳 / 实体为全局节点分量（与静力结果 `bases` 同口径）。
    /// 单张表（端力或反力）超过内核默认上限（20,000,000 个标量，B-08 后）
    /// 时整表省略并说明原因，模态位移结果仍完整返回。
    #[wasm_bindgen(js_name = solveModalWithForces)]
    pub fn solve_modal_with_forces_js(
        &self,
        num_modes: u32,
    ) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = ModalOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        // F-05：与 solve_modal 共用同一次悬链线预加载参考构形，避免二次预加载
        // 在 `CatenaryCable + 塑性单元` 模型上污染塑性状态。
        let (r, forces) = solve_modal_with_forces(&self.inner, &opts).map_err(to_js_error)?;
        Ok(modal_result_to_js(&r, Some(&forces)))
    }

    /// **可配置收敛参数的模态分析**（B-06）。
    ///
    /// 语义与 [`Self::solve_modal_js`] 完全相同，只是显式接收子空间迭代的
    /// `tolerance`（特征值相对容差，正的有限数）、`maxIter`（≥ 1）与
    /// `subspaceExtra`（≥ 0）：调用方可以放宽默认的 `1e-10` 容差，
    /// 让密集模态的大模型在可接受时间内收敛。
    ///
    /// 与既有 `solveModal(numModes)` 的关系：本入口**不改变** `solveModal`
    /// 的默认行为（后者仍用内核 `ModalOptions::default()`）。需要自定义
    /// 参数时才走本入口；参数非法（容差非正 / 非有限、`maxIter < 1`）
    /// 显式报错，不静默退回默认值。
    #[wasm_bindgen(js_name = solveModalWithOptions)]
    pub fn solve_modal_with_options_js(
        &self,
        num_modes: f64,
        tolerance: f64,
        max_iter: f64,
        subspace_extra: f64,
    ) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = modal_options_with(num_modes, tolerance, max_iter, subspace_extra)?;
        let r = solve_modal(&self.inner, &opts).map_err(to_js_error)?;
        Ok(modal_result_to_js(&r, None))
    }

    /// **可配置收敛参数 + 逐模端力 / 反力**（B-06）。
    ///
    /// 与 [`Self::solve_modal_with_options_js`] 同一组参数；逐模端力语义与
    /// [`Self::solve_modal_with_forces_js`] 完全相同（ADR-0075 决策 3）。
    /// 两者共用同一次悬链线预加载参考构形，避免二次预加载污染塑性状态。
    #[wasm_bindgen(js_name = solveModalWithForcesWithOptions)]
    pub fn solve_modal_with_forces_with_options_js(
        &self,
        num_modes: f64,
        tolerance: f64,
        max_iter: f64,
        subspace_extra: f64,
    ) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = modal_options_with(num_modes, tolerance, max_iter, subspace_extra)?;
        let (r, forces) = solve_modal_with_forces(&self.inner, &opts).map_err(to_js_error)?;
        Ok(modal_result_to_js(&r, Some(&forces)))
    }

    /// 添加**节点集中质量**（动力/模态分析用）。
    #[wasm_bindgen(js_name = addNodalMass)]
    pub fn add_nodal_mass(
        &mut self,
        node: u32,
        comp: u32,
        mass: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_nodal_mass(node, comp as usize, mass)
            .map_err(to_js_error)
    }

    /// 静力线性分析（无自重）。
    #[wasm_bindgen(js_name = solveStatic)]
    pub fn solve_static(&self) -> Result<StaticResult, wasm_bindgen::JsError> {
        self.solve_static_with_gravity(0.0)
    }

    /// 静力线性分析（计入自重，`gravity` 为重力加速度 m/s²）。
    #[wasm_bindgen(js_name = solveStaticWithGravity)]
    pub fn solve_static_with_gravity(
        &self,
        gravity: f64,
    ) -> Result<StaticResult, wasm_bindgen::JsError> {
        let r = solve_linear_with(&self.inner, &self.loads, gravity).map_err(to_js_error)?;
        Ok(static_result_to_js(r))
    }

    /// **准备一次线性静力分解**（批量荷载工况复用）。
    ///
    /// 用当前模型只装配刚度 / 约束（**不含**节点荷载、单元荷载、自重）并对
    /// 约束后刚度矩阵做一次稀疏 LU 分解，结果保存在本对象中。随后可用
    /// [`Self::solve_static_factored`] 逐工况求解：每个工况先
    /// `clearLoads()` 再 `addLoad` / `setLoad` / `setElementPressure` /
    /// `setFrameLoad` 等改荷载，再调用求解；分解不会重做。
    ///
    /// ## 可复用条件
    ///
    /// 只支持**同一刚度基**的多个线性静力工况：拓扑、节点坐标、材料/截面/
    /// 厚度、释放、弹簧、结点局部轴、固定自由度集合必须与准备时一致；
    /// 可以逐工况变化的是节点荷载、分布荷载、壳/板压力、膜荷载、温度、初应变、
    /// 密度（自重）、集中质量、`gravity` 与**指定位移的数值**（固定集合不变）。
    ///
    /// 注意：初应变/清荷载对绝大多数单元只是荷载，但 `Cable` 的 `eps0` 参与
    /// 刚度（T2 `stiffness_signature` 约定）。对 Cable 调用 `clearLoads()` /
    /// `clearElementLoad()` / `setElementInitialStrain()` 后旧分解失效，需要重新
    /// 调用本方法；[`Self::solve_static_factored`] 会报 `INVALID_MODEL` 而不是
    /// 静默复用旧刚度。
    ///
    /// ## 明确拒绝（`NOT_IMPLEMENTED`）
    ///
    /// * 模型含 **MPC**（多点约束）或**悬链线索**：其刚度/约束随荷载变化，
    ///   不能固定分解；请回退到逐工况 `solveStatic` / `solveStaticWithGravity`。
    ///
    /// 准备失败（含上述拒绝）时本对象**不保留**上一次分解，避免误用旧因子。
    ///
    /// ## 失效与重新准备
    ///
    /// 准备后若改变结构（例如新增/减少约束（`fixNode` / `setConstraint` 改变
    /// 固定集合）/ 改单元刚度参数 / 增删节点或单元 / 改释放或局部轴 /
    /// 改 `Cable.eps0`），[`Self::solve_static_factored`] 会显式报
    /// `INVALID_MODEL`，**不会**静默复用旧刚度；此时重新调用本方法即可
    /// （旧分解被替换，不会复用）。仅修改指定位移的**数值**（固定集合不变）
    /// 仍可继续复用。
    #[wasm_bindgen(js_name = prepareStatic)]
    pub fn prepare_static(&mut self) -> Result<(), wasm_bindgen::JsError> {
        // 先丢弃旧因子：准备失败时不能留下一个"看起来可用"的旧分解。
        self.prepared_static = None;
        let system = assemble_and_factor_for_cases(&self.inner, FactorSolver::Direct)
            .map_err(to_js_error)?;
        self.prepared_static = Some(system);
        Ok(())
    }

    /// 用 [`Self::prepare_static`] 的分解求解**当前荷载工况**。
    ///
    /// * 当前节点荷载 `loads` 与模型上全部单元荷载状态作为本工况的荷载；
    /// * `gravity` 为本工况自重加速度（m/s²，`0` = 无自重）；
    /// * 分解在首次 [`Self::prepare_static`] 时完成，本方法每工况只重建
    ///   RHS 并做一次前代/回代；数值路径与 `solveStaticWithGravity` 相同。
    ///
    /// 返回字段与 `solveStatic()` **完全一致**（位移 / 反力 / 弹簧力 / MPC 力 /
    /// 质量 / 端力 / 端位移 / 自动约束 / 自动局部轴）。
    ///
    /// ## 错误（优先级从上到下）
    ///
    /// * 未调用 [`Self::prepare_static`] 或上次准备失败 → `INVALID_MODEL`
    ///   （消息要求先准备）；此分支先于模型状态检查，因此"未准备 + MPC/悬链线"
    ///   也会先报 `INVALID_MODEL`；
    /// * 已准备后，模型变为含 MPC / 悬链线索 → `NOT_IMPLEMENTED`（准备阶段本身
    ///   就会拒绝这类模型；只有准备后结构又被改才可能走到这里）；
    /// * 准备后结构/固定集合发生变化（含 Cable 的 `eps0` 被 `clearLoads` /
    ///   `clearElementLoad` / `setElementInitialStrain` 改变）→ `INVALID_MODEL`
    ///   （绝不静默复用旧 K；重新 `prepareStatic()` 可恢复）；
    /// * `gravity` 非有限、荷载落在无效自由度等 → `INVALID_MODEL`。
    ///
    /// 注意：WASM 侧不会自动丢弃旧分解（`solveStaticFactored` 是 `&self`）；
    /// 结构/`Cable.eps0` 变化后请重新调用 [`Self::prepare_static`]。
    ///
    /// Phase 1 不支持按单元过滤自重（内核 `LinearCase::gravity_elements`）：
    /// 自重始终作用于全部单元。需要按单元过滤时请回退到逐工况求解。
    #[wasm_bindgen(js_name = solveStaticFactored)]
    pub fn solve_static_factored(
        &self,
        gravity: f64,
    ) -> Result<StaticResult, wasm_bindgen::JsError> {
        let Some(system) = self.prepared_static.as_ref() else {
            return Err(to_js_error(fem_core::FemError::Invalid(
                "solveStaticFactored：尚未准备刚度分解。请先调用 prepareStatic()，\
                 再逐工况修改荷载并调用 solveStaticFactored(gravity)；\
                 若模型结构已变化需重新 prepareStatic()"
                    .into(),
            )));
        };
        let case = LinearCase {
            loads: &self.loads,
            gravity,
            gravity_elements: None,
        };
        let r = system.solve_case(&self.inner, &case).map_err(to_js_error)?;
        Ok(static_result_to_js(r))
    }

    /// **P-Δ 二阶分析**（几何刚度迭代；线性单元 + `K_g(u)`，非大位移 Newton）。
    ///
    /// 与 `solveStaticNonlinear`（共旋单元 + Newton，几何精确）的区别：
    /// P-Δ 用**线性**单元与应力刚度迭代，是二阶**近似**；接近临界荷载时有明显示误差。
    /// 与线性静力相比，它捕捉"轴力使侧移放大"的效应（高层整体稳定、二阶内力）。
    ///
    /// * `maxIter`：迭代上限（`0` → 20）；
    /// * `tolerance`：位移相对变化容差（`0` → 1e-6）。
    ///
    /// 结果字段与 `solveStatic` 对齐，另有 `iterations` / `converged` /
    /// `nearCritical` / `iterationHistory`（每轮相对位移变化，诊断用）。
    ///
    /// ⚠️ **不收敛时仍返回 Ok**（`converged=false`，取最后一轮值）：
    /// 二阶分析的失效模式不是崩，而是给一个平滑但错的放大系数，
    /// 所以调用方**必须**检查 `converged` 与 `nearCritical`，不能只看位移。
    #[wasm_bindgen(js_name = solvePDelta)]
    pub fn solve_p_delta(
        &self,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<PDeltaResultJs, wasm_bindgen::JsError> {
        let opts = PDeltaOptions {
            max_iter: if max_iter == 0 { 20 } else { max_iter as usize },
            tolerance: if tolerance > 0.0 { tolerance } else { 1e-6 },
        };
        let r = solve_p_delta(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let mut flat: Vec<f64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(r.element_forces.len() + 1);
        let mut ids: Vec<u32> = Vec::with_capacity(r.element_forces.len());
        offsets.push(0);
        for ef in &r.element_forces {
            flat.extend_from_slice(&ef.local);
            offsets.push(flat.len() as u32);
            ids.push(ef.element_id);
        }
        Ok(PDeltaResultJs {
            displacements: Float64Array::from(&r.displacements[..]),
            reactions: Float64Array::from(&r.reactions[..]),
            spring_forces: Float64Array::from(&r.spring_forces[..]),
            element_forces: Float64Array::from(&flat[..]),
            element_force_offsets: Uint32Array::from(&offsets[..]),
            element_ids: Uint32Array::from(&ids[..]),
            iterations: r.iterations as u32,
            converged: r.converged,
            near_critical: r.near_critical,
            iteration_history: Float64Array::from(&r.iteration_history[..]),
        })
    }

    /// 设置自由度约束值（**指定位移 / 支座沉降**）。
    ///
    /// * `value = 0` 与 `fixNode` 完全等价（`fixNode` 就是它按分量的 0 值批量调用）；
    /// * `value ≠ 0`：把该自由度强制到 `value`，方向沿该分量的**全局正方向**。
    ///   例：`ndf = 6` 的空间模型中全局 Z 向上，中支座向下沉降 `δ` → 传 `-δ`；
    ///   水平支座沉降沿 +X → 传 `+δ`。转动的单位是 **rad**。
    /// * 同一自由度重复调用**覆盖**旧值（不叠加）。
    ///
    /// 指定位移端的反力同样出现在 `solveStatic().reactions` 中：
    /// `R = Σ f_int − F_applied` 对非零指定位移依然成立（节点平衡未被破坏）。
    #[wasm_bindgen(js_name = setConstraint)]
    pub fn set_constraint(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .set_constraint(node, comp as usize, value)
            .map_err(to_js_error)
    }

    /// 添加一条**线性多点约束（MPC）**：`u[slave] = Σ coef_k·u[master_k] + rhs`。
    ///
    /// ## 参数（三个数组等长，第 `k` 项构成一个主自由度）
    ///
    /// * `slaveNode` / `slaveComp` —— 被消去的自由度（节点号 + 分量）；
    /// * `masterNodes[k]` / `masterComps[k]` / `coefs[k]` —— 主自由度与系数；
    ///   同一主自由度重复出现会**合并系数**，合并后为 0 的项被丢弃；
    /// * `rhs` —— 常数项（位移量纲）。
    ///
    /// ## 语义与实现
    ///
    /// 内核用**从自由度消元**（静力凝聚）实现，不引入拉格朗日乘子：
    /// `K' = TᵀKT`、`f' = Tᵀ(f − K·rhs)`，方程组维数减小、仍对称正定，
    /// 直接法 / LDLᵀ / 默认 AMG 都可用。从自由度的位移在求解后按
    /// `u_s = Σc·u_m + rhs` 回代，约束力写入 `solveStatic().mpcForces`。
    ///
    /// ## 支持范围（**只在静力线性里支持**）
    ///
    /// * ✅ `solveStatic` / `solveStaticWithGravity`；
    /// * ❌ `solveModal` / `solveTransient` / `solveBuckling` / `solvePDelta`
    ///   （集中对角质量矩阵承载不了 `TᵀMT`）、`solveNonlinear` / `solveArcLength`
    ///   （自建装配路径）、`NodalBlock` 块 AMG —— 一律显式抛 `NOT_IMPLEMENTED`，
    ///   **绝不静默忽略约束**。
    ///
    /// ## 错误（`INVALID_MODEL` 等）
    ///
    /// 从自由度已被 `fixNode` / `setConstraint`（或反方向）、已被另一条 MPC 消元、
    /// 主自由度为自身、系数/`rhs` 非有限、合并后无主自由度、
    /// **成环**（`A→B→A`，含更长的环）全部显式报错。
    ///
    /// 便利接口 `addRigidDiaphragm` 会在内部按"每节点 3 条"调用本函数。
    #[wasm_bindgen(js_name = addMPC)]
    pub fn add_mpc(
        &mut self,
        slave_node: u32,
        slave_comp: u32,
        master_nodes: &[u32],
        master_comps: &[u32],
        coefs: &[f64],
        rhs: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if master_nodes.len() != master_comps.len() || master_nodes.len() != coefs.len() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[DIMENSION_MISMATCH] addMPC：masterNodes({}) / masterComps({}) / coefs({}) \
                 长度必须相同",
                master_nodes.len(),
                master_comps.len(),
                coefs.len()
            )));
        }
        let masters: Vec<(fem_core::model::DofRef, f64)> = master_nodes
            .iter()
            .zip(master_comps.iter())
            .zip(coefs.iter())
            .map(|((&n, &c), &k)| (fem_core::model::DofRef::new(n, c as usize), k))
            .collect();
        self.inner
            .add_mpc(
                fem_core::model::DofRef::new(slave_node, slave_comp as usize),
                &masters,
                rhs,
            )
            .map_err(to_js_error)
    }

    /// **刚性楼板**便利接口：把同平面节点的**面内平动 + 面外转动**绑到 3 个主自由度。
    ///
    /// ```text
    ///   u_a,i = T_a + coef_a·θ·(r_b)      θ_i = θ
    ///   u_b,i = T_b + coef_b·θ·(r_a)
    /// ```
    ///
    /// * `nodes` —— 参与刚性楼板的节点号（至少 1 个；重复项自动去重）；
    /// * `plane` —— `"XY"`（水平板，法向 +Z，面内转角 θ_z）、`"XZ"`（法向 +Y，θ_y）、
    ///   `"YZ"`（法向 +X，θ_x）；要求模型每节点 ≥ 6 自由度（含转角）；
    /// * `centerNode` —— 楼板控制节点（3 个主自由度所在节点）：
    ///   - **省略** → 内核在楼板节点**形心自动新建**一个节点当控制节点，并**返回它的节点号**。
    ///     代价：`nDofs` 增加 6（`displacements` / `reactions` / `mpcForces` 等数组
    ///     长度也随之 +6），新节点号 = 当前最大节点号 + 1；后续 `addNode` 请避开它。
    ///     **楼板水平支承就钉在这个控制节点上**（`fixNode(返回的节点号, [面内两个平动])`），
    ///     不要再去 fix 楼板从节点 —— 那会与消元冲突（`INVALID_MODEL`）。
    ///   - **给出** → 用该节点当控制节点（必须与楼板共面，坐标即转动中心）；
    ///     若它也在 `nodes` 里，它自身不加约束（它就是主自由度），返回该节点号。
    ///
    /// ## 不受约束的自由度
    ///
    /// 平面法向平动与两个**面内转角不受约束**：刚性楼板只管面内刚性，
    /// 不管板的面外弯曲/扭转（那是柔性楼板或壳单元的事）。
    ///
    /// ## 支持范围 / 错误
    ///
    /// 与 [`Self::add_mpc`] 相同（只有静力线性支持；模态/瞬态/屈曲/P-Δ/非线性/
    /// 弧长法抛 `NOT_IMPLEMENTED`）。`nodes` 为空、节点不存在、与所选平面不共面
    /// （容差 `1e-6 ×` 包围盒对角线）、2D/纯平动模型 → 显式报错。
    #[wasm_bindgen(js_name = addRigidDiaphragm)]
    pub fn add_rigid_diaphragm(
        &mut self,
        nodes: &[u32],
        plane: &str,
        center_node: Option<u32>,
    ) -> Result<u32, wasm_bindgen::JsError> {
        use fem_core::mpc::DiaphragmPlane;
        let plane = DiaphragmPlane::parse(plane).map_err(to_js_error)?;
        self.inner
            .add_rigid_diaphragm(nodes, plane, center_node)
            .map_err(to_js_error)
    }

    /// **刚性连接（刚接）便利接口**（P5.2）：`u_slave = u_master`，
    /// 即从节点的 **6 个自由度**（`u,v,w,θx,θy,θz`）全部等于主节点的同名自由度。
    ///
    /// 内部等价于对 `c = 0..5` 各调用一次
    /// [`Self::add_mpc`]`(slave, c, [master], [c], [1], 0)`；内核的成环 / 已约束 /
    /// 重复从自由度校验全部沿用（错误码一致），并且 6 条约束是**原子**的 ——
    /// 任何一条失败都会回滚，不会留下半条约束。
    ///
    /// ## 典型用途 1：框架-框架刚接（零长度刚接 / 重合节点合并）
    ///
    /// 两段梁柱在**坐标重合**的两个节点上由它连成刚接：弯矩/剪力/轴力全部可传，
    /// 结果与"共用同一个节点"的整根构件一致（`mpcForces`/端力可验证）。
    ///
    /// ```js
    /// m.addNode(2, L/2, 0, 0);
    /// m.addNode(3, L/2, 0, 0);      // 与节点 2 重合
    /// m.addFrame3D(1, 1, 2, ...);
    /// m.addFrame3D(2, 3, 4, ...);
    /// m.addRigidLink(2, 3);         // 节点 3 的 6 个自由度 = 节点 2
    /// ```
    ///
    /// ## 典型用途 2：实体-框架
    ///
    /// ⚠️ **只能约束平动**：实体结点没有转动刚度，因此把框架节点与一个重合的
    /// 实体节点"刚接"并不产生**弯矩传递** —— 实体-框架在共结点处仍等价于**铰接**
    /// （见 `addHex8` 文档）。真正的实体-框架刚接需要把框架转角写成两个实体结点
    /// 平动的 `(u_a − u_b)/h` 组合（直接用 `addMPC`），或用刚性梁单元。
    ///
    /// ## 前提 / 错误（全部 fail-closed）
    ///
    /// * 模型 `ndf >= 6`；2D / 纯平动模型 → `DIMENSION_MISMATCH`；
    /// * `master === slave` / 节点不存在 → `INVALID_MODEL` / `UNKNOWN_NODE`；
    /// * 从自由度已被 `fixNode` / 另一条 MPC 占用 → `INVALID_MODEL`；
    /// * 成环（先 `3←2` 再 `2←3`，含更长链）→ `INVALID_MODEL`，列出环路径；
    /// * 只在**静力线性**路径生效（与 `addMPC` 相同：模态/瞬态/屈曲/P-Δ/
    ///   非线性/弧长法显式 `NOT_IMPLEMENTED`，绝不静默忽略约束）。
    #[wasm_bindgen(js_name = addRigidLink)]
    pub fn add_rigid_link(&mut self, master: u32, slave: u32) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_rigid_link(master, slave)
            .map_err(to_js_error)
    }

    /// 添加**弹簧支座**：把节点 `node` 的分量 `comp` 用刚度 `k` 连到地面。
    ///
    /// ## 单位与语义（bio 侧接线必读）
    ///
    /// * `comp = 0/1/2`（平动）：`k` 单位 **N/m**；
    /// * `comp = 3/4/5`（转动）：`k` 单位 **N·m/rad**；
    /// * `k = 0`：**不连接**（不是无穷大刚度），调用无副作用 —— 6 分量刚度向量
    ///   （bio 的 `Restraint.springs` / `Support.springs`）可以直接逐分量循环传入；
    /// * 同一自由度多次调用按**并联**累加（`k_total = Σk`）。
    ///
    /// 弹簧只把 `k` 加到该自由度的对角：**增加刚度、不影响质量**，静力（含自重）/
    /// 模态/时程/屈曲/**非线性静力**都会自动包含它。它不是单元、不产生 `f_int`
    /// （但非线性残差与切线会显式叠加 `k·u` 与 `k`）。
    ///
    /// 弹簧力 `k·u` 可从 `solveStatic` / `solveNonlinear` / `solvePDelta` 的
    /// `springForces` 读取；弧长法末态读 `solveArcLength().finalSpringForces`，
    /// 时程读 `solveTransient().springForces`（逐步历程）。
    ///
    /// ## 反力口径
    ///
    /// * `solveStatic().springForces[d]` = `k·u`（**与位移同号**，即结构作用在
    ///   弹簧/地面上的力；工程设计里"弹簧反力"的惯用口径）；
    /// * `solveStatic().reactions[d]` = `−k·u`（地面经弹簧作用在结构上的力，
    ///   与固定支座反力同口径）。
    ///
    /// ## 冲突
    ///
    /// 同一自由度既约束（`fixNode` / `setConstraint`）又加弹簧 → 显式抛
    /// `INVALID_MODEL`（物理上矛盾）；`k < 0`、`NaN`、`Infinity` 同样抛错。
    #[wasm_bindgen(js_name = addSpring)]
    pub fn add_spring(
        &mut self,
        node: u32,
        comp: u32,
        k: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_spring(node, comp as usize, k)
            .map_err(to_js_error)
    }

    /// 添加**线性 Link 单元**：零长度两节点、**全局坐标**下 6 个对角刚度。
    ///
    /// `k1 k2 k3` = 全局 X/Y/Z 平动刚度（**N/m**）；
    /// `k4 k5 k6` = 绕全局 X/Y/Z 的转动刚度（**N·m/rad**）。
    ///
    /// ## 语义
    ///
    /// * 两个节点通常**坐标重合**（零长度）；内核**完全不使用节点坐标**，
    ///   即 Link 的刚度与两节点相对位置无关 —— 这样避免"坐标略有差异时
    ///   局部轴翻转"的隐蔽错误。
    /// * 每个分量是一根弹簧：`F_c = k_c·(u_c2 − u_c1)`，两节点等值反号耦合；
    ///   刚体平移/转动不产生内力。
    /// * `k = 0` 表示该分量**不连接**（不是无穷大刚度）。⚠️ 若某个自由度
    ///   既没有 Link 刚度、也没有其它单元/约束提供刚度，整体矩阵会奇异
    ///   （明确报 `MATRIX_SINGULAR`）—— 这是"不连接"的直接后果。
    /// * **正负号**：转角/力矩沿全局轴右手定则，`k4..k6` 取正值；扭矩方向
    ///   由两节点相对转角 `θ2 − θ1` 的符号决定。
    /// * Link 是弹簧、**没有质量也不产生自重**：模态/时程的质量矩阵不受影响。
    ///
    /// ## 数值提示
    ///
    /// ⚠️ 用 `k = 1e15` 之类的大刚度模拟刚接会恶化整体条件数（与相邻单元
    /// 刚度差太多），求解精度与迭代法收敛都会受损。经验上弹性连接刚度与
    /// 相邻构件刚度的量级差**不建议超过 3 个数量级**；真正的刚接请直接
    /// **共用节点**（固结），不要用大刚度 Link。
    ///
    /// ## 端力导出
    ///
    /// `solveStatic().elementForces` 中 Link 给出 **12 元组**，顺序
    /// `[Fx1,Fy1,Fz1,Mx1,My1,Mz1,Fx2,Fy2,Fz2,Mx2,My2,Mz2]`，全部为**全局分量**，
    /// 符号与其它单元一致（节点作用在单元上的力）；节点2 一侧与节点1 等值反号。
    #[wasm_bindgen(js_name = addLink)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_link(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
        k5: f64,
        k6: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = Link::new(id, n1, n2, [k1, k2, k3, k4, k5, k6]);
        // 早失败：负刚度 / NaN / Infinity 在 addLink 时就报 INVALID_MODEL
        el.validate().map_err(to_js_error)?;
        self.add_element_with_meta(Box::new(el), "link", "local")
    }

    /// **影响线**：单位荷载沿 `path` 移动时，若干响应量随位置的变化。
    ///
    /// 对每个路径结点 `path[k]`，在全局自由度分量 `comp` 上施加
    /// `sign·1.0` 的集中荷载，解一次线性问题并提取 `responses`。
    /// 刚度矩阵只**装配 + 分解一次**，每个路径位置只做一次前代/回代
    /// （内核 `influence` 模块文档有完整的性能边界说明）。
    ///
    /// ## 参数
    ///
    /// * `path` —— `Uint32Array`，移动单位荷载经过的结点序列（不能为空）；
    /// * `comp` —— 施加的全局自由度分量（`0..ndf`；2D 框架竖向荷载用 `1`）；
    /// * `sign` —— 单位荷载符号（竖向向下取 `-1.0`，全局 y 向上为正）；
    /// * `responses` —— 响应对象数组，元素形如：
    ///   ```js
    ///   { kind: 'displacement', node, comp }  // 结点位移分量
    ///   { kind: 'reaction',     node, comp }  // 支座反力分量
    ///   { kind: 'endForce',     element, index } // 单元局部端力分量
    ///   ```
    ///   端力符号见内核 `analysis::ElementForces`（2D 框架左单元 `index = 5`
    ///   是右端截面正弯矩）。
    /// * `gravity` —— 可选，自重基准（`m/s²`）。省略 / `undefined` → `0`。
    ///   `gravity ≠ 0` 时每个位置的响应 = **自重态 + 单位荷载响应**；
    ///   纯影响线传 0（见内核 `influence` 模块文档"gravity 语义"）。
    ///
    /// ## 返回
    ///
    /// `InfluenceLine[]`（当前实现恒为单元素；`values[k]` 是长度为
    /// `responses.length` 的 `Float64Array`，`stations[k]` 是加载结点；
    /// 另附 `factorizations`（恒为 1）与 `substitutions`（= 路径点数）作为
    /// 分解复用的性能证据）。
    ///
    /// ## 错误（带稳定错误码的 JS 异常）
    ///
    /// 空路径 / `sign` 非有限 → `INVALID_MODEL`；`comp` 越界 / 端力下标越界 →
    /// `DIMENSION_MISMATCH`；未知结点 → `UNKNOWN_NODE`；未知单元 →
    /// `UNKNOWN_ELEMENT`；响应对象缺字段 / 未知 `kind` → `INVALID_MODEL`。
    ///
    /// ⚠️ 只对**线性**问题有效；非线性模型请逐位置重做非线性求解（不支持）。
    #[wasm_bindgen(js_name = solveInfluenceLines)]
    pub fn solve_influence_lines_js(
        &self,
        path: &[u32],
        comp: u32,
        sign: f64,
        responses: JsValue,
        gravity: Option<f64>,
    ) -> Result<JsValue, wasm_bindgen::JsError> {
        // 可选参数：JS 省略 / undefined / null → None → 0
        let gravity = gravity.unwrap_or(0.0);
        let responses = parse_influence_responses(&responses)?;
        let request = fem_core::influence::InfluenceRequest {
            path: path.to_vec(),
            comp: comp as usize,
            sign,
            responses,
        };
        let (lines, stats) =
            fem_core::influence::solve_influence_lines_with_stats(&self.inner, gravity, &request)
                .map_err(to_js_error)?;
        Ok(influence_lines_to_js(&lines, stats))
    }

    /// **移动荷载包络**：一列车沿 `path` 逐个结点前进，逐响应取最大/最小值。
    ///
    /// 第 `k` 个行进位置把车辆 `j`（`convoy[j] = [结点偏移, 幅值]`）放在
    /// `path[k + offset_j]`，幅值 `sign·magnitude_j`；越界车辆被忽略并计入
    /// `truncatedPositions`。刚度矩阵只**装配 + 分解一次**。
    ///
    /// ## 参数
    ///
    /// * `path` —— `Uint32Array`，列车前进经过的结点序列；
    /// * `comp` / `sign` —— 同 [`Self::solve_influence_lines_js`]；
    /// * `convoy` —— `[结点偏移, 幅值]` 二元数组的数组，例如 2 辆车相距 2 个
    ///   结点、各 1 N：`[[0, 1], [2, 1]]`；
    /// * `responses` —— 同 [`Self::solve_influence_lines_js`]；
    /// * `gravity` —— 可选自重基准（省略 / `undefined` → `0`）。
    ///
    /// ## 返回
    ///
    /// `MovingLoadEnvelope`：
    /// * `max` / `min` —— `Float64Array`，逐响应极值（含符号；含自重基准）；
    /// * `maxAt` / `minAt` —— `Uint32Array`，取到极值时**第一辆车**所在结点
    ///   （并列时返回第一个严格更优的位置，浮点并列可能落在任一并列位置）；
    /// * `stations` / `values` —— 实际参与包络的每个行进位置及其响应向量
    ///   （诊断用；与 `max`/`min` 同一次求解）；
    /// * `truncatedPositions` —— 至少一辆车越出路径末端的位置数；
    /// * `factorizations` / `substitutions` —— 分解次数（恒为 1）与回代次数
    ///   （= 参与包络的行进位置数），性能证据。
    ///
    /// ## 错误
    ///
    /// 同影响线；另外 `convoy` 为空、`convoy` 元素不是 `[offset, magnitude]`
    /// 二元组、幅值非有限、**所有车辆在所有位置都越界** → `INVALID_MODEL`。
    ///
    /// ⚠️ 只对**线性**问题有效（原因同影响线）。
    #[wasm_bindgen(js_name = solveMovingEnvelope)]
    pub fn solve_moving_envelope_js(
        &self,
        path: &[u32],
        comp: u32,
        sign: f64,
        convoy: JsValue,
        responses: JsValue,
        gravity: Option<f64>,
    ) -> Result<JsValue, wasm_bindgen::JsError> {
        let gravity = gravity.unwrap_or(0.0);
        let convoy = parse_convoy(&convoy)?;
        let responses = parse_influence_responses(&responses)?;
        let request = fem_core::influence::MovingLoadRequest {
            path: path.to_vec(),
            comp: comp as usize,
            sign,
            convoy,
            responses,
        };
        let (envelope, stats) =
            fem_core::influence::solve_moving_envelope_with_stats(&self.inner, gravity, &request)
                .map_err(to_js_error)?;
        Ok(moving_envelope_to_js(&envelope, stats))
    }
}

/// `setHex8FacePressure` / `setTet4FacePressure` 的公共实现（按 `id` 找单元，
/// 面编号/面数/退化面由内核 `Element::set_face_pressure` 校验）。
impl FemModel {
    fn set_face_pressure_impl(
        &mut self,
        api: &str,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !q.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] {api}: 面 {face} 的压力 q = {q} 必须是有限值"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] {api}: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_face_pressure(id, face as usize, q)
            .map_err(to_js_error)
    }
}
