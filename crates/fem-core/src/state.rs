//! 荷载步之间的**最小可恢复单元状态**。
//!
//! 非线性静力与非线性时程的每个结果步都保存一份“该步开始前”的已提交
//! 内变量快照。恢复某一步的端力/应力时，用这份快照重建单元状态，再按该步
//! 位移（时程还包括速度）做一次 `set_trial`，即可得到与求解时同一口径的
//! 端力；不需要为每个构件保存全部逐步内力/应力场。
//!
//! ## 什么时候只存非零项
//!
//! 塑性铰、非线性 Link、J2、桁架塑性等单元的初始内变量都是零。因此
//! [`capture_element_states`] 只收集非全零的状态：恢复时模型从初始状态开始，
//! 没出现在快照里的单元自然就是初始状态。悬链线索的安装无应力长度/恒载
//! 不是零，会照常出现在快照里。
//!
//! 这个约定依赖“恢复时的模型是重新构造的初始模型”；调用方不应在恢复前
//! 先把之前的求解状态留在单元上。

use std::collections::{HashMap, HashSet};

use crate::element::Element;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 一个有内变量单元的已提交状态。
#[derive(Debug, Clone, PartialEq)]
pub struct ElementState {
    /// 单元编号（与求解模型/恢复模型中的 `Element::id()` 对应）。
    pub element_id: u32,
    /// 该单元最少需要保存的内变量值。
    pub values: Vec<f64>,
}

/// 采集当前模型上所有“非零”的已提交内变量状态。
///
/// 顺序与 `Model::elements` 一致。没有内变量或内变量全为零的单元不出现；
/// 静态/线弹性单元不需要任何恢复信息。
pub fn capture_element_states(model: &Model) -> Vec<ElementState> {
    let mut out = Vec::new();
    for element in &model.elements {
        if let Some(values) = element.export_stage_state() {
            if values.iter().any(|v| *v != 0.0) {
                out.push(ElementState {
                    element_id: element.id(),
                    values,
                });
            }
        }
    }
    out
}

/// 把模型恢复到“初始状态 + 给定内变量”。
///
/// 先 `reset_state()` 清掉模型上可能残留的上一轮求解状态，再按单元编号导入
/// 快照中的内变量。快照中没有的单元保持初始状态（见模块文档）。
pub fn restore_element_states(model: &Model, states: &[ElementState]) -> Result<()> {
    model.reset_state();
    let mut by_id: HashMap<u32, &dyn Element> = HashMap::with_capacity(model.elements.len());
    for element in &model.elements {
        by_id.insert(element.id(), element.as_ref());
    }
    let mut seen = HashSet::with_capacity(states.len());
    for state in states {
        if !seen.insert(state.element_id) {
            return Err(FemError::Invalid(format!(
                "恢复状态失败：单元 {} 在同一份状态快照中重复出现",
                state.element_id
            )));
        }
        let element = by_id.get(&state.element_id).ok_or_else(|| {
            FemError::Invalid(format!(
                "恢复状态失败：模型/结果中找不到单元 {}（结果与模型不匹配）",
                state.element_id
            ))
        })?;
        element
            .import_stage_state(&state.values)
            .map_err(|error| match error {
                FemError::Dimension(message) => FemError::Dimension(format!(
                    "恢复单元 {} 的状态失败：{message}",
                    state.element_id
                )),
                FemError::Invalid(message) => FemError::Invalid(format!(
                    "恢复单元 {} 的状态失败：{message}",
                    state.element_id
                )),
                // `NotImplemented` 承载的是静态文案，不能拼接单元编号；
                // 调用方仍然能从"哪个单元类型没有实现导入"定位问题。
                FemError::NotImplemented(message) => FemError::NotImplemented(message),
                other => other,
            })?;
    }
    Ok(())
}

/// RAII 守卫：在按步恢复等只读语义的入口退出（含早返回 `?`）时，将模型内变量、
/// 载荷因子与速度输入还原为调用前的快照，防止按步恢复污染同一 `&Model` 后续查询。
pub(crate) struct ModelStateGuard<'a> {
    model: &'a Model,
    saved_states: Vec<ElementState>,
}

impl<'a> ModelStateGuard<'a> {
    pub(crate) fn new(model: &'a Model) -> Self {
        Self {
            model,
            saved_states: capture_element_states(model),
        }
    }
}

impl Drop for ModelStateGuard<'_> {
    fn drop(&mut self) {
        let _ = restore_element_states(self.model, &self.saved_states);
        for el in &self.model.elements {
            el.set_load_factor(1.0);
            el.set_velocity(&vec![0.0; el.n_local()]);
        }
    }
}
