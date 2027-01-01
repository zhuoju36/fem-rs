//! 协议 v2 的**求解入口与结果列**。
//!
//! 每个分析返回一份 `BuiltResult`：数组字段是**列**（f64 / u32），标量字段
//! （迭代次数、布尔、告警、形状）放 `meta`。列名与 `Femrs*Result` 字段同名，
//! 便于 Bio 侧重建同一对象；缺省 = 内核未导出（不补 0 / 空数组）。
//!
//! 当前覆盖 7 个内核分析入口 + 施工阶段：
//! `linear` / `modal` / `buckling` / `pdelta` / `nonlinear` / `arc-length` /
//! `transient`，以及 `staged`（`FemrsStagedModel` 的 `solve`）。
//! 反应谱不在这里：它由 Bio 用 `modal` 的 `participation.*`（以及可选的
//! `includeModeForces` 逐模端力 / 反力）在 TS 里组合。

use std::collections::{HashMap, HashSet};

use fem_core::analysis::{
    assemble_and_factor_for_cases, solve_linear_iterative, solve_linear_ldlt, solve_linear_with,
    FactorSolver, IterativeOptions, LinearCase,
};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::modal::{solve_modal, solve_modal_with_forces, ModalOptions};
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::nonlinear_transient::{solve_nonlinear_transient, NonlinearTransientOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::steady_state::{solve_steady_state, SteadyStateOptions};
use fem_core::transient::{solve_transient, TransientOptions};
use fem_core::FemError;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::base64;
use super::ops::{ElemRecord, ModelState, ProgramState, StagedState};

/// 求解失败（带稳定错误码，供协议层直接回 `error` 帧）。
#[derive(Debug, Clone)]
pub struct SolveError {
    pub code: &'static str,
    pub message: String,
}

impl SolveError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
    fn options(message: impl Into<String>) -> Self {
        Self::new("invalid_options", message)
    }
}

pub(super) fn kernel_error(e: FemError) -> SolveError {
    let code = match &e {
        FemError::NotImplemented(_) | FemError::NotImplementedOwned(_) => "unsupported_feature",
        FemError::InvalidOptions(_) => "invalid_options",
        // 既有分析入口（非线性不收敛 / 迭代未收敛 / 弧长 / 屈曲等）的
        // `INVALID_MODEL` 保持旧协议的 `solve_failed`，不改既有错误码。
        // 只有批量复用路径的结构失配才显式映射为 `invalid_model`（见
        // `solve_linear_entry` 的 reuse 分支）。
        _ => "solve_failed",
    };
    SolveError::new(code, format!("[{}] {e}", e.code()))
}

/// 一列结果。
#[derive(Debug, Clone)]
pub enum Column {
    F64(Vec<f64>),
    U32(Vec<u32>),
}

impl Column {
    pub fn dtype(&self) -> &'static str {
        match self {
            Column::F64(_) => "f64",
            Column::U32(_) => "u32",
        }
    }
    pub fn encoding(&self) -> &'static str {
        match self {
            Column::F64(_) => "f64le-base64",
            Column::U32(_) => "u32le-base64",
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Column::F64(v) => v.len(),
            Column::U32(v) => v.len(),
        }
    }

    /// 取 `[offset, offset+count)`（`count` 会被截到列尾），返回
    /// `(base64, 实际元素个数)`；`offset > len` 返回 `None`。
    pub fn read(&self, offset: usize, count: usize) -> Option<(String, usize)> {
        let len = self.len();
        if offset > len {
            return None;
        }
        let end = offset.saturating_add(count).min(len);
        let n = end - offset;
        Some(match self {
            Column::F64(v) => (base64::encode_f64(&v[offset..end]), n),
            Column::U32(v) => (base64::encode_u32(&v[offset..end]), n),
        })
    }
}

/// 一次求解（或查询）的完整结果列 + 标量 meta。
#[derive(Debug, Clone)]
pub struct BuiltResult {
    pub columns: Vec<(String, Column)>,
    /// 二维列的行列形状（如模态振型 `[numModes, modeLength]`）；列元数据里以
    /// 可选 `shape` 下发。未登记的列是一维扁平列。
    pub shapes: Vec<(String, Vec<usize>)>,
    pub meta: Value,
    /// 分析名（写入 `result.open.analysis`）。
    pub analysis: String,
}

impl BuiltResult {
    fn new(analysis: &str) -> Self {
        Self {
            columns: Vec::new(),
            shapes: Vec::new(),
            meta: Map::new().into(),
            analysis: analysis.to_string(),
        }
    }
    fn shape(&mut self, name: &str, dims: Vec<usize>) -> &mut Self {
        self.shapes.push((name.to_string(), dims));
        self
    }
    pub fn shape_of(&self, name: &str) -> Option<&[usize]> {
        self.shapes
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, d)| d.as_slice())
    }
    fn f64(&mut self, name: &str, values: Vec<f64>) -> &mut Self {
        self.columns.push((name.to_string(), Column::F64(values)));
        self
    }
    fn u32(&mut self, name: &str, values: Vec<u32>) -> &mut Self {
        self.columns.push((name.to_string(), Column::U32(values)));
        self
    }
    fn meta(&mut self, key: &str, value: Value) -> &mut Self {
        if let Value::Object(map) = &mut self.meta {
            map.insert(key.to_string(), value);
        }
        self
    }
    #[allow(dead_code)]
    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|(n, _)| n == name).map(|(_, c)| c)
    }
}

/// 端力 CSR：`values` / `offsets` / `elementIds`，附带逐单元 `types` / `bases`。
fn element_force_columns(
    res: &mut BuiltResult,
    forces: &[fem_core::analysis::ElementForces],
    records: &[ElemRecord],
) {
    let mut values = Vec::new();
    let mut offsets = Vec::with_capacity(forces.len() + 1);
    let mut ids = Vec::with_capacity(forces.len());
    offsets.push(0u32);
    for ef in forces {
        values.extend_from_slice(&ef.local);
        offsets.push(values.len() as u32);
        ids.push(ef.element_id);
    }
    res.f64("elementForces", values);
    res.u32("elementForceOffsets", offsets);
    res.u32("elementIds", ids.clone());
    let (types, bases) = element_meta(&ids, records);
    res.meta("elementTypes", json!(types));
    res.meta("elementBases", json!(bases));
}

fn element_meta(ids: &[u32], records: &[ElemRecord]) -> (Vec<String>, Vec<String>) {
    let lookup: HashMap<u32, &ElemRecord> = records.iter().map(|r| (r.id, r)).collect();
    let mut types = Vec::with_capacity(ids.len());
    let mut bases = Vec::with_capacity(ids.len());
    for id in ids {
        match lookup.get(id) {
            Some(r) => {
                types.push(r.element_type.to_string());
                bases.push(r.force_basis.to_string());
            }
            None => {
                types.push("unknown".to_string());
                bases.push("unknown".to_string());
            }
        }
    }
    (types, bases)
}

/// 逐荷载步最小单元状态快照的紧凑列：
/// `stepStateFrameOffsets` → 每帧在 `stepStateElementIds` 中的区间；
/// `stepStateValueOffsets` → 每个条目的值区间。
///
/// 只保存“该步开始前”的已提交状态（见 fem-core `state` 模块），不逐帧保存
/// 端力/应力场；恢复时按帧导入这些内变量即可。
fn step_state_columns(
    out: &mut BuiltResult,
    snapshots: &[Vec<fem_core::state::ElementState>],
) -> (usize, usize) {
    let mut frame_offsets = Vec::with_capacity(snapshots.len() + 1);
    let mut ids = Vec::new();
    let mut value_offsets = vec![0u32];
    let mut values = Vec::new();
    frame_offsets.push(0u32);
    for snapshot in snapshots {
        for state in snapshot {
            ids.push(state.element_id);
            values.extend_from_slice(&state.values);
            value_offsets.push(values.len() as u32);
        }
        frame_offsets.push(ids.len() as u32);
    }
    let element_count = ids.len();
    let value_count = values.len();
    out.f64("stepStateValues", values)
        .u32("stepStateFrameOffsets", frame_offsets)
        .u32("stepStateElementIds", ids)
        .u32("stepStateValueOffsets", value_offsets);
    out.meta("stepStateFrames", json!(snapshots.len()))
        .meta("stepStateElementCount", json!(element_count))
        .meta("stepStateValueCount", json!(value_count));
    (element_count, value_count)
}

/// 逐模端力 / 反力列（ADR-0075 决策 3）。
///
/// 列布局与 wasm `solveModalWithForces(...).modeForces` 同一语义：
///
/// * `modeElementForces`：`[mode][element][localDof]` 展平；单元内偏移用
///   `elementForceOffsets`（与静力 `elementForces` 同口径），模态间偏移用
///   `modeElementForceOffsets`（长度 = 模态数 + 1）；
/// * `modeReactions`：`[mode][globalDof]` 展平（长度 = 模态数 × nDofs）；
/// * `elementIds` / `elementForceOffsets` / `elementTypes` / `elementBases`
///   与静力结果完全同口径（`bases` = `local` 或 `global`）；
/// * 元数据 `modeForces` 给出 `reactionDofs`（有效反力自由度）、
///   `omittedReactionDofs`（显式省略的弹簧支座自由度）与 `omitted`
///   （`[{quantity, reason}]`，例如 `element-stresses` / `von-mises` /
///   `spring-reactions` / 体积上限导致的 `mode-element-forces` / `mode-reactions`）。
///
/// 整表因体积上限省略时**不输出对应列**，只保留 `modeForces` 说明；模态本身的
/// 频率 / 振型 / 参与系数列不受影响。
fn mode_force_columns(
    res: &mut BuiltResult,
    forces: &fem_core::modal::ModalForces,
    records: &[ElemRecord],
    n_dofs: usize,
) {
    if let Some(tables) = &forces.element_forces {
        let mut ids = Vec::new();
        let mut element_offsets = vec![0u32];
        let mut per_mode = 0usize;
        if let Some(first) = tables.first() {
            for ef in first {
                ids.push(ef.element_id);
                per_mode += ef.local.len();
                element_offsets.push(per_mode as u32);
            }
        }
        let mut flat = Vec::with_capacity(per_mode * tables.len());
        let mut mode_offsets = vec![0u32];
        for table in tables {
            for ef in table {
                flat.extend_from_slice(&ef.local);
            }
            mode_offsets.push(flat.len() as u32);
        }
        res.f64("modeElementForces", flat);
        res.u32("modeElementForceOffsets", mode_offsets);
        res.u32("elementForceOffsets", element_offsets);
        res.u32("elementIds", ids.clone());
        let (types, bases) = element_meta(&ids, records);
        res.meta("elementTypes", json!(types));
        res.meta("elementBases", json!(bases));
        res.shape("modeElementForces", vec![tables.len(), per_mode]);
    }
    if let Some(tables) = &forces.reactions {
        let mut flat = Vec::with_capacity(tables.len() * n_dofs);
        for mode in tables {
            flat.extend_from_slice(mode);
        }
        res.f64("modeReactions", flat);
        res.shape("modeReactions", vec![tables.len(), n_dofs]);
    }
    let omitted: Vec<Value> = forces
        .omitted
        .iter()
        .map(|o| json!({"quantity": o.quantity, "reason": o.reason}))
        .collect();
    res.meta(
        "modeForces",
        json!({
            "included": true,
            "numModes": forces.num_modes,
            "elementForcesAvailable": forces.element_forces.is_some(),
            "reactionsAvailable": forces.reactions.is_some(),
            "reactionDofs": forces.reaction_dofs,
            "omittedReactionDofs": forces.omitted_reaction_dofs,
            "omitted": omitted,
        }),
    );
}

fn flat_modes(modes: &[Vec<f64>]) -> (Vec<f64>, usize) {
    let cols = modes.first().map(|m| m.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(modes.len() * cols);
    for m in modes {
        flat.extend_from_slice(m);
    }
    (flat, cols)
}

fn flat_history(rows: &[Vec<f64>]) -> (Vec<f64>, usize) {
    let cols = rows.first().map(|m| m.len()).unwrap_or(0);
    let mut flat = Vec::with_capacity(rows.len() * cols);
    for m in rows {
        flat.extend_from_slice(m);
    }
    (flat, cols)
}

fn cumulative_ratios(effective_mass: &[f64], total_mass: &[f64], num_modes: usize) -> Vec<f64> {
    let mut table = vec![0.0f64; num_modes * 3];
    for d in 0..3 {
        let mut sum = 0.0;
        for k in 0..num_modes {
            sum += effective_mass.get(k * 3 + d).copied().unwrap_or(0.0);
            table[k * 3 + d] = if total_mass.get(d).copied().unwrap_or(0.0) > 0.0 {
                sum / total_mass[d]
            } else {
                0.0
            };
        }
    }
    table
}

// ===========================================================================
// 选项（camelCase；未知字段失败；缺省值与 wasm 入口逐项对齐）
// ===========================================================================

fn parse_options<T: for<'de> Deserialize<'de> + Default>(
    analysis: &str,
    options: Option<&Value>,
) -> Result<T, SolveError> {
    match options {
        None | Some(Value::Null) => Ok(T::default()),
        Some(value) => serde_json::from_value(value.clone()).map_err(|e| {
            SolveError::options(format!(
                "invalid options for analysis '{analysis}': {e} (unknown or missing option fields are rejected)"
            ))
        }),
    }
}

/// `tolerance` 与 Bio 的 `tol` 是同一参数的两种写法；只能给一个。
fn resolve_tolerance(
    analysis: &str,
    tol: Option<f64>,
    tolerance: Option<f64>,
) -> Result<Option<f64>, SolveError> {
    match (tol, tolerance) {
        (Some(_), Some(_)) => Err(SolveError::options(format!(
            "{analysis}: both 'tol' and 'tolerance' were provided; use exactly one"
        ))),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LinearOptions {
    #[serde(default)]
    gravity: Option<f64>,
    #[serde(default)]
    solver: Option<String>,
    /// 为 `true` 时复用（首次自动准备）一次刚度分解逐工况求解。
    /// 只支持 `solver: direct/lu`；见 `solve_linear_entry`。
    #[serde(default)]
    reuse_factor: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModalOptionsDto {
    #[serde(default)]
    num_modes: Option<usize>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tol: Option<f64>,
    /// 子空间额外维数（`p = q + extra`）；缺省用内核默认（8）。
    ///
    /// 与 `tol` / `maxIter` 一起构成模态求解的收敛参数（B-06）。
    #[serde(default)]
    subspace_extra: Option<usize>,
    /// 逐模端力 / 反力单表标量上限；缺省用内核默认（20,000,000）。
    ///
    /// 内存敏感调用方可显式收紧；超限仍整表省略、不截断（B-08）。
    #[serde(default)]
    max_force_scalars: Option<usize>,
    /// 是否同时恢复逐模态单元端力 / 支座反力（缺省 `false` = 既有结果不变）。
    ///
    /// 见 [`solve_modal_entry`] 的 `modeElementForces` / `modeReactions` 列与
    /// `modeForces` 元数据。
    #[serde(default)]
    include_mode_forces: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BucklingOptionsDto {
    #[serde(default)]
    num_modes: Option<usize>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tol: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PDeltaOptionsDto {
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tolerance: Option<f64>,
    /// Bio 侧 `solve.options` 用 `tol`（`FemrsBackendNative.optionsOf`）；与
    /// `tolerance` 二选一（同时给出视为歧义，显式失败）。
    #[serde(default)]
    tol: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NonlinearOptionsDto {
    #[serde(default)]
    load_steps: Option<usize>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tolerance: Option<f64>,
    #[serde(default)]
    tol: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ArcLengthOptionsDto {
    #[serde(default)]
    max_steps: Option<usize>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tolerance: Option<f64>,
    #[serde(default)]
    tol: Option<f64>,
    #[serde(default)]
    psi: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TransientOptionsDto {
    dt: f64,
    steps: usize,
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NonlinearTransientOptionsDto {
    dt: f64,
    steps: usize,
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
    #[serde(default)]
    alpha: Option<f64>,
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tolerance: Option<f64>,
    #[serde(default)]
    tol: Option<f64>,
}

/// 一帧的已提交单元内变量（由原结果列 `stepState*` 切出来）。
///
/// `valueOffsets.len() == elementIds.len() + 1`，与结果列同构。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ElementStateDto {
    element_ids: Vec<u32>,
    value_offsets: Vec<u32>,
    values: Vec<f64>,
}

/// 非线性时程上一帧的历史（严格 HHT-α 反力）。
///
/// `state` 是**上一帧开始前**的已提交单元内变量（结果列里的
/// `step_states[frame - 1]`）。不保存额外反力/历史数组，调用方从已有结果列
/// 取这一帧的数据即可。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PreviousFrameDto {
    time: f64,
    displacements: Vec<f64>,
    velocities: Vec<f64>,
    state: ElementStateDto,
}

/// `analysis: "step-recovery"` 的选项：不重新求解，只从最小内变量恢复一帧/
/// 一荷载步/一个弧长路径点的端力（非线性静力与弧长法另恢复反力与弹簧力）。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StepRecoveryOptionsDto {
    /// `nonlinear-static` | `arc-length` | `transient` | `nonlinear-transient` | `staged`
    kind: String,
    displacements: Vec<f64>,
    #[serde(default)]
    velocities: Option<Vec<f64>>,
    #[serde(default)]
    load_factor: Option<f64>,
    #[serde(default)]
    initial_state: Option<ElementStateDto>,
    #[serde(default)]
    previous_state: Option<ElementStateDto>,
    /// 当前时间帧的时刻（时程反力/外部荷载求值所需）。
    #[serde(default)]
    time: Option<f64>,
    #[serde(default)]
    rayleigh_mass: Option<f64>,
    #[serde(default)]
    rayleigh_stiffness: Option<f64>,
    /// 非线性时程的 HHT-α（严格反力必需；α=0 为平均加速度 Newmark）。
    #[serde(default)]
    alpha: Option<f64>,
    /// 非线性时程首帧：没有上一帧历史，反力取当前帧残差。
    #[serde(default)]
    initial_frame: Option<bool>,
    /// 非线性时程上一帧历史；`alpha ≠ 0` 的非首帧必须提供。
    #[serde(default)]
    previous_frame: Option<PreviousFrameDto>,
    /// 时程该帧加速度（原样带出；缺省 = 不输出 `accelerations` 列，不补零）。
    #[serde(default)]
    accelerations: Option<Vec<f64>>,
    /// 悬链线索形采样点数（含两端；缺省 21，须 ≥ 2）。
    #[serde(default)]
    catenary_points_per_element: Option<usize>,
    /// `staged`：0 起的阶段下标（对应 `program:"staged"` 的 `beginStage` 顺序）。
    #[serde(default)]
    stage: Option<u32>,
    /// `staged`：0 起的阶段内成功步下标（仅用于回显/追溯；数据仍由调用方给出）。
    #[serde(default)]
    step: Option<u32>,
    /// `staged`：该阶段的安装构形 `u_act`（从 `stageUAct*` 列切出，
    /// 形状同 `ElementStateDto`；空阶段传空数组）。
    #[serde(default)]
    u_act: Option<ElementStateDto>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SteadyStateOptionsDto {
    frequencies: Vec<f64>,
    #[serde(default)]
    rayleigh_mass: Option<f64>,
    #[serde(default)]
    rayleigh_stiffness: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StagedOptionsDto {
    #[serde(default)]
    max_iter: Option<usize>,
    #[serde(default)]
    tolerance: Option<f64>,
    #[serde(default)]
    tol: Option<f64>,
    #[serde(default)]
    substeps: Option<usize>,
}

// ===========================================================================
// 求解入口
// ===========================================================================

/// 求解或报错。`analysis` 用**内核入口名**（`linear` / `modal` / `buckling` /
/// `pdelta` / `nonlinear` / `arc-length` / `transient` / `staged`），另接受 Bio
/// 的分析类型别名 `nonlinear-static` / `p-delta` / `time-history`；
/// `response-spectrum` 显式拒绝并提示用 `modal` + `participation`。
pub fn solve(
    state: &mut ProgramState,
    analysis: &str,
    options: Option<&Value>,
) -> Result<BuiltResult, SolveError> {
    // 派生恢复：不重新求解，用持久化的最小内变量恢复某一帧/荷载步的端力
    // （非线性静力另恢复反力）。模型程序必须与产出该结果的程序一致。
    if analysis == "step-recovery" {
        return match &*state {
            ProgramState::Model(model) => recover_step_entry(model, options),
            ProgramState::Staged(staged) => recover_staged_step_entry(staged, options),
        };
    }
    if analysis == "step-recovery-batch" {
        return match &*state {
            ProgramState::Model(model) => recover_step_batch_entry(model, options),
            ProgramState::Staged(_) => Err(SolveError::new(
                "unsupported_analysis",
                "step-recovery-batch is not available for a 'staged' program",
            )),
        };
    }
    let normalized = match analysis {
        "linear" | "linear-static" => "linear",
        "modal" => "modal",
        "buckling" => "buckling",
        "pdelta" | "p-delta" => "pdelta",
        "nonlinear" | "nonlinear-static" => "nonlinear",
        "arc-length" => "arc-length",
        "transient" | "time-history" => "transient",
        "nonlinear-transient" | "time-history-nonlinear" | "nonlinear-time-history" => {
            "nonlinear-transient"
        }
        "steady-state" | "harmonic" => "steady-state",
        "staged" | "staged-nonlinear" => "staged",
        "response-spectrum" => {
            return Err(SolveError::new(
                "unsupported_analysis",
                "analysis 'response-spectrum' is not a kernel entry: the sidecar provides \
                 modal participation factors (solve with analysis 'modal' and read \
                 participation.*); response-spectrum combination stays in the Bio TS layer",
            ))
        }
        other => {
            return Err(SolveError::new(
                "unsupported_analysis",
                format!(
                    "unsupported analysis '{other}'; expected \
                     linear|modal|buckling|pdelta|nonlinear|arc-length|transient|\
                     nonlinear-transient|steady-state|staged-nonlinear"
                ),
            ))
        }
    };

    match state {
        ProgramState::Staged(staged) => {
            if normalized != "staged" {
                return Err(SolveError::new(
                    "unsupported_analysis",
                    format!(
                        "analysis '{normalized}' is not available for a 'staged' program; \
                         a staged program only supports analysis 'staged'"
                    ),
                ));
            }
            let opts: StagedOptionsDto = parse_options("staged", options)?;
            solve_staged(staged, &opts)
        }
        ProgramState::Model(model) => {
            if normalized == "staged" {
                return Err(SolveError::new(
                    "unsupported_analysis",
                    "analysis 'staged' requires a model program of kind 'staged' \
                     (model.begin with program \"staged\")",
                ));
            }
            match normalized {
                "linear" => {
                    let opts: LinearOptions = parse_options("linear", options)?;
                    solve_linear_entry(model, &opts)
                }
                "modal" => {
                    let opts: ModalOptionsDto = parse_options("modal", options)?;
                    solve_modal_entry(model, &opts)
                }
                "buckling" => {
                    let opts: BucklingOptionsDto = parse_options("buckling", options)?;
                    solve_buckling_entry(model, &opts)
                }
                "pdelta" => {
                    let opts: PDeltaOptionsDto = parse_options("pdelta", options)?;
                    solve_pdelta_entry(model, &opts)
                }
                "nonlinear" => {
                    let opts: NonlinearOptionsDto = parse_options("nonlinear", options)?;
                    solve_nonlinear_entry(model, &opts)
                }
                "arc-length" => {
                    let opts: ArcLengthOptionsDto = parse_options("arc-length", options)?;
                    solve_arclength_entry(model, &opts)
                }
                "transient" => {
                    let opts: TransientOptionsDto = parse_options("transient", options)?;
                    solve_transient_entry(model, &opts)
                }
                "nonlinear-transient" => {
                    let opts: NonlinearTransientOptionsDto =
                        parse_options("nonlinear-transient", options)?;
                    solve_nonlinear_transient_entry(model, &opts)
                }
                "steady-state" => {
                    let opts: SteadyStateOptionsDto = parse_options("steady-state", options)?;
                    solve_steady_state_entry(model, &opts)
                }
                _ => unreachable!("analysis names are filtered above"),
            }
        }
    }
}

/// 解析一帧状态 DTO，做与列格式一致的长度/溢出检查。
fn parse_element_state(
    dto: Option<ElementStateDto>,
    what: &str,
) -> Result<Vec<fem_core::state::ElementState>, SolveError> {
    let Some(dto) = dto else {
        return Err(SolveError::options(format!(
            "step-recovery: 缺少 {what}（非线性恢复必须显式给出，空的初始状态也要传空数组）"
        )));
    };
    if dto.value_offsets.len() != dto.element_ids.len() + 1 {
        return Err(SolveError::options(format!(
            "step-recovery: {what}.valueOffsets 长度 {} 应为 elementIds+1 = {}",
            dto.value_offsets.len(),
            dto.element_ids.len() + 1
        )));
    }
    if dto.value_offsets.first().copied() != Some(0) {
        return Err(SolveError::options(format!(
            "step-recovery: {what}.valueOffsets[0] 必须为 0"
        )));
    }
    let mut seen = HashSet::with_capacity(dto.element_ids.len());
    for id in &dto.element_ids {
        if !seen.insert(*id) {
            return Err(SolveError::options(format!(
                "step-recovery: {what}.elementIds 出现重复单元 {id}"
            )));
        }
    }
    let mut out = Vec::with_capacity(dto.element_ids.len());
    for (i, id) in dto.element_ids.iter().enumerate() {
        let start = usize::try_from(dto.value_offsets[i])
            .map_err(|_| SolveError::options(format!("step-recovery: {what}.valueOffsets 溢出")))?;
        let end = usize::try_from(dto.value_offsets[i + 1])
            .map_err(|_| SolveError::options(format!("step-recovery: {what}.valueOffsets 溢出")))?;
        if end < start || end > dto.values.len() {
            return Err(SolveError::options(format!(
                "step-recovery: {what}.valueOffsets 区间 [{start}, {end}) 超出 values 长度 {}",
                dto.values.len()
            )));
        }
        out.push(fem_core::state::ElementState {
            element_id: *id,
            values: dto.values[start..end].to_vec(),
        });
    }
    if dto.value_offsets.last().copied().map(|v| v as usize) != Some(dto.values.len()) {
        return Err(SolveError::options(format!(
            "step-recovery: {what}.valueOffsets 末项必须等于 values 长度 {}",
            dto.values.len()
        )));
    }
    Ok(out)
}

/// 拒绝不属于当前 `step-recovery` `kind` 的跨类型字段，避免静默忽略调用方传错的选项。
fn reject_step_recovery_extra_fields(
    kind: &str,
    forbidden: &[(&str, bool)],
) -> Result<(), SolveError> {
    let extras: Vec<&str> = forbidden
        .iter()
        .filter_map(|(name, present)| (*present).then_some(*name))
        .collect();
    if !extras.is_empty() {
        return Err(SolveError::options(format!(
            "step-recovery: kind '{kind}' 不接受无关选项字段: {}",
            extras.join(", ")
        )));
    }
    Ok(())
}

/// `analysis: "step-recovery"` 的实际入口。
fn recover_step_entry(
    state: &ModelState,
    options: Option<&Value>,
) -> Result<BuiltResult, SolveError> {
    recover_step_entry_impl(state, options, true)
}

fn recover_step_entry_impl(
    state: &ModelState,
    options: Option<&Value>,
    include_extras: bool,
) -> Result<BuiltResult, SolveError> {
    let value = options.ok_or_else(|| SolveError::options("step-recovery 需要 options"))?;
    let opts: StepRecoveryOptionsDto = serde_json::from_value(value.clone())
        .map_err(|e| SolveError::options(format!("invalid step-recovery options: {e}")))?;
    let mut out = BuiltResult::new("step-recovery");
    out.meta("kind", json!(opts.kind))
        .meta("ndf", json!(state.model.ndf));
    match opts.kind.as_str() {
        "nonlinear-static" => {
            reject_step_recovery_extra_fields(
                "nonlinear-static",
                &[
                    ("velocities", opts.velocities.is_some()),
                    ("time", opts.time.is_some()),
                    ("rayleighMass", opts.rayleigh_mass.is_some()),
                    ("rayleighStiffness", opts.rayleigh_stiffness.is_some()),
                    ("alpha", opts.alpha.is_some()),
                    ("initialFrame", opts.initial_frame.is_some()),
                    ("previousFrame", opts.previous_frame.is_some()),
                    ("accelerations", opts.accelerations.is_some()),
                    ("stage", opts.stage.is_some()),
                    ("step", opts.step.is_some()),
                    ("uAct", opts.u_act.is_some()),
                ],
            )?;
            let load_factor = opts.load_factor.ok_or_else(|| {
                SolveError::options("step-recovery: nonlinear-static 需要 loadFactor")
            })?;
            if !load_factor.is_finite() {
                return Err(SolveError::options(
                    "step-recovery: loadFactor 必须是有限数",
                ));
            }
            let initial = parse_element_state(opts.initial_state, "initialState")?;
            let previous = parse_element_state(opts.previous_state, "previousState")?;
            let shape_points = opts
                .catenary_points_per_element
                .unwrap_or(fem_core::nonlinear::DEFAULT_CATENARY_SHAPE_POINTS);
            if !(2..=MAX_CATENARY_POINTS_PER_ELEMENT).contains(&shape_points) {
                return Err(SolveError::options(format!(
                    "step-recovery: catenaryPointsPerElement 必须在 2..={MAX_CATENARY_POINTS_PER_ELEMENT} 内，实际 {shape_points}"
                )));
            }
            let recovered = if include_extras {
                let recovery_options = fem_core::nonlinear::NonlinearStepRecoveryOptions {
                    catenary_shape_points: shape_points,
                };
                fem_core::nonlinear::recover_nonlinear_step_from_state_with_options(
                    &state.model,
                    &state.loads,
                    &initial,
                    &previous,
                    &opts.displacements,
                    load_factor,
                    &recovery_options,
                )
                .map_err(kernel_error)?
            } else {
                fem_core::nonlinear::recover_nonlinear_step_forces_from_state(
                    &state.model,
                    &state.loads,
                    &initial,
                    &previous,
                    &opts.displacements,
                    load_factor,
                )
                .map_err(kernel_error)?
            };
            out.f64("displacements", recovered.displacements)
                .f64("reactions", recovered.reactions)
                .f64("springForces", recovered.spring_forces);
            element_force_columns(&mut out, &recovered.element_forces, &state.records);
            out.meta("loadFactor", json!(load_factor));
            // 附加结果：只在模型本来会产出该字段时输出（无相关单元时省略，不补 0）。
            if let Some(stresses) = recovered.solid_stresses {
                append_prefixed(&mut out, "solidStresses", solid_stress_result(&stresses));
            }
            if let Some(skips) = recovered.solid_stresses_skipped {
                append_prefixed(
                    &mut out,
                    "solidStressesSkipped",
                    solid_stress_skipped_result(&skips),
                );
            }
            if let Some(membranes) = recovered.tension_membrane_forces {
                append_prefixed(
                    &mut out,
                    "tensionMembraneForces",
                    tension_membrane_result(&membranes),
                );
            }
            if let Some(cables) = recovered.catenary_forces {
                append_prefixed(&mut out, "catenaryForces", catenary_result(&cables));
            }
            if let Some(shapes) = recovered.catenary_shapes {
                append_prefixed(
                    &mut out,
                    "catenaryShapes",
                    catenary_shapes_result(&shapes, shape_points),
                );
            }
            Ok(out)
        }
        "arc-length" => {
            reject_step_recovery_extra_fields(
                "arc-length",
                &[
                    ("velocities", opts.velocities.is_some()),
                    ("time", opts.time.is_some()),
                    ("rayleighMass", opts.rayleigh_mass.is_some()),
                    ("rayleighStiffness", opts.rayleigh_stiffness.is_some()),
                    ("alpha", opts.alpha.is_some()),
                    ("initialFrame", opts.initial_frame.is_some()),
                    ("previousFrame", opts.previous_frame.is_some()),
                    ("accelerations", opts.accelerations.is_some()),
                    (
                        "catenaryPointsPerElement",
                        opts.catenary_points_per_element.is_some(),
                    ),
                    ("stage", opts.stage.is_some()),
                    ("step", opts.step.is_some()),
                    ("uAct", opts.u_act.is_some()),
                ],
            )?;
            let load_factor = opts
                .load_factor
                .ok_or_else(|| SolveError::options("step-recovery: arc-length 需要 loadFactor"))?;
            if !load_factor.is_finite() {
                return Err(SolveError::options(
                    "step-recovery: loadFactor 必须是有限数",
                ));
            }
            let initial = parse_element_state(opts.initial_state, "initialState")?;
            let previous = parse_element_state(opts.previous_state, "previousState")?;
            let recovered = fem_core::arclength::recover_arc_length_point_from_state(
                &state.model,
                &state.loads,
                &initial,
                &previous,
                &opts.displacements,
                load_factor,
            )
            .map_err(kernel_error)?;
            out.f64("displacements", recovered.displacements)
                .f64("reactions", recovered.reactions)
                .f64("springForces", recovered.spring_forces);
            element_force_columns(&mut out, &recovered.element_forces, &state.records);
            out.meta("loadFactor", json!(load_factor));
            Ok(out)
        }
        "transient" => {
            reject_step_recovery_extra_fields(
                "transient",
                &[
                    ("loadFactor", opts.load_factor.is_some()),
                    ("initialState", opts.initial_state.is_some()),
                    ("previousState", opts.previous_state.is_some()),
                    ("alpha", opts.alpha.is_some()),
                    ("initialFrame", opts.initial_frame.is_some()),
                    ("previousFrame", opts.previous_frame.is_some()),
                    (
                        "catenaryPointsPerElement",
                        opts.catenary_points_per_element.is_some(),
                    ),
                    ("stage", opts.stage.is_some()),
                    ("step", opts.step.is_some()),
                    ("uAct", opts.u_act.is_some()),
                ],
            )?;
            let velocities = opts
                .velocities
                .ok_or_else(|| SolveError::options("step-recovery: transient 需要 velocities"))?;
            let time = opts
                .time
                .ok_or_else(|| SolveError::options("step-recovery: transient 需要 time"))?;
            let rayleigh_mass = opts.rayleigh_mass.unwrap_or(0.0);
            let rayleigh_stiffness = opts.rayleigh_stiffness.unwrap_or(0.0);
            if !rayleigh_mass.is_finite() || !rayleigh_stiffness.is_finite() {
                return Err(SolveError::options(
                    "step-recovery: Rayleigh 阻尼系数必须是有限数",
                ));
            }
            let forces = fem_core::transient::recover_transient_step_from_state_with_acceleration(
                &state.model,
                &state.patterns,
                state.ground_motion.as_ref(),
                time,
                &opts.displacements,
                &velocities,
                rayleigh_mass,
                rayleigh_stiffness,
                opts.accelerations.as_deref(),
            )
            .map_err(kernel_error)?;
            out.f64("displacements", opts.displacements)
                .f64("velocities", velocities)
                .f64("reactions", forces.reactions)
                .f64("springForces", forces.spring_forces);
            element_force_columns(&mut out, &forces.element_forces, &state.records);
            if let Some(acc) = forces.accelerations {
                let acc_len = acc.len();
                out.f64("accelerations", acc)
                    .meta("accelerationLength", json!(acc_len));
            }
            out.meta("time", json!(time))
                .meta("rayleighMass", json!(rayleigh_mass))
                .meta("rayleighStiffness", json!(rayleigh_stiffness));
            Ok(out)
        }
        "nonlinear-transient" => {
            reject_step_recovery_extra_fields(
                "nonlinear-transient",
                &[
                    ("loadFactor", opts.load_factor.is_some()),
                    ("initialState", opts.initial_state.is_some()),
                    (
                        "catenaryPointsPerElement",
                        opts.catenary_points_per_element.is_some(),
                    ),
                    ("stage", opts.stage.is_some()),
                    ("step", opts.step.is_some()),
                    ("uAct", opts.u_act.is_some()),
                ],
            )?;
            let velocities = opts.velocities.ok_or_else(|| {
                SolveError::options("step-recovery: nonlinear-transient 需要 velocities")
            })?;
            let previous = parse_element_state(opts.previous_state, "previousState")?;
            let time = opts.time.ok_or_else(|| {
                SolveError::options("step-recovery: nonlinear-transient 需要 time")
            })?;
            let rayleigh_mass = opts.rayleigh_mass.unwrap_or(0.0);
            let rayleigh_stiffness = opts.rayleigh_stiffness.unwrap_or(0.0);
            if !rayleigh_mass.is_finite() || !rayleigh_stiffness.is_finite() {
                return Err(SolveError::options(
                    "step-recovery: Rayleigh 阻尼系数必须是有限数",
                ));
            }
            // 严格 HHT-α 反力必须知道求解时的 alpha；旧调用缺少它时显式报错，
            // 不回退到瞬时平衡近似。
            let alpha = opts.alpha.ok_or_else(|| {
                SolveError::options(
                    "step-recovery: nonlinear-transient 需要 alpha（严格 HHT-α 反力；α=0 为平均加速度）",
                )
            })?;
            let initial_frame = opts.initial_frame.unwrap_or(false);
            let previous_frame_data = match opts.previous_frame {
                Some(dto) => {
                    let state = parse_element_state(Some(dto.state), "previousFrame.state")?;
                    Some((dto.time, state, dto.displacements, dto.velocities))
                }
                None => None,
            };
            let previous_frame = previous_frame_data.as_ref().map(|(time, state, u, v)| {
                fem_core::nonlinear_transient::NonlinearTransientPreviousFrame {
                    time: *time,
                    previous_state: state.as_slice(),
                    displacements: u.as_slice(),
                    velocities: v.as_slice(),
                }
            });
            let forces =
                fem_core::nonlinear_transient::recover_nonlinear_transient_step_from_state_hht(
                    &state.model,
                    &state.patterns,
                    state.ground_motion.as_ref(),
                    time,
                    &previous,
                    &opts.displacements,
                    &velocities,
                    alpha,
                    rayleigh_mass,
                    rayleigh_stiffness,
                    initial_frame,
                    previous_frame.as_ref(),
                    opts.accelerations.as_deref(),
                )
                .map_err(kernel_error)?;
            out.f64("displacements", opts.displacements)
                .f64("velocities", velocities)
                .f64("reactions", forces.reactions)
                .f64("springForces", forces.spring_forces);
            element_force_columns(&mut out, &forces.element_forces, &state.records);
            if let Some(acc) = forces.accelerations {
                let acc_len = acc.len();
                out.f64("accelerations", acc)
                    .meta("accelerationLength", json!(acc_len));
            }
            out.meta("time", json!(time))
                .meta("rayleighMass", json!(rayleigh_mass))
                .meta("rayleighStiffness", json!(rayleigh_stiffness))
                .meta("alpha", json!(alpha))
                .meta("initialFrame", json!(initial_frame));
            Ok(out)
        }
        other => Err(SolveError::options(format!(
            "step-recovery: kind '{other}' 仅支持 \
             nonlinear-static | arc-length | transient | nonlinear-transient"
        ))),
    }
}

const MAX_CATENARY_POINTS_PER_ELEMENT: usize = 10_000;
const MAX_RECOVERY_BATCH_REQUESTS: usize = 4_096;

/// `analysis: "step-recovery-batch"` 的选项：一次恢复多个步/帧。
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct StepRecoveryBatchOptionsDto {
    requests: Vec<Value>,
}

fn built_f64_column(res: &BuiltResult, name: &str) -> Option<Vec<f64>> {
    match res.column(name) {
        Some(Column::F64(values)) => Some(values.clone()),
        _ => None,
    }
}

fn built_u32_column(res: &BuiltResult, name: &str) -> Option<Vec<u32>> {
    match res.column(name) {
        Some(Column::U32(values)) => Some(values.clone()),
        _ => None,
    }
}

/// `analysis: "step-recovery-batch"` 的实际入口：在同一模型程序上顺序恢复
/// 多个步/帧，结果按紧凑列返回（每项用 offsets 切分，与单步结果逐字段一致）。
///
/// 批量汇总公共结果字段（位移 / 速度 / 反力 / 弹簧力 / 端力）；应力查询、
/// 加速度等单步附加列请逐项调用 `step-recovery`（或先从结果列取）。
fn recover_step_batch_entry(
    state: &ModelState,
    options: Option<&Value>,
) -> Result<BuiltResult, SolveError> {
    let value = options.ok_or_else(|| SolveError::options("step-recovery-batch 需要 options"))?;
    let opts: StepRecoveryBatchOptionsDto = serde_json::from_value(value.clone())
        .map_err(|e| SolveError::options(format!("invalid step-recovery-batch options: {e}")))?;
    if opts.requests.is_empty() {
        return Err(SolveError::options(
            "step-recovery-batch: requests 不能为空",
        ));
    }
    if opts.requests.len() > MAX_RECOVERY_BATCH_REQUESTS {
        return Err(SolveError::new(
            "resource_limit",
            format!(
                "step-recovery-batch: requests 数量 {} 超过上限 {MAX_RECOVERY_BATCH_REQUESTS}",
                opts.requests.len()
            ),
        ));
    }
    let to_u32 = |len: usize, what: &str| -> Result<u32, SolveError> {
        u32::try_from(len).map_err(|_| {
            SolveError::new(
                "resource_limit",
                format!("step-recovery-batch: {what} 长度 {len} 超出 u32 上限"),
            )
        })
    };
    let mut displacement_offsets = vec![0u32];
    let mut displacements = Vec::new();
    let mut velocity_offsets = vec![0u32];
    let mut velocities = Vec::new();
    let mut reaction_offsets = vec![0u32];
    let mut reactions = Vec::new();
    let mut spring_force_offsets = vec![0u32];
    let mut spring_forces = Vec::new();
    let mut element_force_item_offsets = vec![0u32];
    let mut element_force_offsets = vec![0u32];
    let mut element_forces = Vec::new();
    let mut element_ids = Vec::new();
    let mut kinds = Vec::with_capacity(opts.requests.len());
    let mut items = Vec::with_capacity(opts.requests.len());

    for (index, request) in opts.requests.iter().enumerate() {
        let single = recover_step_entry_impl(state, Some(request), false).map_err(|e| {
            SolveError::new(
                e.code,
                format!("step-recovery-batch 第 {} 项: {}", index + 1, e.message),
            )
        })?;
        let kind = single
            .meta
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        displacements.extend(built_f64_column(&single, "displacements").unwrap_or_default());
        displacement_offsets.push(to_u32(displacements.len(), "displacements")?);
        velocities.extend(built_f64_column(&single, "velocities").unwrap_or_default());
        velocity_offsets.push(to_u32(velocities.len(), "velocities")?);
        reactions.extend(built_f64_column(&single, "reactions").unwrap_or_default());
        reaction_offsets.push(to_u32(reactions.len(), "reactions")?);
        spring_forces.extend(built_f64_column(&single, "springForces").unwrap_or_default());
        spring_force_offsets.push(to_u32(spring_forces.len(), "springForces")?);

        let single_forces = built_f64_column(&single, "elementForces").unwrap_or_default();
        let single_offsets = built_u32_column(&single, "elementForceOffsets").unwrap_or_default();
        let base = to_u32(element_forces.len(), "elementForces")?;
        element_forces.extend_from_slice(&single_forces);
        // 单步 offsets 以 0 起；批量按本项的全局值起点重基，每一项的每个单元
        // 追加一条累计偏移（与 `elementForces` 的条目一一对应）。
        for offset in single_offsets.iter().skip(1) {
            let rebased = base.checked_add(*offset).ok_or_else(|| {
                SolveError::new(
                    "resource_limit",
                    "step-recovery-batch: elementForceOffsets 超出 u32 上限",
                )
            })?;
            element_force_offsets.push(rebased);
        }
        element_ids.extend(built_u32_column(&single, "elementIds").unwrap_or_default());
        element_force_item_offsets.push(to_u32(element_ids.len(), "elementIds")?);

        kinds.push(kind.clone());
        let mut item = Map::new();
        item.insert("kind".to_string(), json!(kind));
        for key in [
            "loadFactor",
            "time",
            "rayleighMass",
            "rayleighStiffness",
            "alpha",
            "initialFrame",
        ] {
            if let Some(value) = single.meta.get(key) {
                if !value.is_null() {
                    item.insert(key.to_string(), value.clone());
                }
            }
        }
        items.push(Value::Object(item));
    }

    let (element_types, element_bases) = element_meta(&element_ids, &state.records);
    let mut out = BuiltResult::new("step-recovery-batch");
    out.f64("displacements", displacements)
        .u32("displacementOffsets", displacement_offsets)
        .f64("velocities", velocities)
        .u32("velocityOffsets", velocity_offsets)
        .f64("reactions", reactions)
        .u32("reactionOffsets", reaction_offsets)
        .f64("springForces", spring_forces)
        .u32("springForceOffsets", spring_force_offsets)
        .f64("elementForces", element_forces)
        .u32("elementForceOffsets", element_force_offsets)
        .u32("elementIds", element_ids)
        .u32("elementForceItemOffsets", element_force_item_offsets);
    out.meta("ndf", json!(state.model.ndf))
        .meta("batchCount", json!(opts.requests.len()))
        .meta("kinds", json!(kinds))
        .meta("items", json!(items))
        .meta("elementTypes", json!(element_types))
        .meta("elementBases", json!(element_bases));
    Ok(out)
}

/// `analysis: "step-recovery"` 的施工阶段入口：按阶段 + 成功步最小状态恢复。
///
/// 与非线性静力的区别：stage/step 的模型是**该阶段活动子模型**，端力还要
/// 扣安装构形 `u_act`；`u_act` 由调用方从 `stageUAct*` 列切出传入，其余
/// （自重、累计荷载、新增单元集合）由服务端按阶段程序重建。
fn recover_staged_step_entry(
    state: &StagedState,
    options: Option<&Value>,
) -> Result<BuiltResult, SolveError> {
    let value = options.ok_or_else(|| SolveError::options("step-recovery 需要 options"))?;
    let opts: StepRecoveryOptionsDto = serde_json::from_value(value.clone())
        .map_err(|e| SolveError::options(format!("invalid step-recovery options: {e}")))?;
    if opts.kind != "staged" {
        return Err(SolveError::options(format!(
            "step-recovery: kind '{}' 在 staged 程序上仅支持 'staged'",
            opts.kind
        )));
    }
    reject_step_recovery_extra_fields(
        "staged",
        &[
            ("velocities", opts.velocities.is_some()),
            ("initialState", opts.initial_state.is_some()),
            ("time", opts.time.is_some()),
            ("rayleighMass", opts.rayleigh_mass.is_some()),
            ("rayleighStiffness", opts.rayleigh_stiffness.is_some()),
            ("alpha", opts.alpha.is_some()),
            ("initialFrame", opts.initial_frame.is_some()),
            ("previousFrame", opts.previous_frame.is_some()),
            ("accelerations", opts.accelerations.is_some()),
            (
                "catenaryPointsPerElement",
                opts.catenary_points_per_element.is_some(),
            ),
        ],
    )?;
    let stage = opts
        .stage
        .ok_or_else(|| SolveError::options("step-recovery: staged 需要 stage（0 起）"))?
        as usize;
    if stage >= state.stage_count() {
        return Err(SolveError::options(format!(
            "step-recovery: stage {stage} 越界（staged 程序有 {} 个阶段，0 起）",
            state.stage_count()
        )));
    }
    let load_factor = opts.load_factor.ok_or_else(|| {
        SolveError::options("step-recovery: staged 需要 loadFactor（阶段内载荷因子）")
    })?;
    if !load_factor.is_finite() {
        return Err(SolveError::options(
            "step-recovery: loadFactor 必须是有限数",
        ));
    }
    let previous = parse_element_state(opts.previous_state, "previousState")?;
    let u_act = parse_element_state(opts.u_act, "uAct")?;
    // 阶段程序在服务端保存定义，这里重放阶段 0..=stage 的活动子模型与增量荷载。
    let models: Vec<(fem_core::model::Model, fem_core::analysis::Loads)> = (0..state.stage_count())
        .map(|k| state.build_stage(k))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| SolveError::new("invalid_model", e.message))?;
    let gravities = state.stage_gravities();
    let stages: Vec<StagedNonlinearStage<'_>> = models
        .iter()
        .enumerate()
        .map(|(k, (m, l))| StagedNonlinearStage {
            model: m,
            loads: l,
            gravity: gravities[k],
        })
        .collect();
    let u_act_map: Vec<(u32, Vec<f64>)> = u_act
        .into_iter()
        .map(|s| (s.element_id, s.values))
        .collect();
    let context =
        fem_core::staged::staged_stage_context(&stages, stage, u_act_map).map_err(kernel_error)?;
    let target_model = &models[stage].0;
    let recovered = fem_core::staged::recover_staged_step_from_state(
        target_model,
        &context,
        &previous,
        &opts.displacements,
        load_factor,
    )
    .map_err(kernel_error)?;
    let mut out = BuiltResult::new("step-recovery");
    out.meta("kind", json!(opts.kind))
        .meta("ndf", json!(target_model.ndf))
        .meta("stage", json!(stage))
        .meta("loadFactor", json!(load_factor));
    if let Some(step) = opts.step {
        out.meta("step", json!(step));
    }
    out.f64("displacements", recovered.displacements)
        .f64("reactions", recovered.reactions)
        .f64("springForces", recovered.spring_forces);
    element_force_columns(
        &mut out,
        &recovered.element_forces,
        &state.element_records(),
    );
    Ok(out)
}

fn solve_linear_entry(
    state: &mut super::ops::ModelState,
    opts: &LinearOptions,
) -> Result<BuiltResult, SolveError> {
    let gravity = opts.gravity.unwrap_or(0.0);
    if !gravity.is_finite() {
        return Err(SolveError::options(format!(
            "linear.gravity must be finite, got {gravity}"
        )));
    }
    let solver = opts.solver.as_deref().unwrap_or("direct");
    let reuse_factor = opts.reuse_factor.unwrap_or(false);
    let result = if reuse_factor {
        // 一次分解、逐工况复用：准备只做一次，之后每个工况只重建 RHS。
        // 数值路径固定为稀疏 LU（`FactorSolver::Direct`），与旧 `solver: direct/lu`
        // 逐位一致；ldlt / 迭代法的分解/预条件无法这样拆分。
        if !matches!(solver, "direct" | "lu") {
            return Err(SolveError::options(format!(
                "linear.reuseFactor requires solver 'direct' (or 'lu'); got '{solver}'"
            )));
        }
        if state.prepared_static.is_none() {
            let system = assemble_and_factor_for_cases(&state.model, FactorSolver::Direct)
                .map_err(kernel_error)?;
            state.prepared_static = Some(system);
        }
        let case = LinearCase {
            loads: &state.loads,
            gravity,
            // Phase 1 不支持按单元过滤自重（与 wasm 侧一致）。
            gravity_elements: None,
        };
        let outcome = {
            let system = state
                .prepared_static
                .as_ref()
                .expect("prepared_static was just populated");
            system.solve_case(&state.model, &case)
        };
        match outcome {
            Ok(result) => result,
            Err(e) => {
                // 结构失配（例如合法荷载 op 顺带改了 `Cable.eps0`，而 sidecar
                // 在这次 solve 之前没来得及清缓存）时丢弃缓存，下一次
                // `reuseFactor:true` 会自动重新准备，不会永久锁死。
                let stale = state
                    .prepared_static
                    .as_ref()
                    .map(|system| system.structure_matches(&state.model));
                if let Some(Err(structure_err)) = stale {
                    state.prepared_static = None;
                    return Err(match &structure_err {
                        FemError::Invalid(_) => SolveError::new(
                            "invalid_model",
                            format!("[{}] {structure_err}", structure_err.code()),
                        ),
                        _ => kernel_error(structure_err),
                    });
                }
                return Err(kernel_error(e));
            }
        }
    } else {
        match solver {
            "direct" | "lu" => solve_linear_with(&state.model, &state.loads, gravity),
            "ldlt" => {
                if gravity != 0.0 {
                    return Err(SolveError::options(
                        "linear.solver 'ldlt' does not support gravity; use 'direct'",
                    ));
                }
                solve_linear_ldlt(&state.model, &state.loads)
            }
            "amg" | "amg-pcg" | "iterative" => {
                if gravity != 0.0 {
                    return Err(SolveError::options(
                        "linear.solver 'amg-pcg' does not support gravity; use 'direct'",
                    ));
                }
                solve_linear_iterative(&state.model, &state.loads, &IterativeOptions::default())
            }
            other => {
                return Err(SolveError::options(format!(
                    "unknown linear solver '{other}'; expected direct|lu|ldlt|amg-pcg"
                )))
            }
        }
        .map_err(kernel_error)?
    };

    Ok(linear_built_result(state, result))
}

/// 把内核的线性结果装进协议结果列。单工况 `solve` 与 `solve.batch` 共用。
pub(super) fn linear_built_result(
    state: &ModelState,
    r: fem_core::analysis::LinearResult,
) -> BuiltResult {
    let mut out = BuiltResult::new("linear");
    out.f64("displacements", r.displacements)
        .f64("reactions", r.reactions)
        .f64("springForces", r.spring_forces)
        .f64("mpcForces", r.mpc_forces)
        .f64("mass", r.mass);
    element_force_columns(&mut out, &r.element_forces, &state.records);
    // 端部位移：CSR values + offsets（与端力共用 elementIds）
    let mut ed_values = Vec::new();
    let mut ed_offsets = Vec::with_capacity(r.element_end_displacements.len() + 1);
    ed_offsets.push(0u32);
    for ed in &r.element_end_displacements {
        ed_values.extend_from_slice(&ed.local);
        ed_offsets.push(ed_values.len() as u32);
    }
    out.f64("elementEndDisplacements", ed_values)
        .u32("elementEndDisplacementOffsets", ed_offsets)
        .u32(
            "autoConstrained",
            r.auto_constrained.iter().map(|&d| d as u32).collect(),
        )
        .u32(
            "autoLocalAxisNodes",
            r.auto_local_axes.iter().map(|a| a.node).collect(),
        )
        .f64("autoLocalAxes", auto_axes_flat(&r.auto_local_axes));
    out.meta("ndf", json!(state.model.ndf))
        .meta("nDofs", json!(r.n_dofs))
        .meta("nSystemDofs", json!(r.n_system_dofs));
    out
}

fn auto_axes_flat(axes: &[fem_core::analysis::AutoLocalAxis]) -> Vec<f64> {
    let mut out = Vec::with_capacity(axes.len() * 9);
    for a in axes {
        for row in &a.axes {
            out.extend_from_slice(row);
        }
    }
    out
}

fn solve_modal_entry(
    state: &super::ops::ModelState,
    opts: &ModalOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let mut mo = ModalOptions::default();
    if let Some(n) = opts.num_modes {
        mo.num_modes = n;
    }
    if let Some(n) = opts.max_iter {
        mo.max_iter = n;
    }
    if let Some(t) = opts.tol {
        mo.tol = t;
    }
    if let Some(n) = opts.subspace_extra {
        mo.subspace_extra = n;
    }
    if let Some(n) = opts.max_force_scalars {
        if n > u32::MAX as usize {
            return Err(SolveError::new(
                "invalid_options",
                format!(
                    "modal maxForceScalars must be <= {} (u32 CSR offset limit), got {n}",
                    u32::MAX
                ),
            ));
        }
        mo.force_max_scalars = Some(n);
    }
    let (r, mode_forces) = if opts.include_mode_forces {
        // F-05：与模态分析共用同一次悬链线预加载参考构形，避免二次预加载污染
        // `CatenaryCable + 塑性单元` 模型的塑性状态。
        let (r, forces) = solve_modal_with_forces(&state.model, &mo).map_err(kernel_error)?;
        (r, Some(forces))
    } else {
        (solve_modal(&state.model, &mo).map_err(kernel_error)?, None)
    };
    let (modes, mode_len) = flat_modes(&r.modes);
    let num_modes = r.modes.len();
    let mut out = BuiltResult::new("modal");
    out.f64("frequencies", r.frequencies)
        .f64("eigenvalues", r.eigenvalues)
        .f64("modes", modes)
        .u32(
            "autoConstrained",
            r.auto_constrained.iter().map(|&d| d as u32).collect(),
        )
        .u32(
            "autoLocalAxisNodes",
            r.auto_local_axes.iter().map(|a| a.node).collect(),
        )
        .f64("autoLocalAxes", auto_axes_flat(&r.auto_local_axes));
    if let Some(p) = &r.participation {
        let pm = p.factors.len() / 3;
        out.f64("participation.factors", p.factors.clone())
            .f64("participation.effectiveMass", p.effective_mass.clone())
            .f64("participation.cumulativeRatio", p.cumulative_ratio.clone())
            .f64(
                "participation.cumulativeRatios",
                cumulative_ratios(&p.effective_mass, &p.total_mass, pm),
            )
            .f64("participation.totalMass", p.total_mass.clone());
        out.meta("participation", json!({"numModes": pm, "numDirs": 3}));
    }
    out.meta("iterations", json!(r.iterations))
        .meta("converged", json!(r.converged))
        .meta("modeLength", json!(mode_len))
        .meta("numModes", json!(num_modes))
        .meta("ndf", json!(state.model.ndf));
    out.shape("modes", vec![num_modes, mode_len]);
    if out.column("participation.factors").is_some() {
        let pm = out
            .column("participation.factors")
            .map(Column::len)
            .unwrap_or(0)
            / 3;
        out.shape("participation.factors", vec![pm, 3])
            .shape("participation.effectiveMass", vec![pm, 3])
            .shape("participation.cumulativeRatios", vec![pm, 3]);
    }
    if let Some(forces) = &mode_forces {
        mode_force_columns(&mut out, forces, &state.records, state.model.n_dofs());
    }
    Ok(out)
}

fn solve_buckling_entry(
    state: &super::ops::ModelState,
    opts: &BucklingOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let mut bo = BucklingOptions::default();
    if let Some(n) = opts.num_modes {
        bo.num_modes = n;
    }
    if let Some(n) = opts.max_iter {
        bo.max_iter = n;
    }
    if let Some(t) = opts.tol {
        bo.tol = t;
    }
    let r = solve_buckling(&state.model, &state.loads, &bo).map_err(kernel_error)?;
    let (modes, mode_len) = flat_modes(&r.modes);
    let num_modes = r.modes.len();
    let mut out = BuiltResult::new("buckling");
    out.f64("factors", r.factors)
        .f64("modes", modes)
        .f64("referenceDisplacements", r.reference_displacements);
    out.meta("iterations", json!(r.iterations))
        .meta("converged", json!(r.converged))
        .meta("modeLength", json!(mode_len))
        .meta("numModes", json!(num_modes))
        .meta("ndf", json!(state.model.ndf));
    out.shape("modes", vec![num_modes, mode_len]);
    Ok(out)
}

fn solve_pdelta_entry(
    state: &super::ops::ModelState,
    opts: &PDeltaOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let max_iter = opts.max_iter.unwrap_or(20);
    let tolerance = resolve_tolerance("pdelta", opts.tol, opts.tolerance)?.unwrap_or(1e-6);
    let po = PDeltaOptions {
        max_iter: if max_iter == 0 { 20 } else { max_iter },
        tolerance: if tolerance > 0.0 { tolerance } else { 1e-6 },
    };
    let r = solve_p_delta(&state.model, &state.loads, &po).map_err(kernel_error)?;
    let mut out = BuiltResult::new("pdelta");
    out.f64("displacements", r.displacements)
        .f64("reactions", r.reactions)
        .f64("springForces", r.spring_forces);
    element_force_columns(&mut out, &r.element_forces, &state.records);
    out.meta("iterations", json!(r.iterations))
        .meta("converged", json!(r.converged))
        .meta("nearCritical", json!(r.near_critical))
        .meta("amplification", json!(r.amplification))
        .meta("negativePivots", json!(r.negative_pivots))
        .meta("ndf", json!(state.model.ndf));
    if let Some(v) = r.critical_factor_estimate {
        out.meta("criticalFactorEstimate", json!(v));
    }
    if let Some(w) = &r.warning {
        out.meta("warning", json!(w));
    }
    out.f64("iterationHistory", r.iteration_history);
    Ok(out)
}

fn solve_nonlinear_entry(
    state: &super::ops::ModelState,
    opts: &NonlinearOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let tolerance = resolve_tolerance("nonlinear", opts.tol, opts.tolerance)?.unwrap_or(1e-8);
    let no = NonlinearOptions {
        max_iter: match opts.max_iter {
            Some(n) if n > 0 => n,
            _ => 50,
        },
        tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
        // wasm 只暴露一个容差：关掉能量判据（与 `solveNonlinear` 一致）。
        energy_tol: 0.0,
        load_steps: match opts.load_steps {
            Some(n) if n > 0 => n,
            _ => 10,
        },
        max_cutbacks: 8,
    };
    let r = solve_static_nonlinear(&state.model, &state.loads, &no).map_err(kernel_error)?;
    let mut out = BuiltResult::new("nonlinear");
    out.f64("displacements", r.displacements)
        .f64("reactions", r.reactions)
        .f64("springForces", r.spring_forces);
    element_force_columns(&mut out, &r.element_forces, &state.records);
    step_state_columns(&mut out, &r.step_states);
    let mut residual_flat = Vec::new();
    let mut residual_offsets = Vec::with_capacity(r.residual_history.len() + 1);
    residual_offsets.push(0u32);
    for step in &r.residual_history {
        residual_flat.extend_from_slice(step);
        residual_offsets.push(residual_flat.len() as u32);
    }
    let mut step_load_factors: Vec<f64> = Vec::with_capacity(r.step_history.len());
    let mut step_displacements: Vec<f64> = Vec::new();
    for step in &r.step_history {
        step_load_factors.push(step.load_factor);
        step_displacements.extend_from_slice(&step.displacements);
    }
    out.u32(
        "stepIterations",
        r.step_iterations.iter().map(|&n| n as u32).collect(),
    )
    .f64("stepLoadFactors", step_load_factors)
    .f64("stepDisplacements", step_displacements)
    .f64("residualHistory", residual_flat)
    .u32("residualOffsets", residual_offsets)
    .u32(
        "negativePivots",
        r.negative_pivots
            .iter()
            .map(|&n| u32::try_from(n).unwrap_or(u32::MAX))
            .collect(),
    );
    out.meta("iterations", json!(r.total_iterations))
        .meta("steps", json!(r.steps))
        .meta("loadFactor", json!(r.load_factor))
        .meta("converged", json!(r.converged))
        .meta("instabilityDetected", json!(r.instability_detected))
        .meta("snapThroughSuspected", json!(r.snap_through_suspected))
        .meta("ndf", json!(state.model.ndf));
    if let Some(w) = &r.warning {
        out.meta("warning", json!(w));
    }
    // NOTE: `stepDisplacements` 按步行主序扁平，行宽 nDofs（ADR-0076 F-17）。
    out.shape(
        "stepDisplacements",
        vec![r.step_history.len(), state.model.n_dofs()],
    );
    Ok(out)
}

fn solve_arclength_entry(
    state: &super::ops::ModelState,
    opts: &ArcLengthOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let tolerance = resolve_tolerance("arc-length", opts.tol, opts.tolerance)?.unwrap_or(1e-8);
    let ao = ArcLengthOptions {
        max_steps: match opts.max_steps {
            Some(n) if n > 0 => n,
            _ => 100,
        },
        max_iter: match opts.max_iter {
            Some(n) if n > 0 => n,
            _ => 50,
        },
        tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
        psi: match opts.psi {
            Some(p) if p.is_finite() && p > 0.0 => p,
            _ => 0.1,
        },
        adaptive: true,
    };
    let r = solve_arc_length(&state.model, &state.loads, &ao).map_err(kernel_error)?;
    let ndof = state.model.n_dofs();
    let mut flat = Vec::with_capacity(r.path.len() * ndof);
    let mut point_reactions = Vec::with_capacity(r.path.len() * ndof);
    let mut point_spring_forces = Vec::with_capacity(r.path.len() * ndof);
    let mut lams = Vec::with_capacity(r.path.len());
    let mut norms = Vec::with_capacity(r.path.len());
    let mut point_iters = Vec::with_capacity(r.path.len());
    let mut point_np = Vec::with_capacity(r.path.len());
    for p in &r.path {
        flat.extend_from_slice(&p.displacements);
        point_reactions.extend_from_slice(&p.reactions);
        point_spring_forces.extend_from_slice(&p.spring_forces);
        lams.push(p.load_factor);
        let n2: f64 = p.displacements.iter().map(|v| v * v).sum();
        norms.push(n2.sqrt());
        point_iters.push(p.iterations as u32);
        point_np.push(u32::try_from(p.negative_pivots).unwrap_or(u32::MAX));
    }
    let last = r
        .path
        .last()
        .expect("arc-length path has at least the initial point");
    let mut out = BuiltResult::new("arc-length");
    out.f64("loadFactors", lams)
        .f64("displacements", flat)
        .f64("displacementNorms", norms)
        .u32("pointIterations", point_iters)
        .u32("negativePivots", point_np)
        .f64("arcLengths", r.arc_lengths.clone())
        .u32(
            "limitPoints",
            r.limit_points
                .iter()
                .map(|&k| u32::try_from(k).unwrap_or(u32::MAX))
                .collect(),
        )
        .f64("finalDisplacements", last.displacements.clone())
        .f64("finalReactions", last.reactions.clone())
        .f64("finalSpringForces", r.final_spring_forces.clone())
        // 按路径点（点行主序扁平，行宽 dofsPerPoint）：反力 / 弹簧力。
        // 端力不逐点重复保存，按点恢复走 `step-recovery` + `stepState*` 帧。
        .f64("reactions", point_reactions)
        .f64("springForces", point_spring_forces);
    element_force_columns(&mut out, &last.element_forces, &state.records);
    step_state_columns(&mut out, &r.step_states);
    out.meta("pointCount", json!(r.path.len()))
        .meta("dofsPerPoint", json!(ndof))
        .meta("steps", json!(r.steps))
        .meta("converged", json!(r.converged))
        .meta("instabilityDetected", json!(r.instability_detected))
        .meta("failedAttempts", json!(r.failed_attempts))
        .meta("retriedSteps", json!(r.retried_steps))
        .meta("iterations", json!(r.total_iterations))
        .meta("arcScale", json!(r.arc_scale))
        .meta("initialRadius", json!(r.initial_radius))
        .meta("ndf", json!(state.model.ndf));
    if let Some(f) = &r.failure {
        out.meta("failure", json!(f));
    }
    out.shape("displacements", vec![r.path.len(), ndof]);
    out.shape("reactions", vec![r.path.len(), ndof]);
    out.shape("springForces", vec![r.path.len(), ndof]);
    Ok(out)
}

fn solve_transient_entry(
    state: &super::ops::ModelState,
    opts: &TransientOptionsDto,
) -> Result<BuiltResult, SolveError> {
    if !opts.dt.is_finite() || opts.dt <= 0.0 {
        return Err(SolveError::options(format!(
            "transient.dt must be a positive finite number, got {}",
            opts.dt
        )));
    }
    if opts.steps == 0 {
        return Err(SolveError::options(
            "transient.steps must be >= 1".to_string(),
        ));
    }
    if !opts.rayleigh_mass.is_finite() || !opts.rayleigh_stiffness.is_finite() {
        return Err(SolveError::options(
            "transient Rayleigh damping coefficients must be finite".to_string(),
        ));
    }
    let to = TransientOptions {
        dt: opts.dt,
        steps: opts.steps,
        rayleigh_mass: opts.rayleigh_mass,
        rayleigh_stiffness: opts.rayleigh_stiffness,
        ground_motion: state.ground_motion.clone(),
        ..Default::default()
    };
    let r = solve_transient(&state.model, &state.patterns, &to).map_err(kernel_error)?;
    let n = state.model.n_dofs();
    let (disp, disp_len) = flat_history(&r.displacements);
    let (vel, vel_len) = flat_history(&r.velocities);
    let (acc, acc_len) = flat_history(&r.accelerations);
    let (spring, spring_len) = flat_history(&r.spring_forces);
    let rows = r.time.len();
    let mut out = BuiltResult::new("transient");
    out.f64("time", r.time)
        .f64("displacements", disp)
        .f64("velocities", vel)
        .f64("accelerations", acc)
        .f64("springForces", spring)
        .f64("energy", r.energy);
    out.shape("displacements", vec![rows, disp_len])
        .shape("velocities", vec![rows, vel_len])
        .shape("accelerations", vec![rows, acc_len])
        .shape("springForces", vec![rows, spring_len]);
    out.meta("ndf", json!(n))
        .meta("stateLength", json!(disp_len))
        .meta("velocityLength", json!(vel_len))
        .meta("accelerationLength", json!(acc_len))
        .meta("springForceLength", json!(spring_len))
        .meta("totalMs", json!(r.total_ms));
    Ok(out)
}

fn solve_nonlinear_transient_entry(
    state: &super::ops::ModelState,
    opts: &NonlinearTransientOptionsDto,
) -> Result<BuiltResult, SolveError> {
    if !opts.dt.is_finite() || opts.dt <= 0.0 {
        return Err(SolveError::options(format!(
            "nonlinear-transient.dt must be a positive finite number, got {}",
            opts.dt
        )));
    }
    if opts.steps == 0 {
        return Err(SolveError::options(
            "nonlinear-transient.steps must be >= 1".to_string(),
        ));
    }
    if !opts.rayleigh_mass.is_finite() || !opts.rayleigh_stiffness.is_finite() {
        return Err(SolveError::options(
            "nonlinear-transient Rayleigh damping coefficients must be finite".to_string(),
        ));
    }
    let tolerance =
        resolve_tolerance("nonlinear-transient", opts.tol, opts.tolerance)?.unwrap_or(1e-8);
    let max_iter = match opts.max_iter {
        Some(0) => {
            return Err(SolveError::options(
                "nonlinear-transient.maxIter must be >= 1".to_string(),
            ));
        }
        Some(n) => n,
        None => 30,
    };
    let to = NonlinearTransientOptions {
        dt: opts.dt,
        steps: opts.steps,
        rayleigh_mass: opts.rayleigh_mass,
        rayleigh_stiffness: opts.rayleigh_stiffness,
        alpha: opts.alpha.unwrap_or(-0.05),
        max_iter,
        tolerance,
        ground_motion: state.ground_motion.clone(),
        ..Default::default()
    };
    let r = solve_nonlinear_transient(&state.model, &state.patterns, &to).map_err(kernel_error)?;
    let (disp, disp_len) = flat_history(&r.displacements);
    let (vel, vel_len) = flat_history(&r.velocities);
    let (acc, acc_len) = flat_history(&r.accelerations);
    let (spring, spring_len) = flat_history(&r.spring_forces);
    let rows = r.time.len();
    let mut out = BuiltResult::new("nonlinear-transient");
    out.f64("time", r.time)
        .f64("displacements", disp)
        .f64("velocities", vel)
        .f64("accelerations", acc)
        .f64("springForces", spring)
        .f64("energy", r.energy);
    step_state_columns(&mut out, &r.step_states);
    let mut link_width = 0usize;
    let mut link_flat = Vec::new();
    for step in &r.link_forces {
        link_width = link_width.max(step.len());
        link_flat.extend_from_slice(step);
    }
    out.f64("linkForces", link_flat);
    out.shape("displacements", vec![rows, disp_len])
        .shape("velocities", vec![rows, vel_len])
        .shape("accelerations", vec![rows, acc_len])
        .shape("springForces", vec![rows, spring_len]);
    if link_width > 0 {
        out.shape("linkForces", vec![rows, link_width]);
    }
    out.u32("linkElementIds", r.link_element_ids);
    out.meta("linkKinds", json!(r.link_kinds))
        .meta("ndf", json!(state.model.ndf))
        .meta("stateLength", json!(disp_len))
        .meta("velocityLength", json!(vel_len))
        .meta("accelerationLength", json!(acc_len))
        .meta("springForceLength", json!(spring_len))
        .meta("linkForceLength", json!(link_width))
        .meta("alpha", json!(r.alpha))
        .meta("cutbacks", json!(r.cutbacks))
        .meta("totalMs", json!(r.total_ms));
    Ok(out)
}

fn solve_steady_state_entry(
    state: &super::ops::ModelState,
    opts: &SteadyStateOptionsDto,
) -> Result<BuiltResult, SolveError> {
    let so = SteadyStateOptions {
        rayleigh_mass: opts.rayleigh_mass.unwrap_or(0.0),
        rayleigh_stiffness: opts.rayleigh_stiffness.unwrap_or(0.0),
    };
    let r = solve_steady_state(
        &state.model,
        &state.loads,
        &state.patterns,
        state.ground_motion.as_ref(),
        &opts.frequencies,
        &so,
    )
    .map_err(kernel_error)?;
    let n = state.model.n_dofs();
    let nfreq = r.points.len();
    let mut freq = Vec::with_capacity(nfreq);
    let mut dr = Vec::with_capacity(nfreq * n);
    let mut di = Vec::with_capacity(nfreq * n);
    let mut vr = Vec::with_capacity(nfreq * n);
    let mut vi = Vec::with_capacity(nfreq * n);
    let mut ar = Vec::with_capacity(nfreq * n);
    let mut ai = Vec::with_capacity(nfreq * n);
    let mut amp = Vec::with_capacity(nfreq * n);
    let mut ph = Vec::with_capacity(nfreq * n);
    for p in r.points {
        freq.push(p.frequency);
        dr.extend_from_slice(&p.displacement_real);
        di.extend_from_slice(&p.displacement_imag);
        vr.extend_from_slice(&p.velocity_real);
        vi.extend_from_slice(&p.velocity_imag);
        ar.extend_from_slice(&p.acceleration_real);
        ai.extend_from_slice(&p.acceleration_imag);
        amp.extend_from_slice(&p.displacement_amplitude);
        ph.extend_from_slice(&p.displacement_phase);
    }
    let mut out = BuiltResult::new("steady-state");
    out.f64("frequencies", freq)
        .f64("displacements", dr)
        .f64("displacementsImag", di)
        .f64("velocities", vr)
        .f64("velocitiesImag", vi)
        .f64("accelerations", ar)
        .f64("accelerationsImag", ai)
        .f64("displacementAmplitude", amp)
        .f64("displacementPhase", ph);
    for name in [
        "displacements",
        "displacementsImag",
        "velocities",
        "velocitiesImag",
        "accelerations",
        "accelerationsImag",
        "displacementAmplitude",
        "displacementPhase",
    ] {
        out.shape(name, vec![nfreq, n]);
    }
    out.meta("ndf", json!(state.model.ndf))
        .meta("frequencies", json!(nfreq))
        .meta("totalMs", json!(r.total_ms));
    Ok(out)
}

fn solve_staged(
    state: &super::ops::StagedState,
    opts: &StagedOptionsDto,
) -> Result<BuiltResult, SolveError> {
    if state.stage_count() == 0 {
        return Err(SolveError::new(
            "invalid_model",
            "staged program has no construction stage: call beginStage(gravity) at least once",
        ));
    }
    let models: Vec<(fem_core::model::Model, fem_core::analysis::Loads)> = (0..state.stage_count())
        .map(|k| state.build_stage(k))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| SolveError::new("invalid_model", e.message))?;
    let gravities = state.stage_gravities();
    let stages: Vec<StagedNonlinearStage<'_>> = models
        .iter()
        .enumerate()
        .map(|(k, (m, l))| StagedNonlinearStage {
            model: m,
            loads: l,
            gravity: gravities[k],
        })
        .collect();
    let tolerance =
        resolve_tolerance("staged-nonlinear", opts.tol, opts.tolerance)?.unwrap_or(1e-8);
    let so = StagedNonlinearOptions {
        max_iter: match opts.max_iter {
            Some(n) if n > 0 => n,
            _ => 50,
        },
        tolerance: if tolerance > 0.0 { tolerance } else { 1e-8 },
        substeps: match opts.substeps {
            Some(n) if n > 0 => n,
            _ => 4,
        },
    };
    let r = solve_staged_nonlinear(&stages, &so).map_err(kernel_error)?;

    let dofs = models.first().map(|(m, _)| m.n_dofs()).unwrap_or(0);
    let mut displacements = Vec::new();
    let mut reactions = Vec::new();
    let mut spring_forces = Vec::new();
    let mut iterations = Vec::with_capacity(r.stages.len());
    let mut activated = Vec::new();
    let mut activated_offsets = Vec::with_capacity(r.stages.len() + 1);
    activated_offsets.push(0u32);
    let mut forces: Vec<fem_core::analysis::ElementForces> = Vec::new();
    let mut stage_offsets = Vec::with_capacity(r.stages.len() + 1);
    stage_offsets.push(0u32);
    // 阶段内步（线性阶段只有 1 步 = 阶段末；非线性阶段逐成功增量步）。
    let mut step_load_factors = Vec::new();
    let mut step_iterations = Vec::new();
    let mut step_displacements = Vec::new();
    let mut step_reactions = Vec::new();
    let mut step_spring_forces = Vec::new();
    let mut step_stage_offsets = Vec::with_capacity(r.stages.len() + 1);
    step_stage_offsets.push(0u32);
    let mut step_force_values = Vec::new();
    let mut step_force_offsets = vec![0u32];
    let mut step_force_ids = Vec::new();
    let mut step_element_offsets = vec![0u32];
    let mut step_states_all: Vec<Vec<fem_core::state::ElementState>> = Vec::new();
    let mut total_steps = 0usize;
    // 每阶段安装构形（恢复阶段内步端力需要）。
    let mut u_act_ids = Vec::new();
    let mut u_act_value_offsets = vec![0u32];
    let mut u_act_values = Vec::new();
    let mut u_act_stage_offsets = Vec::with_capacity(r.stages.len() + 1);
    u_act_stage_offsets.push(0u32);
    for s in &r.stages {
        displacements.extend_from_slice(&s.displacements);
        reactions.extend_from_slice(&s.reactions);
        spring_forces.extend_from_slice(&s.spring_forces);
        iterations.push(s.iterations as u32);
        activated.extend_from_slice(&s.activated);
        activated_offsets.push(activated.len() as u32);
        forces.extend(s.element_forces.iter().cloned());
        stage_offsets.push(forces.len() as u32);
        if s.steps.len() != s.step_states.len() {
            return Err(SolveError::new(
                "solve_failed",
                format!(
                    "staged result has {} steps but {} minimal state snapshots for one stage",
                    s.steps.len(),
                    s.step_states.len()
                ),
            ));
        }
        for (step, state) in s.steps.iter().zip(s.step_states.iter()) {
            step_load_factors.push(step.load_factor);
            step_iterations.push(step.iterations as u32);
            step_displacements.extend_from_slice(&step.displacements);
            step_reactions.extend_from_slice(&step.reactions);
            step_spring_forces.extend_from_slice(&step.spring_forces);
            for ef in &step.element_forces {
                step_force_values.extend_from_slice(&ef.local);
                step_force_offsets.push(step_force_values.len() as u32);
                step_force_ids.push(ef.element_id);
            }
            step_element_offsets.push(step_force_ids.len() as u32);
            step_states_all.push(state.clone());
            total_steps += 1;
        }
        step_stage_offsets.push(total_steps as u32);
        for (id, values) in &s.context.u_act {
            u_act_ids.push(*id);
            u_act_values.extend_from_slice(values);
            u_act_value_offsets.push(u_act_values.len() as u32);
        }
        u_act_stage_offsets.push(u_act_ids.len() as u32);
    }
    // 结果元数据里的 types/bases 需要按每段（阶段 × 活动单元）记录。
    let records: Vec<ElemRecord> = state.element_records();
    let mut out = BuiltResult::new("staged");
    out.f64("displacements", displacements)
        .f64("reactions", reactions)
        .f64("springForces", spring_forces)
        .u32("iterations", iterations)
        .u32("activated", activated)
        .u32("activatedOffsets", activated_offsets);
    element_force_columns(&mut out, &forces, &records);
    // 阶段结果的 wasm 字段名是 `elementForceBases` / `elementForceTypes`；与统一的
    // `elementTypes` / `elementBases` 同时给出（同一份数据，便于两类消费者）。
    if let Value::Object(map) = &mut out.meta {
        let types = map.get("elementTypes").cloned();
        let bases = map.get("elementBases").cloned();
        if let Some(t) = types {
            map.insert("elementForceTypes".to_string(), t);
        }
        if let Some(b) = bases {
            map.insert("elementForceBases".to_string(), b);
        }
    }
    out.u32("elementForceStageOffsets", stage_offsets);
    // ---- 阶段内步结果（位移/反力/弹簧力/端力/迭代/载荷因子）----
    let (step_types, step_bases) = element_meta(&step_force_ids, &records);
    out.f64("stepLoadFactors", step_load_factors)
        .u32("stepIterations", step_iterations)
        .f64("stepDisplacements", step_displacements)
        .f64("stepReactions", step_reactions)
        .f64("stepSpringForces", step_spring_forces)
        .u32("stepStageOffsets", step_stage_offsets)
        .f64("stepElementForces", step_force_values)
        .u32("stepElementForceOffsets", step_force_offsets)
        .u32("stepElementIds", step_force_ids)
        .u32("stepElementOffsets", step_element_offsets);
    if let Value::Object(map) = &mut out.meta {
        map.insert("stepElementForceTypes".to_string(), json!(step_types));
        map.insert("stepElementForceBases".to_string(), json!(step_bases));
        map.insert("stepElementTypes".to_string(), json!(step_types));
        map.insert("stepElementBases".to_string(), json!(step_bases));
    }
    step_state_columns(&mut out, &step_states_all);
    // ---- 每阶段安装构形（供 staged step-recovery 的 uAct 选项）----
    out.f64("stageUActValues", u_act_values)
        .u32("stageUActElementIds", u_act_ids)
        .u32("stageUActValueOffsets", u_act_value_offsets)
        .u32("stageUActStageOffsets", u_act_stage_offsets);
    let final_disp = r
        .stages
        .last()
        .map(|s| s.displacements.clone())
        .unwrap_or_default();
    let final_react = r
        .stages
        .last()
        .map(|s| s.reactions.clone())
        .unwrap_or_default();
    out.f64("finalDisplacements", final_disp)
        .f64("finalReactions", final_react);
    out.meta("dofs", json!(dofs))
        .meta("stageCount", json!(r.stages.len()))
        .meta("converged", json!(r.converged))
        .meta("stepCount", json!(total_steps));
    out.shape("displacements", vec![r.stages.len(), dofs])
        .shape("reactions", vec![r.stages.len(), dofs])
        .shape("springForces", vec![r.stages.len(), dofs])
        .shape("stepDisplacements", vec![total_steps, dofs])
        .shape("stepReactions", vec![total_steps, dofs])
        .shape("stepSpringForces", vec![total_steps, dofs]);
    Ok(out)
}

// ===========================================================================
// 派生查询（固体应力 / 张拉膜结果 / 悬链线索力与索形）
// ===========================================================================

/// 从求解结果列中取位移向量（`arc-length` / `staged` 取末态）。
pub fn displacement_vector(
    columns: &[(String, Column)],
    analysis: &str,
) -> Result<Vec<f64>, SolveError> {
    let preferred: &[&str] = match analysis {
        "arc-length" | "staged" => &["finalDisplacements", "displacements"],
        _ => &["displacements"],
    };
    for name in preferred {
        if let Some((_, Column::F64(v))) = columns.iter().find(|(n, _)| n == name) {
            return Ok(v.clone());
        }
    }
    Err(SolveError::new(
        "invalid_query",
        format!(
            "result of analysis '{analysis}' has no displacement column usable for a derived query"
        ),
    ))
}

/// 从求解结果列或元数据中取载荷因子（`arc-length` 取末态 `loadFactors`，
/// `step-recovery` 取其 `meta.loadFactor`，其余恒为 1.0）。
fn result_load_factor(
    columns: &[(String, Column)],
    analysis: &str,
    source_load_factor: Option<f64>,
) -> Result<f64, SolveError> {
    if analysis == "arc-length" {
        let Some((_, Column::F64(lams))) = columns.iter().find(|(n, _)| n == "loadFactors") else {
            return Ok(1.0);
        };
        let Some(&last) = lams.last() else {
            return Ok(1.0);
        };
        if !last.is_finite() {
            return Err(SolveError::new(
                "invalid_query",
                format!("arc-length result has non-finite final load factor {last}"),
            ));
        }
        return Ok(last);
    }
    if analysis == "step-recovery" {
        if let Some(lam) = source_load_factor {
            if !lam.is_finite() {
                return Err(SolveError::new(
                    "invalid_query",
                    format!("step-recovery result has non-finite loadFactor {lam}"),
                ));
            }
            return Ok(lam);
        }
    }
    Ok(1.0)
}

/// 校验源结果分析类型是否支持该派生查询（显式白名单，避免误读频域实部或批量结果）。
fn ensure_query_source_analysis(kind: &str, analysis: &str) -> Result<(), SolveError> {
    let allowed = match kind {
        "shell-stresses" => matches!(
            analysis,
            "linear"
                | "pdelta"
                | "nonlinear"
                | "arc-length"
                | "transient"
                | "nonlinear-transient"
                | "step-recovery"
        ),
        "solid-stresses" | "tension-membrane" | "catenary" | "catenary-shape" => matches!(
            analysis,
            "linear" | "pdelta" | "nonlinear" | "arc-length" | "step-recovery"
        ),
        _ => true,
    };
    if !allowed {
        return Err(SolveError::new(
            "invalid_query",
            format!("derived query '{kind}' is not supported on results of analysis '{analysis}'"),
        ));
    }
    Ok(())
}

/// 派生查询入口：`kind` = `solid-stresses` | `tension-membrane` | `shell-stresses` |
/// `catenary` | `catenary-shape`。`catenary-shape` 的采样参数放在 `args`
/// `{catenaryElementIds, pointsPerElement}`；`shell-stresses` 的逐步选择参数放在
/// `args` `{stepIndex}`（非线性静力/弧长的成功荷载步/路径点，0 起）或 `{frameIndex}`
/// （时程/非线性时程的时间帧，0 起；`stepIndex` 也接受为同义）。其它查询不接受
/// `args`。
pub fn query(
    state: &ProgramState,
    kind: &str,
    analysis: &str,
    from_columns: &[(String, Column)],
    source_load_factor: Option<f64>,
    args: Option<&Value>,
) -> Result<BuiltResult, SolveError> {
    let model_state = match state {
        ProgramState::Model(m) => m,
        ProgramState::Staged(_) => {
            return Err(SolveError::new(
                "invalid_query",
                "derived queries are not available on 'staged' programs",
            ))
        }
    };
    ensure_query_source_analysis(kind, analysis)?;
    match kind {
        "solid-stresses" => {
            reject_query_args(kind, args)?;
            let disp = displacement_vector(from_columns, analysis)?;
            let (stresses, skips) = model_state
                .model
                .solid_stresses_with_skips(&disp)
                .map_err(kernel_error)?;
            let mut out = solid_stress_result(&stresses);
            if !skips.is_empty() {
                let skipped_ids: Vec<u32> = skips.iter().map(|s| s.element).collect();
                let skipped_kinds: Vec<&str> = skips.iter().map(|s| s.kind).collect();
                let skipped_reasons: Vec<&str> = skips.iter().map(|s| s.reason()).collect();
                out.meta("skippedElementIds", json!(skipped_ids))
                    .meta("skippedKinds", json!(skipped_kinds))
                    .meta("skippedReasons", json!(skipped_reasons));
            }
            Ok(out)
        }
        "tension-membrane" => {
            reject_query_args(kind, args)?;
            let disp = displacement_vector(from_columns, analysis)?;
            let results = model_state
                .model
                .tension_membrane_results(&disp)
                .map_err(kernel_error)?;
            Ok(tension_membrane_result(&results))
        }
        "shell-stresses" => {
            let shell_disp =
                shell_displacement_vector(&model_state.model, from_columns, analysis, args)?;
            let results = model_state
                .model
                .shell_stresses(&shell_disp)
                .map_err(kernel_error)?;
            Ok(shell_stress_result(&results))
        }
        "catenary" => {
            reject_query_args(kind, args)?;
            let disp = displacement_vector(from_columns, analysis)?;
            let lam = result_load_factor(from_columns, analysis, source_load_factor)?;
            let results = model_state
                .model
                .catenary_results_at(&disp, lam)
                .map_err(kernel_error)?;
            Ok(catenary_result(&results))
        }
        "catenary-shape" => {
            let shape_args = parse_catenary_shape_args(args)?;
            let disp = displacement_vector(from_columns, analysis)?;
            let lam = result_load_factor(from_columns, analysis, source_load_factor)?;
            catenary_shape_query(model_state, &disp, lam, &shape_args)
        }
        other => Err(SolveError::new(
            "invalid_query",
            format!(
                "unknown query kind '{other}'; expected \
                 solid-stresses|tension-membrane|shell-stresses|catenary|catenary-shape"
            ),
        )),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CatenaryShapeArgs {
    catenary_element_ids: Vec<u32>,
    points_per_element: usize,
}

fn parse_catenary_shape_args(args: Option<&Value>) -> Result<CatenaryShapeArgs, SolveError> {
    let value = match args {
        Some(value) if !value.is_null() => value,
        _ => {
            return Err(SolveError::new(
                "invalid_query",
                "query kind 'catenary-shape' requires args \
                 {catenaryElementIds, pointsPerElement}",
            ))
        }
    };
    let parsed: CatenaryShapeArgs = serde_json::from_value(value.clone()).map_err(|e| {
        SolveError::new("invalid_query", format!("invalid catenary-shape args: {e}"))
    })?;
    if parsed.catenary_element_ids.contains(&0) {
        return Err(SolveError::new(
            "invalid_query",
            "catenary-shape args.catenaryElementIds must contain positive element ids",
        ));
    }
    if !(2..=MAX_CATENARY_POINTS_PER_ELEMENT).contains(&parsed.points_per_element) {
        return Err(SolveError::new(
            "invalid_query",
            format!(
                "catenary-shape args.pointsPerElement must be in 2..={MAX_CATENARY_POINTS_PER_ELEMENT}, got {}",
                parsed.points_per_element
            ),
        ));
    }
    Ok(parsed)
}

fn reject_query_args(kind: &str, args: Option<&Value>) -> Result<(), SolveError> {
    if args.is_some_and(|value| !value.is_null()) {
        return Err(SolveError::new(
            "invalid_query",
            format!("query kind '{kind}' takes no args"),
        ));
    }
    Ok(())
}

fn catenary_shape_query(
    model_state: &super::ops::ModelState,
    disp: &[f64],
    load_factor: f64,
    args: &CatenaryShapeArgs,
) -> Result<BuiltResult, SolveError> {
    let mut ids = Vec::with_capacity(args.catenary_element_ids.len());
    let mut offsets = Vec::with_capacity(args.catenary_element_ids.len() + 1);
    let mut points = Vec::new();
    offsets.push(0u32);
    for &id in &args.catenary_element_ids {
        let sampled = model_state
            .model
            .sample_catenary_points_at(id, disp, args.points_per_element, load_factor)
            .map_err(kernel_error)?;
        ids.push(id);
        for point in &sampled {
            points.extend_from_slice(point);
        }
        offsets.push((points.len() / 3) as u32);
    }
    Ok(catenary_shape_result(
        ids,
        offsets,
        points,
        args.points_per_element,
    ))
}

/// 把一份结果（列 / 形状 / 标量 meta）以 `prefix.*` 的形式并入另一个结果。
///
/// 逐步恢复把完整结果的附加字段（`solidStresses` 等）与端力 / 反力放在同一
/// `result.open` 里；列名用点分前缀避免与 `elementIds` 等既有列冲突。
fn append_prefixed(out: &mut BuiltResult, prefix: &str, src: BuiltResult) {
    let BuiltResult {
        columns,
        shapes,
        meta,
        analysis: _,
    } = src;
    for (name, column) in columns {
        out.columns.push((format!("{prefix}.{name}"), column));
    }
    for (name, dims) in shapes {
        out.shapes.push((format!("{prefix}.{name}"), dims));
    }
    if let (Value::Object(dst), Value::Object(src_meta)) = (&mut out.meta, meta) {
        for (key, value) in src_meta {
            dst.insert(format!("{prefix}.{key}"), value);
        }
    }
}

/// 不能恢复应力的实体单元清单（`solidStressesSkipped`）：显式列出而不是省略。
fn solid_stress_skipped_result(skips: &[fem_core::solid_stress::SolidStressSkip]) -> BuiltResult {
    let mut out = BuiltResult::new("step-recovery");
    let ids: Vec<u32> = skips.iter().map(|s| s.element).collect();
    let kinds: Vec<&str> = skips.iter().map(|s| s.kind).collect();
    let reasons: Vec<&str> = skips.iter().map(|s| s.reason()).collect();
    out.u32("elementIds", ids);
    out.meta("kinds", json!(kinds))
        .meta("reasons", json!(reasons));
    out
}

/// 悬链线索形恢复结果：`[element][point]` 展平（每点 3 个全局坐标）。
fn catenary_shapes_result(
    shapes: &[fem_core::element::catenary::CatenaryShape],
    points_per_element: usize,
) -> BuiltResult {
    let mut ids = Vec::with_capacity(shapes.len());
    let mut offsets = Vec::with_capacity(shapes.len() + 1);
    let mut points = Vec::new();
    offsets.push(0u32);
    for shape in shapes {
        ids.push(shape.element);
        for point in &shape.points {
            points.extend_from_slice(point);
        }
        offsets.push((points.len() / 3) as u32);
    }
    catenary_shape_result(ids, offsets, points, points_per_element)
}

fn catenary_shape_result(
    ids: Vec<u32>,
    offsets: Vec<u32>,
    points: Vec<f64>,
    points_per_element: usize,
) -> BuiltResult {
    let mut out = BuiltResult::new("query.catenary-shape");
    let point_count = points.len() / 3;
    out.u32("elementIds", ids)
        .u32("pointOffsets", offsets)
        .f64("points", points);
    out.meta("pointsPerElement", json!(points_per_element))
        .meta("pointCount", json!(point_count));
    out.shape("points", vec![point_count, 3]);
    out
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ShellStressArgs {
    #[serde(default)]
    step_index: Option<usize>,
    #[serde(default)]
    frame_index: Option<usize>,
}

/// 为 `shell-stresses` 取位移：支持完整结果、非线性静力的按步选择、时程的按帧选择。
fn shell_displacement_vector(
    model: &fem_core::model::Model,
    columns: &[(String, Column)],
    analysis: &str,
    args: Option<&Value>,
) -> Result<Vec<f64>, SolveError> {
    let parsed: Option<ShellStressArgs> = match args {
        None | Some(Value::Null) => None,
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| {
            SolveError::new(
                "invalid_query",
                format!("shell-stresses args 无效（仅接受 stepIndex / frameIndex）: {e}"),
            )
        })?),
    };
    let (step_index, frame_index) = parsed
        .map(|a| (a.step_index, a.frame_index))
        .unwrap_or((None, None));
    if step_index.is_some() && frame_index.is_some() {
        return Err(SolveError::new(
            "invalid_query",
            "shell-stresses args 不能同时给 stepIndex 与 frameIndex",
        ));
    }
    let n = model.n_dofs();
    let col = |name: &str| -> Option<&Vec<f64>> {
        columns.iter().find_map(|(n, c)| match c {
            Column::F64(v) if n == name => Some(v),
            _ => None,
        })
    };
    let row_at = |name: &str, index: usize, what: &str| -> Result<Vec<f64>, SolveError> {
        let v = col(name).ok_or_else(|| {
            SolveError::new(
                "invalid_query",
                format!(
                    "result of analysis '{analysis}' has no '{name}' column for shell-stresses"
                ),
            )
        })?;
        if n == 0 || v.len() % n != 0 || v.is_empty() {
            return Err(SolveError::new(
                "invalid_query",
                format!(
                    "column '{name}' length {} is not a whole number of displacement rows (nDofs = {n})",
                    v.len()
                ),
            ));
        }
        let rows = v.len() / n;
        if index >= rows {
            return Err(SolveError::new(
                "invalid_query",
                format!("{what} {index} out of range (available rows: {rows})"),
            ));
        }
        Ok(v[index * n..(index + 1) * n].to_vec())
    };
    match analysis {
        "nonlinear" => {
            if let Some(i) = step_index {
                return row_at("stepDisplacements", i, "stepIndex");
            }
            if let Some(i) = frame_index {
                return Err(SolveError::new(
                    "invalid_query",
                    format!("shell-stresses: 非线性静力按步请用 stepIndex（收到 frameIndex={i}）"),
                ));
            }
            Ok(col("displacements")
                .ok_or_else(|| {
                    SolveError::new(
                        "invalid_query",
                        "result of analysis 'nonlinear' has no displacement column usable for a derived query",
                    )
                })?
                .clone())
        }
        "arc-length" => {
            if let Some(i) = step_index {
                return row_at("displacements", i, "stepIndex");
            }
            if let Some(i) = frame_index {
                return Err(SolveError::new(
                    "invalid_query",
                    format!("shell-stresses: 弧长法按路径点请用 stepIndex（收到 frameIndex={i}）"),
                ));
            }
            col("finalDisplacements")
                .or_else(|| col("displacements"))
                .cloned()
                .ok_or_else(|| {
                    SolveError::new(
                        "invalid_query",
                        "result of analysis 'arc-length' has no displacement column usable for a derived query",
                    )
                })
        }
        "transient" | "nonlinear-transient" => {
            let idx = frame_index.or(step_index);
            match idx {
                Some(i) => row_at("displacements", i, "frameIndex"),
                None => {
                    let v = col("displacements").ok_or_else(|| {
                        SolveError::new(
                            "invalid_query",
                            format!("result of analysis '{analysis}' has no displacement column"),
                        )
                    })?;
                    if n == 0 || v.len() % n != 0 || v.is_empty() {
                        return Err(SolveError::new(
                            "invalid_query",
                            format!(
                                "displacement column length {} is not a whole number of rows (nDofs = {n})",
                                v.len()
                            ),
                        ));
                    }
                    let last = v.len() / n - 1;
                    row_at("displacements", last, "frameIndex")
                }
            }
        }
        _ => {
            if step_index.is_some() || frame_index.is_some() {
                return Err(SolveError::new(
                    "invalid_query",
                    format!(
                        "shell-stresses: analysis '{analysis}' 不支持按步/按帧选择（仅 nonlinear / arc-length / transient / nonlinear-transient）"
                    ),
                ));
            }
            Ok(col("displacements")
                .ok_or_else(|| {
                    SolveError::new(
                        "invalid_query",
                        format!(
                            "result of analysis '{analysis}' has no displacement column usable for a derived query"
                        ),
                    )
                })?
                .clone())
        }
    }
}

fn shell_stress_result(stresses: &[fem_core::shell_stress::ShellElementStress]) -> BuiltResult {
    use fem_core::shell_stress::ShellStressPoint;
    let mut out = BuiltResult::new("query.shell-stresses");
    let mut ids = Vec::with_capacity(stresses.len());
    let mut kinds = Vec::with_capacity(stresses.len());
    let mut thickness = Vec::with_capacity(stresses.len());
    let mut axes = Vec::with_capacity(stresses.len() * 9);
    let mut has_membrane = Vec::with_capacity(stresses.len());
    let mut has_bending = Vec::with_capacity(stresses.len());
    let mut point_offsets = Vec::with_capacity(stresses.len() + 1);
    point_offsets.push(0u32);
    let mut xi = Vec::new();
    let mut eta = Vec::new();
    let mut mem_stress = Vec::new();
    let mut mem_force = Vec::new();
    let mut moments = Vec::new();
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    let mut vm_top = Vec::new();
    let mut vm_bottom = Vec::new();
    let mut c_xi = Vec::with_capacity(stresses.len());
    let mut c_eta = Vec::with_capacity(stresses.len());
    let mut c_mem_stress = Vec::with_capacity(stresses.len() * 3);
    let mut c_mem_force = Vec::with_capacity(stresses.len() * 3);
    let mut c_moments = Vec::with_capacity(stresses.len() * 3);
    let mut c_top = Vec::with_capacity(stresses.len() * 3);
    let mut c_bottom = Vec::with_capacity(stresses.len() * 3);
    let mut c_vm_top = Vec::with_capacity(stresses.len());
    let mut c_vm_bottom = Vec::with_capacity(stresses.len());

    let push_opt = |v: Option<[f64; 3]>, dst: &mut Vec<f64>| {
        match v {
            Some(a) => dst.extend_from_slice(&a),
            // NaN 明确表示"该分量不适用"（纯板无膜 / 纯膜无弯曲），不是 0。
            None => dst.extend_from_slice(&[f64::NAN; 3]),
        }
    };
    let push_point = |p: &ShellStressPoint,
                      xi: &mut Vec<f64>,
                      eta: &mut Vec<f64>,
                      mem_stress: &mut Vec<f64>,
                      mem_force: &mut Vec<f64>,
                      moments: &mut Vec<f64>,
                      top: &mut Vec<f64>,
                      bottom: &mut Vec<f64>,
                      vm_top: &mut Vec<f64>,
                      vm_bottom: &mut Vec<f64>| {
        xi.push(p.xi);
        eta.push(p.eta);
        push_opt(p.membrane, mem_stress);
        push_opt(p.membrane_forces, mem_force);
        push_opt(p.bending_moments, moments);
        top.extend_from_slice(&p.sigma_top);
        bottom.extend_from_slice(&p.sigma_bottom);
        vm_top.push(p.von_mises_top);
        vm_bottom.push(p.von_mises_bottom);
    };

    for s in stresses {
        ids.push(s.element);
        kinds.push(s.kind.as_str().to_string());
        thickness.push(s.thickness);
        for row in &s.local_axes {
            axes.extend_from_slice(row);
        }
        has_membrane.push(u32::from(s.has_membrane));
        has_bending.push(u32::from(s.has_bending));
        for p in &s.points {
            push_point(
                p,
                &mut xi,
                &mut eta,
                &mut mem_stress,
                &mut mem_force,
                &mut moments,
                &mut top,
                &mut bottom,
                &mut vm_top,
                &mut vm_bottom,
            );
        }
        point_offsets.push(xi.len() as u32);
        c_xi.push(s.centroid.xi);
        c_eta.push(s.centroid.eta);
        push_opt(s.centroid.membrane, &mut c_mem_stress);
        push_opt(s.centroid.membrane_forces, &mut c_mem_force);
        push_opt(s.centroid.bending_moments, &mut c_moments);
        c_top.extend_from_slice(&s.centroid.sigma_top);
        c_bottom.extend_from_slice(&s.centroid.sigma_bottom);
        c_vm_top.push(s.centroid.von_mises_top);
        c_vm_bottom.push(s.centroid.von_mises_bottom);
    }
    let point_count = xi.len();
    let element_count = ids.len();
    out.u32("elementIds", ids)
        .u32("pointOffsets", point_offsets)
        .f64("xi", xi)
        .f64("eta", eta)
        .f64("membraneStresses", mem_stress)
        .f64("membraneForces", mem_force)
        .f64("bendingMoments", moments)
        .f64("sigmaTop", top)
        .f64("sigmaBottom", bottom)
        .f64("vonMisesTop", vm_top)
        .f64("vonMisesBottom", vm_bottom)
        .u32("elementHasMembrane", has_membrane)
        .u32("elementHasBending", has_bending)
        .f64("elementThickness", thickness)
        .f64("localAxes", axes)
        .f64("centroidXi", c_xi)
        .f64("centroidEta", c_eta)
        .f64("centroidMembraneStresses", c_mem_stress)
        .f64("centroidMembraneForces", c_mem_force)
        .f64("centroidBendingMoments", c_moments)
        .f64("centroidSigmaTop", c_top)
        .f64("centroidSigmaBottom", c_bottom)
        .f64("centroidVonMisesTop", c_vm_top)
        .f64("centroidVonMisesBottom", c_vm_bottom);
    out.meta("kinds", json!(kinds))
        .meta("elementCount", json!(element_count))
        .meta("pointCount", json!(point_count))
        .meta(
            "units",
            json!({
                "stress": "Pa",
                "membraneForce": "N/m",
                "bendingMoment": "N.m/m",
                "length": "m",
                "note": "membraneForces/bendingMoments 为 NaN 表示该单元无对应刚度；sigmaTop=+e3 侧，sigmaBottom=-e3 侧"
            }),
        );
    out.shape("membraneStresses", vec![point_count, 3])
        .shape("membraneForces", vec![point_count, 3])
        .shape("bendingMoments", vec![point_count, 3])
        .shape("sigmaTop", vec![point_count, 3])
        .shape("sigmaBottom", vec![point_count, 3])
        .shape("localAxes", vec![element_count, 9])
        .shape("centroidMembraneStresses", vec![element_count, 3])
        .shape("centroidMembraneForces", vec![element_count, 3])
        .shape("centroidBendingMoments", vec![element_count, 3])
        .shape("centroidSigmaTop", vec![element_count, 3])
        .shape("centroidSigmaBottom", vec![element_count, 3]);
    out
}

fn solid_stress_result(stresses: &[fem_core::solid_stress::SolidElementStress]) -> BuiltResult {
    use fem_core::solid_stress::SolidStressPoint;
    let mut out = BuiltResult::new("query.solid-stresses");
    let mut ids = Vec::with_capacity(stresses.len());
    let mut point_offsets = Vec::with_capacity(stresses.len() + 1);
    point_offsets.push(0u32);
    let mut xi = Vec::new();
    let mut eta = Vec::new();
    let mut zeta = Vec::new();
    let mut sigmas = Vec::new();
    let mut von_mises = Vec::new();
    let mut eqp = Vec::new();
    let mut plastic = Vec::new();
    let mut kinds = Vec::new();
    let mut centroid_sigmas = Vec::new();
    let mut centroid_vm = Vec::new();
    let mut centroid_eqp = Vec::new();
    let mut centroid_plastic = Vec::new();
    let mut centroid_xi = Vec::new();
    let mut centroid_eta = Vec::new();
    let mut centroid_zeta = Vec::new();
    let mut any_plasticity = false;

    let push_point = |p: &SolidStressPoint,
                      xi: &mut Vec<f64>,
                      eta: &mut Vec<f64>,
                      zeta: &mut Vec<f64>,
                      sigmas: &mut Vec<f64>,
                      vm: &mut Vec<f64>,
                      eqp: &mut Vec<f64>,
                      plastic: &mut Vec<u32>| {
        xi.push(p.xi);
        eta.push(p.eta);
        zeta.push(p.zeta);
        sigmas.extend_from_slice(&p.sigma);
        vm.push(p.von_mises);
        eqp.push(p.equivalent_plastic_strain.unwrap_or(f64::NAN));
        plastic.push(u32::from(
            p.equivalent_plastic_strain.is_some_and(|e| e > 0.0),
        ));
    };

    for s in stresses {
        ids.push(s.element);
        kinds.push(s.kind.as_str().to_string());
        for p in &s.points {
            if p.equivalent_plastic_strain.is_some() {
                any_plasticity = true;
            }
            push_point(
                p,
                &mut xi,
                &mut eta,
                &mut zeta,
                &mut sigmas,
                &mut von_mises,
                &mut eqp,
                &mut plastic,
            );
        }
        point_offsets.push(xi.len() as u32);
        if s.centroid.equivalent_plastic_strain.is_some() {
            any_plasticity = true;
        }
        centroid_xi.push(s.centroid.xi);
        centroid_eta.push(s.centroid.eta);
        centroid_zeta.push(s.centroid.zeta);
        centroid_sigmas.extend_from_slice(&s.centroid.sigma);
        centroid_vm.push(s.centroid.von_mises);
        centroid_eqp.push(s.centroid.equivalent_plastic_strain.unwrap_or(f64::NAN));
        centroid_plastic.push(u32::from(
            s.centroid
                .equivalent_plastic_strain
                .is_some_and(|e| e > 0.0),
        ));
    }

    let point_count = xi.len();
    let element_count = ids.len();
    out.u32("elementIds", ids)
        .u32("pointOffsets", point_offsets)
        .f64("xi", xi)
        .f64("eta", eta)
        .f64("zeta", zeta)
        .f64("sigmas", sigmas)
        .f64("vonMises", von_mises)
        .f64("equivalentPlasticStrains", eqp)
        .u32("plastic", plastic)
        .f64("centroidXi", centroid_xi)
        .f64("centroidEta", centroid_eta)
        .f64("centroidZeta", centroid_zeta)
        .f64("centroidSigmas", centroid_sigmas)
        .f64("centroidVonMises", centroid_vm)
        .f64("centroidEquivalentPlasticStrains", centroid_eqp)
        .u32("centroidPlastic", centroid_plastic);
    out.meta("kinds", json!(kinds))
        .meta("hasPlasticity", json!(any_plasticity));
    out.shape("sigmas", vec![point_count, 6]);
    out.shape("centroidSigmas", vec![element_count, 6]);
    out
}

fn tension_membrane_result(
    results: &[fem_core::element::tension_membrane::TensionMembraneResult],
) -> BuiltResult {
    let mut out = BuiltResult::new("query.tension-membrane");
    let mut ids = Vec::with_capacity(results.len());
    let mut nx = Vec::with_capacity(results.len());
    let mut ny = Vec::with_capacity(results.len());
    let mut nxy = Vec::with_capacity(results.len());
    let mut sigma_x = Vec::with_capacity(results.len());
    let mut sigma_y = Vec::with_capacity(results.len());
    let mut tau_xy = Vec::with_capacity(results.len());
    let mut pmax = Vec::with_capacity(results.len());
    let mut pmin = Vec::with_capacity(results.len());
    let mut area = Vec::with_capacity(results.len());
    let mut slack = Vec::with_capacity(results.len());
    for r in results {
        ids.push(r.element);
        nx.push(r.nx);
        ny.push(r.ny);
        nxy.push(r.nxy);
        sigma_x.push(r.sigma_x);
        sigma_y.push(r.sigma_y);
        tau_xy.push(r.tau_xy);
        pmax.push(r.principal[0]);
        pmin.push(r.principal[1]);
        area.push(r.area);
        slack.push(u32::from(r.slack));
    }
    out.u32("elementIds", ids)
        .f64("nx", nx)
        .f64("ny", ny)
        .f64("nxy", nxy)
        .f64("sigmaX", sigma_x)
        .f64("sigmaY", sigma_y)
        .f64("tauXY", tau_xy)
        .f64("principalMax", pmax)
        .f64("principalMin", pmin)
        .f64("area", area)
        .u32("slack", slack);
    out
}

fn catenary_result(results: &[fem_core::element::catenary::CatenaryElementResult]) -> BuiltResult {
    use fem_core::element::catenary::CatenaryState;
    let mut out = BuiltResult::new("query.catenary");
    let mut ids = Vec::with_capacity(results.len());
    let mut end_force_1 = Vec::with_capacity(results.len() * 3);
    let mut end_force_2 = Vec::with_capacity(results.len() * 3);
    let mut tension_1 = Vec::with_capacity(results.len());
    let mut tension_2 = Vec::with_capacity(results.len());
    let mut min_tension = Vec::with_capacity(results.len());
    let mut slack = Vec::with_capacity(results.len());
    for item in results {
        let r = &item.response;
        ids.push(item.element);
        end_force_1.extend_from_slice(&r.end_force_1);
        end_force_2.extend_from_slice(&r.end_force_2);
        tension_1.push(r.tension_1);
        tension_2.push(r.tension_2);
        min_tension.push(r.min_tension);
        slack.push(u32::from(r.state == CatenaryState::Slack));
    }
    let count = results.len();
    out.u32("elementIds", ids)
        .f64("endForce1", end_force_1)
        .f64("endForce2", end_force_2)
        .f64("tension1", tension_1)
        .f64("tension2", tension_2)
        .f64("minTension", min_tension)
        .u32("slack", slack);
    out.shape("endForce1", vec![count, 3]);
    out.shape("endForce2", vec![count, 3]);
    out
}

#[cfg(test)]
mod kernel_error_tests {
    use super::kernel_error;
    use fem_core::FemError;

    /// 既有分析入口的 `INVALID_MODEL` 必须保持旧协议的 `solve_failed`；
    /// 只有批量结构失配由 `solve_linear_entry` 的 reuse 分支单独映射为
    /// `invalid_model`（见 sidecar_v2 集成测试）。
    #[test]
    fn kernel_error_keeps_existing_analysis_error_codes() {
        let e = kernel_error(FemError::Invalid("nonlinear/iterative/arc/buckling".into()));
        assert_eq!(e.code, "solve_failed");
        assert!(
            e.message.starts_with("[INVALID_MODEL]"),
            "message 必须保留内核原文：{}",
            e.message
        );

        let e = kernel_error(FemError::NotImplemented("unsupported"));
        assert_eq!(e.code, "unsupported_feature");
        let e = kernel_error(FemError::NotImplementedOwned("unsupported".into()));
        assert_eq!(e.code, "unsupported_feature");
        let e = kernel_error(FemError::InvalidOptions("bad option".into()));
        assert_eq!(e.code, "invalid_options");
        let e = kernel_error(FemError::SingularMatrix("singular".into()));
        assert_eq!(e.code, "solve_failed");
    }
}
