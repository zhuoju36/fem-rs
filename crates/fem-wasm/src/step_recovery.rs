//! WASM 侧的**逐步恢复**（`stepRecovery`）绑定。
//!
//! 与 native sidecar 的 `analysis: "step-recovery"` 同语义：不重新求解，只从
//! 已保存的最小单元内变量 + 该步位移（时程还包括速度）恢复端力、反力与
//! 弹簧力。`kind` 支持 `nonlinear-static` / `transient` / `nonlinear-transient`；
//! 非线性时程的严格 HHT-α 反力还需要 `alpha` / 可选 `initialFrame` /
//! `previousFrame`。

use fem_core::analysis::Loads;
use fem_core::model::Model;
use fem_core::state::ElementState;
use fem_core::transient::{GroundMotion, LoadPattern};
use fem_core::FemError;
use js_sys::{Float64Array, Uint32Array};
use serde_json::Value;
use wasm_bindgen::prelude::*;

fn invalid(message: impl Into<String>) -> FemError {
    FemError::InvalidOptions(message.into())
}

fn parse_error(detail: impl Into<String>) -> FemError {
    invalid(format!("invalid step-recovery options: {}", detail.into()))
}

/// 一帧的已提交单元状态输入 DTO（与 sidecar `stepState*` 列切出来的结构同构）。
#[derive(Debug, Clone)]
pub(crate) struct ElementStateInput {
    pub element_ids: Vec<u32>,
    pub value_offsets: Vec<u32>,
    pub values: Vec<f64>,
}

/// 非线性时程 HHT-α 需要的上一帧历史（对应 sidecar 的 `previousFrame`）。
#[derive(Debug, Clone)]
pub(crate) struct PreviousFrameInput {
    pub time: f64,
    pub displacements: Vec<f64>,
    pub velocities: Vec<f64>,
    pub state: ElementStateInput,
}

/// `stepRecovery(optionsJson)` 的选项。
#[derive(Debug, Clone)]
pub(crate) struct StepRecoveryOptions {
    pub kind: String,
    pub displacements: Vec<f64>,
    pub velocities: Option<Vec<f64>>,
    pub load_factor: Option<f64>,
    pub initial_state: Option<ElementStateInput>,
    pub previous_state: Option<ElementStateInput>,
    pub time: Option<f64>,
    pub rayleigh_mass: Option<f64>,
    pub rayleigh_stiffness: Option<f64>,
    /// 非线性时程 HHT-α 参数（α=0 为平均加速度 Newmark）。
    pub alpha: Option<f64>,
    /// 非线性时程首帧标志（缺省 false）。
    pub initial_frame: Option<bool>,
    /// 非线性时程上一帧历史（`alpha ≠ 0` 的非首帧必须提供）。
    pub previous_frame: Option<PreviousFrameInput>,
}

fn as_object<'a>(
    value: &'a Value,
    what: &str,
) -> Result<&'a serde_json::Map<String, Value>, FemError> {
    value
        .as_object()
        .ok_or_else(|| parse_error(format!("{what} 必须是 JSON 对象")))
}

fn parse_f64(value: &Value, field: &str) -> Result<f64, FemError> {
    value
        .as_f64()
        .ok_or_else(|| parse_error(format!("字段 `{field}` 必须是数字")))
}

fn parse_f64_array(value: &Value, field: &str) -> Result<Vec<f64>, FemError> {
    let array = value
        .as_array()
        .ok_or_else(|| parse_error(format!("字段 `{field}` 必须是数字数组")))?;
    let mut out = Vec::with_capacity(array.len());
    for item in array {
        out.push(
            item.as_f64()
                .ok_or_else(|| parse_error(format!("字段 `{field}` 必须是数字数组")))?,
        );
    }
    Ok(out)
}

fn parse_u32_array(value: &Value, field: &str) -> Result<Vec<u32>, FemError> {
    let array = value
        .as_array()
        .ok_or_else(|| parse_error(format!("字段 `{field}` 必须是整数数组")))?;
    let mut out = Vec::with_capacity(array.len());
    for item in array {
        let n = item
            .as_u64()
            .ok_or_else(|| parse_error(format!("字段 `{field}` 必须是非负整数数组")))?;
        out.push(
            u32::try_from(n).map_err(|_| parse_error(format!("字段 `{field}` 超出 u32 范围")))?,
        );
    }
    Ok(out)
}

fn parse_element_state_input(value: &Value, what: &str) -> Result<ElementStateInput, FemError> {
    let obj = as_object(value, what)?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "elementIds" | "valueOffsets" | "values") {
            return Err(parse_error(format!(
                "{what} 包含未知字段 '{key}'（仅支持 elementIds / valueOffsets / values）"
            )));
        }
    }
    let element_ids = parse_u32_array(
        obj.get("elementIds")
            .ok_or_else(|| parse_error(format!("{what} 缺少 elementIds")))?,
        "elementIds",
    )?;
    let value_offsets = parse_u32_array(
        obj.get("valueOffsets")
            .ok_or_else(|| parse_error(format!("{what} 缺少 valueOffsets")))?,
        "valueOffsets",
    )?;
    let values = parse_f64_array(
        obj.get("values")
            .ok_or_else(|| parse_error(format!("{what} 缺少 values")))?,
        "values",
    )?;
    Ok(ElementStateInput {
        element_ids,
        value_offsets,
        values,
    })
}

/// 解析 `stepRecovery` 的 JSON 选项（字段名与 native sidecar 一致）。
pub(crate) fn parse_step_recovery_options(json: &str) -> Result<StepRecoveryOptions, FemError> {
    let value: Value =
        serde_json::from_str(json).map_err(|e| parse_error(format!("JSON 解析失败：{e}")))?;
    let obj = as_object(&value, "optionsJson")?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "kind"
                | "displacements"
                | "velocities"
                | "loadFactor"
                | "initialState"
                | "previousState"
                | "time"
                | "rayleighMass"
                | "rayleighStiffness"
                | "alpha"
                | "initialFrame"
                | "previousFrame"
        ) {
            return Err(parse_error(format!("unknown field `{key}`")));
        }
    }
    let kind = obj
        .get("kind")
        .ok_or_else(|| parse_error("missing field `kind`"))?
        .as_str()
        .ok_or_else(|| parse_error("字段 `kind` 必须是字符串"))?
        .to_string();
    let displacements = parse_f64_array(
        obj.get("displacements")
            .ok_or_else(|| parse_error("missing field `displacements`"))?,
        "displacements",
    )?;
    let velocities = match obj.get("velocities") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64_array(v, "velocities")?),
    };
    let load_factor = match obj.get("loadFactor") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64(v, "loadFactor")?),
    };
    let initial_state = match obj.get("initialState") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_element_state_input(v, "initialState")?),
    };
    let previous_state = match obj.get("previousState") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_element_state_input(v, "previousState")?),
    };
    let time = match obj.get("time") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64(v, "time")?),
    };
    let rayleigh_mass = match obj.get("rayleighMass") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64(v, "rayleighMass")?),
    };
    let rayleigh_stiffness = match obj.get("rayleighStiffness") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64(v, "rayleighStiffness")?),
    };
    let alpha = match obj.get("alpha") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_f64(v, "alpha")?),
    };
    let initial_frame = match obj.get("initialFrame") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_bool()
                .ok_or_else(|| parse_error("字段 `initialFrame` 必须是布尔值"))?,
        ),
    };
    let previous_frame = match obj.get("previousFrame") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let frame = as_object(v, "previousFrame")?;
            for key in frame.keys() {
                if !matches!(
                    key.as_str(),
                    "time" | "displacements" | "velocities" | "state"
                ) {
                    return Err(parse_error(format!(
                        "previousFrame 包含未知字段 '{key}'（仅支持 time / displacements / velocities / state）"
                    )));
                }
            }
            let time = parse_f64(
                frame
                    .get("time")
                    .ok_or_else(|| parse_error("previousFrame 缺少 time"))?,
                "previousFrame.time",
            )?;
            let displacements = parse_f64_array(
                frame
                    .get("displacements")
                    .ok_or_else(|| parse_error("previousFrame 缺少 displacements"))?,
                "previousFrame.displacements",
            )?;
            let velocities = parse_f64_array(
                frame
                    .get("velocities")
                    .ok_or_else(|| parse_error("previousFrame 缺少 velocities"))?,
                "previousFrame.velocities",
            )?;
            let state = parse_element_state_input(
                frame
                    .get("state")
                    .ok_or_else(|| parse_error("previousFrame 缺少 state"))?,
                "previousFrame.state",
            )?;
            Some(PreviousFrameInput {
                time,
                displacements,
                velocities,
                state,
            })
        }
    };
    Ok(StepRecoveryOptions {
        kind,
        displacements,
        velocities,
        load_factor,
        initial_state,
        previous_state,
        time,
        rayleigh_mass,
        rayleigh_stiffness,
        alpha,
        initial_frame,
        previous_frame,
    })
}

/// 解析一帧状态 DTO，做与 sidecar `parse_element_state` 一致的长度/溢出检查。
fn parse_element_state(
    dto: Option<&ElementStateInput>,
    what: &str,
) -> Result<Vec<ElementState>, FemError> {
    let Some(dto) = dto else {
        return Err(invalid(format!(
            "step-recovery: 缺少 {what}（非线性恢复必须显式给出，空的初始状态也要传空数组）"
        )));
    };
    if dto.value_offsets.len() != dto.element_ids.len() + 1 {
        return Err(invalid(format!(
            "step-recovery: {what}.valueOffsets 长度 {} 应为 elementIds+1 = {}",
            dto.value_offsets.len(),
            dto.element_ids.len() + 1
        )));
    }
    if dto.value_offsets.first().copied() != Some(0) {
        return Err(invalid(format!(
            "step-recovery: {what}.valueOffsets[0] 必须为 0"
        )));
    }
    let mut seen = std::collections::HashSet::with_capacity(dto.element_ids.len());
    for id in &dto.element_ids {
        if !seen.insert(*id) {
            return Err(invalid(format!(
                "step-recovery: {what}.elementIds 出现重复单元 {id}"
            )));
        }
    }
    let mut out = Vec::with_capacity(dto.element_ids.len());
    for (i, id) in dto.element_ids.iter().enumerate() {
        let start = usize::try_from(dto.value_offsets[i])
            .map_err(|_| invalid(format!("step-recovery: {what}.valueOffsets 溢出")))?;
        let end = usize::try_from(dto.value_offsets[i + 1])
            .map_err(|_| invalid(format!("step-recovery: {what}.valueOffsets 溢出")))?;
        if end < start || end > dto.values.len() {
            return Err(invalid(format!(
                "step-recovery: {what}.valueOffsets 区间 [{start}, {end}) 超出 values 长度 {}",
                dto.values.len()
            )));
        }
        out.push(ElementState {
            element_id: *id,
            values: dto.values[start..end].to_vec(),
        });
    }
    if dto.value_offsets.last().copied().map(|v| v as usize) != Some(dto.values.len()) {
        return Err(invalid(format!(
            "step-recovery: {what}.valueOffsets 末项必须等于 values 长度 {}",
            dto.values.len()
        )));
    }
    Ok(out)
}

/// 恢复一帧/一步所需的输出（端力尚未压成 CSR）。
#[derive(Debug, Clone)]
pub(crate) struct StepRecoveryOutcome {
    pub kind: String,
    pub ndf: usize,
    pub displacements: Vec<f64>,
    pub velocities: Option<Vec<f64>>,
    pub reactions: Vec<f64>,
    pub spring_forces: Vec<f64>,
    pub element_forces: Vec<fem_core::analysis::ElementForces>,
    pub element_types: Vec<String>,
    pub element_bases: Vec<String>,
    pub load_factor: Option<f64>,
    pub time: Option<f64>,
    pub rayleigh_mass: Option<f64>,
    pub rayleigh_stiffness: Option<f64>,
}

impl StepRecoveryOutcome {
    pub(crate) fn with_element_meta(
        mut self,
        records: &std::collections::HashMap<u32, (&'static str, &'static str)>,
    ) -> Self {
        self.element_types = self
            .element_forces
            .iter()
            .map(|ef| {
                records
                    .get(&ef.element_id)
                    .map(|(ty, _)| (*ty).to_string())
                    .unwrap_or_else(|| "unknown".to_string())
            })
            .collect();
        self.element_bases = self
            .element_forces
            .iter()
            .map(|ef| {
                records
                    .get(&ef.element_id)
                    .map(|(_, basis)| (*basis).to_string())
                    .unwrap_or_else(|| "global".to_string())
            })
            .collect();
        self
    }
}

/// 拒绝不属于当前 `step-recovery` `kind` 的跨类型字段，避免静默忽略调用方传错的选项。
fn reject_extra_fields(kind: &str, forbidden: &[(&str, bool)]) -> Result<(), FemError> {
    let extras: Vec<&str> = forbidden
        .iter()
        .filter_map(|(name, present)| (*present).then_some(*name))
        .collect();
    if !extras.is_empty() {
        return Err(invalid(format!(
            "step-recovery: kind '{kind}' 不接受无关选项字段: {}",
            extras.join(", ")
        )));
    }
    Ok(())
}

/// 执行逐步恢复（与 sidecar `recover_step_entry` 同语义）。
pub(crate) fn recover_step(
    model: &Model,
    loads: &Loads,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    opts: &StepRecoveryOptions,
) -> Result<StepRecoveryOutcome, FemError> {
    match opts.kind.as_str() {
        "nonlinear-static" => {
            reject_extra_fields(
                "nonlinear-static",
                &[
                    ("velocities", opts.velocities.is_some()),
                    ("time", opts.time.is_some()),
                    ("rayleighMass", opts.rayleigh_mass.is_some()),
                    ("rayleighStiffness", opts.rayleigh_stiffness.is_some()),
                    ("alpha", opts.alpha.is_some()),
                    ("initialFrame", opts.initial_frame.is_some()),
                    ("previousFrame", opts.previous_frame.is_some()),
                ],
            )?;
            let load_factor = opts
                .load_factor
                .ok_or_else(|| invalid("step-recovery: nonlinear-static 需要 loadFactor"))?;
            if !load_factor.is_finite() {
                return Err(invalid("step-recovery: loadFactor 必须是有限数"));
            }
            let initial = parse_element_state(opts.initial_state.as_ref(), "initialState")?;
            let previous = parse_element_state(opts.previous_state.as_ref(), "previousState")?;
            let recovered = fem_core::nonlinear::recover_nonlinear_step_forces_from_state(
                model,
                loads,
                &initial,
                &previous,
                &opts.displacements,
                load_factor,
            )?;
            Ok(StepRecoveryOutcome {
                kind: opts.kind.clone(),
                ndf: model.ndf,
                displacements: recovered.displacements,
                velocities: None,
                reactions: recovered.reactions,
                spring_forces: recovered.spring_forces,
                element_forces: recovered.element_forces,
                element_types: Vec::new(),
                element_bases: Vec::new(),
                load_factor: Some(load_factor),
                time: None,
                rayleigh_mass: None,
                rayleigh_stiffness: None,
            })
        }
        "transient" => {
            reject_extra_fields(
                "transient",
                &[
                    ("loadFactor", opts.load_factor.is_some()),
                    ("initialState", opts.initial_state.is_some()),
                    ("previousState", opts.previous_state.is_some()),
                    ("alpha", opts.alpha.is_some()),
                    ("initialFrame", opts.initial_frame.is_some()),
                    ("previousFrame", opts.previous_frame.is_some()),
                ],
            )?;
            let velocities = opts
                .velocities
                .clone()
                .ok_or_else(|| invalid("step-recovery: transient 需要 velocities"))?;
            let time = opts
                .time
                .ok_or_else(|| invalid("step-recovery: transient 需要 time"))?;
            let rayleigh_mass = opts.rayleigh_mass.unwrap_or(0.0);
            let rayleigh_stiffness = opts.rayleigh_stiffness.unwrap_or(0.0);
            if !rayleigh_mass.is_finite() || !rayleigh_stiffness.is_finite() {
                return Err(invalid("step-recovery: Rayleigh 阻尼系数必须是有限数"));
            }
            let forces = fem_core::transient::recover_transient_step_from_state(
                model,
                patterns,
                ground_motion,
                time,
                &opts.displacements,
                &velocities,
                rayleigh_mass,
                rayleigh_stiffness,
            )?;
            Ok(StepRecoveryOutcome {
                kind: opts.kind.clone(),
                ndf: model.ndf,
                displacements: opts.displacements.clone(),
                velocities: Some(velocities),
                reactions: forces.reactions,
                spring_forces: forces.spring_forces,
                element_forces: forces.element_forces,
                element_types: Vec::new(),
                element_bases: Vec::new(),
                load_factor: None,
                time: Some(time),
                rayleigh_mass: Some(rayleigh_mass),
                rayleigh_stiffness: Some(rayleigh_stiffness),
            })
        }
        "nonlinear-transient" => {
            reject_extra_fields(
                "nonlinear-transient",
                &[
                    ("loadFactor", opts.load_factor.is_some()),
                    ("initialState", opts.initial_state.is_some()),
                ],
            )?;
            let velocities = opts
                .velocities
                .clone()
                .ok_or_else(|| invalid("step-recovery: nonlinear-transient 需要 velocities"))?;
            let previous = parse_element_state(opts.previous_state.as_ref(), "previousState")?;
            let time = opts
                .time
                .ok_or_else(|| invalid("step-recovery: nonlinear-transient 需要 time"))?;
            let rayleigh_mass = opts.rayleigh_mass.unwrap_or(0.0);
            let rayleigh_stiffness = opts.rayleigh_stiffness.unwrap_or(0.0);
            if !rayleigh_mass.is_finite() || !rayleigh_stiffness.is_finite() {
                return Err(invalid("step-recovery: Rayleigh 阻尼系数必须是有限数"));
            }
            let alpha = opts.alpha.ok_or_else(|| {
                invalid(
                    "step-recovery: nonlinear-transient 需要 alpha（严格 HHT-α 反力；α=0 为平均加速度）",
                )
            })?;
            let initial_frame = opts.initial_frame.unwrap_or(false);
            let previous_frame_state = match &opts.previous_frame {
                Some(frame) => Some(parse_element_state(
                    Some(&frame.state),
                    "previousFrame.state",
                )?),
                None => None,
            };
            let previous_frame = opts.previous_frame.as_ref().map(|frame| {
                fem_core::nonlinear_transient::NonlinearTransientPreviousFrame {
                    time: frame.time,
                    previous_state: previous_frame_state
                        .as_ref()
                        .expect("previousFrame.state 已解析")
                        .as_slice(),
                    displacements: frame.displacements.as_slice(),
                    velocities: frame.velocities.as_slice(),
                }
            });
            let forces =
                fem_core::nonlinear_transient::recover_nonlinear_transient_step_from_state_hht(
                    model,
                    patterns,
                    ground_motion,
                    time,
                    &previous,
                    &opts.displacements,
                    &velocities,
                    alpha,
                    rayleigh_mass,
                    rayleigh_stiffness,
                    initial_frame,
                    previous_frame.as_ref(),
                    None,
                )?;
            Ok(StepRecoveryOutcome {
                kind: opts.kind.clone(),
                ndf: model.ndf,
                displacements: opts.displacements.clone(),
                velocities: Some(velocities),
                reactions: forces.reactions,
                spring_forces: forces.spring_forces,
                element_forces: forces.element_forces,
                element_types: Vec::new(),
                element_bases: Vec::new(),
                load_factor: None,
                time: Some(time),
                rayleigh_mass: Some(rayleigh_mass),
                rayleigh_stiffness: Some(rayleigh_stiffness),
            })
        }
        other => Err(invalid(format!(
            "step-recovery: kind '{other}' 仅支持 \
             nonlinear-static | transient | nonlinear-transient"
        ))),
    }
}

/// **逐步恢复结果**（JS 侧）。
///
/// 字段与 native sidecar `analysis:"step-recovery"` 的结果列/`meta` 对齐：
/// `displacements`、`reactions`、`springForces`、端力 CSR 三件套；
/// 时程 kind 另有 `velocities`（`nonlinear-static` 为空数组）。
/// 标量字段（`loadFactor` / `time` / `rayleighMass` / `rayleighStiffness`）
/// 在对应 kind 下为 `undefined` 之外的值。
#[wasm_bindgen]
pub struct StepRecoveryResultJs {
    kind: String,
    ndf: u32,
    displacements: Float64Array,
    velocities: Float64Array,
    reactions: Float64Array,
    spring_forces: Float64Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    element_ids: Uint32Array,
    element_types: js_sys::Array,
    element_bases: js_sys::Array,
    load_factor: Option<f64>,
    time: Option<f64>,
    rayleigh_mass: Option<f64>,
    rayleigh_stiffness: Option<f64>,
}

impl From<StepRecoveryOutcome> for StepRecoveryResultJs {
    fn from(outcome: StepRecoveryOutcome) -> Self {
        let mut flat: Vec<f64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(outcome.element_forces.len() + 1);
        let mut ids: Vec<u32> = Vec::with_capacity(outcome.element_forces.len());
        offsets.push(0);
        for ef in &outcome.element_forces {
            flat.extend_from_slice(&ef.local);
            offsets.push(flat.len() as u32);
            ids.push(ef.element_id);
        }
        let element_types = js_sys::Array::new();
        for ty in &outcome.element_types {
            element_types.push(&JsValue::from_str(ty));
        }
        let element_bases = js_sys::Array::new();
        for basis in &outcome.element_bases {
            element_bases.push(&JsValue::from_str(basis));
        }
        let velocities = outcome.velocities.unwrap_or_default();
        StepRecoveryResultJs {
            kind: outcome.kind,
            ndf: outcome.ndf as u32,
            displacements: Float64Array::from(&outcome.displacements[..]),
            velocities: Float64Array::from(&velocities[..]),
            reactions: Float64Array::from(&outcome.reactions[..]),
            spring_forces: Float64Array::from(&outcome.spring_forces[..]),
            element_forces: Float64Array::from(&flat[..]),
            element_force_offsets: Uint32Array::from(&offsets[..]),
            element_ids: Uint32Array::from(&ids[..]),
            element_types,
            element_bases,
            load_factor: outcome.load_factor,
            time: outcome.time,
            rayleigh_mass: outcome.rayleigh_mass,
            rayleigh_stiffness: outcome.rayleigh_stiffness,
        }
    }
}

#[wasm_bindgen]
impl StepRecoveryResultJs {
    /// 恢复的 kind（`nonlinear-static` / `transient` / `nonlinear-transient`）。
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        self.kind.clone()
    }
    /// 每节点自由度数。
    #[wasm_bindgen(getter)]
    pub fn ndf(&self) -> u32 {
        self.ndf
    }
    /// 该步/帧的全局位移。
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }
    /// 该帧的全局速度（`nonlinear-static` 为空数组）。
    #[wasm_bindgen(getter)]
    pub fn velocities(&self) -> Float64Array {
        self.velocities.clone()
    }
    /// 支座反力（口径同求解结果）。
    #[wasm_bindgen(getter)]
    pub fn reactions(&self) -> Float64Array {
        self.reactions.clone()
    }
    /// 弹簧力 `k·u`（结构作用在弹簧/地面上）。
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> Float64Array {
        self.spring_forces.clone()
    }
    /// 该步/帧的逐单元端力（CSR values）。
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn element_forces(&self) -> Float64Array {
        self.element_forces.clone()
    }
    /// 端力偏移量（长度 = 单元数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }
    /// 单元编号（顺序与端力一一对应）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }
    /// 单元类型标签（与 `elementIds` 一一对应，同 sidecar `meta.elementTypes`）。
    #[wasm_bindgen(getter, js_name = elementTypes)]
    pub fn element_types(&self) -> js_sys::Array {
        self.element_types.clone()
    }
    /// 端力参照系（`"local"` / `"global"`，与 `elementIds` 一一对应，同 sidecar `meta.elementBases`）。
    #[wasm_bindgen(getter, js_name = elementBases)]
    pub fn element_bases(&self) -> js_sys::Array {
        self.element_bases.clone()
    }
    /// `nonlinear-static` 的载荷因子；其它 kind 为 `undefined`。
    #[wasm_bindgen(getter, js_name = loadFactor)]
    pub fn load_factor(&self) -> Option<f64> {
        self.load_factor
    }
    /// 时程 kind 的当前时刻；`nonlinear-static` 为 `undefined`。
    #[wasm_bindgen(getter)]
    pub fn time(&self) -> Option<f64> {
        self.time
    }
    /// 时程 kind 的 Rayleigh 质量系数；`nonlinear-static` 为 `undefined`。
    #[wasm_bindgen(getter, js_name = rayleighMass)]
    pub fn rayleigh_mass(&self) -> Option<f64> {
        self.rayleigh_mass
    }
    /// 时程 kind 的 Rayleigh 刚度系数；`nonlinear-static` 为 `undefined`。
    #[wasm_bindgen(getter, js_name = rayleighStiffness)]
    pub fn rayleigh_stiffness(&self) -> Option<f64> {
        self.rayleigh_stiffness
    }
}
