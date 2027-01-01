//! 原生 NDJSON Sidecar 服务端**协议 v2**（`femrs --sidecar-v2` / `--sidecar --protocol 2`）。
//!
//! 设计来源：`bio/docs/plans/femrs-sidecar-protocol-v2.md`。与 v1（`--sidecar`）并行：
//!
//! * v2 是**客户端先行**握手：客户端发 `hello`，服务端回 `ready`（带能力声明）；
//! * 模型按 `model.begin` → `model.extend`（分块 op 程序）→ `model.commit` 构建；
//! * `solve` 返回 `result.open`，大结果按列用 `result.read` 分块拉取
//!   （f64/u32 小端位模式 base64，保留 NaN/±Infinity/-0）；
//! * 派生查询 `query`（固体应力 / 张拉膜 / 普通壳膜面内应力 / 悬链线索力 / 悬链线索形采样）、
//!   `result.release`、`model.release`、`shutdown`；`cancel` **不承诺**（见下）。
//!
//! 明确不做的两件事（设计口径）：
//!
//! * **不实现 Bio 的编排**：工况图 / 组合 / 荷载折算 / 反应谱组合全部留在 TS；
//! * **不实现在途求解的协作式取消**：求解是同步单线程的，协议读不到后续命令；
//!   取消由宿主结束进程，**不返回部分结果**。客户端发 `cancel` 会得到
//!   `unsupported_feature`，不会假装成功。
//!
//! 与设计的已知差异（在交付报告里列明）：
//!
//! * `protocolVersion` 主版本不等时直接失败并退出（`unsupported_protocol_version`）；
//! * v2 不包含 `batch_solve` / `bench`（v1 仍保留，`threads` 只对 v1 的
//!   `batch_solve` 有意义；单次求解内核为单线程）；
//! * 阶段化（`program: "staged"`）用分析名 `staged`，是设计 §3.5 之外的补充命令面，
//!   能力位里声明（`features` 含 `staged`）；
//! * 求解失败时内核 `NOT_IMPLEMENTED` 映射为 `unsupported_feature`、
//!   `INVALID_OPTIONS` 映射为 `invalid_options`，其余为 `solve_failed`（内核
//!   原文保留在 `message` 开头 `[KERNEL_CODE]`）；**例外**：`linear` 批量
//!   复用（`reuseFactor`）的结构/固定集合失配返回 `invalid_model`，其余分析
//!   与旧 `solve` 的 `INVALID_MODEL` 保持 `solve_failed`；
//! * 线性静力支持 `reuseFactor`（一次分解、逐工况改荷载复用）、
//!   `model.update`（commit 后只改荷载的白名单 op）与 `solve.batch`
//!   （一个分解 + RHS 列矩阵一次回代，返回多个 `resultId`）；能力位
//!   `linear.reuse-factor`、`model.load-update`、`linear.batch-rhs` 声明。

mod base64;
mod ops;
mod results;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use fem_core::analysis::{assemble_and_factor_for_cases, FactorSolver, LinearCase};
use serde::Deserialize;
use serde_json::{json, Value};

#[allow(unused_imports)]
pub use base64::{decode_f64, decode_u32, encode_f64, encode_u32};

use ops::{apply_model_op, is_linear_batch_op, is_load_only_op, ModelState, ProgramState};
use results::{BuiltResult, Column};

/// 协议主版本。
pub const PROTOCOL_VERSION: u32 = 2;

/// 模型 / 结果句柄上限（会话内）。
pub const MAX_MODELS: usize = 8;
pub const MAX_RESULTS: usize = 16;
pub const MAX_OPS_PER_CHUNK: usize = 10_000;
/// `solve.batch` 单个工况的 op 上限。
///
/// 与 `model.extend` 的分块上限分开：一个大型工程模型的单个工况可能有几万条
/// 节点荷载，按分块上限会整批退回逐工况。这里仍保留硬上限，避免畸形请求无界
/// 分配；对应能力声明中的 `limits.maxBatchOpsPerCase`。
pub const MAX_BATCH_OPS_PER_CASE: usize = 100_000;
pub const MAX_RESULT_VALUES_PER_READ: usize = 1_048_576;

/// Bio 的 23 种元素类型词表（`FEMRS_SUPPORTED_TYPES`）。
pub const BIO_ELEMENTS: &[&str] = &[
    "frame3d",
    "frame3d-corotational",
    "frame3d-plastic",
    "truss-corotational",
    "cable",
    "shell3",
    "shell3-corotational",
    "shell4",
    "shell4-corotational",
    "plate4",
    "membrane4",
    "plate3",
    "membrane3",
    "plate4-corotational",
    "membrane4-corotational",
    "plate3-corotational",
    "membrane3-corotational",
    "tension-membrane4",
    "hex8",
    "hex8-j2",
    "hex8-tl",
    "tet4",
    "link",
];

/// 内核求解入口（能力声明用**内核名**，不是 Bio 的分析类型名）。
pub const KERNEL_ANALYSES: &[&str] = &[
    "linear",
    "modal",
    "buckling",
    "pdelta",
    "nonlinear",
    "arc-length",
    "transient",
    "nonlinear-transient",
    "steady-state",
    // Bio 的阶段/续算链分析名（`FemrsSolveCall.analysis === 'staged-nonlinear'`）。
    "staged-nonlinear",
];

/// 跨分析/跨单元特性标签。**能力断言以它为准**；未声明 = 不可用。
pub const FEATURES: &[&str] = &[
    // 分析 / 求解选项
    "gravity",
    "linear.reuse-factor",
    "linear.batch-rhs",
    "model.load-update",
    "modal.participation",
    "modal.mode-forces",
    "modal.mode-forces.max-scalars",
    "modal.solver-options",
    "staged",
    // 结果字段
    "result.chunked-read",
    "result.element-forces",
    "result.element-end-displacements",
    "result.spring-forces",
    "result.mpc-forces",
    "result.mass",
    "result.auto-constrained",
    "result.auto-local-axes",
    "result.pdelta-diagnostics",
    "result.nonlinear-diagnostics",
    "result.arclength-path",
    "result.arclength-point-results",
    "result.time-history",
    "result.link-forces",
    "result.staged",
    "result.staged-steps",
    "result.step-state",
    "step-recovery",
    "step-recovery.arc-length",
    // 严格 HHT-α 算法反力：非线性时程 step-recovery 需要 alpha 与上一帧历史。
    "step-recovery.hht",
    "step-recovery.accelerations",
    "step-recovery.solid-stresses",
    "step-recovery.tension-membrane",
    "step-recovery.catenary",
    "step-recovery.catenary-shape",
    "step-recovery.staged",
    "step-recovery.batch",
    // Link 扩展 / 非线性 / 频域
    "link.extended",
    "link.nonlinear",
    "link.coupled",
    "link.fixed-mpc",
    "link.mass",
    "link.frequency-dependent",
    "element-damping",
    "nonlinear-transient",
    "steady-state",
    // 模型 op
    "frame3d.releases",
    "frame3d.hinge",
    "frame3d.udl",
    "frame3d.ramp",
    "frame3d.offsets",
    "frame3d.iyz",
    "frame3d.shear-areas",
    "frame3d.density",
    // 正交各向异性 / 解耦剪切（Stage 1–5）
    "orthotropic-2d",
    "orthotropic-3d",
    "frame3d.ortho-shear",
    "frame3d.shear-modulus",
    "shell4.pressure",
    "shell4.membrane-load",
    "shell4.density",
    "plate.pressure",
    "membrane.membrane-load",
    "plate.density",
    "membrane.density",
    "temperature",
    "solid.temperature",
    "initial-strain",
    "initial-strain-2d",
    "frame.section-depth",
    "solid.face-pressure",
    "mpc",
    "node-local-axes",
    "springs",
    "prescribed-displacement",
    "mass.nodal",
    "load.series",
    "ground-motion",
    // 内核额外单元（不在 Bio 的 22 类词表里；见 `capabilities.elements`）
    "kernel-element.truss",
    "kernel-element.frame2d",
    "kernel-element.truss-bimodular",
    "kernel-element.catenary-cable",
    // 派生查询
    "query.solid-stresses",
    "query.tension-membrane",
    "query.shell-stresses",
    "query.catenary",
    "query.catenary-shape",
];

/// 能力握手负载。
pub fn capabilities() -> Value {
    json!({
        "analysis": KERNEL_ANALYSES,
        "elements": BIO_ELEMENTS,
        "features": FEATURES,
        "limits": {
            "ndfMax": 6,
            "maxOpsPerChunk": MAX_OPS_PER_CHUNK,
            "maxBatchOpsPerCase": MAX_BATCH_OPS_PER_CASE,
            "maxResultValuesPerRead": MAX_RESULT_VALUES_PER_READ,
            "maxModels": MAX_MODELS,
            "maxResults": MAX_RESULTS,
        },
        // 额外说明：Bio 分析类型 → 内核入口 / 能力的映射由 Bio 侧按设计 §4.1 推导；
        // 这里只把容易混淆的两点写进握手，便于诊断（不是新的能力语义）。
        "notes": {
            "response-spectrum": "not a kernel entry; use modal + modal.participation and combine in TS",
            "bioAnalysisAliases": {
                "nonlinear-static": "nonlinear",
                "p-delta": "pdelta",
                "time-history": "transient",
                "nonlinear-time-history": "nonlinear-transient",
                "harmonic": "steady-state"
            }
        }
    })
}

// ===========================================================================
// 请求 / 响应帧
// ===========================================================================

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct HelloReq {
    protocol_version: u32,
    #[serde(default)]
    #[allow(dead_code)]
    client: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct EmptyReq {}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModelBeginReq {
    ndf: usize,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    program: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModelExtendReq {
    model_id: String,
    index: u64,
    ops: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModelUpdateReq {
    model_id: String,
    ops: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModelIdReq {
    model_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SolveReq {
    model_id: String,
    analysis: String,
    #[serde(default)]
    options: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SolveBatchReq {
    model_id: String,
    analysis: String,
    #[serde(default)]
    options: Option<SolveBatchOptions>,
    cases: Vec<SolveBatchCaseReq>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SolveBatchOptions {
    #[serde(default)]
    solver: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SolveBatchCaseReq {
    case_id: String,
    #[serde(default)]
    gravity: Option<f64>,
    #[serde(default)]
    gravity_elements: Option<Vec<u32>>,
    #[serde(default)]
    ops: Vec<Value>,
}

/// 已通过协议层校验、按顺序可施加的批量工况。
struct ParsedBatchCase {
    case_id: String,
    gravity: f64,
    gravity_elements: Option<Vec<u32>>,
    ops: Vec<(String, Value)>,
}

/// `solve.batch` 的一个已完成结果。
struct BatchResultItem {
    case_id: String,
    result: BuiltResult,
    timing_ms: f64,
    load_epoch: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ResultIdReq {
    result_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ResultReadReq {
    result_id: String,
    column: String,
    offset: usize,
    count: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct QueryReq {
    model_id: String,
    from_result_id: String,
    kind: String,
    /// `catenary-shape` 的采样参数；其它查询不接受。
    #[serde(default)]
    args: Option<Value>,
}

struct ModelEntry {
    state: ProgramState,
    committed: bool,
    failed: Option<String>,
    /// 下一个 `model.extend` 期望的 `index`（从 0 递增）。
    next_index: u64,
    /// 每次 `model.update` 实际改写荷载状态时递增，用于防止派生 `query`
    /// 拿旧 `resultId` 位移混算新荷载/温度/预应变状态（ADR-0079 A-08）。
    load_epoch: u64,
}

struct ResultEntry {
    columns: Vec<(String, Column)>,
    analysis: String,
    model_id: Option<String>,
    /// 产出本结果时模型所处的 `load_epoch`。
    load_epoch: Option<u64>,
    /// 结果对应的标量载荷因子（如 `step-recovery` 的 `meta.loadFactor`），供派生查询复用。
    load_factor: Option<f64>,
}

/// 一个 sidecar 会话（一个进程 = 一个会话）。
pub struct Session {
    session_id: String,
    helloed: bool,
    models: BTreeMap<String, ModelEntry>,
    results: BTreeMap<String, ResultEntry>,
    next_model: u32,
    next_result: u32,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let session_id = format!(
            "s-{:x}{:x}",
            std::process::id(),
            (nanos as u64) & 0x00ff_ffff
        );
        Self {
            session_id,
            helloed: false,
            models: BTreeMap::new(),
            results: BTreeMap::new(),
            next_model: 0,
            next_result: 0,
        }
    }

    fn next_model_id(&mut self) -> String {
        self.next_model += 1;
        format!("m-{}", self.next_model)
    }

    fn next_result_id(&mut self) -> String {
        self.next_result += 1;
        format!("res-{}", self.next_result)
    }

    fn ready_frame(&self, id: Option<String>) -> Value {
        json!({
            "type": "ready",
            "id": id,
            "protocolVersion": PROTOCOL_VERSION,
            "kernelVersion": fem_core::KERNEL_VERSION,
            "pid": std::process::id(),
            "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            "sessionId": self.session_id,
            "capabilities": capabilities(),
        })
    }

    fn error_frame(
        id: Option<String>,
        code: &str,
        message: impl Into<String>,
        extra: Option<(&str, Value)>,
    ) -> Value {
        let mut obj = json!({
            "type": "error",
            "id": id,
            "code": code,
            "message": message.into(),
        });
        if let (Some((key, value)), Some(map)) = (extra, obj.as_object_mut()) {
            map.insert(key.to_string(), value);
        }
        obj
    }

    /// 处理一行请求；返回 `(响应帧, 是否退出)`。
    pub fn handle_line(&mut self, line: &str) -> (Value, bool) {
        let value: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return (
                    Self::error_frame(
                        None,
                        "invalid_json",
                        format!("failed to parse request JSON: {e}"),
                        None,
                    ),
                    true,
                )
            }
        };
        let Some(obj) = value.as_object() else {
            return (
                Self::error_frame(None, "invalid_json", "request must be a JSON object", None),
                true,
            );
        };
        // id：协议里是可选字符串；显式 null 视作缺省。
        let id = match obj.get("id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return (
                    Self::error_frame(
                        None,
                        "invalid_json",
                        "request field 'id' must be a string or null",
                        None,
                    ),
                    true,
                )
            }
        };
        let Some(kind) = obj.get("type").and_then(Value::as_str) else {
            return (
                Self::error_frame(
                    id,
                    "invalid_json",
                    "request is missing string field 'type'",
                    None,
                ),
                true,
            );
        };
        let kind = kind.to_string();
        let mut rest = obj.clone();
        rest.remove("type");
        rest.remove("id");
        let rest = Value::Object(rest);

        match kind.as_str() {
            "hello" => self.handle_hello(id, rest),
            _ if !self.helloed => (
                Self::error_frame(
                    id,
                    "hello_required",
                    format!(
                        "command '{kind}' received before hello; protocol v2 requires hello first"
                    ),
                    None,
                ),
                true,
            ),
            "ping" => {
                let resp = match serde_json::from_value::<EmptyReq>(rest) {
                    Ok(_) => json!({
                        "type": "pong",
                        "id": id,
                        "kernelVersion": fem_core::KERNEL_VERSION,
                    }),
                    Err(e) => Self::error_frame(
                        id,
                        "invalid_message",
                        format!("invalid ping frame: {e}"),
                        None,
                    ),
                };
                (resp, false)
            }
            "status" => match serde_json::from_value::<EmptyReq>(rest) {
                Ok(_) => (self.status_frame(id), false),
                Err(e) => (
                    Self::error_frame(
                        id,
                        "invalid_message",
                        format!("invalid status frame: {e}"),
                        None,
                    ),
                    false,
                ),
            },
            "shutdown" => match serde_json::from_value::<EmptyReq>(rest) {
                Ok(_) => (json!({"type": "bye", "id": id}), true),
                Err(e) => (
                    Self::error_frame(
                        id,
                        "invalid_message",
                        format!("invalid shutdown frame: {e}"),
                        None,
                    ),
                    false,
                ),
            },
            "model.begin" => self.handle_model_begin(id, rest),
            "model.extend" => self.handle_model_extend(id, rest),
            "model.update" => self.handle_model_update(id, rest),
            "model.commit" => self.handle_model_commit(id, rest),
            "model.release" => self.handle_model_release(id, rest),
            "solve" => self.handle_solve(id, rest),
            "solve.batch" => self.handle_solve_batch(id, rest),
            "result.read" => self.handle_result_read(id, rest),
            "result.release" => self.handle_result_release(id, rest),
            "query" => self.handle_query(id, rest),
            "cancel" => (
                Self::error_frame(
                    id,
                    "unsupported_feature",
                    "protocol v2 does not support cancelling an in-flight solve: the kernel is \
                     synchronous and single-threaded; the host must kill the sidecar process \
                     (no partial results are produced)",
                    None,
                ),
                false,
            ),
            "batch_solve" | "bench" => (
                Self::error_frame(
                    id,
                    "unsupported_feature",
                    format!(
                        "'{kind}' is a v1-only command; protocol v2 provides per-solve results \
                         and result.read. Use `--sidecar` for the v1 protocol."
                    ),
                    None,
                ),
                false,
            ),
            other => (
                Self::error_frame(
                    id,
                    "unknown_message",
                    format!("unknown message type '{other}'"),
                    None,
                ),
                true,
            ),
        }
    }

    fn handle_hello(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        if self.helloed {
            return (
                Self::error_frame(
                    id,
                    "session_mismatch",
                    "hello received twice in one session; restart the process for a new session",
                    None,
                ),
                true,
            );
        }
        let req: HelloReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_message",
                        format!("invalid hello frame: {e}"),
                        None,
                    ),
                    true,
                )
            }
        };
        if req.protocol_version != PROTOCOL_VERSION {
            return (
                Self::error_frame(
                    id,
                    "unsupported_protocol_version",
                    format!(
                        "protocolVersion {} is not supported; this server implements protocolVersion {}",
                        req.protocol_version, PROTOCOL_VERSION
                    ),
                    None,
                ),
                true,
            );
        }
        self.helloed = true;
        (self.ready_frame(id), false)
    }

    fn status_frame(&self, id: Option<String>) -> Value {
        let models: Vec<Value> = self
            .models
            .iter()
            .map(|(model_id, m)| {
                json!({
                    "modelId": model_id,
                    "program": m.state.kind(),
                    "committed": m.committed,
                    "failed": m.failed,
                    "nextIndex": m.next_index,
                    "ops": m.state.ops(),
                    "nodes": m.state.node_count(),
                    "elements": m.state.element_count(),
                })
            })
            .collect();
        let results: Vec<Value> = self
            .results
            .iter()
            .map(|(result_id, r)| {
                json!({
                    "resultId": result_id,
                    "analysis": r.analysis,
                    "modelId": r.model_id,
                    "columns": r.columns.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
                })
            })
            .collect();
        json!({
            "type": "status",
            "id": id,
            "sessionId": self.session_id,
            "kernelVersion": fem_core::KERNEL_VERSION,
            "protocolVersion": PROTOCOL_VERSION,
            "models": models,
            "results": results,
        })
    }

    fn handle_model_begin(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ModelBeginReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("invalid model.begin frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if self.models.len() >= MAX_MODELS {
            return (
                Self::error_frame(
                    id,
                    "resource_limit",
                    format!(
                        "model handle limit reached (maxModels = {MAX_MODELS}); release unused models first"
                    ),
                    None,
                ),
                false,
            );
        }
        let program = req.program.as_deref().unwrap_or("model");
        match ProgramState::new(req.ndf, req.dim, program) {
            Ok(state) => {
                let model_id = self.next_model_id();
                let kind = state.kind();
                let ndf = match &state {
                    ProgramState::Model(m) => m.model.ndf,
                    ProgramState::Staged(_) => req.ndf,
                };
                self.models.insert(
                    model_id.clone(),
                    ModelEntry {
                        state,
                        committed: false,
                        failed: None,
                        next_index: 0,
                        load_epoch: 0,
                    },
                );
                (
                    json!({
                        "type": "model",
                        "id": id,
                        "modelId": model_id,
                        "program": kind,
                        "ndf": ndf,
                        "dim": req.dim,
                    }),
                    false,
                )
            }
            Err(e) => (Self::error_frame(id, e.code, e.message, None), false),
        }
    }

    fn handle_model_extend(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ModelExtendReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("invalid model.extend frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if req.ops.len() > MAX_OPS_PER_CHUNK {
            return (
                Self::error_frame(
                    id,
                    "invalid_op_args",
                    format!(
                        "model.extend chunk has {} ops; maxOpsPerChunk = {MAX_OPS_PER_CHUNK}",
                        req.ops.len()
                    ),
                    None,
                ),
                false,
            );
        }
        let Some(entry) = self.models.get_mut(&req.model_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        };
        if let Some(reason) = &entry.failed {
            return (
                Self::error_frame(
                    id,
                    "invalid_model",
                    format!("model build already failed: {reason}; release the model and rebuild"),
                    None,
                ),
                false,
            );
        }
        if entry.committed {
            return (
                Self::error_frame(
                    id,
                    "invalid_model",
                    "model is already committed; model.extend is only valid during construction",
                    None,
                ),
                false,
            );
        }
        if req.index != entry.next_index {
            return (
                Self::error_frame(
                    id,
                    "model_sequence_mismatch",
                    format!(
                        "model.extend index {} does not match the expected next index {}",
                        req.index, entry.next_index
                    ),
                    None,
                ),
                false,
            );
        }
        let mut applied = 0usize;
        for (i, op) in req.ops.iter().enumerate() {
            let (name, args) = match split_op(op) {
                Ok(v) => v,
                Err(msg) => return self.fail_extend(id, &req, i, None, "invalid_op_args", &msg),
            };
            match entry.state.apply(&name, &args) {
                Ok(()) => applied += 1,
                Err(e) => {
                    return self.fail_extend(id, &req, i, Some(&name), e.code, &e.message);
                }
            }
        }
        entry.next_index += 1;
        (
            json!({
                "type": "model.ack",
                "id": id,
                "modelId": req.model_id,
                "index": req.index,
                "applied": applied,
            }),
            false,
        )
    }

    /// `model.update`：`model.commit` 之后**逐工况改荷载**的通道（仅 `program:"model"`）。
    ///
    /// 只接受 [`is_load_only_op`] 白名单里的 op（节点荷载、单元荷载、温度/初应变、
    /// 集中质量、荷载模式/地面运动、悬链线索荷载）；这些 op 通常不改变刚度矩阵。
    /// 任何可能改变刚度的 op 都在施加前被显式拒绝（`unsupported_feature`，带
    /// `op`/`opIndex`/`applied:0`），不会半途改动模型。
    ///
    /// **个别荷载 op 会顺带改刚度**（例如 `Cable.eps0` 参与刚度签名：
    /// `clearLoads` / `clearElementLoad` / `setElementInitialStrain` 会改它）。
    /// 每次 update 结束（含部分失败）都会用内核 `FactoredSystem::structure_matches`
    /// 检查；若结构不再匹配则丢弃缓存，下一次 `reuseFactor:true` 自动重新准备，
    /// 不会永久锁死。
    ///
    /// 白名单 op 自身失败时返回对应错误（带 `op`/`opIndex`/`applied`）；模型
    /// **不作废**（`modelId` 仍可用，已成功施加的前序 op **不回滚**），客户端可用
    /// `clearLoads` 重置荷载后重试。`model.update` 只允许已提交的 `model` 程序。
    fn handle_model_update(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ModelUpdateReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("invalid model.update frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if req.ops.len() > MAX_OPS_PER_CHUNK {
            return (
                Self::error_frame(
                    id,
                    "invalid_op_args",
                    format!(
                        "model.update chunk has {} ops; maxOpsPerChunk = {MAX_OPS_PER_CHUNK}",
                        req.ops.len()
                    ),
                    None,
                ),
                false,
            );
        }
        let Some(entry) = self.models.get_mut(&req.model_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        };
        if let Some(reason) = &entry.failed {
            return (
                Self::error_frame(
                    id,
                    "invalid_model",
                    format!("model build failed: {reason}; release the model and rebuild"),
                    None,
                ),
                false,
            );
        }
        if !entry.committed {
            return (
                Self::error_frame(
                    id,
                    "model_not_committed",
                    format!(
                        "model '{}' is not committed; model.update is only valid after model.commit",
                        req.model_id
                    ),
                    None,
                ),
                false,
            );
        }
        if entry.state.kind() != "model" {
            return (
                Self::error_frame(
                    id,
                    "unsupported_feature",
                    format!(
                        "model '{}' is a '{}' program; model.update is only supported for \
                         program 'model' (staged load updates are not part of this protocol)",
                        req.model_id,
                        entry.state.kind()
                    ),
                    None,
                ),
                false,
            );
        }
        // 先整体校验 op 名：任何改变刚度的 op 都必须在施加前拒绝，避免"半个
        // 模型"被改掉后才发现。
        for (i, op) in req.ops.iter().enumerate() {
            let (name, _) = match split_op(op) {
                Ok(v) => v,
                Err(msg) => {
                    return (
                        {
                            let mut frame = Self::error_frame(
                                id,
                                "invalid_op_args",
                                format!("model '{}' update op {} failed: {msg}", req.model_id, i),
                                Some(("opIndex", json!(i))),
                            );
                            if let Some(map) = frame.as_object_mut() {
                                map.insert("applied".to_string(), json!(0));
                            }
                            frame
                        },
                        false,
                    )
                }
            };
            if !is_load_only_op(&name) {
                let mut frame = Self::error_frame(
                    id,
                    "unsupported_feature",
                    format!(
                        "model '{}' update op {} ('{name}') is not a load-only op: it may \
                         change the stiffness matrix, which invalidates the prepared factor. \
                         Structural changes require rebuilding and recommitting the model",
                        req.model_id, i
                    ),
                    Some(("opIndex", json!(i))),
                );
                if let Some(map) = frame.as_object_mut() {
                    map.insert("op".to_string(), json!(name));
                    map.insert("applied".to_string(), json!(0));
                }
                return (frame, false);
            }
        }
        let mut applied = 0usize;
        for (i, op) in req.ops.iter().enumerate() {
            let (name, args) = match split_op(op) {
                Ok(v) => v,
                Err(msg) => {
                    if applied > 0 {
                        entry.load_epoch = entry.load_epoch.saturating_add(1);
                    }
                    entry.state.drop_stale_prepared();
                    let mut frame = Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("model '{}' update op {} failed: {msg}", req.model_id, i),
                        Some(("opIndex", json!(i))),
                    );
                    if let Some(map) = frame.as_object_mut() {
                        map.insert("applied".to_string(), json!(applied));
                    }
                    return (frame, false);
                }
            };
            match entry.state.apply(&name, &args) {
                Ok(()) => applied += 1,
                Err(e) => {
                    if applied > 0 {
                        entry.load_epoch = entry.load_epoch.saturating_add(1);
                    }
                    // 前序 op 可能已顺带改了刚度（如 Cable.eps0）：失败返回前先
                    // 检查一次结构签名，避免留下失效缓存。
                    entry.state.drop_stale_prepared();
                    let mut frame = Self::error_frame(
                        id,
                        e.code,
                        format!(
                            "model '{}' update op {} ('{name}') failed: {}",
                            req.model_id, i, e.message
                        ),
                        Some(("opIndex", json!(i))),
                    );
                    if let Some(map) = frame.as_object_mut() {
                        map.insert("op".to_string(), json!(name));
                        map.insert("applied".to_string(), json!(applied));
                    }
                    return (frame, false);
                }
            }
        }
        if applied > 0 {
            entry.load_epoch = entry.load_epoch.saturating_add(1);
        }
        entry.state.drop_stale_prepared();
        (
            json!({
                "type": "model.updated",
                "id": id,
                "modelId": req.model_id,
                "applied": applied,
            }),
            false,
        )
    }

    /// 记录一次失败的 extend：模型作废，并回带 `op` / `opIndex`。
    fn fail_extend(
        &mut self,
        id: Option<String>,
        req: &ModelExtendReq,
        op_index: usize,
        op: Option<&str>,
        code: &str,
        message: &str,
    ) -> (Value, bool) {
        if let Some(entry) = self.models.get_mut(&req.model_id) {
            entry.failed = Some(format!(
                "chunk index {} op {}: {message}",
                req.index, op_index
            ));
            entry.committed = false;
        }
        let mut frame = Self::error_frame(
            id,
            code,
            format!(
                "model '{}' chunk {} op {} failed: {message}",
                req.model_id, req.index, op_index
            ),
            Some(("opIndex", json!(op_index))),
        );
        if let (Some(name), Some(map)) = (op, frame.as_object_mut()) {
            map.insert("op".to_string(), json!(name));
        }
        (frame, false)
    }

    fn handle_model_commit(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ModelIdReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("invalid model.commit frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        let Some(entry) = self.models.get_mut(&req.model_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        };
        if let Some(reason) = &entry.failed {
            return (
                Self::error_frame(
                    id,
                    "invalid_model",
                    format!("model build already failed: {reason}"),
                    None,
                ),
                false,
            );
        }
        if entry.committed {
            return (
                Self::error_frame(id, "invalid_model", "model is already committed", None),
                false,
            );
        }
        if let Err(e) = entry.state.commit_check() {
            entry.failed = Some(e.message.clone());
            return (
                Self::error_frame(
                    id,
                    e.code,
                    format!("model commit failed: {}", e.message),
                    None,
                ),
                false,
            );
        }
        entry.committed = true;
        let ops = entry.state.ops();
        let nodes = entry.state.node_count();
        let elements = entry.state.element_count();
        let stages = match &entry.state {
            ProgramState::Staged(s) => s.stage_count(),
            ProgramState::Model(_) => 0,
        };
        (
            json!({
                "type": "model.committed",
                "id": id,
                "modelId": req.model_id,
                "counts": {
                    "ops": ops,
                    "nodes": nodes,
                    "elements": elements,
                    "stages": stages,
                },
            }),
            false,
        )
    }

    fn handle_model_release(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ModelIdReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_op_args",
                        format!("invalid model.release frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if self.models.remove(&req.model_id).is_none() {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        }
        // 模型的结果（含派生查询结果）一并失效。
        self.results
            .retain(|_, r| r.model_id.as_deref() != Some(req.model_id.as_str()));
        (
            json!({"type": "model.released", "id": id, "modelId": req.model_id}),
            false,
        )
    }

    fn handle_solve(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: SolveReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!("invalid solve frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        let Some(entry) = self.models.get_mut(&req.model_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        };
        if let Some(reason) = &entry.failed {
            return (
                Self::error_frame(
                    id,
                    "invalid_model",
                    format!("model build failed: {reason}"),
                    None,
                ),
                false,
            );
        }
        if !entry.committed {
            return (
                Self::error_frame(
                    id,
                    "model_not_committed",
                    format!(
                        "model '{}' is not committed; call model.commit before solve",
                        req.model_id
                    ),
                    None,
                ),
                false,
            );
        }
        if self.results.len() >= MAX_RESULTS {
            return (
                Self::error_frame(
                    id,
                    "resource_limit",
                    format!(
                        "result handle limit reached (maxResults = {MAX_RESULTS}); release unused results first"
                    ),
                    None,
                ),
                false,
            );
        }
        let t0 = Instant::now();
        let model_load_epoch = entry.load_epoch;
        let outcome = results::solve(&mut entry.state, &req.analysis, req.options.as_ref());
        let timing_ms = t0.elapsed().as_secs_f64() * 1e3;
        match outcome {
            Ok(built) => {
                let result_id = self.next_result_id();
                let columns_desc: Vec<Value> = built
                    .columns
                    .iter()
                    .map(|(name, col)| {
                        let mut desc =
                            json!({"name": name, "dtype": col.dtype(), "length": col.len()});
                        if let Some(shape) = built.shape_of(name) {
                            desc["shape"] = json!(shape);
                        }
                        desc
                    })
                    .collect();
                let load_factor = built.meta.get("loadFactor").and_then(Value::as_f64);
                let open = json!({
                    "type": "result.open",
                    "id": id,
                    "resultId": result_id,
                    "analysis": built.analysis,
                    "kernelVersion": fem_core::KERNEL_VERSION,
                    "timingMs": timing_ms,
                    "columns": columns_desc,
                    "meta": built.meta,
                });
                self.results.insert(
                    result_id,
                    ResultEntry {
                        columns: built.columns,
                        analysis: built.analysis,
                        model_id: Some(req.model_id),
                        load_epoch: Some(model_load_epoch),
                        load_factor,
                    },
                );
                (open, false)
            }
            Err(e) => (Self::error_frame(id, e.code, e.message, None), false),
        }
    }

    fn handle_solve_batch(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: SolveBatchReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!("invalid solve.batch frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if !matches!(req.analysis.as_str(), "linear" | "linear-static") {
            return (
                Self::error_frame(
                    id,
                    "unsupported_analysis",
                    format!(
                        "solve.batch only supports linear static analysis; got '{}'",
                        req.analysis
                    ),
                    None,
                ),
                false,
            );
        }
        let solver = req
            .options
            .as_ref()
            .and_then(|o| o.solver.as_deref())
            .unwrap_or("direct");
        if !matches!(solver, "direct" | "lu") {
            return (
                Self::error_frame(
                    id,
                    "invalid_options",
                    format!("solve.batch requires solver 'direct' (or 'lu'); got '{solver}'"),
                    None,
                ),
                false,
            );
        }
        if req.cases.is_empty() {
            return (
                Self::error_frame(
                    id,
                    "invalid_options",
                    "solve.batch requires at least one case",
                    None,
                ),
                false,
            );
        }
        if self.results.len().saturating_add(req.cases.len()) > MAX_RESULTS {
            return (
                Self::error_frame(
                    id,
                    "resource_limit",
                    format!(
                        "result handle limit reached (maxResults = {MAX_RESULTS}); release unused results first"
                    ),
                    None,
                ),
                false,
            );
        }
        let mut parsed_cases = Vec::with_capacity(req.cases.len());
        let mut seen = BTreeSet::new();
        for (case_index, case) in req.cases.iter().enumerate() {
            if case.case_id.is_empty() {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!("solve.batch case {case_index}: caseId must not be empty"),
                        None,
                    ),
                    false,
                );
            }
            if !seen.insert(case.case_id.as_str()) {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!(
                            "solve.batch case {case_index}: duplicate caseId '{}'",
                            case.case_id
                        ),
                        None,
                    ),
                    false,
                );
            }
            let gravity = case.gravity.unwrap_or(0.0);
            if !gravity.is_finite() {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!(
                            "solve.batch case '{}': gravity must be finite, got {gravity}",
                            case.case_id
                        ),
                        None,
                    ),
                    false,
                );
            }
            if case.ops.len() > MAX_BATCH_OPS_PER_CASE {
                return (
                    Self::error_frame(
                        id,
                        "invalid_options",
                        format!(
                            "solve.batch case '{}': {} ops exceeds maxBatchOpsPerCase = {MAX_BATCH_OPS_PER_CASE}",
                            case.case_id,
                            case.ops.len()
                        ),
                        None,
                    ),
                    false,
                );
            }
            let mut ops = Vec::with_capacity(case.ops.len());
            for (op_index, op) in case.ops.iter().enumerate() {
                let (name, args) = match split_op(op) {
                    Ok(v) => v,
                    Err(msg) => {
                        return (
                            Self::error_frame(
                                id,
                                "invalid_op_args",
                                format!("solve.batch case '{}' op {op_index}: {msg}", case.case_id),
                                None,
                            ),
                            false,
                        )
                    }
                };
                if !is_linear_batch_op(&name) {
                    return (
                        Self::error_frame(
                            id,
                            "unsupported_feature",
                            format!(
                                "solve.batch case '{}' op {op_index}: '{name}' is not a supported linear-batch load op",
                                case.case_id
                            ),
                            None,
                        ),
                        false,
                    );
                }
                ops.push((name, args));
            }
            parsed_cases.push(ParsedBatchCase {
                case_id: case.case_id.clone(),
                gravity,
                gravity_elements: case.gravity_elements.clone(),
                ops,
            });
        }

        let model_id = req.model_id.clone();
        let t0 = Instant::now();
        let outcome: Result<(Vec<BatchResultItem>, u64), results::SolveError> = {
            let Some(entry) = self.models.get_mut(&model_id) else {
                return (
                    Self::error_frame(
                        id,
                        "unknown_model",
                        format!("unknown modelId '{model_id}'"),
                        None,
                    ),
                    false,
                );
            };
            if let Some(reason) = &entry.failed {
                return (
                    Self::error_frame(
                        id,
                        "invalid_model",
                        format!("model build failed: {reason}"),
                        None,
                    ),
                    false,
                );
            }
            if !entry.committed {
                return (
                    Self::error_frame(
                        id,
                        "model_not_committed",
                        format!("model '{model_id}' is not committed; commit it before solving"),
                        None,
                    ),
                    false,
                );
            }
            match &mut entry.state {
                ProgramState::Model(state) => {
                    solve_batch_for_model(state, &parsed_cases, &mut entry.load_epoch)
                }
                ProgramState::Staged(_) => {
                    return (
                        Self::error_frame(
                            id,
                            "unsupported_analysis",
                            "solve.batch only supports a 'model' program; staged load sequences are not batched",
                            None,
                        ),
                        false,
                    );
                }
            }
        };
        let (items, _) = match outcome {
            Ok(v) => v,
            Err(e) => return (Self::error_frame(id, e.code, e.message, None), false),
        };
        let mut frames = Vec::with_capacity(items.len());
        for item in items {
            let BatchResultItem {
                case_id,
                result,
                timing_ms,
                load_epoch,
            } = item;
            let result_id = self.next_result_id();
            let columns_desc: Vec<Value> = result
                .columns
                .iter()
                .map(|(name, col)| {
                    let mut desc = json!({"name": name, "dtype": col.dtype(), "length": col.len()});
                    if let Some(shape) = result.shape_of(name) {
                        desc["shape"] = json!(shape);
                    }
                    desc
                })
                .collect();
            let load_factor = result.meta.get("loadFactor").and_then(Value::as_f64);
            let analysis = result.analysis.clone();
            frames.push(json!({
                // 每个批量结果本身就是一个 `result.open` 帧；批量外壳只是
                // `results.open` 包了一层数组，客户端可复用单结果解析器。
                "type": "result.open",
                "caseId": case_id,
                "resultId": result_id,
                "analysis": analysis,
                "kernelVersion": fem_core::KERNEL_VERSION,
                "timingMs": timing_ms,
                "columns": columns_desc,
                "meta": result.meta,
            }));
            self.results.insert(
                result_id,
                ResultEntry {
                    columns: result.columns,
                    analysis: result.analysis,
                    model_id: Some(model_id.clone()),
                    load_epoch: Some(load_epoch),
                    load_factor,
                },
            );
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        (
            json!({
                "type": "results.open",
                "id": id,
                "kernelVersion": fem_core::KERNEL_VERSION,
                "timingMs": total_ms,
                "results": frames,
            }),
            false,
        )
    }

    fn handle_result_read(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ResultReadReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_query",
                        format!("invalid result.read frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if req.count > MAX_RESULT_VALUES_PER_READ {
            return (
                Self::error_frame(
                    id,
                    "invalid_query",
                    format!(
                        "result.read count {} exceeds maxResultValuesPerRead = {MAX_RESULT_VALUES_PER_READ}",
                        req.count
                    ),
                    None,
                ),
                false,
            );
        }
        let Some(result) = self.results.get(&req.result_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_result",
                    format!("unknown resultId '{}'", req.result_id),
                    None,
                ),
                false,
            );
        };
        let Some((_, column)) = result.columns.iter().find(|(n, _)| n == &req.column) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_column",
                    format!("result '{}' has no column '{}'", req.result_id, req.column),
                    None,
                ),
                false,
            );
        };
        match column.read(req.offset, req.count) {
            Some((data, actual)) => (
                json!({
                    "type": "result.data",
                    "id": id,
                    "resultId": req.result_id,
                    "column": req.column,
                    "offset": req.offset,
                    "count": actual,
                    "dtype": column.dtype(),
                    "encoding": column.encoding(),
                    "data": data,
                }),
                false,
            ),
            None => (
                Self::error_frame(
                    id,
                    "invalid_query",
                    format!(
                        "result.read offset {} is out of range for column '{}' (length {})",
                        req.offset,
                        req.column,
                        column.len()
                    ),
                    None,
                ),
                false,
            ),
        }
    }

    fn handle_result_release(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: ResultIdReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_query",
                        format!("invalid result.release frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        if self.results.remove(&req.result_id).is_none() {
            return (
                Self::error_frame(
                    id,
                    "unknown_result",
                    format!("unknown resultId '{}'", req.result_id),
                    None,
                ),
                false,
            );
        }
        (
            json!({"type": "result.released", "id": id, "resultId": req.result_id}),
            false,
        )
    }

    fn handle_query(&mut self, id: Option<String>, rest: Value) -> (Value, bool) {
        let req: QueryReq = match serde_json::from_value(rest) {
            Ok(r) => r,
            Err(e) => {
                return (
                    Self::error_frame(
                        id,
                        "invalid_query",
                        format!("invalid query frame: {e}"),
                        None,
                    ),
                    false,
                )
            }
        };
        let Some(model) = self.models.get(&req.model_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_model",
                    format!("unknown modelId '{}'", req.model_id),
                    None,
                ),
                false,
            );
        };
        if model.failed.is_some() || !model.committed {
            return (
                Self::error_frame(
                    id,
                    "model_not_committed",
                    format!("model '{}' is not a committed model", req.model_id),
                    None,
                ),
                false,
            );
        }
        let Some(source) = self.results.get(&req.from_result_id) else {
            return (
                Self::error_frame(
                    id,
                    "unknown_result",
                    format!("unknown resultId '{}'", req.from_result_id),
                    None,
                ),
                false,
            );
        };
        if source.model_id.as_deref() != Some(req.model_id.as_str()) {
            return (
                Self::error_frame(
                    id,
                    "invalid_query",
                    format!(
                        "result '{}' does not belong to model '{}'",
                        req.from_result_id, req.model_id
                    ),
                    None,
                ),
                false,
            );
        }
        if source.load_epoch != Some(model.load_epoch) {
            return (
                Self::error_frame(
                    id,
                    "invalid_query",
                    format!(
                        "result '{}' was solved at an earlier load state of model '{}' and cannot be queried after model.update; run derived queries before switching load cases",
                        req.from_result_id, req.model_id
                    ),
                    None,
                ),
                false,
            );
        }
        if self.results.len() >= MAX_RESULTS {
            return (
                Self::error_frame(
                    id,
                    "resource_limit",
                    format!(
                        "result handle limit reached (maxResults = {MAX_RESULTS}); release unused results first"
                    ),
                    None,
                ),
                false,
            );
        }
        let model_load_epoch = model.load_epoch;
        let t0 = Instant::now();
        let outcome = results::query(
            &model.state,
            &req.kind,
            &source.analysis,
            &source.columns,
            source.load_factor,
            req.args.as_ref(),
        );
        let timing_ms = t0.elapsed().as_secs_f64() * 1e3;
        match outcome {
            Ok(built) => {
                let result_id = self.next_result_id();
                let columns_desc: Vec<Value> = built
                    .columns
                    .iter()
                    .map(|(name, col)| {
                        let mut desc =
                            json!({"name": name, "dtype": col.dtype(), "length": col.len()});
                        if let Some(shape) = built.shape_of(name) {
                            desc["shape"] = json!(shape);
                        }
                        desc
                    })
                    .collect();
                let open = json!({
                    "type": "result.open",
                    "id": id,
                    "resultId": result_id,
                    "analysis": built.analysis,
                    "kernelVersion": fem_core::KERNEL_VERSION,
                    "timingMs": timing_ms,
                    "columns": columns_desc,
                    "meta": built.meta,
                    "modelId": req.model_id,
                    "fromResultId": req.from_result_id,
                });
                self.results.insert(
                    result_id,
                    ResultEntry {
                        columns: built.columns,
                        analysis: built.analysis,
                        model_id: Some(req.model_id),
                        load_epoch: Some(model_load_epoch),
                        load_factor: None,
                    },
                );
                (open, false)
            }
            Err(e) => (Self::error_frame(id, e.code, e.message, None), false),
        }
    }
}

fn batch_op_error(case_id: &str, op: &str, e: ops::OpError) -> results::SolveError {
    results::SolveError::new(
        e.code,
        format!("solve.batch case '{case_id}' op '{op}': {}", e.message),
    )
}

/// 在一个 `ModelState` 上执行完整的线性批量：先清空荷载并推进 `load_epoch`，
/// 在清荷载后的干净基态上分解刚度矩阵，再按各工况 op 重放、一次矩阵回代、
/// 逐工况恢复结果。即便中途失败，`load_epoch` 也已推进，避免旧结果 `query`
/// 误用已被改写的荷载/温度/初应变状态。
fn solve_batch_for_model(
    state: &mut ModelState,
    cases: &[ParsedBatchCase],
    load_epoch: &mut u64,
) -> Result<(Vec<BatchResultItem>, u64), results::SolveError> {
    let mut case_epochs = Vec::with_capacity(cases.len());
    let mut items = Vec::with_capacity(cases.len());
    let outcome: Result<(), results::SolveError> = (|| {
        // 先清荷载再分解：若已提交的基模型带有预张拉索（eps0 != 0）或旧荷载，
        // 避免 case 0 clearLoads 导致刚度签名变化。
        if let Some(first) = cases.first() {
            apply_model_op(state, "clearLoads", &json!({}))
                .map_err(|e| batch_op_error(&first.case_id, "clearLoads", e))?;
            *load_epoch = load_epoch.saturating_add(1);
        }
        let system = assemble_and_factor_for_cases(&state.model, FactorSolver::Direct)
            .map_err(results::kernel_error)?;
        let mut batch = system.linear_batch().map_err(results::kernel_error)?;

        for case in cases {
            apply_model_op(state, "clearLoads", &json!({}))
                .map_err(|e| batch_op_error(&case.case_id, "clearLoads", e))?;
            *load_epoch = load_epoch.saturating_add(1);
            for (name, args) in &case.ops {
                apply_model_op(state, name, args)
                    .map_err(|e| batch_op_error(&case.case_id, name, e))?;
            }
            case_epochs.push(*load_epoch);
            let linear_case = LinearCase {
                loads: &state.loads,
                gravity: case.gravity,
                gravity_elements: case.gravity_elements.as_deref(),
            };
            batch
                .push_case(&state.model, &linear_case)
                .map_err(results::kernel_error)?;
        }
        batch.solve().map_err(results::kernel_error)?;

        for (index, case) in cases.iter().enumerate() {
            apply_model_op(state, "clearLoads", &json!({}))
                .map_err(|e| batch_op_error(&case.case_id, "clearLoads", e))?;
            for (name, args) in &case.ops {
                apply_model_op(state, name, args)
                    .map_err(|e| batch_op_error(&case.case_id, name, e))?;
            }
            let linear_case = LinearCase {
                loads: &state.loads,
                gravity: case.gravity,
                gravity_elements: case.gravity_elements.as_deref(),
            };
            let t_case = Instant::now();
            let linear_result = batch
                .recover_case(index, &state.model, &linear_case)
                .map_err(results::kernel_error)?;
            let timing_ms = t_case.elapsed().as_secs_f64() * 1e3;
            let result = results::linear_built_result(state, linear_result);
            items.push(BatchResultItem {
                case_id: case.case_id.clone(),
                result,
                timing_ms,
                load_epoch: case_epochs[index],
            });
        }
        Ok(())
    })();
    state.drop_stale_prepared();
    outcome?;
    Ok((items, *load_epoch))
}

/// 把一个 op 拆成 `(op 名, args)`；只允许 `op` / `args` 两个键。
fn split_op(op: &Value) -> Result<(String, Value), String> {
    let Some(obj) = op.as_object() else {
        return Err("op must be a JSON object {op, args}".to_string());
    };
    for key in obj.keys() {
        if key != "op" && key != "args" {
            return Err(format!(
                "unknown field '{key}' in op frame (only 'op' and 'args' are allowed)"
            ));
        }
    }
    let Some(name) = obj.get("op").and_then(Value::as_str) else {
        return Err("op frame is missing string field 'op'".to_string());
    };
    let args = match obj.get("args") {
        None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => return Err(format!("op '{name}': 'args' must be a JSON object")),
    };
    Ok((name.to_string(), args))
}

fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// 在给定流上运行 v2 会话（客户端先发 `hello`）。握手失败等致命错误回一条
/// `error` 后退出循环。
pub fn serve_v2<R: BufRead, W: Write>(reader: R, mut writer: W) -> std::io::Result<()> {
    let mut session = Session::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, should_exit) = session.handle_line(trimmed);
        write_json_line(&mut writer, &resp)?;
        if should_exit {
            break;
        }
    }
    Ok(())
}

/// `--sidecar` 双协议入口的探测窗口：在这个时间内收到 `hello` 就按 v2 会话处理，
/// 否则按 v1 发送服务端先行的 `ready`。
///
/// 为什么需要它：Bio 的 v2 客户端（`sidecar-v2-client.ts`）默认启动参数仍是
/// `--sidecar`，并且要求"客户端先发 hello、服务端不能先发 ready"；而 v1 客户端
/// （`sidecar-client.ts`）启动后什么都不发、等 `ready`。两者只能靠首帧区分：
/// v2 客户端会立刻写 `hello`，v1 客户端不会。探测窗口内没有 `hello` 就退回 v1，
/// 因而旧客户端仍然可用（只是握手多了这一小段等待）。
pub const AUTO_DETECT_GRACE: Duration = Duration::from_millis(500);

fn is_hello_line(line: &str) -> bool {
    serde_json::from_str::<Value>(line.trim())
        .ok()
        .and_then(|v| v.get("type").and_then(Value::as_str).map(str::to_string))
        .as_deref()
        == Some("hello")
}

fn process_v2_line<W: Write>(
    session: &mut Session,
    line: &str,
    writer: &mut W,
) -> std::io::Result<bool> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let (resp, should_exit) = session.handle_line(trimmed);
    write_json_line(writer, &resp)?;
    Ok(should_exit)
}

fn process_v1_line<W: Write>(line: &str, writer: &mut W) -> std::io::Result<bool> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let (resp, should_exit) = crate::sidecar::handle_line(trimmed);
    crate::sidecar::write_response(writer, &resp)?;
    Ok(should_exit)
}

/// `--sidecar` 的双协议入口：按首帧自动区分 v1 / v2。
///
/// * 首帧是非空 `hello` → 走严格 v2（不先发 ready，行为与 `--sidecar-v2` 相同）；
/// * 否则 → 走 v1（发 `ready` protocolVersion=1，之后按 v1 帧处理）。
///
/// 需要严格确定性时请显式用 `--sidecar-v2` / `--sidecar-v1`（或 `--protocol`）。
pub fn serve_auto() -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let (tx, rx) = mpsc::channel::<std::io::Result<String>>();
    // 读线程：一旦主循环退出，tx 被丢弃后 send 失败，线程自行结束。
    std::thread::spawn(move || {
        let mut lock = stdin.lock();
        let mut line = String::new();
        loop {
            line.clear();
            match std::io::BufRead::read_line(&mut lock, &mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if tx.send(Ok(line.clone())).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        }
    });

    let deadline = Instant::now() + AUTO_DETECT_GRACE;
    let mut first: Option<String> = None;
    let mut eof = false;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        match rx.recv_timeout(remaining) {
            Ok(Ok(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                first = Some(line);
                break;
            }
            Ok(Err(e)) => return Err(e),
            Err(mpsc::RecvTimeoutError::Timeout) => break,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                eof = true;
                break;
            }
        }
    }

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    if first.as_deref().map(is_hello_line).unwrap_or(false) {
        let mut session = Session::new();
        let mut should_exit = false;
        if let Some(line) = &first {
            should_exit = process_v2_line(&mut session, line, &mut out)?;
        }
        if !should_exit {
            for item in rx {
                let line = item?;
                if process_v2_line(&mut session, &line, &mut out)? {
                    break;
                }
            }
        }
    } else {
        crate::sidecar::write_response(&mut out, &crate::sidecar::ready_response())?;
        if eof {
            return Ok(());
        }
        let mut should_exit = false;
        if let Some(line) = &first {
            should_exit = process_v1_line(line, &mut out)?;
        }
        if !should_exit {
            for item in rx {
                let line = item?;
                if process_v1_line(&line, &mut out)? {
                    break;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
