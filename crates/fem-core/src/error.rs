//! 语言无关的错误类型。
//!
//! `fem-wasm` 会把 `FemError` 映射为带**稳定错误码**的 JS 异常对象，
//! 前端据此做分支处理（例如 `MATRIX_SINGULAR` 提示检查约束是否缺失）。

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FemError {
    /// 节点重复
    DuplicateNode(u32),
    /// 未知节点
    UnknownNode(u32),
    /// 未知单元
    UnknownElement(u32),
    /// 退化单元（零长度、零面积、负面积等）
    DegenerateElement(String),
    /// 维度不匹配
    Dimension(String),
    /// 线性求解失败（奇异矩阵等）
    SingularMatrix(String),
    /// 线性代数层错误
    Linear(String),
    /// 建模错误（自由度冲突、荷载施加在无效自由度上等）
    Invalid(String),
    /// **分析选项 / 时程输入数据**非法（表格波形、地面运动方向等）。
    /// 与建模错误区分：前端据此提示"改工况参数"而不是"改模型"。
    InvalidOptions(String),
    /// 尚未实现的能力（避免静默降级）
    NotImplemented(&'static str),
    /// 尚未实现、但需要携带**运行期上下文**（单元号 / 分析类型 / 替代方案）的能力。
    ///
    /// 与 [`FemError::NotImplemented`] 同一错误码 `NOT_IMPLEMENTED`，区别只是
    /// 消息不是 `&'static str`。用于 P4.1：纯板/纯膜在非线性、屈曲、时程等入口
    /// 需要点名具体单元，静态字符串无法表达。
    NotImplementedOwned(String),
    /// **倾斜面（P4.1 未支持）**：纯板/纯膜要求面法向沿全局轴。
    ///
    /// 错误码 `INCLINED_SURFACE_NOT_SUPPORTED`。P4.2 会用结点局部轴/MPC
    /// 实现方向约束；在此之前内核显式拒绝，绝不按"零对角自动约束"糊过去
    /// （倾斜面对角非零但秩亏，见 ADR-0029 §1.3）。
    InclinedSurface(String),
}

impl FemError {
    /// 稳定错误码，供跨语言使用。
    pub fn code(&self) -> &'static str {
        match self {
            FemError::DuplicateNode(_) => "DUPLICATE_NODE",
            FemError::UnknownNode(_) => "UNKNOWN_NODE",
            FemError::UnknownElement(_) => "UNKNOWN_ELEMENT",
            FemError::DegenerateElement(_) => "DEGENERATE_ELEMENT",
            FemError::Dimension(_) => "DIMENSION_MISMATCH",
            FemError::SingularMatrix(_) => "MATRIX_SINGULAR",
            FemError::Linear(_) => "LINEAR_ALGEBRA",
            FemError::Invalid(_) => "INVALID_MODEL",
            FemError::InvalidOptions(_) => "INVALID_OPTIONS",
            FemError::NotImplemented(_) => "NOT_IMPLEMENTED",
            FemError::NotImplementedOwned(_) => "NOT_IMPLEMENTED",
            FemError::InclinedSurface(_) => "INCLINED_SURFACE_NOT_SUPPORTED",
        }
    }
}

impl fmt::Display for FemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FemError::DuplicateNode(id) => write!(f, "duplicate node id {id}"),
            FemError::UnknownNode(id) => write!(f, "unknown node id {id}"),
            FemError::UnknownElement(id) => write!(f, "unknown element id {id}"),
            FemError::DegenerateElement(m) => write!(f, "degenerate element: {m}"),
            FemError::Dimension(m) => write!(f, "dimension mismatch: {m}"),
            FemError::SingularMatrix(m) => write!(f, "singular matrix: {m}"),
            FemError::Linear(m) => write!(f, "linear algebra failure: {m}"),
            FemError::Invalid(m) => write!(f, "invalid model: {m}"),
            FemError::InvalidOptions(m) => write!(f, "invalid options: {m}"),
            FemError::NotImplemented(m) => write!(f, "not implemented: {m}"),
            FemError::NotImplementedOwned(m) => write!(f, "not implemented: {m}"),
            FemError::InclinedSurface(m) => write!(f, "inclined surface not supported: {m}"),
        }
    }
}

impl std::error::Error for FemError {}

impl From<fem_linalg::LinError> for FemError {
    fn from(e: fem_linalg::LinError) -> Self {
        match e {
            fem_linalg::LinError::Sparse(m) => FemError::SingularMatrix(m),
            other => FemError::Linear(format!("{other}")),
        }
    }
}

pub type Result<T> = std::result::Result<T, FemError>;
