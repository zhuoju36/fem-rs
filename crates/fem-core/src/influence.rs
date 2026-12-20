//! 影响线与移动荷载包络。
//!
//! # 影响线（influence line）
//!
//! **影响线**回答的是：一个**单位荷载**沿指定路径移动时，某个**固定响应量**
//!（位移 / 支座反力 / 单元端力）如何随荷载位置变化。对线性结构，它只是
//! **线性求解的重复**：
//!
//! ```text
//!   对每个路径位置 k：
//!     K · u_k = F_k        F_k = 单位荷载作用在 path[k] 的 comp 分量上
//!     r_k     = ℓ(u_k)     ℓ 是线性的响应提取（位移 / 反力 / 端力分量）
//! ```
//!
//! 刚度矩阵 `K` 与约束在整条路径上**不变**，变的只有右端项。
//!
//! ## 符号约定
//!
//! * 单位荷载幅值 = `sign · 1.0`，作用在**全局自由度分量** `comp` 上。`comp`
//!   的含义由模型的 `ndf` 决定（2D 框架 `ndf = 3` 时 `0 = u_x`、`1 = u_y`、
//!   `2 = θ_z`）。竖向向下荷载取 `comp = 1, sign = -1.0`（全局 y 向上为正）。
//! * 响应值的正负**沿用内核既有约定**，不是影响线另行定义：
//!   - [`InfluenceResponse::Displacement`]：沿该全局自由度正方向为正；
//!   - [`InfluenceResponse::Reaction`]：**支座对结构的作用力**，与
//!     [`crate::analysis::LinearResult::reactions`] 同口径（竖向反力向上为正）；
//!   - [`InfluenceResponse::EndForce`]：单元**局部端力**，与
//!     [`crate::analysis::ElementForces`] 同口径。2D 框架下跨中"下缘受拉为正"
//!     的弯矩取左单元的 `index = 5`（右端弯矩 `M₂ = +local[5]`）；右单元同一
//!     截面的正弯矩是 `−local[2]`（`M₁ = −local[2]`），符号相反，使用时务必
//!     按 [`crate::analysis::ElementForces`] 的分量表换算成截面图值。
//!
//! ## `gravity` 语义
//!
//! `gravity ≠ 0` 时每个路径位置的响应都是**自重态 + 单位荷载响应**：
//!
//! ```text
//!   values[k] = r(自重) + r(单位荷载 @ path[k])
//! ```
//!
//! 因此严格的"单位荷载影响线"（教科书定义）请传 `gravity = 0`。保留 `gravity`
//! 是为了让"含恒载的总响应"与移动荷载包络共用同一条线性求解路径；自重态在
//! 各位置是**常数**，只会整体平移曲线，不影响极值位置。
//!
//! # 移动荷载包络（moving load envelope）
//!
//! 一列车由若干集中荷载组成（`convoy: (结点偏移, 幅值)`），沿路径**逐个结点
//! 前进**。第 `k` 个行进位置把车辆 `j` 放在 `path[k + offset_j]`，幅值
//! `sign · magnitude_j`。若 `k + offset_j` 超出路径末端，该车在本位置**被忽略**，
//! 并计入 [`MovingLoadEnvelope::truncated_positions`]；若某位置所有车辆都越界，
//! 该位置不产生荷载、不参与包络。
//!
//! 每个位置解一次线性问题（叠加所有在路径上的车辆）：
//!
//! ```text
//!   total(k) = 自重态 + Σ_j r(单位荷载 @ path[k + offset_j]) · magnitude_j
//!   max[i]   = max_k total(k)[i]      min[i] = min_k total(k)[i]
//! ```
//!
//! `max_at[i]` / `min_at[i]` 是取到极值时**第一辆车**所在的路径结点（即
//! `path[k]`）；并列时取**第一个**行进位置。由线性性，"先算影响线再按车辆
//! 叠加"与"每位置直接叠加车辆荷载求解"完全等价，这里选后者（少一层存储）。
//!
//! # 线性假定（重要）
//!
//! 影响线与包络**只对线性问题有效**。叠加原理要求
//! `r(F₁ + F₂) = r(F₁) + r(F₂)`，而几何非线性（大位移 / 共旋）、材料非线性
//! （塑性铰、只受拉索的主动集）都会破坏它。本模块在装配时**冻结**刚度矩阵并
//! 复用同一次 LDLᵀ 分解，因此：
//!
//! * 非线性单元（共旋、塑性、只受拉索等）不会在这里被正确追踪 —— 索的
//!   松弛/张紧与塑性铰的出现都依赖荷载历史；
//! * 需要非线性影响线时只能**逐荷载位置重新做非线性求解**再拼曲线，本模块
//!   **不提供**（请用 [`crate::nonlinear`] 自行循环）。
//!
//! # 分解复用与性能边界
//!
//! 同一模型、同一刚度矩阵只**装配 + 分解一次**
//!（[`crate::analysis::assemble_and_factor`] 返回的
//! [`crate::analysis::FactoredSystem`]），每个路径位置只做一次前代/回代：
//!
//! ```text
//!   影响线：O(装配) + O(1 × 分解) + O(路径点数 × 回代)
//!   包络：  O(装配) + O(1 × 分解) + O(行进位置数 × 回代)
//! ```
//!
//! **不是** `O(路径点数 × 分解)`。稀疏 LDLᵀ 的数值分解远贵于回代（大模型常差
//! 1–2 个数量级），路径点数越多收益越大。求解统计（分解次数 / 回代次数）由
//! [`solve_influence_lines_with_stats`] / [`solve_moving_envelope_with_stats`]
//! 返回，可直接作为性能证据。
//!
//! # 支持范围
//!
//! * **支持**：静力线性模型（含端部释放、弹簧支座、自重基准、MPC 多点约束）；
//!   响应类型为位移分量 / 支座反力分量 / 单元局部端力分量；
//! * **不支持**：几何/材料非线性（见上）、动力与模态响应、任意分布荷载的
//!   影响线（路径只给结点序列，移动的是**集中**单位荷载）、需要"沿截面
//!   任意点"内力的响应（端力只给单元**端部**截面；跨中弯矩请用左单元
//!   `index = 5` 或插值两端端力）。
//!
//! # 当前实现的一个接口约定
//!
//! [`InfluenceLine::values`] 的内层向量已经包含**全部** `responses`，路径结点
//! 在 [`InfluenceLine::stations`] 中。因此一条路径只产生**一个**
//! [`InfluenceLine`]；[`solve_influence_lines`] 返回的 `Vec` 当前恒为单元素，
//! 保留 `Vec` 是为了与 wasm 接口（`InfluenceLine[]`）对齐并容纳未来的
//! 多路径 / 多分解来源。

use crate::analysis::{assemble_and_factor, LinearResult, Loads};
use crate::error::{FemError, Result};
use crate::model::Model;

/// 要提取的响应量（一个路径位置给出一个标量）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfluenceResponse {
    /// **位移分量**：结点 `node` 的全局自由度分量 `comp`。
    ///
    /// 被端部释放 / 无人使用而剔除的自由度不在方程组里，其位移恒为 0
    ///（无物理意义）；本模块不为此报错，但调用方应避免请求。
    Displacement { node: u32, comp: usize },
    /// **支座反力分量**：结点 `node` 的全局自由度分量 `comp`。
    ///
    /// 与 [`crate::analysis::LinearResult::reactions`] 同口径（支座对结构的作用力）。
    /// 非支座（自由、无弹簧）自由度上恒为 0。
    Reaction { node: u32, comp: usize },
    /// **单元局部端力分量**：单元 `element`（按编号查找）的第 `index` 个局部端力。
    ///
    /// 长度与分量顺序见 [`crate::analysis::ElementForces`]
    ///（= 该单元 `n_local()`）；越界在求解前显式报错。
    EndForce { element: u32, index: usize },
}

/// 影响线请求。
#[derive(Debug, Clone, PartialEq)]
pub struct InfluenceRequest {
    /// 移动单位荷载所经过的**结点序列**（按路径顺序；结点可重复，但通常不重复）。
    pub path: Vec<u32>,
    /// 施加的全局自由度分量（`0..ndf`）。
    pub comp: usize,
    /// 单位荷载的符号（竖向向下通常取 `-1.0`，见模块文档"符号约定"）。
    pub sign: f64,
    /// 要提取的响应列表；每个路径位置返回同样长度的响应向量。
    pub responses: Vec<InfluenceResponse>,
}

/// 一条影响线。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InfluenceLine {
    /// 每个路径位置对应一个 `responses.len()` 长度的响应向量。
    ///
    /// `values[k][i]` = 单位荷载位于 `stations[k]` 时第 `i` 个响应的值
    ///（`gravity ≠ 0` 时还包含自重态，见模块文档）。
    pub values: Vec<Vec<f64>>,
    /// 每个路径位置的加载结点（与 `values` 一一对应）。
    pub stations: Vec<u32>,
}

/// 移动荷载请求（一列车 = 若干集中荷载）。
#[derive(Debug, Clone, PartialEq)]
pub struct MovingLoadRequest {
    /// 列车沿其前进的结点序列（包络的"行进位置"就是 `path[k]`，`k = 0..path.len()`）。
    pub path: Vec<u32>,
    /// 施加的全局自由度分量（`0..ndf`）。
    pub comp: usize,
    /// 荷载符号；每辆车的实际幅值 = `sign · magnitude`。
    pub sign: f64,
    /// 一列车的组成：`(结点偏移, 幅值)`。偏移是**沿路径的结点数**（可为 0）。
    pub convoy: Vec<(usize, f64)>,
    /// 要提取的响应列表。
    pub responses: Vec<InfluenceResponse>,
}

/// 移动荷载包络。
///
/// `max` / `min` 是**逐响应**在所有行进位置上的极值（含符号；含自重基准）。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MovingLoadEnvelope {
    /// 每个响应在所有行进位置上的最大值（含符号）。
    pub max: Vec<f64>,
    /// 每个响应在所有行进位置上的最小值（含符号）。
    pub min: Vec<f64>,
    /// 取到最大值的"第一辆车所在的路径起点结点"（`path[k]`；并列取第一个位置）。
    pub max_at: Vec<u32>,
    /// 取到最小值的"第一辆车所在的路径起点结点"（并列取第一个位置）。
    pub min_at: Vec<u32>,
    /// 每个**实际参与包络**的行进位置的第一辆车结点（`path[k]`）。
    ///
    /// 仅当该位置至少有一辆车落在路径上时才记录（全部越界的位置不产生荷载，
    /// 不参与包络）。与 `values` 一一对应。
    pub stations: Vec<u32>,
    /// 每个参与包络的行进位置的完整响应向量（含自重基准），与 `stations` 对应。
    ///
    /// 诊断 / 测试用（例如检查包络极值出现在哪个位置、叠加是否线性）。
    pub values: Vec<Vec<f64>>,
    /// **至少一辆车越出路径末端**的行进位置个数。
    ///
    /// 越界的车辆在该位置被忽略；若某位置所有车辆都越界，该位置整体跳过
    ///（不进入 `stations` / `values`，但仍计入本计数）。
    pub truncated_positions: usize,
}

/// 一次求解的统计（性能证据 / 测试用）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolveStats {
    /// 刚度矩阵的**数值分解次数**（复用分解时恒为 1）。
    pub factorizations: usize,
    /// **前代/回代次数** = 求解的右端项个数（影响线 = 路径点数；包络 =
    /// 实际参与包络的行进位置数）。
    pub substitutions: usize,
}

/// 分辨率更高的响应描述（内部用；把"结点/单元编号"换成"全局自由度/单元位置"）。
#[derive(Debug, Clone, Copy)]
enum ResolvedResponse {
    Displacement { global: usize },
    Reaction { global: usize },
    EndForce { element_pos: usize, index: usize },
}

/// 校验路径非空、结点存在、分量在 `0..ndf` 内。
fn validate_path(model: &Model, path: &[u32], comp: usize) -> Result<()> {
    if path.is_empty() {
        return Err(FemError::Invalid(
            "影响线 / 移动荷载路径不能为空：path 至少需要一个结点".into(),
        ));
    }
    if comp >= model.ndf {
        return Err(FemError::Dimension(format!(
            "荷载分量 {comp} 超出每节点自由度数 ndf = {}",
            model.ndf
        )));
    }
    for &node in path {
        model.node_pos(node)?;
    }
    Ok(())
}

/// 校验 `sign` 与车辆幅值都是有限值（NaN / ±Infinity 会静默污染包络）。
fn check_finite(sign: f64, convoy: &[(usize, f64)]) -> Result<()> {
    if !sign.is_finite() {
        return Err(FemError::Invalid(format!(
            "荷载符号 sign 必须是有限值，实际 {sign}"
        )));
    }
    for (offset, magnitude) in convoy {
        if !magnitude.is_finite() {
            return Err(FemError::Invalid(format!(
                "车辆（偏移 {offset}）的幅值必须是有限值，实际 {magnitude}"
            )));
        }
    }
    Ok(())
}

/// 把响应描述解析成"全局自由度 / 单元位置 + 局部下标"，并在求解前做边界校验。
fn resolve_responses(
    model: &Model,
    responses: &[InfluenceResponse],
) -> Result<Vec<ResolvedResponse>> {
    let mut out = Vec::with_capacity(responses.len());
    for (i, r) in responses.iter().enumerate() {
        match *r {
            InfluenceResponse::Displacement { node, comp } => {
                let pos = model.node_pos(node)?;
                check_response_comp(model, comp, i, "Displacement", node)?;
                out.push(ResolvedResponse::Displacement {
                    global: model.dof_index(pos, comp),
                });
            }
            InfluenceResponse::Reaction { node, comp } => {
                let pos = model.node_pos(node)?;
                check_response_comp(model, comp, i, "Reaction", node)?;
                out.push(ResolvedResponse::Reaction {
                    global: model.dof_index(pos, comp),
                });
            }
            InfluenceResponse::EndForce { element, index } => {
                let element_pos = model
                    .elements
                    .iter()
                    .position(|e| e.id() == element)
                    .ok_or(FemError::UnknownElement(element))?;
                let n_local = model.elements[element_pos].n_local();
                if index >= n_local {
                    return Err(FemError::Dimension(format!(
                        "响应 #{i}（EndForce）的 index = {index} 越界：单元 {element} 只有 \
                         {n_local} 个局部端力分量"
                    )));
                }
                out.push(ResolvedResponse::EndForce { element_pos, index });
            }
        }
    }
    Ok(out)
}

fn check_response_comp(model: &Model, comp: usize, i: usize, kind: &str, node: u32) -> Result<()> {
    if comp >= model.ndf {
        return Err(FemError::Dimension(format!(
            "响应 #{i}（{kind}）的分量 comp = {comp} 越界：结点 {node} 只有 {} 个自由度",
            model.ndf
        )));
    }
    Ok(())
}

/// 从一次线性解里按解析后的响应列表取出响应向量。
fn extract(resolved: &[ResolvedResponse], result: &LinearResult) -> Vec<f64> {
    resolved
        .iter()
        .map(|r| match *r {
            ResolvedResponse::Displacement { global } => result.displacements[global],
            ResolvedResponse::Reaction { global } => result.reactions[global],
            ResolvedResponse::EndForce { element_pos, index } => {
                result.element_forces[element_pos].local[index]
            }
        })
        .collect()
}

/// 影响线 / 移动荷载包的悬链线**松弛守卫**。
///
/// 线性影响线要求参考构形下每个悬链线单元都是张紧的（切线刚度正定、横向
/// 刚度有定义）。若某根索在预加载平衡下松弛（或最小张力为 0），"单位移动
/// 荷载的线性响应"与该索的状态切换有关，叠加原理不再成立 —— 显式拒绝并
/// 指出具体单元，而不是静默用很小的正则刚度算出一条没有物理意义的影响线。
fn ensure_catenary_taut_at_reference(model: &Model, analysis: &str) -> Result<()> {
    if !model.has_catenary_cable() {
        return Ok(());
    }
    let reference = crate::analysis::catenary_reference(model)?
        .ok_or_else(|| FemError::Invalid("悬链线参考位移缺失（内部错误）".into()))?;
    let results = model.catenary_results(&reference)?;
    for result in results {
        if result.response.state == crate::element::catenary::CatenaryState::Slack
            || result.response.min_tension <= 0.0
        {
            return Err(FemError::NotImplementedOwned(format!(
                "{analysis}：悬链线索单元 {} 在预加载参考构形下松弛 / 最小张力为 0 \
                 （T1={:.6e}, T2={:.6e}, Tmin={:.6e}）。松弛索没有唯一的线性横向刚度，\
                 线性影响线 / 移动荷载包络没有明确定义。请施加足够预张力 / 缩短无应力长度 \
                 使索张紧，或改用非线性静力 / 弧长法",
                result.element,
                result.response.tension_1,
                result.response.tension_2,
                result.response.min_tension
            )));
        }
    }
    Ok(())
}

/// 求解影响线。
///
/// 对 `request.path` 的每个结点 `path[k]`，在分量 `request.comp` 上施加
/// `request.sign · 1.0` 的集中荷载，解一次线性问题并提取 `request.responses`。
///
/// * 刚度矩阵只**装配 + 分解一次**，每个路径位置只做一次前代/回代；
/// * `gravity` 给出自重基准（含在响应里；纯影响线请传 `0`，见模块文档）；
/// * 空路径 / 非法分量 / 未知结点 / 未知单元 / 端力下标越界都显式报错。
///
/// 返回的 `Vec<InfluenceLine>` 当前恒为单元素（见模块文档"接口约定"）。
pub fn solve_influence_lines(
    model: &Model,
    gravity: f64,
    request: &InfluenceRequest,
) -> Result<Vec<InfluenceLine>> {
    Ok(solve_influence_lines_with_stats(model, gravity, request)?.0)
}

/// [`solve_influence_lines`] 的带统计版本：额外返回分解/回代次数（性能证据）。
pub fn solve_influence_lines_with_stats(
    model: &Model,
    gravity: f64,
    request: &InfluenceRequest,
) -> Result<(Vec<InfluenceLine>, SolveStats)> {
    // 结点局部坐标轴目前只支持线性静力（而且不支持 MPC）：影响线/移动荷载的
    // 加载位置与响应自由度都按**全局**自由度定义，局部基会改变"在哪个自由度上加
    // 单位荷载"的可解释性 —— fail-closed，显式拒绝。
    crate::analysis::ensure_no_node_axes(model)?;
    // P5.2b：材料非线性实体（hex8_j2）需要 Newton + 塑性状态机；影响线是**线性**
    // 静力（叠加原理），屈服后叠加不再成立 —— 显式拒绝，不静默按线弹性算。
    model.ensure_no_material_solid("影响线（线性静力）")?;
    ensure_catenary_taut_at_reference(model, "影响线（线性静力）")?;
    validate_path(model, &request.path, request.comp)?;
    check_finite(request.sign, &[])?;
    let resolved = resolve_responses(model, &request.responses)?;

    let system = assemble_and_factor(model, gravity)?;

    let mut values: Vec<Vec<f64>> = Vec::with_capacity(request.path.len());
    let mut stations: Vec<u32> = Vec::with_capacity(request.path.len());
    for &node in &request.path {
        let mut loads = Loads::new();
        // ⚠️ 用 entry 累加而不是 insert：若同一路径结点重复出现，insert 会覆盖。
        *loads.entry((node, request.comp)).or_insert(0.0) += request.sign * 1.0;
        let result = system.solve(model, &loads)?;
        values.push(extract(&resolved, &result));
        stations.push(node);
    }

    let stats = SolveStats {
        factorizations: system.n_factorizations(),
        substitutions: system.n_solves(),
    };
    Ok((vec![InfluenceLine { values, stations }], stats))
}

/// 求解移动荷载包络。
///
/// 列车（`request.convoy`）沿 `request.path` 逐个结点前进；每个行进位置
/// `k` 把所有"未越界"的车辆荷载叠加后解一次线性问题，逐响应取最大/最小值
/// 与取极值的位置。越界车辆被忽略，并计入
/// [`MovingLoadEnvelope::truncated_positions`]。
///
/// * 刚度矩阵只**装配 + 分解一次**，每个行进位置只做一次前代/回代；
/// * `gravity` 给出自重基准；由线性性，
///   `max = 自重态 + max(移动荷载响应)`（常数平移不改变极值位置）；
/// * 空路径 / 空 `convoy` / 非法分量 / 未知结点 / 未知单元 / 端力下标越界
///   都显式报错；**所有车辆在所有位置都越界**时也报错（包络无定义）。
pub fn solve_moving_envelope(
    model: &Model,
    gravity: f64,
    request: &MovingLoadRequest,
) -> Result<MovingLoadEnvelope> {
    Ok(solve_moving_envelope_with_stats(model, gravity, request)?.0)
}

/// [`solve_moving_envelope`] 的带统计版本：额外返回分解/回代次数（性能证据）。
pub fn solve_moving_envelope_with_stats(
    model: &Model,
    gravity: f64,
    request: &MovingLoadRequest,
) -> Result<(MovingLoadEnvelope, SolveStats)> {
    // 结点局部坐标轴目前只支持线性静力：同影响线，显式拒绝（fail-closed）。
    crate::analysis::ensure_no_node_axes(model)?;
    // P5.2b：同影响线 —— 材料非线性实体不在线性叠加路径上。
    model.ensure_no_material_solid("移动荷载包络（线性静力）")?;
    ensure_catenary_taut_at_reference(model, "移动荷载包络（线性静力）")?;
    validate_path(model, &request.path, request.comp)?;
    if request.convoy.is_empty() {
        return Err(FemError::Invalid(
            "移动荷载的 convoy 不能为空：一列车至少需要一辆车（偏移, 幅值）".into(),
        ));
    }
    check_finite(request.sign, &request.convoy)?;
    let resolved = resolve_responses(model, &request.responses)?;
    let n_resp = resolved.len();

    // 若所有车辆偏移都 >= 路径长度，列车永远不会出现在路径上 ⇒ 包络无定义。
    if request
        .convoy
        .iter()
        .all(|(offset, _)| *offset >= request.path.len())
    {
        return Err(FemError::Invalid(format!(
            "convoy 中所有车辆的结点偏移都 >= 路径长度 {}：列车从不落在路径上，包络无定义",
            request.path.len()
        )));
    }

    let system = assemble_and_factor(model, gravity)?;

    let mut max = vec![f64::NEG_INFINITY; n_resp];
    let mut min = vec![f64::INFINITY; n_resp];
    let mut max_at = vec![0u32; n_resp];
    let mut min_at = vec![0u32; n_resp];
    let mut stations: Vec<u32> = Vec::new();
    let mut values: Vec<Vec<f64>> = Vec::new();
    let mut truncated_positions = 0usize;

    for k in 0..request.path.len() {
        let start = request.path[k];
        let mut loads = Loads::new();
        let mut on_path = 0usize;
        let mut truncated = false;
        for &(offset, magnitude) in &request.convoy {
            let Some(point) = k.checked_add(offset) else {
                truncated = true;
                continue;
            };
            if point >= request.path.len() {
                truncated = true;
                continue;
            }
            let node = request.path[point];
            *loads.entry((node, request.comp)).or_insert(0.0) += request.sign * magnitude;
            on_path += 1;
        }
        if truncated {
            truncated_positions += 1;
        }
        if on_path == 0 {
            // 本位置所有车辆都越界：没有移动荷载作用，不参与包络。
            continue;
        }

        let result = system.solve(model, &loads)?;
        let v = extract(&resolved, &result);
        for i in 0..n_resp {
            if v[i] > max[i] {
                max[i] = v[i];
                max_at[i] = start;
            }
            if v[i] < min[i] {
                min[i] = v[i];
                min_at[i] = start;
            }
        }
        stations.push(start);
        values.push(v);
    }

    // 上面已排除"所有车辆偏移都越界"，因此至少有一个位置有车；
    // 这里再兜底（offset 为 usize 且 k 从 0 开始，理论上不会触发）。
    if stations.is_empty() {
        return Err(FemError::Invalid(
            "移动荷载包络为空：没有任何行进位置能让至少一辆车落在路径上".into(),
        ));
    }

    let stats = SolveStats {
        factorizations: system.n_factorizations(),
        substitutions: system.n_solves(),
    };
    Ok((
        MovingLoadEnvelope {
            max,
            min,
            max_at,
            min_at,
            stations,
            values,
            truncated_positions,
        },
        stats,
    ))
}
