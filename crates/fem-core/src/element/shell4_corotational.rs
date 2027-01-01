//! **共旋 MITC4 壳单元**：大位移、大转动、小应变（板/墙/壳的几何非线性）。
//!
//! ## 为什么需要它
//!
//! 线性 [`Shell4`](super::shell4::Shell4) 只在**初始构形**上装配刚度；板/墙发生
//! 大位移大转动时（`sap2000-parity.md` §六 第 4 项），线性壳会给出完全错误的
//! 结果。本单元在**现有 MITC4 线性壳外面包一层共旋框架**，局部单元**不重写**：
//!
//! ```text
//!   全局位移 u ──► 扣除单元刚体运动 ──► 局部变形 d ──► 现有 Shell4 刚度 K ──► 局部内力
//!        ▲                                                                    │
//!        └──────────────── Tᵀ 变换回全局 ◄───────────────────────────────────┘
//! ```
//!
//! ## 共旋框架的构造（"平均角点位移 + 极点旋转"）
//!
//! ### 1. 参考局部框架 `R₀`
//!
//! 由**初始** 4 角点 `X₁..X₄` 构造右手正交框架 `R₀ = [e₁;e₂;e₃]`（**行** =
//! 局部轴在全局中的方向）：
//!
//! ```text
//!   e₁ = (X₂ − X₁)/|X₂ − X₁|                （1→2 边）
//!   n  = (X₃ − X₁) × (X₄ − X₂)              （对角线叉积，对畸变四边形更稳）
//!   e₃ = n/|n| ,  e₂ = normalize(e₃ × e₁) ,  e₃ ← e₁ × e₂   （正交化，det = +1）
//! ```
//!
//! ### 2. 当前局部框架 `R_c`：节点旋转矩阵的平均（极点旋转）
//!
//! 每个节点的材料坐标系由旋转向量 `θᵢ` 给出：`Rᵢ = exp([θᵢ]×)`（初始为 `I`）。
//! 取 4 个节点的**四元数平均**（等价于"平均旋转的极分解"的数值稳定形式）得到
//! 平均旋转 `R_fit`，当前框架定义为
//!
//! ```text
//!   R_c = R₀ · R_fitᵀ          （行仍 = 当前局部轴在全局中的方向）
//!   x̄_c = ¼·Σ xᵢ              （当前形心 = 初始形心 + 平均角点位移）
//! ```
//!
//! 选择"由节点旋转求框架"而不是"由变形后角点位置求框架"，有两个关键理由：
//!
//! 1. 它正是任务书建议的"平均角点位移 + 极点旋转"路线；
//! 2. **小位移极限精确**：纯平动扰动不改变 `R_c`，因此 `∂d/∂u` 在 `u = 0`
//!    处是块对角的 `diag(R₀)`，一致切线在 `u = 0` 与线性 [`Shell4`] 的
//!    `TᵀKT` **完全一致**（钻孔人工刚度的平均转动模态除外，见"已知局限"）。
//!    若用"角点几何"求框架，平动会带动框架转动，在钻孔刚度上引入
//!    `O(drilling_factor)` 的伪耦合，小位移对拍只能到 `1e-4`，达不到 `1e-9`。
//!
//! ### 3. 主观性（objecivity）
//!
//! 整体刚体运动 `xᵢ → Q xᵢ + t`、节点旋转 `Rᵢ → Q Rᵢ` 下：
//!
//! * `R_fit → Q R_fit`（四元数左乘 `q_Q`，平均与归一化保持左乘），故
//!   `R_c → R₀ (Q R_fit)ᵀ = R_c Qᵀ`；
//! * `x̄_c → Q x̄_c + t`；
//!
//! 代入下节的局部变形，`QᵀQ = I` 逐项抵消，得到 `d = 0`。这就是刚体旋转
//! 不变性的来源，也是验收里"任意大角度刚体旋转 ⇒ 应变能/内力/端力为零"的
//! 依据。
//!
//! ## 从全局位移中扣除刚体运动
//!
//! 每节点 6 自由度 `(u,v,w,θx,θy,θz)`，**转动自由度是旋转向量**（弧度）。
//! 局部变形向量 `d = [d_t¹,d_r¹, …, d_t⁴,d_r⁴]`（24 维）：
//!
//! ```text
//!   d_tⁱ = R_c·(xᵢ − x̄_c) − R₀·(Xᵢ − X̄₀)          （平动：当前局部坐标 − 参考局部坐标）
//!   d_rⁱ = log( R_c · Rᵢ · R₀ᵀ )                   （转动：节点相对当前框架的转动）
//! ```
//!
//! `d_r` 用矩阵对数（[`log_rot`]）而不是小角度近似：刚体旋转下
//! `R_c Rᵢ R₀ᵀ = (R₀R_fitᵀ)(Q Rᵢ⁰)R₀ᵀ = I`（因 `R_fit = Q`、`Rᵢ = Q`），
//! 精确到机器精度。
//!
//! ## 局部仍用 MITC4；能量与一致切线
//!
//! 把参考局部坐标 `aᵢ = R₀(Xᵢ − X̄₀)` 投影到局部平面（节点 1 置原点、`z = 0`），
//! 用**同一套** [`Shell4`](super::shell4::Shell4) 求局部刚度 `K`（2×2 Gauss 的
//! 膜 + MITC4 弯曲 + 钻孔），于是：
//!
//! ```text
//!   Π(u) = ½·d(u)ᵀ·K·d(u) − F_ext·u
//!   f_material = ∂Π/∂u                 （应变能的精确梯度）
//!   K_T        = ∂f_material/∂u
//!   f_int      = f_material − f_equiv  （与 Shell4 相同的内力口径）
//! ```
//!
//! 薄板剪切锁死、翘曲理想化、钻孔刚度全部**继承线性壳的既有行为**，
//! 共旋层不引入任何锁定。
//!
//! ### 内力：解析 Jacobian `B = ∂d/∂u`
//!
//! `f_material = Bᵀ·K·d`。`B` 用解析链式法则组装：
//!
//! * 平动：`∂d_t/∂u_t = R_c(δ − ¼)`；`∂d_t/∂u_rot = ∂R_c/∂u_rot·(xᵢ − x̄_c)`；
//! * 转动：`∂d_r/∂u_rot` 用 SO(3) 左 Jacobian 的逆 `J_l⁻¹(θᵢ)` 精确写出
//!   （见 [`jl_inv`]）；框架平均旋转对节点旋转的导数用中心差分
//!   （`∂R_c/∂u_rot`，12 列，步长 `1e-6` rad）；`∂d_r/∂u_trans = 0`。
//!
//! 因此 `f_material` **就是**应变能的精确梯度（不是"近似力"）。
//!
//! ### 一致切线：几何项用数值差分（**已知局限**）
//!
//! `Σ (∂²d/∂u²)ᵀ·K·d` 这一几何项没有解析展开。因为平动进入 `d` 是线性的
//! （`R_c` 只依赖转角），平动-平动块没有几何项：本实现用**精确材料项**
//! `M = BᵀKB`，只对 12 个**转动**自由度做**前向差分**（步长 `1e-6` rad）补出
//! 几何项，再按对称性补出平动-转动块、对称化。每单元每迭代 12 次内力评估。
//! 差分误差约 `1e-6` 相对量级。
//!
//! **实测收敛**（`tests/shell_corotational.rs`）：每个载荷步 4–6 次 Newton
//! 迭代收敛到 `1e-9` 量级残差。注意：共旋壳的**首次** Newton 修正可能出现
//! 残差暂时放大——线性预测构形的弦长/曲率关系含 `O(θ²)` 的几何量，而膜刚度
//! `EA` 比弯曲刚度大 3–4 个量级，伪膜力远大于外荷载；随后几次迭代迅速回落
//! （梁共旋单元同样存在这一现象）。差分只影响**收敛路径**，不影响收敛终点
//! ——因为内力本身是精确梯度。
//!
//! ## 荷载
//!
//! * `pressure` / `membrane`：与 [`Shell4`](super::shell4::Shell4) **同一入口、
//!   同一符号约定**（压力沿初始局部 `+e₃`，膜荷载沿 `e₁/e₂`）；等效节点荷载
//!   按**参考构形**一次算出并变换到全局，是**死荷载**（不随构形转动）；
//! * 温度：**不支持**。`set_thermal_expansion` / `set_temperature` 走 `Element`
//!   默认实现，显式报 `NOT_IMPLEMENTED`——共旋框架下温度自由曲率需要重新定义
//!   "局部温度应变的客观性"，当前未实现，**不静默忽略**；
//! * 自重 / 集中质量：`density > 0` 时按参考投影面积分配（与 `Shell4` 同口径，
//!   重力方向固定为全局 −Z）；
//! * 端部释放 / 分层 / 塑性 / MPC：不支持。
//!
//! ⚠️ **与非线性求解器的既有约定**：`Shell4`（以及 `Frame2D/Frame3D`）的
//! `tangent()` 返回的 `f_int` 已经扣掉了等效节点荷载 `f_equiv`，而非线性求解器
//! 的 `external_load()` 又把 `equivalent_nodal_loads()` 加进外荷载。这不是本单元
//! 引入的差异——本单元**与 `Shell4` 保持完全一致的约定**，因此：
//!
//! * `solveStatic`（线性切线）下压力/膜荷载与线性壳**逐位/1e-12 对拍**；
//! * `solveNonlinear` 下与 `Shell4` 的既有权衡相同（见 `nonlinear.rs` 的
//!   `external_load`）。需要非线性 + 压力时，请把压力换算成等效节点力加到
//!   `addLoad`，或等求解器统一两种口径（本次任务**未改动**共享路径，
//!   以保证"无共旋壳的模型逐位不变"）。
//!
//! ## 已知局限（请逐条阅读）
//!
//! 1. **几何项用差分**（见上）：每单元每 Newton 迭代 12 次转动列内力评估 +
//!    1 次基准，成本可观；切线精度约 `1e-6`，不是严格解析一致切线。
//! 2. **大应变 / 塑性不支持**：局部仍是线性 MITC4（小应变假定），应变 > 1%
//!    量级时结果不再可信；塑性、损伤、材料非线性均未实现。
//! 3. **平均旋转的奇异性**：4 个节点旋转相差接近 180° 时，四元数平均可能
//!    接近零向量（`|Σq| → 0`）。本实现回退到**节点 1 的旋转矩阵**并继续计算；
//!    这种"单个单元上接近 180° 的相对转动"本身已经超出共旋小应变适用范围，
//!    应在报告/建模层避免（细分网格）。
//! 4. **翘曲单元退化**：初始角点不共面时 `R₀` 由对角线叉积正交化而来，参考
//!    局部坐标投影到平面（`z = 0`）——与 `Shell4` "翘曲按投影平面理想化"
//!    同源；翘曲越大误差越大。当前框架由**节点旋转**决定，不跟随当前曲面法向，
//!    因此翘曲单元的大转动精度会低于平面单元；要严格曲面壳请细分网格。
//! 5. **退化几何**：1–2 边长为零、或对角线叉积为零（四点近似共线）显式报
//!    `DEGENERATE_ELEMENT`；接近退化时 `R₀` 对坐标舍入敏感。
//! 6. **钻孔人工刚度**：`Shell4` 的钻孔刚度是**非客观**的人工正则化（
//!    `drilling_factor`）。本单元把它作用在"相对框架的钻孔转动"上，因此在
//!    纯钻孔/平均转动模态上与线性 `Shell4` 有 `O(drilling_factor)` 的差异；
//!    对不激发钻孔的物理荷载（面内拉压、弯曲、横向剪力）小位移极限精确。
//! 7. **坐标绝对位置**：`d_t` 用全局坐标之差计算，坐标值远大于单元尺寸时
//!    （如 `1e6` m 处的 1 m 单元），`xᵢ − x̄_c` 的舍入会放大；建议平移整体
//!    坐标到与结构尺寸同量级。
//! 8. **不支持几何刚度矩阵**：`geometric_stiffness` 返回 `NOT_IMPLEMENTED`
//!    （几何刚度已包含在一致切线里，屈曲请用增量加载 `solveNonlinear`）。
//!
//! ## 与 `Frame3DCorotational` 的关系
//!
//! 两者都是"共旋框架 + 局部线性单元 + 能量一致内力"。区别：
//! * 梁的局部单元解析（`EA/EI/GJ`），能量直接写；
//! * 壳的局部单元是 MITC4，能量写成 `½dᵀKd`，`K` 复用现有壳刚度；
//! * 壳的转动用**矩阵对数**度量；梁用"初始三角架 + 最短旋转"。

use super::frame3d_corotational::{log_rot, rot_matrix};
use super::local_axes::sap_area_axes_with_normal;
use super::shell4::{axis_aligned_normal, Shell4, ShellBehavior};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::Orthotropic2D;
use crate::shell_stress::{ShellElementKind, ShellElementStress};
use std::cmp::Ordering;

/// 单元自由度数（4 节点 × 6）。
const NF: usize = 24;

/// 平均旋转对节点旋转求导的中心差分步长（弧度）。
const ROT_STEP: f64 = 1e-6;
/// 一致切线数值微分的步长（转动：弧度；平动列用解析材料项，不需要差分）。
const TANGENT_STEP_REL: f64 = 1e-7;

// ---------------------------------------------------------------------------
// 小工具：3 维向量 / 3×3 矩阵（行主序）
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// 3×3 矩阵乘向量（行主序）。
#[inline]
pub(crate) fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// 3×3 矩阵乘 3×3 矩阵（行主序）。
pub(crate) fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub(crate) fn transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// 旋转矩阵（行主序 9 元组）→ 3×3 数组。
pub(crate) fn from_flat(r: &[f64; 9]) -> [[f64; 3]; 3] {
    [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]]
}

/// 反对称矩阵的轴向量：`vee([b]×) = b`。
#[inline]
pub(crate) fn vee(m: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        0.5 * (m[2][1] - m[1][2]),
        0.5 * (m[0][2] - m[2][0]),
        0.5 * (m[1][0] - m[0][1]),
    ]
}

/// `[b]×`（行主序）。
#[inline]
pub(crate) fn skew(b: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -b[2], b[1]], [b[2], 0.0, -b[0]], [-b[1], b[0], 0.0]]
}

/// SO(3) **左 Jacobian 的逆** `J_l⁻¹(θ)`（log 映射在左扰动下的导数）。
///
/// ```text
///   J_l⁻¹(θ) = I − ½·[θ]× + a·[θ]×²,
///   a = 1/θ² − (1+cosθ)/(2·θ·sinθ)
/// ```
///
/// `θ → π` 时 `(1+cosθ)` 与 `sinθ` 同时趋于零，用极限值 `a = 1/π²` 避免 0/0；
/// 共旋框架下局部相对转动本来就应该很小，π 附近属于网格极粗 + 大转动的
/// 病态情形（模块文档"已知局限"）。
pub(crate) fn jl_inv(theta: [f64; 3]) -> [[f64; 3]; 3] {
    let t2 = dot(theta, theta);
    let t = t2.sqrt();
    let k = skew(theta);
    let k2 = mat_mul(&k, &k);
    let a = if t < 1e-6 {
        // 级数：a = 1/12 − t²/720 + O(t⁴)
        1.0 / 12.0 - t2 / 720.0
    } else if (t - std::f64::consts::PI).abs() < 1e-6 {
        1.0 / (t * t)
    } else {
        1.0 / t2 - (1.0 + t.cos()) / (2.0 * t * t.sin())
    };
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = -0.5 * k[i][j] + a * k2[i][j] + if i == j { 1.0 } else { 0.0 };
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 四元数：旋转矩阵 ↔ 四元数、平均旋转
// ---------------------------------------------------------------------------

/// 旋转矩阵 → 单位四元数 `[w,x,y,z]`（Shepperd 分支法）。
pub(crate) fn quat_from_rot(m: &[[f64; 3]; 3]) -> [f64; 4] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        ]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

/// 单位四元数 `[w,x,y,z]` → 旋转矩阵。
pub(crate) fn rot_from_quat(q: [f64; 4]) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// 4 个节点旋转矩阵的**四元数平均**（极点旋转）。
///
/// 先把所有四元数对齐到节点 1 的符号（`qᵢ·q₀ < 0` 则取反），再求和归一化。
/// 该操作与整体左乘 `q_Q` 交换（符号对齐的判定用内积，左乘保持内积），
/// 因此是**客观**的平均。
///
/// 若 4 个旋转相差接近 180°，`|Σq| → 0`，此时回退到节点 1 的旋转矩阵并继续
/// 计算（这是模块文档"已知局限 3"的情形，调用方应细分网格）。
pub(crate) fn average_rotation(rot: &[[[f64; 3]; 3]]) -> [[f64; 3]; 3] {
    let q0 = quat_from_rot(&rot[0]);
    let mut s = [0.0f64; 4];
    for r in rot {
        let mut q = quat_from_rot(r);
        if q[0] * q0[0] + q[1] * q0[1] + q[2] * q0[2] + q[3] * q0[3] < 0.0 {
            for v in q.iter_mut() {
                *v = -*v;
            }
        }
        for a in 0..4 {
            s[a] += q[a];
        }
    }
    let n = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
    if n.partial_cmp(&1e-12) != Some(Ordering::Greater) {
        return rot[0];
    }
    rot_from_quat([s[0] / n, s[1] / n, s[2] / n, s[3] / n])
}

// ---------------------------------------------------------------------------
// 参考框架
// ---------------------------------------------------------------------------

/// 参考（未变形）构形的局部框架。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    /// 行 = 局部轴在全局中的方向；`v_local = R·v_global`。
    pub(crate) r: [[f64; 3]; 3],
    /// 角点形心。
    pub(crate) c: [f64; 3],
}

impl Frame {
    #[inline]
    pub(crate) fn to_local(self, v: [f64; 3]) -> [f64; 3] {
        mat_vec(&self.r, v)
    }

    #[inline]
    pub(crate) fn to_global(self, v: [f64; 3]) -> [f64; 3] {
        [
            self.r[0][0] * v[0] + self.r[1][0] * v[1] + self.r[2][0] * v[2],
            self.r[0][1] * v[0] + self.r[1][1] * v[1] + self.r[2][1] * v[2],
            self.r[0][2] * v[0] + self.r[1][2] * v[1] + self.r[2][2] * v[2],
        ]
    }
}

/// 由 4 个**初始**角点构造参考右手正交框架（四边形，对角线叉积定法向）。
fn frame_from_points(p: &[[f64; 3]; 4], id: u32, what: &str) -> Result<Frame> {
    frame_from_slice(p, id, what, "shell4_corotational")
}

/// 由 3 或 4 个**初始**角点构造参考右手正交框架（P4.2b 三角单元共用）。
///
/// * `p.len() == 4`：法向 = `(p3−p1) × (p4−p2)`（对角线叉积，对畸变四边形更稳），
///   形心 = 4 点平均；
/// * `p.len() == 3`：法向 = `(p2−p1) × (p3−p1)`（三角形恒平面），形心 = 3 点平均。
///
/// `label` 只用于错误消息（`shell4_corotational` / `shell3_corotational` /
/// 行为名），取值必须与调用方的单元名一致。
pub(crate) fn frame_from_slice(p: &[[f64; 3]], id: u32, what: &str, label: &str) -> Result<Frame> {
    let ns = p.len();
    if ns < 3 {
        return Err(FemError::Dimension(format!(
            "{label} {id}: 结点数 {ns} < 3，无法确定局部框架"
        )));
    }
    let s = sub(p[1], p[0]);
    let l1 = norm(s);
    if l1.partial_cmp(&1e-300) != Some(Ordering::Greater) {
        return Err(FemError::DegenerateElement(format!(
            "{label} {id}: {what}构形的 1-2 边长度为零，无法确定局部框架"
        )));
    }
    let (d1, d2) = if ns == 4 {
        (sub(p[2], p[0]), sub(p[3], p[1]))
    } else {
        (sub(p[1], p[0]), sub(p[2], p[0]))
    };
    let n = cross(d1, d2);
    let ln = norm(n);
    if ln.partial_cmp(&(1e-14 * l1 * l1)) != Some(Ordering::Greater) {
        return Err(FemError::DegenerateElement(format!(
            "{label} {id}: {what}构形退化（法向叉积≈0，结点近似共线），\
             无法确定法向"
        )));
    }
    let [e1, e2, e3] = sap_area_axes_with_normal(n, 0.0)
        .ok_or_else(|| FemError::DegenerateElement(format!("{label} {id}: {what}构形法向为零")))?;
    let c = if ns == 4 {
        scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25)
    } else {
        scale(add(add(p[0], p[1]), p[2]), 1.0 / 3.0)
    };
    Ok(Frame { r: [e1, e2, e3], c })
}

// ---------------------------------------------------------------------------
// 单元
// ---------------------------------------------------------------------------

/// 共旋 MITC4 壳（4 节点，每节点 6 自由度：`u,v,w,θx,θy,θz`）。
///
/// 运动学、客观性证明、荷载约定与已知局限见**模块文档**。
#[derive(Debug, Clone)]
pub struct Shell4Corotational {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 板厚
    pub thickness: f64,
    /// 材料密度（自重/集中质量；0 = 不计）
    pub density: f64,
    /// **法向均布压力**（力/面积，正沿**初始**局部 `+e₃`；死荷载）。语义同
    /// [`Shell4::pressure`](super::shell4::Shell4)。
    pub pressure: Option<f64>,
    /// **局部面内均布牵引** `(q1,q2)`（力/面积，沿初始 `e₁/e₂`；死荷载）。
    /// 语义同 [`Shell4::membrane`](super::shell4::Shell4)。
    pub membrane: Option<[f64; 2]>,
    /// 钻孔自由度的相对人工刚度（同 `Shell4::drilling_factor`）。
    pub drilling_factor: f64,
    /// **刚度构成**（P4.2）：缺省 `Shell` = 完整共旋壳（既有行为逐位不变）；
    /// `Plate` / `Membrane` 是 P4.2 的共旋纯板/纯膜，见
    /// [`crate::element::plate_membrane_corotational`]。
    pub behavior: ShellBehavior,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对局部 `e1` 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
    /// 可选正交各向异性横向剪切模量 `(G13, G23)`（Pa，材料主轴方向）。
    pub transverse_shear: Option<(f64, f64)>,
}

impl Shell4Corotational {
    /// 构造共旋 MITC4 壳。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            pressure: None,
            membrane: None,
            drilling_factor: 1e-4,
            behavior: ShellBehavior::Shell,
            ortho: None,
            transverse_shear: None,
        }
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }

    /// 设置正交各向异性横向剪切模量 `(G13, G23)`（Pa，沿材料主轴 1/2 方向）。
    pub fn with_transverse_shear(mut self, g13: f64, g23: f64) -> Self {
        self.transverse_shear = Some((g13, g23));
        self
    }

    fn validate_material(&self) -> Result<()> {
        if let Some((o, angle)) = self.ortho {
            if !angle.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{}_corotational {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                    self.behavior.label(),
                    self.id
                )));
            }
            o.validate()?;
            super::validate_positive(self.behavior.label(), self.id, "t", self.thickness)?;
        }
        if let Some((g13, g23)) = self.transverse_shear {
            super::validate_positive(self.behavior.label(), self.id, "G13", g13)?;
            super::validate_positive(self.behavior.label(), self.id, "G23", g23)?;
        }
        Ok(())
    }

    /// 设置**刚度构成**（完整共旋壳 / 共旋纯板 / 共旋纯膜）。
    ///
    /// 缺省 [`ShellBehavior::Shell`] 时行为与引入本开关前**逐位一致**：
    /// 局部仍装配完整 MITC4 壳刚度。`Plate` / `Membrane` 把对应项在**局部**
    /// 精确设为 0（与线性 `Shell4` 同一套行为语义），被抑制的局部方向由
    /// 非线性路径的"零刚度自动约束"（P4.2 自动局部基）处理。
    pub fn with_behavior(mut self, behavior: ShellBehavior) -> Self {
        self.behavior = behavior;
        self
    }

    /// 是否属于纯板/纯膜行为（`Plate` / `Membrane`）。
    pub fn is_pure_behavior(&self) -> bool {
        self.behavior.is_pure()
    }

    /// **P4.2 面局部基**（纯板/纯膜）：行 = 单元局部轴在全局中的方向。
    pub fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        if !self.behavior.is_pure() {
            return Ok(None);
        }
        let p: [[f64; 3]; 4] = [ctx.coords[0], ctx.coords[1], ctx.coords[2], ctx.coords[3]];
        let f0 = frame_from_points(&p, self.id, "初始")?;
        // 纯板/纯膜只支持平面（倾斜平面可以）；翘曲面没有方向约束的定义。
        let e1 = {
            let s = sub(p[1], p[0]);
            let l = norm(s);
            scale(s, 1.0 / l)
        };
        let d1 = sub(p[2], p[0]);
        let d2 = sub(p[3], p[1]);
        let raw = cross(d1, d2);
        let raw_l = norm(raw);
        if raw_l <= 1e-14 * norm(d1) * norm(d2) {
            return Err(FemError::DegenerateElement(format!(
                "shell4_corotational {}（{}）：四点近似共线，无法确定法向",
                self.id,
                self.behavior.label()
            )));
        }
        let n_raw = scale(raw, 1.0 / raw_l);
        let dot = e1[0] * n_raw[0] + e1[1] * n_raw[1] + e1[2] * n_raw[2];
        if dot.abs() > 1e-9 {
            return Err(FemError::InclinedSurface(format!(
                "{} {} 不是平面四边形（|e1·n| = {:.6e} > 1e-9）：共旋纯板/纯膜只支持                 **平面**（P4.2 的方向约束按面法向生成结点局部基）。翘曲面请改用                 shell4_corotational（完整共旋壳）或细分网格",
                self.behavior.label(),
                self.id,
                dot.abs()
            )));
        }
        Ok(Some(f0.r))
    }

    /// **纯板/纯膜在加入模型时的早失败**（P4.2）：`ndf = 6` 且平面四边形。
    ///
    /// 完整共旋壳不做任何检查（既有行为逐位不变）。
    pub fn check_pure_model(&self, model: &crate::model::Model) -> Result<()> {
        self.validate_material()?;
        if !self.behavior.is_pure() {
            return Ok(());
        }
        if model.ndf != 6 {
            return Err(FemError::Invalid(format!(
                "{} {} 需要 ndf = 6（每节点 u,v,w,θx,θy,θz），当前模型 ndf = {}",
                self.behavior.label(),
                self.id,
                model.ndf
            )));
        }
        let mut coords = Vec::with_capacity(4);
        for id in &self.nodes {
            let pos = model.node_pos(*id)?;
            coords.push(model.node(pos).xyz);
        }
        let u = vec![0.0f64; 24];
        let dofs: Vec<usize> = (0..24).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };
        // 平面性（翘曲曲面拒绝）。
        self.face_frame(&ctx)?;
        // 纯膜没有弯曲/横向刚度：法向压力无传力路径（API 不提供入口，防御性检查）。
        if self.behavior == ShellBehavior::Membrane {
            if let Some(q) = self.pressure {
                if q != 0.0 {
                    return Err(FemError::Invalid(format!(
                        "membrane4_corotational {} 不支持法向压力 q3：纯膜没有弯曲/横向                         刚度，法向压力没有传力路径。纯膜只接受面内牵引 q1/q2",
                        self.id
                    )));
                }
            }
        }
        Ok(())
    }

    /// **被抑制的自由度分量**（纯板/纯膜；完整共旋壳返回空）。
    ///
    /// 分量按**结点局部基**解释（与线性 `Shell4` 完全同一套规则，P4.2）：
    /// 轴对齐面返回全局分量号，倾斜面返回局部 `u,v,θz` / `w,θx,θy,θz`。
    pub fn suppressed_global_comps(&self, ctx: &ElemCtx, _ndf: usize) -> Result<Vec<usize>> {
        if !self.behavior.is_pure() {
            return Ok(Vec::new());
        }
        let Some(r) = self.face_frame(ctx)? else {
            return Ok(Vec::new());
        };
        match axis_aligned_normal(r[2]) {
            Some(axis) => {
                let mut out: Vec<usize> = match self.behavior {
                    ShellBehavior::Shell => unreachable!(),
                    ShellBehavior::Plate => (0..3).filter(|&k| k != axis).collect(),
                    ShellBehavior::Membrane => vec![axis],
                };
                if self.behavior == ShellBehavior::Plate {
                    out.push(3 + axis);
                } else {
                    out.extend_from_slice(&[3, 4, 5]);
                }
                out.sort_unstable();
                Ok(out)
            }
            None => Ok(match self.behavior {
                ShellBehavior::Shell => Vec::new(),
                ShellBehavior::Plate => vec![0, 1, 5],
                ShellBehavior::Membrane => vec![2, 3, 4, 5],
            }),
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置法向均布压力（正沿初始局部 `+e₃`；死荷载）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    /// 设置局部面内均布牵引 `(q1,q2)`（沿初始 `e₁/e₂`；死荷载）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.membrane = Some([q1, q2]);
        self
    }

    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 膜荷载是否生效（与 `Shell4` 同口径）。
    pub fn membrane_active(&self) -> bool {
        matches!(self.membrane, Some([q1, q2]) if q1 != 0.0 || q2 != 0.0)
    }

    /// 由参考构形构造局部参考系、局部刚度与等效荷载（一次 `tangent` 内复用）。
    fn reference(&self, ctx: &ElemCtx) -> Result<Reference> {
        let p: [[f64; 3]; 4] = [ctx.coords[0], ctx.coords[1], ctx.coords[2], ctx.coords[3]];
        let f0 = frame_from_points(&p, self.id, "初始")?;
        let mut a = [[0.0f64; 3]; 4];
        for i in 0..4 {
            a[i] = f0.to_local(sub(p[i], f0.c));
        }
        let d1_ref = [
            0.5 * (a[1][0] + a[2][0] - a[0][0] - a[3][0]),
            0.5 * (a[1][1] + a[2][1] - a[0][1] - a[3][1]),
        ];
        let d2_ref = [
            0.5 * (a[2][0] + a[3][0] - a[0][0] - a[1][0]),
            0.5 * (a[2][1] + a[3][1] - a[0][1] - a[1][1]),
        ];
        let e0_inv = invert_2x2(d1_ref, d2_ref, self.id, "membrane4_corotational")?;
        let mut char_len = 0.0f64;
        for i in 0..4 {
            let e = sub(p[(i + 1) % 4], p[i]);
            char_len = char_len.max(norm(e));
        }
        // 局部参考坐标：节点 1 置原点、z = 0（保留 f0 面内 (u, v) 方向，供 Shell4 使用）。
        let mut cl = [[0.0f64; 3]; 4];
        for i in 0..4 {
            cl[i] = [a[i][0] - a[0][0], a[i][1] - a[0][1], 0.0];
        }
        cl[0] = [0.0, 0.0, 0.0];

        let mut sh = Shell4::new(self.id, [1, 2, 3, 4], self.e, self.nu, self.thickness)
            .with_drilling_factor(self.drilling_factor)
            .with_behavior(self.behavior);
        if let Some((ortho, angle)) = self.ortho {
            sh = sh.with_orthotropic(ortho, angle);
        }
        if let Some((g13, g23)) = self.transverse_shear {
            sh = sh.with_transverse_shear(g13, g23);
        }
        if let Some(q) = self.pressure {
            sh = sh.with_pressure(q);
        }
        if let Some(m) = self.membrane {
            sh = sh.with_membrane_load(m[0], m[1]);
        }
        let u0 = [0.0f64; NF];
        let dofs: Vec<usize> = (0..NF).collect();
        let cctx = ElemCtx {
            coords: &cl,
            u: &u0,
            dof_index: &dofs,
        };
        let (k, _) = sh.tangent(&cctx)?;
        let feq_loc = sh.equivalent_nodal_loads(&cctx)?;
        // 局部 → 全局：f_global = R₀ᵀ·f_local。
        let mut feq = vec![0.0f64; NF];
        for i in 0..4 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                let g = f0.to_global([feq_loc[off], feq_loc[off + 1], feq_loc[off + 2]]);
                feq[off] = g[0];
                feq[off + 1] = g[1];
                feq[off + 2] = g[2];
            }
        }
        Ok(Reference {
            f0,
            e0_inv,
            char_len,
            a,
            k,
            feq,
        })
    }

    /// 当前构形下的局部状态（`R_c`、形心、节点旋转矩阵、局部变形 `d`）。
    fn local_deformation(&self, ctx: &ElemCtx, r: &Reference, u: &[f64]) -> Result<Deformation> {
        let mut x = [[0.0f64; 3]; 4];
        let mut rot = [[[0.0f64; 3]; 3]; 4];
        for i in 0..4 {
            x[i] = [
                ctx.coords[i][0] + u[6 * i],
                ctx.coords[i][1] + u[6 * i + 1],
                ctx.coords[i][2] + u[6 * i + 2],
            ];
            rot[i] = from_flat(&rot_matrix([u[6 * i + 3], u[6 * i + 4], u[6 * i + 5]]));
        }
        // 纯膜无节点转动自由度（自动约束为 0），共旋架由变形后节点几何的极分解构造，
        // 兼具任意 3D 刚体转动客观性与均匀对称应变无偏性（F3-M1）。
        // 壳/纯板保留既有节点转角四元数平均共旋架。
        let rc = if self.behavior == ShellBehavior::Membrane {
            polar_membrane_frame_q4(&x, &r.e0_inv, self.id)?
        } else {
            let rfit = average_rotation(&rot);
            mat_mul(&r.f0.r, &transpose(&rfit))
        };
        let xc = scale(add(add(x[0], x[1]), add(x[2], x[3])), 0.25);

        let mut d = [0.0f64; NF];
        let mut theta = [[0.0f64; 3]; 4];
        for i in 0..4 {
            let dt = sub(mat_vec(&rc, sub(x[i], xc)), r.a[i]);
            d[6 * i] = dt[0];
            d[6 * i + 1] = dt[1];
            d[6 * i + 2] = dt[2];
            if self.behavior != ShellBehavior::Membrane {
                // 节点相对当前框架的转动：log(R_c·R_i·R₀ᵀ)
                let m = mat_mul(&mat_mul(&rc, &rot[i]), &transpose(&r.f0.r));
                let g = log_rot(&[
                    m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
                ]);
                theta[i] = g;
                d[6 * i + 3] = g[0];
                d[6 * i + 4] = g[1];
                d[6 * i + 5] = g[2];
            }
        }
        Ok(Deformation {
            x,
            rc,
            xc,
            rot,
            theta,
            d,
        })
    }

    /// 局部变形对全局自由度的 Jacobian `B = ∂d/∂u`（24×24，行主序 `B[d*24+a]`）。
    ///
    /// 解析链式法则（见模块文档"内力"）：
    /// * 纯膜：`R_c(x)` 只依赖平动坐标，故 `∂d_t/∂u_t = R_c(δ − ¼) + (∂R_c/∂u_t)(xᵢ−x̄_c)`，转动列恒 0；
    /// * 壳/板：平动 `∂d_t/∂u_t = R_c(δ − ¼)`，转动列用 `∂R_c/∂u_rot` 与 `J_l⁻¹(θᵢ)`。
    fn deformation_jacobian(
        &self,
        r: &Reference,
        dfm: &Deformation,
        u: &[f64],
    ) -> Result<Vec<f64>> {
        let mut b = vec![0.0f64; NF * NF];
        let rc = &dfm.rc;

        // ---- 1) 平动自由度 ----
        for k in 0..4 {
            for j in 0..4 {
                let coeff = (if j == k { 1.0 } else { 0.0 }) - 0.25;
                for (a, rc_row) in rc.iter().enumerate() {
                    let row_off = (6 * j + a) * NF + 6 * k;
                    for (dst, &r_ac) in b[row_off..row_off + 3].iter_mut().zip(rc_row.iter()) {
                        *dst = coeff * r_ac;
                    }
                }
            }
        }

        if self.behavior == ShellBehavior::Membrane {
            // 纯膜：R_c(x) 仅依赖 12 个平动自由度，用极分解的精确解析导数算
            // `(∂R_c/∂u_t)·(xᵢ − x̄_c)`（零内层差分，避免与外层切线差分叠加噪声）。
            let [e1, e2, g3] = *rc;
            let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let d1 = sub(dfm.x[2], dfm.x[0]);
            let d2 = sub(dfm.x[3], dfm.x[1]);
            let n_len = norm(cross(d1, d2));
            let v1 = scale(sub(add(dfm.x[1], dfm.x[2]), add(dfm.x[0], dfm.x[3])), 0.5);
            let v2 = scale(sub(add(dfm.x[2], dfm.x[3]), add(dfm.x[0], dfm.x[1])), 0.5);
            let f00 = dot3(v1, e1) * r.e0_inv[0][0] + dot3(v2, e1) * r.e0_inv[1][0];
            let f11 = dot3(v1, e2) * r.e0_inv[0][1] + dot3(v2, e2) * r.e0_inv[1][1];
            let tr_f = f00 + f11;
            // 各节点对 v1 = ½(x1+x2-x0-x3)、v2 = ½(x2+x3-x0-x1) 以及 d1=x2-x0、d2=x3-x1 的系数
            const DV1: [f64; 4] = [-0.5, 0.5, 0.5, -0.5];
            const DV2: [f64; 4] = [-0.5, -0.5, 0.5, 0.5];
            const DD1: [f64; 4] = [-1.0, 0.0, 1.0, 0.0];
            const DD2: [f64; 4] = [0.0, -1.0, 0.0, 1.0];
            for k in 0..4 {
                for comp in 0..3 {
                    let col = 6 * k + comp;
                    let mut ek = [0.0f64; 3];
                    ek[comp] = 1.0;
                    // 面外转角 ω1 = -δg3·e2, ω2 = +δg3·e1
                    let dn = add(cross(scale(ek, DD1[k]), d2), cross(d1, scale(ek, DD2[k])));
                    let w1 = -dot3(dn, e2) / n_len;
                    let w2 = dot3(dn, e1) / n_len;
                    // 面内极分解自转 ω3 = (δF10 - δF01) / (F00 + F11)
                    let ek_e1 = ek[0] * e1[0] + ek[1] * e1[1] + ek[2] * e1[2];
                    let ek_e2 = ek[0] * e2[0] + ek[1] * e2[1] + ek[2] * e2[2];
                    let df01 =
                        (DV1[k] * ek_e1) * r.e0_inv[0][1] + (DV2[k] * ek_e1) * r.e0_inv[1][1];
                    let df10 =
                        (DV1[k] * ek_e2) * r.e0_inv[0][0] + (DV2[k] * ek_e2) * r.e0_inv[1][0];
                    let w3 = (df10 - df01) / tr_f;
                    for i in 0..4 {
                        let dx = sub(dfm.x[i], dfm.xc);
                        let dx1 = dot3(e1, dx);
                        let dx2 = dot3(e2, dx);
                        let dx3 = dot3(g3, dx);
                        b[(6 * i) * NF + col] += w3 * dx2 - w2 * dx3;
                        b[(6 * i + 1) * NF + col] += -w3 * dx1 + w1 * dx3;
                        b[(6 * i + 2) * NF + col] += w2 * dx1 - w1 * dx2;
                    }
                }
            }
            return Ok(b);
        }

        // ---- 2) 转动自由度：先算 ∂R_c/∂u_rot（12 列，中心差分） ----
        // drc[3k+comp] = ∂R_c/∂u_rot(k,comp)
        let mut drc = [[[0.0f64; 3]; 3]; 12];
        let mut drot = [[[0.0f64; 3]; 3]; 12]; // ∂R_i/∂u_rot(k,comp)
        for k in 0..4 {
            let ubase = [u[6 * k + 3], u[6 * k + 4], u[6 * k + 5]];
            for comp in 0..3 {
                let mut up = ubase;
                up[comp] += ROT_STEP;
                let mut um = ubase;
                um[comp] -= ROT_STEP;
                let rp = from_flat(&rot_matrix(up));
                let rm = from_flat(&rot_matrix(um));
                let mut dr = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for c in 0..3 {
                        dr[a][c] = (rp[a][c] - rm[a][c]) / (2.0 * ROT_STEP);
                    }
                }
                drot[3 * k + comp] = dr;
                // ∂R_c = R₀·(∂R_fit)ᵀ：对 4 个节点的旋转做扰动求平均
                let mut rotp = dfm.rot;
                let mut rotm = dfm.rot;
                rotp[k] = rp;
                rotm[k] = rm;
                let rfitp = average_rotation(&rotp);
                let rfitm = average_rotation(&rotm);
                let mut drfit = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for c in 0..3 {
                        drfit[a][c] = (rfitp[a][c] - rfitm[a][c]) / (2.0 * ROT_STEP);
                    }
                }
                drc[3 * k + comp] = mat_mul(&r.f0.r, &transpose(&drfit));
            }
        }
        // 框架角速度 spin = vee(∂R_c·R_cᵀ)，对所有节点相同
        let mut spin = [[0.0f64; 3]; 12];
        for kc in 0..12 {
            spin[kc] = vee(&mat_mul(&drc[kc], &transpose(rc)));
        }

        for k in 0..4 {
            for comp in 0..3 {
                let kc = 3 * k + comp;
                let col = 6 * k + 3 + comp;
                // d_t^i 对转动：∂R_c·(xᵢ − x̄_c)
                for i in 0..4 {
                    let dx = sub(dfm.x[i], dfm.xc);
                    let v = mat_vec(&drc[kc], dx);
                    for a in 0..3 {
                        b[(6 * i + a) * NF + col] = v[a];
                    }
                }
                // d_r^i 对转动：J_l⁻¹(θ_i)·[spin + (k==i ? R_c·g_i : 0)]
                for i in 0..4 {
                    let mut bspin = spin[kc];
                    if i == k {
                        let gm = mat_mul(&drot[kc], &transpose(&dfm.rot[i]));
                        let g = mat_vec(rc, vee(&gm));
                        for a in 0..3 {
                            bspin[a] += g[a];
                        }
                    }
                    let v = mat_vec(&jl_inv(dfm.theta[i]), bspin);
                    for a in 0..3 {
                        b[(6 * i + 3 + a) * NF + col] = v[a];
                    }
                }
            }
        }
        Ok(b)
    }

    fn local_force(&self, r: &Reference, d: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for c in 0..NF {
                s += r.k[a * NF + c] * d[c];
            }
            f[a] = s;
        }
        f
    }

    /// 应变能 `Π = ½·dᵀ·K·d`（客观标量；刚体运动下为零）。
    pub fn strain_energy(&self, ctx: &ElemCtx) -> Result<f64> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        let dfm = self.local_deformation(ctx, &r, &u)?;
        let floc = self.local_force(&r, &dfm.d);
        let mut e = 0.0;
        for a in 0..NF {
            e += 0.5 * dfm.d[a] * floc[a];
        }
        Ok(e)
    }

    /// 材料内力 `f_material = ∂Π/∂u = Bᵀ·K·d`（全局分量，未扣 `f_equiv`）。
    fn material_force(&self, ctx: &ElemCtx, r: &Reference, u: &[f64]) -> Result<Vec<f64>> {
        let dfm = self.local_deformation(ctx, r, u)?;
        let floc = self.local_force(r, &dfm.d);
        let b = self.deformation_jacobian(r, &dfm, u)?;
        let mut f = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for d in 0..NF {
                s += b[d * NF + a] * floc[d];
            }
            f[a] = s;
        }
        Ok(f)
    }

    /// 参考投影面积（局部 2×2 Gauss；用于自重/集中质量）。
    fn reference_area(&self, ctx: &ElemCtx) -> Result<f64> {
        let r = self.reference(ctx)?;
        let gp = 0.577_350_269_189_625_8;
        let mut area = 0.0;
        for &gx in &[-gp, gp] {
            for &gy in &[-gp, gp] {
                let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for (pt, (sx, sy)) in
                    r.a.iter()
                        .zip([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
                {
                    let dxi = 0.25 * sx * (1.0 + sy * gy);
                    let deta = 0.25 * sy * (1.0 + sx * gx);
                    xs += dxi * pt[0];
                    ys += dxi * pt[1];
                    xe += deta * pt[0];
                    ye += deta * pt[1];
                }
                area += (xs * ye - ys * xe).abs();
            }
        }
        Ok(area)
    }
}

impl Shell4Corotational {
    /// 本单元对应的结果类型标签（含 `-corotational`）。
    fn shell_kind(&self) -> ShellElementKind {
        match self.behavior {
            ShellBehavior::Shell => ShellElementKind::Shell4Corotational,
            ShellBehavior::Plate => ShellElementKind::Plate4Corotational,
            ShellBehavior::Membrane => ShellElementKind::Membrane4Corotational,
        }
    }

    /// **共旋面内应力恢复**：先扣除刚体运动得到局部变形 `d`，再交给局部
    /// `Shell4` 在参考局部几何上计算；结果分量位于**当前共旋局部轴** `R_c`。
    ///
    /// 该恢复是位移的单值函数（无历史变量），因此逐步输出与完整结果一致。
    pub(crate) fn shell_stress_result(&self, ctx: &ElemCtx) -> Result<ShellElementStress> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        let dfm = self.local_deformation(ctx, &r, &u)?;
        // 参考局部坐标（节点 1 置原点、z=0），与 reference() 中局部 Shell4 用的一致。
        let mut cl = [[0.0f64; 3]; 4];
        for i in 0..4 {
            cl[i] = [r.a[i][0] - r.a[0][0], r.a[i][1] - r.a[0][1], 0.0];
        }
        cl[0] = [0.0, 0.0, 0.0];
        let mut sh = Shell4::new(self.id, [1, 2, 3, 4], self.e, self.nu, self.thickness)
            .with_drilling_factor(self.drilling_factor)
            .with_behavior(self.behavior);
        if let Some((ortho, angle)) = self.ortho {
            sh = sh.with_orthotropic(ortho, angle);
        }
        if let Some((g13, g23)) = self.transverse_shear {
            sh = sh.with_transverse_shear(g13, g23);
        }
        let u0 = [0.0f64; 24];
        let dofs: Vec<usize> = (0..24).collect();
        let cctx = ElemCtx {
            coords: &cl,
            u: &u0,
            dof_index: &dofs,
        };
        sh.shell_stress_from_local_u(&cctx, &dfm.d, self.shell_kind(), dfm.rc)
    }
}

impl Element for Shell4Corotational {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .u64(match self.behavior {
                ShellBehavior::Shell => 0,
                ShellBehavior::Plate => 1,
                ShellBehavior::Membrane => 2,
            })
            .f64(self.drilling_factor)
            .opt_pair_f64(self.transverse_shear);
        crate::element::signature::ortho2d(h, self.ortho).finish()
    }
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    fn is_plate_or_membrane(&self) -> bool {
        self.behavior.is_pure()
    }

    fn is_corotational_plate_or_membrane(&self) -> bool {
        self.behavior.is_pure()
    }

    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.face_frame(ctx)
    }

    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.suppressed_global_comps(ctx, ndf)
    }

    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.check_pure_model(model)
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(self.reference(ctx)?.feq)
    }

    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        Ok(Some(self.shell_stress_result(ctx)?))
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        // 当前状态：局部变形、局部内力、解析 Jacobian
        let dfm = self.local_deformation(ctx, &r, &u)?;
        let floc = self.local_force(&r, &dfm.d);
        let b = self.deformation_jacobian(&r, &dfm, &u)?;
        let mut f_mat = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for d in 0..NF {
                s += b[d * NF + a] * floc[d];
            }
            f_mat[a] = s;
        }

        // ---- 材料项 M = Bᵀ·K·B（精确，无差分） ----
        //
        // 平动自由度进入局部变形是**线性**的（`R_c` 只依赖转角），所以
        // `∂²d/∂u_trans² ≡ 0`：平动-平动块没有几何项，`M` 就是精确的。
        // 几何项只出现在含转动的行/列里（见下），因此只需对 12 个**转动**
        // 自由度做**前向**差分，再按对称性补出平动-转动块 —— 每迭代 12 次
        // 内力评估（不是 24/48 次）。
        let mut m = vec![0.0f64; NF * NF];
        for j in 0..NF {
            let mut kb = [0.0f64; NF];
            for a in 0..NF {
                let mut s = 0.0;
                for c in 0..NF {
                    s += r.k[a * NF + c] * b[c * NF + j];
                }
                kb[a] = s;
            }
            for a in 0..NF {
                let mut s = 0.0;
                for c in 0..NF {
                    s += b[c * NF + a] * kb[c];
                }
                m[a * NF + j] = s;
            }
        }
        let mut k = m.clone();

        let is_rot = |j: usize| (3..6).contains(&(j % 6));
        if self.behavior == ShellBehavior::Membrane {
            // 纯膜：R_c(x) 依赖平动坐标，几何刚度位于 12 个平动列；转动行/列恒为 0。
            // 零内力态（如 u = 0）几何刚度精确为零，直接保留材料刚度 M，避免差分噪声。
            if floc.iter().any(|&v| v != 0.0) {
                let h = (TANGENT_STEP_REL * r.char_len).max(1e-8);
                for j in 0..NF {
                    if is_rot(j) {
                        continue;
                    }
                    let mut up = u.clone();
                    let mut um = u.clone();
                    up[j] += h;
                    um[j] -= h;
                    let fp = self.material_force(ctx, &r, &up)?;
                    let fm = self.material_force(ctx, &r, &um)?;
                    for a in 0..NF {
                        k[a * NF + j] = (fp[a] - fm[a]) / (2.0 * h);
                    }
                }
            }
            for a in 0..NF {
                for b in (a + 1)..NF {
                    let v = 0.5 * (k[a * NF + b] + k[b * NF + a]);
                    k[a * NF + b] = v;
                    k[b * NF + a] = v;
                }
            }
            // 在参考局部系中精确清零纯膜被抑制的 w/θx/θy/θz 行列，消除差分噪声对自动约束的干扰。
            let mut kl = transform24(&k, &r.f0.r, true);
            for node in 0..4 {
                for c in [2usize, 3, 4, 5] {
                    let d = 6 * node + c;
                    for j in 0..NF {
                        kl[d * NF + j] = 0.0;
                        kl[j * NF + d] = 0.0;
                    }
                }
            }
            k = transform24(&kl, &r.f0.r, false);
        } else {
            // ---- 含转动的列：前向差分 `∂f_material/∂u_rot` ----
            for j in 0..NF {
                if !is_rot(j) {
                    continue;
                }
                let h = TANGENT_STEP_REL;
                let mut up = u.clone();
                up[j] += h;
                let fp = self.material_force(ctx, &r, &up)?;
                for a in 0..NF {
                    k[a * NF + j] = (fp[a] - f_mat[a]) / h;
                }
            }
            // ---- 平动列：平动-平动取材料项，平动-转动按对称性取自转动列 ----
            for jt in 0..NF {
                if is_rot(jt) {
                    continue;
                }
                for a in 0..NF {
                    k[a * NF + jt] = if is_rot(a) {
                        k[jt * NF + a]
                    } else {
                        m[a * NF + jt]
                    };
                }
            }
            // 差分切线天然不对称；对称化后 LDL^T 才能用，也更接近精确 Hessian。
            for a in 0..NF {
                for b in (a + 1)..NF {
                    let v = 0.5 * (k[a * NF + b] + k[b * NF + a]);
                    k[a * NF + b] = v;
                    k[b * NF + a] = v;
                }
            }
        }
        // f_int = ∂Π/∂u − f_equiv（与 Shell4 完全一致的端力/反力口径）。
        for a in 0..NF {
            f_mat[a] -= r.feq[a];
        }
        Ok((k, f_mat))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; NF];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area * g;
        // 与 Shell4 同口径：重力方向固定为全局 −Z，4 节点均分。
        for i in 0..4 {
            f[6 * i + 2] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; NF];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area;
        for i in 0..4 {
            for c in 0..3 {
                m[6 * i + c] += total / 4.0;
            }
        }
        Ok(m)
    }

    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "shell4_corotational {} 的面内牵引必须是有限值（N/m²）：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        // P4.2：共旋纯板没有膜刚度 → 面内牵引无传力路径（与线性 plate4 同口径）。
        if self.behavior == ShellBehavior::Plate {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持面内牵引 q1/q2（与线性 plate4 同口径）：纯板没有膜刚度，                 面内牵引没有传力路径；纯板只接受法向压力 q3",
                self.behavior.label(),
                self.id
            )));
        }
        self.membrane = Some([q1, q2]);
        Ok(())
    }

    /// 设置/覆盖法向均布压力 `q`（正沿初始局部 `+n`，死荷载）。
    ///
    /// 共旋壳/板的压力与线性 [`Shell4`](super::shell4::Shell4) 同口径：`Some(q)`，
    /// 与构造 builder `with_pressure(q)` 逐位一致。纯膜行为没有横向刚度，
    /// 显式拒绝。
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的法向压力必须是有限值（N/m²），实际 {q}",
                self.behavior.label(),
                self.id
            )));
        }
        if self.behavior == ShellBehavior::Membrane {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持法向压力 q3：纯膜没有弯曲/横向刚度，法向压力没有\
                 传力路径。纯膜只接受面内牵引 q1/q2（setShellMembraneLoad）",
                self.behavior.label(),
                self.id
            )));
        }
        self.pressure = Some(q);
        Ok(())
    }

    /// 清除共旋壳/板的全部荷载状态（法向压力、膜荷载）。
    ///
    /// 共旋壳不支持温度/初始应变，故只需清这两个字段；保留材料/密度/板厚等。
    fn clear_loads(&mut self) -> Result<()> {
        self.pressure = None;
        self.membrane = None;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        if !self.behavior.has_bending() && transverse_shear.is_some() {
            return Err(FemError::Invalid(format!(
                "{}_corotational {} 没有横向剪切刚度，不支持设置横向剪切模量 (G13, G23)",
                self.behavior.label(),
                self.id
            )));
        }
        if !mat_angle_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "{}_corotational {} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}",
                self.behavior.label(),
                self.id
            )));
        }
        ortho.validate()?;
        if let Some((g13, g23)) = transverse_shear {
            super::validate_positive(self.behavior.label(), self.id, "G13", g13)?;
            super::validate_positive(self.behavior.label(), self.id, "G23", g23)?;
        }
        self.ortho = Some((ortho, mat_angle_rad));
        self.transverse_shear = transverse_shear;
        Ok(())
    }
}

/// 参考（未变形）构形导出的常量。
struct Reference {
    f0: Frame,
    /// 参考构形中心协变基矩阵 `[D1, D2]⁻¹`（2×2），用于纯膜变形梯度的精确极分解。
    e0_inv: [[f64; 2]; 2],
    /// 单元特征边长（用于纯膜平动差分步长无量纲化）。
    char_len: f64,
    /// 参考局部坐标 `a_i = R₀·(X_i − X̄₀)`。
    a: [[f64; 3]; 4],
    /// 局部刚度（24×24，行主序）。
    k: Vec<f64>,
    /// 参考构形下的等效节点荷载（全局分量，死荷载）。
    feq: Vec<f64>,
}

fn invert_2x2(c0: [f64; 2], c1: [f64; 2], id: u32, label: &str) -> Result<[[f64; 2]; 2]> {
    let det = c0[0] * c1[1] - c1[0] * c0[1];
    if !det.is_finite() || det.abs() < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "{label} {id} 参考构形面积退化（det = {det:.3e}）"
        )));
    }
    Ok([[c1[1] / det, -c1[0] / det], [-c0[1] / det, c0[0] / det]])
}

/// 纯膜四边形的精确极分解共旋架（中心变形梯度 `F = R·U`，与节点编号次序无关；
/// 任意 3D 刚体转动下严格客观，均匀对称应变下零虚假框架旋转）。
fn polar_membrane_frame_q4(
    x: &[[f64; 3]; 4],
    e0_inv: &[[f64; 2]; 2],
    id: u32,
) -> Result<[[f64; 3]; 3]> {
    let d1 = sub(x[2], x[0]);
    let d2 = sub(x[3], x[1]);
    let n_vec = cross(d1, d2);
    let n_len = norm(n_vec);
    if !n_len.is_finite() || n_len < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane4_corotational {id} 变形后退化（对角线叉积为零）"
        )));
    }
    let g3 = scale(n_vec, 1.0 / n_len);
    let e01 = sub(x[1], x[0]);
    let dot_n = e01[0] * g3[0] + e01[1] * g3[1] + e01[2] * g3[2];
    let p = sub(e01, scale(g3, dot_n));
    let p_len = norm(p);
    if !p_len.is_finite() || p_len < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane4_corotational {id} 变形后 1-2 边退化"
        )));
    }
    let t1 = scale(p, 1.0 / p_len);
    let t2 = cross(g3, t1);

    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let v1 = scale(sub(add(x[1], x[2]), add(x[0], x[3])), 0.5);
    let v2 = scale(sub(add(x[2], x[3]), add(x[0], x[1])), 0.5);
    let c0 = [dot3(v1, t1), dot3(v1, t2)];
    let c1 = [dot3(v2, t1), dot3(v2, t2)];
    // F = [c0, c1] * e0_inv
    let f00 = c0[0] * e0_inv[0][0] + c1[0] * e0_inv[1][0];
    let f01 = c0[0] * e0_inv[0][1] + c1[0] * e0_inv[1][1];
    let f10 = c0[1] * e0_inv[0][0] + c1[1] * e0_inv[1][0];
    let f11 = c0[1] * e0_inv[0][1] + c1[1] * e0_inv[1][1];
    let cc = f00 + f11;
    let ss = f10 - f01;
    let r = cc.hypot(ss);
    if !r.is_finite() || r < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane4_corotational {id} 变形梯度退化"
        )));
    }
    let cos_p = cc / r;
    let sin_p = ss / r;
    let e1 = add(scale(t1, cos_p), scale(t2, sin_p));
    let e2 = add(scale(t1, -sin_p), scale(t2, cos_p));
    Ok([e1, e2, g3])
}

/// 24×24 刚度矩阵在全局与参考局部系间旋转（`to_local = true` 计算 `T·K·Tᵀ`，否则 `Tᵀ·K·T`）。
fn transform24(k: &[f64], r: &[[f64; 3]; 3], to_local: bool) -> Vec<f64> {
    let mat = if to_local { *r } else { transpose(r) };
    let mut tmp = vec![0.0f64; NF * NF];
    for blk in 0..8 {
        let base = 3 * blk;
        for j in 0..NF {
            for a in 0..3 {
                let mut s = 0.0;
                for c in 0..3 {
                    s += mat[a][c] * k[(base + c) * NF + j];
                }
                tmp[(base + a) * NF + j] = s;
            }
        }
    }
    let mut out = vec![0.0f64; NF * NF];
    for i in 0..NF {
        for blk in 0..8 {
            let base = 3 * blk;
            for b in 0..3 {
                let mut s = 0.0;
                for c in 0..3 {
                    s += tmp[i * NF + (base + c)] * mat[b][c];
                }
                out[i * NF + (base + b)] = s;
            }
        }
    }
    out
}

/// 当前构形的局部状态。
struct Deformation {
    x: [[f64; 3]; 4],
    /// 当前局部框架（行 = 局部轴在全局中的方向）。
    rc: [[f64; 3]; 3],
    /// 当前形心。
    xc: [f64; 3],
    /// 节点旋转矩阵 `R_i`。
    rot: [[[f64; 3]; 3]; 4],
    /// 节点相对框架的转动向量（`d_r`）。
    theta: [[f64; 3]; 4],
    /// 局部变形。
    d: [f64; NF],
}
