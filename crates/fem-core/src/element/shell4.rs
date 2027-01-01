//! **平壳单元（平壳 = 膜 + 板弯曲）**：4 节点，每节点 6 自由度 `(u,v,w,θx,θy,θz)`。
//!
//! ## 组成
//!
//! ```text
//!   局部坐标系 (e1, e2, e3)：e1 沿 1-2 边，e3 为法向，e2 = e3 × e1
//!   ├─ 膜     ：Q4 平面应力（局部 u,v），厚度 t          —— 2×2 Gauss
//!   ├─ 弯曲   ：MITC4 板（局部 w,θx,θy），弯曲刚度 t³/12 —— 2×2 Gauss
//!   └─ 钻孔   ：θz 加人工小刚度（避免奇异），量级 ~1e-4 × 膜刚度
//! ```
//!
//! ## 翘曲四边形：`R` 故意**不是**正交阵
//!
//! 法向 `e3` 取对角线叉积 `normalize((p3−p1)×(p4−p2))`（对畸变四边形更稳），
//! `e2 = e3 × e1`——四角点**不共面**时 `e3` 与 `e1` 不垂直，因此 `R = [e1 e2 e3]`
//! 的行不是正交基。实测（单位正方形一角抬 0.1）：`|e1·e3| = 4.99e-2`、
//! `det R = 0.99876`。
//!
//! 工程含义：这是**有意的理想化**——单元刚度仍用 `TᵀKT` 装配，
//! 等效节点力用投影后的平面（每个 Gauss 点的面积向量按真实曲面法向）。
//! 翘曲越大，这个近似越差；需要严格曲面壳时应让网格跟随曲面（细分），
//! 而不是指望单个翘曲单元。约束见 bio 仓 `docs/adr/0021-sign-conventions.md` §5.2。
//!
//! 退化拒绝：「1-2 边长≈0」、「对角线叉积≈0」以及任意三点共线/零长边（`local_xy`）。

//! ## 为什么用 MITC4 而不是普通 Q4 板
//!
//! 4 节点 Mindlin 板若直接用位移插值求横向剪应变，薄板时 **剪切锁死**（结果偏刚几个量级）。
//! MITC4（Bathe–Dvorkin）把**协变剪应变**在 4 条边的中点采样、再线性插值：
//!
//! ```text
//!   γ_ξz(ξ,η) = ½(1−η)·γ_ξz(ξ=0,η=−1) + ½(1+η)·γ_ξz(ξ=0,η=+1)
//!   γ_ηz(ξ,η) = ½(1−ξ)·γ_ηz(ξ=−1,η=0) + ½(1+ξ)·γ_ηz(ξ=+1,η=0)
//! ```
//!
//! 再经 `[γxz,γyz] = J⁻¹·[γξz,γηz]` 转回笛卡尔分量。这样薄板极限下不锁死，
//! 且厚板仍保有 Mindlin 的剪切变形能力。
//!
//! ## 面荷载（法向均布压力）
//!
//! `Shell4::pressure` 是**单元属性**（builder `with_pressure(q)`），与 `Frame2D::udl`
//! 同一套设计。选择单元属性而不是单独的 `set_shell_pressure(id, q)` 接口的理由：
//!
//! 1. `Element::tangent` 只能拿到 `ElemCtx`（坐标 + 位移），拿不到模型级 `Loads`；
//!    而 `f_int = K·u − f_equiv` 必须知道 `q` 才能扣掉面荷载。单元属性是唯一不
//!    改动装配/RHS 路径就能让内力自洽的做法；
//! 2. `Model::elements: Vec<Box<dyn Element>>` 没有 downcast，外部按 id 回写压力
//!    需要额外注册表；单元属性在创建时一次到位；
//! 3. 与框架 UDL 的行为一致，`assemble` 只是多调用一次 `equivalent_nodal_loads`，
//!    不需要 `analysis.rs` 任何改动。
//!
//! 压力方向：局部 z（单元法向 `e3`）由节点 **1→2→3→4 右手定则**决定；
//! **正 `q` 沿 +n**。要"向下压"（−全局 Z）就取 `q = −p_z`（单元水平时）。
//! 一般方向由调用方投影：`q = p_z · n_z`，内核只认沿单元法向的标量。
//!
//! ## 面内荷载（膜荷载）
//!
//! `Shell4::membrane` 是**局部面内均布牵引** `(q1, q2)`（N/m²），沿局部轴
//! `e1` / `e2` 的**正向**为正。它与法向压力 `pressure` 是**两个独立字段**，
//! 可以同时存在（一致节点力相加），不是把压力拆成分量。
//!
//! * builder：[`Shell4::with_membrane_load`]；
//! * 单元添加后设置/覆盖：[`Shell4::set_membrane_load`]、wasm `setShellMembraneLoad`。
//!
//! ### 一致节点力（Q4 双线性形函数）
//!
//! 均布牵引在 4 节点双线性面下的一致节点力就是
//!
//! ```text
//!   f_i = ∫_A N_i(ξ,η) · (q1·e1 + q2·e2) dA
//! ```
//!
//! 对**平面矩形 / 平行四边形**（`det J` 为常数），`N_i` 满足单位分解
//! `Σ_i N_i = 1`，且由映射的对称性 `∫_A N_i dA = A/4`，所以
//!
//! ```text
//!   f_i = (A/4)·(q1·e1 + q2·e2)          （A = 单元面内面积）
//! ```
//!
//! 一般**平面四边形**用 2×2 Gauss（与 `local_stiffness` 同一套 `N_i/|J|`）：
//!
//! ```text
//!   f_i = Σ_gp N_i(ξ_gp,η_gp)·(q1,q2)·|det J(ξ_gp,η_gp)|
//! ```
//!
//! 注意 `f_i = (A/4)(q1 e1 + q2 e2)` 只对 **`det J` 为常数**的单元（矩形 /
//! 平行四边形，即仿射映射）逐点成立。一般四边形的 `det J` 对 `(ξ,η)` 线性，
//! `∫N_i dA = A/4 + (sx·b + sy·c)/3` 与节点的参数位置有关，节点力**不等**；
//! 但 2×2 Gauss 对 `N_i·det J`（每个变量次数 ≤ 2）仍然**精确**，合力严格
//! `Σf_i = q·A`。所以实现必须走 Gauss，不能把矩形闭式硬编码到一般四边形。
//!
//! 对**翘曲**四边形，`|det J_2D|` 用局部投影坐标算（见下节），不是三维曲面面积。
//!
//! ### 符号
//!
//! `+q1` 沿 `e1`（节点 1→2 边的方向）、`+q2` 沿 `e2 = e3 × e1`。
//! 与压力不同，膜荷载**不随法向翻转**：交换节点顺序（法向反号）只会同时
//! 翻转 `e2`，因此 `q2` 的物理方向跟着反——调用方应按局部轴给分量，
//! 不要把它当成"全局 X/Y"。
//!
//! ### 翘曲四边形：用投影面积
//!
//! 四角点不共面时，单元刚度与内力都按 `local_frame` 的 `(e1,e2,e3)` 理想化到
//! 局部平面；膜荷载也按**投影面积**积分：`dA = |det J_2D| dξdη`，其中 `J_2D`
//! 由局部 2D 坐标 `(e1·p, e2·p)` 得到。荷载方向始终是局部 `e1/e2`（不跟随
//! 曲面法向；面内牵引本来就没有法向分量）。翘曲越大，"投影面积"与真实曲面
//! 面积的差别越大——与壳本身"翘曲用投影平面"的既有理想化同源（见上节）。
//!
//! ### 与 `pressure` 的区别
//!
//! | | `pressure` | `membrane` |
//! |---|---|---|
//! | 方向 | 单元法向 `e3`（标量 `q`，正沿 +n） | 局部面内 `e1/e2`（二元 `(q1,q2)`） |
//! | 量纲 | N/m² | N/m² |
//! | 主要变形 | 板弯曲（w,θ） | 膜（u,v） |
//! | 积分面积 | 真实曲面面积向量 `r,ξ × r,η` | 局部投影面积 `abs(det J_2D)` |
//! | 节点顺序反转 | `q` 的物理方向反号 | `q1` 不变、`q2` 反号（`e2 = e3×e1`） |
//!
//! ### 端力一致性
//!
//! 与压力同一机制：`f_int = K·u − f_equiv`，其中 `f_equiv` 同时扣掉
//! `pressure`、`membrane` 与热荷载。否则反力/端力会把膜荷载多算一份。
//! 自重（`density`）走 `self_weight`，与本字段无关。
//!
//! ### 逐位兼容
//!
//! `membrane == None` 或 `(0,0)` 时膜分支被**完全跳过**（不执行任何浮点运算），
//! 与没有膜荷载的实现**逐位一致**（`to_bits` 相同）。
//!
//! ## 温度荷载
//!
//! 温度产生**约束应变（初应变）**，不是外力；与面荷载同一机制（等效节点荷载）：
//!
//! ```text
//!   f_th = ∫ Bᵀ·D·ε0 dV ,    f_int = K·u − f_th
//! ```
//!
//! `α` 由调用方按材料给出（`with_thermal_expansion(α)`，内核不查表）。
//! 温度状态：`with_temperature(Δt, ΔT_g)`。
//!
//! ### 均匀升温 `Δt`
//!
//! 沿板厚常数 ⇒ 自由**膜**应变 `ε0 = α·Δt·[1,1,0]`（各向同性面内），
//! 板弯曲无初曲率。等效膜荷载由 Q4 形函数积分：
//!
//! ```text
//!   f_th = t·∫ Bmᵀ·σ0 dA ,   σ0 = D_plane·(α·Δt·[1,1,0])
//!                                     = E·α·Δt/(1−ν)·[1,1,0]      （平面应力）
//! ```
//!
//! 四边固定（`u ≡ 0`）时总应变 = 0 ⇒ 机械应变 `= −ε0` ⇒
//!
//! ```text
//!   σ = −E·α·Δt/(1−ν)·[1,1,0]     （双向压力；ν 来自平面应力约束）
//! ```
//!
//! 该应力由 [`Shell4::membrane_stress`] 按 Gauss 点恢复（`σ = D(Bm·u − ε0)`）。
//!
//! ### 温度梯度 `ΔT_g`（沿板厚方向）
//!
//! 定义 `ΔT_g = T(+t/2) − T(−t/2)`（**+法向一侧更热为正**），`t` 为板厚。
//! 沿厚度 `z` 的自由应变 `ε0(z) = α·Δt + α·ΔT_g·z/t`，即自由**曲率**
//!
//! ```text
//!   κ0 = α·ΔT_g/t · [1,1,0]        （板弯曲曲率，与 Bb 同基）
//! ```
//!
//! 等效弯曲荷载
//!
//! ```text
//!   f_th = ∫ Bbᵀ·M0 dA ,    M0 = Db·κ0 ,   Db = D_plane·t³/12
//! ```
//!
//! 因此 **`+n` 侧更热时板向 `−n` 侧拱起**；等效节点荷载与 `k_b` 完全同源
//! （同一套 `Bb`、`Db`），两端（固定时）产生等值反向的热弯矩。
//!
//! ### 与外荷载的区别
//!
//! `f_th` 进入 `f_equiv`（**不参与反力平衡**），温度不是外力；反力仍由
//! `R = Σf_int − F_applied` 给出，热应力已含在 `f_int` 里。
//!
//! ### 逐位兼容
//!
//! `α == 0` 或 `Δt == ΔT_g == 0` 时热分支被**完全跳过**，与无温度实现逐位一致。

use super::local_axes::sap_area_axes_with_normal;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{rotate_strain_plane, Orthotropic2D, PlaneKind};
use crate::shell_stress::{
    assemble_shell_point, validate_shell_thickness, ShellElementKind, ShellElementStress,
    ShellStressPoint,
};

const GP: f64 = 0.577_350_269_189_625_8;
const SHEAR_FACTOR: f64 = 5.0 / 6.0;

/// **轴对齐容差**（P4.1 纯板/纯膜）。
///
/// 法向 `e3` 的非主分量必须 `≤ 1e-9`；平面性 `|e1·e3|` 也必须 `≤ 1e-9`
/// （纯板/纯膜的零刚度子空间要精确落在全局分量上，翘曲/斜面不满足）。
const AXIS_ALIGN_TOL: f64 = 1e-9;

/// 局部 2D 节点坐标与 3×3 旋转矩阵 `(local_xy, R)`。
type LocalXyFrame = ([[f64; 2]; 4], [[f64; 3]; 3]);

/// **刚度构成**：完整壳 / 纯板（只弯曲）/ 纯膜（只面内）。
///
/// 三者在**同一个**刚度积分里按项组装，被抑制的部分**完全不参与积分**
/// （不是乘一个小系数）：纯板的膜刚度精确为 0，纯膜的弯曲/剪切刚度精确为 0，
/// 纯板/纯膜不保留人工钻孔刚度。
///
/// 自由度布局**不**随行为变化：仍是每节点 6 个 `(u,v,w,θx,θy,θz)`。
/// 被抑制的局部自由度在轴对齐面上映射到确定的全局分量（见 ADR-0029 §2.2），
/// 由装配层"零对角自动约束"处理（仅当该全局自由度没有任何其他刚度来源时）。
///
/// P4.1 的**行为变体**只在**轴对齐平面四边形**上可用（法向沿 `±X/±Y/±Z`，
/// 面内 `e1/e2` 任意）。倾斜/翘曲面显式报
/// [`FemError::InclinedSurface`]（`INCLINED_SURFACE_NOT_SUPPORTED`），归 P4.2。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellBehavior {
    /// 完整平壳：膜 + 弯曲（含横向剪切）+ 钻孔。
    Shell,
    /// 纯板：只有弯曲（含横向剪切），**没有**膜刚度与钻孔刚度。
    Plate,
    /// 纯膜：只有面内刚度，**没有**弯曲、横向剪切与钻孔刚度。
    Membrane,
}

impl ShellBehavior {
    /// 是否含膜刚度项（完整壳 / 纯膜）。
    pub fn has_membrane(self) -> bool {
        matches!(self, ShellBehavior::Shell | ShellBehavior::Membrane)
    }

    /// 是否含弯曲 + 横向剪切项（完整壳 / 纯板）。
    pub fn has_bending(self) -> bool {
        matches!(self, ShellBehavior::Shell | ShellBehavior::Plate)
    }

    /// 是否含人工钻孔刚度。只有完整壳；纯板/纯膜的 θz 物理刚度为 0。
    pub fn has_drilling(self) -> bool {
        matches!(self, ShellBehavior::Shell)
    }

    /// 是否为 P4.1 的纯板/纯膜（非完整壳）。
    pub fn is_pure(self) -> bool {
        !matches!(self, ShellBehavior::Shell)
    }

    /// 可读名字（错误消息 / 诊断）。
    pub fn label(self) -> &'static str {
        match self {
            ShellBehavior::Shell => "shell4",
            ShellBehavior::Plate => "plate4",
            ShellBehavior::Membrane => "membrane4",
        }
    }

    /// 轴对齐时，被抑制的**局部**自由度编号（`0..5`）。
    ///
    /// * 纯板：局部 `u, v, θz`（`0, 1, 5`）；
    /// * 纯膜：局部 `w, θx, θy, θz`（`2, 3, 4, 5`）；
    /// * 完整壳：无。
    fn suppressed_local(self) -> &'static [usize] {
        match self {
            ShellBehavior::Shell => &[],
            ShellBehavior::Plate => &[0, 1, 5],
            ShellBehavior::Membrane => &[2, 3, 4, 5],
        }
    }
}

/// 节点局部参数坐标（与节点编号 1..4 对应）。
const NODE_XI: [f64; 4] = [-1.0, 1.0, 1.0, -1.0];
const NODE_ETA: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];

/// Q4 形函数及其参数导数。
#[inline]
fn shape_q4(xi: f64, eta: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut n = [0.0f64; 4];
    let mut dxi = [0.0f64; 4];
    let mut deta = [0.0f64; 4];
    for i in 0..4 {
        let (sx, sy) = (NODE_XI[i], NODE_ETA[i]);
        n[i] = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta);
        dxi[i] = 0.25 * sx * (1.0 + sy * eta);
        deta[i] = 0.25 * sy * (1.0 + sx * xi);
    }
    (n, dxi, deta)
}

/// 法向是否沿全局轴（纯板/纯膜的轴对齐判据）：返回轴号 `0/1/2`。
///
/// 判据：主分量 `|e_k| ≥ 1 − 1e-9` 且其余分量 `|e_j| ≤ 1e-9`。
/// 轴对齐时零刚度自由度精确落在全局分量上（P4.1 路径）；否则需要
/// 自动结点局部基（P4.2 路径）。两处必须用**同一判据**，否则"是否需要自动基"
/// 与"抑制分量按哪套基解释"会不一致。
pub fn axis_aligned_normal(e3: [f64; 3]) -> Option<usize> {
    for (k, &ek) in e3.iter().enumerate() {
        if ek.abs() < 1.0 - AXIS_ALIGN_TOL {
            continue;
        }
        if (0..3).all(|j| j == k || e3[j].abs() <= AXIS_ALIGN_TOL) {
            return Some(k);
        }
    }
    None
}

/// 平壳单元。
#[derive(Debug, Clone)]
pub struct Shell4 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 厚度
    pub thickness: f64,
    pub density: f64,
    /// **刚度构成**（缺省 [`ShellBehavior::Shell`] = 完整平壳，与旧行为逐位一致）。
    ///
    /// `Plate` / `Membrane` 只在**轴对齐平面**上可用（P4.1）；倾斜/翘曲面在
    /// 单元构造/装配时显式报 `INCLINED_SURFACE_NOT_SUPPORTED`。
    pub behavior: ShellBehavior,
    /// **法向均布压力**（力/面积）。
    ///
    /// 装配时由 [`Element::equivalent_nodal_loads`] 折算为 4 个角点的
    /// **一致等效节点荷载**（`∫ N_i·q·n dA`，2×2 Gauss）。
    ///
    /// * `None` —— 不受面荷载（与旧行为逐位一致）；
    /// * `Some(q)` —— 沿单元法向的单位面积压力，**正值沿 +n**。
    ///
    /// 法向约定：局部 z（`e3`）由节点 **1→2→3→4 右手定则**决定，也与
    /// `local_frame` 的对角线叉积同向。因此"向 −n 压"（楼面/墙面常见的
    /// 向下荷载）取 `q < 0`。
    ///
    /// ⚠️ 内核只认**沿单元法向的标量**；全局 Z 等方向的面荷载由调用方投影：
    /// `q = p_z · n_z`（`n_z` = 单元法向的全局 Z 分量），或等价地用全局压力
    /// 向量与 `n` 的点积。内核不做全局→局部投影，因为一个全局方向的面荷载
    /// 投影到翘曲单元后并不是常数分布（见 `pressure_load_global` 文档）。
    pub pressure: Option<f64>,
    /// **局部面内均布牵引** `(q1, q2)`（力/面积，N/m²），沿局部 `e1` / `e2`
    /// 的**正向**为正；与 [`Self::pressure`] 相互独立、可同时存在。
    ///
    /// 装配时由 [`Element::equivalent_nodal_loads`] 折算为 4 个角点的
    /// **一致等效节点荷载** `∫ N_i·(q1 e1 + q2 e2) dA`（2×2 Gauss，翘曲时用
    /// 局部投影面积）。对平面矩形退化为 `f_i = (A/4)(q1 e1 + q2 e2)`。
    ///
    /// * `None`（缺省）—— 不受面内荷载，与旧行为**逐位一致**；
    /// * `Some([q1, q2])` —— 两个分量各自独立；`(0,0)` 与 `None` 逐位等价
    ///   （膜分支被完全跳过）。
    ///
    /// 符号与几何细节见模块文档"面内荷载（膜荷载）"。
    pub membrane: Option<[f64; 2]>,
    /// **面内（膜）初始应变** `[εx0, εy0, γxy0]`（单元局部坐标，无量纲；
    /// `γxy0` 为工程剪应变）。
    ///
    /// `None`（缺省）或全零 —— 无初始应变，与引入本状态前**逐位一致**；
    /// `Some(ε0)` —— 等效节点荷载 `∫ Bmᵀ·Dm·ε0 dA`（与温度荷载同一套积分/
    /// 局部→全局变换），膜应力恢复扣掉 `ε0`。与温度**独立累加**。
    ///
    /// 纯板（[`ShellBehavior::Plate`]）没有膜自由度，不允许设置（显式 `Err`）。
    pub initial_strain: Option<[f64; 3]>,
    /// 钻孔自由度的相对刚度（相对于膜刚度尺度）
    pub drilling_factor: f64,
    /// **线膨胀系数** `α`（1/K）；`0`（缺省）= 不参与温度荷载。
    ///
    /// 由调用方按材料给出（[`Self::with_thermal_expansion`]）：内核不查材料表。
    pub alpha: f64,
    /// 面内绕法向 `w` 右手旋转角 `local_angle`（弧度，对齐 SAP2000 `AREA LOCAL AXES Angle`；缺省 `0`）。
    pub local_angle: f64,
    /// **均匀升温** `Δt`（沿板厚常数，K）；缺省 `0`。
    pub dt_uniform: f64,
    /// **温度梯度** `ΔT_g = T(+t/2) − T(−t/2)`（K）；缺省 `0`。
    ///
    /// 沿板厚（局部法向），`+n` 侧更热为正；产生自由曲率
    /// `κ0 = α·ΔT_g/t·[1,1,0]`（见模块文档"温度荷载"）。
    pub dt_gradient: f64,
    /// 可选正交各向异性面内/弯曲材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对局部 `e1` 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
    /// 可选正交各向异性横向剪切模量 `(G13, G23)`（Pa，材料主轴方向；`None` 时取 `ortho.g12` 或各向同性 `G`）。
    pub transverse_shear: Option<(f64, f64)>,
}

impl Shell4 {
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            behavior: ShellBehavior::Shell,
            pressure: None,
            membrane: None,
            initial_strain: None,
            drilling_factor: 1e-4,
            alpha: 0.0,
            local_angle: 0.0,
            dt_uniform: 0.0,
            dt_gradient: 0.0,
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

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置**刚度构成**：完整壳 / 纯板 / 纯膜。
    ///
    /// 缺省 [`ShellBehavior::Shell`] 时 `local_stiffness` 的三项全部执行，与引入
    /// 本开关前**逐位一致**；`Plate` / `Membrane` 只是把对应的 B 矩阵项跳过
    /// （精确 0，不缩放）。几何轴对齐校验见模块文档 / ADR-0029。
    pub fn with_behavior(mut self, behavior: ShellBehavior) -> Self {
        self.behavior = behavior;
        self
    }

    /// 设置面内绕法向 `+w` 右手旋转角（弧度，对齐 SAP2000 `AREA LOCAL AXES`）。
    pub fn with_local_angle(mut self, angle: f64) -> Self {
        self.local_angle = angle;
        self
    }

    /// 设置**法向均布压力** `q`（力/面积，正值沿单元法向 +n）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    /// 设置**局部面内均布牵引** `(q1, q2)`（力/面积，N/m²），沿局部 `e1` / `e2`
    /// 的**正向**为正。与法向压力 [`Self::with_pressure`] 相互独立、可同时存在。
    ///
    /// 一致节点力闭式（平面矩形）：`f_i = (A/4)(q1·e1 + q2·e2)`；一般四边形
    /// 用 2×2 Gauss、翘曲时用投影面积（见模块文档"面内荷载（膜荷载）"）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.membrane = Some([q1, q2]);
        self
    }

    /// 单元添加**之后**设置/覆盖膜荷载 `(q1, q2)`（wasm `setShellMembraneLoad`）。
    ///
    /// 重复调用**覆盖**（不是叠加）；`(0,0)` 等价于清除膜荷载（膜分支被跳过）。
    /// 非有限值由 [`Element::set_membrane_load`] 入口显式拒绝；本方法只写状态。
    pub fn set_membrane_load(&mut self, q1: f64, q2: f64) {
        self.membrane = Some([q1, q2]);
    }

    /// 清除膜荷载（回到 `None`，与旧行为逐位一致）。
    pub fn clear_membrane_load(&mut self) {
        self.membrane = None;
    }

    /// 膜荷载是否**生效**（两个分量至少一个非零）；`false` 时膜分支被完全跳过。
    pub fn membrane_active(&self) -> bool {
        matches!(self.membrane, Some([q1, q2]) if q1 != 0.0 || q2 != 0.0)
    }

    /// 校验膜荷载参数（有限值）。
    fn check_membrane(&self) -> Result<()> {
        if let Some([q1, q2]) = self.membrane {
            if !q1.is_finite() || !q2.is_finite() {
                return Err(FemError::Invalid(format!(
                    "shell4 {} 的面内牵引必须是有限值（N/m²）：q1 = {}, q2 = {}",
                    self.id, q1, q2
                )));
            }
        }
        Ok(())
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（单元局部坐标，无量纲）。
    ///
    /// 构造期写法；与 [`Element::set_initial_strain_2d`] 语义相同。非有限值在
    /// 装配/求解时显式报 `INVALID_MODEL`；纯板行为没有膜自由度，不允许设置。
    pub fn with_initial_strain_2d(mut self, ex: f64, ey: f64, gxy: f64) -> Self {
        self.initial_strain = Some([ex, ey, gxy]);
        self
    }

    /// 面内初始应变是否**生效**（三分量至少一个非零）；`false` 时初应变分支被跳过。
    pub fn initial_strain_active(&self) -> bool {
        matches!(self.initial_strain, Some([ex, ey, gxy]) if ex != 0.0 || ey != 0.0 || gxy != 0.0)
    }

    /// 校验面内初始应变参数（有限值）。
    fn check_initial_strain(&self) -> Result<()> {
        if let Some([ex, ey, gxy]) = self.initial_strain {
            if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
                return Err(FemError::Invalid(format!(
                    "shell4 {} 的面内初始应变必须是有限值（无量纲）：ex = {ex}, ey = {ey}, gxy = {gxy}",
                    self.id
                )));
            }
        }
        Ok(())
    }

    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 设置**线膨胀系数** `α`（1/K），用于温度荷载。
    ///
    /// `α` 是**单元级输入**（内核不查材料表，也不改 `Material` 结构体），
    /// 缺省 `0`（不参与温度荷载）。板厚的自由曲率按 `h = thickness` 换算。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// 设置**温度荷载状态**：均匀升温 `dt_uniform`（K）与沿板厚的温度梯度
    /// `dt_gradient = T(+t/2) − T(−t/2)`（K，`+n` 侧更热为正）。
    ///
    /// 均匀项产生自由膜应变 `α·dt_uniform`；梯度项产生自由曲率
    /// `κ0 = α·dt_gradient/t`（`t` = 板厚）。见模块文档"温度荷载"。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        self
    }

    /// 有效热膨胀系数 `[alpha1, alpha2]`（正交各向异性优先用 `ortho.alpha1/2`，全 0 时回落到 `self.alpha`）。
    fn effective_alphas(&self) -> [f64; 2] {
        match self.ortho {
            Some((o, _)) if o.alpha1 != 0.0 || o.alpha2 != 0.0 => [o.alpha1, o.alpha2],
            _ => [self.alpha, self.alpha],
        }
    }

    /// 温度荷载是否**生效**（α 与温度都非零）；`false` 时热分支被完全跳过。
    pub fn thermal_active(&self) -> bool {
        let [a1, a2] = self.effective_alphas();
        (a1 != 0.0 || a2 != 0.0) && (self.dt_uniform != 0.0 || self.dt_gradient != 0.0)
    }

    /// 校验温度参数（有限值）。
    fn check_thermal(&self) -> Result<()> {
        let [a1, a2] = self.effective_alphas();
        if !a1.is_finite()
            || !a2.is_finite()
            || !self.alpha.is_finite()
            || !self.dt_uniform.is_finite()
            || !self.dt_gradient.is_finite()
        {
            return Err(FemError::Invalid(format!(
                "shell4 {} 的温度参数必须是有限值：alpha = {}, alpha1 = {}, alpha2 = {}, dt_uniform = {}, dt_gradient = {}",
                self.id, self.alpha, a1, a2, self.dt_uniform, self.dt_gradient
            )));
        }
        Ok(())
    }

    /// 校验材料与截面参数。
    fn validate_material(&self) -> Result<()> {
        match self.ortho {
            None => {
                super::validate_positive(self.behavior.label(), self.id, "E", self.e)?;
                super::validate_poisson(self.behavior.label(), self.id, self.nu)?;
            }
            Some((o, angle)) => {
                if !angle.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.behavior.label(),
                        self.id
                    )));
                }
                o.validate()?;
            }
        }
        super::validate_positive(self.behavior.label(), self.id, "t", self.thickness)?;
        if let Some((g13, g23)) = self.transverse_shear {
            super::validate_positive(self.behavior.label(), self.id, "G13", g13)?;
            super::validate_positive(self.behavior.label(), self.id, "G23", g23)?;
        }
        Ok(())
    }

    /// 板弯曲刚度 `Db = D_plane·t³/12`（3×3，行主序；正交各向异性保留全 `D16/D26` 耦合项）。
    fn d_bend(&self) -> Result<[f64; 9]> {
        let dp = self.d_plane()?;
        let f3 = self.thickness * self.thickness * self.thickness / 12.0;
        if self.ortho.is_some() {
            Ok([
                dp[0] * f3,
                dp[1] * f3,
                dp[2] * f3,
                dp[3] * f3,
                dp[4] * f3,
                dp[5] * f3,
                dp[6] * f3,
                dp[7] * f3,
                dp[8] * f3,
            ])
        } else {
            Ok([
                dp[0] * f3,
                dp[1] * f3,
                0.0,
                dp[3] * f3,
                dp[4] * f3,
                0.0,
                0.0,
                0.0,
                dp[8] * f3,
            ])
        }
    }

    /// 横向剪切刚度矩阵 `Ds`（2×2 行主序 `[d11, d12, d21, d22]`）。
    fn d_shear(&self) -> Result<[f64; 4]> {
        let t = self.thickness;
        if self.ortho.is_none() && self.transverse_shear.is_none() {
            let g_shear = self.e / (2.0 * (1.0 + self.nu));
            let ds = SHEAR_FACTOR * g_shear * t;
            return Ok([ds, 0.0, 0.0, ds]);
        }
        let angle = self.ortho.map_or(0.0, |(_, a)| a);
        if !angle.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                self.behavior.label(),
                self.id
            )));
        }
        let (g13, g23) = match self.transverse_shear {
            Some((g13, g23)) => (g13, g23),
            None => {
                let (o, _) = self.ortho.expect("checked");
                (o.g12, o.g12)
            }
        };
        super::validate_positive(self.behavior.label(), self.id, "G13", g13)?;
        super::validate_positive(self.behavior.label(), self.id, "G23", g23)?;
        let (c, s) = (angle.cos(), angle.sin());
        let k = SHEAR_FACTOR * t;
        let d11 = k * (g13 * c * c + g23 * s * s);
        let d22 = k * (g13 * s * s + g23 * c * c);
        let d12 = k * (g13 - g23) * c * s;
        Ok([d11, d12, d12, d22])
    }

    fn ortho_thermal_membrane_strain(&self) -> [f64; 3] {
        let [a1, a2] = self.effective_alphas();
        if (a1 == 0.0 && a2 == 0.0) || self.dt_uniform == 0.0 {
            return [0.0; 3];
        }
        match self.ortho {
            Some((_, angle)) => {
                rotate_strain_plane(&[a1 * self.dt_uniform, a2 * self.dt_uniform, 0.0], angle)
            }
            None => [a1 * self.dt_uniform, a2 * self.dt_uniform, 0.0],
        }
    }

    fn ortho_thermal_curvature(&self, t: f64) -> [f64; 3] {
        let [a1, a2] = self.effective_alphas();
        if (a1 == 0.0 && a2 == 0.0) || self.dt_gradient == 0.0 {
            return [0.0; 3];
        }
        match self.ortho {
            Some((_, angle)) => rotate_strain_plane(
                &[a1 * self.dt_gradient / t, a2 * self.dt_gradient / t, 0.0],
                angle,
            ),
            None => [a1 * self.dt_gradient / t, a2 * self.dt_gradient / t, 0.0],
        }
    }

    /// **温度荷载的一致等效节点荷载**（全局分量，长度 24）。
    ///
    /// 膜：`f += t·Bmᵀ·σ0·|J|`，`σ0 = D_plane·(α·Δt·[1,1,0])`；
    /// 弯曲：`f += Bbᵀ·M0·|J|`，`M0 = Db·(α·ΔT_g/t·[1,1,0])`。
    /// 2×2 Gauss 积分，与 `local_stiffness` 用同一套 `Bm/Bb/J` 定义。
    ///
    /// 未生效时返回全零，且**不执行任何浮点运算**。
    fn thermal_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut fl = vec![0.0f64; 24];
        if !self.thermal_active() {
            return Ok(fl);
        }
        self.check_thermal()?;
        let (lxy, r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let mut sig0 = [0.0f64; 3];
        let mut m0 = [0.0f64; 3];
        if self.ortho.is_some() {
            let e0 = self.ortho_thermal_membrane_strain();
            let k0 = self.ortho_thermal_curvature(t);
            for rr in 0..3 {
                sig0[rr] = dp[rr * 3] * e0[0] + dp[rr * 3 + 1] * e0[1] + dp[rr * 3 + 2] * e0[2];
                m0[rr] = db[rr * 3] * k0[0] + db[rr * 3 + 1] * k0[1] + db[rr * 3 + 2] * k0[2];
            }
        } else {
            // 自由膜应变 ε0 = α·Δt（各向同性，[1,1,0]）与自由曲率 κ0 = α·ΔT_g/t
            let e0 = self.alpha * self.dt_uniform;
            let k0 = self.alpha * self.dt_gradient / t;
            // σ0 = D_plane·[e0,e0,0]、M0 = Db·[k0,k0,0]
            for rr in 0..3 {
                sig0[rr] = dp[rr * 3] * e0 + dp[rr * 3 + 1] * e0;
                m0[rr] = db[rr * 3] * k0 + db[rr * 3 + 1] * k0;
            }
        }
        let n = 24usize;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                let wgt = det.abs();
                // 膜 B（3×24）与弯曲 B（3×24），与 local_stiffness 完全一致
                let mut bm = vec![0.0f64; 3 * n];
                let mut bb = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[c] = dnx[i];
                    bm[n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                    bb[c + 4] = dnx[i];
                    bb[n + c + 3] = -dny[i];
                    bb[2 * n + c + 3] = -dnx[i];
                    bb[2 * n + c + 4] = dny[i];
                }
                for a in 0..n {
                    let mut sm = 0.0f64;
                    let mut sb = 0.0f64;
                    for rr in 0..3 {
                        sm += bm[rr * n + a] * sig0[rr];
                        sb += bb[rr * n + a] * m0[rr];
                    }
                    fl[a] += (t * sm + sb) * wgt;
                }
            }
        }
        // 局部 → 全局：f_global = Tᵀ·f_local（T 为 4 个 3×3 的 R 块对角）
        let mut f = vec![0.0f64; 24];
        for i in 0..4 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                for a in 0..3 {
                    let mut s = 0.0f64;
                    for b in 0..3 {
                        s += r[b][a] * fl[off + b];
                    }
                    f[off + a] = s;
                }
            }
        }
        Ok(f)
    }

    /// **面内（膜）初始应变的一致等效节点荷载**（全局分量，长度 24）。
    ///
    /// `f += t·Bmᵀ·σ0·|J|`，`σ0 = D_plane·ε0`，2×2 Gauss 积分，与
    /// [`Self::local_stiffness`] / [`Self::thermal_load_global`] 用同一套
    /// `Bm / J` 定义与局部→全局变换。未生效（或无膜刚度）时返回全零且
    /// **不执行任何浮点运算**（逐位兼容）。
    fn initial_strain_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        let eps0 = match self.initial_strain {
            Some(e)
                if self.behavior.has_membrane() && (e[0] != 0.0 || e[1] != 0.0 || e[2] != 0.0) =>
            {
                e
            }
            _ => return Ok(f),
        };
        self.check_initial_strain()?;
        let (lxy, r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        // σ0 = D_plane·ε0
        let mut sig0 = [0.0f64; 3];
        for rr in 0..3 {
            sig0[rr] = dp[rr * 3] * eps0[0] + dp[rr * 3 + 1] * eps0[1] + dp[rr * 3 + 2] * eps0[2];
        }
        let n = 24usize;
        let mut fl = vec![0.0f64; n];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                let wgt = det.abs();
                // 膜 B（3×24），与 local_stiffness / thermal_load_global 完全一致
                let mut bm = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[c] = dnx[i];
                    bm[n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                }
                for a in 0..n {
                    let mut sm = 0.0f64;
                    for rr in 0..3 {
                        sm += bm[rr * n + a] * sig0[rr];
                    }
                    fl[a] += t * sm * wgt;
                }
            }
        }
        // 局部 → 全局：f_global = Tᵀ·f_local（与温度荷载同一套变换）
        for i in 0..4 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                for a in 0..3 {
                    let mut s = 0.0f64;
                    for b in 0..3 {
                        s += r[b][a] * fl[off + b];
                    }
                    f[off + a] = s;
                }
            }
        }
        Ok(f)
    }

    /// **面内（膜）均布牵引的一致等效节点荷载**（全局分量，长度 24）。
    ///
    /// 4 节点双线性形函数下的闭式：
    ///
    /// ```text
    ///   f_i = ∫_A N_i(ξ,η) · (q1·e1 + q2·e2) dA
    ///       = Σ_gp N_i(ξ_gp,η_gp) · (q1, q2) · |det J_2D(ξ_gp,η_gp)|
    /// ```
    ///
    /// * `J_2D` 是**局部投影坐标** `(e1·p, e2·p)` 的 2×2 雅可比 —— 翘曲四边形
    ///   用**投影面积**（与壳的"翘曲用投影平面"理想化一致），不做三维曲面面积
    ///   向量（面内牵引没有法向分量，面积向量在这里没有意义）；
    /// * 只作用在**平动**自由度 `u,v`（局部 6i、6i+1），转动分量为 0；
    /// * 局部 → 全局用 `f_global = Rᵀ·f_local`，与温度的变换同一套。
    ///
    /// 平面矩形上 `∫N_i dA = A/4`，故 `f_i = (A/4)(q1 e1 + q2 e2)`（逐位验证见
    /// `tests/shell_membrane.rs`）。`membrane == None` 或 `(0,0)` 时**直接返回
    /// 全零、不执行任何浮点运算**（逐位兼容）。
    fn membrane_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        let (q1, q2) = match self.membrane {
            Some([q1, q2]) if q1 != 0.0 || q2 != 0.0 => (q1, q2),
            _ => return Ok(f),
        };
        self.check_membrane()?;
        let (lxy, r) = self.local_xy(ctx)?;
        // 先累积局部平动分量（局部 6i = u、6i+1 = v；法向/转动分量为 0）
        let mut fl = [0.0f64; 24];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (n, _, _) = shape_q4(gx, gy);
                let (_, _, det) = Self::jac_at(&lxy, gx, gy)?;
                let wgt = det.abs();
                for i in 0..4 {
                    fl[6 * i] += n[i] * q1 * wgt;
                    fl[6 * i + 1] += n[i] * q2 * wgt;
                }
            }
        }
        // 局部 → 全局：f_global = Rᵀ·f_local（仅平动；转动分量本来就是 0）
        for i in 0..4 {
            for a in 0..3 {
                let mut s = 0.0f64;
                for b in 0..3 {
                    s += r[b][a] * fl[6 * i + b];
                }
                f[6 * i + a] = s;
            }
        }
        Ok(f)
    }

    /// 检核**面内初始应变**能力：纯板没有膜自由度，显式拒绝（不静默忽略）。
    ///
    /// 正常路径下 [`Element::set_initial_strain_2d`] 已在入口拒绝纯板；这里是
    /// 防御性检查，覆盖"用 builder 直接构造出非法组合"的路径。
    fn check_initial_strain_support(&self) -> Result<()> {
        if self.initial_strain_active() && !self.behavior.has_membrane() {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
                 面内初应变没有传力路径。面内初应变请用 shell4 / membrane4 / \
                 shell3 / membrane3；纯板只接受温度梯度 ΔT_g",
                self.behavior.label(),
                self.id
            )));
        }
        Ok(())
    }

    /// **面荷载 + 膜荷载 + 温度 + 面内初始应变**的总等效节点荷载（全局分量，长度 24）。
    ///
    /// 四项相互独立、线性相加；未生效的项**逐项跳过**（不执行额外浮点运算
    /// ⇒ 与旧实现的 `to_bits` 逐位一致）。温度与初始应变**独立累加**，不互相
    /// 覆盖（`ε0` 不经材料线膨胀系数）。
    fn equivalent_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // P4.1：荷载/温度/初应变分量按行为**在装配前**显式拒绝，绝不静默忽略。
        self.check_load_support()?;
        self.check_temperature_components(self.dt_uniform, self.dt_gradient)?;
        self.check_initial_strain_support()?;
        let mut f = self.pressure_load_global(ctx)?;
        if self.membrane_active() {
            let m = self.membrane_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(m.iter()) {
                *a += b;
            }
        }
        if self.initial_strain_active() && self.behavior.has_membrane() {
            let s = self.initial_strain_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(s.iter()) {
                *a += b;
            }
        }
        if self.thermal_active() {
            let th = self.thermal_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(th.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }

    /// **膜应力**（局部板坐标，2×2 Gauss 点，返回 `[σxx, σyy, σxy]`）。
    ///
    /// 考虑温度自由应变：`σ = D_plane·(Bm·u − ε0)`，`ε0 = α·dt_uniform·[1,1,0]`
    /// （均匀升温；梯度只影响板弯曲，不改中面膜应力）。
    ///
    /// 用途：温度/面内荷载下的膜应力恢复。顺序为 Gauss 点
    /// `(−,−), (+,−), (−,+), (+,+)`（与 `local_stiffness` 的遍历顺序一致）。
    /// 把全局位移向量变换到**局部分量**（`u_local = R·u_global`，结果恢复与几何刚度用）。
    fn local_u_vector(r: &[[f64; 3]; 3], ctx: &ElemCtx) -> Vec<f64> {
        let ug = ctx.local_u();
        let mut ul = vec![0.0f64; 24];
        for i in 0..4 {
            for a in 0..3 {
                for b in 0..3 {
                    ul[6 * i + a] += r[a][b] * ug[6 * i + b];
                    ul[6 * i + 3 + a] += r[a][b] * ug[6 * i + 3 + b];
                }
            }
        }
        ul
    }

    pub fn membrane_stress(&self, ctx: &ElemCtx) -> Result<Vec<[f64; 3]>> {
        let (lxy, r) = self.local_xy(ctx)?;
        let dp = self.d_plane()?;
        let u = Self::local_u_vector(&r, ctx);
        let e0_vec = if self.ortho.is_some() {
            self.ortho_thermal_membrane_strain()
        } else if self.alpha != 0.0 {
            let e = self.alpha * self.dt_uniform;
            [e, e, 0.0]
        } else {
            [0.0; 3]
        };
        let mut out = Vec::with_capacity(4);
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, _det) = Self::jac_at(&lxy, gx, gy)?;
                let mut eps = [0.0f64; 3];
                for i in 0..4 {
                    let c = 6 * i;
                    eps[0] += dnx[i] * u[c];
                    eps[1] += dny[i] * u[c + 1];
                    eps[2] += dny[i] * u[c] + dnx[i] * u[c + 1];
                }
                // 机械应变 = 总应变 − 自由热应变 − 面内初始应变
                let eps0 = match self.initial_strain {
                    Some(e) if self.behavior.has_membrane() => e,
                    _ => [0.0f64; 3],
                };
                let em = if eps0[0] != 0.0 || eps0[1] != 0.0 || eps0[2] != 0.0 {
                    [
                        eps[0] - e0_vec[0] - eps0[0],
                        eps[1] - e0_vec[1] - eps0[1],
                        eps[2] - e0_vec[2] - eps0[2],
                    ]
                } else if e0_vec[0] != 0.0 || e0_vec[1] != 0.0 || e0_vec[2] != 0.0 {
                    [eps[0] - e0_vec[0], eps[1] - e0_vec[1], eps[2] - e0_vec[2]]
                } else {
                    eps
                };
                let mut sig = [0.0f64; 3];
                for rr in 0..3 {
                    for cc in 0..3 {
                        sig[rr] += dp[rr * 3 + cc] * em[cc];
                    }
                }
                out.push(sig);
            }
        }
        Ok(out)
    }

    /// 局部坐标系：返回（原点, R 的 3 行 = 局部轴在全局中的方向）。
    fn local_frame(&self, ctx: &ElemCtx) -> Result<([f64; 3], [[f64; 3]; 3])> {
        let p = ctx.coords;
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let d1 = sub(p[2], p[0]);
        let d2 = sub(p[3], p[1]);
        let diag = cross(d1, d2);
        let [e1, e2, e3] = sap_area_axes_with_normal(diag, self.local_angle).ok_or_else(|| {
            FemError::DegenerateElement(format!("shell4 {} 共线（法向无法确定）", self.id))
        })?;
        // 拒绝任意相邻三点共线或零长度边（如 p1, p2, p3 共线形成退化三角形）
        for i in 0..4 {
            let q0 = p[i];
            let q1 = p[(i + 1) % 4];
            let q2 = p[(i + 2) % 4];
            let a = [
                e1[0] * (q1[0] - q0[0]) + e1[1] * (q1[1] - q0[1]) + e1[2] * (q1[2] - q0[2]),
                e2[0] * (q1[0] - q0[0]) + e2[1] * (q1[1] - q0[1]) + e2[2] * (q1[2] - q0[2]),
            ];
            let b = [
                e1[0] * (q2[0] - q1[0]) + e1[1] * (q2[1] - q1[1]) + e1[2] * (q2[2] - q1[2]),
                e2[0] * (q2[0] - q1[0]) + e2[1] * (q2[1] - q1[1]) + e2[2] * (q2[2] - q1[2]),
            ];
            let l_a = (a[0] * a[0] + a[1] * a[1]).sqrt();
            let l_b = (b[0] * b[0] + b[1] * b[1]).sqrt();
            let area2 = (a[0] * b[1] - a[1] * b[0]).abs();
            if !l_a.is_finite()
                || !l_b.is_finite()
                || !area2.is_finite()
                || l_a < 1e-300
                || l_b < 1e-300
                || area2 <= 1e-12 * l_a * l_b
            {
                return Err(FemError::DegenerateElement(format!(
                    "shell4 {} 存在零长度边或三点共线（顶点 {} 退化）",
                    self.id,
                    (i + 1) % 4 + 1
                )));
            }
        }
        Ok((p[0], [e1, e2, e3]))
    }

    /// 2D 平面应力 D（3×3）。
    fn d_plane(&self) -> Result<[f64; 9]> {
        match self.ortho {
            None => {
                let c = self.e / (1.0 - self.nu * self.nu);
                let g = (1.0 - self.nu) / 2.0;
                Ok([c, c * self.nu, 0.0, c * self.nu, c, 0.0, 0.0, 0.0, c * g])
            }
            Some((o, angle)) => {
                if !angle.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.behavior.label(),
                        self.id
                    )));
                }
                o.d_plane_rotated(PlaneKind::Stress, angle)
            }
        }
    }

    /// **P4.1/P4.2 纯板/纯膜的平面几何校验**：返回法向对应的**全局轴**。
    ///
    /// 返回值语义：
    ///
    /// * 完整壳（[`ShellBehavior::Shell`]）：`None`，不做任何检查（既有行为
    ///   逐位不变，倾斜/翘曲壳继续支持）；
    /// * 纯板/纯膜 + **轴对齐平面**：`Some(axis)`（法向沿 `±X/±Y/±Z`，
    ///   非主分量 `≤ 1e-9`）—— 零刚度子空间精确落在全局分量上，P4.1 的
    ///   "零对角自动约束"直接生效；
    /// * 纯板/纯膜 + **倾斜平面**（P4.2）：`None` —— 零刚度子空间是倾斜方向，
    ///   由装配层为结点**自动生成局部基**后在局部基下判定（见
    ///   [`crate::analysis`] 的自动结点局部基）。
    ///
    /// 两种行为都要求**平面四边形**（`|e1·e3| ≤ 1e-9`）；翘曲面显式报
    /// [`FemError::InclinedSurface`]（`INCLINED_SURFACE_NOT_SUPPORTED`）——
    /// 纯板/纯膜的方向约束只对平面有定义，翘曲面请用 `shell4` 或细分网格。
    fn p4_geometry(&self, ctx: &ElemCtx, r: &[[f64; 3]; 3]) -> Result<Option<usize>> {
        if !self.behavior.is_pure() {
            return Ok(None);
        }
        let e3 = r[2];
        // 平面性：纯板/纯膜的零刚度子空间必须是一个平面内的固定方向。
        // 用 1-2 边方向与对角线法向的点积检验四点是否共面（不能用 SAP u·w，因其恒为 0）。
        let s12 = [
            ctx.coords[1][0] - ctx.coords[0][0],
            ctx.coords[1][1] - ctx.coords[0][1],
            ctx.coords[1][2] - ctx.coords[0][2],
        ];
        let l12 = (s12[0] * s12[0] + s12[1] * s12[1] + s12[2] * s12[2]).sqrt();
        let dot = if l12 > 1e-300 {
            (e3[0] * s12[0] + e3[1] * s12[1] + e3[2] * s12[2]) / l12
        } else {
            0.0
        };
        if dot.abs() > AXIS_ALIGN_TOL {
            return Err(FemError::InclinedSurface(format!(
                "{} {} 不是平面四边形（|e12·w| = {:.6e} > {AXIS_ALIGN_TOL:.0e}）：\
                 纯板/纯膜只支持**平面**（P4.2 的方向约束按面法向生成结点局部基，\
                 对翘曲面没有定义）。翘曲面请用 shell4（完整壳）或细分网格",
                self.behavior.label(),
                self.id,
                dot.abs()
            )));
        }
        Ok(axis_aligned_normal(r[2]))
    }

    /// **P4.2 面局部基**（纯板/纯膜）：行 = 单元局部轴在全局中的方向。
    ///
    /// 装配层用它为倾斜纯板/纯膜的结点**自动生成局部基**（并检测同一结点上
    /// 多个不同法向的面之间的冲突）。完整壳返回 `None`：壳有完整刚度，
    /// 不需要方向约束。
    pub fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        if !self.behavior.is_pure() {
            return Ok(None);
        }
        let (_, r) = self.local_frame(ctx)?;
        // 仍校验平面性：翘曲面没有方向约束的定义。
        self.p4_geometry(ctx, &r)?;
        Ok(Some(r))
    }

    /// **被抑制的自由度分量**（长度 0 = 完整壳）。
    ///
    /// 返回的分量按**结点局部基**解释：
    ///
    /// * 轴对齐面（P4.1）：结点没有自动局部基（局部基 = 全局轴），因此分量号
    ///   就是全局分量号 —— 映射规则见 ADR-0029 §2.2：纯板取面内两个平动
    ///   `(0..3)\{axis}` + 绕法向转动 `3+axis`；纯膜取法向平动 `axis` +
    ///   三个转动 `3,4,5`；
    /// * 倾斜面（P4.2）：装配层为该结点自动生成局部基（法向 = 面法向），
    ///   被抑制的是**局部**分量 —— 纯板 `u,v,θz`（`0,1,5`）、纯膜
    ///   `w,θx,θy,θz`（`2,3,4,5`）。面内 `e1/e2` 任意旋转不改变这两个集合
    ///   （纯板是"整个面内平动子空间 + 绕法向转动"，纯膜是"法向平动 + 整个
    ///   转动子空间"），所以同一法向的不同单元给出相同集合。
    ///
    /// 供装配层的零刚度自动约束使用；完整壳返回空（不改变既有语义）。
    pub fn suppressed_global_comps(&self, ctx: &ElemCtx, _ndf: usize) -> Result<Vec<usize>> {
        if !self.behavior.is_pure() {
            return Ok(Vec::new());
        }
        let (_, r) = self.local_frame(ctx)?;
        match self.p4_geometry(ctx, &r)? {
            // 轴对齐面（P4.1）：结点无自动局部基，返回全局分量号，P4.1 逐位不变。
            Some(axis) => {
                let mut out: Vec<usize> = match self.behavior {
                    ShellBehavior::Shell => unreachable!("is_pure 已排除完整壳"),
                    ShellBehavior::Plate => (0..3).filter(|&k| k != axis).collect(),
                    ShellBehavior::Membrane => vec![axis],
                };
                if self.behavior == ShellBehavior::Plate {
                    out.push(3 + axis);
                } else {
                    out.extend_from_slice(&[3, 4, 5]);
                }
                out.sort_unstable();
                debug_assert_eq!(out.len(), self.behavior.suppressed_local().len());
                Ok(out)
            }
            // 倾斜面（P4.2）：分量号在**结点自动局部基**下解释（局部 `u,v,θz` /
            // `w,θx,θy,θz`）。面内 e1/e2 任意旋转不改变这两个集合。
            None => Ok(self.behavior.suppressed_local().to_vec()),
        }
    }

    /// 是否属于 P4.1/P4.2 的纯板/纯膜（非完整壳）。
    ///
    /// 分析入口据此做能力门禁：线性纯板/纯膜只接入线性静力 + 模态；
    /// 共旋版本（`is_corotational_plate_or_membrane`）另算。
    pub fn is_pure_behavior(&self) -> bool {
        self.behavior.is_pure()
    }

    /// 检核当前行为的**荷载能力**（在装配/求解前显式拒绝非法分量）。
    ///
    /// * 纯板只接受法向压力 `pressure`（局部 `q3`）；面内牵引 `q1/q2` 无膜刚度，
    ///   没有传力路径 → `INVALID_MODEL`；
    /// * 纯膜只接受面内牵引 `q1/q2`；法向压力 `q3` 无横向刚度 → `INVALID_MODEL`；
    /// * 完整壳两者都接受（既有行为）。
    fn check_load_support(&self) -> Result<()> {
        match self.behavior {
            ShellBehavior::Shell => Ok(()),
            ShellBehavior::Plate => {
                if self.membrane_active() {
                    Err(FemError::Invalid(format!(
                        "plate4 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引\
                         没有传力路径。纯板只接受法向压力 q3（pressure）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
            ShellBehavior::Membrane => {
                if matches!(self.pressure, Some(q) if q != 0.0) {
                    Err(FemError::Invalid(format!(
                        "membrane4 {} 不支持法向压力 q3：纯膜没有弯曲/横向刚度，\
                         法向压力没有传力路径。纯膜只接受面内牵引 q1/q2",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// 检核**温度分量**能力（P4.1 裁决 5）：
    ///
    /// * 纯板只接受沿板厚的梯度 `ΔT_g`（均匀升温 `Δt` 无膜刚度、不产生应力）→
    ///   非零均匀升温显式拒绝；
    /// * 纯膜只接受均匀升温 `Δt`（梯度需要弯曲刚度）→ 非零梯度显式拒绝；
    /// * 完整壳两者都接受（既有行为）。
    ///
    /// 按**分量是否非零**判断，与 `α` 是否为零无关：用户写了非法分量就报错，
    /// 不能因为 `α = 0` 而静默接受。
    fn check_temperature_components(&self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        match self.behavior {
            ShellBehavior::Shell => Ok(()),
            ShellBehavior::Plate => {
                if dt_uniform != 0.0 {
                    Err(FemError::Invalid(format!(
                        "plate4 {} 只接受温度梯度 ΔT_g，不接受均匀升温 Δt = {dt_uniform:.6e} K：\
                         纯板没有膜刚度，均匀升温不产生应力（接受但无效果会误导）。\
                         纯板温度请只给 ΔT_g（沿板厚梯度）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
            ShellBehavior::Membrane => {
                if dt_gradient != 0.0 {
                    Err(FemError::Invalid(format!(
                        "membrane4 {} 只接受均匀升温 Δt，不接受温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                         纯膜没有弯曲刚度，温度梯度不产生热弯矩。\
                         纯膜温度请只给 Δt（沿板厚均匀）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// 局部 2D 坐标与面积。
    fn local_xy(&self, ctx: &ElemCtx) -> Result<LocalXyFrame> {
        let (_, r) = self.local_frame(ctx)?;
        // 纯板/纯膜要求平面（倾斜平面由自动局部基处理）；完整壳不检查。
        self.p4_geometry(ctx, &r)?;
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        Ok((lxy, r))
    }

    /// 参数点处：雅可比元素与形函数导数的物理分量。
    fn jac_at(lxy: &[[f64; 2]; 4], xi: f64, eta: f64) -> Result<([f64; 4], [f64; 4], f64)> {
        let (_, dxi, deta) = shape_q4(xi, eta);
        let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..4 {
            xs += dxi[i] * lxy[i][0];
            ys += dxi[i] * lxy[i][1];
            xe += deta[i] * lxy[i][0];
            ye += deta[i] * lxy[i][1];
        }
        // J = [[xs, ys], [xe, ye]]（行 = ξ / η 方向）
        let det = xs * ye - ys * xe;
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement("shell4 雅可比为零".into()));
        }
        let i11 = ye / det;
        let i12 = -ys / det;
        let i21 = -xe / det;
        let i22 = xs / det;
        let mut dnx = [0.0f64; 4];
        let mut dny = [0.0f64; 4];
        for i in 0..4 {
            dnx[i] = i11 * dxi[i] + i12 * deta[i];
            dny[i] = i21 * dxi[i] + i22 * deta[i];
        }
        Ok((dnx, dny, det))
    }

    /// **法向均布压力的一致等效节点荷载**（全局分量，长度 24）。
    ///
    /// 4 节点等参壳的一致性节点力为
    ///
    /// ```text
    ///   f_i = ∫ N_i(ξ,η) · q · n dA
    ///       = Σ_gp  N_i(ξ_gp,η_gp) · q · (r,_ξ × r,_η)      （2×2 Gauss，权重 = 1）
    /// ```
    ///
    /// 其中 `r(ξ,η) = Σ N_j(ξ,η)·p_j` 是**三维**等参映射，`r,_ξ × r,_η` 是曲面
    /// 面积向量（大小 = `|J|`，方向 = 该点的曲面法向）。这样：
    ///
    /// * **平面矩形**：`r,_ξ × r,_η` 为常数 `A·n`，且 `Σ_gp N_i = 1`，
    ///   于是 `f_i = q·A/4 · n`；与测试侧手工加 `q·A/4` 逐位等价；
    /// * **平面梯形**：`|J|` 对 `ξ,η` 线性，`N_i·|J|` 的奇次项积分恰为零，
    ///   仍有 `f_i = q·A/4 · n`（A = 真实多边形面积）——2×2 Gauss 对
    ///   每个变量 3 次以内精确；
    /// * **翘曲（非共面）四边形**：用真实曲面面积向量，荷载跟随曲面法向，
    ///   比"投影到平均平面"更接近壳面的实际受压状态。
    ///
    /// 符号：正 `q` 沿 +n，`n` 由节点 1→2→3→4 的右手定则（`local_frame` 的 `e3`）
    /// 定出；每个 Gauss 点的面积向量都先与该参考法向点积定向，保证翘曲单元上
    /// 不会出现个别积分点反号。
    fn pressure_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        let q = match self.pressure {
            Some(q) if q != 0.0 => q,
            _ => return Ok(f),
        };
        let (_, r) = self.local_frame(ctx)?;
        self.p4_geometry(ctx, &r)?;
        let e3 = r[2];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (n, dxi, deta) = shape_q4(gx, gy);
                let mut r_xi = [0.0f64; 3];
                let mut r_eta = [0.0f64; 3];
                for i in 0..4 {
                    for c in 0..3 {
                        r_xi[c] += dxi[i] * ctx.coords[i][c];
                        r_eta[c] += deta[i] * ctx.coords[i][c];
                    }
                }
                // 面积向量 a = r,ξ × r,η（大小 = |J|，方向 = 曲面法向）
                let mut a = [
                    r_xi[1] * r_eta[2] - r_xi[2] * r_eta[1],
                    r_xi[2] * r_eta[0] - r_xi[0] * r_eta[2],
                    r_xi[0] * r_eta[1] - r_xi[1] * r_eta[0],
                ];
                // 用单元参考法向 e3 定向：+q 始终沿 +e3 一侧
                if a[0] * e3[0] + a[1] * e3[1] + a[2] * e3[2] < 0.0 {
                    for v in a.iter_mut() {
                        *v = -*v;
                    }
                }
                for (i, &ni) in n.iter().enumerate() {
                    let c = 6 * i;
                    f[c] += q * ni * a[0];
                    f[c + 1] += q * ni * a[1];
                    f[c + 2] += q * ni * a[2];
                }
            }
        }
        Ok(f)
    }

    /// 某采样点的**协变剪应变** B 行（各 1×12，局部 dof 顺序 w,θx,θy）。
    fn covariant_shear(lxy: &[[f64; 2]; 4], xi: f64, eta: f64) -> ([f64; 12], [f64; 12]) {
        let (n, dxi, deta) = shape_q4(xi, eta);
        let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..4 {
            xs += dxi[i] * lxy[i][0];
            ys += dxi[i] * lxy[i][1];
            xe += deta[i] * lxy[i][0];
            ye += deta[i] * lxy[i][1];
        }
        let mut b_xi = [0.0f64; 12];
        let mut b_eta = [0.0f64; 12];
        for i in 0..4 {
            let c = 3 * i;
            // γ_ξz = w,ξ + x,ξ·θy − y,ξ·θx
            b_xi[c] = dxi[i];
            b_xi[c + 1] = -ys * n[i];
            b_xi[c + 2] = xs * n[i];
            // γ_ηz = w,η + x,η·θy − y,η·θx
            b_eta[c] = deta[i];
            b_eta[c + 1] = -ye * n[i];
            b_eta[c + 2] = xe * n[i];
        }
        (b_xi, b_eta)
    }

    /// 局部刚度（24×24）。
    fn local_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate_material()?;
        let (lxy, _) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let ds_mat = self.d_shear()?;

        // MITC4 采样：A(0,−1) 下边、C(0,+1) 上边（ξ 向）；
        //             D(−1,0) 左边、B(+1,0) 右边（η 向）
        let (bxi_a, _) = Self::covariant_shear(&lxy, 0.0, -1.0);
        let (bxi_c, _) = Self::covariant_shear(&lxy, 0.0, 1.0);
        let (_, beta_d) = Self::covariant_shear(&lxy, -1.0, 0.0);
        let (_, beta_b) = Self::covariant_shear(&lxy, 1.0, 0.0);

        let n = 24usize;
        let mut k = vec![0.0f64; n * n];

        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                let (nn, _, _) = shape_q4(gx, gy);

                // ---- 膜 B（3×24）：局部 dof 6i, 6i+1 = u,v
                let mut bm = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[c] = dnx[i]; // row 0
                    bm[n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                }
                // ---- 弯曲 B（3×24）：局部 dof 6i+2..6i+4 = w,θx,θy
                let mut bb = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    // κx = ∂θy/∂x
                    bb[c + 4] = dnx[i]; // row 0
                                        // κy = −∂θx/∂y
                    bb[n + c + 3] = -dny[i];
                    // κxy = ∂θy/∂y − ∂θx/∂x
                    bb[2 * n + c + 3] = -dnx[i];
                    bb[2 * n + c + 4] = dny[i];
                }
                // ---- MITC4 剪切 B（2×24）
                let (_, _, _) = (0.0, 0.0, 0.0);
                // 需要 J⁻¹：由 jac_at 的 det 与元素重建
                let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                {
                    let (_, dxi, deta) = shape_q4(gx, gy);
                    for i in 0..4 {
                        xs += dxi[i] * lxy[i][0];
                        ys += dxi[i] * lxy[i][1];
                        xe += deta[i] * lxy[i][0];
                        ye += deta[i] * lxy[i][1];
                    }
                }
                let i11 = ye / det;
                let i12 = -ys / det;
                let i21 = -xe / det;
                let i22 = xs / det;
                let mut bs = vec![0.0f64; 2 * n];
                for i in 0..4 {
                    let c12 = 3 * i;
                    let c24 = 6 * i;
                    let gxi = 0.5 * (1.0 - gy) * bxi_a[c12] + 0.5 * (1.0 + gy) * bxi_c[c12];
                    let gxi1 =
                        0.5 * (1.0 - gy) * bxi_a[c12 + 1] + 0.5 * (1.0 + gy) * bxi_c[c12 + 1];
                    let gxi2 =
                        0.5 * (1.0 - gy) * bxi_a[c12 + 2] + 0.5 * (1.0 + gy) * bxi_c[c12 + 2];
                    let geta = 0.5 * (1.0 - gx) * beta_d[c12] + 0.5 * (1.0 + gx) * beta_b[c12];
                    let geta1 =
                        0.5 * (1.0 - gx) * beta_d[c12 + 1] + 0.5 * (1.0 + gx) * beta_b[c12 + 1];
                    let geta2 =
                        0.5 * (1.0 - gx) * beta_d[c12 + 2] + 0.5 * (1.0 + gx) * beta_b[c12 + 2];
                    // [γxz; γyz] = J⁻¹ [γξz; γηz]
                    bs[c24 + 2] = i11 * gxi + i12 * geta; // row 0
                    bs[c24 + 3] = i11 * gxi1 + i12 * geta1;
                    bs[c24 + 4] = i11 * gxi2 + i12 * geta2;
                    bs[n + c24 + 2] = i21 * gxi + i22 * geta;
                    bs[n + c24 + 3] = i21 * gxi1 + i22 * geta1;
                    bs[n + c24 + 4] = i21 * gxi2 + i22 * geta2;
                }
                let _ = nn;

                // ---- 累加 K = t·BmᵀDpBm + BbᵀDbBb + BsᵀDsBs
                let wgt = det.abs();
                let mut kloc = vec![0.0f64; n * n];
                let mut add_term = |b: &[f64], d: &[f64], rows: usize, cols: usize, scale: f64| {
                    for a in 0..cols {
                        for c in 0..cols {
                            let mut s = 0.0;
                            for p in 0..rows {
                                for q in 0..rows {
                                    s += b[p * cols + a] * d[p * rows + q] * b[q * cols + c];
                                }
                            }
                            kloc[a * cols + c] += s * scale;
                        }
                    }
                };
                // 被抑制项**不参与积分**（精确 0，不是乘小系数）。
                // `Shell` 行为三项都执行，顺序与引入行为开关前逐位一致。
                if self.behavior.has_membrane() {
                    add_term(&bm, &dp, 3, n, wgt * t);
                }
                if self.behavior.has_bending() {
                    add_term(&bb, &db, 3, n, wgt);
                    add_term(&bs, &ds_mat, 2, n, wgt);
                }
                for a in 0..n * n {
                    k[a] += kloc[a];
                }
            }
        }

        // ---- 钻孔刚度（θz 无物理刚度，人工小量避免奇异）
        //
        // 只对完整壳加：纯板/纯膜里 θz 的物理刚度**精确为 0**（裁决 4），
        // 由装配层的零刚度自动约束处理；加人工小量会把零刚度自由度伪装成
        // 有刚度，掩盖真实零能模式。
        if self.behavior.has_drilling() {
            let mut scale = 0.0f64;
            for i in 0..n {
                scale = scale.max(k[i * n + i].abs());
            }
            let kd = scale * self.drilling_factor;
            for i in 0..4 {
                k[(6 * i + 5) * n + 6 * i + 5] += kd;
            }
        }
        // 对称化
        for a in 0..n {
            for b in (a + 1)..n {
                let v = 0.5 * (k[a * n + b] + k[b * n + a]);
                k[a * n + b] = v;
                k[b * n + a] = v;
            }
        }
        Ok(k)
    }

    /// 本单元对应的结果类型标签（行为决定完整壳 / 纯板 / 纯膜）。
    fn shell_kind(&self) -> ShellElementKind {
        match self.behavior {
            ShellBehavior::Shell => ShellElementKind::Shell4,
            ShellBehavior::Plate => ShellElementKind::Plate4,
            ShellBehavior::Membrane => ShellElementKind::Membrane4,
        }
    }

    /// **由局部自由度位移恢复面内应力**（供线性壳与共旋壳共用）。
    ///
    /// `ul` 是本单元局部系下的位移（`[u,v,w,θx,θy,θz]` × 4 节点）。`local_axes`
    /// 是结果应报告的局部轴（线性壳 = `local_frame`；共旋壳 = 当前 `R_c`）。
    /// `ctx` 的坐标只需给出局部参考几何（共旋壳传参考局部坐标即可）。
    pub(crate) fn shell_stress_from_local_u(
        &self,
        ctx: &ElemCtx,
        ul: &[f64],
        kind: ShellElementKind,
        local_axes: [[f64; 3]; 3],
    ) -> Result<ShellElementStress> {
        self.validate_material()?;
        validate_shell_thickness(self.id, kind, self.thickness)?;
        if ul.len() != 24 {
            return Err(FemError::Dimension(format!(
                "shell4 {} 的局部自由度数 {} 与 24 不符",
                self.id,
                ul.len()
            )));
        }
        let (lxy, _r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let has_membrane = self.behavior.has_membrane();
        let has_bending = self.behavior.has_bending();
        // 自由热应变 / 初始应变（与 membrane_stress 完全同口径）。
        let e0_vec = if self.ortho.is_some() {
            self.ortho_thermal_membrane_strain()
        } else if self.alpha != 0.0 {
            let e = self.alpha * self.dt_uniform;
            [e, e, 0.0]
        } else {
            [0.0; 3]
        };
        let eps0 = match self.initial_strain {
            Some(e) if has_membrane => e,
            _ => [0.0f64; 3],
        };
        // 自由热曲率（梯度只影响弯曲）。
        let k0_vec = if self.ortho.is_some() {
            self.ortho_thermal_curvature(t)
        } else if self.alpha != 0.0 {
            let k0 = self.alpha * self.dt_gradient / t;
            [k0, k0, 0.0]
        } else {
            [0.0; 3]
        };
        let has_k0 = k0_vec[0] != 0.0 || k0_vec[1] != 0.0 || k0_vec[2] != 0.0;

        let point_at = |gx: f64, gy: f64| -> Result<ShellStressPoint> {
            let (dnx, dny, _det) = Self::jac_at(&lxy, gx, gy)?;
            let membrane = if has_membrane {
                let mut eps = [0.0f64; 3];
                for i in 0..4 {
                    let c = 6 * i;
                    eps[0] += dnx[i] * ul[c];
                    eps[1] += dny[i] * ul[c + 1];
                    eps[2] += dny[i] * ul[c] + dnx[i] * ul[c + 1];
                }
                let em = if eps0[0] != 0.0 || eps0[1] != 0.0 || eps0[2] != 0.0 {
                    [
                        eps[0] - e0_vec[0] - eps0[0],
                        eps[1] - e0_vec[1] - eps0[1],
                        eps[2] - e0_vec[2] - eps0[2],
                    ]
                } else if e0_vec[0] != 0.0 || e0_vec[1] != 0.0 || e0_vec[2] != 0.0 {
                    [eps[0] - e0_vec[0], eps[1] - e0_vec[1], eps[2] - e0_vec[2]]
                } else {
                    eps
                };
                let mut sig = [0.0f64; 3];
                for rr in 0..3 {
                    for cc in 0..3 {
                        sig[rr] += dp[rr * 3 + cc] * em[cc];
                    }
                }
                Some(sig)
            } else {
                None
            };
            let moments = if has_bending {
                // κ = [θy,x, −θx,y, θy,y − θx,x]（与 local_stiffness 的 Bb 同号）。
                let mut kappa = [0.0f64; 3];
                for i in 0..4 {
                    let c = 6 * i;
                    kappa[0] += dnx[i] * ul[c + 4];
                    kappa[1] += -dny[i] * ul[c + 3];
                    kappa[2] += dny[i] * ul[c + 4] - dnx[i] * ul[c + 3];
                }
                let km = if has_k0 {
                    [
                        kappa[0] - k0_vec[0],
                        kappa[1] - k0_vec[1],
                        kappa[2] - k0_vec[2],
                    ]
                } else {
                    kappa
                };
                let mut m = [0.0f64; 3];
                for rr in 0..3 {
                    for cc in 0..3 {
                        m[rr] += db[rr * 3 + cc] * km[cc];
                    }
                }
                Some(m)
            } else {
                None
            };
            Ok(assemble_shell_point(gx, gy, t, membrane, moments))
        };

        let mut points = Vec::with_capacity(4);
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                points.push(point_at(gx, gy)?);
            }
        }
        let centroid = point_at(0.0, 0.0)?;
        Ok(ShellElementStress {
            element: self.id,
            kind,
            thickness: t,
            local_axes,
            has_membrane,
            has_bending,
            points,
            centroid,
        })
    }
}

impl Element for Shell4 {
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
            .f64(self.local_angle)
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

    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.suppressed_global_comps(ctx, ndf)
    }

    fn is_plate_or_membrane(&self) -> bool {
        self.is_pure_behavior()
    }

    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.face_frame(ctx)
    }

    /// 纯板/纯膜在**加入模型时**早失败：`ndf` 必须是 6，且必须是**平面**四边形
    /// （倾斜平面可以，P4.2 由装配层自动生成结点局部基；翘曲面拒绝）。
    ///
    /// 完整壳不做任何检查（既有行为逐位不变）。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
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
        let (_, r) = self.local_frame(&ctx)?;
        self.p4_geometry(&ctx, &r)?;
        self.check_load_support()?;
        self.check_temperature_components(self.dt_uniform, self.dt_gradient)?;
        self.check_initial_strain_support()?;
        Ok(())
    }

    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        let (lxy, r) = self.local_xy(ctx)?;
        let _ = lxy;
        let ul = Self::local_u_vector(&r, ctx);
        Ok(Some(self.shell_stress_from_local_u(
            ctx,
            &ul,
            self.shell_kind(),
            r,
        )?))
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let kl = self.local_stiffness(ctx)?;
        let (_, r) = self.local_frame(ctx)?;
        // 构造 24×24 变换 T（块对角，每节点 3×3 的 R）
        let mut tmat = vec![0.0f64; 24 * 24];
        for i in 0..4 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * 24 + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * 24 + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        // K_global = Tᵀ K_local T
        let mut tmp = vec![0.0f64; 24 * 24];
        for a in 0..24 {
            for b in 0..24 {
                let mut s = 0.0;
                for c in 0..24 {
                    s += tmat[c * 24 + a] * kl[c * 24 + b];
                }
                tmp[a * 24 + b] = s;
            }
        }
        let mut kg = vec![0.0f64; 24 * 24];
        for a in 0..24 {
            for b in 0..24 {
                let mut s = 0.0;
                for c in 0..24 {
                    s += tmp[a * 24 + c] * tmat[c * 24 + b];
                }
                kg[a * 24 + b] = s;
            }
        }
        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // 面荷载 `q`（法向压力）与膜荷载 `(q1,q2)` 都是**单元属性**，不是节点
        // 集中力：装配时它们的等效节点荷载进入 RHS（`f_equiv`），因此单元内力
        // 必须扣掉同一份 `f_equiv`，否则反力会多算一份面荷载/膜荷载
        // （端力/反力正确、位移也正确的假象）。
        let u = ctx.local_u();
        let f_equiv = self.equivalent_load_global(ctx)?;
        let mut f = vec![0.0f64; 24];
        for a in 0..24 {
            let mut s = 0.0;
            for b in 0..24 {
                s += kg[a * 24 + b] * u[b];
            }
            f[a] = s - f_equiv[a];
        }
        Ok((kg, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.equivalent_load_global(ctx)
    }

    /// 线性 `Shell4`（完整壳行为）支持施工阶段：按出生构形 `u_act` 扣除安装位移，
    /// 出生瞬间精确零内力；纯板/纯膜仍由阶段入口显式拦截。
    fn staged_supported(&self) -> bool {
        self.behavior == ShellBehavior::Shell
    }

    fn staged_is_nonlinear(&self) -> bool {
        false
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // P4.1：纯板没有膜内力、纯膜没有横向位移，`K_g` 物理上为 0；返回零矩阵
        // 会让屈曲/P-Δ 得到一个"零特征值/不放大"的假结果，因此显式拒绝。
        if self.behavior.is_pure() {
            return Err(FemError::NotImplementedOwned(format!(
                "{} {} 没有几何刚度 K_g（纯板无膜内力、纯膜无横向位移）：\
                 P4.1 不支持屈曲/P-Δ；请改用 shell4，或等待 P4.2 的共旋板/膜",
                self.behavior.label(),
                self.id
            )));
        }
        // 板壳几何刚度：由**膜内力**（Nx, Ny, Nxy，单位宽度）作用在横向位移 w 上
        //
        //   K_g = ∫ [∂w/∂x, ∂w/∂y]·[Nx Nxy; Nxy Ny]·[∂w/∂x; ∂w/∂y] dV
        //
        // 膜内力由当前位移的**面内应变**经 D_plane 求得（σ·t）。
        let (lxy, r) = self.local_xy(ctx)?;
        let dp = self.d_plane()?;
        let t = self.thickness;
        let u = Self::local_u_vector(&r, ctx);
        let n = 24usize;
        let mut kg = vec![0.0f64; n * n];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                // 面内应变（局部 u,v → 6i, 6i+1）
                let mut bm = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[c] = dnx[i]; // row 0
                    bm[n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                }
                let mut eps = [0.0f64; 3];
                for rr in 0..3 {
                    let mut acc = 0.0;
                    for c in 0..n {
                        acc += bm[rr * n + c] * u[c];
                    }
                    eps[rr] = acc;
                }
                // σ = D·ε（3 分量），膜内力 N = σ·t
                let mut sig = [0.0f64; 3];
                for rr in 0..3 {
                    let mut acc = 0.0;
                    for c in 0..3 {
                        acc += dp[rr * 3 + c] * eps[c];
                    }
                    sig[rr] = acc;
                }
                let nx = sig[0] * t;
                let ny = sig[1] * t;
                let nxy = sig[2] * t;
                // 横向位移梯度 B（2×24，只作用在 w = 6i+2）
                let mut bw = vec![0.0f64; 2 * n];
                for i in 0..4 {
                    let c = 6 * i + 2;
                    bw[c] = dnx[i]; // row 0
                    bw[n + c] = dny[i];
                }
                for a in 0..n {
                    if bw[a] == 0.0 && bw[n + a] == 0.0 {
                        continue;
                    }
                    for c in 0..n {
                        let v = bw[a] * nx * bw[c]
                            + bw[a] * nxy * bw[n + c]
                            + bw[n + a] * nxy * bw[c]
                            + bw[n + a] * ny * bw[n + c];
                        kg[a * n + c] += v * det;
                    }
                }
            }
        }
        // 对称化
        for a in 0..n {
            for b in (a + 1)..n {
                let v = 0.5 * (kg[a * n + b] + kg[b * n + a]);
                kg[a * n + b] = v;
                kg[b * n + a] = v;
            }
        }
        // 全局化：Tᵀ K_g_local T
        let mut tmat = vec![0.0f64; n * n];
        for i in 0..4 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * n + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * n + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        let mut tmp = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmat[c * n + a] * kg[c * n + b];
                }
                tmp[a * n + b] = s;
            }
        }
        let mut out = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmp[a * n + c] * tmat[c * n + b];
                }
                out[a * n + b] = s;
            }
        }
        Ok(out)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let (_, r) = self.local_frame(ctx)?;
        self.p4_geometry(ctx, &r)?;
        // 面积（局部 2D 的 4 点 Gauss）
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        let mut area = 0.0;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (_, dxi, deta) = shape_q4(gx, gy);
                let (mut xs, mut ys, mut xe, mut ye) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..4 {
                    xs += dxi[i] * lxy[i][0];
                    ys += dxi[i] * lxy[i][1];
                    xe += deta[i] * lxy[i][0];
                    ye += deta[i] * lxy[i][1];
                }
                area += (xs * ye - ys * xe).abs();
            }
        }
        let total = self.density * self.thickness * area * g;
        // 自重沿全局 −z（重力方向固定为全局 z），投影到每个节点的全局 w
        for i in 0..4 {
            f[6 * i + 2] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 24];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let (_, r) = self.local_frame(ctx)?;
        self.p4_geometry(ctx, &r)?;
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        let mut area = 0.0;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (_, dxi, deta) = shape_q4(gx, gy);
                let (mut xs, mut ys, mut xe, mut ye) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..4 {
                    xs += dxi[i] * lxy[i][0];
                    ys += dxi[i] * lxy[i][1];
                    xe += deta[i] * lxy[i][0];
                    ye += deta[i] * lxy[i][1];
                }
                area += (xs * ye - ys * xe).abs();
            }
        }
        let total = self.density * self.thickness * area;
        for i in 0..4 {
            for c in 0..3 {
                m[6 * i + c] += total / 4.0;
            }
        }
        Ok(m)
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "shell4 {} 的线膨胀系数必须是有限值，实际 {alpha}",
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        self.check_temperature_components(dt_uniform, dt_gradient)?;
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "shell4 {} 的温度必须是有限值：dt_uniform = {dt_uniform}, \
                 dt_gradient = {dt_gradient}",
                self.id
            )));
        }
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        Ok(())
    }

    /// 设置/覆盖**法向均布压力** `q`（力/面积，正沿单元法向 `+n`）。
    ///
    /// 与构造 builder [`Shell4::with_pressure`] 逐位一致：都是 `Some(q)`；
    /// `q` 必须有限，否则 `INVALID_MODEL` 且不改状态。纯膜行为
    /// （[`ShellBehavior::Membrane`]，即 `Membrane4` 的内层）没有横向刚度，
    /// 法向压力没有传力路径，显式拒绝。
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

    /// 清除壳/板/膜的全部荷载状态（压力、膜荷载、面内初应变、温度）。
    ///
    /// 保留 `alpha`（材料属性）、密度、厚度、局部转角、正交各向异性材料等。
    fn clear_loads(&mut self) -> Result<()> {
        self.pressure = None;
        self.membrane = None;
        self.initial_strain = None;
        self.dt_uniform = 0.0;
        self.dt_gradient = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    /// 设置/覆盖**膜荷载** `(q1, q2)`（wasm `setShellMembraneLoad`）。
    ///
    /// 非有限值显式报 `INVALID_MODEL`（不把可疑数值带进单元状态）；重复调用
    /// **覆盖**。与 `pressure` 相互独立（膜荷载不会清掉压力）。
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        if self.behavior == ShellBehavior::Plate {
            return Err(FemError::Invalid(format!(
                "plate4 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引没有传力路径。\
                 纯板只接受法向压力 q3（pressure）",
                self.id
            )));
        }
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "shell4 {} 的面内牵引必须是有限值（N/m²）：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        self.membrane = Some([q1, q2]);
        Ok(())
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（局部坐标，无量纲）。
    ///
    /// 非有限值 → `INVALID_MODEL`；纯板行为（`Plate`）没有膜自由度 → 显式
    /// `INVALID_MODEL`（消息点名 plate4）。完整壳 / 纯膜接受；重复调用**覆盖**。
    fn set_initial_strain_2d(&mut self, ex: f64, ey: f64, gxy: f64) -> Result<()> {
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(FemError::Invalid(format!(
                "shell4 {} 的面内初始应变必须是有限值（无量纲）：ex = {ex}, ey = {ey}, gxy = {gxy}",
                self.id
            )));
        }
        if self.behavior == ShellBehavior::Plate {
            return Err(FemError::Invalid(format!(
                "plate4 {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
                 面内初应变没有传力路径。面内初应变请用 shell4 / membrane4 / \
                 shell3 / membrane3；纯板只接受温度梯度 ΔT_g",
                self.id
            )));
        }
        self.initial_strain = Some([ex, ey, gxy]);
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
                "{} {} 没有横向剪切刚度，不支持设置横向剪切模量 (G13, G23)",
                self.behavior.label(),
                self.id
            )));
        }
        if !mat_angle_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}",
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

// ======================================================================
// ADR-0021 约定测试（白盒）
// ======================================================================

#[cfg(test)]
mod conventions {
    //! **ADR-0021 §三.1 / §5.2：壳的局部三角架 `(e1, e2, e3)`。**
    //!
    //! 为什么需要白盒：
    //! * 面内 `(e1, e2)` 的方向只能在公开 API 里通过"剪切探针 → 局部 σ_xy 符号"
    //!   间接判手性（见 `tests/conventions.rs`）；`e1/e2` 的具体分量取不到；
    //! * 翘曲四边形上 `e3` 与 `e1` **本来就不正交**（`e3` 是对角线叉积，`e1` 是
    //!   1-2 边），`R` 不是正交阵。压力荷载只按 `e3` 的**符号**给面积向量定向，
    //!   观测不到 `e3` 的单位性与方向。
    //!
    //! 若约定被破坏：
    //! * 把 `e3 = (p3−p1)×(p4−p2)` 的叉积顺序写反 ⇒ `e3`、`e2` 同时反号，
    //!   下面的 `e3 == normalize(cross(d1,d2))` 断言红；平面情形
    //!   `pressure_direction` 也会红；
    //! * 把 `e2 = e3 × e1` 写成 `e1 × e3` ⇒ `det R = −1`，平面情形红；
    //! * 把 `e3` 写错成 `e1 × (p4−p1)`（边叉积）⇒ 翘曲情形与对角线叉积不一致，红。
    use super::*;

    fn shell() -> Shell4 {
        Shell4::new(1, [1, 2, 3, 4], 2.0e11, 0.3, 0.02)
    }

    fn frame(coords: &[[f64; 3]; 4]) -> [[f64; 3]; 3] {
        // 必须把 coords 提升到调用者的生命周期；这里 coords 是引用参数，可借用。
        let u = [0.0f64; 24];
        let dofs: Vec<usize> = (0..24).collect();
        let ctx = ElemCtx {
            coords,
            u: &u,
            dof_index: &dofs,
        };
        shell().local_frame(&ctx).expect("非退化四边形不应失败").1
    }

    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn norm3(a: [f64; 3]) -> f64 {
        dot3(a, a).sqrt()
    }
    fn det3(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    fn assert_unit(v: [f64; 3], label: &str) {
        let n = norm3(v);
        assert!((n - 1.0).abs() < 1e-12, "{label}: |v| = {n:.16e}，期望 1");
    }

    /// 平面四边形：`e1/e2/e3` 单位正交、`det R = +1`（右手），且
    /// `e3 = normalize((p3−p1)×(p4−p2))`、`e1` 沿 1-2 边、`e2 = e3 × e1`。
    ///
    /// 反转角点顺序 1→4→3→2 后：`e3` 与 `e2` 同时反号（绕 `e1` 转 π），
    /// `det R` 仍为 `+1`——这正说明"法向反号"与"左手基"是两件事：
    /// 前者由 `e3` 符号（压力方向）判，后者由 `det R` 判。
    #[test]
    fn flat_quad_local_frame_is_right_handed() {
        let square = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let r = frame(&square);
        assert_unit(r[0], "平面正方形 e1");
        assert_unit(r[1], "平面正方形 e2");
        assert_unit(r[2], "平面正方形 e3");
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = dot3(r[i], r[j]);
                assert!(
                    d.abs() < 1e-12,
                    "平面正方形: e{}·e{} = {d:.3e}，期望 0",
                    i + 1,
                    j + 1
                );
            }
        }
        for (i, want) in [1.0, 0.0, 0.0].iter().enumerate() {
            assert!(
                (r[0][i] - want).abs() < 1e-12,
                "平面正方形 e1 = {:?}，期望 (1,0,0)",
                r[0]
            );
        }
        for (i, want) in [0.0, 0.0, 1.0].iter().enumerate() {
            assert!(
                (r[2][i] - want).abs() < 1e-12,
                "平面正方形 e3 = {:?}，期望 (0,0,1)",
                r[2]
            );
        }
        assert!(
            (det3(&r) - 1.0).abs() < 1e-12,
            "平面正方形: det R = {:.16e}，期望 +1（det = −1 是左手基）",
            det3(&r)
        );
        // e3 = normalize((p3−p1) × (p4−p2))，e2 = e3 × e1
        let e3_ref = {
            let d = cross3(sub3(square[2], square[0]), sub3(square[3], square[1]));
            let n = norm3(d);
            [d[0] / n, d[1] / n, d[2] / n]
        };
        for i in 0..3 {
            assert!(
                (r[2][i] - e3_ref[i]).abs() < 1e-12,
                "平面正方形: e3[{i}] = {:.16e}，对角线叉积 = {:.16e}",
                r[2][i],
                e3_ref[i]
            );
        }
        let e2_ref = cross3(r[2], r[0]);
        for i in 0..3 {
            assert!(
                (r[1][i] - e2_ref[i]).abs() < 1e-12,
                "平面正方形: e2[{i}] = {:.16e}，e3×e1 = {:.16e}",
                r[1][i],
                e2_ref[i]
            );
        }

        // 反转角点顺序 1→4→3→2：e3（和 e2）反号，det 仍 +1。
        let reversed = [square[0], square[3], square[2], square[1]];
        let rr = frame(&reversed);
        for i in 0..3 {
            assert!(
                (rr[2][i] + r[2][i]).abs() < 1e-12,
                "反转角点顺序: e3 = {:?}，期望 = −{:?}",
                rr[2],
                r[2]
            );
        }
        assert!(
            (det3(&rr) - 1.0).abs() < 1e-12,
            "反转角点顺序: det R = {:.16e}，期望仍为 +1（右手系不因绕序反转而变左手）",
            det3(&rr)
        );
    }

    /// **翘曲四边形（一个角点抬起 0.1，边长 1）**：SAP2000 `(u, v, w)` 局部轴。
    ///
    /// 按 ADR-0021 / SAP2000 约定：`w` (`e3`) 取两对角线叉积并归一化；
    /// `v` (`e2`) 由全局 `+Z`（或参考轴）正交投影到垂直于 `w` 的平面内再单位化；
    /// `u = v × w`。因此即使单元翘曲，`(u, v, w)` 仍构成严格正交右手系（`det R = +1`、`u·w = 0`）。
    #[test]
    fn warped_quad_e3_is_unit_and_matches_diagonal_cross() {
        let warped = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.1],
        ];
        let r = frame(&warped);
        assert_unit(r[2], "翘曲四边形 e3");
        let e3_ref = {
            let d = cross3(sub3(warped[2], warped[0]), sub3(warped[3], warped[1]));
            let n = norm3(d);
            [d[0] / n, d[1] / n, d[2] / n]
        };
        for i in 0..3 {
            assert!(
                (r[2][i] - e3_ref[i]).abs() < 1e-12,
                "翘曲四边形: e3 = {:?}，对角线叉积 = {e3_ref:?}",
                r[2]
            );
        }
        assert_unit(r[0], "翘曲四边形 e1");
        assert_unit(r[1], "翘曲四边形 e2");
        assert!(dot3(r[0], r[2]).abs() < 1e-12, "翘曲四边形: u·w 应正交为 0");
        assert!(dot3(r[1], r[2]).abs() < 1e-12, "翘曲四边形: v·w 应正交为 0");
        assert!(dot3(r[0], r[1]).abs() < 1e-12, "翘曲四边形: u·v 应正交为 0");
        assert!(
            (det3(&r) - 1.0).abs() < 1e-12,
            "翘曲四边形: 正交右手系 det R = {:.16e} 应为 +1",
            det3(&r)
        );
    }

    /// 退化四边形：`local_frame` 显式返回 `DegenerateElement`，不是 NaN 轴。
    #[test]
    fn degenerate_quad_local_frame_is_explicit_error() {
        let collinear = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        let u = [0.0f64; 24];
        let dofs: Vec<usize> = (0..24).collect();
        let ctx = ElemCtx {
            coords: &collinear,
            u: &u,
            dof_index: &dofs,
        };
        match shell().local_frame(&ctx) {
            Err(FemError::DegenerateElement(msg)) => {
                assert!(!msg.is_empty(), "退化错误信息为空");
            }
            other => panic!("四点共线应返回 DegenerateElement，实际 {other:?}"),
        }
    }
}
