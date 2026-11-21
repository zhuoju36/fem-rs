//! 空间框架单元（2 节点，每节点 6 自由度：`u, v, w, rx, ry, rz`）。
//!
//! 结构工程中最常用的空间梁柱单元（12 自由度、12×12 局部刚度矩阵）。
//!
//! **局部坐标**：x 轴由节点 1 指向节点 2；y 轴取全局 x–y 平面内与 x 垂直的方向；
//! z 轴由 `ez = ex × ey` 确定（右手系）。
//!
//! **局部自由度顺序**：`[u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]`。
//!
//! **默认行为：Timoshenko（含剪切变形）**。
//!
//! 剪切面积默认取 `A_s = κ·A`（矩形截面 `κ = 5/6`，见 [`SHEAR_FACTOR_RECT`]），
//! 剪切模量 `G = E/(2(1+ν))` 由构造函数的 `nu` 决定（内核**不再**假定 `ν = 0.3`）。
//! 把剪切面积显式设为 `f64::INFINITY`（[`Frame3D::with_euler_bernoulli`]）即退化为
//! Euler–Bernoulli，作为与经典解对拍的开关。
//!
//! **局部刚度矩阵组成**（Timoshenko，`φ = 12·E·I/(G·A_s·L²)`）：
//!
//! * 轴向（`u1, u2`）：`EA/L`
//! * 扭转（`rx1, rx2`）：`GJ/L`，`G = E/(2(1+ν))`
//! * 绕 z 弯曲（`v, rz`）：`EIz/(L³(1+φ_z)) · [12, 6L, -12, 6L; 6L, (4+φ_z)L², -6L, (2-φ_z)L²; …]`，
//!   `φ_z = 12·E·Iz/(G·A_sy·L²)`（横向剪力沿局部 y ⇒ 用 `A_sy`）
//! * 绕 y 弯曲（`w, ry`）：`EIy/(L³(1+φ_y)) · [12, -6L, -12, -6L; -6L, (4+φ_y)L², 6L, (2-φ_y)L²; …]`，
//!   `φ_y = 12·E·Iy/(G·A_sz·L²)`（横向剪力沿局部 z ⇒ 用 `A_sz`）
//!   （`ry` 与 `w` 的符号约定：绕 +y 的转动使梁向 −z 弯曲，故 `6L` 项符号与绕 z 弯曲相反）
//!
//! `φ = 0` 时 `(4+φ, 2-φ) → (4, 2)`、`1/(1+φ) → 1`，即 Euler–Bernoulli 刚度块。
//! 注意 Timoshenko 刚度块的 `1/(1+φ)` 因子不可省：缺了它悬臂端部挠度会算成
//! `PL³(4+φ)/(12EI(1+φ))`，而正确解是 `PL³(4+φ)/(12EI) = PL³/3EI + PL/(κGA)`。
//!
//! # 惯性积 `Iyz`（斜交截面 / 非主轴弯曲）
//!
//! ## 定义（全内核唯一的符号约定）
//!
//! 取局部截面坐标 `(y, z)`，`x` 沿杆轴：
//!
//! ```text
//!   Iy = ∫_A z² dA,    Iz = ∫_A y² dA,    Iyz = +∫_A y·z dA
//! ```
//!
//! **本内核统一取 `Iyz = +∫_A y·z dA`**（既不是 `−∫y z dA`，也不是
//! `∫|y z| dA` 之类的变体）。`Iyz` 的**符号**完全由这一条定义、加上局部轴的
//! 右手系决定；下面给出"从定义到矩阵元素"的完整推导，
//! 任何一步翻转都会让斜交梁的耦合方向反号（结果仍然"像模像样"，只是错的）。
//!
//! ## 从定义到矩阵元素
//!
//! 1. **截面运动学**（局部右手系，`θ_y / θ_z` 为绕 `+y / +z` 的转角）：
//!    截面上一点 `(y, z)` 的轴向位移
//!
//!    ```text
//!      u_x(x,y,z) = u(x) + θ_y·z − θ_z·y
//!    ```
//!
//!    （`θ_z × (0,y,z)` 给出 `−θ_z·y`，`θ_y × (0,y,z)` 给出 `+θ_y·z`），
//!    故 `ε_x = u' + θ_y'·z − θ_z'·y`。
//!
//! 2. **应变能**（截面形心在原点 ⇒ `∫y dA = ∫z dA = 0`，轴力与弯曲不耦合）：
//!
//!    ```text
//!      U = ½∫_0^L E·∫_A ε_x² dA dx
//!        = ½∫_0^L E·[ Iy·θ_y'² − 2·Iyz·θ_y'θ_z' + Iz·θ_z'² ] dx
//!    ```
//!
//! 3. **换到本内核的"标准转角"** `ψ_y := −θ_y`、`ψ_z := θ_z`
//!    （Euler–Bernoulli 下即 `ψ_y = w'`、`ψ_z = v'`，与既有弯曲块的
//!    `flipped` 符号约定一致，见 [`Frame3D::add_bending_block`]）：
//!
//!    ```text
//!      U = ½∫_0^L [ ψ_y' ψ_z' ]·E·[ Iy   Iyz ]·[ ψ_y' ] dx
//!                                  [ Iyz  Iz  ]  [ ψ_z' ]
//!    ```
//!
//!    即**弯矩–曲率关系**（记 `κ_y := ψ_y' = −θ_y'`、`κ_z := ψ_z' = θ_z'`，
//!    截面弯矩 `M_y := −f_ry = ∫σ_x·z dA`、`M_z := +f_rz = −∫σ_x·y dA`）：
//!
//!    ```text
//!      [ M_y ]     [ Iy   Iyz ] [ κ_y ]
//!      [ M_z ] = E·[ Iyz  Iz  ] [ κ_z ]
//!    ```
//!
//!    **耦合项 `+E·Iyz` 正是定义 `Iyz = +∫y z dA` 的直接结果**：
//!    `∂U/∂ψ_y' = E·(Iy·ψ_y' + Iyz·ψ_z')`、
//!    `∂U/∂ψ_z' = E·(Iyz·ψ_y' + Iz·ψ_z')`。
//!    若把定义改成 `−∫y z dA`，两个耦合项**同时**变号 ——
//!    这等价于把 `ψ_z` 反号，也就是把**另一个弯曲平面**的转角定义反了；
//!    同一份 `Iy, Iz, Iyz` 数据配错定义，得到的正是**镜像的耦合方向**。
//!
//! 4. **12 自由度离散**：把上式代回 `(v, rz)`（绕 z 弯曲）与 `(w, ry)`（绕 y 弯曲）
//!    两个平面对，`Iyz` 只出现在这两个平面**之间**。注意 `ry` 与 `ψ_y = −θ_y`
//!    差一个符号，所以 `(ry, w)` 相关元素相对 `(rz, v)` 元素还要乘 `−1`：
//!    实现里用 `SGN = [1, −1, 1, 1, 1, −1, 1, 1]` 一次做掉，避免逐元素手写符号。
//!
//! ## 耦合下的 Timoshenko `φ`：推导与理由
//!
//! 耦合后**不能**"每个平面各取一个 `φ` 再拼起来"：`φ = 12EI/(G·A_s L²)` 里的
//! `EI` 在耦合后不再是对角量，而 `s = G·A_s·γ` 仍按方向独立。本实现直接取
//! **精确解形式的单元刚度**（对端部集中荷载精确），推导如下。
//!
//! 记 `ψ = (ψ_y, ψ_z)`、`d = (v, w)`、`γ = (v' − ψ_z, w' − ψ_y)`，
//!
//! ```text
//!   C = E·[ Iy   Iyz ]  （对称正定，要求 Iy·Iz > Iyz²）
//!          [ Iyz  Iz  ]
//!   S = diag(G·A_sy, G·A_sz)        （A_sy 承担 v 向剪力 ⇒ 绕 z 弯曲，与原实现同口径）
//!   U = ½∫[ ψ'ᵀ·C·ψ' + γᵀ·S·γ ] dx
//! ```
//!
//! 平衡给出 `s = S·γ = const`、`m' = −s`（`m = C·ψ'`），故 `m` 沿 `x` 线性、
//! `ψ` 二次、`d` 三次 —— 这与经典 Timoshenko 单元（`v` 三次 + `ψ` 二次）的
//! **精确解空间完全相同**，因此以两端 8 个节点值为参数解出的刚度就是精确刚度。
//!
//! 实现上把两个平面写进同一套 2×2 记号（令 `ψ′ = (ψ_z, ψ_y)`，使
//! `d' = ψ′ + S⁻¹s` 不带置换矩阵，`C′ = E·[[Iz, Iyz],[Iyz, Iy]]`），记
//!
//! ```text
//!   H = (L³/12)·C′⁻¹ + L·S⁻¹          （**对称**）
//!   Δψ′ = ψ′₂ − ψ′₁,   Δd = d₂ − d₁,   B = Δd − L·ψ′₁
//!   s   = H⁻¹·(B − ½L·Δψ′)
//!   m₀  = C′·Δψ′/L + ½L·s ,   m_L = C′·Δψ′/L − ½L·s
//!   f₁  = −[m₀; s],   f₂ = [m_L; s]
//! ```
//!
//! `Iyz = 0` 时 `H` 退化为 `diag(L³/(12EIz) + L/(G·A_sy), L³/(12EIy) + L/(G·A_sz))`，
//! 上式**逐项还原**成经典 `φ` 修正块（测试
//! `coupled_block_reduces_to_classic_phi_block` 严格比较全部 64 个元素）；
//! 纯弯（`s = 0`）时严格给出 `m = C·ψ'`，即上面的 2×2 弯矩–曲率关系。
//!
//! **为什么不用"把两个 `φ` 取平均/只作用在对角"的近似**：那样在 `Iyz ≠ 0` 时
//! 既不保证对称，也不满足纯弯退化 —— 纯弯下会给出偏差 `O(Iyz²/(Iy·Iz))` 的伪刚度，
//! 而纯弯恰恰是斜交梁最常被使用的状态。精确解形式在 `Iyz → 0` 时连续退化为
//! 既有实现（`Iyz == 0` 走独立分支 ⇒ 与旧实现**逐位**一致，见字段 `iyz` 的文档）。
//!
//! **显式说明的歧义点**：`A_sy / A_sz` 是标量近似，真实截面的剪切修正系数并不随
//! 轴旋转（它本身是方向相关的近似量）。本实现在**调用方给定的局部 y/z 方向**上
//! 直接使用 `A_sy / A_sz`，不对它们做任何旋转；若调用方按主惯性轴给剪切面积，
//! 请同时按同一组轴给 `Iy / Iz / Iyz`。对矩形截面（`A_sy = A_sz = κA`）两者无差别，
//! 旋转矩形的验收测试即覆盖这一情形。
//!
//! ## 几何刚度（P-Δ）与 `Iyz`：**无关**（不是"未实现"，而是本来就不含）
//!
//! 几何刚度来自轴力 `N = ∫σ_x dA` 通过横向挠曲斜率做的二阶功：
//!
//! ```text
//!   Π₂ = ½∫N·[ (v')² + (w')² ] dx
//! ```
//!
//! 该式**对 `v / w` 对角**，且**不含 `Iy / Iz / Iyz`**（轴力是截面积分，
//! 不是惯性矩）。因此 `Iyz ≠ 0` 时几何刚度矩阵与 `Iyz = 0` 时**完全相同**，
//! 不存在需要补的耦合项 —— 补一个反而是错的。测试
//! `geometric_stiffness_is_independent_of_iyz` 对此给出逐位证据。
//!
//! ## 零值与逐位一致
//!
//! `Iyz == +0.0`（缺省）走**独立分支**：完全不经过新增的 2×2 运算，因此与改造前的
//! 实现**逐位一致**（`assert_eq!` 级别：`zero_iyz_is_bit_identical_to_legacy`、
//! `iyz_zero_at_beta_0_and_90_is_bit_identical`）。
//!
//! ## 零值与逐位一致
//!
//! **独立分支**：完全不经过新增的 2×2 / 刚臂运算，因此与改造前的实现
//! **逐位一致**（`assert_eq!` 级别的测试：`zero_iyz_is_bit_identical_to_legacy`、

use super::condense::condense;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, transpose};

/// 空间框架端部释放。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Releases3D {
    /// 释放轴向
    pub axial: bool,
    /// 释放扭转
    pub torsion: bool,
    /// 释放绕 y 轴的弯矩（对应 `ry`）
    pub bend_y: bool,
    /// 释放绕 z 轴的弯矩（对应 `rz`）
    pub bend_z: bool,
}

impl Releases3D {
    /// 固结端。
    pub fn fixed() -> Self {
        Self::default()
    }
    /// 铰接端（释放绕 y、绕 z 的弯矩；轴力与扭矩仍传递 —— 即"球铰"）。
    pub fn hinge() -> Self {
        Self {
            axial: false,
            torsion: false,
            bend_y: true,
            bend_z: true,
        }
    }
    /// 销轴端（释放轴向、两向弯矩与扭转）。
    pub fn pin() -> Self {
        Self {
            axial: true,
            torsion: true,
            bend_y: true,
            bend_z: true,
        }
    }
}

/// 矩形截面的剪切修正系数 `κ = 5/6`。
///
/// 剪切面积默认取 `A_s = κ·A`。非矩形截面（工字钢、圆管等）由调用方用
/// [`Frame3D::with_shear_areas`] / [`Frame3D::with_shear`] 显式给出 `A_s`。
pub const SHEAR_FACTOR_RECT: f64 = 5.0 / 6.0;

/// 对称 2×2 矩阵求逆（行主序 `[m00, m01, m10, m11]`，要求 `m01 == m10`）。
///
/// 只用于耦合弯曲的 `C′`、`H`（两者解析对称）：返回的逆矩阵**严格对称**
/// （`[m01]` 与 `[m10]` 写同一个表达式），因此 8×8 弯曲块严格对称。
fn inv2(m: [f64; 4]) -> [f64; 4] {
    let det = m[0] * m[3] - m[1] * m[1];
    if det == 0.0 {
        // 调用方已在 `check_iyz` 拒绝非正定截面；这里只防 0 除（结果不会更坏）
        return [0.0; 4];
    }
    let inv = 1.0 / det;
    let off = -m[1] * inv;
    [m[3] * inv, off, off, m[0] * inv]
}

/// 空间框架单元。
#[derive(Debug, Clone)]
pub struct Frame3D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 泊松比 `ν`：`G = E/(2(1+ν))`，同时用于**扭转**刚度 `GJ` 与**剪切**刚度 `G·A_s`
    pub nu: f64,
    /// 截面面积
    pub a: f64,
    /// 绕 y 轴的惯性矩（用于绕 y 弯曲）
    pub iy: f64,
    /// 绕 z 轴的惯性矩（用于绕 z 弯曲）
    pub iz: f64,
    /// 扭转常数
    pub j: f64,
    /// **惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标；缺省 `0` = 主惯性轴）。
    ///
    /// 符号约定见模块文档"惯性积 `Iyz`"一节：正的 `Iyz` 使
    /// `[M_y; M_z] = E·[[Iy, Iyz],[Iyz, Iz]]·[κ_y; κ_z]` 的**耦合项为正**，
    /// 其中 `κ_y = −θ_y'`、`κ_z = θ_z'`。
    ///
    /// * `Iyz == +0.0`（缺省）：**完全走改造前的代码路径**，与旧实现逐位一致；
    /// * `Iyz ≠ 0`：弯曲用耦合的 2×2 刚度（`C = E·[[Iy,Iyz],[Iyz,Iz]]`）+ 精确解形式的
    ///   Timoshenko `φ`（见模块文档）；
    /// * 物理上必须 `Iy·Iz − Iyz² > 0`（否则截面惯性矩矩阵非正定）——
    ///   违反时求解入口返回 [`FemError::Invalid`]，不给出可疑数值。
    ///
    /// 几何刚度（P-Δ）与 `Iyz` **无关**：它只含轴力与横向斜率，不含惯性矩。
    pub iyz: f64,
    /// 局部 y 向剪切面积 `A_sy`：承担局部 y 向剪力，用于**绕 z** 弯曲；默认 `κ·A`
    pub as_y: f64,
    /// 局部 z 向剪切面积 `A_sz`：承担局部 z 向剪力，用于**绕 y** 弯曲；默认 `κ·A`
    pub as_z: f64,
    /// 剪切模量显式覆盖；`None` → `E/(2(1+ν))`
    pub g_override: Option<f64>,
    /// 两端释放
    pub releases: [Releases3D; 2],
    /// 局部 y 方向均布荷载（力/长度）
    pub udl_y: Option<f64>,
    /// 局部 z 方向均布荷载（力/长度）
    pub udl_z: Option<f64>,
    /// 材料密度（kg/m³）
    pub density: f64,
    /// **最近一次自重装配**装入的一致节点荷载（全局分量，长度 12；空 = 无自重）。
    ///
    /// 装配层把 [`Element::self_weight`] 的返回值当作**真实外力**累加进 `f_applied`，
    /// 因此单元内力 `f_int = K·u` 里**不含**这份分布自重的贡献。端力恢复
    /// （[`Element::local_end_forces`]）必须把它扣掉才是物理端力 ——
    /// 否则根部/跨中弯矩会按 `~1/n²`（`n` = 单元数）偏小，粗网格上偏不安全。
    ///
    /// 生命周期：`equivalent_nodal_loads()`（装配每个单元的第一步）清零，
    /// `self_weight()` 重新装入 —— 所以换工况（包括 `gravity = 0`）重新装配后
    /// 不会残留上一个工况的自重。
    self_weight_applied: std::cell::RefCell<Vec<f64>>,
}

impl Frame3D {
    /// 固结端空间框架单元，**默认 Timoshenko**。
    ///
    /// 默认 `A_s = κ·A`（矩形截面 `κ = 5/6`），`G = E/(2(1+ν))`。
    /// `nu` **必须由调用方给出** —— 内核不再把 `ν` 写死成 0.3；
    /// `G(ν)` 同时进入扭转刚度 `GJ` 与剪切刚度 `G·A_s`。
    ///
    /// 需要 Euler–Bernoulli 时链式调用 [`Self::with_euler_bernoulli`]；
    /// 需要非矩形截面的剪切面积时用 [`Self::with_shear_areas`]。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
    ) -> Self {
        let as_ = SHEAR_FACTOR_RECT * a;
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            a,
            iy,
            iz,
            j,
            iyz: 0.0,
            as_y: as_,
            as_z: as_,
            g_override: None,
            releases: [Releases3D::fixed(), Releases3D::fixed()],
            udl_y: None,
            udl_z: None,
            density: 0.0,
            self_weight_applied: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// 设置**惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标）。
    ///
    /// 符号约定与推导见模块文档"惯性积 `Iyz`"一节；`Iyz` 缺省为 `0`
    /// （主惯性轴，弯曲两向解耦）。要求 `Iy·Iz > Iyz²`，否则截面惯性矩矩阵
    /// 非正定，求解会显式报错。
    ///
    /// 单位：长度⁴（与 `Iy / Iz` 相同）。
    pub fn with_iyz(mut self, iyz: f64) -> Self {
        self.iyz = iyz;
        self
    }

    /// 设置端部释放。
    pub fn with_releases(mut self, r1: Releases3D, r2: Releases3D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 显式给出剪切模量与两个方向的剪切面积（覆盖默认的 `G(ν)` 与 `κ·A`）。
    ///
    /// `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    /// 传 `f64::INFINITY` 即忽略该方向的剪切变形（Euler–Bernoulli）。
    pub fn with_shear(mut self, g: f64, as_y: f64, as_z: f64) -> Self {
        self.g_override = Some(g);
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖两个方向的剪切面积；`G` 仍由 `ν` 计算。
    ///
    /// `as_y` 用于**绕 z** 弯曲，`as_z` 用于**绕 y** 弯曲；
    /// `f64::INFINITY` → 该方向退化为 Euler–Bernoulli。
    pub fn with_shear_areas(mut self, as_y: f64, as_z: f64) -> Self {
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖剪切模量 `G`；剪切面积保持当前值（默认 `κ·A`）。
    pub fn with_shear_modulus(mut self, g: f64) -> Self {
        self.g_override = Some(g);
        self
    }

    /// 覆盖泊松比 `ν`（同时改变 `G`、扭转刚度与剪切刚度）。
    pub fn with_nu(mut self, nu: f64) -> Self {
        self.nu = nu;
        self
    }

    /// 退化为 Euler–Bernoulli（两个方向都令 `A_s = ∞` ⇒ `φ = 0`）。
    ///
    /// 用于与经典梁理论对拍：此时刚度块与忽略剪切变形的旧实现完全一致。
    pub fn with_euler_bernoulli(mut self) -> Self {
        self.as_y = f64::INFINITY;
        self.as_z = f64::INFINITY;
        self
    }

    /// 剪切模量 `G = E/(2(1+ν))`（或显式覆盖值）。
    ///
    /// 扭转刚度 `GJ/L` 与剪切参数 `φ` 都用它。内核**不**提供缺省 `ν`：
    /// `ν` 由 [`Frame3D::new`] 的 `nu` 参数给出。
    pub fn shear_modulus(&self) -> f64 {
        match self.g_override {
            Some(g) => g,
            None => self.e / (2.0 * (1.0 + self.nu)),
        }
    }

    pub fn with_udl(mut self, wy: f64, wz: f64) -> Self {
        self.udl_y = Some(wy);
        self.udl_z = Some(wz);
        self
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 单元长度。
    pub fn length(&self, ctx: &ElemCtx) -> Result<f64> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
                self.id
            )));
        }
        Ok(l)
    }

    /// 被释放的局部自由度索引。
    fn released_local_dofs(&self) -> Vec<usize> {
        let mut v = Vec::new();
        if self.releases[0].axial {
            v.push(0);
        }
        if self.releases[0].torsion {
            v.push(3);
        }
        if self.releases[0].bend_y {
            v.push(4);
        }
        if self.releases[0].bend_z {
            v.push(5);
        }
        if self.releases[1].axial {
            v.push(6);
        }
        if self.releases[1].torsion {
            v.push(9);
        }
        if self.releases[1].bend_y {
            v.push(10);
        }
        if self.releases[1].bend_z {
            v.push(11);
        }
        v
    }

    /// 局部刚度矩阵（12×12，含凝聚结果）。
    fn local_stiffness(&self, l: f64) -> Vec<f64> {
        let n = 12;
        let mut k = vec![0.0; n * n];
        // 轴向：[EA/L, -EA/L; -EA/L, EA/L]
        let ea_l = self.e * self.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 6, -ea_l),
            (6, 0, -ea_l),
            (6, 6, ea_l),
        ] {
            k[i * n + j] += v;
        }
        // 扭转：[GJ/L, -GJ/L; -GJ/L, GJ/L]，G = E/(2(1+ν))
        let gj_l = self.j * self.shear_modulus() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }

        // ⚠️ `Iyz == 0.0` 必须**逐位**与改造前的实现一致（硬要求）。
        // 这里用独立分支而不是"令 Iyz = 0 走通用公式"：通用公式里的 2×2 求逆
        // 会引入与旧代码不同的浮点运算顺序，导致最后一位不同。
        // `-0.0 == 0.0` 在 IEEE 比较里为真，故 `−0.0` 也走这条分支。
        if self.iyz != 0.0 {
            self.add_coupled_bending_block(&mut k, l);
            return k;
        }
        // ↓↓↓ 以下为改造前的原始路径，不得修改（零值回归的基线）↓↓↓
        // Timoshenko 剪切参数。`A_s = ∞` → φ = 0 → Euler–Bernoulli。
        // 绕 z 弯曲的横向剪力沿局部 y，用 A_sy；绕 y 弯曲的横向剪力沿局部 z，用 A_sz。
        let g = self.shear_modulus();
        let phi_z = Self::phi(self.e, self.iz, g, self.as_y, l);
        let phi_y = Self::phi(self.e, self.iy, g, self.as_z, l);
        // 绕 z 弯曲：v(1,7) 与 rz(5,11)
        self.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], self.iz, phi_z, false);
        // 绕 y 弯曲：w(2,8) 与 ry(4,10)
        self.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], self.iy, phi_y, true);
        k
    }

    /// 截面惯性矩矩阵是否正定：`Iy·Iz > Iyz²`。
    ///
    /// 违反时 2×2 弯曲刚度矩阵非正定（耦合方向会给出负特征值），
    /// 求解会发散或给出无意义的位移 —— 这里**显式拒绝**，不给可疑数值。
    fn check_iyz(&self) -> Result<()> {
        if self.iyz != 0.0 && self.iy * self.iz <= self.iyz * self.iyz {
            return Err(FemError::Invalid(format!(
                "frame3d {}: 惯性积 Iyz={} 违反截面惯性矩矩阵正定条件 \
                 Iy·Iz > Iyz²（Iy={}, Iz={}）；Iyz 的定义是 +∫y·z dA，\
                 请检查符号与主惯性轴旋转公式",
                self.id, self.iyz, self.iy, self.iz
            )));
        }
        Ok(())
    }

    /// **耦合弯曲子块**（`Iyz ≠ 0`）：两个弯曲平面之间的 8×8 精确刚度。
    ///
    /// 推导见模块文档"耦合下的 Timoshenko `φ`"。要点：
    ///
    /// * 自由度按 `[ψ′₁, d₁, ψ′₂, d₂]` 排列，`ψ′ = (ψ_z, ψ_y) = (rz, −ry)`、
    ///   `d = (v, w)`；这样 `d' = ψ′ + S⁻¹s` 里不出现置换矩阵，且所有 2×2
    ///   矩阵（`C′`、`H`、`H⁻¹`）都是**对称**的 ⇒ 8×8 严格对称；
    /// * `H = (L³/12)·C′⁻¹ + L·S⁻¹`（`Iyz = 0` 时即经典 `φ` 的
    ///   `L³(1+φ)/(12EI)`），`s = H⁻¹(Δd − L·ψ′₁ − ½L·Δψ′)`；
    /// * `A_sy` 进 `S` 的第 0 分量（v 向剪力 ⇒ 绕 z 弯曲），`A_sz` 进第 1 分量，
    ///   与 [`Self::add_bending_block`] 的配对完全一致；`A_s = ∞ ⇒ 1/A_s = 0`，
    ///   自动退化为 Euler–Bernoulli（无需额外分支）。
    fn add_coupled_bending_block(&self, k: &mut [f64], l: f64) {
        let n = 12;
        // 12 自由度下标：block0 = ψ′₁ = (rz1, ry1)、block1 = d₁ = (v1, w1)、
        //                    block2 = ψ′₂ = (rz2, ry2)、block3 = d₂ = (v2, w2)
        const IDX: [usize; 8] = [5, 4, 1, 2, 11, 10, 7, 8];
        // ψ′_y = ψ_y = −θ_y = −ry ⇒ 第 1、5 个分量反号（K 用 s_a·s_b，
        // 端力用 s_a，两者一致）。
        const SGN: [f64; 8] = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];

        // C′ = E·[[Iz, Iyz], [Iyz, Iy]]（ψ′ 基下的弯曲刚度，对称正定）
        let cp = [
            self.e * self.iz,
            self.e * self.iyz,
            self.e * self.iyz,
            self.e * self.iy,
        ];
        let cpi = inv2(cp);
        // S⁻¹ = diag(1/(G·A_sy), 1/(G·A_sz))；A_s = ∞ ⇒ 0（Euler–Bernoulli）
        let g = self.shear_modulus();
        let si = [
            1.0 / (g * self.as_y),
            0.0,
            0.0,
            1.0 / (g * self.as_z),
        ];
        // H = (L³/12)·C′⁻¹ + L·S⁻¹（对称）
        let c1 = l * l * l / 12.0;
        let h = [
            c1 * cpi[0] + l * si[0],
            c1 * cpi[1],
            c1 * cpi[1],
            c1 * cpi[3] + l * si[3],
        ];
        let hi = inv2(h);
        // Cn′ = C′/L
        let cn = [cp[0] / l, cp[1] / l, cp[1] / l, cp[3] / l];
        // W = (L²/4)·H⁻¹ ,  V = (L/2)·H⁻¹
        let wq = l * l / 4.0;
        let w = [wq * hi[0], wq * hi[1], wq * hi[1], wq * hi[3]];
        let v = [l / 2.0 * hi[0], l / 2.0 * hi[1], l / 2.0 * hi[1], l / 2.0 * hi[3]];
        let sum_cn_w = [
            cn[0] + w[0],
            cn[1] + w[1],
            cn[1] + w[1],
            cn[3] + w[3],
        ];
        let neg_cn_w = [
            -cn[0] + w[0],
            -cn[1] + w[1],
            -cn[1] + w[1],
            -cn[3] + w[3],
        ];
        let neg_v = [-v[0], -v[1], -v[1], -v[3]];
        let neg_hi = [-hi[0], -hi[1], -hi[1], -hi[3]];
        // 4×4 块结构（每块 2×2）。对称位置**复用同一个数组** ⇒ 严格对称。
        let blk = [
            [sum_cn_w, v, neg_cn_w, neg_v],
            [v, hi, v, neg_hi],
            [neg_cn_w, v, sum_cn_w, neg_v],
            [neg_v, neg_hi, neg_v, hi],
        ];
        for (bi, blk_i) in blk.iter().enumerate() {
            for (bj, m) in blk_i.iter().enumerate() {
                for a in 0..2 {
                    let ia = IDX[2 * bi + a];
                    for b in 0..2 {
                        let ib = IDX[2 * bj + b];
                        k[ia * n + ib] += SGN[2 * bi + a] * SGN[2 * bj + b] * m[a * 2 + b];
                    }
                }
            }
        }
    }

    /// Timoshenko 剪切参数 `φ = 12·E·I/(G·A_s·L²)`。
    ///
    /// `A_s = f64::INFINITY`（对拍开关）→ `φ = 0`，弯曲块退化为 Euler–Bernoulli。
    fn phi(e: f64, i: f64, g: f64, as_: f64, l: f64) -> f64 {
        if as_.is_finite() {
            12.0 * e * i / (g * as_ * l * l)
        } else {
            0.0
        }
    }

    /// 追加一个 4×4 弯曲子块。
    ///
    /// `flipped = true`（绕 y 弯曲）时转角分量的符号取反（`ry` 与 `w` 的右手系约定）。
    fn add_bending_block(
        &self,
        k: &mut [f64],
        l: f64,
        idx: &[usize; 4],
        inertia: f64,
        phi: f64,
        flipped: bool,
    ) {
        let n = 12;
        let s = if flipped { -1.0 } else { 1.0 };
        // Timoshenko：EI/(L³(1+φ))；φ = 0 时即 Euler–Bernoulli 的 EI/L³。
        let scale = self.e * inertia / (l * l * l * (1.0 + phi));
        // 局部 4×4。**只有耦合"平动–转动"的 6L 项随绕 y / 绕 z 改变符号**；
        // 转动–转动的 (4+φ)L² / (2-φ)L² 项在两种弯曲中都是 **正号**（曾经误跟着翻符号，
        // 导致刚度矩阵非正定：最小特征值 -6.9e8，迭代法直接 breakdown）。
        // φ 只进入转动–转动项与 1/(1+φ) 因子，不进入 6L 项的符号。
        let bb = [
            [12.0, s * 6.0 * l, -12.0, s * 6.0 * l],
            [s * 6.0 * l, (4.0 + phi) * l * l, -s * 6.0 * l, (2.0 - phi) * l * l],
            [-12.0, -s * 6.0 * l, 12.0, -s * 6.0 * l],
            [s * 6.0 * l, (2.0 - phi) * l * l, -s * 6.0 * l, (4.0 + phi) * l * l],
        ];
        for (a, &ia) in idx.iter().enumerate() {
            for (b, &ib) in idx.iter().enumerate() {
                k[ia * n + ib] += scale * bb[a][b];
            }
        }
    }

    /// 全局变换矩阵 T（12×12，块对角 4 个 3×3）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 12]; 12]> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
                self.id
            )));
        }
        let ex = [dx / l, dy / l, dz / l];
        let h = (dx * dx + dy * dy).sqrt();
        let ey = if h > 1e-12 {
            [-dy / h, dx / h, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        // ez = ex × ey
        let ez = [
            ex[1] * ey[2] - ex[2] * ey[1],
            ex[2] * ey[0] - ex[0] * ey[2],
            ex[0] * ey[1] - ex[1] * ey[0],
        ];
        // R 的行 = ex, ey, ez（v_local = R·v_global）
        let r = [
            [ex[0], ex[1], ex[2]],
            [ey[0], ey[1], ey[2]],
            [ez[0], ez[1], ez[2]],
        ];
        let mut t = [[0.0f64; 12]; 12];
        for b in 0..4 {
            for i in 0..3 {
                for j in 0..3 {
                    t[b * 3 + i][b * 3 + j] = r[i][j];
                }
            }
        }
        Ok(t)
    }

    /// **局部一致节点荷载**（12 分量）：三个局部方向的均布线荷载 `qx / qy / qz`。
    ///
    /// 与经典梁单元的一致节点荷载同口径（Hermite 形函数积分）：
    ///
    /// * 轴向均布 `qx`：两端各 `qx·L/2`（无端弯矩）；
    /// * 局部 y 向均布 `qy`：剪力 `qy·L/2` + 端弯矩 `±qy·L²/12`；
    /// * 局部 z 向均布 `qz`：剪力 `qz·L/2` + 端弯矩 `∓qz·L²/12`
    ///   （`ry` 与 `w` 的右手系约定：`θ = −ry`，故 `f_ry = −f_θ`）。
    ///
    /// 一致荷载与"半半集中"的差别正在于端弯矩项：少了它，杆件根部/跨中的弯矩
    /// 会按 `~1/n²` 偏小（`n` = 单元数），重力工况的承载力验算偏不安全。
    fn local_consistent_load(qx: f64, qy: f64, qz: f64, l: f64) -> [f64; 12] {
        let mut f = [0.0; 12];
        // 轴向：均布轴力只产生两端 qx·L/2
        f[0] = qx * l / 2.0;
        f[6] = qx * l / 2.0;
        // 局部 y（绕 z 弯曲）
        f[1] = qy * l / 2.0;
        f[5] = qy * l * l / 12.0;
        f[7] = qy * l / 2.0;
        f[11] = -qy * l * l / 12.0;
        // 局部 z（绕 y 弯曲）
        f[2] = qz * l / 2.0;
        f[4] = -qz * l * l / 12.0;
        f[8] = qz * l / 2.0;
        f[10] = qz * l * l / 12.0;
        f
    }

    /// 局部均布荷载的等效节点荷载（12 个分量）。
    fn local_equivalent_load(&self, l: f64) -> Vec<f64> {
        // `udl_*` 为 `None` 时对应方向无荷载（取 0 与原先"不写该分量"等价）
        Self::local_consistent_load(0.0, self.udl_y.unwrap_or(0.0), self.udl_z.unwrap_or(0.0), l)
            .to_vec()
    }

    /// 自重的一致节点荷载（局部坐标，12 分量）。
    ///
    /// 自重是**沿全局 −z 的体荷载**（单位长度力 `w = ρ·A·g`）。对斜杆/竖杆，它同时有
    /// 局部 x（轴向）与局部 y/z（横向）分量：把全局重力矢量投影到局部坐标轴即可。
    fn local_self_weight(&self, ctx: &ElemCtx, t: &[[f64; 12]; 12], g: f64) -> Result<Vec<f64>> {
        let l = self.length(ctx)?;
        // 单位长度自重（沿全局 −z）：w = ρ·A·g
        let w = self.density * self.a * g;
        // T 的每节点 3×3 块的行即局部坐标轴（ex, ey, ez）。
        // q_axis = w·(axis · (0,0,−1)) = −w·axis_z
        let qx = -w * t[0][2];
        let qy = -w * t[1][2];
        let qz = -w * t[2][2];
        Ok(Self::local_consistent_load(qx, qy, qz, l).to_vec())
    }
}

impl Element for Frame3D {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let k_local = self.local_stiffness(l);
        let f_local = self.local_equivalent_load(l);

        let released = self.released_local_dofs();
        let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released)?;
        let m = kept.len();
        let mut k_full = vec![0.0; 144];
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 12 + kj] = k_cond[i * m + j];
            }
        }

        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
        let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);

        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // ⚠️ 关键：`ctx.local_u()` 取回的是**全局分量**（元素自由度顺序），
        // 必须与**全局刚度矩阵** k_global 配对使用；
        // 若改用局部刚度 k_full 直接乘全局位移，非轴对齐构件的内力会全错，
        // 而位移仍然正确 —— 这类 bug 只在反力上暴露，极难察觉。
        let f_equiv_global = mat_mul(&t_t, 12, 12, &f_full, 1);
        let u_global = ctx.local_u();
        let mut f_int = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += k_global[i * 12 + j] * u_global[j];
            }
            f_int[i] = s - f_equiv_global[i];
        }

        Ok((k_global, f_int))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 装配每单元的第一步：清掉上一个工况残留的自重一致荷载
        //（`gravity = 0` 时 `self_weight` 不会被调用，这里清不掉就会污染端力恢复）。
        self.self_weight_applied.borrow_mut().clear();
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let f_local = self.local_equivalent_load(l);
        let released = self.released_local_dofs();
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = fc[i];
        }
        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        Ok(mat_mul(&t_t, 12, 12, &f_full, 1))
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        // 端力与位移用同一个 T 变换：f_local = T · f_global（T 正交）。
        // 被释放自由度的行/列在内力向量中已经为 0，变换后仍为 0。
        //
        // 自重是**分布荷载**：装配层把它的等效节点荷载当作外力加进了 `f_applied`，
        // 所以 `f_int = K·u` 里不含这份自重的弯曲贡献。恢复物理端力
        // `f_phys = K·u − f_selfweight` 必须扣掉它 —— 否则固定端/跨中弯矩会按
        // `~1/n²` 偏小（见字段 `self_weight_applied` 的文档）。
        let t = self.transform(ctx)?;
        let sw = self.self_weight_applied.borrow();
        let n_sw = if sw.len() == 12 { 12 } else { 0 };
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                let fj = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.check_iyz()?;
        // 标准 3D 梁柱几何刚度（P-Δ）：轴力 N 在两个弯曲平面内改变横向刚度。
        // 局部自由度：u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2
        //
        // **与 `Iyz` 无关**（见模块文档"几何刚度（P-Δ）与 Iyz：无关"）：
        // 二阶功 `½∫N[(v')²+(w')²]dx` 对 v/w 对角，且**不含** Iy/Iz/Iyz ——
        // 轴力是截面积分、不是惯性矩。所以 Iyz≠0 时**不需要补耦合项**
        // （补反而是错的），也**不需要拒绝**：矩阵本来就与 Iyz 无关。
        const K1: [[f64; 4]; 4] = [
            [36.0, 3.0, -36.0, 3.0],
            [3.0, 4.0, -3.0, -1.0],
            [-36.0, -3.0, 36.0, -3.0],
            [3.0, -1.0, -3.0, 4.0],
        ];
        const K2: [[f64; 4]; 4] = [
            [36.0, -3.0, -36.0, -3.0],
            [-3.0, 4.0, 3.0, -1.0],
            [-36.0, 3.0, 36.0, 3.0],
            [-3.0, -1.0, 3.0, 4.0],
        ];
        let t = self.transform(ctx)?;
        let u_global = ctx.local_u();
        let mut ul = [0.0f64; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u_global[j];
            }
            ul[i] = s;
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2))
            .sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} 长度为零",
                self.id
            )));
        }
        let force = self.e * self.a * (ul[6] - ul[0]) / l;
        let f = force / (30.0 * l);
        let idx1 = [1usize, 5, 7, 11]; // xz 平面：v, θz
        let idx2 = [2usize, 4, 8, 10]; // xy 平面：w, θy
        let mut kl = [[0.0f64; 12]; 12];
        for a in 0..4 {
            for b in 0..4 {
                let pow_a = if a % 2 == 1 { 1 } else { 0 };
                let pow_b = if b % 2 == 1 { 1 } else { 0 };
                let mut lp = 1.0f64;
                for _ in 0..(pow_a + pow_b) {
                    lp *= l;
                }
                kl[idx1[a]][idx1[b]] = f * K1[a][b] * lp;
                kl[idx2[a]][idx2[b]] = f * K2[a][b] * lp;
            }
        }
        let mut kg = vec![0.0f64; 144];
        for a in 0..12 {
            for b in 0..12 {
                let mut s = 0.0;
                for c in 0..12 {
                    for d in 0..12 {
                        s += t[c][a] * kl[c][d] * t[d][b];
                    }
                }
                kg[a * 12 + b] = s;
            }
        }
        Ok(kg)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 || g == 0.0 {
            self.self_weight_applied.borrow_mut().clear();
            return Ok(f);
        }
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let f_local = self.local_self_weight(ctx, &t, g)?;
        // 端部释放：与局部均布荷载同一口径（静力凝聚，释放端弯矩为 0）
        let released = self.released_local_dofs();
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_cond = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        // 局部 → 全局：f_global = Tᵀ · f_local（与 equivalent_nodal_loads 同口径）
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_global = mat_mul(&t_t, 12, 12, &f_cond, 1);
        // 记下这份一致荷载：端力恢复要从 `K·u` 里扣掉它（见字段文档）
        *self.self_weight_applied.borrow_mut() = f_global.clone();
        Ok(f_global)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let l = self.length(ctx)?;
        let half = 0.5 * self.density * self.a * l;
        // 平动自由度为分量 0/1/2 → 局部索引 0..2（节点1）与 6..8（节点2）
        for i in [0usize, 1, 2, 6, 7, 8] {
            m[i] += half;
        }
        Ok(m)
    }

    fn released_dofs(&self) -> Vec<bool> {
        let mut v = vec![false; 12];
        for &r in &self.released_local_dofs() {
            v[r] = true;
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{solve_linear, Loads};
    use crate::model::Model;

    fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>) -> ElemCtx<'static> {
        let dof: Vec<usize> = (0..12).collect();
        let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new(dof));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 沿 x 轴的单元：局部坐标系应与全局一致（ey = (0,1,0), ez = (0,0,1)）
    #[test]
    fn axis_aligned_transform_is_identity() {
        let f = Frame3D::new(1, [1, 2], 1.0, 0.3, 1.0, 1.0, 1.0, 1.0);
        let c = ctx([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        for i in 0..12 {
            for j in 0..12 {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((t[i][j] - expect).abs() < 1e-12, "T[{i}][{j}] = {}", t[i][j]);
            }
        }
    }

    /// 刚体平移不产生内力
    #[test]
    fn rigid_translation_gives_no_internal_force() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let c = ctx(
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        );
        let (_, f_int) = f.tangent(&c).unwrap();
        let tol = 1e-6;
        for (i, v) in f_int.iter().enumerate() {
            assert!(v.abs() < tol, "f[{i}] = {v}");
        }
    }

    /// 局部刚度矩阵对称
    #[test]
    fn local_stiffness_is_symmetric() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let k = f.local_stiffness(5.0);
        for i in 0..12 {
            for j in 0..12 {
                assert!(
                    (k[i * 12 + j] - k[j * 12 + i]).abs()
                        <= 1e-9 * (1.0 + k[i * 12 + j].abs()),
                    "K[{i}][{j}] 不对称"
                );
            }
        }
    }

    /// 局部 12×12 矩阵的行主序索引。
    fn at(row: usize, col: usize) -> usize {
        row * 12 + col
    }

    /// 绕 z 弯曲子块：Euler 时 `k(v1, rz1) = 6EIz/L²`（正号）；
    /// Timoshenko 时为 `6EIz/(L²(1+φ_z))`，且绕 y 的 6L 项符号相反。
    #[test]
    fn bending_about_z_block() {
        let l = 5.0;
        let (e, a, iy, iz) = (200e9, 0.01, 1e-3, 2e-3);
        let eiz = e * iz;
        let eiy = e * iy;

        // ── Euler–Bernoulli 对拍开关：A_s = ∞ → φ = 0 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3).with_euler_bernoulli();
        let k = f.local_stiffness(l);
        // v1 = index 1, rz1 = index 5
        let expect = 6.0 * eiz / (l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        // w1 = index 2, ry1 = index 4 → 绕 y 弯曲，符号为负
        let expect = 6.0 * eiy / (l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);

        // ── 默认 Timoshenko：6L 项被 1/(1+φ) 折减 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3);
        let g = f.shear_modulus();
        let as_ = SHEAR_FACTOR_RECT * a;
        let phi_z = 12.0 * e * iz / (g * as_ * l * l);
        let phi_y = 12.0 * e * iy / (g * as_ * l * l);
        let k = f.local_stiffness(l);
        let expect = 6.0 * eiz / ((1.0 + phi_z) * l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        let expect = 6.0 * eiy / ((1.0 + phi_y) * l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);
        // 转动–转动项 (4+φ)L²·EI/(L³(1+φ))：k(v1, v1) 只用 φ_z
        let k11 = eiz / (l * l * l * (1.0 + phi_z)) * 12.0;
        assert!((k[at(1, 1)] - k11).abs() / k11 < 1e-12);
        // 对称
        assert!((k[at(1, 5)] - k[at(5, 1)]).abs() < 1e-9 * k[at(1, 1)].abs().max(1.0));
    }

    /// 自重一致节点荷载（水平构件）：重量全在局部 z，剪力 `wL/2` + 端弯矩 `±wL²/12`。
    #[test]
    fn self_weight_local_vector_horizontal_member() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        // 局部 z 向（绕 y 弯曲）：剪力 −wL/2，端弯矩 ry1 = +wL²/12、ry2 = −wL²/12
        assert!((fl[2] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[4] - w * l * l / 12.0).abs() < 1e-12);
        assert!((fl[8] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[10] + w * l * l / 12.0).abs() < 1e-12);
        // 其余分量为 0（水平梁无轴向/局部 y 分量）
        for (i, v) in fl.iter().enumerate() {
            if ![2usize, 4, 8, 10].contains(&i) {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
        // 合力 = 总重（方向为全局 −z），端弯矩自平衡
        let total: f64 = [fl[2], fl[8]].iter().sum();
        assert!((total + w * l).abs() < 1e-12);
    }

    /// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`，无端弯矩。
    #[test]
    fn self_weight_local_vector_vertical_member_is_axial() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [0.0, 0.0, l]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[6] + w * l / 2.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if i != 0 && i != 6 {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
    }
    // =====================================================================
    // 冻结的"改造前"实现（零值回归的逐位基线）
    // =====================================================================

    /// **改造前的 `local_stiffness`**（逐字副本，不得改动）。
    fn legacy_local_stiffness(f: &Frame3D, l: f64) -> Vec<f64> {
        let n = 12;
        let mut k = vec![0.0; n * n];
        let ea_l = f.e * f.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 6, -ea_l),
            (6, 0, -ea_l),
            (6, 6, ea_l),
        ] {
            k[i * n + j] += v;
        }
        let gj_l = f.j * f.shear_modulus() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }
        let g = f.shear_modulus();
        let phi_z = Frame3D::phi(f.e, f.iz, g, f.as_y, l);
        let phi_y = Frame3D::phi(f.e, f.iy, g, f.as_z, l);
        f.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], f.iz, phi_z, false);
        f.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], f.iy, phi_y, true);
        k
    }

    /// **改造前的 `tangent`**（逐字副本）。
    fn legacy_tangent(f: &Frame3D, c: &ElemCtx) -> (Vec<f64>, Vec<f64>) {
        let l = f.length(c).unwrap();
        let k_local = legacy_local_stiffness(f, l);
        let f_local = f.local_equivalent_load(l);
        let released = f.released_local_dofs();
        let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released).unwrap();
        let m = kept.len();
        let mut k_full = vec![0.0; 144];
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 12 + kj] = k_cond[i * m + j];
            }
        }
        let t = f.transform(c).unwrap();
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
        let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);
        let f_equiv = mat_mul(&t_t, 12, 12, &f_full, 1);
        let u = c.local_u();
        let mut f_int = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += k_global[i * 12 + j] * u[j];
            }
            f_int[i] = s - f_equiv[i];
        }
        (k_global, f_int)
    }

    /// **改造前的 `equivalent_nodal_loads`**（逐字副本）。
    fn legacy_equivalent_nodal_loads(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
        f.self_weight_applied.borrow_mut().clear();
        let l = f.length(c).unwrap();
        let f_local = f.local_equivalent_load(l);
        let released = f.released_local_dofs();
        let (_kc, fc, kept) =
            condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = fc[i];
        }
        let t = f.transform(c).unwrap();
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        mat_mul(&t_t, 12, 12, &f_full, 1)
    }

    /// **改造前的 `self_weight`**（逐字副本）。
    fn legacy_self_weight(f: &Frame3D, c: &ElemCtx, g: f64) -> Vec<f64> {
        if f.density <= 0.0 || g == 0.0 {
            f.self_weight_applied.borrow_mut().clear();
            return vec![0.0; 12];
        }
        let l = f.length(c).unwrap();
        let t = f.transform(c).unwrap();
        let f_local = f.local_self_weight(c, &t, g).unwrap();
        let released = f.released_local_dofs();
        let (_kc, fc, kept) =
            condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
        let mut f_cond = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_global = mat_mul(&t_t, 12, 12, &f_cond, 1);
        *f.self_weight_applied.borrow_mut() = f_global.clone();
        f_global
    }

    /// **改造前的 `local_end_forces`**（逐字副本）。
    fn legacy_local_end_forces(f: &Frame3D, c: &ElemCtx, f_global: &[f64]) -> Vec<f64> {
        let t = f.transform(c).unwrap();
        let sw = f.self_weight_applied.borrow();
        let n_sw = if sw.len() == 12 { 12 } else { 0 };
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                let fj = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        out
    }

    /// **改造前的 `geometric_stiffness`**（逐字副本）。
    fn legacy_geometric_stiffness(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
        const K1: [[f64; 4]; 4] = [
            [36.0, 3.0, -36.0, 3.0],
            [3.0, 4.0, -3.0, -1.0],
            [-36.0, -3.0, 36.0, -3.0],
            [3.0, -1.0, -3.0, 4.0],
        ];
        const K2: [[f64; 4]; 4] = [
            [36.0, -3.0, -36.0, -3.0],
            [-3.0, 4.0, 3.0, -1.0],
            [-36.0, 3.0, 36.0, 3.0],
            [-3.0, -1.0, 3.0, 4.0],
        ];
        let t = f.transform(c).unwrap();
        let u_global = c.local_u();
        let mut ul = [0.0f64; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u_global[j];
            }
            ul[i] = s;
        }
        let p1 = c.coords[0];
        let p2 = c.coords[1];
        let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2))
            .sqrt();
        let force = f.e * f.a * (ul[6] - ul[0]) / l;
        let ff = force / (30.0 * l);
        let idx1 = [1usize, 5, 7, 11];
        let idx2 = [2usize, 4, 8, 10];
        let mut kl = [[0.0f64; 12]; 12];
        for a in 0..4 {
            for b in 0..4 {
                let pow_a = if a % 2 == 1 { 1 } else { 0 };
                let pow_b = if b % 2 == 1 { 1 } else { 0 };
                let mut lp = 1.0f64;
                for _ in 0..(pow_a + pow_b) {
                    lp *= l;
                }
                kl[idx1[a]][idx1[b]] = ff * K1[a][b] * lp;
                kl[idx2[a]][idx2[b]] = ff * K2[a][b] * lp;
            }
        }
        let mut kg = vec![0.0f64; 144];
        for a in 0..12 {
            for b in 0..12 {
                let mut s = 0.0;
                for cc in 0..12 {
                    for d in 0..12 {
                        s += t[cc][a] * kl[cc][d] * t[d][b];
                    }
                }
                kg[a * 12 + b] = s;
            }
        }
        kg
    }

    // =====================================================================
    // 通用断言工具
    // =====================================================================

    fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
        let e = expected.abs().max(1e-300);
        let err = (actual - expected).abs() / e;
        assert!(
            err < tol,
            "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, 相对误差 {err:.3e} > {tol:.1e}"
        );
    }

    /// 以 `scale` 为分母的相对误差（用于期望值 ≈ 0 的场合）。
    fn assert_rel_scale(actual: f64, expected: f64, scale: f64, tol: f64, what: &str) {
        let err = (actual - expected).abs() / scale.abs().max(1e-300);
        assert!(
            err < tol,
            "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, \
             相对(scale={scale:.3e})误差 {err:.3e} > {tol:.1e}"
        );
    }

    /// 逐位一致（`f64::to_bits`；`-0.0` 与 `+0.0` 也算不同）。
    fn assert_bit_eq(actual: &[f64], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}[{i}]: 实际 {a:.17e} vs 期望 {b:.17e} —— 不是逐位一致"
            );
        }
    }

    // =====================================================================
    // 惯性积 Iyz —— 截面工具
    // =====================================================================

    /// 主轴矩形（宽 `by` 沿 y0、高 `hz` 沿 z0）绕杆轴转 β 后的 `(Iy, Iz, Iyz)`：
    ///
    /// `y = y0·c + z0·s`，`z = −y0·s + z0·c`（坐标轴绕 x 转 +β，右手系）
    /// ⇒ `Iy = I_y0·c² + I_z0·s²`、`Iz = I_z0·c² + I_y0·s²`、
    ///   `Iyz = s·c·(I_y0 − I_z0)`，
    /// 其中 `I_y0 = ∫z0² dA = by·hz³/12`、`I_z0 = ∫y0² dA = hz·by³/12`。
    fn rotated_rect(by: f64, hz: f64, beta: f64) -> (f64, f64, f64) {
        let i_y0 = by * hz * hz * hz / 12.0;
        let i_z0 = hz * by * by * by / 12.0;
        let (s, c) = beta.sin_cos();
        (
            i_y0 * c * c + i_z0 * s * s,
            i_z0 * c * c + i_y0 * s * s,
            s * c * (i_y0 - i_z0),
        )
    }

    /// **纤维数值积分**（中点法）：`n×n` 根纤维、每根面积 `da`，在主轴矩形上
    /// 求和 `Iy = Σz²da`、`Iz = Σy²da`、`Iyz = Σy·z·da`。误差 `O(h²)`。
    fn fiber_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
        let (s, c) = beta.sin_cos();
        let hy = by / n as f64;
        let hz_step = hz / n as f64;
        let da = hy * hz_step;
        let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let y0 = -by / 2.0 + (i as f64 + 0.5) * hy;
            // 逐行累加再汇总：n² 次求和的舍入降到 ~n_rows·eps
            let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
            for j in 0..n {
                let z0 = -hz / 2.0 + (j as f64 + 0.5) * hz_step;
                let y = y0 * c + z0 * s;
                let z = -y0 * s + z0 * c;
                ry += z * z;
                rz += y * y;
                ryz += y * z;
            }
            iy += ry * da;
            iz += rz * da;
            iyz += ryz * da;
        }
        (iy, iz, iyz)
    }

    /// **网格（复合 Simpson）数值积分**：被积函数对 `(y0,z0)` 是二次的，
    /// 复合 Simpson 对二次多项式精确 ⇒ 与解析旋转公式的偏差应到机器精度。
    fn grid_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
        assert!(n % 2 == 0, "Simpson 需要偶数段");
        let (s, c) = beta.sin_cos();
        let hy = by / n as f64;
        let hz_step = hz / n as f64;
        let coef = |i: usize| -> f64 {
            if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            }
        };
        let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
        for i in 0..=n {
            let y0 = -by / 2.0 + i as f64 * hy;
            let wy = hy / 3.0 * coef(i);
            let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
            for j in 0..=n {
                let z0 = -hz / 2.0 + j as f64 * hz_step;
                let wz = hz_step / 3.0 * coef(j);
                let y = y0 * c + z0 * s;
                let z = -y0 * s + z0 * c;
                ry += wz * z * z;
                rz += wz * y * y;
                ryz += wz * y * z;
            }
            iy += wy * ry;
            iz += wy * rz;
            iyz += wy * ryz;
        }
        (iy, iz, iyz)
    }

    /// 沿全局 x 的悬臂（节点 1 全固结、节点 2 自由）。
    fn cantilever_along_x(el: Frame3D, l: f64) -> Model {
        let mut model = Model::new(6);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model
    }

    // =====================================================================
    // 验收 Iyz-1：旋转矩形的纤维/网格数值积分 ↔ 解析旋转公式（< 1e-8）
    // =====================================================================

    #[test]
    fn rotated_rect_iyz_from_numerical_integration_matches_rotation_formula() {
        let (by, hz) = (0.40, 0.20);
        let mut worst_simpson = 0.0f64;
        let mut worst_richardson = 0.0f64;
        for beta_deg in [0.0f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
            let beta = beta_deg.to_radians();
            let (iy, iz, iyz) = rotated_rect(by, hz, beta);
            let scale = iy.abs().max(iz.abs());

            // (a) Simpson 网格
            let (gy, gz, gyz) = grid_second_moments(by, hz, beta, 200);
            // (b) 纤维中点求和 + Richardson 外推（中点误差 O(h²) ⇒ 外推后 O(h⁴)）
            let n = 800;
            let (fy1, fz1, fyz1) = fiber_second_moments(by, hz, beta, n);
            let (fy2, fz2, fyz2) = fiber_second_moments(by, hz, beta, 2 * n);
            let rich = |a: f64, b: f64| (4.0 * b - a) / 3.0;
            let (ry, rz, ryz) = (rich(fy1, fy2), rich(fz1, fz2), rich(fyz1, fyz2));

            for (name, got, want) in [
                ("Iy(Simpson)", gy, iy),
                ("Iz(Simpson)", gz, iz),
                ("Iyz(Simpson)", gyz, iyz),
                ("Iy(纤维+Rich)", ry, iy),
                ("Iz(纤维+Rich)", rz, iz),
                ("Iyz(纤维+Rich)", ryz, iyz),
            ] {
                let err = (got - want).abs() / scale;
                assert!(
                    err < 1e-8,
                    "β={beta_deg}° {name}: 数值 {got:.15e} vs 解析 {want:.15e}，\
                     相对误差 {err:.3e} > 1e-8"
                );
                if name.ends_with("Rich)") {
                    worst_richardson = worst_richardson.max(err);
                } else {
                    worst_simpson = worst_simpson.max(err);
                }
            }
        }
        // 纤维中点法本身的收敛阶：n → 2n 应使误差降到 1/4 附近
        let beta = 30f64.to_radians();
        let (iy, _, _) = rotated_rect(by, hz, beta);
        let (a1, _, _) = fiber_second_moments(by, hz, beta, 200);
        let (a2, _, _) = fiber_second_moments(by, hz, beta, 400);
        let e1 = (a1 - iy).abs();
        let e2 = (a2 - iy).abs();
        println!(
            "纤维中点积分（Iy, β=30°）：n=200 误差 {e1:.3e}，n=400 误差 {e2:.3e}，\
             比值 {:.2}（O(h²) 理论 4）",
            e1 / e2
        );
        assert!(e1 / e2 > 3.5 && e1 / e2 < 4.5, "中点法收敛阶不是 O(h²)");
        println!(
            "截面数值积分最大偏差：Simpson {worst_simpson:.3e}，\
             纤维+Richardson {worst_richardson:.3e}（要求 < 1e-8）"
        );
    }

    // =====================================================================
    // 验收 Iyz-2：端弯矩 → 反算曲率 ↔ 2×2 解析系统（< 1e-10）
    // =====================================================================

    #[test]
    fn rotated_rect_moment_curvature_matches_analytic_2x2() {
        let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
        let a = by * hz;
        let beta = 30f64.to_radians();
        let (iy, iz, iyz) = rotated_rect(by, hz, beta);
        assert!(iyz < 0.0, "本例 Iyz 应为负（by > hz ⇒ I_y0 < I_z0）");

        let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
        let mut model = cantilever_along_x(el, l);
        // 节点 2：约束轴向 u 与扭转 θx，保留 v, w, ry, rz（纯弯子系统）
        model.fix(2, &[0, 3]).unwrap();

        let (m_ry, m_rz) = (2.0e4, -3.0e4);
        let mut loads = Loads::new();
        loads.insert((2, 4), m_ry);
        loads.insert((2, 5), m_rz);
        let res = solve_linear(&model, &loads).unwrap();

        // 自由度顺序：节点 2 → 10 = ry2、11 = rz2
        let (ry2, rz2) = (res.displacements[10], res.displacements[11]);
        // 模块文档符号约定：κ_y = −ry2/L、κ_z = rz2/L；M_y = −f_ry、M_z = f_rz
        let (m_y, m_z) = (-m_ry, m_rz);
        let (k_y, k_z) = (-ry2 / l, rz2 / l);

        // 2×2 解析系统：M = E·[[Iy, Iyz],[Iyz, Iz]]·κ ⇒ κ = (E·C)⁻¹·M
        let det = iy * iz - iyz * iyz;
        let ky_exp = (iz * m_y - iyz * m_z) / (e * det);
        let kz_exp = (-iyz * m_y + iy * m_z) / (e * det);
        let kref = ky_exp.abs().max(kz_exp.abs());
        assert!(
            (k_y - ky_exp).abs() / kref < 1e-10,
            "κ_y 与 2×2 解析系统不符：实际 {k_y:.15e}，解析 {ky_exp:.15e}，相对误差 {:.3e}",
            (k_y - ky_exp).abs() / kref
        );
        assert!(
            (k_z - kz_exp).abs() / kref < 1e-10,
            "κ_z 与 2×2 解析系统不符：实际 {k_z:.15e}，解析 {kz_exp:.15e}，相对误差 {:.3e}",
            (k_z - kz_exp).abs() / kref
        );
        // 反向：把实测曲率代回 2×2 弯矩–曲率关系
        assert_rel_scale(e * (iy * k_y + iyz * k_z), m_y, e * det * kref, 1e-10, "代回 M_y");
        assert_rel_scale(e * (iyz * k_y + iz * k_z), m_z, e * det * kref, 1e-10, "代回 M_z");
        // 纯弯退化（s = 0 ⇒ 无剪切）：v2 = ½L²κ_z、w2 = ½L²κ_y
        assert_rel_scale(res.displacements[7], 0.5 * l * l * k_z, l * l * kref, 1e-10, "v2=½L²κz");
        assert_rel_scale(res.displacements[8], 0.5 * l * l * k_y, l * l * kref, 1e-10, "w2=½L²κy");

        println!(
            "β=30°: Iy={iy:.9e} Iz={iz:.9e} Iyz={iyz:.9e}；\
             κ 实测 ({k_y:.9e}, {k_z:.9e}) vs 解析 ({ky_exp:.9e}, {kz_exp:.9e})"
        );
    }

    // =====================================================================
    // 验收 Iyz-3：纯弯退化 —— 只加 M_y 时 κ_z ≠ 0 且满足解析关系
    // =====================================================================

    #[test]
    fn rotated_rect_pure_moment_my_produces_kappa_z() {
        let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
        let a = by * hz;
        let beta = 30f64.to_radians();
        let (iy, iz, iyz) = rotated_rect(by, hz, beta);
        let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
        let mut model = cantilever_along_x(el, l);
        model.fix(2, &[0, 3]).unwrap();

        // **只加 M_y**（M_z = 0）
        let m_y = 2.0e4;
        let mut loads = Loads::new();
        loads.insert((2, 4), -m_y); // f_ry2 = −M_y
        let res = solve_linear(&model, &loads).unwrap();
        let (k_y, k_z) = (-res.displacements[10] / l, res.displacements[11] / l);

        let det = iy * iz - iyz * iyz;
        let ky_exp = iz * m_y / (e * det);
        let kz_exp = -iyz * m_y / (e * det);
        assert!(
            k_z.abs() > 0.1 * k_y.abs(),
            "耦合消失：κ_z={k_z:.3e}，κ_y={k_y:.3e}"
        );
        assert_rel(k_y, ky_exp, 1e-10, "κ_y（纯 M_y）");
        assert_rel(k_z, kz_exp, 1e-10, "κ_z（纯 M_y 的耦合曲率）");
        // M_z = 0 的分量关系：E·(Iyz·κ_y + Iz·κ_z) = 0
        let scale = e * iyz.abs() * k_y.abs();
        assert_rel_scale(e * (iyz * k_y + iz * k_z), 0.0, scale, 1e-10, "M_z=0 分量关系");
        println!(
            "纯 M_y={m_y:e}: κ_y={k_y:.9e}, κ_z={k_z:.9e}（κ_z/κ_y = {:.6}）",
            k_z / k_y
        );
    }

    // =====================================================================
    // 验收 Iyz-4：β=0 与 β=90°（Iyz=0）与不带 Iyz 的实现逐位一致
    // =====================================================================

    #[test]
    fn iyz_zero_at_beta_0_and_90_is_bit_identical() {
        let (by, hz) = (0.40, 0.20);
        let i_y0 = by * hz * hz * hz / 12.0;
        let i_z0 = hz * by * by * by / 12.0;

        // β = 0：sinβ = 0 ⇒ Iyz = ±0.0（数值上就是零）
        let (iy0, iz0, iyz0) = rotated_rect(by, hz, 0.0);
        assert_eq!(iyz0, 0.0);
        // β = 90°：解析上 Iyz 严格为 0，这里用**精确**值
        // （cos(π/2) = 6.1e-17 ≠ 0，若直接用公式会得到 1e-20 量级的伪耦合）
        let (iy90, iz90, iyz90) = (i_z0, i_y0, 0.0);
        let (iy_r, iz_r, _) = rotated_rect(by, hz, std::f64::consts::FRAC_PI_2);
        assert_rel(iy_r, iy90, 1e-15, "β=90° Iy = I_z0");
        assert_rel(iz_r, iz90, 1e-15, "β=90° Iz = I_y0");

        let l = 4.0;
        let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
        let u = [
            0.0, 1e-5, -2e-5, 1e-6, 3e-6, -4e-6, 2e-5, -1e-5, 5e-6, -2e-6, 7e-6, 1e-6,
        ];
        for (tag, iy, iz, iyz) in [("β=0", iy0, iz0, iyz0), ("β=90°", iy90, iz90, iyz90)] {
            let c = ctx(coords, u.to_vec());
            // 显式 with_iyz(0) 与完全不调用 builder（缺省 0）
            let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4)
                .with_iyz(iyz)
                .with_density(7850.0);
            let without = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4)
                .with_density(7850.0);
            let (k1, f1) = with.tangent(&c).unwrap();
            let (k0, f0) = without.tangent(&c).unwrap();
            assert_bit_eq(&k1, &k0, &format!("{tag}: K(Iyz=0) vs 缺省"));
            assert_bit_eq(&f1, &f0, &format!("{tag}: f_int(Iyz=0) vs 缺省"));
            // 与**冻结的旧实现**逐位一致
            let (kl, fl) = legacy_tangent(&without, &c);
            assert_bit_eq(&k1, &kl, &format!("{tag}: K vs 旧实现"));
            assert_bit_eq(&f1, &fl, &format!("{tag}: f_int vs 旧实现"));

            // Iyz=0 ⇒ 两平面解耦：只加 M_y 不应产生 κ_z
            let mut model = cantilever_along_x(
                Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4).with_iyz(iyz),
                l,
            );
            model.fix(2, &[0, 3]).unwrap();
            let mut loads = Loads::new();
            loads.insert((2, 4), 1.0e4);
            let r = solve_linear(&model, &loads).unwrap();
            let kz = r.displacements[11] / l;
            let ky = -r.displacements[10] / l;
            assert!(
                kz.abs() < 1e-12 * ky.abs(),
                "{tag}: Iyz=0 时 M_y 不应产生 κ_z（κ_z={kz:.3e}, κ_y={ky:.3e}）"
            );
        }
    }

    // =====================================================================
    // 验收 Iyz-5：Iyz = 0 时与改造前**逐位一致**（全链路）
    // =====================================================================

    #[test]
    fn zero_iyz_is_bit_identical_to_legacy() {
        let cases: [(&str, Frame3D); 5] = [
            (
                "轴对齐 + udl + 自重",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                    .with_udl(1234.0, -567.0)
                    .with_density(7850.0),
            ),
            (
                "斜杆 + 释放",
                Frame3D::new(1, [1, 2], 30e9, 0.2, 0.12, 4e-4, 9e-4, 3e-4)
                    .with_releases(Releases3D::hinge(), Releases3D::pin())
                    .with_density(2500.0),
            ),
            (
                "Euler–Bernoulli 对拍开关",
                Frame3D::new(1, [1, 2], 210e9, 0.25, 0.02, 2e-4, 5e-4, 1e-5)
                    .with_euler_bernoulli()
                    .with_udl(-800.0, 0.0),
            ),
            (
                "显式剪切面积/模量",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.05, 1e-3, 3e-3, 1e-3)
                    .with_shear(70e9, 0.04, 0.035)
                    .with_density(1000.0),
            ),
            (
                "竖直构件 + 自重",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(7850.0),
            ),
        ];
        let geoms = [
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, -2.0, 0.5], [4.0, 1.0, -2.5]],
        ];
        let u = [
            1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
        ];
        for (tag, el) in cases.iter() {
            for coords in geoms {
                // 每个用例两个独立实例（`self_weight_applied` 是内部状态）
                let (a, b) = (el.clone(), el.clone());
                let c = ctx(coords, u.to_vec());

                let (k_new, f_new) = a.tangent(&c).unwrap();
                let (k_old, f_old) = legacy_tangent(&b, &c);
                assert_bit_eq(&k_new, &k_old, &format!("{tag}: K"));
                assert_bit_eq(&f_new, &f_old, &format!("{tag}: f_int"));

                let q_new = a.equivalent_nodal_loads(&c).unwrap();
                let q_old = legacy_equivalent_nodal_loads(&b, &c);
                assert_bit_eq(&q_new, &q_old, &format!("{tag}: equivalent_nodal_loads"));

                let sw_new = a.self_weight(&c, 9.81).unwrap();
                let sw_old = legacy_self_weight(&b, &c, 9.81);
                assert_bit_eq(&sw_new, &sw_old, &format!("{tag}: self_weight"));

                let fe_new = a.local_end_forces(&c, &f_new).unwrap();
                let fe_old = legacy_local_end_forces(&b, &c, &f_old);
                assert_bit_eq(&fe_new, &fe_old, &format!("{tag}: local_end_forces"));

                let kg_new = a.geometric_stiffness(&c).unwrap();
                let kg_old = legacy_geometric_stiffness(&b, &c);
                assert_bit_eq(&kg_new, &kg_old, &format!("{tag}: geometric_stiffness"));

                assert_bit_eq(
                    &a.lumped_mass(&c).unwrap(),
                    &b.lumped_mass(&c).unwrap(),
                    &format!("{tag}: lumped_mass"),
                );
            }
        }
        println!("零 Iyz 全链路逐位一致：{} 个工况 × 4 种几何", cases.len());
    }

    // =====================================================================
    // 验收 Iyz-6：耦合块在 Iyz=0 时**逐项**还原经典 φ 块
    // =====================================================================

    #[test]
    fn coupled_block_reduces_to_classic_phi_block() {
        let l = 3.7;
        let (e, nu, a) = (200e9, 0.3, 0.012);
        for (iy, iz) in [(1e-3, 2e-3), (5e-4, 5e-4), (2e-3, 1e-4)] {
            for (as_y, as_z) in [
                (SHEAR_FACTOR_RECT * a, SHEAR_FACTOR_RECT * a),
                (f64::INFINITY, f64::INFINITY),
                (0.02, 0.005),
            ] {
                let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, 1e-4)
                    .with_shear_areas(as_y, as_z);
                // 直接调用耦合块（绕开 `iyz == 0` 分支），Iyz 缺省即 0
                let mut k_coupled = vec![0.0; 144];
                el.add_coupled_bending_block(&mut k_coupled, l);

                // 冻结的经典基准：两项独立弯曲块
                let mut k_classic = vec![0.0; 144];
                let g = el.shear_modulus();
                let phi_z = Frame3D::phi(e, iz, g, as_y, l);
                let phi_y = Frame3D::phi(e, iy, g, as_z, l);
                el.add_bending_block(&mut k_classic, l, &[1usize, 5, 7, 11], iz, phi_z, false);
                el.add_bending_block(&mut k_classic, l, &[2usize, 4, 8, 10], iy, phi_y, true);

                let scale = k_classic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for i in 0..144 {
                    let err = (k_coupled[i] - k_classic[i]).abs() / scale;
                    assert!(
                        err < 1e-13,
                        "Iyz=0 时耦合块未还原经典 φ 块：K[{i}] 耦合 {:.15e} vs 经典 {:.15e}\
                         （相对 {err:.3e}）",
                        k_coupled[i],
                        k_classic[i]
                    );
                }
            }
        }
    }

    /// 耦合刚度：严格对称 + 6 个刚体模态。
    #[test]
    fn coupled_stiffness_is_symmetric_and_has_rigid_body_modes() {
        let (by, hz, l) = (0.40, 0.20, 4.0);
        let (iy, iz, iyz) = rotated_rect(by, hz, 35f64.to_radians());
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
        let k = f.local_stiffness(l);

        // 1) 对称（三类 2×2 块都对称 ⇒ 8×8 严格对称）
        let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in 0..12 {
            for j in 0..12 {
                let d = (k[i * 12 + j] - k[j * 12 + i]).abs();
                assert!(
                    d <= 1e-14 * scale,
                    "K[{i}][{j}] 不对称：{:.6e} vs {:.6e}",
                    k[i * 12 + j],
                    k[j * 12 + i]
                );
            }
        }

        // 2) 6 个刚体模态（3 平移 + 3 转动）内力为零
        let mut modes: Vec<[f64; 12]> = Vec::new();
        for ax in 0..3 {
            let mut m = [0.0f64; 12];
            m[ax] = 1.0;
            m[6 + ax] = 1.0;
            modes.push(m);
        }
        for ax in 0..3 {
            let mut m = [0.0f64; 12];
            m[3 + ax] = 1.0;
            m[9 + ax] = 1.0;
            match ax {
                0 => {}          // θx × (L,0,0) = 0
                1 => m[8] = -l,  // θy：w = −θy·L
                _ => m[7] = l,   // θz：v = +θz·L
            }
            modes.push(m);
        }
        for (t, u) in modes.iter().enumerate() {
            let mut fv = [0.0f64; 12];
            for i in 0..12 {
                for j in 0..12 {
                    fv[i] += k[i * 12 + j] * u[j];
                }
            }
            let nrm = f64::sqrt(u.iter().map(|v| v * v).sum::<f64>());
            for i in 0..12 {
                assert!(
                    fv[i].abs() <= 1e-12 * scale * nrm,
                    "刚体模态 {t} 的第 {i} 个内力分量不为零：{:.6e}",
                    fv[i]
                );
            }
        }
    }

    // =====================================================================
    // 验收 Iyz-7：几何刚度（P-Δ）与 Iyz 无关（逐位）
    // =====================================================================

    #[test]
    fn geometric_stiffness_is_independent_of_iyz() {
        let (by, hz) = (0.40, 0.20);
        let (iy, iz, iyz) = rotated_rect(by, hz, 30f64.to_radians());
        let coords = [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]]; // 斜杆，覆盖变换
        let mut u = [0.0f64; 12];
        u[0] = -1e-4; // 轴向伸长 ⇒ 轴力
        u[6] = 1e-4;
        u[1] = 3e-5;
        u[5] = 2e-5;
        u[8] = -4e-5;
        u[10] = 1e-5;
        let c = ctx(coords, u.to_vec());
        let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
        let without = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3);
        assert_bit_eq(
            &with.geometric_stiffness(&c).unwrap(),
            &without.geometric_stiffness(&c).unwrap(),
            "几何刚度与 Iyz 无关",
        );
        // 同时确认它不是零矩阵（否则"一致"没有区分度）
        let kg = with.geometric_stiffness(&c).unwrap();
        assert!(
            kg.iter().any(|v| v.abs() > 0.0),
            "几何刚度全零，测试无区分度"
        );
    }

    // =====================================================================
    // 验收 Iyz-8：非正定截面显式拒绝
    // =====================================================================

    #[test]
    fn invalid_iyz_is_rejected_not_silently_computed() {
        let c = ctx([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], vec![0.0; 12]);
        let bad = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_iyz(0.01);
        let err = bad.tangent(&c).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "错误码应为 INVALID_MODEL");
        // 边界内不报错
        let ok = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_iyz(0.99 * (1e-3 * 2e-3f64).sqrt());
        assert!(ok.tangent(&c).is_ok(), "正定截面不应被拒绝");
    }

}
