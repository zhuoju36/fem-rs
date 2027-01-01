//! 平面框架单元（2 节点，每节点 3 自由度：`u`、`v`、`θz`）。
//!
//! 这是结构工程的主力单元：平面框架的梁与柱。
//!
//! **局部坐标**：`e1` 轴由节点 1 指向节点 2，`e2` 轴在模型平面内垂直于 `e1`
//!（`e3` 为平面外法向，右手系）。
//! 局部轴命名按 **ADR-0021**（bio 仓 `docs/adr/0021-sign-conventions.md`）统一为
//! `e1, e2, e3`。
//! **局部自由度顺序**：`[u1, v1, θ1, u2, v2, θ2]`。
//!
//! **公式**（局部坐标，行主序）：
//!
//! * 轴向：`EA/L`
//! * 弯曲（Euler–Bernstein）：`EI/L³ · [12, 6L, -12, 6L; 6L, 4L², -6L, 2L²; -12, -6L, 12, -6L; 6L, 2L², -6L, 4L²]`
//! * 弯曲（Timoshenko，含剪切变形）：`EI/(L³(1+φ))` 乘以
//!   `[12, 6L, -12, 6L; 6L, (4+φ)L², -6L, (2-φ)L²; -12, -6L, 12, -6L; 6L, (2-φ)L², -6L, (4+φ)L²]`，
//!   其中 `φ = 12EI/(G·A_s·L²)`。
//!
//! **变换**：`v_local = R·v_global`，`R = [c s 0; -s c 0; 0 0 1]`，`k_global = Tᵀ k_local T`。
//!
//! # 温度荷载
//!
//! 温度引起的变形是**约束应变（初应变）**，不是外力：自由热应变
//! `ε0 = α·ΔT` 在受约束时产生应力，在自由时**不产生任何内力**。本单元按
//! **等效节点荷载**实现（与分布荷载同一机制）：
//!
//! ```text
//!   f_th = ∫ Bᵀ·D·ε0 dV        （单元"热荷载"向量，进入 RHS）
//!   f_int = K·u − f_th          （单元内力，受约束时非零）
//! ```
//!
//! 其中 `α` 是**线膨胀系数**（1/K），由调用方按材料给出（内核**不查表**）：
//! `with_thermal_expansion(α)`；温度状态由 `with_temperature(Δt, ΔT_g)` 给出。
//!
//! ## 均匀升温 `Δt`（沿截面常数）
//!
//! 自由轴向应变 `ε0 = α·Δt`。轴向 B 矩阵为 `[−1/L, +1/L]`，故
//!
//! ```text
//!   f_th = EA·α·Δt·[−1, +1]  （自由度 u1, u2）        ⇒ 两端固定时 N = −EA·α·Δt（压）
//! ```
//!
//! 一端固定、一端自由时 `u₂ = α·Δt·L`，`f_int ≡ 0` —— **没有约束就没有力**。
//!
//! ## 温度梯度 `ΔT_g`（沿局部 **+y**，即沿截面高度）
//!
//! 定义 `ΔT_g = T(+h/2) − T(−h/2)`（**+y 侧更热时为正**），`h` 为截面高度。
//! 截面内自由应变 `ε0(y) = α·ΔT_g·y/h`，代入 `ε_x = u′ − v″·y`（`κ_z = v″`）
//! 得**自由曲率**
//!
//! ```text
//!   κ0 = v″_free = −α·ΔT_g/h
//! ```
//!
//! 即 +y 侧更热时梁向 **−y 侧拱起**（水平梁"上热下冷"时向上拱）。
//! Hermite 形函数的二阶导积分 `∫N″ds = [0, −1, 0, +1]`（`v1, θ1, v2, θ2`），
//! 所以
//!
//! ```text
//!   f_th = EI·κ0·[0, −1, 0, +1]
//!        ⇒ f_th(θ1) = +EI·α·ΔT_g/h ,  f_th(θ2) = −EI·α·ΔT_g/h
//! ```
//!
//! 两端固定（`u = 0`）时 `f_int = −f_th`，于是
//!
//! ```text
//!   local[2] = f_θ1 = −EI·α·ΔT_g/h ,   local[5] = f_θ2 = +EI·α·ΔT_g/h
//! ```
//!
//! 按本内核 `[u,v,θ]` 的符号约定，"下缘受拉为正"的**物理端弯矩**
//! `M₁ = −local[2] = +EI·α·ΔT_g/h`（上热下冷 ⇒ 下缘受拉，正弯矩）。
//! 这与 `analysis::ElementForces` 的 `M₁ = −local[2]` 完全一致。
//!
//! ## 截面高度 `h`
//!
//! 构造参数里没有 `h`，因此：优先用 `with_section_depth(h)` 显式给出；未给出时
//! 按**矩形截面等效** `h = sqrt(12·I/A)` 反算（对矩形精确，对其它截面是等效高度）。
//! 梯度 ≠ 0 且 `I`/`A` 非正（无法反算）时**显式报错**，不静默假设。
//!
//! ## 与外荷载的区别
//!
//! `f_th` 与分布荷载的等效节点荷载一样进入 `f_equiv`（**不参与反力平衡**，
//! 见 `analysis::assemble`）：反力由 `R = Σf_int − F_applied` 得到，热应力自动
//! 包含在 `f_int` 里。**温度不是外力**，把它当集中力施加会得到错误的反力/内力。
//!
//! ## 逐位兼容
//!
//! `α == 0` 或 `Δt == ΔT_g == 0` 时**整条热荷载分支被跳过**，不产生任何浮点运算，
//! 与改造前的实现逐位一致（`tests/thermal_analytic.rs` 的 `to_bits` 对拍）。
//!
//! # 初始应变（预应力）
//!
//! [`Frame2D::with_initial_strain`] 给出**均匀初始（无应力）应变** `ε0`
//! （无量纲），与均匀温度分量力学等价（`ε0 ↔ α·Δt`）但**不经过线膨胀系数**
//! （无量纲；`α` 可保持 0），因此预应力工况与温度工况可区分、可共存
//! （`ε_eff = α·Δt + ε0`，等效节点荷载相加）。
//!
//! ```text
//!   f_pres = EA·ε0·[−1, 0, 0, +1, 0, 0]      （u1, u2）
//!   f_int  = K·u − f_th − f_pres
//! ```
//!
//! 两端固定、`u = 0` 时轴力 `N = −local[0] = −EA·ε0`；`ε0 < 0` = **预张**
//! （`N > 0`），`ε0 > 0` = 预压。只支持沿杆长常数；沿截面高度的梯度是曲率，
//! 仍由温度梯度分支处理。已知局限同 [`crate::element::frame3d::Frame3D`]：
//! 无锚固滑移、无粘结、无初始曲率/初始弯矩，分段常数初始应变请拆成多个单元。

use super::condense::{condense, condense_matrix, released_displacements};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, transpose};
use crate::model::Model;

/// 平面框架端部释放。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Releases2D {
    /// 释放轴向（销轴端：轴力不传递）
    pub axial: bool,
    /// 释放弯矩（铰接：弯矩不传递）
    pub bending: bool,
}

impl Releases2D {
    /// 固结端（不释放）。
    pub fn fixed() -> Self {
        Self::default()
    }
    /// 铰接端（释放弯矩）。
    pub fn hinge() -> Self {
        Self {
            axial: false,
            bending: true,
        }
    }
    /// 销轴端（释放轴向与弯矩）。
    pub fn pin() -> Self {
        Self {
            axial: true,
            bending: true,
        }
    }
}

/// 平面框架单元。
#[derive(Debug, Clone)]
pub struct Frame2D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 截面面积
    pub a: f64,
    /// 截面惯性矩（绕 z 轴）
    pub i: f64,
    /// 剪切变形参数 `(G, A_s)`；`None` → Euler–Bernoulli（忽略剪切变形）
    pub shear: Option<(f64, f64)>,
    /// 两端释放（节点 1、节点 2）
    pub releases: [Releases2D; 2],
    /// 局部 y 方向**分布荷载的两端集度** `(q1, q2)`（力/长度，沿局部 +y）。
    ///
    /// `q1` 在节点 1（`s = 0`）、`q2` 在节点 2（`s = L`），中间按
    /// `q(s) = q1 + (q2 − q1)·s/L` 线性变化。`q1 == q2` 即**均布**荷载
    /// （与改造前的 `udl` 逐位一致）。
    pub udl: Option<(f64, f64)>,
    /// 材料密度（kg/m³）
    pub density: f64,
    /// **线膨胀系数** `α`（1/K）；`0`（缺省）= 不参与温度荷载。
    ///
    /// 由调用方按材料给出（[`Self::with_thermal_expansion`]）：内核不查材料表。
    pub alpha: f64,
    /// **均匀升温** `Δt`（沿截面常数，K）；缺省 `0`。
    ///
    /// 与截面高度无关：它只产生自由轴向应变 `α·Δt`。
    pub dt_uniform: f64,
    /// **温度梯度** `ΔT_g = T(+y) − T(−y)`（K）；缺省 `0`。
    ///
    /// 沿局部 **+y**（截面高度方向），`+y` 侧更热为正；产生自由曲率
    /// `κ0 = −α·ΔT_g/h`（见模块文档"温度荷载"）。
    pub dt_gradient: f64,
    /// 截面高度 `h`（沿局部 **y** 方向，m）；`None` → 按 `sqrt(12·I/A)` 反算。
    ///
    /// 仅在温度梯度 ≠ 0 时使用；矩形截面用 [`Self::with_section_depth`] 显式给出
    /// 最稳妥（对非矩形截面，`sqrt(12·I/A)` 只是等效高度）。
    pub section_depth: Option<f64>,
    /// **均匀初始（无应力）应变** `ε0`（无量纲），即轴向预应力；缺省 `0`。
    ///
    /// 与均匀温度应变 `α·Δt` 力学等价，但**不经过线膨胀系数**（无量纲、`α`
    /// 可保持 0），因此预应力工况与温度工况可区分、可共存
    /// （`ε_eff = α·Δt + ε0`，等效节点荷载相加）。只支持沿杆长常数的均匀值。
    ///
    /// 符号：`ε0 < 0` = **预张**（无应力长度更短，轴力 `N > 0`）；
    /// `ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    pub eps0: f64,
    /// **最近一次自重装配**装入的一致节点荷载（全局分量，长度 6；空 = 无自重）。
    ///
    /// 装配层把 [`Element::self_weight`] 的返回值当作**真实外力**累加进 `f_applied`，
    /// 因此单元内力 `f_int = K·u` 里**不含**这份分布自重的贡献。端力恢复
    /// （[`Element::local_end_forces`]）必须把它扣掉才是物理端力 ——
    /// 否则固定端/跨中弯矩会按 `~1/n²`（`n` = 单元数）偏小，粗网格上偏不安全。
    ///
    /// 生命周期：`equivalent_nodal_loads()`（装配每个单元的第一步）清零，
    /// `self_weight()` 重新装入 —— 换工况（包括 `gravity = 0`）重新装配后不会残留。
    self_weight_applied: std::cell::RefCell<Vec<f64>>,
    /// **最近一次自重装配**的未凝聚局部一致节点荷载（长度 6；空 = 无自重）。
    ///
    /// 与 `self_weight_applied`（已凝聚、全局分量，供 `local_end_forces` 扣除）
    /// 生命周期完全一致，专供 `end_displacements` 回代被释放自由度的内部位移
    /// `u_b = K_bb⁻¹(f_b − K_ba·u_a)`（`self_weight_applied` 的被释放分量已清零，
    /// 不能作为 `f_b`）。
    self_weight_local_raw: std::cell::RefCell<Vec<f64>>,
}

impl Frame2D {
    /// 固结端平面框架单元。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, i: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            i,
            shear: None,
            releases: [Releases2D::fixed(), Releases2D::fixed()],
            udl: None,
            density: 0.0,
            alpha: 0.0,
            dt_uniform: 0.0,
            dt_gradient: 0.0,
            section_depth: None,
            eps0: 0.0,
            self_weight_applied: std::cell::RefCell::new(Vec::new()),
            self_weight_local_raw: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// 设置端部释放。
    pub fn with_releases(mut self, r1: Releases2D, r2: Releases2D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 设置剪切变形（Timoshenko）。
    ///
    /// `g` 为剪切模量（各向同性材料取 `G = E/(2(1+ν))`），`as_` 为剪切面积。
    /// `φ = 12·E·I/(G·A_s·L²)`；把 `as_` 设为 `f64::INFINITY` 即 `φ = 0`，
    /// 退化为 Euler–Bernoulli（与 `Frame3D::with_euler_bernoulli` 同口径）。
    pub fn with_shear(mut self, g: f64, as_: f64) -> Self {
        self.shear = Some((g, as_));
        self
    }

    /// 设置局部 y 方向的**均布**荷载（力/长度）。
    ///
    /// 等价于 [`Self::with_trap`]`(w, w)`；需要三角形/梯形荷载时改用
    /// [`Self::with_trap`]。
    pub fn with_udl(mut self, w: f64) -> Self {
        self.udl = Some((w, w));
        self
    }

    /// 设置局部 y 方向**线性分布荷载**：两端集度 `q1`（节点 1）、`q2`（节点 2）。
    ///
    /// 集度沿局部 **+y**，中间按 `q(s) = q1 + (q2 − q1)·s/L` 线性变化；
    /// `q1 == q2` 退化为均布（与 [`Self::with_udl`] **逐位一致**）。
    /// 一致节点荷载闭式与符号约定见 `frame3d` 模块文档
    /// "分布荷载的形函数与符号约定"（2D 的 `θz` 与 3D 的 `rz` 同号）。
    pub fn with_trap(mut self, q1: f64, q2: f64) -> Self {
        self.udl = Some((q1, q2));
        self
    }

    /// 设置材料密度。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置**线膨胀系数** `α`（1/K），用于温度荷载。
    ///
    /// `α` 是**单元级输入**（内核不要求 `Material` 结构体带 α，也不查表）：
    /// 同一个 `Frame2D` 的力学参数 `E/A/I` 与温度参数相互独立，
    /// 需要做温度工况时由建模层把材料 α 显式传进来。
    /// 单位：1/K；缺省 `0`（= 不参与温度荷载）。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// 设置**温度荷载状态**：均匀升温 `dt_uniform`（K）与温度梯度 `dt_gradient`（K）。
    ///
    /// * `dt_uniform` —— 沿截面常数，产生自由轴向应变 `α·dt_uniform`；
    /// * `dt_gradient = T(+y) − T(−y)` —— 沿局部 **+y**（截面高度方向），
    ///   `+y` 侧更热为正，产生自由曲率 `κ0 = −α·dt_gradient/h`。
    ///
    /// 单独的 `dt_gradient ≠ 0` 需要截面高度：优先 [`Self::with_section_depth`]，
    /// 否则按 `sqrt(12·I/A)` 反算（矩形截面精确）。闭式与符号见模块文档"温度荷载"。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        self
    }

    /// 设置**截面高度** `h`（沿局部 **y** 方向，m），温度梯度用。
    ///
    /// 对非矩形截面（工字钢等）请显式给出真实高度；不给出时按
    /// `h = sqrt(12·I/A)` 反算（只对矩形精确）。
    pub fn with_section_depth(mut self, h: f64) -> Self {
        self.section_depth = Some(h);
        self
    }

    /// 设置**均匀初始（无应力）应变** `ε0`（无量纲），即轴向预应力。
    ///
    /// 与 [`Self::with_temperature`] 的均匀分量力学等价（`ε0 ↔ α·Δt`），但
    /// **不经过线膨胀系数**（无量纲；`α` 可保持 0），因此预应力工况与温度工况
    /// 可区分，且可**共存**（`ε_eff = α·Δt + ε0`，等效节点荷载相加）。
    ///
    /// 符号：`ε0 < 0` = **预张**（无应力长度更短，轴力 `N > 0`）；
    /// `ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    ///
    /// 只支持沿杆长常数的均匀值；沿截面高度的梯度是曲率，不是轴向初应变。
    /// 完整说明与已知局限见模块文档"初始应变（预应力）"。
    pub fn with_initial_strain(mut self, eps0: f64) -> Self {
        self.eps0 = eps0;
        self
    }

    /// 初始应变是否**生效**（`ε0 != 0`）；`false` 时预应力分支被完全跳过，
    /// 保证与改造前**逐位一致**。
    pub fn initial_strain_active(&self) -> bool {
        self.eps0 != 0.0
    }

    /// 校验初始应变是有限值。
    fn check_initial_strain(&self) -> Result<()> {
        if !self.eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的初始应变 eps0 必须是有限值，实际 {}",
                self.id, self.eps0
            )));
        }
        Ok(())
    }

    /// 温度荷载是否**生效**（α 与温度都非零）。
    ///
    /// 用于"零温度逐位一致"：`false` 时整条热荷载分支被跳过。
    pub fn thermal_active(&self) -> bool {
        self.alpha != 0.0 && (self.dt_uniform != 0.0 || self.dt_gradient != 0.0)
    }

    /// 校验温度参数（有限值；梯度生效时截面高度可正定反算）。
    fn check_thermal(&self) -> Result<()> {
        if !self.alpha.is_finite() || !self.dt_uniform.is_finite() || !self.dt_gradient.is_finite()
        {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的温度参数必须是有限值：alpha = {}, dt_uniform = {}, dt_gradient = {}",
                self.id, self.alpha, self.dt_uniform, self.dt_gradient
            )));
        }
        if let Some(h) = self.section_depth {
            if !h.is_finite() || h <= 0.0 {
                return Err(FemError::Invalid(format!(
                    "frame2d {} 的截面高度必须是正的有限值，实际 {h}",
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// 温度梯度用的截面高度 `h`：显式值优先，否则矩形等效 `sqrt(12·I/A)`。
    fn effective_depth(&self) -> Result<f64> {
        if let Some(h) = self.section_depth {
            return Ok(h);
        }
        if self.a > 0.0 && self.i > 0.0 {
            Ok((12.0 * self.i / self.a).sqrt())
        } else {
            Err(FemError::Invalid(format!(
                "frame2d {} 有温度梯度但无截面高度：请用 with_section_depth(h) 显式给出，\
                 或提供正的 A、I 以按矩形等效 h = sqrt(12·I/A) 反算（A = {}, I = {}）",
                self.id, self.a, self.i
            )))
        }
    }

    /// 温度荷载的**局部等效节点荷载**（6 分量，`[u1,v1,θ1,u2,v2,θ2]`）。
    ///
    /// 闭式与符号见模块文档"温度荷载"：
    ///
    /// ```text
    ///   均匀：f[0] = −EA·α·Δt ,  f[3] = +EA·α·Δt
    ///   梯度：κ0 = −α·ΔT_g/h ,   f[2] = −EI·κ0 ,  f[5] = +EI·κ0
    /// ```
    ///
    /// 未生效（α 或温度为零）时返回全零，且**不执行任何浮点运算**。
    fn local_thermal_load(&self, _l: f64) -> Result<[f64; 6]> {
        let mut f = [0.0; 6];
        if !self.thermal_active() {
            return Ok(f);
        }
        self.check_thermal()?;
        // 均匀升温：自由轴向应变 ε0 = α·Δt，B = [−1/L, +1/L]
        let n0 = self.e * self.a * self.alpha * self.dt_uniform;
        f[0] = -n0;
        f[3] = n0;
        if self.dt_gradient != 0.0 {
            let h = self.effective_depth()?;
            let k0 = -self.alpha * self.dt_gradient / h;
            let ei = self.e * self.i;
            // ∫N″ds = [0, −1, 0, +1]（自由度 v1,θ1,v2,θ2）
            f[2] = -ei * k0;
            f[5] = ei * k0;
        }
        Ok(f)
    }

    /// 初始应变（预应力）的**局部等效节点荷载**（6 分量）。
    ///
    /// 均匀初始应变只进轴向：`f_pres = EA·ε0·[−1, 0, 0, +1, 0, 0]`
    /// （自由度 `u1, u2`）。于是 `f_int = K·u − f_th − f_pres`，受约束时
    /// 产生轴力 `N = −EA·ε0`。未生效时返回全零且**不执行任何浮点运算**。
    fn local_initial_strain_load(&self) -> Result<[f64; 6]> {
        let mut f = [0.0; 6];
        if !self.initial_strain_active() {
            return Ok(f);
        }
        self.check_initial_strain()?;
        let n0 = self.e * self.a * self.eps0;
        f[0] = -n0;
        f[3] = n0;
        Ok(f)
    }

    /// 单元长度。
    pub fn length(&self, ctx: &ElemCtx) -> Result<f64> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame2d {} has zero length",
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
        if self.releases[0].bending {
            v.push(2);
        }
        if self.releases[1].axial {
            v.push(3);
        }
        if self.releases[1].bending {
            v.push(5);
        }
        v
    }

    /// 局部刚度矩阵（6×6，含端部释放的凝聚结果，被释放行/列为 0）。
    fn local_stiffness(&self, l: f64) -> Vec<f64> {
        let n = 6;
        let mut k = vec![0.0; n * n];

        // 轴向：[EA/L, -EA/L; -EA/L, EA/L]
        let ea_l = self.e * self.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 3, -ea_l),
            (3, 0, -ea_l),
            (3, 3, ea_l),
        ] {
            k[i * n + j] += v;
        }

        // 弯曲：DOF [1, 2, 4, 5]
        //
        // ⚠️ Timoshenko 的 `1/(1+φ)` 因子**必须**乘在整体尺度上，不能只改
        // `(4+φ, 2−φ)` 两个对角元 —— 后者等价于把抗弯刚度放大 (1+φ) 倍。
        // 深梁实测：L=1.2、b=0.3、h=0.4、ν=0.2（φ=0.32）时悬臂挠度偏低 24.2%。
        // 正确形式见模块文档：`EI/(L³(1+φ)) · [12, 6L, …]`。
        // 与 `frame3d.rs` 的 `phi()` 同口径：`A_s = ∞` ⇒ φ = 0（Euler–Bernoulli 开关）。
        let ei = self.e * self.i;
        let (f0, f1, f2, f3, scale) = match self.shear {
            None => (12.0, 4.0, 2.0, 4.0, ei / (l * l * l)),
            Some((g, as_)) => {
                let phi = if as_.is_finite() {
                    12.0 * ei / (g * as_ * l * l)
                } else {
                    0.0
                };
                (
                    12.0,
                    4.0 + phi,
                    2.0 - phi,
                    4.0 + phi,
                    ei / (l * l * l * (1.0 + phi)),
                )
            }
        };
        let bb = [
            [f0, 6.0 * l, -f0, 6.0 * l],
            [6.0 * l, f1 * l * l, -6.0 * l, f2 * l * l],
            [-f0, -6.0 * l, f0, -6.0 * l],
            [6.0 * l, f2 * l * l, -6.0 * l, f3 * l * l],
        ];
        let idx = [1usize, 2, 4, 5];
        for (a, &ia) in idx.iter().enumerate() {
            for (b, &ib) in idx.iter().enumerate() {
                k[ia * n + ib] += scale * bb[a][b];
            }
        }
        k
    }

    /// 几何刚度的一致释放凝聚（与弹性刚度同一 `T`）。
    fn condense_geometric_local(&self, k: &[f64], g: &[f64]) -> Result<(Vec<f64>, Vec<usize>)> {
        let released = self.released_local_dofs();
        condense_matrix(k, 6, g, &released)
    }

    /// 全局变换矩阵 T（6×6，块对角）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 6]; 6]> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame2d {} has zero length",
                self.id
            )));
        }
        let (c, s) = (dx / l, dy / l);
        let r = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
        let mut t = [[0.0f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] = r[i][j];
                t[3 + i][3 + j] = r[i][j];
            }
        }
        Ok(t)
    }

    /// **局部一致节点荷载**（6 分量）：局部轴向均布 `qx` +
    /// 局部横向线性分布 `qy = (q1, q2)`。
    ///
    /// * 轴向均布：两端各 `qx·L/2`（无端弯矩）；
    /// * 横向分布：Hermite 一致荷载闭式（见 `frame3d::Frame3D::trapezoid_hermite`）
    ///
    ///   ```text
    ///     f_v1 = L(7q1 + 3q2)/20      f_θ1 = +L²(3q1 + 2q2)/60
    ///     f_v2 = L(3q1 + 7q2)/20      f_θ2 = −L²(2q1 + 3q2)/60
    ///   ```
    ///
    ///   `θ = dv/ds` 与本单元 `θz` 同号，故力矩分量**不取反**。
    ///   `q1 == q2` 时走均布分支，与改造前**逐位一致**。
    fn local_consistent_load(qx: f64, qy: (f64, f64), l: f64) -> [f64; 6] {
        let mut f = [0.0; 6];
        // 轴向
        f[0] = qx * l / 2.0;
        f[3] = qx * l / 2.0;
        // 横向（绕 z 弯曲）：θz = dv/ds
        if qy.0 == qy.1 {
            let q = qy.0;
            f[1] = q * l / 2.0;
            f[2] = q * l * l / 12.0;
            f[4] = q * l / 2.0;
            f[5] = -q * l * l / 12.0;
        } else {
            let (q1, q2) = qy;
            f[1] = l * (7.0 * q1 + 3.0 * q2) / 20.0;
            f[2] = l * l * (3.0 * q1 + 2.0 * q2) / 60.0;
            f[4] = l * (3.0 * q1 + 7.0 * q2) / 20.0;
            f[5] = -l * l * (2.0 * q1 + 3.0 * q2) / 60.0;
        }
        f
    }

    /// 局部横向分布荷载 + 温度 + 初始应变（预应力）的等效节点荷载（6 个分量）。
    ///
    /// 各分支未生效时**原样返回**上一级结果（不执行任何额外浮点运算 ⇒ 逐位一致）。
    /// 温度与初始应变可共存：都进轴向，等效荷载线性相加。
    fn local_equivalent_load(&self, l: f64) -> Result<Vec<f64>> {
        // 局部 +y 方向的分布荷载：q1（节点 1）→ q2（节点 2）线性变化
        let mut f = Self::local_consistent_load(0.0, self.udl.unwrap_or((0.0, 0.0)), l).to_vec();
        if self.thermal_active() {
            let th = self.local_thermal_load(l)?;
            for (fi, ti) in f.iter_mut().zip(th.iter()) {
                *fi += ti;
            }
        }
        if self.initial_strain_active() {
            let pr = self.local_initial_strain_load()?;
            for (fi, pi) in f.iter_mut().zip(pr.iter()) {
                *fi += pi;
            }
        }
        Ok(f)
    }

    /// 块对角正交变换：`K_global = Tᵀ · K_local · T`（6×6，`T` 为两个 `3×3` 旋转块）。
    ///
    /// 相比通用 `6×6` `mat_mul`（需 4 次堆分配）及 4 重循环，本实现完全在栈上完成，
    /// 零中间堆分配、计算量大幅降低，且与 `Tᵀ · K_local · T` 逐位等价。
    fn rotate_matrix_6x6(t: &[[f64; 6]; 6], kl: &[f64]) -> Vec<f64> {
        let mut tmp = [0.0f64; 36];
        for blk in 0..2 {
            let off = blk * 3;
            for i in 0..3 {
                let row = off + i;
                for j in 0..6 {
                    let mut s = 0.0;
                    for p in 0..3 {
                        s += t[off + p][row] * kl[(off + p) * 6 + j];
                    }
                    tmp[row * 6 + j] = s;
                }
            }
        }
        let mut out = vec![0.0f64; 36];
        for i in 0..6 {
            let row_off = i * 6;
            for blk in 0..2 {
                let off = blk * 3;
                for j in 0..3 {
                    let col = off + j;
                    let mut s = 0.0;
                    for p in 0..3 {
                        s += tmp[row_off + off + p] * t[off + p][col];
                    }
                    out[row_off + col] = s;
                }
            }
        }
        out
    }

    /// 块对角正交变换：`f_global = Tᵀ · f_local`（6 分量，零中间堆分配）。
    fn rotate_vec_6(t: &[[f64; 6]; 6], fl: &[f64]) -> [f64; 6] {
        let mut out = [0.0f64; 6];
        for blk in 0..2 {
            let off = blk * 3;
            for i in 0..3 {
                let row = off + i;
                let mut s = 0.0;
                for p in 0..3 {
                    s += t[off + p][row] * fl[off + p];
                }
                out[row] = s;
            }
        }
        out
    }

    /// 是否有任何端部释放（用于无释放快速路径）。
    #[inline]
    fn has_releases(&self) -> bool {
        self.releases[0].axial
            || self.releases[0].bending
            || self.releases[1].axial
            || self.releases[1].bending
    }

    /// 自重的一致节点荷载（局部坐标，6 分量）。
    ///
    /// 自重沿全局 −y（单位长度力 `w = ρ·A·g`）；投影到局部 x（轴向）与局部 y（横向）：
    /// `qx = −w·ex_y`、`qy = −w·ey_y`。竖直柱只有轴向分量，水平梁只有横向分量。
    fn local_self_weight(&self, t: &[[f64; 6]; 6], l: f64, g: f64) -> Vec<f64> {
        let w = self.density * self.a * g;
        let qx = -w * t[0][1];
        let qy = -w * t[1][1];
        Self::local_consistent_load(qx, (qy, qy), l).to_vec()
    }
}

/// 平面框架单元（[`Frame2D`] / `Frame2DCorotational`）对**模型**的校验。
///
/// 两者的 `comps` 恒为 `[0, 1, 2]`，含义是 `(u, v, θz)`，所以要求
///
/// 1. **`ndf == 3`**：`ndf > 3` 时分量 2 不再是转角。6 自由度（3D 框架）模型里
///    分量 0/1/2 是平动 `u/v/w`、转角 `θz` 在分量 5。此时装配不越界，但
///    2D 框架的"转角"刚度会加到 `w`（平动）上、`θz`（分量 2）由 `w` 驱动，
///    **静默错误**；
/// 2. **几何是 2D**（[`Model::dim`]`() == 2`）：`ndf = 3` 时分量 2 是转角，
///    但模型几何也可能声明成 `dim = 3`（3D 桁架体系），此时 2D 框架的
///    `θz` 语义与模型的空间维数矛盾。2D 框架请用
///    [`Model::new_with_dim`]`(3, 2)`（wasm：`newWithDim(3, 2)`）。
///
/// 结果**静默错误**，因此由 `Model::add_element`（[`Element::validate_model`]）
/// 显式拒绝。`unit` 用于错误消息（`"frame2d"` / `"frame2d_corot"`）。
///
/// ## 旧构造器 `Model::new(3)` 的兼容
///
/// [`Model::new`]`(3)` 的 `dim` 是**推导**出来的（`min(ndf, 3) = 3`），不是用户
/// 声明——旧代码里它既可能是 3D 桁架、也可能是 2D 框架。为保持既有 2D 框架
/// 模型（全部由 `Model::new(3)` 构造）可用，本守卫对**未声明** `dim` 的模型
/// 保持旧行为（`ndf == 3` 即接受），只对**显式声明** `dim != 2` 的模型拒绝。
/// 要消除 `ndf = 3` 的歧义并让桁架不污染 `θz`，请显式声明 `dim = 2`。
pub(crate) fn check_plane_frame_ndf(unit: &str, id: u32, model: &Model) -> Result<()> {
    let ndf = model.ndf;
    if ndf != 3 {
        return Err(FemError::Invalid(format!(
            "{unit} {id} 的自由度是 (u, v, θz)（comps = [0,1,2]），只在模型 ndf = 3 时语义正确；\
             当前模型 ndf = {ndf}。在 6 自由度（3D）模型里分量 2 是**平动 w**、不是转角 θz\
             （θz 在分量 5），装配不会越界，但 2D 框架的转角刚度会被加到平动 w 上、\
             结果静默算错（不报错）。平面问题请用 ndf = 3 的模型；3D 模型请改用 \
             Frame3D / Frame3DCorotational"
        )));
    }
    if model.dim() == 2 {
        return Ok(());
    }
    if !model.dim_is_declared() {
        // 旧构造器 Model::new(3)：dim 由 min(ndf, 3) 推导，未声明 → 保持旧行为
        return Ok(());
    }
    Err(FemError::Invalid(format!(
        "{unit} {id} 是**平面**单元（comps = [0,1,2] 表示 u, v, θz），但模型显式声明\
         几何空间维数 dim = {}（ndf = {ndf}）：平面框架要求 dim = 2。\
         请用 Model::new_with_dim(3, 2)（wasm：newWithDim(3, 2)）声明 2D 几何；\
         若结构确实是 3D，请改用 Frame3D / Frame3DCorotational",
        model.dim()
    )))
}

impl Element for Frame2D {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.a)
            .f64(self.i)
            .opt_pair_f64(self.shear)
            .bool(self.releases[0].axial)
            .bool(self.releases[0].bending)
            .bool(self.releases[1].axial)
            .bool(self.releases[1].bending)
            .finish()
    }
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2]
    }

    /// 平面框架要求 `ndf == 3` 且模型几何为 2D（`dim = 2`）；见
    /// [`check_plane_frame_ndf`] 的兼容说明。
    fn validate_model(&self, model: &Model) -> Result<()> {
        super::validate_positive("frame2d", self.id, "E", self.e)?;
        super::validate_positive("frame2d", self.id, "A", self.a)?;
        super::validate_positive("frame2d", self.id, "I", self.i)?;
        check_plane_frame_ndf("frame2d", self.id, model)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let l = self.length(ctx)?;
        let k_local = self.local_stiffness(l);
        let f_local = self.local_equivalent_load(l)?;

        // 端部释放：仅当存在释放时做静力凝聚；无释放时零拷贝直通（省去 6 次堆分配）。
        let (k_full, f_full) = if self.has_releases() {
            let released = self.released_local_dofs();
            let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released)?;
            let m = kept.len();
            let mut kf = vec![0.0; 36];
            let mut ff = vec![0.0; 6];
            for (i, &ki) in kept.iter().enumerate() {
                ff[ki] = f_cond[i];
                for (j, &kj) in kept.iter().enumerate() {
                    kf[ki * 6 + kj] = k_cond[i * m + j];
                }
            }
            (kf, ff)
        } else {
            (k_local, f_local)
        };

        // 全局变换：k_global = Tᵀ k_local T（利用 2×(3×3) 块对角结构，零中间堆分配）
        let t = self.transform(ctx)?;
        let k_global = Self::rotate_matrix_6x6(&t, &k_full);

        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // ⚠️ 关键：`ctx.local_u()` 取回的是**全局分量**（元素自由度顺序），
        // 必须与**全局刚度矩阵** k_global 配对使用。
        // 若改用局部刚度 k_full 直接乘全局位移，非轴对齐构件（斜杆、竖柱）的内力会全错，
        // 而位移仍然正确 —— 这类 bug 只在反力上暴露，极难察觉。
        let f_equiv_global = Self::rotate_vec_6(&t, &f_full);
        let u_global = ctx.local_u();
        let mut f_int = vec![0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += k_global[i * 6 + j] * u_global[j];
            }
            f_int[i] = s - f_equiv_global[i];
        }

        Ok((k_global, f_int))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 装配每单元的第一步：清掉上一个工况残留的自重一致荷载
        //（`gravity = 0` 时 `self_weight` 不会被调用，这里清不掉就会污染端力恢复）。
        self.self_weight_applied.borrow_mut().clear();
        self.self_weight_local_raw.borrow_mut().clear();
        let l = self.length(ctx)?;
        let f_local = self.local_equivalent_load(l)?;
        if !self.has_releases() {
            if f_local.iter().all(|&v| v == 0.0) {
                return Ok(vec![0.0; 6]);
            }
            let t = self.transform(ctx)?;
            return Ok(Self::rotate_vec_6(&t, &f_local).to_vec());
        }
        let released = self.released_local_dofs();
        let (_k_cond, f_cond, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_full = [0.0f64; 6];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
        }
        let t = self.transform(ctx)?;
        Ok(Self::rotate_vec_6(&t, &f_full).to_vec())
    }

    fn reset(&self) {
        self.self_weight_applied.borrow_mut().clear();
        self.self_weight_local_raw.borrow_mut().clear();
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        if f_global.len() != 6 {
            return Err(FemError::Dimension(format!(
                "frame2d {}: local_end_forces 输入长度 {} ≠ 6",
                self.id,
                f_global.len()
            )));
        }
        // 端力与位移用同一个 T 变换：f_local = T · f_global（T 正交）。
        // 被释放自由度的行/列在内力向量中已经为 0，变换后仍为 0。
        //
        // 自重是**分布荷载**：装配层把它的等效节点荷载当作外力加进了 `f_applied`，
        // 所以 `f_int = K·u` 里不含这份自重的弯曲贡献。恢复物理端力
        // `f_phys = K·u − f_selfweight` 必须扣掉它 —— 否则固定端/跨中弯矩会按
        // `~1/n²` 偏小（见字段 `self_weight_applied` 的文档）。
        let t = self.transform(ctx)?;
        let sw = self.self_weight_applied.borrow();
        let has_sw = sw.len() == 6;
        let mut out = vec![0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                let fj = f_global[j] - if has_sw { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 标准梁柱几何刚度（P-Δ）：轴力 N 引起横向刚度变化
        let released = self.released_local_dofs();
        let t = self.transform(ctx)?;
        // 轴向自由度 [0, 3] 在 `local_stiffness` 中与弯曲完全解耦：
        // 只有轴向释放时才需要通过 `end_displacements` 回代杆端真实轴向位移；
        // 仅弯曲释放或无释放时直接由节点位移旋转得到，既省去冗余求解又保证逐位一致。
        let ul = if self.releases[0].axial || self.releases[1].axial {
            let actual = self.end_displacements(ctx)?;
            let mut arr = [0.0f64; 6];
            arr.copy_from_slice(&actual[..6]);
            arr
        } else {
            let u_global = ctx.local_u();
            let mut arr = [0.0f64; 6];
            for i in 0..6 {
                let mut s = 0.0;
                for j in 0..6 {
                    s += t[i][j] * u_global[j];
                }
                arr[i] = s;
            }
            arr
        };
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2)).sqrt();
        // 轴力 N = EA·(ε_mech − ε0 − α·Δt)（拉正）；
        // ε0 = 0 且 α·Δt = 0 时与原实现逐位一致。
        let mut force = self.e * self.a * (ul[3] - ul[0]) / l;
        if self.initial_strain_active() {
            self.check_initial_strain()?;
            force -= self.e * self.a * self.eps0;
        }
        if self.alpha != 0.0 && self.dt_uniform != 0.0 {
            self.check_thermal()?;
            force -= self.e * self.a * self.alpha * self.dt_uniform;
        }
        let f = force / (30.0 * l);
        let l2 = l * l;
        let idx = [1usize, 2, 4, 5];
        let pat = [
            [36.0, 3.0 * l, -36.0, 3.0 * l],
            [3.0 * l, 4.0 * l2, -3.0 * l, -l2],
            [-36.0, -3.0 * l, 36.0, -3.0 * l],
            [3.0 * l, -l2, -3.0 * l, 4.0 * l2],
        ];
        let mut kl = vec![0.0f64; 36];
        for a in 0..4 {
            for b in 0..4 {
                kl[idx[a] * 6 + idx[b]] = f * pat[a][b];
            }
        }
        // 几何刚度按与弹性刚度相同的释放变换凝聚（只清零释放行列会漏掉内部
        // 释放转角对保留自由度的几何刚度贡献）。
        if !released.is_empty() {
            let raw_k = self.local_stiffness(l);
            let (condensed, kept) = self.condense_geometric_local(&raw_k, &kl)?;
            let m_kept = kept.len();
            let mut expanded = vec![0.0f64; 36];
            for (i, &ki) in kept.iter().enumerate() {
                for (j, &kj) in kept.iter().enumerate() {
                    expanded[ki * 6 + kj] = condensed[i * m_kept + j];
                }
            }
            kl = expanded;
        }
        Ok(Self::rotate_matrix_6x6(&t, &kl))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let f = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 || g == 0.0 {
            self.self_weight_applied.borrow_mut().clear();
            self.self_weight_local_raw.borrow_mut().clear();
            return Ok(f);
        }
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let f_local = self.local_self_weight(&t, l, g);
        // 端部释放：与局部均布荷载同一口径（静力凝聚，释放端弯矩为 0）
        let released = self.released_local_dofs();
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_cond = vec![0.0; 6];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        // 局部 → 全局：f_global = Tᵀ · f_local（与 equivalent_nodal_loads 同口径）
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 6, 6);
        let f_global = mat_mul(&t_t, 6, 6, &f_cond, 1);
        // 记下这份一致荷载：端力恢复要从 `K·u` 里扣掉它（见字段文档）；
        // 同时保存未凝聚的局部自重，供 `end_displacements` 回代释放端位移使用。
        *self.self_weight_applied.borrow_mut() = f_global.clone();
        *self.self_weight_local_raw.borrow_mut() = f_local;
        Ok(f_global)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let l = self.length(ctx)?;
        let half = 0.5 * self.density * self.a * l;
        // 平动自由度为分量 0/1 → 局部索引 0、1（节点1）与 3、4（节点2）
        m[0] += half;
        m[1] += half;
        m[3] += half;
        m[4] += half;
        Ok(m)
    }

    fn released_dofs(&self) -> Vec<bool> {
        let mut v = vec![false; 6];
        for &r in &self.released_local_dofs() {
            v[r] = true;
        }
        v
    }

    fn released_global_dofs(&self, coords: &[[f64; 3]]) -> Result<Vec<bool>> {
        let local = self.released_dofs();
        if coords.len() < 2 {
            return Ok(local);
        }
        let dx = coords[1][0] - coords[0][0];
        let dy = coords[1][1] - coords[0][1];
        let len = dx.hypot(dy);
        if len <= 1e-12 {
            return Ok(local);
        }
        let (c, s) = (dx / len, dy / len);
        let mut out = vec![false; 6];
        for end in 0..2 {
            let off = end * 3;
            out[off] = (c.abs() <= 1e-12 || local[off]) && (s.abs() <= 1e-12 || local[off + 1]);
            out[off + 1] = (s.abs() <= 1e-12 || local[off]) && (c.abs() <= 1e-12 || local[off + 1]);
            out[off + 2] = local[off + 2];
        }
        Ok(out)
    }

    /// 局部端位移（6 分量）：被释放自由度的分量回代 `u_b`
    /// （`K_bb·u_b = f_b − K_ba·u_a`），与"释放端力为 0"配套。
    ///
    /// 用于画变形图/内力图：被释放的节点自由度不进入方程组、位移恒为 0，
    /// 不等于构件端部的真实转角。框架 2D 无刚臂偏移，直接 `u_local = T·u_global`。
    fn end_displacements(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let u_global = ctx.local_u();
        let mut u_local = vec![0.0f64; 6];
        for (i, row) in t.iter().enumerate() {
            let mut s = 0.0;
            for (j, tij) in row.iter().enumerate() {
                s += tij * u_global[j];
            }
            u_local[i] = s;
        }
        let released = self.released_local_dofs();
        if released.is_empty() {
            return Ok(u_local);
        }
        // 一致节点荷载（含未凝聚的自重一致荷载，确保释放端 f_b 完整）
        let mut f = self.local_equivalent_load(l)?;
        let sw_raw = self.self_weight_local_raw.borrow();
        if sw_raw.len() == 6 {
            for (fi, si) in f.iter_mut().zip(sw_raw.iter()) {
                *fi += si;
            }
        }
        let k = self.local_stiffness(l);
        let ub = released_displacements(&k, &f, &released, &u_local)?;
        for (idx, &dof) in released.iter().enumerate() {
            u_local[dof] = ub[idx];
        }
        Ok(u_local)
    }

    fn set_local_distributed_load(&mut self, comp: usize, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的分布荷载集度必须是有限值：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        match comp {
            1 => self.udl = Some((q1, q2)),
            other => {
                return Err(FemError::Invalid(format!(
                    "frame2d {} 的局部分布荷载方向只能是 1（局部 y），实际 {other}",
                    self.id
                )))
            }
        }
        Ok(())
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的线膨胀系数必须是有限值，实际 {alpha}",
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的温度必须是有限值：dt_uniform = {dt_uniform}, \
                 dt_gradient = {dt_gradient}",
                self.id
            )));
        }
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        Ok(())
    }

    /// 在单元添加**之后**设置均匀初始应变（预应力），供建模层
    /// （wasm `setElementInitialStrain`）使用。语义与 builder
    /// [`Frame2D::with_initial_strain`] 完全相同；非有限值显式报 `INVALID_MODEL`。
    fn set_initial_strain(&mut self, eps0: f64) -> Result<()> {
        if !eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的初始应变 eps0 必须是有限值，实际 {eps0}",
                self.id
            )));
        }
        self.eps0 = eps0;
        Ok(())
    }

    /// 清除框架的全部荷载状态：局部 y 向分布荷载、温度（`dt_uniform` /
    /// `dt_gradient`）、初始应变 `eps0`，以及最近一次自重装配的缓存。
    ///
    /// 保留截面高度、`alpha`、释放、剪切参数、密度等结构/材料属性。
    fn clear_loads(&mut self) -> Result<()> {
        self.udl = None;
        self.dt_uniform = 0.0;
        self.dt_gradient = 0.0;
        self.eps0 = 0.0;
        self.self_weight_applied.borrow_mut().clear();
        self.self_weight_local_raw.borrow_mut().clear();
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>, dof_index: Vec<usize>) -> ElemCtx<'static> {
        let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new(dof_index));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 水平梁的局部刚度应与经典公式一致（Euler）
    #[test]
    fn local_stiffness_matches_theory() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3);
        let l = 5.0;
        let k = f.local_stiffness(l);
        let ea_l = 200e9 * 0.01 / 5.0;
        assert!((k[0] - ea_l).abs() / ea_l < 1e-12);
        let ei = 200e9 * 1.0e-3;
        let scale = ei / (l * l * l);
        // v1 行：k[1*6+1] = 12·scale
        assert!((k[7] - 12.0 * scale).abs() / (12.0 * scale) < 1e-12);
        // θ1 列：k[2*6+1] = 6L·scale
        assert!((k[13] - 6.0 * l * scale).abs() / (6.0 * l * scale) < 1e-12);
        // θ1-θ1：k[2*6+2] = 4L²·scale
        assert!((k[14] - 4.0 * l * l * scale).abs() / (4.0 * l * l * scale) < 1e-12);
    }

    /// Timoshenko 弯曲块必须带整体 `1/(1+φ)` 因子。
    ///
    /// 深梁算例（L=1.2、b=0.3、h=0.4、ν=0.2、φ=0.32）：漏乘该因子等价于把抗弯
    /// 刚度放大 1.32 倍，悬臂挠度偏低 24.2%（见 `tests/frame2d_timoshenko.rs`）。
    #[test]
    fn timoshenko_bending_block_has_shear_factor() {
        let (e, a, i, l) = (30e9, 0.12, 0.0016, 1.2);
        let (nu, as_) = (0.2, 5.0 / 6.0 * a);
        let g = e / (2.0 * (1.0 + nu));
        let phi: f64 = 12.0 * e * i / (g * as_ * l * l);
        assert!((phi - 0.32).abs() < 1e-12, "φ = {phi}");

        let f = Frame2D::new(1, [1, 2], e, a, i).with_shear(g, as_);
        let k = f.local_stiffness(l);
        // 弯曲 DOF [v1, θ1, v2, θ2] → 全局索引 [1, 2, 4, 5]
        let scale = e * i / (l * l * l * (1.0 + phi));
        assert!(
            (k[7] - 12.0 * scale).abs() / (12.0 * scale) < 1e-12,
            "k(v1,v1)"
        );
        assert!(
            (k[8] - 6.0 * l * scale).abs() / (6.0 * l * scale) < 1e-12,
            "k(v1,θ1)"
        );
        assert!(
            (k[14] - (4.0 + phi) * l * l * scale).abs() / ((4.0 + phi) * l * l * scale) < 1e-12,
            "k(θ1,θ1)"
        );
        assert!(
            (k[17] - (2.0 - phi) * l * l * scale).abs() / ((2.0 - phi) * l * l * scale) < 1e-12,
            "k(θ1,θ2)"
        );

        // A_s = ∞ ⇒ φ = 0 ⇒ 与 Euler–Bernoulli 完全一致（同一表达式，逐位相等）
        let euler = Frame2D::new(1, [1, 2], e, a, i).local_stiffness(l);
        let inf = f.with_shear(g, f64::INFINITY).local_stiffness(l);
        assert_eq!(inf, euler);
    }

    /// 刚体平移 + 刚体转动不产生内力
    #[test]
    fn rigid_body_motion_gives_no_internal_force() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3);
        let l = 5.0;
        let theta = 0.1;
        // 刚体转动：u = θ·(−y), v = θ·x
        let u = vec![0.0, 0.0, theta, 0.0, theta * l, theta];
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u, vec![0, 1, 2, 3, 4, 5]);
        let (_, f_int) = f.tangent(&c).unwrap();
        let scale = f.e * f.i / (l * l * l);
        for (i, v) in f_int.iter().enumerate() {
            let tol = 1e-9 * scale * l * l.max(1.0);
            assert!(v.abs() < tol, "f[{i}] = {v} 超过容差 {tol}");
        }
    }

    /// 均布荷载的等效节点荷载（局部）：wL/2 与 ±wL²/12
    #[test]
    fn udl_equivalent_nodal_loads() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3).with_udl(10.0);
        let l = 5.0;
        let c = ctx(
            [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![0.0; 6],
            vec![0, 1, 2, 3, 4, 5],
        );
        let f_eq = f.equivalent_nodal_loads(&c).unwrap();
        assert!((f_eq[1] - 10.0 * l / 2.0).abs() < 1e-12);
        assert!((f_eq[2] - 10.0 * l * l / 12.0).abs() < 1e-12);
        assert!((f_eq[4] - 10.0 * l / 2.0).abs() < 1e-12);
        assert!((f_eq[5] + 10.0 * l * l / 12.0).abs() < 1e-12);
    }

    /// 端部释放标记正确
    #[test]
    fn release_flags() {
        let f = Frame2D::new(1, [1, 2], 1.0, 1.0, 1.0)
            .with_releases(Releases2D::pin(), Releases2D::hinge());
        let r = f.released_dofs();
        assert!(r[0] && r[2] && r[5]);
        assert!(!r[3] && !r[1] && !r[4]);
    }

    /// 自重一致节点荷载（水平构件）：局部 y 向剪力 `wL/2` + 端弯矩 `∓wL²/12`。
    #[test]
    fn self_weight_local_vector_horizontal_member() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_density(rho);
        let c = ctx(
            [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![0.0; 6],
            (0..6).collect(),
        );
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&t, l, g);
        let w = rho * 0.01 * g;
        assert!((fl[1] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[2] + w * l * l / 12.0).abs() < 1e-12);
        assert!((fl[4] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[5] - w * l * l / 12.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if ![1usize, 2, 4, 5].contains(&i) {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
        assert!((fl[1] + fl[4] + w * l).abs() < 1e-12);
    }

    /// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`。
    #[test]
    fn self_weight_local_vector_vertical_member_is_axial() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_density(rho);
        let c = ctx(
            [[0.0, 0.0, 0.0], [0.0, l, 0.0]],
            vec![0.0; 6],
            (0..6).collect(),
        );
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&t, l, g);
        let w = rho * 0.01 * g;
        assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[3] + w * l / 2.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if i != 0 && i != 3 {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
    }

    /// 2D 几何刚度的端部释放凝聚必须与 `Tᵀ·K_g·T` 闭式解析一致：
    /// * 两端铰接：横向刚度 `K_{g,c}(v,v) = N/L`（简单清零会给出 `6N/(5L)`，错 20%）；
    /// * 单端铰接（释放 θ₂）：`K_{g,c}(v₂,v₂) = 6N/(5L)`、`K_{g,c}(θ₁,θ₁) = NL/5`、
    ///   `K_{g,c}(v₂,θ₁) = -N/5`（简单清零会错 50% / 100%）。
    #[test]
    fn geometric_stiffness_condensed_matches_closed_form() {
        let (e, a, i, l) = (200e9, 0.01, 1e-3, 5.0);
        let p = 1.0e6; // 压力 N = -p
        let du = -p * l / (e * a);
        let u = vec![0.0, 0.0, 0.0, du, 0.0, 0.0];
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u, (0..6).collect());

        // 1) 两端铰接：K_{g,c}(v1,v1) = K_{g,c}(v2,v2) = -P/L，K_{g,c}(v1,v2) = +P/L
        let both = Frame2D::new(1, [1, 2], e, a, i)
            .with_releases(Releases2D::hinge(), Releases2D::hinge());
        let kg = both.geometric_stiffness(&c).unwrap();
        let expect_v = -p / l;
        assert!(
            (kg[6 + 1] - expect_v).abs() / p < 1e-12,
            "两端铰接 K_g(v1,v1) = {}, 期望 {expect_v}",
            kg[6 + 1]
        );
        assert!(
            (kg[4 * 6 + 4] - expect_v).abs() / p < 1e-12,
            "两端铰接 K_g(v2,v2) = {}, 期望 {expect_v}",
            kg[4 * 6 + 4]
        );
        assert!(
            (kg[6 + 4] + expect_v).abs() / p < 1e-12,
            "两端铰接 K_g(v1,v2) = {}, 期望 {}",
            kg[6 + 4],
            -expect_v
        );
        for d in [2usize, 5] {
            for j in 0..6 {
                assert_eq!(kg[d * 6 + j], 0.0, "释放行 {d} 应为 0");
                assert_eq!(kg[j * 6 + d], 0.0, "释放列 {d} 应为 0");
            }
        }

        // 2) 单端铰接（释放 θ₂）：
        //    K_{g,c}(v2,v2) = 6N/(5L), K_{g,c}(θ1,θ1) = NL/5, K_{g,c}(v2,θ1) = -N/5
        let single = Frame2D::new(2, [1, 2], e, a, i)
            .with_releases(Releases2D::fixed(), Releases2D::hinge());
        let kg1 = single.geometric_stiffness(&c).unwrap();
        let n = -p;
        assert!(
            (kg1[4 * 6 + 4] - 1.2 * n / l).abs() / p < 1e-12,
            "单端铰接 K_g(v2,v2)"
        );
        assert!(
            (kg1[2 * 6 + 2] - n * l / 5.0).abs() / (p * l) < 1e-12,
            "单端铰接 K_g(θ1,θ1) = {}, 期望 {}",
            kg1[2 * 6 + 2],
            n * l / 5.0
        );
        assert!(
            (kg1[4 * 6 + 2] - (-n / 5.0)).abs() / p < 1e-12,
            "单端铰接 K_g(v2,θ1) = {}, 期望 {}",
            kg1[4 * 6 + 2],
            -n / 5.0
        );
        for r in 0..6 {
            for col in 0..6 {
                assert_eq!(
                    kg1[r * 6 + col].to_bits(),
                    kg1[col * 6 + r].to_bits(),
                    "K_g 应逐位对称"
                );
            }
        }
    }

    /// 轴向释放 + 均匀升温：杆件可自由膨胀，物理轴力 ≡ 0，几何刚度必须为零，
    /// 不能因为漏扣 `EA·α·Δt` 产生虚假拉力 `K_g`。
    #[test]
    fn geometric_stiffness_axial_release_with_uniform_temperature_is_zero() {
        let (e, a, i, l) = (200e9, 0.01, 1e-3, 4.0);
        let (alpha, dt) = (1.2e-5, 80.0);
        let f = Frame2D::new(1, [1, 2], e, a, i)
            .with_releases(
                Releases2D::fixed(),
                Releases2D {
                    axial: true,
                    bending: false,
                },
            )
            .with_thermal_expansion(alpha)
            .with_temperature(dt, 0.0);
        let c = ctx(
            [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![0.0; 6],
            (0..6).collect(),
        );
        let kg = f.geometric_stiffness(&c).unwrap();
        let scale = e * a * alpha * dt / l;
        for (idx, v) in kg.iter().enumerate() {
            assert!(
                v.abs() <= 1e-12 * scale,
                "轴向释放升温杆 K_g[{idx}] = {v} 应为 0（参考量级 {scale:.3e}）"
            );
        }
    }

    /// 两端铰接水平梁在自重下：`end_displacements` 必须带入未凝聚的局部自重 `f_b`，
    /// 回代得到经典简支梁端转角 `θ₁ = −wL³/(24EI)`、`θ₂ = +wL³/(24EI)`。
    #[test]
    fn end_displacements_both_hinges_under_self_weight_matches_theory() {
        let (e, a, i, rho, g, l) = (200e9, 0.02, 1e-3, 7850.0, 9.81, 6.0);
        let f = Frame2D::new(1, [1, 2], e, a, i)
            .with_density(rho)
            .with_releases(Releases2D::hinge(), Releases2D::hinge());
        let c = ctx(
            [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![0.0; 6],
            (0..6).collect(),
        );
        let _ = f.equivalent_nodal_loads(&c).unwrap();
        let _ = f.self_weight(&c, g).unwrap();
        let ed = f.end_displacements(&c).unwrap();
        let w = rho * a * g;
        let expect = w * l.powi(3) / (24.0 * e * i);
        assert!(
            (ed[2] + expect).abs() / expect < 1e-12,
            "左端转角 θ1 = {}, 期望 {}",
            ed[2],
            -expect
        );
        assert!(
            (ed[5] - expect).abs() / expect < 1e-12,
            "右端转角 θ2 = {}, 期望 {expect}",
            ed[5]
        );
    }
}
