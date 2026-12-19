//! **二维 / 三维弹性悬链线索单元**（`CatenaryCable`，Irvine / Jayaraman–Knudson 体系）。
//!
//! 本单元是严格基于 Lagrange 弧长坐标 `s ∈ [0, L_s]`（`L_s` 为无应力原长）的
//! **曲线弹性悬链线单元**，在单元内部通过闭式平衡–变形协调方程精确计入均布荷载与
//! 垂度效应，单根单元即可给出与多段密分桁架/索收敛极限一致的端力与一致切线刚度。
//!
//! 为什么独立于 [`crate::element::cable::Cable`]：
//! * `Cable` 是直线工程应变只受拉单元（无均布荷载、无单元内部垂度）；
//! * `CatenaryCable` 的原长 `L_s`、均布荷载矢量 `w`、局部牛顿协调求解与分析路径
//!   门禁均独立维护，不影响既有 `Cable` 逐位回归。
//!
//! # 1. 力学公式与符号约定
//!
//! 设节点 1、2 的变形后位置为 `x₁ = X₁ + u₁`、`x₂ = X₂ + u₂`，弦矢量
//! `ΔX = x₂ − x₁`，全局均布荷载矢量 `w = (w_x, w_y, w_z)`（单位 N/m，沿无应力
//! 弧长 `s ∈ [0, L_s]` 均布；2D 下 `w_z = 0`）。总分布荷载 `W = w · L_s`。
//!
//! 设节点 1、2 **作用在索上**的端力（即单元内力 `f_int = [F₁; F₂]`）为 `F₁`、`F₂`，
//! 索端张力矢量为 `a := T(0) = −F₁`、`b := T(L_s) = F₂ = a − W`。沿索任意处张力：
//!
//! ```text
//!   T(s) = a − w · s ,    F₁ + F₂ + W = 0
//! ```
//!
//! 由小应变线弹性本构 `dp/ds = 1 + |T(s)|/(EA)` 沿 `s ∈ [0, L_s]` 积分得弦矢量协调式：
//!
//! ```text
//!   X(a) = (L_s / (2EA))·(a + b)
//!        + ((T₀ − T₁) / |W|)·L_s·u_w
//!        + (L_s / |W|)·[asinh(α₀ / |t_⊥|) − asinh(α₁ / |t_⊥|)]·t_⊥
//! ```
//!
//! 其中 `u_w = W/|W|`、`α₀ = a·u_w`、`α₁ = b·u_w`、`t_⊥ = a − α₀ u_w`、
//! `T₀ = |a|`、`T₁ = |b|`。柔度矩阵 `J = ∂X/∂a = −∂X/∂F₁` 恒为对称正定阵，
//! 单元一致切线刚度矩阵为：
//!
//! ```text
//!   K₁₁ = J⁻¹ ,    K_t = [ K₁₁, −K₁₁ ; −K₁₁, K₁₁ ]
//! ```
//!
//! # 2. 退化分支（无奇异 / 无 `NaN`）
//!
//! * `|W| ≈ 0`：精确退化为直线紧索（`|ΔX| > L_s`）或松弛索（`|ΔX| ≤ L_s`，
//!   `f_int = 0`，横向加正则刚度 `k_reg = ratio·EA/L_s`）；
//! * `|W|` 极小或与弦线近似共线（`|t_⊥| → 0`）：采用 8 点 Gauss–Legendre 求积
//!   与无 `0/0` 抵消的恒等式 `(T₀ − T₁)/W = (α₀ + α₁)/(T₀ + T₁)`，避免有效数字损失；
//! * 仅在荷载完全平行于短弦且内部跨零张力点（折返垂挂头发丝构形）时加入极小横向正则，
//!   保证 `K_t` 始终可逆。
//!
//! # 3. 荷载口径与分析路径
//!
//! * 分布荷载支持两支独立累加：
//!   1. `distributed_load`（比例分布荷载）：随非线性求解器载荷因子 `λ` 缩放（`λ·w_prop`）；
//!   2. `dead_load`（恒定分布荷载，如永久自重）：固定按 `1.0·w_dead` 计入（`solve_static_nonlinear`
//!      中不随 `λ` 缩放，便于先有自重再加比例活载）。
//! * `nonlinear_equivalent_nodal_loads` 恒返回 **0**：分布荷载引起的支座端力已直接进入
//!   `tangent()` 返回的 `f_int = [F₁; F₂]`，从而保证自由节点平衡 `Σf_int = λF_applied`
//!   与全结构总平衡 `ΣR + ΣF_applied + ΣW_eff = 0`。
//! * v1 仅接入**几何非线性静力**（`solve_static_nonlinear` / `solve_static_nonlinear_from`）；
//!   线性静力、模态、屈曲、P-Δ、时程、弧长法、施工阶段与影响线显式返回 `NOT_IMPLEMENTED`。

use std::cell::{Cell, RefCell};

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 8 点 Gauss–Legendre 节点与权重（在 `[0, 1]` 区间已重映射的对称点对）。
const GL8_NODES: [f64; 8] = [
    0.019_855_071_751_231_884,
    0.101_666_761_293_186_64,
    0.237_233_795_041_835_5,
    0.408_282_678_752_175_1,
    0.591_717_321_247_825,
    0.762_766_204_958_164_5,
    0.898_333_238_706_813_4,
    0.980_144_928_248_768_1,
];
const GL8_WEIGHTS: [f64; 8] = [
    0.050_614_268_145_188_13,
    0.111_190_517_226_687_23,
    0.156_853_322_938_943_65,
    0.181_341_891_689_181,
    0.181_341_891_689_181,
    0.156_853_322_938_943_65,
    0.111_190_517_226_687_23,
    0.050_614_268_145_188_13,
];

/// 悬链线索状态（诊断用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatenaryState {
    /// 全段受拉（`min |T(s)| > 0`），正常弹性悬链线。
    Taut,
    /// 无分布荷载且弦长小于原长（`W = 0, |ΔX| ≤ L_s`），索完全松弛，力为 0。
    Slack,
}

/// 悬链线索求解快照：端力、最小/最大张力、状态。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatenaryResponse {
    /// 节点 1 作用在索上的力 `F₁ = -T(0)`（N，全局 3 分量，2D 下 `[2] == 0`）。
    pub end_force_1: [f64; 3],
    /// 节点 2 作用在索上的力 `F₂ = T(L_s)`（N，全局 3 分量，2D 下 `[2] == 0`）。
    pub end_force_2: [f64; 3],
    /// 节点 1 处张力大小 `|T(0)|`（N）。
    pub tension_1: f64,
    /// 节点 2 处张力大小 `|T(L_s)|`（N）。
    pub tension_2: f64,
    /// 索内最小张力（N，垂线以下极点若存在则取 `|t_⊥|`）。
    pub min_tension: f64,
    /// 状态（张紧/松弛）。
    pub state: CatenaryState,
}

/// 悬链线索结果恢复项（按单元携带编号与 [`CatenaryResponse`]）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatenaryElementResult {
    /// 单元编号。
    pub element: u32,
    /// 端力与张力响应。
    pub response: CatenaryResponse,
}

/// 二维 / 三维带分布荷载的弹性悬链线索单元。
#[derive(Debug, Clone)]
pub struct CatenaryCable {
    /// 单元编号。
    pub id: u32,
    nodes: [u32; 2],
    /// 弹性模量（Pa）。
    pub e: f64,
    /// 截面面积（m²）。
    pub a: f64,
    /// 无应力原长 `L_s`（m）。
    pub unstressed_length: f64,
    /// 材料密度（kg/m³）；用于 `lumped_mass`。
    pub density: f64,
    /// 比例均布荷载矢量 `[wx, wy, wz]`（N/m，沿无应力弧长，随载荷因子 `λ` 缩放）。
    pub distributed_load: [f64; 3],
    /// 恒定均布荷载矢量 `[wx, wy, wz]`（N/m，沿无应力弧长，不随 `λ` 缩放，如永久自重）。
    pub dead_load: [f64; 3],
    /// 松弛退化时的横向正则刚度比 `k_reg / (EA / L_s)`（缺省 `1e-6`）。
    residual_stiffness_ratio: f64,
    /// 使用的全局平动分量（`0..ndim`，`ndim` 为 `2` 或 `3`）。
    comps: Vec<usize>,
    /// 当前非线性荷载因子 `λ`（缺省 `1.0`）。
    load_factor: Cell<f64>,
    /// 已提交的端张力矢量 `a = T(0)`（用于暖启动局部 Newton）。
    committed_a: RefCell<Option<[f64; 3]>>,
    /// 当前试探的端张力矢量 `a = T(0)`。
    trial_a: RefCell<Option<[f64; 3]>>,
    /// 施工阶段出生时按实际安装弦长重算的无应力原长。
    ///
    /// `None` = 使用公开的 `unstressed_length`（一次性分析与普通索单元路径）。
    staged_l_s: Cell<Option<f64>>,
    /// 施工阶段使用的恒定分布荷载覆盖（含出生阶段自重）。
    ///
    /// `None` = 使用公开的 `dead_load`。比例荷载 `distributed_load` 始终来自
    /// 单元自身定义，不在这里覆盖。
    staged_dead_load: Cell<Option<[f64; 3]>>,
    /// 本单元是否已经完成过施工阶段出生准备（保证 [`Element::staged_prepare_birth`]
    /// 幂等）。
    staged_born: Cell<bool>,
}

impl CatenaryCable {
    /// 新建 2D 或 3D 弹性悬链线索单元。
    ///
    /// * `id` / `nodes` —— 单元编号与两个端点节点号；
    /// * `e` / `a` —— 弹性模量（Pa）与截面积（m²）；
    /// * `unstressed_length` —— 索的无应力原长 `L_s > 0`（m）；
    /// * `ndim` —— 空间维数（`2` 或 `3`）。
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        a: f64,
        unstressed_length: f64,
        ndim: usize,
    ) -> Self {
        Self {
            id,
            nodes,
            e,
            a,
            unstressed_length,
            density: 0.0,
            distributed_load: [0.0; 3],
            dead_load: [0.0; 3],
            residual_stiffness_ratio: 1e-6,
            comps: (0..ndim).collect(),
            load_factor: Cell::new(1.0),
            committed_a: RefCell::new(None),
            trial_a: RefCell::new(None),
            staged_l_s: Cell::new(None),
            staged_dead_load: Cell::new(None),
            staged_born: Cell::new(false),
        }
    }

    /// 由参考几何坐标与均匀初应变 `ε0` 构造悬链线索单元：
    /// `L_s = L₀ · (1 + ε0)`（`ε0 < 0` 为预张、`ε0 > 0` 为松弛余长）。
    pub fn from_initial_strain(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        a: f64,
        eps0: f64,
        ndim: usize,
        coords: [[f64; 3]; 2],
    ) -> Result<Self> {
        if !(2..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "catenary_cable {id} 的空间维数 ndim 必须为 2 或 3，实际 {ndim}"
            )));
        }
        if !eps0.is_finite() || eps0 <= -1.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {id} 的初应变 eps0 必须有限且 > -1，实际 {eps0}"
            )));
        }
        let mut l0_sq = 0.0;
        for i in 0..ndim {
            let d = coords[1][i] - coords[0][i];
            if !d.is_finite() {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {id} 节点坐标存在非有限值"
                )));
            }
            l0_sq += d * d;
        }
        let l0 = l0_sq.sqrt();
        if l0 <= 0.0 {
            return Err(FemError::DegenerateElement(format!(
                "catenary_cable {id} 初始节点重合（L₀ = {l0}）"
            )));
        }
        let l_s = l0 * (1.0 + eps0);
        let el = Self::new(id, nodes, e, a, l_s, ndim);
        el.validate()?;
        Ok(el)
    }

    /// 设置比例均布荷载 `[wx, wy, wz]`（N/m，随 `solve_static_nonlinear` 的 `λ` 缩放）。
    pub fn with_distributed_load(mut self, w: [f64; 3]) -> Self {
        self.distributed_load = w;
        self
    }

    /// 设置恒定均布荷载 `[wx, wy, wz]`（N/m，不随 `λ` 缩放，适合永久自重）。
    pub fn with_dead_load(mut self, w_dead: [f64; 3]) -> Self {
        self.dead_load = w_dead;
        self
    }

    /// 设置材料密度（kg/m³），用于 `lumped_mass`（自重荷载请同时设 `with_dead_load` 或 `with_gravity_self_weight`）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 将当前 `density` 在重力加速度 `g` 下的自重加入恒定荷载 `dead_load`（2D 沿 `−y`，3D 沿 `−z`）。
    pub fn with_gravity_self_weight(mut self, g: f64) -> Self {
        let axis = if self.comps.len() == 2 { 1 } else { 2 };
        self.dead_load[axis] -= self.density * self.a * g;
        self
    }

    /// 设置无荷载松弛状态的横向正则刚度比 `k_reg / (EA / L_s)`（缺省 `1e-6`）。
    pub fn with_residual_stiffness_ratio(mut self, ratio: f64) -> Self {
        self.residual_stiffness_ratio = ratio;
        self
    }

    /// 运行期覆盖分布荷载（N/m）：`proportional = true` 写入比例荷载，`false` 写入恒定荷载。
    pub fn set_distributed_load(&mut self, w: [f64; 3], proportional: bool) -> Result<()> {
        for &v in &w {
            if !v.is_finite() {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 的分布荷载分量必须有限，实际 {:?}",
                    self.id, w
                )));
            }
        }
        if proportional {
            self.distributed_load = w;
        } else {
            self.dead_load = w;
        }
        Ok(())
    }

    /// 空间维数（`2` 或 `3`）。
    pub fn ndim(&self) -> usize {
        self.comps.len()
    }

    /// 当前生效的无应力原长：施工阶段出生后可能已被重算，否则为公开的
    /// `unstressed_length`。
    fn effective_unstressed_length(&self) -> f64 {
        self.staged_l_s.get().unwrap_or(self.unstressed_length)
    }

    /// 当前生效的恒定分布荷载（施工阶段含自重覆盖，否则为公开的 `dead_load`）。
    fn effective_dead_load(&self) -> [f64; 3] {
        self.staged_dead_load.get().unwrap_or(self.dead_load)
    }

    /// 清除施工阶段的安装原长 / 自重覆盖，回到独立的一次性分析状态。
    fn clear_staged_installation(&self) {
        self.staged_l_s.set(None);
        self.staged_dead_load.set(None);
        self.staged_born.set(false);
    }

    /// 校验全部几何、材料与荷载参数。
    pub fn validate(&self) -> Result<()> {
        let ndim = self.comps.len();
        if !(2..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的空间维数 ndim 必须为 2 或 3，实际为 {ndim}",
                self.id
            )));
        }
        for (i, &c) in self.comps.iter().enumerate() {
            if c != i {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 的自由度分量必须为 0..{ndim}，实际 {:?}",
                    self.id, self.comps
                )));
            }
        }
        if !self.e.is_finite() || self.e <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的弹性模量 E 必须为正有限值，实际 {}",
                self.id, self.e
            )));
        }
        if !self.a.is_finite() || self.a <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的截面面积 A 必须为正有限值，实际 {}",
                self.id, self.a
            )));
        }
        if !self.unstressed_length.is_finite() || self.unstressed_length <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的无应力原长 L_s 必须为正有限值，实际 {}",
                self.id, self.unstressed_length
            )));
        }
        let staged_l_s = self.effective_unstressed_length();
        if !staged_l_s.is_finite() || staged_l_s <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的施工阶段无应力原长必须为正有限值，实际 {staged_l_s}",
                self.id
            )));
        }
        if !self.density.is_finite() || self.density < 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的密度必须是非负有限值，实际 {}",
                self.id, self.density
            )));
        }
        if !self.residual_stiffness_ratio.is_finite()
            || self.residual_stiffness_ratio < 0.0
            || self.residual_stiffness_ratio >= 1.0
        {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的正则刚度比必须满足 0 ≤ ratio < 1，实际 {}",
                self.id, self.residual_stiffness_ratio
            )));
        }
        for (name, v) in [
            ("distributed_load", &self.distributed_load),
            ("dead_load", &self.dead_load),
        ] {
            for &x in v {
                if !x.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "catenary_cable {} 的 {name} 存在非有限分量 {:?}",
                        self.id, v
                    )));
                }
            }
        }
        let staged_dead = self.effective_dead_load();
        if staged_dead.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的施工阶段恒定分布荷载存在非有限分量 {:?}",
                self.id, staged_dead
            )));
        }
        let lam = self.load_factor.get();
        if !lam.is_finite() {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的载荷因子 λ 非有限：{lam}",
                self.id
            )));
        }
        Ok(())
    }

    /// 当前有效均布荷载矢量（N/m，2D 下 `w_z = 0`）。
    fn effective_load(&self) -> [f64; 3] {
        let lam = self.load_factor.get();
        let nc = self.comps.len();
        let mut w = [0.0; 3];
        let dead = self.effective_dead_load();
        for i in 0..nc {
            w[i] = dead[i] + lam * self.distributed_load[i];
        }
        w
    }

    /// 变形后弦矢量 `ΔX = (x₂ + u₂) − (x₁ + u₁)`（扩展为 3 分量，2D 下 `ΔZ = 0`）。
    fn deformed_chord(&self, ctx: &ElemCtx) -> Result<[f64; 3]> {
        let nc = self.comps.len();
        if ctx.coords.len() != 2 || ctx.dof_index.len() != 2 * nc {
            return Err(FemError::Dimension(format!(
                "catenary_cable {} 期望 2 节点、{} 个自由度，实际 {} 节点、{} 自由度",
                self.id,
                2 * nc,
                ctx.coords.len(),
                ctx.dof_index.len()
            )));
        }
        let u = ctx.local_u();
        let mut dx = [0.0; 3];
        for i in 0..nc {
            let v = (ctx.coords[1][i] + u[nc + i]) - (ctx.coords[0][i] + u[i]);
            if !v.is_finite() {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 变形坐标非有限",
                    self.id
                )));
            }
            dx[i] = v;
        }
        Ok(dx)
    }

    /// 给定端张力矢量 `a = T(0)` 与总分布荷载 `W = w · L_s`，计算：
    /// `(X(a), J = ∂X/∂a)`，其中 `J` 为 3×3 对称正定柔度阵。
    fn eval_catenary_chord_and_flexibility(
        &self,
        a: [f64; 3],
        w_total: [f64; 3],
    ) -> ([f64; 3], [[f64; 3]; 3]) {
        let ea = self.e * self.a;
        let l_s = self.effective_unstressed_length();
        let w_mag = norm3(w_total);
        let b = sub3(a, w_total);
        let t0 = norm3(a);
        let t1 = norm3(b);

        // 弹性变形项：(L_s / (2 EA)) * (a + b) 与 (L_s / EA) * I
        let flex_el = l_s / ea;
        let mut x = scale3(add3(a, b), 0.5 * flex_el);
        let mut j = [
            [flex_el, 0.0, 0.0],
            [0.0, flex_el, 0.0],
            [0.0, 0.0, flex_el],
        ];

        // 若 W 相对张力较小或张力端点极小，改用 8 点 Gauss-Legendre 求积（无 W=0 或 0/0 奇异）
        let t_min = t0.min(t1);
        let t_max = t0.max(t1).max(1e-300);
        if w_mag <= 0.15 * t_min && t_min > 1e-12 * ea {
            let mut xg = [0.0; 3];
            let mut jg = [[0.0; 3]; 3];
            for k in 0..8 {
                let xi = GL8_NODES[k];
                let wt = GL8_WEIGHTS[k] * l_s;
                let ts = sub3(a, scale3(w_total, xi));
                let tm = norm3(ts);
                let inv_t = 1.0 / tm;
                let t_hat = scale3(ts, inv_t);
                for r in 0..3 {
                    xg[r] += wt * t_hat[r];
                    for c in 0..3 {
                        let proj = if r == c { 1.0 } else { 0.0 } - t_hat[r] * t_hat[c];
                        jg[r][c] += wt * inv_t * proj;
                    }
                }
            }
            x = add3(x, xg);
            for r in 0..3 {
                for c in 0..3 {
                    j[r][c] += jg[r][c];
                }
            }
            return (x, j);
        }

        // 解析悬链线分支（W_mag > 0）
        let uw = scale3(w_total, 1.0 / w_mag);
        let alpha0 = dot3(a, uw);
        let alpha1 = dot3(b, uw);
        let t_perp = sub3(a, scale3(uw, alpha0));
        let r_sq = dot3(t_perp, t_perp);
        let r = r_sq.sqrt();
        let inv_w = l_s / w_mag;

        // 1. 平行 w 分量：((T0 - T1) / W_mag) * L_s = L_s * (alpha0 + alpha1) / (T0 + T1)
        let denom_sum = (t0 + t1).max(1e-300);
        let x_par = l_s * (alpha0 + alpha1) / denom_sum;
        x = add3(x, scale3(uw, x_par));

        // 2. 垂直 w 分量与柔度积分
        // 先判断横向张力 r 是否退化（仅当同时满足 r 极小且沿程未跨零）
        if r <= 1e-13 * t_max {
            // 纯共线：若 alpha0 与 alpha1 同号，张力全段为正，可用 ln(|alpha0/alpha1|)
            if alpha0 * alpha1 > 0.0 {
                let i0 = inv_w * (alpha0.abs() / alpha1.abs()).ln();
                for p in 0..3 {
                    for q in 0..3 {
                        let p_perp = (if p == q { 1.0 } else { 0.0 }) - uw[p] * uw[q];
                        j[p][q] += i0 * p_perp;
                    }
                }
            } else {
                // 折返过零点（T(s)=0），横向刚度物理上退化，给定有限柔度上限以防奇异
                let i0 = inv_w * 30.0;
                for p in 0..3 {
                    for q in 0..3 {
                        let p_perp = (if p == q { 1.0 } else { 0.0 }) - uw[p] * uw[q];
                        j[p][q] += i0 * p_perp;
                    }
                }
            }
            return (x, j);
        }

        // 稳定求 I_sinh = asinh(alpha0/r) - asinh(alpha1/r)
        let i_sinh = stable_asinh_diff(alpha0, alpha1, r, t0, t1);
        let i0 = inv_w * i_sinh;
        x = add3(x, scale3(t_perp, i0));

        // 解析柔度矩阵：
        // J_geom = i0 * (I - uw⊗uw) + m_ww * (uw⊗uw - e2⊗e2) + m_w_perp * (uw⊗t_perp + t_perp⊗uw)
        let e2 = scale3(t_perp, 1.0 / r);
        let m_ww = inv_w * (alpha0 / t0 - alpha1 / t1);
        // 稳定计算 1/t0 - 1/t1 = (t1^2 - t0^2) / (t0 * t1 * (t0 + t1)) = -W*(alpha0+alpha1) / (t0*t1*(t0+t1))
        let m_w_perp = -l_s * (alpha0 + alpha1) / (t0 * t1 * (t0 + t1));

        for p in 0..3 {
            for q in 0..3 {
                let ident = if p == q { 1.0 } else { 0.0 };
                let p_perp = ident - uw[p] * uw[q];
                let j_geom = i0 * p_perp
                    + m_ww * (uw[p] * uw[q] - e2[p] * e2[q])
                    + m_w_perp * (uw[p] * t_perp[q] + t_perp[p] * uw[q]);
                j[p][q] += j_geom;
            }
        }
        (x, j)
    }

    /// 核心内部求解：给定变形后弦矢量 `dx` 与有效均布荷载 `w_eff`，
    /// 返回 `(F₁, F₂, J_or_K11_inv, K11, state, a_sol)`。
    fn solve_internal(&self, dx: [f64; 3], w_eff: [f64; 3]) -> Result<SolvedCatenary> {
        let ea = self.e * self.a;
        let l_s = self.effective_unstressed_length();
        let l_chord = norm3(dx);
        let w_total = scale3(w_eff, l_s);
        let w_mag = norm3(w_total);
        let k_ax = ea / l_s;

        // 退化 1：有效分布荷载为零 → 精确直线紧/松索
        let w_tol = 1e-13 * ea.max(1.0);
        if w_mag <= w_tol {
            if l_chord <= 1e-300 {
                return Err(FemError::DegenerateElement(format!(
                    "catenary_cable {} 在无分布荷载下两端点重合",
                    self.id
                )));
            }
            let n = scale3(dx, 1.0 / l_chord);
            if l_chord > l_s {
                let force = ea * (l_chord - l_s) / l_s;
                let geo = force / l_chord;
                let k11 = rank1_plus_perp(n, k_ax, geo);
                let a_sol = scale3(n, force);
                return Ok(SolvedCatenary {
                    f1: scale3(a_sol, -1.0),
                    f2: a_sol,
                    k11,
                    tension_1: force,
                    tension_2: force,
                    min_tension: force,
                    state: CatenaryState::Taut,
                    a_sol: Some(a_sol),
                });
            }
            // 松弛：端力精确为 0，横向正则化保证可解性
            let k_reg = self.residual_stiffness_ratio * k_ax;
            let k11 = rank1_plus_perp(n, k_ax, k_reg);
            return Ok(SolvedCatenary {
                f1: [0.0; 3],
                f2: [0.0; 3],
                k11,
                tension_1: 0.0,
                tension_2: 0.0,
                min_tension: 0.0,
                state: CatenaryState::Slack,
                a_sol: None,
            });
        }

        // 退化 2：弦线与荷载完全平行且明显短于原长（竖直对折垂挂，无唯一垂直平面）
        let uw = scale3(w_total, 1.0 / w_mag);
        let dx_par = dot3(dx, uw);
        let dx_perp = sub3(dx, scale3(uw, dx_par));
        let l_perp = norm3(dx_perp);
        if l_perp <= 1e-13 * l_s && l_chord < l_s * 0.999999 {
            // 对折垂挂平衡，F1 与 F2 等分荷载，轴向受拉/对折无垂直面刚度
            let half_w = scale3(w_total, -0.5);
            let k_reg = self.residual_stiffness_ratio * k_ax;
            let k11 = rank1_plus_perp(uw, k_ax, k_reg);
            let t_half = 0.5 * w_mag;
            return Ok(SolvedCatenary {
                f1: half_w,
                f2: half_w,
                k11,
                tension_1: t_half,
                tension_2: t_half,
                min_tension: 0.0,
                state: CatenaryState::Taut,
                a_sol: Some(scale3(half_w, -1.0)),
            });
        }

        // 初值生成：冷启动与暖启动择残差较小者
        let cold = self.initial_guess_a(dx, w_total, l_chord, w_mag, uw, dx_par, dx_perp, l_perp);
        let mut a = if let Some(warm) = *self.trial_a.borrow() {
            let (xc, _) = self.eval_catenary_chord_and_flexibility(cold, w_total);
            let (xw, _) = self.eval_catenary_chord_and_flexibility(warm, w_total);
            if norm3(sub3(xw, dx)) < norm3(sub3(xc, dx)) {
                warm
            } else {
                cold
            }
        } else {
            cold
        };

        let nc = self.comps.len();
        let tol = 1e-14 * l_s.max(l_chord);
        let mut solved = false;
        let mut last_j = [[0.0; 3]; 3];

        for _ in 0..80 {
            let (x, j) = self.eval_catenary_chord_and_flexibility(a, w_total);
            last_j = j;
            let r = sub3(x, dx);
            let r_norm = norm3(r);
            if r_norm <= tol {
                solved = true;
                break;
            }
            // 解 J * da = -r（在 2D 下仅解前 2×2 子块，保持 z 分量为 0）
            let da = if nc == 2 {
                solve_2x2_sym(j, [-r[0], -r[1]])?
            } else {
                solve_3x3(j, [-r[0], -r[1], -r[2]])?
            };

            // 回溯线搜索保证全局单调降低残差范数
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..20 {
                let a_next = [
                    a[0] + alpha * da[0],
                    a[1] + alpha * da[1],
                    if nc == 3 { a[2] + alpha * da[2] } else { 0.0 },
                ];
                let (x_next, _) = self.eval_catenary_chord_and_flexibility(a_next, w_total);
                let r_next_norm = norm3(sub3(x_next, dx));
                if r_next_norm < (1.0 - 1e-4 * alpha) * r_norm || r_next_norm <= tol {
                    a = a_next;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                // 接受小步尝试避免停滞
                a = [
                    a[0] + 0.05 * da[0],
                    a[1] + 0.05 * da[1],
                    if nc == 3 { a[2] + 0.05 * da[2] } else { 0.0 },
                ];
            }
        }

        if !solved {
            let (x, j) = self.eval_catenary_chord_and_flexibility(a, w_total);
            last_j = j;
            let r_norm = norm3(sub3(x, dx));
            if r_norm > 1e-9 * l_s.max(l_chord) {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 局部悬链线协调迭代未收敛（残差 {r_norm:.3e}）",
                    self.id
                )));
            }
        }

        let k11 = if nc == 2 {
            invert_2x2_as_3x3(last_j)?
        } else {
            invert_3x3(last_j)?
        };
        let b = sub3(a, w_total);
        let t0 = norm3(a);
        let t1 = norm3(b);
        let alpha0 = dot3(a, uw);
        let alpha1 = dot3(b, uw);
        let r_perp = norm3(sub3(a, scale3(uw, alpha0)));
        let min_tension = if alpha0 * alpha1 < 0.0 {
            r_perp
        } else {
            t0.min(t1)
        };

        Ok(SolvedCatenary {
            f1: scale3(a, -1.0),
            f2: b,
            k11,
            tension_1: t0,
            tension_2: t1,
            min_tension,
            state: CatenaryState::Taut,
            a_sol: Some(a),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn initial_guess_a(
        &self,
        dx: [f64; 3],
        w_total: [f64; 3],
        l_chord: f64,
        w_mag: f64,
        uw: [f64; 3],
        dx_par: f64,
        dx_perp: [f64; 3],
        l_perp: f64,
    ) -> [f64; 3] {
        let ea = self.e * self.a;
        let l_s = self.effective_unstressed_length();
        if l_chord >= l_s {
            let t_avg = (ea * (l_chord - l_s) / l_s).max(0.5 * w_mag);
            let n = scale3(dx, 1.0 / l_chord.max(1e-300));
            return add3(scale3(n, t_avg), scale3(w_total, 0.5));
        }
        // 松弛/有垂度弦：sinh(mu)/mu ≈ L_s / L_chord => mu ≈ sqrt(6*(L_s/L_chord - 1))
        let ratio = (l_s / l_chord.max(1e-12 * l_s)).max(1.0);
        let mu = (6.0 * (ratio - 1.0)).max(1e-6).sqrt().min(8.0);
        let h_perp = if l_perp > 1e-12 * l_s {
            (0.5 * w_mag * l_perp / (l_chord.max(1e-12 * l_s) * mu)).max(0.05 * w_mag)
        } else {
            0.05 * w_mag
        };
        let t_perp_guess = if l_perp > 1e-300 {
            scale3(dx_perp, h_perp / l_perp)
        } else {
            [0.0; 3]
        };
        let alpha_mid = if l_perp > 1e-12 * l_s {
            h_perp * (dx_par / l_perp)
        } else if dx_par < 0.0 {
            0.5 * w_mag
        } else {
            -0.5 * w_mag
        };
        let alpha0 = alpha_mid + 0.5 * w_mag;
        add3(t_perp_guess, scale3(uw, alpha0))
    }

    /// 返回当前状态下的悬链线完整力学响应（端力、端张力、最小张力、状态）。
    pub fn response(&self, ctx: &ElemCtx) -> Result<CatenaryResponse> {
        self.validate()?;
        let dx = self.deformed_chord(ctx)?;
        let w_eff = self.effective_load();
        let sol = self.solve_internal(dx, w_eff)?;
        Ok(CatenaryResponse {
            end_force_1: sol.f1,
            end_force_2: sol.f2,
            tension_1: sol.tension_1,
            tension_2: sol.tension_2,
            min_tension: sol.min_tension,
            state: sol.state,
        })
    }

    /// 在当前构形下沿无应力弧长等距采样 `n_points` 个全局空间点（含两端点，供绘制真实垂度或解析核验）。
    pub fn sample_points(&self, ctx: &ElemCtx, n_points: usize) -> Result<Vec<[f64; 3]>> {
        self.validate()?;
        if n_points < 2 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} sample_points 至少需要 2 个采样点，实际 {n_points}",
                self.id
            )));
        }
        let nc = self.comps.len();
        let dx = self.deformed_chord(ctx)?;
        let w_eff = self.effective_load();
        let sol = self.solve_internal(dx, w_eff)?;

        let u = ctx.local_u();
        let mut x1 = [0.0; 3];
        for i in 0..nc {
            x1[i] = ctx.coords[0][i] + u[i];
        }

        let Some(a_sol) = sol.a_sol else {
            // 无荷载松弛索返回两端直线插值
            let mut pts = Vec::with_capacity(n_points);
            for k in 0..n_points {
                let f = k as f64 / (n_points - 1) as f64;
                pts.push(add3(x1, scale3(dx, f)));
            }
            return Ok(pts);
        };

        let mut pts = Vec::with_capacity(n_points);
        let l_s = self.effective_unstressed_length();
        for k in 0..n_points {
            let f = k as f64 / (n_points - 1) as f64;
            if k == 0 {
                pts.push(x1);
            } else if k + 1 == n_points {
                pts.push(add3(x1, dx));
            } else {
                let s = f * l_s;
                let partial = Self::eval_catenary_partial(a_sol, w_eff, self.e * self.a, s);
                pts.push(add3(x1, partial));
            }
        }
        Ok(pts)
    }

    fn eval_catenary_partial(a: [f64; 3], w_eff: [f64; 3], ea: f64, s: f64) -> [f64; 3] {
        let w_total = scale3(w_eff, s);
        let w_mag = norm3(w_total);
        let b = sub3(a, w_total);
        let mut x = scale3(add3(a, b), 0.5 * s / ea);
        if w_mag == 0.0 {
            let t0 = norm3(a);
            if t0 > 0.0 {
                x = add3(x, scale3(a, s / t0));
            }
            return x;
        }
        let t0 = norm3(a);
        let t1 = norm3(b);
        if w_mag <= 0.15 * t0.min(t1) && t0.min(t1) > 1e-12 * ea {
            let mut xg = [0.0; 3];
            for k in 0..8 {
                let xi = GL8_NODES[k];
                let wt = GL8_WEIGHTS[k] * s;
                let ts = sub3(a, scale3(w_total, xi));
                let tm = norm3(ts);
                xg = add3(xg, scale3(ts, wt / tm));
            }
            return add3(x, xg);
        }
        let uw = scale3(w_total, 1.0 / w_mag);
        let alpha0 = dot3(a, uw);
        let alpha1 = dot3(b, uw);
        let t_perp = sub3(a, scale3(uw, alpha0));
        let r = norm3(t_perp);
        let x_par = s * (alpha0 + alpha1) / (t0 + t1).max(1e-300);
        x = add3(x, scale3(uw, x_par));
        if r > 1e-13 * t0.max(t1).max(1e-300) {
            let i0 = (s / w_mag) * stable_asinh_diff(alpha0, alpha1, r, t0, t1);
            x = add3(x, scale3(t_perp, i0));
        }
        x
    }
}

impl Element for CatenaryCable {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &self.comps
    }

    fn is_catenary_cable(&self) -> bool {
        true
    }

    fn set_load_factor(&self, lambda: f64) {
        self.load_factor.set(lambda);
    }

    fn set_catenary_distributed_load(&mut self, w: [f64; 3], proportional: bool) -> Result<()> {
        self.set_distributed_load(w, proportional)
    }

    fn staged_supported(&self) -> bool {
        true
    }

    /// 悬链线索使用实际全局位移，不用 `u − u_act`：安装无应力状态由
    /// 出生时按实际弦长重算的无应力原长表达（见 [`Self::staged_prepare_birth`]）。
    fn staged_uses_u_act(&self) -> bool {
        false
    }

    fn staged_prepare_birth(&self, ctx: &ElemCtx, gravity: f64) -> Result<()> {
        if self.staged_born.get() {
            return Ok(());
        }
        self.validate()?;
        if !gravity.is_finite() {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 出生阶段的自重加速度非有限值：{gravity}",
                self.id
            )));
        }
        let nc = self.comps.len();
        if ctx.coords.len() != 2 || ctx.dof_index.len() != 2 * nc {
            return Err(FemError::Dimension(format!(
                "catenary_cable {} 出生构形期望 2 节点、{} 个自由度，实际 {} 节点、{} 自由度",
                self.id,
                2 * nc,
                ctx.coords.len(),
                ctx.dof_index.len()
            )));
        }
        let u = ctx.local_u();
        let mut l_ref_sq = 0.0;
        let mut l_actual_sq = 0.0;
        for i in 0..nc {
            let d_ref = ctx.coords[1][i] - ctx.coords[0][i];
            let d_actual = d_ref + u[nc + i] - u[i];
            if !d_ref.is_finite() || !d_actual.is_finite() {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 的出生弦长存在非有限坐标",
                    self.id
                )));
            }
            l_ref_sq += d_ref * d_ref;
            l_actual_sq += d_actual * d_actual;
        }
        let l_ref = l_ref_sq.sqrt();
        let l_actual = l_actual_sq.sqrt();
        if !(l_ref > 0.0) || !l_ref.is_finite() {
            return Err(FemError::DegenerateElement(format!(
                "catenary_cable {} 的参考弦长为零或非有限值",
                self.id
            )));
        }
        if !(l_actual > 0.0) || !l_actual.is_finite() {
            return Err(FemError::DegenerateElement(format!(
                "catenary_cable {} 在安装构形下两端重合（实际弦长 {l_actual}）",
                self.id
            )));
        }

        // 初始应变 eps0 的符号约定保持不变：L_s / L_0 = 1 + eps0。出生时把
        // 无应力原长按实际安装弦长重算，等价于让 eps0 相对安装构形而不是
        // 设计构形；同一 id 在后续阶段的模型里由 export/import stage state 保留。
        let l_s = self.effective_unstressed_length() * (l_actual / l_ref);
        if !l_s.is_finite() || l_s <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的安装无应力原长非法：{l_s}",
                self.id
            )));
        }
        self.staged_l_s.set(Some(l_s));

        // 阶段自重是沿无应力弧长的恒定死荷载。与 with_gravity_self_weight 同口径：
        // 2D 沿 -y、3D 沿 -z。它不是 `self_weight` 节点力（那样会丢掉索的垂度）。
        let mut dead = self.effective_dead_load();
        if gravity != 0.0 {
            let axis = if nc == 2 { 1 } else { 2 };
            dead[axis] -= self.density * self.a * gravity;
        }
        self.staged_dead_load.set(Some(dead));
        self.staged_born.set(true);
        Ok(())
    }

    fn export_stage_state(&self) -> Option<Vec<f64>> {
        let l_s = self.effective_unstressed_length();
        let dead = self.effective_dead_load();
        Some(vec![l_s, dead[0], dead[1], dead[2]])
    }

    fn import_stage_state(&self, state: &[f64]) -> Result<()> {
        if state.len() != 4 {
            return Err(FemError::Dimension(format!(
                "catenary_cable {} 的施工阶段状态长度应为 4（L_s + 3 个恒定荷载分量），实际 {}",
                self.id,
                state.len()
            )));
        }
        for &value in state {
            if !value.is_finite() {
                return Err(FemError::Invalid(format!(
                    "catenary_cable {} 的施工阶段状态存在非有限值：{state:?}",
                    self.id
                )));
            }
        }
        let l_s = state[0];
        if l_s <= 0.0 {
            return Err(FemError::Invalid(format!(
                "catenary_cable {} 的施工阶段无应力原长必须为正，实际 {l_s}",
                self.id
            )));
        }
        self.staged_l_s.set(Some(l_s));
        self.staged_dead_load
            .set(Some([state[1], state[2], state[3]]));
        self.staged_born.set(true);
        Ok(())
    }

    fn catenary_response(&self, ctx: &ElemCtx) -> Result<Option<CatenaryResponse>> {
        self.response(ctx).map(Some)
    }

    fn catenary_sample_points(
        &self,
        ctx: &ElemCtx,
        n_points: usize,
    ) -> Result<Option<Vec<[f64; 3]>>> {
        self.sample_points(ctx, n_points).map(Some)
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        self.validate()?;
        let dx = self.deformed_chord(ctx)?;
        let w_eff = self.effective_load();
        let sol = self.solve_internal(dx, w_eff)?;
        *self.trial_a.borrow_mut() = sol.a_sol;
        Ok(())
    }

    fn commit(&self) {
        let a = *self.trial_a.borrow();
        *self.committed_a.borrow_mut() = a;
    }

    fn revert(&self) {
        let a = *self.committed_a.borrow();
        *self.trial_a.borrow_mut() = a;
    }

    fn reset(&self) {
        self.load_factor.set(1.0);
        *self.committed_a.borrow_mut() = None;
        *self.trial_a.borrow_mut() = None;
        self.clear_staged_installation();
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let dx = self.deformed_chord(ctx)?;
        let w_eff = self.effective_load();
        let sol = self.solve_internal(dx, w_eff)?;
        *self.trial_a.borrow_mut() = sol.a_sol;

        let nc = self.comps.len();
        let n_dof = 2 * nc;
        let mut k = vec![0.0; n_dof * n_dof];
        let mut f = vec![0.0; n_dof];

        for i in 0..nc {
            f[i] = sol.f1[i];
            f[nc + i] = sol.f2[i];
            for j in 0..nc {
                let val = sol.k11[i][j];
                k[i * n_dof + j] += val;
                k[i * n_dof + nc + j] -= val;
                k[(nc + i) * n_dof + j] -= val;
                k[(nc + i) * n_dof + nc + j] += val;
            }
        }
        Ok((k, f))
    }

    fn nonlinear_equivalent_nodal_loads(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 分布荷载引起的平衡力已直接包含在 `tangent()` 返回的端内力 `f_int = [F1; F2]` 中，
        // 这里必须返回 0 避免与 `assemble_trial` 抵消或重复计算。
        Ok(vec![0.0; 2 * self.comps.len()])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let nc = self.comps.len();
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let half = 0.5 * self.density * self.a * self.effective_unstressed_length();
        for i in 0..nc {
            m[i] += half;
            m[nc + i] += half;
        }
        Ok(m)
    }
}

impl crate::model::Model {
    /// 覆盖指定 `CatenaryCable` 单元的全局均布荷载 `[wx, wy, wz]`（N/m）。
    pub fn set_catenary_distributed_load(
        &mut self,
        id: u32,
        w: [f64; 3],
        proportional: bool,
    ) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_catenary_distributed_load(w, proportional)
    }

    /// 恢复模型中所有 `CatenaryCable` 单元在给定全局位移 `u` 下的端力、张力与状态。
    pub fn catenary_results(&self, u: &[f64]) -> Result<Vec<CatenaryElementResult>> {
        let n = self.n_dofs();
        if u.len() != n {
            return Err(FemError::Dimension(format!(
                "悬链线索结果恢复：位移向量长度 {} 与模型自由度数 {n} 不符",
                u.len()
            )));
        }
        let mut out = Vec::new();
        for element in &self.elements {
            if !element.is_catenary_cable() {
                continue;
            }
            let coords = self.element_coords(element.as_ref())?;
            let dof_index = self.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u,
                dof_index: &dof_index,
            };
            if let Some(response) = element.catenary_response(&ctx)? {
                out.push(CatenaryElementResult {
                    element: element.id(),
                    response,
                });
            }
        }
        Ok(out)
    }

    /// 沿指定 `CatenaryCable` 单元的无应力弧长等距采样 `n_points` 个全局空间点。
    pub fn sample_catenary_points(
        &self,
        id: u32,
        u: &[f64],
        n_points: usize,
    ) -> Result<Vec<[f64; 3]>> {
        let n = self.n_dofs();
        if u.len() != n {
            return Err(FemError::Dimension(format!(
                "悬链线采样：位移向量长度 {} 与模型自由度数 {n} 不符",
                u.len()
            )));
        }
        let element = self
            .elements
            .iter()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        let coords = self.element_coords(element.as_ref())?;
        let dof_index = self.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        element
            .catenary_sample_points(&ctx, n_points)?
            .ok_or(FemError::NotImplemented(
                "该单元不是悬链线索单元 CatenaryCable，不支持悬链线弧长采样",
            ))
    }
}

struct SolvedCatenary {
    f1: [f64; 3],
    f2: [f64; 3],
    k11: [[f64; 3]; 3],
    tension_1: f64,
    tension_2: f64,
    min_tension: f64,
    state: CatenaryState,
    a_sol: Option<[f64; 3]>,
}

/// 稳定计算 `asinh(alpha0 / r) - asinh(alpha1 / r)`，避免负参数时相消损失精度。
#[inline]
fn stable_asinh_diff(alpha0: f64, alpha1: f64, r: f64, t0: f64, t1: f64) -> f64 {
    // 借助恒等式 asinh(u) = ln(u + sqrt(1+u^2)) = sign(u) * ln((|u| + sqrt(1+u^2)))
    // 两项同正/同负或异号下使用 (t + |alpha|) / r 更稳健
    let l0 = ((t0 + alpha0.abs()) / r).ln().copysign(alpha0);
    let l1 = ((t1 + alpha1.abs()) / r).ln().copysign(alpha1);
    l0 - l1
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn rank1_plus_perp(n: [f64; 3], k_ax: f64, k_perp: f64) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let ident = if i == j { 1.0 } else { 0.0 };
            let nn = n[i] * n[j];
            m[i][j] = k_ax * nn + k_perp * (ident - nn);
        }
    }
    m
}

fn solve_2x2_sym(j: [[f64; 3]; 3], rhs: [f64; 2]) -> Result<[f64; 3]> {
    let a = j[0][0];
    let b = j[0][1];
    let d = j[1][1];
    let det = a * d - b * b;
    if !det.is_finite() || det.abs() <= 1e-300 {
        return Err(FemError::SingularMatrix(
            "catenary_cable 2D 柔度矩阵奇异".into(),
        ));
    }
    let inv_det = 1.0 / det;
    Ok([
        (d * rhs[0] - b * rhs[1]) * inv_det,
        (-b * rhs[0] + a * rhs[1]) * inv_det,
        0.0,
    ])
}

fn invert_2x2_as_3x3(j: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let a = j[0][0];
    let b = j[0][1];
    let d = j[1][1];
    let det = a * d - b * b;
    if !det.is_finite() || det.abs() <= 1e-300 {
        return Err(FemError::SingularMatrix(
            "catenary_cable 2D 柔度矩阵求逆奇异".into(),
        ));
    }
    let inv_det = 1.0 / det;
    Ok([
        [d * inv_det, -b * inv_det, 0.0],
        [-b * inv_det, a * inv_det, 0.0],
        [0.0, 0.0, 0.0],
    ])
}

fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Result<[f64; 3]> {
    let mut m = a;
    let mut r = b;
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = m[col][col].abs();
        for (row, r_row) in m.iter().enumerate().skip(col + 1) {
            if r_row[col].abs() > max_v {
                max_v = r_row[col].abs();
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-300 {
            return Err(FemError::SingularMatrix(
                "catenary_cable 3D 柔度矩阵奇异".into(),
            ));
        }
        if piv != col {
            m.swap(col, piv);
            r.swap(col, piv);
        }
        let inv = 1.0 / m[col][col];
        for row in (col + 1)..3 {
            let factor = m[row][col] * inv;
            m[row][col] = 0.0;
            for k in (col + 1)..3 {
                m[row][k] -= factor * m[col][k];
            }
            r[row] -= factor * r[col];
        }
    }
    let x2 = r[2] / m[2][2];
    let x1 = (r[1] - m[1][2] * x2) / m[1][1];
    let x0 = (r[0] - m[0][1] * x1 - m[0][2] * x2) / m[0][0];
    Ok([x0, x1, x2])
}

fn invert_3x3(j: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];
    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-300 {
        return Err(FemError::SingularMatrix(
            "catenary_cable 3D 柔度矩阵求逆奇异".into(),
        ));
    }
    let inv = 1.0 / det;
    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);
    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    Ok([
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_elastic_catenary_horizontal_matches_irvine_closed_form() {
        // Irvine 水平对称弹性悬链线检验：给定 H 与 q、L_s，用闭式解析式算出跨度 L，
        // 反过来校验 CatenaryCable 是否精确还原 H、V=qL_s/2 及中点垂度。
        let e: f64 = 2.0e11;
        let a: f64 = 1.0e-3;
        let ea = e * a;
        let q: f64 = 1_000.0; // N/m (-Y)
        let l_s: f64 = 102.0; // m
        let h_true: f64 = 120_000.0; // N
        let v_true: f64 = 0.5 * q * l_s; // 51,000 N
        let t_end_true = (h_true * h_true + v_true * v_true).sqrt();
        let l_true = (2.0 * h_true / q) * (q * l_s / (2.0 * h_true)).asinh() + h_true * l_s / ea;
        let mid_sag_true = (h_true / q) * ((q * l_s / (2.0 * h_true)).hypot(1.0) - 1.0)
            + q * l_s * l_s / (8.0 * ea);

        let cat = CatenaryCable::new(1, [1, 2], e, a, l_s, 2).with_distributed_load([0.0, -q, 0.0]);
        let coords = [[0.0, 0.0, 0.0], [l_true, 0.0, 0.0]];
        let u = [0.0; 4];
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &[0, 1, 2, 3],
        };
        let resp = cat.response(&ctx).unwrap();
        assert_eq!(resp.state, CatenaryState::Taut);
        assert!((resp.end_force_1[0] + h_true).abs() / h_true < 1e-12);
        assert!((resp.end_force_1[1] - v_true).abs() / v_true < 1e-12);
        assert!((resp.end_force_2[0] - h_true).abs() / h_true < 1e-12);
        assert!((resp.end_force_2[1] - v_true).abs() / v_true < 1e-12);
        assert!((resp.tension_1 - t_end_true).abs() / t_end_true < 1e-12);
        assert!((resp.min_tension - h_true).abs() / h_true < 1e-12);

        let pts = cat.sample_points(&ctx, 3).unwrap();
        let mid_y = pts[1][1];
        assert!(
            (-mid_y - mid_sag_true).abs() / mid_sag_true < 1e-11,
            "mid sag actual={}, expected={}",
            -mid_y,
            mid_sag_true
        );
    }

    #[test]
    fn tangent_matches_central_difference_in_3d() {
        let cat = CatenaryCable::new(1, [1, 2], 1.8e11, 2e-3, 30.8, 3)
            .with_distributed_load([120.0, -45.0, -850.0]);
        let coords = [[0.0, 0.0, 0.0], [28.0, 4.0, 3.0]];
        let u0 = [0.1, -0.05, 0.08, -0.12, 0.2, -0.15];
        let dof_index = [0, 1, 2, 3, 4, 5];
        let (k, _) = cat
            .tangent(&ElemCtx {
                coords: &coords,
                u: &u0,
                dof_index: &dof_index,
            })
            .unwrap();

        let eps = 1e-5;
        for col in 0..6 {
            let mut up = u0;
            let mut um = u0;
            up[col] += eps;
            um[col] -= eps;
            let (_, fp) = cat
                .tangent(&ElemCtx {
                    coords: &coords,
                    u: &up,
                    dof_index: &dof_index,
                })
                .unwrap();
            let (_, fm) = cat
                .tangent(&ElemCtx {
                    coords: &coords,
                    u: &um,
                    dof_index: &dof_index,
                })
                .unwrap();
            for row in 0..6 {
                let fd = (fp[row] - fm[row]) / (2.0 * eps);
                let ka = k[row * 6 + col];
                let scale = ka.abs().max(fd.abs()).max(1.0);
                assert!(
                    (ka - fd).abs() / scale < 1e-7,
                    "K[{row},{col}] 解析={ka:.9e}, 差分={fd:.9e}"
                );
            }
        }
    }

    #[test]
    fn zero_load_degenerates_to_straight_taut_and_slack_cable() {
        let cat = CatenaryCable::new(1, [1, 2], 2e11, 1e-4, 10.0, 3);
        let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let dof = [0, 1, 2, 3, 4, 5];

        // 张紧
        let ut = [0.0, 0.0, 0.0, 0.02, 0.0, 0.0];
        let (_, ft) = cat
            .tangent(&ElemCtx {
                coords: &coords,
                u: &ut,
                dof_index: &dof,
            })
            .unwrap();
        let n_exp = 2e11 * 1e-4 * 0.02 / 10.0;
        assert!((ft[3] - n_exp).abs() / n_exp < 1e-13);

        // 松弛
        let us = [0.0, 0.0, 0.0, -0.02, 0.0, 0.0];
        let (ks, fs) = cat
            .tangent(&ElemCtx {
                coords: &coords,
                u: &us,
                dof_index: &dof,
            })
            .unwrap();
        assert!(fs.iter().all(|v| v.abs() == 0.0));
        let k_reg = 1e-6 * 2e11 * 1e-4 / 10.0;
        assert!((ks[6 + 1] - k_reg).abs() / k_reg < 1e-13);
    }

    #[test]
    fn invalid_parameters_return_explicit_errors() {
        let bad = CatenaryCable::new(1, [1, 2], 0.0, 1e-4, 10.0, 3);
        assert!(matches!(bad.validate(), Err(FemError::Invalid(_))));
        let bad_dim = CatenaryCable::new(1, [1, 2], 2e11, 1e-4, 10.0, 1);
        assert!(matches!(bad_dim.validate(), Err(FemError::Invalid(_))));
        let bad_len = CatenaryCable::new(1, [1, 2], 2e11, 1e-4, -1.0, 3);
        assert!(matches!(bad_len.validate(), Err(FemError::Invalid(_))));
    }
}
