//! **张拉膜（只拉 + 预张力 + 几何非线性）** `tension_membrane4`。
//!
//! 4 结点平面膜单元，每结点 **3 个平动自由度**（`u, v, w`，`comps = [0,1,2]`），
//! 采用**总 Lagrangian（TL）** 格式：
//!
//! ```text
//!   X_a, x_a = X_a + u_a                 参考 / 当前构形（节点坐标）
//!   E_αβ = ½(u_α,β + u_β,α) + ½(u_k,α u_k,β)    Green–Lagrange 应变（面内分量）
//!   S    = D_plane · (E − E₀)             第二 Piola–Kirchhoff 应力（平面应力）
//!   f_int = ∫ Bᵀ·S·t dA₀                  B = ∂E/∂u（含位移梯度项）
//!   K     = ∫ Bᵀ·D·B·t dA₀  +  ∫ Gᵀ·S₂·G·t dA₀   材料 + 几何刚度
//! ```
//!
//! 其中 `S₂ = [[Sxx, Sxy], [Sxy, Syy]]`、`G_a = [∂N_a/∂x, ∂N_a/∂y]`。几何刚度项
//! **正是**预张力给横向（面外）位移提供刚度的来源：没有它，一块平的、只受面内
//! 膜刚度的膜在横向荷载下会是机构。
//!
//! ## 为什么不用 `membrane4_corotational`
//!
//! P4.2 的共旋纯膜把局部 `w / θx / θy / θz` 声明为**精确零刚度**并由装配层
//! 隐式固定（`suppressed_global_comps`），共旋框架由**节点转角**驱动。于是：
//!
//! * 横向自由度被固定 ⇒ 张拉膜无法承受风压 / 自重；
//! * 预张力产生的几何刚度只出现在转动列，而转动列被固定 ⇒ 一条刚度都拿不到。
//!
//! 张拉膜的传力**就是**"预张力 + 横向变形 → 几何刚度"，所以本单元改用只含
//! 平动的 TL 格式，自己装几何刚度，不经过共旋框架。
//!
//! ## 只拉（元素级主动集）与预张力
//!
//! 与 [`crate::element::cable::Cable`] 同一套策略（元素级 active set）：
//!
//! ```text
//!   对每个 2×2 Gauss 点：S = D(E − E₀)，求最大主应力 S₁
//!   元素**张紧**（Taut ）：所有 Gauss 点里 max S₁ > 0  —— 正常材料 + 几何刚度，
//!                          f_int = ∫BᵀS dA₀，S 含预张力（−D·E₀ 项）
//!   元素**松弛**（Slack）：max S₁ ≤ 0                 —— f_int = 0（绝不产生压力），
//!                          切线退化为 ratio·K_mat + 小对角正则（避免奇异）
//! ```
//!
//! **判据是元素级、不是褶皱（wrinkle）模型**：一块膜只要还有一个积分点的主应力
//! 为正，整块就按张紧处理；双向拉压混合时受压方向**不会**单独退化（真实膜会
//! 起皱、把压力方向完全卸掉）。这个近似在 UI、文档与报告里都明确写出，不伪装
//! 成褶皱模型。
//!
//! 预张力 `E₀`（面内初始/无应力应变，`εx₀, εy₀, γxy₀`）的**符号与索一致**：
//! **负值 = 预张**（无应力尺寸比几何尺寸小，受约束时受拉）。等双轴预张
//! `εx₀ = εy₀ = −ε` 时单位宽度预张力 `N₀ = E·t·ε/(1−ν)`；`ν = 0` 的单轴拉伸
//! 退化到经典的 `N = E·t·ε`。
//!
//! ## 荷载
//!
//! * **法向压力** `q3`（N/m²，沿**初始**局部 `+n`，死荷载）：风压；
//! * **面内牵引** `(q1, q2)`（N/m²，沿初始局部 `e1/e2`，死荷载）；
//! * **自重**：按 `ρ·t·A₀·g` 平均分配到 4 个结点（与 `shell4` 同口径）；
//! * 温度：**不支持**（TL 下温度自由应变的客观性未实现，显式 `NOT_IMPLEMENTED`）。
//!
//! ## 分析路径
//!
//! 只接入**非线性静力**（`solve_static_nonlinear*`）。线性静力 / 模态 / 屈曲 /
//! P-Δ / 时程 / 施工阶段 / 弧长法都在入口显式 `NOT_IMPLEMENTED`
//! （见 `Model::ensure_no_tension_membrane`）：只拉状态与预应力释放没有线性 /
//! 特征值语义，静默按线弹性算会给出"看起来完整、实际不追踪松弛"的结果。
//!
//! ## 已知局限（必须与结果一起读）
//!
//! * **元素级松弛，不是褶皱模型**：双向拉压混合时受压方向不会单独退化，
//!   膜力会偏高；真实褶皱需要正交异性 / 应力修正的褶皱本构，未实现；
//! * **St. Venant–Kirchhoff 材料**：小应变（≤ 1% 量级）可信；大应变会硬化过度；
//! * **无裁片 / 无焊缝 / 无气承内压**（MVP 范围外）；
//! * 4 结点双线性，弯曲主导的短波变形会剪切锁死（膜本身不应有弯曲主导工况）；
//! * 松弛判据用 **Green 应变 / 第二 Piola 应力**的主值，与工程应力主方向在
//!   中等转动下一致，但大转动下两者不完全相同（这是 TL 格式的固有口径）。

use super::local_axes::sap_area_axes_with_normal;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{Orthotropic2D, PlaneKind};

/// 2×2 Gauss 点坐标（±1/√3）。
const GP: f64 = 0.577_350_269_189_625_8;

/// 平面性判据（与 `shell4` / `shell4_corotational` 的纯板纯膜同式）。
const PLANAR_TOL: f64 = 1e-9;

/// 松弛状态下的正则刚度比 `ratio`（相对材料刚度尺度 `E·t`）。
const DEFAULT_RESIDUAL_RATIO: f64 = 1e-6;

/// 参考构形的局部正交基 `[e1, e2, n]` 与 4 结点局部面内坐标 `(frame, local_xy)`。
type LocalGeometry = ([[f64; 3]; 3], [[f64; 2]; 4]);

/// Gauss 点处的参考 Jacobian 信息：`(detJ, dN/dxy, d(x,y)/d(ξ,η))`。
type GaussJac = (f64, [[f64; 2]; 4], [[f64; 2]; 2]);

/// 张拉膜的受力状态（诊断 / 结果输出用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensionMembraneState {
    /// 张紧：至少一个积分点最大主应力为正，单元提供膜刚度与预张力。
    Taut,
    /// 松弛：所有积分点最大主应力 ≤ 0，单元内力恒为 0（绝不产生压力）。
    Slack,
}

/// **张拉膜单元（只拉 + 预张力 + 几何非线性）**，4 结点、每结点 3 个平动自由度。
#[derive(Debug, Clone)]
pub struct TensionMembrane4 {
    /// 单元编号。
    pub id: u32,
    /// 4 个结点号（沿周边顺序；右手定则给出初始局部法向 `+n`）。
    nodes: [u32; 4],
    /// 弹性模量（Pa）。
    pub e: f64,
    /// 泊松比。
    pub nu: f64,
    /// 厚度（m，必须 > 0）。
    pub thickness: f64,
    /// 材料密度（kg/m³；`> 0` 时参与自重与集中质量）。
    pub density: f64,
    /// 面内**初始（无应力）应变** `[εx₀, εy₀, γxy₀]`（单元局部坐标，无量纲）。
    ///
    /// **负值 = 预张**（与 [`crate::element::cable::Cable::eps0`] 同号）。
    /// `γxy₀` 是**工程剪应变**。
    pub prestrain: [f64; 3],
    /// 法向均布压力 `q3`（N/m²，沿**初始**局部 `+n`；死荷载）。
    pub pressure: Option<f64>,
    /// 局部面内均布牵引 `(q1, q2)`（N/m²，沿初始 `e1/e2`；死荷载）。
    pub membrane_load: Option<[f64; 2]>,
    /// 松弛状态的正则刚度比（相对材料刚度尺度 `E·t`，缺省 `1e-6`）。
    residual_stiffness_ratio: f64,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对局部 `e1` 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
}

/// 单个 Gauss 点的状态（内部复用）。
#[derive(Debug, Clone, Copy)]
struct GaussPoint {
    /// 参考构形 Jacobian 行列式（dA₀ = detJ·dξ·dη）。
    det_j: f64,
    /// 形函数对局部坐标的导数 `[dN_a/dx, dN_a/dy]`（参考构形）。
    dn: [[f64; 2]; 4],
    /// 当前构形的位移梯度 `u_{k,α}`：`grad[k][α]`（k = x,y,z；α = x,y）。
    grad: [[f64; 2]; 3],
    /// 第二 Piola–Kirchhoff 应力 `[S_xx, S_yy, S_xy]`（Pa，拉为正）。
    stress: [f64; 3],
}

impl TensionMembrane4 {
    /// 新建张拉膜单元。
    ///
    /// 缺省 `prestrain = [0,0,0]`、`density = 0`、无压力 / 面内牵引、
    /// `residual_stiffness_ratio = 1e-6`。构造器不校验参数；非法参数在
    /// [`TensionMembrane4::validate`] 与各装配入口返回 `INVALID_MODEL`（不 panic）。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes,
            e,
            nu,
            thickness,
            density: 0.0,
            prestrain: [0.0; 3],
            pressure: None,
            membrane_load: None,
            residual_stiffness_ratio: DEFAULT_RESIDUAL_RATIO,
            ortho: None,
        }
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }

    /// 设置材料密度（kg/m³），参与自重与集中质量。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置面内初始（无应力）应变 `[εx₀, εy₀, γxy₀]`（无量纲，**负值 = 预张**）。
    pub fn with_prestrain(mut self, ex: f64, ey: f64, gxy: f64) -> Self {
        self.prestrain = [ex, ey, gxy];
        self
    }

    /// 设置法向均布压力 `q3`（N/m²，正沿初始局部 `+n`；死荷载）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    /// 设置局部面内均布牵引 `(q1, q2)`（N/m²，沿初始局部 `e1/e2`；死荷载）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.membrane_load = Some([q1, q2]);
        self
    }

    /// 设置松弛状态的正则刚度比（缺省 `1e-6`；`0 ≤ ratio < 1`）。
    pub fn with_residual_stiffness_ratio(mut self, ratio: f64) -> Self {
        self.residual_stiffness_ratio = ratio;
        self
    }

    /// 正则刚度比。
    pub fn residual_stiffness_ratio(&self) -> f64 {
        self.residual_stiffness_ratio
    }

    /// 预张力是否生效（三分量至少一个非零）。
    pub fn prestrain_active(&self) -> bool {
        self.prestrain.iter().any(|&v| v != 0.0)
    }

    /// 校验全部数值参数（有限值 / 正值 / 范围）。
    ///
    /// 返回 [`FemError::Invalid`]（`INVALID_MODEL`），消息说明原因。
    pub fn validate(&self) -> Result<()> {
        match self.ortho {
            None => {
                if !self.e.is_finite() || self.e <= 0.0 {
                    return Err(FemError::Invalid(format!(
                        "tension_membrane4 {} 的弹性模量 E 必须是正的有限值，实际 {}",
                        self.id, self.e
                    )));
                }
                if !self.nu.is_finite() || self.nu <= -1.0 || self.nu >= 0.5 {
                    return Err(FemError::Invalid(format!(
                        "tension_membrane4 {} 的泊松比必须在 (−1, 0.5) 内，实际 {}",
                        self.id, self.nu
                    )));
                }
            }
            Some((o, angle)) => {
                if !angle.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "tension_membrane4 {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.id
                    )));
                }
                o.validate()?;
            }
        }
        if !self.thickness.is_finite() || self.thickness <= 0.0 {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的厚度必须是正的有限值（m），实际 {}",
                self.id, self.thickness
            )));
        }
        if !self.density.is_finite() || self.density < 0.0 {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的密度必须是非负有限值，实际 {}",
                self.id, self.density
            )));
        }
        for (i, v) in self.prestrain.iter().enumerate() {
            if !v.is_finite() {
                return Err(FemError::Invalid(format!(
                    "tension_membrane4 {} 的面内初始应变第 {i} 个分量必须是有限值，实际 {v}",
                    self.id
                )));
            }
            // 初始应变是**无应力**应变，|ε0| ≥ 1 没有物理意义（无应力尺寸为 0 或负）。
            if *v <= -1.0 {
                return Err(FemError::Invalid(format!(
                    "tension_membrane4 {} 的面内初始应变分量 {v} 必须 > −1（−1 对应零尺寸）",
                    self.id
                )));
            }
        }
        if let Some(q) = self.pressure {
            if !q.is_finite() {
                return Err(FemError::Invalid(format!(
                    "tension_membrane4 {} 的法向压力必须是有限值（N/m²），实际 {q}",
                    self.id
                )));
            }
        }
        if let Some([q1, q2]) = self.membrane_load {
            if !q1.is_finite() || !q2.is_finite() {
                return Err(FemError::Invalid(format!(
                    "tension_membrane4 {} 的面内牵引必须是有限值（N/m²），实际 ({q1}, {q2})",
                    self.id
                )));
            }
        }
        if !self.residual_stiffness_ratio.is_finite()
            || self.residual_stiffness_ratio < 0.0
            || self.residual_stiffness_ratio >= 1.0
        {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的松弛正则刚度比必须满足 0 ≤ ratio < 1，实际 {}",
                self.id, self.residual_stiffness_ratio
            )));
        }
        Ok(())
    }

    /// 2D 平面应力 D（3×3，行主序；第三分量是**工程剪应变**）。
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
                        "tension_membrane4 {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.id
                    )));
                }
                o.d_plane_rotated(PlaneKind::Stress, angle)
            }
        }
    }

    /// 参考构形的局部基与面内坐标。
    ///
    /// 返回 `(frame, local_xy)`：`frame` 的行是局部轴 `e1/e2/n` 在全局中的方向；
    /// `local_xy[a] = [(X_a − X_0)·e1, (X_a − X_0)·e2]`。
    ///
    /// 要求 4 点**平面**（`|e1·n| ≤ 1e-9`）：翘曲四边形的"面内"没有定义，膜也
    /// 没有横向弯曲刚度去承受翘曲。与 `shell4` 的纯板/纯膜同一条判据。
    fn geometry(&self, ctx: &ElemCtx) -> Result<LocalGeometry> {
        let p = ctx.coords;
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let scale = |a: [f64; 3], s: f64| [a[0] * s, a[1] * s, a[2] * s];

        let e1v = sub(p[1], p[0]);
        let l1 = norm(e1v);
        if l1 < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "tension_membrane4 {} 的 1–2 边长度为零",
                self.id
            )));
        }
        let e1 = scale(e1v, 1.0 / l1);
        // 法向用对角线叉积（对畸变四边形更稳，与 shell4 同式）。
        let d1 = sub(p[2], p[0]);
        let d2 = sub(p[3], p[1]);
        let raw = cross(d1, d2);
        let l3 = norm(raw);
        if l3 < 1e-300 || l3 <= 1e-14 * norm(d1) * norm(d2) {
            return Err(FemError::DegenerateElement(format!(
                "tension_membrane4 {} 四点共线（面积为零），无法确定法向",
                self.id
            )));
        }
        let n = scale(raw, 1.0 / l3);
        let planar = dot(e1, n);
        if planar.abs() > PLANAR_TOL {
            return Err(FemError::InclinedSurface(format!(
                "tension_membrane4 {} 不是平面四边形（|e1·n| = {:.6e} > {PLANAR_TOL:.0e}）：\
                 膜没有横向弯曲刚度，翘曲四边形无法定义面内变形。请改用 shell4，\
                 或把该面细分成平面网格",
                self.id,
                planar.abs()
            )));
        }
        let frame @ [e1, e2, _n] = sap_area_axes_with_normal(n, 0.0).ok_or_else(|| {
            FemError::DegenerateElement(format!("tension_membrane4 {} 法向退化", self.id))
        })?;
        let mut local = [[0.0f64; 2]; 4];
        for a in 0..4 {
            let r = sub(p[a], p[0]);
            local[a] = [dot(r, e1), dot(r, e2)];
        }
        Ok((frame, local))
    }

    /// 参考构形面积 `A₀ = ∫ detJ dξdη`（2×2 Gauss）。
    fn reference_area(&self, ctx: &ElemCtx) -> Result<f64> {
        let (_, local) = self.geometry(ctx)?;
        let mut area = 0.0;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                area += Self::det_j(&local, gx, gy)?.0.abs();
            }
        }
        Ok(area)
    }

    /// 参考构形在 Gauss 点 `(gx, gy)` 的 `detJ`、形函数导数与坐标导数。
    ///
    /// 返回 `(detJ, dn, xy_xi_eta)`，其中 `dn[a] = [dN_a/dx, dN_a/dy]`。
    fn det_j(local: &[[f64; 2]; 4], gx: f64, gy: f64) -> Result<GaussJac> {
        let mut xs = [0.0f64; 2]; // [x_ξ, x_η]
        let mut ys = [0.0f64; 2];
        for a in 0..4 {
            let (s, t) = SIGNS[a];
            let dxi = 0.25 * s * (1.0 + t * gy);
            let deta = 0.25 * t * (1.0 + s * gx);
            xs[0] += dxi * local[a][0];
            xs[1] += deta * local[a][0];
            ys[0] += dxi * local[a][1];
            ys[1] += deta * local[a][1];
        }
        let det = xs[0] * ys[1] - xs[1] * ys[0];
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement(
                "tension_membrane4 的参考 Jacobian 行列式为零（四边形自交或退化）".into(),
            ));
        }
        // [dN/dx, dN/dy] = [dN/dξ, dN/dη]·J⁻¹
        let mut dn = [[0.0f64; 2]; 4];
        for a in 0..4 {
            let (s, t) = SIGNS[a];
            let dxi = 0.25 * s * (1.0 + t * gy);
            let deta = 0.25 * t * (1.0 + s * gx);
            dn[a][0] = (dxi * ys[1] - deta * ys[0]) / det;
            dn[a][1] = (-dxi * xs[1] + deta * xs[0]) / det;
        }
        Ok((det, dn, [xs, ys]))
    }

    /// 把全局节点位移旋到参考局部基：`U_a = R·u_a`。
    fn local_displacements(&self, ctx: &ElemCtx, frame: &[[f64; 3]; 3]) -> Vec<[f64; 3]> {
        let u = ctx.local_u();
        let mut out = vec![[0.0f64; 3]; 4];
        for a in 0..4 {
            let g = [u[3 * a], u[3 * a + 1], u[3 * a + 2]];
            for k in 0..3 {
                out[a][k] = frame[k][0] * g[0] + frame[k][1] * g[1] + frame[k][2] * g[2];
            }
        }
        out
    }

    /// 评估当前构形：几何、Gauss 点应变 / 应力、元素级松弛判据。
    fn evaluate(&self, ctx: &ElemCtx) -> Result<Evaluation> {
        self.validate()?;
        let (frame, local) = self.geometry(ctx)?;
        let ul = self.local_displacements(ctx, &frame);
        let d = self.d_plane()?;
        let eps0 = self.prestrain;
        let mut area = 0.0f64;
        let mut gauss = Vec::with_capacity(4);
        let mut sum_stress = [0.0f64; 3];
        let mut max_principal = f64::NEG_INFINITY;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (det, dn, _) = Self::det_j(&local, gx, gy)?;
                // 位移梯度 u_{k,α}
                let mut grad = [[0.0f64; 2]; 3];
                for a in 0..4 {
                    for k in 0..3 {
                        grad[k][0] += dn[a][0] * ul[a][k];
                        grad[k][1] += dn[a][1] * ul[a][k];
                    }
                }
                // Green–Lagrange 面内应变（含横向位移梯度项）
                let exx = grad[0][0]
                    + 0.5
                        * (grad[0][0] * grad[0][0]
                            + grad[1][0] * grad[1][0]
                            + grad[2][0] * grad[2][0]);
                let eyy = grad[1][1]
                    + 0.5
                        * (grad[0][1] * grad[0][1]
                            + grad[1][1] * grad[1][1]
                            + grad[2][1] * grad[2][1]);
                let gxy = grad[0][1]
                    + grad[1][0]
                    + (grad[0][0] * grad[0][1] + grad[1][0] * grad[1][1] + grad[2][0] * grad[2][1]);
                let em = [exx - eps0[0], eyy - eps0[1], gxy - eps0[2]];
                let mut stress = [0.0f64; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        stress[r] += d[r * 3 + c] * em[c];
                    }
                }
                // 主应力（平面应力）：S₁,₂ = (Sxx+Syy)/2 ± √(((Sxx−Syy)/2)² + Sxy²)
                let mid = 0.5 * (stress[0] + stress[1]);
                let rad = (0.25 * (stress[0] - stress[1]) * (stress[0] - stress[1])
                    + stress[2] * stress[2])
                    .sqrt();
                let principal = [mid + rad, mid - rad];
                max_principal = max_principal.max(principal[0]);
                for k in 0..3 {
                    sum_stress[k] += stress[k] * det.abs();
                }
                area += det.abs();
                gauss.push(GaussPoint {
                    det_j: det,
                    dn,
                    grad,
                    stress,
                });
            }
        }
        if area <= 0.0 {
            return Err(FemError::DegenerateElement(format!(
                "tension_membrane4 {} 的参考面积为 {area}（必须 > 0）",
                self.id
            )));
        }
        // 元素级判据：所有积分点最大主应力都 ≤ 0 才算松弛。
        let taut = max_principal > 0.0;
        let mut avg = [0.0f64; 3];
        for k in 0..3 {
            avg[k] = sum_stress[k] / area;
        }
        Ok(Evaluation {
            area,
            gauss,
            taut,
            avg_stress: avg,
        })
    }

    /// 局部 `B` 矩阵：`B[a]` 是 3×3，把节点 a 的局部平动增量映射到
    /// `δ[E_xx, E_yy, γ_xy]`。
    fn b_matrix(&self, gp: &GaussPoint, a: usize) -> [[f64; 3]; 3] {
        let gx = gp.grad[0][0];
        let gy = gp.grad[1][0];
        let gz = gp.grad[2][0];
        let hx = gp.grad[0][1];
        let hy = gp.grad[1][1];
        let hz = gp.grad[2][1];
        let bx = gp.dn[a][0];
        let by = gp.dn[a][1];
        [
            // E_xx = u_x,x + ½(u_x,x² + u_y,x² + u_z,x²)
            [(1.0 + gx) * bx, gy * bx, gz * bx],
            // E_yy = u_y,y + ½(u_x,y² + u_y,y² + u_z,y²)
            [hx * by, (1.0 + hy) * by, hz * by],
            // γ_xy = u_x,y + u_y,x + (u_x,x u_x,y + u_y,x u_y,y + u_z,x u_z,y)
            [
                (1.0 + gx) * by + hx * bx,
                gy * by + (1.0 + hy) * bx,
                gz * by + hz * bx,
            ],
        ]
    }

    /// 法向压力 + 面内牵引的**等效节点荷载**（全局分量，长度 12）。
    ///
    /// 死荷载：方向取**初始**局部 `+n` / `e1` / `e2`，按 `A₀/4` 平均到 4 个结点
    /// （与 `Shell4` 的 `pressure` / `self_weight` 同口径）。
    fn distributed_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let area = self.reference_area(ctx)?;
        let (frame, _) = self.geometry(ctx)?;
        let mut f = vec![0.0f64; 12];
        let mut traction = [0.0f64; 3];
        if let Some(q) = self.pressure {
            for k in 0..3 {
                traction[k] += q * frame[2][k];
            }
        }
        if let Some([q1, q2]) = self.membrane_load {
            for k in 0..3 {
                traction[k] += q1 * frame[0][k] + q2 * frame[1][k];
            }
        }
        let share = area / 4.0;
        for a in 0..4 {
            for k in 0..3 {
                f[3 * a + k] = share * traction[k];
            }
        }
        Ok(f)
    }

    /// 预应变的**线性化等效节点荷载** `∫B₀ᵀ·D·E₀ dA₀`（全局分量，长度 12）。
    ///
    /// 只供 `solve_linear` 一类的线性入口使用；非线性装配里预应变是**内力**，
    /// 松弛时必须消失，因此不放进 `nonlinear_equivalent_nodal_loads`。
    fn reference_prestrain_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 12];
        if !self.prestrain_active() {
            return Ok(f);
        }
        let d = self.d_plane()?;
        let (frame, local) = self.geometry(ctx)?;
        let mut s0 = [0.0f64; 3];
        for r in 0..3 {
            for c in 0..3 {
                s0[r] += d[r * 3 + c] * self.prestrain[c];
            }
        }
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (det, dn, _) = Self::det_j(&local, gx, gy)?;
                for a in 0..4 {
                    // u = 0 处的 B 只有线性项
                    let bx = dn[a][0];
                    let by = dn[a][1];
                    let bl = [[bx, 0.0, 0.0], [0.0, by, 0.0], [by, bx, 0.0]];
                    let mut floc = [0.0f64; 3];
                    for k in 0..3 {
                        for r in 0..3 {
                            floc[k] += bl[k][r] * s0[r];
                        }
                    }
                    for k in 0..3 {
                        // 局部 → 全局：f_global = Rᵀ·f_local
                        f[3 * a + k] += det.abs()
                            * self.thickness
                            * (frame[0][k] * floc[0]
                                + frame[1][k] * floc[1]
                                + frame[2][k] * floc[2]);
                    }
                }
            }
        }
        Ok(f)
    }

    /// 当前状态（张紧 / 松弛）。
    pub fn state(&self, ctx: &ElemCtx) -> Result<TensionMembraneState> {
        Ok(if self.evaluate(ctx)?.taut {
            TensionMembraneState::Taut
        } else {
            TensionMembraneState::Slack
        })
    }

    /// 元素级**平均膜力** `[Nx, Ny, Nxy]`（N/m，拉为正；松弛时恒为 0）。
    ///
    /// 口径：2×2 Gauss 点应力按 `detJ` 面积加权平均 × 厚度。这是元素级近似的
    /// 代表值（不是逐点场），与结果面板的"每个面一个值"一致。
    pub fn membrane_forces(&self, ctx: &ElemCtx) -> Result<[f64; 3]> {
        let ev = self.evaluate(ctx)?;
        if !ev.taut {
            return Ok([0.0; 3]);
        }
        Ok([
            ev.avg_stress[0] * self.thickness,
            ev.avg_stress[1] * self.thickness,
            ev.avg_stress[2] * self.thickness,
        ])
    }

    /// 元素级平均应力 `[σx, σy, τxy]`（Pa，拉为正；松弛时恒为 0）。
    pub fn membrane_stress(&self, ctx: &ElemCtx) -> Result<[f64; 3]> {
        let ev = self.evaluate(ctx)?;
        if !ev.taut {
            return Ok([0.0; 3]);
        }
        Ok(ev.avg_stress)
    }

    /// 元素级平均主应力 `[σ₁, σ₂]`（Pa；松弛时恒为 0）。
    pub fn principal_stresses(&self, ctx: &ElemCtx) -> Result<[f64; 2]> {
        let ev = self.evaluate(ctx)?;
        if !ev.taut {
            return Ok([0.0; 2]);
        }
        let s = ev.avg_stress;
        let mid = 0.5 * (s[0] + s[1]);
        let rad = (0.25 * (s[0] - s[1]) * (s[0] - s[1]) + s[2] * s[2]).sqrt();
        Ok([mid + rad, mid - rad])
    }

    /// 参考构形面积（m²）——结果/诊断用。
    pub fn area(&self, ctx: &ElemCtx) -> Result<f64> {
        self.reference_area(ctx)
    }
}

/// 四边形的 ±1 结点符号（与 `Shell4` 的结点顺序一致：1→2→3→4 沿周边）。
const SIGNS: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];

/// 一次评估的结果。
struct Evaluation {
    /// 参考面积（m²）。
    area: f64,
    /// 4 个 Gauss 点。
    gauss: Vec<GaussPoint>,
    /// 元素是否张紧。
    taut: bool,
    /// 面积加权平均应力。
    avg_stress: [f64; 3],
}

impl Element for TensionMembrane4 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .array_f64(&self.prestrain)
            .f64(self.residual_stiffness_ratio);
        crate::element::signature::ortho2d(h, self.ortho).finish()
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

    fn is_plate_or_membrane(&self) -> bool {
        // 不算 P4.1/P4.2 的"纯板/纯膜"（那两类用共旋/线性自有门禁与自动基语义）。
        // 张拉膜走自己的 `is_tension_membrane` 门禁与零刚度自动约束。
        false
    }

    fn is_tension_membrane(&self) -> bool {
        true
    }

    /// 张拉膜只有平动自由度：`ndf > 3` 的模型里 `3..ndf` 分量**精确无刚度**，
    /// 由装配层零刚度自动约束隐式固定（与 `Hex8` 的实体同一套机制）。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        Ok(if ndf > 3 {
            (3..ndf).collect()
        } else {
            Vec::new()
        })
    }

    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.validate()?;
        if model.ndf > 6 {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 只支持 ndf = 3（只平动）或 6（3 平动 + 3 转动，\
                 转动分量由零刚度自动约束固定），当前模型 ndf = {}",
                self.id, model.ndf
            )));
        }
        if model.ndf < 3 {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 需要 ndf ≥ 3（每结点 3 个平动分量），\
                 当前模型 ndf = {}",
                self.id, model.ndf
            )));
        }
        // 建模期早失败：平面性 / 零面积在添加单元时就报，而不是等到求解。
        let mut coords = Vec::with_capacity(4);
        for id in &self.nodes {
            let pos = model.node_pos(*id)?;
            coords.push(model.node(pos).xyz);
        }
        let u = vec![0.0f64; 12];
        let dofs: Vec<usize> = (0..12).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };
        self.geometry(&ctx)?;
        Ok(())
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let ev = self.evaluate(ctx)?;
        let geom = self.geometry(ctx)?;
        let frame = &geom.0;
        let ndof = 12;
        let mut k = vec![0.0f64; ndof * ndof];
        let mut f = vec![0.0f64; ndof];
        // 材料刚度与内力（张紧时才贡献；松弛时 f_int 恒为 0）。
        if ev.taut {
            let d = self.d_plane()?;
            for gp in &ev.gauss {
                let w = gp.det_j.abs() * self.thickness;
                // 材料刚度 K = Bᵀ·D·B
                for a in 0..4 {
                    let ba = self.b_matrix(gp, a);
                    for b in 0..4 {
                        let bb = self.b_matrix(gp, b);
                        // blk = Baᵀ·D·Bb（3×3，局部）
                        let mut blk = [[0.0f64; 3]; 3];
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut s = 0.0;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        s += ba[r][i] * d[r * 3 + c] * bb[c][j];
                                    }
                                }
                                blk[i][j] = s;
                            }
                        }
                        // 局部基相同（所有结点同一参考基）：
                        // K_global(3×3) = Rᵀ·blk·R
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut v = 0.0;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        v += frame[r][i] * blk[r][c] * frame[c][j];
                                    }
                                }
                                k[(3 * a + i) * ndof + (3 * b + j)] += w * v;
                            }
                        }
                    }
                    // 内力 f = Bᵀ·S
                    let mut floc = [0.0f64; 3];
                    for i in 0..3 {
                        for r in 0..3 {
                            floc[i] += ba[r][i] * gp.stress[r];
                        }
                    }
                    for i in 0..3 {
                        f[3 * a + i] += w
                            * (frame[0][i] * floc[0]
                                + frame[1][i] * floc[1]
                                + frame[2][i] * floc[2]);
                    }
                }
                // 几何刚度 K_geo = δ_{kl}·∫ G_aᵀ·S₂·G_b dA
                // 在全局坐标下是各向同性块（Rᵀ·(g·I)·R = g·I），无需变换。
                let s2 = [[gp.stress[0], gp.stress[2]], [gp.stress[2], gp.stress[1]]];
                for a in 0..4 {
                    for b in 0..4 {
                        let ga = gp.dn[a];
                        let gb = gp.dn[b];
                        let mut g = 0.0;
                        for r in 0..2 {
                            for c in 0..2 {
                                g += ga[r] * s2[r][c] * gb[c];
                            }
                        }
                        let v = w * g;
                        for i in 0..3 {
                            k[(3 * a + i) * ndof + (3 * b + i)] += v;
                        }
                    }
                }
            }
        } else {
            // 松弛：刚度退化到 ratio·K_mat（在**当前**构形上取材料刚度作弹性
            // 预测器）+ 对角小正则，只用于避免整体方程奇异；f_int 恒为 0
            //（绝不产生压力，也不保留预张力）。
            let d = self.d_plane()?;
            let ratio = self.residual_stiffness_ratio;
            for gp in &ev.gauss {
                let w = gp.det_j.abs() * self.thickness;
                for a in 0..4 {
                    let ba = self.b_matrix(gp, a);
                    for b in 0..4 {
                        let bb = self.b_matrix(gp, b);
                        let mut blk = [[0.0f64; 3]; 3];
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut s = 0.0;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        s += ba[r][i] * d[r * 3 + c] * bb[c][j];
                                    }
                                }
                                blk[i][j] = s;
                            }
                        }
                        for i in 0..3 {
                            for j in 0..3 {
                                let mut v = 0.0;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        v += frame[r][i] * blk[r][c] * frame[c][j];
                                    }
                                }
                                k[(3 * a + i) * ndof + (3 * b + j)] += ratio * w * v;
                            }
                        }
                    }
                }
            }
            // 对角正则：ratio·E·t（N/m）加在每个平动分量的对角上。
            // 目的只是让"只靠松弛膜连接的结点"不出现奇异矩阵；它不进入残差，
            // 因此不影响平衡解（与 Cable 的横向正则同一思路）。
            let e_eff = self.ortho.map_or(self.e, |(o, _)| o.e1.max(o.e2));
            let floor = ratio * e_eff * self.thickness;
            for d0 in 0..ndof {
                k[d0 * ndof + d0] += floor;
            }
        }
        // f_int = ∫BᵀS − f_dist（与 Shell4 的端力口径一致：分布荷载折成等效节点力）。
        let fen = self.distributed_loads(ctx)?;
        for a in 0..ndof {
            f[a] -= fen[a];
        }
        Ok((k, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 线性装配口径：分布荷载 + 预应变（常数等效节点力）。
        let mut f = self.distributed_loads(ctx)?;
        let p = self.reference_prestrain_load(ctx)?;
        for (a, b) in f.iter_mut().zip(p.iter()) {
            *a += b;
        }
        Ok(f)
    }

    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 非线性装配：预应变是**内力**（松弛时消失），不能作为常数外荷载再进
        // RHS；这里只返回分布荷载（风压 / 面内牵引 / 无自重——自重另有入口）。
        self.distributed_loads(ctx)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 12];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area * g;
        // 与 Shell4 同口径：重力方向固定为全局 −Z，4 结点均分。
        for a in 0..4 {
            f[3 * a + 2] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 12];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area;
        for a in 0..4 {
            for k in 0..3 {
                m[3 * a + k] += total / 4.0;
            }
        }
        Ok(m)
    }

    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的面内牵引必须是有限值（N/m²）：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        self.membrane_load = Some([q1, q2]);
        Ok(())
    }

    /// 设置/覆盖法向压力（力/面积，正沿参考法向；与构造 `with_pressure` 逐位
    /// 一致）。张拉膜的法向压力只在非线性张拉膜路径中有效，且需要预张力提供
    /// 横向刚度；本入口只写状态、校验有限性。
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的法向压力必须是有限值（N/m²），实际 {q}",
                self.id
            )));
        }
        self.pressure = Some(q);
        Ok(())
    }

    /// 清除张拉膜的全部荷载状态：预应变、法向压力、面内牵引。
    ///
    /// 注意：预应变同时是张拉膜提供横向（几何）刚度的来源，清除后若仍有横向
    /// 荷载，切向刚度可能退化；这是"清除全部荷载"的预期语义。保留材料、厚度、
    /// 密度、正则刚度比等属性。
    fn clear_loads(&mut self) -> Result<()> {
        self.prestrain = [0.0; 3];
        self.pressure = None;
        self.membrane_load = None;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn set_initial_strain_2d(&mut self, ex: f64, ey: f64, gxy: f64) -> Result<()> {
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的面内初始应变必须是有限值（无量纲）：\
                 ex = {ex}, ey = {ey}, gxy = {gxy}",
                self.id
            )));
        }
        if ex <= -1.0 || ey <= -1.0 {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的面内初始应变分量必须 > −1（−1 对应零尺寸）：\
                 ex = {ex}, ey = {ey}",
                self.id
            )));
        }
        self.prestrain = [ex, ey, gxy];
        Ok(())
    }

    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "tension_membrane4 {} 不支持温度荷载：TL 格式下温度自由应变的客观性\
             （随刚体转动不变的局部热应变）尚未实现，内核不静默忽略。请用 shell4 \
             的温度荷载做热分析，或等待后续阶段",
            self.id
        )))
    }

    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "tension_membrane4 {} 不支持温度荷载：TL 下温度自由应变未实现（不静默忽略）",
            self.id
        )))
    }

    fn tension_membrane_result(&self, ctx: &ElemCtx) -> Result<Option<TensionMembraneResult>> {
        let ev = self.evaluate(ctx)?;
        let taut = ev.taut;
        let s = if taut { ev.avg_stress } else { [0.0; 3] };
        let mid = 0.5 * (s[0] + s[1]);
        let rad = (0.25 * (s[0] - s[1]) * (s[0] - s[1]) + s[2] * s[2]).sqrt();
        Ok(Some(TensionMembraneResult {
            element: self.id,
            nx: s[0] * self.thickness,
            ny: s[1] * self.thickness,
            nxy: s[2] * self.thickness,
            sigma_x: s[0],
            sigma_y: s[1],
            tau_xy: s[2],
            principal: [mid + rad, mid - rad],
            slack: !taut,
            area: ev.area,
        }))
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        if transverse_shear.is_some() {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 没有横向剪切刚度，不支持设置横向剪切模量 (G13, G23)",
                self.id
            )));
        }
        if !mat_angle_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "tension_membrane4 {} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}",
                self.id
            )));
        }
        ortho.validate()?;
        self.ortho = Some((ortho, mat_angle_rad));
        Ok(())
    }
}

// ==========================================================================
// 结果恢复（Model 级）
// ==========================================================================

/// 一个张拉膜单元的结果（元素级代表值，`N` 为**单位宽度膜力**，N/m）。
#[derive(Debug, Clone)]
pub struct TensionMembraneResult {
    /// 单元编号。
    pub element: u32,
    /// 单位宽度膜力 `Nx`（N/m，拉为正；松弛时 0）。
    pub nx: f64,
    /// 单位宽度膜力 `Ny`（N/m）。
    pub ny: f64,
    /// 单位宽度膜力 `Nxy`（N/m）。
    pub nxy: f64,
    /// 平均应力 `σx`（Pa；松弛时 0）。
    pub sigma_x: f64,
    /// 平均应力 `σy`（Pa）。
    pub sigma_y: f64,
    /// 平均剪应力 `τxy`（Pa）。
    pub tau_xy: f64,
    /// 平均主应力 `[σ₁, σ₂]`（Pa，松弛时 0）。
    pub principal: [f64; 2],
    /// 是否松弛（`true` = 只拉判据判为松弛，膜力恒为 0）。
    pub slack: bool,
    /// 参考面积（m²）。
    pub area: f64,
}

impl crate::model::Model {
    /// 由**全局位移**恢复所有张拉膜单元（`tension_membrane4`）的结果。
    ///
    /// 返回顺序 = [`Model::elements`] 顺序，只包含张拉膜单元（其它单元跳过）。
    /// 位移长度必须等于 [`Model::n_dofs`]；长度不符 / 单元退化显式报错。
    ///
    /// 口径：每个单元输出**一个**元素级代表值（2×2 Gauss 点按面积加权平均）。
    /// 松弛单元 `slack = true` 且 `N = 0`。
    pub fn tension_membrane_results(&self, u: &[f64]) -> Result<Vec<TensionMembraneResult>> {
        let n = self.n_dofs();
        if u.len() != n {
            return Err(FemError::Dimension(format!(
                "张拉膜结果恢复：位移向量长度 {} 与模型自由度数 {n} 不符",
                u.len()
            )));
        }
        let mut out = Vec::new();
        for element in &self.elements {
            if !element.is_tension_membrane() {
                continue;
            }
            let coords = self.element_coords(element.as_ref())?;
            let dof_index = self.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u,
                dof_index: &dof_index,
            };
            // 元素自身实现 `tension_membrane_results` 的探针方法：只有
            // `TensionMembrane4` 会走到这里（`is_tension_membrane` 为 true）。
            let Some(r) = element.tension_membrane_result(&ctx)? else {
                continue;
            };
            out.push(r);
        }
        Ok(out)
    }
}
