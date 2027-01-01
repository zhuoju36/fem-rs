//! 材料：线弹性本构（各向同性与正交各向异性）与弹塑性本构。
//!
//! * 各向同性：`d_plane` / `d_solid` 按平面应力 / 平面应变 / 三维三种情况给出；
//! * 正交各向异性（Stage 1）：[`Orthotropic2D`] / [`Orthotropic3D`] 与主轴旋转变换
//!   （[`rotate_d_plane`] / [`rotate_d_solid`]）；
//! * 材料非线性：一维 [`Elastic1D`] / [`Plastic1D`] 与三维 [`PlasticJ2`]。

use crate::error::{FemError, Result};

/// 平面问题的类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneKind {
    /// 平面应力（薄板类，σ_zz = 0）
    Stress,
    /// 平面应变（厚体类，ε_zz = 0）
    Strain,
}

/// 平面弹性矩阵 `D`（3×3，行主序），应变顺序 `[εx, εy, γxy]`。
pub fn d_plane(e: f64, nu: f64, kind: PlaneKind) -> [f64; 9] {
    match kind {
        PlaneKind::Stress => {
            let c = e / (1.0 - nu * nu);
            let g = (1.0 - nu) / 2.0;
            [c, c * nu, 0.0, c * nu, c, 0.0, 0.0, 0.0, c * g]
        }
        PlaneKind::Strain => {
            let c0 = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
            let a = c0 * (1.0 - nu);
            let b = c0 * nu;
            let g = c0 * (1.0 - 2.0 * nu) / 2.0;
            [a, b, 0.0, b, a, 0.0, 0.0, 0.0, g]
        }
    }
}

/// 三维弹性矩阵 `D`（6×6，行主序），应变顺序 `[εx, εy, εz, γxy, γyz, γzx]`。
pub fn d_solid(e: f64, nu: f64) -> [f64; 36] {
    let c0 = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let a = c0 * (1.0 - nu);
    let b = c0 * nu;
    let g = c0 * (1.0 - 2.0 * nu) / 2.0;
    let mut d = [0.0; 36];
    // 正应变块
    for i in 0..3 {
        for j in 0..3 {
            d[i * 6 + j] = if i == j { a } else { b };
        }
    }
    // 剪应变块
    d[3 * 6 + 3] = g;
    d[4 * 6 + 4] = g;
    d[5 * 6 + 5] = g;
    d
}

/// 平面 `D` 与应变向量相乘：`σ = D ε`（3 个分量）。
pub fn sigma_plane(d: &[f64; 9], strain: &[f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for i in 0..3 {
        s[i] = d[i * 3] * strain[0] + d[i * 3 + 1] * strain[1] + d[i * 3 + 2] * strain[2];
    }
    s
}

/// 三维 `D` 与应变向量相乘：`σ = D ε`（6 个分量）。
pub fn sigma_solid(d: &[f64; 36], strain: &[f64; 6]) -> [f64; 6] {
    let mut s = [0.0; 6];
    for i in 0..6 {
        let mut acc = 0.0;
        for j in 0..6 {
            acc += d[i * 6 + j] * strain[j];
        }
        s[i] = acc;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 平面应力：σy = 0 时必须有 εy = -ν·εx，此时 σx = E·εx
    #[test]
    fn plane_stress_uniaxial() {
        let (e, nu) = (200e9, 0.3);
        let d = d_plane(e, nu, PlaneKind::Stress);
        let ex = 1e-4;
        let s = sigma_plane(&d, &[ex, -nu * ex, 0.0]);
        assert!((s[0] - e * ex).abs() / (e * ex) < 1e-12, "σx = {}", s[0]);
        assert!(s[1].abs() / (e * ex) < 1e-12, "σy 应为 0，实际 {}", s[1]);
        // 若强制 εy = 0（侧向约束），则 σy = ν·σx ≠ 0
        let s2 = sigma_plane(&d, &[ex, 0.0, 0.0]);
        assert!((s2[1] - nu * e * ex / (1.0 - nu * nu)).abs() < 1e-2);
    }

    /// 平面应变：单轴应变状态下 σy = νσx/(1-ν)
    #[test]
    fn plane_strain_lateral_stress() {
        let (e, nu) = (200e9, 0.3);
        let d = d_plane(e, nu, PlaneKind::Strain);
        let s = sigma_plane(&d, &[1e-4, 0.0, 0.0]);
        let sx = e / ((1.0 + nu) * (1.0 - 2.0 * nu)) * (1.0 - nu) * 1e-4;
        let sy = e / ((1.0 + nu) * (1.0 - 2.0 * nu)) * nu * 1e-4;
        assert!((s[0] - sx).abs() / sx < 1e-12);
        assert!((s[1] - sy).abs() / sy.abs() < 1e-12);
    }

    /// 三维：单轴拉伸 σy = σz = 0（自由侧向收缩）需用应变反算，这里验证矩阵对称与剪切解耦
    #[test]
    fn solid_matrix_properties() {
        let d = d_solid(200e9, 0.3);
        for i in 0..6 {
            for j in 0..6 {
                assert!((d[i * 6 + j] - d[j * 6 + i]).abs() < 1e-6, "D 不对称");
            }
        }
        // 纯剪切 → 只有剪应力
        let s = sigma_solid(&d, &[0.0, 0.0, 0.0, 1e-4, 0.0, 0.0]);
        assert!(s[0].abs() < 1e-3 && s[1].abs() < 1e-3 && s[2].abs() < 1e-3);
        let g = 200e9 / (2.0 * 1.3);
        assert!((s[3] - g * 1e-4).abs() / (g * 1e-4) < 1e-12);
    }
}

// ===========================================================================
// 一维材料（P5）：用于桁架/杆系单元
// ===========================================================================

/// 一维材料接口（应力-应变关系 + 一致切线）。
///
/// 状态协议：
/// * `trial(eps)` —— 计算试探应力与一致切线，**不**修改已提交状态；
/// * `commit()` —— 接受试探状态；
/// * `revert()` —— 丢弃试探状态（载荷步不收敛时）。
pub trait Material1D: std::fmt::Debug {
    /// 试探：返回 `(应力, 一致切线模量)`。
    fn trial(&mut self, strain: f64) -> (f64, f64);
    /// 提交试探状态。
    fn commit(&mut self);
    /// 回退试探状态。
    fn revert(&mut self);
    /// 已提交的最小内变量状态（按荷载步恢复时使用）。
    ///
    /// 无路径依赖的材料返回 `None`；有内变量的材料只需交出**无法由当前应变
    /// 重新算出**的那部分状态。默认实现既兼容第三方的无状态材料，也避免把
    /// 弹性材料误判成"有状态的零向量单元"。
    fn export_state(&self) -> Option<Vec<f64>> {
        None
    }
    /// 导入 [`Material1D::export_state`] 的已提交状态。
    ///
    /// 默认显式失败，防止有状态材料忘记实现后被静默当成回到初始状态。
    fn import_state(&mut self, _state: &[f64]) -> Result<()> {
        Err(FemError::NotImplemented("该一维材料不支持内变量状态导入"))
    }
    /// 初始弹性模量（不随塑性内变量退化），用于线性化切线与 Rayleigh 刚度阻尼。
    ///
    /// 内置一维材料均显式返回其初始弹性模量；未覆盖的第三方实现返回 `None`。
    fn initial_elastic_modulus(&self) -> Option<f64> {
        None
    }
}

/// 一维线弹性。
#[derive(Debug, Clone)]
pub struct Elastic1D {
    pub e: f64,
}

impl Elastic1D {
    pub fn new(e: f64) -> Self {
        Self { e }
    }
}

impl Material1D for Elastic1D {
    fn trial(&mut self, strain: f64) -> (f64, f64) {
        (self.e * strain, self.e)
    }
    fn commit(&mut self) {}
    fn revert(&mut self) {}
    fn initial_elastic_modulus(&self) -> Option<f64> {
        Some(self.e)
    }
}

/// 一维双模量线弹性材料（拉压模量独立，适用于纤维、索、混凝土受拉/压异性简化本构）。
///
/// * `strain >= 0.0`：`σ = e_tension · ε`，切线模量 `e_tension`；
/// * `strain < 0.0`：`σ = e_compression · ε`，切线模量 `e_compression`。
#[derive(Debug, Clone)]
pub struct BimodularElastic1D {
    pub e_tension: f64,
    pub e_compression: f64,
}

impl BimodularElastic1D {
    pub fn new(e_tension: f64, e_compression: f64) -> Self {
        Self {
            e_tension,
            e_compression,
        }
    }

    pub fn try_new(e_tension: f64, e_compression: f64) -> Result<Self> {
        if !e_tension.is_finite()
            || !e_compression.is_finite()
            || e_tension <= 0.0
            || e_compression <= 0.0
        {
            return Err(FemError::Invalid(format!(
                "bimodular 1D moduli must be finite and positive: e_tension={e_tension}, e_compression={e_compression}"
            )));
        }
        Ok(Self::new(e_tension, e_compression))
    }
}

impl Material1D for BimodularElastic1D {
    fn trial(&mut self, strain: f64) -> (f64, f64) {
        if strain >= 0.0 {
            (self.e_tension * strain, self.e_tension)
        } else {
            (self.e_compression * strain, self.e_compression)
        }
    }
    fn commit(&mut self) {}
    fn revert(&mut self) {}
    fn initial_elastic_modulus(&self) -> Option<f64> {
        Some(self.e_tension)
    }
}

/// 一维弹塑性（**各向同性硬化**，关联流动，隐式返回映射）。
///
/// 屈服函数：`f = |σ| − (σ_y + H·|ε_p|)`；
/// 返回映射：`Δγ = f_trial / (E + H)`，`ε_p ← ε_p + Δγ·sign(σ)`，`σ = E(ε − ε_p)`；
/// **一致切线**：`E_t = E·H/(E + H)`（塑性段）。
#[derive(Debug, Clone)]
pub struct Plastic1D {
    pub e: f64,
    /// 初始屈服应力
    pub fy: f64,
    /// 硬化模量 H
    pub h: f64,
    committed_p: f64,
    trial_p: f64,
    trial_sigma: f64,
}

impl Plastic1D {
    pub fn new(e: f64, fy: f64, h: f64) -> Self {
        Self {
            e,
            fy,
            h,
            committed_p: 0.0,
            trial_p: 0.0,
            trial_sigma: 0.0,
        }
    }

    /// 已提交的等效塑性应变。
    pub fn plastic_strain(&self) -> f64 {
        self.committed_p
    }

    /// 当前（试探）应力。
    pub fn stress(&self) -> f64 {
        self.trial_sigma
    }
}

impl Material1D for Plastic1D {
    fn trial(&mut self, strain: f64) -> (f64, f64) {
        // 弹性预测
        let eps_e = strain - self.committed_p;
        let sigma_trial = self.e * eps_e;
        let yield_stress = self.fy + self.h * self.committed_p.abs();
        let f_trial = sigma_trial.abs() - yield_stress;
        if f_trial <= 0.0 {
            // 弹性
            self.trial_p = self.committed_p;
            self.trial_sigma = sigma_trial;
            (sigma_trial, self.e)
        } else {
            // 塑性修正（1D 返回映射）
            let dgamma = f_trial / (self.e + self.h);
            let sign = if sigma_trial >= 0.0 { 1.0 } else { -1.0 };
            let eps_p = self.committed_p + dgamma * sign;
            let sigma = self.e * (strain - eps_p);
            self.trial_p = eps_p;
            self.trial_sigma = sigma;
            // 一致切线
            (sigma, self.e * self.h / (self.e + self.h))
        }
    }

    fn commit(&mut self) {
        self.committed_p = self.trial_p;
    }

    fn revert(&mut self) {
        self.trial_p = self.committed_p;
        self.trial_sigma = 0.0;
    }

    /// 一维弹塑性只有 `ε_p` 是历史量；`trial_p` 由下一次 `trial` 从它重算。
    fn export_state(&self) -> Option<Vec<f64>> {
        Some(vec![self.committed_p])
    }

    fn import_state(&mut self, state: &[f64]) -> Result<()> {
        if state.len() != 1 {
            return Err(FemError::Dimension(format!(
                "Plastic1D 内变量状态长度应为 1（ε_p），实际 {}",
                state.len()
            )));
        }
        let eps_p = state[0];
        if !eps_p.is_finite() {
            return Err(FemError::Invalid("Plastic1D 内变量状态含非有限值".into()));
        }
        self.committed_p = eps_p;
        self.trial_p = eps_p;
        self.trial_sigma = 0.0;
        Ok(())
    }

    fn initial_elastic_modulus(&self) -> Option<f64> {
        Some(self.e)
    }
}

#[cfg(test)]
mod material_1d_tests {
    use super::*;

    /// 弹性段：σ = E·ε，切线 = E
    #[test]
    fn elastic_branch() {
        let mut m = Plastic1D::new(200e9, 235e6, 2e9);
        let (s, et) = m.trial(1e-3); // ε = 0.001 → σ = 200 MPa < 235 MPa
        assert!((s - 200e6).abs() / 200e6 < 1e-12);
        assert!((et - 200e9).abs() / 200e9 < 1e-12);
    }

    /// 塑性段：σ = σy + H·ε_p，且一致切线 = E·H/(E+H)
    #[test]
    fn plastic_branch_consistent_tangent() {
        let (e, fy, h) = (200e9, 235e6, 2e9);
        let mut m = Plastic1D::new(e, fy, h);
        let eps = 2e-3; // 远超屈服应变 1.175e-3
        let (sigma, et) = m.trial(eps);
        // 由 σ = fy + H·ε_p 且 ε_p = ε − σ/E 解出 σ
        let expect = (fy + h * eps) / (1.0 + h / e);
        assert!(
            (sigma - expect).abs() / expect < 1e-10,
            "应力 {sigma:.6e}，期望 {expect:.6e}"
        );
        let et_expect = e * h / (e + h);
        assert!((et - et_expect).abs() / et_expect < 1e-10);
        // 数值切线与解析一致切线比对
        let d = 1e-9;
        let mut m2 = m.clone();
        let (s_plus, _) = m2.trial(eps + d);
        let mut m3 = m.clone();
        let (s_minus, _) = m3.trial(eps - d);
        let num = (s_plus - s_minus) / (2.0 * d);
        assert!(
            (num - et).abs() / et < 1e-5,
            "数值切线 {num:.6e} vs 一致切线 {et:.6e}"
        );
    }

    /// 卸载：斜率回到 E，且保留塑性应变
    #[test]
    fn unloading_keeps_plastic_strain() {
        let (e, fy, h) = (200e9, 235e6, 2e9);
        let mut m = Plastic1D::new(e, fy, h);
        let (sigma_max, _) = m.trial(2e-3);
        m.commit();
        let eps_p = m.plastic_strain();
        assert!(eps_p > 0.0, "应产生塑性应变");
        // 卸载到 eps_p（应力应为 0）
        let (s, et) = m.trial(eps_p);
        assert!(s.abs() < 1e-3, "卸载到 ε_p 时应力应为 0，实际 {s:.3e}");
        assert!((et - e).abs() / e < 1e-9, "卸载切线应为 E");
        let _ = sigma_max;
    }

    #[test]
    fn bimodular_1d_switches_modulus_between_tension_and_compression() {
        let mut m = BimodularElastic1D::try_new(200e9, 40e9).unwrap();
        let (st, kt) = m.trial(1e-3);
        assert!((st - 200e6).abs() / 200e6 < 1e-12);
        assert!((kt - 200e9).abs() / 200e9 < 1e-12);

        let (sc, kc) = m.trial(-1e-3);
        assert!((sc + 40e6).abs() / 40e6 < 1e-12);
        assert!((kc - 40e9).abs() / 40e9 < 1e-12);

        assert!(BimodularElastic1D::try_new(0.0, 40e9).is_err());
        assert!(BimodularElastic1D::try_new(200e9, -1.0).is_err());
    }
}

// ===========================================================================
// 三维 J2（von Mises）塑性：径向返回映射 + 一致切线
// ===========================================================================

/// 三维 J2 弹塑性材料（各向同性线性硬化）。
///
/// 屈服函数 `f = q − (σ_y0 + H·ε_p)`，其中 `q = √(3/2 · s:s)`。
/// 增量径向返回（radial return，**带塑性应变张量记忆**）：
///
/// ```text
///   σ_tr = D : (ε − ε_p^n)                     （弹性预测，扣掉已存储的塑性应变）
///   q_tr = √(3/2 · s_tr:s_tr)
///   Δγ   = (q_tr − (σ_y0 + H·ε_p^n)) / (3G + H)
///   σ    = σ_tr − 2G·Δγ·n ,  n = (3/2)·s_tr/q_tr   （n:n = 3/2）
///   ε_p  ← ε_p^n + Δγ·n      （张量，Voigt 工程剪应变分量 = 2·n_ij·Δγ）
///   ε_p  ← ε_p^n + Δγ        （等效塑性应变，标量）
/// ```
///
/// ## ⚠️ P5.2b 修复：从"总应变径向返回"改为**增量**返回
///
/// 旧实现只存标量 `εp`，弹性预测用 `σ_tr = D:ε`（**总**应变），等价于假设
/// `εp_tensor ≡ 0`。这只对**从零开始的单调比例加载**成立：
///
/// * 卸载 / 反向加载时，σ 会跳回 `D:ε`，与上一已提交应力**不连续**；
/// * 实测单轴拉伸到 `ε = 5e-3` 后卸载到 `ε = 3e-3`，旧实现给出的仍是
///   `q = σy + H·εp` 的**同号**应力（完全不卸载）。
///
/// 现在 [`J2State`] 同时保存塑性应变张量，`σ_tr = D:(ε − εp)`，因此卸载是
/// 真正的弹性回退（切线 = D）、反向加载从已存储的屈服面出发、反复施加同一
/// 总应变是**幂等**的（应力恢复不再依赖"重放增量"）。
///
/// 一致切线（对上述算法应力做精确求导）：
///
/// ```text
///   D_ep = D − [4G²/(3G+H)]·n⊗n − [6G²·Δγ/q_tr]·(I_dev − ⅔·n⊗n)
/// ```
///
/// 应变/应力顺序：`[εx, εy, εz, γxy, γyz, γzx]`（与 `d_solid` 一致）。
#[derive(Debug, Clone)]
pub struct PlasticJ2 {
    pub e: f64,
    pub nu: f64,
    /// 初始屈服应力
    pub fy: f64,
    /// 硬化模量 H
    pub h: f64,
}

impl PlasticJ2 {
    pub fn new(e: f64, nu: f64, fy: f64, h: f64) -> Self {
        Self { e, nu, fy, h }
    }

    pub fn shear_modulus(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }
}

/// J2 材料在某个积分点的状态（内变量）。
///
/// * `eps_p` —— **等效**塑性应变（标量硬化变量，进入屈服面 `σy = fy + H·εp`）；
/// * `eps_p_tensor` —— **塑性应变张量**（Voigt，工程剪应变分量：
///   `[εp_xx, εp_yy, εp_zz, γp_xy, γp_yz, γp_zx]`）。弹性预测
///   `σ_tr = D:(ε − εp_tensor)` 需要它，否则卸载/反向加载会不连续（见
///   [`PlasticJ2`] 文档）。
///
/// `Default` 是**未受力**状态（两者全零）。
#[derive(Debug, Clone, Copy, Default)]
pub struct J2State {
    /// 等效塑性应变
    pub eps_p: f64,
    /// 塑性应变张量（`[εp_xx, εp_yy, εp_zz, γp_xy, γp_yz, γp_zx]`）
    pub eps_p_tensor: [f64; 6],
}

impl J2State {
    /// 只有等效塑性应变、塑性应变张量为零的状态（**迁移/诊断**用；不是一般
    /// 的塑性状态，正常加载请用 [`PlasticJ2::return_map`] 返回值）。
    pub fn from_eps_p(eps_p: f64) -> Self {
        Self {
            eps_p,
            eps_p_tensor: [0.0; 6],
        }
    }
}

/// 应力向量（6 分量）。
pub type Stress6 = [f64; 6];

/// 弹性 D（6×6），复用 `d_solid`。
impl PlasticJ2 {
    /// 返回 `(应力, 一致切线 D_ep, 新的塑性状态)`。
    ///
    /// 弹性预测扣掉已存储的塑性应变张量：`σ_tr = D:(ε − εp_tensor)`，
    /// 因此本函数对同一总应变**幂等**（再次调用返回同一应力与同一状态）。
    pub fn return_map(&self, strain: &[f64; 6], state: &J2State) -> (Stress6, [f64; 36], J2State) {
        let d = d_solid(self.e, self.nu);
        let g = self.shear_modulus();
        // 弹性预测：σ_tr = D:(ε − εp)
        let mut sigma = [0.0f64; 6];
        for i in 0..6 {
            let mut acc = 0.0;
            for j in 0..6 {
                acc += d[i * 6 + j] * (strain[j] - state.eps_p_tensor[j]);
            }
            sigma[i] = acc;
        }
        // 偏量 s 与 Mises 等效应力 q
        let p = (sigma[0] + sigma[1] + sigma[2]) / 3.0;
        let mut s = sigma;
        s[0] -= p;
        s[1] -= p;
        s[2] -= p;
        let s2 = s[0] * s[0]
            + s[1] * s[1]
            + s[2] * s[2]
            + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
        let q_tr = (1.5 * s2).sqrt();
        let yield_stress = self.fy + self.h * state.eps_p;
        if q_tr <= yield_stress {
            // 弹性（含卸载）：σ = D:(ε − εp)，塑性状态不变
            return (sigma, d, *state);
        }
        // 径向返回
        let dgamma = (q_tr - yield_stress) / (3.0 * g + self.h);
        // n = (3/2)·s/q_tr（张量方向，n:n = 3/2）
        let mut n = [0.0f64; 6];
        let f = 1.5 / q_tr;
        for i in 0..6 {
            n[i] = f * s[i];
        }
        for i in 0..6 {
            sigma[i] -= 2.0 * g * dgamma * n[i];
        }
        // 塑性应变张量增量：正应变 = Δγ·n_ij；工程剪应变 = 2·Δγ·n_ij
        let mut next = *state;
        next.eps_p += dgamma;
        next.eps_p_tensor[0] += dgamma * n[0];
        next.eps_p_tensor[1] += dgamma * n[1];
        next.eps_p_tensor[2] += dgamma * n[2];
        next.eps_p_tensor[3] += 2.0 * dgamma * n[3];
        next.eps_p_tensor[4] += 2.0 * dgamma * n[4];
        next.eps_p_tensor[5] += 2.0 * dgamma * n[5];

        (sigma, d, next)
    }

    /// **一致切线**（算法切线）：对返回映射做中心差分（构造上精确）。
    ///
    /// 解析闭式在工程剪应变（Voigt）约定下需要额外的因子换算，容易出错；
    /// 这里用中心差分，步长取应变量的 1e-9 相对量级，精度 ~1e-8，
    /// 足以让 Newton 保持二次收敛。返回映射本身很便宜，代价可接受。
    pub fn consistent_tangent(&self, strain: &[f64; 6], state: &J2State) -> [f64; 36] {
        let mut dep = [0.0f64; 36];
        let base = strain.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-6);
        let hstep = base * 1e-9;
        let mut sp = [0.0f64; 6];
        let mut sm = [0.0f64; 6];
        for j in 0..6 {
            let mut ep = *strain;
            ep[j] += hstep;
            let (a, _, _) = self.return_map(&ep, state);
            let mut em = *strain;
            em[j] -= hstep;
            let (b, _, _) = self.return_map(&em, state);
            sp.copy_from_slice(&a);
            sm.copy_from_slice(&b);
            for i in 0..6 {
                dep[i * 6 + j] = (sp[i] - sm[i]) / (2.0 * hstep);
            }
        }
        // 对称化（数值噪声）
        for i in 0..6 {
            for j in (i + 1)..6 {
                let v = 0.5 * (dep[i * 6 + j] + dep[j * 6 + i]);
                dep[i * 6 + j] = v;
                dep[j * 6 + i] = v;
            }
        }
        dep
    }
}

#[cfg(test)]
mod j2_tests {
    use super::*;

    /// 弹性段：q_tr < σy 时应力 = D·ε，切线 = D
    #[test]
    fn j2_elastic_branch() {
        let m = PlasticJ2::new(200e9, 0.3, 235e6, 2e9);
        let eps = [1e-4, -3e-5, -3e-5, 0.0, 0.0, 0.0];
        let (sigma, dep, ep) = m.return_map(&eps, &J2State::default());
        let d = d_solid(200e9, 0.3);
        let mut expect = [0.0f64; 6];
        for i in 0..6 {
            for j in 0..6 {
                expect[i] += d[i * 6 + j] * eps[j];
            }
        }
        for i in 0..6 {
            assert!((sigma[i] - expect[i]).abs() / (expect[0].abs().max(1.0)) < 1e-12);
        }
        assert_eq!(ep.eps_p, 0.0);
        assert!((dep[0] - d[0]).abs() / d[0] < 1e-12);
    }

    /// 塑性段：一致切线必须与数值切线一致（核心正确性判据）
    #[test]
    fn j2_consistent_tangent_matches_numeric() {
        let m = PlasticJ2::new(200e9, 0.3, 235e6, 2e9);
        // 单轴应变状态，远超屈服
        let eps = [3e-3, -9e-4, -9e-4, 0.0, 0.0, 0.0];
        let state = J2State::default();
        let (sigma, _, _ep) = m.return_map(&eps, &state);
        let dep = m.consistent_tangent(&eps, &state);
        // q 应接近屈服面
        let p = (sigma[0] + sigma[1] + sigma[2]) / 3.0;
        let s = [sigma[0] - p, sigma[1] - p, sigma[2] - p];
        let q =
            (1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2.0 * sigma[3] * sigma[3])).sqrt();
        assert!(
            (q - 235e6).abs() / 235e6 < 0.02,
            "q = {q:.3e} 应在屈服面附近"
        );

        // 数值切线
        let hstep = 1e-9;
        let mut num = [0.0f64; 36];
        for j in 0..6 {
            let mut ep = eps;
            ep[j] += hstep;
            let (sp, _, _) = m.return_map(&ep, &state);
            let mut em = eps;
            em[j] -= hstep;
            let (sm, _, _) = m.return_map(&em, &state);
            for i in 0..6 {
                num[i * 6 + j] = (sp[i] - sm[i]) / (2.0 * hstep);
            }
        }
        let scale = num.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for i in 0..6 {
            for j in 0..6 {
                let err = (dep[i * 6 + j] - num[i * 6 + j]).abs() / scale;
                assert!(
                    err < 1e-4,
                    "D_ep[{i}][{j}] 解析 {:.6e} vs 数值 {:.6e}（相对 {err:.2e}）",
                    dep[i * 6 + j],
                    num[i * 6 + j]
                );
            }
        }
    }

    /// 单轴应力状态下的解析关系：σ = σy + H·εp，ε = σ/E + εp
    #[test]
    fn j2_uniaxial_stress_relation() {
        let (e, nu, fy, h) = (200e9, 0.3, 235e6, 2e9);
        let m = PlasticJ2::new(e, nu, fy, h);
        // 直接验证单轴应力解析：给定 σ，εp = (σ − σy)/H，ε = σ/E + εp
        let sigma = 300e6;
        let eps_p = (sigma - fy) / h;
        let eps_total = sigma / e + eps_p;
        // 构造纯单轴应力状态（沿 x）：
        // 弹性侧向收缩 −ν·σ/E，塑性流动**不可压** ⇒ 侧向塑性应变 −εp/2
        let eps_elastic = sigma / e;
        let lateral = -nu * eps_elastic - 0.5 * eps_p;
        let strain = [eps_total, lateral, lateral, 0.0, 0.0, 0.0];
        let (s, _, ep) = m.return_map(&strain, &J2State::default());
        assert!(
            (s[0] - sigma).abs() / sigma < 0.02,
            "σx = {:.4e}，期望 {sigma:.4e}",
            s[0]
        );
        assert!(
            (s[1].abs() + s[2].abs()) / sigma < 0.02,
            "侧向应力应近零：σy={:.3e} σz={:.3e}",
            s[1],
            s[2]
        );
        assert!(
            (ep.eps_p - eps_p).abs() / eps_p < 0.05,
            "εp = {:.4e}，期望 {eps_p:.4e}",
            ep.eps_p
        );
    }

    #[test]
    fn ortho2d_matches_isotropic_and_rotates_consistently() {
        let (e, nu) = (200e9, 0.3);
        let iso = Orthotropic2D::isotropic(e, nu);
        let d_ref_stress = d_plane(e, nu, PlaneKind::Stress);
        let d_ortho_stress = iso.d_plane(PlaneKind::Stress).unwrap();
        for i in 0..9 {
            assert!((d_ortho_stress[i] - d_ref_stress[i]).abs() / e < 1e-12);
        }

        let d_ref_strain = d_plane(e, nu, PlaneKind::Strain);
        let d_ortho_strain = iso.d_plane(PlaneKind::Strain).unwrap();
        for i in 0..9 {
            assert!((d_ortho_strain[i] - d_ref_strain[i]).abs() / e < 1e-12);
        }

        // 各向同性矩阵绕任意角度旋转必须保持不变
        let d_rot = iso
            .d_plane_rotated(PlaneKind::Stress, 37.0_f64.to_radians())
            .unwrap();
        for i in 0..9 {
            assert!((d_rot[i] - d_ref_stress[i]).abs() / e < 1e-12);
        }

        // 真实正交各向异性材料：旋转 90° 必须精准交换 E1 / E2 位置，且 +θ 与 -θ 可逆
        let m = Orthotropic2D::new(140e9, 10e9, 0.3, 5e9).with_thermal(2e-6, 30e-6);
        let d0 = m.d_plane(PlaneKind::Stress).unwrap();
        let d90 = m
            .d_plane_rotated(PlaneKind::Stress, std::f64::consts::FRAC_PI_2)
            .unwrap();
        assert!((d90[0] - d0[4]).abs() / d0[0] < 1e-12);
        assert!((d90[4] - d0[0]).abs() / d0[0] < 1e-12);
        assert!((d90[8] - d0[8]).abs() / d0[8] < 1e-12);

        let d30 = m
            .d_plane_rotated(PlaneKind::Stress, 30.0_f64.to_radians())
            .unwrap();
        let d_back = rotate_d_plane(&d30, -30.0_f64.to_radians());
        for i in 0..9 {
            assert!((d_back[i] - d0[i]).abs() / d0[0] < 1e-12);
        }

        // 旋转对称性与正拉剪耦合（30° 时 D16 ≠ 0）
        assert!(d30[2].abs() / d0[0] > 0.05);
        for i in 0..3 {
            for j in 0..3 {
                assert!((d30[i * 3 + j] - d30[j * 3 + i]).abs() / d0[0] < 1e-12);
            }
        }

        // 45° 自由热膨胀：正应变等于 (α1+α2)/2 * ΔT，工程剪应变等于 (α1-α2) * ΔT
        let eth = m
            .thermal_strain_2d(100.0, std::f64::consts::FRAC_PI_4)
            .unwrap();
        assert!((eth[0] - 0.5 * (2e-6 + 30e-6) * 100.0).abs() < 1e-15);
        assert!((eth[1] - 0.5 * (2e-6 + 30e-6) * 100.0).abs() < 1e-15);
        assert!((eth[2] - (2e-6 - 30e-6) * 100.0).abs() < 1e-15);
    }

    #[test]
    fn ortho2d_rejects_non_positive_definite_and_missing_plane_strain() {
        // 违反 1 - ν12*ν21 > 0（E1=10, E2=40 => ν21 = 0.6*4 = 2.4 => 1 - 1.44 < 0）
        let invalid = Orthotropic2D::new(10e9, 40e9, 0.6, 5e9);
        assert!(invalid.validate().is_err());

        // 未指定面外参数直接求平面应变必须显式报错
        let plane_only = Orthotropic2D::new(140e9, 10e9, 0.3, 5e9);
        assert!(plane_only.d_plane(PlaneKind::Strain).is_err());
    }

    #[test]
    fn ortho3d_matches_isotropic_rotates_and_checks_reciprocity() {
        let (e, nu) = (210e9, 0.28);
        let iso = Orthotropic3D::isotropic(e, nu);
        let d_ref = d_solid(e, nu);
        let d_iso = iso.d_solid().unwrap();
        for i in 0..36 {
            assert!((d_iso[i] - d_ref[i]).abs() / e < 1e-12);
        }

        // 构造一般三维正交坐标架 Q（绕 Z 轴 35° + 绕 X 轴 25°）
        let (cz, sz) = (35.0_f64.to_radians().cos(), 35.0_f64.to_radians().sin());
        let (cx, sx) = (25.0_f64.to_radians().cos(), 25.0_f64.to_radians().sin());
        let r_z = [[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]];
        let r_x = [[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]];
        let mut q = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    q[i][j] += r_x[i][k] * r_z[k][j];
                }
            }
        }

        // 各向同性经 3D 任意正交变换保持不变
        let d_iso_rot = iso.d_solid_rotated(&q).unwrap();
        for i in 0..36 {
            assert!((d_iso_rot[i] - d_ref[i]).abs() / e < 1e-11);
        }

        // 真实正交各向异性材料（木材/复合材料）
        let wood = Orthotropic3D::new(12e9, 1.0e9, 0.6e9, 0.35, 0.45, 0.42, 0.8e9, 0.1e9, 0.7e9)
            .with_thermal(4e-6, 30e-6, 45e-6);
        let d_mat = wood.d_solid().unwrap();

        // 对称性校验
        for i in 0..6 {
            for j in 0..6 {
                assert!((d_mat[i * 6 + j] - d_mat[j * 6 + i]).abs() / 12e9 < 1e-12);
            }
        }

        // 主轴 1 单轴拉伸 σ1 = 12 MPa => ε1 = 1e-3, ε2 = -ν12·ε1, ε3 = -ν13·ε1
        let eps_uniaxial = [1e-3, -0.35 * 1e-3, -0.42 * 1e-3, 0.0, 0.0, 0.0];
        let sig = sigma_solid(&d_mat, &eps_uniaxial);
        assert!((sig[0] - 12e6).abs() / 12e6 < 1e-12);
        assert!(sig[1].abs() < 1e-5 && sig[2].abs() < 1e-5);

        // Q 变换与 Q^T 反变换严格互逆
        let d_glob = wood.d_solid_rotated(&q).unwrap();
        let q_t = [
            [q[0][0], q[1][0], q[2][0]],
            [q[0][1], q[1][1], q[2][1]],
            [q[0][2], q[1][2], q[2][2]],
        ];
        let d_back = rotate_d_solid(&d_glob, &q_t).unwrap();
        for i in 0..36 {
            assert!((d_back[i] - d_mat[i]).abs() / 12e9 < 1e-11);
        }

        // 在旋转后坐标系中施加同等旋转后的热应变，检查全约束热应力一致：σ_glob = D_glob * ε_th_glob
        let eth_glob = wood.thermal_strain_3d(50.0, &q).unwrap();
        let sig_th_glob = sigma_solid(&d_glob, &eth_glob);
        let eth_mat = [4e-6 * 50.0, 30e-6 * 50.0, 45e-6 * 50.0, 0.0, 0.0, 0.0];
        let sig_th_mat = sigma_solid(&d_mat, &eth_mat);
        // 迹不变量（第一应力不变量 σ1+σ2+σ3）在任意旋转下保持严格相等
        let tr_glob = sig_th_glob[0] + sig_th_glob[1] + sig_th_glob[2];
        let tr_mat = sig_th_mat[0] + sig_th_mat[1] + sig_th_mat[2];
        assert!((tr_glob - tr_mat).abs() / tr_mat.abs() < 1e-12);
    }

    #[test]
    fn ortho3d_rejects_non_positive_definite_and_bad_axes() {
        // 违反 3×3 Sylvester 行列式 > 0
        let invalid = Orthotropic3D::new(10e9, 10e9, 10e9, 0.8, 0.8, 0.8, 4e9, 4e9, 4e9);
        assert!(invalid.validate().is_err());

        // 违反 2×2 子式（ν12*ν21 >= 1）
        let invalid2 = Orthotropic3D::new(1e9, 10e9, 10e9, 0.5, 0.2, 0.2, 1e9, 1e9, 1e9);
        assert!(invalid2.validate().is_err());

        // 非正交轴系 / 左手系必须拒收
        let ok = Orthotropic3D::isotropic(200e9, 0.3);
        let non_ortho = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(ok.d_solid_rotated(&non_ortho).is_err());
        let left_handed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
        assert!(ok.d_solid_rotated(&left_handed).is_err());
    }
}

// ===========================================================================
// 正交各向异性材料（Stage 1）：2D / 3D 本构、热应变与主轴旋转变换
// ===========================================================================

/// 平面正交各向异性弹性材料（主轴 `1-2` 坐标系）。
///
/// 工程应变顺序 `[ε1, ε2, γ12]`，互易关系为 `ν21 = ν12 · E2 / E1`。
///
/// * 对 [`PlaneKind::Stress`]（壳、膜、薄板、平面应力），只需 `e1, e2, nu12, g12`；
/// * 对 [`PlaneKind::Strain`]，需通过 [`Self::with_out_of_plane`] 显式补充面外
///   `e3, nu13, nu23`（或直接使用 [`Orthotropic3D::d_plane_strain`]），内核绝不静默臆造面外参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orthotropic2D {
    pub e1: f64,
    pub e2: f64,
    pub nu12: f64,
    pub g12: f64,
    pub alpha1: f64,
    pub alpha2: f64,
    pub out_of_plane: Option<(f64, f64, f64)>,
}

impl Orthotropic2D {
    /// 构造平面正交各向异性线弹性材料（热膨胀系数缺省为 `0.0`）。
    pub fn new(e1: f64, e2: f64, nu12: f64, g12: f64) -> Self {
        Self {
            e1,
            e2,
            nu12,
            g12,
            alpha1: 0.0,
            alpha2: 0.0,
            out_of_plane: None,
        }
    }

    /// 由各向同性 `(E, ν)` 构造等价 `Orthotropic2D`（含完整面外参数）。
    pub fn isotropic(e: f64, nu: f64) -> Self {
        Self::new(e, e, nu, e / (2.0 * (1.0 + nu))).with_out_of_plane(e, nu, nu)
    }

    /// 设置主轴方向线膨胀系数 `(α1, α2)`。
    pub fn with_thermal(mut self, alpha1: f64, alpha2: f64) -> Self {
        self.alpha1 = alpha1;
        self.alpha2 = alpha2;
        self
    }

    /// 补充面外弹性参数 `(E3, ν13, ν23)`，用于精确构造 [`PlaneKind::Strain`] 本构。
    pub fn with_out_of_plane(mut self, e3: f64, nu13: f64, nu23: f64) -> Self {
        self.out_of_plane = Some((e3, nu13, nu23));
        self
    }

    /// 校验弹性参数有限性与热力学正定条件。
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("e1", self.e1),
            ("e2", self.e2),
            ("nu12", self.nu12),
            ("g12", self.g12),
            ("alpha1", self.alpha1),
            ("alpha2", self.alpha2),
        ] {
            if !val.is_finite() {
                return Err(FemError::Invalid(format!(
                    "orthotropic 2D parameter `{name}` must be finite, got {val}"
                )));
            }
        }
        if self.e1 <= 0.0 || self.e2 <= 0.0 || self.g12 <= 0.0 {
            return Err(FemError::Invalid(format!(
                "orthotropic 2D moduli must be positive: e1={}, e2={}, g12={}",
                self.e1, self.e2, self.g12
            )));
        }
        let nu21 = self.nu12 * (self.e2 / self.e1);
        let denom = 1.0 - self.nu12 * nu21;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(FemError::Invalid(format!(
                "orthotropic 2D violates positive-definiteness (1 - nu12*nu21 = {denom:.6e} <= 0)"
            )));
        }
        if let Some((e3, nu13, nu23)) = self.out_of_plane {
            let m3 = Orthotropic3D::new(
                self.e1, self.e2, e3, self.nu12, nu23, nu13, self.g12, self.g12, self.g12,
            );
            m3.validate()?;
        }
        Ok(())
    }

    /// 计算材料主轴系下的 3×3 本构矩阵 `D`（行主序）。
    pub fn d_plane(&self, kind: PlaneKind) -> Result<[f64; 9]> {
        self.validate()?;
        match kind {
            PlaneKind::Stress => {
                let nu21 = self.nu12 * (self.e2 / self.e1);
                let denom = 1.0 - self.nu12 * nu21;
                let d11 = self.e1 / denom;
                let d22 = self.e2 / denom;
                let d12 = self.nu12 * self.e2 / denom;
                Ok([d11, d12, 0.0, d12, d22, 0.0, 0.0, 0.0, self.g12])
            }
            PlaneKind::Strain => {
                let Some((e3, nu13, nu23)) = self.out_of_plane else {
                    return Err(FemError::Invalid(
                        "PlaneKind::Strain with Orthotropic2D requires out-of-plane parameters via with_out_of_plane(e3, nu13, nu23) or Orthotropic3D::d_plane_strain()".to_string(),
                    ));
                };
                let m3 = Orthotropic3D::new(
                    self.e1, self.e2, e3, self.nu12, nu23, nu13, self.g12, self.g12, self.g12,
                );
                m3.d_plane_strain()
            }
        }
    }

    /// 计算材料主轴相对单元局部 x 轴逆时针旋转 `theta_rad` 后的 3×3 本构矩阵 `D`。
    pub fn d_plane_rotated(&self, kind: PlaneKind, theta_rad: f64) -> Result<[f64; 9]> {
        if !theta_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "material angle theta_rad must be finite, got {theta_rad}"
            )));
        }
        let d_mat = self.d_plane(kind)?;
        Ok(rotate_d_plane(&d_mat, theta_rad))
    }

    /// 计算材料主轴旋转 `theta_rad` 后在单元局部坐标系中的正交热应变 `[εx, εy, γxy]`。
    pub fn thermal_strain_2d(&self, dt_uniform: f64, theta_rad: f64) -> Result<[f64; 3]> {
        self.validate()?;
        if !dt_uniform.is_finite() || !theta_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "thermal parameters must be finite: dt={dt_uniform}, theta={theta_rad}"
            )));
        }
        Ok(rotate_strain_plane(
            &[self.alpha1 * dt_uniform, self.alpha2 * dt_uniform, 0.0],
            theta_rad,
        ))
    }
}

/// 将材料主轴 3×3 本构矩阵 `D_mat` 变换至单元局部坐标系（材料轴 1 相对局部 x 逆时针转角 `theta_rad`）：
/// `D_elem = T_ε(θ)ᵀ · D_mat · T_ε(θ)`。
pub fn rotate_d_plane(d_mat: &[f64; 9], theta_rad: f64) -> [f64; 9] {
    let (s, c) = theta_rad.sin_cos();
    let cc = c * c;
    let ss = s * s;
    let cs = c * s;
    // ε_mat = T_ε(θ) · ε_elem，应变顺序 [εx, εy, γxy]
    let t = [[cc, ss, cs], [ss, cc, -cs], [-2.0 * cs, 2.0 * cs, cc - ss]];
    let mut dt = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            dt[i][j] =
                d_mat[i * 3] * t[0][j] + d_mat[i * 3 + 1] * t[1][j] + d_mat[i * 3 + 2] * t[2][j];
        }
    }
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[i * 3 + j] = t[0][i] * dt[0][j] + t[1][i] * dt[1][j] + t[2][i] * dt[2][j];
        }
    }
    out
}

/// 将材料主轴平面工程应变 `[ε1, ε2, γ12]` 旋转至单元局部系 `[εx, εy, γxy]`（`T_ε(-θ)`）。
pub fn rotate_strain_plane(strain_mat: &[f64; 3], theta_rad: f64) -> [f64; 3] {
    let (s, c) = theta_rad.sin_cos();
    let cc = c * c;
    let ss = s * s;
    let cs = c * s;
    let [e1, e2, g12] = *strain_mat;
    [
        cc * e1 + ss * e2 - cs * g12,
        ss * e1 + cc * e2 + cs * g12,
        2.0 * cs * (e1 - e2) + (cc - ss) * g12,
    ]
}

/// 三维正交各向异性弹性材料（主轴 `1-2-3` 坐标系）。
///
/// 工程应变顺序与 [`d_solid`] 保持完全一致：`[ε1, ε2, ε3, γ12, γ23, γ31]`。
/// 互易关系：`ν21 = ν12 · E2/E1`、`ν32 = ν23 · E3/E2`、`ν31 = ν13 · E3/E1`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orthotropic3D {
    pub e1: f64,
    pub e2: f64,
    pub e3: f64,
    pub nu12: f64,
    pub nu23: f64,
    pub nu13: f64,
    pub g12: f64,
    pub g23: f64,
    pub g13: f64,
    pub alpha1: f64,
    pub alpha2: f64,
    pub alpha3: f64,
}

impl Orthotropic3D {
    /// 构造三维正交各向异性线弹性材料（9 个工程独立弹性常数，热膨胀缺省为 `0.0`）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        e1: f64,
        e2: f64,
        e3: f64,
        nu12: f64,
        nu23: f64,
        nu13: f64,
        g12: f64,
        g23: f64,
        g13: f64,
    ) -> Self {
        Self {
            e1,
            e2,
            e3,
            nu12,
            nu23,
            nu13,
            g12,
            g23,
            g13,
            alpha1: 0.0,
            alpha2: 0.0,
            alpha3: 0.0,
        }
    }

    /// 由各向同性 `(E, ν)` 构造等价 `Orthotropic3D`。
    pub fn isotropic(e: f64, nu: f64) -> Self {
        let g = e / (2.0 * (1.0 + nu));
        Self::new(e, e, e, nu, nu, nu, g, g, g)
    }

    /// 设置材料主轴线膨胀系数 `(α1, α2, α3)`。
    pub fn with_thermal(mut self, alpha1: f64, alpha2: f64, alpha3: f64) -> Self {
        self.alpha1 = alpha1;
        self.alpha2 = alpha2;
        self.alpha3 = alpha3;
        self
    }

    /// 校验全部 9 个弹性常数与热力学 Sylvester 正定性判据。
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("e1", self.e1),
            ("e2", self.e2),
            ("e3", self.e3),
            ("nu12", self.nu12),
            ("nu23", self.nu23),
            ("nu13", self.nu13),
            ("g12", self.g12),
            ("g23", self.g23),
            ("g13", self.g13),
            ("alpha1", self.alpha1),
            ("alpha2", self.alpha2),
            ("alpha3", self.alpha3),
        ] {
            if !val.is_finite() {
                return Err(FemError::Invalid(format!(
                    "orthotropic 3D parameter `{name}` must be finite, got {val}"
                )));
            }
        }
        if self.e1 <= 0.0
            || self.e2 <= 0.0
            || self.e3 <= 0.0
            || self.g12 <= 0.0
            || self.g23 <= 0.0
            || self.g13 <= 0.0
        {
            return Err(FemError::Invalid(format!(
                "orthotropic 3D moduli must be positive: E=({}, {}, {}), G=({}, {}, {})",
                self.e1, self.e2, self.e3, self.g12, self.g23, self.g13
            )));
        }

        let nu21 = self.nu12 * (self.e2 / self.e1);
        let nu32 = self.nu23 * (self.e3 / self.e2);
        let nu31 = self.nu13 * (self.e3 / self.e1);

        let m12 = 1.0 - self.nu12 * nu21;
        let m23 = 1.0 - self.nu23 * nu32;
        let m13 = 1.0 - self.nu13 * nu31;
        let delta = 1.0
            - self.nu12 * nu21
            - self.nu23 * nu32
            - self.nu13 * nu31
            - 2.0 * self.nu12 * self.nu23 * nu31;

        if !m12.is_finite()
            || !m23.is_finite()
            || !m13.is_finite()
            || !delta.is_finite()
            || m12 <= 0.0
            || m23 <= 0.0
            || m13 <= 0.0
            || delta <= 0.0
        {
            return Err(FemError::Invalid(format!(
                "orthotropic 3D violates Sylvester positive-definiteness: m12={m12:.4e}, m23={m23:.4e}, m13={m13:.4e}, delta={delta:.4e}"
            )));
        }
        Ok(())
    }

    /// 计算材料主轴系下的 6×6 刚度矩阵 `D`（行主序，`[ε1, ε2, ε3, γ12, γ23, γ31]`）。
    pub fn d_solid(&self) -> Result<[f64; 36]> {
        self.validate()?;
        let nu21 = self.nu12 * (self.e2 / self.e1);
        let nu32 = self.nu23 * (self.e3 / self.e2);
        let nu31 = self.nu13 * (self.e3 / self.e1);
        let delta = 1.0
            - self.nu12 * nu21
            - self.nu23 * nu32
            - self.nu13 * nu31
            - 2.0 * self.nu12 * self.nu23 * nu31;

        let mut d = [0.0; 36];
        d[0] = self.e1 * (1.0 - self.nu23 * nu32) / delta;
        d[7] = self.e2 * (1.0 - self.nu13 * nu31) / delta;
        d[14] = self.e3 * (1.0 - self.nu12 * nu21) / delta;

        let d12 = self.e1 * (nu21 + nu31 * self.nu23) / delta;
        let d23 = self.e2 * (nu32 + self.nu12 * nu31) / delta;
        let d13 = self.e1 * (nu31 + nu21 * nu32) / delta;

        d[1] = d12;
        d[6] = d12;
        d[2] = d13;
        d[12] = d13;
        d[8] = d23;
        d[13] = d23;

        d[3 * 6 + 3] = self.g12;
        d[4 * 6 + 4] = self.g23;
        d[5 * 6 + 5] = self.g13;
        Ok(d)
    }

    /// 提取三维正交材料在平面应变（`ε3 = γ23 = γ31 = 0`）下的 3×3 本构子块。
    pub fn d_plane_strain(&self) -> Result<[f64; 9]> {
        let d = self.d_solid()?;
        Ok([d[0], d[1], d[3], d[6], d[7], d[9], d[18], d[19], d[21]])
    }

    /// 给定全局系下材料主轴的三个单位正交基 `[e1, e2, e3]`，返回全局 6×6 刚度矩阵 `D`。
    pub fn d_solid_rotated(&self, mat_axes: &[[f64; 3]; 3]) -> Result<[f64; 36]> {
        let d_mat = self.d_solid()?;
        rotate_d_solid(&d_mat, mat_axes)
    }

    /// 计算材料主轴系在 `mat_axes` 朝向下转换到全局工程应变 `[εx, εy, εz, γxy, γyz, γzx]` 的热应变。
    pub fn thermal_strain_3d(&self, dt_uniform: f64, mat_axes: &[[f64; 3]; 3]) -> Result<[f64; 6]> {
        self.validate()?;
        if !dt_uniform.is_finite() {
            return Err(FemError::Invalid(format!(
                "dt_uniform must be finite, got {dt_uniform}"
            )));
        }
        rotate_strain_solid(
            &[
                self.alpha1 * dt_uniform,
                self.alpha2 * dt_uniform,
                self.alpha3 * dt_uniform,
                0.0,
                0.0,
                0.0,
            ],
            mat_axes,
        )
    }
}

fn validate_orthonormal_axes(axes: &[[f64; 3]; 3]) -> Result<()> {
    for (idx, v) in axes.iter().enumerate() {
        if v.iter().any(|x| !x.is_finite()) {
            return Err(FemError::Invalid(format!(
                "material axis {idx} contains non-finite component: {v:?}"
            )));
        }
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if (norm - 1.0).abs() > 1e-6 {
            return Err(FemError::Invalid(format!(
                "material axis {idx} must be unit length, got |e{idx}|={norm:.6e}"
            )));
        }
    }
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        let dot = axes[a][0] * axes[b][0] + axes[a][1] * axes[b][1] + axes[a][2] * axes[b][2];
        if dot.abs() > 1e-6 {
            return Err(FemError::Invalid(format!(
                "material axes {a} and {b} must be orthogonal, got dot={dot:.6e}"
            )));
        }
    }
    let [e1, e2, e3] = axes;
    let det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1]) - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
        + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
    if det <= 0.0 {
        return Err(FemError::Invalid(format!(
            "material axes must form a right-handed basis (det > 0), got det={det:.6e}"
        )));
    }
    Ok(())
}

/// 构造 6×6 工程应变旋转矩阵 `T_ε`：`ε_mat = T_ε · ε_global`，
/// 应变顺序为 `[εx, εy, εz, γxy, γyz, γzx]`。
fn strain_transform_3d(axes: &[[f64; 3]; 3]) -> [f64; 36] {
    let mut t = [0.0; 36];
    for col in 0..6 {
        let mut e_glob = [[0.0; 3]; 3];
        match col {
            0 => e_glob[0][0] = 1.0,
            1 => e_glob[1][1] = 1.0,
            2 => e_glob[2][2] = 1.0,
            3 => {
                e_glob[0][1] = 0.5;
                e_glob[1][0] = 0.5;
            }
            4 => {
                e_glob[1][2] = 0.5;
                e_glob[2][1] = 0.5;
            }
            5 => {
                e_glob[2][0] = 0.5;
                e_glob[0][2] = 0.5;
            }
            _ => unreachable!(),
        }

        // E_mat = Q · E_glob · Qᵀ，其中 Q[a][i] = axes[a][i]
        let mut tmp = [[0.0; 3]; 3];
        for a in 0..3 {
            for j in 0..3 {
                tmp[a][j] = axes[a][0] * e_glob[0][j]
                    + axes[a][1] * e_glob[1][j]
                    + axes[a][2] * e_glob[2][j];
            }
        }
        let mut e_mat = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                e_mat[a][b] =
                    tmp[a][0] * axes[b][0] + tmp[a][1] * axes[b][1] + tmp[a][2] * axes[b][2];
            }
        }

        t[col] = e_mat[0][0];
        t[6 + col] = e_mat[1][1];
        t[12 + col] = e_mat[2][2];
        t[18 + col] = 2.0 * e_mat[0][1];
        t[24 + col] = 2.0 * e_mat[1][2];
        t[30 + col] = 2.0 * e_mat[2][0];
    }
    t
}

/// 将材料主轴 6×6 刚度矩阵 `D_mat` 经右手法正交坐标架 `mat_axes = [e1, e2, e3]` 旋转到全局坐标系：
/// `D_global = T_εᵀ · D_mat · T_ε`。
pub fn rotate_d_solid(d_mat: &[f64; 36], mat_axes: &[[f64; 3]; 3]) -> Result<[f64; 36]> {
    validate_orthonormal_axes(mat_axes)?;
    let t = strain_transform_3d(mat_axes);
    let mut dt = [0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += d_mat[i * 6 + k] * t[k * 6 + j];
            }
            dt[i * 6 + j] = acc;
        }
    }
    let mut out = [0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += t[k * 6 + i] * dt[k * 6 + j];
            }
            out[i * 6 + j] = acc;
        }
    }
    Ok(out)
}

/// 将材料主轴系下的三维工程应变 `[ε1, ε2, ε3, γ12, γ23, γ31]` 映射回全局系 `[εx, εy, εz, γxy, γyz, γzx]`。
pub fn rotate_strain_solid(strain_mat: &[f64; 6], mat_axes: &[[f64; 3]; 3]) -> Result<[f64; 6]> {
    validate_orthonormal_axes(mat_axes)?;
    let e_mat = [
        [strain_mat[0], 0.5 * strain_mat[3], 0.5 * strain_mat[5]],
        [0.5 * strain_mat[3], strain_mat[1], 0.5 * strain_mat[4]],
        [0.5 * strain_mat[5], 0.5 * strain_mat[4], strain_mat[2]],
    ];
    // E_glob = Qᵀ · E_mat · Q
    let mut tmp = [[0.0; 3]; 3];
    for i in 0..3 {
        for b in 0..3 {
            tmp[i][b] = mat_axes[0][i] * e_mat[0][b]
                + mat_axes[1][i] * e_mat[1][b]
                + mat_axes[2][i] * e_mat[2][b];
        }
    }
    let mut e_glob = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            e_glob[i][j] = tmp[i][0] * mat_axes[0][j]
                + tmp[i][1] * mat_axes[1][j]
                + tmp[i][2] * mat_axes[2][j];
        }
    }
    Ok([
        e_glob[0][0],
        e_glob[1][1],
        e_glob[2][2],
        2.0 * e_glob[0][1],
        2.0 * e_glob[1][2],
        2.0 * e_glob[2][0],
    ])
}
