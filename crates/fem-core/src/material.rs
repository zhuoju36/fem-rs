//! 材料：线弹性本构矩阵。
//!
//! P2 阶段只做线弹性；`D` 矩阵按平面应力 / 平面应变 / 三维三种情况给出。
//! P5（材料非线性）会在同一处扩展为带内变量的本构（返回映射 + 一致切线）。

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
}
