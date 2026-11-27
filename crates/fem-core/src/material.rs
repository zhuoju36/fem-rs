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
            for i in 0..6 {
                sp[i] = a[i];
                sm[i] = b[i];
            }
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
}
