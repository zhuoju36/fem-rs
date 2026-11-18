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
