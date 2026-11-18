//! P4b 总 Lagrangian（Hex8TL）验证。
//!
//! 1. **刚体转动零应变能**（最强判据）：Green 应变必须客观，
//!    30° 有限转动下内力应为零（小应变张量在此会虚假产生应变/应力）；
//! 2. **小变形极限**：与线性六面体单元的内力一致；
//! 3. **单轴大变形**：与解析的第二 Piola–Kirchhoff 应力对照。

use fem_core::element::continuum::Hex8;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::{ElemCtx, Element};

const E: f64 = 200e9;
const NU: f64 = 0.3;

fn cube() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
}

/// 刚体转动 30°（绕 z 轴）：Green 应变客观 ⇒ 内力必须为零。
#[test]
fn tl_rigid_rotation_has_zero_force() {
    let coords = cube();
    let theta = std::f64::consts::PI / 6.0;
    let (c, s) = (theta.cos(), theta.sin());
    let dof_index: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        let rx = c * p[0] - s * p[1];
        let ry = s * p[0] + c * p[1];
        u[3 * i] = rx - p[0];
        u[3 * i + 1] = ry - p[1];
        u[3 * i + 2] = 0.0;
    }
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let scale = E * 1.0;
    assert!(fmax < 1e-6 * scale, "刚体转动下出现内力 {fmax:.3e}");
}

/// 小变形极限：与线性 Hex8 一致。
#[test]
fn tl_small_strain_matches_linear() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    let eps = 1e-6;
    for (i, p) in coords.iter().enumerate() {
        u[3 * i] = -NU * eps * p[0];
        u[3 * i + 1] = -NU * eps * p[1];
        u[3 * i + 2] = eps * p[2];
    }
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    let tl = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let lin = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let (_, f_tl) = tl.tangent(&ctx).unwrap();
    let (_, f_lin) = lin.tangent(&ctx).unwrap();
    let scale = f_lin.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for i in 0..24 {
        let err = (f_tl[i] - f_lin[i]).abs() / scale.max(1e-30);
        assert!(err < 1e-6, "分量 {i}: TL {:.6e} vs 线性 {:.6e}", f_tl[i], f_lin[i]);
    }
}

/// 单轴大变形：第二 PK 应力 S = D:E，f_int 与解析一致；切线对称。
#[test]
fn tl_uniaxial_large_strain() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let eps = 0.02;
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        u[3 * i + 2] = eps * p[2];
    }
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    let (k, f) = el.tangent(&ctx).unwrap();
    let top: f64 = [14usize, 17, 20, 23].iter().map(|&i| f[i]).sum();
    let e_zz = eps + 0.5 * eps * eps;
    let s_zz = 0.7 * E / (1.3 * 0.4) * e_zz;
    assert!(
        (top - s_zz).abs() / s_zz < 1e-6,
        "顶面内力 {top:.6e} vs 解析 {s_zz:.6e}"
    );
    let kmax = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for a in 0..24 {
        for b in 0..24 {
            assert!((k[a * 24 + b] - k[b * 24 + a]).abs() / kmax < 1e-10, "切线不对称");
        }
    }
}
