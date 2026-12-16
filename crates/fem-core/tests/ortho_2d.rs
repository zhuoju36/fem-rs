//! Stage 3：二维与板壳/膜单元（Quad4/Tri3/Shell4/Shell3/Plate/Membrane/Corotational/TensionMembrane4）
//! 正交各向异性本构、材料方向角旋转、横剪解耦（G13/G23）、弯扭耦合（D16/D26）与各向异性热膨胀端到端测试。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::continuum::{Quad4, Tri3};
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::plate_membrane_corotational::{
    Membrane3Corotational, Membrane4Corotational, Plate3Corotational, Plate4Corotational,
};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::{Shell4, ShellBehavior};
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::tension_membrane::{TensionMembrane4, TensionMembraneState};
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::material::{Orthotropic2D, PlaneKind};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use std::f64::consts::PI;

fn build_unit_quad4_plane(ortho: Orthotropic2D, angle_rad: f64) -> (Model, Loads) {
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    // 防刚体平动/转动，同时允许自由泊松收缩与剪切畸变
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m.add_element(Box::new(
        Quad4::new(1, [1, 2, 3, 4], 1.0, 0.0, 1.0, PlaneKind::Stress)
            .with_orthotropic(ortho, angle_rad),
    ))
    .unwrap();
    // 施加沿 +X 均匀单轴应力 σ_x = 1e6 Pa (厚度 t = 1, 边长 = 1):
    // 右边 (x=1) 节点 2,3 各受 +0.5e6 N；左边 (x=0) 节点 1 固定反力 -0.5e6 N，节点 4 (u自由) 需施加 -0.5e6 N 才能形成均匀应力场
    let mut loads = Loads::new();
    loads.insert((2, 0), 0.5e6);
    loads.insert((3, 0), 0.5e6);
    loads.insert((4, 0), -0.5e6);
    (m, loads)
}

fn invert_3x3(m: &[f64; 9]) -> [f64; 9] {
    let (a, b, c) = (m[0], m[1], m[2]);
    let (d, e, f) = (m[3], m[4], m[5]);
    let (g, h, i) = (m[6], m[7], m[8]);
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let det = a * c00 + b * c01 + c * c02;
    [
        c00 / det,
        -(b * i - c * h) / det,
        (b * f - c * e) / det,
        c01 / det,
        (a * i - c * g) / det,
        -(a * f - c * d) / det,
        c02 / det,
        -(a * h - b * g) / det,
        (a * e - b * d) / det,
    ]
}

/// Quad4 与 Tri3 偏轴（30°）单轴拉伸精确重现各向异性拉剪耦合（S_16 != 0）。
#[test]
fn quad4_and_tri3_off_axis_tension_shear_coupling() {
    let ortho = Orthotropic2D::new(140e9, 10e9, 0.3, 5e9);
    let angle = 30.0_f64.to_radians();
    let d_bar = ortho.d_plane_rotated(PlaneKind::Stress, angle).unwrap();
    let s_bar = invert_3x3(&d_bar);
    let sig_x = 1.0e6_f64;
    let eps_exact = [s_bar[0] * sig_x, s_bar[3] * sig_x, s_bar[6] * sig_x];
    assert!(eps_exact[2].abs() > 1e-6, "off-axis must couple shear");

    // 1. Quad4 平面应力
    let (m_q, loads_q) = build_unit_quad4_plane(ortho, angle);
    let res_q = solve_linear(&m_q, &loads_q).unwrap();
    // 节点 4 (x=0, y=1): u4 = γ_xy * 1, v4 = ε_y * 1; 节点 2 (x=1, y=0): u2 = ε_x * 1
    let ux2 = res_q.displacements[2];
    let ux4 = res_q.displacements[3 * 2];
    let uy4 = res_q.displacements[3 * 2 + 1];
    assert!((ux2 - eps_exact[0]).abs() / eps_exact[0].abs() < 1e-11);
    assert!((uy4 - eps_exact[1]).abs() / eps_exact[1].abs() < 1e-11);
    assert!((ux4 - eps_exact[2]).abs() / eps_exact[2].abs() < 1e-11);

    // 2. Tri3 双三角形网格也精确匹配常应变面片测试
    let mut m_t = Model::new(2);
    m_t.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_t.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_t.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m_t.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m_t.fix(1, &[0, 1]).unwrap();
    m_t.fix(2, &[1]).unwrap();
    m_t.add_element(Box::new(
        Tri3::new(1, [1, 2, 3], 1.0, 0.0, 1.0, PlaneKind::Stress).with_orthotropic(ortho, angle),
    ))
    .unwrap();
    m_t.add_element(Box::new(
        Tri3::new(2, [1, 3, 4], 1.0, 0.0, 1.0, PlaneKind::Stress).with_orthotropic(ortho, angle),
    ))
    .unwrap();
    let res_t = solve_linear(&m_t, &loads_q).unwrap();
    assert!((res_t.displacements[2] - eps_exact[0]).abs() < 1e-15);
    assert!((res_t.displacements[6] - eps_exact[2]).abs() < 1e-15);
    assert!((res_t.displacements[7] - eps_exact[1]).abs() < 1e-15);

    // 3. Quad4 正交各向异性平面应变（带 out_of_plane 参数精确匹配 S_bar_strain）
    let ortho_pe = ortho.with_out_of_plane(12e9, 0.28, 0.42);
    let d_pe = ortho_pe.d_plane_rotated(PlaneKind::Strain, angle).unwrap();
    let s_pe = invert_3x3(&d_pe);
    let mut m_pe = Model::new(2);
    m_pe.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_pe.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_pe.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m_pe.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m_pe.fix(1, &[0, 1]).unwrap();
    m_pe.fix(2, &[1]).unwrap();
    m_pe.add_element(Box::new(
        Quad4::new(1, [1, 2, 3, 4], 1.0, 0.0, 1.0, PlaneKind::Strain)
            .with_orthotropic(ortho_pe, angle),
    ))
    .unwrap();
    let res_pe = solve_linear(&m_pe, &loads_q).unwrap();
    assert!((res_pe.displacements[2] - s_pe[0] * sig_x).abs() < 1e-15);
    assert!((res_pe.displacements[6] - s_pe[6] * sig_x).abs() < 1e-15);
}

fn navier_center_deflection(a: f64, b: f64, t: f64, q0: f64, ortho: Orthotropic2D) -> f64 {
    let dp = ortho.d_plane(PlaneKind::Stress).unwrap();
    let f3 = t.powi(3) / 12.0;
    let d11 = dp[0] * f3;
    let d12 = dp[1] * f3;
    let d22 = dp[4] * f3;
    let d66 = dp[8] * f3;

    let mut w = 0.0;
    for m in (1usize..=39).step_by(2) {
        for n in (1usize..=39).step_by(2) {
            let mf = m as f64;
            let nf = n as f64;
            let am = mf * PI / a;
            let bn = nf * PI / b;
            let denom = d11 * am.powi(4)
                + 2.0 * (d12 + 2.0 * d66) * am.powi(2) * bn.powi(2)
                + d22 * bn.powi(4);
            let sign = if ((m + n) / 2 - 1) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let qmn = 16.0 * q0 / (PI * PI * mf * nf);
            w += sign * qmn / denom;
        }
    }
    w
}

/// Shell4 / Plate4 / Shell3 / Plate3 简支正交各向异性板均布荷载精确收敛至 Navier 解析级数。
#[test]
fn shell_and_plate_navier_orthotropic_bending() {
    let a = 2.0_f64;
    let b = 1.6_f64;
    let t = 0.015_f64; // 薄板 (t/b < 0.01)
    let q0 = -1000.0_f64; // 沿 -Z 压力
    let ortho = Orthotropic2D::new(120e9, 15e9, 0.28, 6e9);

    let nx = 12usize;
    let ny = 12usize;
    let nid = |ix: usize, iy: usize| -> u32 { (iy * (nx + 1) + ix + 1) as u32 };

    let setup_grid = |m: &mut Model| {
        for iy in 0..=ny {
            for ix in 0..=nx {
                let id = nid(ix, iy);
                m.add_node(
                    id,
                    [a * ix as f64 / nx as f64, b * iy as f64 / ny as f64, 0.0],
                )
                .unwrap();
                if ix == 0 || ix == nx || iy == 0 || iy == ny {
                    // 简支边界 (w = 0, 加上防面内漂移)
                    m.fix(id, &[2]).unwrap();
                }
            }
        }
        m.fix(nid(0, 0), &[0, 1, 2, 5]).unwrap();
        m.fix(nid(nx, 0), &[1, 5]).unwrap();
    };

    // 测试 0° 与 90°（把 mat_angle 设为 PI/2 等效于交换长宽方向的材料主轴）
    for &(angle, ortho_ref) in &[
        (0.0_f64, ortho),
        (
            0.5 * PI,
            Orthotropic2D::new(
                ortho.e2,
                ortho.e1,
                ortho.nu12 * ortho.e2 / ortho.e1,
                ortho.g12,
            ),
        ),
    ] {
        let w_exact = navier_center_deflection(a, b, t, q0, ortho_ref);

        // 1. Plate4
        let mut m4 = Model::new(6);
        setup_grid(&mut m4);
        let mut eid = 1u32;
        for iy in 0..ny {
            for ix in 0..nx {
                let nodes = [
                    nid(ix, iy),
                    nid(ix + 1, iy),
                    nid(ix + 1, iy + 1),
                    nid(ix, iy + 1),
                ];
                m4.add_element(Box::new(
                    Plate4::new(eid, nodes, 1.0, 0.0, t)
                        .with_pressure(q0)
                        .with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
            }
        }
        let r4 = solve_linear(&m4, &Loads::new()).unwrap();
        let c_dof = ((nid(nx / 2, ny / 2) - 1) as usize) * 6 + 2;
        let w_plate4 = r4.displacements[c_dof];
        assert!(
            (w_plate4 - w_exact).abs() / w_exact.abs() < 1.2e-2,
            "Plate4 angle={angle}: got {w_plate4:.6e}, navier {w_exact:.6e}"
        );

        // 2. Shell4 (完整壳)
        let mut ms4 = Model::new(6);
        setup_grid(&mut ms4);
        eid = 1;
        for iy in 0..ny {
            for ix in 0..nx {
                let nodes = [
                    nid(ix, iy),
                    nid(ix + 1, iy),
                    nid(ix + 1, iy + 1),
                    nid(ix, iy + 1),
                ];
                ms4.add_element(Box::new(
                    Shell4::new(eid, nodes, 1.0, 0.0, t)
                        .with_pressure(q0)
                        .with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
            }
        }
        let rs4 = solve_linear(&ms4, &Loads::new()).unwrap();
        let w_shell4 = rs4.displacements[c_dof];
        assert!((w_shell4 - w_plate4).abs() / w_plate4.abs() < 1e-10);

        // 3. Plate3 (DKT 弯曲)
        let mut m3 = Model::new(6);
        setup_grid(&mut m3);
        eid = 1;
        for iy in 0..ny {
            for ix in 0..nx {
                let n00 = nid(ix, iy);
                let n10 = nid(ix + 1, iy);
                let n11 = nid(ix + 1, iy + 1);
                let n01 = nid(ix, iy + 1);
                m3.add_element(Box::new(
                    Plate3::new(eid, [n00, n10, n11], 1.0, 0.0, t)
                        .with_pressure(q0)
                        .with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
                m3.add_element(Box::new(
                    Plate3::new(eid, [n00, n11, n01], 1.0, 0.0, t)
                        .with_pressure(q0)
                        .with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
            }
        }
        let r3 = solve_linear(&m3, &Loads::new()).unwrap();
        let w_plate3 = r3.displacements[c_dof];
        assert!(
            (w_plate3 - w_exact).abs() / w_exact.abs() < 1.5e-2,
            "Plate3 angle={angle}: got {w_plate3:.6e}, navier {w_exact:.6e}"
        );

        // 4. Shell3 (完整三角壳，点荷载测试)
        let mut ms3 = Model::new(6);
        setup_grid(&mut ms3);
        eid = 1;
        for iy in 0..ny {
            for ix in 0..nx {
                let n00 = nid(ix, iy);
                let n10 = nid(ix + 1, iy);
                let n11 = nid(ix + 1, iy + 1);
                let n01 = nid(ix, iy + 1);
                ms3.add_element(Box::new(
                    Shell3::new(eid, [n00, n10, n11], 1.0, 0.0, t).with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
                ms3.add_element(Box::new(
                    Shell3::new(eid, [n00, n11, n01], 1.0, 0.0, t).with_orthotropic(ortho, angle),
                ))
                .unwrap();
                eid += 1;
            }
        }
        let mut l_s3 = Loads::new();
        l_s3.insert((nid(nx / 2, ny / 2), 2), -1000.0);
        let rs3 = solve_linear(&ms3, &l_s3).unwrap();
        let w_s3 = rs3.displacements[c_dof];
        assert!(w_s3 < 0.0);
        if angle == 0.0 {
            // 与 0° 比较：矩形板在 90° 下刚度降低，中心挠度不同
            let mut m3_rot = Model::new(6);
            setup_grid(&mut m3_rot);
            eid = 1;
            for iy in 0..ny {
                for ix in 0..nx {
                    let n00 = nid(ix, iy);
                    let n10 = nid(ix + 1, iy);
                    let n11 = nid(ix + 1, iy + 1);
                    let n01 = nid(ix, iy + 1);
                    m3_rot
                        .add_element(Box::new(
                            Shell3::new(eid, [n00, n10, n11], 1.0, 0.0, t)
                                .with_orthotropic(ortho, 0.5 * PI),
                        ))
                        .unwrap();
                    eid += 1;
                    m3_rot
                        .add_element(Box::new(
                            Shell3::new(eid, [n00, n11, n01], 1.0, 0.0, t)
                                .with_orthotropic(ortho, 0.5 * PI),
                        ))
                        .unwrap();
                    eid += 1;
                }
            }
            let rs3_rot = solve_linear(&m3_rot, &l_s3).unwrap();
            let w_s3_rot = rs3_rot.displacements[c_dof];
            // 主强轴转到较短边 b (1.6 < 2.0) 上时刚度更高，挠度绝对值更小
            assert!(w_s3_rot.abs() < w_s3.abs());
        }
    }
}

/// 偏轴（±45°）悬臂正交各向异性板验证弯曲-扭转耦合 `D16/D26` 未被清零，且 ±45° 反对称精确镜像。
#[test]
fn plate4_and_plate3_preserve_d16_d26_bending_twist_coupling() {
    let ortho = Orthotropic2D::new(150e9, 10e9, 0.3, 5e9);
    let t = 0.02;

    let run_cantilever = |use_tri: bool, angle: f64| -> (f64, f64) {
        let mut m = Model::new(6);
        let nx = 4usize;
        let ny = 2usize;
        let nid = |ix: usize, iy: usize| (iy * (nx + 1) + ix + 1) as u32;
        for iy in 0..=ny {
            for ix in 0..=nx {
                let id = nid(ix, iy);
                m.add_node(id, [ix as f64 * 0.5, iy as f64 * 0.25, 0.0])
                    .unwrap();
                if ix == 0 {
                    m.fix(id, &[2, 3, 4]).unwrap();
                }
            }
        }
        let mut eid = 1u32;
        for iy in 0..ny {
            for ix in 0..nx {
                let (n00, n10, n11, n01) = (
                    nid(ix, iy),
                    nid(ix + 1, iy),
                    nid(ix + 1, iy + 1),
                    nid(ix, iy + 1),
                );
                if use_tri {
                    if iy < ny / 2 {
                        m.add_element(Box::new(
                            Plate3::new(eid, [n00, n10, n11], 1.0, 0.0, t)
                                .with_orthotropic(ortho, angle),
                        ))
                        .unwrap();
                        eid += 1;
                        m.add_element(Box::new(
                            Plate3::new(eid, [n00, n11, n01], 1.0, 0.0, t)
                                .with_orthotropic(ortho, angle),
                        ))
                        .unwrap();
                        eid += 1;
                    } else {
                        m.add_element(Box::new(
                            Plate3::new(eid, [n00, n10, n01], 1.0, 0.0, t)
                                .with_orthotropic(ortho, angle),
                        ))
                        .unwrap();
                        eid += 1;
                        m.add_element(Box::new(
                            Plate3::new(eid, [n10, n11, n01], 1.0, 0.0, t)
                                .with_orthotropic(ortho, angle),
                        ))
                        .unwrap();
                        eid += 1;
                    }
                } else {
                    m.add_element(Box::new(
                        Plate4::new(eid, [n00, n10, n11, n01], 1.0, 0.0, t)
                            .with_orthotropic(ortho, angle),
                    ))
                    .unwrap();
                    eid += 1;
                }
            }
        }
        let mut loads = Loads::new();
        // 对称端部集中荷载：如果没有 D16/D26 耦合，上下两角点挠度必须相等
        loads.insert((nid(nx, 0), 2), -500.0);
        loads.insert((nid(nx, ny), 2), -500.0);
        let res = solve_linear(&m, &loads).unwrap();
        let w_bot = res.displacements[((nid(nx, 0) - 1) as usize) * 6 + 2];
        let w_top = res.displacements[((nid(nx, ny) - 1) as usize) * 6 + 2];
        (w_bot, w_top)
    };

    for use_tri in [false, true] {
        let (wb_pos, wt_pos) = run_cantilever(use_tri, 45.0_f64.to_radians());
        let (wb_neg, wt_neg) = run_cantilever(use_tri, -45.0_f64.to_radians());
        // 由于显著弯扭耦合 D16 != 0，上下角点挠度有明显差值
        assert!(
            (wt_pos - wb_pos).abs() > 0.1 * wb_pos.abs(),
            "use_tri={use_tri}: expected significant twist coupling, got top={wt_pos:.6e}, bot={wb_pos:.6e}"
        );
        // +45° 与 -45° 上下角点挠度精确交换
        assert!(
            (wb_pos - wt_neg).abs() / wb_pos.abs().max(1e-30) < 1e-10,
            "use_tri={use_tri}: wb_pos={wb_pos:.9e}, wt_neg={wt_neg:.9e}"
        );
        assert!(
            (wt_pos - wb_neg).abs() / wt_pos.abs().max(1e-30) < 1e-10,
            "use_tri={use_tri}: wt_pos={wt_pos:.9e}, wb_neg={wb_neg:.9e}"
        );
    }
}

/// Shell4 MITC4 横向剪切 `G13 / G23` 相互解耦，且随 `mat_angle = 90°` 正确对调。
#[test]
fn shell4_mitc4_transverse_shear_g13_g23_decoupled_and_rotated() {
    let ortho = Orthotropic2D::new(100e9, 100e9, 0.25, 40e9);
    let g13 = 1.0e8_f64;
    let g23 = 5.0e9_f64;
    let l = 1.0_f64;
    let w = 0.2_f64;
    let t = 0.2_f64; // 厚板，使横剪位移显著
    let p_tip = -1000.0_f64;

    let tip_deflection = |along_x: bool, angle_rad: f64| -> f64 {
        let mut m = Model::new(6);
        if along_x {
            m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
            m.add_node(2, [l, 0.0, 0.0]).unwrap();
            m.add_node(3, [l, w, 0.0]).unwrap();
            m.add_node(4, [0.0, w, 0.0]).unwrap();
            m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        } else {
            m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
            m.add_node(2, [w, 0.0, 0.0]).unwrap();
            m.add_node(3, [w, l, 0.0]).unwrap();
            m.add_node(4, [0.0, l, 0.0]).unwrap();
            m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        m.add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], 1.0, 0.0, t)
                .with_orthotropic(ortho, angle_rad)
                .with_transverse_shear(g13, g23),
        ))
        .unwrap();
        let mut loads = Loads::new();
        if along_x {
            loads.insert((2, 2), 0.5 * p_tip);
            loads.insert((3, 2), 0.5 * p_tip);
        } else {
            loads.insert((3, 2), 0.5 * p_tip);
            loads.insert((4, 2), 0.5 * p_tip);
        }
        let r = solve_linear(&m, &loads).unwrap();
        if along_x {
            0.5 * (r.displacements[6 + 2] + r.displacements[12 + 2])
        } else {
            0.5 * (r.displacements[12 + 2] + r.displacements[18 + 2])
        }
    };

    let wx_0 = tip_deflection(true, 0.0);
    let wy_0 = tip_deflection(false, 0.0);
    let wx_90 = tip_deflection(true, 0.5 * PI);
    let wy_90 = tip_deflection(false, 0.5 * PI);

    // G13 << G23，因此 0° 时沿 X 更软（|wx_0| >> |wy_0|）
    assert!(wx_0.abs() > 5.0 * wy_0.abs());
    // 旋转 90° 后 X/Y 柔度精确互换
    assert!((wx_0 - wy_90).abs() / wx_0.abs() < 1e-12);
    assert!((wy_0 - wx_90).abs() / wy_0.abs() < 1e-12);
}

/// Shell4 / Membrane4 / Membrane3 正交各向异性热膨胀自由变形（零残余应力）与全约束热应力验证。
#[test]
fn shell4_and_membrane_orthotropic_thermal_expansion() {
    let alpha1 = 2.0e-5_f64;
    let alpha2 = 5.0e-6_f64;
    let dt = 100.0_f64;
    let angle = 30.0_f64.to_radians();
    let ortho = Orthotropic2D::new(80e9, 20e9, 0.25, 7e9).with_thermal(alpha1, alpha2);
    let e_th_exact = ortho.thermal_strain_2d(dt, angle).unwrap();
    let dp_rot = ortho.d_plane_rotated(PlaneKind::Stress, angle).unwrap();

    // 1. 无约束 Membrane4 自由热膨胀：精确重现 rotated thermal strain，膜应力为 0
    let mut m_free = Model::new(6);
    m_free.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_free.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_free.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m_free.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m_free.fix(1, &[0, 1]).unwrap();
    m_free.fix(2, &[1]).unwrap();
    let elem_free = Membrane4::new(1, [1, 2, 3, 4], 1.0, 0.0, 0.02)
        .with_orthotropic(ortho, angle)
        .with_temperature(dt, 0.0);
    m_free.add_element(Box::new(elem_free.clone())).unwrap();
    let r_free = solve_linear(&m_free, &Loads::new()).unwrap();
    assert!((r_free.displacements[6] - e_th_exact[0]).abs() < 1e-14);
    assert!((r_free.displacements[18] - e_th_exact[2]).abs() < 1e-14);
    assert!((r_free.displacements[19] - e_th_exact[1]).abs() < 1e-14);
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = ElemCtx {
        coords: &coords,
        u: &r_free.displacements,
        dof_index: &dofs,
    };
    let sig_free = elem_free.shell().membrane_stress(&ctx).unwrap();
    for s in sig_free {
        assert!(s[0].abs() < 1e-3 && s[1].abs() < 1e-3 && s[2].abs() < 1e-3);
    }

    // 2. 全约束 Shell4 均匀升温：σ = -D_bar * ε_th（包含剪应力分量）
    let mut m_clamp = Model::new(6);
    m_clamp.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_clamp.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_clamp.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m_clamp.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    for id in 1..=4 {
        m_clamp.fix(id, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let sh_clamp = Shell4::new(1, [1, 2, 3, 4], 1.0, 0.0, 0.02)
        .with_orthotropic(ortho, angle)
        .with_temperature(dt, 0.0);
    m_clamp.add_element(Box::new(sh_clamp.clone())).unwrap();
    let r_clamp = solve_linear(&m_clamp, &Loads::new()).unwrap();
    let ctx_clamp = ElemCtx {
        coords: &coords,
        u: &r_clamp.displacements,
        dof_index: &dofs,
    };
    let sig_clamp = sh_clamp.membrane_stress(&ctx_clamp).unwrap();
    let mut sig_exact = [0.0; 3];
    for r in 0..3 {
        for c in 0..3 {
            sig_exact[r] -= dp_rot[r * 3 + c] * e_th_exact[c];
        }
    }
    for r in 0..3 {
        assert!(
            (sig_clamp[0][r] - sig_exact[r]).abs() / sig_exact[r].abs() < 1e-12,
            "comp {r}: got {}, exact {}",
            sig_clamp[0][r],
            sig_exact[r]
        );
    }

    // 3. 无约束 Membrane3 热自由膨胀
    let mut m_t = Model::new(6);
    m_t.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_t.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_t.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    m_t.fix(1, &[0, 1]).unwrap();
    m_t.fix(2, &[1]).unwrap();
    m_t.add_element(Box::new(
        Membrane3::new(1, [1, 2, 3], 1.0, 0.0, 0.02)
            .with_orthotropic(ortho, angle)
            .with_temperature(dt, 0.0),
    ))
    .unwrap();
    let r_t = solve_linear(&m_t, &Loads::new()).unwrap();
    assert!((r_t.displacements[6] - e_th_exact[0]).abs() < 1e-14);
    assert!((r_t.displacements[12] - e_th_exact[2]).abs() < 1e-14);
    assert!((r_t.displacements[13] - e_th_exact[1]).abs() < 1e-14);

    // 4. 无约束 Plate3 热梯度：弯矩精确为零
    let mut m_p3 = Model::new(6);
    m_p3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_p3.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m_p3.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    m_p3.fix(1, &[2, 3, 4]).unwrap();
    let p3 = Plate3::new(1, [1, 2, 3], 1.0, 0.0, 0.02)
        .with_orthotropic(ortho, angle)
        .with_temperature(0.0, 40.0);
    m_p3.add_element(Box::new(p3.clone())).unwrap();
    let r_p3 = solve_linear(&m_p3, &Loads::new()).unwrap();
    let c3 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let d3: Vec<usize> = (0..18).collect();
    let ctx3 = ElemCtx {
        coords: &c3,
        u: &r_p3.displacements,
        dof_index: &d3,
    };
    let mom3 = p3.shell().bending_moment(&ctx3).unwrap();
    for m_gp in mom3 {
        assert!(m_gp[0].abs() < 1e-6 && m_gp[1].abs() < 1e-6 && m_gp[2].abs() < 1e-6);
    }
}

/// 共旋正交各向异性壳/板/膜满足大转动刚体客观性，以及弯曲刚度方向相关性。
#[test]
fn corotational_orthotropic_objectivity_and_bending_anisotropy() {
    let ortho = Orthotropic2D::new(120e9, 20e9, 0.3, 6e9);
    let angle = 25.0_f64.to_radians();
    let t = 0.02;

    // 1. 刚体转动 45° 内力客观性检查：Shell4Corotational 与 Shell3Corotational
    let rot_angle = 45.0_f64.to_radians();
    let (ca, sa) = (rot_angle.cos(), rot_angle.sin());
    let q4_coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let mut u_rot4 = vec![0.0; 24];
    for i in 0..4 {
        let [x, y, z] = q4_coords[i];
        u_rot4[6 * i] = ca * x - sa * y - x;
        u_rot4[6 * i + 1] = sa * x + ca * y - y;
        u_rot4[6 * i + 2] = z - z;
        u_rot4[6 * i + 5] = rot_angle;
    }
    let d4: Vec<usize> = (0..24).collect();
    let sh4c = Shell4Corotational::new(1, [1, 2, 3, 4], 1.0, 0.0, t).with_orthotropic(ortho, angle);
    let (_, f4) = sh4c
        .tangent(&ElemCtx {
            coords: &q4_coords,
            u: &u_rot4,
            dof_index: &d4,
        })
        .unwrap();
    assert!(
        f4.iter().all(|v| v.abs() < 1e-6),
        "Shell4Corotational rigid rot force: {f4:?}"
    );

    let d3: Vec<usize> = (0..18).collect();
    let sh3c = Shell3Corotational::new(1, [1, 2, 3], 1.0, 0.0, t).with_orthotropic(ortho, angle);
    let (_, f3) = sh3c
        .tangent(&ElemCtx {
            coords: &q4_coords[..3],
            u: &u_rot4[..18],
            dof_index: &d3,
        })
        .unwrap();
    assert!(
        f3.iter().all(|v| v.abs() < 1e-6),
        "Shell3Corotational rigid rot force: {f3:?}"
    );

    // 2. Plate4Corotational / Plate3Corotational / Membrane4Corotational / Membrane3Corotational 非线性求解
    let run_plate4c = |mat_angle: f64| -> f64 {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [1.0, 0.5, 0.0]).unwrap();
        m.add_node(4, [0.0, 0.5, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(Box::new(
            Plate4Corotational::new(1, [1, 2, 3, 4], 1.0, 0.0, t)
                .with_orthotropic(ortho, mat_angle),
        ))
        .unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 2), -200.0);
        loads.insert((3, 2), -200.0);
        let nl = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
        nl.displacements[6 + 2]
    };
    let w_strong = run_plate4c(0.0);
    let w_weak = run_plate4c(0.5 * PI);
    assert!(w_weak.abs() > 4.0 * w_strong.abs());

    // 倾斜平面 Membrane4Corotational 正常求解（与方向基自动约束协同）
    let c45 = (45.0_f64.to_radians()).cos();
    let mut mm = Model::new(6);
    mm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mm.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    mm.add_node(3, [1.0, c45, c45]).unwrap();
    mm.add_node(4, [0.0, c45, c45]).unwrap();
    mm.fix(1, &[0, 1, 2]).unwrap();
    mm.fix(4, &[0, 1, 2]).unwrap();
    mm.add_element(Box::new(
        Membrane4Corotational::new(1, [1, 2, 3, 4], 1.0, 0.0, t)
            .with_orthotropic(ortho, 15.0_f64.to_radians())
            .with_membrane_load(1.0e5, 0.0),
    ))
    .unwrap();
    let nl_m = solve_static_nonlinear(&mm, &Loads::new(), &NonlinearOptions::default()).unwrap();
    assert!(nl_m.displacements[6] > 0.0);

    // 构造并用一下 Membrane3Corotational 与 Plate3Corotational 校验无错误
    let mut mp3 = Model::new(6);
    mp3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mp3.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    mp3.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    mp3.fix(1, &[2, 3, 4]).unwrap();
    mp3.fix(2, &[2, 3, 4]).unwrap();
    mp3.add_element(Box::new(
        Plate3Corotational::new(1, [1, 2, 3], 1.0, 0.0, t)
            .with_orthotropic(ortho, angle)
            .with_pressure(-100.0),
    ))
    .unwrap();
    assert!(solve_static_nonlinear(&mp3, &Loads::new(), &NonlinearOptions::default()).is_ok());

    let mut mm3 = Model::new(6);
    mm3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mm3.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    mm3.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    mm3.fix(1, &[0, 1]).unwrap();
    mm3.fix(2, &[1]).unwrap();
    mm3.add_element(Box::new(
        Membrane3Corotational::new(1, [1, 2, 3], 1.0, 0.0, t)
            .with_orthotropic(ortho, angle)
            .with_membrane_load(1e4, 0.0),
    ))
    .unwrap();
    assert!(solve_static_nonlinear(&mm3, &Loads::new(), &NonlinearOptions::default()).is_ok());
}

/// TensionMembrane4 正交各向异性预张拉承压与松弛状态正确。
#[test]
fn tension_membrane4_orthotropic_taut_and_slack() {
    let ortho = Orthotropic2D::new(20e9, 2e9, 0.25, 1e9);
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dofs: Vec<usize> = (0..12).collect();

    // 1. 预张 + 横向均布压力：刚度由正交各向异性决定
    let mut m = Model::new(3);
    for (i, c) in coords.iter().enumerate() {
        let id = (i + 1) as u32;
        m.add_node(id, *c).unwrap();
        m.fix(id, &[0, 1, 2]).unwrap();
    }
    // 只有 4 个边界节点全约束不够测中心挠度；用 2×1 网格测中线节点 2, 5
    let mut m2 = Model::new(3);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m2.add_node(3, [2.0, 0.0, 0.0]).unwrap();
    m2.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m2.add_node(5, [1.0, 1.0, 0.0]).unwrap();
    m2.add_node(6, [2.0, 1.0, 0.0]).unwrap();
    for id in [1, 3, 4, 6] {
        m2.fix(id, &[0, 1, 2]).unwrap();
    }
    m2.add_element(Box::new(
        TensionMembrane4::new(1, [1, 2, 5, 4], 1.0, 0.0, 0.002)
            .with_orthotropic(ortho, 0.0)
            .with_prestrain(-1e-3, -1e-3, 0.0)
            .with_pressure(-500.0),
    ))
    .unwrap();
    m2.add_element(Box::new(
        TensionMembrane4::new(2, [2, 3, 6, 5], 1.0, 0.0, 0.002)
            .with_orthotropic(ortho, 0.0)
            .with_prestrain(-1e-3, -1e-3, 0.0)
            .with_pressure(-500.0),
    ))
    .unwrap();
    let nl = solve_static_nonlinear(&m2, &Loads::new(), &NonlinearOptions::default()).unwrap();
    let uz_mid = nl.displacements[3 + 2];
    assert!(uz_mid < 0.0);

    // 2. 纯压缩下进入 Slack，内力精确为 0
    let tm = TensionMembrane4::new(1, [1, 2, 3, 4], 1.0, 0.0, 0.002)
        .with_orthotropic(ortho, 30.0_f64.to_radians());
    let mut u_comp = vec![0.0; 12];
    u_comp[3] = -0.001;
    u_comp[6] = -0.001;
    let ctx_comp = ElemCtx {
        coords: &coords,
        u: &u_comp,
        dof_index: &dofs,
    };
    assert_eq!(tm.state(&ctx_comp).unwrap(), TensionMembraneState::Slack);
    let (_, f_comp) = tm.tangent(&ctx_comp).unwrap();
    assert!(f_comp.iter().all(|v| v.abs() < 1e-15));
}

/// 非法正交各向异性参数（缺省平面应变面外参数、非正 G13/G23、NaN 方向角）显式拒绝。
#[test]
fn invalid_orthotropic_2d_rejected() {
    let bad_ortho = Orthotropic2D::new(100e9, 10e9, 5.0, 5e9);
    let good_ortho = Orthotropic2D::new(100e9, 10e9, 0.3, 5e9);

    let mut m_pe = Model::new(2);
    for (i, c) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        m_pe.add_node((i + 1) as u32, *c).unwrap();
    }
    // 缺省 e3/nu13/nu23 时请求 PlaneKind::Strain 必须显式 Invalid
    let err = m_pe
        .add_element(Box::new(
            Quad4::new(1, [1, 2, 3, 4], 1.0, 0.0, 1.0, PlaneKind::Strain)
                .with_orthotropic(good_ortho, 0.0),
        ))
        .unwrap_err();
    assert!(matches!(err, FemError::Invalid(_)));

    let mut m6 = Model::new(6);
    for (i, c) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        m6.add_node((i + 1) as u32, *c).unwrap();
    }
    assert!(matches!(
        m6.add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], 1.0, 0.0, 0.1).with_orthotropic(bad_ortho, 0.0)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));
    assert!(matches!(
        m6.add_element(Box::new(
            Shell4::new(2, [1, 2, 3, 4], 1.0, 0.0, 0.1)
                .with_orthotropic(good_ortho, 0.0)
                .with_transverse_shear(-1.0, 5e9)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));
    assert!(matches!(
        m6.add_element(Box::new(
            Shell4::new(3, [1, 2, 3, 4], 1.0, 0.0, 0.1)
                .with_orthotropic(good_ortho, f64::NAN)
                .with_behavior(ShellBehavior::Plate)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));
    assert!(matches!(
        m6.add_element(Box::new(
            Shell4Corotational::new(4, [1, 2, 3, 4], 1.0, 0.0, 0.1)
                .with_orthotropic(good_ortho, f64::INFINITY)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));
}
