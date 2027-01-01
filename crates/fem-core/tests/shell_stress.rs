//! 普通壳/板/膜**面内应力结果**验收测试。
//!
//! 覆盖：
//! 1. 膜拉伸/剪切解析基准（Q4 与 T3；壳/纯膜/共旋）；
//! 2. 板常曲率弯曲（纯板、壳的弯曲项）与壳弯膜组合（上下表面叠加）；
//! 3. 共旋单元的大转动客观性（刚体转动 ⇒ 应力零）与小位移极限；
//! 4. 线性静力、非线性静力、非线性时程求解路径；
//! 5. 非线性静力按步位移与最终完整结果一致；
//! 6. 无壳/膜模型显式报错（不产生空表）、纯板/纯膜不把缺失项报成 0；
//! 7. 旧结果不回归（既有测试另行覆盖；本文件只读恢复，不改模型状态）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::plate_membrane_corotational::{
    Membrane3Corotational, Membrane4Corotational, Plate3Corotational, Plate4Corotational,
};
use fem_core::element::shell3::{Shell3, Shell3Behavior};
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::{Shell4, ShellBehavior};
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::truss::Truss;
use fem_core::element::Element;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::nonlinear_transient::{solve_nonlinear_transient, NonlinearTransientOptions};
use fem_core::shell_stress::{ShellElementKind, ShellElementStress};

const E: f64 = 2.0e11;
const NU: f64 = 0.3;
const T: f64 = 0.1;

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，绝对误差 {:.3e} > {:.1e}",
        (actual - expected).abs(),
        tol * scale
    );
}

/// 以特征量级 `ref_scale` 为基准的相对容差比较，避免零分量被 `1.0` 压死，
/// 同时不会像 `assert_close(..., tol * scale)` 那样把 `scale` 乘两遍。
fn assert_close_scaled(actual: f64, expected: f64, rel_tol: f64, ref_scale: f64, what: &str) {
    let scale = expected.abs().max(ref_scale.abs()).max(1.0);
    assert!(
        (actual - expected).abs() <= rel_tol * scale,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，绝对误差 {:.3e} > {:.1e}",
        (actual - expected).abs(),
        rel_tol * scale
    );
}

fn square_coords() -> [[f64; 3]; 4] {
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

fn tri_coords() -> [[f64; 3]; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
}

/// 4 节点单元族标签。
#[derive(Clone, Copy, Debug)]
enum Q4Kind {
    Shell4,
    Plate4,
    Membrane4,
    Shell4C,
    Plate4C,
    Membrane4C,
}

impl Q4Kind {
    fn element(self, id: u32, nodes: [u32; 4]) -> Box<dyn Element> {
        match self {
            Q4Kind::Shell4 => Box::new(Shell4::new(id, nodes, E, NU, T)),
            Q4Kind::Plate4 => Box::new(Plate4::new(id, nodes, E, NU, T)),
            Q4Kind::Membrane4 => Box::new(Membrane4::new(id, nodes, E, NU, T)),
            Q4Kind::Shell4C => Box::new(Shell4Corotational::new(id, nodes, E, NU, T)),
            Q4Kind::Plate4C => Box::new(Plate4Corotational::new(id, nodes, E, NU, T)),
            Q4Kind::Membrane4C => Box::new(Membrane4Corotational::new(id, nodes, E, NU, T)),
        }
    }
    fn has_membrane(self) -> bool {
        matches!(
            self,
            Q4Kind::Shell4 | Q4Kind::Membrane4 | Q4Kind::Shell4C | Q4Kind::Membrane4C
        )
    }
    fn has_bending(self) -> bool {
        matches!(
            self,
            Q4Kind::Shell4 | Q4Kind::Plate4 | Q4Kind::Shell4C | Q4Kind::Plate4C
        )
    }
    fn kind(self) -> ShellElementKind {
        match self {
            Q4Kind::Shell4 => ShellElementKind::Shell4,
            Q4Kind::Plate4 => ShellElementKind::Plate4,
            Q4Kind::Membrane4 => ShellElementKind::Membrane4,
            Q4Kind::Shell4C => ShellElementKind::Shell4Corotational,
            Q4Kind::Plate4C => ShellElementKind::Plate4Corotational,
            Q4Kind::Membrane4C => ShellElementKind::Membrane4Corotational,
        }
    }
}

/// 3 节点单元族标签。
#[derive(Clone, Copy, Debug)]
enum T3Kind {
    Shell3,
    Plate3,
    Membrane3,
    Shell3C,
    Plate3C,
    Membrane3C,
}

impl T3Kind {
    fn element(self, id: u32, nodes: [u32; 3]) -> Box<dyn Element> {
        match self {
            T3Kind::Shell3 => Box::new(Shell3::new(id, nodes, E, NU, T)),
            T3Kind::Plate3 => Box::new(Plate3::new(id, nodes, E, NU, T)),
            T3Kind::Membrane3 => Box::new(Membrane3::new(id, nodes, E, NU, T)),
            T3Kind::Shell3C => Box::new(Shell3Corotational::new(id, nodes, E, NU, T)),
            T3Kind::Plate3C => Box::new(Plate3Corotational::new(id, nodes, E, NU, T)),
            T3Kind::Membrane3C => Box::new(Membrane3Corotational::new(id, nodes, E, NU, T)),
        }
    }
    fn has_bending(self) -> bool {
        matches!(
            self,
            T3Kind::Shell3 | T3Kind::Plate3 | T3Kind::Shell3C | T3Kind::Plate3C
        )
    }
    fn kind(self) -> ShellElementKind {
        match self {
            T3Kind::Shell3 => ShellElementKind::Shell3,
            T3Kind::Plate3 => ShellElementKind::Plate3,
            T3Kind::Membrane3 => ShellElementKind::Membrane3,
            T3Kind::Shell3C => ShellElementKind::Shell3Corotational,
            T3Kind::Plate3C => ShellElementKind::Plate3Corotational,
            T3Kind::Membrane3C => ShellElementKind::Membrane3Corotational,
        }
    }
}

fn q4_model(kind: Q4Kind) -> Model {
    let mut model = Model::new(6);
    for (i, p) in square_coords().iter().enumerate() {
        model.add_node(i as u32 + 1, *p).unwrap();
    }
    model.add_element(kind.element(1, [1, 2, 3, 4])).unwrap();
    model
}

fn t3_model(kind: T3Kind) -> Model {
    let mut model = Model::new(6);
    for (i, p) in tri_coords().iter().enumerate() {
        model.add_node(i as u32 + 1, *p).unwrap();
    }
    model.add_element(kind.element(1, [1, 2, 3])).unwrap();
    model
}

/// 线性膜场：`u_x = ex·x + ½γ·y`，`u_y = ½γ·x + ey·y`。
fn membrane_displacements(coords: &[[f64; 3]], ex: f64, ey: f64, gam: f64) -> Vec<f64> {
    let mut u = vec![0.0; coords.len() * 6];
    for (i, p) in coords.iter().enumerate() {
        u[6 * i] = ex * p[0] + 0.5 * gam * p[1];
        u[6 * i + 1] = 0.5 * gam * p[0] + ey * p[1];
    }
    u
}

/// 常曲率场：`w = −½κx·x² − ½κy·y²`，`θx = −κy·y`，`θy = κx·x`。
fn bending_displacements(coords: &[[f64; 3]], kx: f64, ky: f64) -> Vec<f64> {
    let mut u = vec![0.0; coords.len() * 6];
    for (i, p) in coords.iter().enumerate() {
        let (x, y) = (p[0], p[1]);
        u[6 * i + 2] = -0.5 * kx * x * x - 0.5 * ky * y * y;
        u[6 * i + 3] = -ky * y;
        u[6 * i + 4] = kx * x;
    }
    u
}

fn plane_d() -> f64 {
    E / (1.0 - NU * NU)
}

fn expected_membrane(ex: f64, ey: f64, gam: f64) -> [f64; 3] {
    let c = plane_d();
    [
        c * (ex + NU * ey),
        c * (ey + NU * ex),
        c * (1.0 - NU) / 2.0 * gam,
    ]
}

fn expected_moments(kx: f64, ky: f64) -> [f64; 3] {
    let c = plane_d();
    let f3 = T * T * T / 12.0;
    [
        c * (kx + NU * ky) * f3,
        c * (ky + NU * kx) * f3,
        c * (1.0 - NU) / 2.0 * 0.0 * f3,
    ]
}

fn check_point_consistency(s: &ShellElementStress, label: &str) {
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        if s.has_membrane {
            let m = p.membrane.expect("完整壳/膜必须有膜应力");
            let n = p.membrane_forces.expect("完整壳/膜必须有膜力");
            for i in 0..3 {
                assert_close(n[i], m[i] * T, 1e-14, &format!("{label} N=σt [{i}]"));
            }
        } else {
            assert!(p.membrane.is_none(), "{label}: 纯板不得把膜应力报成 0");
            assert!(p.membrane_forces.is_none(), "{label}: 纯板不得把膜力报成 0");
        }
        if s.has_bending {
            assert!(p.bending_moments.is_some(), "{label}: 含弯曲必须有弯矩");
        } else {
            assert!(p.bending_moments.is_none(), "{label}: 纯膜不得把弯矩报成 0");
        }
        let mut top = [0.0f64; 3];
        let mut bottom = [0.0f64; 3];
        if let Some(m) = p.membrane {
            for i in 0..3 {
                top[i] += m[i];
                bottom[i] += m[i];
            }
        }
        if let Some(m) = p.bending_moments {
            for i in 0..3 {
                top[i] += 6.0 * m[i] / (T * T);
                bottom[i] -= 6.0 * m[i] / (T * T);
            }
        }
        for i in 0..3 {
            assert_close(p.sigma_top[i], top[i], 1e-12, &format!("{label} top [{i}]"));
            assert_close(
                p.sigma_bottom[i],
                bottom[i],
                1e-12,
                &format!("{label} bottom [{i}]"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 膜拉伸 / 剪切解析
// ---------------------------------------------------------------------------

#[test]
fn q4_membrane_tension_and_shear_analytic() {
    let coords = square_coords();
    let (ex, ey, gam) = (1.0e-4, -3.0e-5, 4.0e-5);
    let u = membrane_displacements(&coords, ex, ey, gam);
    let expected = expected_membrane(ex, ey, gam);
    for kind in [
        Q4Kind::Membrane4,
        Q4Kind::Shell4,
        Q4Kind::Membrane4C,
        Q4Kind::Shell4C,
    ] {
        let model = q4_model(kind);
        let results = model.shell_stresses(&u).unwrap();
        assert_eq!(results.len(), 1);
        let s = &results[0];
        assert_eq!(s.kind, kind.kind());
        assert_eq!(s.has_membrane, kind.has_membrane());
        assert_eq!(s.has_bending, kind.has_bending());
        assert_eq!(s.points.len(), 4);
        let scale = expected.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            let m = p.membrane.expect("应输出膜应力");
            for i in 0..3 {
                assert_close_scaled(
                    m[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} σ_mem[{i}]"),
                );
            }
            // 无弯曲变形：上下面相同
            for i in 0..3 {
                assert_close_scaled(
                    p.sigma_top[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} top[{i}]"),
                );
                assert_close_scaled(
                    p.sigma_bottom[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} bottom[{i}]"),
                );
            }
            if kind.has_bending() {
                let m = p.bending_moments.unwrap();
                for (i, value) in m.iter().enumerate() {
                    assert_close(*value, 0.0, 1e-8, &format!("{kind:?} M[{i}]"));
                }
            } else {
                assert!(p.bending_moments.is_none());
            }
        }
        check_point_consistency(s, &format!("{kind:?}"));
    }
}

#[test]
fn q4_pure_shear_analytic() {
    let coords = square_coords();
    let gam = 5.0e-5;
    let u = membrane_displacements(&coords, 0.0, 0.0, gam);
    let expected = expected_membrane(0.0, 0.0, gam);
    let model = q4_model(Q4Kind::Membrane4);
    let s = &model.shell_stresses(&u).unwrap()[0];
    let scale = expected.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        let m = p.membrane.unwrap();
        for i in 0..3 {
            assert_close_scaled(
                m[i],
                expected[i],
                1e-10,
                scale,
                &format!("pure shear σ[{i}]"),
            );
        }
    }
}

#[test]
fn triangle_membrane_tension_and_shear_analytic() {
    let coords = tri_coords();
    let (ex, ey, gam) = (1.0e-4, -3.0e-5, 4.0e-5);
    let u = membrane_displacements(&coords, ex, ey, gam);
    let expected = expected_membrane(ex, ey, gam);
    for kind in [
        T3Kind::Membrane3,
        T3Kind::Shell3,
        T3Kind::Membrane3C,
        T3Kind::Shell3C,
    ] {
        let model = t3_model(kind);
        let results = model.shell_stresses(&u).unwrap();
        assert_eq!(results.len(), 1);
        let s = &results[0];
        assert_eq!(s.kind, kind.kind());
        // 纯膜 CST 只有 1 个采样点；完整/板有 3 个弯曲积分点。
        assert_eq!(s.points.len(), if kind.has_bending() { 3 } else { 1 });
        let scale = expected.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            let m = p.membrane.expect("应输出膜应力");
            for i in 0..3 {
                assert_close_scaled(
                    m[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} σ_mem[{i}]"),
                );
                assert_close_scaled(
                    p.sigma_top[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} top[{i}]"),
                );
                assert_close_scaled(
                    p.sigma_bottom[i],
                    expected[i],
                    1e-10,
                    scale,
                    &format!("{kind:?} bottom[{i}]"),
                );
            }
        }
        check_point_consistency(s, &format!("{kind:?}"));
    }
}

// ---------------------------------------------------------------------------
// 2. 板弯曲与壳弯膜组合
// ---------------------------------------------------------------------------

#[test]
fn q4_plate_bending_and_shell_combined() {
    let coords = square_coords();
    let (kx, ky) = (2.0e-3, -1.5e-3);
    let ub = bending_displacements(&coords, kx, ky);
    let exp_m = expected_moments(kx, ky);

    let m_scale = exp_m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for kind in [
        Q4Kind::Plate4,
        Q4Kind::Shell4,
        Q4Kind::Plate4C,
        Q4Kind::Shell4C,
    ] {
        let model = q4_model(kind);
        let s = &model.shell_stresses(&ub).unwrap()[0];
        assert_eq!(s.kind, kind.kind());
        let tol = if matches!(kind, Q4Kind::Plate4C | Q4Kind::Shell4C) {
            1e-4
        } else {
            1e-10
        };
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            let m = p.bending_moments.expect("应输出弯矩");
            for i in 0..3 {
                assert_close_scaled(m[i], exp_m[i], tol, m_scale, &format!("{kind:?} M[{i}]"));
            }
            let mem = if kind.has_membrane() {
                p.membrane.expect("完整壳应输出膜应力")
            } else {
                assert!(p.membrane.is_none());
                [0.0; 3]
            };
            let s_scale = 6.0 * m_scale / (T * T);
            if matches!(kind, Q4Kind::Plate4C | Q4Kind::Shell4C) {
                // 共旋单元在有限曲率下会按几何非线性产生 O(θ²) 的膜应变
                // （弯曲成弧后的真实薄膜效应），不把它当作线性小量。
                for i in 0..3 {
                    assert_close_scaled(
                        p.sigma_top[i] - mem[i],
                        6.0 * exp_m[i] / (T * T),
                        tol,
                        s_scale,
                        &format!("{kind:?} 上表面弯曲项[{i}]"),
                    );
                    assert_close_scaled(
                        p.sigma_bottom[i] - mem[i],
                        -6.0 * exp_m[i] / (T * T),
                        tol,
                        s_scale,
                        &format!("{kind:?} 下表面弯曲项[{i}]"),
                    );
                }
            } else {
                for i in 0..3 {
                    assert_close_scaled(
                        mem[i],
                        0.0,
                        1e-8,
                        s_scale,
                        &format!("{kind:?} 弯曲时膜应力[{i}]"),
                    );
                    let eb = 6.0 * exp_m[i] / (T * T);
                    assert_close_scaled(
                        p.sigma_top[i],
                        eb,
                        tol,
                        s_scale,
                        &format!("{kind:?} 上表面弯曲应力[{i}]"),
                    );
                    assert_close_scaled(
                        p.sigma_bottom[i],
                        -eb,
                        tol,
                        s_scale,
                        &format!("{kind:?} 下表面弯曲应力[{i}]"),
                    );
                }
            }
        }
        check_point_consistency(s, &format!("{kind:?}"));
    }

    // 壳：膜 + 弯组合，上下表面严格 = σ_mem ± 6M/t²。
    let (ex, ey, gam) = (1.0e-4, -3.0e-5, 4.0e-5);
    let mut u = ub.clone();
    let um = membrane_displacements(&coords, ex, ey, gam);
    for i in 0..u.len() {
        u[i] += um[i];
    }
    let exp_s = expected_membrane(ex, ey, gam);
    let model = q4_model(Q4Kind::Shell4);
    let s = &model.shell_stresses(&u).unwrap()[0];
    let stress_scale = exp_s.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(
        exp_m
            .iter()
            .fold(0.0f64, |a, v| a.max((6.0 * v / (T * T)).abs())),
    );
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        let mem = p.membrane.unwrap();
        let m = p.bending_moments.unwrap();
        for i in 0..3 {
            assert_close_scaled(
                mem[i],
                exp_s[i],
                1e-10,
                stress_scale,
                &format!("组合 σ_mem[{i}]"),
            );
            assert_close_scaled(m[i], exp_m[i], 1e-10, m_scale, &format!("组合 M[{i}]"));
            let top = exp_s[i] + 6.0 * exp_m[i] / (T * T);
            let bottom = exp_s[i] - 6.0 * exp_m[i] / (T * T);
            assert_close_scaled(
                p.sigma_top[i],
                top,
                1e-10,
                stress_scale,
                &format!("组合 top[{i}]"),
            );
            assert_close_scaled(
                p.sigma_bottom[i],
                bottom,
                1e-10,
                stress_scale,
                &format!("组合 bottom[{i}]"),
            );
        }
    }
}

#[test]
fn triangle_plate_bending_and_shell_combined() {
    let coords = tri_coords();
    let (kx, ky) = (2.0e-3, -1.5e-3);
    let ub = bending_displacements(&coords, kx, ky);
    let exp_m = expected_moments(kx, ky);

    let m_scale = exp_m.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for kind in [
        T3Kind::Plate3,
        T3Kind::Shell3,
        T3Kind::Plate3C,
        T3Kind::Shell3C,
    ] {
        let model = t3_model(kind);
        let s = &model.shell_stresses(&ub).unwrap()[0];
        let tol = if matches!(kind, T3Kind::Plate3C | T3Kind::Shell3C) {
            1e-4
        } else {
            1e-10
        };
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            let m = p.bending_moments.expect("应输出弯矩");
            for i in 0..3 {
                assert_close_scaled(m[i], exp_m[i], tol, m_scale, &format!("{kind:?} M[{i}]"));
            }
        }
        check_point_consistency(s, &format!("{kind:?}"));
    }

    // 三角形完整壳：膜 + 弯组合。
    let (ex, ey, gam) = (1.0e-4, -3.0e-5, 4.0e-5);
    let mut u = ub.clone();
    let um = membrane_displacements(&coords, ex, ey, gam);
    for i in 0..u.len() {
        u[i] += um[i];
    }
    let exp_s = expected_membrane(ex, ey, gam);
    let model = t3_model(T3Kind::Shell3);
    let s = &model.shell_stresses(&u).unwrap()[0];
    let s_scale = 6.0 * m_scale / (T * T);
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        let mem = p.membrane.unwrap();
        let m = p.bending_moments.unwrap();
        for i in 0..3 {
            assert_close_scaled(
                mem[i],
                exp_s[i],
                1e-10,
                s_scale,
                &format!("三角组合 σ_mem[{i}]"),
            );
            assert_close_scaled(m[i], exp_m[i], 1e-10, m_scale, &format!("三角组合 M[{i}]"));
            let top = exp_s[i] + 6.0 * exp_m[i] / (T * T);
            let bottom = exp_s[i] - 6.0 * exp_m[i] / (T * T);
            assert_close_scaled(
                p.sigma_top[i],
                top,
                1e-10,
                s_scale,
                &format!("三角组合 top[{i}]"),
            );
            assert_close_scaled(
                p.sigma_bottom[i],
                bottom,
                1e-10,
                s_scale,
                &format!("三角组合 bottom[{i}]"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 共旋：大转动客观性 + 小位移极限
// ---------------------------------------------------------------------------

fn rodrigues(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn rigid_rotation_displacements(
    coords: &[[f64; 3]],
    q: [[f64; 3]; 3],
    rotvec: [f64; 3],
) -> Vec<f64> {
    let mut u = vec![0.0; coords.len() * 6];
    for (i, p) in coords.iter().enumerate() {
        for a in 0..3 {
            let mut x = 0.0;
            for b in 0..3 {
                x += q[a][b] * p[b];
            }
            u[6 * i + a] = x - p[a];
        }
        for a in 0..3 {
            u[6 * i + 3 + a] = rotvec[a];
        }
    }
    u
}

fn all_stress_max_abs(s: &ShellElementStress) -> f64 {
    let mut m = 0.0f64;
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        for v in p.sigma_top.iter().chain(p.sigma_bottom.iter()) {
            m = m.max(v.abs());
        }
        if let Some(v) = p.membrane {
            for x in v {
                m = m.max(x.abs());
            }
        }
        if let Some(v) = p.bending_moments {
            for x in v {
                m = m.max(x.abs());
            }
        }
    }
    m
}

#[test]
fn corotational_large_rigid_rotation_has_zero_stress() {
    let axis = [1.0, 2.0, 3.0];
    let angle = 1.7;
    let q = rodrigues(axis, angle);
    let rotvec = [
        axis[0] / 3.7416573867739413 * angle,
        axis[1] / 3.7416573867739413 * angle,
        axis[2] / 3.7416573867739413 * angle,
    ];
    let coords = square_coords();
    let u = rigid_rotation_displacements(&coords, q, rotvec);
    let scale = E;
    for kind in [Q4Kind::Shell4C, Q4Kind::Plate4C, Q4Kind::Membrane4C] {
        let model = q4_model(kind);
        let s = &model.shell_stresses(&u).unwrap()[0];
        assert!(
            all_stress_max_abs(s) <= 1e-10 * scale,
            "{kind:?} 刚体转动下应力应为零，实际 {:.3e}",
            all_stress_max_abs(s)
        );
    }
    let tcoords = tri_coords();
    let tu = rigid_rotation_displacements(&tcoords, q, rotvec);
    for kind in [T3Kind::Shell3C, T3Kind::Plate3C, T3Kind::Membrane3C] {
        let model = t3_model(kind);
        let s = &model.shell_stresses(&tu).unwrap()[0];
        assert!(
            all_stress_max_abs(s) <= 1e-10 * scale,
            "{kind:?} 刚体转动下应力应为零，实际 {:.3e}",
            all_stress_max_abs(s)
        );
    }
}

#[test]
fn corotational_small_displacement_matches_linear() {
    let coords = square_coords();
    let (ex, ey, gam) = (1.0e-6, -3.0e-7, 4.0e-7);
    let u = membrane_displacements(&coords, ex, ey, gam);
    for (lin, cor) in [
        (Q4Kind::Shell4, Q4Kind::Shell4C),
        (Q4Kind::Membrane4, Q4Kind::Membrane4C),
    ] {
        let a = q4_model(lin).shell_stresses(&u).unwrap();
        let b = q4_model(cor).shell_stresses(&u).unwrap();
        let scale = a
            .iter()
            .flat_map(|s| s.points.iter())
            .flat_map(|p| p.sigma_top.iter())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        for (sa, sb) in a.iter().zip(b.iter()) {
            for (pa, pb) in sa
                .points
                .iter()
                .chain(std::iter::once(&sa.centroid))
                .zip(sb.points.iter().chain(std::iter::once(&sb.centroid)))
            {
                for i in 0..3 {
                    assert_close_scaled(
                        pb.sigma_top[i],
                        pa.sigma_top[i],
                        1e-6,
                        scale,
                        &format!("{lin:?}/{cor:?} 小位移 σ_top[{i}]"),
                    );
                    assert_close_scaled(
                        pb.sigma_bottom[i],
                        pa.sigma_bottom[i],
                        1e-6,
                        scale,
                        &format!("{lin:?}/{cor:?} 小位移 σ_bottom[{i}]"),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 求解路径：线性静力 / 非线性静力 / 非线性时程
// ---------------------------------------------------------------------------

/// 2×2 膜网格，左边界 u_x=0、右边界 u_x=εL，仅一个节点约束 u_y 消除刚体平移。
fn membrane_tension_model(kind: Q4Kind) -> Model {
    let n = 2;
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 / n as f64, j as f64 / n as f64, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model.add_element(kind.element(eid, nodes)).unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            let node = id(i, j);
            // 统一约束出平面/转动，避免完整壳的刚体模态；纯膜由自动约束处理，
            // 显式加零约束同样不影响面内结果。
            model.fix(node, &[2, 3, 4, 5]).unwrap();
            if i == 0 {
                model.fix(node, &[0]).unwrap();
            }
            if i == n {
                model
                    .prescribe(node, 0, 1.0e-4 * (i as f64 / n as f64))
                    .unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[1]).unwrap();
    model
}

#[test]
fn linear_solve_path_produces_shell_stress() {
    let ex = 1.0e-4;
    let model = membrane_tension_model(Q4Kind::Membrane4);
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let results = model.shell_stresses(&r.displacements).unwrap();
    assert_eq!(results.len(), 4);
    // 自由泊松收缩：σ11 = E·εx，σ22 = 0。
    let expected = [E * ex, 0.0, 0.0];
    let s_scale = E * ex;
    for s in &results {
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            for i in 0..3 {
                assert_close_scaled(
                    p.sigma_top[i],
                    expected[i],
                    1e-10,
                    s_scale,
                    &format!("线性求解膜应力[{i}]"),
                );
            }
        }
    }

    // 完整壳：同一模型换成 Shell4，位移仍满足单轴应力（注意此处两侧 u_y 自由，
    // y 方向无约束仅节点 1 固定，泊松收缩可自由发生）。
    let model = membrane_tension_model(Q4Kind::Shell4);
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let results = model.shell_stresses(&r.displacements).unwrap();
    for s in &results {
        let p = &s.centroid;
        for i in 0..3 {
            assert_close_scaled(
                p.sigma_top[i],
                expected[i],
                1e-8,
                s_scale,
                &format!("线性 Shell4 膜应力[{i}]"),
            );
        }
    }
}

fn cantilever_shell() -> (Model, Loads) {
    let n = 2usize;
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=1 {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 / n as f64, j as f64, 0.0])
                .unwrap();
        }
    }
    for i in 0..n {
        let nodes = [id(i, 0), id(i + 1, 0), id(i + 1, 1), id(i, 1)];
        model
            .add_element(Box::new(
                Shell4Corotational::new(i as u32 + 1, nodes, E, NU, T).with_density(1000.0),
            ))
            .unwrap();
    }
    for j in 0..=1 {
        model.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let mut loads = Loads::new();
    // 端部横向载荷（每节点一半）。
    let p = 1.0e4 / 2.0;
    for j in 0..=1 {
        loads.insert((id(n, j), 2), p);
    }
    (model, loads)
}

#[test]
fn nonlinear_static_steps_match_final_result() {
    let (model, loads) = cantilever_shell();
    let opts = NonlinearOptions {
        load_steps: 4,
        max_iter: 40,
        tol: 1e-10,
        energy_tol: 0.0,
        ..Default::default()
    };
    let r = solve_static_nonlinear(&model, &loads, &opts).unwrap();
    assert!(r.converged, "非线性壳未收敛");
    assert!(r.steps >= 2, "应有多个荷载步");
    let full = model.shell_stresses(&r.displacements).unwrap();
    let last = r.step_history.last().unwrap();
    assert_eq!(last.displacements.len(), r.displacements.len());
    let by_step = model.shell_stresses(&last.displacements).unwrap();
    assert_eq!(full.len(), by_step.len());
    for (a, b) in full.iter().zip(by_step.iter()) {
        assert_eq!(a, b, "最后一步应力应与完整结果逐位一致");
    }
    // 每个成功步都能恢复（与逐步位移对应），且有限。
    for step in &r.step_history {
        let results = model.shell_stresses(&step.displacements).unwrap();
        assert_eq!(results.len(), 2);
        for s in &results {
            for v in s
                .points
                .iter()
                .flat_map(|p| p.sigma_top.iter().chain(p.sigma_bottom.iter()))
            {
                assert!(v.is_finite(), "逐步应力必须为有限值");
            }
        }
    }
}

#[test]
fn nonlinear_transient_path_produces_shell_stress() {
    let (model, _loads) = cantilever_shell();
    let patterns = vec![
        fem_core::transient::LoadPattern {
            node: 4, // 端部节点（n=2, j=1）
            comp: 2,
            series: fem_core::transient::TimeSeries::Constant(1.0e3),
        },
        fem_core::transient::LoadPattern {
            node: 3,
            comp: 2,
            series: fem_core::transient::TimeSeries::Constant(1.0e3),
        },
    ];
    let opts = NonlinearTransientOptions {
        dt: 0.01,
        steps: 4,
        max_iter: 30,
        tolerance: 1e-8,
        ..Default::default()
    };
    let r = solve_nonlinear_transient(&model, &patterns, &opts).unwrap();
    assert!(!r.displacements.is_empty());
    let last = r.displacements.last().unwrap();
    let results = model.shell_stresses(last).unwrap();
    assert_eq!(results.len(), 2);
    for s in &results {
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            for v in p.sigma_top.iter().chain(p.sigma_bottom.iter()) {
                assert!(v.is_finite(), "非线性时程应力必须为有限值");
            }
        }
    }
    // 按帧恢复：每一帧位移都能直接恢复。
    for u in &r.displacements {
        let rs = model.shell_stresses(u).unwrap();
        assert_eq!(rs.len(), 2);
    }
}

// ---------------------------------------------------------------------------
// 5. 错误与不冒充
// ---------------------------------------------------------------------------

#[test]
fn no_shell_model_does_not_return_empty_table() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], E, 1.0e-2, 3)))
        .unwrap();
    let err = model
        .shell_stresses(&vec![0.0; model.n_dofs()])
        .expect_err("无壳/膜模型必须显式报错");
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    assert!(err.to_string().contains("没有壳"), "{err}");

    // 位移长度不符 → DIMENSION_MISMATCH。
    let model = q4_model(Q4Kind::Shell4);
    let err = model.shell_stresses(&[0.0; 23]).expect_err("长度不符");
    assert_eq!(err.code(), "DIMENSION_MISMATCH", "{err}");
}

#[test]
fn pure_plate_and_membrane_keep_missing_components_none() {
    let s = q4_model(Q4Kind::Plate4).shell_stresses(&[0.0; 24]).unwrap();
    let s = &s[0];
    assert!(s.has_bending && !s.has_membrane);
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        assert!(p.membrane.is_none());
        assert!(p.membrane_forces.is_none());
        assert!(p.bending_moments.is_some());
        assert_eq!(p.sigma_top, [0.0; 3]);
        assert_eq!(p.sigma_bottom, [0.0; 3]);
    }
    let s = q4_model(Q4Kind::Membrane4)
        .shell_stresses(&[0.0; 24])
        .unwrap();
    let s = &s[0];
    assert!(s.has_membrane && !s.has_bending);
    for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
        assert!(p.membrane.is_some());
        assert!(p.membrane_forces.is_some());
        assert!(p.bending_moments.is_none());
        assert_eq!(p.sigma_top, [0.0; 3]);
        assert_eq!(p.sigma_bottom, [0.0; 3]);
    }
}

#[test]
fn behaviour_variants_map_to_correct_kind() {
    let mut model = Model::new(6);
    for (i, p) in square_coords().iter().enumerate() {
        model.add_node(i as u32 + 1, *p).unwrap();
    }
    model
        .add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_behavior(ShellBehavior::Plate),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Shell3::new(2, [1, 2, 3], E, NU, T).with_behavior(Shell3Behavior::Membrane),
        ))
        .unwrap();
    let r = model.shell_stresses(&vec![0.0; model.n_dofs()]).unwrap();
    assert_eq!(r.len(), 2);
    assert_eq!(r[0].kind, ShellElementKind::Plate4);
    assert_eq!(r[1].kind, ShellElementKind::Membrane3);
}

// ---------------------------------------------------------------------------
// 6. 温度荷载、初应变、旋转正交各向异性、三维斜壳与 von Mises 精确验证（F3-H8）
// ---------------------------------------------------------------------------

#[test]
fn thermal_uniform_and_gradient_shell_stress_analytic() {
    let alpha = 1.2e-5;
    let dt_u = 40.0;
    let dt_g = 30.0; // 上下表面温差 ΔT_g（线性梯度）
    let sig_u = -E * alpha * dt_u / (1.0 - NU);
    // 温度梯度受全约束时：κ_th = α·ΔT_g/t，M = -D·κ_th，表面应力 = ±6M/t² = ∓E·α·ΔT_g/(2(1-ν))
    let sig_b_top = -E * alpha * dt_g / (2.0 * (1.0 - NU));
    let s_scale = sig_u.abs().max(sig_b_top.abs());

    // Shell4（零位移全约束）
    let mut m4 = Model::new(6);
    for (i, p) in square_coords().iter().enumerate() {
        m4.add_node(i as u32 + 1, *p).unwrap();
    }
    m4.add_element(Box::new(
        Shell4::new(1, [1, 2, 3, 4], E, NU, T)
            .with_thermal_expansion(alpha)
            .with_temperature(dt_u, dt_g),
    ))
    .unwrap();
    let s4 = &m4.shell_stresses(&vec![0.0; m4.n_dofs()]).unwrap()[0];
    for p in s4.points.iter().chain(std::iter::once(&s4.centroid)) {
        let mem = p.membrane.unwrap();
        assert_close_scaled(mem[0], sig_u, 1e-10, s_scale, "Shell4 热膜 σ11");
        assert_close_scaled(mem[1], sig_u, 1e-10, s_scale, "Shell4 热膜 σ22");
        assert_close_scaled(mem[2], 0.0, 1e-10, s_scale, "Shell4 热膜 τ12");
        assert_close_scaled(
            p.sigma_top[0],
            sig_u + sig_b_top,
            1e-10,
            s_scale,
            "Shell4 热上表面 σ11",
        );
        assert_close_scaled(
            p.sigma_bottom[0],
            sig_u - sig_b_top,
            1e-10,
            s_scale,
            "Shell4 热下表面 σ11",
        );
    }

    // Shell3（零位移全约束）
    let mut m3 = Model::new(6);
    for (i, p) in tri_coords().iter().enumerate() {
        m3.add_node(i as u32 + 1, *p).unwrap();
    }
    m3.add_element(Box::new(
        Shell3::new(1, [1, 2, 3], E, NU, T)
            .with_thermal_expansion(alpha)
            .with_temperature(dt_u, dt_g),
    ))
    .unwrap();
    let s3 = &m3.shell_stresses(&vec![0.0; m3.n_dofs()]).unwrap()[0];
    for p in s3.points.iter().chain(std::iter::once(&s3.centroid)) {
        let mem = p.membrane.unwrap();
        assert_close_scaled(mem[0], sig_u, 1e-10, s_scale, "Shell3 热膜 σ11");
        assert_close_scaled(mem[1], sig_u, 1e-10, s_scale, "Shell3 热膜 σ22");
        assert_close_scaled(mem[2], 0.0, 1e-10, s_scale, "Shell3 热膜 τ12");
        assert_close_scaled(
            p.sigma_top[0],
            sig_u + sig_b_top,
            1e-10,
            s_scale,
            "Shell3 热上表面 σ11",
        );
        assert_close_scaled(
            p.sigma_bottom[0],
            sig_u - sig_b_top,
            1e-10,
            s_scale,
            "Shell3 热下表面 σ11",
        );
    }
}

#[test]
fn initial_strain_and_rotated_orthotropic_shell_stress_analytic() {
    use fem_core::material::{Orthotropic2D, PlaneKind};

    // 1. 面内初应变 ε0（零位移全约束 => σ = -D·ε0）
    let eps0 = [1.5e-4, -5.0e-5, 8.0e-5];
    let exp_eps0 = expected_membrane(-eps0[0], -eps0[1], -eps0[2]);
    let s_scale = exp_eps0.iter().fold(0.0f64, |a, v| a.max(v.abs()));

    let mut m4 = Model::new(6);
    for (i, p) in square_coords().iter().enumerate() {
        m4.add_node(i as u32 + 1, *p).unwrap();
    }
    m4.add_element(Box::new(
        Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(eps0[0], eps0[1], eps0[2]),
    ))
    .unwrap();
    let s4 = &m4.shell_stresses(&vec![0.0; m4.n_dofs()]).unwrap()[0];
    for p in s4.points.iter().chain(std::iter::once(&s4.centroid)) {
        let mem = p.membrane.unwrap();
        for i in 0..3 {
            assert_close_scaled(mem[i], exp_eps0[i], 1e-10, s_scale, "Shell4 初应变膜应力");
        }
    }

    // 2. 旋转正交各向异性（mat_angle = 30°），Shell4 与 Shell3 严格等于 D_rot · ε
    let ortho = Orthotropic2D::new(140e9, 10e9, 0.3, 5e9);
    let angle = 30.0_f64.to_radians();
    let d_rot = ortho.d_plane_rotated(PlaneKind::Stress, angle).unwrap();
    let eps = [1.0e-4, -2.0e-5, 3.0e-5];
    let exp_ortho = [
        d_rot[0] * eps[0] + d_rot[1] * eps[1] + d_rot[2] * eps[2],
        d_rot[3] * eps[0] + d_rot[4] * eps[1] + d_rot[5] * eps[2],
        d_rot[6] * eps[0] + d_rot[7] * eps[1] + d_rot[8] * eps[2],
    ];
    let o_scale = exp_ortho.iter().fold(0.0f64, |a, v| a.max(v.abs()));

    let mut mo4 = Model::new(6);
    for (i, p) in square_coords().iter().enumerate() {
        mo4.add_node(i as u32 + 1, *p).unwrap();
    }
    mo4.add_element(Box::new(
        Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_orthotropic(ortho, angle),
    ))
    .unwrap();
    let u4 = membrane_displacements(&square_coords(), eps[0], eps[1], eps[2]);
    let so4 = &mo4.shell_stresses(&u4).unwrap()[0];
    for p in so4.points.iter().chain(std::iter::once(&so4.centroid)) {
        let mem = p.membrane.unwrap();
        for i in 0..3 {
            assert_close_scaled(
                mem[i],
                exp_ortho[i],
                1e-10,
                o_scale,
                "Shell4 旋转正交膜应力",
            );
        }
    }

    let mut mo3 = Model::new(6);
    for (i, p) in tri_coords().iter().enumerate() {
        mo3.add_node(i as u32 + 1, *p).unwrap();
    }
    mo3.add_element(Box::new(
        Shell3::new(1, [1, 2, 3], E, NU, T).with_orthotropic(ortho, angle),
    ))
    .unwrap();
    let u3 = membrane_displacements(&tri_coords(), eps[0], eps[1], eps[2]);
    let so3 = &mo3.shell_stresses(&u3).unwrap()[0];
    for p in so3.points.iter().chain(std::iter::once(&so3.centroid)) {
        let mem = p.membrane.unwrap();
        for i in 0..3 {
            assert_close_scaled(
                mem[i],
                exp_ortho[i],
                1e-10,
                o_scale,
                "Shell3 旋转正交膜应力",
            );
        }
    }
}

#[test]
fn inclined_3d_shell_stress_and_von_mises_exact() {
    // 绕 X 轴旋转 45° 的空间斜壳，施加沿壳局部 e1 (= 全局 +X) 的单轴拉伸 + 局部剪切
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, s, s], [0.0, s, s]];
    let mut m = Model::new(6);
    for (i, p) in coords.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, T)))
        .unwrap();

    // 局部坐标 (x_loc, y_loc)：e1 = (1,0,0), e2 = (0,s,s)
    let (ex, ey, gam) = (1.0e-4, -3.0e-5, 5.0e-5);
    let mut u = vec![0.0; 24];
    for (i, p) in coords.iter().enumerate() {
        let xl = p[0];
        let yl = p[1] * s + p[2] * s;
        let ul = ex * xl + 0.5 * gam * yl;
        let vl = 0.5 * gam * xl + ey * yl;
        u[6 * i] = ul;
        u[6 * i + 1] = vl * s;
        u[6 * i + 2] = vl * s;
    }
    let exp = expected_membrane(ex, ey, gam);
    let vm_exp =
        (exp[0] * exp[0] - exp[0] * exp[1] + exp[1] * exp[1] + 3.0 * exp[2] * exp[2]).sqrt();
    let s_scale = vm_exp;
    let res = &m.shell_stresses(&u).unwrap()[0];
    for p in res.points.iter().chain(std::iter::once(&res.centroid)) {
        let mem = p.membrane.unwrap();
        for i in 0..3 {
            assert_close_scaled(mem[i], exp[i], 1e-10, s_scale, "斜壳局部膜应力");
        }
        assert_close_scaled(
            p.von_mises_top,
            vm_exp,
            1e-10,
            s_scale,
            "斜壳 von_mises_top",
        );
        assert_close_scaled(
            p.von_mises_bottom,
            vm_exp,
            1e-10,
            s_scale,
            "斜壳 von_mises_bottom",
        );
    }
}

/// F3-M1: 纯膜（`Membrane4Corotational` / `Membrane3Corotational`）节点转角被自动约束为 0，
/// 施加面内 60° 及空间 1.7 rad 大刚体转动且节点转角恒为 0 时，应力与单元内力都必须精确为零。
#[test]
fn corotational_pure_membrane_large_rotation_with_zero_nodal_rotations_has_zero_stress_and_force() {
    use fem_core::element::ElemCtx;

    let zero_rot_disp = |coords: &[[f64; 3]], q: [[f64; 3]; 3]| -> Vec<f64> {
        let mut u = vec![0.0; coords.len() * 6];
        for (i, p) in coords.iter().enumerate() {
            for a in 0..3 {
                let mut x = 0.0;
                for b in 0..3 {
                    x += q[a][b] * p[b];
                }
                u[6 * i + a] = x - p[a];
            }
            // 故意保持全部节点转角 u[6*i+3..6*i+6] == 0（模拟自动约束锁死转角）
        }
        u
    };

    let rotations = [
        (
            "面内 60°",
            rodrigues([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_3),
        ),
        ("空间 1.7 rad", rodrigues([1.0, 2.0, 3.0], 1.7)),
    ];

    for (label, q) in rotations {
        let u4 = zero_rot_disp(&square_coords(), q);
        let m4 = q4_model(Q4Kind::Membrane4C);
        let s4 = &m4.shell_stresses(&u4).unwrap()[0];
        assert!(
            all_stress_max_abs(s4) <= 1e-10 * E,
            "Membrane4C {label}（转角为 0）应力应为零，实际 {:.3e}",
            all_stress_max_abs(s4)
        );
        let coords4 = m4.element_coords(m4.elements[0].as_ref()).unwrap();
        let dofs4 = m4.element_dof_indices(m4.elements[0].as_ref()).unwrap();
        let ctx4 = ElemCtx {
            coords: &coords4,
            u: &u4,
            dof_index: &dofs4,
        };
        let (_, f4) = m4.elements[0].tangent(&ctx4).unwrap();
        let f4_max = f4.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            f4_max <= 1e-9 * E * T,
            "Membrane4C {label}（转角为 0）内力应为零，实际 {f4_max:.3e}"
        );

        let u3 = zero_rot_disp(&tri_coords(), q);
        let m3 = t3_model(T3Kind::Membrane3C);
        let s3 = &m3.shell_stresses(&u3).unwrap()[0];
        assert!(
            all_stress_max_abs(s3) <= 1e-10 * E,
            "Membrane3C {label}（转角为 0）应力应为零，实际 {:.3e}",
            all_stress_max_abs(s3)
        );
        let coords3 = m3.element_coords(m3.elements[0].as_ref()).unwrap();
        let dofs3 = m3.element_dof_indices(m3.elements[0].as_ref()).unwrap();
        let ctx3 = ElemCtx {
            coords: &coords3,
            u: &u3,
            dof_index: &dofs3,
        };
        let (_, f3) = m3.elements[0].tangent(&ctx3).unwrap();
        let f3_max = f3.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            f3_max <= 1e-9 * E * T,
            "Membrane3C {label}（转角为 0）内力应为零，实际 {f3_max:.3e}"
        );
    }
}
