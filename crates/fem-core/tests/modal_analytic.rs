//! P3 模态分析验证：固有频率对解析解。
//!
//! 1. **单自由度**：杆 + 节点集中质量，`f = √(k/m)/(2π)` 必须精确；
//! 2. **悬臂梁**：`f₁ = 1.875104²/(2πL²)·√(EI/(ρA))`；
//! 3. **简支梁**：`f₁ = π/(2L²)·√(EI/(ρA))`。
//!
//! 集中质量有限元模型的频率通常略高于解析解（模型偏刚），容差按此设定。

use fem_core::analysis::Loads;
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::truss::Truss;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 单自由度：f = √(k/m)/(2π)，必须精确到 1e-10。
#[test]
fn sdof_frequency_is_exact() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged, "子空间迭代未收敛");
    let k = e * a / l;
    let expect = (k / m).sqrt() / (2.0 * std::f64::consts::PI);
    assert_rel(r.frequencies[0], expect, 1e-10, "SDOF 频率");
    // 振型质量归一化：φᵀMφ = 1
    let phi = &r.modes[0];
    let mphi: f64 = phi.iter().enumerate().map(|(i, v)| if i == 1 { m * v * v } else { 0.0 }).sum();
    assert!((mphi - 1.0).abs() < 1e-8, "振型未质量归一化：{mphi}");
}

/// 悬臂梁：一阶频率。
#[test]
fn cantilever_first_frequency() {
    let (l, e, a, i, rho) = (10.0, 200e9, 0.01, 1.0e-3, 7850.0);
    let n = 10usize;
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(
                k as u32 + 1,
                [k as f64 * l / n as f64, 0.0, 0.0],
            )
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], e, a, i)
                    .with_density(rho),
            ))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();

    let r = solve_modal(&model, &ModalOptions::default()).unwrap();
    assert!(r.converged);
    // f1 = 1.875104²/(2πL²)·√(EI/(ρA))
    let f1 = 1.875_103_678f64.powi(2) / (2.0 * std::f64::consts::PI * l * l)
        * (e * i / (rho * a)).sqrt();
    assert_rel(r.frequencies[0], f1, 0.03, "悬臂梁一阶频率");
    // 第二阶应为 4.694²，比值 ≈ 6.27
    assert_rel(r.frequencies[1] / r.frequencies[0], 4.693_893f64.powi(2) / 1.875_103_678f64.powi(2), 0.05, "悬臂梁二阶/一阶比值");
}

/// 简支梁：一阶频率（两端铰接、中间节点连续）。
#[test]
fn simply_supported_first_frequency() {
    let (l, e, a, i, rho) = (10.0, 200e9, 0.01, 1.0e-3, 7850.0);
    let n = 10usize;
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let r1 = if k == 0 { Releases2D::hinge() } else { Releases2D::fixed() };
        let r2 = if k + 1 == n { Releases2D::hinge() } else { Releases2D::fixed() };
        model
            .add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], e, a, i)
                    .with_releases(r1, r2)
                    .with_density(rho),
            ))
            .unwrap();
    }
    // 两端只约束竖向（铰接支座），左端另约束水平
    model.fix(1, &[1]).unwrap();
    model.fix(1, &[0]).unwrap();
    model.fix(n as u32 + 1, &[1]).unwrap();

    let r = solve_modal(&model, &ModalOptions::default()).unwrap();
    assert!(r.converged);
    let f1 = std::f64::consts::PI / (2.0 * l * l) * (e * i / (rho * a)).sqrt();
    assert_rel(r.frequencies[0], f1, 0.03, "简支梁一阶频率");
}

/// 刚体模态检查：完全自由的杆件，前三个特征值应接近 0（若未约束）。
/// 这里用"仅一点约束的杆"验证：轴向模态频率应与自由-固支杆的理论值同阶。
#[test]
fn axial_bar_first_frequency_order() {
    let (e, a, l, rho) = (200e9, 0.01, 5.0, 7850.0);
    let n = 20usize;
    let mut model = Model::new(1);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(
                Truss::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], e, a, 1)
                    .with_density(rho),
            ))
            .unwrap();
    }
    model.fix(1, &[0]).unwrap();
    let r = solve_modal(&model, &ModalOptions::default()).unwrap();
    // 解析：f1 = √(E/ρ)/(4L)
    let f1 = (e / rho).sqrt() / (4.0 * l);
    assert_rel(r.frequencies[0], f1, 0.02, "固支-自由杆轴向一阶频率");
    // 无约束方向不存在 → 频率应为正且随阶次递增
    for k in 1..r.frequencies.len() {
        assert!(
            r.frequencies[k] > r.frequencies[k - 1],
            "频率未升序：{:?}",
            r.frequencies
        );
    }
}
