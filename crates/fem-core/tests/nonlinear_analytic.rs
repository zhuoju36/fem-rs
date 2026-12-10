//! P4/P5 Newton 框架验证。
//!
//! 1. **线性等效**：只有线性单元时，Newton 结果必须等于线性直接解（1 步即收敛）；
//! 2. **弹塑性杆**：超过屈服的拉力下，位移对应解析解
//!    `σ = (σ_y + H·ε)/(1 + H/E)`，`u = ε·L`；
//! 3. **载荷增量无关性**：不同增量步数应收敛到同一解。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::material::Plastic1D;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 线性单元 + Newton ⇒ 与线性直接解一致。
#[test]
fn newton_reproduces_linear_solution() {
    let (e, a, i, l_p) = (200e9, 0.01, 1e-3, 1000.0);
    let mut model = Model::new(3);
    let n = 5usize;
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * 2.0 / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(Frame2D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                e,
                a,
                i,
            )))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 1), -l_p);

    let linear = solve_linear(&model, &loads).unwrap();
    let nl = solve_static_nonlinear(
        &model,
        &loads,
        &NonlinearOptions {
            load_steps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(nl.converged, "Newton 未收敛");
    for d in 0..model.n_dofs() {
        assert_rel(
            nl.displacements[d],
            linear.displacements[d],
            1e-8,
            &format!("自由度 {d}"),
        );
    }
    // 迭代次数应该很少（线性问题 1 次/步）
    assert!(
        nl.total_iterations <= nl.steps * 2,
        "迭代次数 {} 偏多",
        nl.total_iterations
    );
}

/// 弹塑性杆：超过屈服后位移对应解析解。
#[test]
fn elastoplastic_bar_matches_analytic() {
    let (e, fy, h, area, l, p) = (200e9, 235e6, 2e9, 0.01, 5.0, 3.0e6);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(TrussPlastic::new(
            1,
            [1, 2],
            area,
            Box::new(Plastic1D::new(e, fy, h)),
            3,
        )))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let nl = solve_static_nonlinear(
        &model,
        &loads,
        &NonlinearOptions {
            load_steps: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(nl.converged);

    // σ = P/A；解析应变 ε = ((1+H/E)σ − σy)/H
    let sigma = p / area;
    assert!(sigma > fy, "本算例应进入塑性：σ = {sigma:.3e}");
    let eps = ((1.0 + h / e) * sigma - fy) / h;
    let u_expect = eps * l;
    // 自由度 0 是节点 2 的 ux（节点 1 固定）
    assert_rel(nl.displacements[3], u_expect, 1e-8, "弹塑性杆位移");

    // 反力 = −P
    assert_rel(nl.reactions[0], -p, 1e-8, "反力");
}

/// 弹性段：小载荷下应与线弹性精确一致。
#[test]
fn plastic_bar_elastic_range_is_linear() {
    let (e, fy, h, area, l) = (200e9, 235e6, 2e9, 0.01, 5.0);
    let p = 1.0e6; // σ = 100 MPa < 235 MPa
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(TrussPlastic::new(
            1,
            [1, 2],
            area,
            Box::new(Plastic1D::new(e, fy, h)),
            3,
        )))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let nl = solve_static_nonlinear(&model, &loads, &NonlinearOptions::default()).unwrap();
    let u_expect = (p / area) / e * l;
    assert_rel(nl.displacements[3], u_expect, 1e-10, "弹性段位移");
}

/// 载荷增量无关性：1 步与 20 步应得到同一解。
#[test]
fn solution_is_independent_of_load_steps() {
    let (e, fy, h, area, l, p) = (200e9, 235e6, 2e9, 0.01, 5.0, 3.0e6);
    let build = || {
        let mut model = Model::new(3);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(TrussPlastic::new(
                1,
                [1, 2],
                area,
                Box::new(Plastic1D::new(e, fy, h)),
                3,
            )))
            .unwrap();
        model.fix(1, &[0, 1, 2]).unwrap();
        model.fix(2, &[1, 2]).unwrap();
        model
    };
    // ⚠️ 弹塑性单元的内变量是持久的：每次分析必须用**全新模型**
    // （否则第二次分析会从上一次的塑性状态继续，结果自然不同）。
    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let a = solve_static_nonlinear(
        &build(),
        &loads,
        &NonlinearOptions {
            load_steps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let b = solve_static_nonlinear(
        &build(),
        &loads,
        &NonlinearOptions {
            load_steps: 20,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(a.converged && b.converged);
    assert_rel(a.displacements[3], b.displacements[3], 1e-6, "增量步无关性");
}
