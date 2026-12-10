//! P6 瞬态动力验证：Newmark-β 对解析解。
//!
//! 1. **SDOF 阶跃响应**：`u(t) = (F₀/k)(1−cos ωt)`，峰值 `2F₀/k`，周期 `T = 2π√(m/k)`；
//! 2. **能量守恒**：无阻尼自由振动，总能量 `½mu̇² + ½ku²` 恒定；
//! 3. **Rayleigh 阻尼**：振幅按对数衰减率衰减。

use fem_core::element::truss::Truss;
use fem_core::model::Model;
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

/// 构造单自由度模型：固支杆 + 自由端集中质量。
fn sdof(e: f64, a: f64, l: f64, m: f64) -> Model {
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model
}

/// SDOF 阶跃荷载响应：峰值为 2F₀/k，周期与解析一致。
#[test]
fn sdof_step_response_matches_analytic() {
    let (e, a, l, m, f0) = (200e9, 0.01, 5.0, 1000.0, 1000.0);
    let model = sdof(e, a, l, m);
    let k = e * a / l;
    let omega = (k / m).sqrt();
    let period = 2.0 * std::f64::consts::PI / omega;

    let dt = period / 200.0;
    let steps = 400;
    let patterns = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(f0),
    }];
    let r = solve_transient(
        &model,
        &patterns,
        &TransientOptions {
            dt,
            steps,
            ..Default::default()
        },
    )
    .unwrap();

    // 峰值位移应为 2F₀/k（自由端 = 自由度索引 1）
    let mut peak = 0.0f64;
    for h in &r.displacements {
        peak = peak.max(h[1]);
    }
    let expect = 2.0 * f0 / k;
    let err = (peak - expect).abs() / expect;
    assert!(
        err < 0.02,
        "峰值位移 {peak:.6e}，期望 {expect:.6e}（误差 {err:.3e}）"
    );

    // 解析对比：逐点检查 u(t) = (F₀/k)(1−cos ωt)（前 1/4 周期误差最小）
    let mut max_err = 0.0f64;
    for (i, &t) in r.time.iter().enumerate() {
        if t > period * 0.25 {
            break;
        }
        let exact = (f0 / k) * (1.0 - (omega * t).cos());
        if i > 0 {
            max_err = max_err.max((r.displacements[i][1] - exact).abs() / expect);
        }
    }
    assert!(max_err < 0.01, "时程与解析解偏差 {max_err:.3e}");

    // 初始加速度 = F₀/m
    let a0 = r.accelerations[0][1];
    assert!(
        (a0 - f0 / m).abs() / (f0 / m) < 1e-10,
        "初始加速度 {a0:.6e}，期望 {:.6e}",
        f0 / m
    );
}

/// 能量守恒：无阻尼自由振动（初速度激励），总能量应恒定。
#[test]
fn undamped_energy_is_conserved() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let model = sdof(e, a, l, m);
    let k = e * a / l;
    let omega = (k / m).sqrt();
    let period = 2.0 * std::f64::consts::PI / omega;
    let v0 = 0.1;

    let mut iv = vec![0.0; model.n_dofs()];
    iv[1] = v0;
    let r = solve_transient(
        &model,
        &[],
        &TransientOptions {
            dt: period / 200.0,
            steps: 600,
            initial_velocity: Some(iv),
            ..Default::default()
        },
    )
    .unwrap();

    let e0 = r.energy[0];
    let mut max_dev = 0.0f64;
    for &en in &r.energy {
        max_dev = max_dev.max((en - e0).abs() / e0.abs());
    }
    assert!(
        max_dev < 1e-6,
        "能量漂移 {max_dev:.3e}（平均加速度法应无数值阻尼）"
    );
    // 位移幅值应为 v0/ω
    let mut peak = 0.0f64;
    for h in &r.displacements {
        peak = peak.max(h[1].abs());
    }
    let expect = v0 / omega;
    assert!(
        (peak - expect).abs() / expect < 0.01,
        "位移幅值 {peak:.6e}，期望 {expect:.6e}"
    );
}

/// Rayleigh 阻尼：峰值应显著衰减（对数衰减率可比对）。
#[test]
fn rayleigh_damping_decays_amplitude() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let model = sdof(e, a, l, m);
    let k = e * a / l;
    let omega = (k / m).sqrt();
    let period = 2.0 * std::f64::consts::PI / omega;

    // α = ζ·2ω（质量阻尼），取 ζ = 0.02 → 幅值每周期衰减 e^{-ζωT} = e^{-2πζ}
    let zeta = 0.02;
    let alpha = zeta * 2.0 * omega;
    let mut iv = vec![0.0; model.n_dofs()];
    iv[1] = 0.1;

    let r = solve_transient(
        &model,
        &[],
        &TransientOptions {
            dt: period / 200.0,
            steps: 2000,
            rayleigh_mass: alpha,
            initial_velocity: Some(iv),
            ..Default::default()
        },
    )
    .unwrap();

    // 第一个周期峰值与第十个周期峰值之比
    let peak_in = |i0: usize, i1: usize| -> f64 {
        let mut p = 0.0f64;
        for disp in r
            .displacements
            .iter()
            .take(i1.min(r.displacements.len()))
            .skip(i0)
        {
            p = p.max(disp[1].abs());
        }
        p
    };
    let n_per = (period / (period / 200.0)) as usize; // 每周期步数
    let p1 = peak_in(0, n_per);
    let p10 = peak_in(9 * n_per, 10 * n_per);
    let ratio = p10 / p1;
    let expect = (-2.0 * std::f64::consts::PI * zeta * 9.0).exp();
    let err = (ratio - expect).abs() / expect;
    assert!(
        err < 0.15,
        "9 周期后幅值比 {ratio:.4}，理论 {expect:.4}（误差 {err:.3e}）"
    );
}
