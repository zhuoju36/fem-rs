//! ADR-0026 验证矩阵：**表格波形 + 地面运动**（6 条全部通过才合并）。
//!
//! 1. 表格插值：节点处逐位相等、中点等于两端平均、区间外取端点值；
//! 2. 表格 vs 等价简谐（每周期 200 点采样）→ 相对差 < 1e-3；
//! 3. **SDOF 简谐地面运动稳态**：`u_ss = (A/ω_n²)/|1−(ω/ω_n)²|`，ω/ω_n = 0.5、2.0；
//!    符号（相位）与幅值同时考核——只比幅值抓不到 `−M·r·a_g` 的符号错误；
//! 4. **SDOF 半正弦脉冲**：与自算 Duhamel（RK4 积分 `ü+ω²u=−a_g`）参考解对比，
//!    且 Δt 减半误差下降；
//! 5. 无地面运动回归：`ground_motion = None` 与旧路径逐位一致；
//! 6. 拒绝非法输入：转动方向、无密度、表格长度不等 / 时间非递增。
//!
//! ## 第 3 条为什么用谐波投影而不是"末周期峰值"
//!
//! 题设的稳态幅值公式是**无阻尼**的。无阻尼体系从静止起步时，自由振动分量
//! （圆频率 `ω_n`）**永不衰减**，末周期峰值 = `|u_ss|·|1 ∓ r|` 量级的拍振峰值
//! （r=0.5 时约 1.30 倍、r=2.0 时约 2.60 倍），并非稳态幅值。这不是求解器误差，
//! 而是无阻尼瞬态响应的解析事实。因此这里在末 2 个激励周期上做**最小二乘
//! 谐波投影** `u(t) ≈ a·sin ωt + b·cos ωt`：投影窗口对 `ω` 与 `ω_n` 都取整数
//! 周期（r=0.5: 2T_f = 4T_n；r=2: 2T_f = 4T_n），自由振动分量与投影基正交，
//! 得到的 `a`、`b` 就是稳态分量的系数——与公式比较的是**有符号**的幅值（相位）。
//! 同时把末周期峰值比打印出来供人工核对（见 `--nocapture`）。

use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::model::Model;
use fem_core::transient::{
    solve_transient, GroundMotion, LoadPattern, TimeSeries, TransientOptions,
};

const PI: f64 = std::f64::consts::PI;

/// 单自由度模型：固支杆 + 自由端集中质量（模型 ndf = 1，自由自由度 = 节点 2 的 UX）。
fn sdof(e: f64, a: f64, l: f64, m: f64) -> Model {
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    if m > 0.0 {
        model.add_nodal_mass(2, 0, m).unwrap();
    }
    model
}

/// 基准 SDOF：k = EA/L = 4e8 N/m，m = 1e6 kg ⇒ ω_n = 20 rad/s，T_n ≈ 0.314 s。
const SDOF_E: f64 = 200e9;
const SDOF_A: f64 = 0.01;
const SDOF_L: f64 = 5.0;
const SDOF_M: f64 = 1e6;

fn sdof_bench() -> (Model, f64, f64, f64) {
    let model = sdof(SDOF_E, SDOF_A, SDOF_L, SDOF_M);
    let k = SDOF_E * SDOF_A / SDOF_L;
    let wn = (k / SDOF_M).sqrt();
    let tn = 2.0 * PI / wn;
    (model, k, wn, tn)
}

/// 谐波最小二乘投影：返回 `u(t) ≈ a·sin ωt + b·cos ωt` 的 `(a, b)`。
fn harmonic_fit(us: &[f64], omega: f64, t0: f64, dt: f64) -> (f64, f64) {
    let (mut ss, mut cc, mut sc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (k, &u) in us.iter().enumerate() {
        let t = t0 + k as f64 * dt;
        let (s, c) = ((omega * t).sin(), (omega * t).cos());
        ss += s * s;
        cc += c * c;
        sc += s * c;
        ys += u * s;
        yc += u * c;
    }
    let det = ss * cc - sc * sc;
    ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det)
}

/// RK4 求 `ü + ω²u = −a_g(t)`，`u(0)=u̇(0)=0`（Duhamel 积分的等价初值问题）。
///
/// 在 `steps` 个粗时间步上输出，每步内部再细分 `sub` 次；`sub` 足够大时
/// 参考解误差远小于被测格式的离散误差（时间步长减半时误差应下降）。
fn duhamel_reference(
    omega: f64,
    ag: impl Fn(f64) -> f64,
    dt: f64,
    steps: usize,
    sub: usize,
) -> Vec<f64> {
    let h = dt / sub as f64;
    let (mut u, mut v) = (0.0f64, 0.0f64);
    let mut out = vec![0.0f64; steps + 1];
    // du/dt = v，dv/dt = −ω²u − a_g(t)
    for k in 0..steps {
        for s in 0..sub {
            let t = (k * sub + s) as f64 * h;
            let k1u = v;
            let k1v = -omega * omega * u - ag(t);
            let k2u = v + 0.5 * h * k1v;
            let k2v = -omega * omega * (u + 0.5 * h * k1u) - ag(t + 0.5 * h);
            let k3u = v + 0.5 * h * k2v;
            let k3v = -omega * omega * (u + 0.5 * h * k2u) - ag(t + 0.5 * h);
            let k4u = v + h * k3v;
            let k4v = -omega * omega * (u + h * k3u) - ag(t + h);
            u += h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
            v += h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        }
        out[k + 1] = u;
    }
    out
}

fn max_abs(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0f64, |m, &x| m.max(x.abs()))
}

/// 相对误差 = max|a−b| / max|b|（以参考解峰值归一）。
fn rel_err(fem: &[f64], reference: &[f64]) -> f64 {
    let scale = max_abs(reference);
    fem.iter()
        .zip(reference.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max)
        / scale
}

// ===========================================================================
// 1. 表格插值
// ===========================================================================
#[test]
fn table_interpolation_nodes_midpoints_and_clamping() {
    let times = vec![0.0, 0.5, 1.0, 2.0];
    let values = vec![0.0, 1.0, -0.5, 2.5];
    let s = TimeSeries::table(times.clone(), values.clone()).unwrap();

    // 节点处逐位相等
    for (i, &t) in times.iter().enumerate() {
        assert_eq!(
            s.at(t).to_bits(),
            values[i].to_bits(),
            "节点 {i}（t={t}）必须逐位等于表格值"
        );
    }

    // 中点 = 两端平均（加权平均形式下逐位精确）
    assert_eq!(s.at(0.25), (values[0] + values[1]) / 2.0);
    assert_eq!(s.at(0.75), (values[1] + values[2]) / 2.0);
    assert_eq!(s.at(1.5), (values[2] + values[3]) / 2.0);
    // 非等距区间内的线性插值
    assert_eq!(s.at(0.1), 0.2 * 1.0);

    // 区间外取端点值（不外推）
    assert_eq!(s.at(-1.0), values[0], "t<首点必须取首点值");
    assert_eq!(s.at(-1e12), values[0]);
    assert_eq!(
        s.at(2.0 + 1e-12),
        values[values.len() - 1],
        "t>末点必须取末点值"
    );
    assert_eq!(s.at(1e12), values[values.len() - 1]);

    // 两点表也合法（至少 2 点）
    let two = TimeSeries::table(vec![1.0, 3.0], vec![10.0, 20.0]).unwrap();
    assert_eq!(two.at(0.0), 10.0);
    assert_eq!(two.at(2.0), 15.0);
    assert_eq!(two.at(9.0), 20.0);
}

// ===========================================================================
// 2. 表格 vs 等价简谐
// ===========================================================================
#[test]
fn table_sampled_sine_matches_trig() {
    let (model, _k, _wn, _tn) = sdof_bench();
    let amp = 1000.0;
    let period = 0.25; // 与 ω_n≈20 rad/s 同量级（r = T_n/T ≈ 1.257）
    let dt = 1.0e-3;
    let steps = 750; // 0.75 s = 3 个激励周期
    let t_end = steps as f64 * dt;

    // 每周期 200 点 → 3 个周期共 600 个区间（601 点），与求解时间网格错开
    let per_period = 200usize;
    let n = per_period * 3;
    let mut times = Vec::with_capacity(n + 1);
    let mut values = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = period * 3.0 * i as f64 / n as f64;
        times.push(t);
        values.push(amp * (2.0 * PI * t / period).sin());
    }
    assert!((times[n] - t_end).abs() < 1e-12, "表格必须覆盖分析时间窗");

    let pattern_trig = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Trig {
            amp,
            period,
            phase: 0.0,
        },
    }];
    let pattern_tab = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::table(times, values).unwrap(),
    }];
    let opts = TransientOptions {
        dt,
        steps,
        ..Default::default()
    };
    let r_trig = solve_transient(&model, &pattern_trig, &opts).unwrap();
    let r_tab = solve_transient(&model, &pattern_tab, &opts).unwrap();

    let u_trig: Vec<f64> = r_trig.displacements.iter().map(|h| h[1]).collect();
    let u_tab: Vec<f64> = r_tab.displacements.iter().map(|h| h[1]).collect();
    let err = rel_err(&u_tab, &u_trig);
    println!(
        "[表2] 表格 vs Trig：max|u|={:.6e}，相对差={err:.3e}（判据 < 1e-3）",
        max_abs(&u_trig)
    );
    assert!(
        err < 1e-3,
        "表格（200 点/周期）与闭式简谐相对差 {err:.3e} ≥ 1e-3"
    );
}

// ===========================================================================
// 3. SDOF 简谐地面运动稳态（主判据之一）
// ===========================================================================
#[test]
fn sdof_harmonic_ground_motion_steady_state_amplitude_and_phase() {
    let (model, _k, wn, tn) = sdof_bench();
    let amp = 1.0; // 地面加速度幅值 A = 1 m/s²
                   // 每周期 200 步（与测试 2 同口径）；1 个自由振动周期 = T_n
    let dt = tn / 200.0;

    let mut report = String::new();
    for &ratio in &[0.5f64, 2.0f64] {
        let omega = ratio * wn;
        let tf = 2.0 * PI / omega; // 激励周期
                                   // 8 个激励周期；窗口取末 2 个激励周期（r=0.5: 4T_n；r=2: 4T_n，均与 ω_n 正交）
        let steps = (8.0 * tf / dt).round() as usize;
        let win = (2.0 * tf / dt).round() as usize;
        assert!(
            (win as f64 * dt - 2.0 * tf).abs() < 1e-12 && 2.0 * tf / dt == win as f64,
            "窗口步数必须为整数（r={ratio}）"
        );

        let opts = TransientOptions {
            dt,
            steps,
            ground_motion: Some(GroundMotion {
                comp: 0,
                series: TimeSeries::Trig {
                    amp,
                    period: tf,
                    phase: 0.0,
                },
            }),
            ..Default::default()
        };
        let r = solve_transient(&model, &[], &opts).unwrap();
        let u: Vec<f64> = r.displacements.iter().map(|h| h[1]).collect();

        let i0 = steps - win;
        let t0 = i0 as f64 * dt;
        let (a_meas, b_meas) = harmonic_fit(&u[i0..steps], omega, t0, dt);

        // 解析：ü + ω_n²u = −A sin ωt ⇒ u_ss = −A/(ω_n²−ω²)·sin ωt
        let a_exact = -amp / (wn * wn - omega * omega);
        let rel = (a_meas - a_exact).abs() / a_exact.abs();
        let phase_res = b_meas.abs() / a_exact.abs();
        // 末周期峰值（无阻尼拍振，会大于稳态幅值——仅作诊断，不作判据）
        let peak = u[i0..=steps].iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        let peak_ratio = peak / a_exact.abs();

        println!(
            "[表3] r={ratio:.1}：a_meas={a_meas:+.6e}，a_exact={a_exact:+.6e}，\
             相对误差={rel:.3e}，|b|/|a_exact|={phase_res:.3e}，\
             末周期峰值比={peak_ratio:.4}（无阻尼拍振解析值：r=0.5→1.30，r=2→2.60）"
        );
        report.push_str(&format!("r={ratio}: {rel:.3e}; "));

        // 有符号幅值（含相位）相对误差 < 2%
        assert!(
            rel < 0.02,
            "r={ratio}：稳态 sin 分量 {a_meas:+.6e}，解析 {a_exact:+.6e}（相对误差 {rel:.3e}）"
        );
        assert!(
            phase_res < 0.02,
            "r={ratio}：cos 分量 {b_meas:.3e} 应 ≈ 0（|b|/|a_exact| = {phase_res:.3e}）"
        );
        // 符号显式核对：ω<ω_n 时位移与 a_g 反号，ω>ω_n 时同号
        assert_eq!(
            a_meas.is_sign_negative(),
            a_exact.is_sign_negative(),
            "r={ratio}：稳态位移相位（符号）与解析解相反"
        );
    }
    println!("[表3] 汇总 {report}");
}

// ===========================================================================
// 4. SDOF 半正弦脉冲（主判据之二）
// ===========================================================================
#[test]
fn sdof_half_sine_ground_motion_matches_duhamel_and_converges() {
    let (model, _k, wn, tn) = sdof_bench();
    let amp = 1.0; // 地面加速度峰值 A = 1 m/s²
    let tp = 0.5 * tn; // 脉冲持续时间

    // 表格化的半正弦脉冲：2000 点覆盖 [0, tp]，末端为 0 ⇒ t>tp 端点钳位为 0
    let n_tab = 2000usize;
    let mut times = Vec::with_capacity(n_tab + 1);
    let mut values = Vec::with_capacity(n_tab + 1);
    for i in 0..=n_tab {
        let t = tp * i as f64 / n_tab as f64;
        times.push(t);
        values.push(amp * (PI * t / tp).sin());
    }
    let ag = |t: f64| {
        if t <= tp {
            amp * (PI * t / tp).sin()
        } else {
            0.0
        }
    };

    // 两个时间步长：Δt 减半，误差应下降（Newmark 平均加速度为二阶格式）
    let mut errs = Vec::new();
    for &sub in &[100usize, 200usize] {
        let dt = tn / sub as f64;
        let steps = (2.0 * tn / dt).round() as usize; // 分析 2 个自振周期
        assert!((steps as f64 * dt - 2.0 * tn).abs() < 1e-12);
        let opts = TransientOptions {
            dt,
            steps,
            ground_motion: Some(GroundMotion {
                comp: 0,
                series: TimeSeries::table(times.clone(), values.clone()).unwrap(),
            }),
            ..Default::default()
        };
        let r = solve_transient(&model, &[], &opts).unwrap();
        let u_fem: Vec<f64> = r.displacements.iter().map(|h| h[1]).collect();

        // 参考解：同一脉冲的 RK4 细网格积分（每粗步细分 100 次）
        let u_ref = duhamel_reference(wn, ag, dt, steps, 100);
        let err = rel_err(&u_fem, &u_ref);
        println!(
            "[表4] dt=T/{}：max|u_fem|={:.6e}，max|u_ref|={:.6e}，相对误差={err:.3e}",
            sub,
            max_abs(&u_fem),
            max_abs(&u_ref)
        );
        assert!(err < 0.02, "半正弦脉冲 Δt=T/{sub} 相对误差 {err:.3e} ≥ 2%");
        errs.push(err);
    }
    println!(
        "[表4] Δt 减半：误差 {:.3e} → {:.3e}（比值 {:.3}）",
        errs[0],
        errs[1],
        errs[1] / errs[0]
    );
    assert!(
        errs[1] < errs[0],
        "Δt 减半后误差未下降：{:.3e} → {:.3e}",
        errs[0],
        errs[1]
    );
}

// ===========================================================================
// 5. 无地面运动回归（逐位一致）
// ===========================================================================
#[test]
fn no_ground_motion_is_bitwise_unchanged() {
    let (model, _k, _wn, tn) = sdof_bench();
    let dt = tn / 200.0;
    let steps = 400;
    let patterns = [
        LoadPattern {
            node: 2,
            comp: 0,
            series: TimeSeries::Constant(1000.0),
        },
        LoadPattern {
            node: 2,
            comp: 0,
            series: TimeSeries::Trig {
                amp: 500.0,
                period: 0.25,
                phase: 0.3,
            },
        },
    ];

    let opts_default = TransientOptions {
        dt,
        steps,
        ..Default::default()
    };
    let opts_explicit_none = TransientOptions {
        dt,
        steps,
        ground_motion: None,
        ..Default::default()
    };
    assert!(opts_default.ground_motion.is_none());
    let a = solve_transient(&model, &patterns, &opts_default).unwrap();
    let b = solve_transient(&model, &patterns, &opts_explicit_none).unwrap();

    let bits = |x: &[f64]| -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&a.time), bits(&b.time));
    assert_eq!(bits(&a.energy), bits(&b.energy));
    for (ha, hb) in a.displacements.iter().zip(b.displacements.iter()) {
        assert_eq!(bits(ha), bits(hb), "位移历程必须逐位一致");
    }
    for (ha, hb) in a.velocities.iter().zip(b.velocities.iter()) {
        assert_eq!(bits(ha), bits(hb));
    }
    for (ha, hb) in a.accelerations.iter().zip(b.accelerations.iter()) {
        assert_eq!(bits(ha), bits(hb));
    }
    for (ha, hb) in a.spring_forces.iter().zip(b.spring_forces.iter()) {
        assert_eq!(bits(ha), bits(hb));
    }
    // 既有 `transient_analytic.rs`（3 条）保持未修改并全部通过，是"旧路径不变"的另一证据。
}

// ===========================================================================
// 6. 拒绝非法输入
// ===========================================================================
#[test]
fn rejects_rotational_direction() {
    // 3D 框架（ndf = 6）：comp = 3 是 RX（转动方向）
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], SDOF_E, 0.3, SDOF_A, 1e-5, 1e-5, 2e-5).with_density(7850.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let opts = TransientOptions {
        dt: 1e-3,
        steps: 2,
        ground_motion: Some(GroundMotion {
            comp: 3, // RX
            series: TimeSeries::Constant(1.0),
        }),
        ..Default::default()
    };
    let err = solve_transient(&model, &[], &opts).unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");
    assert!(
        err.to_string().contains("平动") && err.to_string().contains("转动"),
        "转动方向必须显式说明只支持平动：{err}"
    );

    // 构造器同样拒绝（早失败）
    let err = GroundMotion::new(4, TimeSeries::Constant(1.0)).unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");

    // 2D 框架（ndf=3, dim=2）的分量 2 是 θz 转角，不是 UZ —— 也必须拒绝
    let mut m2 = Model::new_with_dim(3, 2).unwrap();
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m2.add_element(Box::new(
        Frame2D::new(1, [1, 2], SDOF_E, SDOF_A, 1e-5).with_density(7850.0),
    ))
    .unwrap();
    m2.fix(1, &[0, 1, 2]).unwrap();
    let err = solve_transient(
        &m2,
        &[],
        &TransientOptions {
            dt: 1e-3,
            steps: 2,
            ground_motion: Some(GroundMotion {
                comp: 2, // θz
                series: TimeSeries::Constant(1.0),
            }),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");
    assert!(
        err.to_string().contains("θz"),
        "2D 框架 comp=2 必须说明是转角：{err}"
    );
}

#[test]
fn rejects_ground_motion_without_mass() {
    // 桁架密度 0、又没有节点集中质量 ⇒ M = 0，地面运动无从产生惯性力
    let model = sdof(SDOF_E, SDOF_A, SDOF_L, 0.0);
    let opts = TransientOptions {
        dt: 1e-3,
        steps: 2,
        ground_motion: Some(GroundMotion {
            comp: 0,
            series: TimeSeries::Constant(1.0),
        }),
        ..Default::default()
    };
    let err = solve_transient(&model, &[], &opts).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("质量"),
        "无密度的错误必须点明质量矩阵：{err}"
    );
}

#[test]
fn rejects_malformed_tables() {
    // 长度不等
    let err = TimeSeries::table(vec![0.0, 1.0, 2.0], vec![1.0, 2.0]).unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");
    assert!(err.to_string().contains("长度必须相等"), "{err}");

    // 时间非严格递增（重复）
    let err = TimeSeries::table(vec![0.0, 1.0, 1.0], vec![1.0, 2.0, 3.0]).unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");
    assert!(err.to_string().contains("严格递增"), "{err}");

    // 时间递减
    let err = TimeSeries::table(vec![0.0, 2.0, 1.0], vec![1.0, 2.0, 3.0]).unwrap_err();
    assert!(err.to_string().contains("严格递增"), "{err}");

    // 只有 1 点
    let err = TimeSeries::table(vec![0.0], vec![1.0]).unwrap_err();
    assert!(err.to_string().contains("至少需要 2 个点"), "{err}");

    // 非有限值
    let err = TimeSeries::table(vec![0.0, f64::NAN], vec![1.0, 2.0]).unwrap_err();
    assert!(err.to_string().contains("非有限"), "{err}");
    let err = TimeSeries::table(vec![0.0, 1.0], vec![1.0, f64::INFINITY]).unwrap_err();
    assert!(err.to_string().contains("非有限"), "{err}");

    // 超过首版点数上限（10000）
    let n = 10_001;
    let times: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let err = TimeSeries::table(times, values).unwrap_err();
    assert!(err.to_string().contains("上限"), "{err}");

    // 绕过构造器直接塞非法表：solve_transient 仍须显式拒绝（防御性校验）
    let model = sdof_bench().0;
    let bad = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Table {
            times: vec![0.0, 1.0, 1.0],
            values: vec![1.0, 2.0, 3.0],
        },
    }];
    let opts = TransientOptions {
        dt: 1e-3,
        steps: 2,
        ..Default::default()
    };
    let err = solve_transient(&model, &bad, &opts).unwrap_err();
    assert_eq!(err.code(), "INVALID_OPTIONS");
    assert!(err.to_string().contains("严格递增"), "{err}");
}
