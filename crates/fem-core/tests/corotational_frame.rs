//! 共旋 2D 梁柱验证。
//!
//! 1. **刚体转动零内力**（客观性，最强判据）：整根梁转 60° 后内力必须为零；
//! 2. **小挠度极限**：与线性 Frame2D 一致；
//! 3. **大转动解析解**：端部纯弯矩下梁弯成**圆弧**（曲率 κ=M/EI），
//!    端部转角 θ=ML/EI，端部位置可直接由圆弧算出 —— 大转动下的精确解。

use fem_core::analysis::Loads;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 200e9;
const A: f64 = 0.01;
const I: f64 = 1.0e-3;
const L: f64 = 10.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 刚体转动 60°：内力必须为零。
#[test]
fn corotational_frame_rigid_rotation_is_objective() {
    let coords = vec![[0.0, 0.0, 0.0], [L, 0.0, 0.0]];
    let dof_index = vec![0usize, 1, 2, 3, 4, 5];
    let theta = std::f64::consts::PI / 3.0;
    let (c, s) = (theta.cos(), theta.sin());
    let mut u = vec![0.0f64; 6];
    // 节点 2 的刚体转动位移：u = (R−I)·X，v = ..., θ = θ
    u[3] = (c - 1.0) * L;
    u[4] = s * L;
    u[2] = theta;
    u[5] = theta;
    let el = Frame2DCorotational::new(1, [1, 2], E, A, I);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = E * A; // 量级参考
    assert!(
        fmax < 1e-6 * scale,
        "刚体转动下出现内力 {fmax:.3e}（量级参考 {scale:.3e}）"
    );
}

/// 小挠度极限：与线性 Frame2D 一致。
#[test]
fn corotational_frame_small_deflection_matches_linear() {
    let n = 6usize;
    // 端部荷载取到挠度 ~1.7e-5（相对 L 为 1.7e-6），仍属小挠度且数值稳定
    let p = 1.0e4;
    let build = |corot: bool| {
        let mut m = Model::new(3);
        for k in 0..=n {
            m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            if corot {
                m.add_element(Box::new(Frame2DCorotational::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    E,
                    A,
                    I,
                )))
                .unwrap();
            } else {
                m.add_element(Box::new(Frame2D::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    E,
                    A,
                    I,
                )))
                .unwrap();
            }
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 1), -p);
    let lin = fem_core::analysis::solve_linear(&build(false), &loads).unwrap();
    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    let tip_lin = lin.displacements[(n) * 3 + 1];
    let tip_nl = nl.displacements[(n) * 3 + 1];
    assert_rel(tip_nl, tip_lin, 1e-4, "小挠度极限端部挠度");
}

/// 大转动：端部纯弯矩 ⇒ 圆弧（曲率 κ = M/EI）。
#[test]
fn corotational_frame_tip_moment_forms_arc() {
    let n = 10usize;
    let theta_target = 1.0f64; // 端部转角 1 rad（大转动）
    let m = E * I / L * theta_target; // 使 θ = ML/EI = 1
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(Frame2DCorotational::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                A,
                I,
            )))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), m);

    let r = solve_static_nonlinear(
        &model,
        &loads,
        &NonlinearOptions {
            load_steps: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged, "未收敛（载荷因子 {:.3}）", r.load_factor);

    let tip = n * 3; // 端节点位移起始索引
    let ux = r.displacements[tip];
    let uy = r.displacements[tip + 1];
    let th = r.displacements[tip + 2];
    // 端部转角 = ML/EI = 1 rad
    assert_rel(th, theta_target, 0.02, "端部转角");
    // 圆弧：R = L/θ；端部位置 (R sinθ, R(1−cosθ))，位移要减去初始 (L,0)
    let r_arc = L / theta_target;
    let x_arc = r_arc * theta_target.sin();
    let y_arc = r_arc * (1.0 - theta_target.cos());
    assert_rel(ux, x_arc - L, 0.05, "端部水平位移（圆弧）");
    assert_rel(uy, y_arc, 0.05, "端部竖向位移（圆弧）");
}
