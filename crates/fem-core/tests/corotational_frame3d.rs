//! 共旋 3D 梁柱验证。
//!
//! 1. **三维刚体转动零内力**（客观性，最强判据）：绕空间轴转 0.6 rad；
//! 2. **小挠度极限**：与线性 Frame3D 一致；
//! 3. **大转动圆弧**：端部纯弯矩下弯成圆弧（曲率 M/EI）。

use fem_core::analysis::Loads;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::{rot_matrix, Frame3DCorotational};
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

/// 三维刚体转动 0.6 rad（绕 (1,1,0)/√2）：内力必须为零。
#[test]
fn corotational3d_rigid_rotation_is_objective() {
    let coords = vec![[0.0, 0.0, 0.0], [L, 0.0, 0.0]];
    let dof_index: Vec<usize> = (0..12).collect();
    let n = 1.0 / 2.0f64.sqrt();
    let theta = 0.6;
    let rv = [theta * n, theta * n, 0.0];
    let r = rot_matrix(rv);
    let x2 = [L, 0.0, 0.0];
    let mut u = vec![0.0f64; 12];
    for i in 0..3 {
        let mut acc = 0.0;
        for j in 0..3 {
            acc += r[i * 3 + j] * x2[j];
        }
        u[6 + i] = acc - x2[i];
        u[9 + i] = rv[i];
        u[3 + i] = rv[i];
    }
    let el = Frame3DCorotational::new(1, [1, 2], E, 0.3, A, I, I, 1.0e-4);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = E * A;
    assert!(
        fmax < 1e-5 * scale,
        "三维刚体转动下出现内力 {fmax:.3e}（量级参考 {scale:.3e}）"
    );
}

/// 小挠度极限：与线性 Frame3D 一致。
#[test]
fn corotational3d_small_deflection_matches_linear() {
    let n = 6usize;
    let p = 1.0e4;
    let build = |corot: bool| {
        let mut m = Model::new(6);
        for k in 0..=n {
            m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            if corot {
                m.add_element(Box::new(Frame3DCorotational::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    E,
                    0.3,
                    A,
                    I,
                    I,
                    1.0e-4,
                )))
                .unwrap();
            } else {
                // 共旋单元用的是 Euler–Bernoulli 局部刚度（无剪切变形），
                // 故线性对照也必须显式 `A_s = ∞`；ν = 0.3 显式给出。
                m.add_element(Box::new(
                    Frame3D::new(
                        k as u32 + 1,
                        [k as u32 + 1, k as u32 + 2],
                        E,
                        0.3,
                        A,
                        I,
                        I,
                        1.0e-4,
                    )
                    .with_euler_bernoulli(),
                ))
                .unwrap();
            }
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), -p);
    let lin = fem_core::analysis::solve_linear(&build(false), &loads).unwrap();
    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    let tip_lin = lin.displacements[n * 6 + 2];
    let tip_nl = nl.displacements[n * 6 + 2];
    assert_rel(tip_nl, tip_lin, 1e-4, "小挠度极限端部挠度");
}

/// 大转动：端部纯弯矩 ⇒ 圆弧。
///
/// **已知问题**：在初始（直线）构形上组装时刚度矩阵出现零主元，
/// 报 `LDL^T: 第 3 个主元为零`。客观性（刚体转动零内力）与小挠度极限均已通过，
/// 说明**能量表达式与共旋运动学是对的**，问题出在数值切线在初始构形上的秩缺陷
/// （能量数值二阶微分在节点局部坐标下的噪声/秩亏）。
/// 下一步方向：对转动自由度改用解析一致切线，或对能量微分做尺度归一化。
#[test]
fn corotational3d_tip_moment_forms_arc() {
    let n = 10usize;
    let theta_target = 1.0f64;
    let m = E * I / L * theta_target;
    let mut model = Model::new(6);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(Frame3DCorotational::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                0.3,
                A,
                I,
                I,
                1.0e-4,
            )))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 5), m);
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
    let tip = n * 6;
    // 绕 z 的弯矩使梁在 **xy 平面** 内弯曲 ⇒ 端部位移在 y 方向
    let uy = r.displacements[tip + 1];
    let th = r.displacements[tip + 5];
    assert_rel(th, theta_target, 0.05, "端部转角");
    let r_arc = L / theta_target;
    let y_arc = r_arc * (1.0 - theta_target.cos());
    assert_rel(uy.abs(), y_arc, 0.08, "端部横向位移（圆弧）");
}

/// 扭转角必须跟随 `ν`：`θ = T·L/(G·J)`，两种 `ν` 下 `θ(ν₁)/θ(ν₂) = G(ν₂)/G(ν₁)`。
///
/// 旧实现把 `G` 写死成 `E/2.6`（等价于对所有材料强制 `ν=0.3`），
/// 改 `ν` 对扭转角毫无影响 —— 本条测试专门钉住这一点。
#[test]
fn torsional_rotation_follows_poisson_ratio() {
    let (l, t, jj) = (5.0, 500.0, 1.0e-4);
    let g = |nu: f64| E / (2.0 * (1.0 + nu));
    let solve = |nu: f64| {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Frame3DCorotational::new(
            1,
            [1, 2],
            E,
            nu,
            A,
            I,
            I,
            jj,
        )))
        .unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 3), t); // 绕 x 的扭矩
        fem_core::analysis::solve_linear(&m, &loads)
            .unwrap()
            .displacements[9] // 节点2 的 rx
    };

    let (th2, th3) = (solve(0.2), solve(0.3));
    assert_rel(th3, t * l / (g(0.3) * jj), 1e-6, "ν=0.3 扭转角");
    assert_rel(th2, t * l / (g(0.2) * jj), 1e-6, "ν=0.2 扭转角");
    assert_rel(th2 / th3, g(0.3) / g(0.2), 1e-6, "扭转角比值 = G 比值");
    // G(0.3)/G(0.2) = 2.4/2.6 = 12/13（旧实现恒为 1）
    assert_rel(th2 / th3, 12.0 / 13.0, 1e-6, "ν=0.2 vs 0.3 的扭转角比值");
    assert!(
        (th2 / th3 - 1.0).abs() > 0.05,
        "改 ν 必须显著改变扭转角（旧实现写死 E/2.6，比值恒为 1）"
    );
}
