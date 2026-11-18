//! 板壳单元（Shell4 = Q4 膜 + MITC4 板弯曲）验证。
//!
//! 1. **刚体运动零应变能**：纯平移与纯转动下内力必须为零（最基本的一致性判据）；
//! 2. **简支方板**：均布荷载下中心挠度 `w = 0.00406·q·L⁴/D`（ν=0.3）；
//! 3. **悬臂板条**：端部均布荷载下挠度对梁理论 `δ = qL⁴/(8EI)`。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::shell4::Shell4;
use fem_core::element::ElemCtx;
use fem_core::element::Element;
use fem_core::model::Model;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 刚体平移：内力应为零（在浮点噪声内）。
#[test]
fn shell_rigid_translation_has_zero_force() {
    let coords = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dof_index = vec![0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];
    let mut u = vec![0.0f64; 24];
    // 纯平移 (0.1, -0.2, 0.3)
    for i in 0..4 {
        u[6 * i] = 0.1;
        u[6 * i + 1] = -0.2;
        u[6 * i + 2] = 0.3;
    }
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let scale = 200e9 * 0.1 * 2.0; // 刚度 × 位移的量级
    assert!(
        fmax < 1e-10 * scale,
        "纯平移下出现内力 {fmax:.3e}（量级参考 {scale:.3e}）"
    );
}

/// 刚体转动（小角度）：内力应为零。
#[test]
fn shell_rigid_rotation_has_zero_force() {
    let coords = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dof_index: Vec<usize> = (0..24).collect();
    // 绕 z 轴小转动 φ：u = −φy, v = φx, θz = φ
    let phi = 1e-4;
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        u[6 * i] = -phi * p[1];
        u[6 * i + 1] = phi * p[0];
        u[6 * i + 5] = phi;
    }
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let scale = 200e9 * 0.1 * 2.0;
    assert!(
        fmax < 1e-8 * scale,
        "纯转动下出现内力 {fmax:.3e}（量级参考 {scale:.3e}）"
    );
}

/// 简支方板：中心挠度 w = 0.00406·q·L⁴/D。
#[test]
fn simply_supported_square_plate() {
    let (l, t, q, e, nu) = (10.0, 0.2, 1000.0, 200e9, 0.3);
    let n = 10usize; // 10×10 网格
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            model
                .add_element(Box::new(Shell4::new(
                    eid,
                    [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                    e,
                    nu,
                    t,
                )))
                .unwrap();
        }
    }
    // 四边简支：边节点 w=0（自由转动）；再加一个角点的 u,v 约束消除面内刚体位移
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();

    // 均布压力 → 节点力 q·A/4
    let cell_a = (l / n as f64) * (l / n as f64);
    let mut loads = Loads::new();
    for j in 0..=n {
        for i in 0..=n {
            let mut area = 0.0;
            // 节点所在单元面积份额
            let share = |ii: usize, jj: usize| -> f64 {
                let mut cnt = 0;
                for dj in 0..2 {
                    for di in 0..2 {
                        let (a, b) = (ii as isize - di as isize, jj as isize - dj as isize);
                        if a >= 0 && b >= 0 && (a as usize) < n && (b as usize) < n {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64 * cell_a / 4.0
            };
            area += share(i, j);
            loads.insert((id(i, j), 2), -q * area);
        }
    }

    let r = solve_linear(&model, &loads).unwrap();
    let center = id(n / 2, n / 2) as usize - 1;
    let w_center = r.displacements[center * 6 + 2];
    let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let expect = -0.00406 * q * l.powi(4) / d;
    // 10×10 网格的 MITC4 误差约 2–4%
    assert_rel(w_center, expect, 0.06, "简支方板中心挠度");
    assert!(w_center < 0.0, "挠度方向应为负（压力向下）");
}

/// 悬臂板条：δ = qL⁴/(8EI)（I = b·t³/12，按单位宽 b）。
#[test]
fn cantilever_plate_strip() {
    let (l, b, t, q, e, nu) = (10.0, 2.0, 0.3, 1000.0, 200e9, 0.3);
    let (nx, ny) = (10usize, 2usize);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            model
                .add_node(
                    id(i, j),
                    [
                        i as f64 * l / nx as f64,
                        j as f64 * b / ny as f64,
                        0.0,
                    ],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            model
                .add_element(Box::new(Shell4::new(
                    eid,
                    [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                    e,
                    nu,
                    t,
                )))
                .unwrap();
        }
    }
    // 左端固支（x=0 全部 6 自由）
    for j in 0..=ny {
        model.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    // 均布荷载
    let cell_a = (l / nx as f64) * (b / ny as f64);
    let mut loads = Loads::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let mut cnt = 0;
            for dj in 0..2i32 {
                for di in 0..2i32 {
                    let (a, bb) = (i as i32 - di, j as i32 - dj);
                    if a >= 0 && bb >= 0 && (a as usize) < nx && (bb as usize) < ny {
                        cnt += 1;
                    }
                }
            }
            loads.insert((id(i, j), 2), -q * (cnt as f64) * cell_a / 4.0);
        }
    }
    let r = solve_linear(&model, &loads).unwrap();
    // 端部平均挠度
    let mut sum = 0.0;
    for j in 0..=ny {
        let pos = id(nx, j) as usize - 1;
        sum += r.displacements[pos * 6 + 2];
    }
    let tip = sum / (ny as f64 + 1.0);
    // 梁理论：I = b·t³/12，δ = q·b·L⁴/(8E·I)
    let inertia = b * t * t * t / 12.0;
    let expect = -q * b * l.powi(4) / (8.0 * e * inertia);
    assert_rel(tip, expect, 0.05, "悬臂板条端部挠度");
}
