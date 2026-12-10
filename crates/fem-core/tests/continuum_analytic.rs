//! 连续体单元（P2）的解析解与 patch test 验证。
//!
//! 三类验证：
//! 1. **patch test**：任意（含畸变）网格在常应变场下必须精确重现线性位移场 ——
//!    这是等参单元"完备性"的唯一标准判据；
//! 2. **单轴拉伸**：均匀应力状态，σ = F/A，u = σL/E；
//! 3. **悬臂梁**：与 Euler 梁理论对拍（细长梁，剪切变形可忽略）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::continuum::{Hex8, Quad4};
use fem_core::material::PlaneKind;
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

// ---------------------------------------------------------------------------
// 1. patch test：2×2 四边形补片，边界按线性场指定位移
// ---------------------------------------------------------------------------
#[test]
fn quad4_patch_test_linear_field() {
    // 线性位移场：u = a + B·x（任意常数与梯度）
    let (a1, a2) = (0.01, -0.02);
    let (b11, b12, b21, b22) = (3e-3, -1e-3, 2e-3, 4e-3);
    let u = |x: f64, y: f64| [a1 + b11 * x + b12 * y, a2 + b21 * x + b22 * y];

    // 畸变网格：3×3 节点，内部节点被挪动
    let coords = [
        [0.0, 0.0],
        [0.5, 0.0],
        [1.0, 0.0],
        [0.0, 0.55],
        [0.45, 0.5],
        [1.05, 0.6],
        [0.0, 1.0],
        [0.5, 1.0],
        [1.0, 1.0],
    ];
    let mut model = Model::new(2);
    for (i, p) in coords.iter().enumerate() {
        model.add_node(i as u32 + 1, [p[0], p[1], 0.0]).unwrap();
    }
    // 4 个四边形
    let quads: [[u32; 4]; 4] = [[1, 2, 5, 4], [2, 3, 6, 5], [4, 5, 8, 7], [5, 6, 9, 8]];
    for (i, q) in quads.iter().enumerate() {
        model
            .add_element(Box::new(Quad4::new(
                i as u32 + 1,
                *q,
                E,
                NU,
                1.0,
                PlaneKind::Stress,
            )))
            .unwrap();
    }
    // 边界节点（除中心节点 5）按线性场指定位移；中心节点自由
    for (i, p) in coords.iter().enumerate() {
        if i == 4 {
            continue;
        }
        let disp = u(p[0], p[1]);
        model.prescribe(i as u32 + 1, 0, disp[0]).unwrap();
        model.prescribe(i as u32 + 1, 1, disp[1]).unwrap();
    }

    let r = solve_linear(&model, &Loads::new()).unwrap();
    // 中心节点位移必须等于线性场 → 单元具有完备性
    let expect = u(coords[4][0], coords[4][1]);
    assert_close(r.displacements[4 * 2], expect[0], 1e-10, "patch test ux");
    assert_close(
        r.displacements[4 * 2 + 1],
        expect[1],
        1e-10,
        "patch test uy",
    );
}

// ---------------------------------------------------------------------------
// 2. 单轴拉伸：四边形
// ---------------------------------------------------------------------------
#[test]
fn quad4_uniaxial_tension() {
    let (l, h, t) = (2.0, 1.0, 0.5);
    let force = 1.0e5; // 总拉力
    let mut model = Model::new(2);
    for (i, p) in [[0.0, 0.0], [l, 0.0], [l, h], [0.0, h]].iter().enumerate() {
        model.add_node(i as u32 + 1, [p[0], p[1], 0.0]).unwrap();
    }
    model
        .add_element(Box::new(Quad4::new(
            1,
            [1, 2, 3, 4],
            E,
            NU,
            t,
            PlaneKind::Stress,
        )))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.fix(4, &[0]).unwrap();
    model.fix(1, &[1]).unwrap(); // 防刚体运动
                                 // 右边缘两节点各 F/2
    let mut loads = Loads::new();
    loads.insert((2, 0), force / 2.0);
    loads.insert((3, 0), force / 2.0);

    let r = solve_linear(&model, &loads).unwrap();
    // σ = F/(t·h)；u = σ·L/E
    let sigma = force / (t * h);
    let expect = sigma * l / E;
    assert_close(r.displacements[2], expect, 1e-10, "单轴拉伸 ux");
    // 反力 = 总拉力
    let sum_rx = r.reactions[0] + r.reactions[6];
    assert_close(sum_rx, -force, 1e-10, "反力平衡");
}

// ---------------------------------------------------------------------------
// 3. 悬臂梁：四边形网格 vs Euler 梁
// ---------------------------------------------------------------------------
#[test]
fn quad4_cantilever_vs_beam_theory() {
    let (l, h, t, p) = (10.0, 1.0, 1.0, 1000.0);
    let (nx, ny) = (20usize, 8usize);
    let mut model = Model::new(2);
    let id = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / nx as f64, j as f64 * h / ny as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            model
                .add_element(Box::new(Quad4::new(
                    eid,
                    [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                    E,
                    NU,
                    t,
                    PlaneKind::Stress,
                )))
                .unwrap();
        }
    }
    // 左端固支（所有 x=0 的节点）
    for j in 0..=ny {
        model.fix(id(0, j), &[0, 1]).unwrap();
    }
    // 右端节点竖向力
    let mut loads = Loads::new();
    for j in 0..=ny {
        loads.insert((id(nx, j), 1), -p / (ny as f64 + 1.0));
    }

    let r = solve_linear(&model, &loads).unwrap();
    // Euler 梁：δ = PL³/(3EI)，I = t·h³/12
    let inertia = t * h.powi(3) / 12.0;
    let expect = -p * l.powi(3) / (3.0 * E * inertia);
    let tip = r.displacements[id(nx, ny) as usize * 2 - 2 + 1 - 1]; // 右上节点 y 分量
    let _ = tip;
    // 取右端平均竖向位移
    let mut sum = 0.0;
    for j in 0..=ny {
        let pos = id(nx, j) as usize - 1;
        sum += r.displacements[pos * 2 + 1];
    }
    let avg = sum / (ny as f64 + 1.0);
    // 已知特性：完全积分双线性单元在弯曲下偏刚（无 incompatible modes / 减缩积分），
    // 20×8 网格残差约 9%。作为**特性回归**守住（实现退化会明显变化）。
    assert_close(avg, expect, 0.12, "四边形悬臂梁端部挠度");
}

// ---------------------------------------------------------------------------
// 4. Hex8：单轴拉伸 + 悬臂梁
// ---------------------------------------------------------------------------
#[test]
fn hex8_uniaxial_tension() {
    let (l, w, h, force) = (2.0, 1.0, 1.0, 1.0e5);
    let mut model = Model::new(3);
    let pts = [
        [0.0, 0.0, 0.0],
        [w, 0.0, 0.0],
        [w, h, 0.0],
        [0.0, h, 0.0],
        [0.0, 0.0, l],
        [w, 0.0, l],
        [w, h, l],
        [0.0, h, l],
    ];
    for (i, p) in pts.iter().enumerate() {
        model.add_node(i as u32 + 1, *p).unwrap();
    }
    model
        .add_element(Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    // z=0 端：约束 z；再用两个节点锁住刚体平动（允许侧向自由收缩）
    for n in 1..=4u32 {
        model.fix(n, &[2]).unwrap();
    }
    model.fix(1, &[0, 1]).unwrap();
    model.fix(2, &[1]).unwrap();
    // z=l 端沿 z 拉
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), force / 4.0);
    }
    let r = solve_linear(&model, &loads).unwrap();
    let sigma = force / (w * h);
    let expect = sigma * l / E;
    let mut sum = 0.0;
    for n in 5..=8u32 {
        sum += r.displacements[(n as usize - 1) * 3 + 2];
    }
    assert_close(sum / 4.0, expect, 1e-10, "Hex8 单轴拉伸 uz");
}

#[test]
fn hex8_cantilever_converges_to_beam_theory() {
    // 三线性完全积分六面体在弯曲下 shear locking（偏刚）—— 已知特性。
    // 正确性判据不是"单网格精确"，而是**随网格加密单调收敛到梁理论**。
    let beam_tip = |nx: usize, ny: usize, nz: usize| -> f64 {
        let (l, b, h, p) = (10.0, 1.0, 1.0, 1000.0);
        let mut model = Model::new(3);
        let id =
            |i: usize, j: usize, k: usize| (k * (nx + 1) * (ny + 1) + j * (nx + 1) + i + 1) as u32;
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    model
                        .add_node(
                            id(i, j, k),
                            [
                                i as f64 * l / nx as f64,
                                j as f64 * b / ny as f64,
                                k as f64 * h / nz as f64,
                            ],
                        )
                        .unwrap();
                }
            }
        }
        let mut eid = 0u32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    eid += 1;
                    model
                        .add_element(Box::new(Hex8::new(
                            eid,
                            [
                                id(i, j, k),
                                id(i + 1, j, k),
                                id(i + 1, j + 1, k),
                                id(i, j + 1, k),
                                id(i, j, k + 1),
                                id(i + 1, j, k + 1),
                                id(i + 1, j + 1, k + 1),
                                id(i, j + 1, k + 1),
                            ],
                            E,
                            NU,
                        )))
                        .unwrap();
                }
            }
        }
        for k in 0..=nz {
            for j in 0..=ny {
                model.fix(id(0, j, k), &[0, 1, 2]).unwrap();
            }
        }
        let n_face = ((ny + 1) * (nz + 1)) as f64;
        let mut loads = Loads::new();
        for k in 0..=nz {
            for j in 0..=ny {
                loads.insert((id(nx, j, k), 1), -p / n_face);
            }
        }
        let r = solve_linear(&model, &loads).unwrap();
        let mut sum = 0.0;
        for k in 0..=nz {
            for j in 0..=ny {
                let pos = id(nx, j, k) as usize - 1;
                sum += r.displacements[pos * 3 + 1];
            }
        }
        sum / n_face
    };
    let inertia = 1.0f64 / 12.0;
    let expect = -1000.0 * 10.0f64.powi(3) / (3.0 * E * inertia);
    let coarse = beam_tip(10, 2, 2);
    let fine = beam_tip(10, 4, 4);
    let err_c = (coarse - expect).abs() / expect.abs();
    let err_f = (fine - expect).abs() / expect.abs();
    println!("Hex8 悬臂：粗网格误差 {err_c:.1}%，细网格误差 {err_f:.1}%");
    assert!(
        err_f < err_c,
        "加密后误差应下降：粗 {err_c:.3} vs 细 {err_f:.3}"
    );
    assert!(err_f < 0.35, "细网格误差 {err_f:.3} 过大");
}
