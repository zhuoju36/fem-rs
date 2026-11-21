//! **自重一致节点荷载**的解析解对拍。
//!
//! 历史缺陷：`Frame3D::self_weight` / `Frame2D::self_weight` 曾把自重**半半集中**
//! 到两端节点（每端 `w·L/2`，无端弯矩）。它的问题不是"有没有分配重量"，而是
//! **少了端弯矩项**：
//!
//! * 节点位移：对 Euler–Bernoulli 梁，`n` 个单元的半半集中给出的是"只在节点受力"
//!   的离散解 —— 简支梁跨中挠度按 `1 − ~1/n²` 偏小；固定端弯矩按 `1 − 1/n²`
//!   偏小（`n = 2/4/8` 分别只剩 75%/93.75%/98.44%），**粗网格上偏不安全**；
//! * 一致节点荷载（Hermite 形函数积分）在同一套公式里补上 `±w·L²/12` 端弯矩，
//!   节点位移与端力对均布荷载而言是**精确**的（与网格无关）。
//!
//! 数值口径见本文件各测试：相对误差一律 `< 1e-10`（端力/反力），位移同量级。
//!
//! 符号约定与 `analysis::ElementForces` 全同（局部端力 = 节点作用在单元上的力）：
//!
//! * 2D 局部 6 元组 `[N1, V1, M1, N2, V2, M2]`；
//! * 3D 局部 12 元组 `[u,v,w,rx,ry,rz, u,v,w,rx,ry,rz]`，竖向自重绕 y 弯曲，
//!   弯矩在 `ry`（索引 4/10）。

use fem_core::analysis::{solve_linear_with, Loads};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::model::Model;

const E: f64 = 200e9;
const A: f64 = 0.01;
const I2D: f64 = 1e-3;
const IY: f64 = 1e-3;
const IZ: f64 = 2e-3;
const J: f64 = 1e-4;
const NU: f64 = 0.3;
const RHO: f64 = 2500.0;
const GRAV: f64 = 9.81;
const L: f64 = 10.0;
/// 矩形截面剪切修正系数 `κ = 5/6`
const KAPPA: f64 = 5.0 / 6.0;

/// 单位长度自重（力/长度）。
fn w() -> f64 {
    RHO * A * GRAV
}

/// 各向同性剪切模量。
fn g_mod() -> f64 {
    E / (2.0 * (1.0 + NU))
}

fn assert_rel(actual: f64, expected: f64, what: &str) {
    let rel = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        rel < 1e-10,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {rel:.3e} > 1e-10"
    );
}

fn assert_abs(actual: f64, tol: f64, what: &str) {
    assert!(
        actual.abs() <= tol,
        "{what}: 实际 {actual:.3e}，应 ≈ 0（容差 {tol:.1e}）"
    );
}

/// 2D 水平梁：`n` 个单元、等长，均带材料密度（自重沿全局 −y）。
fn beam2d(n: usize) -> Model {
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], E, A, I2D).with_density(RHO),
        ))
        .unwrap();
    }
    m
}

/// 3D 水平梁：`n` 个单元、等长，自重沿全局 −z，绕 y 弯曲用 `IY`。
fn beam3d(n: usize) -> Model {
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                NU,
                A,
                IY,
                IZ,
                J,
            )
            .with_density(RHO),
        ))
        .unwrap();
    }
    m
}

// ---------------------------------------------------------------------------
// 1. 两端固支梁（2D）：根部弯矩 `wL²/12`、端剪力 `wL/2`，与网格无关
// ---------------------------------------------------------------------------

#[test]
fn frame2d_fixed_fixed_self_weight_is_mesh_independent() {
    for n in [2usize, 4, 8] {
        let mut m = beam2d(n);
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(n as u32 + 1, &[0, 1, 2]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        // 反力（= 支座对结构的作用力）
        assert_rel(
            r.reactions[2],
            w() * L * L / 12.0,
            &format!("n={n} 左端反力弯矩"),
        );
        assert_rel(
            r.reactions[1],
            w() * L / 2.0,
            &format!("n={n} 左端反力剪力"),
        );
        assert_rel(
            r.reactions[n * 3 + 2],
            -w() * L * L / 12.0,
            &format!("n={n} 右端反力弯矩"),
        );

        // 端力导出（= 节点作用在单元上的力/力矩）
        let f = &r.element_forces[0].local;
        assert_rel(f[2], w() * L * L / 12.0, &format!("n={n} 根部弯矩端力"));
        assert_rel(f[1], w() * L / 2.0, &format!("n={n} 根部剪力端力"));
        assert_abs(f[0], 1e-9 * w() * L, &format!("n={n} 根部轴力端力"));
        let f_last = &r.element_forces[n - 1].local;
        assert_rel(
            f_last[5],
            -w() * L * L / 12.0,
            &format!("n={n} 右端弯矩端力"),
        );

        // 自由节点处"相邻单元端力之和 = 外荷载"：自重是分布荷载，
        // 内部节点净外荷载为 0 ⇒ 端力之和必须为 0（弯矩连续、剪力连续）。
        for k in 0..(n - 1) {
            let fl = &r.element_forces[k].local;
            let fr = &r.element_forces[k + 1].local;
            assert_abs(
                fl[5] + fr[2],
                1e-6 * w() * L * L,
                &format!("n={n} 节点{} 弯矩和", k + 2),
            );
            assert_abs(
                fl[4] + fr[1],
                1e-6 * w() * L,
                &format!("n={n} 节点{} 剪力和", k + 2),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 两端固支梁（3D，默认 Timoshenko）：绕 y 根部弯矩 `wL²/12`、端剪力 `wL/2`
// ---------------------------------------------------------------------------

#[test]
fn frame3d_fixed_fixed_self_weight_is_mesh_independent() {
    for n in [2usize, 4, 8] {
        let mut m = beam3d(n);
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(n as u32 + 1, &[0, 1, 2, 3, 4, 5]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        // 竖向（−z）荷载在局部 ry 上产生负号（`ry` 与 `w` 右手系约定）
        assert_rel(
            r.reactions[4],
            -w() * L * L / 12.0,
            &format!("n={n} 左端反力 My"),
        );
        assert_rel(r.reactions[2], w() * L / 2.0, &format!("n={n} 左端反力 Fz"));

        let f = &r.element_forces[0].local;
        assert_rel(f[4], -w() * L * L / 12.0, &format!("n={n} 根部 My 端力"));
        assert_rel(f[2], w() * L / 2.0, &format!("n={n} 根部 Fz 端力"));
        assert_abs(f[0], 1e-9 * w() * L, &format!("n={n} 根部轴力"));
        // 竖向荷载只产生绕 y 的弯曲：绕 z 的转角端力应为 0
        assert_abs(
            f[5],
            1e-9 * w() * L * L,
            &format!("n={n} 根部 rz 端力应为 0"),
        );
        assert_abs(
            f[11],
            1e-9 * w() * L * L,
            &format!("n={n} 远端 rz 端力应为 0"),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. 悬臂梁（2D）：根部弯矩 `wL²/2`、剪力 `wL`，与网格无关；挠度对解析解
// ---------------------------------------------------------------------------

#[test]
fn frame2d_cantilever_self_weight_root_actions_and_tip_deflection() {
    // Euler–Bernoulli：v_tip = wL⁴/(8EI)
    for n in [1usize, 2, 4, 8] {
        let mut m = beam2d(n);
        m.fix(1, &[0, 1, 2]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        assert_rel(
            r.reactions[2],
            w() * L * L / 2.0,
            &format!("n={n} 根部反力弯矩"),
        );
        assert_rel(r.reactions[1], w() * L, &format!("n={n} 根部反力剪力"));
        let f = &r.element_forces[0].local;
        assert_rel(f[2], w() * L * L / 2.0, &format!("n={n} 根部弯矩端力"));
        assert_rel(f[1], w() * L, &format!("n={n} 根部剪力端力"));
        assert_abs(f[0], 1e-9 * w() * L, &format!("n={n} 根部轴力端力"));

        let tip = n * 3 + 1;
        let defl = -r.displacements[tip];
        assert_rel(
            defl,
            w() * L.powi(4) / (8.0 * E * I2D),
            &format!("n={n} 悬臂端挠度"),
        );
    }

    // Timoshenko：v_tip = wL⁴/(8EI) + wL²/(2·κGA)
    for n in [1usize, 2, 4, 8] {
        let g = g_mod();
        let as_ = KAPPA * A;
        let mut m = Model::new(3);
        for k in 0..=n {
            m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            m.add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], E, A, I2D)
                    .with_shear(g, as_)
                    .with_density(RHO),
            ))
            .unwrap();
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();
        let tip = n * 3 + 1;
        let defl = -r.displacements[tip];
        let expected = w() * L.powi(4) / (8.0 * E * I2D) + w() * L * L / (2.0 * g * as_);
        assert_rel(defl, expected, &format!("n={n} Timoshenko 悬臂端挠度"));
        // 静定结构：剪切变形不改变根部反力
        assert_rel(
            r.reactions[2],
            w() * L * L / 2.0,
            &format!("n={n} Timoshenko 根部弯矩"),
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 悬臂梁（3D）：Euler–Bernoulli 与 Timoshenko 两条路径都对
// ---------------------------------------------------------------------------

#[test]
fn frame3d_cantilever_self_weight_both_shear_paths() {
    let as_ = KAPPA * A;
    let g = g_mod();

    for n in [1usize, 2, 4, 8] {
        // ── 默认：Timoshenko ──
        let mut m = beam3d(n);
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();
        assert_rel(
            r.reactions[4],
            -w() * L * L / 2.0,
            &format!("n={n} Timo 根部 My"),
        );
        assert_rel(r.reactions[2], w() * L, &format!("n={n} Timo 根部 Fz"));
        let f = &r.element_forces[0].local;
        assert_rel(f[4], -w() * L * L / 2.0, &format!("n={n} Timo 弯矩端力"));
        assert_rel(f[2], w() * L, &format!("n={n} Timo 剪力端力"));
        let tip = n * 6 + 2;
        let defl = -r.displacements[tip];
        let expected = w() * L.powi(4) / (8.0 * E * IY) + w() * L * L / (2.0 * g * as_);
        assert_rel(defl, expected, &format!("n={n} Timoshenko 悬臂端挠度"));

        // ── 对拍开关：A_s = ∞ ⇒ Euler–Bernoulli ──
        let mut me = Model::new(6);
        for k in 0..=n {
            me.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            me.add_element(Box::new(
                Frame3D::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    E,
                    NU,
                    A,
                    IY,
                    IZ,
                    J,
                )
                .with_euler_bernoulli()
                .with_density(RHO),
            ))
            .unwrap();
        }
        me.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        let re = solve_linear_with(&me, &Loads::new(), GRAV).unwrap();
        assert_rel(
            re.reactions[4],
            -w() * L * L / 2.0,
            &format!("n={n} Euler 根部 My"),
        );
        let defl_e = -re.displacements[tip];
        assert_rel(
            defl_e,
            w() * L.powi(4) / (8.0 * E * IY),
            &format!("n={n} Euler 悬臂端挠度"),
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 简支梁（2D）：跨中弯矩 `wL²/8`、端剪力 `wL/2`、跨中挠度 `5wL⁴/384EI`
// ---------------------------------------------------------------------------

#[test]
fn frame2d_simply_supported_self_weight_midspan() {
    for n in [2usize, 4, 8] {
        let mut m = beam2d(n);
        // 简支：两端平动约束、转动自由
        m.fix(1, &[0, 1]).unwrap();
        m.fix(n as u32 + 1, &[0, 1]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        assert_rel(r.reactions[1], w() * L / 2.0, &format!("n={n} 左支座反力"));
        assert_rel(
            r.reactions[n * 3 + 1],
            w() * L / 2.0,
            &format!("n={n} 右支座反力"),
        );
        assert_abs(
            r.reactions[0],
            1e-9 * w() * L,
            &format!("n={n} 左支座水平反力"),
        );

        let mid = n / 2;
        let f_mid = &r.element_forces[mid - 1].local;
        // 跨中弯矩（单元1 右端 = local[5]）：+wL²/8（下缘受拉）
        assert_rel(f_mid[5], w() * L * L / 8.0, &format!("n={n} 跨中弯矩端力"));
        assert_abs(f_mid[4], 1e-6 * w() * L, &format!("n={n} 跨中剪力端力"));

        let defl = -r.displacements[mid * 3 + 1];
        let expected = 5.0 * w() * L.powi(4) / (384.0 * E * I2D);
        assert_rel(defl, expected, &format!("n={n} 跨中挠度"));
    }
}

// ---------------------------------------------------------------------------
// 6. 简支梁（3D，Timoshenko）：跨中弯矩 `wL²/8`，挠度 = 弯曲 + 剪切
// ---------------------------------------------------------------------------

#[test]
fn frame3d_simply_supported_self_weight_midspan() {
    let g = g_mod();
    let as_ = KAPPA * A;
    for n in [2usize, 4, 8] {
        let mut m = beam3d(n);
        // 简支：平动约束；一端加扭转约束（否则梁可绕自身轴刚体转动）
        m.fix(1, &[0, 1, 2, 3]).unwrap();
        m.fix(n as u32 + 1, &[0, 1, 2]).unwrap();
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        assert_rel(r.reactions[2], w() * L / 2.0, &format!("n={n} 左支座 Rz"));
        assert_rel(
            r.reactions[n * 6 + 2],
            w() * L / 2.0,
            &format!("n={n} 右支座 Rz"),
        );

        let mid = n / 2;
        let f_mid = &r.element_forces[mid - 1].local;
        // 跨中弯矩（单元1 右端 ry = local[10]）：−wL²/8（3D 的 ry 符号约定）
        assert_rel(
            f_mid[10],
            -w() * L * L / 8.0,
            &format!("n={n} 跨中 My 端力"),
        );

        let defl = -r.displacements[mid * 6 + 2];
        let expected = 5.0 * w() * L.powi(4) / (384.0 * E * IY) + w() * L * L / (8.0 * g * as_);
        assert_rel(defl, expected, &format!("n={n} 跨中挠度（弯曲 + 剪切）"));
    }
}

// ---------------------------------------------------------------------------
// 7. 轴向自重（投影）：竖柱只有轴向分量 —— 轴力 `wL`、轴向压缩 `wL²/(2EA)`
// ---------------------------------------------------------------------------

#[test]
fn vertical_column_self_weight_is_axial() {
    // 2D：竖柱沿 +y，重力沿 −y ⇒ 局部 x 分量，无弯曲
    for n in [1usize, 2, 4] {
        let mut m = Model::new(3);
        for k in 0..=n {
            m.add_node(k as u32 + 1, [0.0, k as f64 * L / n as f64, 0.0])
                .unwrap();
        }
        for k in 0..n {
            m.add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], E, A, I2D)
                    .with_density(RHO),
            ))
            .unwrap();
        }
        m.fix(1, &[0, 1]).unwrap();
        m.fix(n as u32 + 1, &[0]).unwrap(); // 顶端仅约束水平
        let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

        // 顶部竖向位移 = 轴压 wL²/(2EA)（自重等效为两端 wL/2）
        let top = n * 3 + 1;
        let comp = -r.displacements[top];
        assert_rel(
            comp,
            w() * L * L / (2.0 * E * A),
            &format!("n={n} 柱顶压缩量"),
        );
        // 柱底轴力 = 总重；弯曲反力恒为 0（自重纯轴向）
        assert_rel(r.reactions[1], w() * L, &format!("n={n} 柱底反力"));
        assert_abs(
            r.reactions[2],
            1e-9 * w() * L * L,
            &format!("n={n} 柱底弯矩反力"),
        );
        for ef in &r.element_forces {
            assert_abs(ef.local[2], 1e-6 * w() * L * L, &format!("n={n} 柱端弯矩"));
            assert_abs(ef.local[4], 1e-6 * w() * L, &format!("n={n} 柱端剪力"));
        }
    }

    // 3D：竖柱沿 +z，重力沿 −z（同样是局部 x 分量）
    let n = 4;
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [0.0, 0.0, k as f64 * L / n as f64])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                NU,
                A,
                IY,
                IZ,
                J,
            )
            .with_density(RHO),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();
    let top = n * 6 + 2;
    let comp = -r.displacements[top];
    assert_rel(comp, w() * L * L / (2.0 * E * A), "3D 柱顶压缩量");
    assert_rel(r.reactions[2], w() * L, "3D 柱底反力");
    assert_abs(r.reactions[4], 1e-9 * w() * L * L, "3D 柱底 My");
}

// ---------------------------------------------------------------------------
// 8. 端部释放：自重一致荷载同样静力凝聚，总反力 = 总自重、释放端弯矩 = 0
// ---------------------------------------------------------------------------

#[test]
fn self_weight_with_end_releases_preserves_total_weight() {
    let n = 4usize;
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let mut el =
            Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], E, A, I2D).with_density(RHO);
        if k == 0 {
            el = el.with_releases(Releases2D::hinge(), Releases2D::fixed());
        } else if k == n - 1 {
            el = el.with_releases(Releases2D::fixed(), Releases2D::hinge());
        }
        m.add_element(Box::new(el)).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(n as u32 + 1, &[0, 1]).unwrap();
    let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

    let total = RHO * A * L * GRAV;
    let sum_ry = r.reactions[1] + r.reactions[n * 3 + 1];
    assert_rel(sum_ry, total, "总反力 = 总自重");
    assert_abs(
        r.element_forces[0].local[2],
        1e-6 * w() * L * L,
        "左释放端弯矩",
    );
    assert_abs(
        r.element_forces[n - 1].local[5],
        1e-6 * w() * L * L,
        "右释放端弯矩",
    );
    let mid = n / 2;
    assert_rel(
        r.element_forces[mid - 1].local[5],
        w() * L * L / 8.0,
        "释放简支跨中弯矩",
    );
}

// ---------------------------------------------------------------------------
// 9. 斜杆（3D）：自重投影到局部 x/y/z 后总反力仍 = 总自重，无水平残余
// ---------------------------------------------------------------------------

#[test]
fn slanted_3d_member_self_weight_projection_balances() {
    let n = 4usize;
    let (dx, dy, dz) = (3.0f64, 4.0f64, 5.0f64);
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    let mut m = Model::new(6);
    for k in 0..=n {
        let s = k as f64 / n as f64;
        m.add_node(k as u32 + 1, [dx * s, dy * s, dz * s]).unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                NU,
                A,
                IY,
                IZ,
                J,
            )
            .with_density(RHO),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(n as u32 + 1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

    let total = RHO * A * len * GRAV;
    let sum: f64 = (0..=n).map(|k| r.reactions[k * 6 + 2]).sum();
    assert_rel(sum, total, "斜杆 ΣRz = ρALg");
    let sum_x: f64 = (0..=n).map(|k| r.reactions[k * 6]).sum();
    let sum_y: f64 = (0..=n).map(|k| r.reactions[k * 6 + 1]).sum();
    assert_abs(sum_x, 1e-9 * total, "斜杆 ΣRx");
    assert_abs(sum_y, 1e-9 * total, "斜杆 ΣRy");
}

// ---------------------------------------------------------------------------
// 10. 工况隔离：同一模型先算自重、再算无自重，端力不能残留上一工况的自重
// ---------------------------------------------------------------------------

#[test]
fn self_weight_does_not_leak_between_load_cases() {
    let n = 4usize;
    let mut reused = beam3d(n);
    reused.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    reused.fix(n as u32 + 1, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 先算自重工况（把单元内部的"最近一次自重"装满）
    let _ = solve_linear_with(&reused, &Loads::new(), GRAV).unwrap();
    // 再用同一模型算 gravity = 0
    let r_reused = solve_linear_with(&reused, &Loads::new(), 0.0).unwrap();

    // 新建一个从未装过自重的模型作对照
    let mut fresh = beam3d(n);
    fresh.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    fresh.fix(n as u32 + 1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let r_fresh = solve_linear_with(&fresh, &Loads::new(), 0.0).unwrap();

    for (e, (a, b)) in r_reused
        .element_forces
        .iter()
        .zip(r_fresh.element_forces.iter())
        .enumerate()
    {
        assert_eq!(a.local.len(), b.local.len());
        for c in 0..a.local.len() {
            assert_abs(
                a.local[c] - b.local[c],
                1e-12 * w() * L * L,
                &format!("单元{e} 分量{c}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 11. 自重与用户均布荷载叠加：两条"分布荷载"路径必须可组合
//    （`local_equivalent_load` 的 udl 与自重一致荷载各自从 `f_int` 扣一次，不重复）
// ---------------------------------------------------------------------------

#[test]
fn self_weight_composes_with_user_udl() {
    let n = 4usize;
    let q = 10e3_f64;
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], E, A, I2D)
                .with_density(RHO)
                .with_udl(-q),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(n as u32 + 1, &[0, 1]).unwrap();
    let r = solve_linear_with(&m, &Loads::new(), GRAV).unwrap();

    let total = (q + w()) * L;
    assert_rel(
        r.reactions[1] + r.reactions[n * 3 + 1],
        total,
        "udl + 自重：总反力",
    );
    let mid = n / 2;
    assert_rel(
        r.element_forces[mid - 1].local[5],
        (q + w()) * L * L / 8.0,
        "udl + 自重：跨中弯矩",
    );
}
