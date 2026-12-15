//! **梯形 / 三角形分布荷载**的解析对拍（`Frame2D` / `Frame3D`）。
//!
//! 符号与约定（与内核 `f_int = K·u − f_equiv` 同号）：
//!
//! * 局部 y 方向集度 `q(s) = q1 + (q2 − q1)·s/L`，`s` 从节点 1（`s=0`）到
//!   节点 2（`s=L`），**沿局部 +y**；向下压水平梁取负值。
//! * 一致节点荷载（Hermite 闭式，见 `frame3d` 模块文档）：
//!
//!   ```text
//!     f_v1 = L(7q1 + 3q2)/20        f_θ1 = +L²(3q1 + 2q2)/60
//!     f_v2 = L(3q1 + 7q2)/20        f_θ2 = −L²(2q1 + 3q2)/60
//!   ```
//!
//! * 端力分量（2D）`[u1, v1, θ1, u2, v2, θ2]`：`M_R = +local[5]`、
//!   `M_L = −local[2]`（下缘受拉为正，与 `tests/element_forces.rs` 同口径）。
//!
//! 解析参照值（独立推导，写进各测试注释）：
//!
//! * 三角形简支梁 `q(0)=0, q(L)=q0`：反力 `q0L/6`（小端）、`q0L/3`（大端），
//!   跨中弯矩 `q0L²/16`，跨中挠度 `5q0L⁴/(768EI)`；
//! * 梯形固支梁：力法固端弯矩 `M_A = −L²(3q1+2q2)/60`、
//!   `M_B = −L²(2q1+3q2)/60`（q 向下为正）。

use fem_core::analysis::{solve_linear, ElementForces, LinearResult, Loads};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;

const E: f64 = 200e9;
const A: f64 = 0.012;
const I2D: f64 = 1.2e-3;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_abs(actual: f64, tol: f64, what: &str) {
    assert!(
        actual.abs() < tol,
        "{what}: 实际 {actual:.12e}，|·| 应 < {tol:.1e}"
    );
}

/// `to_bits` 级逐位比较（含 -0.0 与 NaN 的位模式）。
fn assert_bit_eq(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 长度不同");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: 第 {i} 项不同（{x:.17e} vs {y:.17e}）"
        );
    }
}

fn local_of(r: &LinearResult, id: u32) -> Vec<f64> {
    r.element_forces
        .iter()
        .find(|e: &&ElementForces| e.element_id == id)
        .unwrap_or_else(|| panic!("element {id} 缺端力"))
        .local
        .clone()
}

/// 用模型上下文调用 `equivalent_nodal_loads`（零位移）。
fn eq_loads(model: &Model, el: &dyn Element) -> Vec<f64> {
    let coords = model.element_coords(el).unwrap();
    let dofs = model.element_dof_indices(el).unwrap();
    let u = vec![0.0; model.n_dofs()];
    let c = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    el.equivalent_nodal_loads(&c).unwrap()
}

/// 水平简支梁（2 单元，外端铰接、中节点固结），返回 (模型, 反力...)
fn simply_supported_2d(l: f64, q1: f64, q2: f64) -> Model {
    // 每半跨的线性集度：左半 [q1, qm]、右半 [qm, q2]，qm 为跨中集度
    let qm = 0.5 * (q1 + q2);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I2D)
                .with_releases(Releases2D::hinge(), Releases2D::fixed())
                .with_trap(q1, qm),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I2D)
                .with_releases(Releases2D::fixed(), Releases2D::hinge())
                .with_trap(qm, q2),
        ))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    model.fix(3, &[0, 1]).unwrap();
    model
}

// ---------------------------------------------------------------------------
// 1) 梯形闭式 vs 数值积分（4 点 Gauss-Legendre）—— 独立核对闭式本身
//    4 点 Gauss 对次数 ≤ 7 的多项式精确；q·N_i 次数 ≤ 4，故误差应在舍入级。
// ---------------------------------------------------------------------------
fn hermite_shapes(xi: f64, l: f64) -> [f64; 4] {
    let xi2 = xi * xi;
    let xi3 = xi2 * xi;
    [
        1.0 - 3.0 * xi2 + 2.0 * xi3,
        l * (xi - 2.0 * xi2 + xi3),
        3.0 * xi2 - 2.0 * xi3,
        l * (-xi2 + xi3),
    ]
}

/// 数值积分 `∫₀^L q(s)·N_i(s) ds`，返回 `(f_v1, f_θ1, f_v2, f_θ2)`。
fn hermite_trap_numeric(q1: f64, q2: f64, l: f64) -> [f64; 4] {
    // 4 点 Gauss-Legendre 节点/权重（标准表值），映射到 [0, 1]
    let nodes = [
        0.06943184420297371,
        0.33000947820757187,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_3,
    ];
    let weights = [
        0.17392742256872693,
        0.32607257743127307,
        0.32607257743127307,
        0.17392742256872693,
    ];
    let mut out = [0.0; 4];
    for (xi, w) in nodes.iter().zip(weights.iter()) {
        let q = q1 + (q2 - q1) * xi;
        let n = hermite_shapes(*xi, l);
        for i in 0..4 {
            out[i] += w * q * n[i] * l; // ds = L·dξ
        }
    }
    out
}

#[test]
fn trapezoid_closed_form_matches_numerical_integration() {
    // 用等效节点荷载（零位移）反推闭式：水平梁局部 = 全局
    let l = 7.3;
    let (q1, q2) = (12_345.678_9, -9_876.543_21);
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], E, 0.3, A, 1e-3, 1e-3, 1e-4).with_trap_y(q1, q2),
        ))
        .unwrap();
    let f = eq_loads(&model, &*model.elements[0]);
    let num = hermite_trap_numeric(q1, q2, l);
    // SAP2000 +X 水平梁：v = +Z, w = -Y ⇒ 局部 v 块 [1,5,7,11] 映射到全局 [2, -4, 8, -10]
    let exp_y = [(2usize, num[0]), (4, -num[1]), (8, num[2]), (10, -num[3])];
    for &(k, want) in &exp_y {
        assert_rel(f[k], want, 1e-12, &format!("梯形闭式 f[{k}] vs 数值积分"));
    }
    // 其余分量为 0
    for (i, v) in f.iter().enumerate() {
        if ![2usize, 4, 8, 10].contains(&i) {
            assert_abs(*v, 1e-9, &format!("无荷载分量 f[{i}]"));
        }
    }

    // 局部 w 向（-Y）：f_local=[w:2, ry:-4, w2:8, ry2:-10] 转回全局 [Y:-1, rz:-5, Y2:-7, rz2:-11]
    model.elements.clear(); // 重新加一个只有 z(w) 向荷载的单元
    model
        .add_element(Box::new(
            Frame3D::new(2, [1, 2], E, 0.3, A, 1e-3, 1e-3, 1e-4).with_trap_z(q1, q2),
        ))
        .unwrap();
    let fz = eq_loads(&model, &*model.elements[0]);
    assert_rel(fz[1], -num[0], 1e-12, "w 向 f_Y1 = -f_w1");
    assert_rel(fz[5], -num[1], 1e-12, "w 向 f_rz1 = -f_θ1");
    assert_rel(fz[7], -num[2], 1e-12, "w 向 f_Y2 = -f_w2");
    assert_rel(fz[11], -num[3], 1e-12, "w 向 f_rz2 = -f_θ2");
}

// ---------------------------------------------------------------------------
// 2) 均布退化：q1 == q2 时与 udl 路径**逐位一致**（to_bits）
// ---------------------------------------------------------------------------
#[test]
fn uniform_degenerates_to_udl_bitwise_2d() {
    let l = 6.25;
    let q = -1234.5678_f64;
    let build = |trap: bool| {
        let el = if trap {
            Frame2D::new(1, [1, 2], E, A, I2D).with_trap(q, q)
        } else {
            Frame2D::new(1, [1, 2], E, A, I2D).with_udl(q)
        };
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(el)).unwrap();
        m
    };
    let (mt, mu) = (build(true), build(false));
    assert_bit_eq(
        &eq_loads(&mt, &*mt.elements[0]),
        &eq_loads(&mu, &*mu.elements[0]),
        "2D 均布退化：equivalent_nodal_loads",
    );

    // 完整求解（悬臂）也要逐位一致
    let solve = |mut m: Model| {
        m.fix(1, &[0, 1, 2]).unwrap();
        solve_linear(&m, &Loads::new()).unwrap()
    };
    let (rt, ru) = (solve(mt), solve(mu));
    assert_bit_eq(&rt.displacements, &ru.displacements, "2D 均布退化：位移");
    assert_bit_eq(&rt.reactions, &ru.reactions, "2D 均布退化：反力");
    assert_bit_eq(&local_of(&rt, 1), &local_of(&ru, 1), "2D 均布退化：端力");
}

#[test]
fn uniform_degenerates_to_udl_bitwise_3d() {
    let l = 6.25;
    let (qy, qz) = (1234.5678_f64, -987.6543_f64);
    let build = |trap: bool| {
        let el = if trap {
            Frame3D::new(1, [1, 2], E, 0.3, A, 1.2e-3, 1.3e-3, 1.1e-4)
                .with_trap_y(qy, qy)
                .with_trap_z(qz, qz)
        } else {
            Frame3D::new(1, [1, 2], E, 0.3, A, 1.2e-3, 1.3e-3, 1.1e-4).with_udl(qy, qz)
        };
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(el)).unwrap();
        m
    };
    let (mt, mu) = (build(true), build(false));
    assert_bit_eq(
        &eq_loads(&mt, &*mt.elements[0]),
        &eq_loads(&mu, &*mu.elements[0]),
        "3D 均布退化：equivalent_nodal_loads",
    );

    let solve = |mut m: Model| {
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        solve_linear(&m, &Loads::new()).unwrap()
    };
    let (rt, ru) = (solve(mt), solve(mu));
    assert_bit_eq(&rt.displacements, &ru.displacements, "3D 均布退化：位移");
    assert_bit_eq(&rt.reactions, &ru.reactions, "3D 均布退化：反力");
    assert_bit_eq(&local_of(&rt, 1), &local_of(&ru, 1), "3D 均布退化：端力");
}

// ---------------------------------------------------------------------------
// 3) 三角形荷载简支梁（2 单元）vs 解析解
//    q(0)=0、q(L)=q0 向下。反力（静力）：R1 = q0L/6、R2 = q0L/3。
//    弯矩：M(x) = (q0/(6L))·x·(L²−x²) ⇒ M(L/2) = q0L²/16。
//    挠度（积分 EIv''=M，v(0)=v(L)=0）：
//      v(x) = q0/(6L EI)[L²x³/6 − x⁵/20] − 7q0L³x/(360EI)
//      v(L/2) = −5q0L⁴/(768EI)。
// ---------------------------------------------------------------------------
#[test]
fn triangular_simply_supported_matches_analytic() {
    let (l, q0) = (10.0, 10.0e3);
    let model = simply_supported_2d(l, 0.0, -q0);
    let r = solve_linear(&model, &Loads::new()).unwrap();

    // 反力 1:2
    assert_rel(
        r.reactions[1],
        q0 * l / 6.0,
        1e-10,
        "三角形简支梁 A 反力 q0L/6",
    );
    assert_rel(
        r.reactions[7],
        q0 * l / 3.0,
        1e-10,
        "三角形简支梁 B 反力 q0L/3",
    );
    assert_rel(
        r.reactions[1] + r.reactions[7],
        q0 * l / 2.0,
        1e-12,
        "三角形简支梁总反力 = 总荷载",
    );

    // 跨中挠度（节点 2 的 v 自由度 = 全局索引 4）
    let v_mid = -5.0 * q0 * l.powi(4) / (768.0 * E * I2D);
    assert_rel(
        r.displacements[4],
        v_mid,
        1e-9,
        "三角形简支梁跨中挠度 5q0L⁴/768EI",
    );

    // 跨中弯矩：单元 1 右端 M_R = +local[5]；单元 2 左端 M_L = −local[2]
    let f1 = local_of(&r, 1);
    let f2 = local_of(&r, 2);
    assert_rel(f1[5], q0 * l * l / 16.0, 1e-10, "跨中弯矩 M_R = q0L²/16");
    assert_rel(-f2[2], q0 * l * l / 16.0, 1e-10, "跨中弯矩 M_L = q0L²/16");
    // 两支座端剪力 = 反力
    assert_rel(f1[1], q0 * l / 6.0, 1e-10, "A 端剪力端力");
    assert_rel(f2[4], q0 * l / 3.0, 1e-10, "B 端剪力端力");
    // 铰端弯矩为 0
    assert_abs(f1[2], 1e-6, "A 铰端弯矩");
    assert_abs(f2[5], 1e-6, "B 铰端弯矩");
}

// ---------------------------------------------------------------------------
// 4) 梯形荷载固支梁（2 单元）vs 力法固端弯矩
//
//    力法（去掉两端转动约束，用单位弯矩的虚功；q(x) 向下为正）：
//      M_A = −∫₀^L q(x)·x(L−x)²/L² dx = −L²(3q1+2q2)/60
//      M_B = −∫₀^L q(x)·x²(L−x)/L² dx = −L²(2q1+3q2)/60
//    推导 ∫₀¹ ξ(1−ξ)² dξ = 1/12、∫₀¹ ξ²(1−ξ)² dξ = 1/30、
//         ∫₀¹ ξ²(1−ξ) dξ = 1/12、∫₀¹ ξ³(1−ξ) dξ = 1/20。
//    端力约定：local[2] = −M_A（即 +L²(3q1+2q2)/60），
//              local[5] = M_B（即 −L²(2q1+3q2)/60）。
// ---------------------------------------------------------------------------
#[test]
fn trapezoid_fixed_end_moments_match_force_method() {
    let l = 7.3;
    let (qa, qb) = (12.0e3, 5.0e3); // 向下为正的集度幅值
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    let qm = 0.5 * (qa + qb);
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I2D).with_trap(-qa, -qm),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I2D).with_trap(-qm, -qb),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1, 2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let f1 = local_of(&r, 1);
    let f2 = local_of(&r, 2);

    let m_a = l * l * (3.0 * qa + 2.0 * qb) / 60.0;
    let m_b = l * l * (2.0 * qa + 3.0 * qb) / 60.0;
    assert_rel(f1[2], m_a, 1e-10, "A 端固端弯矩 local[2] = +L²(3q1+2q2)/60");
    assert_rel(
        f2[5],
        -m_b,
        1e-10,
        "B 端固端弯矩 local[5] = −L²(2q1+3q2)/60",
    );
    // 两端反力之和 = 总荷载
    assert_rel(
        f1[1] + f2[4],
        l * (qa + qb) / 2.0,
        1e-12,
        "固支梁总反力 = L(q1+q2)/2",
    );
    // 关于反力分配：固定端剪力 3:7（三角形）/ 7:3 等由一致荷载给出
    assert_rel(
        f1[1],
        l * (7.0 * qa + 3.0 * qb) / 20.0,
        1e-12,
        "A 端固端剪力",
    );
    assert_rel(
        f2[4],
        l * (3.0 * qa + 7.0 * qb) / 20.0,
        1e-12,
        "B 端固端剪力",
    );
}

// ---------------------------------------------------------------------------
// 5) 端力 = 荷载总量；跨中节点平衡
//    用两端反力之和核对总荷载；用跨中节点两侧端力之和核对节点平衡
//    （水平梁局部 = 全局；跨中无集中外荷载，故 f1[4] + f2[1] = 0）。
// ---------------------------------------------------------------------------
#[test]
fn end_forces_sum_to_total_load_and_node_equilibrium() {
    let l = 8.0;
    let (a, b) = (30.0e3, 4.0e3); // 向下为正
    let model = simply_supported_2d(l, -a, -b);
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let f1 = local_of(&r, 1);
    let f2 = local_of(&r, 2);

    // Σ 支座端竖向端力 = L(q1+q2)/2
    let total = l * (a + b) / 2.0;
    assert_rel(f1[1] + f2[4], total, 1e-12, "Σ 端力 = L(q1+q2)/2");
    assert_rel(
        r.reactions[1] + r.reactions[7],
        total,
        1e-12,
        "Σ 支座反力 = L(q1+q2)/2",
    );

    // 跨中节点平衡（无集中荷载）：两侧竖向端力之和为 0
    let node_residual = f1[4] + f2[1];
    let scale = total.max(1.0);
    assert!(
        node_residual.abs() / scale < 1e-9,
        "跨中节点竖向平衡残差 {node_residual:.6e}（相对 {:.3e}）应 < 1e-9",
        node_residual.abs() / scale
    );
    // 跨中弯矩连续
    assert_rel(-f2[2], f1[5], 1e-10, "跨中弯矩连续 M_L = M_R");
}

// ---------------------------------------------------------------------------
// 6) 2D / 3D 一致：同一算例（水平悬臂 + 梯形 y 向荷载），
//    Frame3D 取 Euler–Bernoulli（as = ∞）与 Frame2D（默认 Euler）对拍。
// ---------------------------------------------------------------------------
#[test]
fn frame2d_frame3d_agree_for_trapezoid() {
    let l = 6.0;
    let (q1, q2) = (-4.0e3, -11.0e3); // 向下为负

    let mut m2 = Model::new(3);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [l, 0.0, 0.0]).unwrap();
    m2.add_element(Box::new(
        Frame2D::new(1, [1, 2], E, A, I2D).with_trap(q1, q2),
    ))
    .unwrap();
    m2.fix(1, &[0, 1, 2]).unwrap();
    let r2 = solve_linear(&m2, &Loads::new()).unwrap();

    let mut m3 = Model::new(6);
    m3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m3.add_node(2, [l, 0.0, 0.0]).unwrap();
    m3.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, 0.3, A, I2D, I2D, 1e-4)
            .with_euler_bernoulli()
            .with_trap_y(q1, q2),
    ))
    .unwrap();
    m3.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let r3 = solve_linear(&m3, &Loads::new()).unwrap();

    // SAP2000 +X 3D 单元：v = +Z, w = -Y ⇒ 2D (v2, rz2) 对应 3D 全局 (uz2=8, -ry2=-10)
    assert_rel(
        r2.displacements[4],
        r3.displacements[8],
        1e-10,
        "2D/3D 端部挠度",
    );
    assert_rel(
        r2.displacements[5],
        -r3.displacements[10],
        1e-10,
        "2D/3D 端部转角",
    );
    // 反力：2D (V, M) = 1,2；3D 全局 (Rz, -Ry) = 2, -4
    assert_rel(r2.reactions[1], r3.reactions[2], 1e-10, "2D/3D 支座剪力");
    assert_rel(r2.reactions[2], -r3.reactions[4], 1e-10, "2D/3D 支座弯矩");
    // 端力：[v1, θ1, v2, θ2] → 3D [1, 5, 7, 11]
    let f2 = local_of(&r2, 1);
    let f3 = local_of(&r3, 1);
    assert_rel(f2[1], f3[1], 1e-10, "2D/3D 端力 v1");
    assert_rel(f2[2], f3[5], 1e-10, "2D/3D 端力 θ1");
    assert_rel(f2[4], f3[7], 1e-10, "2D/3D 端力 v2");
    assert_rel(f2[5], f3[11], 1e-10, "2D/3D 端力 θ2");
}
