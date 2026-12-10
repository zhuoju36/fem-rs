//! **结点局部坐标轴**（斜向支座 / 斜向弹簧 / 斜向荷载方向）验收测试。
//!
//! 覆盖：
//!
//! 1. **斜向滚动支座解析解（主判据）**：45° 斜面的滚动支座，`u` / `R` 到机器精度；
//! 2. **木桶校验**：既有模型（约束 + 弹簧 + 荷载）加/不加**单位矩阵**轴，结果逐位相同；
//! 3. **轴线旋转等价性**：构件沿 X + 45° 局部轴 ⟺ 整体旋转 45° + 全局轴；
//! 4. **fail-closed**：模态 / 屈曲 / 瞬态 / 非线性 / 弧长 / 施工阶段 / P-Δ /
//!    影响线 / 移动荷载，凡有局部轴一律 `NOT_IMPLEMENTED`；
//! 5. **非法轴**：非单位、非正交、左手系、非有限值 → `INVALID_MODEL`；
//! 6. **局部弹簧方向**：只有局部 `x'` 弹簧时 `u2 = (−P/2k, −P/2k, 0)`。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::truss::Truss;
use fem_core::influence::{
    solve_influence_lines, solve_moving_envelope, InfluenceRequest, InfluenceResponse,
    MovingLoadRequest,
};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::transient::{solve_transient, TransientOptions};

const C: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// 45° 绕 Z 的右手局部轴：局部 x' 沿 (1,1,0)/√2，y' 沿 (−1,1,0)/√2，z' = z。
fn axes_45() -> [[f64; 3]; 3] {
    [[C, C, 0.0], [-C, C, 0.0], [0.0, 0.0, 1.0]]
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 以 `scale` 为参考的绝对误差（用于期望值可能恰为 0 的旋转等价性比较）。
fn assert_close(actual: f64, expected: f64, tol: f64, scale: f64, what: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale.max(1e-300),
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，绝对误差 {err:.3e} > {tol:.1e}×{scale:.3e}"
    );
}

/// `a` 与 `b` 的每个分量 `to_bits` 必须相同（逐位回归）。
fn assert_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: 长度不同 {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}[{i}]: 逐位不同 {x:?} vs {y:?}"
        );
    }
}

// ==========================================================================
// 1. 主判据：45° 斜向滚动支座的解析解
// ==========================================================================

/// 单根桁架沿 +X，结点 1 全固定，结点 2 是 **45° 斜面的滚动支座**。
///
/// 平衡推导（`k = EA/L`，`x' = (1,1,0)/√2`，约束 `u·x' = 0`）：
///
/// ```text
///   杆轴刚度只沿全局 X：K·u = k·u_x·e_x
///   结点 2 平衡：R = Σf_int − F_applied，R 只能沿约束法向 x'
///     (k·u_x, 0, 0) − (0, −P, 0) = R = λ·x'
///   ⇒ λ/√2 = k·u_x = P  ⇒  λ = √2·P
///   ⇒ u = (P/k, −P/k, 0)，R = (P, P, 0)
/// ```
///
/// ⚠️ 任务书 ⑤-1 写的 `u = (−P/k, +P/k, 0)` 与 `R = (P, P, 0)` 不自洽（若 `u_x < 0`，
/// 杆受压 `K·u = −P·e_x`，则 `R = K·u − F = (−P, P, 0)`，与 `(P,P,0)` 矛盾）。
/// 本节按**平衡推导**断言 `u = (P/k, −P/k, 0)`、`R = (P, P, 0)`（队长已确认）。
#[test]
fn oblique_roller_truss_3d_analytic_45deg() {
    let (e, a, l, p) = (200e9, 0.01, 4.0, 1000.0);
    let k = e * a / l;

    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, axes_45()).unwrap();
    // 滚动支座：约束局部 x'（法向）。再约束局部 z' 以消除出平面刚体位移
    //（z 向无刚度，不影响 xy 平面内的解析解）。
    m.fix(2, &[0, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);
    let r = solve_linear(&m, &loads).unwrap();

    let ux = p / k;
    let uy = -p / k;
    // （实测值见报告：u2 = (2e-6, −2e-6, 0)、R2 = (1000, 1000, 0)）
    assert_rel(r.displacements[3], ux, 1e-12, "u2x = +P/k");
    assert_rel(r.displacements[4], uy, 1e-12, "u2y = −P/k");
    assert!(
        r.displacements[5].abs() < 1e-15 * ux.abs(),
        "u2z 应为 0（局部 z' 被约束），实际 {}",
        r.displacements[5]
    );

    // 约束方向：u·x' = 0（机器精度）
    let dot = C * (r.displacements[3] + r.displacements[4]);
    assert!(dot.abs() < 1e-15 * ux.abs(), "u·x' 应为 0，实际 {dot:.3e}");

    // 反力（全局分量）：结点 2 = (P, P, 0)，结点 1 = (−P, 0, 0)
    assert_rel(r.reactions[3], p, 1e-12, "R2x");
    assert_rel(r.reactions[4], p, 1e-12, "R2y");
    assert!(
        r.reactions[5].abs() < 1e-9 * p,
        "R2z 应为 0，实际 {}",
        r.reactions[5]
    );
    assert_rel(r.reactions[0], -p, 1e-12, "R1x");
    assert!(
        r.reactions[1].abs() < 1e-9 * p,
        "R1y 应为 0，实际 {}",
        r.reactions[1]
    );
    // 整体平衡：ΣR = −ΣF（ΣRx = 0、ΣRy = +P）
    assert!(
        (r.reactions[0] + r.reactions[3]).abs() < 1e-9 * p,
        "ΣRx 应为 0，实际 {}",
        r.reactions[0] + r.reactions[3]
    );
    assert_rel(r.reactions[1] + r.reactions[4], p, 1e-12, "ΣRy = +P");
}

/// 同一判据的**2D** 版本（`ndf = 2`，走 `axes` 左上 2×2 旋转块，而非 3×3）。
#[test]
fn oblique_roller_truss_2d_analytic_45deg() {
    let (e, a, l, p) = (200e9, 0.01, 4.0, 1000.0);
    let k = e * a / l;

    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.set_node_axes(2, axes_45()).unwrap();
    m.fix(2, &[0]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);
    let r = solve_linear(&m, &loads).unwrap();

    assert_rel(r.displacements[2], p / k, 1e-12, "u2x = +P/k");
    assert_rel(r.displacements[3], -p / k, 1e-12, "u2y = −P/k");
    assert_rel(r.reactions[2], p, 1e-12, "R2x");
    assert_rel(r.reactions[3], p, 1e-12, "R2y");
    assert_rel(r.reactions[0], -p, 1e-12, "R1x");
}

// ==========================================================================
// 2. 木桶校验：单位矩阵轴与"不设轴"逐位相同
// ==========================================================================

/// 含**约束 + 弹簧 + 荷载**的 2D 框架模型；`identity_axes = true` 时给两个结点都
/// 设单位矩阵轴（语义上等价于全局）。
fn frame_with_constraint_spring_load(identity_axes: bool) -> Model {
    let (e, a, i, l) = (200e9, 0.01, 1e-4, 4.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_spring(2, 1, 5e5).unwrap();
    if identity_axes {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        m.set_node_axes(1, id).unwrap();
        m.set_node_axes(2, id).unwrap();
    }
    m
}

#[test]
fn identity_axes_are_bitwise_identical_to_no_axes() {
    let mut loads = Loads::new();
    loads.insert((2, 1), -1000.0);

    let m0 = frame_with_constraint_spring_load(false);
    let m1 = frame_with_constraint_spring_load(true);
    assert!(!m0.has_node_axes());
    assert!(
        m1.has_node_axes(),
        "单位轴仍算『设了轴』（非静力入口会拒绝）"
    );

    let r0 = solve_linear(&m0, &loads).unwrap();
    let r1 = solve_linear(&m1, &loads).unwrap();

    assert_bits(&r0.displacements, &r1.displacements, "displacements");
    assert_bits(&r0.reactions, &r1.reactions, "reactions");
    assert_bits(&r0.spring_forces, &r1.spring_forces, "spring_forces");
    assert_bits(&r0.mpc_forces, &r1.mpc_forces, "mpc_forces");
    assert_bits(&r0.mass, &r1.mass, "mass");
    assert_eq!(r0.n_dofs, r1.n_dofs);
    assert_eq!(r0.n_system_dofs, r1.n_system_dofs);
    assert_eq!(r0.element_forces.len(), r1.element_forces.len());
    for (f0, f1) in r0.element_forces.iter().zip(r1.element_forces.iter()) {
        assert_eq!(f0.element_id, f1.element_id);
        assert_bits(&f0.local, &f1.local, "element local end forces");
    }

    // 结果确实非平凡（弹簧 + 框架都有贡献）
    assert!(r0.displacements[4].abs() > 0.0);
    assert!(r0.spring_forces[4].abs() > 0.0);
}

// ==========================================================================
// 3. 轴线旋转等价性：构件沿 X + 45° 轴 ⟺ 整体转 45° + 全局轴
// ==========================================================================

/// 模型 A：构件沿 +X，**两个结点都用同一个 45° 局部轴**（两端都转，才能覆盖
/// `K_ab' = R_a·K_ab·R_bᵀ` 的**双边**旋转块）—— 约束结点 2 的**局部 x'**
/// （斜支座），**局部 y'** 挂弹簧，全局荷载 `(0, −P, 0)`。
///
/// 模型 B：把模型 A **整体绕 Z 旋转**（几何 `x_B = R·x_A`、荷载 `f_B = R·f_A`、
/// 支座/弹簧方向一起转）—— 局部轴恰好变成全局基，于是 `u_B = R·u_A`、
/// `R_B = R·R_A`（`R` 的三行就是 45° 轴）。这证明旋转**同时**作用在刚度、约束、
/// 弹簧、荷载上，而不是"只转了约束没转刚度"。
#[test]
fn rotated_model_equivalence_45deg() {
    let (e, a, i, l, ks, p) = (200e9, 0.01, 1e-4, 4.0, 5e5, 1000.0);
    let ax = axes_45();

    // ---- 模型 A
    let mut ma = Model::new_with_dim(3, 2).unwrap();
    ma.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    ma.add_node(2, [l, 0.0, 0.0]).unwrap();
    ma.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
        .unwrap();
    // 两个结点都用 45° 轴：结点 1 全固定（对所有方向都是固定），但单元刚度块
    // 在**两端**都旋到局部系，覆盖 K_ab' 的双边变换。
    ma.set_node_axes(1, ax).unwrap();
    ma.set_node_axes(2, ax).unwrap();
    ma.fix(1, &[0, 1, 2]).unwrap();
    ma.fix(2, &[0]).unwrap(); // 沿局部 x' 的斜支座
    ma.add_spring(2, 1, ks).unwrap(); // 沿局部 y' 的弹簧
    let mut la = Loads::new();
    la.insert((2, 1), -p);

    // ---- 模型 B：整体旋转（x_B = R·x_A，R = ax 作为物理旋转矩阵）
    let mut mb = Model::new_with_dim(3, 2).unwrap();
    mb.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mb.add_node(2, [C * l, -C * l, 0.0]).unwrap();
    mb.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
        .unwrap();
    mb.fix(1, &[0, 1, 2]).unwrap();
    mb.fix(2, &[0]).unwrap(); // 旋转后斜支座方向变成全局 X
    mb.add_spring(2, 1, ks).unwrap(); // 旋转后弹簧方向变成全局 Y
    let mut lb = Loads::new();
    lb.insert((2, 0), -C * p);
    lb.insert((2, 1), -C * p);

    let ra = solve_linear(&ma, &la).unwrap();
    let rb = solve_linear(&mb, &lb).unwrap();

    // 逐结点把 A 的全局量旋转到 B：R·(u,v,θ) = (c·u+s·v, −s·u+c·v, θ)
    //
    // 期望值可能恰为 0（例如无弯矩时的 θ 反力），所以用"以向量最大分量为尺度"的
    // 绝对误差判据：`|diff| ≤ 1e-9·max|B|`。
    let rot3 = |v: [f64; 3]| [C * v[0] + C * v[1], -C * v[0] + C * v[1], v[2]];
    let u_scale = rb.displacements.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let r_scale = rb.reactions.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for node in 0..2 {
        let ua = [
            ra.displacements[node * 3],
            ra.displacements[node * 3 + 1],
            ra.displacements[node * 3 + 2],
        ];
        let ur = rot3(ua);
        let rra = [
            ra.reactions[node * 3],
            ra.reactions[node * 3 + 1],
            ra.reactions[node * 3 + 2],
        ];
        let rr = rot3(rra);
        for c in 0..3 {
            assert_close(
                ur[c],
                rb.displacements[node * 3 + c],
                1e-9,
                u_scale,
                &format!("u_B[{node}][{c}] = (R·u_A)[{c}]"),
            );
            assert_close(
                rr[c],
                rb.reactions[node * 3 + c],
                1e-9,
                r_scale,
                &format!("R_B[{node}][{c}] = (R·R_A)[{c}]"),
            );
        }
    }

    // 实测最大误差：u 1.5e-16、R 8.1e-17（相对向量最大分量），远优于 1e-9 判据。

    // 非平凡性：斜支座 + 弹簧都有明显响应
    assert!(ra.displacements[3].abs() > 0.0);
    assert!(ra.reactions[3].abs() > 0.0);
    assert!(ra.spring_forces[4].abs() > 0.0);
}

// ==========================================================================
// 4. 局部弹簧方向判据
// ==========================================================================

/// 结点 2 只沿**局部 x'** 有刚度 `k` 的弹簧，其余方向固定/无自由度：
/// 荷载 `(0, −P, 0)` ⇒ `u2 = (−P/(2k), −P/(2k), 0)`。
///
/// 模型：`ndf = 6`，结点 1 全固定；一根沿**全局 Z** 的桁架只用来让结点 2 的
/// 平动分量进入方程组（桁架沿 z 对局部 x'（xy 平面内 45°）**无耦合**，
/// `a_0·e_z = 0`）；结点 2 约束局部 y'、z'，只留局部 x' 自由。
#[test]
fn spring_along_local_x_axis_direction() {
    let (e, a, l, k, p) = (200e9, 0.01, 4.0, 1e6, 1000.0);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, l]).unwrap();
    // 沿 Z 的桁架：让结点 2 的平动分量（0,1,2）全部 Active；轴向刚度沿 z，
    // 与局部 x'（xy 平面内）正交，不影响自由方程。
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, axes_45()).unwrap();
    m.add_spring(2, 0, k).unwrap(); // 局部 x' 方向弹簧
    m.fix(2, &[1, 2]).unwrap(); // 局部 y'、z' 固定

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);
    let r = solve_linear(&m, &loads).unwrap();

    // u_local,x' = f_local,x' / k = (−P/√2)/k，u_global = u_local,x'·x'
    assert_rel(r.displacements[6], -p / (2.0 * k), 1e-12, "u2x = −P/(2k)");
    assert_rel(r.displacements[7], -p / (2.0 * k), 1e-12, "u2y = −P/(2k)");
    assert!(
        r.displacements[8].abs() < 1e-15 * (p / k),
        "u2z 应为 0，实际 {}",
        r.displacements[8]
    );
    // 弹簧力（全局分量）= k·u_local,x'·x' = (−P/2, −P/2, 0)
    assert_rel(r.spring_forces[6], -p / 2.0, 1e-12, "spring Fx");
    assert_rel(r.spring_forces[7], -p / 2.0, 1e-12, "spring Fy");
    // 整体平衡：ΣR = −ΣF
    assert_rel(r.reactions[7], p, 1e-12, "ΣRy = P");
}

// ==========================================================================
// 5. fail-closed：非静力路径显式拒绝
// ==========================================================================

/// 稳定的 2D 悬臂框架 + 结点 2 的 45° 局部轴（线性静力可解）。
fn cantilever_with_axes() -> Model {
    let (e, a, i, l) = (200e9, 0.01, 1e-4, 4.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, axes_45()).unwrap();
    m.fix(2, &[0]).unwrap();
    m
}

fn assert_not_implemented(err: fem_core::FemError, what: &str) {
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{what}: {err}");
    let msg = err.to_string();
    assert!(
        msg.contains("只支持线性静力"),
        "{what}: 文案应说明『只支持线性静力』，实际：{msg}"
    );
}

#[test]
fn non_static_paths_reject_node_axes() {
    let mut m = cantilever_with_axes();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1000.0);

    // 线性静力路径本身可用（对照组）
    let r = solve_linear(&m, &loads).unwrap();
    assert!(r.displacements.iter().any(|u| *u != 0.0));

    // 模态
    let err = solve_modal(&m, &ModalOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_modal");

    // 瞬态
    let err = solve_transient(&m, &[], &TransientOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_transient");

    // 非线性静力
    let err = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_static_nonlinear");

    // 屈曲（先做线性基准，再在模态装配处拒绝）
    let err = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_buckling");

    // 弧长法
    let err = solve_arc_length(&m, &loads, &ArcLengthOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_arc_length");

    // P-Δ
    let err = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_p_delta");

    // 施工阶段
    let stage = StagedNonlinearStage {
        model: &m,
        loads: &loads,
        gravity: 0.0,
    };
    let err = solve_staged_nonlinear(&[stage], &StagedNonlinearOptions::default()).unwrap_err();
    assert_not_implemented(err, "solve_staged_nonlinear");

    // 影响线
    let req = InfluenceRequest {
        path: vec![2],
        comp: 1,
        sign: -1.0,
        responses: vec![InfluenceResponse::Displacement { node: 2, comp: 1 }],
    };
    let err = solve_influence_lines(&m, 0.0, &req).unwrap_err();
    assert_not_implemented(err, "solve_influence_lines");

    // 移动荷载包络
    let req = MovingLoadRequest {
        path: vec![2],
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0)],
        responses: vec![InfluenceResponse::Displacement { node: 2, comp: 1 }],
    };
    let err = solve_moving_envelope(&m, 0.0, &req).unwrap_err();
    assert_not_implemented(err, "solve_moving_envelope");

    // 清除轴后非线性可恢复（证明拒绝只与局部轴有关）
    m.clear_node_axes(2).unwrap();
    assert!(!m.has_node_axes());
    solve_static_nonlinear(&m, &loads, &NonlinearOptions::default())
        .expect("清除局部轴后非线性应恢复");
}

// ==========================================================================
// 6. 非法轴
// ==========================================================================

#[test]
fn invalid_axes_are_rejected() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();

    let cases: [([[f64; 3]; 3], &str); 4] = [
        // 非单位（缩放）
        (
            [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "不是单位向量",
        ),
        // 非正交（两行相同）
        ([[C, C, 0.0], [C, C, 0.0], [0.0, 0.0, 1.0]], "不正交"),
        // 左手系（z 反向，det = −1）
        (
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
            "右手系",
        ),
        // 非有限
        (
            [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "不是有限值",
        ),
    ];
    for (axes, needle) in cases {
        let err = m.set_node_axes(1, axes).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "{needle}: {err}");
        let msg = err.to_string();
        assert!(msg.contains("节点 1"), "{needle}: 应含结点号，实际 {msg}");
        assert!(msg.contains(needle), "{needle}: 实际 {msg}");
    }

    // 合法轴：存入/读出一致；clear 幂等
    m.set_node_axes(1, axes_45()).unwrap();
    assert_eq!(m.node_axes(0), Some(axes_45()));
    m.clear_node_axes(1).unwrap();
    assert_eq!(m.node_axes(0), None);
    m.clear_node_axes(1).unwrap();

    // 未知结点
    assert_eq!(
        m.set_node_axes(9, axes_45()).unwrap_err().code(),
        "UNKNOWN_NODE"
    );

    // 不支持的 ndf 显式拒绝
    let mut m1 = Model::new(1);
    m1.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    let err = m1.set_node_axes(1, axes_45()).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("ndf"), "{err}");
}

// ==========================================================================
// 7. 局部轴 + MPC：线性静力也显式拒绝（fail-closed）
// ==========================================================================

#[test]
fn node_axes_with_mpc_is_rejected() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [8.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4)))
        .unwrap();
    m.add_element(Box::new(Frame2D::new(2, [2, 3], 200e9, 0.01, 1e-4)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_mpc(
        fem_core::model::DofRef::new(3, 1),
        &[(fem_core::model::DofRef::new(2, 1), 1.0)],
        0.0,
    )
    .unwrap();
    m.set_node_axes(2, axes_45()).unwrap();

    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0);
    let err = solve_linear(&m, &loads).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("MPC"), "{err}");
}
