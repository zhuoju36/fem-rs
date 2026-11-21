//! **弹簧支座 / 线性 Link 的解析解对拍**（阶段 2 验收）。
//!
//! 覆盖：
//! 1. Link 单轴刚度 ↔ 节点弹簧等价性；
//! 2. Link 转动刚度传递扭矩 `T = kθ·Δθ`；
//! 3. `k = 0` 的语义（不连接 ⇒ 该自由度若无其它刚度则矩阵奇异）；
//! 4. 悬臂梁端部 Link ↔ 端部节点弹簧（位移、反力逐位一致）；
//! 5. 梁 + 端部弹簧 + 中支座沉降的线性叠加；
//! 6. Link 与自重 / 模态 / 时程的兼容性（不崩、质量不受影响）。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::link::Link;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::transient::{solve_transient, LoadPattern, TransientOptions, TimeSeries};

/// 相对误差断言。
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// `combined ≈ a + b` 逐分量断言（`scale` 取问题量级，零分量用绝对容差）。
fn assert_linear_sum(combined: &[f64], a: &[f64], b: &[f64], scale: f64, what: &str) {
    assert_eq!(combined.len(), a.len());
    assert_eq!(combined.len(), b.len());
    for i in 0..combined.len() {
        let expected = a[i] + b[i];
        let err = (combined[i] - expected).abs();
        assert!(
            err <= 1e-12 * scale,
            "{what}[{i}]: 叠加值 {:.12e}，期望 {:.12e}，绝对误差 {err:.3e}",
            combined[i],
            expected
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Link 单轴刚度 ↔ 节点弹簧
// ---------------------------------------------------------------------------
/// 两个重合节点用 `k1 = k2 = 0, k3 = k` 的 Link 连接、节点1 固定：
/// 与"节点弹簧 k 连到地面"在**载荷自由度位移**与**地支反力**上逐位一致。
///
/// 注意：Link 只连接了全局 Z 平动，其余 5 个自由度没有刚度（`k = 0` 表示
/// 不连接），所以它们必须另有约束 —— 这正是"不连接"的直接后果。
#[test]
fn link_single_axis_equivalent_to_nodal_spring() {
    let (k, p) = (4.0e6, 1000.0);

    // ---- Link 模型：两个重合节点，节点1 固结，节点2 只有 Z 平动由 Link 提供刚度
    let mut lm = Model::new(6);
    lm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    lm.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    lm.add_element(Box::new(Link::new(
        1,
        1,
        2,
        [0.0, 0.0, k, 0.0, 0.0, 0.0],
    )))
    .unwrap();
    lm.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 无刚度的自由度（k1=k2=k4=k5=k6=0）必须显式约束
    lm.fix(2, &[0, 1, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 2), p);
    let lr = solve_linear(&lm, &loads).unwrap();

    // ---- 节点弹簧模型：一个节点 + 弹簧（地面）
    let mut sm = Model::new(6);
    sm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    sm.add_spring(1, 2, k).unwrap();
    let mut sloads = Loads::new();
    sloads.insert((1, 2), p);
    let sr = solve_linear(&sm, &sloads).unwrap();

    // 位移逐位一致（节点2 的 Z 平动 vs 单节点的 Z 平动）
    assert_rel(lr.displacements[6 + 2], sr.displacements[2], 1e-14, "Z 位移");
    assert_rel(lr.displacements[6 + 2], p / k, 1e-15, "u = P/k");
    // 地支座反力逐位一致：Link 模型在节点1(固结端)，弹簧模型在弹簧自由度
    assert_rel(lr.reactions[2], sr.reactions[2], 1e-14, "地支座反力");
    assert_rel(lr.reactions[2], -p, 1e-14, "反力 = −P");
    // Link 端力：节点1 一侧 −P、节点2 一侧 +P（全局分量）
    let local = &lr.element_forces[0].local;
    assert_eq!(local.len(), 12);
    assert_rel(local[2], -p, 1e-14, "Link 节点1 端力");
    assert_rel(local[8], p, 1e-14, "Link 节点2 端力");
    // 与节点弹簧的"弹簧力 k·u"一致（结构作用于地面）
    assert_rel(local[8], sr.spring_forces[2], 1e-14, "等价弹簧力");
    // 载荷自由度的反力为 0（它在 Link 模型里是自由端，不是支座）
    assert!(lr.reactions[8].abs() < 1e-10, "自由端反力应为 0");
}

// ---------------------------------------------------------------------------
// 2. Link 转动刚度：传递扭矩 T = kθ·Δθ
// ---------------------------------------------------------------------------
/// `k6 = kθ` 的纯扭转 Link：节点2 施加扭矩 T ⇒ `Δθ = T/kθ`，
/// 端力矩 `M1 = −T`（节点1）、`M2 = +T`（节点2），固结端反力 = `−T`。
#[test]
fn link_torsional_stiffness_transmits_torque() {
    let (k_theta, torque) = (5.0e5, 1000.0);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Link::new(
        1,
        1,
        2,
        [0.0, 0.0, 0.0, 0.0, 0.0, k_theta],
    )))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 平动与绕 x/y 转动没有刚度（k=0）→ 必须约束
    m.fix(2, &[0, 1, 2, 3, 4]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 5), torque);
    let r = solve_linear(&m, &loads).unwrap();

    let dtheta = torque / k_theta;
    assert_rel(r.displacements[6 + 5], dtheta, 1e-15, "Δθ = T/kθ");
    let local = &r.element_forces[0].local;
    assert_rel(local[5], -torque, 1e-14, "节点1 端力矩（节点作用于单元）");
    assert_rel(local[11], torque, 1e-14, "节点2 端力矩");
    assert_rel(r.reactions[5], -torque, 1e-14, "固结端扭矩反力 = −T");
}

// ---------------------------------------------------------------------------
// 3. k = 0 表示"不连接"（不是无穷大刚度）
// ---------------------------------------------------------------------------
/// 只连接 Z 平动的 Link，若节点2 的其它自由度既不约束、也无其它单元提供刚度，
/// 则整体刚度矩阵奇异（明确报 MATRIX_SINGULAR）—— `k = 0` **不是**刚性连接。
#[test]
fn link_zero_stiffness_means_disconnected() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Link::new(
        1,
        1,
        2,
        [0.0, 0.0, 1.0e6, 0.0, 0.0, 0.0],
    )))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let err = solve_linear(&m, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "MATRIX_SINGULAR");

    // 把未连接的 5 个自由度约束掉 → 可解
    m.fix(2, &[0, 1, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 2), 1000.0);
    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(r.displacements[6 + 2], 1000.0 / 1.0e6, 1e-15, "u = P/k");
}

// ---------------------------------------------------------------------------
// 4. 悬臂梁端部 Link ↔ 端部节点弹簧
// ---------------------------------------------------------------------------
/// 3D 悬臂梁（Euler–Bernoulli）端部接 Link（全局 Z 平动 `k3`），
/// 与"同一梁端部加节点弹簧"位移/反力逐位一致：
/// `u = P/(k + 3EI_y/L³)`。
#[test]
fn cantilever_with_tip_link_matches_nodal_spring() {
    let (e, nu, a, iy, iz, j, l, p, k) =
        (200e9, 0.3, 0.01, 1.0e-3, 1.0e-3, 2.0e-3, 5.0, 1000.0, 1.0e7);
    let k_beam = 3.0 * e * iy / (l * l * l);
    let u_expected = -p / (k + k_beam);

    // ---- Link 模型：梁节点2 与地面节点3 重合
    let mut lm = Model::new(6);
    lm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    lm.add_node(2, [l, 0.0, 0.0]).unwrap();
    lm.add_node(3, [l, 0.0, 0.0]).unwrap();
    lm.add_element(Box::new(
        Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_euler_bernoulli(),
    ))
    .unwrap();
    lm.add_element(Box::new(Link::new(
        2,
        2,
        3,
        [0.0, 0.0, k, 0.0, 0.0, 0.0],
    )))
    .unwrap();
    lm.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    lm.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 2), -p); // 全局 −Z
    let lr = solve_linear(&lm, &loads).unwrap();

    // ---- 节点弹簧模型
    let mut sm = Model::new(6);
    sm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    sm.add_node(2, [l, 0.0, 0.0]).unwrap();
    sm.add_element(Box::new(
        Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_euler_bernoulli(),
    ))
    .unwrap();
    sm.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    sm.add_spring(2, 2, k).unwrap();
    let sr = solve_linear(&sm, &loads).unwrap();

    assert_rel(lr.displacements[6 + 2], u_expected, 1e-10, "梁端位移");
    assert_rel(
        lr.displacements[6 + 2],
        sr.displacements[6 + 2],
        1e-12,
        "Link 与节点弹簧位移一致",
    );
    // 地支座反力（Link 的地面节点3 vs 弹簧自由度）一致
    assert_rel(
        lr.reactions[2 * 6 + 2],
        sr.reactions[6 + 2],
        1e-12,
        "Link 与节点弹簧反力一致",
    );
    // 根部 + 弹簧竖向反力 = P
    assert_rel(
        lr.reactions[2] + lr.reactions[2 * 6 + 2],
        p,
        1e-10,
        "ΣR_Z = P",
    );
    // Link 端力：节点2 一侧 +k·u（向上），节点3 一侧 −k·u
    let local = &lr.element_forces[1].local;
    assert_rel(local[2], k * u_expected, 1e-10, "Link 端力（梁端）");
    assert_rel(local[8], -k * u_expected, 1e-10, "Link 端力（地端）");
}

// ---------------------------------------------------------------------------
// 5. 混合：梁 + 端部弹簧 + 中支座沉降（线性叠加）
// ---------------------------------------------------------------------------
/// 两跨连续梁：中支座沉降 δ、端支座竖向弹簧 k、端部荷载 P 同时存在。
/// 线性系统 ⇒ `u(δ,P) = u(δ,0) + u(0,P)`（位移与反力都逐分量成立）。
#[test]
fn mixed_beam_tip_spring_and_middle_settlement_superposes() {
    let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
    let (delta, k, p) = (1.0e-3, 1.0e6, 500.0);
    let build = |settle: f64, load: f64| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
        m.add_node(2, [l, 0.0, 0.0]).unwrap(); // B（中支座，沉降）
        m.add_node(3, [2.0 * l, 0.0, 0.0]).unwrap(); // C（端支座，弹簧）
        m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
            .unwrap();
        m.add_element(Box::new(Frame2D::new(2, [2, 3], e, a, i)))
            .unwrap();
        m.fix(1, &[0, 1]).unwrap(); // A 铰支
        m.fix(3, &[0]).unwrap(); // C 只约束水平（竖向由弹簧提供）
        m.set_constraint(2, 1, -settle).unwrap(); // B 沉降（向下为 −y）
        m.add_spring(3, 1, k).unwrap();
        let mut loads = Loads::new();
        if load != 0.0 {
            loads.insert((3, 1), -load);
        }
        (m, loads)
    };
    let (m_set, l_set) = build(delta, 0.0);
    let (m_load, l_load) = build(0.0, p);
    let (m_both, l_both) = build(delta, p);

    let r_set = solve_linear(&m_set, &l_set).unwrap();
    let r_load = solve_linear(&m_load, &l_load).unwrap();
    let r_both = solve_linear(&m_both, &l_both).unwrap();

    let scale_u = r_both
        .displacements
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    let scale_r = r_both
        .reactions
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    assert_linear_sum(
        &r_both.displacements,
        &r_set.displacements,
        &r_load.displacements,
        scale_u,
        "位移叠加",
    );
    assert_linear_sum(
        &r_both.reactions,
        &r_set.reactions,
        &r_load.reactions,
        scale_r,
        "反力叠加",
    );
    // 弹簧力也可以叠加
    let scale_s = r_both
        .spring_forces
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    assert_linear_sum(
        &r_both.spring_forces,
        &r_set.spring_forces,
        &r_load.spring_forces,
        scale_s,
        "弹簧力叠加",
    );
    // 中支座沉降项本身仍等于解析解（弹簧在端部，不影响中支座竖向刚度关系？
    // 端部弹簧会改变中支座反力，故这里只校验"响应不为零 + 叠加"，解析值见
    // `two_span_beam_middle_support_settlement_matches_analytic`。
    assert!(r_set.reactions[4].abs() > 1.0);
}

// ---------------------------------------------------------------------------
// 6. Link 与自重 / 模态 / 时程的兼容性
// ---------------------------------------------------------------------------
/// 含 Link 的悬臂梁：自重总反力平衡、模态可解且频率有限、时程不崩；
/// Link 不贡献质量（与无 Link 模型的集中质量向量逐位相同）。
#[test]
fn link_with_gravity_modal_and_transient() {
    let (e, nu, a, iy, iz, j, l, rho, g, k) =
        (200e9, 0.3, 0.01, 1.0e-3, 1.0e-3, 2.0e-3, 5.0, 7850.0, 9.81, 1.0e7);
    let build = |with_link: bool| {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_node(3, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(
            Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
                .with_euler_bernoulli()
                .with_density(rho),
        ))
        .unwrap();
        if with_link {
            m.add_element(Box::new(Link::new(
                2,
                2,
                3,
                [0.0, 0.0, k, 0.0, 0.0, 0.0],
            )))
            .unwrap();
            // 地面节点只在有 Link 时才约束（否则它是无人使用的自由度）
            m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };

    // ---- 自重：根部 + 端部弹簧竖向反力 = 总重量
    let m = build(true);
    let r = solve_linear_with(&m, &Loads::new(), g).unwrap();
    let weight = rho * a * l * g;
    assert_rel(
        r.reactions[2] + r.reactions[2 * 6 + 2],
        weight,
        1e-10,
        "自重平衡",
    );
    // Link 不贡献质量：与无 Link 模型的集中质量向量逐位相同
    let r0 = solve_linear_with(&build(false), &Loads::new(), g).unwrap();
    assert_eq!(r.mass, r0.mass, "Link 不影响质量");

    // ---- 模态：可解、频率有限且为正
    let modes = solve_modal(
        &m,
        &ModalOptions {
            num_modes: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(modes.frequencies[0] > 0.0 && modes.frequencies[0].is_finite());
    assert!(modes.frequencies[1] >= modes.frequencies[0]);

    // ---- 时程：常数端部荷载 5 步，不崩、位移有限
    let patterns = vec![LoadPattern {
        node: 2,
        comp: 2,
        series: TimeSeries::Constant(-1000.0),
    }];
    let tr = solve_transient(
        &m,
        &patterns,
        &TransientOptions {
            dt: 1.0e-4,
            steps: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(tr.displacements.len(), 6);
    assert!(tr.displacements.iter().flatten().all(|v| v.is_finite()));
    assert!(tr.displacements.last().unwrap()[6 + 2] < 0.0);
}
