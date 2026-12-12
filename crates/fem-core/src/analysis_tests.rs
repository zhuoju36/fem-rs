use super::*;
use crate::element::frame2d::Frame2D;
use crate::element::truss::Truss;

/// 单杆受拉：解析解 u = F·L/(E·A)
#[test]
fn single_bar_axial_extension_matches_analytic() {
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);

    let r = solve_linear(&model, &loads).unwrap();
    let expected = 1000.0 * 5.0 / (200e9 * 0.01);
    assert!(
        (r.displacements[1] - expected).abs() / expected < 1e-10,
        "u = {}, expected {expected}",
        r.displacements[1]
    );
    // 约束反力与外荷载平衡
    assert!((r.reactions[0] + 1000.0).abs() < 1e-6);
}

/// 两杆串联：总刚度为两根杆串联
#[test]
fn series_of_bars() {
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    let t = Truss::new(1, [1, 2], 200e9, 0.01, 1);
    let t2 = Truss::new(2, [2, 3], 200e9, 0.01, 1);
    model.add_element(Box::new(t)).unwrap();
    model.add_element(Box::new(t2)).unwrap();
    model.fix(1, &[0]).unwrap();

    let mut loads = Loads::new();
    loads.insert((3, 0), 1000.0);

    let r = solve_linear(&model, &loads).unwrap();
    let expected = 1000.0 * 10.0 / (200e9 * 0.01);
    assert!((r.displacements[2] - expected).abs() / expected < 1e-10);
    // 中间节点位移应为总位移的一半
    assert!((r.displacements[1] - expected / 2.0).abs() / expected < 1e-10);
}

/// 2D 静定桁架（三角形）：几何投影与整体平衡同时校验。
#[test]
fn determinate_2d_truss_triangle() {
    let (e, a) = (200e9, 0.01);
    let mut model = Model::new(2);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
    model.add_node(2, [4.0, 0.0, 0.0]).unwrap(); // B
    model.add_node(3, [0.0, 3.0, 0.0]).unwrap(); // C
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 2)))
        .unwrap(); // AB
    model
        .add_element(Box::new(Truss::new(2, [2, 3], e, a, 2)))
        .unwrap(); // BC
    model
        .add_element(Box::new(Truss::new(3, [3, 1], e, a, 2)))
        .unwrap(); // CA
    model.fix(1, &[0, 1]).unwrap(); // A 铰支
    model.fix(2, &[1]).unwrap(); // B 竖向滚支

    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0); // C 点竖向荷载

    let r = solve_linear(&model, &loads).unwrap();

    let expected_cy = -1000.0 * 3.0 / (e * a);
    assert!((r.displacements[5] - expected_cy).abs() / expected_cy.abs() < 1e-10);
    // BC 杆轴力为 0 → C 点沿垂直于 BC 的方向运动：u_Cx = (0.6/0.8)·u_Cy
    let expected_cx = 0.75 * r.displacements[5];
    assert!(
        (r.displacements[4] - expected_cx).abs() / expected_cx.abs() < 1e-10,
        "u_Cx = {}, expected {expected_cx}",
        r.displacements[4]
    );
    // AB 杆轴力为 0 → B 点水平位移为 0
    assert!(
        r.displacements[2].abs() < 1e-14,
        "u_Bx = {}",
        r.displacements[2]
    );

    // 整体平衡：支座反力之和与外荷载平衡（反力 = 支座对结构的作用力）
    let sum_ry = r.reactions[1] + r.reactions[3];
    assert!((sum_ry - 1000.0).abs() < 1e-6, "ΣRy = {sum_ry}");
    let sum_rx = r.reactions[0] + r.reactions[2] + r.reactions[4];
    assert!(sum_rx.abs() < 1e-6, "ΣRx = {sum_rx}");
}

/// 无约束 → 明确报错而不是产生 NaN
#[test]
fn missing_constraint_is_reported() {
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    let err = solve_linear(&model, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "MATRIX_SINGULAR");
}

/// 自重：总反力应等于总重量
#[test]
fn self_weight_balances_total_weight() {
    let (e, a, rho) = (200e9, 0.01, 7850.0);
    let mut model = Model::new(2);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [0.0, 5.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 2).with_density(rho)))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    // 竖向杆在水平方向无刚度 → 顶端也需约束水平位移
    model.fix(2, &[0]).unwrap();

    let g = 9.81;
    let r = solve_linear_with(&model, &Loads::new(), g).unwrap();
    let total_weight = rho * a * 5.0 * g;
    let sum_ry = r.reactions[1] + r.reactions[3];
    assert!(
        (sum_ry - total_weight).abs() / total_weight < 1e-10,
        "ΣRy = {sum_ry}, total weight = {total_weight}"
    );
    // 集中质量：总质量 = ρAL
    let total_mass = r.mass[0] + r.mass[2];
    assert!((total_mass - rho * a * 5.0).abs() / (rho * a * 5.0) < 1e-12);
}

/// 端部释放：铰接端节点的转角自由度应被标记为 Released（不进入方程组）
#[test]
fn released_dof_is_detected() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_releases(
                crate::element::frame2d::Releases2D::hinge(),
                crate::element::frame2d::Releases2D::hinge(),
            ),
        ))
        .unwrap();
    let states = model.dof_states().unwrap();
    // 两个节点的转角自由度（comp 2）都被释放
    assert_eq!(states[0][2], crate::model::DofState::Released);
    assert_eq!(states[1][2], crate::model::DofState::Released);
    // 平动自由度正常
    assert_eq!(states[0][0], crate::model::DofState::Active);
    assert_eq!(states[1][1], crate::model::DofState::Active);
}

/// **`Model::new(3)` 的 2D 框架内部铰**：节点两侧单元都释放转角 ⇒ 该节点
/// 转角 `Released` 且无支座。这是标准铰接语义，**不能**被机构检查误杀
/// （`ndf = 3` 时分量 2 对 2D 框架是 θz）。
#[test]
fn internal_hinge_in_2d_frame_model_new3_is_not_mechanism() {
    let p = 5_000.0;
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [2.5, 0.0, 0.0]).unwrap();
    model.add_node(3, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_releases(
                crate::element::frame2d::Releases2D::fixed(),
                crate::element::frame2d::Releases2D::hinge(),
            ),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], 200e9, 0.01, 1e-3).with_releases(
                crate::element::frame2d::Releases2D::hinge(),
                crate::element::frame2d::Releases2D::fixed(),
            ),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let states = model.dof_states().unwrap();
    assert_eq!(states[1][2], crate::model::DofState::Released);
    let r = solve_linear(&model, &loads).expect("2D 框架内部铰（Released 转角）不应被误判为机构");
    // 铰接端弯矩 0，两支座反力合计 = P
    assert!(r.element_forces[0].local[5].abs() < 1e-6 * p);
    assert!(r.element_forces[1].local[2].abs() < 1e-6 * p);
    let sum: f64 = (0..3).map(|n| r.reactions[n * 3 + 1]).sum();
    assert!((sum - p).abs() / p < 1e-10, "ΣR_y = {sum}，应为 {p}");
}

/// **混合释放已放开**（回归证明）：同一节点"梁端铰接 + 柱/梁刚接"是正常
/// 铰接节点，不再要求拆节点。
///
/// 旧实现把这种情形判为 `Conflict` 并报 `INVALID_MODEL`；本测试断言：
/// 1. `dof_states` 报 `Conflict`（仅诊断，不拒绝）；
/// 2. 求解成功，且被释放单元在铰接端的**端弯矩为 0**、未释放单元照常传力；
/// 3. 整体平衡 `ΣR_y = P`（释放端的荷载经凝聚分配，不会丢）。
#[test]
fn mixed_release_is_allowed_and_hinge_moment_is_zero() {
    let p = 1.0e4;
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    // 单元 1：节点 2 固结；单元 2：节点 2 铰接（i 端释放弯矩）
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3)))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], 200e9, 0.01, 1e-3).with_releases(
                crate::element::frame2d::Releases2D::hinge(),
                crate::element::frame2d::Releases2D::fixed(),
            ),
        ))
        .unwrap();
    // 节点 1 固定、节点 3 固定：节点 2 由"单元 1（刚接悬臂）+ 单元 2
    // （i 端铰接、j 端刚接）"共同支承，结构稳定。
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    // 1) 状态：节点 2 的转角 = Conflict（部分释放），不再报错
    let states = model.dof_states().unwrap();
    assert_eq!(states[1][2], crate::model::DofState::Conflict);

    // 2) 求解成功；单元 2（铰接单元）i 端弯矩恒为 0，j 端弯矩非零
    let r = solve_linear(&model, &loads)
        .unwrap_or_else(|e| panic!("混合释放应被允许，求解却失败：{e}"));
    let ef = &r.element_forces;
    assert_eq!(ef.len(), 2);
    // 2D 局部端力：[N1, V1, M1, N2, V2, M2]
    assert!(
        ef[1].local[2].abs() < 1e-6 * p,
        "铰接端弯矩应恒为 0，实际 {}",
        ef[1].local[2]
    );
    assert!(
        ef[1].local[5].abs() > 1e-3 * p,
        "未释放端应传递弯矩，实际 {}",
        ef[1].local[5]
    );

    // 3) 整体平衡：ΣR_y = P（无 MPC 时 ΣR = −ΣF_applied）
    let sum_y: f64 = (0..3).map(|n| r.reactions[n * 3 + 1]).sum();
    assert!((sum_y - p).abs() / p < 1e-10, "ΣR_y = {sum_y}，应为 {p}");
}

// ======================================================================
// 阶段 1：指定位移（支座沉降）
// ======================================================================

/// 相对误差断言。
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 一端固定、另一端**强制位移 δ** 的轴向杆：
/// 固定端反力 = −EAδ/L，指定位移端反力 = +EAδ/L，两者自平衡。
///
/// 这条同时验证了「`R = Σ f_int − F_applied` 在非零指定位移下仍成立」：
/// 指定位移只把该行换成 `u = δ`（耦合项移到右端），节点平衡没有被破坏。
#[test]
fn prescribed_axial_bar_reaction_is_ea_delta_over_l() {
    let (e, a, l, delta) = (200e9, 0.01, 5.0, 1e-3);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.set_constraint(2, 0, delta).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let force = e * a * delta / l; // EAδ/L
    assert_rel(r.displacements[1], delta, 1e-15, "强制位移被精确满足");
    assert_rel(r.reactions[0], -force, 1e-12, "固定端反力 −EAδ/L");
    assert_rel(r.reactions[1], force, 1e-12, "指定位移端反力 +EAδ/L");
    // 无外荷载 → ΣR = 0
    assert!(
        (r.reactions[0] + r.reactions[1]).abs() < 1e-12 * force,
        "ΣR 应为 0"
    );
    // 端力：节点作用在单元上的力 [−N, +N]
    let local = &r.element_forces[0].local;
    assert_rel(local[0], -force, 1e-12, "杆端力 N1");
    assert_rel(local[1], force, 1e-12, "杆端力 N2");
}

/// `fix` 等价于 `set_constraint(.., 0.0)`；重复 `set_constraint` 覆盖旧值。
#[test]
fn set_constraint_zero_matches_fix_and_overwrites() {
    let (e, a, l) = (200e9, 0.01, 5.0);
    let build = |use_set: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
            .unwrap();
        if use_set {
            m.set_constraint(1, 0, 0.0).unwrap();
        } else {
            m.fix(1, &[0]).unwrap();
        }
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);
    let ra = solve_linear(&build(false), &loads).unwrap();
    let rb = solve_linear(&build(true), &loads).unwrap();
    assert_eq!(ra.displacements, rb.displacements);
    assert_eq!(ra.reactions, rb.reactions);

    // 覆盖语义：先 δ，再 2δ → 位移 = 2δ
    let mut m = build(true);
    let delta = 1e-3;
    m.set_constraint(2, 0, delta).unwrap();
    m.set_constraint(2, 0, 2.0 * delta).unwrap();
    assert_eq!(m.constraint_value(1, 0), Some(2.0 * delta));
    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert_rel(r.displacements[1], 2.0 * delta, 1e-15, "覆盖后的指定位移");
}

/// 两跨连续梁中支座沉降 δ：
/// 中支座反力 = **−6EIδ/L³**（解析解；负号 = 支座对结构向下），
/// 且响应与 δ 严格线性（沉降=0 基准 + 叠加）。
#[test]
fn two_span_beam_middle_support_settlement_matches_analytic() {
    let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
    let build = |delta: f64| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
        m.add_node(2, [l, 0.0, 0.0]).unwrap(); // B（沉降）
        m.add_node(3, [2.0 * l, 0.0, 0.0]).unwrap(); // C
        m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
            .unwrap();
        m.add_element(Box::new(Frame2D::new(2, [2, 3], e, a, i)))
            .unwrap();
        m.fix(1, &[0, 1]).unwrap();
        m.fix(3, &[1]).unwrap();
        // 沉降 δ 向下；全局 y 向上 → 指定位移 −δ
        m.set_constraint(2, 1, -delta).unwrap();
        m
    };
    let d = 1e-3;
    let r0 = solve_linear(&build(0.0), &Loads::new()).unwrap();
    let r1 = solve_linear(&build(d), &Loads::new()).unwrap();
    let r2 = solve_linear(&build(2.0 * d), &Loads::new()).unwrap();

    // 基准（无沉降、无荷载）反力为零
    assert!(r0.reactions[4].abs() < 1e-9, "无沉降时中支座反力应为 0");
    // 解析：R_B = −6EIδ/L³
    let expected = -6.0 * e * i * d / (l * l * l);
    assert_rel(
        r1.reactions[4],
        expected,
        1e-10,
        "中支座沉降反力 = −6EIδ/L³",
    );
    // 线性：2δ 的反力变化 = 2 × δ 的反力变化
    assert_rel(
        r2.reactions[4] - r0.reactions[4],
        2.0 * (r1.reactions[4] - r0.reactions[4]),
        1e-10,
        "反力对 δ 线性",
    );
    // 线性：中支座竖向位移响应同样与 δ 成正比（对 δ 求差）
    assert_rel(
        r2.displacements[4] - r0.displacements[4],
        2.0 * (r1.displacements[4] - r0.displacements[4]),
        1e-10,
        "位移对 δ 线性",
    );
    // 无外荷载 → 三个支座竖向反力之和为 0
    let sum = r1.reactions[1] + r1.reactions[4] + r1.reactions[7];
    assert!(sum.abs() < 1e-9, "ΣR_vertical = {sum}");
}

/// 迭代法（AMG-PCG）在**非零指定位移**下与直接法一致（沉降工况）。
///
/// 迭代法只回代自由自由度，指定位移分量必须显式钉到约束值，
/// 否则反力会用 `u = 0` 计算而整段错掉。
#[test]
fn iterative_prescribed_settlement_matches_direct() {
    let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
    let delta = 1e-3;
    let build = || {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_node(3, [2.0 * l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
            .unwrap();
        m.add_element(Box::new(Frame2D::new(2, [2, 3], e, a, i)))
            .unwrap();
        m.fix(1, &[0, 1]).unwrap();
        m.fix(3, &[1]).unwrap();
        m.set_constraint(2, 1, -delta).unwrap();
        m
    };
    let direct = solve_linear(&build(), &Loads::new()).unwrap();
    let iter =
        solve_linear_iterative(&build(), &Loads::new(), &IterativeOptions::default()).unwrap();
    // 指定位移本身严格成立
    assert_rel(iter.displacements[4], -delta, 1e-15, "迭代法指定位移");
    // 位移与反力与直接法一致
    for d in 0..direct.displacements.len() {
        assert!(
            (iter.displacements[d] - direct.displacements[d]).abs()
                <= 1e-8 * direct.displacements[d].abs().max(1e-9),
            "位移[{d}] 迭代 {} vs 直接 {}",
            iter.displacements[d],
            direct.displacements[d]
        );
    }
    assert_rel(iter.reactions[4], direct.reactions[4], 1e-8, "中支座反力");
}

// ======================================================================
// 阶段 2a：弹簧支座（连到地面）
// ======================================================================

/// 悬臂梁端部竖向弹簧承受 P：端位移 = P/(k + 3EI/L³)，
/// 弹簧力 = k·u、弹簧支座反力 = −k·u，且根部+弹簧反力与 P 平衡。
#[test]
fn cantilever_with_tip_spring_matches_series_stiffness() {
    let (e, a, i, l, p, k) = (200e9, 0.01, 1.0e-3, 5.0, 1000.0, 1.0e7);
    let build = |with_spring: bool| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
            .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        if with_spring {
            m.add_spring(2, 1, k).unwrap();
        }
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let r = solve_linear(&build(true), &loads).unwrap();
    let u_expected = -p / (k + 3.0 * e * i / (l * l * l));
    assert_rel(r.displacements[4], u_expected, 1e-10, "端部竖向位移");
    // 弹簧力（结构→地面）= k·u，与位移同号（向下为负）
    assert_rel(r.spring_forces[4], k * u_expected, 1e-10, "弹簧力 k·u");
    // 弹簧支座反力（地面→结构）= −k·u
    assert_rel(r.reactions[4], -k * u_expected, 1e-10, "弹簧支座反力 −k·u");
    // 根部 + 弹簧竖向反力 = P（向上）
    assert_rel(r.reactions[1] + r.reactions[4], p, 1e-10, "ΣR_vertical = P");

    // 对照：无弹簧时 δ = PL³/(3EI)，且 spring_forces 全零
    let r0 = solve_linear(&build(false), &loads).unwrap();
    assert_rel(
        r0.displacements[4],
        -p * l * l * l / (3.0 * e * i),
        1e-12,
        "无弹簧悬臂端位移",
    );
    assert!(r0.spring_forces.iter().all(|v| *v == 0.0));
    // 弹簧只加刚度，**不改变质量**
    assert_eq!(r.mass, r0.mass);
}

/// 轴向杆 + 远端弹簧支座：u = P/(k + EA/L)；
/// 两端支座反力（固定端与弹簧）之和 = −P（与外荷载平衡）。
#[test]
fn axial_bar_with_spring_support() {
    let (e, a, l, p, k) = (200e9, 0.01, 5.0, 1000.0, 2.0e8);
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_spring(2, 0, k).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let r = solve_linear(&m, &loads).unwrap();
    let ka = e * a / l;
    let u = p / (k + ka);
    assert_rel(r.displacements[1], u, 1e-12, "u = P/(k+EA/L)");
    assert_rel(r.spring_forces[1], k * u, 1e-12, "弹簧力 k·u");
    assert_rel(r.reactions[1], -k * u, 1e-12, "弹簧支座反力 = −k·u");
    assert_rel(r.reactions[0], -ka * u, 1e-12, "固定端反力");
    assert_rel(r.reactions[0] + r.reactions[1], -p, 1e-12, "ΣR = −P");
}

/// 同一自由度多次 `add_spring` 按并联累加；`k = 0` 是无操作。
#[test]
fn spring_stiffness_accumulates_in_parallel_and_zero_is_noop() {
    let (e, a, l, p, k) = (200e9, 0.01, 5.0, 1000.0, 1.0e7);
    let make = |k1: f64, k2: f64| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        m.add_spring(2, 0, k1).unwrap();
        m.add_spring(2, 0, k2).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let ra = solve_linear(&make(k, 0.0), &loads).unwrap();
    let rb = solve_linear(&make(k / 2.0, k / 2.0), &loads).unwrap();
    assert_rel(
        rb.displacements[1],
        ra.displacements[1],
        1e-14,
        "并联弹簧累加",
    );
    assert_eq!(make(k, 0.0).spring_stiffness(1, 0), k);
    assert_eq!(make(k / 2.0, k / 2.0).spring_stiffness(1, 0), k);

    // k = 0 无操作
    let m = make(0.0, 0.0);
    assert!(!m.has_spring(1, 0));
    assert_eq!(m.spring_stiffness(1, 0), 0.0);
}

/// 只有弹簧、没有任何约束与单元的模型也良态（弹簧本身就是支座）。
#[test]
fn spring_only_model_without_constraints_is_solvable() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_spring(1, 2, 4.0e6).unwrap();
    let mut loads = Loads::new();
    loads.insert((1, 2), 1000.0);

    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(r.displacements[2], 1000.0 / 4.0e6, 1e-15, "u = P/k");
    assert_rel(r.spring_forces[2], 1000.0, 1e-15, "弹簧力 = P");
    assert_rel(r.reactions[2], -1000.0, 1e-15, "反力 = −P");
    // 只有挂了弹簧的自由度进入方程组
    assert_eq!(r.n_system_dofs, 1);
}

/// 约束与弹簧在同一自由度上冲突 → 两个方向都显式拒绝；非法刚度也拒绝。
#[test]
fn spring_constraint_conflict_is_rejected() {
    // 先约束后弹簧
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    assert_eq!(
        m.add_spring(1, 1, 1.0e7).unwrap_err().code(),
        "INVALID_MODEL"
    );
    // 先弹簧后约束
    let mut m2 = Model::new(3);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m2.add_spring(2, 1, 1.0e7).unwrap();
    assert_eq!(
        m2.set_constraint(2, 1, 0.0).unwrap_err().code(),
        "INVALID_MODEL"
    );
    // 负刚度 / 非有限值
    assert_eq!(
        m2.add_spring(2, 0, -1.0).unwrap_err().code(),
        "INVALID_MODEL"
    );
    assert_eq!(
        m2.add_spring(2, 0, f64::NAN).unwrap_err().code(),
        "INVALID_MODEL"
    );
    assert_eq!(
        m2.add_spring(2, 0, f64::INFINITY).unwrap_err().code(),
        "INVALID_MODEL"
    );
    // 分量越界
    assert_eq!(
        m2.add_spring(2, 3, 1.0).unwrap_err().code(),
        "DIMENSION_MISMATCH"
    );
    // 0 刚度 = 不连接，无操作
    m2.add_spring(2, 0, 0.0).unwrap();
    assert!(!m2.has_spring(1, 0));
}

/// 自重 + 端部弹簧：总竖向反力（含弹簧）等于总重量；弹簧随梁一起向下变形。
#[test]
fn gravity_with_spring_balances_total_weight() {
    let (e, a, i, l, rho, g) = (200e9, 0.01, 1.0e-3, 5.0, 7850.0, 9.81);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i).with_density(rho)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_spring(2, 1, 1.0e6).unwrap();

    let r = solve_linear_with(&m, &Loads::new(), g).unwrap();
    let weight = rho * a * l * g;
    assert_rel(
        r.reactions[1] + r.reactions[4],
        weight,
        1e-10,
        "根部+弹簧竖向反力 = 自重",
    );
    // 自重向下 → 端部与弹簧位移向下（负）
    assert!(r.displacements[4] < 0.0);
    assert!(r.spring_forces[4] < 0.0);
}

/// 模态：端部弹簧提高一阶频率（弹簧增加刚度、不增加质量），且不崩。
#[test]
fn modal_with_spring_runs_and_stiffens() {
    use crate::modal::{solve_modal, ModalOptions};
    let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
    let build = |spring: bool| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, i).with_density(7850.0),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        if spring {
            m.add_spring(2, 1, 1.0e7).unwrap();
        }
        m
    };
    let opts = ModalOptions {
        num_modes: 2,
        ..Default::default()
    };
    let plain = solve_modal(&build(false), &opts).unwrap();
    let stiff = solve_modal(&build(true), &opts).unwrap();
    assert!(
        stiff.frequencies[0] > plain.frequencies[0] * 1.001,
        "弹簧应提高一阶频率：{} vs {}",
        stiff.frequencies[0],
        plain.frequencies[0]
    );
}

/// 时程：含弹簧的模型能跑通；无荷载时保持静止（弹簧不引入初始力）。
#[test]
fn transient_with_spring_runs() {
    use crate::transient::{solve_transient, TransientOptions};
    let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame2D::new(1, [1, 2], e, a, i).with_density(7850.0),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_spring(2, 1, 1.0e7).unwrap();

    let opts = TransientOptions {
        dt: 1.0e-4,
        steps: 5,
        ..Default::default()
    };
    let r = solve_transient(&m, &[], &opts).unwrap();
    assert_eq!(r.displacements.len(), 6);
    for step in &r.displacements {
        assert!(step.iter().all(|v| v.abs() < 1e-15), "无荷载应保持静止");
    }
}
