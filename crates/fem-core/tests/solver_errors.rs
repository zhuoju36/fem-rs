//! 求解器失败路径、非有限荷载/边界、退化单元与参数校验探针测试。

mod common;

use common::{arch_critical, build_arch, nl_opts};
use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::cable::Cable;
use fem_core::element::continuum::{Quad4, Tet4};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::error::FemError;
use fem_core::material::PlaneKind;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

#[test]
fn nonlinear_cutback_exhaustion_returns_actionable_error() {
    let arch = build_arch(false);
    let (p_cr, _) = arch_critical();
    let mut loads = Loads::new();
    loads.insert((arch.apex, 1), -0.95 * p_cr);

    let bad = NonlinearOptions {
        load_steps: 1,
        max_iter: 1,
        max_cutbacks: 2,
        tol: 1e-12,
        ..Default::default()
    };
    let err = solve_static_nonlinear(&arch.model, &loads, &bad).unwrap_err();
    assert!(
        matches!(err, FemError::Invalid(_)),
        "unexpected error: {err}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("不收敛") && msg.contains("折半"),
        "应提示折半耗尽不收敛：{msg}"
    );
}

#[test]
fn prescribed_displacement_rejects_nan_and_inf() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = m.prescribe(1, 0, bad).unwrap_err();
        assert!(
            matches!(err, FemError::Invalid(_)),
            "prescribe({bad}): {err}"
        );
        assert_eq!(err.code(), "INVALID_MODEL");

        let err2 = m.set_constraint(2, 1, bad).unwrap_err();
        assert!(
            matches!(err2, FemError::Invalid(_)),
            "set_constraint({bad}): {err2}"
        );
    }
}

/// 探针：`solve_static_nonlinear` 对 `NaN` / `Inf` 节点荷载的真实行为。
///
/// 源码 `nonlinear.rs::external_load` 未校验集中荷载是否有限：
/// * `NaN` 荷载导致迭代折半耗尽才报不收敛（而非入口即拒绝）；
/// * `Inf` 荷载在 `rnorm <= tol_abs` 中触发 `Inf <= Inf` 为真，甚至在 0 步内返回 `Ok`！
#[test]
fn nonlinear_probe_non_finite_nodal_loads() {
    let make_bar = || {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
            .unwrap();
        m
    };

    // NaN / Inf / -Inf 荷载应在入口直接返回 Invalid
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let m_bad = make_bar();
        let mut l_bad = Loads::new();
        l_bad.insert((2, 0), bad);
        let err = solve_static_nonlinear(&m_bad, &l_bad, &nl_opts(1, 10)).unwrap_err();
        assert!(matches!(err, FemError::Invalid(_)), "load({bad}): {err}");
        assert_eq!(err.code(), "INVALID_MODEL");
    }
}

#[test]
fn degenerate_zero_length_1d_elements_are_rejected() {
    // Truss (zero length)
    let mut mt = Model::new(3);
    mt.add_node(1, [1.0, 2.0, 3.0]).unwrap();
    mt.add_node(2, [1.0, 2.0, 3.0]).unwrap();
    mt.fix(1, &[0, 1, 2]).unwrap();
    mt.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();
    let e = solve_linear(&mt, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Truss zero-len: {e}"
    );

    // Frame2D (zero length)
    let mut mf2 = Model::new(3);
    mf2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mf2.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    mf2.fix(1, &[0, 1, 2]).unwrap();
    mf2.add_element(Box::new(Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4)))
        .unwrap();
    let e = solve_linear(&mf2, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Frame2D zero-len: {e}"
    );

    // Frame3D (zero length)
    let mut mf3 = Model::new(6);
    mf3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mf3.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    mf3.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    mf3.add_element(Box::new(Frame3D::new(
        1,
        [1, 2],
        200e9,
        0.3,
        0.01,
        1e-4,
        1e-4,
        1e-4,
    )))
    .unwrap();
    let e = solve_linear(&mf3, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Frame3D zero-len: {e}"
    );

    // Cable (zero length)
    let mut mc = Model::new(3);
    mc.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mc.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    mc.fix(1, &[0, 1, 2]).unwrap();
    mc.add_element(Box::new(Cable::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), 100.0);
    let e = solve_static_nonlinear(&mc, &loads, &nl_opts(1, 10)).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Cable zero-len: {e}"
    );
}

#[test]
fn collapsed_shell3_quad4_and_tet4_are_rejected() {
    // Collapsed Shell3 (collinear vertices)
    let mut ms3 = Model::new(6);
    ms3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    ms3.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    ms3.add_node(3, [2.0, 0.0, 0.0]).unwrap();
    ms3.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    ms3.add_element(Box::new(Shell3::new(1, [1, 2, 3], 200e9, 0.3, 0.1)))
        .unwrap();
    let e = solve_linear(&ms3, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Shell3 collapsed: {e}"
    );

    // Collapsed Quad4 (all 4 collinear / zero area)
    let mut mq4 = Model::new(2);
    mq4.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mq4.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    mq4.add_node(3, [2.0, 0.0, 0.0]).unwrap();
    mq4.add_node(4, [3.0, 0.0, 0.0]).unwrap();
    mq4.fix(1, &[0, 1]).unwrap();
    mq4.add_element(Box::new(Quad4::new(
        1,
        [1, 2, 3, 4],
        200e9,
        0.3,
        0.1,
        PlaneKind::Stress,
    )))
    .unwrap();
    let e = solve_linear(&mq4, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Quad4 collapsed: {e}"
    );

    // Collapsed Tet4 (coplanar 4 vertices => zero volume)
    let mut mt4 = Model::new(3);
    mt4.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mt4.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    mt4.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    mt4.add_node(4, [1.0, 1.0, 0.0]).unwrap();
    mt4.fix(1, &[0, 1, 2]).unwrap();
    mt4.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], 200e9, 0.3)))
        .unwrap();
    let e = solve_linear(&mt4, &Loads::new()).unwrap_err();
    assert!(
        matches!(e, FemError::DegenerateElement(_)),
        "Tet4 collapsed: {e}"
    );
}

/// 探针：材料/截面非法参数 (`E<=0`, `A<=0`, `t<=0`, `nu` 越界) 与 `Shell4` 三点共线退化。
///
/// 如实验证哪些入口已有早期校验、哪些仍未校验（记录为源码缺陷而不破坏测试绿灯）。
#[test]
fn probe_material_section_and_shell4_three_collinear_validation() {
    // 1) Hex8J2 已在模型入口校验 E <= 0 / nu 越界 / fy <= 0 / H < 0
    let make_cube = || {
        let mut m = Model::new(3);
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        m
    };
    let mut mj = make_cube();
    assert!(mj
        .add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], 0.0, 0.3, 235e6, 0.0)
        .is_err());
    assert!(mj
        .add_hex8_j2(2, [1, 2, 3, 4, 5, 6, 7, 8], -1.0, 0.3, 235e6, 0.0)
        .is_err());
    assert!(mj
        .add_hex8_j2(3, [1, 2, 3, 4, 5, 6, 7, 8], 200e9, 0.5, 235e6, 0.0)
        .is_err());
    assert!(mj
        .add_hex8_j2(4, [1, 2, 3, 4, 5, 6, 7, 8], 200e9, -1.0, 235e6, 0.0)
        .is_err());

    // 2) Cable 在 tangent / solve_static_nonlinear 时校验 E<=0 与 A<=0（add_element 阶段未校验）
    let make_cable = |e_val: f64, a_val: f64| {
        let mut mc = Model::new(3);
        mc.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        mc.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        mc.fix(1, &[0, 1, 2]).unwrap();
        mc.add_element(Box::new(Cable::new(1, [1, 2], e_val, a_val, 3)))
            .unwrap();
        mc
    };
    let mut cl = Loads::new();
    cl.insert((2, 0), 100.0);
    assert!(solve_static_nonlinear(&make_cable(0.0, 0.01), &cl, &nl_opts(1, 10)).is_err());
    assert!(solve_static_nonlinear(&make_cable(200e9, -0.01), &cl, &nl_opts(1, 10)).is_err());

    // 3) Truss / Frame2D / Shell4 / Quad4 / Tet4 对 E<=0, A<=0, t<=0, nu 越界的建模期校验
    let mut m_truss_bad = Model::new(3);
    m_truss_bad.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_truss_bad.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    let add_bad_truss = m_truss_bad.add_element(Box::new(Truss::new(1, [1, 2], -200e9, -0.01, 3)));
    assert!(
        matches!(add_bad_truss, Err(FemError::Invalid(_))),
        "Truss bad params: {add_bad_truss:?}"
    );

    let mut m_f2_bad = Model::new(3);
    m_f2_bad.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_f2_bad.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    let add_bad_f2 = m_f2_bad.add_element(Box::new(Frame2D::new(1, [1, 2], 0.0, 0.0, 0.0)));
    assert!(
        matches!(add_bad_f2, Err(FemError::Invalid(_))),
        "Frame2D bad params: {add_bad_f2:?}"
    );

    let mut m_sh_bad = Model::new(6);
    for (i, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        m_sh_bad.add_node(i as u32 + 1, *p).unwrap();
    }
    let add_bad_sh = m_sh_bad.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], 200e9, 0.8, -0.1)));
    assert!(
        matches!(add_bad_sh, Err(FemError::Invalid(_))),
        "Shell4 bad params: {add_bad_sh:?}"
    );

    let mut m_q4_bad = Model::new(2);
    for (i, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        m_q4_bad.add_node(i as u32 + 1, *p).unwrap();
    }
    let add_bad_q4 = m_q4_bad.add_element(Box::new(Quad4::new(
        1,
        [1, 2, 3, 4],
        200e9,
        0.5,
        0.0,
        PlaneKind::Strain,
    )));
    assert!(
        matches!(add_bad_q4, Err(FemError::Invalid(_))),
        "Quad4 bad params: {add_bad_q4:?}"
    );

    let mut m_tet_bad = Model::new(3);
    for (i, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .iter()
    .enumerate()
    {
        m_tet_bad.add_node(i as u32 + 1, *p).unwrap();
    }
    let add_bad_tet = m_tet_bad.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], -1.0, 1.2)));
    assert!(
        matches!(add_bad_tet, Err(FemError::Invalid(_))),
        "Tet4 bad params: {add_bad_tet:?}"
    );

    // 4) Shell4 恰好三点共线（p1, p2, p3 共线，p4 在外侧形成退化三角形）→ DegenerateElement
    let mut m_col3 = Model::new(6);
    m_col3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_col3.add_node(2, [0.5, 0.0, 0.0]).unwrap();
    m_col3.add_node(3, [1.0, 0.0, 0.0]).unwrap(); // 与 1, 2 共线
    m_col3.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m_col3.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m_col3.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    m_col3.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
    m_col3
        .add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap();
    let res_col3 = solve_linear(&m_col3, &Loads::new()).unwrap_err();
    assert!(
        matches!(res_col3, FemError::DegenerateElement(_)),
        "Shell4 3-collinear: {res_col3}"
    );
}

#[test]
fn non_finite_gravity_and_linear_loads_are_rejected() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4).with_density(7850.0),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let e = fem_core::analysis::solve_linear_with(&m, &Loads::new(), bad).unwrap_err();
        assert_eq!(e.code(), "INVALID_MODEL", "solve_linear_with({bad}): {e}");

        let mut bad_loads = Loads::new();
        bad_loads.insert((2, 1), bad);
        let e_l = solve_linear(&m, &bad_loads).unwrap_err();
        assert_eq!(
            e_l.code(),
            "INVALID_MODEL",
            "solve_linear(load={bad}): {e_l}"
        );

        let resp = vec![fem_core::influence::InfluenceResponse::Displacement { node: 2, comp: 1 }];
        let req = fem_core::influence::InfluenceRequest {
            path: vec![1, 2],
            comp: 1,
            sign: -1.0,
            responses: resp.clone(),
        };
        let ei = fem_core::influence::solve_influence_lines(&m, bad, &req).unwrap_err();
        assert_eq!(ei.code(), "INVALID_MODEL", "influence({bad}): {ei}");

        let env = fem_core::influence::MovingLoadRequest {
            path: vec![1, 2],
            comp: 1,
            sign: -1.0,
            convoy: vec![(0, 1.0)],
            responses: resp,
        };
        let ee = fem_core::influence::solve_moving_envelope(&m, bad, &env).unwrap_err();
        assert_eq!(ee.code(), "INVALID_MODEL", "moving_envelope({bad}): {ee}");
    }
}
