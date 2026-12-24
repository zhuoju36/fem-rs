//! ADR-0075 决策 3：由模态振型恢复逐模单元端力与支座反力。
//!
//! 覆盖：
//! * 单自由度杆的端力 / 反力解析对拍（`f = K·φ`）；
//! * 悬臂框架：逐模端力 = 静力端力恢复 `recover_element_forces(model, φ)`
//!   （静力等效校验），支座反力 = 固定自由度处的 `K·φ`；
//! * 弹簧支座反力本轮显式省略（不补零冒充）；
//! * 壳单元端力可恢复，而壳应力 / von Mises 显式列入 `omitted`。

mod common;

use common::assert_rel;
use fem_core::analysis::recover_element_forces;
use fem_core::element::catenary::CatenaryCable;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::plate_membrane_corotational::Plate4Corotational;
use fem_core::element::shell3::Shell3;
use fem_core::element::tension_membrane::TensionMembrane4;
use fem_core::element::truss::Truss;
use fem_core::modal::{
    recover_modal_forces, recover_modal_forces_with_reference, solve_modal,
    solve_modal_with_forces, ModalForces, ModalOptions, ModalResult,
};
use fem_core::model::Model;

fn has_omission(forces: &ModalForces, quantity: &str) -> bool {
    forces.omitted.iter().any(|o| o.quantity == quantity)
}

/// 单自由度杆：`φ = [0, 1/√m]`，于是
/// `local = K·φ = [-k/√m, +k/√m]`，固定端反力 = `-k/√m`（与静力同号口径）。
#[test]
fn sdof_truss_per_mode_force_and_reaction_match_analytic() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(modal.converged);
    let forces = recover_modal_forces(&model, &modal).unwrap();
    assert_eq!(forces.num_modes, 1);
    assert_eq!(forces.reaction_dofs, vec![0]);
    assert!(forces.omitted_reaction_dofs.is_empty());
    assert!(has_omission(&forces, "element-stresses"));
    assert!(has_omission(&forces, "von-mises"));

    let phi = modal.modes[0][1];
    // 振型整体符号任意；端力 / 反力随 φ 同号缩放。
    assert_rel(phi.abs(), 1.0 / m.sqrt(), 1e-10, "质量归一化振型");
    let k = e * a / l;
    let tables = forces.element_forces.as_ref().expect("端力表应可用");
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].len(), 1);
    assert_eq!(tables[0][0].element_id, 1);
    assert_eq!(tables[0][0].local.len(), 2);
    assert_rel(tables[0][0].local[0], -k * phi, 1e-10, "节点1 端力");
    assert_rel(tables[0][0].local[1], k * phi, 1e-10, "节点2 端力");

    let reactions = forces.reactions.as_ref().expect("反力表应可用");
    assert_eq!(reactions[0].len(), model.n_dofs());
    assert_rel(reactions[0][0], -k * phi, 1e-10, "固定端反力");
    // 自由节点不是反力自由度：即使 K·φ 在自由节点非零（惯性力），反力表也保持 0。
    assert_eq!(reactions[0][1], 0.0);
    // 自由节点平衡：K·φ = ω²·M·φ。
    let omega2 = modal.eigenvalues[0];
    assert_rel(
        modal.modes[0][1] * m * omega2,
        k * phi,
        1e-10,
        "自由节点平衡",
    );
}

/// 悬臂框架：逐模端力必须等于"把该阶振型当作静力位移"时的端力恢复
/// （线性单元、无自重 / 预应力时 `f = K·φ`）；固定端反力等于 `K·φ` 在约束分量。
#[test]
fn cantilever_frame_per_mode_forces_match_static_recovery() {
    let (l, e, a, i, rho) = (6.0, 200e9, 0.01, 1.0e-3, 7850.0);
    let n = 6usize;
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], e, a, i).with_density(rho),
            ))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();

    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(modal.converged);
    let forces = recover_modal_forces(&model, &modal).unwrap();
    let tables = forces.element_forces.as_ref().expect("端力表应可用");
    assert_eq!(tables.len(), 2);
    let reactions = forces.reactions.as_ref().expect("反力表应可用");
    assert_eq!(forces.reaction_dofs, vec![0, 1, 2]);

    for j in 0..2 {
        let (f_int, efs) = recover_element_forces(&model, &modal.modes[j]).unwrap();
        assert_eq!(tables[j].len(), efs.len());
        for (got, expect) in tables[j].iter().zip(efs.iter()) {
            assert_eq!(got.element_id, expect.element_id);
            assert_eq!(got.local.len(), expect.local.len());
            for (g, x) in got.local.iter().zip(expect.local.iter()) {
                let scale = x.abs().max(1.0);
                assert!(
                    (g - x).abs() <= 1e-9 * scale,
                    "第 {j} 阶单元 {} 端力 {g} ≠ 静力恢复 {x}",
                    got.element_id
                );
            }
        }
        for &d in &forces.reaction_dofs {
            let scale = f_int[d].abs().max(1.0);
            assert!(
                (reactions[j][d] - f_int[d]).abs() <= 1e-9 * scale,
                "第 {j} 阶反力自由度 {d}: {} ≠ {}",
                reactions[j][d],
                f_int[d]
            );
        }
        // 反力表只在反应自由度非零（约束之外的分量保持 0）。
        for (d, &v) in reactions[j].iter().enumerate() {
            if !forces.reaction_dofs.contains(&d) {
                assert_eq!(v, 0.0, "非反力自由度 {d} 应为 0");
            }
        }
    }
}

/// 弹簧支座反力本轮不纳入：反力表只覆盖显式约束自由度，弹簧自由度列入
/// `omitted_reaction_dofs`，且 `omitted` 有 `spring-reactions` 说明；端力照常恢复。
#[test]
fn spring_reactions_are_explicitly_omitted() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model.add_spring(2, 0, 2.0e5).unwrap();

    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let forces = recover_modal_forces(&model, &modal).unwrap();
    assert_eq!(forces.reaction_dofs, vec![0]);
    assert_eq!(forces.omitted_reaction_dofs, vec![1]);
    assert!(has_omission(&forces, "spring-reactions"));
    let reactions = forces.reactions.as_ref().expect("反力表应可用");
    assert_eq!(
        reactions[0][1], 0.0,
        "弹簧自由度的反力项是省略值，不是 0 反力"
    );
    assert!(forces.element_forces.is_some(), "端力仍应恢复");
    // 固定端反力 = 单元轴力的固定端分量（弹簧不产生单元端力）。
    let phi = modal.modes[0][1];
    let k = e * a / l;
    assert_rel(reactions[0][0], -k * phi, 1e-10, "固定端反力");
}

/// 壳单元端力按静力同口径（全局节点分量）恢复；壳应力 / von Mises 显式不提供。
#[test]
fn shell_element_forces_recovered_and_stresses_explicitly_omitted() {
    let (e, nu, t, rho) = (200e9, 0.3, 0.1, 7850.0);
    let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
    let mut model = Model::new(6);
    for (k, p) in coords.iter().enumerate() {
        model.add_node(k as u32 + 1, *p).unwrap();
    }
    model
        .add_element(Box::new(
            Shell3::new(1, [1, 2, 3], e, nu, t).with_density(rho),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();

    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(modal.converged);
    let forces = recover_modal_forces(&model, &modal).unwrap();
    let tables = forces.element_forces.as_ref().expect("端力表应可用");
    assert_eq!(tables.len(), 2);
    for table in tables {
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].element_id, 1);
        assert_eq!(table[0].local.len(), 18, "壳端力为全局节点分量（6×3）");
        assert!(
            table[0].local.iter().any(|v| v.abs() > 1e-9),
            "壳模态端力不应全零"
        );
    }
    assert!(has_omission(&forces, "element-stresses"));
    assert!(has_omission(&forces, "von-mises"));
    assert_eq!(forces.reaction_dofs.len(), 12);
}

fn empty_modal_result() -> ModalResult {
    ModalResult {
        eigenvalues: Vec::new(),
        frequencies: Vec::new(),
        modes: Vec::new(),
        iterations: 0,
        converged: true,
        participation: None,
        total_ms: 0.0,
        auto_constrained: Vec::new(),
        auto_local_axes: Vec::new(),
    }
}

/// F-05：`solve_modal_with_forces` 应是 `solve_modal` 的超集，逐模力与独立
/// `recover_modal_forces` 的结果一致（同一模型、同一参考构形）。
#[test]
fn solve_modal_with_forces_matches_solve_then_recover() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    let opts = ModalOptions {
        num_modes: 1,
        ..Default::default()
    };
    let (modal, forces) = solve_modal_with_forces(&model, &opts).unwrap();
    let reference = recover_modal_forces(&model, &modal).unwrap();
    assert_eq!(forces.num_modes, reference.num_modes);
    assert_eq!(forces.reaction_dofs, reference.reaction_dofs);
    assert_eq!(forces.omitted.len(), reference.omitted.len());
    let got = forces.element_forces.as_ref().expect("端力表应可用");
    let expect = reference.element_forces.as_ref().expect("端力表应可用");
    assert_eq!(got.len(), expect.len());
    for (a, b) in got.iter().zip(expect.iter()) {
        assert_eq!(a.len(), b.len());
        for (fa, fb) in a.iter().zip(b.iter()) {
            assert_eq!(fa.element_id, fb.element_id);
            assert_eq!(fa.local.len(), fb.local.len());
            for (va, vb) in fa.local.iter().zip(fb.local.iter()) {
                assert_eq!(va, vb, "同一参考构形下两条路径的逐模端力应一致");
            }
        }
    }
}

/// B-08：默认上限必须覆盖问题复现中的 2,206,560 个标量；显式
/// `ModalOptions::force_max_scalars` 仍可收紧并触发整表省略。
#[test]
fn modal_force_cap_option_is_honored_and_default_covers_reported_size() {
    assert!(
        std::hint::black_box(fem_core::modal::MODAL_FORCE_MAX_SCALARS) >= 2_206_560,
        "B-08 复现的 40 阶 × 4,085 根杆件端力表为 2,206,560 个标量，默认上限不得低于它"
    );

    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    let (_modal, forces) = solve_modal_with_forces(
        &model,
        &ModalOptions {
            num_modes: 1,
            force_max_scalars: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        forces.element_forces.is_none(),
        "显式上限 1 必须让整张端力表省略"
    );
    assert!(has_omission(&forces, "mode-element-forces"));
    assert!(
        forces.reactions.is_none(),
        "显式上限 1 也必须让整张反力表省略"
    );
    assert!(has_omission(&forces, "mode-reactions"));
}

/// F-17：恢复入口必须复用 `solve_modal` 的全部 6 项能力守卫。
#[test]
fn modal_force_recovery_rejects_every_unsupported_modal_feature() {
    fn assert_rejected(label: &str, model: &Model) {
        let err = recover_modal_forces(model, &empty_modal_result())
            .expect_err(&format!("{label}: 恢复入口必须拒绝该模型"));
        assert_eq!(
            err.code(),
            "NOT_IMPLEMENTED",
            "{label}: 应报 NOT_IMPLEMENTED，实际 {err:?}"
        );
    }

    // 1) hex8_tl（几何非线性实体）
    let mut m = Model::new(3);
    m.elements.push(Box::new(Hex8TL::new(
        1,
        [1, 2, 3, 4, 5, 6, 7, 8],
        200e9,
        0.3,
    )));
    assert_rejected("hex8_tl", &m);

    // 2) 张拉膜
    let mut m = Model::new(3);
    m.elements.push(Box::new(TensionMembrane4::new(
        1,
        [1, 2, 3, 4],
        200e9,
        0.3,
        0.01,
    )));
    assert_rejected("tension_membrane4", &m);

    // 3) hex8_j2（材料非线性实体）
    let mut m = Model::new(3);
    m.elements.push(Box::new(Hex8J2::new(
        1,
        [1, 2, 3, 4, 5, 6, 7, 8],
        200e9,
        0.3,
        235e6,
        2e9,
    )));
    assert_rejected("hex8_j2", &m);

    // 4) 共旋纯板
    let mut m = Model::new(6);
    m.elements.push(Box::new(Plate4Corotational::new(
        1,
        [1, 2, 3, 4],
        200e9,
        0.3,
        0.1,
    )));
    assert_rejected("plate4_corotational", &m);

    // 5) 结点局部坐标轴
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]])
        .unwrap();
    assert_rejected("node_axes", &m);

    // 6) MPC（刚性连接）
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_rigid_link(1, 2).unwrap();
    assert_rejected("mpc", &m);
}

/// F-17：振型与悬链线参考位移的非有限值必须被拒绝，不能把 NaN 传进恢复。
#[test]
fn modal_force_recovery_rejects_non_finite_modes_and_reference() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();

    let mut bad_modes = modal.modes.clone();
    bad_modes[0][1] = f64::NAN;
    let err = recover_modal_forces_with_reference(
        &model,
        &bad_modes,
        &modal.auto_local_axes,
        None,
        fem_core::modal::MODAL_FORCE_MAX_SCALARS,
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err:?}");

    let n = model.n_dofs();
    let mut bad_reference = vec![0.0; n];
    bad_reference[1] = f64::INFINITY;
    let err = recover_modal_forces_with_reference(
        &model,
        &modal.modes,
        &modal.auto_local_axes,
        Some(&bad_reference),
        fem_core::modal::MODAL_FORCE_MAX_SCALARS,
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err:?}");
}

/// F-05：带悬链线预加载的模型走 `solve_modal_with_forces`（只求一次参考构形）
/// 与"先求模态再独立恢复"的结果应一致，且逐模端力有限。
#[test]
fn solve_modal_with_forces_handles_catenary_preload() {
    let (e, a, rho) = (2.0e11, 1.0e-3, 7850.0);
    let mut model = Model::new(2);
    for (id, x) in [(1u32, 0.0), (2, 10.0), (3, 20.0)] {
        model.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    for c in 0..2 {
        model.set_constraint(1, c, 0.0).unwrap();
        model.set_constraint(3, c, 0.0).unwrap();
    }
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        let el = CatenaryCable::new(id, [n1, n2], e, a, 10.5, 2)
            .with_density(rho)
            .with_distributed_load([0.0, -600.0, 0.0]);
        model.add_element(Box::new(el)).unwrap();
    }
    let opts = ModalOptions {
        num_modes: 2,
        ..Default::default()
    };
    let (modal, forces) = solve_modal_with_forces(&model, &opts).unwrap();
    assert!(modal.converged);
    let standalone = recover_modal_forces(&model, &modal).unwrap();
    let got = forces.element_forces.as_ref().expect("端力表应可用");
    let expect = standalone.element_forces.as_ref().expect("端力表应可用");
    assert_eq!(got.len(), expect.len());
    for (table_a, table_b) in got.iter().zip(expect.iter()) {
        for (fa, fb) in table_a.iter().zip(table_b.iter()) {
            assert_eq!(fa.element_id, fb.element_id);
            assert_eq!(fa.local.len(), fb.local.len());
            for (va, vb) in fa.local.iter().zip(fb.local.iter()) {
                assert!(va.is_finite(), "逐模端力必须有限：{va}");
                let scale = vb.abs().max(1.0);
                assert!(
                    (va - vb).abs() <= 1e-9 * scale,
                    "同一次参考构形下两条路径应一致：{va} vs {vb}"
                );
            }
        }
    }
}

/// ADR-0079 A-07：模态参数校验在内核入口统一拦截非法值与无有效质量模型。
#[test]
fn modal_rejects_invalid_options_and_zero_mass_model() {
    use fem_core::FemError;

    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();

    // 无有效质量模型应报错而非静默返回 0 Hz
    let zero_mass = solve_modal(&model, &ModalOptions::default()).unwrap_err();
    assert!(
        matches!(zero_mass, FemError::Invalid(_)),
        "expected Invalid for zero-mass model, got {zero_mass:?}"
    );

    model.add_nodal_mass(2, 0, 1000.0).unwrap();

    for (label, opts) in [
        (
            "num_modes=0",
            ModalOptions {
                num_modes: 0,
                ..Default::default()
            },
        ),
        (
            "max_iter=0",
            ModalOptions {
                max_iter: 0,
                ..Default::default()
            },
        ),
        (
            "tol=0",
            ModalOptions {
                tol: 0.0,
                ..Default::default()
            },
        ),
        (
            "tol=-1e-6",
            ModalOptions {
                tol: -1e-6,
                ..Default::default()
            },
        ),
        (
            "tol=NaN",
            ModalOptions {
                tol: f64::NAN,
                ..Default::default()
            },
        ),
        (
            "tol=Inf",
            ModalOptions {
                tol: f64::INFINITY,
                ..Default::default()
            },
        ),
    ] {
        let err = solve_modal(&model, &opts).unwrap_err();
        assert!(
            matches!(err, FemError::InvalidOptions(_)),
            "{label} should return InvalidOptions, got {err:?}"
        );
    }
}
