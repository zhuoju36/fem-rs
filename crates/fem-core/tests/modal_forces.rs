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
use fem_core::element::frame2d::Frame2D;
use fem_core::element::shell3::Shell3;
use fem_core::element::truss::Truss;
use fem_core::modal::{recover_modal_forces, solve_modal, ModalForces, ModalOptions};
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
