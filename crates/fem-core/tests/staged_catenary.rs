//! 悬链线索（`CatenaryCable`）的施工阶段验收。
//!
//! 这里钉住二期扩展里最容易做错的四件事：
//!
//! 1. 单阶段 + 阶段自重 = 一次性分析（同模型、同自重、同荷载）；
//! 2. 阶段自重只加在**出生阶段**，后续阶段导入同一 id 的状态时不能重复加；
//! 3. 后续阶段出生的悬链线索，无应力原长按**实际安装弦长**重算，而不是继续
//!    用设计构形的弦长（`u_act` 的位移平移对悬链线不适用）；
//! 4. 出生准备幂等（同一模型重复求解不会把原长越缩越短）。

use fem_core::analysis::Loads;
use fem_core::element::catenary::CatenaryCable;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};

const E: f64 = 2.0e11;
const A: f64 = 1.2e-3;
const RHO: f64 = 7_850.0;
const GRAV: f64 = 9.81;

/// 2D 两段悬链线索：两端固定、中间自由。`with_gravity` 决定死荷载是否在
/// 单元上手工设置（一次性路径）；施工阶段路径由出生钩子按 `gravity` 添加。
fn two_element_chain(with_gravity: bool, with_prop_load: bool) -> Model {
    let span = 20.0;
    let l_s_total = 20.1;
    let mut m = Model::new(2);
    for (id, x) in [(1u32, 0.0), (2, 0.5 * span), (3, span)] {
        m.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    for c in 0..2 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        let mut el = CatenaryCable::new(id, [n1, n2], E, A, 0.5 * l_s_total, 2).with_density(RHO);
        if with_gravity {
            el = el.with_gravity_self_weight(GRAV);
        }
        if with_prop_load {
            el = el.with_distributed_load([0.0, -120.0, 0.0]);
        }
        m.add_element(Box::new(el)).unwrap();
    }
    m
}

fn dof(model: &Model, node: u32, comp: usize) -> usize {
    let pos = model.node_pos(node).unwrap();
    model.dof_index(pos, comp)
}

fn staged_opts() -> StagedNonlinearOptions {
    StagedNonlinearOptions {
        max_iter: 60,
        tolerance: 1e-11,
        substeps: 10,
    }
}

fn equivalent_nonlinear_opts(o: &StagedNonlinearOptions) -> NonlinearOptions {
    NonlinearOptions {
        max_iter: o.max_iter,
        tol: o.tolerance,
        energy_tol: 1e-10,
        load_steps: o.substeps,
        max_cutbacks: 8,
    }
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= tol,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}（相对误差 {err:.3e} > {tol:.1e}）"
    );
}

#[test]
fn single_stage_catenary_with_self_weight_matches_one_shot() {
    let staged_model = two_element_chain(false, true);
    let mut loads = Loads::new();
    loads.insert((2, 1), -3_000.0);

    let o = staged_opts();
    let staged = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &staged_model,
            loads: &loads,
            gravity: GRAV,
        }],
        &o,
    )
    .unwrap();
    assert!(staged.converged);

    let one_shot_model = two_element_chain(true, true);
    let one =
        solve_static_nonlinear(&one_shot_model, &loads, &equivalent_nonlinear_opts(&o)).unwrap();
    assert!(one.converged);

    for (a, b) in staged.stages[0]
        .displacements
        .iter()
        .zip(one.displacements.iter())
    {
        assert_rel(*a, *b, 1e-8, "位移");
    }
    for (a, b) in staged.stages[0].reactions.iter().zip(one.reactions.iter()) {
        assert_rel(*a, *b, 1e-8, "反力");
    }
}

/// 两个不连通的固定端悬链线索；阶段 2 只新增第二根。每根都只应在自己的
/// 出生阶段加一次自重。
#[test]
fn staged_catenary_self_weight_not_repeated_across_stages() {
    let span = 10.0;
    let l_s = 10.1;
    let mut stage0 = Model::new(2);
    let mut stage1 = Model::new(2);
    for m in [&mut stage0, &mut stage1] {
        for (id, x, y) in [
            (1u32, 0.0, 0.0),
            (2, span, 0.0),
            (3, 0.0, 20.0),
            (4, span, 20.0),
        ] {
            m.add_node(id, [x, y, 0.0]).unwrap();
        }
        for node in 1..=4 {
            for c in 0..2 {
                m.set_constraint(node, c, 0.0).unwrap();
            }
        }
    }
    let add_cable = |m: &mut Model, id: u32, n1: u32, n2: u32| {
        m.add_element(Box::new(
            CatenaryCable::new(id, [n1, n2], E, A, l_s, 2).with_density(RHO),
        ))
        .unwrap();
    };
    add_cable(&mut stage0, 1, 1, 2);
    add_cable(&mut stage1, 1, 1, 2);
    add_cable(&mut stage1, 2, 3, 4);

    let loads = Loads::new();
    let o = staged_opts();
    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &stage0,
                loads: &loads,
                gravity: GRAV,
            },
            StagedNonlinearStage {
                model: &stage1,
                loads: &loads,
                gravity: GRAV,
            },
        ],
        &o,
    )
    .unwrap();
    assert!(r.converged);

    let weight = RHO * A * l_s * GRAV;
    let sum_y =
        |reactions: &[f64]| -> f64 { (1..=4).map(|node| reactions[dof(&stage1, node, 1)]).sum() };
    assert_rel(
        sum_y(&r.stages[0].reactions),
        weight,
        1e-8,
        "阶段 1 竖向反力 = 第一根索自重",
    );
    assert_rel(
        sum_y(&r.stages[1].reactions),
        2.0 * weight,
        1e-8,
        "阶段 2 竖向反力 = 两根索自重（旧索不重复计）",
    );
}

/// 阶段 0 只有左半索、右端悬空；阶段 1 才把右半索接到固定右支座。
/// 右半索出生时的无应力原长必须按节点 2 的实际安装位置重算。
#[test]
fn catenary_born_later_uses_installed_chord_for_unstressed_length() {
    let span = 10.0;
    let l_s = 5.0;
    let mut stage0 = Model::new(2);
    let mut stage1 = Model::new(2);
    for m in [&mut stage0, &mut stage1] {
        for (id, x) in [(1u32, 0.0), (2, 5.0), (3, span)] {
            m.add_node(id, [x, 0.0, 0.0]).unwrap();
        }
        for c in 0..2 {
            m.set_constraint(1, c, 0.0).unwrap();
            m.set_constraint(3, c, 0.0).unwrap();
        }
    }
    let mk = |id: u32, n1: u32, n2: u32| {
        CatenaryCable::new(id, [n1, n2], E, A, l_s, 2).with_density(0.0)
    };
    stage0.add_element(Box::new(mk(1, 1, 2))).unwrap();
    stage1.add_element(Box::new(mk(1, 1, 2))).unwrap();
    stage1.add_element(Box::new(mk(2, 2, 3))).unwrap();

    let mut loads0 = Loads::new();
    loads0.insert((2, 1), -2_000.0);
    let loads1 = Loads::new();
    let o = staged_opts();
    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &stage0,
                loads: &loads0,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &stage1,
                loads: &loads1,
                gravity: 0.0,
            },
        ],
        &o,
    )
    .unwrap();
    assert!(r.converged);

    let ux = r.stages[0].displacements[dof(&stage0, 2, 0)];
    let uy = r.stages[0].displacements[dof(&stage0, 2, 1)];
    let installed = ((span - 5.0 - ux).powi(2) + uy * uy).sqrt();
    assert!(
        (installed - l_s).abs() > 1e-6,
        "夹具必须让节点 2 移离设计位置，否则本测试测不到原长重算（installed={installed}）"
    );

    let born = stage1
        .elements
        .iter()
        .find(|el| el.id() == 2)
        .expect("阶段 1 缺少新索 2");
    let state = born.export_stage_state().expect("悬链线索必须导出阶段状态");
    assert_eq!(state.len(), 4);
    // eps0 = 0、设计弦长 = 5：出生后 L_s 应等于实际安装弦长。
    assert_rel(state[0], installed, 1e-10, "出生索的无应力原长");
}

#[test]
fn catenary_birth_preparation_is_idempotent() {
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    for c in 0..2 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }
    let cable = CatenaryCable::new(1, [1, 2], E, A, 5.0, 2).with_density(RHO);
    m.add_element(Box::new(cable)).unwrap();
    let el = &m.elements[0];
    let coords = m.element_coords(el.as_ref()).unwrap();
    let dof_index = m.element_dof_indices(el.as_ref()).unwrap();
    // 给节点 2 一个假安装位移 x=1、y=2（节点 1 约束为 0）。
    let mut u = vec![0.0; m.n_dofs()];
    u[dof_index[2]] = 1.0;
    u[dof_index[3]] = 2.0;
    let ctx = fem_core::element::ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    el.staged_prepare_birth(&ctx, GRAV).unwrap();
    el.staged_prepare_birth(&ctx, GRAV).unwrap();
    let state = el.export_stage_state().unwrap();
    let installed = ((5.0 + 1.0_f64).powi(2) + 2.0_f64.powi(2)).sqrt();
    assert_rel(state[0], installed, 1e-12, "重复调用后原长不应继续缩放");
}

#[test]
fn reusing_staged_models_resets_catenary_state_and_nonstaged_clears_it() {
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

    let span = 10.0;
    let l_s = 4.99;
    let mut stage0 = Model::new(2);
    let mut stage1 = Model::new(2);
    for m in [&mut stage0, &mut stage1] {
        for (id, x) in [(1u32, 0.0), (2, 5.0), (3, span)] {
            m.add_node(id, [x, 0.0, 0.0]).unwrap();
        }
        for c in 0..2 {
            m.set_constraint(1, c, 0.0).unwrap();
            m.set_constraint(3, c, 0.0).unwrap();
        }
        m.add_spring(2, 1, 50_000.0).unwrap();
    }
    let mk = |id: u32, n1: u32, n2: u32| {
        CatenaryCable::new(id, [n1, n2], E, A, l_s, 2).with_density(RHO)
    };
    stage0.add_element(Box::new(mk(1, 1, 2))).unwrap();
    stage1.add_element(Box::new(mk(1, 1, 2))).unwrap();
    stage1.add_element(Box::new(mk(2, 2, 3))).unwrap();

    let o = staged_opts();
    // 第一次施工阶段求解：无节点外力，只开阶段 0/1 自重
    let r1 = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &stage0,
                loads: &Loads::new(),
                gravity: GRAV,
            },
            StagedNonlinearStage {
                model: &stage1,
                loads: &Loads::new(),
                gravity: GRAV,
            },
        ],
        &o,
    )
    .unwrap();
    assert!(r1.converged);

    // 复用同一批 stage0 / stage1，改为大集中荷载 + 无自重重算：不得保留上一轮 staged_l_s / staged_dead_load！
    let mut big_load = Loads::new();
    big_load.insert((2, 1), -5_000.0);
    let r2 = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &stage0,
                loads: &big_load,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &stage1,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &o,
    )
    .unwrap();
    assert!(r2.converged);
    let ux2 = r2.stages[0].displacements[dof(&stage0, 2, 0)];
    let uy2 = r2.stages[0].displacements[dof(&stage0, 2, 1)];
    let installed = ((span - 5.0 - ux2).powi(2) + uy2 * uy2).sqrt();
    let expected_installed = l_s * (installed / (span - 5.0));
    let born = stage1
        .elements
        .iter()
        .find(|el| el.id() == 2)
        .expect("阶段 1 缺少索 2");
    let state2 = born.export_stage_state().unwrap();
    assert_rel(
        state2[0],
        expected_installed,
        1e-10,
        "复用 Model 重跑阶段求解应重算出生原长",
    );
    assert_eq!([state2[1], state2[2], state2[3]], [0.0, 0.0, 0.0]);

    // 随后把 stage1 直接交给非阶段非线性静力：必须清除上一轮 staged_l_s 残留。
    let nl = solve_static_nonlinear(
        &stage1,
        &Loads::new(),
        &NonlinearOptions {
            load_steps: 4,
            max_iter: 60,
            tol: 1e-9,
            energy_tol: 1e-10,
            max_cutbacks: 8,
        },
    )
    .unwrap();
    assert!(nl.converged);
    let cleared = born.export_stage_state().unwrap();
    assert_rel(cleared[0], l_s, 1e-12, "非阶段求解必须清掉阶段重算的原长");
}
