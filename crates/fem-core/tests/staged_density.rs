//! **施工阶段自重**（`beginStage(gravity)` + 单元 `density`）的验收测试。
//!
//! 背景缺陷：wasm 的 `StagedElem::build` 从不调 `with_density(...)`，而
//! `Frame3D::self_weight` 在 `density <= 0` 时直接返回零 —— 于是
//! `beginStage(9.8)` 会**静默丢掉整阶段自重**。本文件钉住三件事：
//!
//! 1. 三类**支持密度**的单元（`Frame3D` / `Truss` / `Cable`）的阶段自重反力
//!    严格等于 `ρ·A·L·g`（相对误差 < 1e-9）；
//! 2. 与"把自重折算成结点力"的模型结果一致（位移/反力 < 1e-9）——"不丢荷载"
//!    的硬证据；
//! 3. 三类**不支持自重**的单元（`Frame3DCorotational` / `TrussCorotational` /
//!    `Frame3DPlastic`）在 `density > 0` 且 `gravity ≠ 0` 时显式报
//!    `NOT_IMPLEMENTED`（消息说清"不支持自重"），**绝不静默返回零**；
//!    `gravity = 0` 时保持历史行为（能用）。
//!
//! 另外验证"阶段自重只作用于**本阶段新激活**单元"（多阶段不重复计数）。

use fem_core::analysis::Loads;
use fem_core::element::cable::Cable;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::model::Model;
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};

const E: f64 = 200e9;
const A: f64 = 0.01;
const IY: f64 = 1e-4;
const IZ: f64 = 1e-4;
const J: f64 = 1e-4;
const NU: f64 = 0.3;
const RHO: f64 = 7850.0;
const GRAV: f64 = 9.81;
const L: f64 = 3.0;

fn opts() -> StagedNonlinearOptions {
    StagedNonlinearOptions {
        max_iter: 40,
        tolerance: 1e-10,
        substeps: 4,
    }
}

/// 单位长度自重。
fn w() -> f64 {
    RHO * A * GRAV
}

/// 一根杆的总重 `ρ·A·L·g`。
fn total_weight() -> f64 {
    w() * L
}

fn dof(model: &Model, node: u32, comp: usize) -> usize {
    let pos = model.node_pos(node).unwrap();
    model.dof_index(pos, comp)
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}（相对误差 {:.3e} > {tol:.1e}）",
        (actual - expected).abs() / scale
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(*a, *b, tol, &format!("{what}[{i}]"));
    }
}

// ======================================================================
// 1. 三类支持密度的单元：阶段自重反力 = ρ·A·L·g
// ======================================================================

/// 竖直悬臂柱（Frame3D），柱底固定：阶段 1 只受自重。
fn frame3d_column(density: f64) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, L]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_density(density),
    ))
    .unwrap();
    m
}

#[test]
fn frame3d_stage_self_weight_reaction_is_rho_a_l_g() {
    let m = frame3d_column(RHO);
    let loads = Loads::new();
    let r = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: GRAV,
        }],
        &opts(),
    )
    .unwrap();
    // 支座对结构的力沿 +z（托住整根柱）
    assert_close(
        r.stages[0].reactions[dof(&m, 1, 2)],
        total_weight(),
        1e-9,
        "Frame3D 阶段自重反力 Rz",
    );
    // 其余分量无荷载
    for c in [0usize, 1, 3, 4, 5] {
        assert_close(
            r.stages[0].reactions[dof(&m, 1, c)],
            0.0,
            1e-9,
            "Frame3D 附带反力",
        );
    }
}

/// 竖直桁架（3D），柱底固定。
fn truss_column(density: f64) -> Model {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, L]).unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    // 单根竖直桁架只有轴向刚度：自由端横向必须约束，否则整体方程奇异
    m.fix(2, &[0, 1]).unwrap();
    m.add_element(Box::new(
        Truss::new(1, [1, 2], E, A, 3).with_density(density),
    ))
    .unwrap();
    m
}

#[test]
fn truss_stage_self_weight_reaction_is_rho_a_l_g() {
    let m = truss_column(RHO);
    let loads = Loads::new();
    let r = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: GRAV,
        }],
        &opts(),
    )
    .unwrap();
    assert_close(
        r.stages[0].reactions[dof(&m, 1, 2)],
        total_weight(),
        1e-9,
        "Truss 阶段自重反力 Rz",
    );
    for c in [0usize, 1] {
        assert_close(
            r.stages[0].reactions[dof(&m, 1, c)],
            0.0,
            1e-9,
            "Truss 附带反力",
        );
    }
}

/// 竖直悬挂索：结点 1 在上（固定），结点 2 在下（自由）。
fn cable_column(density: f64) -> Model {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, L]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_element(Box::new(
        Cable::new(1, [1, 2], E, A, 3).with_density(density),
    ))
    .unwrap();
    m
}

#[test]
fn cable_stage_self_weight_reaction_is_rho_a_l_g() {
    let m = cable_column(RHO);
    let loads = Loads::new();
    let r = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: GRAV,
        }],
        &opts(),
    )
    .unwrap();
    assert_close(
        r.stages[0].reactions[dof(&m, 1, 2)],
        total_weight(),
        1e-9,
        "Cable 阶段自重反力 Rz",
    );
    assert!(
        r.stages[0].displacements[dof(&m, 2, 2)] < 0.0,
        "悬挂索自由端应向下位移（受拉），实际 {:.3e}",
        r.stages[0].displacements[dof(&m, 2, 2)]
    );
}

// ======================================================================
// 2. 与"把自重折算成结点力"一致（不丢荷载的硬证据）
// ======================================================================

#[test]
fn frame3d_gravity_matches_equivalent_nodal_forces() {
    // 水平悬臂梁（沿 +x，固定端在结点 1）：自重的等效结点力含**端弯矩**，
    // 所以折算值直接取自重的 `Element::self_weight` 向量（这就是"折算"）。
    let mut with_gravity = Model::new(6);
    let mut with_nodal = Model::new(6);
    for (id, x) in [(1u32, 0.0), (2, L)] {
        with_gravity.add_node(id, [x, 0.0, 0.0]).unwrap();
        with_nodal.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    with_gravity.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    with_nodal.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let el = Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_density(RHO);
    with_gravity.add_element(Box::new(el.clone())).unwrap();
    // 折算模型：同一截面但**无密度**（自重已经变成外力，避免重复计入）
    with_nodal
        .add_element(Box::new(Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J)))
        .unwrap();

    // 折算：在 u = 0、原坐标上调用 self_weight，把 12 个全局分量当集中荷载。
    let coords = [[0.0, 0.0, 0.0], [L, 0.0, 0.0]];
    let dofs: Vec<usize> = (0..12).collect();
    let u0 = vec![0.0f64; 12];
    let ctx = ElemCtx {
        coords: &coords,
        u: &u0,
        dof_index: &dofs,
    };
    let sw = el.self_weight(&ctx, GRAV).unwrap();
    let total: f64 = sw.iter().filter(|v| **v != 0.0).sum(); // 仅用于确认非零
    assert!(total.abs() > 0.0, "自重等效结点力不应全零");
    let mut loads = Loads::new();
    for (a, &d) in dofs.iter().enumerate() {
        if sw[a] != 0.0 {
            let pos = d / 6;
            let comp = d % 6;
            loads.insert((pos as u32 + 1, comp), sw[a]);
        }
    }

    let r_grav = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &with_gravity,
            loads: &Loads::new(),
            gravity: GRAV,
        }],
        &opts(),
    )
    .unwrap();
    let r_nodal = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &with_nodal,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(),
    )
    .unwrap();

    assert_vec_close(
        &r_grav.stages[0].displacements,
        &r_nodal.stages[0].displacements,
        1e-9,
        "Frame3D 自重 vs 等效结点力：位移",
    );
    assert_vec_close(
        &r_grav.stages[0].reactions,
        &r_nodal.stages[0].reactions,
        1e-9,
        "Frame3D 自重 vs 等效结点力：反力",
    );
    // 反力合力 = 总重（固定端托住整根水平梁）
    assert_close(
        r_grav.stages[0].reactions[dof(&with_gravity, 1, 2)].abs(),
        total_weight(),
        1e-9,
        "Frame3D 水平梁自重反力合力",
    );
}

#[test]
fn truss_and_cable_gravity_match_equivalent_nodal_forces() {
    // 竖直杆（桁架 / 索）：自重等效结点力就是两端 `ρ·A·L·g/2`。
    let half = 0.5 * total_weight();
    for kind in ["truss", "cable"] {
        let mut wg = Model::new(3);
        let mut wn = Model::new(3);
        // 桁架可受压：底端固定即可；索只受拉，必须**悬挂**（顶端固定、下端自由），
        // 否则自重会把自由端往下压成松弛状态、没有平衡解。
        let (fixed_xyz, free_xyz) = if kind == "truss" {
            ([0.0, 0.0, 0.0], [0.0, 0.0, L])
        } else {
            ([0.0, 0.0, L], [0.0, 0.0, 0.0])
        };
        for m in [&mut wg, &mut wn] {
            m.add_node(1, fixed_xyz).unwrap();
            m.add_node(2, free_xyz).unwrap();
            m.fix(1, &[0, 1, 2]).unwrap();
            if kind == "truss" {
                // 竖直桁架只有轴向刚度：自由端横向约束
                m.fix(2, &[0, 1]).unwrap();
            }
        }
        if kind == "truss" {
            wg.add_element(Box::new(Truss::new(1, [1, 2], E, A, 3).with_density(RHO)))
                .unwrap();
            wn.add_element(Box::new(Truss::new(1, [1, 2], E, A, 3)))
                .unwrap();
        } else {
            wg.add_element(Box::new(Cable::new(1, [1, 2], E, A, 3).with_density(RHO)))
                .unwrap();
            wn.add_element(Box::new(Cable::new(1, [1, 2], E, A, 3)))
                .unwrap();
        }
        let mut loads = Loads::new();
        loads.insert((1, 2), -half);
        loads.insert((2, 2), -half);
        let r_grav = solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &wg,
                loads: &Loads::new(),
                gravity: GRAV,
            }],
            &opts(),
        )
        .unwrap();
        let r_nodal = solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &wn,
                loads: &loads,
                gravity: 0.0,
            }],
            &opts(),
        )
        .unwrap();
        assert_vec_close(
            &r_grav.stages[0].displacements,
            &r_nodal.stages[0].displacements,
            1e-9,
            &format!("{kind} 自重 vs 等效结点力：位移"),
        );
        assert_vec_close(
            &r_grav.stages[0].reactions,
            &r_nodal.stages[0].reactions,
            1e-9,
            &format!("{kind} 自重 vs 等效结点力：反力"),
        );
        // 这两类单元的端力是**全局分量**且不扣分布荷载，所以逐位可比。
        let fg = &r_grav.stages[0].element_forces[0].local;
        let fn_ = &r_nodal.stages[0].element_forces[0].local;
        assert_vec_close(fg, fn_, 1e-9, &format!("{kind} 端力"));
    }
}

// ======================================================================
// 3. 阶段自重只作用于本阶段新激活单元（不重复计数）
// ======================================================================

#[test]
fn stage_gravity_applies_only_to_elements_born_in_that_stage() {
    // 两个首尾相接的 Frame3D 单元（3 m + 3 m），分两阶段出生。
    let mut m1 = Model::new(6);
    m1.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m1.add_node(2, [0.0, 0.0, L]).unwrap();
    m1.add_node(3, [0.0, 0.0, 2.0 * L]).unwrap();
    m1.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m1.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_density(RHO),
    ))
    .unwrap();

    let mut m2 = Model::new(6);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [0.0, 0.0, L]).unwrap();
    m2.add_node(3, [0.0, 0.0, 2.0 * L]).unwrap();
    m2.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m2.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_density(RHO),
    ))
    .unwrap();
    m2.add_element(Box::new(
        Frame3D::new(2, [2, 3], E, NU, A, IY, IZ, J).with_density(RHO),
    ))
    .unwrap();

    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &Loads::new(),
                gravity: GRAV,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &Loads::new(),
                gravity: GRAV,
            },
        ],
        &opts(),
    )
    .unwrap();

    // 阶段 1：一根柱的重量。
    assert_close(
        r.stages[0].reactions[dof(&m1, 1, 2)],
        total_weight(),
        1e-9,
        "阶段 1 反力 = 一根柱重",
    );
    // 阶段 2：两根柱的重量（阶段 1 的自重**不重复**计入）。
    assert_close(
        r.stages[1].reactions[dof(&m2, 1, 2)],
        2.0 * total_weight(),
        1e-9,
        "阶段 2 反力 = 两根柱重（不重复计数）",
    );
}

// ======================================================================
// 4. 不支持自重的单元：显式 NOT_IMPLEMENTED（绝不静默丢荷载）
// ======================================================================

fn assert_not_implemented_self_weight(m: &Model, gravity: f64, must_contain: &[&str]) -> String {
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: m,
            loads: &Loads::new(),
            gravity,
        }],
        &opts(),
    )
    .expect_err("density > 0 的共旋/塑性单元在非零重力下必须显式报错，不能静默丢自重");
    let msg = match &e {
        FemError::NotImplemented(m) => m.to_string(),
        other => panic!("期望 NOT_IMPLEMENTED，实际 {other:?}"),
    };
    for needle in must_contain {
        assert!(
            msg.contains(needle),
            "错误消息应包含「{needle}」，实际：{msg}"
        );
    }
    msg
}

#[test]
fn corotational_frame_self_weight_is_explicitly_rejected() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, L]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_element(Box::new(
        Frame3DCorotational::new(1, [1, 2], E, NU, A, IY, IZ, J).with_density(RHO),
    ))
    .unwrap();
    let msg = assert_not_implemented_self_weight(&m, GRAV, &["共旋", "不支持自重"]);
    assert!(msg.contains("addFrame3D"), "消息应给出替代入口：{msg}");

    // gravity = 0 时保持历史行为：能用（密度只是"潜在自重"）。
    let r = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &Loads::new(),
            gravity: 0.0,
        }],
        &opts(),
    )
    .unwrap();
    assert_eq!(r.stages[0].iterations, 0);
    assert!(r.stages[0].reactions.iter().all(|v| *v == 0.0));
}

#[test]
fn corotational_truss_self_weight_is_explicitly_rejected() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, L]).unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_element(Box::new(
        TrussCorotational::new(1, [1, 2], E, A, 3).with_density(RHO),
    ))
    .unwrap();
    let msg = assert_not_implemented_self_weight(&m, GRAV, &["共旋", "不支持自重"]);
    assert!(msg.contains("addTruss"), "消息应给出替代入口：{msg}");
}

#[test]
fn plastic_hinge_self_weight_is_explicitly_rejected() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, L]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, J)
            .with_hinges(1e9, 1e9, 1e9, 1e9)
            .with_density(RHO),
    ))
    .unwrap();
    let msg = assert_not_implemented_self_weight(&m, GRAV, &["塑性铰", "不支持自重"]);
    assert!(msg.contains("addFrame3D"), "消息应给出替代入口：{msg}");
}
