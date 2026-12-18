//! **弹性悬链线索单元（`CatenaryCable`）的解析对拍、收敛性与门禁测试**（ADR-0001 Stage 1）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::cable::Cable;
use fem_core::element::catenary::CatenaryCable;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::influence::{solve_influence_lines, InfluenceRequest, InfluenceResponse};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::transient::{solve_transient, TransientOptions};

fn opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        max_iter: 60,
        tol: 1e-11,
        energy_tol: 1e-12,
        max_cutbacks: 10,
    }
}

/// Irvine 水平对称弹性悬链线解析解：给定 (E, A, q, L_s, H)，返回 (跨度 L, 跨中垂度 f, 端张力 T_end)。
fn irvine_horizontal_analytic(e: f64, a: f64, q: f64, l_s: f64, h: f64) -> (f64, f64, f64) {
    let ea = e * a;
    let v = 0.5 * q * l_s;
    let l = (2.0 * h / q) * (v / h).asinh() + h * l_s / ea;
    let sag = (h / q) * ((v / h).hypot(1.0) - 1.0) + q * l_s * l_s / (8.0 * ea);
    let t_end = (h * h + v * v).sqrt();
    (l, sag, t_end)
}

/// 1. 自由中点两单元串接（从平直初态 `y = 0` 出发），在比例分布荷载下收敛至单跨 Irvine 精确解析解。
#[test]
fn two_element_catenary_from_flat_chord_matches_irvine_analytic() {
    let e = 2.0e11;
    let a = 1.2e-3;
    let q = 1_500.0; // N/m (-Y)
    let l_s_total = 124.0; // m
    let h_true = 180_000.0; // N
    let (l_span, sag_true, _) = irvine_horizontal_analytic(e, a, q, l_s_total, h_true);

    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.5 * l_span, 0.0, 0.0]).unwrap(); // 自由中点，初始无垂度
    m.add_node(3, [l_span, 0.0, 0.0]).unwrap();
    m.set_constraint(1, 0, 0.0).unwrap();
    m.set_constraint(1, 1, 0.0).unwrap();
    m.set_constraint(3, 0, 0.0).unwrap();
    m.set_constraint(3, 1, 0.0).unwrap();

    m.add_element(Box::new(
        CatenaryCable::new(1, [1, 2], e, a, 0.5 * l_s_total, 2)
            .with_distributed_load([0.0, -q, 0.0]),
    ))
    .unwrap();
    m.add_element(Box::new(
        CatenaryCable::new(2, [2, 3], e, a, 0.5 * l_s_total, 2)
            .with_distributed_load([0.0, -q, 0.0]),
    ))
    .unwrap();

    let res = solve_static_nonlinear(&m, &Loads::new(), &opts(10)).unwrap();
    assert!(res.converged);

    let mid_ux = res.displacements[m.dof_index(m.node_pos(2).unwrap(), 0)];
    let mid_uy = res.displacements[m.dof_index(m.node_pos(2).unwrap(), 1)];
    assert!(
        mid_ux.abs() < 1e-11,
        "对称跨中水平位移应为 0，实际 {mid_ux}"
    );
    assert!(
        (-mid_uy - sag_true).abs() / sag_true < 1e-10,
        "中点垂度实际={}, 解析={}",
        -mid_uy,
        sag_true
    );

    // 整体反力平衡：Rx1 + Rx3 = 0, Ry1 + Ry3 = +q * L_s_total
    let r1x = res.reactions[m.dof_index(m.node_pos(1).unwrap(), 0)];
    let r1y = res.reactions[m.dof_index(m.node_pos(1).unwrap(), 1)];
    let r3x = res.reactions[m.dof_index(m.node_pos(3).unwrap(), 0)];
    let r3y = res.reactions[m.dof_index(m.node_pos(3).unwrap(), 1)];
    assert!((r1x + h_true).abs() / h_true < 1e-10);
    assert!((r3x - h_true).abs() / h_true < 1e-10);
    assert!((r1y - 0.5 * q * l_s_total).abs() / (0.5 * q * l_s_total) < 1e-10);
    assert!((r3y - 0.5 * q * l_s_total).abs() / (0.5 * q * l_s_total) < 1e-10);
}

/// 2. 3D 不等高悬链线在恒定自重 + 自由节点集中外荷载下的整体平衡与一致收敛验证。
#[test]
fn catenary_3d_dead_weight_plus_nodal_load_satisfies_global_equilibrium() {
    let e = 1.6e11;
    let a = 1.0e-3;
    let rho = 7_850.0;
    let g = 9.81;
    let l_s_12 = 41.2;
    let l_s_23 = 42.5;

    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [40.0, 2.0, 1.0]).unwrap(); // 自由中间节点
    m.add_node(3, [80.0, -3.0, 6.0]).unwrap();
    for c in 0..3 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }

    let c1 = CatenaryCable::new(1, [1, 2], e, a, l_s_12, 3)
        .with_density(rho)
        .with_gravity_self_weight(g);
    let c2 = CatenaryCable::new(2, [2, 3], e, a, l_s_23, 3)
        .with_density(rho)
        .with_gravity_self_weight(g)
        .with_distributed_load([15.0, -25.0, -200.0]);
    m.add_element(Box::new(c1)).unwrap();
    m.add_element(Box::new(c2)).unwrap();

    let mut loads = Loads::new();
    let p_node = [500.0, -1_200.0, -15_000.0];
    for (c, &v) in p_node.iter().enumerate() {
        loads.insert((2, c), v);
    }

    let res = solve_static_nonlinear(&m, &loads, &opts(12)).unwrap();
    assert!(res.converged);

    // 全局静力平衡：ΣR + ΣF_applied + ΣW_total = 0
    let w_dead_z = -rho * a * g * (l_s_12 + l_s_23);
    let w_prop = [15.0 * l_s_23, -25.0 * l_s_23, -200.0 * l_s_23];
    let total_w = [w_prop[0], w_prop[1], w_dead_z + w_prop[2]];

    for c in 0..3 {
        let r1 = res.reactions[m.dof_index(m.node_pos(1).unwrap(), c)];
        let r3 = res.reactions[m.dof_index(m.node_pos(3).unwrap(), c)];
        let sum = r1 + r3 + p_node[c] + total_w[c];
        let scale = r1
            .abs()
            .max(r3.abs())
            .max(p_node[c].abs())
            .max(total_w[c].abs())
            .max(1.0);
        assert!(
            sum.abs() / scale < 1e-11,
            "分量 {c} 平衡残差 {sum:.3e}（R1={r1:.3e}, R3={r3:.3e}, P={}, W={}）",
            p_node[c],
            total_w[c]
        );
    }

    // 验证暖启动 solve_static_nonlinear_from 继续施加额外集中力后平衡依旧成立
    let mut loads2 = loads.clone();
    loads2.insert((2, 2), -25_000.0);
    let res2 = solve_static_nonlinear_from(&m, &loads2, &res.displacements, &opts(8)).unwrap();
    assert!(res2.converged);
    let u2_z1 = res.displacements[m.dof_index(m.node_pos(2).unwrap(), 2)];
    let u2_z2 = res2.displacements[m.dof_index(m.node_pos(2).unwrap(), 2)];
    assert!(u2_z2 < u2_z1, "增大向下集中荷载应使中点继续下挠");
}

/// 3. 收敛对照：N = 4 / 16 / 64 段直线 `Cable` 加密网格向单根 `CatenaryCable` 精确垂度收敛。
#[test]
fn segmented_straight_cables_converge_to_single_catenary_element() {
    let e = 2.0e11;
    let a = 1.0e-3;
    let q = 800.0; // N/m (-Y)
    let l_s = 51.0;
    let h_true = 90_000.0;
    let (l_span, sag_true, _) = irvine_horizontal_analytic(e, a, q, l_s, h_true);

    // 基准 1：单根 CatenaryCable 解析响应与采样垂度
    let cat_el = CatenaryCable::new(1, [1, 2], e, a, l_s, 2).with_distributed_load([0.0, -q, 0.0]);
    let cat_coords = [[0.0, 0.0, 0.0], [l_span, 0.0, 0.0]];
    let cat_u = [0.0; 4];
    let cat_ctx = ElemCtx {
        coords: &cat_coords,
        u: &cat_u,
        dof_index: &[0, 1, 2, 3],
    };
    let resp_cat = cat_el.response(&cat_ctx).unwrap();
    let rx_cat = resp_cat.end_force_1[0].abs();
    let cat_pts = cat_el.sample_points(&cat_ctx, 3).unwrap();
    let sag_cat = -cat_pts[1][1];

    assert!((rx_cat - h_true).abs() / h_true < 1e-11);
    assert!((sag_cat - sag_true).abs() / sag_true < 1e-11);

    // 基准 2：多段直线 Cable 模型（每段原长 l_s / N，初始沿等分圆弧/弦线并按 eps0 还原无应力长度）
    // 注意：直弦节点坐标间距 d0 = l_span / N，而每段真实无应力长度应为 l_s / N，
    // 即 eps0 = (l_s / N - d0) / d0 = l_s / l_span - 1.0 (> 0，代表有余长)
    let eps0 = l_s / l_span - 1.0;
    let mut prev_err = f64::INFINITY;
    for n_seg in [4usize, 16, 64] {
        let mut m = Model::new(2);
        let mut loads = Loads::new();
        let mut node_coords = Vec::with_capacity(n_seg + 1);
        for i in 0..=n_seg {
            let x = l_span * (i as f64 / n_seg as f64);
            // 给微小初始向下扰动避免平直松弛索起步零刚度
            let s = i as f64 / n_seg as f64;
            let y0 = -4.0 * 0.5 * s * (1.0 - s);
            let pt = [x, y0, 0.0];
            node_coords.push(pt);
            m.add_node((i + 1) as u32, pt).unwrap();
        }
        m.set_constraint(1, 0, 0.0).unwrap();
        m.set_constraint(1, 1, 0.0).unwrap();
        m.set_constraint((n_seg + 1) as u32, 0, 0.0).unwrap();
        m.set_constraint((n_seg + 1) as u32, 1, 0.0).unwrap();

        let seg_weight = q * l_s / n_seg as f64;
        for i in 0..n_seg {
            let n1 = (i + 1) as u32;
            let n2 = (i + 2) as u32;
            let c1 = node_coords[i];
            let c2 = node_coords[i + 1];
            let d0 = ((c2[0] - c1[0]).powi(2) + (c2[1] - c1[1]).powi(2)).sqrt();
            let seg_ls = l_s / n_seg as f64;
            let seg_eps0 = (seg_ls - d0) / d0;
            let _ = eps0;
            m.add_element(Box::new(
                Cable::new((i + 1) as u32, [n1, n2], e, a, 2).with_initial_strain(seg_eps0),
            ))
            .unwrap();
            if i > 0 {
                *loads.entry((n1, 1)).or_insert(0.0) -= seg_weight;
            }
        }
        // 中间节点分配全部集中自重（每个内部节点分摊 1 段全长重量）
        let res = solve_static_nonlinear(&m, &loads, &opts(20)).unwrap();
        let mid_idx = n_seg / 2;
        let mid_node = (mid_idx + 1) as u32;
        let mid_pos = m.node_pos(mid_node).unwrap();
        let mid_y_total = node_coords[mid_idx][1] + res.displacements[m.dof_index(mid_pos, 1)];
        let sag_n = -mid_y_total;
        let err = (sag_n - sag_true).abs() / sag_true;
        assert!(
            err < prev_err,
            "n_seg={n_seg} 垂度相对误差 {err:.3e} 应小于上一档 {prev_err:.3e} (sag_n={sag_n:.6}, true={sag_true:.6})"
        );
        prev_err = err;
    }
    assert!(
        prev_err < 1e-3,
        "64 段直线 Cable 应收敛至单根 CatenaryCable 垂度 0.1% 以内，实际 {prev_err:.3e}"
    );
}

/// 4. 竖直悬挂索与 `from_initial_strain` 构造检验（无 `NaN` / 无奇异）。
#[test]
fn vertical_hanging_catenary_and_initial_strain_constructor_work() {
    let e = 2.0e11;
    let a = 5.0e-4;
    let q = 400.0;
    let l0 = 20.0;
    let coords = [[0.0, 0.0, l0], [0.0, 0.0, 0.0]];

    let el = CatenaryCable::from_initial_strain(1, [1, 2], e, a, -1e-4, 3, coords)
        .unwrap()
        .with_distributed_load([0.0, 0.0, -q]);

    let mut m = Model::new(3);
    m.add_node(1, coords[0]).unwrap();
    m.add_node(2, coords[1]).unwrap();
    for c in 0..3 {
        m.set_constraint(1, c, 0.0).unwrap();
    }
    // 底端自由，承受向下集中力
    m.add_element(Box::new(el)).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 2), -10_000.0);

    let res = solve_static_nonlinear(&m, &loads, &opts(5)).unwrap();
    assert!(res.converged);
    let r1z = res.reactions[2];
    let expected_rz = 10_000.0 + q * (l0 * (1.0 - 1e-4));
    assert!(
        (r1z - expected_rz).abs() / expected_rz < 1e-9,
        "竖直吊索顶部反力 {r1z:.6} vs 期望 {expected_rz:.6}"
    );
}

/// 5. 无荷载退化对照：与 `Cable` 端力完全一致。
#[test]
fn zero_distributed_load_matches_cable_response() {
    let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let u = [0.0, 0.0, 0.0, 0.05, 0.1, -0.02];
    let dof = [0, 1, 2, 3, 4, 5];
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof,
    };

    let cat = CatenaryCable::new(1, [1, 2], 2e11, 1e-4, 10.0, 3);
    let cab = Cable::new(2, [1, 2], 2e11, 1e-4, 3);
    let (kc, fc) = cat.tangent(&ctx).unwrap();
    let (kb, fb) = cab.tangent(&ctx).unwrap();
    for (a, b) in fc.iter().zip(fb.iter()) {
        assert!((a - b).abs() <= 1e-10 * a.abs().max(1.0));
    }
    for (a, b) in kc.iter().zip(kb.iter()) {
        assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0));
    }
}

/// 6. 不支持路径必须显式返回 `NOT_IMPLEMENTED`（fail-closed）。
#[test]
fn unsupported_analysis_paths_reject_catenary_cable_explicitly() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    for c in 0..3 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }
    m.add_element(Box::new(
        CatenaryCable::new(1, [1, 2], 2e11, 1e-4, 5.1, 3)
            .with_density(7850.0)
            .with_distributed_load([0.0, 0.0, -500.0]),
    ))
    .unwrap();
    m.add_element(Box::new(
        CatenaryCable::new(2, [2, 3], 2e11, 1e-4, 5.1, 3)
            .with_density(7850.0)
            .with_distributed_load([0.0, 0.0, -500.0]),
    ))
    .unwrap();

    assert!(matches!(
        solve_linear(&m, &Loads::new()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_modal(&m, &ModalOptions::default()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_buckling(&m, &Loads::new(), &BucklingOptions::default()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_p_delta(&m, &Loads::new(), &PDeltaOptions::default()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_transient(&m, &[], &TransientOptions::default()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_arc_length(&m, &Loads::new(), &ArcLengthOptions::default()),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &m,
                loads: &Loads::new(),
                gravity: 9.81
            }],
            &StagedNonlinearOptions::default()
        ),
        Err(FemError::NotImplementedOwned(_))
    ));
    assert!(matches!(
        solve_influence_lines(
            &m,
            0.0,
            &InfluenceRequest {
                path: vec![2],
                comp: 2,
                sign: -1.0,
                responses: vec![InfluenceResponse::Displacement { node: 2, comp: 2 }]
            }
        ),
        Err(FemError::NotImplementedOwned(_))
    ));
}
