//! 悬链线索在预加载参考构形上的线性化分析路径验收。
//!
//! 每个路径都先由内核求悬链线的非线性预平衡，再在参考切线刚度上分析：
//! 线性静力（叠加原理）、模态、屈曲、P-Δ、时程、影响线 / 移动荷载、弧长法。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::catenary::CatenaryCable;
use fem_core::element::frame2d::Frame2D;
use fem_core::error::FemError;
use fem_core::influence::{
    solve_influence_lines, solve_moving_envelope, InfluenceRequest, InfluenceResponse,
    MovingLoadRequest,
};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

const E: f64 = 2.0e11;
const A: f64 = 1.0e-3;
const RHO: f64 = 7_850.0;

fn nonlinear_opts() -> NonlinearOptions {
    NonlinearOptions {
        load_steps: 8,
        max_iter: 80,
        tol: 1e-11,
        energy_tol: 1e-12,
        max_cutbacks: 12,
    }
}

/// 2D 两单元悬链线链：两端固定、中点自由。`l_s_total` 是总无应力长度，
/// `q` 是比例均布线荷载（N/m，沿 -Y）。
fn cable_chain(span: f64, l_s_total: f64, q: f64, with_mass: bool) -> Model {
    let mut m = Model::new(2);
    for (id, x) in [(1u32, 0.0), (2, 0.5 * span), (3, span)] {
        m.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    for c in 0..2 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        let mut el = CatenaryCable::new(id, [n1, n2], E, A, 0.5 * l_s_total, 2);
        if q != 0.0 {
            el = el.with_distributed_load([0.0, -q, 0.0]);
        }
        if with_mass {
            el = el.with_density(RHO);
        }
        m.add_element(Box::new(el)).unwrap();
    }
    m
}

fn dof(model: &Model, node: u32, comp: usize) -> usize {
    let pos = model.node_pos(node).unwrap();
    model.dof_index(pos, comp)
}

#[test]
fn linear_static_solves_about_preloaded_equilibrium_and_superposes() {
    let m = cable_chain(20.0, 20.3, 600.0, false);
    let preload = solve_static_nonlinear(&m, &Loads::new(), &nonlinear_opts()).unwrap();
    assert!(preload.converged);

    // 零增量荷载：线性解必须回到预加载平衡构形。
    let base = solve_linear(&m, &Loads::new()).unwrap();
    for (a, b) in base.displacements.iter().zip(preload.displacements.iter()) {
        let scale = b.abs().max(1.0);
        assert!(
            (a - b).abs() / scale < 1e-8,
            "线性零增量解 {a:.9e} 应回到预加载平衡 {b:.9e}"
        );
    }

    let mut p1 = Loads::new();
    p1.insert((2, 1), -500.0);
    let mut p2 = Loads::new();
    p2.insert((2, 1), -1200.0);
    let mut p12 = Loads::new();
    p12.insert((2, 1), -1700.0);
    let u1 = solve_linear(&m, &p1).unwrap().displacements;
    let u2 = solve_linear(&m, &p2).unwrap().displacements;
    let u12 = solve_linear(&m, &p12).unwrap().displacements;
    for d in 0..u12.len() {
        let expected = u1[d] + u2[d] - preload.displacements[d];
        let scale = expected.abs().max(1.0);
        assert!(
            (u12[d] - expected).abs() / scale < 1e-9,
            "自由度 {d} 不满足线性叠加：u12={:.9e}, u1+u2-u0={:.9e}",
            u12[d],
            expected
        );
    }
    // 线性增量应使中点继续下挠。
    let mid = dof(&m, 2, 1);
    assert!(u12[mid] < preload.displacements[mid]);
}

#[test]
fn modal_about_preload_is_finite_and_stiffer_with_more_prestress() {
    let soft = cable_chain(20.0, 20.6, 500.0, true);
    let stiff = cable_chain(20.0, 20.05, 500.0, true);
    let opts = ModalOptions {
        num_modes: 2,
        ..Default::default()
    };
    let r_soft = solve_modal(&soft, &opts).unwrap();
    let r_stiff = solve_modal(&stiff, &opts).unwrap();
    assert!(r_soft.converged && r_stiff.converged);
    assert!(!r_soft.frequencies.is_empty());
    for f in r_soft.frequencies.iter().chain(r_stiff.frequencies.iter()) {
        assert!(f.is_finite() && *f > 0.0, "频率必须为正有限值：{f}");
    }
    assert!(
        r_stiff.frequencies[0] > r_soft.frequencies[0],
        "预张力更大的索一阶频率应更高：soft={} stiff={}",
        r_soft.frequencies[0],
        r_stiff.frequencies[0]
    );
    assert!(r_soft.participation.is_some());
    let part = r_soft.participation.as_ref().unwrap();
    assert!(part.effective_mass.iter().any(|m| *m > 0.0));
}

/// 固定-自由柱 + 顶部斜拉悬链线索（2D 框架 ndf=3）。
fn cable_stayed_column(p_vertical: f64, p_lateral: f64) -> (Model, Loads) {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 10.0, 0.0]).unwrap();
    m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    for c in 0..3 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, 0, 0.0).unwrap();
        m.set_constraint(3, 1, 0.0).unwrap();
    }
    m.add_element(Box::new(Frame2D::new(1, [1, 2], 2.0e11, 1.0e-2, 1.0e-4)))
        .unwrap();
    // 斜拉索：弦长 sqrt(200)=14.142 m，L_s=14.0 m => 预张。
    m.add_element(Box::new(CatenaryCable::new(2, [2, 3], E, 1.0e-3, 14.0, 2)))
        .unwrap();
    let mut loads = Loads::new();
    if p_vertical != 0.0 {
        loads.insert((2, 1), -p_vertical);
    }
    if p_lateral != 0.0 {
        loads.insert((2, 0), p_lateral);
    }
    (m, loads)
}

#[test]
fn buckling_with_catenary_member_returns_positive_factor() {
    let (m, loads) = cable_stayed_column(120_000.0, 0.0);
    let opts = BucklingOptions {
        num_modes: 1,
        ..BucklingOptions::default()
    };
    let r = solve_buckling(&m, &loads, &opts).unwrap();
    assert_eq!(r.reference_displacements.len(), m.n_dofs());
    assert!(
        r.factors.iter().any(|f| f.is_finite() && *f > 0.0),
        "索撑柱应给出正屈曲因子，实际 {:?}",
        r.factors
    );
}

#[test]
fn p_delta_with_catenary_member_converges() {
    let (m, loads) = cable_stayed_column(120_000.0, 2_000.0);
    let r = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    assert!(r.converged);
    assert_eq!(r.displacements.len(), m.n_dofs());
    assert!(r.displacements.iter().all(|v| v.is_finite()));
    assert!(r.amplification.is_finite() && r.amplification >= 1.0 - 1e-9);
}

#[test]
fn transient_with_catenary_uses_reference_stiffness_and_mass() {
    let m = cable_chain(20.0, 20.2, 400.0, true);
    let patterns = vec![LoadPattern {
        node: 2,
        comp: 1,
        series: TimeSeries::Constant(-1_000.0),
    }];
    let opts = TransientOptions {
        dt: 0.002,
        steps: 20,
        beta: 0.25,
        gamma: 0.5,
        rayleigh_mass: 0.0,
        rayleigh_stiffness: 0.0,
        initial_velocity: None,
        ground_motion: None,
    };
    let r = solve_transient(&m, &patterns, &opts).unwrap();
    assert_eq!(r.displacements.len(), 21);
    let last = r.displacements.last().unwrap();
    assert!(last.iter().all(|v| v.is_finite()));
    assert!(last[dof(&m, 2, 1)].abs() > 1e-12, "动力荷载应产生非零位移");
    assert!(r.energy.iter().all(|e| e.is_finite()));
}

#[test]
fn influence_lines_and_moving_envelope_run_for_taut_cable_and_reject_slack() {
    let taut = cable_chain(20.0, 19.8, 0.0, false);
    let request = InfluenceRequest {
        path: vec![2],
        comp: 1,
        sign: -1.0,
        responses: vec![InfluenceResponse::Displacement { node: 2, comp: 1 }],
    };
    let lines = solve_influence_lines(&taut, 0.0, &request).unwrap();
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].values.len(), 1);
    assert!(lines[0].values[0][0].is_finite());
    assert!(lines[0].values[0][0].abs() > 0.0);

    let moving = MovingLoadRequest {
        path: vec![1, 2, 3],
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0)],
        responses: vec![InfluenceResponse::Displacement { node: 2, comp: 1 }],
    };
    let env = solve_moving_envelope(&taut, 0.0, &moving).unwrap();
    assert_eq!(env.max.len(), 1);
    assert!(env.max[0].is_finite() && env.min[0].is_finite());

    // 松弛索：预加载参考构形下最小张力为 0，线性影响线无定义，必须显式拒绝。
    let slack = cable_chain(20.0, 20.4, 0.0, false);
    let err = solve_influence_lines(&slack, 0.0, &request).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplementedOwned(_)),
        "松弛索影响线应显式拒绝，实际 {err:?}"
    );
}

#[test]
fn arc_length_tracks_catenary_with_load_factor_derivative() {
    // 预张索 + 比例分布荷载（无结点荷载）：载荷方向完全来自悬链线比例荷载。
    let m = cable_chain(20.0, 19.9, 400.0, false);
    let opts = ArcLengthOptions {
        max_steps: 6,
        max_iter: 40,
        tol: 1e-9,
        psi: 0.1,
        adaptive: true,
    };
    let r = solve_arc_length(&m, &Loads::new(), &opts).unwrap();
    assert!(r.path.len() >= 2, "弧长法应至少走通一步");
    assert!(r
        .path
        .iter()
        .all(|p| { p.displacements.iter().all(|v| v.is_finite()) && p.load_factor.is_finite() }));
    let last = r.path.last().unwrap();
    assert!(
        last.load_factor > 0.0,
        "末态载荷因子应为正，实际 {}",
        last.load_factor
    );
    // 弧长法结束后载荷因子应恢复为 1，不影响后续线性分析。
    let linear = solve_linear(&m, &Loads::new()).unwrap();
    assert!(linear.displacements.iter().all(|v| v.is_finite()));
}

#[test]
fn arc_length_rotates_dfint_dlam_on_inclined_plate_and_resets_load_factor_on_error() {
    use fem_core::element::shell3::Shell3Behavior;
    use fem_core::element::shell3_corotational::Shell3Corotational;

    // 1. 倾斜共旋纯膜（触发 P4.2 自动节点局部基 rotation.has_any = true）+ 比例悬链线索：
    //    在原坐标系与绕 X 轴旋转 theta 后的等价坐标系下，`arc_scale` 与加载路径应保持帧客观性。
    let build_tilted = |extra_rot_x: f64| {
        let mut m = Model::new(6);
        let tilt = 0.52f64 + extra_rot_x;
        let rot = |p: [f64; 3]| -> [f64; 3] {
            [
                p[0],
                p[1] * tilt.cos() - p[2] * tilt.sin(),
                p[1] * tilt.sin() + p[2] * tilt.cos(),
            ]
        };
        let pts = [
            (1u32, [0.0, 0.0, 0.0]),
            (2, [4.0, 0.0, 0.0]),
            (3, [0.0, 3.0, 0.0]),
            (4, [4.0, 3.0, 0.0]),
        ];
        for (id, p) in pts {
            m.add_node(id, rot(p)).unwrap();
        }
        // 固定三点，留节点 2 平动自由（只接悬链线 + 纯膜：自动约束会消掉膜法向刚度为零方向）
        for id in [1u32, 3, 4] {
            m.fix(id, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        m.fix(2, &[3, 4, 5]).unwrap();
        let mem = Shell3Corotational::new(1, [1, 2, 3], 3.0e10, 0.2, 0.05)
            .with_behavior(Shell3Behavior::Membrane);
        m.add_element(Box::new(mem)).unwrap();
        let q = rot([0.0, 0.0, -300.0]);
        let cable = CatenaryCable::new(2, [4, 2], E, A, 2.95, 3).with_distributed_load(q);
        m.add_element(Box::new(cable)).unwrap();
        m
    };

    let m0 = build_tilted(0.0);
    let m1 = build_tilted(0.41);
    let opts = ArcLengthOptions {
        max_steps: 2,
        max_iter: 40,
        tol: 1e-9,
        psi: 0.1,
        adaptive: true,
    };
    let r0 = solve_arc_length(&m0, &Loads::new(), &opts).unwrap();
    let r1 = solve_arc_length(&m1, &Loads::new(), &opts).unwrap();
    let rel = (r0.arc_scale - r1.arc_scale).abs() / r0.arc_scale.max(1.0);
    assert!(
        rel < 1e-9,
        "倾斜纯膜共有节点上的 dfint_dlam 必须旋到自动局部基：arc_scale {} vs {}",
        r0.arc_scale,
        r1.arc_scale
    );

    // 2. 弧长法提前出错时，必须仍把单元 load_factor 恢复到 1.0。
    let mut singular = Model::new(2);
    singular.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    singular.add_node(2, [10.0, 0.0, 0.0]).unwrap();
    singular.set_constraint(1, 0, 0.0).unwrap();
    singular.set_constraint(1, 1, 0.0).unwrap();
    singular
        .add_element(Box::new(
            CatenaryCable::new(1, [1, 2], E, A, 9.9, 2).with_distributed_load([0.0, -200.0, 0.0]),
        ))
        .unwrap();
    assert!(solve_arc_length(&singular, &Loads::new(), &opts).is_err());
    // 修正约束前不改元素直接组装切线：若 load_factor 被清回 1.0，则 catenary_results 仍反映 λ=1 的分布荷载。
    let u_zero = vec![0.0; singular.n_dofs()];
    let res = singular.catenary_results(&u_zero).unwrap();
    // 节点 1 与节点 2 的竖向反力之和应等于总均布荷载 |-200 * 9.9| = 1980（而非 λ=0 时的 0）。
    let fy_sum = res[0].response.end_force_1[1] + res[0].response.end_force_2[1];
    assert!(
        (fy_sum - 1980.0).abs() < 1e-6,
        "弧长法提前出错后必须恢复 load_factor=1.0，实际 ΣFy={fy_sum}"
    );
}
