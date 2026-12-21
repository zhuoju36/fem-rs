//! 悬链线索扩展荷载：局部方向、梯形线荷载、索内集中力、温度与独立初应变荷载。

use fem_core::element::catenary::{
    CatenaryCable, CatenaryLineLoad, CatenaryLoadFrame, CatenaryPointLoad,
};
use fem_core::element::ElemCtx;

fn ctx<'a>(coords: &'a [[f64; 3]; 2], u: &'a [f64], dof: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dof,
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() / scale <= tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {:.3e}",
        (actual - expected).abs() / scale
    );
}

#[test]
fn uniform_line_load_matches_legacy_global_distributed_load_exactly() {
    let e = 1.9e11;
    let a = 8.0e-4;
    let q = [35.0, -80.0, -420.0];
    let coords = [[0.0, 0.0, 0.0], [24.0, 2.0, 1.5]];
    let u = [0.02, -0.01, 0.0, -0.03, 0.04, 0.01];
    let dof = [0, 1, 2, 3, 4, 5];
    let c = ctx(&coords, &u, &dof);

    let legacy = CatenaryCable::new(1, [1, 2], e, a, 25.0, 3).with_distributed_load(q);
    let as_line = CatenaryCable::new(2, [1, 2], e, a, 25.0, 3).with_line_load(CatenaryLineLoad {
        frame: CatenaryLoadFrame::Global,
        start: q,
        end: q,
        proportional: true,
    });
    let r0 = legacy.response(&c).unwrap();
    let r1 = as_line.response(&c).unwrap();
    for (x, y) in r0.end_force_1.iter().zip(r1.end_force_1.iter()) {
        assert_close(*x, *y, 1e-12, "端力 1");
    }
    for (x, y) in r0.end_force_2.iter().zip(r1.end_force_2.iter()) {
        assert_close(*x, *y, 1e-12, "端力 2");
    }
    assert_close(r0.tension_1, r1.tension_1, 1e-12, "张力 1");
}

#[test]
fn local_line_load_resolves_to_reference_local_frame_in_2d_and_3d() {
    let e = 2.0e11;
    let a = 1.0e-3;
    let q_local = [120.0, -450.0, 0.0];

    // 2D：e1=(1,0), e2=(0,1) ⇒ 水平索的局部 y 就是全局 y。
    {
        let coords = [[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]];
        let u = [0.0; 4];
        let dof = [0, 1, 2, 3];
        let c = ctx(&coords, &u, &dof);
        let local = CatenaryCable::new(1, [1, 2], e, a, 31.0, 2).with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Local,
            start: q_local,
            end: q_local,
            proportional: true,
        });
        let global = CatenaryCable::new(2, [1, 2], e, a, 31.0, 2)
            .with_distributed_load([120.0, -450.0, 0.0]);
        let rl = local.response(&c).unwrap();
        let rg = global.response(&c).unwrap();
        assert_close(rl.end_force_1[0], rg.end_force_1[0], 1e-12, "2D 局部 x");
        assert_close(rl.end_force_1[1], rg.end_force_1[1], 1e-12, "2D 局部 y");
        assert_close(rl.end_force_2[1], rg.end_force_2[1], 1e-12, "2D 端力 2");
    }

    // 3D：斜索 e1 非水平；用同一局部荷载的全局分解做等价对照。
    {
        let coords = [[0.0, 0.0, 0.0], [18.0, 7.0, 5.0]];
        let u = [0.01, 0.0, -0.02, -0.01, 0.03, 0.01];
        let dof = [0, 1, 2, 3, 4, 5];
        let c = ctx(&coords, &u, &dof);
        // 与内核 local_axes 约定一致的参考局部基。
        let d: [f64; 3] = [18.0, 7.0, 5.0];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let e1 = [d[0] / len, d[1] / len, d[2] / len];
        let r = [0.0, 0.0, 1.0];
        let proj = r[0] * e1[0] + r[1] * e1[1] + r[2] * e1[2];
        let mut e2 = [
            r[0] - proj * e1[0],
            r[1] - proj * e1[1],
            r[2] - proj * e1[2],
        ];
        let l2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
        e2 = [e2[0] / l2, e2[1] / l2, e2[2] / l2];
        let e3 = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let mut global = [0.0; 3];
        for i in 0..3 {
            global[i] = q_local[0] * e1[i] + q_local[1] * e2[i] + q_local[2] * e3[i];
        }
        let local = CatenaryCable::new(1, [1, 2], e, a, 21.0, 3).with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Local,
            start: q_local,
            end: q_local,
            proportional: true,
        });
        let global_cat = CatenaryCable::new(2, [1, 2], e, a, 21.0, 3).with_distributed_load(global);
        let rl = local.response(&c).unwrap();
        let rg = global_cat.response(&c).unwrap();
        for i in 0..3 {
            assert_close(rl.end_force_1[i], rg.end_force_1[i], 1e-12, "3D 局部端力 1");
            assert_close(rl.end_force_2[i], rg.end_force_2[i], 1e-12, "3D 局部端力 2");
        }
    }
}

#[test]
fn trapezoidal_line_load_matches_global_equilibrium_and_converges_to_refined_chain() {
    let e = 2.0e11;
    let a = 1.0e-3;
    let q0 = [0.0, -900.0, 0.0];
    let q1 = [0.0, -300.0, 0.0];
    let l_s = 52.0;
    let span = 50.0;
    let coords = [[0.0, 0.0, 0.0], [span, 0.0, 0.0]];
    let u = [0.0; 4];
    let dof = [0, 1, 2, 3];
    let c = ctx(&coords, &u, &dof);

    let el = CatenaryCable::new(1, [1, 2], e, a, l_s, 2).with_line_load(CatenaryLineLoad {
        frame: CatenaryLoadFrame::Global,
        start: q0,
        end: q1,
        proportional: true,
    });
    let resp = el.response(&c).unwrap();
    // 总分布荷载 = 梯形面积：0.5*(q0+q1)*L_s。
    let total = [
        0.5 * (q0[0] + q1[0]) * l_s,
        0.5 * (q0[1] + q1[1]) * l_s,
        0.0,
    ];
    for i in 0..2 {
        let sum = resp.end_force_1[i] + resp.end_force_2[i] + total[i];
        let scale = resp.end_force_1[i]
            .abs()
            .max(resp.end_force_2[i].abs())
            .max(total[i].abs())
            .max(1.0);
        assert!(sum.abs() / scale < 1e-11, "分量 {i} 整体平衡残差 {sum:.3e}");
    }
    // 非对称梯形荷载：竖向反力不相等（不是被静默均分）。
    assert!(
        (resp.end_force_1[1] - resp.end_force_2[1]).abs()
            > 0.1 * (resp.end_force_1[1].abs() + resp.end_force_2[1].abs()),
        "两端竖向反力应反映非对称梯形荷载"
    );

    // 与 N 段均布链收敛对照：每段取该段中点处的梯形集度。
    let mut prev_err = f64::INFINITY;
    for n_seg in [8usize, 16] {
        let q_mid = |s: f64| -> f64 {
            let t = s / l_s;
            q0[1] + (q1[1] - q0[1]) * t
        };
        let mut m = fem_core::model::Model::new(2);
        for i in 0..=n_seg {
            let x = span * (i as f64 / n_seg as f64);
            m.add_node((i + 1) as u32, [x, 0.0, 0.0]).unwrap();
        }
        m.set_constraint(1, 0, 0.0).unwrap();
        m.set_constraint(1, 1, 0.0).unwrap();
        m.set_constraint((n_seg + 1) as u32, 0, 0.0).unwrap();
        m.set_constraint((n_seg + 1) as u32, 1, 0.0).unwrap();
        for i in 0..n_seg {
            let s_mid = (i as f64 + 0.5) * l_s / n_seg as f64;
            let seg = CatenaryCable::new(
                (i + 1) as u32,
                [(i + 1) as u32, (i + 2) as u32],
                e,
                a,
                l_s / n_seg as f64,
                2,
            )
            .with_distributed_load([0.0, q_mid(s_mid), 0.0]);
            m.add_element(Box::new(seg)).unwrap();
        }
        let res = fem_core::nonlinear::solve_static_nonlinear(
            &m,
            &fem_core::analysis::Loads::new(),
            &fem_core::nonlinear::NonlinearOptions {
                load_steps: 8,
                max_iter: 60,
                tol: 1e-11,
                energy_tol: 1e-12,
                max_cutbacks: 10,
            },
        )
        .unwrap();
        let r1y = res.reactions[1];
        let err = (r1y - resp.end_force_1[1]).abs() / resp.end_force_1[1].abs().max(1.0);
        assert!(
            err < prev_err,
            "n_seg={n_seg} 端反力误差 {err:.3e} 应小于上一档 {prev_err:.3e}"
        );
        prev_err = err;
    }
    assert!(
        prev_err < 2e-2,
        "加密链应逼近单根梯形悬链线单元，实际误差 {prev_err:.3e}"
    );
}

#[test]
fn internal_point_load_matches_two_element_chain_with_nodal_load() {
    let e = 2.0e11;
    let a = 1.2e-3;
    let l_s = 20.4; // 比弦长 20 略长 => 有垂度
    let span = 20.0;
    let p = [0.0, -15_000.0, 0.0];

    // 单根单元 + 内部集中荷载（ξ = 0.5）。
    let coords = [[0.0, 0.0, 0.0], [span, 0.0, 0.0]];
    let u = [0.0; 4];
    let dof = [0, 1, 2, 3];
    let c = ctx(&coords, &u, &dof);
    let single = CatenaryCable::new(1, [1, 2], e, a, l_s, 2).with_point_load(CatenaryPointLoad {
        frame: CatenaryLoadFrame::Global,
        at_fraction: 0.5,
        force: p,
        proportional: true,
    });
    let r_single = single.response(&c).unwrap();
    // 整体平衡：F1 + F2 + P = 0。
    for i in 0..2 {
        let sum = r_single.end_force_1[i] + r_single.end_force_2[i] + p[i];
        let scale = r_single.end_force_1[i]
            .abs()
            .max(r_single.end_force_2[i].abs())
            .max(p[i].abs())
            .max(1.0);
        assert!(
            sum.abs() / scale < 1e-11,
            "集中力整体平衡分量 {i}: {sum:.3e}"
        );
    }
    // 对称性：两端水平力等值反向、竖向力相等。
    assert_close(
        r_single.end_force_1[0],
        -r_single.end_force_2[0],
        1e-11,
        "水平",
    );
    assert_close(
        r_single.end_force_1[1],
        r_single.end_force_2[1],
        1e-11,
        "竖向",
    );

    // 两根无荷载单元 + 中点节点集中力，应与单根内部集中力等价。
    let mut m = fem_core::model::Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.5 * span, 0.0, 0.0]).unwrap();
    m.add_node(3, [span, 0.0, 0.0]).unwrap();
    m.set_constraint(1, 0, 0.0).unwrap();
    m.set_constraint(1, 1, 0.0).unwrap();
    m.set_constraint(3, 0, 0.0).unwrap();
    m.set_constraint(3, 1, 0.0).unwrap();
    m.add_element(Box::new(CatenaryCable::new(1, [1, 2], e, a, 0.5 * l_s, 2)))
        .unwrap();
    m.add_element(Box::new(CatenaryCable::new(2, [2, 3], e, a, 0.5 * l_s, 2)))
        .unwrap();
    let mut loads = fem_core::analysis::Loads::new();
    loads.insert((2, 1), p[1]);
    let res = fem_core::nonlinear::solve_static_nonlinear(
        &m,
        &loads,
        &fem_core::nonlinear::NonlinearOptions {
            load_steps: 8,
            max_iter: 80,
            tol: 1e-11,
            energy_tol: 1e-12,
            max_cutbacks: 12,
        },
    )
    .unwrap();
    assert!(res.converged);
    let pos = m.node_pos(2).unwrap();
    let sag_single = {
        let pts = single.sample_points(&c, 3).unwrap();
        -pts[1][1]
    };
    let sag_chain = -(res.displacements[m.dof_index(pos, 1)]);
    assert_close(
        sag_single,
        sag_chain,
        1e-8,
        "中点垂度（内部集中力 vs 两单元链）",
    );
    let r1x = res.reactions[m.dof_index(m.node_pos(1).unwrap(), 0)];
    let r3x = res.reactions[m.dof_index(m.node_pos(3).unwrap(), 0)];
    assert_close(r_single.end_force_1[0], r1x, 1e-8, "左端水平反力");
    assert_close(r_single.end_force_2[0], r3x, 1e-8, "右端水平反力");
}

#[test]
fn temperature_and_initial_strain_load_share_eigenstrain_semantics() {
    let e = 2.0e11;
    let a = 1.0e-3;
    let ea = e * a;
    let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let u = [0.0; 4];
    let dof = [0, 1, 2, 3];
    let c = ctx(&coords, &u, &dof);

    // 无预应力、无荷载：L_s = L0。冷却 ΔT<0（α>0）使自由长度缩短 => 受拉。
    let alpha = 1.2e-5;
    let dt = -100.0;
    let cooled = CatenaryCable::new(1, [1, 2], e, a, 10.0, 2)
        .with_temperature(dt, alpha)
        .with_distributed_load([0.0, 0.0, 0.0]);
    let r = cooled.response(&c).unwrap();
    let expected = ea * (-alpha * dt);
    assert_close(r.tension_1, expected, 1e-12, "冷却约束轴力");
    assert_close(r.tension_2, expected, 1e-12, "冷却约束轴力 2");

    // 升温使无应力长度变长：固定端之间松弛，轴力精确为 0。
    let heated = CatenaryCable::new(2, [1, 2], e, a, 10.0, 2).with_temperature(100.0, alpha);
    let rh = heated.response(&c).unwrap();
    assert_eq!(rh.end_force_1, [0.0; 3]);
    assert_eq!(rh.end_force_2, [0.0; 3]);

    // 独立初始应变荷载（ε_init<0 = 预张）与构造 prestrain eps0 等效。
    let eps = -2.0e-4;
    let by_strain_load = CatenaryCable::new(3, [1, 2], e, a, 10.0, 2).with_initial_strain_load(eps);
    let rs = by_strain_load.response(&c).unwrap();
    assert_close(rs.tension_1, ea * (-eps), 1e-12, "初始应变荷载轴力");
    let by_prestrain = CatenaryCable::from_initial_strain(4, [1, 2], e, a, eps, 2, coords).unwrap();
    let rp = by_prestrain.response(&c).unwrap();
    // prestrain 改的是无应力几何 L_s = L0(1+eps)，初应变荷载改的是本构自由应变；
    // 两者在小应变下等效，但有限应变下严格表达式不同（此处钉住各自定义）。
    let expected_prestrain = ea * (1.0 / (1.0 + eps) - 1.0);
    assert_close(
        rp.tension_1,
        expected_prestrain,
        1e-12,
        "prestrain 精确轴力",
    );
    assert!(
        (rs.tension_1 - rp.tension_1).abs() / rs.tension_1.abs() < 1e-3,
        "初应变荷载与 prestrain 应在小应变意义下一致"
    );

    // 温度与独立初应变荷载叠加在自由伸长率中。
    let combined = CatenaryCable::new(5, [1, 2], e, a, 10.0, 2)
        .with_temperature(dt, alpha)
        .with_initial_strain_load(eps);
    let rc = combined.response(&c).unwrap();
    let expected_comb = ea * (-(alpha * dt + eps));
    assert_close(rc.tension_1, expected_comb, 1e-12, "温度+初应变叠加");
}

#[test]
fn invalid_advanced_load_parameters_fail_closed() {
    let e = 2.0e11;
    let a = 1.0e-3;
    let mut el = CatenaryCable::new(1, [1, 2], e, a, 10.0, 2);
    assert!(el
        .set_point_loads(vec![CatenaryPointLoad {
            frame: CatenaryLoadFrame::Global,
            at_fraction: 0.0,
            force: [0.0, -1.0, 0.0],
            proportional: true,
        }])
        .is_err());
    assert!(el
        .set_line_loads(vec![CatenaryLineLoad {
            frame: CatenaryLoadFrame::Local,
            start: [0.0, 0.0, 1.0],
            end: [0.0, 0.0, 0.0],
            proportional: true,
        }])
        .is_err());
    assert!(el.set_temperature(1.0, f64::NAN).is_err());
    assert!(el.set_initial_strain_load(-1.5).is_err());
}

#[test]
fn cancelling_catenary_loads_fall_back_to_zero_load_straight_branch() {
    use fem_core::element::catenary::CatenaryState;

    let e = 2.0e11;
    let a = 1.0e-3;
    let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let u = [0.0; 4];
    let dof = [0, 1, 2, 3];
    let c = ctx(&coords, &u, &dof);

    // 1. 松弛索 + 相互抵消的恒/比例均布荷载：净荷载为 0，不能落入 0.0 / 0.0 = NaN。
    let slack_cancelled = CatenaryCable::new(10, [1, 2], e, a, 10.5, 2)
        .with_dead_load([0.0, -500.0, 0.0])
        .with_distributed_load([0.0, 500.0, 0.0]);
    let rs = slack_cancelled.response(&c).unwrap();
    assert_eq!(rs.state, CatenaryState::Slack);
    assert_eq!(rs.tension_1, 0.0);
    assert_eq!(rs.tension_2, 0.0);

    // 2. 张紧索 + 相互抵消的梯形线荷载与集中力：与零荷载直索一致。
    let taut_cancelled = CatenaryCable::new(11, [1, 2], e, a, 9.9, 2)
        .with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Global,
            start: [0.0, -200.0, 0.0],
            end: [0.0, -600.0, 0.0],
            proportional: false,
        })
        .with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Global,
            start: [0.0, 200.0, 0.0],
            end: [0.0, 600.0, 0.0],
            proportional: true,
        })
        .with_point_load(CatenaryPointLoad {
            frame: CatenaryLoadFrame::Global,
            at_fraction: 0.4,
            force: [0.0, -800.0, 0.0],
            proportional: false,
        })
        .with_point_load(CatenaryPointLoad {
            frame: CatenaryLoadFrame::Global,
            at_fraction: 0.4,
            force: [0.0, 800.0, 0.0],
            proportional: true,
        });
    let zero_taut = CatenaryCable::new(12, [1, 2], e, a, 9.9, 2);
    let rt = taut_cancelled.response(&c).unwrap();
    let rz = zero_taut.response(&c).unwrap();
    assert_eq!(rt.state, CatenaryState::Taut);
    assert_close(rt.tension_1, rz.tension_1, 1e-12, "抵消后直索张力 1");
    assert_close(rt.tension_2, rz.tension_2, 1e-12, "抵消后直索张力 2");
}

#[test]
fn non_uniform_backtracking_recovers_when_full_step_overshoots_tension_floor() {
    use fem_core::analysis::Loads;
    use fem_core::model::Model;
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

    // 较软且长跨度松弛索加载高比例梯形/集中荷载：Newton 试探步容易过冲，
    // 回溯线搜索应对最小张力退化区做折半回退而非直接报错中止。
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [20.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [40.0, 0.0, 0.0]).unwrap();
    for c_idx in 0..2 {
        m.set_constraint(1, c_idx, 0.0).unwrap();
        m.set_constraint(3, c_idx, 0.0).unwrap();
    }
    let cable1 = CatenaryCable::new(1, [1, 2], 1.5e11, 5.0e-4, 20.1, 2)
        .with_distributed_load([0.0, -50.0, 0.0])
        .with_point_load(CatenaryPointLoad {
            frame: CatenaryLoadFrame::Global,
            at_fraction: 0.5,
            force: [0.0, -2_000.0, 0.0],
            proportional: true,
        });
    let cable2 = CatenaryCable::new(2, [2, 3], 1.5e11, 5.0e-4, 20.1, 2)
        .with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Global,
            start: [0.0, -40.0, 0.0],
            end: [0.0, -160.0, 0.0],
            proportional: true,
        });
    m.add_element(Box::new(cable1)).unwrap();
    m.add_element(Box::new(cable2)).unwrap();

    let opts = NonlinearOptions {
        load_steps: 4,
        max_iter: 80,
        tol: 1e-8,
        energy_tol: 1e-10,
        max_cutbacks: 10,
    };
    let res = solve_static_nonlinear(&m, &Loads::new(), &opts).unwrap();
    assert!(res.converged);
    assert!(res.displacements.iter().all(|v| v.is_finite()));
}
