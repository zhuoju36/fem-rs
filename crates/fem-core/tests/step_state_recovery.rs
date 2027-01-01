//! 按步最小状态与恢复入口的集成测试。

use fem_core::analysis::{assemble_for_modal_with_reference, Loads};
use fem_core::element::catenary::CatenaryCable;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::link_nonlinear::{CurvePoint, DirectionSpec, LinkLawType, NonlinearLink};
use fem_core::element::truss::Truss;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::element::ElemCtx;
use fem_core::material::Plastic1D;
use fem_core::model::Model;
use fem_core::nonlinear::{recover_nonlinear_step, solve_static_nonlinear, NonlinearOptions};
use fem_core::nonlinear_transient::{
    recover_nonlinear_transient_step, solve_nonlinear_transient, NonlinearTransientOptions,
};
use fem_core::transient::{
    solve_transient, GroundMotion, LoadPattern, TimeSeries, TransientOptions,
};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const A: f64 = 0.012;
const IY: f64 = 1.2e-4;
const IZ: f64 = 1.2e-4;
const JJ: f64 = 2.0e-4;
const H: f64 = 4.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn opts(load_steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps,
        max_cutbacks: 8,
    }
}

/// 单柱塑性铰：柱底 i 端容量 My，其余给大值；沿 x 的柱顶水平力引起绕局部 z 弯曲。
fn plastic_cantilever() -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, H]).unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, 1e5, 1e12, 1e12)
            .with_hardening(0.02),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

fn plastic_loads(scale: f64) -> Loads {
    let my = 1.0e5;
    let p = 1.5 * my / H * scale;
    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    loads
}

#[test]
fn nonlinear_static_final_step_recovery_matches_solver() {
    let loads = plastic_loads(1.0);
    let result = solve_static_nonlinear(&plastic_cantilever(), &loads, &opts(10)).unwrap();
    let recovered =
        recover_nonlinear_step(&plastic_cantilever(), &loads, &result, result.steps - 1).unwrap();
    assert_eq!(recovered.element_forces.len(), result.element_forces.len());
    for (actual, expected) in recovered
        .element_forces
        .iter()
        .zip(result.element_forces.iter())
    {
        assert_eq!(actual.element_id, expected.element_id);
        for (i, (a, b)) in actual.local.iter().zip(expected.local.iter()).enumerate() {
            assert_rel(*a, *b, 1e-9, &format!("端力[{i}]"));
        }
    }
    for (i, (a, b)) in recovered
        .reactions
        .iter()
        .zip(result.reactions.iter())
        .enumerate()
    {
        assert_rel(*a, *b, 1e-9, &format!("反力[{i}]"));
    }
}

#[test]
fn nonlinear_static_intermediate_step_recovery_matches_scaled_solve() {
    let result =
        solve_static_nonlinear(&plastic_cantilever(), &plastic_loads(1.0), &opts(10)).unwrap();
    let step = result.steps / 2;
    let lambda = result.step_history[step].load_factor;
    let loads = plastic_loads(lambda);
    // 单调比例加载的弹塑性路径只取决于当前荷载水平（对理想/线性随动硬化）。
    // 用缩放后的荷载做一次单步求解作为该中间荷载步的参考。
    let reference = solve_static_nonlinear(&plastic_cantilever(), &loads, &opts(1)).unwrap();
    let recovered =
        recover_nonlinear_step(&plastic_cantilever(), &plastic_loads(1.0), &result, step).unwrap();
    let scale = reference
        .element_forces
        .iter()
        .flat_map(|entry| entry.local.iter())
        .fold(0.0f64, |max, value| max.max(value.abs()))
        .max(1.0);
    for (actual, expected) in recovered
        .element_forces
        .iter()
        .zip(reference.element_forces.iter())
    {
        for (i, (a, b)) in actual.local.iter().zip(expected.local.iter()).enumerate() {
            // 零分量（如面外端力）只有机器噪声级差异，用整体力尺度做绝对容差。
            assert!(
                (*a - *b).abs() <= 1e-7 * scale,
                "中间步端力[{i}]: 实际 {a:.15e}，期望 {b:.15e}，尺度 {scale:.3e}"
            );
        }
    }
}

fn j2_uniaxial_model() -> Model {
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
    m.add_element(Box::new(Hex8J2::new(
        1,
        [1, 2, 3, 4, 5, 6, 7, 8],
        200e9,
        0.3,
        235e6,
        2e9,
    )))
    .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[2]).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m.fix(5, &[0, 1]).unwrap();
    for n in 5..=8u32 {
        m.prescribe(n, 2, 5.0e-3).unwrap();
    }
    m
}

fn truss_plastic_model() -> (Model, Loads) {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussPlastic::new(
        1,
        [1, 2],
        0.01,
        Box::new(Plastic1D::new(200e9, 235e6, 2e9)),
        1,
    )))
    .unwrap();
    m.fix(1, &[0]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), 5.0e6);
    (m, loads)
}

#[test]
fn nonlinear_static_j2_and_truss_step_recovery_matches_solver() {
    for (label, model, loads) in [
        ("j2", j2_uniaxial_model(), Loads::new()),
        (
            "truss-plastic",
            truss_plastic_model().0,
            truss_plastic_model().1,
        ),
    ] {
        let result = solve_static_nonlinear(&model, &loads, &opts(10)).unwrap();
        let recovered = recover_nonlinear_step(&model, &loads, &result, result.steps - 1).unwrap();
        assert_eq!(
            recovered.element_forces.len(),
            result.element_forces.len(),
            "{label}"
        );
        for (actual, expected) in recovered
            .element_forces
            .iter()
            .zip(result.element_forces.iter())
        {
            for (i, (a, b)) in actual.local.iter().zip(expected.local.iter()).enumerate() {
                assert_rel(*a, *b, 1e-8, &format!("{label} 端力[{i}]"));
            }
        }
    }
}

fn elastic_cantilever() -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, H]).unwrap();
    m.add_element(Box::new(fem_core::element::frame3d::Frame3D::new(
        1,
        [1, 2],
        E,
        NU,
        A,
        IY,
        IZ,
        JJ,
    )))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 给一个非零平动质量，避免退化到“逐时刻静力”而误把时程端力当成静力。
    m.add_nodal_mass(2, 0, 100.0).unwrap();
    m
}

fn pattern_force() -> Vec<LoadPattern> {
    vec![LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(1.0e4),
    }]
}

fn pattern_force_at_one() -> Vec<LoadPattern> {
    vec![LoadPattern {
        node: 1,
        comp: 0,
        series: TimeSeries::Constant(1000.0),
    }]
}

#[test]
fn linear_transient_step_recovery_matches_element_forces() {
    let opts = TransientOptions {
        dt: 0.01,
        steps: 4,
        ..Default::default()
    };
    let result = solve_transient(&elastic_cantilever(), &pattern_force(), &opts).unwrap();
    let frame = result.time.len() - 1;
    let patterns = pattern_force();
    let recovered = fem_core::transient::recover_transient_step(
        &elastic_cantilever(),
        &patterns,
        None,
        &result,
        frame,
        0.0,
        0.0,
    )
    .unwrap();

    let expected = fem_core::analysis::recover_element_forces(
        &elastic_cantilever(),
        &result.displacements[frame],
    )
    .unwrap()
    .1;
    for (actual, expected) in recovered.element_forces.iter().zip(expected.iter()) {
        for (i, (a, b)) in actual.local.iter().zip(expected.local.iter()).enumerate() {
            assert_rel(*a, *b, 1e-9, &format!("线性时程端力[{i}]"));
        }
    }
}

/// 2D 两单元悬链线链：两端固定、中点自由；带自重质量与比例均布线荷载。
fn catenary_chain(span: f64, l_s_total: f64, q: f64) -> Model {
    let mut m = Model::new(2);
    for (id, x) in [(1u32, 0.0), (2, 0.5 * span), (3, span)] {
        m.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    for c in 0..2 {
        m.set_constraint(1, c, 0.0).unwrap();
        m.set_constraint(3, c, 0.0).unwrap();
    }
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        let mut el = CatenaryCable::new(id, [n1, n2], 2.0e11, 1.0e-3, 0.5 * l_s_total, 2);
        if q != 0.0 {
            el = el.with_distributed_load([0.0, -q, 0.0]);
        }
        el = el.with_density(7_850.0);
        m.add_element(Box::new(el)).unwrap();
    }
    m
}

#[test]
fn linear_transient_catenary_step_recovery_uses_absolute_configuration() {
    let model = catenary_chain(20.0, 20.2, 400.0);
    let patterns = vec![LoadPattern {
        node: 2,
        comp: 1,
        series: TimeSeries::Constant(-1_000.0),
    }];
    let opts = TransientOptions {
        dt: 0.002,
        steps: 6,
        ..Default::default()
    };
    let result = solve_transient(&model, &patterns, &opts).unwrap();

    // 与 solve_transient 内部的 catenary_reference 采用完全相同的预加载参数
    // （1 个荷载步、同一容差），得到同一参考构形。
    let reference = solve_static_nonlinear(
        &model,
        &Loads::new(),
        &NonlinearOptions {
            load_steps: 1,
            max_iter: 80,
            tol: 1e-11,
            energy_tol: 1e-12,
            max_cutbacks: 12,
        },
    )
    .unwrap();

    let frames = [0usize, 1, result.time.len() / 2, result.time.len() - 1];
    for &frame in &frames {
        let recovered = fem_core::transient::recover_transient_step(
            &model, &patterns, None, &result, frame, 0.0, 0.0,
        )
        .unwrap();
        // 输出位移仍是与结果相同的增量。
        assert_eq!(recovered.displacements, result.displacements[frame]);

        let mut u_abs = reference.displacements.clone();
        for (a, b) in u_abs.iter_mut().zip(result.displacements[frame].iter()) {
            *a += *b;
        }
        let (f_int, expected_forces) =
            fem_core::analysis::recover_element_forces(&model, &u_abs).unwrap();
        let force_scale = expected_forces
            .iter()
            .flat_map(|entry| entry.local.iter())
            .fold(0.0f64, |max, value| max.max(value.abs()))
            .max(1.0);
        assert_eq!(recovered.element_forces.len(), expected_forces.len());
        for (actual, expected) in recovered.element_forces.iter().zip(expected_forces.iter()) {
            assert_eq!(actual.element_id, expected.element_id);
            for (i, (a, b)) in actual.local.iter().zip(expected.local.iter()).enumerate() {
                assert!(
                    (*a - *b).abs() <= 1e-8 * force_scale,
                    "悬链线时程帧 {frame} 端力[{i}]: 实际 {a:.15e}，期望 {b:.15e}，尺度 {force_scale:.3e}"
                );
            }
        }

        // 本测试荷载只作用在自由结点 2；固定端反力就是含预加载的绝对内力
        // （无阻尼/地面运动/Rayleigh 项时的动态平衡）。
        let mut fixed = vec![false; model.n_dofs()];
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                if model.constraint_value(pos, c).is_some() {
                    fixed[model.dof_index(pos, c)] = true;
                }
            }
        }
        for d in 0..model.n_dofs() {
            let expected = if fixed[d] { f_int[d] } else { 0.0 };
            if fixed[d] {
                assert!(
                    (recovered.reactions[d] - expected).abs() <= 1e-8 * force_scale,
                    "悬链线时程帧 {frame} 反力[{d}]: 实际 {:.15e}，期望 {expected:.15e}，尺度 {force_scale:.3e}",
                    recovered.reactions[d]
                );
            } else {
                assert_eq!(
                    recovered.reactions[d], 0.0,
                    "悬链线时程帧 {frame} 自由自由度 {d} 反力应为 0"
                );
            }
            assert_eq!(
                recovered.spring_forces[d], 0.0,
                "无弹簧模型弹簧力应为 0（帧 {frame}）"
            );
        }
    }

    // t=0 的增量位移为零，但恢复的端力必须是预加载后的绝对端力，不能回到零。
    let t0 =
        fem_core::transient::recover_transient_step(&model, &patterns, None, &result, 0, 0.0, 0.0)
            .unwrap();
    let zero_increment_forces =
        fem_core::analysis::recover_element_forces(&model, &result.displacements[0])
            .unwrap()
            .1;
    assert!(
        t0.element_forces
            .iter()
            .zip(zero_increment_forces.iter())
            .any(|(a, b)| a
                .local
                .iter()
                .zip(b.local.iter())
                .any(|(x, y)| (x - y).abs() > 1e-6)),
        "t=0 恢复应包含预加载端力，不能按增量位移给出零端力"
    );
}

#[test]
fn linear_transient_catenary_rayleigh_reaction_uses_reference_stiffness() {
    let model = catenary_chain(20.0, 20.2, 400.0);
    let patterns = vec![LoadPattern {
        node: 2,
        comp: 1,
        series: TimeSeries::Constant(-1_000.0),
    }];
    let (alpha, beta_r) = (0.02, 0.01);
    let opts = TransientOptions {
        dt: 0.002,
        steps: 4,
        rayleigh_mass: alpha,
        rayleigh_stiffness: beta_r,
        ..Default::default()
    };
    let result = solve_transient(&model, &patterns, &opts).unwrap();
    let reference = solve_static_nonlinear(
        &model,
        &Loads::new(),
        &NonlinearOptions {
            load_steps: 1,
            max_iter: 80,
            tol: 1e-11,
            energy_tol: 1e-12,
            max_cutbacks: 12,
        },
    )
    .unwrap();
    let frame = result.time.len() - 1;
    let recovered = fem_core::transient::recover_transient_step(
        &model, &patterns, None, &result, frame, alpha, beta_r,
    )
    .unwrap();

    let mut u_abs = reference.displacements.clone();
    for (a, b) in u_abs.iter_mut().zip(result.displacements[frame].iter()) {
        *a += *b;
    }
    let (f_int, expected_forces) =
        fem_core::analysis::recover_element_forces(&model, &u_abs).unwrap();
    let force_scale = expected_forces
        .iter()
        .flat_map(|entry| entry.local.iter())
        .fold(0.0f64, |max, value| max.max(value.abs()))
        .max(1.0);

    // 独立用逐单元弹性刚度（在参考构形 u_ref 处）计算 K_ref·v 的固定端分量。
    let v = &result.velocities[frame];
    let n = model.n_dofs();
    let mut k_ref_v = vec![0.0; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dof_index = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &reference.displacements,
            dof_index: &dof_index,
        };
        let k = el.elastic_stiffness(&ctx).unwrap();
        let nl = dof_index.len();
        let v_local: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        for a in 0..nl {
            let mut sum = 0.0;
            for b in 0..nl {
                sum += k[a * nl + b] * v_local[b];
            }
            k_ref_v[dof_index[a]] += sum;
        }
    }

    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let d = model.dof_index(pos, c);
            if model.constraint_value(pos, c).is_some() {
                // 固定端：f_int + αM·v + β_R·K_ref·v（v_d=0、无地面运动、无单元阻尼）。
                let expected = f_int[d] + beta_r * k_ref_v[d];
                assert!(
                    (recovered.reactions[d] - expected).abs() <= 1e-8 * force_scale,
                    "悬链线 Rayleigh 刚度反力[{d}]: 实际 {:.15e}，期望 {expected:.15e}，尺度 {force_scale:.3e}",
                    recovered.reactions[d]
                );
            } else {
                assert_eq!(recovered.reactions[d], 0.0);
            }
        }
    }
}

fn nonlinear_link_model() -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    let mut spec = DirectionSpec::default();
    spec.effective_stiffness = 1000.0;
    spec.nonlinear = true;
    spec.stiffness = Some(1000.0);
    spec.curve = vec![
        CurvePoint {
            displacement: 0.0,
            force: 0.0,
        },
        CurvePoint {
            displacement: 1.0,
            force: 1000.0,
        },
    ];
    let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
    dirs[0] = spec;
    m.add_element(Box::new(
        NonlinearLink::new(1, 1, 2, LinkLawType::MultiLinearElastic, dirs).with_mass(4.0),
    ))
    .unwrap();
    m.fix(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

#[test]
fn nonlinear_transient_step_recovery_matches_link_force_history() {
    let opts = NonlinearTransientOptions {
        dt: 0.01,
        steps: 4,
        alpha: 0.0,
        tolerance: 1e-11,
        ..Default::default()
    };
    let result =
        solve_nonlinear_transient(&nonlinear_link_model(), &pattern_force_at_one(), &opts).unwrap();
    let frame = result.time.len() - 1;
    let patterns = pattern_force_at_one();
    let recovered = recover_nonlinear_transient_step(
        &nonlinear_link_model(),
        &patterns,
        None,
        &result,
        frame,
        0.0,
        0.0,
    )
    .unwrap();
    let link = result
        .link_element_ids
        .iter()
        .position(|id| *id == 1)
        .expect("结果里应有 Link 1 的力历史");
    let start = link * 18;
    for i in 0..12 {
        assert_rel(
            recovered.element_forces[0].local[i],
            result.link_forces[frame][start + i],
            1e-9,
            &format!("Link 局部端力[{i}]"),
        );
    }
}

fn truss_transient_model() -> Model {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Truss::new(1, [1, 2], 200e9, 0.01, 1).with_density(7850.0),
    ))
    .unwrap();
    m.fix(1, &[0]).unwrap();
    m
}

fn truss_pattern() -> Vec<LoadPattern> {
    vec![LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(1000.0),
    }]
}

#[test]
fn linear_transient_reaction_is_internal_force_at_fixed_support() {
    let patterns = truss_pattern();
    let result = solve_transient(
        &truss_transient_model(),
        &patterns,
        &TransientOptions {
            dt: 0.01,
            steps: 10,
            ..Default::default()
        },
    )
    .unwrap();
    let frame = result.time.len() - 1;
    let recovered = fem_core::transient::recover_transient_step(
        &truss_transient_model(),
        &patterns,
        None,
        &result,
        frame,
        0.0,
        0.0,
    )
    .unwrap();
    let stiffness = 200e9 * 0.01 / 5.0;
    let u2 = result.displacements[frame][1];
    assert_rel(
        recovered.reactions[0],
        -stiffness * u2,
        1e-9,
        "固定端反力 = 该帧杆端内力",
    );
}

#[test]
fn transient_ground_motion_adds_fixed_node_mass_inertia() {
    let ag = 2.5;
    let patterns = truss_pattern();
    let ground = GroundMotion::new(0, TimeSeries::Constant(ag)).unwrap();
    let opts = TransientOptions {
        dt: 0.01,
        steps: 2,
        ground_motion: Some(ground),
        ..Default::default()
    };
    let result = solve_transient(&truss_transient_model(), &patterns, &opts).unwrap();
    let mass_full = assemble_for_modal_with_reference(&truss_transient_model(), None)
        .unwrap()
        .mass_full;
    let recovered = fem_core::transient::recover_transient_step(
        &truss_transient_model(),
        &patterns,
        opts.ground_motion.as_ref(),
        &result,
        0,
        0.0,
        0.0,
    )
    .unwrap();
    // t=0、u=v=0：固定支座反力只剩固定结点上集中质量被地基带着加速的惯性项。
    assert_rel(
        recovered.reactions[0],
        mass_full[0] * ag,
        1e-9,
        "固定结点地面惯性项",
    );
}

#[test]
fn nonlinear_and_linear_transient_reactions_agree_for_elastic_link() {
    let patterns = pattern_force_at_one();
    let linear_opts = TransientOptions {
        dt: 0.01,
        steps: 4,
        ..Default::default()
    };
    let linear = solve_transient(&nonlinear_link_model(), &patterns, &linear_opts).unwrap();
    let linear_frame = linear.time.len() - 1;
    let linear_recovered = fem_core::transient::recover_transient_step(
        &nonlinear_link_model(),
        &patterns,
        None,
        &linear,
        linear_frame,
        0.0,
        0.0,
    )
    .unwrap();

    let nonlinear_opts = NonlinearTransientOptions {
        dt: 0.01,
        steps: 4,
        alpha: 0.0,
        tolerance: 1e-11,
        ..Default::default()
    };
    let nonlinear =
        solve_nonlinear_transient(&nonlinear_link_model(), &patterns, &nonlinear_opts).unwrap();
    let nonlinear_frame = nonlinear.time.len() - 1;
    let nonlinear_recovered = recover_nonlinear_transient_step(
        &nonlinear_link_model(),
        &patterns,
        None,
        &nonlinear,
        nonlinear_frame,
        0.0,
        0.0,
    )
    .unwrap();
    for (lin, nonlin) in linear_recovered
        .reactions
        .iter()
        .zip(nonlinear_recovered.reactions.iter())
    {
        assert_rel(*nonlin, *lin, 1e-7, "弹性 Link 时程反力");
    }
}

/// 1D 弹性桁架 + 固定端/自由端集中质量：用于独立解析参考验证 HHT 反力口径。
fn hht_truss_model() -> Model {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_nodal_mass(1, 0, 5.0e4).unwrap();
    m.add_nodal_mass(2, 0, 1.0e5).unwrap();
    m
}

/// 固定支座反力必须等于求解器 HHT-α 算法平衡的 `(1+α)T_n − αT_{n−1}`。
/// 这里用桁架解析式独立计算 T_n（不含恢复代码），覆盖 α、Rayleigh 阻尼与
/// 地面运动的全部组合，并逐帧逐分量检查。
#[test]
fn nonlinear_transient_hht_reactions_match_independent_reference() {
    let k = 200e9 * 0.01 / 5.0;
    let m_fixed = 5.0e4;
    let patterns = vec![LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(1.0e6),
    }];
    for alpha in [-0.05f64, 0.0] {
        for (rayleigh_mass, rayleigh_stiffness) in [(0.0, 0.0), (0.5, 0.02)] {
            for use_ground in [false, true] {
                let ground =
                    use_ground.then(|| GroundMotion::new(0, TimeSeries::Constant(2.5)).unwrap());
                let opts = NonlinearTransientOptions {
                    dt: 0.01,
                    steps: 20,
                    alpha,
                    rayleigh_mass,
                    rayleigh_stiffness,
                    max_iter: 60,
                    tolerance: 1e-12,
                    ground_motion: ground,
                    ..Default::default()
                };
                let result =
                    solve_nonlinear_transient(&hht_truss_model(), &patterns, &opts).unwrap();
                // 独立参考：固定自由度的当前帧动态残差项 T_n。
                // 桁架无单元阻尼；固定自由度 v=0，因此 Rayleigh 质量项为 0，
                // 刚度项为 −β_R·k·v_自由；地面惯性项为固定结点质量 × a_g。
                let term = |frame: usize| {
                    let u_free = result.displacements[frame][1];
                    let v_free = result.velocities[frame][1];
                    let mut t = -k * u_free - rayleigh_stiffness * k * v_free;
                    if let Some(gm) = &opts.ground_motion {
                        t += m_fixed * gm.series.at(result.time[frame]);
                    }
                    t
                };
                for frame in 0..result.time.len() {
                    let expected = if frame == 0 || alpha == 0.0 {
                        term(frame)
                    } else {
                        (1.0 + alpha) * term(frame) - alpha * term(frame - 1)
                    };
                    let recovered = recover_nonlinear_transient_step(
                        &hht_truss_model(),
                        &patterns,
                        opts.ground_motion.as_ref(),
                        &result,
                        frame,
                        rayleigh_mass,
                        rayleigh_stiffness,
                    )
                    .unwrap();
                    let scale = expected.abs().max(term(frame).abs()).max(1.0);
                    let error = (recovered.reactions[0] - expected).abs();
                    assert!(
                        error <= 1e-10 * scale,
                        "alpha={alpha} rm={rayleigh_mass} rk={rayleigh_stiffness} \
                         ground={use_ground} frame={frame}: 实际 {:.15e}，期望 {:.15e}，\
                         误差 {error:.3e}（尺度 {scale:.3e}）",
                        recovered.reactions[0],
                        expected
                    );
                }
            }
        }
    }
}

/// 路径相关非线性 Link：反力必须用结果里保存的上一帧 Link 端力历史做 HHT
/// 加权，不能只看当前帧。
#[test]
fn nonlinear_transient_hht_reaction_uses_previous_frame_link_force() {
    let patterns = pattern_force_at_one();
    for alpha in [-0.05f64, 0.0] {
        let opts = NonlinearTransientOptions {
            dt: 0.01,
            steps: 4,
            alpha,
            tolerance: 1e-11,
            ..Default::default()
        };
        let result = solve_nonlinear_transient(&nonlinear_link_model(), &patterns, &opts).unwrap();
        let link = result
            .link_element_ids
            .iter()
            .position(|id| *id == 1)
            .expect("结果里应有 Link 1 的力历史");
        let start = link * 18;
        // 节点 2 被完全固定（全局自由度 6..11），取 comp0 的局部端力。
        let fixed_dof = 6;
        let term = |frame: usize| result.link_forces[frame][start + fixed_dof];
        for frame in 0..result.time.len() {
            let expected = if frame == 0 || alpha == 0.0 {
                term(frame)
            } else {
                (1.0 + alpha) * term(frame) - alpha * term(frame - 1)
            };
            let recovered = recover_nonlinear_transient_step(
                &nonlinear_link_model(),
                &patterns,
                None,
                &result,
                frame,
                0.0,
                0.0,
            )
            .unwrap();
            let scale = expected.abs().max(term(frame).abs()).max(1.0);
            let error = (recovered.reactions[fixed_dof] - expected).abs();
            assert!(
                error <= 1e-9 * scale,
                "alpha={alpha} frame={frame}: 实际 {:.15e}，期望 {:.15e}，误差 {error:.3e}",
                recovered.reactions[fixed_dof],
                expected
            );
        }
    }
}
