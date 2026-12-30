//! Link 全能力集成回归：线性扩展、阻尼、非线性瞬态、稳态谐波。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::link_extended::{FrequencyDependent, LinkEx};
use fem_core::element::link_nonlinear::{CurvePoint, DirectionSpec, LinkLawType, NonlinearLink};
use fem_core::element::link_params::{LinkExParams, NonlinearLinkParams};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear_transient::{solve_nonlinear_transient, NonlinearTransientOptions};
use fem_core::steady_state::{solve_steady_state, SteadyStateOptions};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

fn elastic_link(model: &mut Model, id: u32, k: f64, mass: f64, n1: u32, n2: u32) {
    let link = LinkEx::new(id, n1, n2, [k, 0.0, 0.0, 0.0, 0.0, 0.0]).with_mass(mass);
    model.add_element(Box::new(link)).unwrap();
}

#[allow(clippy::field_reassign_with_default)]
fn nl_elastic_link(model: &mut Model, id: u32, k: f64, mass: f64, n1: u32, n2: u32) {
    let mut spec = DirectionSpec::default();
    spec.effective_stiffness = k;
    spec.nonlinear = true;
    spec.stiffness = Some(k);
    spec.curve = vec![
        CurvePoint {
            displacement: 0.0,
            force: 0.0,
        },
        CurvePoint {
            displacement: 1.0,
            force: k,
        },
    ];
    let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
    dirs[0] = spec;
    let link =
        NonlinearLink::new(id, n1, n2, LinkLawType::MultiLinearElastic, dirs).with_mass(mass);
    model.add_element(Box::new(link)).unwrap();
}

fn build_sdof_model(mass: f64, k: f64, law: bool) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    if law {
        nl_elastic_link(&mut m, 1, k, 2.0 * mass, 1, 2);
    } else {
        elastic_link(&mut m, 1, k, 2.0 * mass, 1, 2);
    }
    m.fix(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

#[test]
fn nonlinear_transient_elastic_matches_linear_transient() {
    let mass = 2.0;
    let k = 1000.0;
    let model = build_sdof_model(mass, k, true);
    let patterns = vec![LoadPattern {
        node: 1,
        comp: 0,
        series: TimeSeries::Constant(10.0),
    }];
    let lin = solve_transient(
        &model,
        &patterns,
        &TransientOptions {
            dt: 0.01,
            steps: 100,
            ..Default::default()
        },
    )
    .unwrap();
    let nl = solve_nonlinear_transient(
        &model,
        &patterns,
        &NonlinearTransientOptions {
            dt: 0.01,
            steps: 100,
            alpha: 0.0,
            tolerance: 1e-11,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(nl.time.len(), lin.time.len());
    for (a, b) in nl.displacements.iter().zip(lin.displacements.iter()) {
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).abs() <= 1e-7 * b[i].abs().max(1.0),
                "step disp mismatch: {} vs {}",
                a[i],
                b[i]
            );
        }
    }
    // linkForces 长度 = 18（12 局部端力 + 6 局部相对变形）
    assert_eq!(nl.link_forces[0].len(), 18);
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn damper_free_vibration_decays() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    // 弹簧 + 质量
    elastic_link(&mut m, 1, 1000.0, 4.0, 1, 2);
    // 阻尼器（C = 5，α = 1）
    let mut ds = DirectionSpec::default();
    ds.nonlinear = true;
    ds.damping = Some(5.0);
    ds.damping_exponent = Some(1.0);
    let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
    dirs[0] = ds;
    m.add_element(Box::new(NonlinearLink::new(
        2,
        1,
        2,
        LinkLawType::Damper,
        dirs,
    )))
    .unwrap();
    m.fix(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut v0 = vec![0.0; m.n_dofs()];
    v0[0] = 1.0;
    let r = solve_nonlinear_transient(
        &m,
        &[],
        &NonlinearTransientOptions {
            dt: 0.002,
            steps: 400,
            initial_velocity: Some(v0),
            tolerance: 1e-10,
            max_iter: 30,
            ..Default::default()
        },
    )
    .unwrap();
    let last = r.displacements.last().unwrap()[0];
    let v_last = r.velocities.last().unwrap()[0];
    assert!(last.abs() < 1.0, "位移应衰减: {last}");
    assert!(v_last.abs() < 1.0, "速度应衰减: {v_last}");
    // 有阻尼时机械能应明显下降（初速度能量 ½mv² = 2）
    assert!(*r.energy.first().unwrap() > *r.energy.last().unwrap());
}

fn validate_nonlinear(law: LinkLawType, spec: DirectionSpec) -> fem_core::Result<()> {
    let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
    dirs[0] = spec;
    NonlinearLink::new(1, 1, 2, law, dirs).validate()
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn takeda_pivot_and_multipoint_plastic_are_explicit_not_implemented() {
    let mut spec = DirectionSpec::default();
    spec.nonlinear = true;
    spec.stiffness = Some(1000.0);
    spec.yield_strength = Some(10.0);
    spec.hysteresis = fem_core::element::link_nonlinear::HysteresisKind::Takeda;
    assert_eq!(
        validate_nonlinear(LinkLawType::MultiLinearPlastic, spec)
            .unwrap_err()
            .code(),
        "NOT_IMPLEMENTED"
    );
    let mut spec = DirectionSpec::default();
    spec.nonlinear = true;
    spec.hysteresis = fem_core::element::link_nonlinear::HysteresisKind::Kinematic;
    spec.curve = vec![
        CurvePoint {
            displacement: 0.0,
            force: 0.0,
        },
        CurvePoint {
            displacement: 0.01,
            force: 10.0,
        },
        CurvePoint {
            displacement: 0.05,
            force: 14.0,
        },
    ];
    assert_eq!(
        validate_nonlinear(LinkLawType::MultiLinearPlastic, spec)
            .unwrap_err()
            .code(),
        "NOT_IMPLEMENTED"
    );
}

#[test]
fn link_ex_mass_enters_modal_frequency() {
    let (k, m) = (4000.0, 2.0);
    let model = build_sdof_model(m, k, false);
    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let expected = (k / m).sqrt() / (2.0 * std::f64::consts::PI);
    assert!(
        (r.frequencies[0] - expected).abs() < 1e-10,
        "f={} expected={}",
        r.frequencies[0],
        expected
    );
}

#[test]
fn link_ex_fixed_dof_uses_mpc() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    let link = LinkEx::new(1, 1, 2, [1000.0, 2000.0, 0.0, 0.0, 0.0, 0.0])
        .with_fixed([true, false, false, false, false, false]);
    m.add_link_ex(link).unwrap();
    assert_eq!(m.mpcs.len(), 1, "fixed U1 应生成一条 MPC");
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), 100.0);
    let r = solve_linear(&m, &loads).unwrap();
    // U1 相对位移被约束 u2 = u1 = 0
    assert!(r.displacements[6].abs() < 1e-12);
    // U2 自由弹簧：u = P/k
    assert!((r.displacements[7] - 100.0 / 2000.0).abs() < 1e-12);
}

#[test]
fn nonlinear_transient_cutback_exhaustion_is_explicit_error() {
    let model = build_sdof_model(2.0, 1000.0, true);
    let patterns = vec![LoadPattern {
        node: 1,
        comp: 0,
        series: TimeSeries::Constant(1000.0),
    }];
    let e = solve_nonlinear_transient(
        &model,
        &patterns,
        &NonlinearTransientOptions {
            dt: 0.1,
            steps: 1,
            alpha: 0.0,
            max_iter: 1,
            tolerance: 1e-14,
            max_cutbacks: 0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL");
    assert!(format!("{e}").contains("不收敛"));
}

#[test]
fn link_ex_damping_linear_transient_decays() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        LinkEx::new(1, 1, 2, [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_damping([5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_mass(4.0),
    ))
    .unwrap();
    m.fix(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut v0 = vec![0.0; m.n_dofs()];
    v0[0] = 1.0;
    let r = solve_transient(
        &m,
        &[],
        &TransientOptions {
            dt: 0.002,
            steps: 400,
            initial_velocity: Some(v0),
            ..Default::default()
        },
    )
    .unwrap();
    let last = r.displacements.last().unwrap()[0];
    assert!(last.abs() < 0.5, "单元阻尼应使响应衰减: {last}");
}

#[test]
fn steady_state_frequency_dependent_link_overrides_k() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    let k1 = 2000.0;
    let k2 = 4000.0;
    let mut k_mat1 = [0.0; 36];
    k_mat1[0] = k1;
    let mut k_mat2 = [0.0; 36];
    k_mat2[0] = k2;
    let fd = FrequencyDependent {
        frequencies: vec![1.0, 2.0],
        stiffness: vec![k_mat1, k_mat2],
        damping: vec![[0.0; 36], [0.0; 36]],
    };
    m.add_element(Box::new(
        LinkEx::new(1, 1, 2, [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_mass(4.0)
            .with_frequency_dependent(fd),
    ))
    .unwrap();
    m.fix(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((1, 0), 10.0);
    let r = solve_steady_state(
        &m,
        &loads,
        &[],
        None,
        &[1.0],
        &SteadyStateOptions::default(),
    )
    .unwrap();
    let omega = 2.0 * std::f64::consts::PI;
    let expected = 10.0 / (k1 - omega * omega * 2.0).abs();
    assert!(
        (r.points[0].displacement_amplitude[0] - expected).abs() < 1e-10,
        "amp={} expected={}",
        r.points[0].displacement_amplitude[0],
        expected
    );
}

#[test]
fn link_ex_params_json_builds_and_validates() {
    let p = LinkExParams::from_json(
        r#"{"k":[1,2,3,4,5,6],"c":[0,0,0,0,0,0],"beta":0.2,
            "axes":[[1,0,0],[0,1,0],[0,0,1]],"mass":5,"rotInertia":[1,2,3],
            "pDelta":[0,0,0,0],"coupledStiffness":null}"#,
    )
    .unwrap();
    let link = p.build(7, 1, 2).unwrap();
    assert!((link.mass - 5.0).abs() < 1e-12);
    let params = serde_json::json!({
        "mass": 2.0,
        "directions": {
            "U1": {
                "effectiveStiffness": 1000.0,
                "nonlinear": true,
                "stiffness": 1000.0,
                "yieldStrength": 10.0,
                "postYieldStiffnessRatio": 0.1
            }
        }
    });
    let np = NonlinearLinkParams::from_json(&params.to_string()).unwrap();
    let nl = np.build(8, 1, 2, LinkLawType::MultiLinearPlastic).unwrap();
    assert!((nl.mass - 2.0).abs() < 1e-12);
}
