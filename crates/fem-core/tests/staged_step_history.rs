//! 施工阶段**阶段内逐步输出/恢复**的验收测试。
//!
//! 覆盖：
//!
//! 1. 线性阶段（全活动单元为线性）保持单步语义：即使 `substeps > 1`，也只输出
//!    一个阶段末步；阶段末的弹簧力/反力/端力与步结果一致；
//! 2. 含非线性单元的阶段逐**成功**增量步输出位移/反力/弹簧力/端力，且每步
//!    都保存“该步开始前”的最小单元状态；
//! 3. 用 [`recover_staged_step`] 从最小状态恢复任意成功步，结果与求解时记录的
//!    该步结果一致；每阶段最后一步等于完整 staged 结果的阶段末。

mod common;

use common::{assert_close, dof, staged_opts as opts};
use fem_core::analysis::Loads;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::truss::Truss;
use fem_core::model::Model;
use fem_core::staged::{recover_staged_step, solve_staged_nonlinear, StagedNonlinearStage};

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(*a, *b, tol, &format!("{what}[{i}]"));
    }
}

fn assert_forces_close(
    actual: &[fem_core::analysis::ElementForces],
    expected: &[fem_core::analysis::ElementForces],
    tol: f64,
    what: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{what}: 单元数不同");
    for (k, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.element_id, b.element_id, "{what}: 第 {k} 段单元 id 不同");
        assert_vec_close(
            &a.local,
            &b.local,
            tol,
            &format!("{what}: 单元 {} 端力", a.element_id),
        );
    }
}

/// 线性桁架 + 节点弹簧：线性阶段必须只有一个步。
#[test]
fn linear_stage_keeps_single_step_and_exposes_spring_forces() {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    let k_spring = 5e8;
    m.add_spring(2, 0, k_spring).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), 100e3);

    let o = opts(20, 1e-10, 5);
    let res = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap();
    let st = &res.stages[0];
    assert_eq!(st.steps.len(), 1, "线性阶段必须保持单步语义");
    assert_eq!(st.step_states.len(), 1);
    assert_eq!(st.steps[0].load_factor, 1.0);

    let u = st.displacements[dof(&m, 2, 0)];
    assert_close(
        st.spring_forces[dof(&m, 2, 0)],
        k_spring * u,
        1e-12,
        "阶段末弹簧力",
    );
    assert_vec_close(
        &st.steps[0].displacements,
        &st.displacements,
        0.0,
        "线性阶段单步位移",
    );
    assert_vec_close(
        &st.steps[0].reactions,
        &st.reactions,
        0.0,
        "线性阶段单步反力",
    );
    assert_vec_close(
        &st.steps[0].spring_forces,
        &st.spring_forces,
        0.0,
        "线性阶段单步弹簧力",
    );
    assert_forces_close(
        &st.steps[0].element_forces,
        &st.element_forces,
        0.0,
        "线性阶段单步端力",
    );

    let recovered = recover_staged_step(&m, st, 0).unwrap();
    assert_vec_close(
        &recovered.reactions,
        &st.reactions,
        1e-9,
        "线性阶段恢复反力",
    );
    assert_vec_close(
        &recovered.spring_forces,
        &st.spring_forces,
        1e-9,
        "线性阶段恢复弹簧力",
    );
    assert_forces_close(
        &recovered.element_forces,
        &st.element_forces,
        1e-9,
        "线性阶段恢复端力",
    );
}

/// 两阶段：阶段 0 只有线性梁（单步），阶段 1 新激活塑性铰单元（逐步）。
#[test]
fn nonlinear_stage_records_and_recovers_each_successful_step() {
    let my = 1.0e5;
    let p = 1.5 * my / 3.0;
    let build = |stage: usize| {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [6.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(Box::new(Frame3D::new(
            1,
            [1, 2],
            200e9,
            0.3,
            0.02,
            1e-4,
            1e-4,
            1e-4,
        )))
        .unwrap();
        if stage >= 1 {
            m.add_element(Box::new(
                Frame3DPlastic::new(2, [2, 3], 200e9, 0.3, 0.02, 1e-4, 1e-4, 1e-4)
                    .with_hinges(0.0, my, 0.0, my)
                    .with_hardening(0.02),
            ))
            .unwrap();
        }
        m
    };
    let m0 = build(0);
    let m1 = build(1);
    let mut l0 = Loads::new();
    l0.insert((2, 2), 1000.0);
    let mut l1 = Loads::new();
    l1.insert((3, 2), p);
    let models = [m0, m1];
    let loads = [l0, l1];
    let stages: Vec<StagedNonlinearStage<'_>> = models
        .iter()
        .zip(loads.iter())
        .map(|(m, l)| StagedNonlinearStage {
            model: m,
            loads: l,
            gravity: 0.0,
        })
        .collect();
    let res = solve_staged_nonlinear(&stages, &opts(80, 1e-10, 4)).unwrap();
    assert!(res.converged);

    // 阶段 0：全线性 → 单步。
    let s0 = &res.stages[0];
    assert_eq!(s0.steps.len(), 1, "线性阶段必须只有 1 个步");
    assert_eq!(s0.steps[0].load_factor, 1.0);

    // 阶段 1：含塑性铰单元 → 至少 2 个成功步，步载荷因子递增且末步 = 1。
    let s1 = &res.stages[1];
    assert!(
        s1.steps.len() >= 2,
        "非线性阶段应记录多个成功增量步，实际 {}",
        s1.steps.len()
    );
    assert_eq!(s1.step_states.len(), s1.steps.len());
    for pair in s1.steps.windows(2) {
        assert!(
            pair[1].load_factor > pair[0].load_factor,
            "成功步载荷因子必须严格递增：{:?}",
            s1.steps.iter().map(|s| s.load_factor).collect::<Vec<_>>()
        );
        assert!(pair[0].load_factor < 1.0);
    }
    assert_eq!(s1.steps.last().unwrap().load_factor, 1.0);

    // 每阶段最后一步必须与完整 staged 阶段末结果一致。
    for (model, stage) in models.iter().zip(res.stages.iter()) {
        let last = stage.steps.last().unwrap();
        assert_vec_close(&last.displacements, &stage.displacements, 0.0, "末步位移");
        assert_vec_close(&last.reactions, &stage.reactions, 0.0, "末步反力");
        assert_vec_close(&last.spring_forces, &stage.spring_forces, 0.0, "末步弹簧力");
        assert_forces_close(&last.element_forces, &stage.element_forces, 0.0, "末步端力");
        // 每个成功步都能从最小状态恢复，且与求解时记录一致。
        for step in 0..stage.steps.len() {
            let recovered = recover_staged_step(model, stage, step).unwrap();
            assert_vec_close(
                &recovered.displacements,
                &stage.steps[step].displacements,
                0.0,
                "恢复步位移",
            );
            assert_vec_close(
                &recovered.reactions,
                &stage.steps[step].reactions,
                1e-9,
                "恢复步反力",
            );
            assert_vec_close(
                &recovered.spring_forces,
                &stage.steps[step].spring_forces,
                1e-9,
                "恢复步弹簧力",
            );
            assert_forces_close(
                &recovered.element_forces,
                &stage.steps[step].element_forces,
                1e-9,
                "恢复步端力",
            );
        }
    }
    // 阶段 1 的中间步不能是阶段末（确认不是把阶段当成单一荷载步）。
    let s1_mid = &s1.steps[0];
    assert!(s1_mid.load_factor < 1.0);
    assert!(
        s1_mid
            .displacements
            .iter()
            .zip(s1.displacements.iter())
            .any(|(a, b)| *a != *b),
        "阶段内首步位移不应等于阶段末位移"
    );
}
