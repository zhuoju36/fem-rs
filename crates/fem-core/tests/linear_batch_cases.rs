//! **线性多工况批量求解（一次装配 + 一次分解、逐工况重算 RHS）验收**。
//!
//! 覆盖：
//! 1. `FactorSolver::Direct`：同一模型 / 荷载下与逐工况 `solve_linear_with`
//!    （Direct）**逐位一致**（位移 / 反力 / 弹簧力 / 端力 / 端位移 / 质量）；
//! 2. `FactorSolver::Ldlt`：与逐工况 `solve_linear_ldlt` 逐位一致；
//! 3. 逐工况荷载来源：节点集中力、杆件分布荷载（UDL / 梯形）、壳压、温度、
//!    初始应变、自重、`gravity_elements` 过滤、指定位移数值变化、集中质量；
//! 4. `n_factorizations() == 1`、`n_solves() == 工况数`；
//! 5. 决策点：固定集合变化 / 弹簧 / 拓扑变化 / MPC / 悬链线 / 自动约束荷载
//!    都必须显式报错，不能静默复用旧分解。

use fem_core::analysis::{
    assemble_and_factor, assemble_and_factor_for_cases, solve_linear, solve_linear_ldlt,
    solve_linear_with, FactorSolver, LinearCase, LinearResult, Loads,
};
use fem_core::element::catenary::CatenaryCable;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::plate_membrane::Plate4;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::model::{DofRef, Model};

const E: f64 = 200e9;
const A: f64 = 0.01;
const I: f64 = 1e-4;
const RHO: f64 = 7850.0;
const ALPHA: f64 = 1.2e-5;
const H: f64 = 0.2;

// ======================================================================
// 通用断言与模型构造
// ======================================================================

#[track_caller]
fn assert_bits_eq(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 长度不同");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: 第 {i} 项不是逐位一致：{x:.17e} vs {y:.17e}"
        );
    }
}

#[track_caller]
fn assert_case_bits_eq(actual: &LinearResult, expected: &LinearResult, what: &str) {
    assert_eq!(actual.n_dofs, expected.n_dofs, "{what}: n_dofs");
    assert_eq!(
        actual.n_system_dofs, expected.n_system_dofs,
        "{what}: n_system_dofs"
    );
    assert_bits_eq(&actual.displacements, &expected.displacements, what);
    assert_bits_eq(&actual.reactions, &expected.reactions, what);
    assert_bits_eq(&actual.spring_forces, &expected.spring_forces, what);
    assert_bits_eq(&actual.mpc_forces, &expected.mpc_forces, what);
    assert_bits_eq(&actual.mass, &expected.mass, what);
    assert_eq!(
        actual.auto_constrained, expected.auto_constrained,
        "{what}: auto_constrained"
    );
    assert_eq!(
        actual.auto_local_axes, expected.auto_local_axes,
        "{what}: auto_local_axes"
    );
    assert_eq!(
        actual.element_forces.len(),
        expected.element_forces.len(),
        "{what}: element_forces 数量"
    );
    for (a, b) in actual
        .element_forces
        .iter()
        .zip(expected.element_forces.iter())
    {
        assert_eq!(a.element_id, b.element_id, "{what}: element_id");
        assert_bits_eq(&a.local, &b.local, what);
    }
    assert_eq!(
        actual.element_end_displacements.len(),
        expected.element_end_displacements.len(),
        "{what}: element_end_displacements 数量"
    );
    for (a, b) in actual
        .element_end_displacements
        .iter()
        .zip(expected.element_end_displacements.iter())
    {
        assert_eq!(a.element_id, b.element_id, "{what}: element_id");
        assert_bits_eq(&a.local, &b.local, what);
    }
}

#[derive(Clone, Copy, Default)]
struct FrameState {
    udl: [f64; 2],
    trap: [Option<(f64, f64)>; 2],
    temp: [Option<(f64, f64)>; 2],
    eps: [f64; 2],
    density: [f64; 2],
}

fn frame_element(i: usize, state: &FrameState) -> Frame2D {
    let nodes = if i == 0 { [1, 2] } else { [2, 3] };
    let mut el = Frame2D::new(i as u32 + 1, nodes, E, A, I)
        .with_thermal_expansion(ALPHA)
        .with_section_depth(H)
        .with_density(state.density[i]);
    if state.udl[i] != 0.0 {
        el = el.with_udl(state.udl[i]);
    }
    if let Some((q1, q2)) = state.trap[i] {
        el = el.with_trap(q1, q2);
    }
    if let Some((dt, dg)) = state.temp[i] {
        el = el.with_temperature(dt, dg);
    }
    if state.eps[i] != 0.0 {
        el = el.with_initial_strain(state.eps[i]);
    }
    el
}

/// 两单元水平框架：左端固支、右端竖向支撑（用于测试指定位移数值变化）。
fn frame_model() -> Model {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.5, 0.0, 0.0]).unwrap();
    m.add_node(3, [5.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_constraint(3, 1, 0.0).unwrap();
    let state = FrameState::default();
    for i in 0..2 {
        m.add_element(Box::new(frame_element(i, &state))).unwrap();
    }
    m
}

fn set_frame_state(model: &mut Model, state: &FrameState) {
    for i in 0..2 {
        model.elements[i] = Box::new(frame_element(i, state));
    }
}

fn loads_with(entries: &[(u32, usize, f64)]) -> Loads {
    let mut loads = Loads::new();
    for &(node, comp, value) in entries {
        *loads.entry((node, comp)).or_insert(0.0) += value;
    }
    loads
}

// ======================================================================
// 1. Direct：全部逐工况荷载来源与逐工况 solve_linear_with 逐位对拍
// ======================================================================

#[test]
fn direct_batch_matches_linear_with_for_all_case_kinds() {
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    assert_eq!(system.n_factorizations(), 1);

    let run_case = |model: &Model,
                    loads: &Loads,
                    gravity: f64,
                    gravity_elements: Option<&[u32]>,
                    expected: &LinearResult,
                    what: &str|
     -> LinearResult {
        let case = LinearCase {
            loads,
            gravity,
            gravity_elements,
        };
        let actual = system.solve_case(model, &case).unwrap();
        assert_case_bits_eq(&actual, expected, what);
        assert_eq!(system.n_factorizations(), 1, "{what}: 分解次数必须恒为 1");
        actual
    };

    let mut solves = 0usize;

    // ---- 工况 1：节点集中荷载
    set_frame_state(&mut model, &FrameState::default());
    let loads = loads_with(&[(2, 1, -1000.0), (3, 0, 250.0)]);
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "节点集中荷载");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 2：杆件分布荷载（UDL + 梯形）
    let mut distribute = FrameState::default();
    distribute.udl[0] = -2000.0;
    distribute.trap[1] = Some((-1000.0, -3000.0));
    set_frame_state(&mut model, &distribute);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "杆件分布荷载");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 3：温度荷载（均匀升温 + 梯度）
    let mut thermal = FrameState::default();
    thermal.temp[0] = Some((60.0, 0.0));
    thermal.temp[1] = Some((20.0, 35.0));
    set_frame_state(&mut model, &thermal);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "温度荷载");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 4：初始应变（预应力）
    let mut prestress = FrameState::default();
    prestress.eps[0] = -0.001;
    prestress.eps[1] = 0.0005;
    set_frame_state(&mut model, &prestress);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "初始应变");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 5：自重
    let mut weight = FrameState::default();
    weight.density = [RHO, RHO];
    set_frame_state(&mut model, &weight);
    let loads = loads_with(&[(2, 1, -300.0)]);
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    let unfiltered = run_case(&model, &loads, 9.81, None, &expected, "自重");
    let unfiltered_mass: f64 = unfiltered.mass.iter().sum();
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 6：gravity_elements 只选单元 2（同时过滤自重与集中质量）
    // 旧路径没有 gravity_elements：用"未选单元密度=0"的等价模型对拍。
    let filtered_expected = FrameState {
        density: [0.0, RHO],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &filtered_expected);
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    let actual_state = FrameState {
        density: [RHO, RHO],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &actual_state);
    let ids = [2u32];
    let filtered = run_case(
        &model,
        &loads,
        9.81,
        Some(&ids),
        &expected,
        "gravity_elements 过滤",
    );
    let filtered_mass: f64 = filtered.mass.iter().sum();
    // Frame2D 的集中质量在两个平动分量上各占一半：单根 2.5 m 杆的总质量
    // （按结果向量求和）为 2·ρ·A·L。
    let expected_second_mass = 2.0 * RHO * A * 2.5;
    assert!(
        (filtered_mass - expected_second_mass).abs() / expected_second_mass < 1e-12,
        "gravity_elements 质量过滤：实际 {filtered_mass:.12e}，期望 {expected_second_mass:.12e}"
    );
    assert!(
        filtered_mass < unfiltered_mass,
        "过滤后的质量应小于全量质量：{filtered_mass} vs {unfiltered_mass}"
    );
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 7：gravity_elements 为空列表（无自重、无单元质量）
    let empty_expected = FrameState {
        density: [0.0, 0.0],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &empty_expected);
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    set_frame_state(&mut model, &actual_state);
    let empty_ids: [u32; 0] = [];
    run_case(
        &model,
        &loads,
        9.81,
        Some(&empty_ids),
        &expected,
        "gravity_elements 空列表",
    );
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 8：指定位移数值变化（固定集合不变）
    set_frame_state(&mut model, &FrameState::default());
    model.set_constraint(3, 1, -0.01).unwrap();
    let loads = loads_with(&[(2, 1, -500.0)]);
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "指定位移数值变化");
    solves += 1;
    assert_eq!(system.n_solves(), solves);
    // 复原支座位移，避免影响后续（本测试结束前的断言）。
    model.set_constraint(3, 1, 0.0).unwrap();

    assert_eq!(system.n_factorizations(), 1, "全流程只分解一次");
    assert_eq!(system.n_solves(), solves, "回代次数等于工况数");
}

// ======================================================================
// 2. LDLT：与逐工况 solve_linear_ldlt 逐位对拍
// ======================================================================

#[test]
fn ldlt_batch_matches_solve_linear_ldlt() {
    let mut model = frame_model();
    // 单元荷载状态 + 节点荷载；gravity = 0（LDLT 线性入口无 gravity 参数）。
    let mut state = FrameState::default();
    state.udl[0] = -1500.0;
    state.trap[1] = Some((-800.0, -1200.0));
    state.temp[0] = Some((30.0, 20.0));
    state.eps[1] = -0.0008;
    set_frame_state(&mut model, &state);

    let system = assemble_and_factor_for_cases(&model, FactorSolver::Ldlt).unwrap();
    assert_eq!(system.n_factorizations(), 1);

    let loads = loads_with(&[(2, 1, -700.0), (2, 0, 90.0)]);
    let expected = solve_linear_ldlt(&model, &loads).unwrap();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "LDLT 多工况");
    assert_eq!(system.n_factorizations(), 1);
    assert_eq!(system.n_solves(), 1);
}

// ======================================================================
// 2b. 结点局部轴：旋转 + 指定位移数值变化
// ======================================================================

const C45: f64 = std::f64::consts::FRAC_1_SQRT_2;

fn axes_45() -> [[f64; 3]; 3] {
    [[C45, C45, 0.0], [-C45, C45, 0.0], [0.0, 0.0, 1.0]]
}

#[test]
fn direct_batch_preserves_node_axes_and_local_prescribed_value() {
    let (e, a, l, p) = (200e9, 0.01, 4.0, 1000.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, axes_45()).unwrap();
    // 45° 滚动支座（局部 x'）+ 局部 z' 约束。
    m.fix(2, &[0, 2]).unwrap();

    let system = assemble_and_factor_for_cases(&m, FactorSolver::Direct).unwrap();
    let loads = loads_with(&[(2, 1, -p)]);
    let expected = solve_linear_with(&m, &loads, 0.0).unwrap();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let actual = system.solve_case(&m, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "局部轴 + 全局节点荷载");
    assert_eq!(system.n_solves(), 1);

    // 同一固定集合下改变局部 x' 的指定位移数值（重建 RHS）。
    m.set_constraint(2, 0, 0.001).unwrap();
    let expected = solve_linear_with(&m, &loads, 0.0).unwrap();
    let actual = system.solve_case(&m, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "局部轴 + 指定位移数值变化");
    assert_eq!(system.n_solves(), 2);
    assert_eq!(system.n_factorizations(), 1);
}

// ======================================================================
// 3. 壳压：直接法逐位对拍
// ======================================================================

fn shell_model() -> Model {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut m = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            m.add_node(id(i, j), [i as f64, j as f64, 0.0]).unwrap();
        }
    }
    // 左边缘完全固支（悬臂板），右边缘自由。
    for j in 0..=n {
        m.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            m.add_element(Box::new(Shell4::new(
                (j * n + i + 1) as u32,
                nodes,
                E,
                0.3,
                0.1,
            )))
            .unwrap();
        }
    }
    m
}

fn set_shell_pressure(model: &mut Model, pressure: f64) {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model.elements[j * n + i] = Box::new(
                Shell4::new((j * n + i + 1) as u32, nodes, E, 0.3, 0.1).with_pressure(pressure),
            );
        }
    }
}

#[test]
fn direct_batch_matches_linear_with_for_shell_pressure() {
    let mut model = shell_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    assert_eq!(system.n_factorizations(), 1);

    let loads = Loads::new();
    for (k, pressure) in [-1000.0f64, -2500.0].iter().enumerate() {
        set_shell_pressure(&mut model, *pressure);
        let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
        let case = LinearCase {
            loads: &loads,
            gravity: 0.0,
            gravity_elements: None,
        };
        let actual = system.solve_case(&model, &case).unwrap();
        assert_case_bits_eq(&actual, &expected, &format!("壳压工况 {}", k + 1));
        assert_eq!(system.n_solves(), k + 1);
        assert_eq!(system.n_factorizations(), 1);
    }

    // 换回零压力 + 节点荷载，确认单元荷载状态确实随当前模型变化。
    set_shell_pressure(&mut model, 0.0);
    let loads = loads_with(&[(3, 2, -100.0)]);
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "壳压切回零 + 节点荷载");
    assert_eq!(system.n_solves(), 3);
    assert_eq!(system.n_factorizations(), 1);
}

// ======================================================================
// 4. 自动约束：基 flags 复用 + 逐工况荷载复现旧错误
// ======================================================================

fn plate_model() -> Model {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut m = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            m.add_node(id(i, j), [i as f64, j as f64, 0.0]).unwrap();
        }
    }
    // 简支边界：四边 w = 0；纯板的 u/v/θz 由零刚度自动约束处理。
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                m.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            m.add_element(Box::new(Plate4::new(
                (j * n + i + 1) as u32,
                nodes,
                E,
                0.3,
                0.1,
            )))
            .unwrap();
        }
    }
    m
}

fn set_plate_pressure(model: &mut Model, pressure: f64) {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model.elements[j * n + i] = Box::new(
                Plate4::new((j * n + i + 1) as u32, nodes, E, 0.3, 0.1).with_pressure(pressure),
            );
        }
    }
}

#[test]
fn auto_constrained_case_load_reproduces_old_error() {
    let mut model = plate_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    assert_eq!(system.n_factorizations(), 1);

    // 纯板的面内 u（节点 5 = 中心节点，分量 0）被零刚度自动约束。
    let loads = loads_with(&[(5, 0, 123.0)]);
    let old = solve_linear(&model, &loads).unwrap_err();
    assert_eq!(old.code(), "INVALID_MODEL", "旧路径应报 INVALID_MODEL");
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "批量路径应报同一错误码");
    let msg = err.to_string();
    assert!(
        msg.contains("自动约束") && msg.contains("没有传力路径"),
        "错误消息应明确是自动约束自由度上的荷载：{msg}"
    );
    assert_eq!(system.n_solves(), 0, "被拒绝的工况不应计一次回代");

    // 正常工况（壳压落在有刚度的 w 上）仍可求解，且与旧路径逐位一致。
    set_plate_pressure(&mut model, -1000.0);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    assert!(!expected.auto_constrained.is_empty());
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "自动约束模型上的壳压工况");
    assert_eq!(system.n_solves(), 1);
    assert_eq!(system.n_factorizations(), 1);
}

// ======================================================================
// 5. 固定集合 / 结构变化必须显式报错
// ======================================================================

fn empty_case_loads() -> Loads {
    Loads::new()
}

#[test]
fn fixed_set_change_is_rejected() {
    // 新增固定自由度
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.fix(2, &[0]).unwrap();
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("固定自由度集合"),
        "新增约束应点名固定自由度集合：{err}"
    );
    assert_eq!(system.n_solves(), 0);

    // 减少固定自由度：分解时有额外约束、当前模型没有
    let mut with_extra = frame_model();
    with_extra.fix(2, &[0]).unwrap();
    let system = assemble_and_factor_for_cases(&with_extra, FactorSolver::Direct).unwrap();
    let without_extra = frame_model();
    let err = system.solve_case(&without_extra, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("固定自由度集合"),
        "减少约束应点名固定自由度集合：{err}"
    );
    assert_eq!(system.n_solves(), 0);
}

#[test]
fn structural_state_change_is_rejected() {
    // 弹簧变化
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.add_spring(2, 0, 1.0e6).unwrap();
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("结构状态"),
        "弹簧变化应点名结构状态：{err}"
    );
    assert_eq!(system.n_solves(), 0);

    // 拓扑变化：新增节点
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.add_node(4, [7.5, 0.0, 0.0]).unwrap();
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("分解后"),
        "拓扑变化应点名分解后变化：{err}"
    );
    assert_eq!(system.n_solves(), 0);

    // 单元大类变化：plate4 换成 shell4（id / 节点 / 分量不变，类别不同）
    let mut model = plate_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.elements[0] = Box::new(Shell4::new(1, [1, 2, 5, 4], E, 0.3, 0.1));
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("结构状态"),
        "换单元大类应点名结构状态：{err}"
    );
    assert_eq!(system.n_solves(), 0);
}

// ======================================================================
// 6. MPC / 悬链线：显式拒绝（构造与逐工况均不静默）
// ======================================================================

fn mpc_model() -> Model {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], E, A, 1)))
        .unwrap();
    m.add_element(Box::new(Truss::new(2, [1, 3], E, A, 1)))
        .unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
        .unwrap();
    m
}

#[test]
fn mpc_is_explicitly_rejected() {
    let model = mpc_model();
    let err = match assemble_and_factor_for_cases(&model, FactorSolver::Direct) {
        Ok(_) => panic!("含 MPC 的模型不应构造成功"),
        Err(e) => e,
    };
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("MPC"), "应点名 MPC：{err}");

    // 旧的 LDL^T 复用系统（支持 MPC 的基准）也不能误用批量接口静默重算。
    let system = assemble_and_factor(&model, 0.0).unwrap();
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("MPC"), "应点名 MPC：{err}");
}

fn catenary_model() -> Model {
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [10.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[0, 1]).unwrap();
    m.add_element(Box::new(CatenaryCable::new(
        1,
        [1, 2],
        2.0e11,
        1.0e-3,
        10.2,
        2,
    )))
    .unwrap();
    m
}

#[test]
fn catenary_is_explicitly_rejected() {
    let model = catenary_model();
    let err = match assemble_and_factor_for_cases(&model, FactorSolver::Ldlt) {
        Ok(_) => panic!("含悬链线的模型不应构造成功"),
        Err(e) => e,
    };
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("悬链线"), "应点名悬链线：{err}");
}

// ======================================================================
// 7. 新构造的纯刚度基不能用旧 solve 静默叠加
// ======================================================================

#[test]
fn case_mode_system_rejects_legacy_solve() {
    let model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let loads = loads_with(&[(2, 1, -1000.0)]);
    let err = system.solve(&model, &loads).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(
        err.to_string().contains("solve_case"),
        "应提示改用 solve_case：{err}"
    );
}
