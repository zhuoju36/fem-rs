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
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::model::{DofRef, DofState, Model};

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
    assert_bits_eq(
        &actual.displacements,
        &expected.displacements,
        &format!("{what}: displacements"),
    );
    assert_bits_eq(
        &actual.reactions,
        &expected.reactions,
        &format!("{what}: reactions"),
    );
    assert_bits_eq(
        &actual.spring_forces,
        &expected.spring_forces,
        &format!("{what}: spring_forces"),
    );
    assert_bits_eq(
        &actual.mpc_forces,
        &expected.mpc_forces,
        &format!("{what}: mpc_forces"),
    );
    assert_bits_eq(&actual.mass, &expected.mass, &format!("{what}: mass"));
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
        assert_eq!(
            a.element_id, b.element_id,
            "{what}: element_forces element_id"
        );
        assert_bits_eq(
            &a.local,
            &b.local,
            &format!("{what}: element_forces[{}]", a.element_id),
        );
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
        assert_eq!(
            a.element_id, b.element_id,
            "{what}: element_end_displacements element_id"
        );
        assert_bits_eq(
            &a.local,
            &b.local,
            &format!("{what}: element_end_displacements[{}]", a.element_id),
        );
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
    for (i, slot) in model.elements.iter_mut().enumerate().take(2) {
        *slot = Box::new(frame_element(i, state));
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
    let distribute = FrameState {
        udl: [-2000.0, 0.0],
        trap: [None, Some((-1000.0, -3000.0))],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &distribute);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "杆件分布荷载");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 3：温度荷载（均匀升温 + 梯度）
    let thermal = FrameState {
        temp: [Some((60.0, 0.0)), Some((20.0, 35.0))],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &thermal);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "温度荷载");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 4：初始应变（预应力）
    let prestress = FrameState {
        eps: [-0.001, 0.0005],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &prestress);
    let loads = Loads::new();
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    run_case(&model, &loads, 0.0, None, &expected, "初始应变");
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 5：自重
    let weight = FrameState {
        density: [RHO, RHO],
        ..FrameState::default()
    };
    set_frame_state(&mut model, &weight);
    let loads = loads_with(&[(2, 1, -300.0)]);
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    let unfiltered = run_case(&model, &loads, 9.81, None, &expected, "自重");
    let unfiltered_mass: f64 = unfiltered.mass.iter().sum();
    solves += 1;
    assert_eq!(system.n_solves(), solves);

    // ---- 工况 6：gravity_elements 只选单元 2（同时过滤自重与集中质量）
    // 旧路径没有 gravity_elements：用"未选单元密度=0"的等价模型对拍。
    // 注意未选中的单元 1 仍保留**基本单元荷载**（UDL），只过滤自重/质量。
    let filtered_base = FrameState {
        udl: [-1200.0, 400.0],
        ..FrameState::default()
    };
    let filtered_expected = FrameState {
        density: [0.0, RHO],
        ..filtered_base
    };
    set_frame_state(&mut model, &filtered_expected);
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    let actual_state = FrameState {
        density: [RHO, RHO],
        ..filtered_base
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
        ..filtered_base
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
    let state = FrameState {
        udl: [-1500.0, 0.0],
        trap: [None, Some((-800.0, -1200.0))],
        temp: [Some((30.0, 20.0)), None],
        eps: [0.0, -0.0008],
        density: [0.0, 0.0],
    };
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
    assert_eq!(
        err.to_string(),
        old.to_string(),
        "批量路径的自动约束错误应与旧装配路径逐字一致"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("纯板/纯膜单元")
            && msg.contains("节点 5")
            && msg.contains("分量 0")
            && msg.contains("123")
            && msg.contains("荷载没有传力路径")
            && msg.contains("内核不会为它补伪刚度"),
        "错误消息应与旧装配口径一致（owner/分量/荷载/hint）：{msg}"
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

// ======================================================================
// 8. 刚度参数 / 逐元素释放 / 元素配置变化（结构指纹）
// ======================================================================

#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

#[test]
fn stiffness_parameter_changes_are_rejected() {
    let parameters = [
        ("E", E * 2.0, A, I),
        ("A", E, A * 2.0, I),
        ("I", E, A, I * 2.0),
    ];
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    for (name, e, a, i) in parameters {
        let mut model = frame_model();
        let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
        // 同 id / 节点 / 分量 / 单元类型，仅改刚度参数。
        model.elements[0] = Box::new(
            Frame2D::new(1, [1, 2], e, a, i)
                .with_thermal_expansion(ALPHA)
                .with_section_depth(H),
        );
        let err = system.solve_case(&model, &case).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "改 {name} 应被拒绝");
        assert!(
            err.to_string().contains("结构状态"),
            "改 {name} 应点名结构状态：{err}"
        );
        assert_eq!(system.n_solves(), 0);
    }
}

#[test]
fn moved_hinge_is_rejected_even_when_dof_state_stays_conflict() {
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let mut model = frame_model();
    // 左单元右端铰接：节点 2 的转角由右单元提供刚度 ⇒ DofState::Conflict。
    model.elements[0] = Box::new(
        Frame2D::new(1, [1, 2], E, A, I)
            .with_releases(Releases2D::fixed(), Releases2D::hinge())
            .with_thermal_expansion(ALPHA)
            .with_section_depth(H),
    );
    assert_eq!(
        model.dof_states().unwrap()[1][2],
        DofState::Conflict,
        "初始模型节点 2 转角应为 Conflict"
    );
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();

    // 把铰从左单元右端移到右单元左端：DofState 仍是 Conflict，但逐元素释放
    // 配置改变 ⇒ K 改变，必须拒绝。
    model.elements[0] = Box::new(
        Frame2D::new(1, [1, 2], E, A, I)
            .with_thermal_expansion(ALPHA)
            .with_section_depth(H),
    );
    model.elements[1] = Box::new(
        Frame2D::new(2, [2, 3], E, A, I)
            .with_releases(Releases2D::hinge(), Releases2D::fixed())
            .with_thermal_expansion(ALPHA)
            .with_section_depth(H),
    );
    assert_eq!(
        model.dof_states().unwrap()[1][2],
        DofState::Conflict,
        "移动铰后节点 2 转角仍应为 Conflict"
    );
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("结构状态"),
        "铰移动应点名结构状态：{err}"
    );
    assert_eq!(system.n_solves(), 0);
}

#[test]
fn element_removal_reordering_and_same_kind_replacement_are_rejected() {
    let loads = empty_case_loads();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };

    // 删除单元
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.elements.pop();
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("结构状态"), "删除单元：{err}");
    assert_eq!(system.n_solves(), 0);

    // 重排单元
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.elements.swap(0, 1);
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("结构状态"), "重排单元：{err}");
    assert_eq!(system.n_solves(), 0);

    // 同 kind / 同 id / 同节点 / 同分量替换：plate4 → membrane4
    let mut model = plate_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.elements[0] = Box::new(Membrane4::new(1, [1, 2, 5, 4], E, 0.3, 0.1));
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("结构状态"),
        "同 kind 替换应点名结构状态：{err}"
    );
    assert_eq!(system.n_solves(), 0);

    // 结点局部轴变化
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    model.set_node_axes(2, axes_45()).unwrap();
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("结构状态"),
        "局部轴变化应点名结构状态：{err}"
    );
    assert_eq!(system.n_solves(), 0);
}

#[test]
fn gravity_elements_unknown_id_is_rejected() {
    let model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let loads = empty_case_loads();
    let unknown = [99u32];
    let case = LinearCase {
        loads: &loads,
        gravity: 9.81,
        gravity_elements: Some(&unknown),
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        err.to_string().contains("gravity_elements") && err.to_string().contains("99"),
        "未知单元号应点名 gravity_elements 与 id：{err}"
    );
    assert_eq!(system.n_solves(), 0);
}

// ======================================================================
// 9. 非零弹簧的批量对拍
// ======================================================================

#[test]
fn spring_batch_matches_linear_with() {
    let mut model = frame_model();
    model.add_spring(2, 1, 2.0e6).unwrap();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let loads = loads_with(&[(2, 1, -1000.0), (3, 0, 100.0)]);
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    assert!(
        expected.spring_forces.iter().any(|v| *v != 0.0),
        "测试模型应产生非零弹簧力"
    );
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "非零弹簧批量工况");
    assert_eq!(system.n_solves(), 1);
    assert_eq!(system.n_factorizations(), 1);
}

// ======================================================================
// 10. 倾斜纯板/纯膜：自动局部基路径
// ======================================================================

/// 2×2 倾斜面（绕 X 转 45°）的纯板/纯膜网格：局部 `(x,y,0)` →
/// 全局 `(x, y/√2, y/√2)`。纯板简支边固定局部法向 w；纯膜左边界固定局部
/// 面内 0/1。其余被抑制分量由装配层自动局部基下的零刚度约束处理。
fn inclined_model(membrane: bool) -> Model {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut m = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            m.add_node(id(i, j), [i as f64, j as f64 * C45, j as f64 * C45])
                .unwrap();
        }
    }
    if membrane {
        for j in 0..=n {
            m.fix(id(0, j), &[0, 1]).unwrap();
        }
    } else {
        for j in 0..=n {
            for i in 0..=n {
                if i == 0 || j == 0 || i == n || j == n {
                    m.fix(id(i, j), &[2]).unwrap();
                }
            }
        }
    }
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let eid = (j * n + i + 1) as u32;
            if membrane {
                m.add_element(Box::new(Membrane4::new(eid, nodes, E, 0.3, 0.1)))
                    .unwrap();
            } else {
                m.add_element(Box::new(Plate4::new(eid, nodes, E, 0.3, 0.1)))
                    .unwrap();
            }
        }
    }
    m
}

fn set_inclined_loads(model: &mut Model, membrane: bool, pressure: f64, membrane_load: (f64, f64)) {
    let n = 2usize;
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let eid = (j * n + i + 1) as u32;
            model.elements[j * n + i] = if membrane {
                Box::new(
                    Membrane4::new(eid, nodes, E, 0.3, 0.1)
                        .with_membrane_load(membrane_load.0, membrane_load.1),
                )
            } else {
                Box::new(Plate4::new(eid, nodes, E, 0.3, 0.1).with_pressure(pressure))
            };
        }
    }
}

#[test]
fn inclined_plate_and_membrane_auto_basis_batch_matches_linear_with() {
    let loads = Loads::new();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };

    // 倾斜纯板：压力工况
    let mut model = inclined_model(false);
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    set_inclined_loads(&mut model, false, -1000.0, (0.0, 0.0));
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    assert!(!expected.auto_constrained.is_empty());
    assert!(!expected.auto_local_axes.is_empty());
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "倾斜纯板自动局部基 + 压力");
    assert_eq!(system.n_solves(), 1);
    assert_eq!(system.n_factorizations(), 1);

    // 倾斜纯膜：面内牵引工况
    let mut model = inclined_model(true);
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    set_inclined_loads(&mut model, true, 0.0, (1000.0, 300.0));
    let expected = solve_linear_with(&model, &loads, 0.0).unwrap();
    assert!(!expected.auto_constrained.is_empty());
    assert!(!expected.auto_local_axes.is_empty());
    let actual = system.solve_case(&model, &case).unwrap();
    assert_case_bits_eq(&actual, &expected, "倾斜纯膜自动局部基 + 面内牵引");
    assert_eq!(system.n_solves(), 1);
    assert_eq!(system.n_factorizations(), 1);
}

#[test]
fn inclined_auto_constraint_error_uses_local_basis_message() {
    // 绕 X 转 45° 的倾斜纯板：局部 e1 仍是全局 X。给中心节点加全局 X 力
    // 落在自动约束的局部分量 0 上，必须与旧路径同口径报错并点名自动局部基。
    let model = inclined_model(false);
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let loads = loads_with(&[(5, 0, 123.0)]);
    let old = solve_linear(&model, &loads).unwrap_err();
    assert_eq!(old.code(), "INVALID_MODEL");
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert_eq!(
        err.to_string(),
        old.to_string(),
        "倾斜自动局部基错误应与旧装配路径逐字一致"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("自动局部基")
            && msg.contains("纯板/纯膜单元")
            && msg.contains("节点 5")
            && msg.contains("分量 0")
            && msg.contains("荷载没有传力路径")
            && msg.contains("内核不会为它补伪刚度"),
        "倾斜自动局部基错误应点名 owner/局部基/hint：{msg}"
    );
    assert_eq!(system.n_solves(), 0);
}

// ======================================================================
// 11. 旧 assemble_and_factor(gravity) 关系：solve 保持兼容，solve_case 显式拒绝
// ======================================================================

#[test]
fn legacy_gravity_factor_keeps_solve_and_rejects_solve_case() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I).with_density(RHO)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();

    let loads = loads_with(&[(2, 1, -4000.0)]);
    let system = assemble_and_factor(&model, 9.81).unwrap();
    let expected = solve_linear_with(&model, &loads, 9.81).unwrap();
    let actual = system.solve(&model, &loads).unwrap();
    assert_case_bits_eq(
        &actual,
        &expected,
        "旧 assemble_and_factor(gravity) + solve",
    );
    assert_eq!(system.n_solves(), 1);
    assert_eq!(system.n_factorizations(), 1);

    let case = LinearCase {
        loads: &loads,
        gravity: 9.81,
        gravity_elements: None,
    };
    let err = system.solve_case(&model, &case).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(
        err.to_string().contains("assemble_and_factor") && err.to_string().contains("基准荷载"),
        "旧系统应显式提示不能 solve_case 以免丢基准荷载：{err}"
    );
    assert_eq!(system.n_solves(), 1, "被拒绝的 solve_case 不应计回代");
    assert_eq!(system.n_factorizations(), 1);
}

// ======================================================================
// 12. 独立解析 oracle（不经过旧 solve_linear_with / add_element_loads 对拍）
// ======================================================================

#[test]
fn batch_cases_match_independent_analytic_oracles() {
    // (a) 简支梁均布荷载：δ_mid = 5wL⁴/(384EI)，支座反力 wL/2
    let (l, w) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I)
                .with_releases(Releases2D::hinge(), Releases2D::fixed())
                .with_udl(-w),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I)
                .with_releases(Releases2D::fixed(), Releases2D::hinge())
                .with_udl(-w),
        ))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    model.fix(3, &[0, 1]).unwrap();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let loads = Loads::new();
    let case = LinearCase {
        loads: &loads,
        gravity: 0.0,
        gravity_elements: None,
    };
    let r = system.solve_case(&model, &case).unwrap();
    let expected_mid = -5.0 * w * l.powi(4) / (384.0 * E * I);
    assert_rel(r.displacements[4], expected_mid, 1e-10, "简支梁跨中挠度");
    assert_rel(r.reactions[1], w * l / 2.0, 1e-10, "简支梁左反力");
    assert_rel(r.reactions[7], w * l / 2.0, 1e-10, "简支梁右反力");

    // (b) 两端固定杆均匀升温：N = −EAαΔt，端力/反力解析对拍
    let (alpha, dt, tl) = (ALPHA, 50.0, 4.0);
    let n0 = E * A * alpha * dt;
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [tl, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[0, 1, 2]).unwrap();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let r = system.solve_case(&model, &case).unwrap();
    assert_rel(r.element_forces[0].local[0], n0, 1e-12, "温度端力 local[0]");
    assert_rel(
        r.element_forces[0].local[3],
        -n0,
        1e-12,
        "温度端力 local[3]",
    );
    assert_rel(r.reactions[0], n0, 1e-12, "温度左反力");
    assert_rel(r.reactions[3], -n0, 1e-12, "温度右反力");

    // (c) 悬臂自重：总竖向反力 = ρALg；Frame2D 集中质量总和 = 2ρAL
    let gl = 5.0;
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [gl, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I).with_density(RHO)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let r = system
        .solve_case(
            &model,
            &LinearCase {
                loads: &loads,
                gravity: 9.81,
                gravity_elements: None,
            },
        )
        .unwrap();
    let total_weight = RHO * A * gl * 9.81;
    assert_rel(r.reactions[1], total_weight, 1e-12, "悬臂自重力总反力");
    let total_mass: f64 = r.mass.iter().sum();
    assert_rel(
        total_mass,
        2.0 * RHO * A * gl,
        1e-12,
        "Frame2D 集中质量总和",
    );
}

// ======================================================================
// 13. 矩阵 RHS：一个分解 + 一次多列回代，逐工况结果与 solve_case 逐位一致
// ======================================================================

#[test]
fn matrix_batch_matches_individual_solve_case_for_direct_and_ldlt() {
    let loads0 = loads_with(&[(2, 1, -1000.0)]);
    let loads1 = loads_with(&[(3, 0, 250.0)]);
    let loads2 = Loads::new();
    let states = [
        FrameState::default(),
        FrameState {
            udl: [-2000.0, 0.0],
            density: [RHO, RHO],
            ..FrameState::default()
        },
        FrameState {
            temp: [Some((60.0, 0.0)), Some((20.0, 35.0))],
            ..FrameState::default()
        },
    ];
    let cases = [
        LinearCase {
            loads: &loads0,
            gravity: 0.0,
            gravity_elements: None,
        },
        LinearCase {
            loads: &loads1,
            gravity: 9.81,
            gravity_elements: None,
        },
        LinearCase {
            loads: &loads2,
            gravity: 0.0,
            gravity_elements: None,
        },
    ];

    for solver in [FactorSolver::Direct, FactorSolver::Ldlt] {
        let mut model = frame_model();
        let system = assemble_and_factor_for_cases(&model, solver).unwrap();

        // 基准：逐工况改荷载后各调用一次 solve_case。
        let mut expected = Vec::new();
        for (index, case) in cases.iter().enumerate() {
            set_frame_state(&mut model, &states[index]);
            expected.push(system.solve_case(&model, case).unwrap());
        }

        // 批处理：一个 RHS 矩阵，回调负责把模型置为该工况的完整单元荷载状态。
        set_frame_state(&mut model, &FrameState::default());
        let mut apply_log = Vec::new();
        let actual = system
            .solve_cases(&mut model, &cases, |index, m| {
                apply_log.push(index);
                set_frame_state(m, &states[index]);
                Ok(())
            })
            .unwrap();

        assert_eq!(
            apply_log,
            vec![0, 1, 2, 0, 1, 2],
            "装配与恢复两遍都必须施加各工况荷载"
        );
        assert_eq!(actual.len(), cases.len());
        for (index, expected_case) in expected.iter().enumerate() {
            assert_case_bits_eq(
                &actual[index],
                expected_case,
                &format!("{solver:?} 工况 {index} 矩阵批量解"),
            );
        }
        assert_eq!(
            system.n_factorizations(),
            1,
            "三个工况必须只分解一次（{solver:?}）"
        );
        assert_eq!(
            system.n_solves(),
            cases.len() * 2,
            "逐工况基准 + 批量回代共 2N 次回代（{solver:?}）"
        );
    }
}

#[test]
fn empty_matrix_batch_is_a_noop() {
    let mut model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let none: [LinearCase<'_>; 0] = [];
    let results = system
        .solve_cases(&mut model, &none, |_, _| Ok(()))
        .unwrap();
    assert!(results.is_empty());
    assert_eq!(system.n_factorizations(), 1);
    assert_eq!(system.n_solves(), 0);
}

#[test]
fn recover_case_rejects_mismatched_pass2_rhs() {
    let model = frame_model();
    let system = assemble_and_factor_for_cases(&model, FactorSolver::Direct).unwrap();
    let mut batch = system.linear_batch().unwrap();
    let loads_a = loads_with(&[(2, 1, -1000.0)]);
    let loads_b = loads_with(&[(2, 1, -2000.0)]);
    let case_a = LinearCase {
        loads: &loads_a,
        gravity: 0.0,
        gravity_elements: None,
    };
    let case_b = LinearCase {
        loads: &loads_b,
        gravity: 0.0,
        gravity_elements: None,
    };
    batch.push_case(&model, &case_a).unwrap();
    batch.solve().unwrap();
    let err = batch.recover_case(0, &model, &case_b).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("荷载右端项"));
}
