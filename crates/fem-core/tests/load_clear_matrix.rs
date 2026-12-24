//! **逐工况清荷载覆盖矩阵**（`load_clear.rs` 的补充）。
//!
//! 对每个代表性单元执行“设置荷载 → 求解 → `clear_loads` → 同模型求解”，
//! 要求清后位移/反力与**未施加荷载**的同一模型**逐位一致**，并确认有载工况
//! 确实非零（否则测试无效）。
//!
//! 覆盖：`Frame2D`、`Shell3`、`Plate3`、`Membrane3`、四种共旋板/膜
//! （`Plate4Corotational` / `Membrane4Corotational` /
//! `Plate3Corotational` / `Membrane3Corotational`）、共旋壳
//! （`Shell3Corotational` / `Shell4Corotational`）、`Hex8TL`、`Truss`、`Cable`。
//!
//! 不在此文件做“求解对拍”的两类（原因见 `load_clear.rs` 对应测试）：
//! * `CatenaryCable`：只接入非线性静力，用端力/切线逐位对拍；
//! * `TensionMembrane4`：只接入非线性静力，且 `prestrain` 是横向刚度来源，
//!   clear 会一并清掉，用等效节点荷载对拍。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::cable::Cable;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::plate_membrane::{Membrane3, Plate3};
use fem_core::element::plate_membrane_corotational::{
    Membrane3Corotational, Membrane4Corotational, Plate3Corotational, Plate4Corotational,
};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::truss::Truss;
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;
const ALPHA: f64 = 1.2e-5;
const Q_PRESSURE: f64 = -5000.0;

fn assert_bitwise_eq(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 长度不同");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.to_bits() == y.to_bits(),
            "{what}[{i}]: 实际 {x:.17e}，期望 {y:.17e}（逐位不一致）"
        );
    }
}

fn moved(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-18)
}

/// 有载 → 清除 → 与无载模型逐位一致（位移与反力都对比）。
fn assert_clear_restores(base: &Model, loaded: &mut Model, what: &str) {
    let r_base = solve_linear(base, &Loads::new()).unwrap();
    let r_loaded = solve_linear(loaded, &Loads::new()).unwrap();
    assert!(
        moved(&r_loaded.displacements, &r_base.displacements)
            || moved(&r_loaded.reactions, &r_base.reactions),
        "{what}: 有载工况应与无载工况不同（否则测试无效）"
    );

    loaded.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(loaded, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        &format!("{what} clear 后位移"),
    );
    assert_bitwise_eq(
        &r_cleared.reactions,
        &r_base.reactions,
        &format!("{what} clear 后反力"),
    );
}

// ===========================================================================
// Frame2D / Shell3
// ===========================================================================

fn frame2d_model() -> Model {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame2D::new(1, [1, 2], E, 0.01, 1e-4)
            .with_density(7850.0)
            .with_section_depth(0.35)
            .with_thermal_expansion(ALPHA),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m
}

#[test]
fn frame2d_clear_loads_restores_unloaded_solution() {
    let base = frame2d_model();
    let mut loaded = frame2d_model();
    loaded
        .set_element_local_distributed_load(1, 1, -200.0, -400.0)
        .unwrap();
    loaded
        .set_element_temperature(1, 45.0, 25.0, ALPHA)
        .unwrap();
    loaded.elements[0].set_initial_strain(-2e-4).unwrap();
    assert_clear_restores(&base, &mut loaded, "frame2d");
}

fn shell3_model() -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Shell3::new(1, [1, 2, 3], E, NU, 0.01)
            .with_density(7850.0)
            .with_thermal_expansion(ALPHA),
    ))
    .unwrap();
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn shell3_clear_loads_restores_unloaded_solution() {
    let base = shell3_model();
    let mut loaded = shell3_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    loaded
        .set_element_temperature(1, 45.0, 25.0, ALPHA)
        .unwrap();
    loaded
        .set_element_initial_strain_2d(1, 1.5e-4, -2.5e-4, 3.0e-5)
        .unwrap();
    loaded.elements[0].set_membrane_load(250.0, -400.0).unwrap();
    assert_clear_restores(&base, &mut loaded, "shell3");
}

// ===========================================================================
// Plate3 / Membrane3
// ===========================================================================

fn triangle_nodes(m: &mut Model) {
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 1.0, 0.0]).unwrap();
}

fn plate3_model() -> Model {
    let mut m = Model::new(6);
    triangle_nodes(&mut m);
    m.add_element(Box::new(
        Plate3::new(1, [1, 2, 3], E, NU, 0.01)
            .with_density(7850.0)
            .with_thermal_expansion(ALPHA),
    ))
    .unwrap();
    // 固定边 1-2，并约束节点 3 的 θx，消除绕固定边的刚体转动。
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m.fix(3, &[3]).unwrap();
    m
}

#[test]
fn plate3_clear_loads_restores_unloaded_solution() {
    let base = plate3_model();
    let mut loaded = plate3_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    loaded.set_element_temperature(1, 0.0, 30.0, ALPHA).unwrap();
    assert_clear_restores(&base, &mut loaded, "plate3");
}

fn membrane3_model() -> Model {
    let mut m = Model::new(6);
    triangle_nodes(&mut m);
    m.add_element(Box::new(
        Membrane3::new(1, [1, 2, 3], E, NU, 0.01)
            .with_density(2700.0)
            .with_thermal_expansion(ALPHA),
    ))
    .unwrap();
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn membrane3_clear_loads_restores_unloaded_solution() {
    let base = membrane3_model();
    let mut loaded = membrane3_model();
    loaded.elements[0].set_membrane_load(1000.0, 500.0).unwrap();
    loaded
        .set_element_initial_strain_2d(1, 2e-4, -1e-4, 5e-5)
        .unwrap();
    loaded.set_element_temperature(1, 40.0, 0.0, ALPHA).unwrap();
    assert_clear_restores(&base, &mut loaded, "membrane3");
}

// ===========================================================================
// 四种共旋板 / 膜
// ===========================================================================

fn square_nodes(m: &mut Model) {
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m.add_node(4, [0.0, 1.0, 0.0]).unwrap();
}

fn plate4_corotational_model() -> Model {
    let mut m = Model::new(6);
    square_nodes(&mut m);
    m.add_element(Box::new(Plate4Corotational::new(
        1,
        [1, 2, 3, 4],
        E,
        NU,
        0.01,
    )))
    .unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn plate4_corotational_clear_loads_restores_unloaded_solution() {
    let base = plate4_corotational_model();
    let mut loaded = plate4_corotational_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    assert_clear_restores(&base, &mut loaded, "plate4_corotational");
}

fn membrane4_corotational_model() -> Model {
    let mut m = Model::new(6);
    square_nodes(&mut m);
    m.add_element(Box::new(Membrane4Corotational::new(
        1,
        [1, 2, 3, 4],
        E,
        NU,
        0.01,
    )))
    .unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn membrane4_corotational_clear_loads_restores_unloaded_solution() {
    let base = membrane4_corotational_model();
    let mut loaded = membrane4_corotational_model();
    loaded.elements[0].set_membrane_load(1000.0, 500.0).unwrap();
    assert_clear_restores(&base, &mut loaded, "membrane4_corotational");
}

fn plate3_corotational_model() -> Model {
    let mut m = Model::new(6);
    triangle_nodes(&mut m);
    m.add_element(Box::new(Plate3Corotational::new(1, [1, 2, 3], E, NU, 0.01)))
        .unwrap();
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m.fix(3, &[3]).unwrap();
    m
}

#[test]
fn plate3_corotational_clear_loads_restores_unloaded_solution() {
    let base = plate3_corotational_model();
    let mut loaded = plate3_corotational_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    assert_clear_restores(&base, &mut loaded, "plate3_corotational");
}

fn membrane3_corotational_model() -> Model {
    let mut m = Model::new(6);
    triangle_nodes(&mut m);
    m.add_element(Box::new(Membrane3Corotational::new(
        1,
        [1, 2, 3],
        E,
        NU,
        0.01,
    )))
    .unwrap();
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn membrane3_corotational_clear_loads_restores_unloaded_solution() {
    let base = membrane3_corotational_model();
    let mut loaded = membrane3_corotational_model();
    loaded.elements[0].set_membrane_load(1000.0, 500.0).unwrap();
    assert_clear_restores(&base, &mut loaded, "membrane3_corotational");
}

// ===========================================================================
// 共旋壳
// ===========================================================================

fn shell4_corotational_model() -> Model {
    let mut m = Model::new(6);
    square_nodes(&mut m);
    m.add_element(Box::new(Shell4Corotational::new(
        1,
        [1, 2, 3, 4],
        E,
        NU,
        0.01,
    )))
    .unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn shell4_corotational_clear_loads_restores_unloaded_solution() {
    let base = shell4_corotational_model();
    let mut loaded = shell4_corotational_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    loaded.elements[0].set_membrane_load(250.0, -400.0).unwrap();
    assert_clear_restores(&base, &mut loaded, "shell4_corotational");
}

fn shell3_corotational_model() -> Model {
    let mut m = Model::new(6);
    triangle_nodes(&mut m);
    m.add_element(Box::new(Shell3Corotational::new(1, [1, 2, 3], E, NU, 0.01)))
        .unwrap();
    for n in [1u32, 2] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn shell3_corotational_clear_loads_restores_unloaded_solution() {
    let base = shell3_corotational_model();
    let mut loaded = shell3_corotational_model();
    loaded.set_element_pressure(1, Q_PRESSURE).unwrap();
    loaded.elements[0].set_membrane_load(250.0, -400.0).unwrap();
    assert_clear_restores(&base, &mut loaded, "shell3_corotational");
}

// ===========================================================================
// Hex8TL（几何非线性实体的线性静力路径：零构形切线）
// ===========================================================================

const CUBE: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
];

fn hex8_tl_model() -> Model {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(
        Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_density(7850.0),
    ))
    .unwrap();
    for n in [1u32, 4, 5, 8] {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m
}

#[test]
fn hex8_tl_clear_loads_restores_unloaded_solution() {
    let base = hex8_tl_model();
    let mut loaded = hex8_tl_model();
    loaded.set_element_face_pressure(1, 6, 1.0e6).unwrap();
    assert_clear_restores(&base, &mut loaded, "hex8_tl");
}

// ===========================================================================
// Truss / Cable（初始应变）
// ===========================================================================

#[test]
fn truss_clear_loads_restores_unloaded_solution() {
    let build = || {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], E, 0.01, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        m
    };
    let base = build();
    let mut loaded = build();
    loaded.elements[0].set_initial_strain(-1e-3).unwrap();
    assert_clear_restores(&base, &mut loaded, "truss");
}

#[test]
fn cable_clear_loads_restores_unloaded_solution() {
    let build = || {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Cable::new(1, [1, 2], E, 0.01, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        m.fix(2, &[0]).unwrap();
        m
    };
    let base = build();
    let mut loaded = build();
    loaded.elements[0].set_initial_strain(-1e-3).unwrap();
    assert_clear_restores(&base, &mut loaded, "cable");
}
