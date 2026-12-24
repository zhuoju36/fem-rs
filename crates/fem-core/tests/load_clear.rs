//! **逐工况清荷载 / 壳板法向压力 setter** 验收测试。
//!
//! 覆盖：
//! 1. `Element::set_pressure` 与建模时传 `pressure` **逐位一致**（shell4 /
//!    shell3 / plate4 / plate3 及共旋版本）；
//! 2. `Element::clear_loads` 清除**全部**荷载状态，清完后同一模型求解结果与
//!    未施加荷载的模型逐位一致（frame3d / shell4 / plate4 / membrane4 /
//!    hex8 / tet4）；悬链线（仅非线性路径）与张拉膜（仅非线性、清除会去掉
//!    提供横向刚度的预应变）用**端力/切线/等效节点荷载**逐位对拍，见文件内
//!    各测试说明；
//! 3. 清除不是"只清节点荷载"：分布荷载、压力、膜荷载、温度、初始应变、
//!    实体面压、悬链线索荷载全部被清掉；
//! 4. 清除保留结构/材料属性（截面高度、释放、密度、α、局部转角等）；
//! 5. 非法值 / 不支持类型显式报错；
//! 6. 模型级批量/单元素清除先预检，任一单元拒绝时**不留下半状态**；
//! 7. `clear_loads` / `precheck_clear_loads` 默认 **fail-closed**：只覆盖
//!    `clear_loads` 而漏覆盖预检的探针，在任何修改前就被拒绝。
//!
//! 更完整的“各单元设置→清除→求解”矩阵见 `tests/load_clear_matrix.rs`。

use std::cell::Cell;
use std::rc::Rc;

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::cable::Cable;
use fem_core::element::catenary::{
    CatenaryCable, CatenaryLineLoad, CatenaryLoadFrame, CatenaryPointLoad,
};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::frame3d::{Frame3D, Releases3D};
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::plate_membrane_corotational::{
    Membrane4Corotational, Plate3Corotational, Plate4Corotational,
};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::Shell4;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::tension_membrane::TensionMembrane4;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::{FemError, Result as FemResult};
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;
const ALPHA: f64 = 1.2e-5;
const Q_PRESSURE: f64 = -5000.0;

fn zero_ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dofs: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dofs,
    }
}

fn assert_bitwise_eq(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: 长度不同 {} vs {}",
        a.len(),
        b.len()
    );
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

// ===========================================================================
// 1. 压力 setter 与构造 pressure 逐位一致
// ===========================================================================

#[test]
fn pressure_setter_matches_builder_bitwise_for_all_shell_and_plate_types() {
    let square = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

    let check4 = |a: Box<dyn Element>, b: Box<dyn Element>, what: &str| {
        let u = vec![0.0; a.n_local()];
        let dofs: Vec<usize> = (0..a.n_local()).collect();
        let ctx = zero_ctx(&square, &u, &dofs);
        let fa = a.equivalent_nodal_loads(&ctx).unwrap();
        let fb = b.equivalent_nodal_loads(&ctx).unwrap();
        assert_bitwise_eq(&fa, &fb, &format!("{what} equivalent_nodal_loads"));
        let (ka, fia) = a.tangent(&ctx).unwrap();
        let (kb, fib) = b.tangent(&ctx).unwrap();
        assert_bitwise_eq(&ka, &kb, &format!("{what} tangent stiffness"));
        assert_bitwise_eq(&fia, &fib, &format!("{what} tangent load"));
    };
    let check3 = |a: Box<dyn Element>, b: Box<dyn Element>, what: &str| {
        let u = vec![0.0; a.n_local()];
        let dofs: Vec<usize> = (0..a.n_local()).collect();
        let ctx = zero_ctx(&triangle, &u, &dofs);
        let fa = a.equivalent_nodal_loads(&ctx).unwrap();
        let fb = b.equivalent_nodal_loads(&ctx).unwrap();
        assert_bitwise_eq(&fa, &fb, &format!("{what} equivalent_nodal_loads"));
        let (ka, fia) = a.tangent(&ctx).unwrap();
        let (kb, fib) = b.tangent(&ctx).unwrap();
        assert_bitwise_eq(&ka, &kb, &format!("{what} tangent stiffness"));
        assert_bitwise_eq(&fia, &fib, &format!("{what} tangent load"));
    };

    let mut s4_set = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.02);
    s4_set.set_pressure(Q_PRESSURE).unwrap();
    check4(
        Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(s4_set),
        "shell4",
    );

    let mut s3_set = Shell3::new(1, [1, 2, 3], E, NU, 0.02);
    s3_set.set_pressure(Q_PRESSURE).unwrap();
    check3(
        Box::new(Shell3::new(1, [1, 2, 3], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(s3_set),
        "shell3",
    );

    let mut p4_set = Plate4::new(1, [1, 2, 3, 4], E, NU, 0.02);
    p4_set.set_pressure(Q_PRESSURE).unwrap();
    check4(
        Box::new(Plate4::new(1, [1, 2, 3, 4], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(p4_set),
        "plate4",
    );

    let mut p3_set = Plate3::new(1, [1, 2, 3], E, NU, 0.02);
    p3_set.set_pressure(Q_PRESSURE).unwrap();
    check3(
        Box::new(Plate3::new(1, [1, 2, 3], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(p3_set),
        "plate3",
    );

    let mut src4_set = Shell4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.02);
    src4_set.set_pressure(Q_PRESSURE).unwrap();
    check4(
        Box::new(Shell4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(src4_set),
        "shell4_corotational",
    );

    let mut src3_set = Shell3Corotational::new(1, [1, 2, 3], E, NU, 0.02);
    src3_set.set_pressure(Q_PRESSURE).unwrap();
    check3(
        Box::new(Shell3Corotational::new(1, [1, 2, 3], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(src3_set),
        "shell3_corotational",
    );

    let mut p4c_set = Plate4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.02);
    p4c_set.set_pressure(Q_PRESSURE).unwrap();
    check4(
        Box::new(Plate4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(p4c_set),
        "plate4_corotational",
    );

    let mut p3c_set = Plate3Corotational::new(1, [1, 2, 3], E, NU, 0.02);
    p3c_set.set_pressure(Q_PRESSURE).unwrap();
    check3(
        Box::new(Plate3Corotational::new(1, [1, 2, 3], E, NU, 0.02).with_pressure(Q_PRESSURE)),
        Box::new(p3c_set),
        "plate3_corotational",
    );

    let mut tm_set = TensionMembrane4::new(1, [1, 2, 3, 4], E, NU, 0.01);
    tm_set.set_pressure(Q_PRESSURE).unwrap();
    check4(
        Box::new(TensionMembrane4::new(1, [1, 2, 3, 4], E, NU, 0.01).with_pressure(Q_PRESSURE)),
        Box::new(tm_set),
        "tension_membrane4",
    );
}

// ===========================================================================
// 2. 非法值 / 不支持类型显式报错
// ===========================================================================

#[test]
fn pressure_setter_rejects_non_finite_and_unsupported_types() {
    let mut s4 = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.02);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = s4.set_pressure(bad).unwrap_err();
        assert!(
            matches!(err, FemError::Invalid(_)),
            "shell4 非有限压力应报 INVALID_MODEL，实际 {err:?}"
        );
        assert!(s4.pressure.is_none(), "失败后不得修改压力状态");
    }

    // 纯膜没有弯曲/横向刚度：显式 INVALID_MODEL（不是静默接受）。
    let mut m4 = Membrane4::new(1, [1, 2, 3, 4], E, NU, 0.02);
    let err = m4.set_pressure(1000.0).unwrap_err();
    assert!(
        matches!(err, FemError::Invalid(_)),
        "membrane4 压力应报 INVALID_MODEL，实际 {err:?}"
    );
    let mut m3 = Membrane3::new(1, [1, 2, 3], E, NU, 0.02);
    let err = m3.set_pressure(1000.0).unwrap_err();
    assert!(
        matches!(err, FemError::Invalid(_)),
        "membrane3 压力应报 INVALID_MODEL，实际 {err:?}"
    );
    let mut m4c = Membrane4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.02);
    let err = m4c.set_pressure(1000.0).unwrap_err();
    assert!(
        matches!(err, FemError::Invalid(_)),
        "membrane4_corotational 压力应报 INVALID_MODEL，实际 {err:?}"
    );

    // 框架 / 实体 / 杆索不支持法向压力：显式 NOT_IMPLEMENTED。
    let mut frame = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 1e-4, 2e-4);
    let err = frame.set_pressure(1.0).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplemented(_)),
        "frame3d 应显式拒绝，实际 {err:?}"
    );

    let mut hex = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let err = hex.set_pressure(1.0).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplemented(_)),
        "hex8 应显式拒绝，实际 {err:?}"
    );

    let mut tet = Tet4::new(1, [1, 2, 3, 4], E, NU);
    let err = tet.set_pressure(1.0).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplemented(_)),
        "tet4 应显式拒绝，实际 {err:?}"
    );

    let mut cable = Cable::new(1, [1, 2], E, 1e-4, 2);
    let err = cable.set_pressure(1.0).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplemented(_)),
        "cable 应显式拒绝，实际 {err:?}"
    );

    let mut cat = CatenaryCable::new(1, [1, 2], E, 1e-4, 10.0, 2);
    let err = cat.set_pressure(1.0).unwrap_err();
    assert!(
        matches!(err, FemError::NotImplemented(_)),
        "catenary 应显式拒绝，实际 {err:?}"
    );
}

// ===========================================================================
// 3. Frame3D：全部荷载 → 求解 → clear → 与未施加荷载模型逐位一致
// ===========================================================================

fn frame3d_model(loaded: bool) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    let mut el = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 2e-4, 3e-4)
        .with_density(7850.0)
        .with_section_depth(0.35)
        .with_thermal_expansion(ALPHA);
    if loaded {
        el = el
            .with_trap_x(100.0, 300.0)
            .with_trap_y(-200.0, -400.0)
            .with_trap_z(150.0, -50.0)
            .with_temperature(45.0, 25.0)
            .with_initial_strain(-2e-4);
    }
    m.add_element(Box::new(el)).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

fn apply_frame3d_loads_via_setters(m: &mut Model) {
    m.set_element_local_distributed_load(1, 0, 100.0, 300.0)
        .unwrap();
    m.set_element_local_distributed_load(1, 1, -200.0, -400.0)
        .unwrap();
    m.set_element_local_distributed_load(1, 2, 150.0, -50.0)
        .unwrap();
    m.set_element_temperature(1, 45.0, 25.0, ALPHA).unwrap();
    m.elements[0].set_initial_strain(-2e-4).unwrap();
}

#[test]
fn frame3d_clear_loads_removes_distributed_temperature_and_initial_strain() {
    let base = frame3d_model(false);
    let built = frame3d_model(true);
    let mut setter = frame3d_model(false);
    apply_frame3d_loads_via_setters(&mut setter);

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "frame3d 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "frame3d clear 后 vs 未施加荷载",
    );
    assert!(
        r_cleared.reactions.iter().all(|v| v.abs() < 1e-18),
        "clear 后反力应全为零：{:?}",
        r_cleared.reactions
    );
}

// ===========================================================================
// 4. Shell4 / Plate4 / Membrane4：压力、膜荷载、温度、初始应变
// ===========================================================================

fn shell_nodes(m: &mut Model) {
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m.add_node(4, [0.0, 1.0, 0.0]).unwrap();
}

fn shell4_model(loaded: bool) -> Model {
    let mut m = Model::new(6);
    shell_nodes(&mut m);
    let mut el = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(7850.0)
        .with_thermal_expansion(ALPHA);
    if loaded {
        el = el
            .with_pressure(Q_PRESSURE)
            .with_membrane_load(250.0, -400.0)
            .with_initial_strain_2d(1.5e-4, -2.5e-4, 3.0e-5)
            .with_temperature(45.0, 25.0);
    }
    m.add_element(Box::new(el)).unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn shell4_clear_loads_removes_pressure_membrane_temperature_and_initial_strain() {
    let base = shell4_model(false);
    let built = shell4_model(true);
    let mut setter = shell4_model(false);
    setter.set_element_pressure(1, Q_PRESSURE).unwrap();
    setter
        .set_element_initial_strain_2d(1, 1.5e-4, -2.5e-4, 3.0e-5)
        .unwrap();
    setter
        .set_element_temperature(1, 45.0, 25.0, ALPHA)
        .unwrap();
    setter.elements[0].set_membrane_load(250.0, -400.0).unwrap();

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "shell4 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "shell4 clear 后 vs 未施加荷载",
    );
    assert!(
        r_cleared.reactions.iter().all(|v| v.abs() < 1e-18),
        "clear 后反力应全为零"
    );
}

fn plate4_model(loaded: bool) -> Model {
    let mut m = Model::new(6);
    shell_nodes(&mut m);
    let mut el = Plate4::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(7850.0)
        .with_thermal_expansion(ALPHA);
    if loaded {
        el = el.with_pressure(Q_PRESSURE).with_temperature(0.0, 30.0);
    }
    m.add_element(Box::new(el)).unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn plate4_clear_loads_removes_pressure_and_temperature_gradient() {
    let base = plate4_model(false);
    let built = plate4_model(true);
    let mut setter = plate4_model(false);
    setter.set_element_pressure(1, Q_PRESSURE).unwrap();
    setter.set_element_temperature(1, 0.0, 30.0, ALPHA).unwrap();

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "plate4 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "plate4 clear 后 vs 未施加荷载",
    );
    assert!(r_cleared.reactions.iter().all(|v| v.abs() < 1e-18));
}

fn membrane4_model(loaded: bool) -> Model {
    let mut m = Model::new(6);
    shell_nodes(&mut m);
    let mut el = Membrane4::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(2700.0)
        .with_thermal_expansion(ALPHA);
    if loaded {
        el = el
            .with_membrane_load(1000.0, 500.0)
            .with_initial_strain_2d(2e-4, -1e-4, 5e-5)
            .with_temperature(40.0, 0.0);
    }
    m.add_element(Box::new(el)).unwrap();
    for n in [1u32, 4] {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    m
}

#[test]
fn membrane4_clear_loads_removes_membrane_temperature_and_initial_strain() {
    let base = membrane4_model(false);
    let built = membrane4_model(true);
    let mut setter = membrane4_model(false);
    setter.elements[0].set_membrane_load(1000.0, 500.0).unwrap();
    setter
        .set_element_initial_strain_2d(1, 2e-4, -1e-4, 5e-5)
        .unwrap();
    setter.set_element_temperature(1, 40.0, 0.0, ALPHA).unwrap();
    assert!(
        matches!(
            setter.elements[0].set_pressure(100.0),
            Err(FemError::Invalid(_))
        ),
        "纯膜 set_pressure 必须显式拒绝"
    );

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "membrane4 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "membrane4 clear 后 vs 未施加荷载",
    );
    assert!(r_cleared.reactions.iter().all(|v| v.abs() < 1e-18));
}

// ===========================================================================
// 5. Hex8 / Tet4：面压 + 均匀温度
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

fn hex8_model(loaded: bool) -> Model {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    let mut el = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)
        .with_density(7850.0)
        .with_temperature(0.0, ALPHA);
    if loaded {
        el = el
            .with_temperature(50.0, ALPHA)
            .with_face_pressure(6, 1.0e6);
    }
    m.add_element(Box::new(el)).unwrap();
    for n in [1u32, 4, 5, 8] {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m
}

#[test]
fn hex8_clear_loads_removes_face_pressure_and_temperature() {
    let base = hex8_model(false);
    let built = hex8_model(true);
    let mut setter = hex8_model(false);
    setter.set_element_face_pressure(1, 6, 1.0e6).unwrap();
    setter.set_element_temperature(1, 50.0, 0.0, ALPHA).unwrap();
    assert!(matches!(
        setter.set_element_pressure(1, 100.0),
        Err(FemError::NotImplemented(_))
    ));

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "hex8 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "hex8 clear 后 vs 未施加荷载",
    );
    assert!(r_cleared.reactions.iter().all(|v| v.abs() < 1e-18));
}

fn tet4_model(loaded: bool) -> Model {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 1.0, 0.0]).unwrap();
    m.add_node(4, [0.0, 0.0, 1.0]).unwrap();
    let mut el = Tet4::new(1, [1, 2, 3, 4], E, NU)
        .with_density(7850.0)
        .with_temperature(0.0, ALPHA);
    if loaded {
        el = el
            .with_temperature(50.0, ALPHA)
            .with_face_pressure(1, 1.0e6);
    }
    m.add_element(Box::new(el)).unwrap();
    for n in [1u32, 2, 3] {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m
}

#[test]
fn tet4_clear_loads_removes_face_pressure_and_temperature() {
    let base = tet4_model(false);
    let built = tet4_model(true);
    let mut setter = tet4_model(false);
    setter.set_element_face_pressure(1, 1, 1.0e6).unwrap();
    setter.set_element_temperature(1, 50.0, 0.0, ALPHA).unwrap();
    assert!(matches!(
        setter.set_element_pressure(1, 100.0),
        Err(FemError::NotImplemented(_))
    ));

    let r_base = solve_linear(&base, &Loads::new()).unwrap();
    let r_built = solve_linear(&built, &Loads::new()).unwrap();
    let r_setter = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_built.displacements,
        &r_setter.displacements,
        "tet4 构造荷载 vs setter 荷载",
    );
    assert!(
        moved(&r_built.displacements, &r_base.displacements),
        "有载工况应与无载工况不同（否则测试无效）"
    );

    setter.clear_all_element_loads().unwrap();
    let r_cleared = solve_linear(&setter, &Loads::new()).unwrap();
    assert_bitwise_eq(
        &r_cleared.displacements,
        &r_base.displacements,
        "tet4 clear 后 vs 未施加荷载",
    );
    assert!(r_cleared.reactions.iter().all(|v| v.abs() < 1e-18));
}

// ===========================================================================
// 6. Catenary：分布/死/线/点/温度/初始应变 + 施工阶段注入的 dead load
// ===========================================================================

#[test]
fn catenary_clear_loads_removes_every_load_and_staged_dead_load() {
    // 悬链线索只接入非线性静力（无线性求解路径），因此本测试用切线/端力
    // 逐位对拍；`clear_loads` 后 `tangent()` 必须与“从未加载”的新单元完全一致。
    let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let u = [0.0f64; 4];
    let dofs = [0usize, 1, 2, 3];
    let ctx = zero_ctx(&coords, &u, &dofs);
    let fresh = CatenaryCable::new(1, [1, 2], E, 1e-3, 10.5, 2).with_density(7850.0);
    let mut loaded = CatenaryCable::new(1, [1, 2], E, 1e-3, 10.5, 2)
        .with_density(7850.0)
        .with_distributed_load([10.0, -20.0, 0.0])
        .with_dead_load([0.0, -5.0, 0.0])
        .with_line_load(CatenaryLineLoad {
            frame: CatenaryLoadFrame::Global,
            start: [3.0, -4.0, 0.0],
            end: [6.0, -8.0, 0.0],
            proportional: true,
        })
        .with_point_load(CatenaryPointLoad {
            frame: CatenaryLoadFrame::Global,
            at_fraction: 0.5,
            force: [1.0, -2.0, 0.0],
            proportional: false,
        })
        .with_temperature(30.0, ALPHA)
        .with_initial_strain_load(1e-4);

    // 施工阶段出生会把阶段自重注入 staged_dead_load（优先于公开 dead_load）。
    loaded.staged_prepare_birth(&ctx, 9.81).unwrap();
    let staged_before = loaded.export_stage_state().unwrap();
    assert!(staged_before[2].abs() > 0.0, "阶段自重应已注入 y 分量");

    let tangent_loaded = loaded.tangent(&ctx).unwrap();
    let tangent_fresh = fresh.tangent(&ctx).unwrap();
    assert!(
        moved(&tangent_loaded.1, &tangent_fresh.1),
        "有载悬链线的端力应与无载不同（否则测试无效）"
    );

    loaded.clear_loads().unwrap();
    let tangent_cleared = loaded.tangent(&ctx).unwrap();
    assert_bitwise_eq(
        &tangent_cleared.0,
        &tangent_fresh.0,
        "catenary clear 后切线刚度",
    );
    assert_bitwise_eq(
        &tangent_cleared.1,
        &tangent_fresh.1,
        "catenary clear 后端力",
    );

    // 阶段注入的 dead load 也必须被清除（否则会盖住已清零的 dead_load）。
    let staged_after = loaded.export_stage_state().unwrap();
    assert!(
        staged_after[1..4].iter().all(|v| *v == 0.0),
        "阶段注入的恒定荷载未清除：{:?}",
        &staged_after[1..4]
    );
}

#[test]
fn catenary_clear_loads_preserves_scaled_staged_installation_length() {
    // 构造安装弦长 ≠ 参考弦长（u 使节点 2 移到 x=11），让 staged_prepare_birth
    // 真正**缩放**安装无应力原长 L_s，而不是 u=0 时的恒等情形。
    let coords = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    let u = [0.0, 0.0, 1.0, 0.0];
    let dofs = [0usize, 1, 2, 3];
    let ctx = zero_ctx(&coords, &u, &dofs);
    let mut cat = CatenaryCable::new(1, [1, 2], E, 1e-3, 10.5, 2).with_density(7850.0);
    cat.staged_prepare_birth(&ctx, 9.81).unwrap();

    let before = cat.export_stage_state().unwrap();
    let expected = 10.5 * (11.0 / 10.0);
    assert!(
        (before[0] - expected).abs() < 1e-12,
        "安装原长应被缩放到 {expected}，实际 {}",
        before[0]
    );
    assert!(before[2].abs() > 0.0, "阶段自重应已注入");

    cat.clear_loads().unwrap();
    let after = cat.export_stage_state().unwrap();
    assert_eq!(
        after[0], before[0],
        "clear_loads 必须保留已缩放的安装无应力原长 staged_l_s"
    );
    assert!(
        after[1..4].iter().all(|v| *v == 0.0),
        "阶段注入的 dead load 仍应被清除：{:?}",
        &after[1..4]
    );
}

// ===========================================================================
// 7. 杆/索的初始应变
// ===========================================================================

#[test]
fn truss_and_cable_clear_loads_remove_initial_strain() {
    use fem_core::element::truss::Truss;

    let truss = Truss::new(1, [1, 2], E, 0.01, 3);
    let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let u = [0.0f64; 6];
    let dofs = [0usize, 1, 2, 3, 4, 5];
    let ctx = zero_ctx(&coords, &u, &dofs);
    let mut loaded = truss.clone().with_initial_strain(-1e-3);
    let _ = truss;
    assert!(loaded
        .equivalent_nodal_loads(&ctx)
        .unwrap()
        .iter()
        .any(|v| v.abs() > 0.0));
    loaded.clear_loads().unwrap();
    assert!(loaded
        .equivalent_nodal_loads(&ctx)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));

    let cable = Cable::new(1, [1, 2], E, 0.01, 3);
    let mut loaded_cable = cable.with_initial_strain(-1e-3);
    loaded_cable.clear_loads().unwrap();
    assert_eq!(loaded_cable.eps0, 0.0);
}

// ===========================================================================
// 7b. 共旋壳/板与张拉膜的清除
// ===========================================================================

#[test]
fn corotational_shell_and_tension_membrane_clear_all_loads() {
    let square = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let u = vec![0.0f64; 24];
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = zero_ctx(&square, &u, &dofs);

    let mut sh = Shell4Corotational::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(7850.0)
        .with_pressure(Q_PRESSURE)
        .with_membrane_load(200.0, -300.0);
    assert!(
        sh.equivalent_nodal_loads(&ctx)
            .unwrap()
            .iter()
            .any(|v| v.abs() > 0.0),
        "有载共旋壳等效节点荷载应非零"
    );
    sh.clear_loads().unwrap();
    assert!(sh.pressure.is_none());
    assert!(sh.membrane.is_none());
    assert_eq!(sh.density, 7850.0);
    assert_eq!(sh.thickness, 0.01);
    assert!(sh
        .equivalent_nodal_loads(&ctx)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));

    let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let u3 = vec![0.0f64; 18];
    let dofs3: Vec<usize> = (0..18).collect();
    let ctx3 = zero_ctx(&triangle, &u3, &dofs3);
    let mut sh3 = Shell3Corotational::new(1, [1, 2, 3], E, NU, 0.01)
        .with_pressure(Q_PRESSURE)
        .with_membrane_load(200.0, -300.0);
    sh3.clear_loads().unwrap();
    assert!(sh3.pressure.is_none());
    assert!(sh3.membrane.is_none());
    assert!(sh3
        .equivalent_nodal_loads(&ctx3)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));

    // 张拉膜只接入非线性静力；且 `prestrain` 同时是它唯一的横向刚度来源，
    // clear 会把它也清掉，因此“有载/无载求解对拍”不适合用线性求解。
    // 这里验证等效节点荷载（压力/膜荷载/预应变荷载）在 clear 后全为零。
    let mut tm = TensionMembrane4::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(1200.0)
        .with_prestrain(2e-4, -1e-4, 5e-5)
        .with_pressure(Q_PRESSURE)
        .with_membrane_load(100.0, 200.0);
    assert!(
        tm.equivalent_nodal_loads(&ctx)
            .unwrap()
            .iter()
            .any(|v| v.abs() > 0.0),
        "有载张拉膜等效节点荷载应非零"
    );
    tm.clear_loads().unwrap();
    assert_eq!(tm.prestrain, [0.0; 3]);
    assert!(tm.pressure.is_none());
    assert!(tm.membrane_load.is_none());
    assert_eq!(tm.density, 1200.0);
    assert_eq!(tm.thickness, 0.01);
    assert!(tm
        .equivalent_nodal_loads(&ctx)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));
}

// ===========================================================================
// 8. 清除保留结构/材料属性
// ===========================================================================

#[test]
fn clear_loads_preserves_structural_and_material_properties() {
    let r1 = Releases3D::hinge();
    let r2 = Releases3D::fixed();
    let mut frame = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 2e-4, 3e-4)
        .with_density(7850.0)
        .with_section_depth(0.35)
        .with_releases(r1, r2)
        .with_thermal_expansion(ALPHA);
    frame.set_local_distributed_load(1, -200.0, -400.0).unwrap();
    frame.set_temperature(45.0, 25.0).unwrap();
    frame.set_initial_strain(-2e-4).unwrap();
    frame.clear_loads().unwrap();
    assert_eq!(frame.density, 7850.0);
    assert_eq!(frame.section_depth, Some(0.35));
    assert_eq!(frame.alpha, ALPHA);
    assert_eq!(frame.releases, [r1, r2]);
    assert!(frame.udl_y.is_none());
    assert_eq!(frame.dt_uniform, 0.0);
    assert_eq!(frame.dt_gradient, 0.0);
    assert_eq!(frame.eps0, 0.0);

    let mut shell = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.01)
        .with_density(2700.0)
        .with_thermal_expansion(ALPHA)
        .with_local_angle(0.3);
    shell.set_pressure(Q_PRESSURE).unwrap();
    Element::set_membrane_load(&mut shell, 100.0, 200.0).unwrap();
    shell.set_temperature(45.0, 25.0).unwrap();
    shell.set_initial_strain_2d(1e-4, -2e-4, 3e-5).unwrap();
    shell.clear_loads().unwrap();
    assert_eq!(shell.density, 2700.0);
    assert_eq!(shell.thickness, 0.01);
    assert_eq!(shell.alpha, ALPHA);
    assert_eq!(shell.local_angle, 0.3);
    assert!(shell.pressure.is_none());
    assert!(shell.membrane.is_none());
    assert!(shell.initial_strain.is_none());
    assert_eq!(shell.dt_uniform, 0.0);
    assert_eq!(shell.dt_gradient, 0.0);

    // 悬链线：清荷载保留原长/截面/弹性模量/α/密度。
    let mut cat = CatenaryCable::new(1, [1, 2], E, 1e-3, 10.5, 2)
        .with_density(7850.0)
        .with_temperature(30.0, ALPHA)
        .with_distributed_load([10.0, -20.0, 0.0]);
    cat.clear_loads().unwrap();
    assert_eq!(cat.unstressed_length, 10.5);
    assert_eq!(cat.a, 1e-3);
    assert_eq!(cat.e, E);
    assert_eq!(cat.thermal_expansion, ALPHA);
    assert_eq!(cat.density, 7850.0);
    assert_eq!(cat.distributed_load, [0.0; 3]);
    assert_eq!(cat.dead_load, [0.0; 3]);
    assert_eq!(cat.temperature_change, 0.0);
    assert!(cat.line_loads.is_empty());
    assert!(cat.point_loads.is_empty());
}

// ===========================================================================
// 9. 模型级批量清除：先预检，失败不留半状态
// ===========================================================================

#[derive(Debug)]
struct LoadProbe {
    id: u32,
    load: Rc<Cell<f64>>,
    fail: bool,
}

impl Element for LoadProbe {
    fn id(&self) -> u32 {
        self.id
    }
    fn node_ids(&self, _out: &mut Vec<u32>) {}
    fn comps(&self) -> &[usize] {
        &[]
    }
    /// 该探针没有刚度；签名固定即可（测试只关心荷载清除的原子性）。
    fn stiffness_signature(&self) -> u64 {
        0
    }
    fn tangent(&self, _ctx: &ElemCtx) -> FemResult<(Vec<f64>, Vec<f64>)> {
        Ok((Vec::new(), Vec::new()))
    }
    fn clear_loads(&mut self) -> FemResult<()> {
        // 故意在失败前修改状态：若批量清除没有先预检，前一个元素会被清掉。
        self.load.set(0.0);
        if self.fail {
            return Err(FemError::NotImplemented("模拟无法清除的荷载"));
        }
        Ok(())
    }
    fn precheck_clear_loads(&self) -> FemResult<()> {
        if self.fail {
            Err(FemError::NotImplemented("模拟无法清除的荷载"))
        } else {
            Ok(())
        }
    }
}

#[test]
fn model_clear_all_is_atomic_when_an_element_rejects_clearing() {
    let first = Rc::new(Cell::new(5.0));
    let second = Rc::new(Cell::new(7.0));
    let mut m = Model::new(1);
    m.elements.push(Box::new(LoadProbe {
        id: 1,
        load: first.clone(),
        fail: false,
    }));
    m.elements.push(Box::new(LoadProbe {
        id: 2,
        load: second.clone(),
        fail: true,
    }));

    let err = m.clear_all_element_loads().unwrap_err();
    assert!(matches!(err, FemError::NotImplemented(_)));
    assert_eq!(
        first.get(),
        5.0,
        "预检失败时，前面可清除的单元也不能被改动（半状态）"
    );
    assert_eq!(second.get(), 7.0, "拒绝清除的单元不得被部分修改");

    // 全部可清除时，所有元素都被清除。
    let third = Rc::new(Cell::new(9.0));
    let mut ok = Model::new(1);
    ok.elements.push(Box::new(LoadProbe {
        id: 3,
        load: third.clone(),
        fail: false,
    }));
    ok.clear_all_element_loads().unwrap();
    assert_eq!(third.get(), 0.0);
}

/// **只覆盖 `clear_loads`、不覆盖 `precheck_clear_loads`** 的探针：
/// `clear_loads` 故意先改状态再失败。由于默认预检 fail-closed，批量/单元素
/// 清除必须在调用 `clear_loads` **之前**拒绝，不能留下半状态。
#[derive(Debug)]
struct OnlyClearProbe {
    id: u32,
    load: Rc<Cell<f64>>,
}

impl Element for OnlyClearProbe {
    fn id(&self) -> u32 {
        self.id
    }
    fn node_ids(&self, _out: &mut Vec<u32>) {}
    fn comps(&self) -> &[usize] {
        &[]
    }
    /// 该探针没有刚度；签名固定即可（测试只关心清除预检的 fail-closed）。
    fn stiffness_signature(&self) -> u64 {
        0
    }
    fn tangent(&self, _ctx: &ElemCtx) -> FemResult<(Vec<f64>, Vec<f64>)> {
        Ok((Vec::new(), Vec::new()))
    }
    fn clear_loads(&mut self) -> FemResult<()> {
        self.load.set(0.0);
        Err(FemError::NotImplemented("只覆盖 clear_loads 的探针"))
    }
    // 故意不覆盖 precheck_clear_loads：默认必须 fail-closed。
}

#[test]
fn default_fail_closed_blocks_clear_before_any_mutation() {
    let first = Rc::new(Cell::new(5.0));
    let second = Rc::new(Cell::new(7.0));
    let mut m = Model::new(1);
    m.elements.push(Box::new(LoadProbe {
        id: 1,
        load: first.clone(),
        fail: false,
    }));
    m.elements.push(Box::new(OnlyClearProbe {
        id: 2,
        load: second.clone(),
    }));

    // 批量：预检在第 2 个单元（默认 Err）就拒绝，第 1 个可清除单元也不能被动。
    let err = m.clear_all_element_loads().unwrap_err();
    assert!(
        matches!(
            err,
            FemError::NotImplementedOwned(_) | FemError::NotImplemented(_)
        ),
        "漏覆盖预检应以 NOT_IMPLEMENTED 拒绝：{err:?}"
    );
    assert_eq!(first.get(), 5.0, "批量清除不得留下半状态");
    assert_eq!(second.get(), 7.0, "只覆盖 clear_loads 的单元不得被调用");

    // 单元素：同样先预检，clear_loads 的“先改后失败”不得发生。
    let err = m.clear_element_loads(2).unwrap_err();
    assert!(matches!(
        err,
        FemError::NotImplementedOwned(_) | FemError::NotImplemented(_)
    ));
    assert_eq!(second.get(), 7.0, "单元素清除也必须在修改前拒绝");
}

#[test]
fn model_set_element_pressure_unknown_id_wins_over_non_finite() {
    let mut m = Model::new(6);
    shell_nodes(&mut m);
    m.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, 0.01)))
        .unwrap();
    assert_eq!(
        m.set_element_pressure(999, f64::NAN).unwrap_err(),
        FemError::UnknownElement(999),
        "未知单元优先于压力值校验"
    );
    assert!(matches!(
        m.set_element_pressure(1, f64::NAN).unwrap_err(),
        FemError::Invalid(_)
    ));
}
