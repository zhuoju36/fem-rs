//! **壳/膜的面内初始应变（面应变荷载）**验证。
//!
//! `Element::set_initial_strain_2d(ex, ey, gxy)`（wasm
//! `setElementInitialStrain2D`）保存**单元局部坐标**下的无应力膜应变
//! `(εx0, εy0, γxy0)`，等效节点荷载按
//! `∫ Bmᵀ·Dm·ε0 dA` 组装（与温度荷载同一套积分/局部→全局变换），膜应力
//! 恢复扣掉 `ε0`：
//!
//! ```text
//!   f_equiv = ∫ Bmᵀ·Dm·ε0 dA
//!   f_int   = K·u − f_equiv
//!   σ       = Dm·(ε − α·Δt·[1,1,0] − ε0)
//! ```
//!
//! ## 覆盖
//!
//! 1. **四边固定膜**（`Membrane4`）：均匀 `ε0` → `σ = −Dm·ε0`（相对误差 < 1e-9）；
//! 2. **自由膜**（`Membrane4`）：均匀 `ε0` → 位移 `u = ε0·x`（一致应变模式，
//!    即离散精确解；应力为 0）；
//! 3. **Shell4** 与 **Shell3** 各一条四边固定应力判据；
//! 4. **温度 + 初应变叠加**：同一单元同时有 `ε0` 与 `Δt`，位移/应力等于两
//!    工况之和，两者独立累加、互不覆盖；
//! 5. **纯弯 `Plate4` / `Plate3`** 没有膜自由度 → 带原因的 `Err`；
//! 6. 标量 `set_initial_strain` 对壳显式拒绝，并点名 `setElementInitialStrain2D`；
//! 7. `Membrane3` 的最小覆盖（三角膜走同一套 CST 路径）。
//!
//! 框架/桁架的标量初应变回归由既有 `prestress_analytic.rs` 保持（全量测试）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;
const T: f64 = 0.1;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 平面应力 D（3×3，行主序）。
fn d_plane(e: f64, nu: f64) -> [f64; 9] {
    let c = e / (1.0 - nu * nu);
    let g = (1.0 - nu) / 2.0;
    [c, c * nu, 0.0, c * nu, c, 0.0, 0.0, 0.0, c * g]
}

fn mat3(d: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    let mut o = [0.0f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i] += d[i * 3 + j] * v[j];
        }
    }
    o
}

fn square_xyz() -> [[f64; 3]; 4] {
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

fn add_square(model: &mut Model) {
    for (i, xyz) in square_xyz().iter().enumerate() {
        model.add_node(i as u32 + 1, *xyz).unwrap();
    }
}

/// 用模型结果构造单元上下文并恢复 `Shell4` 膜应力。
fn shell4_stress(m: &Model, probe: &Shell4, u: &[f64]) -> Vec<[f64; 3]> {
    let el = &*m.elements[0];
    let coords = m.element_coords(el).unwrap();
    let dofs = m.element_dof_indices(el).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dofs,
    };
    probe.membrane_stress(&ctx).unwrap()
}

/// 用模型结果构造单元上下文并恢复 `Shell3` 膜应力。
fn shell3_stress(m: &Model, probe: &Shell3, u: &[f64]) -> Vec<[f64; 3]> {
    let el = &*m.elements[0];
    let coords = m.element_coords(el).unwrap();
    let dofs = m.element_dof_indices(el).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dofs,
    };
    probe.membrane_stress(&ctx).unwrap()
}

fn assert_all_zero(u: &[f64], what: &str) {
    for (i, v) in u.iter().enumerate() {
        assert!(v.abs() < 1e-18, "{what}[{i}] = {v:.3e}，应为 0");
    }
}

// ---------------------------------------------------------------------------
// 1. 四边固定纯膜：σ = −Dm·ε0
// ---------------------------------------------------------------------------

#[test]
fn membrane4_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (1.0e-3, -4.0e-4, 6.0e-4);
    let mut m = Model::new(6);
    add_square(&mut m);
    let el = Membrane4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
    let probe = el.shell().clone();
    m.add_element(Box::new(el)).unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert_all_zero(&r.displacements, "四边固定膜位移");

    let d = d_plane(E, NU);
    let expect = mat3(&d, [ex, ey, gxy]);
    for (gp, sig) in shell4_stress(&m, &probe, &r.displacements)
        .iter()
        .enumerate()
    {
        for (i, s) in sig.iter().enumerate() {
            assert_rel(*s, -expect[i], 1e-9, &format!("membrane4 GP{gp} σ[{i}]"));
        }
    }
    println!(
        "membrane4 四边固定 ε0 = ({ex:.3e}, {ey:.3e}, {gxy:.3e}) → σ = ({:.6e}, {:.6e}, {:.6e}) Pa",
        -expect[0], -expect[1], -expect[2]
    );
}

// ---------------------------------------------------------------------------
// 2. 自由膜：u = ε0·x（一致应变模式）
// ---------------------------------------------------------------------------

#[test]
fn membrane4_free_uniform_initial_strain_displacement() {
    let (ex, ey) = (1.0e-3, -2.0e-4);
    let mut m = Model::new(6);
    add_square(&mut m);
    m.add_element(Box::new(
        Membrane4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, 0.0),
    ))
    .unwrap();
    // 只约束 3 个面内刚体模态（平移 2 + 转动 1），不阻止一致应变。
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
    // 位移量级 = ε0·L；零分量的比较用**绝对**容差（相对容差对 0 无意义）。
    let uscale = ex.abs().max(ey.abs()).max(1e-300);
    for (i, xyz) in square_xyz().iter().enumerate() {
        let ux = r.displacements[6 * i];
        let uy = r.displacements[6 * i + 1];
        assert!(
            (ux - ex * xyz[0]).abs() <= 1e-12 * uscale,
            "自由膜节点{} ux: 实际 {ux:.3e}，期望 {:.3e}",
            i + 1,
            ex * xyz[0]
        );
        assert!(
            (uy - ey * xyz[1]).abs() <= 1e-12 * uscale,
            "自由膜节点{} uy: 实际 {uy:.3e}，期望 {:.3e}",
            i + 1,
            ey * xyz[1]
        );
    }
    println!(
        "membrane4 自由 ε0 = ({ex:.3e}, {ey:.3e}) → u(1,1) = ({:.6e}, {:.6e}) m（精确）",
        r.displacements[12], r.displacements[13]
    );
}

// ---------------------------------------------------------------------------
// 3. Shell4 / Shell3 四边固定：σ = −Dm·ε0
// ---------------------------------------------------------------------------

#[test]
fn shell4_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (-3.0e-4, 7.0e-4, -2.5e-4);
    let mut m = Model::new(6);
    add_square(&mut m);
    let el = Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
    let probe = el.clone();
    m.add_element(Box::new(el)).unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let d = d_plane(E, NU);
    let expect = mat3(&d, [ex, ey, gxy]);
    for (gp, sig) in shell4_stress(&m, &probe, &r.displacements)
        .iter()
        .enumerate()
    {
        for (i, s) in sig.iter().enumerate() {
            assert_rel(*s, -expect[i], 1e-9, &format!("shell4 GP{gp} σ[{i}]"));
        }
    }
    println!(
        "shell4 四边固定 ε0 = ({ex:.3e}, {ey:.3e}, {gxy:.3e}) → σ = ({:.6e}, {:.6e}, {:.6e}) Pa",
        -expect[0], -expect[1], -expect[2]
    );
}

#[test]
fn shell3_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (5.0e-4, -6.0e-4, 3.0e-4);
    let mut m = Model::new(6);
    for (i, xyz) in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        .iter()
        .enumerate()
    {
        m.add_node(i as u32 + 1, *xyz).unwrap();
    }
    let el = Shell3::new(1, [1, 2, 3], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
    let probe = el.clone();
    m.add_element(Box::new(el)).unwrap();
    for n in 1..=3u32 {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let d = d_plane(E, NU);
    let expect = mat3(&d, [ex, ey, gxy]);
    let sig = shell3_stress(&m, &probe, &r.displacements);
    assert_eq!(sig.len(), 1, "CST 常应变只有 1 个采样点");
    for (i, s) in sig[0].iter().enumerate() {
        assert_rel(*s, -expect[i], 1e-9, &format!("shell3 σ[{i}]"));
    }
    println!(
        "shell3 四边固定 ε0 = ({ex:.3e}, {ey:.3e}, {gxy:.3e}) → σ = ({:.6e}, {:.6e}, {:.6e}) Pa",
        -expect[0], -expect[1], -expect[2]
    );
}

// ---------------------------------------------------------------------------
// 4. 温度 + 初应变：独立累加、互不覆盖
// ---------------------------------------------------------------------------

fn membrane_with_constraints() -> Model {
    let mut m = Model::new(6);
    add_square(&mut m);
    m.add_element(Box::new(Membrane4::new(1, [1, 2, 3, 4], E, NU, T)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m
}

#[test]
fn membrane4_temperature_and_initial_strain_superpose() {
    let (ex, ey) = (8.0e-4, 0.0);
    let (alpha, dt) = (1.2e-5, 25.0);
    let thermal = alpha * dt;

    // 工况 A：只有 ε0
    let mut ma = membrane_with_constraints();
    Element::set_initial_strain_2d(&mut *ma.elements[0], ex, ey, 0.0).unwrap();
    let ra = solve_linear(&ma, &Loads::new()).unwrap();

    // 工况 B：只有温度
    let mut mb = membrane_with_constraints();
    mb.set_element_temperature(1, dt, 0.0, alpha).unwrap();
    let rb = solve_linear(&mb, &Loads::new()).unwrap();

    // 工况 A+B：同一单元同时有 ε0 与 Δt
    let mut mc = membrane_with_constraints();
    mc.set_element_temperature(1, dt, 0.0, alpha).unwrap();
    Element::set_initial_strain_2d(&mut *mc.elements[0], ex, ey, 0.0).unwrap();
    let rc = solve_linear(&mc, &Loads::new()).unwrap();

    // 线性叠加：u(A+B) = u(A) + u(B)（量级 =(ε0+αΔt)·L，含 0 分量用绝对容差）
    let uscale = (ex.abs() + thermal).max(1e-300);
    for i in 0..rc.displacements.len() {
        let diff = (rc.displacements[i] - ra.displacements[i] - rb.displacements[i]).abs();
        assert!(
            diff <= 1e-12 * uscale,
            "温度+初应变叠加自由度 {i}: A+B = {:.15e}, A + B = {:.15e}",
            rc.displacements[i],
            ra.displacements[i] + rb.displacements[i]
        );
    }
    // 一致应变模式：u = (ε0 + αΔt)·x，v = (ey + αΔt)·y
    for (i, xyz) in square_xyz().iter().enumerate() {
        let ux = rc.displacements[6 * i];
        let uy = rc.displacements[6 * i + 1];
        assert!(
            (ux - (ex + thermal) * xyz[0]).abs() <= 1e-12 * uscale,
            "叠加节点{} ux: 实际 {ux:.3e}，期望 {:.3e}",
            i + 1,
            (ex + thermal) * xyz[0]
        );
        assert!(
            (uy - thermal * xyz[1]).abs() <= 1e-12 * uscale,
            "叠加节点{} uy: 实际 {uy:.3e}，期望 {:.3e}",
            i + 1,
            thermal * xyz[1]
        );
    }
    println!(
        "温度+初应变：ε0 = {ex:.3e}, αΔt = {thermal:.3e} → u(1,1) = ({:.6e}, {:.6e}) m，位移线性叠加 1e-12",
        rc.displacements[12], rc.displacements[13]
    );
}

// ---------------------------------------------------------------------------
// 5. 纯弯板没有膜自由度：带原因的 Err
// ---------------------------------------------------------------------------

#[test]
fn plate4_and_plate3_reject_in_plane_initial_strain() {
    let mut p4 = Plate4::new(1, [1, 2, 3, 4], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut p4, 1e-3, 0.0, 0.0).unwrap_err();
    assert!(err.to_string().contains("plate4"), "{err}");
    assert!(err.to_string().contains("膜自由度"), "{err}");
    println!("plate4 ε0 → [{}] {err}", err.code());

    let mut p3 = Plate3::new(1, [1, 2, 3], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut p3, 1e-3, 0.0, 0.0).unwrap_err();
    assert!(err.to_string().contains("plate3"), "{err}");
    assert!(err.to_string().contains("膜自由度"), "{err}");
    println!("plate3 ε0 → [{}] {err}", err.code());
}

// ---------------------------------------------------------------------------
// 6. 标量初应变入口对壳显式拒绝，并点名 2D 入口
// ---------------------------------------------------------------------------

#[test]
fn scalar_initial_strain_on_shell_names_the_2d_entry() {
    let mut sh = Shell4::new(1, [1, 2, 3, 4], E, NU, T);
    let err = Element::set_initial_strain(&mut sh, 1e-3).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(
        err.to_string().contains("setElementInitialStrain2D"),
        "{err}"
    );
    println!("shell4 标量 ε0 → [{}] {err}", err.code());

    // 非有限值显式拒绝（不把可疑数值带进单元状态）
    let err = Element::set_initial_strain_2d(&mut sh, f64::NAN, 0.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    println!("shell4 ε0 = NaN → [{}] {err}", err.code());
}

// ---------------------------------------------------------------------------
// 7. 最小三角膜覆盖（CST 路径）
// ---------------------------------------------------------------------------

#[test]
fn membrane3_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (2.0e-4, 3.0e-4, -1.0e-4);
    let mut m = Model::new(6);
    for (i, xyz) in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        .iter()
        .enumerate()
    {
        m.add_node(i as u32 + 1, *xyz).unwrap();
    }
    let el = Membrane3::new(1, [1, 2, 3], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
    let probe = el.shell().clone();
    m.add_element(Box::new(el)).unwrap();
    for n in 1..=3u32 {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let d = d_plane(E, NU);
    let expect = mat3(&d, [ex, ey, gxy]);
    let sig = shell3_stress(&m, &probe, &r.displacements);
    for (i, s) in sig[0].iter().enumerate() {
        assert_rel(*s, -expect[i], 1e-9, &format!("membrane3 σ[{i}]"));
    }
    println!(
        "membrane3 四边固定 ε0 = ({ex:.3e}, {ey:.3e}, {gxy:.3e}) → σ = ({:.6e}, {:.6e}, {:.6e}) Pa",
        -expect[0], -expect[1], -expect[2]
    );
}
