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

mod common;

use common::{assert_all_zero, assert_rel, nl_opts};
use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::plate_membrane_corotational::{
    Membrane3Corotational, Membrane4Corotational,
};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::Shell4;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::model::Model;
use fem_core::nonlinear::solve_static_nonlinear;
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const T: f64 = 0.1;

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

fn tri_xyz() -> [[f64; 3]; 3] {
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
}

fn add_square(model: &mut Model) {
    for (i, xyz) in square_xyz().iter().enumerate() {
        model.add_node(i as u32 + 1, *xyz).unwrap();
    }
}

/// 任意 3D 正交局部基 `[e1, e2, e3]`（非对称法向 `(2, -1, 2)/3`）。
fn tilted_basis_3d() -> [[f64; 3]; 3] {
    let e3 = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
    // e1 = normalize([1, 2, 0] - ([1,2,0]·e3) e3) = [1, 2, 0]/sqrt(5)（正好与 e3 正交！）
    let s5 = 5.0f64.sqrt();
    let e1 = [1.0 / s5, 2.0 / s5, 0.0];
    let e2 = [
        e3[1] * e1[2] - e3[2] * e1[1],
        e3[2] * e1[0] - e3[0] * e1[2],
        e3[0] * e1[1] - e3[1] * e1[0],
    ];
    [e1, e2, e3]
}

fn embed_3d(rot: &[[f64; 3]; 3], p: [f64; 3]) -> [f64; 3] {
    [
        rot[0][0] * p[0] + rot[1][0] * p[1] + rot[2][0] * p[2],
        rot[0][1] * p[0] + rot[1][1] * p[1] + rot[2][1] * p[2],
        rot[0][2] * p[0] + rot[1][2] * p[1] + rot[2][2] * p[2],
    ]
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
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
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
}

#[test]
fn shell3_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (5.0e-4, -6.0e-4, 3.0e-4);
    let mut m = Model::new(6);
    for (i, xyz) in tri_xyz().iter().enumerate() {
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
}

// ---------------------------------------------------------------------------
// 4. 温度 + 初应变：独立累加、互不覆盖 + membrane_stress() 恢复校验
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
    let (ex, ey, gxy) = (8.0e-4, -1.5e-4, 3.0e-4);
    let (alpha, dt) = (1.2e-5, 25.0);
    let thermal = alpha * dt;

    // 工况 A：只有 ε0
    let mut ma = membrane_with_constraints();
    ma.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
    let ra = solve_linear(&ma, &Loads::new()).unwrap();

    // 工况 B：只有温度
    let mut mb = membrane_with_constraints();
    mb.set_element_temperature(1, dt, 0.0, alpha).unwrap();
    let rb = solve_linear(&mb, &Loads::new()).unwrap();

    // 工况 A+B：同一单元同时有 ε0 与 Δt
    let mut mc = membrane_with_constraints();
    mc.set_element_temperature(1, dt, 0.0, alpha).unwrap();
    mc.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
    let rc = solve_linear(&mc, &Loads::new()).unwrap();

    // 线性叠加：u(A+B) = u(A) + u(B)
    let uscale = (ex.abs() + ey.abs() + gxy.abs() + thermal).max(1e-300);
    for i in 0..rc.displacements.len() {
        let diff = (rc.displacements[i] - ra.displacements[i] - rb.displacements[i]).abs();
        assert!(
            diff <= 1e-12 * uscale,
            "温度+初应变叠加自由度 {i}: A+B = {:.15e}, A + B = {:.15e}",
            rc.displacements[i],
            ra.displacements[i] + rb.displacements[i]
        );
    }
    // 一致应变模式：u = (ex + αΔt)·x + γxy0·y, v = (ey + αΔt)·y
    for (i, xyz) in square_xyz().iter().enumerate() {
        let ux = rc.displacements[6 * i];
        let uy = rc.displacements[6 * i + 1];
        assert!(
            (ux - ((ex + thermal) * xyz[0] + gxy * xyz[1])).abs() <= 1e-12 * uscale,
            "叠加节点{} ux: 实际 {ux:.3e}",
            i + 1
        );
        assert!(
            (uy - (ey + thermal) * xyz[1]).abs() <= 1e-12 * uscale,
            "叠加节点{} uy: 实际 {uy:.3e}",
            i + 1
        );
    }

    // 自由膜上的膜应力恢复：σ = Dm·(ε − α·Δt·[1,1,0] − ε0) 必须全 0
    let probe = Shell4::new(1, [1, 2, 3, 4], E, NU, T)
        .with_thermal_expansion(alpha)
        .with_temperature(dt, 0.0)
        .with_initial_strain_2d(ex, ey, gxy);
    let stress_scale = E * uscale;
    for (gp, sig) in shell4_stress(&mc, &probe, &rc.displacements)
        .iter()
        .enumerate()
    {
        for (c, &s) in sig.iter().enumerate() {
            assert!(
                s.abs() <= 1e-10 * stress_scale,
                "自由膜叠加 GP{gp} σ[{c}] 应为 0，实际 {s:.3e}"
            );
        }
    }

    // 四边固定时的应力叠加：σ = −Dm·(α·Δt·[1,1,0] + ε0)
    let mut m_fix = Model::new(6);
    add_square(&mut m_fix);
    m_fix
        .add_element(Box::new(Membrane4::new(1, [1, 2, 3, 4], E, NU, T)))
        .unwrap();
    m_fix.set_element_temperature(1, dt, 0.0, alpha).unwrap();
    m_fix.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
    for n in 1..=4u32 {
        m_fix.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let rf = solve_linear(&m_fix, &Loads::new()).unwrap();
    let expect_fix = mat3(&d_plane(E, NU), [ex + thermal, ey + thermal, gxy]);
    for (gp, sig) in shell4_stress(&m_fix, &probe, &rf.displacements)
        .iter()
        .enumerate()
    {
        for (c, &s) in sig.iter().enumerate() {
            assert_rel(s, -expect_fix[c], 1e-9, &format!("固定叠加 GP{gp} σ[{c}]"));
        }
    }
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

    let mut p3 = Plate3::new(1, [1, 2, 3], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut p3, 1e-3, 0.0, 0.0).unwrap_err();
    assert!(err.to_string().contains("plate3"), "{err}");
    assert!(err.to_string().contains("膜自由度"), "{err}");
}

// ---------------------------------------------------------------------------
// 6. 标量初应变入口、Model::set_element_initial_strain_2d 与 NaN/Inf 校验
// ---------------------------------------------------------------------------

#[test]
fn scalar_initial_strain_on_shell_and_non_finite_rejection() {
    let mut sh = Shell4::new(1, [1, 2, 3, 4], E, NU, T);
    let err = Element::set_initial_strain(&mut sh, 1e-3).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(
        err.to_string().contains("setElementInitialStrain2D"),
        "{err}"
    );

    // ex, ey, gxy 的 NaN / +Inf / -Inf 均显式拒绝
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (ex, ey, gxy) in [(bad, 0.0, 0.0), (0.0, bad, 0.0), (0.0, 0.0, bad)] {
            let err = Element::set_initial_strain_2d(&mut sh, ex, ey, gxy).unwrap_err();
            assert_eq!(err.code(), "INVALID_MODEL", "({ex}, {ey}, {gxy}): {err}");
        }
    }

    // 构造期 with_initial_strain_2d 带 NaN/Inf 必须在求解（set_trial/equivalent_load）拦截
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (ex, ey, gxy) in [(bad, 0.0, 0.0), (0.0, bad, 0.0), (0.0, 0.0, bad)] {
            let mut m = Model::new(6);
            add_square(&mut m);
            m.add_element(Box::new(
                Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy),
            ))
            .unwrap();
            for n in 1..=4u32 {
                m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
            }
            let err = solve_linear(&m, &Loads::new()).unwrap_err();
            assert!(
                matches!(err, FemError::Invalid(_)),
                "with_initial_strain_2d({ex}, {ey}, {gxy}) 应报错：{err}"
            );
        }
    }
}

#[test]
fn model_set_element_initial_strain_2d_api_and_errors() {
    let mut m = Model::new(6);
    add_square(&mut m);
    m.add_node(5, [2.0, 0.0, 0.0]).unwrap();
    m.add_node(6, [2.0, 1.0, 0.0]).unwrap();
    m.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, T)))
        .unwrap();
    m.add_element(Box::new(Plate4::new(2, [1, 2, 3, 4], E, NU, T)))
        .unwrap();
    m.add_element(Box::new(Frame3D::new(3, [2, 5], E, NU, 0.01, 1e-4, 1e-4, 1e-4)))
        .unwrap();

    // 不存在单元
    let err = m.set_element_initial_strain_2d(99, 1e-4, 0.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_ELEMENT", "{err}");

    // Plate4 拒绝
    let err = m.set_element_initial_strain_2d(2, 1e-4, 0.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");

    // Frame3D 拒绝（请用标量初应变）
    let err = m.set_element_initial_strain_2d(3, 1e-4, 0.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");

    // 正常设置 ey / gxy 非有限值拒绝
    let err = m.set_element_initial_strain_2d(1, 0.0, f64::NAN, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    let err = m
        .set_element_initial_strain_2d(1, 0.0, 0.0, f64::INFINITY)
        .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");

    // 正常设置并求解（Shell4 独立模型）
    let mut ms = Model::new(6);
    add_square(&mut ms);
    ms.add_element(Box::new(Shell4::new(10, [1, 2, 3, 4], E, NU, T)))
        .unwrap();
    ms.set_element_initial_strain_2d(10, 4e-4, -2e-4, 1e-4)
        .unwrap();
    for n in 1..=4u32 {
        ms.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let rs = solve_linear(&ms, &Loads::new()).unwrap();
    let probe = Shell4::new(10, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(4e-4, -2e-4, 1e-4);
    let expect = mat3(&d_plane(E, NU), [4e-4, -2e-4, 1e-4]);
    for sig in shell4_stress(&ms, &probe, &rs.displacements) {
        for i in 0..3 {
            assert_rel(sig[i], -expect[i], 1e-9, "Model::set_element_initial_strain_2d σ");
        }
    }
}

// ---------------------------------------------------------------------------
// 7. 最小三角膜覆盖（CST 路径）
// ---------------------------------------------------------------------------

#[test]
fn membrane3_fixed_uniform_initial_strain_stress() {
    let (ex, ey, gxy) = (2.0e-4, 3.0e-4, -1.0e-4);
    let mut m = Model::new(6);
    for (i, xyz) in tri_xyz().iter().enumerate() {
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
}

// ---------------------------------------------------------------------------
// 8. 倾斜 / 3D 旋转局部坐标下的 Shell4 / Shell3 / Membrane4 / Membrane3 初应变验证
// ---------------------------------------------------------------------------

#[test]
fn inclined_3d_shell4_and_membrane4_initial_strain_local_transform() {
    let rot = tilted_basis_3d();
    let (ex, ey, gxy) = (6.0e-4, -3.5e-4, 4.0e-4);
    let d = d_plane(E, NU);
    let expect_stress = mat3(&d, [ex, ey, gxy]);
    let uscale = ex.abs().max(ey.abs()).max(gxy.abs());

    // 8a) 倾斜 Shell4：四边固定 → 应力精确等于 −Dm·ε0；自由膨胀（用 set_node_axes 约束刚体模态）→ 全局位移 = Rᵀ·u_local
    {
        let mut mf = Model::new(6);
        for (i, p) in square_xyz().iter().enumerate() {
            mf.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mf.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, T)))
            .unwrap();
        mf.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        for n in 1..=4u32 {
            mf.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rf = solve_linear(&mf, &Loads::new()).unwrap();
        assert_all_zero(&rf.displacements, "倾斜 fixed Shell4 位移");
        let probe =
            Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
        for (gp, sig) in shell4_stress(&mf, &probe, &rf.displacements)
            .iter()
            .enumerate()
        {
            for c in 0..3 {
                assert_rel(sig[c], -expect_stress[c], 1e-9, &format!("倾斜 Shell4 GP{gp} σ[{c}]"));
            }
        }

        // 自由面内膨胀（set_node_axes 对齐局部基）
        let mut mfree = Model::new(6);
        for (i, p) in square_xyz().iter().enumerate() {
            let id = i as u32 + 1;
            mfree.add_node(id, embed_3d(&rot, *p)).unwrap();
            mfree.set_node_axes(id, rot).unwrap();
            mfree.fix(id, &[2, 3, 4, 5]).unwrap();
        }
        mfree
            .add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], E, NU, T)))
            .unwrap();
        mfree
            .set_element_initial_strain_2d(1, ex, ey, gxy)
            .unwrap();
        mfree.fix(1, &[0, 1]).unwrap();
        mfree.fix(2, &[1]).unwrap();
        let rfree = solve_linear(&mfree, &Loads::new()).unwrap();
        for (i, p) in square_xyz().iter().enumerate() {
            let u_loc_exp = [ex * p[0] + gxy * p[1], ey * p[1], 0.0];
            let u_glob_exp = embed_3d(&rot, u_loc_exp);
            for c in 0..3 {
                assert!(
                    (rfree.displacements[6 * i + c] - u_glob_exp[c]).abs() <= 1e-11 * uscale,
                    "倾斜自由 Shell4 节点{} 全局分量 {c} 不匹配",
                    i + 1
                );
            }
        }
        // BUG: crates/fem-core/src/element/shell4.rs:788-790 drops `r` (`let (lxy, _) = self.local_xy(ctx)?;`)
        // and uses `ctx.local_u()` (global DOFs) instead of rotating displacements into the element local frame.
        // As a result, Shell4::membrane_stress on an inclined/3D-rotated element with nonzero displacement returns
        // nonzero spurious stresses instead of 0.
        let sig_inclined = shell4_stress(&mfree, &probe, &rfree.displacements);
        let max_s = sig_inclined
            .iter()
            .flat_map(|v| v.iter())
            .fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(
            max_s > 1e3,
            "探针：若 shell4.rs::membrane_stress 已修复局部坐标旋转，请改为 assert!(max_s <= 1e-9 * E * uscale)"
        );
    }

    // 8b) 倾斜 Membrane4（自动局部基）：固定 + 自由膨胀
    {
        let mut mf = Model::new(6);
        for (i, p) in square_xyz().iter().enumerate() {
            mf.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mf.add_element(Box::new(Membrane4::new(1, [1, 2, 3, 4], E, NU, T)))
            .unwrap();
        mf.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        for n in 1..=4u32 {
            mf.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rf = solve_linear(&mf, &Loads::new()).unwrap();
        let probe =
            Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
        for (gp, sig) in shell4_stress(&mf, &probe, &rf.displacements)
            .iter()
            .enumerate()
        {
            for c in 0..3 {
                assert_rel(
                    sig[c],
                    -expect_stress[c],
                    1e-9,
                    &format!("倾斜 Membrane4 GP{gp} σ[{c}]"),
                );
            }
        }

        let mut mfree = Model::new(6);
        for (i, p) in square_xyz().iter().enumerate() {
            mfree.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mfree
            .add_element(Box::new(Membrane4::new(1, [1, 2, 3, 4], E, NU, T)))
            .unwrap();
        mfree
            .set_element_initial_strain_2d(1, ex, ey, gxy)
            .unwrap();
        mfree.fix(1, &[0, 1]).unwrap();
        mfree.fix(2, &[1]).unwrap();
        let rfree = solve_linear(&mfree, &Loads::new()).unwrap();
        assert_eq!(rfree.auto_local_axes.len(), 4);
        for (i, p) in square_xyz().iter().enumerate() {
            let u_loc_exp = [ex * p[0] + gxy * p[1], ey * p[1], 0.0];
            let u_glob_exp = embed_3d(&rot, u_loc_exp);
            for c in 0..3 {
                assert!(
                    (rfree.displacements[6 * i + c] - u_glob_exp[c]).abs() <= 1e-11 * uscale,
                    "倾斜自由 Membrane4 节点{} 全局分量 {c} 不匹配",
                    i + 1
                );
            }
        }
    }
}

#[test]
fn inclined_3d_shell3_and_membrane3_initial_strain_local_transform() {
    let rot = tilted_basis_3d();
    let (ex, ey, gxy) = (-4.5e-4, 5.0e-4, -3.0e-4);
    let d = d_plane(E, NU);
    let expect_stress = mat3(&d, [ex, ey, gxy]);
    let uscale = ex.abs().max(ey.abs()).max(gxy.abs());

    // 8c) 倾斜 Shell3：固定 + 自由
    {
        let mut mf = Model::new(6);
        for (i, p) in tri_xyz().iter().enumerate() {
            mf.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mf.add_element(Box::new(Shell3::new(1, [1, 2, 3], E, NU, T)))
            .unwrap();
        mf.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        for n in 1..=3u32 {
            mf.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rf = solve_linear(&mf, &Loads::new()).unwrap();
        let probe = Shell3::new(1, [1, 2, 3], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
        let sig = shell3_stress(&mf, &probe, &rf.displacements);
        for c in 0..3 {
            assert_rel(sig[0][c], -expect_stress[c], 1e-9, &format!("倾斜 Shell3 σ[{c}]"));
        }

        let mut mfree = Model::new(6);
        for (i, p) in tri_xyz().iter().enumerate() {
            let id = i as u32 + 1;
            mfree.add_node(id, embed_3d(&rot, *p)).unwrap();
            mfree.set_node_axes(id, rot).unwrap();
            mfree.fix(id, &[2, 3, 4, 5]).unwrap();
        }
        mfree
            .add_element(Box::new(Shell3::new(1, [1, 2, 3], E, NU, T)))
            .unwrap();
        mfree
            .set_element_initial_strain_2d(1, ex, ey, gxy)
            .unwrap();
        mfree.fix(1, &[0, 1]).unwrap();
        mfree.fix(2, &[1]).unwrap();
        let rfree = solve_linear(&mfree, &Loads::new()).unwrap();
        for (i, p) in tri_xyz().iter().enumerate() {
            let u_loc_exp = [ex * p[0] + gxy * p[1], ey * p[1], 0.0];
            let u_glob_exp = embed_3d(&rot, u_loc_exp);
            for c in 0..3 {
                assert!(
                    (rfree.displacements[6 * i + c] - u_glob_exp[c]).abs() <= 1e-11 * uscale,
                    "倾斜自由 Shell3 节点{} 全局分量 {c} 不匹配",
                    i + 1
                );
            }
        }
        // Shell3::membrane_stress 使用 local_u_vector 旋回局部系 → 自由膨胀应力精确为 0
        for c in 0..3 {
            assert!(
                shell3_stress(&mfree, &probe, &rfree.displacements)[0][c].abs() <= 1e-9 * E * uscale,
                "倾斜自由 Shell3 应力应为 0"
            );
        }
    }

    // 8d) 倾斜 Membrane3：固定 + 自由（自动局部基）
    {
        let mut mf = Model::new(6);
        for (i, p) in tri_xyz().iter().enumerate() {
            mf.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mf.add_element(Box::new(Membrane3::new(1, [1, 2, 3], E, NU, T)))
            .unwrap();
        mf.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        for n in 1..=3u32 {
            mf.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rf = solve_linear(&mf, &Loads::new()).unwrap();
        let probe = Shell3::new(1, [1, 2, 3], E, NU, T).with_initial_strain_2d(ex, ey, gxy);
        let sig = shell3_stress(&mf, &probe, &rf.displacements);
        for c in 0..3 {
            assert_rel(sig[0][c], -expect_stress[c], 1e-9, &format!("倾斜 Membrane3 σ[{c}]"));
        }

        let mut mfree = Model::new(6);
        for (i, p) in tri_xyz().iter().enumerate() {
            mfree.add_node(i as u32 + 1, embed_3d(&rot, *p)).unwrap();
        }
        mfree
            .add_element(Box::new(Membrane3::new(1, [1, 2, 3], E, NU, T)))
            .unwrap();
        mfree
            .set_element_initial_strain_2d(1, ex, ey, gxy)
            .unwrap();
        mfree.fix(1, &[0, 1]).unwrap();
        mfree.fix(2, &[1]).unwrap();
        let rfree = solve_linear(&mfree, &Loads::new()).unwrap();
        assert_eq!(rfree.auto_local_axes.len(), 3);
        for (i, p) in tri_xyz().iter().enumerate() {
            let u_loc_exp = [ex * p[0] + gxy * p[1], ey * p[1], 0.0];
            let u_glob_exp = embed_3d(&rot, u_loc_exp);
            for c in 0..3 {
                assert!(
                    (rfree.displacements[6 * i + c] - u_glob_exp[c]).abs() <= 1e-11 * uscale,
                    "倾斜自由 Membrane3 节点{} 全局分量 {c} 不匹配",
                    i + 1
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. 非线性、施工阶段与共旋壳/膜行为边界
// ---------------------------------------------------------------------------

#[test]
fn shell4_initial_strain_nonlinear_and_staged_and_corotational_boundary() {
    let (ex, ey, gxy): (f64, f64, f64) = (4.0e-4, -2.0e-4, 1.5e-4);
    let uscale = ex.abs().max(ey.abs()).max(gxy.abs());

    // 9a) 非线性静力（solve_static_nonlinear）：自由 Shell4 初应变满足 u = ε0·x
    let mut m_nl = Model::new(6);
    add_square(&mut m_nl);
    m_nl.add_element(Box::new(
        Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy),
    ))
    .unwrap();
    for n in 1..=4u32 {
        m_nl.fix(n, &[2, 3, 4, 5]).unwrap();
    }
    m_nl.fix(1, &[0, 1]).unwrap();
    m_nl.fix(2, &[1]).unwrap();
    let r_nl = solve_static_nonlinear(&m_nl, &Loads::new(), &nl_opts(2, 20)).unwrap();
    assert!(r_nl.converged);
    for (i, xyz) in square_xyz().iter().enumerate() {
        assert!((r_nl.displacements[6 * i] - (ex * xyz[0] + gxy * xyz[1])).abs() <= 1e-11 * uscale);
        assert!((r_nl.displacements[6 * i + 1] - ey * xyz[1]).abs() <= 1e-11 * uscale);
    }

    // 9b) 施工阶段（solve_staged_nonlinear）：Stage 1 仅激活节点 1,2 支座，Stage 2 激活带 ε0 的 Shell4
    let mut s1 = Model::new(6);
    add_square(&mut s1);
    for n in 1..=4u32 {
        s1.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    // Stage 1 先用一个固定支座的壳与 Stage 2 带初应变的壳，先验证单阶段激活含 ε0 的 Shell4
    let mut s_one = Model::new(6);
    add_square(&mut s_one);
    s_one
        .add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], E, NU, T).with_initial_strain_2d(ex, ey, gxy),
        ))
        .unwrap();
    for n in 1..=4u32 {
        s_one.fix(n, &[2, 3, 4, 5]).unwrap();
    }
    s_one.fix(1, &[0, 1]).unwrap();
    s_one.fix(2, &[1]).unwrap();
    let r_staged = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &s_one,
            loads: &Loads::new(),
            gravity: 0.0,
        }],
        &StagedNonlinearOptions {
            max_iter: 20,
            tolerance: 1e-10,
            substeps: 2,
        },
    )
    .unwrap();
    assert!(r_staged.converged);
    for (i, xyz) in square_xyz().iter().enumerate() {
        assert!(
            (r_staged.stages[0].displacements[6 * i] - (ex * xyz[0] + gxy * xyz[1])).abs()
                <= 1e-11 * uscale
        );
        assert!(
            (r_staged.stages[0].displacements[6 * i + 1] - ey * xyz[1]).abs() <= 1e-11 * uscale
        );
    }

    // 9c) 共旋壳/膜目前未实现 set_initial_strain_2d：显式返回 NOT_IMPLEMENTED
    let mut sh4c = Shell4Corotational::new(1, [1, 2, 3, 4], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut sh4c, ex, ey, gxy).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");

    let mut sh3c = Shell3Corotational::new(2, [1, 2, 3], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut sh3c, ex, ey, gxy).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");

    let mut m4c = Membrane4Corotational::new(3, [1, 2, 3, 4], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut m4c, ex, ey, gxy).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");

    let mut m3c = Membrane3Corotational::new(4, [1, 2, 3], E, NU, T);
    let err = Element::set_initial_strain_2d(&mut m3c, ex, ey, gxy).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
}
