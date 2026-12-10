//! **初始应变（预应力）的解析对拍**（truss / frame2d / frame3d）。
//!
//! 初始应变 `ε0` 是**无应力应变**（与温度应变同一"约束应变"机制，但**不经过**
//! 线膨胀系数 `α`，无量纲）。本文件的符号约定（推导见各单元模块文档
//! "初始应变（预应力）"）：
//!
//! ```text
//!   f_pres = ∫ Bᵀ·D·ε0 dV = EA·ε0·[−1, +1]      （沿杆轴）
//!   f_int  = K·u − f_th − f_pres
//!   N      = EA·(ε_mech − ε0)                     （拉正）
//! ```
//!
//! 两端固定、`u = 0` 时 `N = −EA·ε0`：
//!
//! * `ε0 < 0` ⇒ `N > 0`（**预张**：无应力长度更短，杆被拉紧）；
//! * `ε0 > 0` ⇒ `N < 0`（预压）。
//!
//! 覆盖：
//! 1. 两端固定杆 `ε0 = −0.001` → `N = −EA·ε0 = +EA·0.001`，`ΣR = 0`（truss/frame2d/frame3d）；
//! 2. 一端固定一端自由 → `u = ε0·L`、内力 ≡ 0（没约束就没有力）；
//! 3. 初始应变 + 温度**共存**：`N = −EA(α·Δt + ε0)`，且等于两工况之和；
//! 4. 初始应变 + 外力**线性叠加**（`1e-12`）；
//! 5. **预应力筋张拉效果**：简支梁 + 偏心直线预应力筋（Truss + `ε0 < 0`，
//!    刚性连杆用 MPC）→ 梁**反拱**，跨中挠度与 `N_p·e·L²/(8EI)` 对拍（`1e-6`）；
//! 6. 零初始应变**逐位不变**（`to_bits` 对拍）；
//! 7. 不支持的单元（Link）显式报 `NOT_IMPLEMENTED`。

use fem_core::analysis::{solve_linear, ElementForces, LinearResult, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::link::Link;
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::model::{DofRef, Model};

// ---------------------------------------------------------------------------
// 断言辅助
// ---------------------------------------------------------------------------

#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

#[track_caller]
fn assert_zero(actual: f64, scale: f64, tol: f64, what: &str) {
    assert!(
        actual.abs() <= tol * scale.abs().max(f64::MIN_POSITIVE),
        "{what}: 实际 {actual:.9e}，应 ≈ 0（量级 {scale:.3e}，容差 {tol:.1e}）"
    );
}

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

fn one_element_forces(r: &LinearResult) -> &ElementForces {
    assert_eq!(r.element_forces.len(), 1, "本算例应只有 1 个单元");
    &r.element_forces[0]
}

/// 全局自由度下标。
fn dof(m: &Model, node: u32, comp: usize) -> usize {
    m.dof_index(m.node_pos(node).unwrap(), comp)
}

// ---------------------------------------------------------------------------
// 1. 两端固定杆：N = −EA·ε0，反力自平衡
// ---------------------------------------------------------------------------

#[test]
fn truss_fixed_bar_initial_strain_is_self_equilibrated() {
    let (e, a, l) = (200e9, 0.01, 5.0);
    let eps0 = -1e-3;
    let n_expected = -e * a * eps0; // ε0<0 ⇒ N>0（预张）

    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Truss::new(1, [1, 2], e, a, 1).with_initial_strain(eps0),
    ))
    .unwrap();
    m.fix(1, &[0]).unwrap();
    m.fix(2, &[0]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // 1D 杆 c = +1：N = local[1]
    assert_rel(local[1], n_expected, 1e-15, "truss 轴力 N");
    assert_rel(local[0], -n_expected, 1e-15, "truss local[0] = −N");

    // 位移为 0；反力 ±N，合力为 0
    assert_zero(r.displacements[0], n_expected, 1e-15, "固定端位移");
    let rr = r.reactions[dof(&m, 1, 0)] + r.reactions[dof(&m, 2, 0)];
    assert_zero(rr, n_expected, 1e-15, "ΣR（两端固定杆）");
    assert_rel(r.reactions[dof(&m, 1, 0)], -n_expected, 1e-15, "R1");
    assert_rel(r.reactions[dof(&m, 2, 0)], n_expected, 1e-15, "R2");
}

#[test]
fn frame2d_fixed_bar_initial_strain() {
    let (e, a, l) = (200e9, 0.01, 4.0);
    let eps0 = -1e-3;
    let n_expected = -e * a * eps0;

    let mut m = Model::new_with_dim(3, 2).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame2D::new(1, [1, 2], e, a, 1e-4).with_initial_strain(eps0),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1, 2]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // 本内核 frame2d 端力：N = −local[0] = +local[3]
    assert_rel(-local[0], n_expected, 1e-15, "frame2d 轴力 N = −local[0]");
    assert_rel(local[3], n_expected, 1e-15, "frame2d local[3] = N");
    let sum = r.reactions[dof(&m, 1, 0)] + r.reactions[dof(&m, 2, 0)];
    assert_zero(sum, n_expected, 1e-15, "ΣR（frame2d）");
}

#[test]
fn frame3d_fixed_bar_initial_strain() {
    let (e, a, l) = (200e9, 0.01, 4.0);
    let eps0 = -1e-3;
    let n_expected = -e * a * eps0;

    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame3D::new(1, [1, 2], e, 0.3, a, 1e-4, 1e-4, 1e-4).with_initial_strain(eps0),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // N = −local[0] = +local[6]
    assert_rel(-local[0], n_expected, 1e-15, "frame3d 轴力 N = −local[0]");
    assert_rel(local[6], n_expected, 1e-15, "frame3d local[6] = N");
    let sum = r.reactions[dof(&m, 1, 0)] + r.reactions[dof(&m, 2, 0)];
    assert_zero(sum, n_expected, 1e-14, "ΣR（frame3d）");
}

// ---------------------------------------------------------------------------
// 2. 一端固定一端自由：u = ε0·L，内力 ≡ 0
// ---------------------------------------------------------------------------

#[test]
fn free_expansion_from_initial_strain_has_no_force() {
    let (e, a, l) = (200e9, 0.01, 3.0);
    let eps0 = -2e-3; // 无应力长度变短，自由端向 −x 移动
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Truss::new(1, [1, 2], e, a, 1).with_initial_strain(eps0),
    ))
    .unwrap();
    m.fix(1, &[0]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert_rel(
        r.displacements[dof(&m, 2, 0)],
        eps0 * l,
        1e-15,
        "自由端位移 u = ε0·L",
    );
    let local = &one_element_forces(&r).local;
    assert_zero(local[0], e * a, 1e-15, "自由膨胀时 local[0]");
    assert_zero(local[1], e * a, 1e-15, "自由膨胀时 local[1]");
}

// ---------------------------------------------------------------------------
// 3. 初始应变 + 温度共存
// ---------------------------------------------------------------------------

#[test]
fn initial_strain_and_temperature_coexist_for_frame2d() {
    let (e, a, alpha, dt, l) = (200e9, 0.01, 1.2e-5, 40.0, 4.0);
    let eps0 = -3e-4;
    let build = |alpha: f64, dt: f64, eps0: f64| {
        let mut m = Model::new_with_dim(3, 2).unwrap();
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, 1e-4)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0)
                .with_initial_strain(eps0),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[0, 1, 2]).unwrap();
        solve_linear(&m, &Loads::new()).unwrap()
    };

    let combined = build(alpha, dt, eps0);
    let thermal = build(alpha, dt, 0.0);
    let pres = build(0.0, 0.0, eps0);
    let n_combined = -one_element_forces(&combined).local[0];
    let n_sum = -one_element_forces(&thermal).local[0] + -one_element_forces(&pres).local[0];
    assert_rel(
        n_combined,
        -e * a * (alpha * dt + eps0),
        1e-15,
        "N = −EA(αΔt + ε0)",
    );
    assert_rel(n_combined, n_sum, 1e-15, "N_combined = N_th + N_pres");
}

// ---------------------------------------------------------------------------
// 4. 初始应变 + 外力线性叠加
// ---------------------------------------------------------------------------

#[test]
fn prestress_and_external_load_superpose() {
    // 悬臂梁：单元 1-2，节点 1 固定；轴向预应力 + 端部横向力。
    let (e, a, i, l) = (200e9, 0.01, 1e-4, 5.0);
    let eps0 = -5e-4;
    let p = 1e3;
    let build = |pres: bool, load: bool| {
        let mut m = Model::new_with_dim(3, 2).unwrap();
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        let mut el = Frame2D::new(1, [1, 2], e, a, i);
        if pres {
            el = el.with_initial_strain(eps0);
        }
        m.add_element(Box::new(el)).unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        let mut loads = Loads::new();
        if load {
            loads.insert((2, 1), -p);
        }
        solve_linear(&m, &loads).unwrap()
    };
    let both = build(true, true);
    let pres = build(true, false);
    let ext = build(false, true);

    let scale = both
        .displacements
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()));
    for (d, (u_b, (u_p, u_e))) in both
        .displacements
        .iter()
        .zip(pres.displacements.iter().zip(ext.displacements.iter()))
        .enumerate()
    {
        let err = (u_b - (u_p + u_e)).abs();
        assert!(
            err <= 1e-12 * scale,
            "u[{d}]: 叠加误差 {err:.3e} > 1e-12·{scale:.3e}"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. 预应力筋张拉效果：简支梁 + 偏心直线筋 → 反拱
// ---------------------------------------------------------------------------

/// 简支梁 + 直线偏心预应力筋（`ε0 < 0` 预张）。
///
/// * 梁：4 个 `Frame2D` 单元，`L = 10 m`，`E_b = 3e10 Pa`，`A_b = 0.2 m²`，
///   `I_b = 0.02 m⁴`（Euler–Bernoulli，默认）；
/// * 筋：`Truss`，`E_p = 1.95e11 Pa`，`A_p = 1.4e-4 m²`，偏心 `e = 0.1 m`（质心下方），
///   `ε0 = −5e-3`（预张）；
/// * 筋端与梁端用**刚性连杆**（MPC）连接：
///   `u_x(offset) = u_x(beam) + e·θ_z(beam)`、`u_y(offset) = u_y(beam)`。
///
/// 等效荷载：梁端受到轴压 `N_p` 与端弯矩 `M_p = N_p·e`（两端等值反向），
/// 简支梁在等端弯矩下跨中挠度解析为 `δ = M_p·L²/(8·E_b·I_b)`，方向**向上**
/// （反拱）。`N_p` 取**有限元解出的实际筋力**（筋与梁并联，梁轴向会分走一点
/// 预应力），因此对拍的是"给定 `N_p` 的等端弯矩解"，不是初值 `−EA_p·ε0`。
#[test]
fn eccentric_prestressed_tendon_cambers_simply_supported_beam() {
    let (e_b, a_b, i_b, l) = (3.0e10, 0.2, 0.02, 10.0);
    let (e_p, a_p, eps0, ecc) = (1.95e11, 1.4e-4, -5e-3, 0.1);
    let n_seg = 4usize;

    let mut m = Model::new_with_dim(3, 2).unwrap();
    // 梁节点 1..=5（x = 0, 2.5, …, 10）
    for k in 0..=n_seg {
        let x = l * k as f64 / n_seg as f64;
        m.add_node(1 + k as u32, [x, 0.0, 0.0]).unwrap();
    }
    // 偏移节点 6、7（两端向下偏心 e）
    m.add_node(6, [0.0, -ecc, 0.0]).unwrap();
    m.add_node(7, [l, -ecc, 0.0]).unwrap();

    for k in 0..n_seg {
        let n1 = 1 + k as u32;
        let n2 = 2 + k as u32;
        m.add_element(Box::new(Frame2D::new(
            10 + k as u32,
            [n1, n2],
            e_b,
            a_b,
            i_b,
        )))
        .unwrap();
    }
    m.add_element(Box::new(
        Truss::new(100, [6, 7], e_p, a_p, 2).with_initial_strain(eps0),
    ))
    .unwrap();

    // 刚性连杆（MPC）：偏心节点 6 随梁节点 1、节点 7 随梁节点 5。
    let e = ecc;
    m.add_mpc(
        DofRef::new(6, 0),
        &[(DofRef::new(1, 0), 1.0), (DofRef::new(1, 2), e)],
        0.0,
    )
    .unwrap();
    m.add_mpc(DofRef::new(6, 1), &[(DofRef::new(1, 1), 1.0)], 0.0)
        .unwrap();
    m.add_mpc(
        DofRef::new(7, 0),
        &[(DofRef::new(5, 0), 1.0), (DofRef::new(5, 2), e)],
        0.0,
    )
    .unwrap();
    m.add_mpc(DofRef::new(7, 1), &[(DofRef::new(5, 1), 1.0)], 0.0)
        .unwrap();

    // 简支：左端 u=v=0，右端 v=0（轴向自由，预应力由"梁+筋并联"自平衡）
    m.fix(1, &[0, 1]).unwrap();
    m.fix(5, &[1]).unwrap();

    let r = solve_linear(&m, &Loads::new()).unwrap();

    // 实际筋力：单元 100 的端力 N = local[2]（方向余弦 c = +1）
    let tendon = r
        .element_forces
        .iter()
        .find(|f| f.element_id == 100)
        .expect("应有预应力筋单元 100");
    let n_p = tendon.local[2];
    assert!(n_p > 0.0, "ε0<0 应产生拉力，实际 N_p = {n_p:.6e}");

    let m_p = n_p * ecc;
    let delta_expected = m_p * l * l / (8.0 * e_b * i_b);

    let mid = dof(&m, 3, 1);
    let delta = r.displacements[mid];
    // 反拱：全局 +y 向上，故向上位移为**正**。
    assert!(delta > 0.0, "应有向上反拱，实际 u_y(跨中) = {delta:.6e}");
    assert_rel(delta, delta_expected, 1e-6, "跨中反拱 u_y = N_p·e·L²/(8EI)");

    // 端弯矩图值：|local[2]| = M_p（等端弯矩状态，剪力为 0）
    let left_beam = r
        .element_forces
        .iter()
        .find(|f| f.element_id == 10)
        .expect("应有梁单元 10");
    assert_rel(
        left_beam.local[2].abs(),
        m_p,
        1e-6,
        "梁端局部弯矩 |local[2]| = N_p·e",
    );

    // 反力自平衡：ΣR = 0（无外力）
    let sum: f64 = r.reactions.iter().sum();
    assert_zero(sum, n_p, 1e-12, "ΣR（预应力简支梁）");
}

// ---------------------------------------------------------------------------
// 6. 零初始应变逐位不变
// ---------------------------------------------------------------------------

#[test]
fn zero_initial_strain_is_bit_identical_for_frames() {
    let coords2: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]];
    let u: Vec<f64> = (0..6).map(|i| 0.01 * (i as f64 + 1.0)).collect();
    let ctx2 = ElemCtx {
        coords: &coords2,
        u: &u,
        dof_index: &[0, 1, 2, 3, 4, 5],
    };
    let a = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4).with_udl(100.0);
    let b = a.clone().with_initial_strain(0.0);
    let (ka, fa) = a.tangent(&ctx2).unwrap();
    let (kb, fb) = b.tangent(&ctx2).unwrap();
    assert_bits_eq(&ka, &kb, "frame2d K（ε0 = 0）");
    assert_bits_eq(&fa, &fb, "frame2d f_int（ε0 = 0）");
    assert_bits_eq(
        &a.equivalent_nodal_loads(&ctx2).unwrap(),
        &b.equivalent_nodal_loads(&ctx2).unwrap(),
        "frame2d f_eq（ε0 = 0）",
    );

    let coords3: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [3.0, 4.0, 5.0]];
    let u3: Vec<f64> = (0..12).map(|i| 0.001 * (i as f64 + 1.0)).collect();
    let ctx3 = ElemCtx {
        coords: &coords3,
        u: &u3,
        dof_index: &(0..12).collect::<Vec<_>>(),
    };
    let a3 = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-4, 2e-4, 1e-4)
        .with_temperature(20.0, 5.0)
        .with_thermal_expansion(1.2e-5)
        .with_udl(50.0, -20.0);
    let b3 = a3.clone().with_initial_strain(0.0);
    let (ka3, fa3) = a3.tangent(&ctx3).unwrap();
    let (kb3, fb3) = b3.tangent(&ctx3).unwrap();
    assert_bits_eq(&ka3, &kb3, "frame3d K（ε0 = 0）");
    assert_bits_eq(&fa3, &fb3, "frame3d f_int（ε0 = 0）");
    assert_bits_eq(
        &a3.equivalent_nodal_loads(&ctx3).unwrap(),
        &b3.equivalent_nodal_loads(&ctx3).unwrap(),
        "frame3d f_eq（ε0 = 0）",
    );

    let coords1: [[f64; 3]; 2] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let u1 = [0.0f64, 0.01];
    let ctx1 = ElemCtx {
        coords: &coords1,
        u: &u1,
        dof_index: &[0, 1],
    };
    let t1 = Truss::new(1, [1, 2], 200e9, 0.01, 1);
    let t2 = t1.clone().with_initial_strain(0.0);
    let (k1, f1) = t1.tangent(&ctx1).unwrap();
    let (k2, f2) = t2.tangent(&ctx1).unwrap();
    assert_bits_eq(&k1, &k2, "truss K（ε0 = 0）");
    assert_bits_eq(&f1, &f2, "truss f_int（ε0 = 0）");
    assert_bits_eq(
        &t1.equivalent_nodal_loads(&ctx1).unwrap(),
        &t2.equivalent_nodal_loads(&ctx1).unwrap(),
        "truss f_eq（ε0 = 0）",
    );
}

// ---------------------------------------------------------------------------
// 7. 不支持的单元显式报错（不静默忽略）
// ---------------------------------------------------------------------------

#[test]
fn unsupported_element_rejects_initial_strain() {
    let mut link = Link::new(1, 1, 2, [1.0; 6]);
    match link.set_initial_strain(1e-3) {
        Err(FemError::NotImplemented(_)) => {}
        other => panic!("Link 应显式 NOT_IMPLEMENTED，实际 {other:?}"),
    }
}
