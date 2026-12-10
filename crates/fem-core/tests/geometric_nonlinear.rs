//! P4 几何非线性（共旋桁架）验证。
//!
//! 1. **切线一致性**：解析切线与数值差分切线比对；
//! 2. **小变形极限**：小载荷下退化为线弹性桁架；
//! 3. **von Mises 桁架**（浅拱两杆）：与解析平衡关系
//!    `P = 2·EA·((l−L₀)/L₀)·(h−w)/l` 精确对照，并验证几何刚化效应。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 解析切线必须与数值差分切线一致。
#[test]
fn corotational_tangent_matches_numeric() {
    let coords = vec![[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]];
    let dof_index = vec![0usize, 1, 2, 3, 4, 5];
    let el = TrussCorotational::new(1, [1, 2], 200e9, 0.01, 3);
    // 一个中等位移状态
    let mut u = vec![0.0f64; 6];
    u[0] = 0.05;
    u[1] = -0.02;
    u[3] = 0.12;
    u[4] = 0.03;
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (k, _) = el.tangent(&ctx).unwrap();
    // 数值切线：d f / d u
    let h = 1e-7;
    let mut knum = vec![0.0f64; 36];
    for j in 0..6 {
        let mut up = u.clone();
        up[j] += h;
        let ctxp = ElemCtx {
            coords: &coords,
            u: &up,
            dof_index: &dof_index,
        };
        let (_, fp) = el.tangent(&ctxp).unwrap();
        let mut um = u.clone();
        um[j] -= h;
        let ctxm = ElemCtx {
            coords: &coords,
            u: &um,
            dof_index: &dof_index,
        };
        let (_, fm) = el.tangent(&ctxm).unwrap();
        for i in 0..6 {
            knum[i * 6 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    let kmax = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for i in 0..6 {
        for j in 0..6 {
            let err = (k[i * 6 + j] - knum[i * 6 + j]).abs() / kmax;
            assert!(
                err < 1e-5,
                "K[{i}][{j}] 解析 {:.6e} vs 数值 {:.6e}",
                k[i * 6 + j],
                knum[i * 6 + j]
            );
        }
    }
}

/// 小变形极限：与线弹性桁架一致。
#[test]
fn corotational_reduces_to_linear_for_small_loads() {
    let (e, a, l) = (200e9, 0.01, 5.0);
    let p = 1.0e3; // 极小载荷 → 应变 ~1e-6
    let build = |corot: bool| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        if corot {
            m.add_element(Box::new(TrussCorotational::new(1, [1, 2], e, a, 3)))
                .unwrap();
        } else {
            m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
                .unwrap();
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let lin = solve_linear(&build(false), &loads).unwrap();
    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    assert_rel(
        nl.displacements[3],
        lin.displacements[3],
        1e-6,
        "小变形极限",
    );
}

/// von Mises 桁架：浅拱两杆 + 顶点竖向荷载，与解析平衡关系精确对照。
#[test]
fn von_mises_truss_matches_analytic_equilibrium() {
    // 载荷取到 w/h ≈ 22%（几何刚化显著：非线性比线性大 43%）
    let (a, h, e, area, p) = (10.0f64, 1.0f64, 200e9, 0.01, 6.0e5);
    let l0 = (a * a + h * h).sqrt();
    let mut m = Model::new(3);
    m.add_node(1, [-a, 0.0, 0.0]).unwrap();
    m.add_node(2, [a, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, h, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 3], e, area, 3)))
        .unwrap();
    m.add_element(Box::new(TrussCorotational::new(2, [2, 3], e, area, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1, 2]).unwrap();
    m.fix(3, &[0, 2]).unwrap(); // 顶点只留竖向
    let mut loads = Loads::new();
    loads.insert((3, 1), -p);

    let nl = solve_static_nonlinear(
        &m,
        &loads,
        &NonlinearOptions {
            load_steps: 20,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(nl.converged, "von Mises 桁架未收敛");
    // 顶点竖向位移（节点 3 的 y，索引 (3-1)*3+1 = 7）
    let w = -nl.displacements[7];
    assert!(w > 0.0, "顶点应向下位移，实际 w = {w}");

    // 解析：l = √(a² + (h−w)²)，N = EA(l−L₀)/L₀。
    // 顶点下移 ⇒ 两杆缩短 ⇒ 受压（N<0）；杆对顶点的竖向力为 −2N(h−w)/l（向上），
    // 与外荷载平衡 ⇒ 向下的荷载大小 P = −2N(h−w)/l。
    let l = (a * a + (h - w) * (h - w)).sqrt();
    let n_force = e * area * (l - l0) / l0;
    assert!(n_force < 0.0, "该算例两杆应受压，实际 N = {n_force:.3e}");
    let p_analytic = -2.0 * n_force * (h - w) / l;
    assert_rel(p_analytic, p, 1e-8, "von Mises 桁架解析平衡");

    // 几何非线性的存在性：与线弹性解应有显著差异
    let mut lin_loads = Loads::new();
    lin_loads.insert((3, 1), -p);
    let mut m2 = Model::new(3);
    m2.add_node(1, [-a, 0.0, 0.0]).unwrap();
    m2.add_node(2, [a, 0.0, 0.0]).unwrap();
    m2.add_node(3, [0.0, h, 0.0]).unwrap();
    m2.add_element(Box::new(Truss::new(1, [1, 3], e, area, 3)))
        .unwrap();
    m2.add_element(Box::new(Truss::new(2, [2, 3], e, area, 3)))
        .unwrap();
    m2.fix(1, &[0, 1, 2]).unwrap();
    m2.fix(2, &[0, 1, 2]).unwrap();
    m2.fix(3, &[0, 2]).unwrap();
    let lin = solve_linear(&m2, &lin_loads).unwrap();
    let w_lin = -lin.displacements[7];
    assert!(
        (w - w_lin).abs() / w_lin > 0.2,
        "几何非线性应显著：非线性 {w:.6e} vs 线性 {w_lin:.6e}"
    );
}
