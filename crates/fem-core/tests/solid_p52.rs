//! **P5.2 实体单元内核验收基准**：几何非线性 `hex8_tl`、实体面压力、
//! 实体均匀温度、刚性连接（MPC）。
//!
//! 覆盖：
//! 1. `hex8_tl`：模型级刚体转动零反力、线性静力与线性 `hex8` 等价、
//!    悬臂**大挠度** vs elastica（三级网格收敛 + Richardson 外推）、
//!    面压力死荷载、弧长法接线；
//! 2. 面压力：`hex8` 6 个面 / `tet4` 4 个面的**外法向**约定、合力 `= q·A`、
//!    反对称面压力零合力、退化面 / 非法入参显式报错；
//! 3. 均匀温度：自由膨胀零应力（patch test）、单轴约束 `σ = −E·α·Δt`、
//!    全约束 `σ = −E·α·Δt/(1−2ν)`、非零梯度显式拒绝；
//! 4. 刚性连接 `add_rigid_link`：两段框架刚接 = 连续梁（位移/端力逐位一致）、
//!    成环 / 已约束 / 自连接 / 低维模型的显式报错与**原子回滚**；
//! 5. 分析路径门禁：`hex8_tl` 进非线性/弧长、其余路径拒绝；线性实体仍拒绝非线性。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const ALPHA: f64 = 1.2e-5;

/// 单位立方体结点（与内核 `HEX_SIGNS` 同序）。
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

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}：实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn cube_ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dofs: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dofs,
    }
}

/// 给**所有单元**施加均匀温度（`setElementTemperature` 是逐单元入口）。
fn heat_all(m: &mut Model, dt: f64, alpha: f64) {
    let ids: Vec<u32> = m.elements.iter().map(|e| e.id()).collect();
    for id in ids {
        m.set_element_temperature(id, dt, 0.0, alpha).unwrap();
    }
}

/// 按坐标找结点号（容差 1e-12）。
fn node_at(m: &Model, xyz: [f64; 3]) -> u32 {
    (0..m.n_nodes())
        .map(|pos| m.node(pos))
        .find(|n| (0..3).all(|c| (n.xyz[c] - xyz[c]).abs() < 1e-12))
        .unwrap_or_else(|| panic!("找不到结点 {xyz:?}"))
        .id
}

/// 立方体模型（`n³` 个单元，1 m 边长）。
fn cube_model(n: usize, ndf: usize, density: f64, tl: bool) -> Model {
    let mut m = Model::new(ndf);
    let nid = |i: usize, j: usize, k: usize| -> u32 {
        (1 + i * (n + 1) * (n + 1) + j * (n + 1) + k) as u32
    };
    for i in 0..=n {
        for j in 0..=n {
            for k in 0..=n {
                m.add_node(
                    nid(i, j, k),
                    [
                        i as f64 / n as f64,
                        j as f64 / n as f64,
                        k as f64 / n as f64,
                    ],
                )
                .unwrap();
            }
        }
    }
    let mut eid = 1u32;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let nodes = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                let el: Box<dyn Element> = if tl {
                    Box::new(Hex8TL::new(eid, nodes, E, NU).with_density(density))
                } else {
                    Box::new(Hex8::new(eid, nodes, E, NU).with_density(density))
                };
                m.add_element(el).unwrap();
                eid += 1;
            }
        }
    }
    m
}

// ===========================================================================
// 1. hex8_tl：模型级刚体转动 / 线性等价 / 大挠度
// ===========================================================================

/// 刚体转动 30°（绕 z）：TL 单元内力为 0 ⇒ 全指定位移时反力 ≈ 0；
/// 同一构形下**线性** `hex8` 会产生大量虚假反力（几何非线性的必要性）。
#[test]
fn hex8_tl_rigid_rotation_has_zero_reactions() {
    let theta = 30f64.to_radians();
    let (c, s) = theta.sin_cos();
    let rot = |p: [f64; 3]| [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]];
    let build = |tl: bool| {
        let mut m = Model::new(3);
        for (i, p) in CUBE.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        let el: Box<dyn Element> = if tl {
            Box::new(Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU))
        } else {
            Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU))
        };
        m.add_element(el).unwrap();
        for (i, p) in CUBE.iter().enumerate() {
            let r = rot(*p);
            for c in 0..3 {
                m.prescribe(i as u32 + 1, c, r[c] - p[c]).unwrap();
            }
        }
        m
    };
    let r_tl =
        solve_static_nonlinear(&build(true), &Loads::new(), &NonlinearOptions::default()).unwrap();
    assert!(r_tl.converged);
    let fmax = r_tl.reactions.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(
        fmax < 1e-6 * E,
        "TL 刚体转动下反力 {fmax:.3e}（参考 E = {E:.1e}）应为 0"
    );
    // 线性 hex8 同构形：小应变张量虚假应变 ⇒ 反力巨大
    let r_lin = solve_linear(&build(false), &Loads::new()).unwrap();
    let lmax = r_lin.reactions.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(
        lmax > 1.0e6 * fmax,
        "线性 hex8 刚体转动应产生巨大虚假反力（实际 {lmax:.3e} vs TL {fmax:.3e}）"
    );
    println!("刚体转动：TL max|R| = {fmax:.3e} N；线性 hex8 max|R| = {lmax:.3e} N");
}

/// 零构形切线 = 线性单元：`solve_linear` 用 `hex8_tl` 与 `hex8` 位移一致。
#[test]
fn hex8_tl_linear_static_matches_linear_hex8() {
    let build = |tl: bool| {
        let mut m = Model::new(3);
        for (i, p) in CUBE.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        let el: Box<dyn Element> = if tl {
            Box::new(Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU))
        } else {
            Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU))
        };
        m.add_element(el).unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m.fix(5, &[1]).unwrap();
        m.fix(4, &[0]).unwrap();
        m.fix(8, &[0]).unwrap();
        let mut loads = Loads::new();
        for n in [2u32, 3, 6, 7] {
            loads.insert((n, 0), 2.5e5);
        }
        (m, loads)
    };
    let (m_tl, l_tl) = build(true);
    let (m_lin, l_lin) = build(false);
    let r_tl = solve_linear(&m_tl, &l_tl).unwrap();
    let r_lin = solve_linear(&m_lin, &l_lin).unwrap();
    assert!(r_lin.displacements.iter().any(|v| *v != 0.0));
    for i in 0..r_lin.displacements.len() {
        assert_rel(
            r_tl.displacements[i],
            r_lin.displacements[i],
            1e-12,
            &format!("TL/线性 位移分量 {i}"),
        );
    }
}

/// 悬臂梁大挠度：端部横向死荷载，与 **elastica** 解析参考解对比。
///
/// 网格 `(nx, 1, 2)`（沿长度 `nx` 个单元，截面 1×1 分 1×2）；`PL²/EI = 3`
/// 时端部转角 ≈ 0.99 rad（约 57°）—— 真正的大转动/大位移。
///
/// 判据：
/// * Newton 收敛，且每增量步 ≤ 10 次迭代（一致切线的标志）；
/// * 误差随网格**单调下降**，最细网格 < 12%；
/// * 三级网格 Richardson 外推（实测收敛阶 ≈ 1.6）与 elastica 相差 < 2%。
#[test]
fn hex8_tl_cantilever_large_deflection_vs_elastica() {
    let l = 10.0f64;
    let ei = E / 12.0; // b = h = 1 m
    let k = 3.0; // PL²/EI
    let p = k * ei / (l * l);
    let (w_ref, _u_ref, th_ref) = elastica_cantilever(l, ei, p);
    assert_rel(th_ref, 0.9860, 1e-3, "elastica 端部转角（PL²/EI = 3）");
    println!("elastica：w = {w_ref:.6e} m，θ_tip = {th_ref:.6e} rad");

    let opts = NonlinearOptions {
        max_iter: 20,
        load_steps: 5,
        ..Default::default()
    };
    let mut got: Vec<(usize, f64, f64, f64)> = Vec::new();
    for nx in [8usize, 12, 16] {
        let (m, tip) = cantilever_beam(l, nx, 1, 2, true, 0.0);
        let mut loads = Loads::new();
        for &n in &tip {
            loads.insert((n, 2), -p / tip.len() as f64);
        }
        let r = solve_static_nonlinear(&m, &loads, &opts).unwrap();
        assert!(r.converged, "nx = {nx} Newton 未收敛");
        assert!(
            r.step_iterations.iter().all(|&it| it <= 10),
            "nx = {nx} 每步迭代 {:?} 应 ≤ 10",
            r.step_iterations
        );
        let (w, u) = tip_deflection(&m, &tip, &r.displacements);
        let err = (w - w_ref).abs() / w_ref;
        println!(
            "nx = {nx}：w = {w:.6e} m（相对误差 {:.2}%），水平缩短 u = {u:.6e} m",
            1e2 * err
        );
        got.push((nx, w, u, err));
    }
    for i in 1..got.len() {
        assert!(
            got[i].3 < got[i - 1].3,
            "网格加密误差应单调下降：{:?}",
            got.iter().map(|g| g.3).collect::<Vec<_>>()
        );
    }
    assert!(
        got[2].3 < 0.12,
        "最细网格误差 {:.2}% 应 < 12%",
        1e2 * got[2].3
    );
    // Richardson 外推：误差 ∝ h^p
    let ratio = got[2].0 as f64 / got[1].0 as f64;
    let p_obs = (got[1].3 / got[2].3).ln() / ratio.ln();
    let w_extrap = got[2].1 + (got[2].1 - got[1].1) / (ratio.powf(p_obs) - 1.0);
    let extrap_err = (w_extrap - w_ref).abs() / w_ref;
    println!(
        "实测收敛阶 p = {p_obs:.2}，Richardson 外推 w = {w_extrap:.6e} m（相对 {:.2}%）",
        1e2 * extrap_err
    );
    assert!(extrap_err < 0.02, "外推值相对误差 {extrap_err:.3e} 应 < 2%");
    // 线性梁理论 w = PL³/(3EI) = 10 m；几何非线性显著减小挠度
    assert!(w_ref < 0.7 * 10.0, "elastica 应显著小于线性梁理论");
}

// ===========================================================================
// 2. 实体面压力
// ===========================================================================

/// `hex8` 6 个面：合力 = `q·A` 沿**外法向**；平面矩形面每结点 `q·A/4`。
#[test]
fn hex8_face_pressure_resultants_point_outward() {
    let coords = CUBE.to_vec();
    let u = vec![0.0f64; 24];
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = cube_ctx(&coords, &u, &dofs);
    let faces = [
        (1usize, [0.0, 0.0, -1.0], [0usize, 3, 2, 1]),
        (2, [0.0, 0.0, 1.0], [4, 5, 6, 7]),
        (3, [0.0, -1.0, 0.0], [0, 1, 5, 4]),
        (4, [0.0, 1.0, 0.0], [3, 7, 6, 2]),
        (5, [-1.0, 0.0, 0.0], [0, 4, 7, 3]),
        (6, [1.0, 0.0, 0.0], [1, 2, 6, 5]),
    ];
    let q = 1.0e6;
    for (face, n, nodes) in faces {
        let el = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(face, q);
        let f = el.equivalent_nodal_loads(&ctx).unwrap();
        for (c, &nc) in n.iter().enumerate() {
            let sum: f64 = f.iter().skip(c).step_by(3).sum();
            assert!(
                (sum - q * nc).abs() <= 1e-9 * q,
                "面 {face} 合力分量 {c}：{sum:.6e} vs {:.6e}",
                q * nc
            );
        }
        for (i, p) in f.chunks(3).enumerate() {
            for c in 0..3 {
                let expect = if nodes.contains(&i) {
                    q * n[c] / 4.0
                } else {
                    0.0
                };
                assert!(
                    (p[c] - expect).abs() <= 1e-12 * q,
                    "面 {face} 结点 {i} 分量 {c}：{} vs {}",
                    p[c],
                    expect
                );
            }
        }
        // u = 0 时内力 = −等效荷载（`f_int = K·u − f_eq`）
        let (_, fint) = el.tangent(&ctx).unwrap();
        for a in 0..24 {
            assert_rel(fint[a], -f[a], 1e-12, &format!("面 {face} 内力分量 {a}"));
        }
    }
}

/// 反对称面压力（相对两面同压）→ 合力为零；六个面同压 → 合力为零。
#[test]
fn hex8_opposite_face_pressure_cancels() {
    let coords = CUBE.to_vec();
    let u = vec![0.0f64; 24];
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = cube_ctx(&coords, &u, &dofs);
    let q = 2.0e6;
    for (a, b) in [(1usize, 2usize), (3, 4), (5, 6)] {
        let el = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)
            .with_face_pressure(a, q)
            .with_face_pressure(b, q);
        let f = el.equivalent_nodal_loads(&ctx).unwrap();
        for c in 0..3 {
            let s: f64 = f.iter().skip(c).step_by(3).sum();
            assert!(
                s.abs() <= 1e-9 * q,
                "面 {a}+{b} 合力分量 {c} 应 0，实际 {s}"
            );
        }
    }
    let mut el = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    for face in 1..=6 {
        el = el.with_face_pressure(face, q);
    }
    let f = el.equivalent_nodal_loads(&ctx).unwrap();
    for c in 0..3 {
        let s: f64 = f.iter().skip(c).step_by(3).sum();
        assert!(s.abs() <= 1e-9 * q, "六面同压合力分量 {c} 应 0，实际 {s}");
    }
}

/// 模型级：立方体 x=1 面压力 → 支座反力 = `−q·A` 沿 x；均匀受拉 σxx = q。
#[test]
fn hex8_face_pressure_model_reactions_and_stress() {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    let mut el = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    el.set_face_pressure(6, 1.0e6).unwrap(); // ξ=+1 面，+x
    m.add_element(Box::new(el)).unwrap();
    // x=0 面全部固定；再约束必要的两点以消除刚体模态（不阻碍 Poisson 收缩）
    for n in [1u32, 4, 5, 8] {
        m.fix(n, &[0]).unwrap();
    }
    m.fix(1, &[1, 2]).unwrap();
    m.fix(2, &[2]).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let rx: f64 = r.reactions.iter().step_by(3).sum();
    let ry: f64 = r.reactions.iter().skip(1).step_by(3).sum();
    let rz: f64 = r.reactions.iter().skip(2).step_by(3).sum();
    assert_rel(rx, -1.0e6, 1e-12, "x 向反力合力");
    assert!(
        ry.abs() < 1e-6 && rz.abs() < 1e-6,
        "y/z 反力应≈0：{ry}, {rz}"
    );
    let s = m.solid_stresses(&r.displacements).unwrap();
    assert_rel(s[0].centroid.sigma[0], 1.0e6, 1e-9, "σxx");
    assert!(s[0].centroid.sigma[1].abs() < 1e-3, "σyy 应≈0");
    assert!(s[0].centroid.sigma[2].abs() < 1e-3, "σzz 应≈0");
    assert_rel(r.displacements[3], 1.0e6 / E, 1e-9, "u_x(x=1)");
}

/// `tet4` 4 个面：合力 `= q·A` 沿外法向（每结点 `q·A/3`）。
#[test]
fn tet4_face_pressure_resultants_point_outward() {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let u = vec![0.0f64; 12];
    let dofs: Vec<usize> = (0..12).collect();
    let ctx = cube_ctx(&coords, &u, &dofs);
    let q = 3.0e6;
    let faces = [
        (
            1usize,
            [1.0f64, 1.0, 1.0],
            3.0f64.sqrt() / 2.0,
            [1usize, 2, 3],
        ),
        (2, [-1.0f64, 0.0, 0.0], 0.5f64, [0, 3, 2]),
        (3, [0.0f64, -1.0, 0.0], 0.5f64, [0, 1, 3]),
        (4, [0.0f64, 0.0, -1.0], 0.5f64, [0, 2, 1]),
    ];
    for (face, n, area, nodes) in faces {
        let el = Tet4::new(1, [1, 2, 3, 4], E, NU).with_face_pressure(face, q);
        let f = el.equivalent_nodal_loads(&ctx).unwrap();
        let nrm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        for (c, &nc) in n.iter().enumerate() {
            let sum: f64 = f.iter().skip(c).step_by(3).sum();
            assert_rel(
                sum,
                q * area * nc / nrm,
                1e-12,
                &format!("tet4 面 {face} 合力 {c}"),
            );
        }
        for (i, p) in f.chunks(3).enumerate() {
            for c in 0..3 {
                let expect = if nodes.contains(&i) {
                    q * area * n[c] / nrm / 3.0
                } else {
                    0.0
                };
                assert!(
                    (p[c] - expect).abs() <= 1e-12 * q,
                    "tet4 面 {face} 结点 {i} 分量 {c}：{} vs {}",
                    p[c],
                    expect
                );
            }
        }
    }
    // 四个面同压（封闭表面自平衡）→ 合力为零（四面体没有平行面，
    // 因此不存在“相对两面抵消”的严格反对称工况）
    let mut all = Tet4::new(1, [1, 2, 3, 4], E, NU);
    for face in 1..=4 {
        all = all.with_face_pressure(face, q);
    }
    let f = all.equivalent_nodal_loads(&ctx).unwrap();
    for c in 0..3 {
        let sum: f64 = f.iter().skip(c).step_by(3).sum();
        assert!(
            sum.abs() <= 1e-9 * q,
            "tet4 四面同压合力 {c} 应 0，实际 {sum}"
        );
    }
}

/// 面编号 / 面压力入参的错误路径（显式，不静默）。
#[test]
fn face_pressure_errors_are_explicit() {
    let u = vec![0.0f64; 24];
    let dofs: Vec<usize> = (0..24).collect();
    let mut el = Hex8::new(3, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let err = el.set_face_pressure(0, 1.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("1..=6"), "{err}");
    let err = el.set_face_pressure(7, 1.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("hex8 3"), "应点名单元：{err}");
    let err = el.set_face_pressure(1, f64::NAN).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let mut tet = Tet4::new(4, [1, 2, 3, 4], E, NU);
    let err = tet.set_face_pressure(5, 1.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("1..=4"), "{err}");

    // 退化面：顶面（下标 4..8）4 个结点压成同一点 ⇒ 零面积
    let mut flat = CUBE.to_vec();
    for p in flat.iter_mut().skip(4) {
        *p = [0.5, 0.5, 0.5];
    }
    let el = Hex8::new(9, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(2, 1.0e6);
    let ctx_flat = cube_ctx(&flat, &u, &dofs);
    let err = el.equivalent_nodal_loads(&ctx_flat).unwrap_err();
    assert_eq!(err.code(), "DEGENERATE_ELEMENT");
    let msg = err.to_string();
    assert!(msg.contains("hex8 9") && msg.contains("面 2"), "{msg}");
    // q = 0 的退化面不报错
    let el0 = Hex8::new(9, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(2, 0.0);
    assert!(el0
        .equivalent_nodal_loads(&ctx_flat)
        .unwrap()
        .iter()
        .all(|v| *v == 0.0));
    // 不支持面压力的单元 → NOT_IMPLEMENTED
    let mut f = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 1e-4, 2e-4);
    let err = f.set_face_pressure(1, 1.0).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
}

/// `hex8_tl` 的面压力是**初始构形**上的死荷载（与 `hex8` 同一套外法向）。
#[test]
fn hex8_tl_face_pressure_is_dead_load() {
    let coords = CUBE.to_vec();
    let u = vec![0.0f64; 24];
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = cube_ctx(&coords, &u, &dofs);
    let q = 1.0e6;
    let tl = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(6, q);
    let lin = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(6, q);
    let f_tl = tl.equivalent_nodal_loads(&ctx).unwrap();
    let f_lin = lin.equivalent_nodal_loads(&ctx).unwrap();
    for a in 0..24 {
        assert_rel(f_tl[a], f_lin[a], 1e-12, &format!("TL/线性 面压分量 {a}"));
    }
    // 变形后仍是同一常数向量（死荷载）
    let mut u2 = vec![0.0f64; 24];
    for i in 0..8 {
        u2[3 * i] = 0.1 * i as f64;
        u2[3 * i + 2] = 0.05 * i as f64;
    }
    let f2 = tl
        .equivalent_nodal_loads(&cube_ctx(&coords, &u2, &dofs))
        .unwrap();
    for a in 0..24 {
        assert_rel(f2[a], f_tl[a], 1e-15, "死荷载不随变形改变");
    }
    // 面 6（下标 1,2,5,6）4 个结点压成同一点 ⇒ 零面积 → DEGENERATE_ELEMENT
    let mut flat = CUBE.to_vec();
    for &i in &[1usize, 2, 5, 6] {
        flat[i] = [0.5, 0.5, 0.5];
    }
    let el = Hex8TL::new(9, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_face_pressure(6, q);
    let err = el
        .equivalent_nodal_loads(&cube_ctx(&flat, &u, &dofs))
        .unwrap_err();
    assert_eq!(err.code(), "DEGENERATE_ELEMENT");
}

// ===========================================================================
// 3. 实体均匀温度
// ===========================================================================

/// 自由膨胀：位移线性 `ε0·x`，应力为零，无支座反力（2³ 单元 patch test）。
#[test]
fn hex8_thermal_free_expansion_is_stress_free() {
    let mut m = cube_model(2, 3, 0.0, false);
    let dt = 50.0;
    heat_all(&mut m, dt, ALPHA);
    // 只约束刚体位移：原点 3 向 + (0.5,0,0) 的 u_y/u_z + (0,0.5,0) 的 u_z
    // 正好消掉 6 个刚体模态（含绕 (1,1,0) 的转动），且都落在精确解的零位移上
    m.fix(node_at(&m, [0.0, 0.0, 0.0]), &[0, 1, 2]).unwrap();
    m.fix(node_at(&m, [0.5, 0.0, 0.0]), &[1, 2]).unwrap();
    m.fix(node_at(&m, [0.0, 0.5, 0.0]), &[2]).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let e0 = ALPHA * dt;
    for pos in 0..m.n_nodes() {
        let p = m.node(pos).xyz;
        for c in 0..3 {
            // 零分量用绝对容差（特征位移 e0·L，L = 1 m）
            let u = r.displacements[pos * 3 + c];
            assert!(
                (u - e0 * p[c]).abs() <= 1e-9 * e0,
                "自由膨胀 u_{c}(结点 {})：{u:.6e} vs {:.6e}",
                m.node(pos).id,
                e0 * p[c]
            );
        }
    }
    let rmax = r.reactions.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(rmax < 1e-6, "自由膨胀不应有反力：max|R| = {rmax:.3e}");
    let s = m.solid_stresses(&r.displacements).unwrap();
    let scale = E * e0;
    for es in &s {
        for p in &es.points {
            for (k, v) in p.sigma.iter().enumerate() {
                assert!(
                    v.abs() < 1e-9 * scale,
                    "自由膨胀 σ[{k}] = {v:.3e} 应≈0（参考 {scale:.3e}）"
                );
            }
        }
    }
    println!("自由膨胀：ε0 = α·Δt = {e0:.6e}，max|σ| ≈ 0，max|R| = {rmax:.1e} N");
}

/// 单轴约束：只固定 x 向 ⇒ `σxx = −E·α·Δt`，横向应力 ≈ 0（patch test 精确）。
#[test]
fn hex8_thermal_uniaxial_constraint_stress() {
    let mut m = cube_model(2, 3, 0.0, false);
    let dt = 40.0;
    heat_all(&mut m, dt, ALPHA);
    let e0 = ALPHA * dt;
    for pos in 0..m.n_nodes() {
        let p = m.node(pos).xyz;
        let id = m.node(pos).id;
        // x 向不可伸长：两个 x 面都固定 u_x（精确解 u_x ≡ 0）
        if p[0].abs() < 1e-12 || (p[0] - 1.0).abs() < 1e-12 {
            m.fix(id, &[0]).unwrap();
        }
        if p[1].abs() < 1e-12 {
            m.fix(id, &[1]).unwrap();
        }
        if p[2].abs() < 1e-12 {
            m.fix(id, &[2]).unwrap();
        }
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    for pos in 0..m.n_nodes() {
        let p = m.node(pos).xyz;
        assert!(r.displacements[pos * 3].abs() < 1e-12, "u_x 应恒为 0");
        assert_rel(
            r.displacements[pos * 3 + 1],
            (1.0 + NU) * e0 * p[1],
            1e-10,
            "u_y",
        );
        assert_rel(
            r.displacements[pos * 3 + 2],
            (1.0 + NU) * e0 * p[2],
            1e-10,
            "u_z",
        );
    }
    let s = m.solid_stresses(&r.displacements).unwrap();
    let sigma = -E * e0;
    for es in &s {
        for p in &es.points {
            assert_rel(p.sigma[0], sigma, 1e-9, "单轴约束 σxx");
            assert!(p.sigma[1].abs() < 1e-6 * sigma.abs(), "σyy 应≈0");
            assert!(p.sigma[2].abs() < 1e-6 * sigma.abs(), "σzz 应≈0");
        }
    }
    println!("单轴约束：σxx = {sigma:.6e} Pa（−E·α·Δt）");
}

/// 全约束：`σ = −D·ε0 ⇒ σxx = σyy = σzz = −E·α·Δt/(1−2ν)`（三向）。
#[test]
fn hex8_thermal_full_constraint_hydrostatic() {
    let mut m = cube_model(1, 3, 0.0, false);
    let dt = 25.0;
    heat_all(&mut m, dt, ALPHA);
    for pos in 0..m.n_nodes() {
        m.fix(m.node(pos).id, &[0, 1, 2]).unwrap();
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert!(r.displacements.iter().all(|&v| v == 0.0));
    let e0 = ALPHA * dt;
    let sigma = -E * e0 / (1.0 - 2.0 * NU);
    let s = m.solid_stresses(&r.displacements).unwrap();
    for p in &s[0].points {
        for (c, &s_val) in p.sigma.iter().enumerate().take(3) {
            assert_rel(s_val, sigma, 1e-9, &format!("全约束 σ{c}"));
        }
        for &s_val in p.sigma.iter().skip(3) {
            assert!(s_val.abs() < 1e-6 * sigma.abs(), "剪应力应≈0");
        }
    }
    let rx: f64 = (0..m.n_nodes())
        .filter(|&pos| (m.node(pos).xyz[0] - 1.0).abs() < 1e-12)
        .map(|pos| r.reactions[pos * 3])
        .sum();
    assert_rel(rx, sigma, 1e-9, "x=1 面反力合力 = σxx·A");
    println!("全约束：σ = {sigma:.6e} Pa（−E·α·Δt/(1−2ν)）");
}

/// `tet4` 的均匀温度：自由膨胀零应力 + 单轴约束 `σ = −E·α·Δt`。
#[test]
fn tet4_thermal_free_and_uniaxial() {
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let build = |fix_x: bool| {
        let mut m = Model::new(3);
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        m.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], E, NU)))
            .unwrap();
        heat_all(&mut m, 30.0, ALPHA);
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m.fix(3, &[2]).unwrap();
        if fix_x {
            m.fix(node_at(&m, [1.0, 0.0, 0.0]), &[0]).unwrap();
            m.fix(node_at(&m, [0.0, 1.0, 0.0]), &[0]).unwrap();
            m.fix(node_at(&m, [0.0, 0.0, 1.0]), &[0]).unwrap();
        }
        m
    };
    let e0 = ALPHA * 30.0;
    let m = build(false);
    let r = solve_linear(&m, &Loads::new()).unwrap();
    for pos in 0..m.n_nodes() {
        let p = m.node(pos).xyz;
        for c in 0..3 {
            assert_rel(
                r.displacements[pos * 3 + c],
                e0 * p[c],
                1e-10,
                &format!("tet4 自由膨胀 u_{c}"),
            );
        }
    }
    let s = m.solid_stresses(&r.displacements).unwrap();
    for v in s[0].points[0].sigma.iter() {
        assert!(v.abs() < 1e-9 * E * e0, "tet4 自由膨胀应力应≈0：{v}");
    }
    let m = build(true);
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let s = m.solid_stresses(&r.displacements).unwrap();
    assert_rel(s[0].points[0].sigma[0], -E * e0, 1e-9, "tet4 单轴 σxx");
    for &s_val in s[0].points[0].sigma.iter().take(3).skip(1) {
        assert!(s_val.abs() < 1e-6 * E * e0);
    }
}

/// 温度入参：非零梯度 → `INVALID_MODEL`（只支持均匀升温）；非有限 → `INVALID_MODEL`；
/// 温度 + 面压力共存时内力扣掉两份等效荷载。
#[test]
fn solid_temperature_rejects_gradient_and_nonfinite() {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    let err = m.set_element_temperature(1, 10.0, 5.0, ALPHA).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = err.to_string();
    assert!(msg.contains("hex8 1") && msg.contains("均匀"), "{msg}");
    let err = m
        .set_element_temperature(1, f64::INFINITY, 0.0, ALPHA)
        .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let err = m
        .set_element_temperature(1, 10.0, 0.0, f64::NAN)
        .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");

    m.set_element_temperature(1, 10.0, 0.0, ALPHA).unwrap();
    m.set_element_face_pressure(1, 6, 1.0e6).unwrap();
    let u = vec![0.0f64; 24];
    let coords = CUBE.to_vec();
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = cube_ctx(&coords, &u, &dofs);
    let el = &m.elements[0];
    let f_eq = el.equivalent_nodal_loads(&ctx).unwrap();
    let (_, f_int) = el.tangent(&ctx).unwrap();
    for a in 0..24 {
        assert_rel(f_int[a], -f_eq[a], 1e-12, "面压+温度的内力");
    }
    assert!(f_eq.iter().any(|v| *v > 0.0), "等效荷载应非零");
    // `hex8_tl` 不支持温度 → NOT_IMPLEMENTED
    let mut tl = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        tl.add_node(i as u32 + 1, *p).unwrap();
    }
    tl.add_element(Box::new(Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    let err = tl.set_element_temperature(1, 10.0, 0.0, ALPHA).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
}

// ===========================================================================
// 4. 刚性连接（MPC）
// ===========================================================================

/// 连续梁（两段 Frame3D 共用中结点）。
fn continuous_beam(l: f64) -> (Model, Vec<u32>) {
    let (a, iy, iz, j) = (0.01, 1.0e-4, 1.0e-4, 2.0e-4);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l * 0.5, 0.0, 0.0]).unwrap();
    m.add_node(3, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame3D::new(1, [1, 2], E, NU, a, iy, iz, j)))
        .unwrap();
    m.add_element(Box::new(Frame3D::new(2, [2, 3], E, NU, a, iy, iz, j)))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    (m, vec![1, 2, 3])
}

/// 同几何，但中结点拆成两个重合结点（2 与 3），用 `add_rigid_link` 刚接。
fn split_beam(l: f64) -> (Model, Vec<u32>) {
    let (a, iy, iz, j) = (0.01, 1.0e-4, 1.0e-4, 2.0e-4);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l * 0.5, 0.0, 0.0]).unwrap();
    m.add_node(3, [l * 0.5, 0.0, 0.0]).unwrap();
    m.add_node(4, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame3D::new(1, [1, 2], E, NU, a, iy, iz, j)))
        .unwrap();
    m.add_element(Box::new(Frame3D::new(2, [3, 4], E, NU, a, iy, iz, j)))
        .unwrap();
    m.add_rigid_link(2, 3).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    (m, vec![1, 2, 4])
}

/// 两段框架由 `add_rigid_link` 连成**刚接悬臂**：位移/反力/端力与整根连续梁一致
/// （弯矩可传 ⇒ 不是铰接）。
#[test]
fn rigid_link_two_frames_equal_continuous_beam() {
    let l = 10.0;
    let p = 1.0e5;
    let a = 0.01;
    let iz = 1.0e-4;
    let solve = |m: &Model, tip: u32| {
        let mut loads = Loads::new();
        loads.insert((tip, 2), -p);
        solve_linear(m, &loads).unwrap()
    };
    let (m_cont, ids_cont) = continuous_beam(l);
    let (m_split, ids_split) = split_beam(l);
    let r_cont = solve(&m_cont, ids_cont[2]);
    let r_split = solve(&m_split, ids_split[2]);
    let pairs = [
        (ids_cont[0], ids_split[0]),
        (ids_cont[1], ids_split[1]),
        (ids_cont[2], ids_split[2]),
    ];
    for (nc, ns) in pairs {
        let pc = m_cont.node_pos(nc).unwrap();
        let ps = m_split.node_pos(ns).unwrap();
        for c in 0..6 {
            assert_rel(
                r_split.displacements[ps * 6 + c],
                r_cont.displacements[pc * 6 + c],
                1e-12,
                &format!("结点 {nc} 分量 {c}"),
            );
        }
    }
    let sum_cont: f64 = r_cont.reactions.iter().sum();
    let sum_split: f64 = r_split.reactions.iter().sum();
    assert_rel(sum_split, sum_cont, 1e-9, "反力总和");
    let f1c = &r_cont.element_forces[0].local;
    let f1s = &r_split.element_forces[0].local;
    let scale = f1c.iter().fold(0.0f64, |x, v| x.max(v.abs()));
    for k in 0..12 {
        assert!(
            (f1s[k] - f1c[k]).abs() <= 1e-9 * scale,
            "单元 1 端力分量 {k}：{} vs {}",
            f1s[k],
            f1c[k]
        );
    }
    let slave_pos = m_split.node_pos(3).unwrap();
    let mpc_moment: f64 = (3..6)
        .map(|c| r_split.mpc_forces[slave_pos * 6 + c].abs())
        .sum();
    assert!(mpc_moment > 1.0, "刚接应传递弯矩，MPC 力矩 {mpc_moment}");
    let tip_free = m_split.node_pos(ids_split[2]).unwrap();
    let w = -r_split.displacements[tip_free * 6 + 2];
    let e_b = p * l.powi(3) / (3.0 * E * iz);
    let e_s = p * l / (E / (2.0 * (1.0 + NU)) * 5.0 / 6.0 * a);
    assert_rel(w, e_b + e_s, 0.05, "刚接悬臂端部位移（梁理论 + 剪切）");
    println!(
        "刚接悬臂：w = {w:.6e} m（梁理论 {:.6e} m），MPC 弯矩 {mpc_moment:.3e} N·m",
        e_b + e_s
    );
}

/// `add_rigid_link` 的错误路径：全 fail-closed 且**原子回滚**（不留半条约束）。
#[test]
fn rigid_link_errors_are_explicit_and_atomic() {
    let (mut m, _) = continuous_beam(10.0);
    let err = m.add_rigid_link(2, 2).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert_eq!(m.mpcs.len(), 0);
    let mut m3 = Model::new(3);
    m3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m3.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    let err = m3.add_rigid_link(1, 2).unwrap_err();
    assert_eq!(err.code(), "DIMENSION_MISMATCH");
    let err = m.add_rigid_link(2, 99).unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_NODE");
    let mut m_fixed = Model::new(6);
    m_fixed.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_fixed.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    m_fixed.fix(2, &[4]).unwrap();
    let err = m_fixed.add_rigid_link(1, 2).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = err.to_string();
    assert!(msg.contains("节点 2") && msg.contains("分量 4"), "{msg}");
    assert_eq!(m_fixed.mpcs.len(), 0, "失败的刚接必须原子回滚");
    let mut cyc = Model::new(6);
    cyc.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    cyc.add_node(2, [0.0, 0.0, 0.0]).unwrap();
    cyc.add_rigid_link(1, 2).unwrap();
    assert_eq!(cyc.mpcs.len(), 6);
    let err = cyc.add_rigid_link(2, 1).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("成环"), "{err}");
    assert_eq!(cyc.mpcs.len(), 6, "成环失败不得改动既有约束");
}

// ===========================================================================
// 5. 分析路径门禁 / 弧长接线
// ===========================================================================

/// `hex8_tl` 允许非线性静力 / 弧长法；模态/屈曲/P-Δ/时程/施工阶段显式拒绝。
/// 线性 `hex8` 进入非线性仍拒绝（消息点名 `hex8_tl`）。
#[test]
fn solid_analysis_gates_p52() {
    let mut tl = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        tl.add_node(i as u32 + 1, *p).unwrap();
    }
    tl.add_element(Box::new(Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for n in 1..=4u32 {
        tl.fix(n, &[0, 1, 2]).unwrap();
    }
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), 2.5e5);
    }
    let r = solve_static_nonlinear(&tl, &loads, &NonlinearOptions::default()).unwrap();
    assert!(r.converged);
    // 与同工况**线性** hex8 对比（小应变：u = 4.55e-6，几何修正 ~1e-11）
    let mut lin_ref = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        lin_ref.add_node(i as u32 + 1, *p).unwrap();
    }
    lin_ref
        .add_element(Box::new(Hex8::new(2, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for n in 1..=4u32 {
        lin_ref.fix(n, &[0, 1, 2]).unwrap();
    }
    let rl = solve_linear(&lin_ref, &loads).unwrap();
    assert_rel(
        r.displacements[14],
        rl.displacements[14],
        1e-5,
        "TL/线性 u_z",
    );

    let check = |e: fem_core::FemError, what: &str| {
        assert_eq!(e.code(), "NOT_IMPLEMENTED", "{what}");
        let msg = e.to_string();
        assert!(
            msg.contains("hex8_tl") && msg.contains("单元 1"),
            "{what}：{msg}"
        );
    };
    let empty = Loads::new();
    check(
        solve_modal(&tl, &ModalOptions::default()).unwrap_err(),
        "模态",
    );
    check(
        solve_buckling(&tl, &loads, &BucklingOptions::default()).unwrap_err(),
        "屈曲",
    );
    check(
        solve_p_delta(&tl, &loads, &PDeltaOptions::default()).unwrap_err(),
        "P-Δ",
    );
    let patterns = [LoadPattern {
        node: 8,
        comp: 2,
        series: TimeSeries::Constant(1.0),
    }];
    check(
        solve_transient(&tl, &patterns, &TransientOptions::default()).unwrap_err(),
        "时程",
    );
    let stages = [StagedNonlinearStage {
        model: &tl,
        loads: &empty,
        gravity: 0.0,
    }];
    check(
        solve_staged_nonlinear(&stages, &StagedNonlinearOptions::default()).unwrap_err(),
        "施工阶段",
    );

    // 线性 hex8 进入非线性 / 弧长：仍拒绝，消息点名 hex8_tl 替代方案
    let mut lin = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        lin.add_node(i as u32 + 1, *p).unwrap();
    }
    lin.add_element(Box::new(Hex8::new(7, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for n in 1..=4u32 {
        lin.fix(n, &[0, 1, 2]).unwrap();
    }
    let nl_err = solve_static_nonlinear(&lin, &empty, &NonlinearOptions::default()).unwrap_err();
    let arc_err = solve_arc_length(&lin, &empty, &ArcLengthOptions::default()).unwrap_err();
    for err in [nl_err, arc_err] {
        assert_eq!(err.code(), "NOT_IMPLEMENTED");
        let msg = err.to_string();
        assert!(msg.contains("单元 7") && msg.contains("hex8_tl"), "{msg}");
    }
    assert!(solve_linear(&lin, &empty).is_ok());
}

/// 弧长法与非线性静力一致：在 λ = 1 处给出同一构形（同一网格）。
#[test]
fn hex8_tl_arc_length_matches_nonlinear_at_lambda_one() {
    let l = 10.0;
    let ei = E / 12.0;
    let p = ei / (l * l); // PL²/EI = 1
    let (m, tip) = cantilever_beam(l, 8, 1, 2, true, 0.0);
    let mut loads = Loads::new();
    for &n in &tip {
        loads.insert((n, 2), -p / tip.len() as f64);
    }
    let nl = solve_static_nonlinear(
        &m,
        &loads,
        &NonlinearOptions {
            max_iter: 20,
            load_steps: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(nl.converged);
    let arc = solve_arc_length(
        &m,
        &loads,
        &ArcLengthOptions {
            max_steps: 30,
            max_iter: 20,
            tol: 1e-9,
            psi: 0.25,
            adaptive: true,
        },
    )
    .unwrap();
    assert!(arc.converged, "弧长法应跟踪完 30 步");
    let lam: Vec<f64> = arc.path.iter().map(|p| p.load_factor).collect();
    assert!(lam.iter().any(|&v| v >= 1.0), "路径应越过 λ = 1：{lam:?}");
    let (i1, i2) = lam
        .windows(2)
        .position(|w| w[0] <= 1.0 && w[1] >= 1.0)
        .map(|i| (i, i + 1))
        .expect("λ = 1 应在路径上");
    let t = (1.0 - lam[i1]) / (lam[i2] - lam[i1]);
    let n_dofs = m.n_dofs();
    let mut u = vec![0.0f64; n_dofs];
    for d in 0..n_dofs {
        u[d] = arc.path[i1].displacements[d]
            + t * (arc.path[i2].displacements[d] - arc.path[i1].displacements[d]);
    }
    let (w_arc, _) = tip_deflection(&m, &tip, &u);
    let (w_nl, _) = tip_deflection(&m, &tip, &nl.displacements);
    assert_rel(
        w_arc,
        w_nl,
        1e-2,
        "弧长法 λ=1 端部位移 vs 非线性静力（路径插值）",
    );
    println!(
        "弧长法：{} 步，λ=1 处 w = {w_arc:.6e} m（非线性静力 {w_nl:.6e} m）",
        arc.steps
    );
}

// ===========================================================================
// 工具：悬臂梁网格 + elastica 参考解
// ===========================================================================

/// 悬臂梁网格（沿 x；截面 1（y）×1（z），`ny/nz` 为截面单元数）。
/// 返回 `(模型, 端面结点号)`；根部 `x = 0` 面全固定。
fn cantilever_beam(
    l: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    tl: bool,
    density: f64,
) -> (Model, Vec<u32>) {
    let mut m = Model::new(3);
    let nid = |i: usize, j: usize, k: usize| -> u32 {
        (1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k) as u32
    };
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=nz {
                m.add_node(
                    nid(i, j, k),
                    [
                        l * i as f64 / nx as f64,
                        j as f64 / ny as f64,
                        k as f64 / nz as f64,
                    ],
                )
                .unwrap();
            }
        }
    }
    let mut eid = 1u32;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let nodes = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                let el: Box<dyn Element> = if tl {
                    Box::new(Hex8TL::new(eid, nodes, E, NU).with_density(density))
                } else {
                    Box::new(Hex8::new(eid, nodes, E, NU).with_density(density))
                };
                m.add_element(el).unwrap();
                eid += 1;
            }
        }
    }
    let mut tip = Vec::new();
    for j in 0..=ny {
        for k in 0..=nz {
            tip.push(nid(nx, j, k));
            m.fix(nid(0, j, k), &[0, 1, 2]).unwrap();
        }
    }
    (m, tip)
}

/// 端面平均竖向位移（向下为正）与水平缩短。
fn tip_deflection(m: &Model, tip: &[u32], u: &[f64]) -> (f64, f64) {
    let mut wz = 0.0;
    let mut ux = 0.0;
    for &n in tip {
        let pos = m.node_pos(n).unwrap();
        wz += -u[pos * 3 + 2];
        ux += -u[pos * 3];
    }
    (wz / tip.len() as f64, ux / tip.len() as f64)
}

/// 悬臂梁大挠度（elastica）参考解：端部横向**死荷载** `p`（沿 +z），无轴向力。
///
/// 返回 `(端部竖向位移 w, 水平缩短 u, 端部转角 θ)`（`w`、`u` 为正）。
///
/// 方程（`s` 弧长、`θ` 切线角、`M` 弯矩，`EI = const`）：
///
/// ```text
///   θ' = M/EI，  M' = −P·cosθ，  x' = cosθ，  z' = sinθ
///   边界：θ(0) = 0，M(L) = 0
/// ```
///
/// 无量纲化 `S = s/L`、`m = M/(P·L)`：`dθ/dS = k·m`、`dm/dS = −cosθ`，
/// `k = P·L²/(EI)`；未知 `m(0)` 用二分法求 `m(1) = 0`（RK4 积分 2000 步）。
fn elastica_cantilever(l: f64, ei: f64, p: f64) -> (f64, f64, f64) {
    let k = p * l * l / ei;
    let shoot = |m0: f64| -> (f64, f64, f64, f64) {
        let n = 2000;
        let h = 1.0 / n as f64;
        let (mut th, mut mm, mut x, mut z) = (0.0f64, m0, 0.0f64, 0.0f64);
        let f = |th: f64, mm: f64| -> [f64; 4] { [k * mm, -th.cos(), th.cos(), th.sin()] };
        for _ in 0..n {
            let k1 = f(th, mm);
            let k2 = f(th + 0.5 * h * k1[0], mm + 0.5 * h * k1[1]);
            let k3 = f(th + 0.5 * h * k2[0], mm + 0.5 * h * k2[1]);
            let k4 = f(th + h * k3[0], mm + h * k3[1]);
            th += h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
            mm += h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
            x += h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
            z += h / 6.0 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]);
        }
        (mm, th, x * l, z * l)
    };
    // m(1) 随 m(0) 单调递增 ⇒ 二分
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid).0 > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let (_, th, x, z) = shoot(0.5 * (lo + hi));
    (z, l - x, th)
}
