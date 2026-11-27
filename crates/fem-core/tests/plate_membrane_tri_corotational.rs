//! **P4.2b 共旋三角板 / 三角膜（几何非线性）验收**
//!
//! 覆盖：
//! 1. 共旋三角板/膜：大角度刚体转动零内力（含 143°）；
//! 2. 共旋三角板：悬臂板条大挠度 vs 线性解（显著更刚）+ 4/8/16 网格单调收敛；
//! 3. 共旋三角板：**倾斜/竖直**悬臂（自动结点局部基）与水平参照局部一致；
//! 4. 共旋三角膜：面内拉伸 `σ ≈ E·ε`、反力正确；
//! 5. 弧长法接入；
//! 6. 门禁：共旋三角板/膜在模态/屈曲/P-Δ/时程/施工阶段显式拒绝；线性 plate3 在
//!    非线性/弧长仍拒绝；共旋版温度 `NOT_IMPLEMENTED`；
//! 7. 零构形切线 ≈ 线性 `plate3`（小位移极限）、等效节点荷载与线性一致。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::plate_membrane::Plate3;
use fem_core::element::plate_membrane_corotational::{Membrane3Corotational, Plate3Corotational};
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{solve_transient, TransientOptions};

type Mat = [[f64; 3]; 3];

fn mat_vec(m: &Mat, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn transpose(m: &Mat) -> Mat {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn rotation(axis: [f64; 3], angle: f64) -> Mat {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / l, axis[1] / l, axis[2] / l);
    let (c, s) = (angle.cos(), angle.sin());
    let v = 1.0 - c;
    [
        [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
        [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
        [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
    ]
}

fn rot_vector_of(m: &Mat) -> [f64; 3] {
    let theta = (((m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0)).acos();
    if theta.abs() < 1e-12 {
        return [0.0; 3];
    }
    let k = 0.5 / theta.sin();
    [
        k * (m[2][1] - m[1][2]) * theta,
        k * (m[0][2] - m[2][0]) * theta,
        k * (m[1][0] - m[0][1]) * theta,
    ]
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, &x| a.max(x.abs()))
}

/// 三角板条网格（`nx` 段 × 1 个单元宽，每段 2 个三角形，XY 平面，法向 +Z）。
///
/// `membrane = true` 时用 [`Membrane3Corotational`]，否则 [`Plate3Corotational`]。
/// 节点按 id 升序添加 ⇒ `pos = id − 1`；单元 id = `2i + 1/2`。
#[allow(clippy::too_many_arguments)]
fn tri_strip(
    nx: usize,
    l: f64,
    b: f64,
    t: f64,
    e: f64,
    nu: f64,
    density: f64,
    pressure: Option<f64>,
    membrane: bool,
    rot: Option<&Mat>,
) -> Model {
    let mut model = Model::new(6);
    for nid in 1..=(2 * (nx + 1)) {
        let (i, j) = ((nid - 1) % (nx + 1), (nid - 1) / (nx + 1));
        let p = [i as f64 * l / nx as f64, j as f64 * b, 0.0];
        let p = match rot {
            Some(m) => mat_vec(&transpose(m), p),
            None => p,
        };
        model.add_node(nid as u32, p).unwrap();
    }
    for i in 0..nx {
        let n1 = (i + 1) as u32;
        let n2 = (i + 2) as u32;
        let n3 = (nx + 1 + i + 2) as u32;
        let n4 = (nx + 1 + i + 1) as u32;
        for (eid, nodes) in [
            (2 * i as u32 + 1, [n1, n2, n3]),
            (2 * i as u32 + 2, [n1, n3, n4]),
        ] {
            let el: Box<dyn Element> = if membrane {
                let mut el = Membrane3Corotational::new(eid, nodes, e, nu, t);
                if let Some(q) = pressure {
                    el = el.with_membrane_load(q, 0.0);
                }
                Box::new(el)
            } else {
                let mut el = Plate3Corotational::new(eid, nodes, e, nu, t).with_density(density);
                if let Some(q) = pressure {
                    el = el.with_pressure(q);
                }
                Box::new(el)
            };
            model.add_element(el).unwrap();
        }
    }
    model
}

/// 板条根（x = 0 的两个节点）全固定（6 分量，零约束在基变换下不变）。
fn fix_root(model: &mut Model, nx: usize) {
    for j in 0..=1 {
        model
            .fix((j * (nx + 1) + 1) as u32, &[0, 1, 2, 3, 4, 5])
            .unwrap();
    }
}

/// 末段集中力悬臂三角板条（线性/共旋共用；`Plate3` = 线性、`Plate3Corotational` = 共旋）。
///
/// `corot = true` 时用共旋单元；返回 `(模型, 荷载)`。末段每个节点分担 `P/(ny+1)`。
fn tri_strip_point_load(
    nx: usize,
    ny: usize,
    l: f64,
    b: f64,
    t: f64,
    p: f64,
    corot: bool,
) -> (Model, Loads) {
    let mut model = Model::new(6);
    let mut loads = Loads::new();
    let id = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / nx as f64, j as f64 * b / ny as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            for nodes in [[n1, n2, n3], [n1, n3, n4]] {
                eid += 1;
                let el: Box<dyn Element> = if corot {
                    Box::new(Plate3Corotational::new(eid, nodes, 200e9, 0.3, t))
                } else {
                    Box::new(Plate3::new(eid, nodes, 200e9, 0.3, t))
                };
                model.add_element(el).unwrap();
            }
        }
    }
    for j in 0..=ny {
        model.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
        *loads.entry((id(nx, j), 2)).or_insert(0.0) -= p / (ny as f64 + 1.0);
    }
    (model, loads)
}

fn nl_opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        max_iter: 50,
        ..NonlinearOptions::default()
    }
}

fn tip_normal_disp(r: &fem_core::nonlinear::NonlinearResult, nx: usize, rot: Option<&Mat>) -> f64 {
    let node = 2 * nx + 1; // id = 2(nx+1)，pos = id − 1
    let u = [
        r.displacements[node * 6],
        r.displacements[node * 6 + 1],
        r.displacements[node * 6 + 2],
    ];
    match rot {
        None => u[2],
        Some(m) => u[0] * m[2][0] + u[1] * m[2][1] + u[2] * m[2][2],
    }
}

// ======================================================================
// 1. 刚体转动零内力（单元级，大角度）
// ======================================================================

#[test]
fn tri_corotational_rigid_rotation_has_zero_force() {
    let coords0: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let dofs: Vec<usize> = (0..18).collect();
    for behavior in ["plate", "membrane"] {
        let el: Box<dyn Element> = if behavior == "plate" {
            Box::new(Plate3Corotational::new(1, [1, 2, 3], 200e9, 0.3, 0.1))
        } else {
            Box::new(Membrane3Corotational::new(1, [1, 2, 3], 200e9, 0.3, 0.1))
        };
        for (axis, angle) in [
            ([1.0, 0.0, 0.0], 0.3),
            ([0.0, 1.0, 0.0], -0.5),
            ([1.0, 1.0, 1.0], 0.7),
            ([0.3, -0.8, 0.5], 2.5), // 大转动（143°）
        ] {
            let q = rotation(axis, angle);
            let rv = rot_vector_of(&q);
            let centroid = [
                coords0.iter().map(|p| p[0]).sum::<f64>() / 3.0,
                coords0.iter().map(|p| p[1]).sum::<f64>() / 3.0,
                coords0.iter().map(|p| p[2]).sum::<f64>() / 3.0,
            ];
            let mut u = vec![0.0f64; 18];
            for i in 0..3 {
                let d = [
                    coords0[i][0] - centroid[0],
                    coords0[i][1] - centroid[1],
                    coords0[i][2] - centroid[2],
                ];
                let qd = mat_vec(&q, d);
                for k in 0..3 {
                    u[6 * i + k] = centroid[k] + qd[k] - coords0[i][k];
                    u[6 * i + 3 + k] = rv[k];
                }
            }
            let ctx = ElemCtx {
                coords: &coords0,
                u: &u,
                dof_index: &dofs,
            };
            let (k, f) = el.tangent(&ctx).unwrap();
            let scale = max_abs(&k);
            let fmax = max_abs(&f);
            let unorm = max_abs(&u);
            assert!(
                fmax <= 1e-9 * scale * unorm.max(1.0),
                "{behavior} 刚体转动（轴 {axis:?}，角 {angle:.3} rad）出现内力 {fmax:.3e}\
                 （K 量级 {scale:.3e}）"
            );
        }
    }
    println!("[tri-corot] 刚体转动零内力：plate/membrane × 4 个任意轴/角（含 143°）");
}

// ======================================================================
// 2. 悬臂板条大挠度 + 网格收敛
// ======================================================================

#[test]
fn tri_corotational_plate_cantilever_large_deflection() {
    // 1) 均布压力：共旋解与线性解显著不同（几何非线性）
    let (l, b, t) = (10.0, 1.0, 0.2);
    let q = 2.0e5;
    let nx = 8usize;
    let mut model = tri_strip(nx, l, b, t, 200e9, 0.3, 0.0, Some(-q), false, None);
    fix_root(&mut model, nx);
    let rl = solve_linear(&model, &Loads::new()).unwrap();
    let w_lin = rl.displacements[(2 * nx + 1) * 6 + 2];
    let r = solve_static_nonlinear(&model, &Loads::new(), &nl_opts(4)).unwrap();
    assert!(r.converged, "均布压力非线性未收敛");
    let w_nl = tip_normal_disp(&r, nx, None);
    assert!(
        (w_nl - w_lin).abs() / w_lin.abs() > 0.02,
        "大挠度下共旋解应与线性解显著不同：linear {w_lin:.6e}, nonlinear {w_nl:.6e}"
    );
    println!(
        "[tri-corot] cantilever 均布压力 nx={nx}: linear w = {w_lin:.6e}, corotational w = {w_nl:.6e}, \
         ratio = {:.4}",
        w_nl / w_lin
    );

    // 2) 末段集中力：4/8/16 分段网格**单调收敛**（|w8−w4| > |w16−w8|）
    let p = 2.0e5;
    let mut seq = Vec::new();
    for nx in [4usize, 8, 16] {
        let (m, loads) = tri_strip_point_load(nx, 1, l, b, t, p, true);
        let r = solve_static_nonlinear(&m, &loads, &nl_opts(4)).unwrap();
        assert!(r.converged, "集中力 nx={nx} 非线性未收敛");
        let w = r.displacements[(1 * (nx + 1) + nx) * 6 + 2];
        seq.push((nx, w));
        println!("[tri-corot] cantilever 集中力 nx={nx:2}: w = {w:.9e}");
    }
    let d48 = (seq[1].1 - seq[0].1).abs();
    let d816 = (seq[2].1 - seq[1].1).abs();
    assert!(
        d816 < d48 && d816 < 0.75 * d48,
        "网格加密应单调收敛：|w8−w4| = {d48:.3e}，|w16−w8| = {d816:.3e}"
    );
    println!("[tri-corot] cantilever 收敛：|w8-w4| = {d48:.3e}, |w16-w8| = {d816:.3e}");
}

// ======================================================================
// 3. 倾斜/竖直共旋悬臂板：自动局部基下与水平参照一致
// ======================================================================

#[test]
fn tri_corotational_plate_inclined_matches_horizontal_reference() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let q = 2.0e5;
    let nx = 8usize;
    let mut h = tri_strip(nx, l, b, t, e, nu, 0.0, Some(-q), false, None);
    fix_root(&mut h, nx);
    let rh = solve_static_nonlinear(&h, &Loads::new(), &nl_opts(4)).unwrap();
    let w_h = tip_normal_disp(&rh, nx, None);

    for (label, rot) in [
        ("inclined(1,1,1)", rotation([1.0, 1.0, 1.0], 0.6)),
        (
            "vertical(+X)",
            rotation([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2),
        ),
    ] {
        let mut inc = tri_strip(nx, l, b, t, e, nu, 0.0, Some(-q), false, Some(&rot));
        fix_root(&mut inc, nx);
        let ri = solve_static_nonlinear(&inc, &Loads::new(), &nl_opts(4)).unwrap();
        let w_i = tip_normal_disp(&ri, nx, Some(&rot));
        assert_rel(w_i, w_h, 1e-7, &format!("{label} 共旋三角板 tip 法向挠度"));
        let node = 2 * nx + 1;
        let ug = [
            ri.displacements[node * 6],
            ri.displacements[node * 6 + 1],
            ri.displacements[node * 6 + 2],
        ];
        let mut in_plane = 0.0f64;
        for k in 0..2 {
            in_plane =
                in_plane.max((ug[0] * rot[k][0] + ug[1] * rot[k][1] + ug[2] * rot[k][2]).abs());
        }
        assert!(
            in_plane <= 1e-6 * w_h.abs(),
            "{label} tip 面内位移应≈0，实际 {in_plane:.3e}"
        );
        println!("[tri-corot] {label}: w_local = {w_i:.6e}，水平参照 = {w_h:.6e}");
    }
}

// ======================================================================
// 4. 共旋三角膜面内拉伸
// ======================================================================

#[test]
fn tri_corotational_membrane_tension() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.1, 200e9, 0.3);
    let nx = 8usize;
    let stretch = 0.02;
    let mut model = tri_strip(nx, l, b, t, e, nu, 0.0, None, true, None);
    for j in 0..=1 {
        model.fix((j * (nx + 1) + 1) as u32, &[0, 1]).unwrap();
    }
    for j in 0..=1 {
        model
            .prescribe((j * (nx + 1) + nx + 1) as u32, 0, stretch * l)
            .unwrap();
    }
    let opts = NonlinearOptions {
        load_steps: 5,
        max_iter: 50,
        ..NonlinearOptions::default()
    };
    let r = solve_static_nonlinear(&model, &Loads::new(), &opts).unwrap();
    assert!(r.converged);
    let mut fx = 0.0f64;
    for j in 0..=1 {
        let node = j * (nx + 1) + 1;
        fx += r.reactions[(node - 1) * 6];
    }
    let sigma = fx.abs() / (t * b);
    assert_rel(sigma, e * stretch, 2e-2, "共旋三角膜拉伸 σ = E·ε");
    println!(
        "[tri-corot] membrane tension: ε = {stretch:.3}, σ = {sigma:.6e} Pa，E·ε = {:.6e} Pa",
        e * stretch
    );
}

// ======================================================================
// 5. 弧长法
// ======================================================================

#[test]
fn tri_corotational_plate_arc_length_runs() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let nx = 8usize;
    let mut model = tri_strip(nx, l, b, t, e, nu, 0.0, Some(-5.0e4), false, None);
    fix_root(&mut model, nx);
    let opts = ArcLengthOptions {
        psi: 0.2,
        max_steps: 8,
        ..ArcLengthOptions::default()
    };
    let r = solve_arc_length(&model, &Loads::new(), &opts).unwrap();
    assert!(r.path.len() >= 2, "弧长法应至少走一步");
    let tip = &r.path.last().unwrap().displacements;
    assert!(
        tip[(2 * nx + 1) * 6 + 2].abs() > 0.0,
        "弧长路径 tip 法向位移应非零"
    );
    println!(
        "[tri-corot] arc-length: {} points, final λ = {:.4}",
        r.path.len(),
        r.path.last().unwrap().load_factor
    );
}

// ======================================================================
// 6. 门禁 / 温度 / 小位移极限
// ======================================================================

#[test]
fn tri_corotational_gates_and_small_displacement_limit() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let mut model = tri_strip(2, l, b, t, e, nu, 7850.0, None, false, None);
    fix_root(&mut model, 2);
    let loads = Loads::new();

    let err = solve_modal(&model, &ModalOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("共旋"), "应点名共旋：{err}");
    for err in [
        solve_buckling(&model, &loads, &BucklingOptions::default()).unwrap_err(),
        solve_p_delta(&model, &loads, &PDeltaOptions::default()).unwrap_err(),
        solve_transient(&model, &[], &TransientOptions::default()).unwrap_err(),
    ] {
        assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    }
    let stage = fem_core::StagedNonlinearStage {
        model: &model,
        loads: &loads,
        gravity: 0.0,
    };
    let sopts = fem_core::StagedNonlinearOptions {
        max_iter: 10,
        tolerance: 1e-6,
        substeps: 1,
    };
    let err = fem_core::solve_staged_nonlinear(&[stage], &sopts).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");

    // 温度：共旋三角板/膜显式 NOT_IMPLEMENTED
    let mut p = Plate3Corotational::new(1, [1, 2, 3], e, nu, t);
    assert_eq!(
        p.set_thermal_expansion(1.2e-5).unwrap_err().code(),
        "NOT_IMPLEMENTED"
    );
    assert_eq!(
        p.set_temperature(10.0, 0.0).unwrap_err().code(),
        "NOT_IMPLEMENTED"
    );
    let mut m = Membrane3Corotational::new(1, [1, 2, 3], e, nu, t);
    assert_eq!(
        m.set_temperature(10.0, 0.0).unwrap_err().code(),
        "NOT_IMPLEMENTED"
    );
    // 共旋纯板不接受面内牵引（与线性 plate3 同口径）
    assert_eq!(
        p.set_membrane_load(1.0, 0.0).unwrap_err().code(),
        "INVALID_MODEL"
    );

    // 线性 plate3 在非线性路径仍拒绝（消息点名线性）
    let (lin, lin_loads) = tri_strip_point_load(2, 1, l, b, t, 1.0e4, false);
    let err = solve_static_nonlinear(&lin, &lin_loads, &nl_opts(2)).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("线性"), "{err}");

    // 小位移极限：零构形切线 ≈ 线性 plate3 切线（相对 1e-6）；
    // 等效节点荷载与线性 plate3 一致（1e-14）
    let coords: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let dofs: Vec<usize> = (0..18).collect();
    let u0 = [0.0f64; 18];
    let ctx = ElemCtx {
        coords: &coords,
        u: &u0,
        dof_index: &dofs,
    };
    let lin_el = Plate3::new(1, [1, 2, 3], e, nu, t).with_pressure(-1000.0);
    let co_el = Plate3Corotational::new(1, [1, 2, 3], e, nu, t).with_pressure(-1000.0);
    let (kl, _) = lin_el.tangent(&ctx).unwrap();
    let (kc, _) = co_el.tangent(&ctx).unwrap();
    let ks = max_abs(&kl);
    let mut worst = 0.0f64;
    for a in 0..18 * 18 {
        worst = worst.max((kc[a] - kl[a]).abs());
    }
    assert!(
        worst / ks < 1e-6,
        "零构形切线 vs 线性 plate3 相对差 {:.3e}",
        worst / ks
    );
    let fl = lin_el.equivalent_nodal_loads(&ctx).unwrap();
    let fc = co_el.equivalent_nodal_loads(&ctx).unwrap();
    let fs = max_abs(&fl);
    let mut dfeq = 0.0f64;
    for a in 0..18 {
        dfeq = dfeq.max((fl[a] - fc[a]).abs());
    }
    assert!(
        dfeq / fs < 1e-14,
        "等效节点荷载 vs 线性 plate3 相对差 {:.3e}",
        dfeq / fs
    );
    println!(
        "[tri-corot] 小位移极限：K 相对差 {:.3e}，f_eq 相对差 {:.3e}，门禁与温度：OK",
        worst / ks,
        dfeq / fs
    );
}
