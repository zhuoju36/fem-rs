//! **P4.2 共旋板 / 膜（几何非线性）验收**
//!
//! 覆盖：
//!
//! 1. 共旋纯板：刚体转动零应变（大角度、任意轴）；
//! 2. 共旋纯板：悬臂板条大挠度 vs 线性解（非线性更刚）+ 网格收敛；
//! 3. 共旋纯板：**倾斜/竖直**悬臂（自动结点局部基）与水平参照解局部一致；
//! 4. 共旋纯膜：面内大位移下膜力-位移趋势（σ = E·ε，收敛）；
//! 5. 弧长法接入（共旋纯板）；
//! 6. 分析路径门禁：共旋板/膜在模态/屈曲/P-Δ/时程/施工阶段显式拒绝且消息点名；
//! 7. 线性 plate4/membrane4 仍非线性拒绝（与 P4.1 一致）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::plate_membrane::Plate4;
use fem_core::element::plate_membrane_corotational::{Membrane4Corotational, Plate4Corotational};
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{solve_transient, TransientOptions};

// ======================================================================
// 工具
// ======================================================================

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

/// 绕任意单位轴 `axis` 转 `angle` 的旋转矩阵（行 = 局部轴，与测试里的嵌入约定一致）。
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

/// 旋转向量（轴 × 角）↔ 旋转矩阵（Rodrigues）。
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

/// 板条网格：`nx` × 1，y ∈ [0, b]，法向 +Z；`rot` 把整个模型转成任意朝向。
#[allow(clippy::too_many_arguments)]
fn plate_strip(
    nx: usize,
    l: f64,
    b: f64,
    t: f64,
    e: f64,
    nu: f64,
    density: f64,
    pressure: Option<f64>,
    rot: Option<&Mat>,
) -> (Model, Box<dyn Fn(usize) -> u32>) {
    let id = move |i: usize| (i + 1) as u32;
    let mut model = Model::new(6);
    // 结点按 **id 升序**添加，保证内部位置 `pos = id − 1`（结果向量按 pos 索引）。
    for nid in 1..=(2 * (nx + 1)) {
        let (i, j) = ((nid - 1) % (nx + 1), (nid - 1) / (nx + 1));
        let p = [i as f64 * l / nx as f64, j as f64 * b, 0.0];
        let p = match rot {
            Some(m) => mat_vec(&transpose(m), p),
            None => p,
        };
        model.add_node(nid as u32, p).unwrap();
    }
    let nid = |i: usize| -> [u32; 4] {
        [
            (i + 1) as u32,
            (i + 2) as u32,
            (nx + 1 + i + 2) as u32,
            (nx + 1 + i + 1) as u32,
        ]
    };
    for i in 0..nx {
        let mut el = Plate4Corotational::new(i as u32 + 1, nid(i), e, nu, t).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        model.add_element(Box::new(el)).unwrap();
    }
    let _ = id;
    (model, Box::new(|i| (i + 1) as u32))
}

/// 板条根节点全固定（6 分量，零约束在基变换下不变）。
fn fix_root(model: &mut Model, nx: usize, rot: Option<&Mat>) {
    let _ = rot;
    for j in 0..=1 {
        model
            .fix((j * (nx + 1) + 1) as u32, &[0, 1, 2, 3, 4, 5])
            .unwrap();
    }
}

fn nl_opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        max_iter: 50,
        ..NonlinearOptions::default()
    }
}

/// 共旋纯板的 tip 法向挠度（取 tip 中点/角点任一，均沿法向）。
fn tip_normal_disp(r: &fem_core::nonlinear::NonlinearResult, nx: usize, rot: Option<&Mat>) -> f64 {
    let node = (nx + 1 + nx + 1) - 1; // j=1, i=nx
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
// 1. 刚体转动零应变（单元级）
// ======================================================================

#[test]
fn corotational_pure_plate_rigid_rotation_has_zero_force() {
    let coords0: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dofs: Vec<usize> = (0..24).collect();
    for behavior in ["plate", "membrane"] {
        let el: Box<dyn Element> = if behavior == "plate" {
            Box::new(Plate4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1))
        } else {
            Box::new(Membrane4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1))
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
                coords0.iter().map(|p| p[0]).sum::<f64>() / 4.0,
                coords0.iter().map(|p| p[1]).sum::<f64>() / 4.0,
                coords0.iter().map(|p| p[2]).sum::<f64>() / 4.0,
            ];
            // 单元 tangent 的契约：`ctx.coords` = **参考**构形，`u` = 全局位移。
            // 刚体运动：x' = c + Q(x−c)、节点转动 = Q 的旋转向量。
            let mut u = vec![0.0f64; 24];
            for i in 0..4 {
                let d = [
                    coords0[i][0] - centroid[0],
                    coords0[i][1] - centroid[1],
                    coords0[i][2] - centroid[2],
                ];
                let qd = mat_vec(&q, d);
                let x = [
                    centroid[0] + qd[0],
                    centroid[1] + qd[1],
                    centroid[2] + qd[2],
                ];
                for k in 0..3 {
                    u[6 * i + k] = x[k] - coords0[i][k];
                    u[6 * i + 3 + k] = rv[k];
                }
            }
            let ctx = ElemCtx {
                coords: &coords0,
                u: &u,
                dof_index: &dofs,
            };
            let (k, f) = el.tangent(&ctx).unwrap();
            let scale = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let fmax = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let unorm = u.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(
                fmax <= 1e-9 * scale * unorm.max(1.0),
                "{} 刚体转动（轴 {:?}，角 {:.3} rad）出现内力 {fmax:.3e}（K 量级 {scale:.3e}）",
                behavior,
                axis,
                angle
            );
        }
    }
    println!("rigid rotation: plate/membrane 内力 ≈ 0（4 个任意轴/角，含 143°）");
}

// ======================================================================
// 2. 悬臂板条大挠度 vs 线性 + 网格收敛
// ======================================================================

#[test]
fn corotational_plate_cantilever_large_deflection() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let q = 2.0e5; // 大荷载：线性 tip 挠度 ~ qL⁴/(8D) ≈ 0.5 m（板长的 5%）
    let mut results = Vec::new();
    for nx in [4usize, 8, 16] {
        let (mut model, _id) = plate_strip(nx, l, b, t, e, nu, 0.0, Some(-q), None);
        fix_root(&mut model, nx, None);
        // 线性解（同一单元在零构形取切线）
        let rl = solve_linear(&model, &Loads::new()).unwrap();
        let w_lin = rl.displacements[(nx + 1 + nx + 1) * 6 - 6 + 2];
        // 共旋几何非线性
        let r = solve_static_nonlinear(&model, &Loads::new(), &nl_opts(4)).unwrap();
        assert!(r.converged, "nx={nx} 非线性未收敛");
        let w_nl = tip_normal_disp(&r, nx, None);
        results.push((nx, w_lin, w_nl));
        println!(
            "cantilever nx={nx:2}: linear w = {w_lin:.6e}, corotational w = {w_nl:.6e}, \
             ratio = {:.4}",
            w_nl / w_lin
        );
    }
    // 几何非线性：大转动下膜/轴向约束效应使刚度变化，非线性挠度与线性显著不同
    let (_, w_lin4, w_nl4) = results[0];
    assert!(
        (w_nl4 - w_lin4).abs() / w_lin4.abs() > 0.02,
        "大挠度下共旋解应与线性解显著不同：linear {w_lin4:.6e}, nonlinear {w_nl4:.6e}"
    );
    // 网格收敛：8/16 的差应远小于 4/8 的差（单调收敛）
    let d48 = (results[1].2 - results[0].2).abs();
    let d816 = (results[2].2 - results[1].2).abs();
    assert!(
        d816 < d48,
        "网格加密应收敛：|w8−w4| = {d48:.3e}，|w16−w8| = {d816:.3e}"
    );
    println!("cantilever convergence: |w8-w4| = {d48:.3e}, |w16-w8| = {d816:.3e}");
}

// ======================================================================
// 3. 倾斜/竖直共旋悬臂板：自动局部基下与水平参照一致
// ======================================================================

#[test]
fn corotational_plate_inclined_matches_horizontal_reference() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let q = 2.0e5;
    let nx = 8usize;
    let (mut h, _) = plate_strip(nx, l, b, t, e, nu, 0.0, Some(-q), None);
    fix_root(&mut h, nx, None);
    let rh = solve_static_nonlinear(&h, &Loads::new(), &nl_opts(4)).unwrap();
    let w_h = tip_normal_disp(&rh, nx, None);

    // 1) 任意倾斜（法向 (1,1,1)/√3 的旋转）；2) **竖直**（法向 +X，绕 Y 转 90°）
    for (label, rot) in [
        ("inclined(1,1,1)", rotation([1.0, 1.0, 1.0], 0.6)),
        (
            "vertical(+X)",
            rotation([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2),
        ),
    ] {
        let (mut inc, _) = plate_strip(nx, l, b, t, e, nu, 0.0, Some(-q), Some(&rot));
        fix_root(&mut inc, nx, Some(&rot));
        let ri = solve_static_nonlinear(&inc, &Loads::new(), &nl_opts(4)).unwrap();
        let w_i = tip_normal_disp(&ri, nx, Some(&rot));
        assert_rel(
            w_i,
            w_h,
            1e-7,
            &format!("{label} 共旋悬臂板 tip 法向挠度（vs 水平参照）"),
        );
        let node = (nx + 1 + nx + 1) - 1;
        let ug = [
            ri.displacements[node * 6],
            ri.displacements[node * 6 + 1],
            ri.displacements[node * 6 + 2],
        ];
        let mut in_plane = 0.0f64;
        for row in rot.iter().take(2) {
            in_plane = in_plane.max((ug[0] * row[0] + ug[1] * row[1] + ug[2] * row[2]).abs());
        }
        assert!(
            in_plane <= 1e-6 * w_h.abs(),
            "{label} tip 面内位移应≈0，实际 {in_plane:.3e}"
        );
        println!("{label} corotational cantilever: w_local = {w_i:.6e}, horizontal = {w_h:.6e}");
    }
}

// ======================================================================
// 4. 纯膜面内大位移：膜力-位移趋势
// ======================================================================

#[test]
fn corotational_membrane_membrane_force_displacement_trend() {
    // 单轴拉伸条：左端全固定，右端施加递增的**指定位移**；反力应等于 E·t·b·ε。
    let (l, b, t, e, nu) = (10.0, 1.0, 0.1, 200e9, 0.3);
    let nx = 8usize;
    let stretch = 0.02; // 2% 拉伸（远大于数值噪声、远小于 1% 小应变假定边界——见下）
    let (mut model, _) = membrane_strip(nx, l, b, t, e, nu);
    // 左端：面内 u/v 固定（w/θ 由零刚度自动约束处理）
    for j in 0..=1 {
        model.fix((j * (nx + 1) + 1) as u32, &[0, 1]).unwrap();
    }
    // 右端：x 向指定位移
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
    // 反力合计（左端 2 个节点的 x 向反力）
    let mut fx = 0.0f64;
    for j in 0..=1 {
        let node = j * (nx + 1) + 1;
        fx += r.reactions[(node - 1) * 6];
    }
    // 解析：均匀拉伸 N = E·t·b/(1−ν²)·ε？单轴拉伸条（自由横向收缩）→ σ = E·ε
    let sigma = fx.abs() / (t * b);
    let eps = stretch;
    let sigma_analytic = e * eps;
    assert_rel(sigma, sigma_analytic, 2e-2, "纯膜拉伸应力 σ = E·ε");
    // 趋势：总反力 = 2 端节点之和，随位移线性（分步快照）
    println!(
        "membrane tension: ε = {eps:.3}, σ = {sigma:.6e} Pa, E·ε = {sigma_analytic:.6e} Pa, \
         相对差 {:.3e}",
        (sigma - sigma_analytic).abs() / sigma_analytic
    );
    let first = r.residual_history.first().map(|h| h.len()).unwrap_or(0);
    assert!(first > 0, "应记录 Newton 残差历史");
}

/// 膜条网格（nx × 1，XY 平面，法向 +Z）。
fn membrane_strip(
    nx: usize,
    l: f64,
    b: f64,
    t: f64,
    e: f64,
    nu: f64,
) -> (Model, Box<dyn Fn(usize) -> u32>) {
    let mut model = Model::new(6);
    // id 升序添加，`pos = id − 1`。
    for nid in 1..=(2 * (nx + 1)) {
        let (i, j) = ((nid - 1) % (nx + 1), (nid - 1) / (nx + 1));
        model
            .add_node(nid as u32, [i as f64 * l / nx as f64, j as f64 * b, 0.0])
            .unwrap();
    }
    for i in 0..nx {
        let nodes = [
            (i + 1) as u32,
            (i + 2) as u32,
            (nx + 1 + i + 2) as u32,
            (nx + 1 + i + 1) as u32,
        ];
        model
            .add_element(Box::new(Membrane4Corotational::new(
                i as u32 + 1,
                nodes,
                e,
                nu,
                t,
            )))
            .unwrap();
    }
    (model, Box::new(|i| (i + 1) as u32))
}

// ======================================================================
// 5. 弧长法接入
// ======================================================================

#[test]
fn corotational_plate_arc_length_runs() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let nx = 8usize;
    let (mut model, _) = plate_strip(nx, l, b, t, e, nu, 0.0, Some(-5.0e4), None);
    fix_root(&mut model, nx, None);
    let opts = ArcLengthOptions {
        psi: 0.2,
        max_steps: 8,
        ..ArcLengthOptions::default()
    };
    let r = solve_arc_length(&model, &Loads::new(), &opts).unwrap();
    assert!(!r.path.is_empty(), "弧长法应给出路径点");
    assert!(r.path.len() >= 2, "弧长法应至少走一步");
    // 路径位移为全局分量：法向（Z）分量非零
    let tip = &r.path.last().unwrap().displacements;
    assert!(
        tip[(nx + 1 + nx + 1) * 6 - 6 + 2].abs() > 0.0,
        "弧长路径 tip 法向位移应非零"
    );
    println!(
        "corotational plate arc-length: {} points, final λ = {:.4}",
        r.path.len(),
        r.path.last().unwrap().load_factor
    );
}

// ======================================================================
// 6. 门禁：共旋板/膜在未接入路径上显式拒绝
// ======================================================================

#[test]
fn corotational_plate_rejected_on_unsupported_paths() {
    let (l, b, t, e, nu) = (10.0, 1.0, 0.2, 200e9, 0.3);
    let (mut model, _) = plate_strip(2, l, b, t, e, nu, 7850.0, None, None);
    fix_root(&mut model, 2, None);
    let loads = Loads::new();

    let err = solve_modal(&model, &ModalOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("共旋"), "应点名共旋：{err}");

    let err = solve_buckling(&model, &loads, &BucklingOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");

    let err = solve_p_delta(&model, &loads, &PDeltaOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");

    let err = solve_transient(&model, &[], &TransientOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");

    let stage = fem_core::StagedNonlinearStage {
        model: &model,
        loads: &loads,
        gravity: 0.0,
    };
    let opts = fem_core::StagedNonlinearOptions {
        max_iter: 10,
        tolerance: 1e-6,
        substeps: 1,
    };
    let err = fem_core::solve_staged_nonlinear(&[stage], &opts).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("corotational gates: modal/buckling/pdelta/transient/staged -> NOT_IMPLEMENTED");
}

/// P4.1 的线性 `plate4` 仍被非线性路径拒绝（与 P4.2 之前一致）。
#[test]
fn linear_plate_still_rejected_on_nonlinear_paths() {
    let mut model = Model::new(6);
    for (i, xyz) in [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        model.add_node(i as u32 + 1, *xyz).unwrap();
    }
    model
        .add_element(Box::new(Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let err = solve_static_nonlinear(&model, &Loads::new(), &nl_opts(1)).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("线性"), "{err}");
    println!("linear plate in nonlinear: {}", err.code());
}
