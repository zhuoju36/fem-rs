//! 共旋单元**目标构形局部端力**验收。
//!
//! 覆盖：
//! 1. 刚体转动下局部轴随刚体旋转（右手正交、`u` 轴沿当前弦）、局部端力为零；
//! 2. 局部端力 = `T·f_global`、反向 `f_global = Tᵀ·local`，符号/12 元组口径；
//! 3. 小变形极限下与非共旋线性 `Frame3D`（Euler–Bernoulli）/ `Frame2D` 的局部
//!    端力一致；
//! 4. 非线性静力多步恢复、非线性时程多帧恢复的局部端力与独立重算一致；
//! 5. 共旋桁架（2D/3D）目标构形局部轴与轴向符号。

use fem_core::analysis::{recover_element_forces, solve_linear, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::{rot_matrix, Frame3DCorotational};
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{recover_nonlinear_step, solve_static_nonlinear, NonlinearOptions};
use fem_core::nonlinear_transient::{
    recover_nonlinear_transient_step, solve_nonlinear_transient, NonlinearTransientOptions,
};
use fem_core::transient::{LoadPattern, TimeSeries};

const E: f64 = 2.0e11;
const NU: f64 = 0.3;
const A: f64 = 0.01;
const IY: f64 = 2.0e-4;
const IZ: f64 = 1.0e-4;
const J: f64 = 1.0e-4;
const L: f64 = 10.0;

fn opts(load_steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        max_iter: 80,
        tol: 1e-11,
        energy_tol: 1e-12,
        load_steps,
        max_cutbacks: 8,
    }
}

fn close_scaled(a: f64, b: f64, scale: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * scale.max(1.0)
}

fn apply3(r: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn approx_vec(a: &[f64], b: &[f64], scale: f64, tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 长度");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            close_scaled(*x, *y, scale, tol),
            "{what}[{i}]: {x:.15e} vs {y:.15e}（尺度 {scale:.3e}，容差 {tol:.1e}）"
        );
    }
}

/// 用当前模型 + 给定位移独立重算某单元的 `(f_global, axes)`。
fn force_and_axes(model: &Model, index: usize, u: &[f64]) -> (Vec<f64>, Option<[[f64; 3]; 3]>) {
    let el = &model.elements[index];
    let coords = model.element_coords(el.as_ref()).unwrap();
    let dof_index = model.element_dof_indices(el.as_ref()).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dof_index,
    };
    let (_, f_global) = el.tangent(&ctx).unwrap();
    let axes = el.local_end_axes(&ctx).unwrap();
    (f_global, axes)
}

fn local_to_global_matrix(local: &[f64], axes: &[[f64; 3]; 3]) -> Vec<f64> {
    // 3D 梁柱：4 块 × 3（平动/转动各 3）；桁架/2D 梁柱：块大小按局部自由度数。
    let ncomp = local.len();
    let group = if ncomp >= 3 { 3 } else { ncomp };
    let mut out = vec![0.0; ncomp];
    let mut base = 0;
    while base < ncomp {
        let g = group.min(ncomp - base);
        for c in 0..g {
            out[base + c] = (0..g).map(|i| axes[i][c] * local[base + i]).sum();
        }
        base += g;
    }
    out
}

fn cantilever_corot(inclined: bool, n: usize) -> Model {
    let mut m = Model::new(6);
    let (dx, dy) = if inclined {
        (0.6 * L, 0.8 * L)
    } else {
        (L, 0.0)
    };
    for k in 0..=n {
        let t = k as f64 / n as f64;
        m.add_node(k as u32 + 1, [dx * t, dy * t, 0.0]).unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame3DCorotational::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            NU,
            A,
            IY,
            IZ,
            J,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

fn cantilever_linear(inclined: bool, n: usize) -> Model {
    let mut m = Model::new(6);
    let (dx, dy) = if inclined {
        (0.6 * L, 0.8 * L)
    } else {
        (L, 0.0)
    };
    for k in 0..=n {
        let t = k as f64 / n as f64;
        m.add_node(k as u32 + 1, [dx * t, dy * t, 0.0]).unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                NU,
                A,
                IY,
                IZ,
                J,
            )
            .with_euler_bernoulli(),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

// ============================================================================
// 1. 刚体转动 / 目标构形局部轴
// ============================================================================

#[test]
fn deformed_triad_follows_rigid_rotation_and_forces_transform_exactly() {
    let coords = vec![[1.0, -2.0, 0.5], [4.0, 2.0, 4.5]];
    let el = Frame3DCorotational::new(1, [1, 2], E, NU, A, IY, IZ, J).with_beta(0.35);
    let dof_index: Vec<usize> = (0..12).collect();
    let zero_u = vec![0.0f64; 12];
    let ctx0 = ElemCtx {
        coords: &coords,
        u: &zero_u,
        dof_index: &dof_index,
    };
    let t0 = el.deformed_triad(&ctx0).unwrap();
    // 初始局部三轴与 SAP2000 框架轴（含 beta）一致
    let (_, sap) = fem_core::element::local_axes::sap_frame_axes(coords[0], coords[1], 0.35)
        .expect("非退化杆");
    for i in 0..3 {
        for k in 0..3 {
            assert!(
                (t0[i][k] - sap[i][k]).abs() < 1e-13,
                "初始轴[{i}][{k}]: {} vs {}",
                t0[i][k],
                sap[i][k]
            );
        }
    }

    // 刚体转动：转轴垂直于初始杆轴（无绕杆轴扭转分量），
    // 此时最短旋转 R_r 就等于 R，目标构形三轴 = R·T0。
    let e10 = t0[0];
    let axis = cross3(e10, [0.0, 0.0, 1.0]);
    let an = (dot3(axis, axis)).sqrt();
    let theta = 0.8f64;
    let rv = [
        theta * axis[0] / an,
        theta * axis[1] / an,
        theta * axis[2] / an,
    ];
    let rr = rot_matrix(rv);
    let mut u = vec![0.0f64; 12];
    for (node, p) in coords.iter().enumerate() {
        let rp = apply3(&rr, *p);
        for k in 0..3 {
            u[node * 6 + k] = rp[k] - p[k];
            u[node * 6 + 3 + k] = rv[k];
        }
    }
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let cur = el.deformed_triad(&ctx).unwrap();
    let axes_trait = el
        .local_end_axes(&ctx)
        .unwrap()
        .expect("共旋梁柱应给出局部基");
    // 行向量 = R·T0，且右手正交
    for i in 0..3 {
        let expected = apply3(&rr, t0[i]);
        for k in 0..3 {
            assert!(
                (cur[i][k] - expected[k]).abs() < 1e-12,
                "刚体转动后轴[{i}][{k}]: {} vs {}",
                cur[i][k],
                expected[k]
            );
            assert!((cur[i][k] - axes_trait[i][k]).abs() < 1e-15);
        }
        assert!((dot3(cur[i], cur[i]) - 1.0).abs() < 1e-12);
        for j in (i + 1)..3 {
            assert!(dot3(cur[i], cur[j]).abs() < 1e-12);
        }
    }
    let c = cross3(cur[0], cur[1]);
    for k in 0..3 {
        assert!((c[k] - cur[2][k]).abs() < 1e-12, "右手系");
    }
    // u 轴沿当前弦
    let p1 = coords[0];
    let p2 = coords[1];
    let d = [
        p2[0] + u[6] - p1[0] - u[0],
        p2[1] + u[7] - p1[1] - u[1],
        p2[2] + u[8] - p1[2] - u[2],
    ];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    for k in 0..3 {
        assert!((cur[0][k] - d[k] / l).abs() < 1e-12, "u 轴应沿当前弦");
    }

    // 任意全局力向量的变换/逆变换
    let f_global: Vec<f64> = (0..12).map(|i| (i as f64 + 1.0) * 10.0).collect();
    let f_local = el.local_end_forces(&ctx, &f_global).unwrap();
    let mut expected = vec![0.0; 12];
    for blk in 0..4 {
        for i in 0..3 {
            expected[blk * 3 + i] = (0..3)
                .map(|j| cur[i][j] * f_global[blk * 3 + j])
                .sum::<f64>();
        }
    }
    approx_vec(&f_local, &expected, 1e3, 1e-14, "f_local = T·f_global");
    let back = local_to_global_matrix(&f_local, &cur);
    approx_vec(&back, &f_global, 1e3, 1e-12, "f_global = Tᵀ·f_local");

    // 刚体转动下内力/局部端力为零（客观性）
    let (_, f_int) = el.tangent(&ctx).unwrap();
    let local_rigid = el.local_end_forces(&ctx, &f_int).unwrap();
    let scale = E * A;
    let fmax = local_rigid.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        fmax / scale < 1e-6,
        "刚体转动下局部端力应为零：{fmax:.3e}（EA={scale:.3e}）"
    );

    // 纯绕杆轴刚体扭转：当前弦不变 ⇒ 目标局部轴仍是初始轴 T0（不含相对扭转），
    // 两端相对扭转相同 ⇒ 局部端力仍为零。
    let phi = 0.3f64;
    let twist = rot_matrix([e10[0] * phi, e10[1] * phi, e10[2] * phi]);
    let mut u_twist = vec![0.0f64; 12];
    for (node, p) in coords.iter().enumerate() {
        let rp = apply3(&twist, *p);
        for k in 0..3 {
            u_twist[node * 6 + k] = rp[k] - p[k];
            u_twist[node * 6 + 3 + k] = e10[k] * phi;
        }
    }
    let ctx_twist = ElemCtx {
        coords: &coords,
        u: &u_twist,
        dof_index: &dof_index,
    };
    let cur_twist = el.deformed_triad(&ctx_twist).unwrap();
    for i in 0..3 {
        for k in 0..3 {
            assert!(
                (cur_twist[i][k] - t0[i][k]).abs() < 1e-12,
                "纯扭转不改变目标局部轴：{} vs {}",
                cur_twist[i][k],
                t0[i][k]
            );
        }
    }
    let (_, f_twist) = el.tangent(&ctx_twist).unwrap();
    let local_twist = el.local_end_forces(&ctx_twist, &f_twist).unwrap();
    let fmax_twist = local_twist.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        fmax_twist / scale < 1e-6,
        "刚体扭转下局部端力应为零：{fmax_twist:.3e}"
    );
}

// ============================================================================
// 2. 小变形：与线性 Frame3D / Frame2D 对照
// ============================================================================

#[test]
fn small_load_local_end_forces_match_linear_frame3d() {
    for inclined in [false, true] {
        let n = 4usize;
        let p_bend = 1.0f64;
        let p_axial = 10.0f64;
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 2), -p_bend);
        if inclined {
            loads.insert((n as u32 + 1, 0), 0.6 * p_axial);
            loads.insert((n as u32 + 1, 1), 0.8 * p_axial);
        } else {
            loads.insert((n as u32 + 1, 0), p_axial);
        }
        let lin = solve_linear(&cantilever_linear(inclined, n), &loads).unwrap();
        let nl = solve_static_nonlinear(&cantilever_corot(inclined, n), &loads, &opts(1)).unwrap();
        assert!(nl.converged);
        let scale = lin
            .element_forces
            .iter()
            .flat_map(|e| e.local.iter())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(scale > 1.0, "荷载应产生可观的端力：{scale}");
        for (a, b) in nl.element_forces.iter().zip(lin.element_forces.iter()) {
            approx_vec(
                &a.local,
                &b.local,
                scale,
                1e-3,
                "共旋 vs 线性 frame3d 局部端力",
            );
            // 轴力符号：N = −local[0] = +local[6]（线性/共旋同口径）
            assert!(
                (a.local[0] + a.local[6]).abs() <= 1e-6 * scale,
                "局部轴力自平衡: local[0]={} local[6]={}",
                a.local[0],
                a.local[6]
            );
            assert!(
                a.local[0] < 0.0 && a.local[6] > 0.0,
                "轴向受拉时 local[0]<0<local[6]（拉为正 N=−local[0]）: {:?}",
                &a.local[..]
            );
        }
    }
}

#[test]
fn small_load_local_end_forces_match_linear_frame2d() {
    let n = 4usize;
    let p = 1.0f64;
    let build = |corot: bool| {
        let mut m = Model::new_with_dim(3, 2).unwrap();
        for k in 0..=n {
            m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            let id = k as u32 + 1;
            if corot {
                m.add_element(Box::new(Frame2DCorotational::new(
                    id,
                    [id, id + 1],
                    E,
                    A,
                    IZ,
                )))
                .unwrap();
            } else {
                m.add_element(Box::new(Frame2D::new(id, [id, id + 1], E, A, IZ)))
                    .unwrap();
            }
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 1), -p);
    loads.insert((n as u32 + 1, 0), 10.0);
    let lin = solve_linear(&build(false), &loads).unwrap();
    let nl = solve_static_nonlinear(&build(true), &loads, &opts(1)).unwrap();
    assert!(nl.converged);
    let scale = lin
        .element_forces
        .iter()
        .flat_map(|e| e.local.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1.0);
    for (a, b) in nl.element_forces.iter().zip(lin.element_forces.iter()) {
        approx_vec(
            &a.local,
            &b.local,
            scale,
            1e-4,
            "共旋 vs 线性 frame2d 局部端力",
        );
    }
}

// ============================================================================
// 3. 局部-全局变换 / 符号（非线性大变形）
// ============================================================================

#[test]
fn nonlinear_local_end_forces_equal_target_frame_projection_of_global_forces() {
    let n = 6usize;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), -5000.0);
    let model = cantilever_corot(true, n);
    let r = solve_static_nonlinear(&model, &loads, &opts(5)).unwrap();
    assert!(r.converged);
    let scale = r
        .element_forces
        .iter()
        .flat_map(|e| e.local.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1.0);
    for (i, ef) in r.element_forces.iter().enumerate() {
        let (f_global, axes) = force_and_axes(&model, i, &r.displacements);
        let axes = axes.expect("共旋梁柱应有目标构形局部基");
        let expected: Vec<f64> = {
            let mut out = vec![0.0; 12];
            for blk in 0..4 {
                for c in 0..3 {
                    out[blk * 3 + c] = (0..3).map(|j| axes[c][j] * f_global[blk * 3 + j]).sum();
                }
            }
            out
        };
        approx_vec(&ef.local, &expected, scale, 1e-12, "局部端力 = T·f_global");
        let back = local_to_global_matrix(&ef.local, &axes);
        approx_vec(&back, &f_global, scale, 1e-11, "f_global = Tᵀ·local");
        // 无分布荷载 ⇒ 两端局部**力**之和为零（力矩和不为零：横向力有杆长力臂）
        for c in 0..3 {
            assert!(
                (ef.local[c] + ef.local[6 + c]).abs() <= 1e-7 * scale,
                "单元 {i} 局部分量 {c} 两端力不平衡：{} + {}",
                ef.local[c],
                ef.local[6 + c]
            );
        }
    }
}

// ============================================================================
// 4. 非线性静力多步恢复 / 非线性时程多帧恢复
// ============================================================================

#[test]
fn nonlinear_static_multistep_recovery_returns_same_local_end_forces() {
    let n = 5usize;
    let model = cantilever_corot(false, n);
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), -3000.0);
    let r = solve_static_nonlinear(&model, &loads, &opts(5)).unwrap();
    assert!(r.converged);
    assert!(r.steps >= 2, "应至少有 2 个成功步：{}", r.steps);
    let scale = r
        .element_forces
        .iter()
        .flat_map(|e| e.local.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1.0);

    for k in 0..r.steps {
        let rec = recover_nonlinear_step(&model, &loads, &r, k).unwrap();
        let step_u = &r.step_history[k].displacements;
        let expected = recover_element_forces(&model, step_u).unwrap().1;
        assert_eq!(rec.element_forces.len(), expected.len());
        for (i, (a, b)) in rec.element_forces.iter().zip(expected.iter()).enumerate() {
            approx_vec(
                &a.local,
                &b.local,
                scale,
                1e-10,
                &format!("静力第 {k} 步单元 {i} 恢复端力"),
            );
            // 与独立全局内力投影一致
            let (f_global, axes) = force_and_axes(&model, i, step_u);
            let axes = axes.unwrap();
            let mut expected_local = vec![0.0; 12];
            for blk in 0..4 {
                for c in 0..3 {
                    expected_local[blk * 3 + c] =
                        (0..3).map(|j| axes[c][j] * f_global[blk * 3 + j]).sum();
                }
            }
            approx_vec(
                &a.local,
                &expected_local,
                scale,
                1e-11,
                &format!("静力第 {k} 步单元 {i} 局部投影"),
            );
        }
    }
    // 最后一步与直接结果一致
    let last = recover_nonlinear_step(&model, &loads, &r, r.steps - 1).unwrap();
    for (a, b) in last.element_forces.iter().zip(r.element_forces.iter()) {
        approx_vec(&a.local, &b.local, scale, 1e-9, "静力末步恢复 vs 结果");
    }
}

#[test]
fn nonlinear_transient_multiframe_recovery_returns_same_local_end_forces() {
    let n = 2usize;
    let mut model = cantilever_corot(false, n);
    // 共旋单元无集中质量：用结点集中质量（只给平动，转动质量为 0 时加速度为 0）
    model.add_nodal_mass(n as u32 + 1, 2, 100.0).unwrap();
    let patterns = vec![LoadPattern {
        node: n as u32 + 1,
        comp: 2,
        series: TimeSeries::Constant(-1000.0),
    }];
    let o = NonlinearTransientOptions {
        dt: 0.01,
        steps: 4,
        max_iter: 50,
        tolerance: 1e-10,
        ..Default::default()
    };
    let r = solve_nonlinear_transient(&model, &patterns, &o).unwrap();
    assert!(r.time.len() >= 2, "应有多帧：{}", r.time.len());
    let scale = r
        .displacements
        .iter()
        .flatten()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1.0);
    let mut saw_nonzero = false;
    for frame in 0..r.time.len() {
        let rec =
            recover_nonlinear_transient_step(&model, &patterns, None, &r, frame, 0.0, 0.0).unwrap();
        let u = &r.displacements[frame];
        let expected = recover_element_forces(&model, u).unwrap().1;
        assert_eq!(rec.element_forces.len(), expected.len());
        for (i, (a, b)) in rec.element_forces.iter().zip(expected.iter()).enumerate() {
            approx_vec(
                &a.local,
                &b.local,
                scale,
                1e-9,
                &format!("时程第 {frame} 帧单元 {i} 恢复端力"),
            );
            let (f_global, axes) = force_and_axes(&model, i, u);
            let axes = axes.unwrap();
            let mut expected_local = vec![0.0; 12];
            for blk in 0..4 {
                for c in 0..3 {
                    expected_local[blk * 3 + c] =
                        (0..3).map(|j| axes[c][j] * f_global[blk * 3 + j]).sum();
                }
            }
            approx_vec(
                &a.local,
                &expected_local,
                scale,
                1e-9,
                &format!("时程第 {frame} 帧单元 {i} 局部投影"),
            );
            if a.local.iter().any(|v| v.abs() > 1e-6) {
                saw_nonzero = true;
            }
        }
    }
    assert!(saw_nonzero, "时程端力不应全为零（测试应覆盖非零端力）");
}

// ============================================================================
// 5. 共旋桁架（2D/3D）
// ============================================================================

#[test]
fn truss_corotational_local_end_forces_use_deformed_axes() {
    // 3D 斜杆：节点 2 给定大位移（拉伸 + 转动），端力沿变形后杆轴
    for ndim in [2usize, 3] {
        let mut m = Model::new(ndim);
        let mut d0 = [0.0f64; 3];
        d0[0] = 3.0;
        d0[1] = 4.0;
        if ndim == 3 {
            d0[2] = 12.0;
        }
        let l0 = (d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]).sqrt();
        let p2 = [d0[0], d0[1], d0[2]];
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, p2).unwrap();
        m.add_element(Box::new(TrussCorotational::new(1, [1, 2], E, A, ndim)))
            .unwrap();
        m.fix(1, &(0..ndim).collect::<Vec<_>>()).unwrap();
        let mut du = [0.2, 0.5, 0.1];
        if ndim == 2 {
            du[2] = 0.0;
        }
        for (c, value) in du.iter().enumerate().take(ndim) {
            m.prescribe(2, c, *value).unwrap();
        }
        let loads = Loads::new();
        let r = solve_static_nonlinear(&m, &loads, &opts(1)).unwrap();
        let ef = &r.element_forces[0].local;
        assert_eq!(ef.len(), 2 * ndim);
        let el = &m.elements[0];
        let coords = m.element_coords(el.as_ref()).unwrap();
        let dof_index = m.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &r.displacements,
            dof_index: &dof_index,
        };
        let axes = el
            .local_end_axes(&ctx)
            .unwrap()
            .expect("共旋桁架应给出局部基");
        let (_, f_global) = el.tangent(&ctx).unwrap();
        let d = [du[0] + d0[0], du[1] + d0[1], du[2] + d0[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        // 当前弦 / 右手系
        for k in 0..3 {
            assert!(
                (axes[0][k] - d[k] / l).abs() < 1e-12,
                "ndim={ndim} u 轴应沿当前弦"
            );
        }
        assert!((dot3(axes[0], axes[0]) - 1.0).abs() < 1e-12);
        assert!((dot3(axes[1], axes[1]) - 1.0).abs() < 1e-12);
        assert!(dot3(axes[0], axes[1]).abs() < 1e-12);
        let c = cross3(axes[0], axes[1]);
        for k in 0..3 {
            assert!((c[k] - axes[2][k]).abs() < 1e-12, "ndim={ndim} 右手系");
        }
        // 局部端力 = T·f_global，且只有轴向分量
        let mut expected = vec![0.0; 2 * ndim];
        for blk in 0..2 {
            for i in 0..ndim {
                expected[blk * ndim + i] = (0..ndim)
                    .map(|j| axes[i][j] * f_global[blk * ndim + j])
                    .sum::<f64>();
            }
        }
        let fscale = f_global.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
        approx_vec(
            ef,
            &expected,
            fscale,
            1e-12,
            "共旋桁架局部端力 = T·f_global",
        );
        let n_axial = E * A * (l - l0) / l0; // 拉伸为正
        assert!(n_axial > 0.0, "测试构形应受拉：N={n_axial}");
        assert!(
            close_scaled(ef[0], -n_axial, n_axial, 1e-10),
            "ndim={ndim}: local[0]={} 应为 −N={}",
            ef[0],
            -n_axial
        );
        assert!(
            close_scaled(ef[ndim], n_axial, n_axial, 1e-10),
            "ndim={ndim}: local[ndim]={} 应为 +N={}",
            ef[ndim],
            n_axial
        );
        for i in 1..ndim {
            assert!(ef[i].abs() <= 1e-9 * n_axial, "横向端力应为 0: {}", ef[i]);
            assert!(
                ef[ndim + i].abs() <= 1e-9 * n_axial,
                "横向端力应为 0: {}",
                ef[ndim + i]
            );
        }
    }
}
