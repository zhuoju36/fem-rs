//! **共旋 MITC4 壳：刚体旋转不变性（硬门）**。
//!
//! 一块平板（或倾斜参考平面）施加**任意大角度刚体旋转**、不变形时：
//! 应变能、内力、端力必须为零（相对量级 `< 1e-12`）。这是共旋实现最容易
//! 错的地方——如果这条不过，实现就是错的。
//!
//! 覆盖：绕单轴 90°、任意轴 137°、平面内大转动 179°（接近 `log` 的 π 奇异边界）、
//! 倾斜参考平面 + 任意旋转，以及**求解器级**（两单元共用节点、全部自由度
//! 指定位移）的刚体旋转。

use fem_core::analysis::Loads;
use fem_core::element::frame3d_corotational::rot_matrix;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 2.0e11;
const L: f64 = 10.0;
const T: f64 = 0.1;

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

fn dof(node: u32, comp: usize) -> usize {
    6 * (node as usize - 1) + comp
}

/// 悬臂板条（仅用于求解器级刚体旋转；两个单元共用节点）。
fn strip(n: usize) -> Model {
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| j * (n + 1) + i + 1;
    for j in 0..=1 {
        for i in 0..=n {
            model
                .add_node(id(i, j) as u32, [L * i as f64 / n as f64, j as f64, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0;
    for i in 0..n {
        eid += 1;
        let nodes = [
            id(i, 0) as u32,
            id(i + 1, 0) as u32,
            id(i + 1, 1) as u32,
            id(i, 1) as u32,
        ];
        model
            .add_element(Box::new(Shell4Corotational::new(eid, nodes, E, 0.3, T)))
            .unwrap();
    }
    model
}

fn rigid_case(axis: [f64; 3], angle: f64, ref_rot: Option<[f64; 3]>) -> (f64, f64, f64) {
    // 参考构形：单位正方形（可选先整体转到倾斜平面）
    let mut base = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    if let Some(r) = ref_rot {
        let m = rot_matrix(r);
        for p in base.iter_mut() {
            *p = [
                m[0] * p[0] + m[1] * p[1] + m[2] * p[2],
                m[3] * p[0] + m[4] * p[1] + m[5] * p[2],
                m[6] * p[0] + m[7] * p[1] + m[8] * p[2],
            ];
        }
    }
    let ln = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = [axis[0] / ln, axis[1] / ln, axis[2] / ln];
    let q = rot_matrix([ax[0] * angle, ax[1] * angle, ax[2] * angle]);
    let mut u = vec![0.0f64; 24];
    for i in 0..4 {
        let mut x = [0.0f64; 3];
        for a in 0..3 {
            x[a] = q[a * 3] * base[i][0] + q[a * 3 + 1] * base[i][1] + q[a * 3 + 2] * base[i][2];
        }
        for a in 0..3 {
            u[6 * i + a] = x[a] - base[i][a];
            u[6 * i + 3 + a] = ax[a] * angle;
        }
    }
    let dofs: Vec<usize> = (0..24).collect();
    let el = Shell4Corotational::new(1, [1, 2, 3, 4], E, 0.3, T);
    let ctx = ElemCtx {
        coords: &base,
        u: &u,
        dof_index: &dofs,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let energy = el.strain_energy(&ctx).unwrap();
    let lf = el.local_end_forces(&ctx, &f).unwrap();
    // 特征量级：初始切线刚度 × 单元尺寸
    let u0 = vec![0.0f64; 24];
    let ctx0 = ElemCtx {
        coords: &base,
        u: &u0,
        dof_index: &dofs,
    };
    let (k0, _) = el.tangent(&ctx0).unwrap();
    let size = 2.0f64;
    let fscale = max_abs(&k0) * size;
    let escale = 0.5 * max_abs(&k0) * size * size;
    (
        max_abs(&f) / fscale,
        max_abs(&lf) / fscale,
        energy.abs() / escale,
    )
}

#[test]
fn rigid_rotation_invariance() {
    let cases: [([f64; 3], f64, &str); 5] = [
        ([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2, "绕 X 90°"),
        ([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2, "绕 Y 90°"),
        ([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2, "绕 Z 90°"),
        (
            [1.0, 2.0, 3.0],
            137.0 * std::f64::consts::PI / 180.0,
            "任意轴 137°",
        ),
        (
            [0.0, 0.0, 1.0],
            179.0 * std::f64::consts::PI / 180.0,
            "平面内大转动 179°",
        ),
    ];
    for (axis, angle, name) in cases {
        let (frel, lfrel, erel) = rigid_case(axis, angle, None);
        println!("{name}: 内力相对 {frel:.3e}，端力相对 {lfrel:.3e}，能量相对 {erel:.3e}");
        assert!(
            frel < 1e-12,
            "{name}: 刚体旋转下伪内力相对 {frel:.3e} ≥ 1e-12"
        );
        assert!(
            lfrel < 1e-12,
            "{name}: 刚体旋转下伪端力相对 {lfrel:.3e} ≥ 1e-12"
        );
        assert!(
            erel < 1e-12,
            "{name}: 刚体旋转下伪应变能相对 {erel:.3e} ≥ 1e-12"
        );
    }
    // 倾斜参考平面（先整体转 3-4-5 轴，再施加 137° 刚体旋转）
    let (frel, lfrel, erel) = rigid_case([2.0, -1.0, 1.0], 1.7, Some([0.3, 0.5, 0.7]));
    println!("倾斜参考 + 任意旋转: 内力相对 {frel:.3e}，端力相对 {lfrel:.3e}，能量相对 {erel:.3e}");
    assert!(frel < 1e-12 && lfrel < 1e-12 && erel < 1e-12);

    // 求解器级（共用节点）：两个单元组成的板条整体刚体旋转 90°（绕任意轴），
    // 所有自由度都按旋转后构形指定位移 → 端力必须为零。
    let n = 2;
    let mut m = strip(n);
    let axis: [f64; 3] = [1.0, 1.0, 0.0];
    let ln = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ax = [axis[0] / ln, axis[1] / ln, axis[2] / ln];
    let angle = std::f64::consts::FRAC_PI_2;
    let q = rot_matrix([ax[0] * angle, ax[1] * angle, ax[2] * angle]);
    for pos in 0..m.n_nodes() {
        let p = m.node(pos).xyz;
        let mut x = [0.0f64; 3];
        for a in 0..3 {
            x[a] = q[a * 3] * p[0] + q[a * 3 + 1] * p[1] + q[a * 3 + 2] * p[2];
        }
        let nid = m.node(pos).id;
        for a in 0..3 {
            m.prescribe(nid, a, x[a] - p[a]).unwrap();
            m.prescribe(nid, 3 + a, ax[a] * angle).unwrap();
        }
    }
    let r = solve_static_nonlinear(
        &m,
        &Loads::new(),
        &NonlinearOptions {
            load_steps: 1,
            max_iter: 10,
            tol: 1e-10,
            energy_tol: 1e-12,
            ..Default::default()
        },
    )
    .unwrap();
    let fmax = r
        .element_forces
        .iter()
        .flat_map(|e| e.local.iter())
        .fold(0.0f64, |a, v| a.max(v.abs()));
    let fscale = E * T * L;
    println!(
        "求解器级刚体旋转 90°：max|端力| = {fmax:.3e} N（相对 E·t·L = {:.3e}）",
        fmax / fscale
    );
    assert!(r.converged);
    assert!(
        fmax / fscale < 1e-12,
        "共用节点的两单元刚体旋转后仍有伪端力：{fmax:.3e} N"
    );
    let _ = dof; // 供后续扩展
}
