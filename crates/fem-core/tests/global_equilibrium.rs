//! **整体平衡回归测试**。
//!
//! 任何有限元模型都必须满足整体平衡：
//!
//! ```text
//!   ΣFx = 0,   ΣFy = 0,   ΣM = 0
//! ```
//!
//! 这是抓"内力算错但位移正确"这类 bug 的**通用武器**：
//! 位移正确只说明刚度矩阵对，平衡正确才说明内力与反力也对。
//! 历史上本项目靠这条检查抓出过一个只有竖向构件才会暴露的坐标系 bug。

use fem_core::analysis::{solve_linear_with, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::element::ElemCtx;
use fem_core::model::Model;

/// 收集模型的自重（节点力），用于整体平衡的荷载侧力矩。
fn applied_gravity(model: &Model, g: f64) -> Vec<f64> {
    let mut f = vec![0.0; model.n_dofs()];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dof = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &vec![0.0; model.n_dofs()],
            dof_index: &dof,
        };
        let sw = el.self_weight(&ctx, g).unwrap();
        for (a, &d) in dof.iter().enumerate() {
            f[d] += sw[a];
        }
    }
    f
}

/// 2D 门式刚架（两跨）：检查三个整体平衡方程。
#[test]
fn portal_frame_global_equilibrium() {
    let (e, a, i, rho, g) = (200e9, 0.01, 1.0e-3, 2500.0, 9.81);
    let (h, s) = (4.0, 5.0);
    let mut model = Model::new(3);
    let pts = [
        [0.0, 0.0, 0.0],
        [s, 0.0, 0.0],
        [2.0 * s, 0.0, 0.0],
        [0.0, h, 0.0],
        [s, h, 0.0],
        [2.0 * s, h, 0.0],
    ];
    for (k, p) in pts.iter().enumerate() {
        model.add_node(k as u32 + 1, *p).unwrap();
    }
    for (k, (n1, n2)) in [(1u32, 4u32), (2, 5), (3, 6), (4, 5), (5, 6)].iter().enumerate() {
        model
            .add_element(Box::new(
                Frame2D::new(k as u32 + 1, [*n1, *n2], e, a, i).with_density(rho),
            ))
            .unwrap();
    }
    for n in [1u32, 2, 3] {
        model.fix(n, &[0, 1, 2]).unwrap();
    }

    let r = solve_linear_with(&model, &Loads::new(), g).unwrap();

    // 总重量：3 根柱（H）+ 2 根梁（S）
    let total_weight = rho * a * (3.0 * h + 2.0 * s) * g;

    // 荷载侧的自重力与力矩
    let app = applied_gravity(&model, g);
    let mut sum_fx = 0.0;
    let mut sum_fy = 0.0;
    let mut sum_m = 0.0;
    for pos in 0..model.n_nodes() {
        let (x, y, _) = (pts[pos][0], pts[pos][1], 0.0);
        let rx = r.reactions[pos * 3];
        let ry = r.reactions[pos * 3 + 1];
        let rm = r.reactions[pos * 3 + 2];
        sum_fx += rx;
        sum_fy += ry;
        sum_m += rm + x * ry - y * rx; // 反力侧对原点的矩
        // 荷载侧对原点的矩
        sum_m += x * app[pos * 3 + 1] - y * app[pos * 3];
    }

    let scale = total_weight.abs().max(1.0);
    assert!(sum_fx.abs() / scale < 1e-10, "ΣFx = {sum_fx}");
    assert!(
        (sum_fy - total_weight).abs() / scale < 1e-10,
        "ΣFy = {sum_fy}，总重量 = {total_weight}"
    );
    assert!(sum_m.abs() / (scale * h.max(s)) < 1e-10, "ΣM = {sum_m}");
}

/// 3D 空间刚架：自重沿 −z，检查整体平衡。
#[test]
fn spatial_frame_global_equilibrium() {
    let (e, a, iy, iz, j, rho, g) = (200e9, 0.01, 1.0e-3, 2.0e-3, 1.0e-4, 2500.0, 9.81);
    let (h, s) = (3.0, 4.0);
    let mut model = Model::new(6);
    let pts = [
        [0.0, 0.0, 0.0],
        [s, 0.0, 0.0],
        [0.0, 0.0, h],
        [s, 0.0, h],
    ];
    for (k, p) in pts.iter().enumerate() {
        model.add_node(k as u32 + 1, *p).unwrap();
    }
    // 柱 1-3、2-4；梁 1-2、3-4
    for (k, (n1, n2)) in [(1u32, 3u32), (2, 4), (1, 2), (3, 4)].iter().enumerate() {
        model
            .add_element(Box::new(
                // 默认 Timoshenko；整体平衡与剪切变形无关，ν = 0.3 显式给出
                Frame3D::new(k as u32 + 1, [*n1, *n2], e, 0.3, a, iy, iz, j)
                    .with_density(rho),
            ))
            .unwrap();
    }
    for n in [1u32, 2] {
        model.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear_with(&model, &Loads::new(), g).unwrap();
    let total_weight = rho * a * (2.0 * h + 2.0 * s) * g;

    let mut sum_fz = 0.0;
    for pos in 0..model.n_nodes() {
        sum_fz += r.reactions[pos * 6 + 2];
    }
    assert!(
        (sum_fz - total_weight).abs() / total_weight < 1e-10,
        "ΣFz = {sum_fz}，总重量 = {total_weight}"
    );
}

/// 桁架 + 框架混合模型：同样必须满足整体平衡。
#[test]
fn mixed_truss_frame_equilibrium() {
    let (e, a, i, rho, g) = (200e9, 0.01, 1.0e-3, 2500.0, 9.81);
    let mut model = Model::new(3);
    // 三角形桁架（斜撑）+ 上部框架
    let pts = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [4.0, 3.0, 0.0],
    ];
    for (k, p) in pts.iter().enumerate() {
        model.add_node(k as u32 + 1, *p).unwrap();
    }
    // 立柱（框架，1-3，竖向）
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 3], e, a, i).with_density(rho),
        ))
        .unwrap();
    // 斜撑（桁架，仅用 comps 0/1）
    model
        .add_element(Box::new(Truss::new(2, [2, 3], e, a, 2).with_density(rho)))
        .unwrap();
    // 框架梁（3-4）
    model
        .add_element(Box::new(
            Frame2D::new(3, [3, 4], e, a, i).with_density(rho),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[0, 1]).unwrap(); // 节点2 只被斜撑连接 → 转角无人使用，不约束

    let r = solve_linear_with(&model, &Loads::new(), g).unwrap();
    let total_weight = rho * a * (3.0 + 5.0 + 4.0) * g;

    let sum_fy = r.reactions[1] + r.reactions[4];
    assert!(
        (sum_fy - total_weight).abs() / total_weight < 1e-10,
        "ΣFy = {sum_fy}，总重量 = {total_weight}"
    );
}
