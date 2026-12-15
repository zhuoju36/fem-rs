//! 单元**端力恢复**（`LinearResult::element_forces`）的解析解验证。
//!
//! 符号约定（与内核 `f_int = K·u − f_equiv` 同号）：
//!
//! * 局部端力 = **节点作用在单元上的力/力矩**（与位移同向）；
//! * 单元作用在节点上的力 = 其相反数；
//! * 自由节点平衡：`Σ(相邻单元的 f_int) = 外荷载`；
//! * 支座反力：`R = Σ f_int − F_applied`。
//!
//! `frame2d` 的 6 元组顺序 `[u1, v1, θ1, u2, v2, θ2]`，
//! 截面内力（图值）：`N = −local[0]`、`V_L = +local[1]`、`M_L = −local[2]`、
//! `M_R = +local[5]`（下缘受拉为正）。

use fem_core::analysis::{recover_element_forces, solve_linear, ElementForces, Loads};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::model::Model;

const E: f64 = 200e9;
const A: f64 = 0.01;
const I2D: f64 = 1.0e-3;

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn local_of(r: &fem_core::analysis::LinearResult, id: u32) -> Vec<f64> {
    r.element_forces
        .iter()
        .find(|e: &&ElementForces| e.element_id == id)
        .unwrap_or_else(|| panic!("element {id} 缺端力"))
        .local
        .clone()
}

/// 每条单元都有端力、顺序与 `Model::elements` 一致、长度 = 单元自由度数。
#[test]
fn element_forces_are_complete_and_ordered() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [4.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model
        .add_element(Box::new(Frame2D::new(2, [2, 3], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0);

    let r = solve_linear(&model, &loads).unwrap();
    assert_eq!(r.element_forces.len(), 2);
    assert_eq!(r.element_forces[0].element_id, 1);
    assert_eq!(r.element_forces[1].element_id, 2);
    assert_eq!(r.element_forces[0].local.len(), 6);
    assert_eq!(r.element_forces[1].local.len(), 6);
    // 与独立恢复接口一致
    let (_f_int, again) = recover_element_forces(&model, &r.displacements).unwrap();
    for (a, b) in r.element_forces.iter().zip(again.iter()) {
        assert_eq!(a.element_id, b.element_id);
        assert_eq!(a.local, b.local);
    }
}

/// 悬臂梁端部集中力：根部端力 `V = +P`、`M = +P·L`、`N = 0`；
/// 截面内力为 `V = +P`、`M = −P·L`（上缘受拉）。
#[test]
fn frame2d_cantilever_tip_load_root_actions() {
    let (l, p) = (5.0, 1000.0);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p); // 向下

    let r = solve_linear(&model, &loads).unwrap();
    let f = local_of(&r, 1);

    assert_eq!(f.len(), 6);
    assert!(f[0].abs() < 1e-9, "轴力端力 N1 = {}", f[0]);
    assert_close(f[1], p, 1e-12, "根部剪力端力 V1");
    assert_close(f[2], p * l, 1e-12, "根部弯矩端力 M1");
    assert!(f[3].abs() < 1e-9, "轴力端力 N2 = {}", f[3]);
    assert_close(f[4], -p, 1e-12, "自由端端力 V2");
    assert!(f[5].abs() < 1e-9, "自由端弯矩 M2 = {}", f[5]);

    // 截面内力（图值）
    assert!((-f[0]).abs() < 1e-9, "轴力 N = {}", -f[0]);
    assert_close(f[1], p, 1e-12, "左端剪力 V_L = dM/dx");
    assert_close(-f[2], -p * l, 1e-12, "左端弯矩 M_L（hogging）");
}

/// 简支梁 UDL（2 单元）：两支座端力均为 `+qL/2`（向上推单元），铰接端弯矩为 0，
/// 跨中（单元1 右端）弯矩图值 `+qL²/8`。
#[test]
fn frame2d_simply_supported_udl_end_shear() {
    let (l, q) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I2D)
                .with_releases(Releases2D::hinge(), Releases2D::fixed())
                .with_udl(-q),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I2D)
                .with_releases(Releases2D::fixed(), Releases2D::hinge())
                .with_udl(-q),
        ))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    model.fix(3, &[0, 1]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let f1 = local_of(&r, 1);
    let f2 = local_of(&r, 2);

    // 支座端：节点对单元施加向上的 qL/2
    assert_close(f1[1], q * l / 2.0, 1e-10, "左支座端剪力端力");
    assert_close(f2[4], q * l / 2.0, 1e-10, "右支座端剪力端力");
    // 铰接端弯矩为 0
    assert!(f1[2].abs() < 1e-6, "左铰端弯矩 = {}", f1[2]);
    assert!(f2[5].abs() < 1e-6, "右铰端弯矩 = {}", f2[5]);
    // 跨中剪力为 0（对称）
    assert!(f1[4].abs() < 1e-6, "跨中剪力端力 = {}", f1[4]);
    // 跨中弯矩图值 qL²/8 = +local[5]（单元1 的右端）
    assert_close(f1[5], q * l * l / 8.0, 1e-10, "跨中弯矩 M_R = +qL²/8");
    // 轴力为 0
    assert!(f1[0].abs() < 1e-9 && f1[3].abs() < 1e-9);
}

/// 空间框架扭转：端部扭矩 `T` ⇒ 固定端 `local[3] = −T`、自由端 `local[9] = +T`。
#[test]
fn frame3d_torsion_end_actions() {
    let (l, t, jj) = (5.0, 500.0, 1.0e-4);
    let g = E / 2.6; // ν = 0.3
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame3D::new(1, [1, 2], E, 0.3, A, 1e-3, 2e-3, jj)))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 3), t); // 绕 x 的扭矩

    let r = solve_linear(&model, &loads).unwrap();
    let f = local_of(&r, 1);
    assert_eq!(f.len(), 12);
    assert_close(f[3], -t, 1e-12, "固定端扭矩端力 T1");
    assert_close(f[9], t, 1e-12, "自由端扭矩端力 T2");
    assert_close(-f[3], t, 1e-12, "截面扭矩 T = −local[3]");
    for (i, v) in f.iter().enumerate() {
        if i != 3 && i != 9 {
            assert!(v.abs() < 1e-6, "f[{i}] = {v} 应为 0");
        }
    }
    // 扭转角仍对 GJ 闭式解（确认 G 与 ν 口径一致）
    assert_close(r.displacements[9], t * l / (g * jj), 1e-10, "扭转角");
}

/// 端部释放：释放端弯矩端力严格为 0，但剪力照常传递（propped cantilever）。
#[test]
fn released_end_has_zero_moment_and_carries_shear() {
    let (l, p) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I2D)
                .with_releases(Releases2D::fixed(), Releases2D::hinge()),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let r = solve_linear(&model, &loads).unwrap();
    let f1 = local_of(&r, 1);
    let f2 = local_of(&r, 2);

    // 释放端（单元2 节点3）弯矩端力 = 0，端力对应的反力 = 5P/16（向上）
    assert!(f2[5].abs() < 1e-9, "释放端弯矩 = {}", f2[5]);
    assert_close(f2[4], 5.0 * p / 16.0, 1e-10, "释放端剪力 = 5P/16");
    // 固支端：反力 11P/16，端弯矩 3PL/16（图值 −3PL/16，hogging）
    assert_close(f1[1], 11.0 * p / 16.0, 1e-10, "固支端剪力 = 11P/16");
    assert_close(f1[2], 3.0 * p * l / 16.0, 1e-10, "固支端弯矩端力 = 3PL/16");
    assert_close(-f1[2], -3.0 * p * l / 16.0, 1e-10, "固支端弯矩图值");
}

/// 多单元：每个自由节点 `Σ 端力 = 外荷载`（节点平衡），总反力 = 总外荷载。
#[test]
fn multi_element_nodal_equilibrium() {
    let (n, le, p) = (3usize, 1.0, 1000.0);
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * le, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(Frame2D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                A,
                I2D,
            )))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 1), -p);

    let r = solve_linear(&model, &loads).unwrap();

    // 逐节点累加端力（水平梁 ⇒ 局部 = 全局）
    let mut node_sum = vec![[0.0f64; 3]; n + 1];
    for (k, ef) in r.element_forces.iter().enumerate() {
        // 单元 k+1 连接节点 k+1 → k+2，6 元组：前 3 个属节点 k，后 3 个属节点 k+1
        node_sum[k][0] += ef.local[0];
        node_sum[k][1] += ef.local[1];
        node_sum[k][2] += ef.local[2];
        node_sum[k + 1][0] += ef.local[3];
        node_sum[k + 1][1] += ef.local[4];
        node_sum[k + 1][2] += ef.local[5];
    }
    // 中间自由节点：无外荷载 ⇒ 端力和为 0
    for (node, sum) in node_sum.iter().enumerate().take(n).skip(1) {
        for (c, &val) in sum.iter().enumerate() {
            assert!(
                val.abs() < 1e-9,
                "节点 {} 分量 {c} 端力和 = {val}",
                node + 1,
            );
        }
    }
    // 端部自由节点：端力和 = 外荷载（−P）
    assert_close(node_sum[n][1], -p, 1e-10, "端部节点端力和 = 外荷载");
    // 固定节点：端力和 = 反力（+P）
    assert_close(node_sum[0][1], p, 1e-10, "固定节点端力和 = 支座反力");
    assert_close(r.reactions[1], p, 1e-10, "支座反力");
}

/// 空间框架：轴力 + 两向弯曲 + 扭转同时作用，逐分量核对端力。
#[test]
fn frame3d_combined_loads_end_actions() {
    let (l, p, t) = (5.0, 1000.0, 500.0);
    let (iy, iz, jj) = (1.0e-3, 2.0e-3, 1.0e-4);
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame3D::new(1, [1, 2], E, 0.3, A, iy, iz, jj)))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p); // 轴向拉伸 +P
    loads.insert((2, 1), -p); // −y 向力（绕 z 弯曲）
    loads.insert((2, 2), -p); // −z 向力（绕 y 弯曲）
    loads.insert((2, 3), t); // 扭矩

    let r = solve_linear(&model, &loads).unwrap();
    let f = local_of(&r, 1);

    // 轴力：N = −local[0] = +local[6]（拉为正）
    assert_close(f[0], -p, 1e-12, "固定端轴向端力");
    assert_close(f[6], p, 1e-12, "自由端轴向端力");
    assert_close(-f[0], p, 1e-12, "轴力 N（拉为正）");
    // 扭转
    assert_close(f[3], -t, 1e-12, "固定端扭矩端力");
    assert_close(f[9], t, 1e-12, "自由端扭矩端力");
    // SAP2000 +X 单元：u = +X, v = +Z, w = -Y
    // −Z 向力（即局部 −v，绕 w 弯曲）：V_v1 = +P、M_w1 = +PL
    assert_close(f[1], p, 1e-12, "固定端 v(+Z) 向剪力端力");
    assert_close(f[5], p * l, 1e-12, "固定端绕 w(-Y) 弯矩端力");
    // −Y 向力（即局部 +w，绕 v 弯曲）：剪力端力为 -P（反力沿 +Y = -w）、弯矩端力为 +PL
    assert_close(f[2], -p, 1e-12, "固定端 w(-Y) 向剪力端力");
    assert_close(f[4], p * l, 1e-12, "固定端绕 v(+Z) 弯矩端力");
    // 自由端：弯矩/扭矩为 0
    assert!(f[10].abs() < 1e-6 && f[11].abs() < 1e-6, "自由端弯矩应为 0");
}

/// 斜杆：局部端力经 `T` 变换后只剩轴向分量（全局分量则按方向余弦分布）。
#[test]
fn inclined_element_axial_end_force_is_local() {
    let (l, p) = (5.0, 1000.0); // 3-4-5 三角形
    let (cx, cy) = (3.0 / 5.0, 4.0 / 5.0);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [cx * l, cy * l, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    // 沿杆轴施加拉力 P（全局分量按方向余弦）
    loads.insert((2, 0), p * cx);
    loads.insert((2, 1), p * cy);

    let r = solve_linear(&model, &loads).unwrap();
    let f = local_of(&r, 1);

    assert_close(f[0], -p, 1e-10, "节点1 轴向端力");
    assert_close(f[3], p, 1e-10, "节点2 轴向端力");
    assert_close(-f[0], p, 1e-10, "轴力 N（拉为正）");
    for (i, v) in f.iter().enumerate() {
        if i != 0 && i != 3 {
            assert!(v.abs() < 1e-6, "局部端力 f[{i}] = {v} 应为 0");
        }
    }
}

/// 桁架走默认实现：端力在全局节点分量下（无局部转角坐标），长度 = 2·nc。
#[test]
fn truss_end_forces_use_global_components() {
    let (l, p) = (5.0, 1000.0);
    let mut model = Model::new(2);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, A, 2)))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    model.fix(2, &[1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p); // 沿杆轴拉伸

    let r = solve_linear(&model, &loads).unwrap();
    let f = local_of(&r, 1);
    assert_eq!(f.len(), 4, "桁架局部自由度数 = 2·nc");
    assert_close(f[0], -p, 1e-10, "节点1 全局 x 端力");
    assert_close(f[2], p, 1e-10, "节点2 全局 x 端力");
    assert!(f[1].abs() < 1e-9 && f[3].abs() < 1e-9);
    // 轴力：N = local[nc+c]·c = local[2]
    assert_close(f[2], p, 1e-10, "轴力 N");
}

/// 非线性路径（`solve_static_nonlinear`）也导出端力：
/// 线性单元下必须与线性解一致（同一模型、同一荷载）。
#[test]
fn nonlinear_path_exports_element_forces() {
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

    let (l, p) = (5.0, 1000.0);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let lin = solve_linear(&model, &loads).unwrap();
    let nl = solve_static_nonlinear(&model, &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged);
    assert_eq!(nl.element_forces.len(), 1);
    assert_eq!(nl.element_forces[0].element_id, 1);
    let f_lin = &lin.element_forces[0].local;
    let f_nl = &nl.element_forces[0].local;
    assert_eq!(f_lin.len(), f_nl.len());
    for i in 0..f_lin.len() {
        let scale = f_lin[i].abs().max(1.0);
        assert!(
            (f_lin[i] - f_nl[i]).abs() / scale < 1e-8,
            "f[{i}]: 线性 {} vs 非线性 {}",
            f_lin[i],
            f_nl[i]
        );
    }
}
