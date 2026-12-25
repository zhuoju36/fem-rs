//! **线性多点约束（MPC）/ 刚性楼板**的解析对拍。
//!
//! 覆盖七组验收（见 `crates/fem-core/src/mpc.rs` 模块文档）：
//!
//! 1. [单条 MPC](#1-单条-mpc刚性水平连杆)：`u_A = u_B`，位移/反力/约束力与手算 `1e-12`；
//! 2. [刚性楼板（四柱一层）](#2-刚性楼板四柱一层单向侧推)：各柱顶水平位移相等 `1e-12`、
//!    等于刚体平移、等于解析刚度；与"面内刚度很大的杆系楼板"一致 `< 1e-6`；
//! 3. [扭转](#3-刚性楼板扭转)：纯扭矩下楼板做刚体转动，转角/位移与解析 `1e-12`；
//! 4. [带洞楼板](#4-带洞楼板不参与刚性板的节点)：不参与刚性板的节点自由变形；
//! 5. [与弹簧/指定位移共存](#5-与弹簧支座指定位移共存)：与"手工凝聚"一致；
//! 6. [循环检测](#6-循环检测)：`A→B→A` 报 `INVALID_MODEL`；
//! 7. [无 MPC 模型逐位不变](#7-无-mpc-模型逐位不变)：硬编码改动前的 `to_bits` 参考值。
//!
//! 另外 [其它分析入口显式拒绝 MPC](#8-其它分析入口显式拒绝-mpc)。
//!
//! ## 关于"用刚度很大的梁模拟楼板"
//!
//! 刚性楼板假定只约束**面内 3 个自由度**（`u_a, u_b, θ_n`），**不约束**板的面外
//! 转动 `θ_x, θ_y`。用 `frame3d` 梁做楼板会额外给柱顶提供**面外转动约束**
//! （梁的竖向弯曲 `EI/L`），把柱顶从"悬臂端"变成"转动受约束"，侧移刚度可以
//! 差 4 倍 —— 那不是同一个力学模型。
//!
//! 所以这里用**只含面内分量（`ncomp = 2`）的桁架杆**做"刚度很大的楼板"：
//! 它只提供面内拉压刚度，不约束面外转动，才是刚性楼板的离散等价物。
//! 把杆的 `EA` 取到柱侧移刚度的 `10^6` 倍量级，两者位移差就落到 `1e-6` 以下。

use fem_core::analysis::{
    solve_linear, solve_linear_iterative, solve_linear_with, CoarseningKind, IterativeOptions,
    Loads,
};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::{Frame3D, SHEAR_FACTOR_RECT};
use fem_core::element::truss::Truss;
use fem_core::model::{DofRef, Model};
use fem_core::mpc::DiaphragmPlane;

/// 相对误差断言。
#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 节点号 + 分量 → 全局自由度下标（**注意：是内部位置 × ndf，不是节点号 × ndf**）。
#[track_caller]
fn dof(m: &Model, node: u32, comp: usize) -> usize {
    m.dof_index(m.node_pos(node).unwrap(), comp)
}

/// 绝对误差断言（用于接近 0 的量）。
#[track_caller]
fn assert_abs(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，绝对误差 {err:.3e} > {tol:.1e}"
    );
}

// ==========================================================================
// 1. 单条 MPC（刚性水平连杆）
// ==========================================================================

/// 节点 1 固定；杆 1-2、杆 1-3 并联；`u_x(3) = u_x(2)`；荷载加在节点 2。
///
/// 手算（"两者刚性连接"= 两根杆并联）：
///
/// ```text
///   u = P / (2·EA/L) = P·L / (2EA)
///   每根杆轴力 N = EA·u/L = P/2
///   固定端反力 R₁ = −P
///   从节点约束力 Q₃ = f_int[3] − F₃ = +P/2
/// ```
#[test]
fn mpc_single_rigid_link_matches_hand_calc() {
    let (e, a, l, p) = (200e9, 0.01, 5.0, 1000.0);
    let build = |with_mpc: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_node(3, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
            .unwrap();
        m.add_element(Box::new(Truss::new(2, [1, 3], e, a, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        if with_mpc {
            m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
                .unwrap();
        }
        m
    };

    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let r = solve_linear(&build(true), &loads).unwrap();

    let u = p * l / (2.0 * e * a);
    assert_rel(r.displacements[1], u, 1e-12, "u₂（刚性连杆）");
    assert_rel(r.displacements[2], u, 1e-12, "u₃（从自由度跟主自由度）");
    // 从自由度按 u_s = 1·u_m + 0 回代 ⇒ 与主自由度**逐位**相等
    assert_eq!(
        r.displacements[1].to_bits(),
        r.displacements[2].to_bits(),
        "从自由度回代应与主自由度逐位一致"
    );

    // 两根杆各承担 P/2（"反力在两节点间正确分配"）
    let n1 = &r.element_forces[0].local;
    let n2 = &r.element_forces[1].local;
    assert_rel(n1[1], p / 2.0, 1e-12, "杆 1 右端轴力端力");
    assert_rel(n2[1], p / 2.0, 1e-12, "杆 2 右端轴力端力");
    assert_rel(n1[0], -p / 2.0, 1e-12, "杆 1 左端轴力端力");
    assert_rel(n2[0], -p / 2.0, 1e-12, "杆 2 左端轴力端力");

    // 固定端反力 = −P（两根杆的轴力都传到节点 1）
    assert_rel(r.reactions[0], -p, 1e-12, "固定端反力 −P");
    // 从自由度的 MPC 约束力 = +P/2
    assert_rel(r.mpc_forces[2], p / 2.0, 1e-12, "从自由度约束力 Q₃");
    assert_abs(r.mpc_forces[0], 0.0, 0.0, "主自由度不该有 MPC 约束力");
    assert_abs(r.mpc_forces[1], 0.0, 0.0, "非 MPC 自由度不该有 MPC 约束力");

    // 整体平衡：只有节点 1 是支座 ⇒ ΣR = −P
    assert_rel(r.reactions[0], -p, 1e-12, "整体平衡 ΣR = −ΣF");

    // ---- 荷载加在**从自由度**上：经 Tᵀ 凝聚到主自由度，结果完全相同 ----
    //
    // 验证 `f' = Tᵀ(f − K·g)` 里的荷载凝聚（真实集中荷载与单元等效节点荷载
    // 走同一条路径；分布荷载的 `f_equiv` 在装配里同数组相加）。
    let mut loads_slave = Loads::new();
    loads_slave.insert((3, 0), p);
    let rs = solve_linear(&build(true), &loads_slave).unwrap();
    assert_rel(rs.displacements[1], u, 1e-14, "荷载在从节点：u₂ 不变");
    assert_rel(rs.displacements[2], u, 1e-14, "荷载在从节点：u₃ 不变");
    assert_rel(rs.reactions[0], -p, 1e-14, "荷载在从节点：固定端反力不变");
    // 荷载移到从节点后，约束力把荷载直接平衡掉：Q₃ = f_int[3] − P = P/2 − P
    assert_rel(
        rs.mpc_forces[2],
        -p / 2.0,
        1e-14,
        "荷载在从节点：Q₃ = P/2 − P",
    );
    // 两根杆仍然各 P/2（刚性连杆把力传给主节点）
    assert_rel(
        rs.element_forces[0].local[1],
        p / 2.0,
        1e-13,
        "荷载在从节点：杆 1 轴力",
    );
    assert_rel(
        rs.element_forces[1].local[1],
        p / 2.0,
        1e-13,
        "荷载在从节点：杆 2 轴力",
    );

    // 无 MPC 模型（同样荷载）：u₂ = PL/EA、u₃ = 0，杆 1 承担全部荷载
    let r0 = solve_linear(&build(false), &loads).unwrap();
    assert_rel(r0.displacements[1], p * l / (e * a), 1e-12, "无 MPC 时 u₂");
    assert_abs(r0.displacements[2], 0.0, 0.0, "无 MPC 时 u₃");
    assert_rel(
        r0.element_forces[1].local[1],
        0.0,
        1e-12,
        "无 MPC 时杆 2 不受力",
    );
    // 加了 MPC 后位移正好减半（两根杆并联）
    assert_rel(
        r.displacements[1],
        r0.displacements[1] / 2.0,
        1e-15,
        "刚性连接位移减半",
    );
}

/// 主自由度是**固定**时，从自由度的荷载经 MPC 传到支座：`R_master = −P`。
///
/// 模型没有任何单元：节点 1 固定，节点 2 是从自由度（`u₂ = u₁`），荷载加在节点 2。
/// 从自由度自身刚度为零，全靠约束把力传给主自由度 —— 这条专门验证
/// `reactions[m] += coef·Q_s` 的传递修正（见 `mpc` 模块文档 §3.2）。
#[test]
fn mpc_load_transfers_to_fixed_master() {
    let p = 1000.0;
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_mpc(DofRef::new(2, 0), &[(DofRef::new(1, 0), 1.0)], 0.0)
        .unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let r = solve_linear(&m, &loads).unwrap();
    assert_abs(r.displacements[1], 0.0, 0.0, "从自由度跟随固定的主自由度");
    assert_rel(r.reactions[0], -p, 1e-15, "固定主自由度承担全部荷载");
    assert_rel(r.mpc_forces[1], -p, 1e-15, "从自由度约束力 = −P");
}

// ==========================================================================
// 2. 刚性楼板（四柱一层）单向侧推
// ==========================================================================

/// 方柱截面参数与单柱侧移刚度（Timoshenko，与 `tests/frame3d_timoshenko.rs`
/// 同一套解析式）。
#[derive(Clone, Copy)]
struct Column {
    e: f64,
    nu: f64,
    side: f64,
    h: f64,
    j: f64,
}

impl Column {
    const E: f64 = 3.0e10;
    const NU: f64 = 0.2;
    const SIDE: f64 = 0.3;
    const H: f64 = 3.0;
    const J: f64 = 1.0e-3;

    fn new() -> Self {
        Self {
            e: Self::E,
            nu: Self::NU,
            side: Self::SIDE,
            h: Self::H,
            j: Self::J,
        }
    }
    fn area(&self) -> f64 {
        self.side * self.side
    }
    fn inertia(&self) -> f64 {
        self.side.powi(4) / 12.0
    }
    fn g(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }
    fn shear_area(&self) -> f64 {
        SHEAR_FACTOR_RECT * self.area()
    }
    /// 悬臂柱顶侧移柔度：`δ = P·h³/(3EI) + P·h/(G·A_s)`。
    fn flex(&self) -> f64 {
        self.h.powi(3) / (3.0 * self.e * self.inertia()) + self.h / (self.g() * self.shear_area())
    }
    /// 单柱侧移刚度 N/m。
    fn k_lat(&self) -> f64 {
        1.0 / self.flex()
    }
    /// 单柱扭转刚度 N·m/rad：`θ = T·h/(GJ)`。
    fn k_tor(&self) -> f64 {
        self.g() * self.j / self.h
    }
}

/// 四根柱：柱底 `1..=4` 固定，柱顶 `5..=8`（平面 `±a/2, ±b/2, h`）。
///
/// 返回 `(模型, 柱顶节点号, 柱底节点号)`；`diaphragm = true` 时加刚性楼板
/// 并返回控制节点号。
fn four_columns(diaphragm: bool) -> (Model, Vec<u32>, Vec<u32>, Option<u32>) {
    let c = Column::new();
    let (a_plan, b_plan) = (4.0, 4.0);
    let mut m = Model::new(6);
    let corners = [
        (a_plan / 2.0, b_plan / 2.0),
        (a_plan / 2.0, -b_plan / 2.0),
        (-a_plan / 2.0, -b_plan / 2.0),
        (-a_plan / 2.0, b_plan / 2.0),
    ];
    let mut bases = Vec::new();
    let mut tops = Vec::new();
    for (i, (x, y)) in corners.iter().enumerate() {
        let base = i as u32 + 1;
        let top = i as u32 + 5;
        m.add_node(base, [*x, *y, 0.0]).unwrap();
        m.add_node(top, [*x, *y, c.h]).unwrap();
        bases.push(base);
        tops.push(top);
    }
    for (i, (&b, &t)) in bases.iter().zip(tops.iter()).enumerate() {
        m.add_element(Box::new(Frame3D::new(
            i as u32 + 1,
            [b, t],
            c.e,
            c.nu,
            c.area(),
            c.inertia(),
            c.inertia(),
            c.j,
        )))
        .unwrap();
        m.fix(b, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let cid = if diaphragm {
        Some(
            m.add_rigid_diaphragm(&tops, DiaphragmPlane::XY, None)
                .unwrap(),
        )
    } else {
        None
    };
    (m, tops, bases, cid)
}

/// 向心侧推 `P`（加在控制节点 `Tx` 上）：
///
/// * 四个柱顶水平位移**相等**（`1e-12`）且等于控制节点的刚体平移 `Tx`；
/// * 顶点位移 = `P/(4·k_col)`（解析，`1e-9`）；
/// * 每根柱底承担 `P/4` 的 x 向反力，总和 `−P`；
/// * 与"面内刚度极大的杆系楼板"对比 `< 1e-6`。
#[test]
fn rigid_diaphragm_four_columns_translation() {
    let c = Column::new();
    let p = 1000.0;
    let (mut m, tops, bases, cid) = four_columns(true);
    let cid = cid.unwrap();
    // 楼板的水平支承钉在控制节点上（正确的建模姿势：不要再 fix 从节点）
    m.fix(cid, &[1]).unwrap(); // Ty = 0，避免 y 向刚体位移
    let mut loads = Loads::new();
    loads.insert((cid, 0), p);

    let r = solve_linear(&m, &loads).unwrap();
    let u = p / (4.0 * c.k_lat());

    // 控制节点的 Tx = 刚体平移
    assert_rel(
        r.displacements[dof(&m, cid, 0)],
        u,
        1e-9,
        "控制节点 Tx = P/(4k)",
    );
    let u_top0 = r.displacements[dof(&m, tops[0], 0)];

    for &t in &tops {
        let base = dof(&m, t, 0);
        assert_rel(r.displacements[base], u, 1e-9, "柱顶 u_x = 刚体平移");
        // 各柱顶之间**相等**：以 1e-12 相对误差比较
        assert_rel(r.displacements[base], u_top0, 1e-12, "各柱顶水平位移相等");
        assert_abs(
            r.displacements[base + 1],
            0.0,
            1e-15 * u,
            "无扭转 ⇒ u_y = 0",
        );
        // 面外转动不受约束、无扭矩 ⇒ 数值为 0；面外平动同样自由
        assert_abs(r.displacements[base + 5], 0.0, 1e-14, "无扭矩 ⇒ θ_z = 0");
        assert_abs(
            r.displacements[base + 2],
            0.0,
            1e-14,
            "u_z 不受约束且无竖向荷载",
        );
    }

    // 柱底反力分配：每根 P/4（对称），总和 −P
    let mut sum = 0.0;
    for &b in &bases {
        let rb = r.reactions[dof(&m, b, 0)];
        assert_rel(rb, -p / 4.0, 1e-10, "每根柱底 x 向反力 = −P/4");
        sum += rb;
    }
    assert_rel(sum, -p, 1e-11, "柱底反力总和 = −P");
    // 纯 x 向侧推：柱底竖向反力、绕 x/绕 z 力矩反力为 0；
    // 绕 y 的**弯矩**反力非零（柱底嵌固，承受倾覆弯矩），不算反力分配的一部分。
    for &b in &bases {
        for comp in [1usize, 2, 3, 5] {
            assert_abs(
                r.reactions[dof(&m, b, comp)],
                0.0,
                1e-10 * p,
                "纯侧推：该分量柱底反力为 0",
            );
        }
        assert!(
            r.reactions[dof(&m, b, 4)].abs() > 0.0,
            "柱底倾覆弯矩反力应非零"
        );
    }

    // ---- 对比：用"面内刚度极大的杆系楼板"模拟刚性楼板 ----
    //
    // 只用 `ncomp = 2` 的桁架杆（仅 x/y 分量）⇒ 只提供面内刚度，
    // **不约束**柱顶的面外转动 θ_x/θ_y，与刚性楼板假定等价。
    let (mut mb, tops_b, _, _) = four_columns(false);
    let brace_a = 1.0e3;
    let edges = [(0usize, 1usize), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)];
    for (i, &(u0, u1)) in edges.iter().enumerate() {
        mb.add_element(Box::new(Truss::new(
            100 + i as u32,
            [tops_b[u0], tops_b[u1]],
            Column::E,
            brace_a,
            2,
        )))
        .unwrap();
    }
    let mut loads_b = Loads::new();
    for &t in &tops_b {
        loads_b.insert((t, 0), p / 4.0);
    }
    let rb = solve_linear(&mb, &loads_b).unwrap();
    let u_beam = rb.displacements[dof(&mb, tops_b[0], 0)];
    // 杆系楼板刚度有限 ⇒ 位移略大；取 EA = 1e3 时差 ~3e-7（远小于 1e-6）
    assert_rel(u_beam, u, 1e-6, "与面内刚度极大的杆系楼板一致");
    // 各柱顶位移仍然相等（杆系楼板面内近似刚性）
    for &t in &tops_b {
        assert_rel(
            rb.displacements[dof(&mb, t, 0)],
            u_beam,
            1e-6,
            "杆系楼板各柱顶位移近似相等",
        );
    }
}

/// 刚性楼板的**自由度选择**核对：面内 2 平动 + 面外转动被约束，
/// 法向平动与两个面内转角**不受约束**（可自由变形）。
#[test]
fn rigid_diaphragm_only_constrains_in_plane_dofs() {
    let c = Column::new();
    let (mut m, tops, _, cid) = four_columns(true);
    let cid = cid.unwrap();
    m.fix(cid, &[0, 1]).unwrap();
    // 加一个法向（z）集中力 + 面外力偶：法向平动与面外转动必须能自由动
    let mut loads = Loads::new();
    loads.insert((tops[0], 2), -1000.0);
    loads.insert((tops[0], 3), 500.0);
    let r = solve_linear(&m, &loads).unwrap();
    // 法向平动被柱的轴向刚度支撑，应非零；面外转动被柱的弯曲支撑，应非零
    assert!(
        r.displacements[dof(&m, tops[0], 2)].abs() > 0.0,
        "法向平动不该被楼板约束"
    );
    assert!(
        r.displacements[dof(&m, tops[0], 3)].abs() > 0.0,
        "面内转角 θ_x 不该被楼板约束"
    );
    // 面内位移仍严格等于**刚体运动**（由控制节点的 Tx/Ty/Rz 反算）
    let center = m.node(m.node_pos(cid).unwrap()).xyz;
    let tx = r.displacements[dof(&m, cid, 0)];
    let ty = r.displacements[dof(&m, cid, 1)];
    let rz = r.displacements[dof(&m, cid, 5)];
    let tops_xyz: Vec<[f64; 3]> = tops
        .iter()
        .map(|&t| m.node(m.node_pos(t).unwrap()).xyz)
        .collect();
    for (i, &t) in tops.iter().enumerate() {
        let p = tops_xyz[i];
        let ux = tx - rz * (p[1] - center[1]);
        let uy = ty + rz * (p[0] - center[0]);
        assert_rel(
            r.displacements[dof(&m, t, 0)],
            ux,
            1e-15,
            "面内 u_x = 刚体运动",
        );
        assert_rel(
            r.displacements[dof(&m, t, 1)],
            uy,
            1e-15,
            "面内 u_y = 刚体运动",
        );
    }
    let _ = c;
}

// ==========================================================================
// 3. 刚性楼板扭转
// ==========================================================================

/// 一对力偶（`+P` 在 `(a/2, b/2)`、`−P` 在 `(−a/2, −b/2)`）形成纯扭矩
/// `M_z = −P·b`，楼板做刚体转动。
///
/// 解析（每根柱的侧移刚度 `k_lat`、扭转刚度 `k_tor`，共 4 根）：
///
/// ```text
///   K_θθ = Σ k_lat·((x_i−x_c)² + (y_i−y_c)²) + 4·k_tor
///        = k_lat·(a² + b²) + 4·k_tor
///   θ_z  = M_z / K_θθ
///   u_x,i = −θ_z·(y_i−y_c) ,   u_y,i = +θ_z·(x_i−x_c)
/// ```
#[test]
fn rigid_diaphragm_torsion_is_rigid_rotation() {
    let c = Column::new();
    let p = 1000.0;
    let (mut m, tops, _, cid) = four_columns(true);
    let cid = cid.unwrap();
    m.fix(cid, &[0, 1]).unwrap();
    // 对角两点一对力偶（净力 0，净扭矩 −4P... 见下）
    let mut loads = Loads::new();
    let (n_pp, n_mm) = (tops[0], tops[2]); // (2,2) 与 (−2,−2)
    loads.insert((n_pp, 0), p);
    loads.insert((n_mm, 0), -p);

    let m_z = -2.0 * p * 2.0; // 每个力 M_z = −y·F_x = −2P，两个共 −4P
    assert_eq!(m_z, -4.0 * p);
    let k_theta = c.k_lat() * 32.0 + 4.0 * c.k_tor(); // Σ(x²+y²) = 4·(4+4) = 32
    let theta = m_z / k_theta;

    let r = solve_linear(&m, &loads).unwrap();
    // 控制节点的 Rz 就是楼板转角
    assert_rel(
        r.displacements[dof(&m, cid, 5)],
        theta,
        1e-12,
        "楼板转角 θ_z",
    );
    // 面内平动为 0（纯扭矩）
    assert_abs(
        r.displacements[dof(&m, cid, 0)],
        0.0,
        1e-18,
        "纯扭矩：Tx = 0",
    );
    assert_abs(
        r.displacements[dof(&m, cid, 1)],
        0.0,
        1e-18,
        "纯扭矩：Ty = 0",
    );

    let coords = [(2.0, 2.0), (2.0, -2.0), (-2.0, -2.0), (-2.0, 2.0)];
    for (i, &t) in tops.iter().enumerate() {
        let (x, y) = coords[i];
        let base = dof(&m, t, 0);
        let ux = -theta * y;
        let uy = theta * x;
        assert_rel(r.displacements[base], ux, 1e-12, "u_x 符合刚体转动");
        assert_rel(r.displacements[base + 1], uy, 1e-12, "u_y 符合刚体转动");
        // 转角自由度被约束成楼板转角（逐位回代）
        assert_eq!(
            r.displacements[dof(&m, t, 5)].to_bits(),
            r.displacements[dof(&m, cid, 5)].to_bits(),
            "柱顶 θ_z 应等于楼板转角（逐位）"
        );
    }

    // 整体平衡：Σ 反力 = −Σ 外荷载 = 0（一对力偶自平衡），绕 z 的力矩平衡
    let mut sum_fx = 0.0;
    let mut sum_mz = 0.0;
    for (i, &_t) in tops.iter().enumerate() {
        // 柱底反力在柱底节点（tops 对应 bases: 1..4）
        let b = i as u32 + 1;
        let rb = r.reactions[dof(&m, b, 0)];
        sum_fx += rb;
        let (x, y) = coords[i];
        // 支座反力的力矩 + 柱底弯矩反力（绕 z）
        sum_mz += x * r.reactions[dof(&m, b, 1)] - y * rb + r.reactions[dof(&m, b, 5)];
    }
    assert_abs(sum_fx, 0.0, 1e-9 * p, "纯扭矩：ΣR_x = 0");
    assert_abs(sum_mz, 4.0 * p, 1e-8 * 4.0 * p, "ΣM_z 与外力偶平衡");
}

// ==========================================================================
// 4. 带洞楼板（不参与刚性板的节点）
// ==========================================================================

/// 楼板内有一个**不参与**刚性板的节点（"洞"边上的柔性构件）：它必须能自由
/// 变形，解析解 `u = P/k`；同时刚性楼板的响应完全不受它影响。
#[test]
fn slab_with_hole_node_deforms_freely() {
    let c = Column::new();
    let p = 1000.0;
    let k_hole = 5.0e6;
    let p_hole = 1000.0;

    let (mut m, tops, _, cid) = four_columns(true);
    let cid = cid.unwrap();
    m.fix(cid, &[1]).unwrap();
    // 洞边节点：不在楼板列表里，只挂一根面内弹簧
    let hole = 10u32;
    m.add_node(hole, [1.0, 1.0, c.h]).unwrap();
    m.add_spring(hole, 0, k_hole).unwrap();

    let mut loads = Loads::new();
    loads.insert((cid, 0), p);
    loads.insert((hole, 0), p_hole);
    let r = solve_linear(&m, &loads).unwrap();

    // 洞边节点的位移 = P/k（自由变形，不受楼板约束）
    assert_rel(
        r.displacements[dof(&m, hole, 0)],
        p_hole / k_hole,
        1e-13,
        "洞边节点 u = P/k",
    );
    assert_abs(
        r.displacements[dof(&m, hole, 1)],
        0.0,
        0.0,
        "洞边节点 u_y = 0",
    );
    assert_abs(
        r.displacements[dof(&m, hole, 2)],
        0.0,
        0.0,
        "洞边节点 u_z = 0",
    );

    // 楼板响应与"没有这个节点"的模型一致（两套自由度的系统是解耦的）
    let (mut m0, tops0, _, cid0) = four_columns(true);
    let cid0 = cid0.unwrap();
    m0.fix(cid0, &[1]).unwrap();
    let mut loads0 = Loads::new();
    loads0.insert((cid0, 0), p);
    let r0 = solve_linear(&m0, &loads0).unwrap();
    let u = p / (4.0 * c.k_lat());
    for &t in &tops {
        let b = dof(&m, t, 0);
        let b0 = dof(&m0, t, 0);
        assert_rel(r.displacements[b], u, 1e-12, "带洞楼板柱顶位移不变");
        assert_rel(
            r.displacements[b],
            r0.displacements[b0],
            1e-12,
            "与无洞模型一致",
        );
    }
    let _ = tops0;

    // 洞边节点若**参与了**刚性板，它的位移会被强制成刚体运动（对照）：
    // 用同一个"洞节点 + 弹簧 + 楼板"的模型，但把洞节点列进楼板列表。
    let (mut m_tied, tops_tied, _, _) = four_columns(false);
    m_tied.add_node(11, [1.0, 1.0, c.h]).unwrap();
    m_tied.add_spring(11, 0, k_hole).unwrap();
    let cid_tied = m_tied
        .add_rigid_diaphragm(
            &[tops_tied[0], tops_tied[1], tops_tied[2], tops_tied[3], 11],
            DiaphragmPlane::XY,
            None,
        )
        .unwrap();
    m_tied.fix(cid_tied, &[1]).unwrap();
    let mut loads_tied = Loads::new();
    loads_tied.insert((11, 0), p_hole);
    let r_tied = solve_linear(&m_tied, &loads_tied).unwrap();
    // 依据 MPC 关系从控制节点位移反算洞节点的刚体位移，应与求解结果一致
    let center = m_tied.node(m_tied.node_pos(cid_tied).unwrap()).xyz;
    let tx = r_tied.displacements[dof(&m_tied, cid_tied, 0)];
    let ty = r_tied.displacements[dof(&m_tied, cid_tied, 1)];
    let rz = r_tied.displacements[dof(&m_tied, cid_tied, 5)];
    let ux = tx - rz * (1.0 - center[1]);
    let uy = ty + rz * (1.0 - center[0]);
    assert_rel(
        r_tied.displacements[dof(&m_tied, 11, 0)],
        ux,
        1e-15,
        "参与楼板后 u_x = 刚体运动",
    );
    assert_rel(
        r_tied.displacements[dof(&m_tied, 11, 1)],
        uy,
        1e-15,
        "参与楼板后 u_y = 刚体运动",
    );
    // 与"自由节点"情况明显不同：楼板把它绑住了
    assert!(
        (r_tied.displacements[dof(&m_tied, 11, 0)] - p_hole / k_hole).abs() > 1e-9,
        "参与楼板后位移不该还等于自由弹簧的 P/k"
    );
    // 反力检查：只有弹簧（洞节点）与柱底提供支座
    let mut sum_fx = 0.0;
    for b in 1..=4u32 {
        sum_fx += r_tied.reactions[dof(&m_tied, b, 0)];
    }
    assert_rel(
        sum_fx + r_tied.reactions[dof(&m_tied, 11, 0)],
        -p_hole,
        1e-12,
        "参与楼板后整体平衡 ΣR = −P",
    );
}

// ==========================================================================
// 5. 与弹簧支座 / 指定位移共存
// ==========================================================================

/// `u₃ = u₂` + 节点 2 弹簧 `k_s` + 节点 3（从）弹簧 `k₃` + 节点 3 荷载 `P`。
///
/// 手工凝聚（`u₃ = u₂` 代入后只有 1 个未知量）：
///
/// ```text
///   (EA/L + k_s + k₃)·u = P
///   u = P/(EA/L + k_s + k₃)
///   spring_forces: k_s·u（节点 2）, k₃·u（节点 3）
///   reactions:   −(EA/L)u（固定端）, −k_s·u, −k₃·u  ⇒  ΣR = −P
///   mpc_forces[3] = f_int[3] + k₃·u − P = k₃·u − P
/// ```
#[test]
fn mpc_with_springs_matches_manual_condensation() {
    let (e, a, l) = (200e9, 0.01, 5.0);
    let (k_s, k3, p) = (1.0e8, 2.0e8, 700.0);
    let ku = e * a / l;

    let build = || {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_node(3, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        m.add_spring(2, 0, k_s).unwrap();
        m.add_spring(3, 0, k3).unwrap();
        m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
            .unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((3, 0), p);
    let r = solve_linear(&build(), &loads).unwrap();

    let u = p / (ku + k_s + k3);
    assert_rel(r.displacements[1], u, 1e-12, "主自由度位移（手工凝聚）");
    assert_rel(r.displacements[2], u, 1e-12, "从自由度位移");
    // 弹簧力按**从自由度的实际位移**算
    assert_rel(r.spring_forces[1], k_s * u, 1e-12, "节点 2 弹簧力 k_s·u");
    assert_rel(
        r.spring_forces[2],
        k3 * u,
        1e-13,
        "从节点弹簧力 k₃·u（按实际位移）",
    );
    // 支座反力（含弹簧支座）
    assert_rel(r.reactions[0], -ku * u, 1e-12, "固定端反力 −EA/L·u");
    assert_rel(r.reactions[1], -k_s * u, 1e-12, "弹簧支座反力 −k_s·u");
    assert_rel(r.reactions[2], -k3 * u, 1e-13, "从节点弹簧支座反力 −k₃·u");
    let sum = r.reactions[0] + r.reactions[1] + r.reactions[2];
    assert_rel(sum, -p, 1e-12, "整体平衡 ΣR = −P");
    assert_rel(
        r.mpc_forces[2],
        k3 * u - p,
        1e-12,
        "从自由度约束力 = k₃·u − P",
    );

    // ---- 手工凝聚参考模型：把节点 2/3 合并成一个节点 ----
    let mut m2 = Model::new(1);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [l, 0.0, 0.0]).unwrap();
    m2.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    m2.fix(1, &[0]).unwrap();
    m2.add_spring(2, 0, k_s + k3).unwrap();
    let mut loads2 = Loads::new();
    loads2.insert((2, 0), p);
    let r2 = solve_linear(&m2, &loads2).unwrap();
    assert_rel(
        r.displacements[1],
        r2.displacements[1],
        1e-14,
        "与手工凝聚模型一致",
    );
    assert_rel(r.reactions[0], r2.reactions[0], 1e-14, "固定端反力一致");
    assert_rel(
        r.reactions[1] + r.reactions[2],
        r2.reactions[1],
        1e-14,
        "弹簧支座反力之和一致",
    );
}

/// 指定位移（主自由度）+ 从自由度 + 从节点弹簧 + 荷载：
/// `u₂ = u₃ = δ`，`Q₃ = k₃δ − P`，`R₂ = EA/L·δ + Q₃`，`ΣR = −P`。
#[test]
fn mpc_with_prescribed_master_and_spring() {
    let (e, a, l) = (200e9, 0.01, 5.0);
    let (k3, p, delta) = (2.0e8, 700.0, 1.0e-6);
    let ku = e * a / l;

    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_node(3, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_spring(3, 0, k3).unwrap();
    m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
        .unwrap();
    m.set_constraint(2, 0, delta).unwrap();
    let mut loads = Loads::new();
    loads.insert((3, 0), p);

    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(r.displacements[1], delta, 1e-15, "指定位移（主自由度）");
    assert_rel(r.displacements[2], delta, 1e-15, "从自由度跟随指定位移");
    assert_rel(r.spring_forces[2], k3 * delta, 1e-14, "从节点弹簧力");
    assert_rel(r.mpc_forces[2], k3 * delta - p, 1e-12, "从自由度约束力");

    let q3 = k3 * delta - p;
    assert_rel(r.reactions[0], -ku * delta, 1e-12, "固定端反力 −EA/L·δ");
    assert_rel(
        r.reactions[1],
        ku * delta + q3,
        1e-12,
        "指定位移主自由度反力",
    );
    assert_rel(r.reactions[2], -k3 * delta, 1e-14, "弹簧支座反力 −k₃·δ");
    let sum = r.reactions[0] + r.reactions[1] + r.reactions[2];
    assert_rel(sum, -p, 1e-12, "整体平衡 ΣR = −P");
}

// ==========================================================================
// 6. 循环检测
// ==========================================================================

/// `A→B` 再 `B→A`：第二条插入时必须报 `INVALID_MODEL`；绕过 API 直接写
/// `Model::mpcs` 也要在装配时被拦住（兜底）。
#[test]
fn mpc_cycle_is_rejected() {
    let d = |n: u32| DofRef::new(n, 0);
    let mut m2 = Model::new(1);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m2.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap();
    let err = m2.add_mpc(d(1), &[(d(2), 1.0)], 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(format!("{err}").contains("成环"), "{err}");

    // 绕过 API 直接 push 一个环，求解时必须报错（不让它静默跑出错误结果）
    m2.mpcs.push(fem_core::mpc::MultiPointConstraint {
        slave: m2.dof_index(0, 0),
        masters: vec![(m2.dof_index(1, 0), 1.0)],
        rhs: 0.0,
    });
    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);
    let err = solve_linear(&m2, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(format!("{err}").contains("成环"), "{err}");
}

// ==========================================================================
// 7. 无 MPC 模型逐位不变
// ==========================================================================

/// **改动前采集**的逐位参考值：2D 框架（3 单元、UDL、自重、弹簧、指定位移）。
///
/// 这组数值在引入 MPC 之前用同一模型跑出来（`to_bits`）；只要装配在没有 MPC
/// 时走了与旧版完全相同的代码路径，结果就应逐位不变。
/// 它同时覆盖：单元装配、分布荷载等效节点力、自重、弹簧对角、非零指定位移。
#[test]
fn no_mpc_model_is_bit_identical() {
    let (e, a, i, rho) = (200e9, 0.01, 1.0e-3, 7850.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    m.add_node(4, [15.0, 3.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i).with_density(rho)))
        .unwrap();
    m.add_element(Box::new(
        Frame2D::new(2, [2, 3], e, a, i)
            .with_density(rho)
            .with_udl(-2.0e3),
    ))
    .unwrap();
    m.add_element(Box::new(Frame2D::new(3, [3, 4], e, a, i).with_density(rho)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(4, &[0, 1]).unwrap();
    m.add_spring(2, 1, 4.0e6).unwrap();
    m.set_constraint(3, 1, -1.0e-3).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1000.0);
    loads.insert((4, 0), 500.0);
    let r = solve_linear_with(&m, &loads, 9.81).unwrap();

    let ref_u: [u64; 12] = [
        0,
        0,
        0,
        4550287071266977467,
        13783885855629615911,
        13774450550798447902,
        4554790670894347962,
        13785626545772145148,
        4547085086345267267,
        0,
        0,
        4552538518800999065,
    ];
    let ref_r: [u64; 12] = [
        13902694317626860118,
        4665755049109428315,
        4672579225450628796,
        0,
        4659251377399074712,
        0,
        0,
        13897766065872484476,
        0,
        4679287921033716307,
        4676180673588749871,
        0,
    ];
    let ref_sf: [u64; 12] = [0, 0, 0, 0, 13882623414253850508, 0, 0, 0, 0, 0, 0, 0];
    let ref_m: [u64; 12] = [
        4641108949586673664,
        4641108949586673664,
        0,
        4645612549214044160,
        4645612549214044160,
        0,
        4646186315931921242,
        4646186315931921242,
        0,
        4642256483022427829,
        4642256483022427829,
        0,
    ];
    let ref_ef: [u64; 18] = [
        13902694317626860118,
        4665755049109428315,
        4672579225450628796,
        4679322280772084310,
        13884919334058419178,
        4664032348883114140,
        13902694317626860118,
        4663964266738543542,
        13887404385737889932,
        4679322280772084310,
        4664708466000781592,
        4662171850727519011,
        13903412113906238082,
        4652443432893947584,
        13885543887582294816,
        4680198836566189001,
        4658321280468683328,
        4432104983285989376,
    ];
    let check = |name: &str, got: &[f64], want: &[u64]| {
        assert_eq!(got.len(), want.len(), "{name} 长度");
        for (i, (v, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                v.to_bits(),
                *w,
                "{name}[{i}] 逐位不一致：实际 {v:.17e} ({})，期望位 {w}",
                v.to_bits()
            );
        }
    };
    check("displacements", &r.displacements, &ref_u);
    check("reactions", &r.reactions, &ref_r);
    check("spring_forces", &r.spring_forces, &ref_sf);
    check("mass", &r.mass, &ref_m);
    let mut ef = Vec::new();
    for e in &r.element_forces {
        ef.extend_from_slice(&e.local);
    }
    check("element_forces", &ef, &ref_ef);
    // 无 MPC ⇒ 约束力向量必须全零
    assert!(r.mpc_forces.iter().all(|v| v.to_bits() == 0));
}

// ==========================================================================
// 8. 其它分析入口显式拒绝 MPC
// ==========================================================================

/// 模态 / 瞬态 / 屈曲 / P-Δ / 非线性静力 / 弧长法 / 块 AMG 都必须**显式**
/// 拒绝含 MPC 的模型（`NOT_IMPLEMENTED`），绝不静默忽略约束。
#[test]
fn other_analyses_reject_mpc() {
    let (mut m, _tops, _, cid) = four_columns(true);
    let cid = cid.unwrap();
    m.fix(cid, &[0, 1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((cid, 0), 1000.0);

    let err =
        fem_core::modal::solve_modal(&m, &fem_core::modal::ModalOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solveModal");

    let err = fem_core::transient::solve_transient(
        &m,
        &[],
        &fem_core::transient::TransientOptions {
            dt: 1e-3,
            steps: 2,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solveTransient");

    let err = fem_core::buckling::solve_buckling(
        &m,
        &loads,
        &fem_core::buckling::BucklingOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solveBuckling");

    let err =
        fem_core::pdelta::solve_p_delta(&m, &loads, &fem_core::pdelta::PDeltaOptions::default())
            .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solvePDelta");

    let err = fem_core::nonlinear::solve_static_nonlinear(
        &m,
        &loads,
        &fem_core::nonlinear::NonlinearOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solveNonlinear");

    let err = fem_core::arclength::solve_arc_length(
        &m,
        &loads,
        &fem_core::arclength::ArcLengthOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "solveArcLength");

    // 块 AMG 也拒绝（自然序 AMG 仍然支持，见下一条断言）
    let err = solve_linear_iterative(
        &m,
        &loads,
        &IterativeOptions {
            coarsening: CoarseningKind::NodalBlock,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "块 AMG");

    // 默认 AMG（Ruge–Stüben）在凝聚后的 SPD 系统上可用，且与直接法一致
    let direct = solve_linear(&m, &loads).unwrap();
    let iter = solve_linear_iterative(&m, &loads, &IterativeOptions::default()).unwrap();
    for i in 0..direct.displacements.len() {
        let scale = direct.displacements[i].abs().max(1e-12);
        assert!(
            (iter.displacements[i] - direct.displacements[i]).abs() <= 1e-7 * scale,
            "迭代法位移[{i}] 不一致：{} vs {}",
            iter.displacements[i],
            direct.displacements[i]
        );
    }

    // 无 MPC 时这些入口照常工作（回归：拒绝逻辑不能误伤；模态需要自由自由度上有非零质量）
    let (mut m0, tops0, _, _) = four_columns(false);
    m0.add_nodal_mass(tops0[0], 0, 1000.0).unwrap();
    assert!(fem_core::modal::solve_modal(&m0, &fem_core::modal::ModalOptions::default()).is_ok());
}
