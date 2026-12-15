//! `frame3d` 端部释放（每端 6 个独立开关、共 12 个）的**模型级**验收。
//!
//! 覆盖：
//! * 单端释放各分量的解析/半解析对拍（悬臂、简支梁、单轴拉杆）；
//! * 两端同名平动/扭转释放 ⇒ `INVALID_MODEL` 机构（3 个平动 + 扭转）；
//! * 两端弯曲释放（标准铰）允许且端弯矩 0；
//! * 部分释放节点（梁端铰 + 柱刚接）允许且结果正确（旧版会报 Conflict）；
//! * 全部相邻单元释放：无支座 ⇒ 机构错误；有支座 ⇒ 位移按约束、端力 0；
//! * 荷载凝聚与整体平衡（反力 = 荷载、释放端力 0）；
//! * 端位移出口（`element_end_displacements`）与解析端部转角一致。

use fem_core::analysis::{recover_element_end_displacements, solve_linear, Loads};
use fem_core::element::frame3d::{Frame3D, Releases3D};
use fem_core::model::{DofState, Model};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const B: f64 = 0.30;
const H: f64 = 0.40;
const AREA: f64 = B * H;
const IY: f64 = B * H * H * H / 12.0;
const IZ: f64 = H * B * B * B / 12.0;
const J: f64 = 1.0e-3;
const L: f64 = 5.0;

fn g_mod() -> f64 {
    E / (2.0 * (1.0 + NU))
}
fn as_area() -> f64 {
    5.0 / 6.0 * AREA
}

fn rel(bits: u32) -> Releases3D {
    Releases3D::from_bits(bits).unwrap()
}

fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
    let err = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {got:.12e}，期望 {want:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_near0(got: f64, scale: f64, what: &str) {
    assert!(
        got.abs() <= 1e-9 * scale.max(1e-300),
        "{what}: 实际 {got:.12e}，应 ~0（尺度 {scale:.3e}）"
    );
}

/// 沿 +x 的 Euler–Bernoulli 单元（剪切 ∞，与经典梁闭式解对拍）。
fn eb(id: u32, n1: u32, n2: u32, r1: Releases3D, r2: Releases3D) -> Frame3D {
    Frame3D::new(id, [n1, n2], E, NU, AREA, IY, IZ, J)
        .with_euler_bernoulli()
        .with_releases(r1, r2)
}

#[allow(dead_code)]
fn new_model(n: usize) -> Model {
    let mut m = Model::new(6);
    for i in 1..=n {
        m.add_node(i as u32, [(i - 1) as f64 * L / ((n - 1) as f64), 0.0, 0.0])
            .unwrap();
    }
    m
}

fn load(m: Model, comps: &[(u32, usize, f64)]) -> (Model, Loads) {
    let mut loads = Loads::new();
    for &(node, comp, v) in comps {
        loads.insert((node, comp), v);
    }
    m.check_release_mechanisms().unwrap();
    (m, loads)
}

// ======================================================================
// 1. 简支梁（两端铰） + UDL：位移/转角/内力/反力全解析
// ======================================================================

/// 2 单元简支梁，两端只约束平动（转角 Released 且**无支座** —— 必须允许，
/// 这是标准铰接模型），均布荷载 +v（SAP2000 下为全局 +Z，绕 w=-Y 弯曲）。
///
/// * 跨中挠度 `5qL⁴/(384EIz)`；
/// * 支座转角 `±qL³/(24EIz)` —— 节点自由度上恒为 0（不进入方程组），
///   必须由 `element_end_displacements` 给出；
/// * 两端弯矩 0；ΣR_z = −qL（+Z 荷载 ⇒ 支座反力 −Z）。
#[test]
fn simply_supported_two_element_beam_udl() {
    let q = 12_000.0; // +v (+Z), N/m
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x20), rel(0)).with_udl(q, 0.0)))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0x20)).with_udl(q, 0.0)))
        .unwrap();
    // 只约束平动 + 扭转（rx）：绕 w(-Y) 的弯曲转角（全局 ry = 4）不约束。
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let (m, loads) = load(m, &[]);

    let states = m.dof_states().unwrap();
    assert_eq!(
        states[0][4],
        DofState::Released,
        "支座全局 ry(局部 rw) 应 Released"
    );
    assert_eq!(
        states[2][4],
        DofState::Released,
        "支座全局 ry(局部 rw) 应 Released"
    );

    let r = solve_linear(&m, &loads).expect("简支梁（两端铰）应求解成功");

    // 跨中挠度（+v = +Z）
    let v_mid = r.displacements[6 + 2];
    assert_rel(
        v_mid,
        5.0 * q * L.powi(4) / (384.0 * E * IZ),
        1e-9,
        "跨中挠度",
    );
    // 支座反力：+Z 荷载 ⇒ 反力 −qL/2
    assert_rel(r.reactions[2], -q * L / 2.0, 1e-9, "左支座 R_z");
    assert_rel(r.reactions[2 * 6 + 2], -q * L / 2.0, 1e-9, "右支座 R_z");

    // 端力：释放端弯矩为 0；跨中节点弯矩非零（传递）
    assert_near0(r.element_forces[0].local[5], q * L * L, "单元 1 i 端弯矩");
    assert_near0(r.element_forces[1].local[11], q * L * L, "单元 2 j 端弯矩");

    // 端位移：支座转角 == 解析斜率（节点位移为 0，端位移才是真值）
    let ed = &r.element_end_displacements;
    assert_eq!(ed.len(), 2);
    assert_near0(r.displacements[4], 1.0, "节点 1 的 ry（Released）");
    assert_rel(
        ed[0].local[5],
        q * L.powi(3) / (24.0 * E * IZ),
        1e-9,
        "左支座端部转角",
    );
    assert_rel(
        ed[1].local[11],
        -q * L.powi(3) / (24.0 * E * IZ),
        1e-9,
        "右支座端部转角",
    );
    // 独立恢复函数与结果字段一致
    let again = recover_element_end_displacements(&m, &r.displacements).unwrap();
    for (a, b) in ed.iter().zip(again.iter()) {
        assert_eq!(a.element_id, b.element_id);
        for (x, y) in a.local.iter().zip(b.local.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

/// 2 单元简支梁 + 跨中集中荷载：挠度 `PL³/(48EIz)`、反力各 `P/2`、端弯矩 0。
#[test]
fn simply_supported_two_element_beam_point_load() {
    let p = 20_000.0; // 向下（全局 −Z = 局部 −v）
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x20), rel(0))))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0x20))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let (m, loads) = load(m, &[(2, 2, -p)]);

    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(
        r.displacements[6 + 2],
        -p * L.powi(3) / (48.0 * E * IZ),
        1e-9,
        "跨中挠度",
    );
    assert_rel(r.reactions[2], p / 2.0, 1e-9, "左支座 R_z");
    assert_rel(r.reactions[2 * 6 + 2], p / 2.0, 1e-9, "右支座 R_z");
    // 整体平衡：ΣR_z = P（荷载经凝聚分配到两支座，未丢）
    let sum: f64 = (0..3).map(|n| r.reactions[n * 6 + 2]).sum();
    assert_rel(sum, p, 1e-10, "ΣR_z");
    assert_near0(r.element_forces[0].local[5], p * L, "单元 1 i 端弯矩");
    assert_near0(r.element_forces[1].local[11], p * L, "单元 2 j 端弯矩");
}

// ======================================================================
// 2. 单端释放各分量（悬臂/半解析）
// ======================================================================

/// 悬臂 + j 端释放 bend_y（绕局部 v=+Z 弯矩）+ 端部全局 −Y（局部 +w）向荷载：
/// 自由端弯矩本来为 0 ⇒ 释放是 no-op；端点挠度仍为 Timoshenko 解析解。
#[test]
fn cantilever_tip_bend_y_release_is_noop() {
    let p = 5_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, NU, AREA, IY, IZ, J).with_releases(rel(0), rel(0x10)),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[(2, 1, -p)]);

    let r = solve_linear(&m, &loads).unwrap();
    let expect = -(p * L.powi(3) / (3.0 * E * IY) + p * L / (g_mod() * as_area()));
    assert_rel(
        r.displacements[6 + 1],
        expect,
        1e-10,
        "悬臂端点 -w (全局 Y)",
    );
    assert_near0(r.element_forces[0].local[10], p * L, "释放端 M_v");
    // 端点 rv == 解析转角（端位移出口；全局 rz = 5 为 Released 恒 0）
    assert_near0(r.displacements[6 + 5], 1.0, "节点 2 的全局 rz（Released）");
    assert_rel(
        r.element_end_displacements[0].local[10],
        -p * L * L / (2.0 * E * IY),
        1e-9,
        "端点 rv",
    );
}

/// 悬臂 + j 端释放 bend_z（绕局部 w=-Y 弯矩）+ 端部全局 −Z（局部 −v）向荷载：同样的 no-op + 解析挠度。
#[test]
fn cantilever_tip_bend_z_release_is_noop() {
    let p = 5_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame3D::new(1, [1, 2], E, NU, AREA, IY, IZ, J).with_releases(rel(0), rel(0x20)),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[(2, 2, -p)]);
    let r = solve_linear(&m, &loads).unwrap();
    let expect = -(p * L.powi(3) / (3.0 * E * IZ) + p * L / (g_mod() * as_area()));
    assert_rel(r.displacements[6 + 2], expect, 1e-10, "悬臂端点 v (全局 Z)");
    assert_near0(r.element_forces[0].local[11], p * L, "释放端 M_w");
    assert_rel(
        r.element_end_displacements[0].local[11],
        -p * L * L / (2.0 * E * IZ),
        1e-9,
        "端点 rw",
    );
}

/// 单端 **shear_y**（局部 v = +Z）释放 + 保留端 Z 向被约束：
/// 构件不能再传 v 向力（两端剪力都为零），只剩 `rw1–rw2` 的弯矩偶；
/// 施加绕 w 的端弯矩（全局 −Y）⇒ 端转角 `ML/(EIz)`，释放端剪力 0。
#[test]
fn shear_y_release_leaves_moment_couple_only() {
    let mom = 8_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x02), rel(0))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 保留端（j）局部 v（全局 Z = 2）平动必须约束，否则该方向无刚度
    m.fix(2, &[2]).unwrap();
    let (m, loads) = load(m, &[(2, 4, -mom)]); // 全局 -Y = 局部 +w

    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(
        -r.displacements[6 + 4],
        mom * L / (E * IZ),
        1e-9,
        "保留端 rw（弯矩偶刚度 EIz/L）",
    );
    let local = &r.element_forces[0].local;
    assert_near0(local[1], mom, "释放端剪力 V_v1");
    assert_near0(local[7], mom, "保留端剪力 V_v2");
    assert_rel(local[5], -mom, 1e-9, "i 端弯矩 M_w");
    assert_rel(local[11], mom, 1e-9, "j 端弯矩 M_w");
}

/// 单端 **shear_z**（局部 w = -Y）释放 + 保留端 Y 向被约束：与 shear_y 对偶。
#[test]
fn shear_z_release_leaves_moment_couple_only() {
    let mom = 8_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x04), rel(0))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[1]).unwrap();
    let (m, loads) = load(m, &[(2, 5, mom)]); // 全局 +Z = 局部 +v
    let r = solve_linear(&m, &loads).unwrap();
    assert_rel(
        r.displacements[6 + 5],
        mom * L / (E * IY),
        1e-9,
        "保留端 rv（弯矩偶刚度 EIy/L）",
    );
    let local = &r.element_forces[0].local;
    assert_near0(local[2], mom, "释放端剪力 V_w1");
    assert_near0(local[8], mom, "保留端剪力 V_w2");
}

/// 单端 **axial** 释放 + 两端固定：杆件不能传轴力（两端轴力都 0），
/// 施加轴向端荷载时由支座直接平衡（这里用两端固定 + 温度/初应变验证 0 端力）。
#[test]
fn axial_release_at_one_end_carries_no_axial_force() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    let el = Frame3D::new(1, [1, 2], E, NU, AREA, IY, IZ, J)
        .with_releases(rel(0x01), rel(0))
        // 均匀升温：若轴力能传递会产生 N；释放后应为 0
        .with_thermal_expansion(1.2e-5)
        .with_temperature(30.0, 0.0);
    m.add_element(Box::new(el)).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[]);
    let r = solve_linear(&m, &loads).unwrap();
    assert_near0(
        r.element_forces[0].local[0],
        E * AREA * 1.2e-5 * 30.0,
        "i 端轴力",
    );
    assert_near0(
        r.element_forces[0].local[6],
        E * AREA * 1.2e-5 * 30.0,
        "j 端轴力",
    );
    // 释放端内部位移 = 自由热伸长 αΔtL（另一端固定、本端释放）
    // 节点 2 固定 ⇒ 自由膨胀时节点 1 端沿 −x 移动 αΔtL（u_b 为负）
    assert_rel(
        r.element_end_displacements[0].local[0],
        -1.2e-5 * 30.0 * L,
        1e-9,
        "释放端轴向位移 u_b",
    );
}

// ======================================================================
// 3. 机构限制
// ======================================================================

/// 两端同时释放同一平动分量 / 扭转 ⇒ 建模期 `INVALID_MODEL`。
#[test]
fn double_translation_or_torsion_release_is_invalid_model() {
    for (bits, name) in [(0x01u32, "ux"), (0x02, "uy"), (0x04, "uz"), (0x08, "rx")] {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [L, 0.0, 0.0]).unwrap();
        let err = m
            .add_element(Box::new(eb(1, 1, 2, rel(bits), rel(bits))))
            .unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "0x{bits:X} 应拒绝");
        let msg = format!("{err}");
        assert!(msg.contains("机构"), "0x{bits:X} 应说明机构：{msg}");
        assert!(msg.contains(name), "0x{bits:X} 消息应含分量 {name}：{msg}");
    }
}

/// 全部相邻单元释放 + 无支座 ⇒ 机构（`INVALID_MODEL`），消息含节点/分量/单元；
/// 加支座后允许：位移按约束 0、释放端力 0。
#[test]
fn all_adjacent_release_without_support_is_mechanism() {
    // 两根共线杆在节点 2 处都释放轴向 ⇒ 节点 2 沿 x 无任何刚度
    let build = || {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(eb(1, 1, 2, rel(0), rel(0x01))))
            .unwrap();
        m.add_element(Box::new(eb(2, 2, 3, rel(0x01), rel(0))))
            .unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };
    let m = build();
    let loads = Loads::new();
    let err = solve_linear(&m, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = format!("{err}");
    for needle in ["节点 2", "ux", "机构", "1", "2"] {
        assert!(msg.contains(needle), "机构消息应含 {needle}：{msg}");
    }

    // 有支座（约束 0）⇒ 允许；释放端轴力恒 0
    let mut m = build();
    m.fix(2, &[0]).unwrap();
    let states = m.dof_states().unwrap();
    assert_eq!(states[1][0], DofState::Released);
    let p = 3_000.0;
    let (m, loads) = load(m, &[(2, 1, -p)]);
    let r = solve_linear(&m, &loads).expect("有支座的 Released 自由度应允许");
    assert_near0(
        r.element_forces[0].local[6],
        E * AREA / 5.0,
        "单元 1 j 端轴力",
    );
    assert_near0(
        r.element_forces[1].local[0],
        E * AREA / 5.0,
        "单元 2 i 端轴力",
    );
    // 横向荷载仍由两根悬臂梁分担，整体平衡
    let sum: f64 = (0..3).map(|n| r.reactions[n * 6 + 1]).sum();
    assert_rel(sum, p, 1e-9, "ΣR_y");
}

/// 两端弯曲释放（标准铰）允许，且端弯矩 0（单元级 + 模型级）。
#[test]
fn both_end_bending_release_is_allowed() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x30), rel(0x30))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[]);
    let r = solve_linear(&m, &loads).unwrap();
    let local = &r.element_forces[0].local;
    for i in [4, 5, 10, 11] {
        assert_near0(local[i], 1.0, &format!("两端弯曲释放后端弯矩[{i}]"));
    }
}

// ======================================================================
// 4. 部分释放节点（梁端铰接 + 柱刚接）—— 旧实现会报 Conflict
// ======================================================================

#[test]
fn partial_release_beam_hinge_column_rigid() {
    let h = 3.0;
    let p = 10_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // 柱脚
    m.add_node(2, [0.0, 0.0, h]).unwrap(); // 梁柱节点
    m.add_node(3, [4.0, 0.0, h]).unwrap(); // 梁远端（支座）
                                           // 柱：刚接
    m.add_element(Box::new(Frame3D::new(10, [1, 2], E, NU, AREA, IY, IZ, J)))
        .unwrap();
    // 梁：i 端（节点 2）铰接（释放绕 z 弯矩）
    m.add_element(Box::new(eb(20, 2, 3, rel(0x20), rel(0))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[(2, 1, -p)]);

    let states = m.dof_states().unwrap();
    assert_eq!(
        states[1][4],
        DofState::Conflict,
        "梁铰(rw=全局ry) + 柱刚接 = Conflict（合法铰接节点）"
    );

    let r = solve_linear(&m, &loads).expect("部分释放节点应允许（旧版报 Conflict）");
    // 梁 i 端弯矩 0；柱顶承担弯矩/剪力（非零）
    assert_near0(r.element_forces[1].local[5], p * 4.0, "梁 i 端弯矩");
    let column_top = &r.element_forces[0].local;
    assert!(
        column_top[3..6].iter().any(|v| v.abs() > 1e-6 * p),
        "柱顶应承担非零弯矩：{column_top:?}"
    );
    // 整体平衡
    let sum: f64 = (0..3).map(|n| r.reactions[n * 6 + 1]).sum();
    assert_rel(sum, p, 1e-9, "ΣR_y");
}

/// 部分释放 + 扭转：两根共线轴在节点 2 处一根释放扭转、另一根刚性；
/// 施加扭矩 T 只由刚性轴承担，扭转角 `TL/(GJ)`，释放端扭矩 0。
#[test]
fn partial_release_torsion_transfers_only_through_rigid_member() {
    let t = 4_000.0;
    let l1 = 2.0;
    let l2 = 3.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l1, 0.0, 0.0]).unwrap();
    m.add_node(3, [l1 + l2, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0), rel(0x08))))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
    let (m, loads) = load(m, &[(2, 3, t)]);

    let states = m.dof_states().unwrap();
    assert_eq!(states[1][3], DofState::Conflict, "扭转 = 部分释放");

    let r = solve_linear(&m, &loads).unwrap();
    let gj = g_mod() * J;
    assert_rel(
        r.displacements[6 + 3],
        t * l2 / gj,
        1e-9,
        "节点 2 扭转角（仅刚性轴提供刚度）",
    );
    assert_near0(r.element_forces[0].local[9], t, "释放端扭矩");
    assert_rel(r.element_forces[1].local[3], t, 1e-9, "刚性轴 i 端扭矩");
}

// ======================================================================
// 5. Released + 支座约束语义
// ======================================================================

/// 全部相邻单元释放 + **支座约束 0** ⇒ 允许：位移按约束 0、端力 0；
/// 非零指定位移对这种自由度没有力学意义 ⇒ 显式 `INVALID_MODEL`。
#[test]
fn released_dof_with_support_constraint() {
    let q = 10_000.0;
    let build = || {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [L, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(eb(1, 1, 2, rel(0x20), rel(0)).with_udl(q, 0.0)))
            .unwrap();
        m.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0x20)).with_udl(q, 0.0)))
            .unwrap();
        m
    };
    // 支座同时约束转角（Released + 约束 0）：允许，端弯矩仍 0
    let mut m = build();
    m.fix(1, &[0, 1, 2, 3, 4]).unwrap();
    m.fix(3, &[0, 1, 2, 3, 4]).unwrap();
    let (m, loads) = load(m, &[]);
    let r = solve_linear(&m, &loads).unwrap();
    assert_near0(r.displacements[4], 1.0, "支座 ry 应按约束 = 0");
    assert_near0(r.element_forces[0].local[5], q * L * L, "i 端弯矩（释放）");
    assert_near0(r.element_forces[1].local[11], q * L * L, "j 端弯矩（释放）");

    // 非零指定位移：该自由度已被凝聚，显式拒绝
    let mut m = build();
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    m.set_constraint(1, 4, 1e-3).unwrap();
    let err = solve_linear(&m, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(
        format!("{err}").contains("指定位移"),
        "非零指定位移应显式拒绝：{err}"
    );
}

/// `Released` + **弹簧支座**：弹簧给该自由度独立刚度（进入方程组），
/// 构件释放端内力仍为 0。
#[test]
fn released_dof_with_spring_support() {
    let k = 2.0e6; // N/m
    let p = 4_000.0;
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [10.0, 0.0, 0.0]).unwrap();
    // 两根共线杆在节点 2 都释放轴向：节点 2 的 ux 没有单元刚度
    m.add_element(Box::new(eb(1, 1, 2, rel(0), rel(0x01))))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0x01), rel(0))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 只给节点 2 的 ux 一根弹簧：位移 = P/k，两根杆轴力仍为 0
    m.add_spring(2, 0, k).unwrap();
    let (m, loads) = load(m, &[(2, 0, p)]);
    let states = m.dof_states().unwrap();
    assert_eq!(states[1][0], DofState::Released);
    let r = solve_linear(&m, &loads).expect("Released + 弹簧应允许");
    assert_rel(r.displacements[6], p / k, 1e-12, "弹簧位移");
    assert_rel(r.spring_forces[6], p, 1e-12, "弹簧力");
    assert_near0(r.element_forces[0].local[6], p, "单元 1 j 端轴力");
    assert_near0(r.element_forces[1].local[0], p, "单元 2 i 端轴力");
}
