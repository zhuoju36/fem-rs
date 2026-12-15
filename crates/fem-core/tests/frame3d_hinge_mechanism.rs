//! **内部铰 + 支座转角自由 = 机构**的回归验收（`fix-hinge-singular`）。
//!
//! ## 背景
//!
//! 两单元简支梁在中间节点两侧单元**同时释放弯曲**（内部铰），且两端支座的
//! 转角又都自由时，精确的线性刚度矩阵是**奇异**的：
//!
//! * 每半跨都是"两端无弯矩"的构件 —— 单元静力凝聚后横向刚度秩 1；
//! * 两个半跨在中间节点共用竖向位移、在支座处各自可自由转动 ⇒ 结构可以像
//!   "折尺"一样整体折叠（三铰共线机构）。
//!
//! 旧实现里这个模型会让稀疏 LU / LDLᵀ 在浮点舍入后**成功分解**，抛出
//! `1e11` 量级的伪位移且不报机构。本文件验收修复后的行为：
//!
//! 1. 三铰共线（内部铰 + 两端支座转角自由）⇒ `INVALID_MODEL`，消息含
//!    节点 / 自由度 / 相邻单元与可操作建议；直接法、LDLᵀ、复用分解都同一口径；
//! 2. 两端都铰的单元（横向刚度为 0）同样显式报机构，不再静默给出伪解；
//! 3. **有限且正确**的对照模型：
//!    * 内部铰 + 至少一个支座转动约束（固端-铰-铰）⇒ 均布荷载跨中挠度
//!      `7qL⁴/(384EIz)`（每跨长 `L/2`，Euler–Bernoulli 解析解）；
//!    * 只在支座端释放弯曲的简支梁（中间节点连续）⇒ `5qL⁴/(384EIz)` /
//!      `PL³/(48EIz)`（既有 `frame3d_releases.rs` 已覆盖，这里做交叉引用）；
//! 4. 单侧内部释放（另一侧连续）是**正常**模型，结果有限且释放端弯矩为 0。

use fem_core::analysis::{
    assemble_and_factor, recover_element_end_displacements, solve_linear, solve_linear_ldlt, Loads,
};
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
const Q: f64 = 12_000.0;

fn rel(bits: u32) -> Releases3D {
    Releases3D::from_bits(bits).unwrap()
}

/// Euler–Bernoulli 单元（剪切 ∞）—— 与经典梁闭式解对拍。
fn eb(id: u32, n1: u32, n2: u32, r1: Releases3D, r2: Releases3D) -> Frame3D {
    Frame3D::new(id, [n1, n2], E, NU, AREA, IY, IZ, J)
        .with_euler_bernoulli()
        .with_releases(r1, r2)
}

/// Timoshenko 单元（wasm `addFrame3D` 默认，含剪切变形）。
fn timo(id: u32, n1: u32, n2: u32, r1: Releases3D, r2: Releases3D) -> Frame3D {
    Frame3D::new(id, [n1, n2], E, NU, AREA, IY, IZ, J).with_releases(r1, r2)
}

/// 两单元梁 A–M–B（M 在跨中）+ 分布荷载（+y）。
fn two_element_beam<F>(make: F, mid_release: u32, udl: bool) -> Model
where
    F: Fn(u32, u32, u32, Releases3D, Releases3D) -> Frame3D,
{
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    let mut e1 = make(1, 1, 2, rel(0), rel(mid_release));
    let mut e2 = make(2, 2, 3, rel(mid_release), rel(0));
    if udl {
        e1 = e1.with_udl(Q, 0.0);
        e2 = e2.with_udl(Q, 0.0);
    }
    m.add_element(Box::new(e1)).unwrap();
    m.add_element(Box::new(e2)).unwrap();
    m
}

fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
    let err = (got - want).abs() / want.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {got:.12e}，期望 {want:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_mechanism(err: fem_core::error::FemError, what: &str) {
    assert_eq!(
        err.code(),
        "INVALID_MODEL",
        "{what}: 机构应报 INVALID_MODEL"
    );
    let msg = format!("{err}");
    for needle in ["机构", "节点 2", "相邻单元", "三铰共线", "建议"] {
        assert!(
            msg.contains(needle),
            "{what}: 机构消息应含「{needle}」：{msg}"
        );
    }
}

// ======================================================================
// 1. 机构：内部铰 + 两端支座转角自由（旧版静默给出 1e11 伪解）
// ======================================================================

/// **核心复现**：3D 两单元梁，M 端两侧都释放弯曲（球铰 `ry+rz`），
/// 支座只约束平动 + 扭转 `rx`（弯曲转角全自由）——三铰共线机构。
///
/// 旧行为：默认稀疏 LU 返回 `1.68e12` 量级位移、`Ok`；LDLᵀ 也返回
/// `1.57e12`。修复后：直接法 / LDLᵀ / 复用分解都 `INVALID_MODEL`。
#[test]
fn internal_hinge_with_free_support_rotations_is_mechanism() {
    for (what, make) in [
        (
            "EB",
            eb as fn(u32, u32, u32, Releases3D, Releases3D) -> Frame3D,
        ),
        ("Timo", timo),
    ] {
        // 均布荷载
        let mut m = two_element_beam(make, 0x30, true);
        m.fix(1, &[0, 1, 2, 3]).unwrap();
        m.fix(3, &[0, 1, 2, 3]).unwrap();
        let states = m.dof_states().unwrap();
        assert_eq!(states[1][4], DofState::Released);
        assert_eq!(states[1][5], DofState::Released);
        let loads = Loads::new();

        assert_mechanism(
            solve_linear(&m, &loads).unwrap_err(),
            &format!("{what} 直接法（均布）"),
        );
        assert_mechanism(
            solve_linear_ldlt(&m, &loads).unwrap_err(),
            &format!("{what} LDLᵀ（均布）"),
        );
        assert_mechanism(
            assemble_and_factor(&m, 0.0)
                .err()
                .expect("FactoredSystem 应拒绝机构"),
            &format!("{what} FactoredSystem（均布）"),
        );

        // 跨中集中荷载同样是机构（与荷载大小/方向无关）
        let mut loads = Loads::new();
        loads.insert((2, 1), -50_000.0);
        assert_mechanism(
            solve_linear(&m, &loads).unwrap_err(),
            &format!("{what} 直接法（集中力）"),
        );
    }
}

/// 只释放一个弯曲分量（`rz`）也足够形成三铰共线机构：
/// 这说明 bug 与"是否 `ry+rz` 全释放"无关，而是**转动自由度被释放/自由**的
/// 组合问题。
#[test]
fn internal_hinge_single_bending_axis_is_still_mechanism() {
    let mut m = two_element_beam(eb, 0x20, true);
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let err = solve_linear(&m, &Loads::new()).unwrap_err();
    assert_mechanism(err, "单轴内部铰");
}

/// 两端都铰的单元（每个单元横向刚度为 0）也是机构：不能静默返回伪解。
#[test]
fn elements_hinged_at_both_ends_are_mechanism() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x30), rel(0x30))))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0x30), rel(0x30))))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1.0e4);
    let err = solve_linear(&m, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = format!("{err}");
    for needle in ["机构", "相邻单元", "建议"] {
        assert!(msg.contains(needle), "应含「{needle}」：{msg}");
    }
}

// ======================================================================
// 2. 有限正确：内部铰 + 一个支座转动约束（固端-铰-铰）
// ======================================================================

/// **解析对拍**：左端固接（`rz` 约束）、中间内部铰、右端简支（`rz` 自由）的
/// 两单元梁，均布荷载 `q`（+y）。每跨长 `l = L/2`。
///
/// 右跨是静定简支跨，铰处剪力 `V = ql/2`；左跨即"固端悬臂 + 端部集中力
/// `ql/2`"，故跨中（铰）挠度
///
/// ```text
///   v_M = q·l⁴/(8EI) + (q·l/2)·l³/(3EI) = 7·q·l⁴/(24EI) = 7·q·L⁴/(384EI)
/// ```
///
/// 反力 `V_A = 3qL/4`、`V_B = qL/4`（+y 荷载 ⇒ 反力 −y）。
#[test]
fn internal_hinge_with_one_fixed_support_rotation_matches_analytic() {
    let mut m = two_element_beam(eb, 0x20, true);
    // 左端：平动 + 扭转 + 全局 ry(4)（绕局部 w 转动约束）；右端：平动 + 扭转（全局 ry 自由）。
    m.fix(1, &[0, 1, 2, 3, 4]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let loads = Loads::new();

    let r = solve_linear(&m, &loads).expect("固端-铰-铰模型应有限可解");
    let want = 7.0 * Q * L.powi(4) / (384.0 * E * IZ);
    assert_rel(r.displacements[6 + 2], want, 1e-9, "跨中挠度 (7qL⁴/384EI)");
    assert_rel(r.reactions[2], -3.0 * Q * L / 4.0, 1e-9, "左支座 R_z");
    assert_rel(r.reactions[2 * 6 + 2], -Q * L / 4.0, 1e-9, "右支座 R_z");
    // 铰接端弯矩为 0；右支座（简支）弯矩为 0。
    assert!(
        r.element_forces[0].local[11].abs() < 1e-6 * Q * L * L,
        "左跨 j 端（铰）弯矩应为 0：{}",
        r.element_forces[0].local[11]
    );
    assert!(
        r.element_forces[1].local[5].abs() < 1e-6 * Q * L * L,
        "右跨 i 端（铰）弯矩应为 0：{}",
        r.element_forces[1].local[5]
    );
    // 节点 M 的 rw(全局 ry) 是 Released（不进入方程组），但构件端转角由各自 u_b 回代。
    let ed = &r.element_end_displacements;
    assert!(ed[0].local[11].abs() > 1e-12, "左跨铰端应有非零真实转角");
    assert!(ed[1].local[5].abs() > 1e-12, "右跨铰端应有非零真实转角");
    // 重新独立恢复一次，与结果字段逐位一致。
    let again = recover_element_end_displacements(&m, &r.displacements).unwrap();
    for (a, b) in ed.iter().zip(again.iter()) {
        for (x, y) in a.local.iter().zip(b.local.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

/// 单侧内部释放（左跨在 M 端连续、右跨在 M 端铰接）**不是**机构：只要支座
/// 不提供额外的自由刚体模式，结果有限、回收的铰端弯矩为 0、整体平衡。
#[test]
fn single_sided_internal_release_is_finite() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    // 左跨（1-2）在 M 端连续；右跨（2-3）在 M 端铰接。
    m.add_element(Box::new(eb(1, 1, 2, rel(0), rel(0)).with_udl(Q, 0.0)))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0x20), rel(0)).with_udl(Q, 0.0)))
        .unwrap();
    // 两端固接（若支座转角再自由，该模型同样会退化为机构，见上面的机构测试）。
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&m, &Loads::new()).expect("单侧内部释放应有限可解");
    let u = r.displacements.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    assert!(u < 1.0, "单侧内部释放不应出现巨大伪位移：|u|max = {u:.3e}");
    assert!(
        r.element_forces[1].local[5].abs() < 1e-6 * Q * L * L,
        "右跨 i 端（铰）弯矩应为 0"
    );
    // 整体竖向平衡：ΣR_z = −qL（+v = +Z 荷载）
    let sum: f64 = (0..3).map(|n| r.reactions[n * 6 + 2]).sum();
    assert_rel(sum, -Q * L, 1e-9, "ΣR_z");
}

// ======================================================================
// 3. 对照：只在支座端释放的简支梁（既有的正确模型）
// ======================================================================

/// 只在**支座端**释放弯曲（跨中节点连续）的简支梁仍然给出
/// `5qL⁴/(384EI)` / `PL³/(48EI)` —— 与内部铰机构形成对照，说明修复没有
/// 误杀合法的端部释放简支梁。
#[test]
fn support_hinge_simply_supported_beam_still_matches_analytic() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(eb(1, 1, 2, rel(0x20), rel(0)).with_udl(Q, 0.0)))
        .unwrap();
    m.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0x20)).with_udl(Q, 0.0)))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(3, &[0, 1, 2, 3]).unwrap();
    let r = solve_linear(&m, &Loads::new()).expect("支座铰简支梁应可解");
    assert_rel(
        r.displacements[6 + 2],
        5.0 * Q * L.powi(4) / (384.0 * E * IZ),
        1e-9,
        "简支梁跨中挠度 5qL⁴/384EI",
    );

    // 跨中集中力：PL³/48EI
    let mut loads = Loads::new();
    let p = 20_000.0;
    loads.insert((2, 2), -p);
    let mut m2 = Model::new(6);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m2.add_node(3, [L, 0.0, 0.0]).unwrap();
    m2.add_element(Box::new(eb(1, 1, 2, rel(0x20), rel(0))))
        .unwrap();
    m2.add_element(Box::new(eb(2, 2, 3, rel(0), rel(0x20))))
        .unwrap();
    m2.fix(1, &[0, 1, 2, 3]).unwrap();
    m2.fix(3, &[0, 1, 2, 3]).unwrap();
    let r2 = solve_linear(&m2, &loads).expect("支座铰简支梁应可解");
    assert_rel(
        r2.displacements[6 + 2],
        -p * L.powi(3) / (48.0 * E * IZ),
        1e-9,
        "简支梁跨中挠度 PL³/48EI",
    );
}

/// **2D 框架（ndf=3，dim=2）** 的同型机构也由同一探测兜底：
/// 两单元梁内部铰 + 两端支座只约束平动（θz 自由）⇒ `INVALID_MODEL`。
/// （修复前该模型同样会返回 1e11 量级伪位移。）
#[test]
fn internal_hinge_2d_frame_is_mechanism() {
    use fem_core::element::frame2d::{Frame2D, Releases2D};
    let mut m = Model::new_with_dim(3, 2).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L / 2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Frame2D::new(1, [1, 2], E, AREA, IZ)
            .with_releases(Releases2D::fixed(), Releases2D::hinge())
            .with_udl(Q),
    ))
    .unwrap();
    m.add_element(Box::new(
        Frame2D::new(2, [2, 3], E, AREA, IZ)
            .with_releases(Releases2D::hinge(), Releases2D::fixed())
            .with_udl(Q),
    ))
    .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(3, &[0, 1]).unwrap();
    let err = solve_linear(&m, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = format!("{err}");
    for needle in ["机构", "节点 2", "相邻单元", "建议"] {
        assert!(msg.contains(needle), "2D 机构消息应含「{needle}」：{msg}");
    }
}
