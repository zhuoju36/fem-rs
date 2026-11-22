//! `Truss` 的空间维数语义与 `ndf > 3` 模型（frame3d 体系）的验收测试。
//!
//! ## 缺陷与根因
//!
//! wasm 的 `addTruss` 曾把**模型 ndf** 当作 `Truss::new` 的 `ndim` 传入。
//! `ndim` 同时被当作"空间维数"和"每节点自由度个数"：`ndim = 6` 时
//! `comps = [0..6]`，`tangent` 里 `dx = [f64; 3]` 的写入循环 `for i in 0..6`
//! 在 `i = 3` 处越界 panic（`index out of bounds: the len is 3 but the index is 3`）。
//!
//! 修法：`ndim` 只表示**空间维数**（1/2/3），`comps = 0..ndim` 恒为平动分量；
//! 在 `ndf > 3` 的模型里传 `ndim = 3`（取前 3 个平动）。非法 `ndim` 显式返回
//! `INVALID_MODEL`，不再 panic。wasm 侧改为 `min(ndf, 3)`（与
//! `addTrussCorotational` 一致）。
//!
//! ## 验收编号
//!
//! 1. `six_dof_*`：6 自由度模型里的桁架，`u = PL/(EA)` 对拍；
//! 2. `legacy_2d_*`：2D 桁架行为不变（解析值 1e-12 + 位模式）；
//! 3. `legacy_3d_*`：3D 桁架行为不变（解析值 1e-12 + 位模式）；
//! 4. `mixed_frame3d_*`：frame3d + 桁架支撑，支撑只受轴力；
//! 5. `invalid_*`：`ndim = 0 / 4 / 6` 显式 `INVALID_MODEL`。

use fem_core::analysis::{solve_linear, solve_linear_with, ElementForces, LinearResult, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::error::FemError;
use fem_core::model::Model;

fn rel_err(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-300)
}

fn force_of<'a>(forces: &'a [ElementForces], id: u32) -> &'a [f64] {
    &forces
        .iter()
        .find(|e| e.element_id == id)
        .unwrap_or_else(|| panic!("缺少单元 {id} 的端力"))
        .local
}

/// 6 自由度（frame3d 体系）模型里的单根轴向桁架：`u = PL/(EA)`。
///
/// 节点只有平动分量 0..2 参与桁架；转角分量 3..5 是 `Unused`、自动从方程组
/// 剔除（`n_system_dofs = 6`，而不是 12）。
#[test]
fn six_dof_axial_truss_matches_analytic() {
    let (e, a, l, p) = (200e9, 0.01, 5.0, 1000.0);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
        .unwrap();
    // 转角分量无人使用，不能 fix（会报"约束了无效自由度"）；只约束平动
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let r = solve_linear(&m, &loads).unwrap();
    let expected = p * l / (e * a); // 2.5e-6 m
    assert!(
        rel_err(r.displacements[6], expected) < 1e-12,
        "u = {:?}，期望 {expected:e}",
        r.displacements[6]
    );
    // 只有 2 节点 × 3 平动 = 6 个自由度进入方程组
    assert_eq!(r.n_system_dofs, 6, "转角自由度应被剔除");
    // 支反力与外荷载平衡
    assert!(rel_err(r.reactions[0], -p) < 1e-12);
    assert!(r.reactions[1].abs() < 1e-12 && r.reactions[2].abs() < 1e-12);
}

/// 6 自由度模型里 3D 桁架的自重沿 **-z**（不是转角分量），且集中质量只落在平动上。
#[test]
fn six_dof_truss_self_weight_and_mass_use_translations() {
    let (e, a, l, rho, g) = (200e9, 0.01, 5.0, 7850.0, 9.81);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, l]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3).with_density(rho)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1]).unwrap();

    let r = solve_linear_with(&m, &Loads::new(), g).unwrap();
    // 端部集中重力 P/2 使杆伸长：u = (P/2)·L/(EA) = ρ·g·L²/(2E)（向下为负）
    let expected = -0.5 * rho * g * l * l / e;
    assert!(
        rel_err(r.displacements[8], expected) < 1e-12,
        "u_z = {:?}，期望 {expected:e}",
        r.displacements[8]
    );
    // 质量：两端各一半，且只落在平动分量 0..2 上
    let half = 0.5 * rho * a * l;
    for &d in &[0usize, 1, 2, 6, 7, 8] {
        assert!(
            rel_err(r.mass[d], half) < 1e-15,
            "mass[{d}] = {}，期望 {half}",
            r.mass[d]
        );
    }
    for d in [3usize, 4, 5, 9, 10, 11] {
        assert_eq!(r.mass[d], 0.0, "转角自由度不应有集中质量");
    }
}

/// 2D 桁架（ndf = 2）行为不变：静定三角形解析解（与修复前 1e-12 / 位模式一致）。
#[test]
fn legacy_2d_truss_unchanged() {
    let (e, a) = (200e9, 0.01);
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 3.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 2)))
        .unwrap();
    m.add_element(Box::new(Truss::new(2, [2, 3], e, a, 2)))
        .unwrap();
    m.add_element(Box::new(Truss::new(3, [3, 1], e, a, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();

    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0);
    let r = solve_linear(&m, &loads).unwrap();

    let uy = -1000.0 * 3.0 / (e * a); // -1.5e-6
    let ux = 0.75 * uy; // 杆 2-3 轴力为 0 → C 点沿垂直于 BC 方向运动
    assert!(rel_err(r.displacements[4], ux) < 1e-12, "u_Cx");
    assert!(rel_err(r.displacements[5], uy) < 1e-12, "u_Cy");
    // 修复前（git HEAD）采集的位移位模式：
    //   u_Cx = 0xbeb2dfd694ccab3f, u_Cy = 0xbeb92a737110e454
    assert_eq!(r.displacements[4].to_bits(), 0xbeb2dfd694ccab3f);
    assert_eq!(r.displacements[5].to_bits(), 0xbeb92a737110e454);
}

/// 3D 桁架（ndf = 3）行为不变：斜杆 `u_x = P·L/(E·A·c_x²)`（与修复前 1e-12 / 位模式一致）。
#[test]
fn legacy_3d_truss_unchanged() {
    let (e, a, p) = (200e9, 0.01, 1000.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 4.0, 12.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let r = solve_linear(&m, &loads).unwrap();

    let l = 13.0; // sqrt(3² + 4² + 12²)
    let cx = 3.0 / l;
    let expected = p * l / (e * a * cx * cx);
    assert!(rel_err(r.displacements[3], expected) < 1e-12, "u_x");
    // 修复前（git HEAD）采集的位模式
    assert_eq!(r.displacements[3].to_bits(), 0x3f1fff027a459fec);
    assert_eq!(r.displacements[4], 0.0);
    assert_eq!(r.displacements[5], 0.0);
}

/// 门式刚架（frame3d）+ 交叉支撑（truss）混合模型：
/// 支撑只受轴力、不产生弯矩；与无支撑模型相比侧移显著减小。
#[test]
fn mixed_frame3d_with_x_bracing_braces_are_axial_only() {
    const E: f64 = 2.1e11;
    const A_COL: f64 = 0.01;
    const I: f64 = 8e-5;
    const J: f64 = 1e-4;
    const A_BRACE: f64 = 1e-3;
    const P: f64 = 1000.0;

    // 门式刚架：柱 1-2、4-3，梁 2-3；支撑 1-3、4-2（X 形，几何上交叉但不设交点）。
    fn portal(braced: bool) -> Model {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [0.0, 0.0, 4.0]).unwrap();
        m.add_node(3, [6.0, 0.0, 4.0]).unwrap();
        m.add_node(4, [6.0, 0.0, 0.0]).unwrap();
        for (id, ns) in [(1u32, [1u32, 2u32]), (2, [2, 3]), (3, [4, 3])] {
            m.add_element(Box::new(Frame3D::new(id, ns, E, 0.3, A_COL, I, I, J)))
                .unwrap();
        }
        if braced {
            m.add_element(Box::new(Truss::new(4, [1, 3], E, A_BRACE, 3)))
                .unwrap();
            m.add_element(Box::new(Truss::new(5, [4, 2], E, A_BRACE, 3)))
                .unwrap();
        }
        for base in [1u32, 4] {
            m.fix(base, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        m
    }

    let mut loads = Loads::new();
    loads.insert((2, 0), P);

    let r_braced = solve_linear(&portal(true), &loads).unwrap();
    let r_bare = solve_linear(&portal(false), &loads).unwrap();

    let u_top = |r: &LinearResult| r.displacements[6]; // 节点 2 的 u_x
    assert!(
        u_top(&r_braced).abs() < 0.2 * u_top(&r_bare).abs(),
        "支撑应显著减小侧移：braced = {:e}，bare = {:e}",
        u_top(&r_braced),
        u_top(&r_bare)
    );

    // ---- 支撑只受轴力 ----
    // (单元号, 节点1 位置, 节点2 位置, 节点1→节点2 的几何差)
    for (id, p1, p2, d) in [
        (4u32, 0usize, 2usize, [6.0f64, 0.0, 4.0]),
        (5, 3, 1, [-6.0f64, 0.0, 4.0]),
    ] {
        let f = force_of(&r_braced.element_forces, id);
        assert_eq!(f.len(), 6, "桁架端力应为 2 节点 × 3 平动（无转角分量）");
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let c = [d[0] / l, d[1] / l, d[2] / l];
        let f1 = &f[0..3];
        let f2 = &f[3..6];
        let f1n = (f1[0] * f1[0] + f1[1] * f1[1] + f1[2] * f1[2]).sqrt();
        assert!(f1n > 1.0, "支撑应有可观轴力（否则测试无意义）：{f1n:e}");
        // 两端等值反号
        for k in 0..3 {
            assert!(
                rel_err(f1[k], -f2[k]) < 1e-12,
                "单元 {id} 两端力应等值反号：f1[{k}]={}，f2[{k}]={}",
                f1[k],
                f2[k]
            );
        }
        // 端力方向必须沿杆轴（否则说明混入了弯矩/横向力）
        let cross = [
            f1[1] * c[2] - f1[2] * c[1],
            f1[2] * c[0] - f1[0] * c[2],
            f1[0] * c[1] - f1[1] * c[0],
        ];
        let cn = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        assert!(
            cn / f1n < 1e-10,
            "单元 {id} 的端力方向必须沿杆轴（f×c = {cn:e}，|f| = {f1n:e}）"
        );
        // 轴力与解出的位移自洽：N = EA/L · c·(u2 − u1)，f1 = −N·c
        let u = &r_braced.displacements;
        let mut elong = 0.0;
        for k in 0..3 {
            elong += c[k] * (u[p2 * 6 + k] - u[p1 * 6 + k]);
        }
        let n_expected = E * A_BRACE / l * elong;
        for k in 0..3 {
            let expected = -n_expected * c[k];
            assert!(
                (f1[k] - expected).abs() <= 1e-9 * f1n.max(1.0),
                "单元 {id} 端力 f1[{k}] = {} 与 N·c 自洽值 {expected:e} 不符",
                f1[k]
            );
        }
    }

    // ---- 框架单元仍产生弯矩（混合模型里两种单元都在工作）----
    let col = force_of(&r_braced.element_forces, 1);
    assert!(
        col[3..6]
            .iter()
            .chain(col[9..12].iter())
            .any(|v| v.abs() > 1e-3),
        "框架柱端弯矩应非零（混合模型不是纯桁架）"
    );

    // ---- 整体平衡：所有支座反力之和 = −ΣF ----
    let sum_rx: f64 = (0..4).map(|n| r_braced.reactions[n * 6]).sum();
    assert!(rel_err(sum_rx, -P) < 1e-9, "ΣRx = {sum_rx:e}，应 = {}", -P);
}

/// 非法空间维数：显式 `INVALID_MODEL`，绝不 panic。
///
/// * `ndim = 6`（旧 wasm 传模型的 ndf）在 `ndf = 6` 模型里能通过 `add_element`
///   的分量检查，但 `tangent` 必须先校验；
/// * `ndim = 0` / `4` 同理。
#[test]
fn invalid_spatial_dim_returns_explicit_error() {
    fn try_bad(ndf: usize, bad_ndim: usize) -> FemError {
        let mut m = Model::new(ndf);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, bad_ndim)))
            .unwrap();
        let fix: Vec<usize> = (0..ndf.min(3)).collect();
        m.fix(1, &fix).unwrap();
        solve_linear(&m, &Loads::new()).unwrap_err()
    }

    // 旧缺陷的最小复现：ndf=6 + ndim=6，修复前在这里越界 panic
    let e = try_bad(6, 6);
    assert!(
        matches!(&e, FemError::Invalid(msg) if msg.contains("ndim")),
        "期望 INVALID_MODEL（说明 ndim 语义），实际 {e:?}"
    );
    assert_eq!(e.code(), "INVALID_MODEL");
    // 0 与 >3 的其它取值
    assert!(matches!(try_bad(1, 0), FemError::Invalid(_)));
    assert!(matches!(try_bad(6, 4), FemError::Invalid(_)));
    // 构造器 + validate 也可早失败
    assert!(matches!(
        Truss::new(1, [1, 2], 200e9, 0.01, 0).validate(),
        Err(FemError::Invalid(_))
    ));
}
