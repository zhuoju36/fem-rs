//! 框架单元的**解析解基准**（工程级验证）。
//!
//! 每个算例都对照结构力学教材中的经典结果，误差判据取相对误差。
//! 这是判断框架单元实现是否可信的核心依据——比"跑得通"重要得多。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::model::Model;

const E: f64 = 200e9;
const A: f64 = 0.01;
const I2D: f64 = 1.0e-3;

/// 相对误差断言。
fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

// ---------------------------------------------------------------------------
// 1. 悬臂梁：端部集中力
//    δ = PL³/(3EI),  θ = PL²/(2EI)
// ---------------------------------------------------------------------------
#[test]
fn cantilever_tip_load() {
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

    // 节点2 的竖向位移与转角（全局自由度：节点2 → 3,4,5）
    let expected_v = -p * l.powi(3) / (3.0 * E * I2D);
    let expected_t = -p * l * l / (2.0 * E * I2D);
    assert_close(r.displacements[4], expected_v, 1e-12, "悬臂端部竖向位移");
    assert_close(r.displacements[5], expected_t, 1e-12, "悬臂端部转角");

    // 支座竖向反力 = P（向上），水平反力 = 0
    assert_close(r.reactions[1], p, 1e-10, "支座竖向反力");
    assert!(r.reactions[0].abs() < 1e-6, "支座水平反力应为零");
    // 固端弯矩大小 = PL
    assert_close(r.reactions[2].abs(), p * l, 1e-10, "固端弯矩");
}

// ---------------------------------------------------------------------------
// 2. 简支梁 + 均布荷载（两端铰接，用 2 个单元、中间节点转角连续）
//    δ_mid = 5wL⁴/(384EI),  两端弯矩 = 0,  R = wL/2
// ---------------------------------------------------------------------------
#[test]
fn simply_supported_beam_udl() {
    let (l, w) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap(); // M
    model.add_node(3, [l, 0.0, 0.0]).unwrap(); // B

    // 两端铰接（释放弯矩），中间节点固结（转角连续）
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I2D)
                .with_releases(Releases2D::hinge(), Releases2D::fixed())
                .with_udl(-w), // 局部 +y 为全局 +y，向下为负
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(2, [2, 3], E, A, I2D)
                .with_releases(Releases2D::fixed(), Releases2D::hinge())
                .with_udl(-w),
        ))
        .unwrap();

    // 支座：仅约束平动（转角已由端部释放凝聚掉）
    model.fix(1, &[0, 1]).unwrap();
    model.fix(3, &[0, 1]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();

    let expected = -5.0 * w * l.powi(4) / (384.0 * E * I2D);
    assert_close(r.displacements[4], expected, 1e-10, "简支梁跨中挠度");

    // 支座反力各 wL/2（向上）
    assert_close(r.reactions[1], w * l / 2.0, 1e-10, "A 支座反力");
    assert_close(r.reactions[7], w * l / 2.0, 1e-10, "B 支座反力");
    // 两端弯矩为零（铰接）
    assert!(r.reactions[2].abs() < 1e-6, "A 端弯矩应为 0");
    assert!(r.reactions[8].abs() < 1e-6, "B 端弯矩应为 0");
}

// ---------------------------------------------------------------------------
// 3. 两端固支梁 + 均布荷载
//    δ_mid = wL⁴/(384EI),  固端弯矩 = wL²/12
// ---------------------------------------------------------------------------
#[test]
fn fixed_fixed_beam_udl() {
    let (l, w) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D).with_udl(-w)))
        .unwrap();
    model
        .add_element(Box::new(Frame2D::new(2, [2, 3], E, A, I2D).with_udl(-w)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1, 2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();

    let expected = -w * l.powi(4) / (384.0 * E * I2D);
    assert_close(r.displacements[4], expected, 1e-10, "固支梁跨中挠度");
    // 固端弯矩 = wL²/12（两端对称）
    assert_close(r.reactions[2].abs(), w * l * l / 12.0, 1e-10, "固端弯矩");
}

// ---------------------------------------------------------------------------
// 4. 两端固支梁 + 跨中集中力
//    δ_mid = PL³/(192EI),  固端弯矩 = PL/8
//    （注意：均布荷载时是 wL⁴/(384EI)，集中力时是 PL³/(192EI)）
// ---------------------------------------------------------------------------
#[test]
fn fixed_fixed_beam_center_point_load() {
    let (l, p) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model
        .add_element(Box::new(Frame2D::new(2, [2, 3], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(3, &[0, 1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let r = solve_linear(&model, &loads).unwrap();
    let expected = -p * l.powi(3) / (192.0 * E * I2D);
    assert_close(r.displacements[4], expected, 1e-10, "固支梁跨中挠度");
    assert_close(r.reactions[2].abs(), p * l / 8.0, 1e-10, "固端弯矩");
}

// ---------------------------------------------------------------------------
// 5. 一端固支、一端铰接（支撑）+ 跨中集中力（propped cantilever）
//    δ_mid = 7PL³/(768EI),  支座反力 = 5P/16
// ---------------------------------------------------------------------------
#[test]
fn propped_cantilever_center_load() {
    let (l, p) = (10.0, 10.0e3);
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A 固支
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap(); // M
    model.add_node(3, [l, 0.0, 0.0]).unwrap(); // B 铰支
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
    model.fix(3, &[0, 1]).unwrap(); // B：约束平动，转角释放

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let r = solve_linear(&model, &loads).unwrap();
    let expected = -7.0 * p * l.powi(3) / (768.0 * E * I2D);
    assert_close(r.displacements[4], expected, 1e-10, "撑杆悬臂跨中挠度");
    // B 支座反力 = 5P/16（向上），A 端 = 11P/16
    assert_close(r.reactions[7], 5.0 * p / 16.0, 1e-10, "B 支座反力");
    assert_close(r.reactions[1], 11.0 * p / 16.0, 1e-10, "A 支座反力");
}

// ---------------------------------------------------------------------------
// 6. 空间框架悬臂：y 向荷载、z 向荷载、扭矩
// ---------------------------------------------------------------------------
//
// **本组解析式取自 Euler–Bernoulli 经典解**，而 `Frame3D` 默认已是 Timoshenko
// （含剪切变形，`A_s = κA`）。这里显式 `with_euler_bernoulli()`（`A_s = ∞`，φ = 0）
// 把单元退化为 Euler–Bernoulli，好让测试继续守住**变换、符号约定与扭转刚度**本身；
// Timoshenko 的 φ 修正由 `tests/frame3d_timoshenko.rs` 用 Timoshenko 解析解单独验证。
// ν = 0.3 显式给出（内核不再有 0.3 缺省），故 `G = E/2.6`，扭转角仍对 `GJ` 封闭解。
#[test]
fn spatial_cantilever_all_loads() {
    let (l, p, t) = (5.0, 1000.0, 500.0);
    let (iy, iz, j) = (1.0e-3, 2.0e-3, 1.0e-4);
    let g = E / (2.0 * 1.3);

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], E, 0.3, A, iy, iz, j).with_euler_bernoulli(),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let mut loads = Loads::new();
    // SAP2000 +X 单元：v = +Z (使用 Iz), w = -Y (使用 Iy)
    loads.insert((2, 1), -p); // −Y 向力（局部 +w，绕 v 弯曲，用 Iy）
    loads.insert((2, 2), -p); // −Z 向力（局部 −v，绕 w 弯曲，用 Iz）
    loads.insert((2, 3), t); // 扭矩（绕 x）

    let r = solve_linear(&model, &loads).unwrap();

    // 节点2 的自由度：6..11 → ux=6, uy=7, uz=8, rx=9, ry=10, rz=11
    let expected_uy = -p * l.powi(3) / (3.0 * E * iy);
    let expected_rz = -p * l * l / (2.0 * E * iy);
    let expected_uz = -p * l.powi(3) / (3.0 * E * iz);
    let expected_ry = p * l * l / (2.0 * E * iz); // 绕 +Y 转动为正
    let expected_rx = t * l / (g * j);

    assert_close(r.displacements[7], expected_uy, 1e-10, "空间悬臂 y 向挠度");
    assert_close(r.displacements[11], expected_rz, 1e-10, "空间悬臂绕 z 转角");
    assert_close(r.displacements[8], expected_uz, 1e-10, "空间悬臂 z 向挠度");
    assert_close(r.displacements[10], expected_ry, 1e-10, "空间悬臂绕 y 转角");
    assert_close(r.displacements[9], expected_rx, 1e-10, "空间悬臂扭转角");
}

// ---------------------------------------------------------------------------
// 7. 倾斜框架单元：整体坐标变换的正确性
//    45° 斜梁悬臂端部竖向力 → 与水平梁对比（刚度按 cos² 折减）
// ---------------------------------------------------------------------------
#[test]
fn inclined_frame_element_transform() {
    let (l, p) = (5.0, 1000.0);
    let angle = std::f64::consts::FRAC_PI_4;
    let (dx, dy) = (l * angle.cos(), l * angle.sin());

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [dx, dy, 0.0]).unwrap();
    model
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I2D)))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let r = solve_linear(&model, &loads).unwrap();

    // 解析：竖向力 P 在局部坐标下分解为轴向 N = -P·sinθ、横向 Q = -P·cosθ，
    // 悬臂端部局部位移：u_x = NL/(EA)，u_y = QL³/(3EI)，
    // 再由 u_global = Rᵀ·u_local 转到全局竖向：
    //   δ_y = sinθ·u_x + cosθ·u_y = -(P·sin²θ·L/(EA) + P·cos²θ·L³/(3EI))
    let (sin, cos) = (angle.sin(), angle.cos());
    let expected = -(p * sin * sin * l / (E * A) + p * cos * cos * l.powi(3) / (3.0 * E * I2D));
    assert_close(r.displacements[4], expected, 1e-10, "斜梁端部竖向位移");
}

// ---------------------------------------------------------------------------
// 8. 空间框架**多单元**固支梁：跨中集中力
//    δ_mid = PL³/(192EIy)（z 向弯曲，用 Iy）
//    这条专门守住 3D 单元 4×4 弯曲块的符号（曾因 2L² 项翻符号导致矩阵非正定）
// ---------------------------------------------------------------------------
#[test]
fn spatial_fixed_fixed_beam_center_load() {
    // 同第 6 组：解析式 `PL³/192EI` 是 Euler–Bernoulli 结果，故显式关掉剪切变形
    // （`A_s = ∞`）。Timoshenko 下解析式应为 `PL³/192EI + PL/(4κGA)`，
    // 由 `tests/frame3d_timoshenko.rs` 单独覆盖，这里专注弯曲块符号与多单元装配。
    let (l, p) = (10.0, 10.0e3);
    let (iy, iz, j) = (2.0e-3, 1.0e-3, 1.0e-4);

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], E, 0.3, A, iy, iz, j).with_euler_bernoulli(),
        ))
        .unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(2, [2, 3], E, 0.3, A, iy, iz, j).with_euler_bernoulli(),
        ))
        .unwrap();
    for n in [1u32, 3] {
        model.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let mut loads = Loads::new();
    loads.insert((2, 2), -p); // z 向集中力

    let r = solve_linear(&model, &loads).unwrap();
    // SAP2000 +X 单元：竖向 Z = 局部 v（绕 w = Iz 弯曲）
    let expected = -p * l.powi(3) / (192.0 * E * iz);
    assert_close(r.displacements[8], expected, 1e-10, "空间固支梁跨中挠度");
    // 固端弯矩 = PL/8（绕 y，对应 ry / 由 uz 平衡）
    let m_y = r.reactions[4].abs().max(r.reactions[10].abs());
    assert_close(m_y, p * l / 8.0, 1e-10, "空间固支梁固端弯矩");
}
