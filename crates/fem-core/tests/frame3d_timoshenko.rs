//! `Frame3D` 默认 **Timoshenko**（含剪切变形）的解析解验证。
//!
//! 统一取矩形截面 `b × h`（宽 `b` 沿局部 y、高 `h` 沿局部 z）：
//! `A = b·h`、`Iz = b·h³/12`（绕 z 弯曲 ⇒ 局部 y 向挠度）、
//! `Iy = h·b³/12`（绕 y 弯曲 ⇒ 局部 z 向挠度）、
//! `A_s = κ·A`（矩形截面 κ = 5/6）、`G = E/(2(1+ν))`。
//!
//! 12 自由度 Timoshenko 梁单元在**端部集中荷载**下节点位移与 Timoshenko 解析解
//! 精确一致（单元刚度块即控制方程的精确刚度），因此单单元悬臂就能拿 1e-6 甚至更紧。
//!
//! 悬臂端部集中力 `P` 的解析解：
//! * 弯曲 + 剪切：`δ = P·L³/(3EI) + P·L/(G·A_s)`；
//! * 等价形式（单单元）：`δ = P·L³(4+φ)/(12EI)`，`φ = 12EI/(G·A_s·L²)`，
//!   与 Euler 解之比 `δ_T/δ_E = 1 + φ/4`；
//! * 扭转：`θ = T·L/(G·J)`，`G` 由 `ν` 决定（本次修复的静默偏差来源）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::{Frame3D, SHEAR_FACTOR_RECT};
use fem_core::model::Model;

/// 相对误差断言。
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 矩形截面悬臂梁（沿 +x，节点 1 固结 6 自由度，节点 2 自由）。
#[derive(Clone, Copy)]
struct Rect {
    b: f64,
    h: f64,
    l: f64,
    e: f64,
    nu: f64,
    j: f64,
}

impl Rect {
    fn a(&self) -> f64 {
        self.b * self.h
    }
    /// 绕 z 轴惯性矩（局部 y 向荷载）。
    fn iz(&self) -> f64 {
        self.b * self.h.powi(3) / 12.0
    }
    /// 绕 y 轴惯性矩（局部 z 向荷载）。
    fn iy(&self) -> f64 {
        self.h * self.b.powi(3) / 12.0
    }
    /// 默认剪切面积 `κ·A`。
    fn as_(&self) -> f64 {
        SHEAR_FACTOR_RECT * self.a()
    }
    fn g(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }
    /// 绕 z 弯曲的 Timoshenko 参数：横向剪力沿局部 y ⇒ 用 `A_sy`。
    fn phi_z(&self) -> f64 {
        12.0 * self.e * self.iz() / (self.g() * self.as_() * self.l.powi(2))
    }
    /// 绕 y 弯曲的 Timoshenko 参数：横向剪力沿局部 z ⇒ 用 `A_sz`。
    fn phi_y(&self) -> f64 {
        12.0 * self.e * self.iy() / (self.g() * self.as_() * self.l.powi(2))
    }
}

/// 建单单元悬臂，`tune` 用来覆盖剪切面积/模量（默认即 Timoshenko + `κA`）。
fn build_cantilever(rect: &Rect, tune: impl FnOnce(Frame3D) -> Frame3D) -> Model {
    let el = tune(Frame3D::new(
        1,
        [1, 2],
        rect.e,
        rect.nu,
        rect.a(),
        rect.iy(),
        rect.iz(),
        rect.j,
    ));
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [rect.l, 0.0, 0.0]).unwrap();
    model.add_element(Box::new(el)).unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model
}

/// 给定截面与 ν，求悬臂端部扭转角（单单元 ⇒ `θ = TL/(GJ)`）。
fn twist_with(rect: &Rect, nu: f64, torque: f64) -> f64 {
    let mut rect = *rect;
    rect.nu = nu;
    let model = build_cantilever(&rect, |el| el);
    let mut loads = Loads::new();
    loads.insert((2, 3), torque); // 绕局部 x 的扭矩
    let r = solve_linear(&model, &loads).unwrap();
    r.displacements[RX2]
}

/// 节点 2 的位移分量下标（每节点 6 自由度）。
const UY2: usize = 7;
const UZ2: usize = 8;
const RX2: usize = 9;

// ---------------------------------------------------------------------------
// 1. 深梁（L/h = 3）：端部挠度 = PL³/3EI + PL/(κGA)
// ---------------------------------------------------------------------------
#[test]
fn deep_cantilever_matches_timoshenko_closed_form() {
    // L/h = 3 ⇒ 剪切项约占弯曲项的 8%，若忽略剪切变形必然（远）超 1e-6。
    let rect = Rect {
        b: 0.3,
        h: 0.4,
        l: 1.2,
        e: 30.0e9,
        nu: 0.2,
        j: 1.5e-3,
    };
    let p = 1000.0;
    let model = build_cantilever(&rect, |el| el); // 默认 Timoshenko

    let mut loads = Loads::new();
    loads.insert((2, 1), -p); // 局部 y（= 全局 y）
    loads.insert((2, 2), -p); // 局部 z（= 全局 z）
    let r = solve_linear(&model, &loads).unwrap();

    // SAP2000 +X 梁：u=+X, v=+Z(h, 剪切 as_y, 绕 w=iz 弯曲), w=-Y(b, 剪切 as_z, 绕 v=iy 弯曲)
    let bend_y = p * rect.l.powi(3) / (3.0 * rect.e * rect.iy());
    let bend_z = p * rect.l.powi(3) / (3.0 * rect.e * rect.iz());
    let shear = p * rect.l / (rect.g() * rect.as_());
    let expected_y = -(bend_y + shear);
    let expected_z = -(bend_z + shear);

    assert_rel(
        r.displacements[UY2],
        expected_y,
        1e-6,
        "深梁 y(局部-w)向端部挠度 PL³/3EIv + PL/(κGA)",
    );
    assert_rel(
        r.displacements[UZ2],
        expected_z,
        1e-6,
        "深梁 z(局部+v)向端部挠度 PL³/3EIw + PL/(κGA)",
    );

    // 本测试必须有区分度：剪切项至少要占弯曲项的 5%
    assert!(
        shear / bend_z > 0.05,
        "剪切项占比过小（{:.2}%），本测试无法区分 Timoshenko 与 Euler",
        100.0 * shear / bend_z
    );

    println!(
        "深梁 L/h=3: φ_z={:.6}, φ_y={:.6}, δy={:.9e} (解析 {:.9e}), δz={:.9e} (解析 {:.9e})",
        rect.phi_z(),
        rect.phi_y(),
        r.displacements[UY2],
        expected_y,
        r.displacements[UZ2],
        expected_z
    );
    // 弯曲项与剪切项的量级，供报告引用
    println!(
        "  弯曲 δz={:.9e}，剪切 δs={:.9e}（占 {:.2}%）",
        bend_z,
        shear,
        100.0 * shear / bend_z
    );
}

// ---------------------------------------------------------------------------
// 2. 细长梁（L/h = 30）：与 Euler–Bernoulli 差 < 0.5%，且仍吻合 Timoshenko 解析解
// ---------------------------------------------------------------------------
#[test]
fn slender_cantilever_close_to_euler_and_matches_timoshenko() {
    let rect = Rect {
        b: 0.1,
        h: 0.1,
        l: 3.0,
        e: 200.0e9,
        nu: 0.3,
        j: 5.0e-5,
    };
    let p = 100.0;
    let model = build_cantilever(&rect, |el| el);
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);
    let r = solve_linear(&model, &loads).unwrap();

    let delta = r.displacements[UY2];
    // Euler–Bernoulli 闭式解（本次改动前的默认结果）
    let euler = -p * rect.l.powi(3) / (3.0 * rect.e * rect.iz());
    // Timoshenko 闭式解：δ_T = δ_E·(1 + φ/4)
    let timo = euler * (1.0 + rect.phi_z() / 4.0);

    assert_rel(delta, timo, 1e-6, "细长梁对 Timoshenko 解析解");
    assert_rel(delta, euler, 5.0e-3, "细长梁与 Euler–Bernoulli 之差 < 0.5%");
    assert!(
        rect.phi_z() < 0.01,
        "L/h=30 时 φ 应当很小，实际 φ = {}",
        rect.phi_z()
    );

    println!(
        "细长梁 L/h=30: φ_z={:.6}, δ_T={:.9e}, δ_E={:.9e}, 相对差={:.4}%",
        rect.phi_z(),
        delta,
        euler,
        100.0 * ((delta - euler) / euler).abs()
    );
}

// ---------------------------------------------------------------------------
// 3. ν 影响扭转：θ(ν) = TL/(G(ν)J)，比值 = G 的反比
// ---------------------------------------------------------------------------
#[test]
fn torsion_uses_nu_dependent_g() {
    // 同一截面、同一扭矩，只改 ν。扭转刚度不再写死 ν=0.3。
    let rect = Rect {
        b: 0.3,
        h: 0.6,
        l: 4.0,
        e: 3.0e10,
        nu: 0.1,
        j: 1.0e-3,
    };
    let torque = 500.0;
    let t01 = twist_with(&rect, 0.1, torque);
    let t02 = twist_with(&rect, 0.2, torque);
    let t03 = twist_with(&rect, 0.3, torque);

    let g = |nu: f64| rect.e / (2.0 * (1.0 + nu));
    // θ = TL/(GJ) ⇒ θ(ν) ∝ 1/G(ν)
    assert_rel(
        t01,
        torque * rect.l / (g(0.1) * rect.j),
        1e-12,
        "ν=0.1 扭转角 TL/GJ",
    );
    assert_rel(
        t03,
        torque * rect.l / (g(0.3) * rect.j),
        1e-12,
        "ν=0.3 扭转角 TL/GJ",
    );
    assert_rel(
        t03 / t01,
        g(0.1) / g(0.3),
        1e-9,
        "扭转角比值 θ(ν=0.3)/θ(ν=0.1) = G(0.1)/G(0.3)",
    );
    assert_rel(
        t01 / t03,
        g(0.3) / g(0.1),
        1e-9,
        "扭转角比值 θ(ν=0.1)/θ(ν=0.3) = G(0.3)/G(0.1)",
    );
    // 混凝土 ν=0.2：旧实现写死 ν=0.3，G 偏低 —— 正确值 / 旧值 = 1.3/1.2 = 8.33%
    assert_rel(g(0.2) / g(0.3), 1.3 / 1.2, 1e-12, "G(0.2)/G(0.3)");
    assert_rel(
        t03 / t02,
        g(0.2) / g(0.3),
        1e-12,
        "ν=0.2 相对旧默认 ν=0.3 的扭转角提升",
    );

    println!(
        "扭转: G(0.1)={:.6e}, G(0.2)={:.6e}, G(0.3)={:.6e}; θ(0.1)={:.9e}, θ(0.3)={:.9e}, 比值={:.9}",
        g(0.1),
        g(0.2),
        g(0.3),
        t01,
        t03,
        t01 / t03
    );
    println!(
        "  G(0.2)/G(0.3) = {:.9}（旧实现按 ν=0.3 取 G，比正确值低 {:.2}%）",
        g(0.2) / g(0.3),
        100.0 * (1.0 - g(0.3) / g(0.2))
    );
}

// ---------------------------------------------------------------------------
// 4. A_s = ∞ ⇒ 退化为 Euler–Bernoulli（与旧结果逐位一致）
// ---------------------------------------------------------------------------
#[test]
fn infinite_shear_area_recovers_euler_bernoulli() {
    // 深梁截面（φ 明显），便于检查 φ=0 的退化
    let rect = Rect {
        b: 0.3,
        h: 0.4,
        l: 1.2,
        e: 30.0e9,
        nu: 0.3, // 旧实现的缺省 ν
        j: 1.5e-3,
    };
    let p = 1000.0;
    let torque = 500.0;
    let loads = {
        let mut loads = Loads::new();
        loads.insert((2, 2), -p); // 全局 -Z = 局部 -v（主强轴 w / Iz 弯曲）
        loads.insert((2, 3), torque);
        loads
    };

    // (a) with_euler_bernoulli：弯曲项 = PL³/3EIz
    let model_euler = build_cantilever(&rect, |el| el.with_euler_bernoulli());
    let r_euler = solve_linear(&model_euler, &loads).unwrap();
    let euler = -p * rect.l.powi(3) / (3.0 * rect.e * rect.iz());
    assert_rel(
        r_euler.displacements[UZ2],
        euler,
        1e-12,
        "A_s=∞ 悬臂挠度 = PL³/3EI",
    );
    // (b) 扭转仍用 G = E/2.6（旧实现就是这样，As 不影响扭转）
    let g_old = rect.e / (2.0 * 1.3);
    assert_rel(
        r_euler.displacements[RX2],
        torque * rect.l / (g_old * rect.j),
        1e-12,
        "A_s=∞ 时扭转角 = TL/(GJ)，G=E/2.6（与旧实现一致）",
    );

    // (c) 显式 As = Infinity 与 with_euler_bernoulli 等价
    let model_inf = build_cantilever(&rect, |el| {
        el.with_shear_areas(f64::INFINITY, f64::INFINITY)
    });
    let r_inf = solve_linear(&model_inf, &loads).unwrap();
    let scale = r_euler
        .displacements
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    for (i, (&a, &b)) in r_euler
        .displacements
        .iter()
        .zip(r_inf.displacements.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-14 * scale,
            "As=∞ 与 with_euler_bernoulli 的第 {i} 个位移不同：{a:.6e} vs {b:.6e}"
        );
    }

    // (d) 默认 Timoshenko 相对 Euler 的提升 = 1 + φ/4（证明 φ 真正进入了刚度）
    let model_timo = build_cantilever(&rect, |el| el);
    let r_timo = solve_linear(&model_timo, &loads).unwrap();
    assert_rel(
        r_timo.displacements[UZ2],
        r_euler.displacements[UZ2] * (1.0 + rect.phi_z() / 4.0),
        1e-12,
        "Timoshenko/Euler = 1 + φ_z/4",
    );

    println!(
        "Euler 开关: φ_z={:.6}, δ_E={:.9e}（解析 {:.9e}）, δ_T={:.9e}, 比值={:.9}, 1+φ/4={:.9}",
        rect.phi_z(),
        r_euler.displacements[UZ2],
        euler,
        r_timo.displacements[UZ2],
        r_timo.displacements[UZ2] / r_euler.displacements[UZ2],
        1.0 + rect.phi_z() / 4.0
    );
}

// ---------------------------------------------------------------------------
// 5. 显式剪切面积按方向路由：A_sy → 绕 z 弯曲，A_sz → 绕 y 弯曲
// ---------------------------------------------------------------------------
#[test]
fn explicit_shear_areas_route_to_the_right_plane() {
    let rect = Rect {
        b: 0.3,
        h: 0.4,
        l: 1.2,
        e: 30.0e9,
        nu: 0.2,
        j: 1.5e-3,
    };
    // 两个方向的剪切面积故意取不同值：若下标写反，本测试必然失败
    let (as_y, as_z) = (0.05, 0.02);
    let model = build_cantilever(&rect, |el| el.with_shear_areas(as_y, as_z));

    let p = 1000.0;
    let mut loads = Loads::new();
    // SAP2000 +X 梁：v = +Z（用 as_y / iz）, w = -Y（用 as_z / iy）
    loads.insert((2, 1), -p); // 全局 -Y = 局部 +w ⇒ 绕 v 弯曲，用 iy 和 as_z
    loads.insert((2, 2), -p); // 全局 -Z = 局部 -v ⇒ 绕 w 弯曲，用 iz 和 as_y
    let r = solve_linear(&model, &loads).unwrap();

    let g = rect.g();
    let expected_y = -(p * rect.l.powi(3) / (3.0 * rect.e * rect.iy()) + p * rect.l / (g * as_z));
    let expected_z = -(p * rect.l.powi(3) / (3.0 * rect.e * rect.iz()) + p * rect.l / (g * as_y));
    assert_rel(
        r.displacements[UY2],
        expected_y,
        1e-6,
        "全局 Y（局部 w）向用 A_sz",
    );
    assert_rel(
        r.displacements[UZ2],
        expected_z,
        1e-6,
        "全局 Z（局部 v）向用 A_sy",
    );
    println!(
        "显式剪切面积 as_y={as_y}, as_z={as_z}: δy={:.9e} (解析 {:.9e}), δz={:.9e} (解析 {:.9e})",
        r.displacements[UY2], expected_y, r.displacements[UZ2], expected_z
    );
}

// ---------------------------------------------------------------------------
// 6. 默认值：A_s = κA、G = E/(2(1+ν))（内核不再假定 ν = 0.3）
// ---------------------------------------------------------------------------
#[test]
fn default_is_kappa_a_with_nu_dependent_g() {
    let (e, nu, a, iy, iz, j) = (30.0e9, 0.2, 0.12, 9.0e-4, 1.6e-3, 1.5e-3);
    let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j);
    assert_rel(el.as_y, SHEAR_FACTOR_RECT * a, 1e-15, "默认 As_y = κA");
    assert_rel(el.as_z, SHEAR_FACTOR_RECT * a, 1e-15, "默认 As_z = κA");
    assert_rel(
        el.shear_modulus(),
        e / (2.0 * (1.0 + nu)),
        1e-15,
        "默认 G = E/(2(1+ν))",
    );
    // 旧实现写死的值（ν=0.3）只应作为 wasm 层的缺省，而不是内核缺省
    assert!(
        (el.shear_modulus() - e / 2.6).abs() > 1.0,
        "内核不应把 ν 写死为 0.3"
    );
    println!(
        "默认: As_y={:.9e}, As_z={:.9e}, G={:.9e}（ν={nu}），ν=0.3 时 G={:.9e}",
        el.as_y,
        el.as_z,
        el.shear_modulus(),
        e / 2.6
    );
}
