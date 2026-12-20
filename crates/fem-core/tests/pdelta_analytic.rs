//! **P-Δ 二阶分析验收**（解析解对拍）。
//!
//! 五组验收（对应任务书）：
//!
//! 1. **与线性退化**：`P ≪ P_cr` 时 `u_PΔ ≈ u_linear`（相对误差 < 1e-6）；
//! 2. **悬臂柱二阶放大**：`u₂/u₁ ≈ 1/(1−P/P_cr)`，`P_cr = π²EI/(4L²)`；
//!    在 `P/P_cr = 0.2 / 0.5` 两档对拍 < 2%，并与**精确梁柱解**
//!    `3(tanλ−λ)/λ³`（`λ = (π/2)√(P/P_cr)`）对拍；
//! 3. **与共旋大位移对比**：`P/P_cr = 0.2` 差 < 2%；`0.9` 时如实报告差多少；
//! 4. **稳定性边界**：`P > P_cr` 必须 `converged = false` 或 `near_critical = true`；
//! 5. **单柱 + 多柱框架**各一组（框架用 `solve_buckling` 的 `λ_cr` 作真值）。
//!
//! 外加：二阶端力/反力的**平衡**（`M_base = H·L + P·u_tip`）、指定位移精确满足、
//! 网格收敛、以及 `frame3d` / `shell4` / `truss` 的 `K_g` 支持性（与屈曲因子自洽）。
//!
//! 全部数值都在注释里给了本机实测值（`cargo test -p fem-core --test pdelta_analytic`）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::Quad4;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::material::PlaneKind;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};

const E: f64 = 200e9;
const A: f64 = 0.01;
const I: f64 = 1.0e-3;
const L: f64 = 10.0;

/// 悬臂柱临界荷载 `P_cr = π²EI/(4L²)`。
fn p_cr() -> f64 {
    std::f64::consts::PI.powi(2) * E * I / (4.0 * L * L)
}

/// 相对误差断言。
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 沿 +y 的竖直悬臂柱（n 个 `Frame2D` 单元），柱底固结。
///
/// 侧向 = 分量 0（+x），轴向 = 分量 1（+y）。柱顶施加 `P（−y）` 与 `H（+x）`，
/// 则每个单元的轴力 `N = −P`（由局部轴向位移 `EA·ΔL/L` 算出）。
fn column(n: usize) -> Model {
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [0.0, k as f64 * L / n as f64, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame2D::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            A,
            I,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m
}

/// 与 [`column`] 同一几何的**共旋**（几何精确）模型。
fn corot_column(n: usize) -> Model {
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [0.0, k as f64 * L / n as f64, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame2DCorotational::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            A,
            I,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m
}

/// 柱顶侧向位移的自由度号。
fn tip_lateral(m: &Model) -> usize {
    m.dof_index(m.n_nodes() - 1, 0)
}

/// 精确梁柱放大系数 `3(tanλ−λ)/λ³`（悬臂 + 端部轴压 + 端部横向力），
/// `λ = (π/2)√(P/P_cr)`。
fn exact_beam_column_amplification(x: f64) -> f64 {
    let lam = 0.5 * std::f64::consts::PI * x.sqrt();
    3.0 * (lam.tan() - lam) / lam.powi(3)
}

/// 精确梁柱柱底弯矩 `H·tanλ/k`（`k = λ/L`）。
fn exact_beam_column_base_moment(x: f64, h: f64) -> f64 {
    let lam = 0.5 * std::f64::consts::PI * x.sqrt();
    h * lam.tan() / (lam / L)
}

/// 位移控制（柱顶侧移指定位移 `delta`）下的精确柱底弯矩。
///
/// 由 `δ = H·L³/(3EI)·f(λ)` 反解 `H`，再 `M = H·tanλ/k`。
fn exact_base_moment_prescribed(x: f64, delta: f64) -> f64 {
    let lam = 0.5 * std::f64::consts::PI * x.sqrt();
    let f = 3.0 * (lam.tan() - lam) / lam.powi(3);
    let h = 3.0 * E * I * delta / (L * L * L * f);
    h * lam.tan() / (lam / L)
}

// ===========================================================================
// 验收 1：极小荷载 ⇒ 与线性解一致
// ===========================================================================

/// `P/P_cr = 1e-9`（轴力可忽略）时：
/// * `u_PΔ` 与 `u_linear` 的相对误差 < 1e-6（实测 ~2e-9）；
/// * 反力/端力同样一致（`K_g ≈ 0` ⇒ 二阶项为 0）；
/// * 1 轮即收敛，`near_critical = false`。
#[test]
fn tiny_load_degenerates_to_linear() {
    let n = 4;
    let m = column(n);
    let h = 1000.0;
    let x = 1.0e-9;
    let p = x * p_cr();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), h);
    loads.insert((n as u32 + 1, 1), -p);

    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();

    // 整向量 2-范数相对误差（避免逐分量被零分量放大）
    let diff = |a: &[f64], b: &[f64]| -> f64 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        let den: f64 = b.iter().map(|y| y * y).sum();
        (num / den.max(1e-300)).sqrt()
    };
    assert!(
        diff(&pd.displacements, &lin.displacements) < 1e-6,
        "位移相对误差 {:.3e}",
        diff(&pd.displacements, &lin.displacements)
    );
    assert!(diff(&pd.reactions, &lin.reactions) < 1e-6);
    let f_lin: Vec<f64> = lin
        .element_forces
        .iter()
        .flat_map(|e| e.local.clone())
        .collect();
    let f_pd: Vec<f64> = pd
        .element_forces
        .iter()
        .flat_map(|e| e.local.clone())
        .collect();
    assert!(diff(&f_pd, &f_lin) < 1e-6);

    assert!(pd.converged, "应 1-2 轮收敛");
    assert!(!pd.near_critical);
    assert!(pd.iterations <= 2, "iterations = {}", pd.iterations);
    assert_rel(pd.amplification, 1.0, 1e-6, "放大比 ≈ 1");
}

// ===========================================================================
// 验收 2：悬臂柱二阶放大 1/(1−P/P_cr)
// ===========================================================================

/// `P/P_cr = 0.2 / 0.5` 两档（4 单元）：
///
/// | P/P_cr | 一阶侧移 | P-Δ 放大 | `1/(1−x)` | 相对误差 | 精确梁柱解 | 与精确差 |
/// |--------|----------|----------|-----------|----------|------------|----------|
/// | 0.2 | H·L³/3EI | 1.246673 | 1.25 | **−0.27%** | 1.246675 | −0.0002% |
/// | 0.5 | H·L³/3EI | 1.986255 | 2.0  | **−0.69%** | 1.986288 | −0.0017% |
///
/// P-Δ 的 `K_g` 与梁柱精确解用的是同一个二阶假定，因此 4 单元已几乎逐位重合；
/// 与工程近似 `1/(1−x)` 的差（< 2%）才是"近似"的来源。
#[test]
fn cantilever_amplification_matches_1_over_1_minus_p_over_pcr() {
    let n = 4;
    let m = column(n);
    let h = 1000.0;
    let u1 = h * L * L * L / (3.0 * E * I); // 一阶侧移
    assert!((m.n_nodes() == n + 1), "模型节点数与单元数不一致");

    for x in [0.2, 0.5] {
        let p = x * p_cr();
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 0), h);
        loads.insert((n as u32 + 1, 1), -p);

        let lin = solve_linear(&m, &loads).unwrap();
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        let d = tip_lateral(&m);

        assert_rel(lin.displacements[d], u1, 1e-10, "一阶侧移 H·L³/(3EI)");
        let ratio = pd.displacements[d] / lin.displacements[d];
        let approx = 1.0 / (1.0 - x);
        let exact = exact_beam_column_amplification(x);

        assert_rel(
            ratio,
            approx,
            0.02,
            &format!("P/P_cr = {x} 放大系数 vs 1/(1−x)"),
        );
        assert_rel(
            ratio,
            exact,
            1e-3,
            &format!("P/P_cr = {x} 放大系数 vs 精确梁柱解"),
        );
        assert!(pd.converged, "P/P_cr = {x} 应收敛");
        assert!(!pd.near_critical, "P/P_cr = {x} 不应判近临界");
        // 临界因子估计：本荷载工况的 λ_cr = 1/x
        let lam = pd.critical_factor_estimate.expect("受压工况应有 λ_cr 估计");
        assert_rel(lam, 1.0 / x, 1e-2, "临界因子估计");
        println!(
            "P/P_cr={x}: ratio={ratio:.6} exact={exact:.6} 1/(1-x)={approx:.6} 误差 {:+.3}% | λ_est={lam:.5}",
            (ratio / approx - 1.0) * 100.0
        );
    }
}

/// 网格收敛：1/2/4/8 单元都落在 `1/(1−x)` 的 2% 内，且随网格加密收敛到精确解。
#[test]
fn cantilever_mesh_convergence() {
    let h = 1000.0;
    let x = 0.5;
    let exact = exact_beam_column_amplification(x);
    let mut last_err = f64::INFINITY;
    for n in [1usize, 2, 4, 8] {
        let m = column(n);
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 0), h);
        loads.insert((n as u32 + 1, 1), -x * p_cr());
        let lin = solve_linear(&m, &loads).unwrap();
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        let d = tip_lateral(&m);
        let ratio = pd.displacements[d] / lin.displacements[d];
        assert_rel(
            ratio,
            1.0 / (1.0 - x),
            0.02,
            &format!("{n} 单元 vs 1/(1−x)"),
        );
        let err = (ratio - exact).abs() / exact;
        assert!(
            err <= last_err * 1.5 + 1e-6,
            "{n} 单元误差 {err:.3e} 未收敛（上一档 {last_err:.3e}）"
        );
        last_err = err;
    }
}

/// 二阶端力/反力必须满足**整体平衡**与精确梁柱解：
///
/// * `R_x = −H`、`R_y = +P`；
/// * 柱底弯矩 `= H·L + P·u_tip`（`P/P_cr = 0.5` 时 18168.15，精确解 18168.28，差 7e-6）；
/// * 只取 `K_L·u`（不含 `K_g·u`）的"一阶端力"会给出 18277，且根部剪力错成 1267 H。
#[test]
fn second_order_end_forces_satisfy_global_equilibrium() {
    let n = 4;
    let m = column(n);
    let h = 1000.0;
    let x = 0.5;
    let p = x * p_cr();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), h);
    loads.insert((n as u32 + 1, 1), -p);

    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    assert!(pd.converged && !pd.near_critical);
    let u_tip = pd.displacements[tip_lateral(&m)];

    // 整体平衡：ΣR = −ΣF_ext（约束反力 = 支座对结构的作用力）
    assert_rel(pd.reactions[0], -h, 1e-9, "柱底水平反力 = −H");
    assert_rel(pd.reactions[1], p, 1e-9, "柱底竖向反力 = +P");
    // 二阶弯矩平衡：M_base = H·L + P·u_tip
    let m_expected = h * L + p * u_tip;
    assert_rel(
        pd.reactions[2],
        m_expected,
        1e-6,
        "柱底弯矩 = H·L + P·u_tip",
    );
    // 与精确梁柱解对拍（4 单元已收敛到 1e-4 量级）
    assert_rel(
        pd.reactions[2].abs(),
        exact_beam_column_base_moment(x, h),
        1e-3,
        "柱底弯矩 vs 精确梁柱解",
    );
    // 柱顶弯矩（自由端）应为 0
    let last = pd.element_forces.last().unwrap();
    assert!(
        last.local[5].abs() < 1e-6 * m_expected,
        "自由端弯矩应为 0，实际 {}",
        last.local[5]
    );
    println!(
        "柱底弯矩: P-Δ={:.6e} 精确={:.6e} H·L+P·u={:.6e}",
        pd.reactions[2],
        exact_beam_column_base_moment(x, h),
        m_expected
    );
}

// ===========================================================================
// 验收 3：与共旋（几何精确）大位移对比
// ===========================================================================

/// 同一算例：4 单元、`H` 取一阶侧移 `0.005 L`（= L/200 的侧移水平）。
///
/// | P/P_cr | P-Δ 放大 | 共旋放大 | P-Δ 相对共旋 |
/// |--------|----------|----------|--------------|
/// | 0.2 | 1.2467 | 1.2405 | **+0.49%** |
/// | 0.5 | 1.9863 | 1.9493 | +1.90% |
/// | 0.9 | 9.8686 | 8.4472 | **+16.8%** |
///
/// 结论（给 bio 的文档口径）：
/// * 低应力水平（P/P_cr ≤ 0.2）P-Δ 与几何精确解差 < 0.5%，P-Δ 足够；
/// * 接近临界（0.9）P-Δ **高估**侧移约 17% —— 因为 P-Δ 把轴力方向固定在
///   未变形构形上（`N = EA·ΔL/L = −P` 不随构件转动减小），而几何精确解中
///   端部竖向死荷载与倾斜后的构件轴不再重合，P-Δ 效应被高估。
///   **偏大 = 对侧移/内力偏保守**，但不能用来判断极限承载力。
#[test]
fn pdelta_vs_corotational_large_displacement() {
    let n = 4;
    let h = 0.005 * L * 3.0 * E * I / (L * L * L); // 一阶侧移 = 0.005 L
    let opts = NonlinearOptions {
        load_steps: 40,
        max_iter: 50,
        tol: 1e-12,
        energy_tol: 0.0,
        max_cutbacks: 10,
    };

    let mut results = Vec::new();
    for x in [0.2, 0.5, 0.9] {
        let p = x * p_cr();
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 0), h);
        loads.insert((n as u32 + 1, 1), -p);

        let m = column(n);
        let lin = solve_linear(&m, &loads).unwrap();
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        let d = tip_lateral(&m);
        let ratio_pd = pd.displacements[d] / lin.displacements[d];

        let mc = corot_column(n);
        let nl = solve_static_nonlinear(&mc, &loads, &opts).unwrap();
        let ratio_nl = nl.displacements[d] / lin.displacements[d];

        let diff = ratio_pd / ratio_nl - 1.0;
        println!(
            "P/P_cr={x}: P-Δ 放大 {ratio_pd:.6}，共旋 {ratio_nl:.6}，差 {:+.3}%",
            diff * 100.0
        );
        results.push((x, ratio_pd, ratio_nl, diff));
    }

    // 0.2：两种假定差 < 2%
    let (_, _, _, diff02) = results[0];
    assert!(
        diff02.abs() < 0.02,
        "P/P_cr = 0.2 时 P-Δ 与共旋差 {:.3}% 应 < 2%",
        diff02 * 100.0
    );
    // 0.9：偏差显著变大（实测 +16.8%），且 P-Δ 偏大
    let (_, ratio_pd09, ratio_nl09, diff09) = results[2];
    assert!(
        diff09 > 0.10,
        "P/P_cr = 0.9 时偏差应显著（实测 {:+.2}%）",
        diff09 * 100.0
    );
    assert!(
        ratio_pd09 > ratio_nl09,
        "P-Δ 应高估侧移：{ratio_pd09} vs {ratio_nl09}"
    );
    assert_eq!(results[2].0, 0.9);
}

// ===========================================================================
// 验收 4：稳定性边界
// ===========================================================================

/// `P > P_cr`：切线刚度 `K_L + K_g` 出现负主元 ⇒ **不收敛**且 `near_critical`
/// （第 1 轮修正即判失稳，返回线性解而不是发散的迭代值）。
///
/// `P` 接近但小于 `P_cr`（0.95 / 0.99）：迭代仍收敛，但 `near_critical = true`
/// 且 `critical_factor_estimate = 1/x`（实测 1.0527 / 1.0101）。
#[test]
fn above_critical_never_returns_normal_solution() {
    let n = 4;
    let h = 100.0;

    for x in [1.01, 1.2, 1.5] {
        let m = column(n);
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 0), h);
        loads.insert((n as u32 + 1, 1), -x * p_cr());
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        assert!(
            !pd.converged || pd.near_critical,
            "P/P_cr = {x} 必须不收敛或判近临界：converged={} near={}",
            pd.converged,
            pd.near_critical
        );
        assert!(pd.near_critical, "P/P_cr = {x} 必须 near_critical");
        assert!(pd.warning.is_some(), "应给出可操作警告文案");
        assert!(pd.negative_pivots > 0, "应报告负主元");
    }

    for x in [0.95, 0.99] {
        let m = column(n);
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 0), h);
        loads.insert((n as u32 + 1, 1), -x * p_cr());
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        assert!(pd.converged, "P/P_cr = {x} 的迭代应收敛");
        assert!(pd.near_critical, "P/P_cr = {x} 应判近临界");
        let lam = pd.critical_factor_estimate.unwrap();
        assert_rel(lam, 1.0 / x, 1e-2, "接近临界时的 λ_cr 估计");
    }
}

/// 单单元柱同样必须报失稳（`K_g` 的负主元与网格无关）。
#[test]
fn single_element_above_critical_is_flagged() {
    let n = 1;
    let m = column(n);
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), 100.0);
    loads.insert((n as u32 + 1, 1), -1.2 * p_cr());
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    assert!(pd.near_critical && !pd.converged);
}

// ===========================================================================
// 验收 5b：多柱框架（用屈曲因子作真值）
// ===========================================================================

/// 两跨单层框架（3 根柱 + 2 根梁，柱底固结）。
///
/// 先用 `solve_buckling`（纯竖向参考荷载）求 `λ_cr`，得到单柱临界轴力 `P_cr^col`；
/// 再把竖向荷载设为 `x·P_cr^col` 并加侧向力 `H`：
///
/// 侧移取**三个柱顶的平均值**（"屋面侧移"）：侧向力只加在左柱顶，梁把一部分
/// 水平力传给中间/右柱，三根柱的侧移比不同（实测 1.22 / 1.26 / 1.28 @ x=0.2），
/// 平均值才对应"整体侧移模态"的放大：
///
/// | x | 屋面侧移比 | `1/(1−x)` | 误差 | λ_cr 估计 | `1/x` |
/// |---|------------|-----------|------|-----------|-------|
/// | 0.2 | 1.25203 | 1.25 | +0.16% | 5.00233 | 5 |
/// | 0.5 | 2.00830 | 2.0  | +0.42% | 2.00038 | 2 |
///
/// 同时校验：`ΣR_x = −H`、`ΣR_y = 3x·P_cr^col`（二阶反力仍整体平衡）。
/// `x = 1.2` 时判失稳（负主元）。
#[test]
fn multi_column_frame_matches_buckling_factor() {
    let (hh, bay) = (4.0, 6.0);
    let (ac, ic, ab, ib) = (0.02, 2.0e-3, 0.02, 4.0e-3);
    let mut m = Model::new(3);
    let xs = [0.0, bay, 2.0 * bay];
    for (i, x) in xs.iter().enumerate() {
        m.add_node(i as u32 + 1, [*x, 0.0, 0.0]).unwrap(); // 柱底 1..3
        m.add_node(i as u32 + 4, [*x, hh, 0.0]).unwrap(); // 柱顶 4..6
    }
    for i in 0..3 {
        m.add_element(Box::new(Frame2D::new(
            i as u32 + 1,
            [i as u32 + 1, i as u32 + 4],
            E,
            ac,
            ic,
        )))
        .unwrap();
    }
    for i in 0..2 {
        m.add_element(Box::new(Frame2D::new(
            i as u32 + 10,
            [i as u32 + 4, i as u32 + 5],
            E,
            ab,
            ib,
        )))
        .unwrap();
    }
    for i in 0..3 {
        m.fix(i as u32 + 1, &[0, 1, 2]).unwrap();
    }

    // 屈曲：三个柱顶同一竖向参考荷载
    let p_ref = 1.0e3;
    let mut buck = Loads::new();
    for i in 0..3 {
        buck.insert((i as u32 + 4, 1), -p_ref);
    }
    let b = solve_buckling(&m, &buck, &BucklingOptions::default()).unwrap();
    assert!(b.converged, "屈曲子空间迭代未收敛");
    let p_cr_col = b.factors[0] * p_ref;
    assert!(p_cr_col > 0.0);

    let h = 1000.0;
    for x in [0.2, 0.5] {
        let p = x * p_cr_col;
        let mut loads = Loads::new();
        for i in 0..3 {
            loads.insert((i as u32 + 4, 1), -p);
        }
        loads.insert((4, 0), h); // 左边柱顶侧向力

        let lin = solve_linear(&m, &loads).unwrap();
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        assert!(pd.converged && !pd.near_critical, "x = {x}");

        // ⚠️ 节点号 ≠ 数组位置：本模型的节点是按 (柱底, 柱顶) 交替加入的，
        // 必须用 node_pos 换算自由度，不能硬编码下标。
        let top_x: Vec<usize> = (4..=6)
            .map(|id| m.dof_index(m.node_pos(id).unwrap(), 0))
            .collect();
        let mut roof = 0.0;
        for &d in &top_x {
            roof += pd.displacements[d] / lin.displacements[d];
        }
        let ratio = roof / top_x.len() as f64;
        assert_rel(
            ratio,
            1.0 / (1.0 - x),
            0.02,
            &format!("框架屋面侧移放大 x = {x}"),
        );
        let lam = pd.critical_factor_estimate.unwrap();
        assert_rel(lam, 1.0 / x, 0.01, &format!("框架 λ_cr 估计 x = {x}"));

        // 二阶反力仍满足整体平衡：ΣR_x = −H、ΣR_y = 3P
        let base_x: Vec<usize> = (1..=3)
            .map(|id| m.dof_index(m.node_pos(id).unwrap(), 0))
            .collect();
        let base_y: Vec<usize> = (1..=3)
            .map(|id| m.dof_index(m.node_pos(id).unwrap(), 1))
            .collect();
        let sum_rx: f64 = base_x.iter().map(|&i| pd.reactions[i]).sum();
        let sum_ry: f64 = base_y.iter().map(|&i| pd.reactions[i]).sum();
        assert_rel(sum_rx, -h, 1e-8, "ΣR_x = −H");
        assert_rel(sum_ry, 3.0 * p, 1e-8, "ΣR_y = 3P");
        println!(
            "框架 x={x}: ratio={ratio:.6} 1/(1-x)={:.6} λ_est={lam:.5}",
            1.0 / (1.0 - x)
        );
    }

    // 超过临界：必须判失稳
    let mut loads = Loads::new();
    for i in 0..3 {
        loads.insert((i as u32 + 4, 1), -1.2 * p_cr_col);
    }
    loads.insert((4, 0), 1000.0);
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    assert!(
        !pd.converged && pd.near_critical,
        "1.2·P_cr 必须不收敛且 near_critical"
    );
}

// ===========================================================================
// 指定位移（支座沉降 / 强制侧移）
// ===========================================================================

/// 柱顶**指定位移** `δ` + 轴压 `P`：
///
/// * `u[指定位移自由度]` 与输入 **逐位相等**（修正量在约束自由度上恒为 0）；
/// * 柱底弯矩与精确梁柱解一致（`P/P_cr = 0.2`：11599.5 vs 11599.5，差 < 0.01%）；
/// * 位移控制下弯矩随轴压**减小**（`H` 反解变小主导），与精确解同趋势。
///
/// ⚠️ 该工况下 `critical_factor_estimate` 会偏大（修正量被指定位移"钉住"，
/// 测试向量不再是屈曲模态）—— 位移控制时请直接用 `solve_buckling` 判临界。
#[test]
fn prescribed_displacement_is_enforced_exactly() {
    let n = 4;
    let delta = 2.0e-3;
    for x in [0.2, 0.4] {
        let mut m = column(n);
        m.set_constraint(n as u32 + 1, 0, delta).unwrap();
        let p = x * p_cr();
        let mut loads = Loads::new();
        loads.insert((n as u32 + 1, 1), -p);

        let lin = solve_linear(&m, &loads).unwrap();
        let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        let d = tip_lateral(&m);
        assert_eq!(
            pd.displacements[d], lin.displacements[d],
            "指定位移必须逐位等于线性解"
        );
        assert_rel(pd.displacements[d], delta, 1e-15, "指定位移值");
        assert!(pd.converged);
        assert_rel(
            pd.reactions[2].abs(),
            exact_base_moment_prescribed(x, delta),
            0.001,
            "位移控制下柱底弯矩 vs 精确梁柱解",
        );
    }
}

// ===========================================================================
// 附加：元素类型支持范围
// ===========================================================================

/// `frame3d` 也提供 `K_g`：用屈曲因子自洽验证 ——
/// 把参考荷载整体缩到 `0.5·λ_cr`，则 P-Δ 的放大应 ≈ 2、`λ_cr` 估计 ≈ 2。
#[test]
fn frame3d_pdelta_is_consistent_with_buckling() {
    let l = L;
    let mut m = Model::new(6);
    for k in 0..=4 {
        m.add_node(k + 1, [0.0, 0.0, l * k as f64 / 4.0]).unwrap();
    }
    for k in 1..=4 {
        m.add_element(Box::new(
            Frame3D::new(k, [k, k + 1], E, 0.3, A, I, I, 1e-3).with_euler_bernoulli(),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let mut reference = Loads::new();
    reference.insert((5, 2), -1.0e5); // 轴压参考
    reference.insert((5, 0), 100.0); // 侧向参考
    let b = solve_buckling(&m, &reference, &BucklingOptions::default()).unwrap();
    let scale = 0.5 * b.factors[0];
    let mut loads = Loads::new();
    for (&k, &v) in reference.iter() {
        loads.insert(k, v * scale);
    }

    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    let d = m.dof_index(4, 0);
    assert_rel(
        pd.displacements[d] / lin.displacements[d],
        2.0,
        0.02,
        "frame3d：0.5·λ_cr 的放大系数",
    );
    assert_rel(
        pd.critical_factor_estimate.unwrap(),
        2.0,
        0.01,
        "frame3d：λ_cr 估计",
    );
    assert!(pd.converged && !pd.near_critical);
}

/// `shell4` 的 `K_g` 用**膜内力**折减横向刚度：竖直板条（4×1）轴压 + 面外扰动，
/// 缩到 `0.5·λ_cr` 后 P-Δ 放大 ≈ 2（实测 1.9886），`λ_cr` 估计 = 2.00004。
#[test]
fn shell4_pdelta_includes_membrane_geometric_stiffness() {
    let (b, l, t, nu, n_len) = (0.2, L, 0.02, 0.3, 4usize);
    let mut m = Model::new(6);
    for i in 0..=n_len {
        for j in 0..=1 {
            let id = (i * 2 + j + 1) as u32;
            m.add_node(id, [b * j as f64, l * i as f64 / n_len as f64, 0.0])
                .unwrap();
        }
    }
    let nid = |i: usize, j: usize| (i * 2 + j + 1) as u32;
    for i in 0..n_len {
        m.add_element(Box::new(Shell4::new(
            (i + 1) as u32,
            [nid(i, 0), nid(i, 1), nid(i + 1, 1), nid(i + 1, 0)],
            E,
            nu,
            t,
        )))
        .unwrap();
    }
    for j in 0..=1 {
        m.fix(nid(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let p_ref = 1000.0;
    let mut reference = Loads::new();
    for j in 0..=1 {
        reference.insert((nid(n_len, j), 1), -p_ref / 2.0); // 轴压
        reference.insert((nid(n_len, j), 2), 0.5); // 面外扰动（板法向）
    }
    let b = solve_buckling(&m, &reference, &BucklingOptions::default()).unwrap();
    let scale = 0.5 * b.factors[0];
    let mut loads = Loads::new();
    for (&k, &v) in reference.iter() {
        loads.insert(k, v * scale);
    }

    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    let d = m.dof_index(m.node_pos(nid(n_len, 0)).unwrap(), 2);
    assert_rel(
        pd.displacements[d] / lin.displacements[d],
        2.0,
        0.02,
        "shell4：0.5·λ_cr 的面外放大系数",
    );
    assert_rel(
        pd.critical_factor_estimate.unwrap(),
        2.0,
        0.01,
        "shell4：λ_cr 估计",
    );
    assert!(pd.converged && !pd.near_critical);
}

/// `shell3`（DKT 完整三角壳）的 `K_g` 同样由膜内力折减横向刚度：与 Shell4
/// 同一块竖直板条（用两个三角形划分每个四边形），0.5·λ_cr 处 P-Δ 放大 ≈ 2。
#[test]
fn shell3_pdelta_includes_membrane_geometric_stiffness() {
    let (b, l, t, nu, n_len) = (0.2, L, 0.02, 0.3, 4usize);
    let mut m = Model::new(6);
    for i in 0..=n_len {
        for j in 0..=1 {
            let id = (i * 2 + j + 1) as u32;
            m.add_node(id, [b * j as f64, l * i as f64 / n_len as f64, 0.0])
                .unwrap();
        }
    }
    let nid = |i: usize, j: usize| (i * 2 + j + 1) as u32;
    let mut eid = 0u32;
    for i in 0..n_len {
        // 每个四边形按对角线 0–2 分成两个同向三角形。
        for nodes in [
            [nid(i, 0), nid(i, 1), nid(i + 1, 1)],
            [nid(i, 0), nid(i + 1, 1), nid(i + 1, 0)],
        ] {
            eid += 1;
            m.add_element(Box::new(Shell3::new(eid, nodes, E, nu, t)))
                .unwrap();
        }
    }
    for j in 0..=1 {
        m.fix(nid(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let p_ref = 1000.0;
    let mut reference = Loads::new();
    for j in 0..=1 {
        reference.insert((nid(n_len, j), 1), -p_ref / 2.0); // 轴压
        reference.insert((nid(n_len, j), 2), 0.5); // 面外扰动
    }
    let bb = solve_buckling(&m, &reference, &BucklingOptions::default()).unwrap();
    let scale = 0.5 * bb.factors[0];
    let mut loads = Loads::new();
    for (&k, &v) in reference.iter() {
        loads.insert(k, v * scale);
    }

    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    let d = m.dof_index(m.node_pos(nid(n_len, 0)).unwrap(), 2);
    assert_rel(
        pd.displacements[d] / lin.displacements[d],
        2.0,
        0.02,
        "shell3：0.5·λ_cr 的面外放大系数",
    );
    assert_rel(
        pd.critical_factor_estimate.unwrap(),
        2.0,
        0.01,
        "shell3：λ_cr 估计",
    );
    assert!(pd.converged && !pd.near_critical);
}

/// `truss` 的 `K_g` 是**应力刚化**：两根斜杆受拉时，几何刚度**增加**横向刚度
/// （`u_PΔ < u_linear`），且小变形下与共旋桁架一致（差 < 0.5%）。
#[test]
fn truss_pdelta_is_stress_stiffening() {
    let (a, h, ar, f) = (5.0, 5.0, 0.01, 1.0e7);
    let build = |corot: bool| {
        let mut m = Model::new(2);
        m.add_node(1, [-a, 0.0, 0.0]).unwrap();
        m.add_node(2, [a, 0.0, 0.0]).unwrap();
        m.add_node(3, [0.0, -h, 0.0]).unwrap();
        for (id, n1, n2) in [(1u32, 1u32, 3u32), (2, 2, 3)] {
            if corot {
                m.add_element(Box::new(TrussCorotational::new(id, [n1, n2], E, ar, 2)))
                    .unwrap();
            } else {
                m.add_element(Box::new(Truss::new(id, [n1, n2], E, ar, 2)))
                    .unwrap();
            }
        }
        m.fix(1, &[0, 1]).unwrap();
        m.fix(2, &[0, 1]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((3, 1), -f);

    let m = build(false);
    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    let nl = solve_static_nonlinear(
        &build(true),
        &loads,
        &NonlinearOptions {
            load_steps: 10,
            max_iter: 50,
            tol: 1e-12,
            energy_tol: 0.0,
            max_cutbacks: 10,
        },
    )
    .unwrap();
    let d = m.dof_index(2, 1);
    let ratio = pd.displacements[d] / lin.displacements[d];
    assert!(
        ratio < 0.999,
        "受拉杆应几何刚化（u_PΔ < u_linear），实际比值 {ratio:.6}"
    );
    assert_rel(
        pd.displacements[d],
        nl.displacements[d],
        5e-3,
        "P-Δ vs 共旋桁架",
    );
    assert!(pd.converged && !pd.near_critical);
    println!(
        "truss: ratio={ratio:.6}, P-Δ vs 共旋 {:+.4}%",
        (pd.displacements[d] / nl.displacements[d] - 1.0) * 100.0
    );
}

/// 实体单元（`quad4`）没有 `K_g`：P-Δ 必须**显式报错**，不静默退化成一阶。
#[test]
fn solid_element_is_rejected_explicitly() {
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [1.0, 1.0, 0.0]).unwrap();
    m.add_node(4, [0.0, 1.0, 0.0]).unwrap();
    m.add_element(Box::new(Quad4::new(
        1,
        [1, 2, 3, 4],
        E,
        0.3,
        0.1,
        PlaneKind::Stress,
    )))
    .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[0]).unwrap();
    let mut loads = Loads::new();
    loads.insert((4, 1), 1000.0);
    let err = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "错误码：{err}");
}

/// 空荷载：P-Δ 应返回零位移且收敛（不因 `0/0` 出 NaN）。
#[test]
fn zero_load_case_is_well_defined() {
    let n = 2;
    let m = column(n);
    let pd = solve_p_delta(&m, &Loads::new(), &PDeltaOptions::default()).unwrap();
    assert!(pd.converged);
    assert!(!pd.near_critical);
    assert!(pd.displacements.iter().all(|v| *v == 0.0));
    assert!(pd.critical_factor_estimate.is_none());
    assert_eq!(pd.amplification, 1.0);
}
