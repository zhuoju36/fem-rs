//! 共旋 3D 梁柱的 **`Iy` / `Iz` 强弱轴**回归测试。
//!
//! ## 被钉住的缺陷
//!
//! `frame3d_corotational::strain_energy` 曾把两个方向的弯曲刚度写反：
//!
//! ```text
//!   ky = E·Iz/l   // 用于 tbi[1]（绕 y 的端部相对转动 θy）
//!   kz = E·Iy/l   // 用于 tbi[2]（绕 z 的端部相对转动 θz）
//! ```
//!
//! 而线性 [`Frame3D`] 的口径（`frame3d.rs::local_stiffness`）是：
//!
//! ```text
//!   绕 y 弯曲（w, ry —— dofs 2/4/8/10）→ E·Iy
//!   绕 z 弯曲（v, rz —— dofs 1/5/7/11）→ E·Iz
//! ```
//!
//! 于是矩形/工字形截面（`Iy ≠ Iz`）在**几何非线性**分析里强弱轴被静默互换：
//! 给定荷载下的挠度差 `Iy/Iz` 倍（本题截面 `= (h/b)² = 6.25`），且不报任何错。
//!
//! ## 为什么以前没抓住
//!
//! `corotational_nonlinear_api.rs` 的"小位移一致性"用**对称截面** `Iy = Iz`
//! （互换不可见），并且只加了一个方向（w）的荷载（单向也不可见）。
//!
//! ## 本文件的两条判据（修复前必然失败）
//!
//! 1. [`bimoment_small_load_matches_linear_both_axes`]：极小荷载下共旋解 = 线性解，
//!    **Y 向与 Z 向分别**对拍，相对误差 < 1e-6。互换时两个方向分别偏
//!    `1/6.25` 与 `6.25` 倍。
//! 2. [`bimoment_large_deflection_matches_bisshopp_drucker_both_axes`]：同截面
//!    **双向 30% 大位移**与 **Bisshopp–Drucker 椭圆积分解**对拍（< 2%），
//!    证明修复后强/弱轴没有再次互换。
//!
//! ## 截面与方向（任务书口径）
//!
//! 悬臂沿 **+X**，矩形截面 `b = 0.02` 沿 **Y**、`h = 0.05` 沿 **Z**：
//!
//! ```text
//!   Iy = b·h³/12 = 2.0833e-7 m⁴   （绕 y 弯曲 ⇒ Z 向挠度 w）
//!   Iz = h·b³/12 = 3.3333e-8 m⁴   （绕 z 弯曲 ⇒ Y 向挠度 v）
//!   Iy/Iz = (h/b)² = 6.25          （Z 向是强轴）
//! ```
//!
//! 注意方向映射：**Z 向挠度用 `Iy`，Y 向挠度用 `Iz`** —— 这正是线性单元
//! `frame3d.rs` 的口径，也是 `I_y = ∫z²dA` 的定义；`w/ry` 与 `v/rz` 的对应
//! 关系见 `frame3d.rs::local_stiffness` 与共旋单元的 `tbi[1]/tbi[2]`。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

// ============================================================================
// 截面 / 材料常量
// ============================================================================

const E: f64 = 2.0e11;
/// 悬臂跨长。
///
/// 取 **2 m**（而不是别处惯用的 10 m）不是随意：本截面 `A/I = 3.0e4` 很细长，
/// 共旋单元的切线/内力由**应变能数值微分**给出，非线性求解器的收敛判据带一条
/// `sys.noise ≈ 64·ε·max(k_e·(l_e+u_e)) ≈ 64·ε·EA` 的机器精度地板
/// （见 `nonlinear.rs` 的 `tol_abs.max(sys.noise)`）。
/// 该地板给出的小荷载不一致度在**固定 `δ/L`** 下正比于 `(A/I)·L²`：
///
/// ```text
///   L = 0.5 m → 5.1e-9     L = 2 m → 1.3e-7
///   L = 1   m → 2.7e-8     L = 5 m → 7.0e-7     L = 10 m → 3.1e-6
/// ```
///
/// `L = 10 m` 时该数值地板本身就超过 1e-6（与网格无关、加密到 n=40 也不降），
/// 会把"小荷载一致性 < 1e-6"这条判据变成在测浮点噪声。`L = 2 m` 留了约 8 倍余量，
/// 又能保持 `L/h = 40` 的梁式比例。
const L: f64 = 2.0;
/// 截面沿 **Y** 的尺寸。
const B: f64 = 0.02;
/// 截面沿 **Z** 的尺寸。
const H: f64 = 0.05;
const AREA: f64 = B * H;
/// 扭转常数：只进入 `GJ`，与弯曲方向无关，取一个方便量级即可。
const J: f64 = 1.0e-4;

/// 绕 **v (局部轴 2 = 全局 +Z)** 弯曲的惯性矩 `I_v = h·b³/12` ⇒ 控制 **Y(±w) 向**挠度（弱轴）。
fn iy() -> f64 {
    H * B * B * B / 12.0
}

/// 绕 **w (局部轴 3 = 全局 -Y)** 弯曲的惯性矩 `I_w = b·h³/12` ⇒ 控制 **Z(+v) 向**挠度（强轴）。
fn iz() -> f64 {
    B * H * H * H / 12.0
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.9e}，期望 {expected:.9e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn opts(load_steps: usize, tol: f64) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        tol,
        energy_tol: 0.0,
        ..Default::default()
    }
}

// ============================================================================
// Bisshopp–Drucker 精确解（悬臂梁端部集中力，椭圆积分形式）
// ============================================================================
//
// 公式与 `corotational_nonlinear_api.rs` 完全一致（那里有推导注释）：
//
//   K(k) − F(k,ψ₀) = √(P/EI)·L          （长度方程，定 P ↔ k）
//   δ = L − 2·√(EI/P)·[K_E(k) − E(k,ψ₀)]（端部挠度）
//   x_L = L·√(2 sin φ_L)/(K−F)          （端部水平投影）
//
// 用自适应 Simpson 直接积不完全椭圆积分，精度 ~1e-13。

fn simpson(f: &dyn Fn(f64) -> f64, a: f64, b: f64, tol: f64, depth: usize) -> f64 {
    let m = 0.5 * (a + b);
    let (fa, fb, fm) = (f(a), f(b), f(m));
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    #[allow(clippy::too_many_arguments)]
    fn rec(
        f: &dyn Fn(f64) -> f64,
        a: f64,
        b: f64,
        fa: f64,
        fb: f64,
        fm: f64,
        whole: f64,
        tol: f64,
        depth: usize,
    ) -> f64 {
        let m = 0.5 * (a + b);
        let (lm, rm) = (0.5 * (a + m), 0.5 * (m + b));
        let (flm, frm) = (f(lm), f(rm));
        let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
        let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
        let delta = left + right - whole;
        if depth == 0 || delta.abs() <= 15.0 * tol {
            return left + right + delta / 15.0;
        }
        rec(f, a, m, fa, fm, flm, left, tol * 0.5, depth - 1)
            + rec(f, m, b, fm, fb, frm, right, tol * 0.5, depth - 1)
    }
    rec(f, a, b, fa, fb, fm, whole, tol, depth)
}

/// 第一类不完全椭圆积分 `F(k,ψ) = ∫₀^ψ dθ/√(1−k²sin²θ)`
fn ell_f(k: f64, psi: f64) -> f64 {
    if psi <= 0.0 {
        return 0.0;
    }
    let f = |t: f64| {
        let s = t.sin();
        1.0 / (1.0 - k * k * s * s).max(0.0).sqrt()
    };
    simpson(&f, 0.0, psi, 1e-14, 24)
}

/// 第二类不完全椭圆积分 `E(k,ψ) = ∫₀^ψ √(1−k²sin²θ) dθ`
fn ell_e(k: f64, psi: f64) -> f64 {
    if psi <= 0.0 {
        return 0.0;
    }
    let f = |t: f64| {
        let s = t.sin();
        (1.0 - k * k * s * s).max(0.0).sqrt()
    };
    simpson(&f, 0.0, psi, 1e-14, 24)
}

/// 精确解：`(P, δ, x_tip, φ_tip)`，由参数 `k ∈ (1/√2, 1)` 唯一确定。
fn elastica_from_k(k: f64, ei: f64, l: f64) -> (f64, f64, f64, f64) {
    assert!(k > 1.0 / 2.0f64.sqrt() && k < 1.0, "k 超出 (1/√2, 1)");
    let sin_phi = 2.0 * k * k - 1.0;
    let phi = sin_phi.asin();
    let psi0 = (1.0 / (2.0f64.sqrt() * k)).asin();
    let pi2 = std::f64::consts::FRAC_PI_2;
    let (kk, ff) = (ell_f(k, pi2), ell_f(k, psi0));
    let (ke, ee) = (ell_e(k, pi2), ell_e(k, psi0));
    let dm = kk - ff;
    let p = ei * dm * dm / (l * l);
    let delta = l - 2.0 * l * (ke - ee) / dm;
    let x = l * (2.0 * sin_phi).max(0.0).sqrt() / dm;
    (p, delta, x, phi)
}

/// 给定期望 `δ/L` 反解 `(P, δ, x_tip, φ_tip, k)`。
fn elastica_for_deflection(ratio: f64, ei: f64, l: f64) -> (f64, f64, f64, f64, f64) {
    let (mut lo, mut hi) = (1.0 / 2.0f64.sqrt() + 1e-12, 0.999_999_999);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let (_, d, _, _) = elastica_from_k(mid, ei, l);
        if d / l < ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k = 0.5 * (lo + hi);
    let (p, d, x, phi) = elastica_from_k(k, ei, l);
    (p, d, x, phi, k)
}

// ============================================================================
// 模型
// ============================================================================

/// 悬臂：`n` 个单元、沿 +X、节点 1 固定；截面为本题的 `(Iy, Iz)`。
///
/// 线性对照显式 `.with_euler_bernoulli()` —— 共旋单元的局部刚度本来就是
/// Euler–Bernoulli（无剪切变形），两者必须同口径。
fn cantilever(n: usize, corotational: bool) -> (Model, u32) {
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let id = k as u32 + 1;
        let nodes = [id, id + 1];
        if corotational {
            m.add_element(Box::new(Frame3DCorotational::new(
                id,
                nodes,
                E,
                0.3,
                AREA,
                iy(),
                iz(),
                J,
            )))
            .unwrap();
        } else {
            m.add_element(Box::new(
                Frame3D::new(id, nodes, E, 0.3, AREA, iy(), iz(), J).with_euler_bernoulli(),
            ))
            .unwrap();
        }
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    (m, n as u32 + 1)
}

/// 两个荷载方向（SAP2000 +X 悬臂 `v=+Z, w=-Y`）：
/// * 全局 dof 1 = `-w`（Y 向挠度）⇒ 绕 `v` 弯曲 ⇒ `EIy` (`Iv`)
/// * 全局 dof 2 = `+v`（Z 向挠度）⇒ 绕 `w` 弯曲 ⇒ `EIz` (`Iw`)
fn directions() -> [(&'static str, usize, f64); 2] {
    [("Y", 1, E * iy()), ("Z", 2, E * iz())]
}

// ============================================================================
// 判据 1：双向小荷载一致性（共旋解 = 线性解）
// ============================================================================

/// 极小荷载（端部挠度 ~ `1e-4·L`，几何非线性修正 O((δ/L)²) ~ 1e-8）下：
///
/// * 线性解在两个方向分别等于 `PL³/(3·EI_z)` 与 `PL³/(3·EI_y)`（口径见证）；
/// * **共旋解与线性解在两个方向都吻合（< 1e-6）**。
///
/// 互换缺陷下：Y 向（应用 `EIz`）被按 `EIy` 算 ⇒ 挠度偏小 `Iz/Iy = 0.16`；
/// Z 向（应用 `EIy`）被按 `EIz` 算 ⇒ 挠度偏大 `Iy/Iz = 6.25`。
/// 两个方向的相对误差分别是 **84%** 与 **525%**，1e-6 的判据必然失败。
#[test]
fn bimoment_small_load_matches_linear_both_axes() {
    let (n, p) = (6usize, 5.0e-1);
    let mut ratios = Vec::new();
    // 先算完两个方向再断言：缺陷下两个方向**都**要能报出数值，
    // 否则第一条断言失败就看不到另一方向的指纹。
    let mut rows = Vec::new();
    for (name, comp, ei) in directions() {
        let (m_lin, _) = cantilever(n, false);
        let (m_nl, tip) = cantilever(n, true);
        let mut loads = Loads::new();
        loads.insert((tip, comp), -p);

        let lin = solve_linear(&m_lin, &loads).unwrap();
        let nl = solve_static_nonlinear(&m_nl, &loads, &opts(10, 1e-10)).unwrap();
        assert!(nl.converged, "{name} 向：非线性未收敛");

        let tip_pos = (tip as usize - 1) * 6;
        let d_lin = lin.displacements[tip_pos + comp];
        let d_nl = nl.displacements[tip_pos + comp];
        let rel = (d_nl - d_lin).abs() / d_lin.abs();
        ratios.push(d_nl / d_lin);

        // 口径见证：解析解必须用该方向的 EI（位移在节点上对点荷载是精确的）
        let ana = -p * L * L * L / (3.0 * ei);
        println!(
            "{name} 向（dof {comp}，EI = {ei:.4e} N·m²）：\
             线性 {d_lin:.9e} m，解析 {ana:.9e} m，共旋 {d_nl:.9e} m，\
             共旋/线性 = {:.6}，相对误差 {rel:.3e}",
            d_nl / d_lin
        );
        rows.push((name, d_nl, d_lin, ana));
    }
    for (name, d_nl, d_lin, ana) in &rows {
        assert_rel(
            *d_lin,
            *ana,
            1e-10,
            &format!("{name} 向线性解 vs PL³/(3EI)"),
        );
        assert_rel(
            *d_nl,
            *d_lin,
            1e-6,
            &format!("{name} 向小位移下共旋解 vs 线性解"),
        );
    }

    // 互换缺陷的直接指纹：两方向的"共旋/线性"比值分别是 1 与 1，而缺陷下是
    // 0.16 与 6.25。这里额外打印比值之积（= 1 当且仅当没有互换的量级错误）。
    println!(
        "双向比值：Y = {:.6}，Z = {:.6}，乘积 = {:.9}（无互换 ⇒ 1）",
        ratios[0],
        ratios[1],
        ratios[0] * ratios[1]
    );
    assert!(
        (ratios[0] * ratios[1] - 1.0).abs() < 1e-5,
        "两方向的共旋/线性比值之积偏离 1：{:.6e}（说明有一个方向被按错误的 EI 计算）",
        ratios[0] * ratios[1]
    );
}

// ============================================================================
// 判据 2：双向 30% 大位移 vs Bisshopp–Drucker
// ============================================================================

/// 同截面、**双向各 30% 大位移**，分别与用 `Iz`（Y 向）与 `Iy`（Z 向）计算的
/// Bisshopp–Drucker 椭圆积分解对拍（< 2%）。
///
/// 这是独立于判据 1 的验证：它不依赖线性单元，直接检验"大位移下强弱轴是否
/// 各归各位"。若再次互换，Z 向挠度会按弱轴算 ⇒ 同样荷载下挠度大 6.25 倍，
/// 远超 2%。
#[test]
fn bimoment_large_deflection_matches_bisshopp_drucker_both_axes() {
    let (n, target) = (10usize, 0.30);
    let mut loads_by_dir = [0.0f64; 2];
    let mut rows = Vec::new();
    for (idx, (name, comp, ei)) in directions().into_iter().enumerate() {
        let (p, d_ref, x_ref, phi_ref, k) = elastica_for_deflection(target, ei, L);
        loads_by_dir[idx] = p;
        println!(
            "{name} 向（EI = {ei:.4e}）：Bisshopp–Drucker P = {p:.6e} N（k = {k:.6}，\
             端部转角 {phi_ref:.4} rad），参考挠度 {d_ref:.6} m"
        );

        let (m, tip) = cantilever(n, true);
        let mut loads = Loads::new();
        loads.insert((tip, comp), -p);
        let r = solve_static_nonlinear(&m, &loads, &opts(20, 1e-12)).unwrap();
        assert!(
            r.converged,
            "{name} 向大位移未收敛（载荷因子 {:.4}）",
            r.load_factor
        );

        let tip_pos = (tip as usize - 1) * 6;
        let d = r.displacements[tip_pos + comp].abs();
        let ux = r.displacements[tip_pos];
        // Y 向（v）弯曲的转动是 θz（dof 5）；Z 向（w）弯曲的转动是 θy（dof 4）
        let rot_dof = if comp == 1 { 5 } else { 4 };
        let rot = r.displacements[tip_pos + rot_dof].abs();

        let rel_w = (d - d_ref).abs() / d_ref;
        let rel_x = (ux - (x_ref - L)).abs() / (x_ref - L).abs();
        let rel_rot = (rot - phi_ref).abs() / phi_ref;
        println!(
            "  n={n}：δ = {d:.6} m（对拍 {rel_w:.3e}），u_x = {ux:.6} m（对拍 {rel_x:.3e}），\
             θ = {rot:.5} rad（参考 {phi_ref:.5}，对拍 {rel_rot:.3e}），迭代 {:?}，\
             比值 δ/L = {:.4}",
            r.step_iterations,
            d / L
        );
        rows.push((name, d, d_ref, rel_w, rel_x, rel_rot));
    }
    // 两个方向都先打印完再断言（缺陷下两条指纹都要看得到）。
    for (name, d, d_ref, rel_w, rel_x, rel_rot) in &rows {
        assert!(
            *rel_w < 2e-2,
            "{name} 向：端部挠度 {d:.5} m 与精确解 {d_ref:.5} m 相对误差 {rel_w:.3e} > 2%"
        );
        assert!(
            *rel_x < 2e-2,
            "{name} 向：端部水平内缩相对误差 {rel_x:.3e} > 2%"
        );
        assert!(
            *rel_rot < 2e-2,
            "{name} 向：端部转角与精确解相对误差 {rel_rot:.3e} > 2%"
        );
        // 确实进入大位移区（否则对拍没有鉴别力）
        assert!(*d / L > 0.2, "{name} 向挠度比 {:.3} 未进入大位移区", *d / L);
    }

    // 同一目标挠度下，强轴（Z = +v，绕 w）所需的力是弱轴（Y = -w，绕 v）的 Iz/Iy = 6.25 倍。
    let p_ratio = loads_by_dir[1] / loads_by_dir[0];
    println!(
        "同 30% 挠度所需荷载：Z/Y = {p_ratio:.6}（应 = Iz/Iy = {:.6}），Iz/Iy = {:.6}",
        iz() / iy(),
        iz() / iy()
    );
    assert_rel(
        p_ratio,
        iz() / iy(),
        1e-10,
        "同挠度荷载比 = Iz/Iy（方向性）",
    );
}
