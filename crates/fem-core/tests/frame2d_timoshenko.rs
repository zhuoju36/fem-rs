//! 平面框架 **Timoshenko（含剪切变形）** 单元的解析解对拍。
//!
//! 端部集中力悬臂梁（Timoshenko 梁）闭式解：
//!
//! ```text
//!   δ = PL³/(3EI) + PL/(G·A_s) = PL³(4+φ)/(12EI)
//!   θ = PL²/(2EI)                      （截面转角，不含剪切滑移角）
//!   φ = 12EI/(G·A_s·L²)
//! ```
//!
//! 深梁算例：`L=1.2, b=0.3, h=0.4, ν=0.2` ⇒ `A=0.12, I=1.6e-3, A_s=0.1, φ=0.32`。
//!
//! 修正前内核的弯曲块用了 `(12, 4+φ, 2−φ, 4+φ)` 但**漏乘整体 `1/(1+φ)`**，
//! 等价于抗弯刚度放大 `(1+φ)=1.32` 倍，悬臂挠度偏低 `1−1/1.32 = 24.2%`。
//! 本文件把正确闭式解咬到 `1e-9`，任何退回都会立刻失败。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::model::Model;

const E: f64 = 30e9;
const NU: f64 = 0.2;
const A: f64 = 0.12; // b·h = 0.3 × 0.4
const I: f64 = 1.6e-3; // b·h³/12
const AS_: f64 = 5.0 / 6.0 * A; // 矩形截面 κ = 5/6
const L: f64 = 1.2;
const P: f64 = 1.0e5;

fn shear_modulus() -> f64 {
    E / (2.0 * (1.0 + NU))
}

fn phi() -> f64 {
    12.0 * E * I / (shear_modulus() * AS_ * L * L)
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 深梁悬臂（单元级）：挠度与转角都对 Timoshenko 闭式解，`1e-9`。
#[test]
fn deep_cantilever_matches_timoshenko_closed_form() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [L, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I).with_shear(shear_modulus(), AS_),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -P);
    let r = solve_linear(&model, &loads).unwrap();

    let delta = P * L.powi(3) / (3.0 * E * I) + P * L / (shear_modulus() * AS_);
    // 同一闭式解的另一种写法：PL³(4+φ)/(12EI)
    let delta_phi = P * L.powi(3) * (4.0 + phi()) / (12.0 * E * I);
    assert_rel(delta, delta_phi, 1e-14, "两种闭式解写法自洽");

    assert_rel(r.displacements[4], -delta, 1e-9, "Timoshenko 悬臂挠度");
    // 截面转角：剪切只贡献滑移角，不改变截面转角
    assert_rel(
        r.displacements[5],
        -P * L * L / (2.0 * E * I),
        1e-9,
        "悬臂端截面转角",
    );
}

/// 剪切变形占比：`δ_shear/δ_bending = φ/4`（本算例 8%）。
///
/// 若漏乘 `1/(1+φ)`，刚度被整体放大，这一占比会被算成负值/错值——
/// 本条与上一条一起把 φ 的**量值**也钉住。
#[test]
fn shear_deflection_share_is_phi_over_four() {
    let build = |shear: Option<(f64, f64)>| {
        let mut model = Model::new(3);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [L, 0.0, 0.0]).unwrap();
        let mut el = Frame2D::new(1, [1, 2], E, A, I);
        if let Some((g, as_)) = shear {
            el = el.with_shear(g, as_);
        }
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 1), -P);
        -solve_linear(&model, &loads).unwrap().displacements[4]
    };
    let bending = build(None);
    let timo = build(Some((shear_modulus(), AS_)));
    let share = (timo - bending) / bending;
    assert_rel(share, phi() / 4.0, 1e-9, "剪切挠度占比 φ/4");
    assert!(
        (share - 0.08).abs() < 1e-12,
        "φ=0.32 ⇒ 剪切占比 8%，实际 {share}"
    );
}

/// `A_s = ∞` ⇒ `φ = 0` ⇒ 精确退化为 Euler–Bernoulli（与漏乘因子的错误实现无关）。
#[test]
fn infinite_shear_area_recovers_euler_bernoulli() {
    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [L, 0.0, 0.0]).unwrap();
    // 显式给出 A_s = ∞：φ = 0，弯曲块回到经典的 12 / 6L / 4L² / 2L²
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], E, A, I).with_shear(shear_modulus(), f64::INFINITY),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -P);
    let r = solve_linear(&model, &loads).unwrap();
    assert_rel(
        r.displacements[4],
        -P * L.powi(3) / (3.0 * E * I),
        1e-12,
        "A_s=∞ 悬臂挠度（Euler–Bernoulli）",
    );
    assert_rel(
        r.displacements[5],
        -P * L * L / (2.0 * E * I),
        1e-12,
        "A_s=∞ 端部转角（Euler–Bernoulli）",
    );
}

/// 修正前后对比（回归说明，不是近似）：
/// 修正前内核解 = 正确解 / (1+φ)，本算例偏低 24.24%。
#[test]
fn regression_old_missing_factor_was_24_percent_low() {
    let phi = phi();
    assert_rel(phi, 0.32, 1e-12, "深梁 φ");
    let deficit = 1.0 - 1.0 / (1.0 + phi);
    assert_rel(
        deficit,
        0.242_424_242_424_242_42,
        1e-12,
        "旧实现挠度偏低比例",
    );
}
