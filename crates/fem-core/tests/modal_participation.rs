//! 模态参与系数 / 有效模态质量验收（解析对拍）。
//!
//! 1. 单层剪切型 2 自由度：手算 `M`、`K`，频率与参与系数对拍 1e-9；
//! 2. 悬臂梁：X 方向累计质量参与比在全部有限模态下 → 1.0（1e-8）；
//! 3. 总质量守恒：`Σ_j m_eff,j^d = total_mass[d]`（三方向，1e-8）；
//! 4. 对称结构：X/Y 总质量相同、参与系数对应（1e-9）；
//! 5. 偏心（质量偏置）结构：平动/扭转耦合，闭式 2×2 解析对拍 1e-9，
//!    并报告 X/Y 累计参与比之和（理论值 2）。
//!
//! 归一化：`solve_modal` 的振型为质量归一化 `φᵀMφ = 1`。

use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_abs(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs();
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，绝对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 取方向 `d` 的参与系数（展平布局 `[mode][dir]`）。
fn factor(p: &fem_core::modal::ModalParticipation, mode: usize, dir: usize) -> f64 {
    p.factors[mode * 3 + dir]
}

fn eff_mass(p: &fem_core::modal::ModalParticipation, mode: usize, dir: usize) -> f64 {
    p.effective_mass[mode * 3 + dir]
}

/// 全模态下 `Σ_j m_eff,j^d = total_mass[d]` 的相对误差。
fn conservation_error(p: &fem_core::modal::ModalParticipation, dir: usize) -> f64 {
    let n = p.factors.len() / 3;
    let sum: f64 = (0..n).map(|k| eff_mass(p, k, dir)).sum();
    (sum - p.total_mass[dir]).abs() / p.total_mass[dir].abs().max(1e-300)
}

// ---------------------------------------------------------------------------
// 1. 单层剪切型 2 自由度
// ---------------------------------------------------------------------------

/// 两层剪切型：轴向杆当层间弹簧（`k = EA/L`），节点集中质量。
///
/// 自由自由度 = 两层的 X 平动（`u1, u2`），手算：
/// ```text
///   M = diag(m1, m2)
///   K = [[k1 + k2, -k2],
///        [  -k2   ,  k2]]
/// ```
fn shear_2dof(k1: f64, k2: f64, m1: f64, m2: f64) -> Model {
    let (e, a) = (200e9, 0.01);
    let l1 = e * a / k1;
    let l2 = e * a / k2;
    let mut model = Model::new(2);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l1, 0.0, 0.0]).unwrap();
    model.add_node(3, [l1 + l2, 0.0, 0.0]).unwrap();
    // ndim = 1 → 只使用 X 分量（Y 自由度无人使用，会被模型剔除）
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model
        .add_element(Box::new(Truss::new(2, [2, 3], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m1).unwrap();
    model.add_nodal_mass(3, 0, m2).unwrap();
    model
}

/// 2×2 广义特征问题闭式解：返回 `(λ1, λ2)` 与两阶振型（`φᵀMφ = 1`）。
fn shear_analytic(k1: f64, k2: f64, m1: f64, m2: f64) -> (f64, f64, [f64; 2], [f64; 2]) {
    let kuu = k1 + k2;
    let (a, b, c) = (m1 * m2, -(kuu * m2 + k2 * m1), k1 * k2);
    let disc = (b * b - 4.0 * a * c).sqrt();
    let l1 = (-b - disc) / (2.0 * a);
    let l2 = (-b + disc) / (2.0 * a);
    // 第一式：(kuu − λ m1) φ1 − k2 φ2 = 0
    let phi = |lam: f64| {
        let r = (kuu - lam * m1) / k2; // φ2 / φ1
        let s = 1.0 / (m1 + m2 * r * r).sqrt();
        let mut p = [s, s * r];
        // 统一符号：φ1 > 0（振型整体符号本来任意，方便与 FE 对拍）
        if p[0] < 0.0 {
            p = [-p[0], -p[1]];
        }
        p
    };
    let p1 = phi(l1);
    let p2 = phi(l2);
    (l1, l2, p1, p2)
}

#[test]
fn shear_2dof_frequencies_and_participation_match_hand_calculation() {
    let (k1, k2, m1, m2) = (1.0e9, 2.0e9, 1200.0, 1800.0);
    let model = shear_2dof(k1, k2, m1, m2);
    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged, "子空间迭代未收敛");
    assert_eq!(r.eigenvalues.len(), 2);

    let (l1, l2, p1, p2) = shear_analytic(k1, k2, m1, m2);
    assert_rel(r.eigenvalues[0], l1, 1e-9, "剪切型 λ1");
    assert_rel(r.eigenvalues[1], l2, 1e-9, "剪切型 λ2");
    let f = |l: f64| l.sqrt() / (2.0 * std::f64::consts::PI);
    assert_rel(r.frequencies[0], f(l1), 1e-9, "剪切型 f1");
    assert_rel(r.frequencies[1], f(l2), 1e-9, "剪切型 f2");

    let p = r.participation.as_ref().expect("缺省应计算参与系数");
    assert_eq!(p.factors.len(), 6, "参与系数长度 = 模态数 × 3");
    assert_eq!(p.effective_mass.len(), 6);
    assert_eq!(p.cumulative_ratio.len(), 3);
    assert_eq!(p.total_mass.len(), 3);

    // 方向质量：X = m1 + m2；Y/Z 无质量自由度
    assert_rel(p.total_mass[0], m1 + m2, 1e-14, "X 方向总质量");
    assert_abs(p.total_mass[1], 0.0, 1e-14, "Y 方向总质量");
    assert_abs(p.total_mass[2], 0.0, 1e-14, "Z 方向总质量");
    assert_abs(p.cumulative_ratio[1], 0.0, 1e-14, "Y 累计参与比（无质量）");
    assert_abs(p.cumulative_ratio[2], 0.0, 1e-14, "Z 累计参与比（无质量）");

    // 解析参与系数：Γ_j = φ_jᵀ M r_x = m1 φ_j1 + m2 φ_j2（质量归一化）
    for (j, phi) in [p1, p2].iter().enumerate() {
        let gamma = m1 * phi[0] + m2 * phi[1];
        assert_rel(
            factor(p, j, 0).abs(),
            gamma.abs(),
            1e-9,
            &format!("剪切型第 {} 阶参与系数", j + 1),
        );
        assert_rel(
            eff_mass(p, j, 0),
            gamma * gamma,
            1e-9,
            &format!("剪切型第 {} 阶有效模态质量", j + 1),
        );
        // 振型整体符号任意：|Γ| 已对拍；同时确认振型自身质量归一化
        let mphi: f64 = {
            let mode = &r.modes[j];
            // 自由自由度：节点 2/3 的 X 分量 = 全局 2 与 4
            mode[2] * mode[2] * m1 + mode[4] * mode[4] * m2
        };
        assert_rel(mphi, 1.0, 1e-8, "振型质量归一化 φᵀMφ");
    }

    // 全部模态 → 累计参与比 = 1
    assert_rel(p.cumulative_ratio[0], 1.0, 1e-9, "剪切型累计 X 参与比");
    // 守恒判据
    assert!(conservation_error(p, 0) < 1e-9, "剪切型守恒");
}

// ---------------------------------------------------------------------------
// 2. 悬臂梁：X 方向累计质量参与比 → 1.0
// ---------------------------------------------------------------------------

fn cantilever_2d(n: usize) -> Model {
    let (l, e, a, i, rho) = (10.0, 200e9, 0.01, 1.0e-3, 7850.0);
    let mut model = Model::new(3);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(
                Frame2D::new(k as u32 + 1, [k as u32 + 1, k as u32 + 2], e, a, i).with_density(rho),
            ))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2]).unwrap();
    model
}

#[test]
fn cantilever_x_cumulative_participation_reaches_one() {
    // 4 个单元：自由节点 4 个，X/Y 平动有质量 → rank(M) = 8。
    // 请求 8 阶 = 全部有限模态，子空间维数取 8（= rank），一次 Ritz 即精确。
    let n = 4usize;
    let model = cantilever_2d(n);
    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2 * n,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    let p = r.participation.as_ref().unwrap();
    assert_rel(
        p.cumulative_ratio[0],
        1.0,
        1e-8,
        "悬臂梁 X 方向累计质量参与比（全部有限模态）",
    );

    // 总质量 = 自由节点集中质量之和：(n − 0.5)·ρAL
    let (l, a, rho) = (10.0, 0.01, 7850.0);
    // 单元长度 = l / n；自由节点质量 = (n − 0.5) 个单元质量
    let expected = (n as f64 - 0.5) * rho * a * (l / n as f64);
    assert_rel(p.total_mass[0], expected, 1e-12, "悬臂梁 X 方向自由质量");
    // 对称截面 → Y 方向总质量相同
    assert_rel(p.total_mass[1], expected, 1e-12, "悬臂梁 Y 方向自由质量");
    assert!(conservation_error(p, 0) < 1e-8, "悬臂梁 X 方向守恒");
}

// ---------------------------------------------------------------------------
// 3. 总质量守恒（三方向）
// ---------------------------------------------------------------------------

fn cantilever_3d(n: usize) -> Model {
    let (e, nu, a, iy, iz, j, rho) = (200e9, 0.3, 0.01, 1.0e-3, 1.0e-3, 2.0e-3, 7850.0);
    let l = 9.0;
    let mut model = Model::new(6);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [0.0, 0.0, k as f64 * l / n as f64])
            .unwrap();
    }
    for k in 0..n {
        model
            .add_element(Box::new(
                Frame3D::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    e,
                    nu,
                    a,
                    iy,
                    iz,
                    j,
                )
                .with_euler_bernoulli()
                .with_density(rho),
            ))
            .unwrap();
    }
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model
}

#[test]
fn total_mass_conservation_all_three_directions() {
    // 3 个单元：自由节点 3 个，每节点 3 个平动有质量 → rank(M) = 9
    let n = 3usize;
    let model = cantilever_3d(n);
    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 3 * n,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    let p = r.participation.as_ref().unwrap();

    let (a, rho) = (0.01, 7850.0);
    let l = 9.0;
    let element_mass = rho * a * (l / n as f64);
    let expected = (n as f64 - 0.5) * element_mass;
    for d in 0..3 {
        assert_rel(
            p.total_mass[d],
            expected,
            1e-12,
            &format!("3D 悬臂梁方向 {d} 自由质量"),
        );
        assert!(
            conservation_error(p, d) < 1e-8,
            "方向 {d}: Σm_eff / total − 1 = {:.3e}",
            conservation_error(p, d)
        );
        assert_rel(
            p.cumulative_ratio[d],
            1.0,
            1e-8,
            &format!("方向 {d} 累计参与比（全部有限模态）"),
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 对称结构：X / Y 总质量相同、参与系数对应
// ---------------------------------------------------------------------------

/// 两条互相垂直、互不耦合的 1 自由度链（同刚度、同质量）→ X/Y 完全对称。
fn symmetric_xy() -> Model {
    let (e, a, l, m) = (200e9f64, 0.01, 4.0, 500.0);
    let mut model = Model::new(2);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model.add_node(3, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(4, [0.0, l, 0.0]).unwrap();
    // X 链：节点 1–2；Y 链：节点 3–4（ndim = 2，另一方向由约束锁住）
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 2)))
        .unwrap();
    model
        .add_element(Box::new(Truss::new(2, [3, 4], e, a, 2)))
        .unwrap();
    model.fix(1, &[0, 1]).unwrap();
    model.fix(2, &[1]).unwrap();
    model.fix(3, &[0, 1]).unwrap();
    model.fix(4, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model.add_nodal_mass(4, 1, m).unwrap();
    model
}

#[test]
fn symmetric_structure_x_and_y_participation_correspond() {
    let (e, a, l, m) = (200e9f64, 0.01, 4.0, 500.0);
    let model = symmetric_xy();
    let r = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    let p = r.participation.as_ref().unwrap();

    // X/Y 铰接链完全对称 → 频率二重根
    let f = (e * a / l / m).sqrt() / (2.0 * std::f64::consts::PI);
    assert_rel(r.frequencies[0], f, 1e-10, "对称结构 f1");
    assert_rel(r.frequencies[1], f, 1e-10, "对称结构 f2");

    // 总质量相同
    assert_rel(p.total_mass[0], m, 1e-12, "X 方向总质量");
    assert_rel(p.total_mass[1], m, 1e-12, "Y 方向总质量");
    assert_rel(p.total_mass[0], p.total_mass[1], 1e-12, "X/Y 总质量相同");

    // 二重根的二阶子空间里，振型是任意 M-正交混合；但每个模态满足
    // Γ_x² + Γ_y² = m，且两个方向的累计参与比相同 → “参与系数对应”。
    for k in 0..2 {
        assert_rel(
            eff_mass(p, k, 0) + eff_mass(p, k, 1),
            m,
            1e-9,
            &format!("第 {} 阶 Γx²+Γy²", k + 1),
        );
    }
    assert_rel(p.cumulative_ratio[0], 1.0, 1e-9, "X 累计参与比");
    assert_rel(p.cumulative_ratio[1], 1.0, 1e-9, "Y 累计参与比");
    assert_rel(
        p.cumulative_ratio[0],
        p.cumulative_ratio[1],
        1e-9,
        "X/Y 累计参与比对应",
    );
    let sum_x: f64 = (0..2).map(|k| eff_mass(p, k, 0)).sum();
    let sum_y: f64 = (0..2).map(|k| eff_mass(p, k, 1)).sum();
    assert_rel(sum_x, sum_y, 1e-9, "X/Y 有效模态质量之和对应");
    // Z 方向无平动自由度
    assert_abs(p.total_mass[2], 0.0, 1e-14, "Z 方向总质量");
    assert_abs(p.cumulative_ratio[2], 0.0, 1e-14, "Z 累计参与比");
}

// ---------------------------------------------------------------------------
// 5. 偏心（质量偏置）结构：平动–扭转耦合
// ---------------------------------------------------------------------------

/// 单层偏心结构（标准两自由度偏心模型）：
///
/// * 质量全部在顶部节点（CM 取节点位置），`m` 与转动惯量 `J = m r²`；
/// * 竖向柱在顶部相对节点沿全局 Y 偏 `e`（刚度中心偏离 CM），柱顶转角 `θx/θy`
///   被约束，只保留 `u_x, u_y, θz`；
/// * 于是精确的 3×3 系统为
///   ```text
///     M = diag(m, m, J)
///     K = [[kx, 0, -e·kx],
///          [0, ky,   0  ],
///          [-e·kx, 0, e²kx + GJ/L]]
///   ```
///   X 平动与扭转耦合（偏心），Y 平动独立。`kx = 12EIz/L³`（局部 e2 = 全局 X，
///   柱为 Euler–Bernoulli，柱顶转角约束后取 12EI/L³），`ky = 12EIy/L³`。
struct Eccentric {
    model: Model,
    m: f64,
    jrot: f64,
    kx: f64,
    ky: f64,
    kt: f64,
    e: f64,
}

fn eccentric_column(l: f64, e_off: f64, m: f64, r_gyr: f64) -> Eccentric {
    let (e_mod, nu, a, iy, iz, jt) = (200e9, 0.3, 0.01, 2.0e-4, 1.0e-4, 2.0e-4);
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [0.0, 0.0, l]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], e_mod, nu, a, iy, iz, jt)
                .with_euler_bernoulli()
                // 柱顶（j 端）相对节点沿全局 +Y 偏 e_off
                .with_offsets([0.0, 0.0, 0.0], [0.0, e_off, 0.0]),
        ))
        .unwrap();
    // 底部固结；顶部约束 u_z、θx、θy，保留 u_x、u_y、θz
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[2, 3, 4]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model.add_nodal_mass(2, 1, m).unwrap();
    model.add_nodal_mass(2, 5, m * r_gyr * r_gyr).unwrap();

    let g = e_mod / (2.0 * (1.0 + nu));
    Eccentric {
        model,
        m,
        jrot: m * r_gyr * r_gyr,
        kx: 12.0 * e_mod * iz / (l * l * l),
        ky: 12.0 * e_mod * iy / (l * l * l),
        kt: g * jt / l,
        e: e_off,
    }
}

/// 闭式求解 X–扭转 2×2 块：返回 `(λ1, λ2, m_eff1, m_eff2)`（X 方向）。
fn eccentric_x_analytic(c: &Eccentric) -> (f64, f64, f64, f64) {
    let (k, e, m, j) = (c.kx, c.e, c.m, c.jrot);
    let d = e * e * k + c.kt;
    // det(K − λM) = 0
    let sum = k / m + d / j;
    let prod = (k * d - (e * k) * (e * k)) / (m * j); // = k·kt /(m·J)
    let disc = (sum * sum - 4.0 * prod).sqrt();
    let l1 = (sum - disc) / 2.0;
    let l2 = (sum + disc) / 2.0;
    // 振型比值 s = φθ/φu = (k − λm)/(e k)（注意 K_uθ = −e k）
    let meff = |lam: f64| {
        let s = (k - lam * m) / (e * k);
        // φu² (m + J s²) = 1 → m_eff = m² φu²
        m * m / (m + j * s * s)
    };
    (l1, l2, meff(l1), meff(l2))
}

#[test]
fn eccentric_structure_translation_torsion_coupling_matches_analytic() {
    let (l, e_off, m, r) = (3.0, 0.3, 1000.0, 0.5);
    let c = eccentric_column(l, e_off, m, r);
    let r_mod = solve_modal(
        &c.model,
        &ModalOptions {
            num_modes: 3,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r_mod.converged);
    assert_eq!(r_mod.eigenvalues.len(), 3, "3 个有质量自由自由度");

    let p = r_mod.participation.as_ref().unwrap();
    // X/Y 质量相同；Z 无质量（顶部 u_z 被约束）
    assert_rel(p.total_mass[0], m, 1e-12, "偏心结构 X 总质量");
    assert_rel(p.total_mass[1], m, 1e-12, "偏心结构 Y 总质量");
    assert_abs(p.total_mass[2], 0.0, 1e-14, "偏心结构 Z 总质量");

    // 解析：X–扭转块 2 阶 + 独立的 Y 平动 1 阶
    let (l1, l2, me1, me2) = eccentric_x_analytic(&c);
    let ly = c.ky / c.m;
    let mut expected = vec![(l1, Some(me1)), (l2, Some(me2)), (ly, None)];
    expected.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    for (k, &(lam, meff)) in expected.iter().enumerate() {
        assert_rel(
            r_mod.eigenvalues[k],
            lam,
            1e-9,
            &format!("偏心结构 λ{}", k + 1),
        );
        if let Some(meff) = meff {
            assert_rel(
                eff_mass(p, k, 0),
                meff,
                1e-9,
                &format!("偏心结构第 {} 阶 X 有效质量", k + 1),
            );
        } else {
            // 纯 Y 平动模态：X 参与系数为 0，Y 有效质量 = m
            assert_abs(factor(p, k, 0), 0.0, 1e-9, "纯 Y 模态 X 参与系数");
            assert_rel(eff_mass(p, k, 1), m, 1e-9, "纯 Y 模态有效质量");
        }
    }

    // 平动–扭转混合：两个 X–扭转模态都同时有平动与转动分量
    let mixed = expected.iter().filter(|(_, me)| me.is_some()).count();
    assert_eq!(mixed, 2, "应有两个 X–扭转耦合模态");
    // 报告：X/Y 累计参与比之和 = 2（每个方向的质量都 100% 参与）
    let sum_ratio = p.cumulative_ratio[0] + p.cumulative_ratio[1];
    assert_rel(
        sum_ratio,
        2.0,
        1e-8,
        "偏心结构 X+Y 累计参与比之和（理论值 2）",
    );
    // 守恒（每个方向）
    assert!(conservation_error(p, 0) < 1e-8, "偏心结构 X 守恒");
    assert!(conservation_error(p, 1) < 1e-8, "偏心结构 Y 守恒");

    // 转动分量：两阶耦合模态的 θz 分量都非零（若 e = 0 则一阶为纯平动）
    let theta = |k: usize| r_mod.modes[k][11];
    let has_torsion = expected
        .iter()
        .enumerate()
        .filter(|(_, (_, me))| me.is_some())
        .all(|(k, _)| theta(k).abs() > 1e-6);
    assert!(has_torsion, "平动–扭转模态应含非零 θz 分量");
}

// ---------------------------------------------------------------------------
// 附加：关闭参与系数不改变频率/振型
// ---------------------------------------------------------------------------

#[test]
fn disabling_participation_keeps_modal_numbers_unchanged() {
    let model = shear_2dof(1.0e9, 2.0e9, 1200.0, 1800.0);
    let on = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let off = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 2,
            subspace_extra: 0,
            compute_participation: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(on.participation.is_some());
    assert!(off.participation.is_none());
    assert_eq!(on.eigenvalues, off.eigenvalues);
    assert_eq!(on.frequencies, off.frequencies);
    assert_eq!(on.modes, off.modes);
    assert_eq!(on.iterations, off.iterations);
    assert_eq!(on.converged, off.converged);
}
