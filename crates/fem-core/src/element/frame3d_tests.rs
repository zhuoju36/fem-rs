use super::*;
use crate::analysis::{solve_linear, solve_linear_with, Loads};
use crate::model::Model;

fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>) -> ElemCtx<'static> {
    let dof: Vec<usize> = (0..12).collect();
    let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
    let u: &'static [f64] = Box::leak(Box::new(u));
    let dof_index: &'static [usize] = Box::leak(Box::new(dof));
    ElemCtx {
        coords,
        u,
        dof_index,
    }
}

/// 沿 +X 的水平单元应遵循 SAP2000 局部轴约定：`u = +X, v = +Z, w = -Y`；
/// 沿 +Z 的竖直单元应满足 `u = +Z, v = +X, w = +Y`。
#[test]
fn axis_aligned_transform_is_identity() {
    let f = Frame3D::new(1, [1, 2], 1.0, 0.3, 1.0, 1.0, 1.0, 1.0);
    let c_x = ctx([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], vec![0.0; 12]);
    let t_x = f.transform(&c_x).unwrap();
    let expect_x = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (t_x[i][j] - expect_x[i][j]).abs() < 1e-12,
                "Tx[{i}][{j}] = {}",
                t_x[i][j]
            );
        }
    }
    let c_z = ctx([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]], vec![0.0; 12]);
    let t_z = f.transform(&c_z).unwrap();
    let expect_z = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (t_z[i][j] - expect_z[i][j]).abs() < 1e-12,
                "Tz[{i}][{j}] = {}",
                t_z[i][j]
            );
        }
    }
}

/// 刚体平移不产生内力
#[test]
fn rigid_translation_gives_no_internal_force() {
    let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
    let c = ctx(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
    );
    let (_, f_int) = f.tangent(&c).unwrap();
    let tol = 1e-6;
    for (i, v) in f_int.iter().enumerate() {
        assert!(v.abs() < tol, "f[{i}] = {v}");
    }
}

/// 局部刚度矩阵对称
#[test]
fn local_stiffness_is_symmetric() {
    let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
    let k = f.local_stiffness(5.0);
    for i in 0..12 {
        for j in 0..12 {
            assert!(
                (k[i * 12 + j] - k[j * 12 + i]).abs() <= 1e-9 * (1.0 + k[i * 12 + j].abs()),
                "K[{i}][{j}] 不对称"
            );
        }
    }
}

/// 局部 12×12 矩阵的行主序索引。
fn at(row: usize, col: usize) -> usize {
    row * 12 + col
}

/// 绕 z 弯曲子块：Euler 时 `k(v1, rz1) = 6EIz/L²`（正号）；
/// Timoshenko 时为 `6EIz/(L²(1+φ_z))`，且绕 y 的 6L 项符号相反。
#[test]
fn bending_about_z_block() {
    let l = 5.0;
    let (e, a, iy, iz) = (200e9, 0.01, 1e-3, 2e-3);
    let eiz = e * iz;
    let eiy = e * iy;

    // ── Euler–Bernoulli 对拍开关：A_s = ∞ → φ = 0 ──
    let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3).with_euler_bernoulli();
    let k = f.local_stiffness(l);
    // v1 = index 1, rz1 = index 5
    let expect = 6.0 * eiz / (l * l);
    assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
    // w1 = index 2, ry1 = index 4 → 绕 y 弯曲，符号为负
    let expect = 6.0 * eiy / (l * l);
    assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);

    // ── 默认 Timoshenko：6L 项被 1/(1+φ) 折减 ──
    let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3);
    let g = f.shear_modulus();
    let as_ = SHEAR_FACTOR_RECT * a;
    let phi_z = 12.0 * e * iz / (g * as_ * l * l);
    let phi_y = 12.0 * e * iy / (g * as_ * l * l);
    let k = f.local_stiffness(l);
    let expect = 6.0 * eiz / ((1.0 + phi_z) * l * l);
    assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
    let expect = 6.0 * eiy / ((1.0 + phi_y) * l * l);
    assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);
    // 转动–转动项 (4+φ)L²·EI/(L³(1+φ))：k(v1, v1) 只用 φ_z
    let k11 = eiz / (l * l * l * (1.0 + phi_z)) * 12.0;
    assert!((k[at(1, 1)] - k11).abs() / k11 < 1e-12);
    // 对称
    assert!((k[at(1, 5)] - k[at(5, 1)]).abs() < 1e-9 * k[at(1, 1)].abs().max(1.0));
}

/// 自重一致节点荷载（水平构件）：SAP2000 下全局 −Z 在局部 −v，剪力 `wL/2` + 绕 w 端弯矩 `∓wL²/12`。
#[test]
fn self_weight_local_vector_horizontal_member() {
    let (rho, g, l) = (2500.0, 9.81, 5.0);
    let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(rho);
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
    let t = f.transform(&c).unwrap();
    let fl = f.local_self_weight(&c, &t, g).unwrap();
    let w = rho * 0.01 * g;
    // 局部 v 向（绕 w 弯曲）：剪力 −wL/2，端弯矩 rw1 = −wL²/12、rw2 = +wL²/12
    assert!((fl[1] + w * l / 2.0).abs() < 1e-12);
    assert!((fl[5] + w * l * l / 12.0).abs() < 1e-12);
    assert!((fl[7] + w * l / 2.0).abs() < 1e-12);
    assert!((fl[11] - w * l * l / 12.0).abs() < 1e-12);
    // 其余分量为 0（水平梁无轴向/局部 w 分量）
    for (i, v) in fl.iter().enumerate() {
        if ![1usize, 5, 7, 11].contains(&i) {
            assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
        }
    }
    // 合力 = 总重（方向为全局 −Z = −v），端弯矩自平衡
    let total: f64 = [fl[1], fl[7]].iter().sum();
    assert!((total + w * l).abs() < 1e-12);
}

/// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`，无端弯矩。
#[test]
fn self_weight_local_vector_vertical_member_is_axial() {
    let (rho, g, l) = (2500.0, 9.81, 5.0);
    let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(rho);
    let c = ctx([[0.0, 0.0, 0.0], [0.0, 0.0, l]], vec![0.0; 12]);
    let t = f.transform(&c).unwrap();
    let fl = f.local_self_weight(&c, &t, g).unwrap();
    let w = rho * 0.01 * g;
    assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
    assert!((fl[6] + w * l / 2.0).abs() < 1e-12);
    for (i, v) in fl.iter().enumerate() {
        if i != 0 && i != 6 {
            assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
        }
    }
}
// =====================================================================
// 冻结的"改造前"实现（零值回归的逐位基线）
// =====================================================================

/// **改造前的 `local_stiffness`**（逐字副本，不得改动）。
fn legacy_local_stiffness(f: &Frame3D, l: f64) -> Vec<f64> {
    let n = 12;
    let mut k = vec![0.0; n * n];
    let ea_l = f.e * f.a / l;
    for (i, j, v) in [
        (0usize, 0usize, ea_l),
        (0, 6, -ea_l),
        (6, 0, -ea_l),
        (6, 6, ea_l),
    ] {
        k[i * n + j] += v;
    }
    let gj_l = f.j * f.shear_modulus() / l;
    for (i, j, v) in [
        (3usize, 3usize, gj_l),
        (3, 9, -gj_l),
        (9, 3, -gj_l),
        (9, 9, gj_l),
    ] {
        k[i * n + j] += v;
    }
    let g = f.shear_modulus();
    let phi_z = Frame3D::phi(f.e, f.iz, g, f.as_y, l);
    let phi_y = Frame3D::phi(f.e, f.iy, g, f.as_z, l);
    f.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], f.iz, phi_z, false);
    f.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], f.iy, phi_y, true);
    k
}

/// **改造前的 `tangent`**（逐字副本）。
fn legacy_tangent(f: &Frame3D, c: &ElemCtx) -> (Vec<f64>, Vec<f64>) {
    let l = f.length(c).unwrap();
    let k_local = legacy_local_stiffness(f, l);
    let f_local = f.local_equivalent_load(l).unwrap();
    let released = f.released_local_dofs();
    let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released).unwrap();
    let m = kept.len();
    let mut k_full = vec![0.0; 144];
    let mut f_full = vec![0.0; 12];
    for (i, &ki) in kept.iter().enumerate() {
        f_full[ki] = f_cond[i];
        for (j, &kj) in kept.iter().enumerate() {
            k_full[ki * 12 + kj] = k_cond[i * m + j];
        }
    }
    let t = f.transform(c).unwrap();
    let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
    let t_t = transpose(&t_flat, 12, 12);
    let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
    let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);
    let f_equiv = mat_mul(&t_t, 12, 12, &f_full, 1);
    let u = c.local_u();
    let mut f_int = vec![0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += k_global[i * 12 + j] * u[j];
        }
        f_int[i] = s - f_equiv[i];
    }
    (k_global, f_int)
}

/// **改造前的 `equivalent_nodal_loads`**（逐字副本）。
fn legacy_equivalent_nodal_loads(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
    f.self_weight_applied.borrow_mut().clear();
    let l = f.length(c).unwrap();
    let f_local = f.local_equivalent_load(l).unwrap();
    let released = f.released_local_dofs();
    let (_kc, fc, kept) = condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
    let mut f_full = vec![0.0; 12];
    for (i, &ki) in kept.iter().enumerate() {
        f_full[ki] = fc[i];
    }
    let t = f.transform(c).unwrap();
    let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
    let t_t = transpose(&t_flat, 12, 12);
    mat_mul(&t_t, 12, 12, &f_full, 1)
}

/// **改造前的 `self_weight`**（逐字副本）。
fn legacy_self_weight(f: &Frame3D, c: &ElemCtx, g: f64) -> Vec<f64> {
    if f.density <= 0.0 || g == 0.0 {
        f.self_weight_applied.borrow_mut().clear();
        return vec![0.0; 12];
    }
    let l = f.length(c).unwrap();
    let t = f.transform(c).unwrap();
    let f_local = f.local_self_weight(c, &t, g).unwrap();
    let released = f.released_local_dofs();
    let (_kc, fc, kept) = condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
    let mut f_cond = vec![0.0; 12];
    for (i, &ki) in kept.iter().enumerate() {
        f_cond[ki] = fc[i];
    }
    let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
    let t_t = transpose(&t_flat, 12, 12);
    let f_global = mat_mul(&t_t, 12, 12, &f_cond, 1);
    *f.self_weight_applied.borrow_mut() = f_global.clone();
    f_global
}

/// **改造前的 `local_end_forces`**（逐字副本）。
fn legacy_local_end_forces(f: &Frame3D, c: &ElemCtx, f_global: &[f64]) -> Vec<f64> {
    let t = f.transform(c).unwrap();
    let sw = f.self_weight_applied.borrow();
    let n_sw = if sw.len() == 12 { 12 } else { 0 };
    let mut out = vec![0.0; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            let fj = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
            s += t[i][j] * fj;
        }
        out[i] = s;
    }
    out
}

/// **改造前的局部 `geometric_stiffness`**（不含释放凝聚；返回 12×12 局部矩阵）。
fn legacy_local_geometric_stiffness(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
    const K1: [[f64; 4]; 4] = [
        [36.0, 3.0, -36.0, 3.0],
        [3.0, 4.0, -3.0, -1.0],
        [-36.0, -3.0, 36.0, -3.0],
        [3.0, -1.0, -3.0, 4.0],
    ];
    const K2: [[f64; 4]; 4] = [
        [36.0, -3.0, -36.0, -3.0],
        [-3.0, 4.0, 3.0, -1.0],
        [-36.0, 3.0, 36.0, 3.0],
        [-3.0, -1.0, 3.0, 4.0],
    ];
    let t = f.transform(c).unwrap();
    let u_global = c.local_u();
    let mut ul = [0.0f64; 12];
    for i in 0..12 {
        let mut s = 0.0;
        for j in 0..12 {
            s += t[i][j] * u_global[j];
        }
        ul[i] = s;
    }
    let p1 = c.coords[0];
    let p2 = c.coords[1];
    let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
    let force = f.e * f.a * (ul[6] - ul[0]) / l;
    let ff = force / (30.0 * l);
    let idx1 = [1usize, 5, 7, 11];
    let idx2 = [2usize, 4, 8, 10];
    let mut kl = vec![0.0f64; 144];
    for a in 0..4 {
        for b in 0..4 {
            let pow_a = if a % 2 == 1 { 1 } else { 0 };
            let pow_b = if b % 2 == 1 { 1 } else { 0 };
            let mut lp = 1.0f64;
            for _ in 0..(pow_a + pow_b) {
                lp *= l;
            }
            kl[idx1[a] * 12 + idx1[b]] = ff * K1[a][b] * lp;
            kl[idx2[a] * 12 + idx2[b]] = ff * K2[a][b] * lp;
        }
    }
    kl
}

/// **改造前的 `geometric_stiffness`**（逐字副本；不含释放凝聚）。
fn legacy_geometric_stiffness(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
    let kl = legacy_local_geometric_stiffness(f, c);
    let t = f.transform(c).unwrap();
    let mut kg = vec![0.0f64; 144];
    for a in 0..12 {
        for b in 0..12 {
            let mut s = 0.0;
            for cc in 0..12 {
                for d in 0..12 {
                    s += t[cc][a] * kl[cc * 12 + d] * t[d][b];
                }
            }
            kg[a * 12 + b] = s;
        }
    }
    kg
}

// =====================================================================
// 通用断言工具
// =====================================================================

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = expected.abs().max(1e-300);
    let err = (actual - expected).abs() / e;
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, 相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 以 `scale` 为分母的相对误差（用于期望值 ≈ 0 的场合）。
fn assert_rel_scale(actual: f64, expected: f64, scale: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / scale.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, \
             相对(scale={scale:.3e})误差 {err:.3e} > {tol:.1e}"
    );
}

/// 逐位一致（`f64::to_bits`；`-0.0` 与 `+0.0` 也算不同）。
fn assert_bit_eq(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}[{i}]: 实际 {a:.17e} vs 期望 {b:.17e} —— 不是逐位一致"
        );
    }
}

// =====================================================================
// 惯性积 Iyz —— 截面工具
// =====================================================================

/// 主轴矩形（宽 `by` 沿 y0、高 `hz` 沿 z0）绕杆轴转 β 后的 `(Iy, Iz, Iyz)`：
///
/// `y = y0·c + z0·s`，`z = −y0·s + z0·c`（坐标轴绕 x 转 +β，右手系）
/// ⇒ `Iy = I_y0·c² + I_z0·s²`、`Iz = I_z0·c² + I_y0·s²`、
///   `Iyz = s·c·(I_y0 − I_z0)`，
/// 其中 `I_y0 = ∫z0² dA = by·hz³/12`、`I_z0 = ∫y0² dA = hz·by³/12`。
fn rotated_rect(by: f64, hz: f64, beta: f64) -> (f64, f64, f64) {
    let i_y0 = by * hz * hz * hz / 12.0;
    let i_z0 = hz * by * by * by / 12.0;
    let (s, c) = beta.sin_cos();
    (
        i_y0 * c * c + i_z0 * s * s,
        i_z0 * c * c + i_y0 * s * s,
        s * c * (i_y0 - i_z0),
    )
}

/// **纤维数值积分**（中点法）：`n×n` 根纤维、每根面积 `da`，在主轴矩形上
/// 求和 `Iy = Σz²da`、`Iz = Σy²da`、`Iyz = Σy·z·da`。误差 `O(h²)`。
fn fiber_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
    let (s, c) = beta.sin_cos();
    let hy = by / n as f64;
    let hz_step = hz / n as f64;
    let da = hy * hz_step;
    let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let y0 = -by / 2.0 + (i as f64 + 0.5) * hy;
        // 逐行累加再汇总：n² 次求和的舍入降到 ~n_rows·eps
        let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
        for j in 0..n {
            let z0 = -hz / 2.0 + (j as f64 + 0.5) * hz_step;
            let y = y0 * c + z0 * s;
            let z = -y0 * s + z0 * c;
            ry += z * z;
            rz += y * y;
            ryz += y * z;
        }
        iy += ry * da;
        iz += rz * da;
        iyz += ryz * da;
    }
    (iy, iz, iyz)
}

/// **网格（复合 Simpson）数值积分**：被积函数对 `(y0,z0)` 是二次的，
/// 复合 Simpson 对二次多项式精确 ⇒ 与解析旋转公式的偏差应到机器精度。
fn grid_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
    assert!(n % 2 == 0, "Simpson 需要偶数段");
    let (s, c) = beta.sin_cos();
    let hy = by / n as f64;
    let hz_step = hz / n as f64;
    let coef = |i: usize| -> f64 {
        if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        }
    };
    let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
    for i in 0..=n {
        let y0 = -by / 2.0 + i as f64 * hy;
        let wy = hy / 3.0 * coef(i);
        let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
        for j in 0..=n {
            let z0 = -hz / 2.0 + j as f64 * hz_step;
            let wz = hz_step / 3.0 * coef(j);
            let y = y0 * c + z0 * s;
            let z = -y0 * s + z0 * c;
            ry += wz * z * z;
            rz += wz * y * y;
            ryz += wz * y * z;
        }
        iy += wy * ry;
        iz += wy * rz;
        iyz += wy * ryz;
    }
    (iy, iz, iyz)
}

/// 沿全局 x 的悬臂（节点 1 全固结、节点 2 自由）。
fn cantilever_along_x(el: Frame3D, l: f64) -> Model {
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model.add_element(Box::new(el)).unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model
}

// =====================================================================
// 验收 Iyz-1：旋转矩形的纤维/网格数值积分 ↔ 解析旋转公式（< 1e-8）
// =====================================================================

#[test]
fn rotated_rect_iyz_from_numerical_integration_matches_rotation_formula() {
    let (by, hz) = (0.40, 0.20);
    let mut worst_simpson = 0.0f64;
    let mut worst_richardson = 0.0f64;
    for beta_deg in [0.0f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
        let beta = beta_deg.to_radians();
        let (iy, iz, iyz) = rotated_rect(by, hz, beta);
        let scale = iy.abs().max(iz.abs());

        // (a) Simpson 网格
        let (gy, gz, gyz) = grid_second_moments(by, hz, beta, 200);
        // (b) 纤维中点求和 + Richardson 外推（中点误差 O(h²) ⇒ 外推后 O(h⁴)）
        let n = 800;
        let (fy1, fz1, fyz1) = fiber_second_moments(by, hz, beta, n);
        let (fy2, fz2, fyz2) = fiber_second_moments(by, hz, beta, 2 * n);
        let rich = |a: f64, b: f64| (4.0 * b - a) / 3.0;
        let (ry, rz, ryz) = (rich(fy1, fy2), rich(fz1, fz2), rich(fyz1, fyz2));

        for (name, got, want) in [
            ("Iy(Simpson)", gy, iy),
            ("Iz(Simpson)", gz, iz),
            ("Iyz(Simpson)", gyz, iyz),
            ("Iy(纤维+Rich)", ry, iy),
            ("Iz(纤维+Rich)", rz, iz),
            ("Iyz(纤维+Rich)", ryz, iyz),
        ] {
            let err = (got - want).abs() / scale;
            assert!(
                err < 1e-8,
                "β={beta_deg}° {name}: 数值 {got:.15e} vs 解析 {want:.15e}，\
                     相对误差 {err:.3e} > 1e-8"
            );
            if name.ends_with("Rich)") {
                worst_richardson = worst_richardson.max(err);
            } else {
                worst_simpson = worst_simpson.max(err);
            }
        }
    }
    // 纤维中点法本身的收敛阶：n → 2n 应使误差降到 1/4 附近
    let beta = 30f64.to_radians();
    let (iy, _, _) = rotated_rect(by, hz, beta);
    let (a1, _, _) = fiber_second_moments(by, hz, beta, 200);
    let (a2, _, _) = fiber_second_moments(by, hz, beta, 400);
    let err_n200 = (a1 - iy).abs();
    let err_n400 = (a2 - iy).abs();
    println!(
        "纤维中点积分（Iy, β=30°）：n=200 误差 {err_n200:.3e}，n=400 误差 {err_n400:.3e}，\
             比值 {:.2}（O(h²) 理论 4）",
        err_n200 / err_n400
    );
    assert!(
        err_n200 / err_n400 > 3.5 && err_n200 / err_n400 < 4.5,
        "中点法收敛阶不是 O(h²)"
    );
    println!(
        "截面数值积分最大偏差：Simpson {worst_simpson:.3e}，\
             纤维+Richardson {worst_richardson:.3e}（要求 < 1e-8）"
    );
}

// =====================================================================
// 验收 Iyz-2：端弯矩 → 反算曲率 ↔ 2×2 解析系统（< 1e-10）
// =====================================================================

#[test]
fn rotated_rect_moment_curvature_matches_analytic_2x2() {
    let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
    let a = by * hz;
    let beta = 30f64.to_radians();
    let (iy, iz, iyz) = rotated_rect(by, hz, beta);
    assert!(iyz < 0.0, "本例 Iyz 应为负（by > hz ⇒ I_y0 < I_z0）");

    let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
    let mut model = cantilever_along_x(el, l);
    // 节点 2：约束轴向 u 与扭转 θx，保留 v, w, ry, rz（纯弯子系统）
    model.fix(2, &[0, 3]).unwrap();

    let (m_ry, m_rz) = (2.0e4, -3.0e4);
    let mut loads = Loads::new();
    loads.insert((2, 4), m_ry);
    loads.insert((2, 5), m_rz);
    let res = solve_linear(&model, &loads).unwrap();

    // SAP2000 +X 悬臂：u = +X, v = +Z, w = -Y
    // 因此局部 (v, w, rv, rw) = (uz, -uy, rz, -ry)
    let (ry2, rz2) = (res.displacements[10], res.displacements[11]);
    let (rv2, rw2) = (rz2, -ry2);
    let (m_v, m_w) = (m_rz, -m_ry);
    // 局部符号约定：κ_y(=κ_v) = −rv2/L、κ_z(=κ_w) = rw2/L；M_y(=M_v) = f_rv、M_z(=M_w) = f_rw？
    // 验证：M_v = −f_rv、M_w = f_rw ⇒ (m_y, m_z) = (-m_v, m_w)
    let (m_y, m_z) = (-m_v, m_w);
    let (k_y, k_z) = (-rv2 / l, rw2 / l);

    // 2×2 解析系统：M = E·[[Iy, Iyz],[Iyz, Iz]]·κ ⇒ κ = (E·C)⁻¹·M
    let det = iy * iz - iyz * iyz;
    let ky_exp = (iz * m_y - iyz * m_z) / (e * det);
    let kz_exp = (-iyz * m_y + iy * m_z) / (e * det);
    let kref = ky_exp.abs().max(kz_exp.abs());
    assert!(
        (k_y - ky_exp).abs() / kref < 1e-10,
        "κ_y 与 2×2 解析系统不符：实际 {k_y:.15e}，解析 {ky_exp:.15e}，相对误差 {:.3e}",
        (k_y - ky_exp).abs() / kref
    );
    assert!(
        (k_z - kz_exp).abs() / kref < 1e-10,
        "κ_z 与 2×2 解析系统不符：实际 {k_z:.15e}，解析 {kz_exp:.15e}，相对误差 {:.3e}",
        (k_z - kz_exp).abs() / kref
    );
    // 反向：把实测曲率代回 2×2 弯矩–曲率关系
    assert_rel_scale(
        e * (iy * k_y + iyz * k_z),
        m_y,
        e * det * kref,
        1e-10,
        "代回 M_y",
    );
    assert_rel_scale(
        e * (iyz * k_y + iz * k_z),
        m_z,
        e * det * kref,
        1e-10,
        "代回 M_z",
    );
    // 纯弯退化（s = 0 ⇒ 无剪切）：v_local = +uz = ½L²κ_z、w_local = -uy = ½L²κ_y
    assert_rel_scale(
        res.displacements[8],
        0.5 * l * l * k_z,
        l * l * kref,
        1e-10,
        "v2=½L²κz",
    );
    assert_rel_scale(
        -res.displacements[7],
        0.5 * l * l * k_y,
        l * l * kref,
        1e-10,
        "w2=½L²κy",
    );

    println!(
        "β=30°: Iy={iy:.9e} Iz={iz:.9e} Iyz={iyz:.9e}；\
             κ 实测 ({k_y:.9e}, {k_z:.9e}) vs 解析 ({ky_exp:.9e}, {kz_exp:.9e})"
    );
}

// =====================================================================
// 验收 Iyz-3：纯弯退化 —— 只加 M_y 时 κ_z ≠ 0 且满足解析关系
// =====================================================================

#[test]
fn rotated_rect_pure_moment_my_produces_kappa_z() {
    let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
    let a = by * hz;
    let beta = 30f64.to_radians();
    let (iy, iz, iyz) = rotated_rect(by, hz, beta);
    let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
    let mut model = cantilever_along_x(el, l);
    model.fix(2, &[0, 3]).unwrap();

    // **只加局部 M_y（绕 v = +Z）**（M_w = 0）
    let m_y = 2.0e4;
    let mut loads = Loads::new();
    loads.insert((2, 5), -m_y); // 全局 f_rz2 = 局部 f_rv2 = −M_y
    let res = solve_linear(&model, &loads).unwrap();
    let (k_y, k_z) = (-res.displacements[11] / l, -res.displacements[10] / l);

    let det = iy * iz - iyz * iyz;
    let ky_exp = iz * m_y / (e * det);
    let kz_exp = -iyz * m_y / (e * det);
    assert!(
        k_z.abs() > 0.1 * k_y.abs(),
        "耦合消失：κ_z={k_z:.3e}，κ_y={k_y:.3e}"
    );
    assert_rel(k_y, ky_exp, 1e-10, "κ_y（纯 M_y）");
    assert_rel(k_z, kz_exp, 1e-10, "κ_z（纯 M_y 的耦合曲率）");
    // M_z = 0 的分量关系：E·(Iyz·κ_y + Iz·κ_z) = 0
    let scale = e * iyz.abs() * k_y.abs();
    assert_rel_scale(
        e * (iyz * k_y + iz * k_z),
        0.0,
        scale,
        1e-10,
        "M_z=0 分量关系",
    );
    println!(
        "纯 M_y={m_y:e}: κ_y={k_y:.9e}, κ_z={k_z:.9e}（κ_z/κ_y = {:.6}）",
        k_z / k_y
    );
}

// =====================================================================
// 验收 Iyz-4：β=0 与 β=90°（Iyz=0）与不带 Iyz 的实现逐位一致
// =====================================================================

#[test]
fn iyz_zero_at_beta_0_and_90_is_bit_identical() {
    let (by, hz) = (0.40, 0.20);
    let i_y0 = by * hz * hz * hz / 12.0;
    let i_z0 = hz * by * by * by / 12.0;

    // β = 0：sinβ = 0 ⇒ Iyz = ±0.0（数值上就是零）
    let (iy0, iz0, iyz0) = rotated_rect(by, hz, 0.0);
    assert_eq!(iyz0, 0.0);
    // β = 90°：解析上 Iyz 严格为 0，这里用**精确**值
    // （cos(π/2) = 6.1e-17 ≠ 0，若直接用公式会得到 1e-20 量级的伪耦合）
    let (iy90, iz90, iyz90) = (i_z0, i_y0, 0.0);
    let (iy_r, iz_r, _) = rotated_rect(by, hz, std::f64::consts::FRAC_PI_2);
    assert_rel(iy_r, iy90, 1e-15, "β=90° Iy = I_z0");
    assert_rel(iz_r, iz90, 1e-15, "β=90° Iz = I_y0");

    let l = 4.0;
    let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
    let u = [
        0.0, 1e-5, -2e-5, 1e-6, 3e-6, -4e-6, 2e-5, -1e-5, 5e-6, -2e-6, 7e-6, 1e-6,
    ];
    for (tag, iy, iz, iyz) in [("β=0", iy0, iz0, iyz0), ("β=90°", iy90, iz90, iyz90)] {
        let c = ctx(coords, u.to_vec());
        // 显式 with_iyz(0) 与完全不调用 builder（缺省 0）
        let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4)
            .with_iyz(iyz)
            .with_density(7850.0);
        let without =
            Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4).with_density(7850.0);
        let (k1, f1) = with.tangent(&c).unwrap();
        let (k0, f0) = without.tangent(&c).unwrap();
        assert_bit_eq(&k1, &k0, &format!("{tag}: K(Iyz=0) vs 缺省"));
        assert_bit_eq(&f1, &f0, &format!("{tag}: f_int(Iyz=0) vs 缺省"));
        // 与**冻结的旧实现**逐位一致
        let (kl, fl) = legacy_tangent(&without, &c);
        assert_bit_eq(&k1, &kl, &format!("{tag}: K vs 旧实现"));
        assert_bit_eq(&f1, &fl, &format!("{tag}: f_int vs 旧实现"));

        // Iyz=0 ⇒ 两平面解耦：只加 M_y 不应产生 κ_z
        let mut model = cantilever_along_x(
            Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4).with_iyz(iyz),
            l,
        );
        model.fix(2, &[0, 3]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 4), 1.0e4);
        let r = solve_linear(&model, &loads).unwrap();
        let kz = r.displacements[11] / l;
        let ky = -r.displacements[10] / l;
        assert!(
            kz.abs() < 1e-12 * ky.abs(),
            "{tag}: Iyz=0 时 M_y 不应产生 κ_z（κ_z={kz:.3e}, κ_y={ky:.3e}）"
        );
    }
}

// =====================================================================
// 验收 Iyz-5：Iyz = 0 时与改造前**逐位一致**（全链路）
// =====================================================================

#[test]
fn zero_iyz_is_bit_identical_to_legacy() {
    let cases: [(&str, Frame3D); 5] = [
        (
            "轴对齐 + udl + 自重",
            Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                .with_udl(1234.0, -567.0)
                .with_density(7850.0),
        ),
        (
            "斜杆 + 释放",
            Frame3D::new(1, [1, 2], 30e9, 0.2, 0.12, 4e-4, 9e-4, 3e-4)
                .with_releases(Releases3D::hinge(), Releases3D::pin())
                .with_density(2500.0),
        ),
        (
            "Euler–Bernoulli 对拍开关",
            Frame3D::new(1, [1, 2], 210e9, 0.25, 0.02, 2e-4, 5e-4, 1e-5)
                .with_euler_bernoulli()
                .with_udl(-800.0, 0.0),
        ),
        (
            "显式剪切面积/模量",
            Frame3D::new(1, [1, 2], 200e9, 0.3, 0.05, 1e-3, 3e-3, 1e-3)
                .with_shear(70e9, 0.04, 0.035)
                .with_density(1000.0),
        ),
        (
            "竖直构件 + 自重",
            Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(7850.0),
        ),
    ];
    let geoms = [
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
        [[1.0, -2.0, 0.5], [4.0, 1.0, -2.5]],
    ];
    let u = [
        1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
    ];
    for (tag, el) in cases.iter() {
        for coords in geoms {
            // 每个用例两个独立实例（`self_weight_applied` 是内部状态）
            let (a, b) = (el.clone(), el.clone());
            let c = ctx(coords, u.to_vec());

            let (k_new, f_new) = a.tangent(&c).unwrap();
            let (k_old, f_old) = legacy_tangent(&b, &c);
            assert_bit_eq(&k_new, &k_old, &format!("{tag}: K"));
            assert_bit_eq(&f_new, &f_old, &format!("{tag}: f_int"));

            let q_new = a.equivalent_nodal_loads(&c).unwrap();
            let q_old = legacy_equivalent_nodal_loads(&b, &c);
            assert_bit_eq(&q_new, &q_old, &format!("{tag}: equivalent_nodal_loads"));

            let sw_new = a.self_weight(&c, 9.81).unwrap();
            let sw_old = legacy_self_weight(&b, &c, 9.81);
            assert_bit_eq(&sw_new, &sw_old, &format!("{tag}: self_weight"));

            let fe_new = a.local_end_forces(&c, &f_new).unwrap();
            let fe_old = legacy_local_end_forces(&b, &c, &f_old);
            assert_bit_eq(&fe_new, &fe_old, &format!("{tag}: local_end_forces"));

            // 有端部释放时几何刚度必须做释放凝聚，旧实现（不做凝聚）不再是对
            // 照基线；无释放用例仍逐位对拍旧实现。
            if !tag.contains("释放") {
                let kg_new = a.geometric_stiffness(&c).unwrap();
                let kg_old = legacy_geometric_stiffness(&b, &c);
                assert_bit_eq(&kg_new, &kg_old, &format!("{tag}: geometric_stiffness"));
            }

            assert_bit_eq(
                &a.lumped_mass(&c).unwrap(),
                &b.lumped_mass(&c).unwrap(),
                &format!("{tag}: lumped_mass"),
            );
        }
    }
    println!("零 Iyz 全链路逐位一致：{} 个工况 × 4 种几何", cases.len());
}

// =====================================================================
// 验收 Iyz-6：耦合块在 Iyz=0 时**逐项**还原经典 φ 块
// =====================================================================

#[test]
fn coupled_block_reduces_to_classic_phi_block() {
    let l = 3.7;
    let (e, nu, a) = (200e9, 0.3, 0.012);
    for (iy, iz) in [(1e-3, 2e-3), (5e-4, 5e-4), (2e-3, 1e-4)] {
        for (as_y, as_z) in [
            (SHEAR_FACTOR_RECT * a, SHEAR_FACTOR_RECT * a),
            (f64::INFINITY, f64::INFINITY),
            (0.02, 0.005),
        ] {
            let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, 1e-4).with_shear_areas(as_y, as_z);
            // 直接调用耦合块（绕开 `iyz == 0` 分支），Iyz 缺省即 0
            let mut k_coupled = vec![0.0; 144];
            el.add_coupled_bending_block(&mut k_coupled, l);

            // 冻结的经典基准：两项独立弯曲块
            let mut k_classic = vec![0.0; 144];
            let g = el.shear_modulus();
            let phi_z = Frame3D::phi(e, iz, g, as_y, l);
            let phi_y = Frame3D::phi(e, iy, g, as_z, l);
            el.add_bending_block(&mut k_classic, l, &[1usize, 5, 7, 11], iz, phi_z, false);
            el.add_bending_block(&mut k_classic, l, &[2usize, 4, 8, 10], iy, phi_y, true);

            let scale = k_classic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..144 {
                let err = (k_coupled[i] - k_classic[i]).abs() / scale;
                assert!(
                    err < 1e-13,
                    "Iyz=0 时耦合块未还原经典 φ 块：K[{i}] 耦合 {:.15e} vs 经典 {:.15e}\
                         （相对 {err:.3e}）",
                    k_coupled[i],
                    k_classic[i]
                );
            }
        }
    }
}

/// 耦合刚度：严格对称 + 6 个刚体模态。
#[test]
fn coupled_stiffness_is_symmetric_and_has_rigid_body_modes() {
    let (by, hz, l) = (0.40, 0.20, 4.0);
    let (iy, iz, iyz) = rotated_rect(by, hz, 35f64.to_radians());
    let f = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
    let k = f.local_stiffness(l);

    // 1) 对称（三类 2×2 块都对称 ⇒ 8×8 严格对称）
    let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..12 {
        for j in 0..12 {
            let d = (k[i * 12 + j] - k[j * 12 + i]).abs();
            assert!(
                d <= 1e-14 * scale,
                "K[{i}][{j}] 不对称：{:.6e} vs {:.6e}",
                k[i * 12 + j],
                k[j * 12 + i]
            );
        }
    }

    // 2) 6 个刚体模态（3 平移 + 3 转动）内力为零
    let mut modes: Vec<[f64; 12]> = Vec::new();
    for ax in 0..3 {
        let mut m = [0.0f64; 12];
        m[ax] = 1.0;
        m[6 + ax] = 1.0;
        modes.push(m);
    }
    for ax in 0..3 {
        let mut m = [0.0f64; 12];
        m[3 + ax] = 1.0;
        m[9 + ax] = 1.0;
        match ax {
            0 => {}         // θx × (L,0,0) = 0
            1 => m[8] = -l, // θy：w = −θy·L
            _ => m[7] = l,  // θz：v = +θz·L
        }
        modes.push(m);
    }
    for (t, u) in modes.iter().enumerate() {
        let mut fv = [0.0f64; 12];
        for i in 0..12 {
            for j in 0..12 {
                fv[i] += k[i * 12 + j] * u[j];
            }
        }
        let nrm = f64::sqrt(u.iter().map(|v| v * v).sum::<f64>());
        for (i, &f_i) in fv.iter().enumerate() {
            assert!(
                f_i.abs() <= 1e-12 * scale * nrm,
                "刚体模态 {t} 的第 {i} 个内力分量不为零：{f_i:.6e}"
            );
        }
    }
}

// =====================================================================
// 验收 Iyz-7：几何刚度（P-Δ）与 Iyz 无关（逐位）
// =====================================================================

#[test]
fn geometric_stiffness_is_independent_of_iyz() {
    let (by, hz) = (0.40, 0.20);
    let (iy, iz, iyz) = rotated_rect(by, hz, 30f64.to_radians());
    let coords = [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]]; // 斜杆，覆盖变换
    let mut u = [0.0f64; 12];
    u[0] = -1e-4; // 轴向伸长 ⇒ 轴力
    u[6] = 1e-4;
    u[1] = 3e-5;
    u[5] = 2e-5;
    u[8] = -4e-5;
    u[10] = 1e-5;
    let c = ctx(coords, u.to_vec());
    let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
    let without = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3);
    assert_bit_eq(
        &with.geometric_stiffness(&c).unwrap(),
        &without.geometric_stiffness(&c).unwrap(),
        "几何刚度与 Iyz 无关",
    );
    // 同时确认它不是零矩阵（否则"一致"没有区分度）
    let kg = with.geometric_stiffness(&c).unwrap();
    assert!(
        kg.iter().any(|v| v.abs() > 0.0),
        "几何刚度全零，测试无区分度"
    );
}

// =====================================================================
// 验收 Iyz-8：非正定截面显式拒绝
// =====================================================================

#[test]
fn invalid_iyz_is_rejected_not_silently_computed() {
    let c = ctx([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], vec![0.0; 12]);
    let bad = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_iyz(0.01);
    let err = bad.tangent(&c).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "错误码应为 INVALID_MODEL");
    // 边界内不报错
    let ok = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
        .with_iyz(0.99 * (1e-3 * 2e-3f64).sqrt());
    assert!(ok.tangent(&c).is_ok(), "正定截面不应被拒绝");
}

// =====================================================================
// 端部刚域偏移（任务二）
// =====================================================================

/// 零偏移时全链路与改造前**逐位一致**（`Iyz = 0`，即完全走旧路径）。
#[test]
fn zero_offset_is_bit_identical_to_legacy() {
    let mk = |oi: [f64; 3], oj: [f64; 3]| {
        Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_udl(500.0, -300.0)
            .with_density(7850.0)
            .with_releases(Releases3D::fixed(), Releases3D::hinge())
            .with_offsets(oi, oj)
    };
    let coords = [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]];
    let u = [
        1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
    ];
    let c = ctx(coords, u.to_vec());
    let a = mk([0.0; 3], [0.0; 3]);
    let b = mk([0.0; 3], [0.0; 3]);
    let (k_new, f_new) = a.tangent(&c).unwrap();
    let (k_old, f_old) = legacy_tangent(&b, &c);
    assert_bit_eq(&k_new, &k_old, "零偏移：K");
    assert_bit_eq(&f_new, &f_old, "零偏移：f_int");
    assert_bit_eq(
        &a.equivalent_nodal_loads(&c).unwrap(),
        &legacy_equivalent_nodal_loads(&b, &c),
        "零偏移：equivalent_nodal_loads",
    );
    assert_bit_eq(
        &a.self_weight(&c, 9.81).unwrap(),
        &legacy_self_weight(&b, &c, 9.81),
        "零偏移：self_weight",
    );
    assert_bit_eq(
        &a.local_end_forces(&c, &f_new).unwrap(),
        &legacy_local_end_forces(&b, &c, &f_old),
        "零偏移：local_end_forces",
    );
    // 本用例带 j 端铰：几何刚度现在必须按释放凝聚，旧实现不再是基线。
    // 无释放的逐位对拍由 zero_iyz_is_bit_identical_to_legacy 覆盖。
    // 显式给零偏移与完全不调用 builder 也逐位一致
    let default = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
        .with_udl(500.0, -300.0)
        .with_density(7850.0)
        .with_releases(Releases3D::fixed(), Releases3D::hinge());
    assert_bit_eq(
        &a.tangent(&c).unwrap().0,
        &default.tangent(&c).unwrap().0,
        "显式零偏移 vs 缺省",
    );
    println!("零偏移全链路逐位一致：K/f_int/等效荷载/自重/端力（几何刚度按释放凝聚另行验证）");
}

/// 几何刚度必须用与弹性刚度同一释放变换：`Tᵀ·K_g·T`，不是只清零释放行列。
#[test]
fn geometric_stiffness_condenses_releases_consistently() {
    // 竖杆 + i 端铰（释放两个弯曲转角）。竖杆下局部 y/z 转角映射到全局
    // rx/ry，正好覆盖"混合释放节点"的 3D 场景。
    let el = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
        .with_releases(Releases3D::hinge(), Releases3D::fixed());
    let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]];
    let mut u = [0.0f64; 12];
    u[0] = 1e-4;
    u[6] = -1e-4; // 轴向压缩 ⇒ 非零几何刚度
    u[1] = 3e-5;
    u[5] = 2e-5;
    u[8] = -4e-5;
    u[10] = 1e-5;
    let c = ctx(coords, u.to_vec());
    let l = el.length(&c).unwrap();

    let raw_k = el.local_stiffness(l);
    let raw_kg_local = legacy_local_geometric_stiffness(&el, &c);
    let released = el.released_local_dofs();
    let (condensed, kept) = condense_matrix(&raw_k, 12, &raw_kg_local, &released).unwrap();
    let m = kept.len();
    let mut expected_local = vec![0.0f64; 144];
    for (i, &ki) in kept.iter().enumerate() {
        for (j, &kj) in kept.iter().enumerate() {
            expected_local[ki * 12 + kj] = condensed[i * m + j];
        }
    }
    let t = el.transform(&c).unwrap();
    let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
    let t_t = transpose(&t_flat, 12, 12);
    let tmp = mat_mul(&t_t, 12, 12, &expected_local, 12);
    let expected = mat_mul(&tmp, 12, 12, &t_flat, 12);
    let actual = el.geometric_stiffness(&c).unwrap();
    let scale = actual.iter().fold(0.0f64, |mx, v| mx.max(v.abs()));
    for i in 0..12 {
        for j in 0..12 {
            let diff = (actual[i * 12 + j] - expected[i * 12 + j]).abs();
            assert!(
                diff <= 1e-10 * scale.max(1.0),
                "K_g[{i}][{j}] 与 Tᵀ·K_g·T 不一致：实际 {}，期望 {}",
                actual[i * 12 + j],
                expected[i * 12 + j]
            );
        }
    }
    // 全局被完全释放的分量（局部两个转角都释放 ⇒ 竖杆 i 端全局 rx/ry）
    // 在该单元里必须没有几何刚度贡献；否则混合释放节点上会出现虚假刚度。
    let released_global = el.released_global_dofs(&coords).unwrap();
    let mut checked = 0usize;
    for dof in 0..12 {
        if !released_global[dof] {
            continue;
        }
        checked += 1;
        for j in 0..12 {
            assert!(
                actual[dof * 12 + j].abs() <= 1e-10 * scale.max(1.0),
                "释放全局自由度 {dof} 的 K_g 行不为零：{j} → {}",
                actual[dof * 12 + j]
            );
            assert!(
                actual[j * 12 + dof].abs() <= 1e-10 * scale.max(1.0),
                "释放全局自由度 {dof} 的 K_g 列不为零：{j} → {}",
                actual[j * 12 + dof]
            );
        }
    }
    assert!(checked > 0, "竖杆 + 双弯曲释放应至少释放一个全局分量");
}

/// **验收**：悬臂 + i 端轴向刚臂 e + 端部竖向力 P
/// ⇒ 构件端面弯矩 `P·L`、节点弯矩 `P·(L+e)`、端部挠度按刚臂运动学对拍。
#[test]
fn offset_base_eccentricity_member_moment_and_node_moment() {
    let (e_mod, nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
    let a = by * hz;
    let iw = by * hz * hz * hz / 12.0; // SAP2000 强轴：宽 by 沿 w，高 hz 沿 v=+Z
    let iv = hz * by * by * by / 12.0;
    let as_v = SHEAR_FACTOR_RECT * a;
    let g = e_mod / (2.0 * (1.0 + nu));
    let el =
        Frame3D::new(1, [1, 2], e_mod, nu, a, iv, iw, 1e-3).with_offsets([ecc, 0.0, 0.0], [0.0; 3]);
    let model = cantilever_along_x(el, l);
    let mut loads = Loads::new();
    loads.insert((2, 2), -p); // 全局 z 向下（即局部 −v）
    let res = solve_linear(&model, &loads).unwrap();
    let ef = &res.element_forces[0].local;
    let fscale = p * l;

    // (1) 构件端面（SAP2000: v = +Z, w = -Y）：i 端剪力 V_v = +P、弯矩 M_w = +P·L；j 端剪力 −P、弯矩 0
    assert_rel(ef[1], p, 1e-12, "构件端面 i 剪力 V_v = P");
    assert_rel(ef[5], p * l, 1e-12, "构件端面 i 弯矩 M_w = +P·L");
    assert!(
        ef[11].abs() < 1e-12 * fscale,
        "构件端面 j 弯矩应为 0：{}",
        ef[11]
    );
    assert_rel(ef[7], -p, 1e-12, "构件端面 j 剪力 V_v = −P");

    // (2) 节点处（全局系）：M_node = M_member + r×F，r_i=(e,0,0)、F_i=(0,0,P)
    //     ⇒ r×F = (0,−eP,0) ⇒ M_y,node = −P·L − P·e = −P(L+e)
    assert_rel(
        res.reactions[4],
        -p * (l + ecc),
        1e-12,
        "节点 i 弯矩 = −P(L+e)",
    );
    assert_rel(res.reactions[2], p, 1e-12, "节点 i 竖向反力 = P");
    assert_rel(
        res.reactions[4] - (-p * l),
        -p * ecc,
        1e-12,
        "节点附加弯矩 = −P·e",
    );

    // (3) 刚臂不改变构件弹性长度 ⇒ 端部挠度与无偏移悬臂相同
    let w_expect = -(p * l * l * l / (3.0 * e_mod * iw) + p * l / (g * as_v));
    assert_rel(
        res.displacements[8],
        w_expect,
        1e-12,
        "端部挠度（手算 Timoshenko）",
    );
    println!(
        "i 端偏心 e={ecc}: 构件端面弯矩 {:+.9e}（=+PL={:.3e}），\
             节点弯矩 {:+.9e}（=−P(L+e)={:.3e}），端部挠度 {:.9e}（解析 {:.9e}）",
        ef[5],
        p * l,
        res.reactions[4],
        -p * (l + ecc),
        res.displacements[8],
        w_expect
    );
}

/// **验收**：j 端轴向刚臂 ⇒ 构件端面 j 出现 `−P·e` (M_w) 弯矩、i 端 `+(L+e)·P` (M_w)；
/// 节点 2 无外加弯矩 ⇒ 节点弯矩为 0；位移按刚臂运动学手算对拍（< 1e-10）。
#[test]
fn offset_tip_eccentricity_hand_kinematics() {
    let (e_mod, nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
    let a = by * hz;
    let iw = by * hz * hz * hz / 12.0; // SAP2000 强轴（绕 w）
    let iv = hz * by * by * by / 12.0;
    let as_v = SHEAR_FACTOR_RECT * a;
    let g = e_mod / (2.0 * (1.0 + nu));
    let el = Frame3D::new(1, [1, 2], e_mod, nu, a, iv, iw, 1e-3)
        .with_offsets([0.0; 3], [-ecc, 0.0, 0.0]);
    let model = cantilever_along_x(el, l);
    let mut loads = Loads::new();
    loads.insert((2, 2), -p);
    let res = solve_linear(&model, &loads).unwrap();
    let ef = &res.element_forces[0].local;

    // 构件端面 j（w = -Y）：M_node2 = 0 ⇒ M_Y,m,j = +P·e ⇒ M_w,j = −P·e；M_w,i = +P(L+e)
    assert_rel(ef[11], -p * ecc, 1e-12, "构件端面 j 弯矩 M_w = −P·e");
    assert_rel(ef[5], p * (l + ecc), 1e-12, "构件端面 i 弯矩 M_w = +P(L+e)");
    // 自由节点 2 无外加弯矩 ⇒ 节点 2 反力弯矩为 0（节点平衡）
    assert!(
        res.reactions[10].abs() < 1e-10 * p * l,
        "节点 2 弯矩应为 0：{}",
        res.reactions[10]
    );
    // 手算刚臂运动学（全局 Z 向下与 Y 转动）：u_node2 = u_member,j + r_j × θ_j
    let phi_w = 12.0 * e_mod * iw / (g * as_v * l * l);
    let m_tip = p * ecc;
    let w_j =
        -p * l * l * l * (4.0 + phi_w) / (12.0 * e_mod * iw) - m_tip * l * l / (2.0 * e_mod * iw);
    let ry_j = p * l * l / (2.0 * e_mod * iw) + m_tip * l / (e_mod * iw);
    let w_node2 = w_j - ecc * ry_j; // (−e,0,0)×(0,ry,0) = (0,0,−e·ry)
    assert_rel(
        res.displacements[8],
        w_node2,
        1e-10,
        "端部挠度（刚臂运动学手算）",
    );
    assert_rel(res.displacements[10], ry_j, 1e-10, "端部转角（手算）");
    println!(
        "j 端偏心 e={ecc}: 端面 j 弯矩 M_w={:+.9e}（=−Pe），端面 i 弯矩 M_w={:+.9e}\
             （=+P(L+e)={:.9e}），w_node2={:.9e}（手算 {:.9e}）",
        ef[11],
        ef[5],
        p * (l + ecc),
        res.displacements[8],
        w_node2
    );
}

/// 一般关系：`M_node = M_member + r × F`、`F_node = F_member`（两端、多组任意偏移）。
#[test]
fn offset_node_moment_equals_member_moment_plus_r_cross_f() {
    let (e_mod, nu, l) = (2.0e11, 0.3, 3.5);
    let (by, hz) = (0.25, 0.35);
    let a = by * hz;
    let u = [
        0.0, 2e-5, -3e-5, 0.0, 4e-6, -5e-6, 0.0, 1e-5, 2e-5, 0.0, -3e-6, 6e-6,
    ];
    let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]]; // 沿 x ⇒ 局部系 = 全局系
    let offsets = [
        ([0.1, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.2, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.3], [0.0, 0.0, 0.0]),
        ([0.1, 0.2, 0.3], [-0.15, 0.05, -0.25]),
        ([0.0, 0.0, 0.0], [0.0, -0.2, 0.0]),
    ];
    let c = ctx(coords, u.to_vec());
    for (oi, oj) in offsets {
        let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
            .with_euler_bernoulli()
            .with_offsets(oi, oj);
        let t = el.transform(&c).unwrap();
        let to_global = |v: [f64; 3]| -> [f64; 3] {
            [
                t[0][0] * v[0] + t[1][0] * v[1] + t[2][0] * v[2],
                t[0][1] * v[0] + t[1][1] * v[1] + t[2][1] * v[2],
                t[0][2] * v[0] + t[1][2] * v[1] + t[2][2] * v[2],
            ]
        };
        let (k, f_int) = el.tangent(&c).unwrap();
        let ef = el.local_end_forces(&c, &f_int).unwrap();
        let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()))
            * u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (blk, r) in [(0usize, oi), (1usize, oj)] {
            let f_m = to_global([ef[blk * 6], ef[blk * 6 + 1], ef[blk * 6 + 2]]);
            let m_m = to_global([ef[blk * 6 + 3], ef[blk * 6 + 4], ef[blk * 6 + 5]]);
            let f_n = [f_int[blk * 6], f_int[blk * 6 + 1], f_int[blk * 6 + 2]];
            let m_n = [f_int[blk * 6 + 3], f_int[blk * 6 + 4], f_int[blk * 6 + 5]];
            let cr = [
                r[1] * f_m[2] - r[2] * f_m[1],
                r[2] * f_m[0] - r[0] * f_m[2],
                r[0] * f_m[1] - r[1] * f_m[0],
            ];
            for i in 0..3 {
                assert_rel_scale(f_n[i], f_m[i], scale, 1e-12, "F_node = F_member");
                assert_rel_scale(m_n[i], m_m[i] + cr[i], scale, 1e-12, "M_node = M_m + r×F");
            }
        }
    }
}

/// **验收**：端部铰（释放）+ 偏心 ⇒ 铰在**构件端面**（端面弯矩为 0），
/// 而节点侧仍有偏心弯矩 `r × F`。
///
/// 用单元级检验（`tangent` 给出的节点侧内力 + `local_end_forces` 给出的构件端面力）：
/// 模型层不允许约束"已被端部释放"的自由度，所以"节点弯矩"只能在单元级观察
/// （节点侧内力 = `Aᵀ·f_member`；铰释放掉的是**构件端面**弯矩，不是节点弯矩）。
#[test]
fn offset_with_release_moves_hinge_to_member_end() {
    let (e_mod, nu, l, ecc) = (2.0e11, 0.3, 4.0, 0.3);
    let (by, hz) = (0.3, 0.4);
    let a = by * hz;
    let el = Frame3D::new(
        1,
        [1, 2],
        e_mod,
        nu,
        a,
        by * hz * hz * hz / 12.0,
        hz * by * by * by / 12.0,
        1e-3,
    )
    .with_releases(Releases3D::fixed(), Releases3D::hinge())
    .with_offsets([0.0; 3], [-ecc, 0.0, 0.0]);
    // 悬臂位移场：端部横向位移 + 转角（沿 x ⇒ 局部系 = 全局系）
    let u = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e-3, 0.0, 2e-4, 0.0,
    ];
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.to_vec());
    let (k, f_int) = el.tangent(&c).unwrap();
    let ef = el.local_end_forces(&c, &f_int).unwrap();
    let fscale =
        k.iter().fold(0.0f64, |m, v| m.max(v.abs())) * u.iter().fold(0.0f64, |m, v| m.max(v.abs()));

    // (1) 铰在**构件端面**：端面 j 的弯矩分量严格为 0
    assert!(
        ef[10].abs() < 1e-12 * fscale,
        "构件端面 j 弯矩应为 0（铰在端面）：{:.3e}",
        ef[10]
    );
    assert!(
        ef[11].abs() < 1e-12 * fscale,
        "构件端面 j 弯矩应为 0（铰在端面）：{:.3e}",
        ef[11]
    );
    // (2) 节点侧（全局系）：M_node = M_member + r×F，r_j = (−e,0,0)
    //     ⇒ 节点 ry 分量 = 0 + (r×F)_y ≠ 0（偏心弯矩确实落在节点上）
    let t = el.transform(&c).unwrap();
    let f_m = [
        t[0][0] * ef[6] + t[1][0] * ef[7] + t[2][0] * ef[8],
        t[0][1] * ef[6] + t[1][1] * ef[7] + t[2][1] * ef[8],
        t[0][2] * ef[6] + t[1][2] * ef[7] + t[2][2] * ef[8],
    ];
    let r = [-ecc, 0.0, 0.0];
    let cr = [
        r[1] * f_m[2] - r[2] * f_m[1],
        r[2] * f_m[0] - r[0] * f_m[2],
        r[0] * f_m[1] - r[1] * f_m[0],
    ];
    assert!(
        f_int[10].abs() > 1e-6 * fscale,
        "节点侧弯矩不应被释放掉：{:.3e}",
        f_int[10]
    );
    assert_rel_scale(f_int[10], cr[1], fscale, 1e-12, "节点 2 弯矩 = r×F");
    assert_rel_scale(f_int[6], f_m[0], fscale, 1e-12, "F_node = F_member");
    assert_rel_scale(f_int[7], f_m[1], fscale, 1e-12, "F_node = F_member");
    assert_rel_scale(f_int[8], f_m[2], fscale, 1e-12, "F_node = F_member");
    println!(
        "端部铰 + 偏心：构件端面 j 弯矩 {:.3e}/{:.3e}（=0），\
             节点侧弯矩 {:.6e}（= r×F）",
        ef[10], ef[11], f_int[10]
    );
}

/// **验收**：带偏心构件的自重 ⇒ 总反力 = 总重量（平衡仍成立，< 1e-12）。
#[test]
fn offset_self_weight_equilibrium() {
    let (e_mod, nu, l, rho, g) = (2.0e11, 0.3, 4.0, 7850.0, 9.81);
    let (by, hz) = (0.3, 0.4);
    let a = by * hz;
    let total_w = rho * a * l * g;
    for (oi, oj) in [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.3, 0.0, 0.0], [-0.3, 0.0, 0.0]),
        ([0.0, 0.2, 0.25], [0.0, -0.1, 0.15]),
    ] {
        let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
            .with_density(rho)
            .with_offsets(oi, oj);
        let model = cantilever_along_x(el, l);
        let res = solve_linear_with(&model, &Loads::new(), g).unwrap();
        // 唯一约束在节点 1：总竖向反力 = 总重量
        assert_rel(res.reactions[2], total_w, 1e-12, "总竖向反力 = 总重量");
        assert!(
            res.reactions[0].abs() < 1e-12 * total_w,
            "自重不应产生水平反力：{}",
            res.reactions[0]
        );
        assert!(
            res.reactions[1].abs() < 1e-12 * total_w,
            "自重不应产生 y 向反力：{}",
            res.reactions[1]
        );
    }
    println!("自重平衡：总重 {total_w:.9e}，3 组偏心均闭合（< 1e-12）");
}

/// 均布荷载的等效节点荷载经同一刚臂变换：合力与**合力矩**不变，
/// 且偏心构件得到附加节点弯矩。
#[test]
fn offset_udl_equivalent_load_keeps_resultant() {
    let (e_mod, nu, l, q) = (2.0e11, 0.3, 4.0, -1200.0);
    let (by, hz) = (0.3, 0.4);
    let a = by * hz;
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
    let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
        .with_udl(q, 0.0)
        .with_offsets([0.2, 0.1, 0.0], [-0.05, 0.0, 0.3]);
    let el0 = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4).with_udl(q, 0.0);
    let f = el.equivalent_nodal_loads(&c).unwrap();
    let f0 = el0.equivalent_nodal_loads(&c).unwrap();

    // 合力 = q·L
    assert_rel(f[2] + f[8], q * l, 1e-12, "等效荷载合力 = q·L");
    // 合力矩（关于原点）应与无偏移一致：刚臂是刚体变换
    let moment = |fv: &[f64]| -> [f64; 3] {
        let mut m = [fv[3] + fv[9], fv[4] + fv[10], fv[5] + fv[11]];
        let xs = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
        for (blk, rr) in xs.iter().enumerate() {
            let ff = [fv[blk * 6], fv[blk * 6 + 1], fv[blk * 6 + 2]];
            m[0] += rr[1] * ff[2] - rr[2] * ff[1];
            m[1] += rr[2] * ff[0] - rr[0] * ff[2];
            m[2] += rr[0] * ff[1] - rr[1] * ff[0];
        }
        m
    };
    // 刚臂是刚体变换：节点侧荷载对原点的合力矩
    //   Σ( x_node × F_node + M_node ) = Σ( x_member × F_member + M_member )
    // 其中 x_member = x_node + offset。逐项展开即
    //   M_node_sys = M_member_sys + Σ r × F_member ，
    // 这里就按这个精确恒等式断言（多出来的 Σ r×F 正是"力 × 偏心"的力偶）。
    let (m_new, m_old) = (moment(&f), moment(&f0));
    let mut extra = [0.0f64; 3];
    for (blk, r) in [(0usize, [0.2, 0.1, 0.0]), (1usize, [-0.05, 0.0, 0.3])] {
        let fm = [f0[blk * 6], f0[blk * 6 + 1], f0[blk * 6 + 2]];
        extra[0] += r[1] * fm[2] - r[2] * fm[1];
        extra[1] += r[2] * fm[0] - r[0] * fm[2];
        extra[2] += r[0] * fm[1] - r[1] * fm[0];
    }
    let scale = (q * l * l).abs();
    for k in 0..3 {
        assert_rel_scale(m_new[k] - m_old[k], extra[k], scale, 1e-12, "刚臂力矩关系");
    }
    // 偏心 ⇒ 附加节点弯矩非零
    let add = f[3].abs() + f[4].abs() + f[5].abs() + f[9].abs() + f[10].abs() + f[11].abs();
    assert!(
        add > 1e-6 * scale,
        "偏心构件的等效节点荷载应含附加节点弯矩：{add:.3e}"
    );
}

/// 刚体平移 + `Iyz ≠ 0` + 偏心：不产生内力。
#[test]
fn offset_rigid_translation_gives_no_internal_force() {
    let el = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
        .with_iyz(3e-4)
        .with_offsets([0.1, -0.2, 0.3], [-0.15, 0.05, -0.25]);
    let c = ctx(
        [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
        vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
    );
    let (k, f_int) = el.tangent(&c).unwrap();
    let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (i, v) in f_int.iter().enumerate() {
        assert!(v.abs() < 1e-12 * scale, "刚体平移内力 f[{i}] = {v}");
    }
    // 刚体转动也不产生内力：θy = 1 ⇒ u = (0,0,−L)（沿 x 的构件）。
    // ⚠️ 纯连杆刚臂模型下这一条**只在两端偏移相同的"构件整体平移"时严格成立**
    //    （见模块文档"端部刚域偏移 / 几何一致性的边界"）：两端偏移不等时，
    //    构件在模型里仍按节点连线定位，刚体转动会带来 O(偏移/长度) 的伪变形。
    //    下面用 r_i = r_j（构件整体平移）验证严格成立的那一支。
    let l = 5.0;
    let rel = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
        .with_iyz(3e-4)
        .with_offsets([0.1, -0.2, 0.3], [0.1, -0.2, 0.3]);
    let c2 = ctx(
        [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -l, 0.0, 1.0, 0.0],
    );
    let (k2, f2) = rel.tangent(&c2).unwrap();
    let scale2 = k2.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    for (i, v) in f2.iter().enumerate() {
        assert!(v.abs() < 1e-12 * scale2, "刚体转动内力 f[{i}] = {v}");
    }
}

/// `Iyz ≠ 0` 与偏移**同时**启用：全局刚度对称、模型可解。
#[test]
fn iyz_and_offset_together_are_consistent() {
    let (by, hz, l) = (0.40, 0.20, 4.0);
    let (iy, iz, iyz) = rotated_rect(by, hz, 30f64.to_radians());
    let mk = || {
        Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3)
            .with_iyz(iyz)
            .with_offsets([0.15, 0.0, 0.0], [-0.2, 0.1, 0.05])
            .with_density(7850.0)
    };
    let c = ctx(
        [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
        vec![
            1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
        ],
    );
    let (k, _) = mk().tangent(&c).unwrap();
    let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..12 {
        for j in 0..12 {
            let d = (k[i * 12 + j] - k[j * 12 + i]).abs();
            assert!(d <= 1e-12 * scale, "K[{i}][{j}] 不对称：{d:.3e}");
        }
    }
    let mut model = cantilever_along_x(mk(), l);
    model.fix(2, &[0]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 2), -1000.0);
    let res = solve_linear_with(&model, &loads, 9.81).unwrap();
    assert!(res.displacements.iter().all(|v| v.is_finite()));
    println!(
        "Iyz+偏移：端部 w={:.6e}、节点 1 反力 M_y={:.6e}、M_z={:.6e}",
        res.displacements[8], res.reactions[4], res.reactions[5]
    );
}

// ==================================================================
// 端部释放：每端 6 个独立开关（共 12）/ 位掩码 / 机构 / 凝聚
// ==================================================================

fn rel(bits: u32) -> Releases3D {
    Releases3D::from_bits(bits).unwrap()
}

/// 沿 x 轴的 EB 单元（剪切面积为 ∞ ⇒ 与经典梁闭式解对拍）。
fn release_el(r1: Releases3D, r2: Releases3D) -> Frame3D {
    Frame3D::new(1, [1, 2], 200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3)
        .with_euler_bernoulli()
        .with_releases(r1, r2)
}

fn position_of(kept: &[usize], dof: usize) -> usize {
    kept.iter().position(|&k| k == dof).unwrap()
}

/// 位掩码覆盖 12 个开关；hinge/pin 位序不变；非法位显式拒绝。
#[test]
fn releases3d_bits_cover_twelve_switches() {
    for bits in 0..64u32 {
        let r = Releases3D::from_bits(bits).unwrap();
        assert_eq!(r.bits(), bits, "位掩码 0x{bits:X} 往返不一致");
    }
    assert_eq!(Releases3D::hinge().bits(), 0x30, "球铰 = ry+rz = 0x30");
    assert_eq!(Releases3D::pin().bits(), 0x39, "销轴 = ux+rx+ry+rz = 0x39");
    assert!(Releases3D::fixed().is_empty());
    // union：hinge + (ux+rx) = pin
    assert_eq!(Releases3D::hinge().union(rel(0x09)).bits(), 0x39);
    for bits in [0x40u32, 0x80, 0x1000, u32::MAX] {
        let err = Releases3D::from_bits(bits).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL");
        assert!(format!("{err}").contains("位掩码"));
    }
}

/// `released_local_dofs` 覆盖全部 12 个局部自由度（含新增的 1/2、7/8）。
#[test]
fn released_local_dofs_maps_all_twelve() {
    for end in 0..2usize {
        for bit in 0..6usize {
            let masks = if end == 0 {
                [1u32 << bit, 0u32]
            } else {
                [0u32, 1u32 << bit]
            };
            let f = release_el(rel(masks[0]), rel(masks[1]));
            assert_eq!(
                f.released_local_dofs(),
                vec![end * 6 + bit],
                "end {end} bit {bit} 映射错误"
            );
            assert_eq!(f.released_dof_names().len(), 1);
        }
    }
    // i 端球铰 + j 端销轴（既有组合）：4/5 + 6/9/10/11
    let f = release_el(Releases3D::hinge(), Releases3D::pin());
    assert_eq!(f.released_local_dofs(), vec![4, 5, 6, 9, 10, 11]);
    assert_eq!(
        f.released_dof_names(),
        vec!["i.ry", "i.rz", "j.ux", "j.rx", "j.ry", "j.rz"]
    );
}

/// 两端同时释放同一平动分量 / 扭转 ⇒ 机构（INVALID_MODEL）；弯曲允许。
#[test]
fn forbidden_double_release_combinations_are_mechanisms() {
    for (bits, name) in [(0x01u32, "ux"), (0x02, "uy"), (0x04, "uz"), (0x08, "rx")] {
        let f = release_el(rel(bits), rel(bits));
        let err = f.check_release_mechanism().unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "0x{bits:X} 应拒绝");
        let msg = format!("{err}");
        assert!(msg.contains("机构"), "0x{bits:X} 消息应说明机构：{msg}");
        assert!(msg.contains(name), "0x{bits:X} 消息应含分量 {name}：{msg}");
        assert!(msg.contains("frame3d 1"), "消息应含单元号：{msg}");
        // 每次凝聚入口（tangent）也必须拒绝
        let c = ctx([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], vec![0.0; 12]);
        assert_eq!(f.tangent(&c).unwrap_err().code(), "INVALID_MODEL");
    }
    // 弯曲两端释放（标准铰接）允许
    for bits in [0x10u32, 0x20, 0x30] {
        release_el(rel(bits), rel(bits))
            .check_release_mechanism()
            .unwrap_or_else(|e| panic!("两端弯曲释放 0x{bits:X} 应允许：{e}"));
    }
}

/// 单端释放的凝聚刚度对**闭式解**（EB 纯弯/轴/扭子块）。
#[test]
fn single_end_release_matches_closed_form_condensation() {
    let l = 4.0;
    let f0 = vec![0.0; 12];
    let eiz = 200e9 * 3.6e-4; // EIz
    let eiy = 200e9 * 6.4e-4; // EIy
    let ea = 200e9 * 0.12;
    let gj = 200e9 / (2.0 * 1.3) * 1e-3;

    // 1) 释放 i 端 shear_y（局部 1）：[rz1, v2, rz2] = (EIz/L)[[1,0,-1],[0,0,0],[-1,0,1]]
    let e = release_el(rel(0x02), rel(0));
    let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
    let (p1, p2, p3) = (
        position_of(&kept, 5),
        position_of(&kept, 7),
        position_of(&kept, 11),
    );
    let scale = eiz / l;
    assert!((kc[p1 * kept.len() + p1] - scale).abs() < 1e-9 * scale);
    assert!((kc[p1 * kept.len() + p2]).abs() < 1e-9 * scale);
    assert!((kc[p1 * kept.len() + p3] + scale).abs() < 1e-9 * scale);
    assert!((kc[p2 * kept.len() + p2]).abs() < 1e-9 * scale);
    assert!((kc[p3 * kept.len() + p3] - scale).abs() < 1e-9 * scale);

    // 2) 释放 i 端 shear_z（局部 2）：[ry1, w2, ry2] = (EIy/L)[[1,0,-1],[0,0,0],[-1,0,1]]
    let e = release_el(rel(0x04), rel(0));
    let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
    let (p1, p2, p3) = (
        position_of(&kept, 4),
        position_of(&kept, 8),
        position_of(&kept, 10),
    );
    let scale = eiy / l;
    assert!((kc[p1 * kept.len() + p1] - scale).abs() < 1e-9 * scale);
    assert!((kc[p1 * kept.len() + p3] + scale).abs() < 1e-9 * scale);
    assert!((kc[p2 * kept.len() + p2]).abs() < 1e-9 * scale);
    assert!((kc[p3 * kept.len() + p3] - scale).abs() < 1e-9 * scale);

    // 3) 释放 i 端 bend_z（局部 5）：propped cantilever 闭式 3EI/L³ 模式
    let e = release_el(rel(0x20), rel(0));
    let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
    let (p1, p2, p3) = (
        position_of(&kept, 1),
        position_of(&kept, 7),
        position_of(&kept, 11),
    );
    // K_c[v1,v2,θ2] = (EIz/L³)·[[3,−3,3L],[−3,3,−3L],[3L,−3L,3L²]]
    let scale = eiz / (l * l * l);
    let expect = [
        [3.0, -3.0, 3.0 * l],
        [-3.0, 3.0, -3.0 * l],
        [3.0 * l, -3.0 * l, 3.0 * l * l],
    ];
    for (a, ia) in [p1, p2, p3].iter().enumerate() {
        for (b, ib) in [p1, p2, p3].iter().enumerate() {
            let want = scale * expect[a][b];
            let got = kc[ia * kept.len() + ib];
            assert!(
                (got - want).abs() < 1e-9 * scale * (1.0 + l * l),
                "释放 rz1 的 K_c[{ia}][{ib}] = {got}，期望 {want}"
            );
        }
    }

    // 4) 单端轴向/扭转释放：保留端对应刚度归零（另一端已无传递路径）
    for (bits, kept_dof, ref_scale) in [(0x01u32, 6usize, ea / l), (0x08, 9, gj / l)] {
        let e = release_el(rel(bits), rel(0));
        let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
        let p = position_of(&kept, kept_dof);
        assert!(
            kc[p * kept.len() + p].abs() < 1e-9 * ref_scale,
            "0x{bits:X} 释放后保留端刚度应为 0，实际 {}",
            kc[p * kept.len() + p]
        );
    }
}

/// 两端弯曲释放（标准铰）：横向刚度为零、端弯矩为零；单端释放的
/// 端力分量恒为 0（12 个开关逐一遍历）。
#[test]
fn released_end_force_components_are_zero() {
    let l = 4.0;
    // 任意非零节点位移（含刚体分量），逐个单端释放检查释放分量为 0
    let u = vec![
        1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4, //
        -1e-3, 2e-3, -3e-3, -1e-4, 2e-4, -3e-4,
    ];
    for end in 0..2usize {
        for bit in 0..6usize {
            let masks = if end == 0 {
                [1u32 << bit, 0u32]
            } else {
                [0u32, 1u32 << bit]
            };
            let e = release_el(rel(masks[0]), rel(masks[1]));
            let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.clone());
            let (_k, f_int) = e.tangent(&c).unwrap();
            let local = e.local_end_forces(&c, &f_int).unwrap();
            let dof = end * 6 + bit;
            let force_scale = f_int.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
            assert!(
                local[dof].abs() < 1e-9 * force_scale,
                "end {end} bit {bit}（局部 {dof}）端力应为 0，实际 {}",
                local[dof]
            );
        }
    }
}

/// `local_end_displacements` 的 `u_b` 回代与凝聚严格配套：
/// 用回代后的完整局部位移乘**凝聚前**刚度，非释放分量与 `local_end_forces`
/// 一致，释放分量为 0（`K_bb·u_b + K_ba·u_a − f_b = 0`）。
#[test]
fn end_displacements_back_substitution_is_consistent() {
    let l = 4.0;
    let u = vec![
        1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4, -1e-3, 2e-3, -3e-3, -1e-4, 2e-4, -3e-4,
    ];
    let cases = [
        (0x20u32, 0u32),
        (0x10, 0),
        (0x02, 0),
        (0, 0x30),
        (0, 0x01),
        (0x04, 0x08),
    ];
    for (r1, r2) in cases {
        let e = release_el(rel(r1), rel(r2));
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.clone());
        let (_k, f_int) = e.tangent(&c).unwrap();
        let local_forces = e.local_end_forces(&c, &f_int).unwrap();
        let ed = e.local_end_displacements(&c).unwrap();
        assert_eq!(ed.len(), 12);
        // 经 T_12 将全局位移转到局部系，再把释放端替换为 u_b
        let t = e.transform(&c).unwrap();
        let mut u_local = [0.0f64; 12];
        for blk in 0..4 {
            let off = blk * 3;
            for i in 0..3 {
                u_local[off + i] = t[i][0] * u[off] + t[i][1] * u[off + 1] + t[i][2] * u[off + 2];
            }
        }
        let released = e.released_local_dofs();
        for &d in &released {
            u_local[d] = ed[d];
            assert!(
                ed[d].is_finite(),
                "释放端 {d} 的 u_b 应有限（r1=0x{r1:X}, r2=0x{r2:X}）"
            );
        }
        // 完全局部刚度（凝聚前）乘回代位移 == 物理端力
        let k_full = e.local_stiffness(l);
        let mut f_phys = [0.0f64; 12];
        for (i, fi) in f_phys.iter_mut().enumerate() {
            for (j, uj) in u_local.iter().enumerate() {
                *fi += k_full[i * 12 + j] * uj;
            }
        }
        let force_scale = f_phys.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
        for &d in &released {
            assert!(
                f_phys[d].abs() < 1e-9 * force_scale,
                "回代后释放端 {d} 的端力应为 0，实际 {}",
                f_phys[d]
            );
        }
        for i in 0..12 {
            if released.contains(&i) {
                continue;
            }
            assert!(
                (f_phys[i] - local_forces[i]).abs() < 1e-8 * force_scale,
                "非释放端力[{i}] 不一致：回代 {} vs 凝聚 {}",
                f_phys[i],
                local_forces[i]
            );
        }
    }
}

/// 释放组合本身让 `K_bb` 奇异时：错误带上单元号、释放组合与建议，
/// 不是 `solve_dense` 的泛化消息。
#[test]
fn singular_kbb_is_wrapped_with_actionable_message() {
    let e = release_el(rel(0x02), rel(0));
    let zero_k = vec![0.0; 144];
    let zero_f = vec![0.0; 12];
    let err = e.condense_local(&zero_k, &zero_f).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = format!("{err}");
    assert!(msg.contains("frame3d 1"), "{msg}");
    assert!(msg.contains("i.uy"), "应列出释放组合：{msg}");
    assert!(msg.contains("K_bb"), "应说明 K_bb 奇异：{msg}");
    assert!(msg.contains("请调整释放组合"), "应给可操作建议：{msg}");
}

/// 轴向分布荷载：`set_local_distributed_load(0, q1, q2)` 写入 `udl_x`，
/// 一致节点力按 `L(2q1+q2)/6` / `L(q1+2q2)/6` 分配；悬臂杆自由端位移
/// 与解析积分 `q(x)=q1+(q2−q1)x/L` 的 `u(L)=L²(q1+2q2)/(6EA)` 对拍。
#[test]
fn axial_distributed_load_consistent_and_solved() {
    let (e, nu, by, hz, l) = (2.0e11, 0.3, 0.3, 0.4, 4.0);
    let a = by * hz;
    let (q1, q2) = (100.0, 300.0);

    let mut el = Frame3D::new(1, [1, 2], e, nu, a, 2e-4, 5e-4, 1e-4);
    el.set_local_distributed_load(0, q1, q2)
        .expect("frame3d 应接受轴向分布荷载");
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
    let f = el.equivalent_nodal_loads(&c).unwrap();
    assert_rel(f[0], l * (2.0 * q1 + q2) / 6.0, 1e-12, "i 端轴向一致节点力");
    assert_rel(f[6], l * (q1 + 2.0 * q2) / 6.0, 1e-12, "j 端轴向一致节点力");

    let model = cantilever_along_x(el, l);
    let res = solve_linear(&model, &Loads::new()).unwrap();
    assert_rel(
        res.displacements[6],
        l * l * (q1 + 2.0 * q2) / (6.0 * e * a),
        1e-10,
        "线性轴向分布荷载下的自由端位移",
    );
}

/// 均布轴向荷载走 `qL/2` 旧分支：与 `with_udl` 的横向路径一样，
/// 均布轴向荷载不引入端弯矩，且自由端位移为 `qL²/(2EA)`。
#[test]
fn uniform_axial_load_displacement() {
    let (e, nu, by, hz, l) = (2.0e11, 0.3, 0.3, 0.4, 4.0);
    let a = by * hz;
    let q = -250.0;
    let el = Frame3D::new(1, [1, 2], e, nu, a, 2e-4, 5e-4, 1e-4).with_trap_x(q, q);
    let model = cantilever_along_x(el, l);
    let res = solve_linear(&model, &Loads::new()).unwrap();
    assert_rel(
        res.displacements[6],
        q * l * l / (2.0 * e * a),
        1e-10,
        "均布轴向荷载下的自由端位移",
    );
    for (index, label) in [
        (7usize, "横向 v"),
        (8, "横向 w"),
        (9, "扭转 rx"),
        (10, "弯曲 ry"),
        (11, "弯曲 rz"),
    ] {
        assert!(
            res.displacements[index].abs() < 1e-12,
            "轴向荷载不应产生{label}：{}",
            res.displacements[index]
        );
    }
}

/// 3D 几何刚度两端铰接凝聚：`K_{g,c}(v,v) = K_{g,c}(w,w) = N/L`，且逐位对称。
#[test]
fn geometric_stiffness_condensed_both_hinges_exact_p_over_l() {
    let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4, 5.0);
    let p = 1.0e6;
    let du = -p * l / (e * a);
    let mut u = vec![0.0; 12];
    u[6] = du;
    let f = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
        .with_euler_bernoulli()
        .with_releases(Releases3D::hinge(), Releases3D::hinge());
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u);
    let kg = f.geometric_stiffness(&c).unwrap();
    let expect = -p / l;
    // 沿 +X 单元：全局 Y/Z 都是横向平移（索引 1, 2, 7, 8）
    for idx in [1usize, 2, 7, 8] {
        assert_rel(kg[idx * 12 + idx], expect, 1e-12, "两端铰接横向 K_g 对角");
    }
    assert_rel(kg[12 + 7], -expect, 1e-12, "两端铰接 K_g(uy1, uy2)");
    assert_rel(kg[2 * 12 + 8], -expect, 1e-12, "两端铰接 K_g(uz1, uz2)");
    for d in [4usize, 5, 10, 11] {
        for col in 0..12 {
            assert_eq!(kg[d * 12 + col], 0.0, "释放行 {d} 应为 0");
            assert_eq!(kg[col * 12 + d], 0.0, "释放列 {d} 应为 0");
        }
    }
    for r in 0..12 {
        for col in 0..12 {
            assert_eq!(
                kg[r * 12 + col].to_bits(),
                kg[col * 12 + r].to_bits(),
                "3D K_g 应逐位对称：({r},{col})"
            );
        }
    }
}

/// 3D 轴向释放 + 均匀升温：杆件自由热膨胀，物理轴力 ≡ 0，几何刚度必须为零。
#[test]
fn geometric_stiffness_axial_release_with_uniform_temperature_is_zero() {
    let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.01, 1e-3, 1e-3, 1e-4, 4.0);
    let (alpha, dt) = (1.2e-5, 80.0);
    let f = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
        .with_euler_bernoulli()
        .with_releases(
            Releases3D::fixed(),
            Releases3D {
                axial: true,
                ..Releases3D::fixed()
            },
        )
        .with_thermal_expansion(alpha)
        .with_temperature(dt, 0.0);
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
    let kg = f.geometric_stiffness(&c).unwrap();
    let scale = e * a * alpha * dt / l;
    for (idx, v) in kg.iter().enumerate() {
        assert!(
            v.abs() <= 1e-12 * scale,
            "3D 轴向释放升温杆 K_g[{idx}] = {v} 应为 0（参考量级 {scale:.3e}）"
        );
    }
}

/// 3D 两端铰接水平梁在自重下：`local_end_displacements` 必须读入未凝聚局部自重，
/// 回代得到经典简支梁端转角 `±wL³/(24EI_z)`（沿 +X 构件：局部 +v = 全局 +Z，
/// 自重沿 −Z = 局部 −v，绕局部 +w 产生 `θ_w1 = −wL³/(24EI_z)`、`θ_w2 = +wL³/(24EI_z)`）。
#[test]
fn end_displacements_both_hinges_under_self_weight_matches_theory() {
    let (e, nu, a, iy, iz, j, rho, g, l) = (200e9, 0.3, 0.02, 2e-3, 1e-3, 1e-4, 7850.0, 9.81, 6.0);
    let f = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
        .with_euler_bernoulli()
        .with_density(rho)
        .with_releases(Releases3D::hinge(), Releases3D::hinge());
    let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
    let _ = f.equivalent_nodal_loads(&c).unwrap();
    let _ = f.self_weight(&c, g).unwrap();
    let ed = f.local_end_displacements(&c).unwrap();
    let w = rho * a * g;
    let expect = w * l.powi(3) / (24.0 * e * iz);
    assert_rel(ed[5], -expect, 1e-12, "3D 简支梁左端转角 θ_w1");
    assert_rel(ed[11], expect, 1e-12, "3D 简支梁右端转角 θ_w2");
}
