//! P4b/P5.2 总 Lagrangian（Hex8TL）验证。
//!
//! 1. **刚体转动零应变能**（最强判据）：Green 应变必须客观，
//!    30° 有限转动下内力应为零（小应变张量在此会虚假产生应变/应力）；
//! 2. **小变形极限**：与线性六面体单元的内力一致（相对差 ~1e-8）；
//! 3. **单轴大变形**：内力 = **(1+ε)·S_zz·A**（第二 PK 应力 → 参考构形上的
//!    真实轴力），与解析值一致；
//! 4. **P5.2 变分一致性**（本轮修正的回归）：
//!    * `f_int = ∂Π/∂u`（能量中心差分，旧实现缺 `B_NL` 项，相对差 1.8e-1）；
//!    * `K = ∂f_int/∂u`（内力中心差分，旧几何刚度块结构错，相对差 6e-2~1.7e-1）。

use fem_core::element::continuum::Hex8;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::{ElemCtx, Element};

const E: f64 = 200e9;
const NU: f64 = 0.3;

fn cube() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
}

/// 非平凡的有限变形状态（含大位移 + 大转动 + 剪切），用于变分一致性判据。
fn mixed_state() -> Vec<f64> {
    let mut u = vec![0.0f64; 24];
    for i in 0..8 {
        let fi = i as f64;
        u[3 * i] = 0.03 * fi + 0.01 * ((i * 7 % 5) as f64);
        u[3 * i + 1] = -0.02 * fi + 0.005 * ((i * 3 % 4) as f64);
        u[3 * i + 2] = 0.002 * fi * fi - 0.01 * fi;
    }
    u
}

fn ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dofs: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dofs,
    }
}

/// 刚体转动 30°（绕 z 轴）：Green 应变客观 ⇒ 内力必须为零。
#[test]
fn tl_rigid_rotation_has_zero_force() {
    let coords = cube();
    let theta = std::f64::consts::PI / 6.0;
    let (c, s) = (theta.cos(), theta.sin());
    let dof_index: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        let rx = c * p[0] - s * p[1];
        let ry = s * p[0] + c * p[1];
        u[3 * i] = rx - p[0];
        u[3 * i + 1] = ry - p[1];
        u[3 * i + 2] = 0.0;
    }
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let c0 = ctx(&coords, &u, &dof_index);
    let (_, f) = el.tangent(&c0).unwrap();
    let fmax = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let scale = E * 1.0;
    assert!(fmax < 1e-6 * scale, "刚体转动下出现内力 {fmax:.3e}");
    // 应变能也必须为零（客观性）
    let w = el.strain_energy(&c0).unwrap();
    assert!(
        w.abs() < 1e-12 * E * 1.0,
        "刚体转动下应变能 {w:.3e} 应为零"
    );
}

/// 小变形极限：与线性 Hex8 一致（ε = 1e-8 时 TL 的 `(1+ε)` 修正可忽略）。
#[test]
fn tl_small_strain_matches_linear() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    let eps = 1e-8;
    for (i, p) in coords.iter().enumerate() {
        u[3 * i] = -NU * eps * p[0];
        u[3 * i + 1] = -NU * eps * p[1];
        u[3 * i + 2] = eps * p[2];
    }
    let c0 = ctx(&coords, &u, &dof_index);
    let tl = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let lin = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let (_, f_tl) = tl.tangent(&c0).unwrap();
    let (_, f_lin) = lin.tangent(&c0).unwrap();
    let scale = f_lin.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for i in 0..24 {
        let err = (f_tl[i] - f_lin[i]).abs() / scale.max(1e-30);
        assert!(
            err < 1e-6,
            "分量 {i}: TL {:.6e} vs 线性 {:.6e}",
            f_tl[i],
            f_lin[i]
        );
    }
}

/// 单轴大变形：`f = (1+ε)·S_zz·A`（第二 PK 应力 → 参考构形真实轴力）；切线对称。
///
/// ⚠️ P5.2 修正：旧实现只算 `∫B_LᵀS = S_zz·A`，漏掉 Green 应变的非线性
/// 应变-位移项；弱形式给出的参考构形轴力是 `(1+ε)·S_zz·A`。
#[test]
fn tl_uniaxial_large_strain() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let eps = 0.02;
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        u[3 * i + 2] = eps * p[2];
    }
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let c0 = ctx(&coords, &u, &dof_index);
    let (k, f) = el.tangent(&c0).unwrap();
    let top: f64 = [14usize, 17, 20, 23].iter().map(|&i| f[i]).sum();
    let e_zz = eps + 0.5 * eps * eps;
    let s_zz = 0.7 * E / (1.3 * 0.4) * e_zz;
    // 参考构形上的轴力 = F·S = (1+ε)·S_zz（A₀ = 1）
    let expect = (1.0 + eps) * s_zz;
    assert!(
        (top - expect).abs() / expect < 1e-12,
        "顶面内力 {top:.6e} vs 解析 (1+ε)S_zz = {expect:.6e}"
    );
    let kmax = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for a in 0..24 {
        for b in 0..24 {
            assert!(
                (k[a * 24 + b] - k[b * 24 + a]).abs() / kmax < 1e-10,
                "切线不对称"
            );
        }
    }
}

/// **内力 = 应变能梯度**（中心差分）：钉住 `B = B_L + B_NL` 的完整性。
///
/// 旧实现（只有 `B_L`）在此状态的相对差是 **1.8e-1**；修正后 < 1e-9。
#[test]
fn tl_internal_force_is_energy_gradient() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let u0 = mixed_state();
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let (_, f) = el.tangent(&ctx(&coords, &u0, &dof_index)).unwrap();
    let h = 1e-7;
    let mut grad = vec![0.0f64; 24];
    for j in 0..24 {
        let mut up = u0.clone();
        let mut um = u0.clone();
        up[j] += h;
        um[j] -= h;
        let wp = el.strain_energy(&ctx(&coords, &up, &dof_index)).unwrap();
        let wm = el.strain_energy(&ctx(&coords, &um, &dof_index)).unwrap();
        grad[j] = (wp - wm) / (2.0 * h);
    }
    let scale = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for j in 0..24 {
        let err = (grad[j] - f[j]).abs() / scale;
        assert!(
            err < 1e-8,
            "分量 {j}: 能量梯度 {:.6e} vs f_int {:.6e}（相对 {err:.3e}）",
            grad[j],
            f[j]
        );
    }
}

/// **切线 = 内力导数**（中心差分）：钉住几何刚度的 `S_pq` 全块结构。
///
/// 旧实现（分量对角的 `δ_pq·∇NᵢᵀS∇Nⱼ`）在此状态的相对差是 **6e-2**；
/// 修正后 < 1e-8。
#[test]
fn tl_tangent_matches_finite_difference() {
    let coords = cube();
    let dof_index: Vec<usize> = (0..24).collect();
    let u0 = mixed_state();
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU);
    let (k, _f) = el.tangent(&ctx(&coords, &u0, &dof_index)).unwrap();
    let h = 1e-7;
    let mut k_fd = vec![0.0f64; 24 * 24];
    for j in 0..24 {
        let mut up = u0.clone();
        let mut um = u0.clone();
        up[j] += h;
        um[j] -= h;
        let (_, fp) = el.tangent(&ctx(&coords, &up, &dof_index)).unwrap();
        let (_, fm) = el.tangent(&ctx(&coords, &um, &dof_index)).unwrap();
        for i in 0..24 {
            k_fd[i * 24 + j] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    let scale = k.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut worst = 0.0f64;
    let (mut wi, mut wj) = (0, 0);
    for i in 0..24 {
        for j in 0..24 {
            let err = (k[i * 24 + j] - k_fd[i * 24 + j]).abs() / scale;
            if err > worst {
                worst = err;
                wi = i;
                wj = j;
            }
        }
    }
    assert!(
        worst < 1e-8,
        "切线 ({wi},{wj}) 相对差 {worst:.3e}：K {:.6e} vs 差分 {:.6e}",
        k[wi * 24 + wj],
        k_fd[wi * 24 + wj]
    );
}
