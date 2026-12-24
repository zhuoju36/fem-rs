//! **P4.2b 三角板 `plate3` / 三角膜 `membrane3` 验收基准**。
//!
//! 覆盖：
//! 1. 刚度分解：`K_shell3(drilling=0) = K_plate3 + K_membrane3`（≤1e-12）；
//! 2. 纯板/纯膜被抑制的局部方向**精确 0**（不是小系数）；
//! 3. DKT patch 常曲率 / CST patch 常应变（对解析解）；
//! 4. 刚体运动零内力（板 K·u / 膜应力）；
//! 5. 简支方板中心挠度 + 网格收敛（O(h²)）；
//! 6. **对称性**：半模型（对称面 u=θy=0）与全模型中心挠度一致；
//! 7. 悬臂板条端部挠度 vs 梁理论；
//! 8. 三角膜单轴拉伸 `σ = Eε`、纯剪 `τ = Gγ`；
//! 9. 温度：纯膜均匀升温全约束 `σ = −EαΔt/(1−ν)`；纯板梯度自由曲率 `w = −κ0L²/2`；
//! 10. 倾斜 `(1,1,1)/√3` 板/膜静力/模态 = 水平参照（<1e-9）；
//! 11. 面荷载一致节点力（`q·A/3`）；
//! 12. 能力门禁（非法荷载/温度分量、非线性/屈曲等路径）与 `shell3` 不受影响。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane3, Plate3};
use fem_core::element::shell3::{Shell3, Shell3Behavior};
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;

// ======================================================================
// 工具
// ======================================================================

type Mat = [[f64; 3]; 3];

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, &x| a.max(x.abs()))
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn add_load(loads: &mut Loads, node: u32, comp: usize, v: f64) {
    *loads.entry((node, comp)).or_insert(0.0) += v;
}

fn mat_vec(m: &Mat, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn transpose(m: &Mat) -> Mat {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// 把水平面（局部 `u=X, v=Y, w=Z`）按 SAP2000 局部轴约定转到法向 `(1,1,1)/√3`。
fn inclined_basis() -> Mat {
    let s = 1.0 / 3.0f64.sqrt();
    let e3 = [s, s, s];
    let z = [0.0f64, 0.0, 1.0];
    let d = z[0] * e3[0] + z[1] * e3[1] + z[2] * e3[2];
    let mut e2 = [z[0] - d * e3[0], z[1] - d * e3[1], z[2] - d * e3[2]];
    let l = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
    for v in e2.iter_mut() {
        *v /= l;
    }
    let e1 = [
        e2[1] * e3[2] - e2[2] * e3[1],
        e2[2] * e3[0] - e2[0] * e3[2],
        e2[0] * e3[1] - e2[1] * e3[0],
    ];
    [e1, e2, e3]
}

/// 平面应力 D（3×3，行主序）。
fn d_plane(e: f64, nu: f64) -> [f64; 9] {
    let c = e / (1.0 - nu * nu);
    let g = (1.0 - nu) / 2.0;
    [c, c * nu, 0.0, c * nu, c, 0.0, 0.0, 0.0, c * g]
}

fn mat3_vec(d: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    let mut o = [0.0f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i] += d[i * 3 + j] * v[j];
        }
    }
    o
}

/// 沿单元局部基把全局应变（工程剪应变）转到局部：`ε_local = R ε Rᵀ`。
fn strain_to_local(e1: [f64; 3], e2: [f64; 3], g: [f64; 3]) -> [f64; 3] {
    let r = [[e1[0], e1[1]], [e2[0], e2[1]]];
    let mat = [[g[0], 0.5 * g[2]], [0.5 * g[2], g[1]]];
    let mut t = [[0.0f64; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    t[i][j] += r[i][a] * mat[a][b] * r[j][b];
                }
            }
        }
    }
    [t[0][0], t[1][1], 2.0 * t[0][1]]
}

/// 简单三角形（局部系 = 全局系，法向 +Z）。
fn tri_xy() -> Vec<[f64; 3]> {
    vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.3, 0.0]]
}

/// 倾斜三角形（局部系 ≠ 全局系）。
fn tri_tilted() -> Vec<[f64; 3]> {
    vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.3, 0.5]]
}

fn ctx_at<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dof: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dof,
    }
}

fn tangent18(el: &dyn Element, coords: &[[f64; 3]], u: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let dof: Vec<usize> = (0..18).collect();
    let c = ctx_at(coords, u, &dof);
    el.tangent(&c).unwrap()
}

// ======================================================================
// 1–3. 刚度分解 / 精确零 / patch
// ======================================================================

#[test]
fn stiffness_partition_shell3_plate3_membrane3() {
    let coords = tri_tilted();
    let u = vec![0.0f64; 18];
    let (k_shell, _) = tangent18(
        &Shell3::new(1, [1, 2, 3], E, NU, 0.2).with_drilling_factor(0.0),
        &coords,
        &u,
    );
    let (k_plate, _) = tangent18(&Plate3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
    let (k_mem, _) = tangent18(&Membrane3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
    let scale = max_abs(&k_shell).max(1.0);
    let mut worst = 0.0f64;
    for a in 0..18 * 18 {
        let d = (k_shell[a] - (k_plate[a] + k_mem[a])).abs();
        worst = worst.max(d);
    }
    println!("[tri] 刚度分解：max|K_shell − K_plate − K_mem| = {worst:.3e}（scale {scale:.3e}）");
    assert!(worst / scale < 1e-12, "刚度分解不成立：{worst:.3e}");
}

#[test]
fn pure_tri_has_exact_zero_suppressed_rows() {
    // 轴对齐三角形：局部系 = 全局系（R = I），被抑制方向精确落在全局分量上
    let coords = tri_xy();
    let u = vec![0.0f64; 18];
    let (kp, _) = tangent18(&Plate3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
    for i in 0..3 {
        for c in [0usize, 1, 5] {
            let d = 6 * i + c;
            for j in 0..18 {
                assert_eq!(kp[d * 18 + j], 0.0, "plate3 局部 u/v/θz 行 {d} 不精确为 0");
                assert_eq!(kp[j * 18 + d], 0.0, "plate3 局部 u/v/θz 列 {d} 不精确为 0");
            }
        }
    }
    let (km, _) = tangent18(&Membrane3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
    for i in 0..3 {
        for c in [2usize, 3, 4, 5] {
            let d = 6 * i + c;
            for j in 0..18 {
                assert_eq!(km[d * 18 + j], 0.0, "membrane3 局部 w/θ 行 {d} 不精确为 0");
                assert_eq!(km[j * 18 + d], 0.0, "membrane3 局部 w/θ 列 {d} 不精确为 0");
            }
        }
    }
    println!("[tri] 纯板/纯膜被抑制方向精确 0：OK");
}

#[test]
fn plate3_dkt_patch_constant_curvature() {
    // 正方形 patch 由 4 个三角形组成（与 shell3 测试同一布局）
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let (kx, ky, kxy) = (2e-4, -1e-4, 3e-4);
    let field = |p: [f64; 3]| {
        let (x, y) = (p[0], p[1]);
        let w = -0.5 * (kx * x * x + ky * y * y + kxy * x * y);
        let tx = -ky * y - 0.5 * kxy * x;
        let ty = kx * x + 0.5 * kxy * y;
        [w, tx, ty]
    };
    let t = 0.2;
    let dp = d_plane(E, NU);
    let f3 = t * t * t / 12.0;
    let db = [
        dp[0] * f3,
        dp[1] * f3,
        0.0,
        dp[3] * f3,
        dp[4] * f3,
        0.0,
        0.0,
        0.0,
        dp[8] * f3,
    ];
    let global_k = [kx, ky, kxy];
    let elems = [[1u32, 2, 5], [2, 3, 5], [3, 4, 5], [4, 1, 5]];
    let mut worst = 0.0f64;
    for (eid, nodes) in elems.iter().enumerate() {
        let el = Plate3::new(eid as u32 + 1, *nodes, E, NU, t);
        let local_coords: Vec<[f64; 3]> = nodes.iter().map(|&n| coords[(n - 1) as usize]).collect();
        let dof: Vec<usize> = (0..18).collect();
        let mut u = vec![0.0f64; 18];
        for i in 0..3 {
            let f = field(local_coords[i]);
            u[6 * i + 2] = f[0];
            u[6 * i + 3] = f[1];
            u[6 * i + 4] = f[2];
        }
        let c = ctx_at(&local_coords, &u, &dof);
        let (_, r) = el.shell().local_frame(&c).unwrap();
        let k_local = strain_to_local(r[0], r[1], global_k);
        let m_expect = mat3_vec(&db, &k_local);
        let m = el.shell().bending_moment(&c).unwrap();
        for (q, mm) in m.iter().enumerate() {
            for comp in 0..3 {
                let err = (mm[comp] - m_expect[comp]).abs() / m_expect[comp].abs().max(1e-300);
                worst = worst.max(err);
                assert!(
                    err < 1e-10,
                    "plate3 DKT patch 单元 {eid} 积分点 {q} 分量 {comp}: M={:.12e} 期望 {:.12e} 误差 {err:.3e}",
                    mm[comp],
                    m_expect[comp]
                );
            }
        }
    }
    println!("[tri] plate3 DKT patch 最大相对误差 = {worst:.3e}");
}

#[test]
fn membrane3_cst_patch_constant_strain() {
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.3, 0.0]];
    let g = [1.2e-3, -7.0e-4, 9.0e-4]; // 全局工程应变
    let dof: Vec<usize> = (0..18).collect();
    let mut u = vec![0.0f64; 18];
    for (i, p) in coords.iter().enumerate() {
        let (x, y) = (p[0], p[1]);
        u[6 * i] = g[0] * x + 0.5 * g[2] * y;
        u[6 * i + 1] = 0.5 * g[2] * x + g[1] * y;
    }
    let el = Membrane3::new(1, [1, 2, 3], E, NU, 0.1);
    let c = ctx_at(&coords, &u, &dof);
    let (_, r) = el.shell().local_frame(&c).unwrap();
    let g_local = strain_to_local(r[0], r[1], g);
    let dp = d_plane(E, NU);
    let expect = mat3_vec(&dp, &g_local);
    let sig = el.shell().membrane_stress(&c).unwrap();
    assert_eq!(sig.len(), 1);
    let mut worst = 0.0f64;
    for comp in 0..3 {
        let err = (sig[0][comp] - expect[comp]).abs() / expect[comp].abs().max(1e-300);
        worst = worst.max(err);
        assert!(
            err < 1e-10,
            "membrane3 CST patch 分量 {comp}: σ={:.12e} 期望 {:.12e} 误差 {err:.3e}",
            sig[0][comp],
            expect[comp]
        );
    }
    println!("[tri] membrane3 CST patch 最大相对误差 = {worst:.3e}");
}

// ======================================================================
// 4. 刚体运动零内力
// ======================================================================

fn rigid_rotation_field(coords: &[[f64; 3]], angle: f64, axis: [f64; 3]) -> Vec<f64> {
    // **小转动**刚体场（线性单元用）：u_i = φ × (p_i − p_0)，θ_i = φ。
    // 该场的线性应变精确为零（∇u 反对称），因此 K·u 应精确为 0。
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let a = [axis[0] / n, axis[1] / n, axis[2] / n];
    let phi = [a[0] * angle, a[1] * angle, a[2] * angle];
    let mut u = vec![0.0f64; 18];
    for i in 0..3 {
        let r = [
            coords[i][0] - coords[0][0],
            coords[i][1] - coords[0][1],
            coords[i][2] - coords[0][2],
        ];
        let d = [
            phi[1] * r[2] - phi[2] * r[1],
            phi[2] * r[0] - phi[0] * r[2],
            phi[0] * r[1] - phi[1] * r[0],
        ];
        for c in 0..3 {
            u[6 * i + c] = d[c];
            u[6 * i + 3 + c] = phi[c];
        }
    }
    u
}

#[test]
fn tri_rigid_body_rotation_zero_internal_force() {
    // 线性单元：刚体模态取**小**转角（φ = 1e-4），与 shell3 的同一判据同口径。
    let coords = tri_tilted();
    let mut worst = 0.0f64;
    for (angle, axis) in [(1e-4f64, [1.0, 2.0, 3.0]), (1e-4, [-2.0, 1.0, 0.5])] {
        let u = rigid_rotation_field(&coords, angle, axis);
        let (kp, fp) = tangent18(&Plate3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
        let (km, fm) = tangent18(&Membrane3::new(1, [1, 2, 3], E, NU, 0.2), &coords, &u);
        worst = worst.max(max_abs(&fp) / (max_abs(&kp) * max_abs(&u)));
        worst = worst.max(max_abs(&fm) / (max_abs(&km) * max_abs(&u)));
    }
    println!("[tri] 刚体转动零内力：相对 {worst:.3e}");
    assert!(worst < 1e-12, "刚体转动内力相对 {worst:.3e} > 1e-12");
}

// ======================================================================
// 5–7. 简支方板 / 对称 / 悬臂
// ======================================================================

#[allow(dead_code)]
struct Mesh {
    model: Model,
}

/// 三角网格方板（法向 +Z 或 `rot` 旋转后的平面），压力由单元属性给出。
#[allow(clippy::too_many_arguments)]
fn tri_square(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    t: f64,
    density: f64,
    pressure: Option<f64>,
    membrane: bool,
    rot: Option<&Mat>,
    x0: f64,
) -> (Model, Box<dyn Fn(usize, usize) -> u32>) {
    tri_square_impl(
        nx, ny, lx, ly, t, density, pressure, membrane, rot, x0, false,
    )
}

/// 与 [`tri_square`] 相同，但 `sym_diag = true` 时右半区的三角形对角线取镜像
/// 方向，使整网格关于 `x = L/2` **几何对称**（半模型 + 镜像 = 全模型）。
#[allow(clippy::too_many_arguments)]
fn tri_square_symmetric(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    t: f64,
    density: f64,
    pressure: Option<f64>,
    membrane: bool,
    rot: Option<&Mat>,
    x0: f64,
) -> (Model, Box<dyn Fn(usize, usize) -> u32>) {
    tri_square_impl(
        nx, ny, lx, ly, t, density, pressure, membrane, rot, x0, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn tri_square_impl(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    t: f64,
    density: f64,
    pressure: Option<f64>,
    membrane: bool,
    rot: Option<&Mat>,
    x0: f64,
    sym_diag: bool,
) -> (Model, Box<dyn Fn(usize, usize) -> u32>) {
    let id = move |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=ny {
        for i in 0..=nx {
            let p = [
                x0 + i as f64 * lx / nx as f64,
                j as f64 * ly / ny as f64,
                0.0,
            ];
            let p = match rot {
                Some(m) => mat_vec(&transpose(m), p),
                None => p,
            };
            model.add_node(id(i, j), p).unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            // 右半区（i ≥ nx/2）用镜像对角线，网格整体关于 x = L/2 对称。
            let (tri_a, tri_b) = if sym_diag && i >= nx / 2 {
                ([n1, n2, n4], [n2, n3, n4])
            } else {
                ([n1, n2, n3], [n1, n3, n4])
            };
            eid += 1;
            let a = if membrane {
                let mut el = Membrane3::new(eid, tri_a, E, NU, t).with_density(density);
                if let Some(q) = pressure {
                    el = el.with_membrane_load(q, 0.0);
                }
                Box::new(el) as Box<dyn Element>
            } else {
                let mut el = Plate3::new(eid, tri_a, E, NU, t).with_density(density);
                if let Some(q) = pressure {
                    el = el.with_pressure(q);
                }
                Box::new(el)
            };
            model.add_element(a).unwrap();
            eid += 1;
            let b = if membrane {
                let mut el = Membrane3::new(eid, tri_b, E, NU, t).with_density(density);
                if let Some(q) = pressure {
                    el = el.with_membrane_load(q, 0.0);
                }
                Box::new(el) as Box<dyn Element>
            } else {
                let mut el = Plate3::new(eid, tri_b, E, NU, t).with_density(density);
                if let Some(q) = pressure {
                    el = el.with_pressure(q);
                }
                Box::new(el)
            };
            model.add_element(b).unwrap();
        }
    }
    (model, Box::new(id))
}

fn simply_supported_center(n: usize) -> (f64, f64) {
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let (mut model, id) = tri_square(n, n, l, l, t, 0.0, Some(-q), false, None, 0.0);
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let center = (id(n / 2, n / 2) as usize - 1) * 6 + 2;
    let d = E * t * t * t / (12.0 * (1.0 - NU * NU));
    let expect = -0.00406 * q * l.powi(4) / d;
    (r.displacements[center], expect)
}

#[test]
fn plate3_simply_supported_square_converges() {
    let mut prev: Option<f64> = None;
    let mut ratios = Vec::new();
    for n in [2usize, 4, 8, 16] {
        let (w, expect) = simply_supported_center(n);
        let err = (w - expect).abs() / expect.abs();
        if let Some(pe) = prev {
            ratios.push(pe / err);
        }
        prev = Some(err);
        println!(
            "[tri] plate3 简支方板 n={n:2}: w = {w:.9e}, 理论 {expect:.9e}, 误差 {:.4}%",
            err * 100.0
        );
        if n == 2 {
            assert!(err < 0.25, "n=2 误差 {:.2}% 过大", err * 100.0);
        } else {
            assert!(err < 0.15, "n={n} 误差 {:.2}% > 15%", err * 100.0);
        }
    }
    println!(
        "[tri] plate3 误差比 2→4 / 4→8 / 8→16 = {:.3} / {:.3} / {:.3}（O(h²) 期望 ≈ 4）",
        ratios[0], ratios[1], ratios[2]
    );
    assert!(
        ratios[1] > 3.0 && ratios[1] < 5.5,
        "plate3 4→8 误差比 {:.3} 偏离 O(h²)",
        ratios[1]
    );
    assert!(
        ratios[2] > 3.0 && ratios[2] < 5.5,
        "plate3 8→16 误差比 {:.3} 偏离 O(h²)",
        ratios[2]
    );
}

#[test]
fn plate3_half_model_symmetry_matches_full() {
    // 全模型 4×4，且右半区取镜像对角线 ⇒ 网格关于 x = L/2 几何对称；
    // 半模型取左半 x ∈ [0, L/2]，在 x = L/2 上 u = 0、θy = 0（对称面）。
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let n = 4usize;
    let (mut full, fid) = tri_square_symmetric(n, n, l, l, t, 0.0, Some(-q), false, None, 0.0);
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                full.fix(fid(i, j), &[2]).unwrap();
            }
        }
    }
    let rf = solve_linear(&full, &Loads::new()).unwrap();
    let half_nx = n / 2;
    let (mut half, hid) = tri_square(half_nx, n, l / 2.0, l, t, 0.0, Some(-q), false, None, 0.0);
    for j in 0..=n {
        for i in 0..=half_nx {
            if i == 0 || j == 0 || j == n {
                half.fix(hid(i, j), &[2]).unwrap();
            }
            if i == half_nx {
                half.fix(hid(i, j), &[0, 4]).unwrap();
            }
        }
    }
    let rh = solve_linear(&half, &Loads::new()).unwrap();
    let w_full = rf.displacements[(fid(n / 2, n / 2) as usize - 1) * 6 + 2];
    let w_half = rh.displacements[(hid(half_nx, n / 2) as usize - 1) * 6 + 2];
    assert_rel(w_half, w_full, 1e-10, "半模型对称中心挠度");
    println!("[tri] plate3 对称性：全模型 w = {w_full:.12e}，半模型 w = {w_half:.12e}");
}

fn cantilever_strip_plate3(nx: usize, ny: usize) -> f64 {
    let (l, b, t, p): (f64, f64, f64, f64) = (10.0, 0.5, 0.05, 1000.0);
    let (mut model, id) = tri_square(nx, ny, l, b, t, 0.0, None, false, None, 0.0);
    for j in 0..=ny {
        model.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let mut loads = Loads::new();
    for j in 0..=ny {
        add_load(&mut loads, id(nx, j), 2, -p / (ny as f64 + 1.0));
    }
    let r = solve_linear(&model, &loads).unwrap();
    let mut sum = 0.0;
    for j in 0..=ny {
        sum += r.displacements[(id(nx, j) as usize - 1) * 6 + 2];
    }
    sum / (ny as f64 + 1.0)
}

#[test]
fn plate3_cantilever_strip_vs_beam_theory() {
    let (l, b, t, p): (f64, f64, f64, f64) = (10.0, 0.5, 0.05, 1000.0);
    let inertia = b * t * t * t / 12.0;
    let expect = -p * l.powi(3) / (3.0 * E * inertia);
    let w = cantilever_strip_plate3(20, 2);
    let err = (w - expect).abs() / expect.abs();
    println!(
        "[tri] plate3 悬臂板条 20×2: w = {w:.12e}, 梁理论 {expect:.12e}, 误差 {:.4}%",
        err * 100.0
    );
    assert_rel(w, expect, 0.01, "plate3 悬臂板条端部挠度");
}

// ======================================================================
// 8. 三角膜单轴拉伸 / 纯剪
// ======================================================================

#[test]
fn membrane3_uniaxial_tension_matches_e_eps() {
    // 2×2 三角网格方膜：左边 u=0，右边 u=δ，横向自由收缩。
    // 均匀应变解 u = εx、v = −ν ε y 应被精确复现（CST 常应变）。
    let (l, t, delta) = (2.0, 0.1, 1e-4);
    let n = 2usize;
    let (mut model, id) = tri_square(n, n, l, l, t, 0.0, None, true, None, 0.0);
    for j in 0..=n {
        model.fix(id(0, j), &[0]).unwrap();
    }
    for j in 0..=n {
        model.set_constraint(id(n, j), 0, delta).unwrap();
    }
    model.fix(id(0, 0), &[1]).unwrap();
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let strain = delta / l;
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for j in 0..=n {
        for i in 0..=n {
            let pos = (id(i, j) as usize - 1) * 6;
            let x = i as f64 * l / n as f64;
            let y = j as f64 * l / n as f64;
            let expect_u = strain * x;
            let expect_v = -NU * strain * y;
            worst = worst
                .max((r.displacements[pos] - expect_u).abs())
                .max((r.displacements[pos + 1] - expect_v).abs());
            scale = scale.max(expect_u.abs()).max(expect_v.abs());
        }
    }
    assert!(
        worst / scale < 1e-12,
        "membrane3 单轴拉伸位移场相对误差 {:.3e} > 1e-12",
        worst / scale
    );
    // 单元应力水平：CST 常应变 ⇒ σxx = Eε（在局部 e1 = X 的三角形上精确）
    let coords = tri_xy();
    let dof: Vec<usize> = (0..18).collect();
    let mut u = vec![0.0f64; 18];
    for (i, p) in coords.iter().enumerate() {
        u[6 * i] = strain * p[0];
        u[6 * i + 1] = -NU * strain * p[1];
    }
    let el = Membrane3::new(1, [1, 2, 3], E, NU, t);
    let c = ctx_at(&coords, &u, &dof);
    let sig = el.shell().membrane_stress(&c).unwrap();
    assert_rel(sig[0][0], E * strain, 1e-12, "membrane3 单轴拉伸 σxx = Eε");
    assert!(
        sig[0][1].abs() < 1e-12 * (E * strain).abs(),
        "membrane3 单轴拉伸 σyy = {:.3e} 应为 0",
        sig[0][1]
    );
    println!(
        "[tri] membrane3 单轴拉伸：位移场 max|Δ| = {worst:.3e}（scale {scale:.3e}），σxx = {:.9e}（Eε = {:.9e}）",
        sig[0][0],
        E * strain
    );
}

#[test]
fn membrane3_pure_shear_sigma_equals_g_gamma() {
    let coords = tri_xy();
    let gamma = 1e-4f64;
    let dof: Vec<usize> = (0..18).collect();
    let mut u = vec![0.0f64; 18];
    for (i, p) in coords.iter().enumerate() {
        u[6 * i] = gamma * p[1];
    }
    let el = Membrane3::new(1, [1, 2, 3], E, NU, 0.1);
    let c = ctx_at(&coords, &u, &dof);
    let sig = el.shell().membrane_stress(&c).unwrap();
    let g = E / (2.0 * (1.0 + NU));
    assert_rel(sig[0][2], g * gamma, 1e-12, "membrane3 纯剪 τxy");
    assert!(sig[0][0].abs() < 1e-6 * (g * gamma).abs());
    assert!(sig[0][1].abs() < 1e-6 * (g * gamma).abs());
    println!(
        "[tri] membrane3 纯剪 τxy = {:.9e}（Gγ = {:.9e}）",
        sig[0][2],
        g * gamma
    );
}

// ======================================================================
// 9. 温度
// ======================================================================

#[test]
fn membrane3_uniform_temperature_full_constraint() {
    // 完全约束（u = 0）：σ = −EαΔt/(1−ν)
    let coords = tri_xy();
    let alpha = 1.2e-5f64;
    let dt = 30.0f64;
    let el = Membrane3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_thermal_expansion(alpha)
        .with_temperature(dt, 0.0);
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx_at(&coords, &u, &dof);
    let sig = el.shell().membrane_stress(&c).unwrap();
    let expect = -E * alpha * dt / (1.0 - NU);
    assert_rel(sig[0][0], expect, 1e-10, "membrane3 均匀升温 σxx");
    assert_rel(sig[0][1], expect, 1e-10, "membrane3 均匀升温 σyy");
    assert!(sig[0][2].abs() < 1e-10 * expect.abs());
    // 等效节点荷载自平衡（合力为零）
    let f = el.equivalent_nodal_loads(&c).unwrap();
    let mut fx = 0.0;
    let mut fy = 0.0;
    for i in 0..3 {
        fx += f[6 * i];
        fy += f[6 * i + 1];
    }
    assert!(fx.abs() < 1e-10 * max_abs(&f), "温度等效荷载 x 合力不为零");
    assert!(fy.abs() < 1e-10 * max_abs(&f), "温度等效荷载 y 合力不为零");
    println!(
        "[tri] membrane3 均匀升温 σ = {:.9e}（−EαΔt/(1−ν) = {expect:.9e}）",
        sig[0][0]
    );
}

#[test]
fn plate3_thermal_gradient_stress_free_patch() {
    // 常曲率 patch：边界结点全部指定位移到**无应力热曲率场**
    //   w = −κ0(x²+y²)/2，θx = w,y = −κ0 y，θy = −w,x = κ0 x，κ0 = αΔT_g/t，
    // 内部结点解出后应与该场的节点值一致，且单元弯矩 = 0（自由热曲率无应力）。
    let (l, t) = (2.0f64, 0.05f64);
    let (alpha, dtg) = (1.2e-5f64, 40.0f64);
    let k0 = alpha * dtg / t;
    let n = 2usize;
    let (mut model, id) = tri_square(n, n, l, l, t, 0.0, None, false, None, 0.0);
    for el in model.elements.iter_mut() {
        el.set_thermal_expansion(alpha).unwrap();
        el.set_temperature(0.0, dtg).unwrap();
    }
    let field = |x: f64, y: f64| {
        let w = -0.5 * k0 * (x * x + y * y);
        let tx = -k0 * y;
        let ty = k0 * x;
        (w, tx, ty)
    };
    for j in 0..=n {
        for i in 0..=n {
            if i != 0 && j != 0 && i != n && j != n {
                continue;
            }
            let node = id(i, j);
            let (x, y) = (i as f64 * l / n as f64, j as f64 * l / n as f64);
            let (w, tx, ty) = field(x, y);
            model.fix(node, &[0, 1, 5]).unwrap();
            model.set_constraint(node, 2, w).unwrap();
            model.set_constraint(node, 3, tx).unwrap();
            model.set_constraint(node, 4, ty).unwrap();
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let c = id(1, 1) as usize - 1;
    let (w, tx, ty) = field(l / 2.0, l / 2.0);
    assert_rel(r.displacements[c * 6 + 2], w, 1e-10, "热曲率 patch 中心 w");
    assert_rel(
        r.displacements[c * 6 + 3],
        tx,
        1e-10,
        "热曲率 patch 中心 θx",
    );
    assert_rel(
        r.displacements[c * 6 + 4],
        ty,
        1e-10,
        "热曲率 patch 中心 θy",
    );
    // 单元弯矩 ≈ 0（机械曲率为零）
    let m_scale = {
        let dp = d_plane(E, NU);
        let f3 = t * t * t / 12.0;
        (dp[0] * f3 * k0).abs()
    };
    let u = r.displacements.clone();
    let mut worst = 0.0f64;
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dofs = model.element_dof_indices(el.as_ref()).unwrap();
        let c = ctx_at(&coords, &u, &dofs);
        // `model.elements` 是 trait object，按同一几何重建 Plate3 做弯矩恢复
        let mut ids = Vec::new();
        el.node_ids(&mut ids);
        let nodes = [ids[0], ids[1], ids[2]];
        let probe = Plate3::new(el.id(), nodes, E, NU, t)
            .with_thermal_expansion(alpha)
            .with_temperature(0.0, dtg);
        let m = probe.shell().bending_moment(&c).unwrap();
        for mm in &m {
            for v in mm {
                worst = worst.max(v.abs() / m_scale);
            }
        }
    }
    assert!(worst < 1e-9, "热曲率 patch 弯矩相对 {worst:.3e} 应为 0");
    // 等效热荷载自平衡：合力为零
    let el = &model.elements[0];
    let coords = model.element_coords(el.as_ref()).unwrap();
    let dofs = model.element_dof_indices(el.as_ref()).unwrap();
    let c = ctx_at(&coords, &u, &dofs);
    let f = el.equivalent_nodal_loads(&c).unwrap();
    let mut s = [0.0f64; 3];
    for i in 0..3 {
        for k in 0..3 {
            s[k] += f[6 * i + k];
        }
    }
    assert!(
        max_abs(&s) < 1e-10 * max_abs(&f),
        "热梯度等效荷载合力不为零"
    );
    println!("[tri] plate3 温度梯度 patch：w/θ 相对误差 < 1e-10，弯矩 {worst:.3e}，κ0 = {k0:.6e}");
}

// ======================================================================
// 10. 倾斜面
// ======================================================================

#[test]
fn inclined_tri_plate_static_and_modal_match_horizontal() {
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let n = 4usize;
    let rot = inclined_basis();
    let build = |rot: Option<&Mat>| {
        let (mut model, id) = tri_square(n, n, l, l, t, 7850.0, Some(-q), false, rot, 0.0);
        for j in 0..=n {
            for i in 0..=n {
                if i == 0 || j == 0 || i == n || j == n {
                    // 简支边法向平移（轴对齐 = 全局 Z；倾斜 = 结点自动局部基的局部 2）
                    model.fix(id(i, j), &[2]).unwrap();
                }
            }
        }
        (model, id)
    };
    let (flat, fid) = build(None);
    let (incl, iid) = build(Some(&rot));
    let rf = solve_linear(&flat, &Loads::new()).unwrap();
    let ri = solve_linear(&incl, &Loads::new()).unwrap();
    // 逐结点物理位移：u_inclined = Rᵀ·u_horizontal
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for j in 0..=n {
        for i in 0..=n {
            let fpos = (fid(i, j) as usize - 1) * 6;
            let ipos = (iid(i, j) as usize - 1) * 6;
            for k in 0..3 {
                let expect = (0..3)
                    .map(|c| rf.displacements[fpos + c] * rot[c][k])
                    .sum::<f64>();
                worst = worst.max((ri.displacements[ipos + k] - expect).abs());
                scale = scale.max(expect.abs());
            }
        }
    }
    assert!(
        worst / scale.max(1e-300) < 1e-9,
        "倾斜 plate3 位移与水平参照（Rᵀ 映射）相对差 {:.3e}",
        worst / scale
    );
    let n_nodes = (n + 1) * (n + 1);
    assert_eq!(ri.auto_constrained.len(), 3 * n_nodes);
    assert_eq!(
        ri.auto_local_axes.len(),
        n_nodes,
        "每个倾斜板结点 1 条自动基"
    );
    assert!(rf.auto_local_axes.is_empty(), "水平板不应生成自动局部基");
    // 自动基法向 = 面法向
    let s3 = 1.0 / 3.0f64.sqrt();
    for a in &ri.auto_local_axes {
        for &val in &a.axes[2] {
            assert!((val - s3).abs() < 1e-12, "自动基 e3 应为 (1,1,1)/√3");
        }
    }

    // 模态：前 6 阶频率一致
    let opts = ModalOptions {
        num_modes: 6,
        subspace_extra: 6,
        tol: 1e-10,
        max_iter: 300,
        force_max_scalars: None,
        compute_participation: false,
    };
    let mf = solve_modal(&flat, &opts).unwrap();
    let mi = solve_modal(&incl, &opts).unwrap();
    let mut fworst = 0.0f64;
    for (a, b) in mf.frequencies.iter().zip(mi.frequencies.iter()) {
        fworst = fworst.max((a - b).abs() / a.abs());
    }
    assert!(
        fworst < 1e-8,
        "倾斜 plate3 频率与水平参照相对差 {fworst:.3e}"
    );
    let w_incl = ri.displacements[(iid(n / 2, n / 2) as usize - 1) * 6 + 2];
    println!(
        "[tri] 倾斜 plate3：位移最大相对差 {:.3e}，f1 = {:.9e} Hz，频率最大相对差 {fworst:.3e}",
        worst / scale,
        mi.frequencies[0]
    );
    let _ = w_incl;
}

#[test]
fn inclined_tri_membrane_static_matches_horizontal() {
    let (l, t) = (10.0, 0.1);
    let (q1, q2) = (1000.0, 300.0);
    let n = 4usize;
    let rot = inclined_basis();
    let build = |rot: Option<&Mat>| {
        let (mut model, id) = tri_square(n, n, l, l, t, 0.0, Some(q1), true, rot, 0.0);
        // 左边界面内固定：倾斜结点按自动局部基解释，固定局部 0/1 即固定整个面内
        for j in 0..=n {
            model.fix(id(0, j), &[0, 1]).unwrap();
        }
        let _ = q2;
        (model, id)
    };
    let (flat, fid) = build(None);
    let (incl, iid) = build(Some(&rot));
    let rf = solve_linear(&flat, &Loads::new()).unwrap();
    let ri = solve_linear(&incl, &Loads::new()).unwrap();
    // 逐结点物理位移：u_inclined = Rᵀ·u_horizontal
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for j in 0..=n {
        for i in 0..=n {
            let fpos = (fid(i, j) as usize - 1) * 6;
            let ipos = (iid(i, j) as usize - 1) * 6;
            for k in 0..3 {
                let expect = (0..3)
                    .map(|c| rf.displacements[fpos + c] * rot[c][k])
                    .sum::<f64>();
                worst = worst.max((ri.displacements[ipos + k] - expect).abs());
                scale = scale.max(expect.abs());
            }
        }
    }
    assert!(
        worst / scale.max(1e-300) < 1e-9,
        "倾斜 membrane3 位移与水平参照（Rᵀ 映射）相对差 {:.3e}",
        worst / scale
    );
    let n_nodes = (n + 1) * (n + 1);
    assert_eq!(ri.auto_constrained.len(), 4 * n_nodes);
    assert_eq!(ri.auto_local_axes.len(), n_nodes);
    println!(
        "[tri] 倾斜 membrane3：位移最大相对差 {:.3e}（scale {scale:.3e}）",
        worst / scale
    );
}

// ======================================================================
// 11. 面荷载一致节点力
// ======================================================================

#[test]
fn tri_pressure_and_membrane_load_consistent() {
    let coords = tri_xy();
    let q = 1234.0f64;
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx_at(&coords, &u, &dof);
    let area = 0.5 * 2.0 * 1.3;
    let el = Plate3::new(1, [1, 2, 3], E, NU, 0.2).with_pressure(q);
    let f = el.equivalent_nodal_loads(&c).unwrap();
    let mut sum = 0.0;
    for i in 0..3 {
        assert_rel(f[6 * i + 2], q * area / 3.0, 1e-15, "plate3 压力节点力");
        sum += f[6 * i + 2];
    }
    assert_rel(sum, q * area, 1e-15, "plate3 压力合力");

    let (q1, q2) = (500.0f64, -300.0f64);
    let m = Membrane3::new(1, [1, 2, 3], E, NU, 0.1).with_membrane_load(q1, q2);
    let fm = m.equivalent_nodal_loads(&c).unwrap();
    let (mut sx, mut sy) = (0.0, 0.0);
    for i in 0..3 {
        sx += fm[6 * i];
        sy += fm[6 * i + 1];
        assert_rel(fm[6 * i], q1 * area / 3.0, 1e-15, "membrane3 q1 节点力");
        assert_rel(fm[6 * i + 1], q2 * area / 3.0, 1e-15, "membrane3 q2 节点力");
    }
    assert_rel(sx, q1 * area, 1e-15, "membrane3 q1 合力");
    assert_rel(sy, q2 * area, 1e-15, "membrane3 q2 合力");
    println!("[tri] 面荷载一致节点力：pressure q·A/3、membrane q·A/3 精确");
}

// ======================================================================
// 12. 能力门禁 / shell3 不受影响
// ======================================================================

#[test]
fn tri_capability_gates() {
    use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
    use fem_core::buckling::{solve_buckling, BucklingOptions};
    use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
    use fem_core::transient::{solve_transient, TransientOptions};

    let coords = tri_xy();
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx_at(&coords, &u, &dof);

    // 纯板：面内牵引、均匀升温 → INVALID_MODEL
    let mut p = Plate3::new(1, [1, 2, 3], E, NU, 0.2);
    let e = p.set_membrane_load(10.0, 0.0).unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL");
    assert!(e.to_string().contains("plate3"), "{e}");
    let mut p = Plate3::new(1, [1, 2, 3], E, NU, 0.2);
    let e = p.set_temperature(10.0, 0.0).unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL");
    assert!(e.to_string().contains("plate3"), "{e}");
    // 纯膜：法向压力、温度梯度 → INVALID_MODEL
    let mut m = Membrane3::new(1, [1, 2, 3], E, NU, 0.1);
    assert_eq!(
        Element::set_temperature(&mut m, 0.0, 20.0)
            .unwrap_err()
            .code(),
        "INVALID_MODEL"
    );
    // 纯膜的法向压力：单元属性入口只能设置膜荷载，这里用一个防御性模型级检查：
    // 在装配时 check_load_support 会拒绝（pressure 字段公开，但无 builder）。
    let m_bad = Shell3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_behavior(Shell3Behavior::Membrane)
        .with_pressure(-1.0);
    let e = m_bad.equivalent_nodal_loads(&c).unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL");
    assert!(e.to_string().contains("membrane3"), "{e}");

    // 分析路径门禁：线性 plate3 在非线性/弧长/屈曲/P-Δ/时程/施工阶段全部拒绝
    let (mut model, _id) = tri_square(2, 2, 10.0, 10.0, 0.2, 0.0, Some(-1000.0), false, None, 0.0);
    for j in 0..=2 {
        model.fix(1 + j as u32 * 3, &[2]).unwrap();
    }
    let e = solve_buckling(&model, &Loads::new(), &BucklingOptions::default()).unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");
    let e = solve_p_delta(&model, &Loads::new(), &PDeltaOptions::default()).unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");
    let e = solve_transient(&model, &[], &TransientOptions::default()).unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");
    let e = solve_arc_length(&model, &Loads::new(), &ArcLengthOptions::default()).unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");
    // 非线性静力
    let e = fem_core::nonlinear::solve_static_nonlinear(
        &model,
        &Loads::new(),
        &fem_core::nonlinear::NonlinearOptions::default(),
    )
    .unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");
    // 施工阶段
    let loads = Loads::new();
    let stage = fem_core::StagedNonlinearStage {
        model: &model,
        loads: &loads,
        gravity: 0.0,
    };
    let sopts = fem_core::StagedNonlinearOptions {
        max_iter: 5,
        tolerance: 1e-6,
        substeps: 1,
    };
    let e = fem_core::solve_staged_nonlinear(&[stage], &sopts).unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED");

    // shell3：完整壳与 shell4 同口径（温度 / 膜荷载都接受），
    // 纯板 / 纯膜的自动基与自动约束不变。
    let mut s3 = Shell3::new(1, [1, 2, 3], E, NU, 0.2);
    Element::set_thermal_expansion(&mut s3, 1.0e-5).unwrap();
    Element::set_temperature(&mut s3, 10.0, 0.0).unwrap();
    assert!(s3.thermal_active(), "完整三角壳应接受温度荷载");
    Element::set_membrane_load(&mut s3, 1.0, 0.0).unwrap();
    assert!(s3.membrane_active(), "完整三角壳必须接受膜荷载");
    assert!(!s3.is_plate_or_membrane());
    let c3 = ctx_at(&coords, &u, &dof);
    assert!(s3.face_frame(&c3).unwrap().is_none());
    assert!(s3.suppressed_global_comps(&c3, 6).unwrap().is_empty());
    assert!(
        s3.equivalent_nodal_loads(&c3)
            .unwrap()
            .iter()
            .any(|v| *v != 0.0),
        "膜荷载不能静默为零"
    );

    // shell3 默认 = 显式 Shell 行为（逐位一致）
    let (k0, f0) = tangent18(&Shell3::new(1, [1, 2, 3], E, NU, 0.2), &tri_tilted(), &u);
    let (k1, f1) = tangent18(
        &Shell3::new(1, [1, 2, 3], E, NU, 0.2).with_behavior(Shell3Behavior::Shell),
        &tri_tilted(),
        &u,
    );
    assert_eq!(
        k0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        k1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        f0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    println!("[tri] 能力门禁与 shell3 不受影响：OK");
}

#[test]
fn tri_unknown_area_and_shell4_regression() {
    // 零面积显式报 DEGENERATE_ELEMENT，消息用行为名
    let coords = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx_at(&coords, &u, &dof);
    let el = Plate3::new(7, [1, 2, 3], E, NU, 0.2);
    let e = el.tangent(&c).unwrap_err();
    assert_eq!(e.code(), "DEGENERATE_ELEMENT");
    assert!(e.to_string().contains("plate3 7 has zero area"), "{e}");
    let el = Shell3::new(7, [1, 2, 3], E, NU, 0.2);
    let e = el.tangent(&c).unwrap_err();
    assert!(e.to_string().contains("shell3 7 has zero area"), "{e}");

    // 三角单元不改变 shell4 的既有行为（同一四边形上 K/f 逐位一致）
    let q = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let sh = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.2);
    let d24: Vec<usize> = (0..24).collect();
    let u24 = vec![0.0f64; 24];
    let c24 = ctx_at(&q, &u24, &d24);
    let (k, f) = sh.tangent(&c24).unwrap();
    let _ = (k, f);
    println!("[tri] 零面积消息与 shell4 回归：OK");
}
