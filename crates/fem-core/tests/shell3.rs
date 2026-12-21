//! Shell3（CST 膜 + DKT 弯 + 钻孔）验证矩阵（ADR-0025）。
//!
//! 8 条 ADR 判据 + 3 条附加：
//!
//! | # | 测试 | 判据 |
//! |---|---|---|
//! | 1 | 刚体运动 6 模态（`drilling_factor=0`） | 相对内力 < 1e-12 |
//! | 2 | CST patch（常应变） | 应力/能量与常应变场一致，< 1e-10 |
//! | 3 | DKT patch（常曲率） | 弯矩常数，< 1e-10 |
//! | 4 | 简支方板均布 q | n>=4 误差 < 15%，加密误差比 ≈ 4（O(h²)） |
//! | 5 | 悬臂板条端部集中力 | 与 `PL³/3EI` 差 < 1% |
//! | 6 | 与 Shell4 同规模对比 | 中心挠度差 < 5% |
//! | 7 | 节点反序（法向反号） | 物理刚度相对差 ~1e-16；方板 w 相同 |
//! | 8 | 零面积三角 | 显式 `has zero area` |
//! | 9 | 钻孔人工项量级 | 差值 = `drilling_factor × max对角元` |
//! | 10 | Shell3/Shell4 混用（64 三角 + 32 四边形） | w 与纯三角同量级；`ΣRz = q·A` |
//! | 11 | 局部系白盒 | e1 沿 1→2、e3 法向、e2=e3×e1、右手正交 |

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3::Shell3Behavior;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;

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

/// `Loads` 是 `HashMap`，`insert` 会覆盖；分布荷载必须逐项累加。
fn add_load(loads: &mut Loads, node: u32, comp: usize, v: f64) {
    *loads.entry((node, comp)).or_insert(0.0) += v;
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dof: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dof,
    }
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

/// 把全局应变（工程剪应变）转到局部基 `(e1,e2)`：`ε_local = R ε Rᵀ`。
fn strain_to_local(e1: [f64; 3], e2: [f64; 3], g: [f64; 3]) -> [f64; 3] {
    // R 的行 = 局部基在全局中的分量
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

// ---------------------------------------------------------------------------
// 1. 刚体运动 6 模态
// ---------------------------------------------------------------------------

#[test]
fn rigid_body_six_modes_have_zero_force() {
    // 倾斜三角形：局部系不是全局恒等，能顺带验证 R 的正交变换
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.3, 1.4, 0.5]];
    let dof_index: Vec<usize> = (0..18).collect();
    let zeros = vec![0.0f64; 18];
    let el = Shell3::new(1, [1, 2, 3], E, NU, 0.1).with_drilling_factor(0.0);
    let c0 = ctx(&coords, &zeros, &dof_index);
    let (k, _) = el.tangent(&c0).unwrap();
    let kmax = max_abs(&k);

    let phi = 1e-4;
    // 6 个刚体模态：(位移, 转角) 在全局分量下
    let mut modes: Vec<Vec<f64>> = Vec::new();
    // 3 个平动
    for dir in 0..3 {
        let t = phi;
        let mut u = vec![0.0f64; 18];
        for i in 0..3 {
            u[6 * i + dir] = t;
        }
        modes.push(u);
    }
    // 3 个转动：u = φ × (p_i − p_0)，θ = φ
    for dir in 0..3 {
        let mut phi_v = [0.0f64; 3];
        phi_v[dir] = phi;
        let mut u = vec![0.0f64; 18];
        for i in 0..3 {
            let r = sub(coords[i], coords[0]);
            let d = cross(phi_v, r);
            for c in 0..3 {
                u[6 * i + c] = d[c];
                u[6 * i + 3 + c] = phi_v[c];
            }
        }
        modes.push(u);
    }

    let mut worst = 0.0f64;
    for (mi, u) in modes.iter().enumerate() {
        let c = ctx(&coords, u, &dof_index);
        let (_, f) = el.tangent(&c).unwrap();
        let rel = max_abs(&f) / (kmax * max_abs(u));
        worst = worst.max(rel);
        assert!(
            rel < 1e-12,
            "刚体模态 {mi} 出现相对内力 {rel:.3e}（绝对 {:.3e}）",
            max_abs(&f)
        );
    }
    println!("[Shell3] 刚体 6 模态最大相对内力 = {worst:.3e}");
}

// ---------------------------------------------------------------------------
// 2. CST patch test
// ---------------------------------------------------------------------------

#[test]
fn cst_patch_constant_strain_exact() {
    // 2 个三角形组成的平行四边形 patch（节点 1-4）
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.6, 1.5, 0.0],
        [0.6, 1.5, 0.0],
    ];
    // 全局线性场：u = a0 + a1 x + a2 y，v = b0 + b1 x + b2 y
    let (a0, a1, a2) = (0.1, 2e-4, -5e-4);
    let (b0, b1, b2) = (-0.2, 3e-4, 7e-4);
    let global_eps = [a1, b2, a2 + b1];
    let sig_expect_global = mat3_vec(&d_plane(E, NU), &global_eps);

    let elems = [[1u32, 2, 3], [1, 3, 4]];
    let mut worst = 0.0f64;
    for (eid, nodes) in elems.iter().enumerate() {
        let el = Shell3::new(eid as u32 + 1, *nodes, E, NU, 0.1);
        // 该单元自己的坐标
        let local_coords: Vec<[f64; 3]> = nodes.iter().map(|&n| coords[(n - 1) as usize]).collect();
        let dof: Vec<usize> = (0..18).collect();
        let mut u = vec![0.0f64; 18];
        let mut global_u = Vec::new();
        for p in &local_coords {
            global_u.push([a0 + a1 * p[0] + a2 * p[1], b0 + b1 * p[0] + b2 * p[1], 0.0]);
        }
        for i in 0..3 {
            u[6 * i] = global_u[i][0];
            u[6 * i + 1] = global_u[i][1];
        }
        let c = ctx(&local_coords, &u, &dof);
        let (_, r) = el.local_frame(&c).unwrap();
        let eps_local = strain_to_local(r[0], r[1], global_eps);
        let sig_expect = mat3_vec(&d_plane(E, NU), &eps_local);
        let sig = el.membrane_stress(&c).unwrap();
        assert_eq!(sig.len(), 1);
        for comp in 0..3 {
            let err = (sig[0][comp] - sig_expect[comp]).abs()
                / sig_expect[comp]
                    .abs()
                    .max(sig_expect_global[comp].abs())
                    .max(1e-300);
            worst = worst.max(err);
            assert!(
                err < 1e-10,
                "CST patch 单元 {eid} 分量 {comp}: σ={:.12e} 期望 {:.12e} 误差 {err:.3e}",
                sig[0][comp],
                sig_expect[comp]
            );
        }
        // 常应变 ⇒ 能量 = ½·V·εᵀDε（V = A·t）
        let k = el.tangent(&c).unwrap().0;
        let mut uku = 0.0f64;
        for i in 0..18 {
            for j in 0..18 {
                uku += u[i] * k[i * 18 + j] * u[j];
            }
        }
        let energy = 0.5 * uku;
        let v = el.volume(&c);
        let mut e_de = 0.0f64;
        for i in 0..3 {
            e_de += global_eps[i] * sig_expect_global[i];
        }
        let expect_energy = 0.5 * v * e_de;
        let rel = (energy - expect_energy).abs() / expect_energy.abs().max(1e-300);
        worst = rel.max(worst);
        assert!(
            rel < 1e-10,
            "CST patch 能量：{energy:.12e} 期望 {expect_energy:.12e} 相对 {rel:.3e}"
        );
    }
    println!("[Shell3] CST patch 最大相对误差 = {worst:.3e}");
}

// ---------------------------------------------------------------------------
// 3. DKT patch test
// ---------------------------------------------------------------------------

#[test]
fn dkt_patch_constant_curvature_exact() {
    // 正方形 patch 由 4 个三角形组成（中心节点 5）
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let (kx, ky, kxy) = (2e-4, -1e-4, 3e-4);
    // w = −½(κx x² + κy y² + κxy x y)，θx = w,y，θy = −w,x
    let field = |p: [f64; 3]| {
        let (x, y) = (p[0], p[1]);
        let w = -0.5 * (kx * x * x + ky * y * y + kxy * x * y);
        let tx = -ky * y - 0.5 * kxy * x;
        let ty = kx * x + 0.5 * kxy * y;
        [w, tx, ty]
    };
    let t = 0.2;
    let db = {
        let dp = d_plane(E, NU);
        let f3 = t * t * t / 12.0;
        [
            dp[0] * f3,
            dp[1] * f3,
            0.0,
            dp[3] * f3,
            dp[4] * f3,
            0.0,
            0.0,
            0.0,
            dp[8] * f3,
        ]
    };
    let global_k = [kx, ky, kxy];
    let elems = [[1u32, 2, 5], [2, 3, 5], [3, 4, 5], [4, 1, 5]];
    let mut worst = 0.0f64;
    for (eid, nodes) in elems.iter().enumerate() {
        let el = Shell3::new(eid as u32 + 1, *nodes, E, NU, t);
        let local_coords: Vec<[f64; 3]> = nodes.iter().map(|&n| coords[(n - 1) as usize]).collect();
        let dof: Vec<usize> = (0..18).collect();
        let mut u = vec![0.0f64; 18];
        for i in 0..3 {
            let f = field(local_coords[i]);
            u[6 * i + 2] = f[0];
            u[6 * i + 3] = f[1];
            u[6 * i + 4] = f[2];
        }
        let c = ctx(&local_coords, &u, &dof);
        let (_, r) = el.local_frame(&c).unwrap();
        let k_local = strain_to_local(r[0], r[1], global_k);
        let m_expect = mat3_vec(&db, &k_local);
        let m = el.bending_moment(&c).unwrap();
        assert_eq!(m.len(), 3);
        for (q, mm) in m.iter().enumerate() {
            for comp in 0..3 {
                let err = (mm[comp] - m_expect[comp]).abs() / m_expect[comp].abs().max(1e-300);
                worst = worst.max(err);
                assert!(
                    err < 1e-10,
                    "DKT patch 单元 {eid} 积分点 {q} 分量 {comp}: M={:.12e} 期望 {:.12e} 误差 {err:.3e}",
                    mm[comp],
                    m_expect[comp]
                );
            }
        }
    }
    println!("[Shell3] DKT patch 最大相对误差 = {worst:.3e}");
}

// ---------------------------------------------------------------------------
// 4. 简支方板（主判据）
// ---------------------------------------------------------------------------

/// 用 n×n 三角网格建简支方板，均布荷载 q（一致节点力）下求中心挠度。
fn simply_supported_plate(n: usize) -> (f64, f64) {
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let h = l / n as f64;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * h, j as f64 * h, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    let mut loads = Loads::new();
    let cell_area = 0.5 * h * h;
    for j in 0..n {
        for i in 0..n {
            // 每个矩形拆成两个 CCW 三角形
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n2, n3], E, NU, t)))
                .unwrap();
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n3, n4], E, NU, t)))
                .unwrap();
            // 均布荷载的一致节点力（三角形：q·A/3，A = cell_area）
            for nd in [n1, n2, n3] {
                add_load(&mut loads, nd, 2, -q * cell_area / 3.0);
            }
            for nd in [n1, n3, n4] {
                add_load(&mut loads, nd, 2, -q * cell_area / 3.0);
            }
        }
    }
    // 四边简支：边界节点 w=0；面内刚体位移用两个角点约束
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    model.fix(id(n, 0), &[1]).unwrap();
    let r = solve_linear(&model, &loads).unwrap();
    let center = id(n / 2, n / 2) as usize - 1;
    let w = r.displacements[center * 6 + 2];
    let d = E * t * t * t / (12.0 * (1.0 - NU * NU));
    let expect = -0.00406 * q * l.powi(4) / d;
    (w, expect)
}

#[test]
fn simply_supported_square_plate_converges() {
    let mut prev_err: Option<f64> = None;
    let mut ratios = Vec::new();
    for n in [2usize, 4, 8, 16] {
        let (w, expect) = simply_supported_plate(n);
        let err = (w - expect).abs() / expect.abs();
        if let Some(pe) = prev_err {
            ratios.push(pe / err);
        }
        prev_err = Some(err);
        println!(
            "[Shell3] 简支方板 n={n:2}: w = {w:.9e}, 期望 {expect:.9e}, 误差 {:.4}%",
            err * 100.0
        );
        if n == 2 {
            assert!(err < 0.25, "n=2 误差 {:.2}% 过大", err * 100.0);
        } else {
            assert!(err < 0.15, "n={n} 误差 {:.2}% > 15%", err * 100.0);
        }
    }
    println!(
        "[Shell3] 误差比 n=2→4 / 4→8 / 8→16 = {:.3} / {:.3} / {:.3}（O(h²) 期望 ≈ 4）",
        ratios[0], ratios[1], ratios[2]
    );
    // 加密两次后误差比 ≈ 4（DKT 细网格 O(h²)）
    assert!(
        ratios[1] > 3.0 && ratios[1] < 5.5,
        "4→8 误差比 {:.3} 偏离 O(h²)",
        ratios[1]
    );
    assert!(
        ratios[2] > 3.0 && ratios[2] < 5.5,
        "8→16 误差比 {:.3} 偏离 O(h²)",
        ratios[2]
    );
}

// ---------------------------------------------------------------------------
// 5. 悬臂板条
// ---------------------------------------------------------------------------

/// 悬臂板条：L=10、b=0.5、t=0.05，端部集中力 P=1000（均分到端部节点）。
fn cantilever_strip(nx: usize, ny: usize) -> f64 {
    let (l, b, t, p): (f64, f64, f64, f64) = (10.0, 0.5, 0.05, 1000.0);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / nx as f64, j as f64 * b / ny as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n2, n3], E, NU, t)))
                .unwrap();
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n3, n4], E, NU, t)))
                .unwrap();
        }
    }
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
fn cantilever_plate_strip_within_one_percent() {
    let (l, b, t, p): (f64, f64, f64, f64) = (10.0, 0.5, 0.05, 1000.0);
    let inertia = b * t * t * t / 12.0;
    let expect = -p * l.powi(3) / (3.0 * E * inertia);
    // 20×2 网格（80 个三角形）；端部集中力 P 均分到 3 个端部节点
    let w = cantilever_strip(20, 2);
    let err = (w - expect).abs() / expect.abs();
    println!(
        "[Shell3] 悬臂板条 20×2: w = {w:.12e}, 梁理论 {expect:.12e}, 误差 {:.4}%",
        err * 100.0
    );
    assert_rel(w, expect, 0.01, "悬臂板条端部挠度");
}

// ---------------------------------------------------------------------------
// 6. 与 Shell4 对比
// ---------------------------------------------------------------------------

fn shell4_plate(n: usize) -> f64 {
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let h = l / n as f64;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * h, j as f64 * h, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    let mut loads = Loads::new();
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            model
                .add_element(Box::new(Shell4::new(
                    eid,
                    [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                    E,
                    NU,
                    t,
                )))
                .unwrap();
            let a = h * h;
            for nd in [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)] {
                add_load(&mut loads, nd, 2, -q * a / 4.0);
            }
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    model.fix(id(n, 0), &[1]).unwrap();
    let r = solve_linear(&model, &loads).unwrap();
    r.displacements[(id(n / 2, n / 2) as usize - 1) * 6 + 2]
}

#[test]
fn shell3_close_to_shell4_same_dof_scale() {
    let n = 8usize;
    let (w3, _) = simply_supported_plate(n);
    let w4 = shell4_plate(n);
    let rel = (w3 - w4).abs() / w4.abs();
    println!(
        "[Shell3] 对 Shell4（81 节点 / 486 DOF）：w3 = {w3:.9e}, w4 = {w4:.9e}, 差 {:.4}%",
        rel * 100.0
    );
    assert!(rel < 0.05, "与 Shell4 差 {:.2}% > 5%", rel * 100.0);
}

// ---------------------------------------------------------------------------
// 7. 节点反序（法向反号）
// ---------------------------------------------------------------------------

#[test]
fn reversed_node_order_gives_same_physics() {
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.5, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let zeros = vec![0.0f64; 18];

    let e1 = Shell3::new(1, [1, 2, 3], E, NU, 0.1).with_drilling_factor(0.0);
    let e2 = Shell3::new(1, [1, 3, 2], E, NU, 0.1).with_drilling_factor(0.0);
    // e2 的节点顺序 [1,3,2]：坐标按同样顺序给
    let rev = vec![coords[0], coords[2], coords[1]];
    let c1 = ctx(&coords, &zeros, &dof);
    let c2 = ctx(&rev, &zeros, &dof);
    let k1 = e1.tangent(&c1).unwrap().0;
    let k2 = e2.tangent(&c2).unwrap().0;
    // 把 k2 的节点块 [0,1,2]（= 原 1,3,2）重排成 [0,2,1]
    let perm = [0usize, 2, 1];
    let mut k2p = vec![0.0f64; 324];
    for a in 0..18 {
        for b in 0..18 {
            let na = a / 6;
            let nb = b / 6;
            let aa = perm[na] * 6 + a % 6;
            let bb = perm[nb] * 6 + b % 6;
            k2p[aa * 18 + bb] = k2[a * 18 + b];
        }
    }
    let kmax = max_abs(&k1);
    let mut diff = 0.0f64;
    for i in 0..324 {
        diff = diff.max((k1[i] - k2p[i]).abs());
    }
    let rel = diff / kmax;
    println!("[Shell3] 节点反序物理刚度相对差 = {rel:.3e}");
    assert!(rel < 1e-12, "反序刚度相对差 {rel:.3e}");
    // 法向确实反号
    let (_, r1) = e1.local_frame(&c1).unwrap();
    let (_, r2) = e2.local_frame(&c2).unwrap();
    assert!(dot(r1[2], r2[2]) < -0.999, "反序后法向未反号");

    // 方板 n=4 正/反序中心挠度相同
    let (w_fwd, _) = simply_supported_plate(4);
    let (w_rev, _) = simply_supported_plate_reversed(4);
    println!("[Shell3] 方板 n=4 正序 w = {w_fwd:.9e}, 反序 w = {w_rev:.9e}");
    assert_rel(w_rev, w_fwd, 1e-12, "方板正反序中心挠度");
}

/// 与 `simply_supported_plate` 同网格，但每个三角形节点顺序反转。
fn simply_supported_plate_reversed(n: usize) -> (f64, f64) {
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let h = l / n as f64;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * h, j as f64 * h, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    let mut loads = Loads::new();
    let cell_area = 0.5 * h * h;
    for j in 0..n {
        for i in 0..n {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n3, n2, n1], E, NU, t)))
                .unwrap();
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n4, n3, n1], E, NU, t)))
                .unwrap();
            for nd in [n1, n2, n3] {
                add_load(&mut loads, nd, 2, -q * cell_area / 3.0);
            }
            for nd in [n1, n3, n4] {
                add_load(&mut loads, nd, 2, -q * cell_area / 3.0);
            }
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    model.fix(id(n, 0), &[1]).unwrap();
    let r = solve_linear(&model, &loads).unwrap();
    let center = id(n / 2, n / 2) as usize - 1;
    let w = r.displacements[center * 6 + 2];
    let d = E * t * t * t / (12.0 * (1.0 - NU * NU));
    let expect = -0.00406 * q * l.powi(4) / d;
    (w, expect)
}

// ---------------------------------------------------------------------------
// 8. 零面积显式错误
// ---------------------------------------------------------------------------

#[test]
fn zero_area_triangle_is_explicit_error() {
    let coords = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let el = Shell3::new(7, [1, 2, 3], E, NU, 0.1);
    let c = ctx(&coords, &u, &dof);
    let err = el.tangent(&c).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("shell3 7 has zero area"),
        "错误文案不符：{msg}"
    );
    println!("[Shell3] 零面积错误：{msg}");
}

// ---------------------------------------------------------------------------
// 9. 钻孔人工项量级
// ---------------------------------------------------------------------------

#[test]
fn drilling_stiffness_is_factor_times_max_diagonal() {
    // 平放在 XY 平面的三角形：局部 = 全局，θz 对角可以逐位读出
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.5, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx(&coords, &u, &dof);
    let k0 = Shell3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_drilling_factor(0.0)
        .tangent(&c)
        .unwrap()
        .0;
    let factor = 1e-4;
    let k1 = Shell3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_drilling_factor(factor)
        .tangent(&c)
        .unwrap()
        .0;
    let mut scale = 0.0f64;
    for i in 0..18 {
        scale = scale.max(k0[i * 18 + i].abs());
    }
    let expect = factor * scale;
    let mut worst = 0.0f64;
    for i in 0..3 {
        let d = (k1[(6 * i + 5) * 18 + 6 * i + 5] - k0[(6 * i + 5) * 18 + 6 * i + 5]).abs();
        worst = worst.max((d - expect).abs() / expect);
    }
    println!(
        "[Shell3] 钻孔人工项：ΔKθz = {:.9e}, 期望 1e-4×maxdiag = {:.9e}, 相对差 {worst:.3e}",
        k1[5 * 18 + 5] - k0[5 * 18 + 5],
        expect
    );
    assert!(worst < 1e-12, "钻孔人工项量级不符，相对差 {worst:.3e}");
}

// ---------------------------------------------------------------------------
// 10. Shell3 / Shell4 混用
// ---------------------------------------------------------------------------

#[test]
fn mixed_triangle_quad_mesh_works() {
    let n = 8usize;
    let (l, t, q) = (10.0, 0.2, 1000.0);
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let h = l / n as f64;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * h, j as f64 * h, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    let mut loads = Loads::new();
    for j in 0..n {
        for i in 0..n {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            let a = h * h;
            if (i + j) % 2 == 0 {
                // 四边形
                eid += 1;
                model
                    .add_element(Box::new(Shell4::new(eid, [n1, n2, n3, n4], E, NU, t)))
                    .unwrap();
                for nd in [n1, n2, n3, n4] {
                    add_load(&mut loads, nd, 2, -q * a / 4.0);
                }
            } else {
                // 两个三角形
                eid += 1;
                model
                    .add_element(Box::new(Shell3::new(eid, [n1, n2, n3], E, NU, t)))
                    .unwrap();
                eid += 1;
                model
                    .add_element(Box::new(Shell3::new(eid, [n1, n3, n4], E, NU, t)))
                    .unwrap();
                for nd in [n1, n2, n3] {
                    add_load(&mut loads, nd, 2, -q * 0.5 * a / 3.0);
                }
                for nd in [n1, n3, n4] {
                    add_load(&mut loads, nd, 2, -q * 0.5 * a / 3.0);
                }
            }
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    model.fix(id(n, 0), &[1]).unwrap();
    let r = solve_linear(&model, &loads).unwrap();
    let center = id(n / 2, n / 2) as usize - 1;
    let w = r.displacements[center * 6 + 2];
    let d = E * t * t * t / (12.0 * (1.0 - NU * NU));
    let expect = -0.00406 * q * l.powi(4) / d;
    let err = (w - expect).abs() / expect.abs();
    // 反力总和 = 总荷载
    let mut rz = 0.0;
    for node in 1..=(n + 1) * (n + 1) {
        rz += r.reactions[(node - 1) * 6 + 2];
    }
    let total = q * l * l;
    let rerr = (rz - total).abs() / total;
    println!(
        "[Shell3] 混用 64 三角 + 32 四边形：w = {w:.9e}, 误差 {:.3}%, ΣRz = {rz:.6e}（q·A = {total:.6e}）, 相对差 {rerr:.3e}",
        err * 100.0
    );
    assert!(err < 0.05, "混用 w 误差 {:.2}% > 5%", err * 100.0);
    assert!(rerr < 1e-12, "混用 ΣRz 不平衡：{rerr:.3e}");
}

// ---------------------------------------------------------------------------
// 12. 诊断接口：面积 / 体积 / 集中质量 / 自重
// ---------------------------------------------------------------------------

#[test]
fn diagnostics_area_volume_mass_and_self_weight_are_consistent() {
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.4, 1.5, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let c = ctx(&coords, &u, &dof);
    let t = 0.1;
    let rho = 7850.0;
    let g = 9.81;
    let el = Shell3::new(1, [1, 2, 3], E, NU, t).with_density(rho);

    // 面积 = ½·底·高；体积 = 面积·厚度
    let area_expect = 0.5 * 2.0 * 1.5;
    let area = el.area(&c);
    assert_rel(area, area_expect, 1e-15, "面积");
    assert_rel(el.volume(&c), area_expect * t, 1e-15, "体积");

    // 集中质量：每节点三个平动分量各 ρ·t·A/3，转动为 0
    let m = el.lumped_mass(&c).unwrap();
    let node_mass = rho * t * area_expect / 3.0;
    let mut msum = 0.0f64;
    for i in 0..3 {
        for k in 0..3 {
            assert_rel(m[6 * i + k], node_mass, 1e-14, "平动集中质量");
            msum += m[6 * i + k];
        }
        for k in 3..6 {
            assert_eq!(m[6 * i + k], 0.0, "转动分量不应有集中质量");
        }
    }
    // 与 Shell4 同口径：每个平动分量各得 ρ·t·A/3，故 3 节点 × 3 分量
    assert_rel(msum, 9.0 * node_mass, 1e-14, "集中质量总和");

    // 自重：沿 −z，每节点 ρ·t·A·g/3；总和 = 总重
    let f = el.self_weight(&c, g).unwrap();
    let node_w = rho * t * area_expect * g / 3.0;
    let mut fsum = 0.0f64;
    for i in 0..3 {
        assert_rel(f[6 * i + 2], -node_w, 1e-14, "自重节点力");
        for k in [0usize, 1, 3, 4, 5] {
            assert_eq!(f[6 * i + k], 0.0, "自重只应有全局 z 分量");
        }
        fsum += f[6 * i + 2];
    }
    assert_rel(fsum, -rho * t * area_expect * g, 1e-14, "自重总和");
    println!(
        "[Shell3] 诊断：A = {area:.6e}, V = {:.6e}, Σm = {msum:.6e}, ΣFz = {fsum:.6e}",
        el.volume(&c)
    );
}

// ---------------------------------------------------------------------------
// 11. 局部系白盒
// ---------------------------------------------------------------------------

#[test]
fn local_frame_is_right_handed_and_matches_definition() {
    let coords = vec![[0.3, -0.2, 0.1], [2.1, 0.4, -0.3], [0.5, 1.7, 0.8]];
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];
    let el = Shell3::new(1, [1, 2, 3], E, NU, 0.1);
    let c = ctx(&coords, &u, &dof);
    let (o, r) = el.local_frame(&c).unwrap();
    assert_eq!(o, coords[0]);
    let e1 = r[0];
    let e2 = r[1];
    let e3 = r[2];
    let n3 = cross(sub(coords[1], coords[0]), sub(coords[2], coords[0]));
    let n3 = {
        let l = dot(n3, n3).sqrt();
        [n3[0] / l, n3[1] / l, n3[2] / l]
    };
    let z = [0.0, 0.0, 1.0];
    let d = dot(z, n3);
    let mut n2 = [z[0] - d * n3[0], z[1] - d * n3[1], z[2] - d * n3[2]];
    let l2 = dot(n2, n2).sqrt();
    if l2 > 1e-12 {
        n2 = [n2[0] / l2, n2[1] / l2, n2[2] / l2];
    } else {
        n2 = [0.0, 1.0, 0.0];
    }
    let n1 = cross(n2, n3);
    for (a, b) in [(e1, n1), (e2, n2), (e3, n3)] {
        for k in 0..3 {
            assert!(
                (a[k] - b[k]).abs() < 1e-14,
                "局部轴与定义不符：{a:?} vs {b:?}"
            );
        }
    }
    // 右手正交
    for i in 0..3 {
        for j in 0..3 {
            let d = dot(r[i], r[j]);
            let expect = if i == j { 1.0 } else { 0.0 };
            assert!((d - expect).abs() < 1e-14, "局部基不正交：e{i}·e{j} = {d}");
        }
    }
    // 行列式 +1
    let det = dot(e1, cross(e2, e3));
    assert!((det - 1.0).abs() < 1e-14, "局部基非右手：det = {det}");
    println!(
        "[Shell3] 局部系白盒：e1·e2 = {:.3e}, det = {det:.15}",
        dot(e1, e2)
    );
}

// ---------------------------------------------------------------------------
// 13. 面荷载（压力 / 膜牵引）与自重进入线性静力装配
// ---------------------------------------------------------------------------

#[test]
fn shell3_pressure_membrane_and_self_weight_are_assembled() {
    let (t, rho, g) = (0.1, 7850.0, 9.81);
    let (q3, q1, q2) = (-1000.0, 200.0, -300.0);
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
    let area = 1.5;
    let dof: Vec<usize> = (0..18).collect();
    let u = vec![0.0f64; 18];

    // 等效节点力：每结点局部 3 个平动分量各 A/3 倍集度（e1=x, e2=y, e3=z）。
    let el = Shell3::new(1, [1, 2, 3], E, NU, t)
        .with_pressure(q3)
        .with_membrane_load(q1, q2)
        .with_density(rho);
    let f = el.equivalent_nodal_loads(&ctx(&coords, &u, &dof)).unwrap();
    for i in 0..3 {
        assert_rel(f[6 * i], q1 * area / 3.0, 1e-14, "面内 q1 等效节点力");
        assert_rel(f[6 * i + 1], q2 * area / 3.0, 1e-14, "面内 q2 等效节点力");
        assert_rel(f[6 * i + 2], q3 * area / 3.0, 1e-14, "法向压力等效节点力");
    }
    // 逐位确认没有静默丢荷载。
    assert!(f.iter().any(|v| *v != 0.0), "面荷载与自重不得静默为零");

    // 全固定：反力之和 = −（外荷载 + 自重），检验荷载真的进入装配。
    let mut m = Model::new(6);
    for (k, p) in coords.iter().enumerate() {
        m.add_node(k as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(el)).unwrap();
    for n in 1..=3u32 {
        m.fix(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let r = solve_linear_with(&m, &Loads::new(), g).unwrap();
    let mut rx = 0.0f64;
    let mut ry = 0.0f64;
    let mut rz = 0.0f64;
    for n in 0..3 {
        rx += r.reactions[6 * n];
        ry += r.reactions[6 * n + 1];
        rz += r.reactions[6 * n + 2];
    }
    let weight = rho * t * area * g;
    assert_rel(rx, -q1 * area, 1e-10, "反力 x 平衡（膜荷载 q1）");
    assert_rel(ry, -q2 * area, 1e-10, "反力 y 平衡（膜荷载 q2）");
    assert_rel(
        rz,
        -(q3 * area - weight),
        1e-10,
        "反力 z 平衡（压力 + 自重）",
    );
    println!("[Shell3] 面荷载/自重装配：ΣR = ({rx:.6e}, {ry:.6e}, {rz:.6e})");
}

#[test]
fn shell3_set_membrane_load_accepts_full_shell_and_rejects_plate() {
    let mut shell = Shell3::new(1, [1, 2, 3], E, NU, 0.1);
    Element::set_membrane_load(&mut shell, 100.0, -50.0).unwrap();
    assert!(shell.membrane_active(), "完整三角壳必须接受膜荷载");

    let mut plate = Shell3::new(2, [1, 2, 3], E, NU, 0.1).with_behavior(Shell3Behavior::Plate);
    let err = Element::set_membrane_load(&mut plate, 100.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
}

// ---------------------------------------------------------------------------
// 14. 温度与面内初始应变（完整三角壳与 shell4 同口径）
// ---------------------------------------------------------------------------

#[test]
fn shell3_temperature_and_initial_strain_are_supported() {
    let (alpha, dt, dg, t) = (1.2e-5, 30.0, 40.0, 0.1);
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u0 = vec![0.0f64; 18];
    let c = ctx(&coords, &u0, &dof);

    let mut el = Shell3::new(1, [1, 2, 3], E, NU, t);
    Element::set_thermal_expansion(&mut el, alpha).unwrap();
    Element::set_temperature(&mut el, dt, 0.0).unwrap();
    let fu = el.equivalent_nodal_loads(&c).unwrap();
    assert!(
        fu.iter().any(|v| *v != 0.0),
        "完整三角壳均匀升温必须产生等效荷载"
    );
    let sig = el.membrane_stress(&c).unwrap()[0];
    let expect = -E * alpha * dt / (1.0 - NU);
    assert_rel(sig[0], expect, 1e-12, "壳3 均匀升温 σxx");
    assert_rel(sig[1], expect, 1e-12, "壳3 均匀升温 σyy");
    assert!(sig[2].abs() < 1e-6, "均匀升温不应产生剪应力：{}", sig[2]);

    Element::set_temperature(&mut el, 0.0, dg).unwrap();
    let fg = el.equivalent_nodal_loads(&c).unwrap();
    assert!(
        fg.iter().any(|v| *v != 0.0),
        "完整三角壳温度梯度必须产生等效荷载"
    );
    let expect_m = -E * alpha * dg * t * t / (12.0 * (1.0 - NU));
    for m in el.bending_moment(&c).unwrap() {
        assert_rel(m[0], expect_m, 1e-12, "壳3 温度梯度 Mxx");
        assert_rel(m[1], expect_m, 1e-12, "壳3 温度梯度 Myy");
        assert!(m[2].abs() < 1e-6, "梯度不应产生热扭矩：{}", m[2]);
    }

    // 面内初始应变：机械应变 = −ε0（u=0 时），应力 = D·(−ε0)。
    let (ex, ey, gxy) = (1.0e-3, -2.0e-3, 3.0e-4);
    let mut el2 = Shell3::new(2, [1, 2, 3], E, NU, t);
    Element::set_initial_strain_2d(&mut el2, ex, ey, gxy).unwrap();
    let f2 = el2.equivalent_nodal_loads(&c).unwrap();
    assert!(
        f2.iter().any(|v| *v != 0.0),
        "完整三角壳面内初始应变必须产生等效荷载"
    );
    let s2 = el2.membrane_stress(&c).unwrap()[0];
    let c0 = E / (1.0 - NU * NU);
    let g = E / (2.0 * (1.0 + NU));
    assert_rel(s2[0], -(c0 * ex + c0 * NU * ey), 1e-12, "ε0 产生的 σxx");
    assert_rel(s2[1], -(c0 * NU * ex + c0 * ey), 1e-12, "ε0 产生的 σyy");
    assert_rel(s2[2], -g * gxy, 1e-12, "ε0 产生的 σxy");
}

// ---------------------------------------------------------------------------
// 15. 几何刚度 K_g：对称、零应力为零、拉正压负
// ---------------------------------------------------------------------------

#[test]
fn shell3_geometric_stiffness_is_symmetric_and_sign_follows_membrane_stress() {
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let n = 18usize;
    let el = Shell3::new(1, [1, 2, 3], E, NU, 0.1);
    let zero = vec![0.0f64; 18];
    let kg0 = el.geometric_stiffness(&ctx(&coords, &zero, &dof)).unwrap();
    assert!(
        kg0.iter().all(|v| *v == 0.0),
        "无膜内力时几何刚度应精确为零"
    );

    // 单轴面内应变：u_x = εx·x（节点 1、3 为 0；节点 2 = 2εx）。
    let stretched = |epsx: f64| {
        let mut u = vec![0.0f64; 18];
        u[6] = 2.0 * epsx;
        u
    };
    let kg_t = el
        .geometric_stiffness(&ctx(&coords, &stretched(1.0e-4), &dof))
        .unwrap();
    let kg_c = el
        .geometric_stiffness(&ctx(&coords, &stretched(-1.0e-4), &dof))
        .unwrap();
    let kmax = max_abs(&kg_t);
    assert!(kmax > 0.0, "受拉膜内力应产生非零几何刚度");
    let mut asym = 0.0f64;
    for a in 0..n {
        for b in 0..n {
            asym = asym.max((kg_t[a * n + b] - kg_t[b * n + a]).abs());
        }
    }
    assert!(
        asym <= 1e-12 * kmax,
        "几何刚度应保持对称：max|K−Kᵀ| = {asym:.3e}，量级 {kmax:.3e}"
    );
    let mut v = [0.0f64; 18];
    v[6 * 2 + 2] = 1.0;
    let quad = |kg: &[f64]| {
        let mut s = 0.0f64;
        for a in 0..n {
            for b in 0..n {
                s += v[a] * kg[a * n + b] * v[b];
            }
        }
        s
    };
    let qt = quad(&kg_t);
    let qc = quad(&kg_c);
    assert!(qt > 0.0, "受拉几何刚度二次型应为正：{qt:.3e}");
    assert!(qc < 0.0, "受压几何刚度二次型应为负：{qc:.3e}");
    assert_rel(qc, -qt, 1e-12, "拉压几何刚度等值反号");

    // 纯板 / 纯膜没有完整几何刚度，显式拒绝。
    for behavior in [Shell3Behavior::Plate, Shell3Behavior::Membrane] {
        let pure = Shell3::new(2, [1, 2, 3], E, NU, 0.1).with_behavior(behavior);
        let err = pure
            .geometric_stiffness(&ctx(&coords, &stretched(1.0e-4), &dof))
            .unwrap_err();
        assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    }
}

#[test]
fn shell3_staged_supported_only_for_full_shell() {
    assert!(
        Shell3::new(1, [1, 2, 3], E, NU, 0.1).staged_supported(),
        "完整三角壳应支持施工阶段（与 Shell4 同口径）"
    );
    for behavior in [Shell3Behavior::Plate, Shell3Behavior::Membrane] {
        assert!(
            !Shell3::new(2, [1, 2, 3], E, NU, 0.1)
                .with_behavior(behavior)
                .staged_supported(),
            "纯板 / 纯膜不支持施工阶段"
        );
    }
}

// ---------------------------------------------------------------------------
// 16. 共旋三角壳：Shell 接受压力与膜荷载，温度仍不支持
// ---------------------------------------------------------------------------

#[test]
fn shell3_corotational_accepts_shell_loads_and_rejects_temperature() {
    let coords = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let u0 = vec![0.0f64; 18];
    let c = ctx(&coords, &u0, &dof);

    let lin = Shell3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_pressure(-1000.0)
        .with_membrane_load(200.0, -100.0);
    let fl = lin.equivalent_nodal_loads(&c).unwrap();
    let mut cor = Shell3Corotational::new(1, [1, 2, 3], E, NU, 0.1).with_pressure(-1000.0);
    Element::set_membrane_load(&mut cor, 200.0, -100.0).unwrap();
    let fc = cor.equivalent_nodal_loads(&c).unwrap();
    for i in 0..18 {
        assert_rel(fc[i], fl[i], 1e-12, "共旋三角壳等效荷载应与线性一致");
    }

    let mut plate =
        Shell3Corotational::new(2, [1, 2, 3], E, NU, 0.1).with_behavior(Shell3Behavior::Plate);
    let err = Element::set_membrane_load(&mut plate, 1.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    let err = Element::set_temperature(&mut cor, 10.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
}

// ---------------------------------------------------------------------------
// 17. 密度 → 模态质量与时程质量
// ---------------------------------------------------------------------------

#[test]
fn shell3_density_gives_modal_and_transient_mass() {
    let (t, rho) = (0.1, 7850.0);
    let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0]];
    let build = || {
        let mut m = Model::new(6);
        for (k, p) in coords.iter().enumerate() {
            m.add_node(k as u32 + 1, *p).unwrap();
        }
        m.add_element(Box::new(
            Shell3::new(1, [1, 2, 3], E, NU, t).with_density(rho),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };

    let modal = solve_modal(
        &build(),
        &ModalOptions {
            num_modes: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(modal.converged, "Shell3 模态子空间迭代未收敛");
    assert!(
        modal.frequencies.iter().all(|f| f.is_finite() && *f > 0.0),
        "Shell3 有密度时频率应为正有限值：{:?}",
        modal.frequencies
    );

    let m = build();
    let patterns = [LoadPattern {
        node: 3,
        comp: 2,
        series: TimeSeries::Constant(-1000.0),
    }];
    let tr = solve_transient(
        &m,
        &patterns,
        &TransientOptions {
            dt: 1.0e-5,
            steps: 20,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        tr.displacements
            .iter()
            .flat_map(|u| u.iter())
            .any(|v| v.is_finite() && v.abs() > 0.0),
        "Shell3 时程应产生非零位移"
    );
}

#[test]
fn shell3_geometric_stiffness_subtracts_thermal_and_initial_strain_and_validates_density() {
    let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let dof: Vec<usize> = (0..18).collect();
    let zero = vec![0.0f64; 18];
    let alpha = 1.2e-5;
    let dt = 80.0;

    // 1. 全约束均一升温（u = 0, ΔT > 0）：产生压膜内力，局部转角 K_g 主对角应为负（软化/压屈）。
    let heated = Shell3::new(1, [1, 2, 3], E, NU, 0.1)
        .with_thermal_expansion(alpha)
        .with_temperature(dt, 0.0);
    let kg_heated = heated
        .geometric_stiffness(&ctx(&coords, &zero, &dof))
        .unwrap();
    let max_abs_kg = kg_heated
        .iter()
        .copied()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(max_abs_kg > 1.0, "受约束升温 Shell3 的 K_g 不应为零");
    // θx/θy 主对角（局部 3, 4 等）在受压时为负
    let trace_rot = kg_heated[3 * 18 + 3] + kg_heated[4 * 18 + 4];
    assert!(
        trace_rot < 0.0,
        "受压热应力 K_g 弯曲对角和应为负，实际 {trace_rot}"
    );

    // 2. 自由热膨胀位移（ε_x = ε_y = αΔT）：机械应变为 0，K_g 应精确为 0。
    let mut u_free = vec![0.0f64; 18];
    let free_eps = alpha * dt;
    u_free[6] = free_eps * 1.0; // 节点 2 x = 1
    u_free[12 + 1] = free_eps * 1.0; // 节点 3 y = 1
    let kg_free = heated
        .geometric_stiffness(&ctx(&coords, &u_free, &dof))
        .unwrap();
    let max_free = kg_free.iter().copied().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        max_free < 1e-10 * max_abs_kg,
        "自由热膨胀无机械应力时 K_g 应为零，实际 {max_free}"
    );

    // 3. initial_strain 同样进入 K_g。
    let pre = Shell3::new(2, [1, 2, 3], E, NU, 0.1).with_initial_strain_2d(free_eps, free_eps, 0.0);
    let kg_pre = pre.geometric_stiffness(&ctx(&coords, &zero, &dof)).unwrap();
    for (a, b) in kg_heated.iter().zip(kg_pre.iter()) {
        assert!((a - b).abs() <= 1e-10 * max_abs_kg.max(1.0));
    }

    // 4. NaN / Inf / 负密度必须被模型添加门禁显式拒绝。
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let mut m = Model::new(6);
        m.add_node(1, coords[0]).unwrap();
        m.add_node(2, coords[1]).unwrap();
        m.add_node(3, coords[2]).unwrap();
        assert!(
            m.add_element(Box::new(
                Shell3::new(1, [1, 2, 3], E, NU, 0.1).with_density(bad)
            ))
            .is_err(),
            "密度 {bad} 必须被拒绝"
        );
    }
}
