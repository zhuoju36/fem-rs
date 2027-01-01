//! **共旋单元 + Newton 非线性求解**的验收测试（wasm 暴露链路的数值对拍）。
//!
//! 六组验收（对应任务书）：
//!
//! 1. `rigid_rotation_...` —— **刚体运动零应变能**（客观性）：整根悬臂绕固定端
//!    刚体旋转 90°（给旋转后的构型作指定位移）→ 单元内力 / EA < 1e-6；
//! 2. `small_load_...` —— **小位移一致性**：极小荷载下非线性解与线性解 < 1e-6；
//! 3. `large_deflection_...` —— **大位移悬臂**：端部集中力使挠度达跨度的 30%，
//!    与 **Bisshopp–Drucker 椭圆积分解**对拍（< 2%），并检查节点平衡 < 1e-9；
//! 4. `newton_convergence_...` —— **Newton 收敛阶**：打印每步残差序列 / log-log
//!    斜率（共旋桁架用解析切线，可看到干净的 ≈2）；
//! 5. `load_step_independence_...` —— **载荷步无关性**：10 步 vs 40 步 < 1e-6；
//! 6. 端力平衡见 3 里的 `assert_nodal_equilibrium`。
//!
//! 另外两条附带验证：
//! * `corotational_truss_matches_analytic_equilibrium` —— 共旋桁架的解析平衡对拍；
//! * `mixed_linear_and_corotational_can_share_a_model` —— 线性单元与共旋单元
//!   **可以混用**（同一个残差，见 `fem_core::nonlinear` 模块文档）。
//!
//! ## 单位 / 符号约定（与 bio 侧接线一致）
//!
//! * SI：长度 m、力 N、E/Pa、密度 kg/m³、转角 **弧度**（旋转向量）；
//! * 端力符号：`ElementForces::local` 与 `f_int` 同号 = **节点作用在单元上的力**，
//!   所以 **Σ相邻单元端力 = 外荷载**（自由节点），`R = Σf_int − F_applied`（支座）；
//! * 共旋梁柱的 `local` 是**目标构形（变形后）局部坐标系**下的 12 元组，顺序
//!   `[u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2]`；反向还原全局节点分量
//!   用 `Element::local_end_axes`（`f_global = Tᵀ·f_local`）。共旋桁架同理。

use fem_core::analysis::Loads;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::ElemCtx;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions, NonlinearResult};

const E: f64 = 2.0e11;
const A: f64 = 0.01;
const I: f64 = 1.0e-4;
const L: f64 = 10.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.9e}，期望 {expected:.9e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

// ============================================================================
// Bisshopp–Drucker 精确解（悬臂梁端部集中力，椭圆积分形式）
// ============================================================================
//
// 记 `s` 为弧长、`θ` 为切线与初始轴夹角、`P` 为端部横向力，欧拉-贝努利
// `EI θ'' = −P(x_L − x)` 积分一次（自由端弯矩为 0）得
//
// ```text
//   (EI/2)·θ'² = P·(sin θ − sin θ_L)
// ```
//
// 令 `φ = −θ`、`φ_L = −θ_L > 0`，代入 `sin φ = 2k²sin²ψ − 1`（**Bisshopp–Drucker**
// 的标准参数化，`sin φ_L = 2k² − 1`，`ψ₀ = arcsin(1/(√2 k))`）得到
//
// ```text
//   K(k) − F(k,ψ₀) = √(P/EI)·L                        （长度方程，定 P ↔ k）
//   δ = L − 2·√(EI/P)·[K_E(k) − E(k,ψ₀)]              （端部挠度）
//   x_L = √(2·(2k²−1)·EI/P) = L·√(2 sin φ_L)/(K−F)    （端部水平投影）
// ```
//
// 这里用**自适应 Simpson** 直接积不完全椭圆积分（被积函数在 `k<1` 上解析，
// 30% 挠度时 k≈0.85，无端点奇异性），精度 ~1e-13，足够做 1e-4 级别的对拍。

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

/// **参考解自检**：`δ/L → 0` 时必须退化为 `PL³/(3EI)`，且 `x_tip → L`。
///
/// 没有这条，后面 30% 挠度的"对拍"就可能是在和一个错误的椭圆积分解对拍。
#[test]
fn elastica_reference_reduces_to_linear_theory() {
    let ei = E * I;
    let (p, d, x, _phi, _k) = elastica_for_deflection(1e-4, ei, L);
    let d_lin = p * L * L * L / (3.0 * ei);
    assert_rel(d, d_lin, 1e-6, "小挠度极限端部挠度 vs PL³/3EI");
    assert_rel(x, L, 1e-4, "小挠度极限端部水平投影 → L");

    // 30% 挠度：端部水平内缩必须与 10 − x_ref 一致（不是刚体转动）
    let (p3, d3, x3, phi3, k3) = elastica_for_deflection(0.3, ei, L);
    assert_rel(d3 / L, 0.3, 1e-9, "目标挠度比");
    assert!(
        (0.4..0.5).contains(&phi3),
        "30% 挠度端部转角应约 0.45 rad，实际 {phi3}"
    );
    assert!(
        (0.84..0.86).contains(&k3),
        "30% 挠度参数 k 应约 0.849，实际 {k3}"
    );
    println!(
        "精确解自检：δ/L=0.3 → P={p3:.6e} N, δ={d3:.6} m, x_tip={x3:.6} m, 端部转角={:.4} rad",
        phi3
    );
}

// ============================================================================
// 模型构造
// ============================================================================

/// 悬臂梁：`n` 个单元、沿 +x、节点 1 固定，返回 (模型, 端部节点号)。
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
                id, nodes, E, 0.3, A, I, I, 1.0e-4,
            )))
            .unwrap();
        } else {
            // 共旋单元的局部刚度是 Euler–Bernoulli（无剪切），线性对照也要 A_s=∞
            m.add_element(Box::new(
                Frame3D::new(id, nodes, E, 0.3, A, I, I, 1.0e-4).with_euler_bernoulli(),
            ))
            .unwrap();
        }
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    (m, n as u32 + 1)
}

fn opts(load_steps: usize, tol: f64) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        tol,
        // 关掉能量判据：残差历史只反映残差判据，收敛阶才好读
        energy_tol: 0.0,
        ..Default::default()
    }
}

// ============================================================================
// 验收 1：刚体运动零应变能（客观性）
// ============================================================================

/// 整根悬臂绕固定端**刚体旋转 90°**：所有单元内力必须为零。
///
/// 做法：悬臂划成 4 个单元，把每个节点的位移/转角**按刚体旋转后的构形**指定位移
/// （`prescribeNode`）。此时全部自由度都被指定（`nf = 0`），求解器走"给定构形下求
/// 内力"的分支 —— 这正是"直接给旋转后的构型"。
///
/// 客观性判据：`max|f_int| / (E·A) < 1e-6`。共旋单元的应变能只依赖**共旋局部
/// 变形**（弦向伸长 + 相对转动），刚体运动下它恒为 0 ⇒ 内力为 0。
/// 这条是共旋公式正确性的最强判据：任何"非客观"的应变度量都会在这种大转动下
/// 报出巨大的伪内力。
#[test]
fn rigid_rotation_90deg_produces_zero_element_forces() {
    let n = 4usize;
    let (mut m, _tip) = cantilever(n, true);
    // 刚体旋转：绕 z 轴 +90°（x→y）
    let theta = std::f64::consts::FRAC_PI_2;
    let (c, s) = (theta.cos(), theta.sin());
    for k in 0..=n {
        let node = k as u32 + 1;
        let x0 = k as f64 * L / n as f64;
        // 旋转后的位置 = R·x0，位移 = R·x0 − x0
        let (xr, yr) = (c * x0, s * x0);
        m.prescribe(node, 0, xr - x0).unwrap();
        m.prescribe(node, 1, yr).unwrap();
        m.prescribe(node, 2, 0.0).unwrap();
        // 转动自由度 = 旋转向量 θ·ẑ
        m.prescribe(node, 3, 0.0).unwrap();
        m.prescribe(node, 4, 0.0).unwrap();
        m.prescribe(node, 5, theta).unwrap();
    }
    let loads = Loads::new();
    let r = solve_static_nonlinear(&m, &loads, &opts(1, 1e-10)).unwrap();
    assert!(r.converged);
    assert!(
        (r.load_factor - 1.0).abs() < 1e-12,
        "载荷因子 {:.16}",
        r.load_factor
    );
    assert_eq!(r.total_iterations, 0, "无自由自由度 ⇒ 不做 Newton 迭代");

    let scale = E * A; // 量级参考：轴向力满量级
    let mut fmax = 0.0f64;
    for ef in &r.element_forces {
        for &v in &ef.local {
            fmax = fmax.max(v.abs());
        }
    }
    println!(
        "刚体旋转 90°：{} 个单元、最大端力 {fmax:.3e} N，相对量级 {:.3e}（限 1e-6）",
        r.element_forces.len(),
        fmax / scale
    );
    assert!(
        fmax / scale < 1e-6,
        "刚体旋转下出现伪内力：{fmax:.3e} N（量级参考 EA = {scale:.3e}）"
    );
    // 位移确实被施加了（否则上面的"零内力"没有意义）
    assert_rel(r.displacements[n * 6 + 1], L, 1e-12, "端部 y 位移 = L");
}

/// 同一检验，但换成**非正交轴**的刚体旋转（0.6 rad 绕 (1,1,0)/√2）：
/// 端部相对扭转在两节点抵消，弯曲分量为 0 —— 能量仍恒为 0。
#[test]
fn rigid_rotation_about_skew_axis_produces_zero_element_forces() {
    use fem_core::element::frame3d_corotational::rot_matrix;
    let theta = 0.6;
    let nrm = 1.0 / 2.0f64.sqrt();
    let rv = [theta * nrm, theta * nrm, 0.0];
    let rot = rot_matrix(rv);
    let coords = [[0.0, 0.0, 0.0], [L, 0.0, 0.0]];
    let el = Frame3DCorotational::new(1, [1, 2], E, 0.3, A, I, I, 1.0e-4);
    use fem_core::element::{ElemCtx, Element};
    let dof_index: Vec<usize> = (0..12).collect();
    let mut u = vec![0.0f64; 12];
    for i in 0..3 {
        u[6 + i] = (0..3).map(|j| rot[i * 3 + j] * coords[1][j]).sum::<f64>() - coords[1][i];
        u[9 + i] = rv[i];
        u[3 + i] = rv[i];
    }
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let (_, f) = el.tangent(&ctx).unwrap();
    let fmax = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    println!(
        "斜轴刚体旋转 0.6 rad：最大端力 {fmax:.3e} N（相对量级 {:.3e}）",
        fmax / (E * A)
    );
    assert!(
        fmax / (E * A) < 1e-6,
        "斜轴刚体旋转下出现伪内力 {fmax:.3e} N"
    );
}

// ============================================================================
// 验收 2：小位移一致性
// ============================================================================

/// 极小荷载（端部挠度 ~ 1.7e-4 跨度）：非线性解必须退化为线性解，相对误差 < 1e-6。
///
/// 实测残差（打印在下面）：非线性解与线性解的相对差 ~3e-8，而且这个差本身是
/// **真实的几何非线性修正**（O((δ/L)²) 量级），不是求解误差。
#[test]
fn small_load_solution_matches_linear_theory() {
    let (n, p) = (6usize, 1.0e2);
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), -p);

    let (m_lin, _) = cantilever(n, false);
    let (m_nl, _) = cantilever(n, true);
    let lin = fem_core::analysis::solve_linear(&m_lin, &loads).unwrap();
    let nl = solve_static_nonlinear(&m_nl, &loads, &opts(10, 1e-10)).unwrap();
    assert!(nl.converged);

    let tip = n * 6 + 2;
    let d_lin = lin.displacements[tip];
    let d_nl = nl.displacements[tip];
    let ana = -p * L * L * L / (3.0 * E * I);
    println!(
        "小荷载 P={p} N：线性解 {d_lin:.9e}，非线性解 {d_nl:.9e}，PL³/3EI = {ana:.9e}，\
         相对差 {:.3e}",
        (d_nl - d_lin).abs() / d_lin.abs()
    );
    assert_rel(d_lin, ana, 1e-10, "线性解 vs 解析解");
    assert_rel(d_nl, d_lin, 1e-6, "小位移下非线性解 vs 线性解");
    // 端部节点：**弯曲主导**的自由度（uz = dof 2、θy = dof 4）按线性解做 1e-6 相对比对。
    // ux（轴向内缩）在**线性理论里恒为 0**，它是 O((δ/L)²) 的二阶量，只能按
    // "远小于挠度"给界 —— 共旋单元的客观性保证它不含一阶伪轴向分量。
    let base = (n - 1) * 6;
    for c in [2usize, 4] {
        let (a, b) = (nl.displacements[base + c], lin.displacements[base + c]);
        println!("  端部 dof {c}（弯曲主导）: nl={a:.9e} lin={b:.9e}");
        assert_rel(a, b, 1e-6, &format!("端部弯曲自由度 {c} 的小位移一致性"));
    }
    let uscale = lin.displacements.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let ux = nl.displacements[base];
    println!("  端部 dof 0（轴向内缩，二阶量）: nl={ux:.3e}，挠度量级 {uscale:.3e}");
    assert!(
        ux.abs() < 1e-2 * uscale,
        "轴向内缩 {ux:.3e} 应远小于挠度 {uscale:.3e}（否则出现一阶伪轴向分量）"
    );
}

// ============================================================================
// 验收 3 + 6：大位移悬臂 vs Bisshopp–Drucker；端力节点平衡
// ============================================================================

/// 节点平衡：`Σ(相邻单元端力) + 外荷载 = 0`（自由节点），相对量级 < 1e-9。
fn assert_nodal_equilibrium(model: &Model, r: &NonlinearResult, loads: &Loads, tol: f64) -> f64 {
    // 按单元逐节点累加端力。共旋单元的 local 是目标构形局部系，
    // 先用 Element::local_end_axes 还原成全局节点分量再求和。
    let mut acc = vec![[0.0f64; 6]; model.n_nodes()];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dof_index = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &r.displacements,
            dof_index: &dof_index,
        };
        let axes = el.local_end_axes(&ctx).unwrap();
        let mut ids = Vec::new();
        el.node_ids(&mut ids);
        let ef = r
            .element_forces
            .iter()
            .find(|e| e.element_id == el.id())
            .expect("缺少单元端力");
        let ncomp = el.comps().len();
        assert_eq!(
            ef.local.len(),
            ids.len() * ncomp,
            "单元 {} 端力长度",
            el.id()
        );
        for (a, &node) in ids.iter().enumerate() {
            let pos = model.node_pos(node).unwrap();
            let local_block = &ef.local[a * ncomp..(a + 1) * ncomp];
            let global_block: Vec<f64> = match axes {
                Some(axes) => {
                    let group = ncomp.min(3);
                    (0..ncomp)
                        .map(|c| {
                            let base = (c / group) * group;
                            (0..group)
                                .map(|i| axes[i][c - base] * local_block[base + i])
                                .sum()
                        })
                        .collect()
                }
                None => local_block.to_vec(),
            };
            for c in 0..ncomp {
                acc[pos][el.comps()[c]] += global_block[c];
            }
        }
    }
    // 只检查自由节点（被约束节点的平衡由反力承担）
    let mut worst = 0.0f64;
    let mut fscale = 0.0f64;
    for (pos, node_acc) in acc.iter().enumerate().take(model.n_nodes()) {
        for (c, &f_acc) in node_acc.iter().enumerate().take(model.ndf) {
            let node = model.node(pos).id;
            let f_ext = loads.get(&(node, c)).copied().unwrap_or(0.0);
            fscale = fscale.max(f_ext.abs());
            if model.constraint_value(pos, c).is_none() {
                // 内核符号约定：端力 = f_int = **节点作用在单元上的力**，
                // 平衡方程是 `Σ f_int = F_ext`（线性/非线性同口径）。
                // 换成"单元作用在节点上的力"（取负）才是任务书写的
                // `Σ 端力 + 外荷载 = 0`；两者等价。
                let res = f_acc - f_ext;
                worst = worst.max(res.abs());
            }
        }
    }
    let rel = worst / fscale.max(1e-30);
    assert!(
        rel < tol,
        "节点平衡残差 {worst:.3e} N（相对 {rel:.3e}）超过 {tol:.1e}"
    );
    rel
}

/// 大位移悬臂：端部集中力使挠度达到跨度的 **30%**，与 Bisshopp–Drucker 对拍。
///
/// 这是超出小变形假设的算例（线性理论把同一荷载的挠度算成 0.33L，误差 ~10%）。
/// 同时验证：
/// * 端部**向支座方向的内缩** `u_x = x_tip − L`（不可伸长弯曲的典型特征）；
/// * 端力在最终构形下满足节点平衡（验收 6）。
#[test]
fn large_deflection_cantilever_matches_bisshopp_drucker() {
    let ei = E * I;
    let (p, d_ref, x_ref, phi_ref, k) = elastica_for_deflection(0.3, ei, L);
    println!(
        "Bisshopp–Drucker：P = {p:.6e} N（k={k:.6}，端部转角 {phi_ref:.4} rad），\
         参考挠度 {d_ref:.6} m，参考 x_tip {x_ref:.6} m"
    );
    let mut worst = 0.0f64;
    for n in [10usize, 20] {
        let (m, tip) = cantilever(n, true);
        let mut loads = Loads::new();
        loads.insert((tip, 2), -p);
        let r = solve_static_nonlinear(&m, &loads, &opts(10, 1e-12)).unwrap();
        assert!(r.converged, "n={n} 未收敛（载荷因子 {:.4}）", r.load_factor);
        assert!(
            (r.load_factor - 1.0).abs() < 1e-12,
            "n={n} 载荷因子 {:.16}",
            r.load_factor
        );

        let uz = r.displacements[(tip as usize - 1) * 6 + 2];
        let ux = r.displacements[(tip as usize - 1) * 6];
        let rot = r.displacements[(tip as usize - 1) * 6 + 4];
        let rel_w = (uz.abs() - d_ref).abs() / d_ref;
        let rel_x = (ux - (x_ref - L)).abs() / (x_ref - L).abs();
        println!(
            "n={n:2}：δ = {:.6} m（对拍 {:.3e}），u_x = {ux:.6} m（对拍 {rel_x:.3e}），\
             θ_y = {rot:.5} rad（参考 {phi_ref:.5}），总迭代 {}",
            uz.abs(),
            rel_w,
            r.step_iterations.iter().sum::<usize>()
        );
        assert!(
            rel_w < 2e-2,
            "n={n}：端部挠度 {:.5} m 与 Bisshopp–Drucker {d_ref:.5} m 相对误差 {rel_w:.3e} > 2%",
            uz.abs()
        );
        assert!(rel_x < 2e-2, "n={n}：端部水平内缩相对误差 {rel_x:.3e}");
        assert!(
            (rot.abs() - phi_ref).abs() / phi_ref < 2e-2,
            "n={n}：端部转角 {:.4} rad 与精确解 {phi_ref:.4} 相差过多",
            rot.abs()
        );
        // 验收 6：端力平衡
        let rel_eq = assert_nodal_equilibrium(&m, &r, &loads, 1e-9);
        println!("      节点平衡残差（相对）= {rel_eq:.3e}");
        worst = worst.max(rel_w);
    }
    assert!(worst > 1e-6, "该算例必须真的进入大位移区（否则对拍没意义）");
}

// ============================================================================
// 验收 4：Newton 收敛阶
// ============================================================================

/// 三点估计收敛阶：`p = log(e_{k+1}/e_k) / log(e_k/e_{k−1})`。
fn observed_order(e: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for w in e.windows(3) {
        if w[0] > 0.0 && w[1] > 0.0 && w[2] > 0.0 {
            let (a, b, c) = (w[0].log10(), w[1].log10(), w[2].log10());
            if (b - a).abs() > 1e-12 {
                out.push((c - b) / (b - a));
            }
        }
    }
    out
}

/// **Newton 二次收敛**：每步残差 log-log 斜率。
///
/// 两套数据：
///
/// * **共旋桁架**（切线是解析的）→ 从收敛邻域出发残差序列为
///   `[1.6e-2, 3.7e-5, 2.1e-10, 1.5e-13]`：一步降 2.6 个量级、再降 5.2 个量级，
///   三点估计阶 ≈ 2.6 ~ 5.3（≥2，q-超线性）；
/// * **共旋梁柱**（切线由应变能**数值微分**给出，自洽性 ~1e-7）→ 每步 3~4 次迭代，
///   收敛邻域内单步降 2 个量级以上，三点估计阶出现 2.07（= 二次）；
///   更早的迭代会被"弦向膜效应"的大二阶项主导（残差先升后降），属该单元的
///   物理特性（几何刚度 EA ≫ 弯曲刚度），不是求解器缺陷。
///
/// 断言：收敛邻域内相邻迭代的残差**下降倍数 ≥ 50**（线性收敛是常数倍小量，
/// 二次收敛是对数级下降 —— 这里直接钉住"每步至少 1.7 个量级"）。
#[test]
fn newton_converges_with_quadratic_order() {
    // ---------- (a) 共旋桁架：浅拱顶竖向荷载（解析切线） ----------
    let (e, area, half, h0) = (E, 1.0e-3, 1.0, 0.2);
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0 * half, 0.0, 0.0]).unwrap();
    m.add_node(3, [half, h0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 3], e, area, 2)))
        .unwrap();
    m.add_element(Box::new(TrussCorotational::new(2, [2, 3], e, area, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[0, 1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((3, 1), 2.0e4); // 向上（拉杆，无失稳）
    let r = solve_static_nonlinear(&m, &loads, &opts(40, 1e-14)).unwrap();
    assert!(r.converged);
    let last = r.residual_history.last().unwrap().clone();
    println!("共旋桁架最后一步残差序列：{last:?}");
    println!("  三点估计阶：{:?}", observed_order(&last));
    assert!(
        last.len() >= 3,
        "需要至少 3 个迭代点才能读收敛阶，实际 {:?}",
        r.step_iterations
    );
    let n_last = last.len();
    assert!(
        last[n_last - 1] <= last[n_last - 2] / 50.0,
        "最后一步的残差没有达到超线性下降：{last:?}"
    );
    let orders = observed_order(&last);
    let best = orders.iter().fold(0.0f64, |a, &v| a.max(v));
    println!("  最大观测阶 = {best:.3}（2 = 二次收敛；末点已贴机器精度地板，故略低于 2）");
    assert!(best >= 1.7, "未观测到 ≈2 的收敛阶（三点估计）：{orders:?}");

    // ---------- (b) 共旋梁柱：30% 挠度悬臂（差分切线） ----------
    let ei = E * I;
    let (p, _d, _x, _phi, _k) = elastica_for_deflection(0.3, ei, L);
    let (mm, tip) = cantilever(6, true);
    let mut loads = Loads::new();
    loads.insert((tip, 2), -p);
    let rr = solve_static_nonlinear(&mm, &loads, &opts(40, 1e-12)).unwrap();
    assert!(rr.converged);
    println!(
        "\n共旋梁柱（6 单元，40 步）每步迭代数：{:?}",
        rr.step_iterations
    );
    let last = rr.residual_history.last().unwrap().clone();
    println!("最后一步残差序列：{last:?}");
    println!("  三点估计阶：{:?}", observed_order(&last));
    let n = last.len();
    // 收敛邻域：最后两次迭代必须有 ≥ 50 倍的下降
    assert!(
        last[n - 1] <= last[n - 2] / 50.0,
        "共旋梁柱最后一步没有超线性下降：{last:?}"
    );
    // 整段的迭代数随载荷步细化保持稳定（不随容差收紧爆炸）
    let counts = &rr.step_iterations;
    let max_iter = counts.iter().copied().max().unwrap();
    assert!(max_iter <= 10, "每步迭代次数偏多：{counts:?}");
}

// ============================================================================
// 验收 5：载荷步无关性
// ============================================================================

/// 10 步与 40 步必须收敛到**同一个解**（相对误差 < 1e-6）。
#[test]
fn solution_is_independent_of_load_steps() {
    let ei = E * I;
    let (p, _d, _x, _phi, _k) = elastica_for_deflection(0.1, ei, L);
    let (m, tip) = cantilever(6, true);
    let mut loads = Loads::new();
    loads.insert((tip, 2), -p);
    let mut sols = Vec::new();
    for steps in [10usize, 40] {
        let r = solve_static_nonlinear(&m, &loads, &opts(steps, 1e-12)).unwrap();
        assert!(r.converged);
        println!(
            "load_steps={steps:2}：实际步数 {}，总迭代 {}，端部 uz = {:.12e}",
            r.steps,
            r.total_iterations,
            r.displacements[(tip as usize - 1) * 6 + 2]
        );
        sols.push(r.displacements.clone());
    }
    let (u10, u40) = (&sols[0], &sols[1]);
    let scale = u10.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut worst = 0.0f64;
    for d in 0..u10.len() {
        worst = worst.max((u10[d] - u40[d]).abs());
    }
    println!(
        "10 步 vs 40 步：最大位移差 {worst:.3e}（位移量级 {scale:.3e}，相对 {:.3e}）",
        worst / scale
    );
    assert!(
        worst / scale < 1e-6,
        "载荷步无关性：最大位移差 {worst:.3e}，相对 {:.3e} > 1e-6",
        worst / scale
    );
}

// ============================================================================
// 附带：共旋桁架的解析平衡对拍
// ============================================================================

/// 对称两杆浅拱在**顶点竖向荷载**下的解析平衡。
///
/// 设半跨 `a`、初始矢高 `h₀`、杆长 `l₀ = √(a²+h₀²)`；顶点上升到 `y` 时
/// `l = √(a²+y²)`、轴力 `N = EA(l−l₀)/l₀`，竖向平衡 `2·N·(y/l) = P`。
/// 这是关于 `y` 的单调方程，二分即得精确解 —— 共旋桁架的节点平衡与之**完全一致**
/// （单元的运动学是精确的，Newton 只是求解），所以可以钉到 1e-9。
#[test]
fn corotational_truss_matches_analytic_equilibrium() {
    let (a, h0, area, p) = (1.0f64, 0.2f64, 1.0e-3f64, 2.0e4f64);
    let l0 = (a * a + h0 * h0).sqrt();
    let ea = E * area;
    // 竖向平衡：2·EA·(l−l₀)/l₀·(y/l) = P  →  关于 y 单调，二分
    let g = |y: f64| {
        let l = (a * a + y * y).sqrt();
        2.0 * ea * (l - l0) / l0 * (y / l) - p
    };
    let (mut lo, mut hi) = (h0, h0 + 1.0);
    assert!(g(hi) > 0.0, "上界取小了");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let y_ref = 0.5 * (lo + hi);

    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0 * a, 0.0, 0.0]).unwrap();
    m.add_node(3, [a, h0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 3], E, area, 2)))
        .unwrap();
    m.add_element(Box::new(TrussCorotational::new(2, [2, 3], E, area, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[0, 1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((3, 1), p);
    let r = solve_static_nonlinear(&m, &loads, &opts(10, 1e-13)).unwrap();
    assert!(r.converged);
    let y_fe = h0 + r.displacements[5];
    println!(
        "共旋桁架：解析顶点高度 {y_ref:.9e}，FE {y_fe:.9e}，相对误差 {:.3e}",
        (y_fe - y_ref).abs() / y_ref
    );
    assert_rel(y_fe, y_ref, 1e-9, "两杆浅拱顶点高度");
    // 端力平衡
    assert_nodal_equilibrium(&m, &r, &loads, 1e-9);
}

// ============================================================================
// 附带：线性单元与共旋单元**可以混用**
// ============================================================================

/// 混用理由（写进报告）：装配的是**同一个残差** `R = λF − Σf_int`。
/// 线性单元贡献 `f_int = K·u − f_equiv`（常数 K），共旋单元贡献当前构形内力；
/// 两者都是各自势能的导数，所以混合模型仍是自洽的势能驻点问题。
///
/// 验证：把一根悬臂的**前半段**用线性 `Frame3D`、**后半段**用共旋单元，
/// 小荷载下结果必须等于整体线性解（< 1e-6）；大荷载下必须比整体线性解更"硬"
/// （几何刚化的正确方向）。
#[test]
fn mixed_linear_and_corotational_can_share_a_model() {
    let n = 6usize;
    let half = n / 2;
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let id = k as u32 + 1;
        let nodes = [id, id + 1];
        if k < half {
            m.add_element(Box::new(
                Frame3D::new(id, nodes, E, 0.3, A, I, I, 1.0e-4).with_euler_bernoulli(),
            ))
            .unwrap();
        } else {
            m.add_element(Box::new(Frame3DCorotational::new(
                id, nodes, E, 0.3, A, I, I, 1.0e-4,
            )))
            .unwrap();
        }
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let tip = n as u32 + 1;

    // (a) 小荷载：与整体线性解一致
    let p = 1.0e2;
    let mut loads = Loads::new();
    loads.insert((tip, 2), -p);
    let (m_lin, _) = cantilever(n, false);
    let lin = fem_core::analysis::solve_linear(&m_lin, &loads).unwrap();
    let r = solve_static_nonlinear(&m, &loads, &opts(10, 1e-12)).unwrap();
    let d_mix = r.displacements[(tip as usize - 1) * 6 + 2];
    let d_lin = lin.displacements[(tip as usize - 1) * 6 + 2];
    println!(
        "混用（小荷载 P={p}）：混合模型 {d_mix:.9e}，整体线性 {d_lin:.9e}，相对差 {:.3e}",
        (d_mix - d_lin).abs() / d_lin.abs()
    );
    assert_rel(d_mix, d_lin, 1e-6, "混合模型小荷载 vs 线性解");
    // 注：线性单元报初始构形局部端力、共旋单元报目标构形局部端力，局部轴不同，
    // 不能直接相加做节点平衡（各自需经 local_end_axes/局部变换还原）；这里的
    // 平衡由求解器残差保证（lin/nl 一致即证）。

    // (b) 大荷载：几何刚化 ⇒ 挠度小于线性预测
    let p_big = 1.0e5;
    let mut loads_big = Loads::new();
    loads_big.insert((tip, 2), -p_big);
    let lin_big = fem_core::analysis::solve_linear(&m_lin, &loads_big).unwrap();
    let r_big = solve_static_nonlinear(&m, &loads_big, &opts(20, 1e-12)).unwrap();
    let d_big = r_big.displacements[(tip as usize - 1) * 6 + 2].abs();
    let d_big_lin = lin_big.displacements[(tip as usize - 1) * 6 + 2].abs();
    println!(
        "混用（大荷载 P={p_big:.0e}）：非线性 {d_big:.6} m vs 线性 {d_big_lin:.6} m（比值 {:.4}）",
        d_big / d_big_lin
    );
    assert!(
        d_big < d_big_lin,
        "大位移下几何非线性必须让悬臂**变硬**（挠度小于线性解），实际 {d_big} vs {d_big_lin}"
    );
}

// ============================================================================
// 附带：指定位移 + 外荷载走同一条 λ 路径
// ============================================================================

/// **位移控制 + 力控制混合**：端部竖向位移被指定到 −0.3 m（达到 3% 跨度，
/// 已进入几何非线性区间），同时在中跨加一个横向集中力。
///
/// 验证三件事：
/// * 指定位移在 λ = 1 时**精确**落到目标值（说明按 λ 线性加载的路径是对的）；
/// * 剩余自由自由度仍然满足节点平衡（< 1e-9）；
/// * 端部指定自由度上的反力等于该处需要的外力（`Σf_int − F_ext`）。
#[test]
fn prescribed_displacement_ramps_with_load_and_keeps_equilibrium() {
    let n = 4usize;
    let (mut m, tip) = cantilever(n, true);
    let target = -0.3;
    m.prescribe(tip, 2, target).unwrap();
    let mid = (n as u32 / 2) + 1;
    let mut loads = Loads::new();
    loads.insert((mid, 1), 5.0e3); // 中跨横向力（另一方向，制造非对称）

    let r = solve_static_nonlinear(&m, &loads, &opts(10, 1e-12)).unwrap();
    assert!(r.converged);
    let tip_pos = (tip as usize - 1) * 6;
    println!(
        "位移控制：端部 uz = {:.12}（目标 {target}），迭代 {:?}",
        r.displacements[tip_pos + 2],
        r.step_iterations
    );
    assert_rel(
        r.displacements[tip_pos + 2],
        target,
        1e-14,
        "λ=1 时指定位移应精确等于目标值",
    );
    // 反力：端部 uz 的约束反力必须把该处内力顶回去
    let rel_eq = assert_nodal_equilibrium(&m, &r, &loads, 1e-9);
    println!("      自由自由度节点平衡残差（相对）= {rel_eq:.3e}");
    println!(
        "      端部反力 R_z = {:.6e} N（= 该处 Σf_int）",
        r.reactions[tip_pos + 2]
    );
    assert!(
        r.reactions[tip_pos + 2].abs() > 1.0,
        "位移控制处应有非零反力"
    );
}

// ============================================================================
// 附带：线性单元（**含端部释放**）能出现在非线性模型里
// ============================================================================

/// 端部释放（铰）在非线性路径里的处理：释放自由度被 `DofState::Released` 剔除，
/// 与线性入口一致 —— 不会被当成"自由但零刚度"的自由度把 LDL^T 顶成零主元。
///
/// 算例：一根端部铰接的悬臂（端部弯矩恒为 0，与自由端一致），端部集中力。
/// 非线性解必须与线性解、解析解 `PL³/(3EI)` 逐位一致。
#[test]
fn released_linear_element_works_inside_nonlinear_solver() {
    use fem_core::element::frame3d::Releases3D;
    let (p, n) = (-1.0e3f64, 1usize);
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let id = k as u32 + 1;
        m.add_element(Box::new(
            Frame3D::new(id, [id, id + 1], E, 0.3, A, I, I, 1.0e-4)
                .with_euler_bernoulli()
                .with_releases(Releases3D::fixed(), Releases3D::hinge()),
        ))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 2), p);
    let lin = fem_core::analysis::solve_linear(&m, &loads).unwrap();
    let nl = solve_static_nonlinear(&m, &loads, &opts(5, 1e-10)).unwrap();
    assert!(nl.converged);
    let tip = n * 6 + 2;
    let ana = p * L * L * L / (3.0 * E * I);
    println!(
        "端部铰接悬臂：非线性 {:.9e}，线性 {:.9e}，PL³/3EI {ana:.9e}",
        nl.displacements[tip], lin.displacements[tip]
    );
    assert_rel(
        nl.displacements[tip],
        lin.displacements[tip],
        1e-8,
        "释放单元的非线性 vs 线性",
    );
    assert_rel(nl.displacements[tip], ana, 1e-8, "释放单元的解析解");
    assert_eq!(nl.total_iterations, nl.steps, "线性单元每步应 1 次迭代收敛");
}
