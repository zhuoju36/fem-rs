//! **弧长法验收测试**：与三组经典基准算例对拍。
//!
//! 几何/材料/约束与 `tests/nonlinear_benchmarks.rs` 完全一致（同一套构造代码的
//! 副本，见该文件的注释与文献出处）。区别只是求解入口换成
//! [`solve_arc_length`]：它把载荷因子 `λ` 当未知量，跟踪越过极限点的完整路径。
//!
//! 本文件验收：
//!
//! 1. **Williams 翻转架**：完整追踪（极限点 → 下降段 → 二次上升），与位移控制
//!    扫出的 `P_first` 对拍；
//! 2. **两杆浅拱**：越过闭合解 `P_cr` 并追到下降段（逐点与闭合解对拍）；
//! 3. **Lee 框架（NAFEMS NL7）**：极限点前后都可追踪，`P_lim` 与 NAFEMS 对拍；
//! 4. **无极限点的 30% 悬臂**：弧长法与载荷控制结果一致（< 1e-6）；
//! 5. **路径连续性**：相邻点距离、弧长达成率、相邻距离比（不会静默跳支）；
//! 6. **错误/边界**：无自由自由度、零参考荷载、非零指定位移、非法 psi 显式报错。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions, ArcLengthResult};
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

// ---------------------------------------------------------------------------
// 通用工具
// ---------------------------------------------------------------------------

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = rel_err(actual, expected);
    assert!(
        e <= tol,
        "{what}: 实际 {actual:.10e}，期望 {expected:.10e}，相对误差 {e:.3e} > {tol:.1e}"
    );
}

fn arc_opts(max_steps: usize, max_iter: usize, psi: f64) -> ArcLengthOptions {
    ArcLengthOptions {
        max_steps,
        max_iter,
        psi,
        ..Default::default()
    }
}

fn nl_opts(load_steps: usize, max_iter: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        max_iter,
        ..Default::default()
    }
}

/// 由弧长法路径拼出的 `(λ, 加载方向位移)` 点。
#[derive(Debug, Clone, Copy)]
struct Pt {
    lambda: f64,
    /// 向下为正的加载方向位移
    disp: f64,
    iters: usize,
}

fn pt_path(r: &ArcLengthResult, model: &Model, node: u32, comp: usize, sign: f64) -> Vec<Pt> {
    let pos = model.node_pos(node).unwrap();
    let dof = model.dof_index(pos, comp);
    r.path
        .iter()
        .map(|p| Pt {
            lambda: p.load_factor,
            disp: sign * p.displacements[dof],
            iters: p.iterations,
        })
        .collect()
}

/// 路径上**首个**局部极大（snap-through 的载荷极限点）及其位移、下标。
///
/// ⚠️ 不能用全程 `max(λ)`：越过极限点后结构在远分支上会**二次上升**（浅拱的
/// 对称段甚至能把 P 抬到远高于 P_cr），全程最大值不是极限点。基准测试里
/// `first_limit_point` 也是同样口径。
fn first_lambda_max(path: &[Pt]) -> (f64, f64, usize) {
    let mut best = (path[0].lambda, path[0].disp, 0usize);
    for (k, w) in path.windows(2).enumerate() {
        if w[0].lambda > best.0 {
            best = (w[0].lambda, w[0].disp, k);
        }
        if w[1].lambda < w[0].lambda {
            // 第一次下降：峰值就是此前（含当前）最大
            return if w[0].lambda >= best.0 {
                (w[0].lambda, w[0].disp, k)
            } else {
                best
            };
        }
    }
    best
}

/// 用路径上**离散 λ 峰附近的三点**做二次插值，估计真实载荷极限点 `(λ*, u*)`。
///
/// 极限点夹在两个路径点之间，离散最大点**必然偏低**（误差 ∝ 步长²）。这与
/// 基准做法一致：Abaqus/NAFEMS NL7 文档明确说参考值 "interpolated from the two
/// nearest points available"。这里用三点抛物线（比两点线性更贴合峰值）。
///
/// 只适用于极值点邻域 `u` 单调的情形（snap-through 的载荷极限点满足）。
fn limit_point_quadratic(path: &[Pt], idx: usize) -> (f64, f64) {
    if idx == 0 || idx + 1 >= path.len() {
        return (path[idx].lambda, path[idx].disp);
    }
    let (u0, l0) = (path[idx - 1].disp, path[idx - 1].lambda);
    let (u1, l1) = (path[idx].disp, path[idx].lambda);
    let (u2, l2) = (path[idx + 1].disp, path[idx + 1].lambda);
    let (d01, d12, d02) = (u1 - u0, u2 - u1, u2 - u0);
    if d01.abs() < 1e-300 || d12.abs() < 1e-300 || d02.abs() < 1e-300 {
        return (l1, u1);
    }
    let a = ((l2 - l1) / d12 - (l1 - l0) / d01) / d02;
    if a >= 0.0 {
        // 三点不构成"开口向下"的抛物线（峰值落在区间外/近线性）⇒ 退回离散点
        return (l1, u1);
    }
    let b = (l1 - l0) / d01 - a * (u0 + u1);
    let u_star = -b / (2.0 * a);
    let c = l0 - a * u0 * u0 - b * u0;
    let l_star = a * u_star * u_star + b * u_star + c;
    if u_star < u0 || u_star > u2 || !l_star.is_finite() {
        return (l1, u1);
    }
    (l_star, u_star)
}

/// 位移控制扫出的参考 `P(u)` 曲线：`(所需外荷载（向下为正）, 向下位移)`。
fn toggle_sweep(mut t: Toggle, target: f64, steps: usize) -> Vec<(f64, f64)> {
    t.model.prescribe(t.apex, 1, -target).unwrap();
    let r = solve_static_nonlinear(&t.model, &Loads::new(), &nl_opts(steps, 40)).unwrap();
    let dof = t.apex_dof;
    r.step_history
        .iter()
        .map(|s| {
            // 指定自由度上的所需外荷载 = 该自由度内力（无外荷载工况）
            let (f_int, _) = fem_core::analysis::recover_element_forces(&t.model, &s.displacements)
                .expect("recover");
            (-f_int[dof], -s.displacements[dof])
        })
        .collect()
}

/// `(荷载, 位移)` 路径上**首个**局部极大（snap-through 的极限点）。
fn first_max_load(path: &[(f64, f64)]) -> (f64, f64) {
    let mut best = path[0];
    for w in path.windows(2) {
        if w[0].0 > best.0 {
            best = w[0];
        }
        if w[1].0 < w[0].0 {
            return if w[0].0 >= best.0 { w[0] } else { best };
        }
        best = w[0];
    }
    best
}

// ---------------------------------------------------------------------------
// 1. Williams 翻转架（与 nonlinear_benchmarks.rs 同几何）
// ---------------------------------------------------------------------------

const WIL_HALF_SPAN: f64 = 1.5;
const WIL_RISE: f64 = 0.15;
const WIL_E: f64 = 200e9;
const WIL_B: f64 = 0.08;
const WIL_D: f64 = 0.03;
const WIL_AREA: f64 = WIL_B * WIL_D;
const WIL_I: f64 = WIL_B * WIL_D * WIL_D * WIL_D / 12.0;

struct Toggle {
    model: Model,
    apex: u32,
    apex_dof: usize,
}

fn toggle_nodes(m: &mut Model, n: usize) -> (Vec<u32>, u32, u32) {
    let mut nodes = Vec::new();
    let mut id = 1u32;
    for k in 0..=n {
        let f = k as f64 / n as f64;
        m.add_node(id, [-WIL_HALF_SPAN * (1.0 - f), WIL_RISE * f, 0.0])
            .unwrap();
        nodes.push(id);
        id += 1;
    }
    let apex = *nodes.last().unwrap();
    for k in 1..=n {
        let f = k as f64 / n as f64;
        m.add_node(id, [WIL_HALF_SPAN * f, WIL_RISE * (1.0 - f), 0.0])
            .unwrap();
        nodes.push(id);
        id += 1;
    }
    let right = *nodes.last().unwrap();
    (nodes, apex, right)
}

fn build_toggle_2d(n: usize) -> Toggle {
    let mut m = Model::new(3);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid, [w[0], w[1]], WIL_E, WIL_AREA, WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(right, &[0, 1, 2]).unwrap();
    m.fix(apex, &[0]).unwrap(); // 对称
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

fn build_toggle_3d(n: usize) -> Toggle {
    let mut m = Model::new(6);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame3DCorotational::new(
            eid, [w[0], w[1]], WIL_E, 0.0, WIL_AREA, WIL_I, WIL_I, WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(right, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(apex, &[0, 2, 3, 4]).unwrap();
    for id in 2..=right - 1 {
        if id == apex {
            continue;
        }
        m.fix(id, &[2, 3, 4]).unwrap();
    }
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

/// 打印路径（压缩：首、尾与等间隔采样）。
fn print_path(tag: &str, r: &ArcLengthResult, model: &Model, node: u32, comp: usize, sign: f64, every: usize) {
    println!(
        "\n[{tag}] converged={} steps={} iters={} ψ={:.6e} Δs₀={:.6e} failed={} fallback={} time={:.0}ms",
        r.converged, r.steps, r.total_iterations, r.arc_scale, r.initial_radius,
        r.failed_attempts, r.fallback_steps, r.total_ms
    );
    let path = pt_path(r, model, node, comp, sign);
    let n = path.len();
    println!("  k |      λ       | disp(sign) | iters | Δs");
    for (k, p) in path.iter().enumerate() {
        if !(k == 0 || k + 1 == n || (k + 1) % every == 0) {
            continue;
        }
        let ds = if k >= 1 { r.arc_lengths[k - 1] } else { f64::NAN };
        println!(
            "  {:4} | {:+.8} | {:+.6e} | {:5} | {:.3e}",
            k, p.lambda, p.disp, p.iters, ds
        );
    }
    if let Some(f) = &r.failure {
        println!("  failure: {f}");
    }
}

/// 路径连续性判据（验收 5）。
///
/// 每条判据的含义：
///
/// * **C1 每步都真的前进**：相邻点增量 `‖Δu‖² + ψ²Δλ² > 0`（不会原地踏步）；
/// * **C2 增量被弧长约束住**：`0.05·Δs_k ≤ 达成半径 ≤ 2·Δs_k`（回退步允许
///   小于 1，但绝不允许"一步跳到远处"）；
/// * **C3 相邻步长平滑**：`达成半径_k / 达成半径_{k−1} ≤ 4`（自适应每步最多
///   ×1.5，折半 ×0.5；4 倍留足余量）；
/// * **C4 λ 不会无声突变**：`|Δλ| ≤ 2·Δs_k/ψ`（由 C2 推出，单独断言以便报错
///   定位到"载荷因子跳变"）。
///
/// 返回实测的 `(最大增量, 最大半径比, 最小达成率, 最大达成率)`。
fn check_continuity(tag: &str, r: &ArcLengthResult, free_dof: usize) -> (f64, f64, f64, f64) {
    assert!(r.steps >= 2, "{tag}: 至少要 2 步才能判断连续性");
    let psi = r.arc_scale;
    let mut max_inc = 0.0f64;
    let mut max_ratio = 0.0f64;
    let mut min_ach = f64::INFINITY;
    let mut max_ach = 0.0f64;
    let mut prev_inc = 0.0f64;
    let mut max_dlam = 0.0f64;
    for k in 1..r.path.len() {
        let du = r.path[k].displacements[free_dof] - r.path[k - 1].displacements[free_dof];
        let dlam = r.path[k].load_factor - r.path[k - 1].load_factor;
        // 注意：这里用**全自由度**范数（不是单个观测自由度）
        let norm_u: f64 = r.path[k]
            .displacements
            .iter()
            .zip(r.path[k - 1].displacements.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let inc = (norm_u * norm_u + psi * psi * dlam * dlam).sqrt();
        let ds = r.arc_lengths[k - 1];
        assert!(inc > 0.0, "{tag}: 第 {k} 步没有前进（inc = 0）");
        let ach = inc / ds;
        assert!(
            (0.05..=2.0).contains(&ach),
            "{tag}: 第 {k} 步达成半径/请求半径 = {ach:.3e}（应在 [0.05, 2]）"
        );
        assert!(
            (dlam.abs()) <= 2.0 * ds / psi,
            "{tag}: 第 {k} 步 |Δλ| = {:.3e} > 2Δs/ψ = {:.3e}（载荷因子跳变）",
            dlam.abs(),
            2.0 * ds / psi
        );
        max_inc = max_inc.max(norm_u);
        max_dlam = max_dlam.max(dlam.abs());
        min_ach = min_ach.min(ach);
        max_ach = max_ach.max(ach);
        if k >= 2 {
            max_ratio = max_ratio.max(inc / prev_inc);
        }
        prev_inc = inc;
        let _ = du;
    }
    assert!(
        max_ratio <= 4.0,
        "{tag}: 相邻步长比 {max_ratio:.3} > 4（疑似跳支）"
    );
    println!(
        "  [{tag}] 连续性：max‖Δu‖={max_inc:.3e}，max|Δλ|={max_dlam:.3e}，\
         半径达成率∈[{min_ach:.3},{max_ach:.3}]，相邻步长比≤{max_ratio:.3}"
    );
    (max_inc, max_ratio, min_ach, max_ach)
}

// ===========================================================================
// 1. Williams 翻转架
// ===========================================================================

#[test]
fn williams_toggle_arc_length_full_path() {
    // 参考解：位移控制扫出首个极限点（与基准测试同一套 500 步扫法）
    let sweep = toggle_sweep(build_toggle_2d(4), 0.35, 500);
    let (p_first, u_first) = first_max_load(&sweep);
    println!("\n位移控制参考：P_first={p_first:.6e} N @ u={u_first:.6} m");

    // 弧长法：参考荷载 = P_first（λ = 1 即首个极限点附近）
    let t = build_toggle_2d(4);
    let mut loads = Loads::new();
    loads.insert((t.apex, 1), -p_first);
    let o = arc_opts(120, 50, 0.05);
    let r = solve_arc_length(&t.model, &loads, &o).expect("arc-length");
    print_path("Williams 弧长", &r, &t.model, t.apex, 1, -1.0, 8);
    let path = pt_path(&r, &t.model, t.apex, 1, -1.0);

    assert!(r.converged, "应完成 120 步：{:?}", r.failure);
    // 极限荷载：λ_max ≈ 1（参考荷载就是 P_first）
    let (l_disc, u_disc, idx) = first_lambda_max(&path);
    let (l_first, u_at_first) = limit_point_quadratic(&path, idx);
    println!(
        "弧长法：离散 λ_max={l_disc:.6} @ u={u_disc:.6} m；三点二次插值极限点 \
         λ*={l_first:.6} @ u*={u_at_first:.6} m（P={:.4e} N）",
        l_first * p_first
    );
    assert_rel(l_first * p_first, p_first, 0.05, "Williams 首个极限荷载");
    assert_rel(u_at_first, u_first, 0.10, "Williams 极限点位移");
    // 插值应让离散低估改善（或至少不更差）
    assert!(
        l_first >= l_disc * (1.0 - 1e-9),
        "二次插值的峰值不应低于离散峰值"
    );

    // 极限点之后 λ 必须下降（载荷极限点被越过）
    assert!(idx + 1 < path.len(), "λ_max 之后应有路径点");
    let post = &path[idx + 1..];
    let l_min_after = post.iter().fold(f64::INFINITY, |a, p| a.min(p.lambda));
    println!(
        "  下降段：λ 从 {l_first:.5} 降到 {l_min_after:.5}（{:.1}% P_first）",
        100.0 * l_min_after
    );
    assert!(
        l_min_after < 0.5 * l_first,
        "极限点后 λ 应显著下降（至少 50%），实际 {l_min_after:.4}"
    );
    // u=0.20 处 λ 应远低于峰值（与基准 `williams_toggle_snap_through` 同判据）
    let at_020 = post
        .iter()
        .min_by(|a, b| {
            (a.disp - 0.20)
                .abs()
                .partial_cmp(&(b.disp - 0.20).abs())
                .unwrap()
        })
        .unwrap();
    println!(
        "  u={:.4} 处 λ={:.4}（峰值 {l_first:.4}，比值 {:.3}）",
        at_020.disp,
        at_020.lambda,
        at_020.lambda / l_first
    );
    assert!(
        at_020.lambda < 0.2 * l_first,
        "u=0.2 处 λ 应 < 0.2·λ_max，实际 {:.4}",
        at_020.lambda / l_first
    );
    // 二次上升：下降段之后 λ 必须重新上升
    let trough_idx = idx
        + 1
        + post
            .iter()
            .position(|p| p.lambda == l_min_after)
            .unwrap();
    let l_max_after = path[trough_idx.min(path.len() - 1)..]
        .iter()
        .fold(f64::NEG_INFINITY, |a, p| a.max(p.lambda));
    println!("  二次上升：下降段之后 λ 最高回到 {l_max_after:.4}");
    assert!(
        l_max_after > 2.0 * l_min_after.abs().max(1e-30),
        "下降段之后应重新上升，实际 max {l_max_after:.4} vs min {l_min_after:.4}"
    );

    // 连续性
    check_continuity("Williams", &r, t.apex_dof);
    assert!(r.limit_points.len() >= 1, "应识别出载荷极限点");
}

#[test]
fn williams_toggle_arc_length_matches_displacement_control_3d() {
    // 3D 粗网格的位移控制参考：**一次** 40 步的位移加载（λ 与指定位移同步缓升），
    // 逐收敛步恢复"所需外荷载 = 该自由度内力"。3D 共旋单元在 debug 构建下每次
    // 装配 ~10 ms，所以不做 500 步扫法；但必须**缓升**——从 0 一步跳到目标位移
    // 的 Newton 会在极限点后落到远分支，扫不出真实的 P_first（实测会低估 34%）。
    let mut t = build_toggle_3d(2);
    t.model.prescribe(t.apex, 1, -0.07).unwrap();
    let rr = solve_static_nonlinear(&t.model, &Loads::new(), &nl_opts(40, 40)).unwrap();
    let dof = t.apex_dof;
    let sweep: Vec<(f64, f64)> = rr
        .step_history
        .iter()
        .map(|s| {
            let (f_int, _) =
                fem_core::analysis::recover_element_forces(&t.model, &s.displacements).unwrap();
            (-f_int[dof], -s.displacements[dof])
        })
        .collect();
    let (p3, _u3) = first_max_load(&sweep);

    // 3D 弧长
    let t2 = build_toggle_3d(2);
    let mut loads = Loads::new();
    loads.insert((t2.apex, 1), -p3);
    let o = arc_opts(60, 50, 0.05);
    let a = solve_arc_length(&t2.model, &loads, &o).unwrap();
    print_path("Williams 3D 弧长", &a, &t2.model, t2.apex, 1, -1.0, 6);
    let path = pt_path(&a, &t2.model, t2.apex, 1, -1.0);
    let (l_max, _u_max, idx) = first_lambda_max(&path);
    println!("3D：位移控制 P_first={p3:.6e}，弧长法 λ_max={l_max:.6}（P={:.4e}）", l_max * p3);
    assert_rel(l_max * p3, p3, 0.10, "Williams 3D 极限荷载");
    assert!(idx + 1 < path.len());
    let l_min = path[idx + 1..].iter().fold(f64::INFINITY, |a, p| a.min(p.lambda));
    assert!(l_min < 0.5 * l_max, "3D 极限点后应下降，实际 {l_min:.4}");
    check_continuity("Williams3D", &a, t2.apex_dof);
}

// ===========================================================================
// 2. 两杆浅拱（闭合解）
// ===========================================================================

const ARCH_A: f64 = 10.0;
const ARCH_H: f64 = 1.0;
const ARCH_E: f64 = 200e9;
const ARCH_AREA: f64 = 0.01;

fn arch_l0() -> f64 {
    (ARCH_A * ARCH_A + ARCH_H * ARCH_H).sqrt()
}

/// 浅拱闭合解荷载（向下为正）。
fn arch_p(w: f64) -> f64 {
    let l0 = arch_l0();
    let l = (ARCH_A * ARCH_A + (ARCH_H - w) * (ARCH_H - w)).sqrt();
    -2.0 * ARCH_E * ARCH_AREA * (l - l0) * (ARCH_H - w) / (l0 * l)
}

struct Arch {
    model: Model,
    apex: u32,
    apex_dof: usize,
}

fn build_arch(linear: bool) -> Arch {
    let mut m = Model::new(3);
    m.add_node(1, [-ARCH_A, 0.0, 0.0]).unwrap();
    m.add_node(2, [ARCH_A, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, ARCH_H, 0.0]).unwrap();
    for (id, nodes) in [(1u32, [1u32, 3u32]), (2, [2, 3])] {
        if linear {
            m.add_element(Box::new(Truss::new(id, nodes, ARCH_E, ARCH_AREA, 3)))
                .unwrap();
        } else {
            m.add_element(Box::new(TrussCorotational::new(
                id, nodes, ARCH_E, ARCH_AREA, 3,
            )))
            .unwrap();
        }
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1, 2]).unwrap();
    m.fix(3, &[0, 2]).unwrap();
    let pos = m.node_pos(3).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Arch {
        model: m,
        apex: 3,
        apex_dof,
    }
}

/// 闭合解临界点 `(P_cr, w_cr)`（与基准测试同一公式）。
fn arch_critical() -> (f64, f64) {
    let l0 = arch_l0();
    let l_cr = (l0 * ARCH_A * ARCH_A).cbrt();
    let x_cr = (l_cr * l_cr - ARCH_A * ARCH_A).sqrt();
    let p_cr = 2.0 * ARCH_E * ARCH_AREA / l0 * x_cr * (l0 / l_cr - 1.0);
    (p_cr, ARCH_H - x_cr)
}

#[test]
fn arch_arc_length_traces_closed_form() {
    let (p_cr, w_cr) = arch_critical();
    println!("\n浅拱闭合解：P_cr={p_cr:.6e} N，w_cr={w_cr:.6} m");

    let a = build_arch(false);
    let mut loads = Loads::new();
    loads.insert((a.apex, 1), -p_cr); // λ = 1 即临界荷载
    let o = arc_opts(150, 40, 0.1);
    let r = solve_arc_length(&a.model, &loads, &o).expect("arc-length");
    print_path("浅拱弧长", &r, &a.model, a.apex, 1, -1.0, 10);
    let path = pt_path(&r, &a.model, a.apex, 1, -1.0);

    assert!(r.converged, "应完成 150 步：{:?}", r.failure);
    // 1) 极限点：λ_max ≈ 1，w ≈ w_cr（三点二次插值定位，见 limit_point_quadratic）
    let (l_disc, w_disc, idx) = first_lambda_max(&path);
    let (l_max, w_at_max) = limit_point_quadratic(&path, idx);
    println!(
        "弧长法：离散 λ_max={l_disc:.6} @ w={w_disc:.6} m；插值极限点 λ*={l_max:.6} @ w*={w_at_max:.6} m（P={:.6e}）",
        l_max * p_cr
    );
    assert_rel(l_max * p_cr, p_cr, 1e-3, "浅拱极限荷载（闭合解）");
    assert_rel(w_at_max, w_cr, 5e-3, "浅拱极限点位移（闭合解）");

    // 2) 逐点平衡：每个路径点都应精确落在闭合解曲线上（直杆桁架无离散误差）
    let mut worst: (f64, f64, f64) = (0.0, 0.0, 0.0);
    for p in &path {
        // 只检查 w ∈ (0, 1.5) 的区间（超过 1.5 m 后闭合解继续延伸，无需检验）
        if p.disp <= 0.0 || p.disp > 1.5 {
            continue;
        }
        let pa = arch_p(p.disp);
        let e = rel_err(p.lambda * p_cr, pa);
        if e > worst.2 {
            worst = (p.disp, p.lambda * p_cr, e);
        }
    }
    println!(
        "  逐点闭合解：w={:.5} 处 P={:.6e} vs 解析 {:.6e}，最大相对误差 {:.2e}",
        worst.0, worst.1, arch_p(worst.0), worst.2
    );
    assert!(
        worst.2 < 1e-6,
        "弧长法路径点应精确落在闭合解上，最大相对误差 {:.2e}",
        worst.2
    );

    // 3) 越过 P_cr 后追到下降段，并穿过 λ=0（w=h 处 P=0）
    let post = &path[idx + 1..];
    let l_min = post.iter().fold(f64::INFINITY, |a, p| a.min(p.lambda));
    let w_at_min = post
        .iter()
        .min_by(|a, b| a.lambda.partial_cmp(&b.lambda).unwrap())
        .unwrap()
        .disp;
    println!("  下降段：λ 最低 {l_min:.5} @ w={w_at_min:.5} m（闭合解对称点 P=−P_cr @ w=h+x_cr）");
    assert!(
        l_min < -0.5,
        "应追过 λ=0 的对称点并继续到负值，实际 λ_min={l_min:.4}"
    );
    // 下降段覆盖的位移范围应明显超过极限点位移（snap-through 的下降段）
    assert!(w_at_min > w_cr, "下降段应继续增大位移");
    // 4) 连续性
    check_continuity("浅拱", &r, a.apex_dof);
    assert!(!r.limit_points.is_empty(), "应识别出载荷极限点");
}

// ===========================================================================
// 3. Lee 框架（NAFEMS NL7）
// ===========================================================================

const LEE_L: f64 = 1.2;
const LEE_E: f64 = 71.74e9;
const LEE_AREA: f64 = 6.0e-4;
const LEE_I: f64 = 2.0e-8;
const LEE_P_REF: f64 = LEE_E * LEE_I / (LEE_L * LEE_L);
const LEE_REF_LIMIT_LOAD: f64 = 18.552;
const LEE_REF_LIMIT_DISP: f64 = 0.407;

struct LeeFrame {
    model: Model,
    load_node: u32,
    load_dof: usize,
}

fn build_lee(n: usize) -> LeeFrame {
    assert!(n % 5 == 0, "n 需为 5 的倍数");
    let mut m = Model::new(6);
    for k in 0..=n {
        let id = k as u32 + 1;
        m.add_node(id, [0.0, LEE_L * k as f64 / n as f64, 0.0])
            .unwrap();
    }
    let corner = n as u32 + 1;
    for k in 1..=n {
        let id = n as u32 + 1 + k as u32;
        m.add_node(id, [LEE_L * k as f64 / n as f64, LEE_L, 0.0])
            .unwrap();
    }
    let right = 2 * n as u32 + 1;
    let load_node = n as u32 + 1 + (n / 5) as u32;
    let mut eid = 1u32;
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame3DCorotational::new(
            eid, [k + 1, k + 2], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame3DCorotational::new(
            eid, [corner + k, corner + k + 1], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2, 3, 4]).unwrap();
    m.fix(right, &[0, 1, 2, 3, 4]).unwrap();
    for id in 2..=right - 1 {
        m.fix(id, &[2, 3, 4]).unwrap();
    }
    let pos = m.node_pos(load_node).unwrap();
    let load_dof = m.dof_index(pos, 1);
    LeeFrame {
        model: m,
        load_node,
        load_dof,
    }
}

/// 2D 共旋 Lee 框架（与 `nonlinear_benchmarks.rs::build_lee_2d` 同几何）。
///
/// 3D 共旋单元在 debug 构建下每次装配约 0.2 s（能量法数值切线），200 步要
/// 100 s+；2D 共旋单元是解析内力 + 数值切线，快两个量级。2D/3D 单元的一致性
/// 由 `nonlinear_benchmarks.rs::lee_frame_mesh_convergence` 的交叉验证覆盖，
/// 因此弧长法验收用 2D n=20（极限荷载 18.581，与 NAFEMS 差 0.16%）。
fn build_lee_2d(n: usize) -> LeeFrame {
    assert!(n % 5 == 0);
    let mut m = Model::new(3);
    for k in 0..=n {
        let id = k as u32 + 1;
        m.add_node(id, [0.0, LEE_L * k as f64 / n as f64, 0.0])
            .unwrap();
    }
    let corner = n as u32 + 1;
    for k in 1..=n {
        let id = n as u32 + 1 + k as u32;
        m.add_node(id, [LEE_L * k as f64 / n as f64, LEE_L, 0.0])
            .unwrap();
    }
    let right = 2 * n as u32 + 1;
    let load_node = n as u32 + 1 + (n / 5) as u32;
    let mut eid = 1u32;
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid,
            [k + 1, k + 2],
            LEE_E,
            LEE_AREA,
            LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid,
            [corner + k, corner + k + 1],
            LEE_E,
            LEE_AREA,
            LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(right, &[0, 1]).unwrap();
    let pos = m.node_pos(load_node).unwrap();
    let load_dof = m.dof_index(pos, 1);
    LeeFrame {
        model: m,
        load_node,
        load_dof,
    }
}

#[test]
fn lee_frame_arc_length_full_path() {
    // 2D 共旋 n=20：极限荷载 18.580（NAFEMS 18.552，0.15%）。n=10 只有
    // 18.660（0.58%），超出 0.5% 容差，故用 n=20。
    let n = 20;
    let lee = build_lee_2d(n);
    let mut loads = Loads::new();
    // 参考荷载 = P_ref（λ 即归一化荷载 P·L²/(EI)）
    loads.insert((lee.load_node, 1), -LEE_P_REF);
    let o = arc_opts(200, 60, 1.0);
    let r = solve_arc_length(&lee.model, &loads, &o).expect("arc-length");
    print_path("Lee 弧长", &r, &lee.model, lee.load_node, 1, -1.0, 20);
    let path = pt_path(&r, &lee.model, lee.load_node, 1, -1.0);

    assert!(r.converged, "应完成 200 步：{:?}", r.failure);
    let (l_disc, _u_disc, idx) = first_lambda_max(&path);
    let (l_max, u_lim) = limit_point_quadratic(&path, idx);
    let load_n = l_max; // 参考荷载就是 P_ref
    println!(
        "  Lee 极限点：离散 λ_max={l_disc:.4} @ u/L={:.5}；插值 λ*={load_n:.4} @ u_y/L={:.5}",
        _u_disc / LEE_L,
        u_lim / LEE_L
    );
    println!("  NAFEMS 参考：归一化 {LEE_REF_LIMIT_LOAD:.3}，u_y/L={LEE_REF_LIMIT_DISP:.3}");
    // 0.5% 容差（NAFEMS 参考）；实测 n=20 时 0.16%
    assert_rel(load_n, LEE_REF_LIMIT_LOAD, 5e-3, "Lee 极限荷载（0.5%）");
    assert_rel(u_lim / LEE_L, LEE_REF_LIMIT_DISP, 1e-2, "Lee 极限点位移");

    // ---- 与基准的**位移控制**入口对拍极限点：两条完全不同的路径走同一点 ----
    let dc = {
        let mut m = build_lee_2d(n);
        m.model.prescribe(m.load_node, 1, -0.50).unwrap();
        let rr = solve_static_nonlinear(&m.model, &Loads::new(), &nl_opts(30, 40)).unwrap();
        let dof = m.load_dof;
        let mut best = (f64::NEG_INFINITY, 0.0f64);
        for s in &rr.step_history {
            let (f_int, _) =
                fem_core::analysis::recover_element_forces(&m.model, &s.displacements).unwrap();
            let p = -f_int[dof] / LEE_P_REF;
            if p > best.0 {
                best = (p, -s.displacements[dof] / LEE_L);
            }
        }
        best
    };
    println!(
        "  位移控制（prescribe 0.5 m，30 步）极限点：归一化 {:.4}，u_y/L={:.5}",
        dc.0, dc.1
    );
    assert_rel(load_n, dc.0, 5e-3, "Lee 弧长 vs 位移控制的极限荷载");
    assert_rel(u_lim / LEE_L, dc.1, 1e-2, "Lee 弧长 vs 位移控制的极限点位移");

    // ---- 极限点之后：λ 必须下降，并且出现 snap-back（u 折返）----
    assert!(idx > 3, "极限点之前应有足够多的路径点（实际 {idx}）");
    let post = &path[idx + 1..];
    let l_min = post.iter().fold(f64::INFINITY, |a, p| a.min(p.lambda));
    println!(
        "  下降段 λ 最低 {l_min:.4}（峰值的 {:.1}%），跨过 λ=0 ⇒ 远分支",
        100.0 * l_min / l_max
    );
    assert!(l_min < -5.0, "Lee 框架极限点后 λ 应显著下降（实测约 −9.5）");
    // u 折返：位移先增后减（**第一个**局部极大），再减后增（局部极小）= snap-back。
    // 注意不能用全程最大：穿过折返后 u 会继续增大到 0.8+，全局最大在路径末尾。
    let u_seq: Vec<f64> = path.iter().map(|p| p.disp).collect();
    let local_max = (idx + 1..u_seq.len() - 1)
        .find(|&k| u_seq[k] > u_seq[k - 1] && u_seq[k] >= u_seq[k + 1])
        .expect("极限点之后应出现 u 的局部极大（snap-back 折返）");
    let local_min = (local_max + 1..u_seq.len() - 1)
        .find(|&k| u_seq[k] < u_seq[k - 1] && u_seq[k] <= u_seq[k + 1])
        .expect("u 局部极大之后应出现局部极小（折返回来）");
    println!(
        "  snap-back：u_y/L 局部极大 {:.4}（第 {local_max} 点）→ 局部极小 {:.4}（第 {local_min} 点）",
        u_seq[local_max] / LEE_L,
        u_seq[local_min] / LEE_L
    );
    assert!(
        u_seq[local_max] / LEE_L > 0.45,
        "折返前的 u 应为较大位移（实际 {:.4}）",
        u_seq[local_max] / LEE_L
    );
    assert!(
        u_seq[local_min] / LEE_L < u_seq[local_max] / LEE_L - 0.05,
        "u 折返幅度应显著"
    );

    // ---- NAFEMS 第二参考点 (31.887, u/L=0.784)：路径必须穿过它 ----
    let mut bracket: Option<(f64, f64, f64, f64)> = None;
    for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.lambda < 31.887 && b.lambda > 31.887 {
            bracket = Some((a.lambda, a.disp / LEE_L, b.lambda, b.disp / LEE_L));
            break;
        }
    }
    let (la, ua, lb, ub) = bracket.expect("路径应穿过 NAFEMS 第二参考点附近（λ=31.887）");
    let u_interp = ua + (31.887 - la) / (lb - la) * (ub - ua);
    println!(
        "  第二参考点：路径在 λ∈[{la:.2},{lb:.2}]、u_y/L∈[{ua:.4},{ub:.4}] 之间穿过；         在 λ=31.887 处线性插值 u_y/L={u_interp:.4}（NAFEMS 0.784）"
    );
    assert!(
        (0.75..0.83).contains(&ua) && (0.75..0.83).contains(&ub),
        "穿越位置应在 u_y/L≈0.784 附近"
    );
    assert_rel(u_interp, 0.784, 3e-2, "Lee 第二参考点 u/L 插值");
    check_continuity("Lee", &r, lee.load_dof);
}

#[test]
fn arch_non_adaptive_keeps_radius_and_defaults() {
    // 缺省值约定
    let d = ArcLengthOptions::default();
    assert_eq!(d.max_steps, 100);
    assert_eq!(d.max_iter, 50);
    assert_eq!(d.tol, 1e-8);
    assert!(d.adaptive);
    assert!(d.psi > 0.0);

    // adaptive = false：半径恒定（前几步远离极限点，必然收敛）
    let (p_cr, _) = arch_critical();
    let a = build_arch(false);
    let mut loads = Loads::new();
    loads.insert((a.apex, 1), -p_cr);
    let mut o = arc_opts(5, 40, 0.02);
    o.adaptive = false;
    let r = solve_arc_length(&a.model, &loads, &o).unwrap();
    assert!(r.converged, "{:?}", r.failure);
    assert_eq!(r.steps, 5);
    for (k, &ds) in r.arc_lengths.iter().enumerate() {
        assert!(
            (ds - r.initial_radius).abs() <= 1e-14 * r.initial_radius,
            "非自适应第 {} 步半径 {ds:.6e} ≠ 初始 {:.6e}",
            k + 1,
            r.initial_radius
        );
    }
    println!(
        "\n非自适应：{} 步半径恒为 {:.6e}（λ={:.6}→{:.6}）",
        r.steps, r.initial_radius, r.path[0].load_factor, r.path[r.steps].load_factor
    );
}

// ===========================================================================
// 4. 无极限点的 30% 悬臂：与载荷控制一致
// ===========================================================================

const CANT_E: f64 = 2.0e11;
const CANT_A: f64 = 0.01;
const CANT_I: f64 = 1.0e-4;
const CANT_L: f64 = 10.0;

fn build_cantilever(n: usize) -> Model {
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * CANT_L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame3DCorotational::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            CANT_E,
            0.0,
            CANT_A,
            CANT_I,
            CANT_I,
            1.0e-4,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

#[test]
fn cantilever_arc_length_matches_load_control() {
    // 大挠度悬臂（无极限点）：P=−3e5 N 在 λ=1 时端部挠度约 0.41L —— 比 30% 更
    // 非线性，用作"无极限点"对照更严格。两种控制方式必须在**同一载荷水平**
    // 上给出同一平衡解（它们解的是同一个平衡方程）。
    let n = 10;
    let load = -3.0e5; // N，约 30% L 的端部挠度
    let tip = (n + 1) as u32;
    let tip_dof = {
        let m = build_cantilever(n);
        let pos = m.node_pos(tip).unwrap();
        m.dof_index(pos, 2)
    };

    let m1 = build_cantilever(n);
    let mut loads = Loads::new();
    loads.insert((tip, 2), load);
    let lc = solve_static_nonlinear(&m1, &loads, &nl_opts(20, 50)).unwrap();
    let u_lc = lc.displacements.clone();

    let m2 = build_cantilever(n);
    let r = solve_arc_length(&m2, &loads, &arc_opts(6, 50, 0.1)).unwrap();
    print_path("30% 悬臂弧长", &r, &m2, tip, 2, -1.0, 1);
    assert!(r.converged, "{:?}", r.failure);

    // 弧长法不瞄准 λ=1：取最后一点，并用**同一 λ_last** 做一次载荷控制对比
    let last = r.path.last().unwrap();
    let lam_last = last.load_factor;
    println!(
        "  弧长末态 λ={lam_last:.8}，u_tip={:.10e} m；载荷控制（λ={lam_last:.8}）u_tip={:.10e}",
        last.displacements[tip_dof],
        u_lc[tip_dof]
    );
    // 同一 λ 下的载荷控制解
    let m3 = build_cantilever(n);
    let mut loads3 = Loads::new();
    loads3.insert((tip, 2), lam_last * load);
    let lc2 = solve_static_nonlinear(&m3, &loads3, &nl_opts(20, 50)).unwrap();
    let scale = lc2
        .displacements
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()))
        .max(1e-30);
    let mut max_diff = 0.0f64;
    for i in 0..lc2.displacements.len() {
        max_diff = max_diff.max((last.displacements[i] - lc2.displacements[i]).abs());
    }
    println!(
        "  同一 λ 下弧长 vs 载荷控制：max|Δu|={max_diff:.3e} m（位移量级 {scale:.3e}），\
         相对 {:.3e}",
        max_diff / scale
    );
    assert!(
        max_diff / scale < 1e-6,
        "弧长与载荷控制的相对差 {:.3e} 应 < 1e-6",
        max_diff / scale
    );
    // 单调路径：λ 单调不减、没有极限点
    let lams: Vec<f64> = r.path.iter().map(|p| p.load_factor).collect();
    assert!(
        lams.windows(2).all(|w| w[1] >= w[0]),
        "无极限点算例的 λ 应单调不减"
    );
    assert!(r.limit_points.is_empty(), "无极限点算例不应报告极限点");
    assert!(!r.instability_detected, "单轴拉伸型悬臂不应检测到失稳");
    // 与 20 步载荷控制结果也一致（λ_last 接近 1 时）
    println!(
        "  λ_last 与 1 的偏差：{:.3e}；载荷控制 λ=1 的 u_tip={:.10e}",
        (lam_last - 1.0).abs(),
        u_lc[tip_dof]
    );
}

#[test]
fn cantilever_small_load_arc_length_matches_linear() {
    // 小荷载：弧长法本身不瞄准 λ=1，因此取它**最后一站**的 λ，然后
    //   (a) 用载荷控制在同一 λ 上再解一次 —— 两者解的是同一个平衡方程；
    //   (b) 与线性解 λ·u_lin 对比 —— 差异应是**物理**几何非线性 O((u/L)²)，
    //       不是求解器误差（所以容差 1e-4，实测 ~3e-5）。
    let n = 8;
    let tip = (n + 1) as u32;
    let load = -1.0e3;
    let lin = {
        let m = build_cantilever(n);
        let mut loads = Loads::new();
        loads.insert((tip, 2), load);
        solve_linear(&m, &loads).unwrap()
    };
    let m = build_cantilever(n);
    let lin_dof = {
        let pos = m.node_pos(tip).unwrap();
        m.dof_index(pos, 2)
    };
    let mut loads = Loads::new();
    loads.insert((tip, 2), load);
    let r = solve_arc_length(&m, &loads, &arc_opts(3, 40, 0.01)).unwrap();
    let last = r.path.last().unwrap();
    let lam = last.load_factor;
    let u_arc = last.displacements[lin_dof];
    let u_lin = lin.displacements[lin_dof] * lam;

    let m2 = build_cantilever(n);
    let mut loads2 = Loads::new();
    loads2.insert((tip, 2), lam * load);
    let lc = solve_static_nonlinear(&m2, &loads2, &nl_opts(10, 40)).unwrap();
    let scale = lc
        .displacements
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()))
        .max(1e-30);
    let mut max_diff = 0.0f64;
    for i in 0..lc.displacements.len() {
        max_diff = max_diff.max((last.displacements[i] - lc.displacements[i]).abs());
    }
    println!(
        "\n小荷载悬臂：弧长末态 λ={lam:.6}，u_tip={u_arc:.10e}；\n  \
         同一 λ 载荷控制 u_tip={:.10e}（max|Δu|/量级 = {:.2e}）；\n  \
         线性解 λ·u_lin={u_lin:.10e}（相对差 {:.2e}，物理几何非线性 O((u/L)²)）",
        lc.displacements[lin_dof],
        max_diff / scale,
        rel_err(u_arc, u_lin)
    );
    assert!(
        max_diff / scale < 1e-6,
        "弧长与载荷控制（同一 λ）相对差 {:.2e} 应 < 1e-6",
        max_diff / scale
    );
    assert_rel(u_arc, u_lin, 1e-4, "小荷载弧长 vs 线性（物理非线性 ≤1e-4）");
    assert!(r.limit_points.is_empty(), "小荷载单调路径不应有极限点");
}

// ===========================================================================
// 6. 错误 / 边界
// ===========================================================================

#[test]
fn errors_are_actionable() {
    // 1) 没有自由自由度
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], 2e11, 0.01, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1.0);
    let e = solve_arc_length(&m, &loads, &arc_opts(10, 20, 0.1)).unwrap_err();
    println!("无自由自由度：{e}");
    assert!(matches!(e, fem_core::FemError::Invalid(_)), "{e}");

    // 2) 参考荷载为零
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], 2e11, 0.01, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    let e = solve_arc_length(&m, &Loads::new(), &arc_opts(10, 20, 0.1)).unwrap_err();
    println!("零参考荷载：{e}");
    assert!(matches!(e, fem_core::FemError::Invalid(_)), "{e}");

    // 3) 非零指定位移显式拒绝
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], 2e11, 0.01, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.prescribe(2, 0, 0.01).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1.0);
    let e = solve_arc_length(&m, &loads, &arc_opts(10, 20, 0.1)).unwrap_err();
    println!("非零指定位移：{e}");
    let msg = format!("{e}");
    assert!(msg.contains("指定位移"), "{msg}");

    // 4) 非法 psi
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], 2e11, 0.01, 3)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1.0);
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let e = solve_arc_length(&m, &loads, &arc_opts(10, 20, bad)).unwrap_err();
        println!("psi={bad}：{e}");
        assert!(format!("{e}").contains("psi"), "{e}");
    }

    // 5) 初始切线奇异（机构）：两节点 + 无约束的悬空杆
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], 2e11, 0.01, 3)))
        .unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1.0);
    match solve_arc_length(&m, &loads, &arc_opts(10, 20, 0.1)) {
        Err(e) => println!("初始切线奇异：{e}"),
        Ok(r) => println!("初始切线奇异但返回 Ok：steps={} failure={:?}", r.steps, r.failure),
    }
}

#[test]
fn tiny_max_steps_returns_initial_point_only() {
    let t = build_toggle_2d(2);
    let mut loads = Loads::new();
    loads.insert((t.apex, 1), -100.0);
    let r = solve_arc_length(&t.model, &loads, &arc_opts(0, 20, 0.1)).unwrap();
    assert_eq!(r.steps, 0);
    assert_eq!(r.path.len(), 1);
    assert_eq!(r.path[0].load_factor, 0.0);
    assert!(r.converged);
}
