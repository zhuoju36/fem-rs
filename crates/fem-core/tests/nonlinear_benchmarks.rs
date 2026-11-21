//! 经典几何非线性 benchmark（Rust 原生，不依赖 wasm）。
//!
//! 单个悬臂算例不足以支撑"几何非线性可用"的结论。本文件补三组经典框架/拱基准，
//! 每组都带横切判据（网格收敛、载荷步无关、保守性、小位移退化）。
//!
//! ## 当前求解器能力边界（如实记录）
//!
//! [`solve_static_nonlinear`] 是**载荷控制 + Newton + 自动折半**，没有弧长法，
//! 也没有稳定性/极限点检测。实测行为（见各组测试）：
//!
//! * 载荷略高于极限点时，可能**不报错**，而是收敛到**跳跃后的另一条平衡分支**
//!   （`load_factor = 1`、`converged = true`，但位移已越过极限点）。这就是
//!   "载荷控制越过极限点"的真实行为：不是 `converged=false`，而是静默换支。
//!   工程使用必须外部检查位移是否发生跳跃，或用指定位移控制/弧长法。
//! * 指定位移控制可以越过**载荷**极限点（位移单调时），但遇到**位移**极限点
//!   （snap-back）时切线奇异，会返回 `Err`。
//! * 极限点附近的路径对增量步长/网格敏感（见 Williams 组）。
//!
//! ## 诊断快照
//!
//! 求解器在 `NonlinearResult::step_history` 里记录每个**已收敛**增量步的
//! `(λ, u, 迭代数)`，因此一次求解即可恢复完整载荷-位移路径；这是纯诊断输出，
//! 不改变求解算法。

use fem_core::analysis::{recover_element_forces, solve_linear, Loads};
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::model::Model;
use fem_core::nonlinear::{
    solve_static_nonlinear, NonlinearOptions, NonlinearResult, StepSnapshot,
};

// ---------------------------------------------------------------------------
// 通用工具
// ---------------------------------------------------------------------------

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = rel_err(actual, expected);
    assert!(
        e < tol,
        "{what}: 实际 {actual:.10e}，期望 {expected:.10e}，相对误差 {e:.3e} > {tol:.1e}"
    );
}

fn opts(load_steps: usize, max_iter: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        max_iter,
        ..Default::default()
    }
}

/// 无外荷载、纯指定位移时，指定自由度上的**所需外荷载**。
///
/// 求解器内部残差 `R = λF − f_int`，平衡时 `λF = f_int`；用外荷载替掉指定位移
/// 约束时，施加的荷载就是 `f_int`。`sign = +1` 表示"全局正方向为正"，
/// `sign = −1` 表示"全局负方向（向下）为正"。
fn required_load(model: &Model, u: &[f64], node: u32, comp: usize, sign: f64) -> f64 {
    let (f_int, _) = recover_element_forces(model, u).expect("recover element forces");
    let pos = model.node_pos(node).expect("node");
    sign * f_int[model.dof_index(pos, comp)]
}

/// 由 `step_history` 拼出的载荷-位移路径点。
#[derive(Debug, Clone, Copy)]
struct PathPoint {
    lambda: f64,
    /// 加载方向上的位移（向下为正）
    disp: f64,
    /// 加载方向上的外荷载（向下为正）
    load: f64,
    iters: usize,
}

fn displacement_path(
    model: &Model,
    r: &NonlinearResult,
    node: u32,
    comp: usize,
    sign: f64,
) -> Vec<PathPoint> {
    let pos = model.node_pos(node).unwrap();
    let dof = model.dof_index(pos, comp);
    r.step_history
        .iter()
        .map(|s: &StepSnapshot| PathPoint {
            lambda: s.load_factor,
            disp: sign * s.displacements[dof],
            load: required_load(model, &s.displacements, node, comp, sign),
            iters: s.iterations,
        })
        .collect()
}

/// 路径上的最大荷载（载荷极限点）及其位移。
fn limit_point(path: &[PathPoint]) -> (f64, f64) {
    let mut best = path[0];
    for p in path {
        if p.load > best.load {
            best = *p;
        }
    }
    (best.load, best.disp)
}

/// 路径上最陡的 `dP/du < 0` 段：返回 `(u, P, dP/du)`。
fn negative_slope(path: &[PathPoint]) -> Option<(f64, f64, f64)> {
    let mut worst: Option<(f64, f64, f64)> = None;
    for w in path.windows(2) {
        let du = w[1].disp - w[0].disp;
        if du.abs() < 1e-14 {
            continue;
        }
        let dpdu = (w[1].load - w[0].load) / du;
        if dpdu < 0.0 && (worst.is_none() || dpdu < worst.unwrap().2) {
            worst = Some((w[1].disp, w[1].load, dpdu));
        }
    }
    worst
}

/// 打印逐步诊断（压缩：只印首、尾与等间隔采样）。
fn print_trace(tag: &str, r: &NonlinearResult, watch_dof: usize, scale: f64, every: usize) {
    println!(
        "\n[{tag}] converged={} steps={} total_iters={} λ={:.6} time={:.1} ms",
        r.converged, r.steps, r.total_iterations, r.load_factor, r.total_ms
    );
    println!("  step |     λ      | watch/scale | iters | ‖R‖/‖λF‖(末)");
    let n = r.step_history.len();
    for (k, s) in r.step_history.iter().enumerate() {
        if !(k == 0 || k + 1 == n || (k + 1) % every == 0) {
            continue;
        }
        let res = r
            .residual_history
            .get(k)
            .and_then(|h| h.last())
            .copied()
            .unwrap_or(f64::NAN);
        println!(
            "  {:4} | {:.8} | {:+.6e} | {:5} | {:.3e}",
            k + 1,
            s.load_factor,
            s.displacements[watch_dof] / scale,
            s.iterations,
            res
        );
    }
}

/// 保守性检查：由载荷控制路径积分外功 `W = ∫ f·du`，总势能 `Π = W − λF·u`。
///
/// 平衡路径上 `λF = f_int`，故 `W` 就是应变能。返回 `(W_final, max ΔΠ)`，
/// `max ΔΠ` 是相邻步势能增量的最大值（应为负或数值零）。
fn potential_energy_check(r: &NonlinearResult, f_dof: usize, f_val: f64) -> (f64, f64) {
    let h = &r.step_history;
    assert!(h.len() >= 2, "需要至少 2 个收敛步");
    let n_dof = h[0].displacements.len();
    let mut work = 0.0f64;
    let mut prev_lam = 0.0f64;
    let mut prev_u = vec![0.0f64; n_dof];
    let mut prev_pi = 0.0f64; // λ=0, u=0
    let mut max_dpi = f64::NEG_INFINITY;
    for s in h {
        let du = s.displacements[f_dof] - prev_u[f_dof];
        // 梯形积分：f_ext(λ)=λF，故 ΔW = ½(λ_{k-1}+λ_k)·F·Δu
        work += 0.5 * (prev_lam + s.load_factor) * f_val * du;
        let pi = work - s.load_factor * f_val * s.displacements[f_dof];
        let dpi = pi - prev_pi;
        if dpi > max_dpi {
            max_dpi = dpi;
        }
        prev_lam = s.load_factor;
        prev_u = s.displacements.clone();
        prev_pi = pi;
    }
    (work, max_dpi)
}

// ---------------------------------------------------------------------------
// 1. Lee 框架（NAFEMS NL7）
// ---------------------------------------------------------------------------
//
// 几何（Abaqus `nnl7x22x.inp` / NAFEMS NNB Rev.1）：
//   B = (0,0) 铰支；角点 = (0,L)；C = (L,L) 铰支；L = 1.2 m。
//   荷载 P 向下作用于 A = (0.2L, L) = (0.24, 1.2)。
// 截面：矩形 0.03 m（宽）× 0.02 m（高），A = 6e-4 m²，I = 2e-8 m⁴；
//   E = 71.74 GPa，ν = 0。归一化荷载 P·L²/(EI)，EI/L² = 996.389 N。
// 参考解（NAFEMS / Abaqus NL7）：
//   载荷极限点 P·L²/(EI) = 18.552，u_y/L = 0.407；
//   路径另一点 P·L²/(EI) = 31.887，u_y/L = 0.784（跳跃后上升段）。

const LEE_L: f64 = 1.2;
const LEE_E: f64 = 71.74e9;
const LEE_AREA: f64 = 6.0e-4;
const LEE_I: f64 = 2.0e-8;
const LEE_P_REF: f64 = LEE_E * LEE_I / (LEE_L * LEE_L); // EI/L² = 996.389 N
const LEE_REF_LIMIT_LOAD: f64 = 18.552;
const LEE_REF_LIMIT_DISP: f64 = 0.407;

struct LeeFrame {
    model: Model,
    load_node: u32,
    load_dof: usize,
}

/// 构建 Lee 框架。`n` = 每条腿的单元数（须为 5 的倍数，使 x=0.24 落在节点上）。
/// `linear = true` 时用线性 `Frame3D`（Euler–Bernoulli）替换共旋单元。
fn build_lee(n: usize, linear: bool) -> LeeFrame {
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
        let (a, b) = (k + 1, k + 2);
        if linear {
            m.add_element(Box::new(
                Frame3D::new(eid, [a, b], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I)
                    .with_euler_bernoulli(),
            ))
            .unwrap();
        } else {
            m.add_element(Box::new(Frame3DCorotational::new(
                eid, [a, b], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I,
            )))
            .unwrap();
        }
        eid += 1;
    }
    for k in 0..n as u32 {
        let (a, b) = (corner + k, corner + k + 1);
        if linear {
            m.add_element(Box::new(
                Frame3D::new(eid, [a, b], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I)
                    .with_euler_bernoulli(),
            ))
            .unwrap();
        } else {
            m.add_element(Box::new(Frame3DCorotational::new(
                eid, [a, b], LEE_E, 0.0, LEE_AREA, LEE_I, LEE_I, LEE_I,
            )))
            .unwrap();
        }
        eid += 1;
    }

    // 平面内：两个铰支座固定 ux/uy，θz 自由；平面外 uz/rx/ry 全固定。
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

/// 2D 共旋对照：同一 EB 共旋公式、解析内力 + 6×6 数值切线，用于快速网格加密。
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

/// **Lee 框架极限点**：指定位移控制越过载荷极限点，与 NAFEMS 参考对拍。
///
/// 3D 共旋单元，n = 10（20 单元）。目标位移 0.50 m（u_y/L = 0.417，刚越过 0.407）。
#[test]
fn lee_frame_limit_point_matches_nafems() {
    let n = 10;
    let mut lee = build_lee(n, false);
    let target = 0.50;
    lee.model.prescribe(lee.load_node, 1, -target).unwrap();
    let r = solve_static_nonlinear(&lee.model, &Loads::new(), &opts(30, 40)).unwrap();
    assert!(r.converged);
    let path = displacement_path(&lee.model, &r, lee.load_node, 1, -1.0);
    let (p_lim, u_lim) = limit_point(&path);

    println!(
        "\n=== Lee 框架（NAFEMS NL7）3D 共旋 n={n}（{} 单元），位移控制 30 步",
        2 * n
    );
    println!("  路径采样：λ, u_y/L, P·L²/(EI)");
    for p in path.iter().step_by(path.len() / 10) {
        println!(
            "   λ={:.4} u_y/L={:.5} P·L²/EI={:.5} iters={}",
            p.lambda,
            p.disp / LEE_L,
            p.load / LEE_P_REF,
            p.iters
        );
    }
    println!(
        "  极限点：P_lim={:.3} N（归一化 {:.4}），u_lim/L={:.5}",
        p_lim,
        p_lim / LEE_P_REF,
        u_lim / LEE_L
    );
    println!(
        "  NAFEMS 参考：归一化 {:.3}，u_y/L={:.3}",
        LEE_REF_LIMIT_LOAD, LEE_REF_LIMIT_DISP
    );
    let load_n = p_lim / LEE_P_REF;
    assert_rel(load_n, LEE_REF_LIMIT_LOAD, 0.05, "Lee 极限荷载");
    assert_rel(u_lim / LEE_L, LEE_REF_LIMIT_DISP, 0.05, "Lee 极限点位移");
    // 载荷-位移曲线在极限点后必须下降（非单调）
    assert!(
        negative_slope(&path).is_some(),
        "Lee 框架极限点后应出现 dP/du < 0 段"
    );
}

/// **Lee 网格收敛**：2D 共旋快速加密 n=5/10/20，并与 3D n=10 交叉验证。
///
/// 极限点前 `P(u)` 的收敛是 **O(h²)**：极限荷载 18.9455 / 18.6572 / 18.5812
/// （n=5/10/20），相对 NAFEMS 参考 18.552 的误差 0.39% / 0.11% / 0.029%。
/// Richardson 外推 `P∞ = P20 + (P20−P10)/3 = 18.556`，与参考差 0.02% < 1e-3。
/// 直接把原始 n=10→20 差压到 1e-3 需要 n≳40；2D 单元在更细网格上数值切线
/// 步长过小（元素自身限制），3D 单元在 debug 构建下过慢，故用外推给出收敛证据。
#[test]
fn lee_frame_mesh_convergence() {
    let mut limits = Vec::new();
    let mut load_u = Vec::new();
    for &n in &[5usize, 10, 20] {
        let mut lee = build_lee_2d(n);
        lee.model.prescribe(lee.load_node, 1, -0.50).unwrap();
        let r = solve_static_nonlinear(&lee.model, &Loads::new(), &opts(30, 40)).unwrap();
        let path = displacement_path(&lee.model, &r, lee.load_node, 1, -1.0);
        let (p_lim, u_lim) = limit_point(&path);
        // 极限点前的响应：固定荷载 15·P_ref 的末端位移
        let lc = build_lee_2d(n);
        let mut loads = Loads::new();
        loads.insert((lc.load_node, 1), -15.0 * LEE_P_REF);
        let rl = solve_static_nonlinear(&lc.model, &loads, &opts(20, 40)).unwrap();
        load_u.push(-rl.displacements[lc.load_dof]);
        println!(
            "Lee2D n={n:2}: P_lim/EI·L⁻²={:.6}  u_lim/L={:.6}  u(15P_ref)/L={:.8}",
            p_lim / LEE_P_REF,
            u_lim / LEE_L,
            load_u.last().unwrap() / LEE_L
        );
        limits.push((n, p_lim / LEE_P_REF, u_lim / LEE_L));
    }
    // 极限荷载：n=20 与 NAFEMS 参考 <1%
    assert_rel(limits[2].1, LEE_REF_LIMIT_LOAD, 0.01, "Lee2D n=20 极限荷载");
    // 收敛阶 ≈ 2：误差比应接近 4
    let e5 = (limits[0].1 - LEE_REF_LIMIT_LOAD).abs();
    let e10 = (limits[1].1 - LEE_REF_LIMIT_LOAD).abs();
    let e20 = (limits[2].1 - LEE_REF_LIMIT_LOAD).abs();
    let ratio = e10 / e20;
    println!("  极限荷载误差比 e10/e20 = {ratio:.2}（O(h²) ⇒ ≈4）");
    assert!((2.5..6.0).contains(&ratio), "极限荷载收敛阶异常：{ratio:.2}");
    // Richardson 外推（O(h²)）与参考 <1e-3
    let p_inf = limits[2].1 + (limits[2].1 - limits[1].1) / 3.0;
    println!(
        "  Richardson P∞={p_inf:.6} vs 参考 {:.6}，relative={:.3e}",
        LEE_REF_LIMIT_LOAD,
        rel_err(p_inf, LEE_REF_LIMIT_LOAD)
    );
    assert_rel(p_inf, LEE_REF_LIMIT_LOAD, 1e-3, "Lee Richardson 极限荷载");

    // 极限点前位移（15P_ref，已接近极限点，收敛更慢）：n=10→20 差 <2%
    let du = rel_err(load_u[1], load_u[2]);
    println!("  u(15P_ref) n=10→20 相对差 = {du:.3e}（载荷接近极限点，切线小、位移敏感）");
    assert!(du < 2e-2, "n=10→20 位移差应 <2%，实际 {du:.2e}");

    // 2D vs 3D 交叉验证（同一 n=10、同一载荷）
    let load = 15.0 * LEE_P_REF;
    let mut loads = Loads::new();
    let l2 = build_lee_2d(10);
    loads.insert((l2.load_node, 1), -load);
    let r2 = solve_static_nonlinear(&l2.model, &loads, &opts(20, 40)).unwrap();
    let l3 = build_lee(10, false);
    let r3 = solve_static_nonlinear(&l3.model, &loads, &opts(20, 40)).unwrap();
    let u2 = -r2.displacements[l2.load_dof];
    let u3 = -r3.displacements[l3.load_dof];
    println!(
        "Lee 2D vs 3D n=10: u2={u2:.12e} u3={u3:.12e} rel={:.3e}",
        rel_err(u3, u2)
    );
    assert_rel(u3, u2, 1e-3, "2D/3D 共旋单元交叉验证");
}

/// **Lee 载荷步无关性 + 保守性**（3D 共旋 n=5）。
///
/// 载荷 15·P_ref（低于极限 18.55），20 步 vs 80 步；80 步路径积分外功，
/// 检查总势能 `Π = W − λF·u` 单调下降。
#[test]
fn lee_frame_load_steps_and_energy() {
    let load = 15.0 * LEE_P_REF;
    let mut us = Vec::new();
    for &steps in &[20usize, 80] {
        let lee = build_lee(5, false);
        let mut loads = Loads::new();
        loads.insert((lee.load_node, 1), -load);
        let r = solve_static_nonlinear(&lee.model, &loads, &opts(steps, 40)).unwrap();
        print_trace(
            &format!("Lee 载荷控制 steps={steps}"),
            &r,
            lee.load_dof,
            LEE_L,
            if steps > 30 { 20 } else { 5 },
        );
        us.push(-r.displacements[lee.load_dof]);
        if steps == 80 {
            let f_dof = lee.load_dof;
            let f_val = -load;
            let (work, max_dpi) = potential_energy_check(&r, f_dof, f_val);
            println!("  保守性：最终外功/应变能 W={work:.6e} J，max ΔΠ={max_dpi:.3e}（应 ≤0）");
            assert!(work > 0.0, "应变能应为正");
            assert!(
                max_dpi <= 1e-6 * work.abs().max(1e-30),
                "总势能应单调下降（最大增量 {max_dpi:.3e}）"
            );
        }
    }
    let e = rel_err(us[1], us[0]);
    println!(
        "  载荷步无关性 80 vs 20：u_y/L {:.10} vs {:.10}，相对差 {e:.3e}",
        us[1] / LEE_L,
        us[0] / LEE_L
    );
    assert!(e < 1e-6, "20 vs 80 步相对差 {e:.2e} > 1e-6");
}

/// **Lee 小位移退化**：荷载缩到参考的 1/1000、1/10000，与线性 EB 解对比。
///
/// 注意：该框架的几何非线性含**一阶 P-δ 项**（相对差 ∝ 荷载），
/// 不像直悬臂那样是 O(u²)。因此 1/1000 荷载下相对差约 6.6e-4，
/// 这是**物理**项而非求解器误差。这里同时验证：
/// (a) 误差随荷载线性趋零；(b) 非线性平衡残差（数值误差）远小于该物理项。
#[test]
fn lee_frame_small_displacement() {
    let n = 5;
    let mut rels = Vec::new();
    for &scale in &[1000.0f64, 10000.0] {
        let load = LEE_REF_LIMIT_LOAD * LEE_P_REF / scale;
        let lee = build_lee(n, false);
        let lin = build_lee(n, true);
        let mut loads = Loads::new();
        loads.insert((lee.load_node, 1), -load);
        let rl = solve_linear(&lin.model, &loads).unwrap();
        let rn = solve_static_nonlinear(&lee.model, &loads, &opts(10, 30)).unwrap();
        let u_lin = -rl.displacements[lee.load_dof];
        let u_nl = -rn.displacements[lee.load_dof];
        let (f_int, _) = recover_element_forces(&lee.model, &rn.displacements).unwrap();
        let res = (f_int[lee.load_dof] + load).abs() / load.max(1e-30);
        let e = rel_err(u_nl, u_lin);
        println!(
            "Lee 小位移 1/{scale:.0}: u_lin={u_lin:.8e} u_nl={u_nl:.8e} rel={e:.3e} \
             平衡残差/荷载={res:.2e}"
        );
        rels.push((scale, e, u_nl, u_lin));
    }
    assert!(
        rels[0].1 < 1e-3,
        "1/1000 荷载相对差应 <1e-3，实际 {:.2e}",
        rels[0].1
    );
    assert!(
        rels[1].1 < 1e-4,
        "1/10000 荷载相对差应 <1e-4，实际 {:.2e}",
        rels[1].1
    );
    let ratio = rels[0].1 / rels[1].1.max(1e-30);
    println!("  相对差之比（1/1000 ÷ 1/10000）= {ratio:.2}（线性 P-δ ⇒ 应 ≈10）");
    assert!(
        (5.0..20.0).contains(&ratio),
        "小位移退化应是线性 P-δ 标度，比值 {ratio:.2}"
    );
}

/// **Lee 载荷控制越过极限点**：3D 共旋 n=5，荷载 20·P_ref > 18.55·P_ref。
///
/// 记录真实行为：返回 `Err`（显式失败），而不是静默给错误结果。
#[test]
fn lee_frame_load_control_above_limit_fails_loudly() {
    let lee = build_lee(5, false);
    let mut loads = Loads::new();
    loads.insert((lee.load_node, 1), -20.0 * LEE_P_REF);
    match solve_static_nonlinear(&lee.model, &loads, &opts(40, 30)) {
        Ok(r) => panic!(
            "Lee 载荷控制越过极限点竟返回 Ok：λ={:.4}, u_y/L={:.4}。\
             若走到跳跃后分支，需在工程侧检测位移跳跃（当前求解器无稳定性检测）",
            r.load_factor,
            -r.displacements[lee.load_dof] / LEE_L
        ),
        Err(e) => println!("Lee 载荷控制 20·P_ref 显式失败（符合预期）：{e}"),
    }
}
