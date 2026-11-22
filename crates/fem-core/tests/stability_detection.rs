//! **切线刚度稳定性诊断**验收（负主元 + 跳支判定）。
//!
//! 背景：载荷控制下给定荷载超过结构极限荷载时，Newton 可能不报错、而是收敛到
//! **跳跃后**的另一条平衡分支（`Ok`、`λ=1`、残差小，但载荷-位移路径是错的）。
//! 求解器现在在每个成功增量步收敛后对切线刚度做 `LDL^T` 分解，把 `D` 的负主元
//! 数记入 `NonlinearResult::negative_pivots`，并给出 `instability_detected`
//! （负主元数增加过）、`snap_through_suspected`（疑似跳支）与 `warning`。
//!
//! 本文件验收六组（对应任务书）：
//!
//! 1. Williams 翻转架 1.5·P_first（载荷控制）：`snap_through_suspected` /
//!    `instability_detected` 必须为真，负主元数应从 0 变成 ≥1；
//! 2. 两杆浅拱 1.2·P_cr：同上；
//! 3. Lee 框架 0.9·P_lim：**不能误报**；
//! 4. 单调大位移悬臂（30% 挠度）：不能误报；
//! 5. 线性/小荷载：负主元全 0；
//! 6. 位移控制越过载荷极限点：`instability_detected == true`、但
//!    `snap_through_suspected == false`（位移控制下没有跳支）。
//!
//! 另有 7：位移控制遇到位移极限（snap-back）时的错误文案应可操作。

use fem_core::analysis::{recover_element_forces, solve_linear, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions, NonlinearResult};

// ===========================================================================
// 通用工具
// ===========================================================================

fn opts(load_steps: usize, max_iter: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        max_iter,
        ..Default::default()
    }
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// 由 `step_history` 拼出的载荷-位移路径点（加载方向向下为正）。
#[derive(Debug, Clone, Copy)]
struct PathPoint {
    disp: f64,
    load: f64,
}

/// 无外荷载、纯指定位移时，指定自由度上的**所需外荷载**。
fn required_load(model: &Model, u: &[f64], node: u32, comp: usize, sign: f64) -> f64 {
    let (f_int, _) = recover_element_forces(model, u).expect("recover element forces");
    let pos = model.node_pos(node).expect("node");
    sign * f_int[model.dof_index(pos, comp)]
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
        .map(|s| PathPoint {
            disp: sign * s.displacements[dof],
            load: required_load(model, &s.displacements, node, comp, sign),
        })
        .collect()
}

/// 路径上的**第一个**局部极大（snap-through 的极限点）。
fn first_limit_point(path: &[PathPoint]) -> (f64, f64) {
    let mut best = path[0];
    for w in path.windows(2) {
        if w[0].load > best.load {
            best = w[0];
        }
        if w[1].load < w[0].load {
            return (
                w[0].load.max(best.load),
                if w[0].load >= best.load {
                    w[0].disp
                } else {
                    best.disp
                },
            );
        }
        best = w[0];
    }
    (best.load, best.disp)
}

/// `negative_pivots` 的压缩打印：`λ₁:0→λ₂:1→…`，只印变化点与首尾。
fn print_pivot_sequence(r: &NonlinearResult) {
    let mut parts: Vec<String> = Vec::new();
    let n = r.negative_pivots.len();
    for (k, &c) in r.negative_pivots.iter().enumerate() {
        let changed = k > 0 && c != r.negative_pivots[k - 1];
        if k == 0 || k + 1 == n || changed || (k + 1) % 10 == 0 {
            parts.push(format!("第{}步:{}", k + 1, c));
        }
    }
    println!("  负主元序列（{} 步）：{}", n, parts.join(" → "));
}

/// 打印每一步的 λ、关注自由度位移、位移增量范数与负主元数（诊断用）。
fn print_step_trace(tag: &str, r: &NonlinearResult, watch: usize, sign: f64) {
    println!("  [{tag}] 逐步（λ, u, ‖Δu‖, pivots）：");
    let h = &r.step_history;
    let mut prev = vec![0.0f64; h.first().map_or(0, |s| s.displacements.len())];
    for (k, s) in h.iter().enumerate() {
        let du: f64 = s
            .displacements
            .iter()
            .zip(prev.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        println!(
            "    {:2} λ={:.5} u={:+.6e} ‖Δu‖={:.3e} piv={}",
            k + 1,
            s.load_factor,
            sign * s.displacements[watch],
            du,
            r.negative_pivots.get(k).copied().unwrap_or(usize::MAX)
        );
        prev = s.displacements.clone();
    }
}

// ===========================================================================
// 1. Williams 翻转架（与 nonlinear_benchmarks.rs 同一几何/截面）
// ===========================================================================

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
            eid,
            [w[0], w[1]],
            WIL_E,
            WIL_AREA,
            WIL_I,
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

fn build_toggle_2d_linear(n: usize) -> Toggle {
    let mut m = Model::new(3);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame2D::new(
            eid,
            [w[0], w[1]],
            WIL_E,
            WIL_AREA,
            WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(right, &[0, 1, 2]).unwrap();
    m.fix(apex, &[0]).unwrap();
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

fn toggle_path(mut t: Toggle, target: f64, steps: usize) -> (NonlinearResult, Vec<PathPoint>) {
    t.model.prescribe(t.apex, 1, -target).unwrap();
    let r = solve_static_nonlinear(&t.model, &Loads::new(), &opts(steps, 40)).unwrap();
    let path = displacement_path(&t.model, &r, t.apex, 1, -1.0);
    (r, path)
}

// ===========================================================================
// 2. 两杆浅拱（与 nonlinear_benchmarks.rs 同一闭合解模型）
// ===========================================================================

const ARCH_A: f64 = 10.0;
const ARCH_H: f64 = 1.0;
const ARCH_E: f64 = 200e9;
const ARCH_AREA: f64 = 0.01;

fn arch_l0() -> f64 {
    (ARCH_A * ARCH_A + ARCH_H * ARCH_H).sqrt()
}

fn arch_critical() -> (f64, f64) {
    let l0 = arch_l0();
    let l_cr = (l0 * ARCH_A * ARCH_A).cbrt();
    let x_cr = (l_cr * l_cr - ARCH_A * ARCH_A).sqrt();
    let p_cr = 2.0 * ARCH_E * ARCH_AREA / l0 * x_cr * (l0 / l_cr - 1.0);
    (p_cr, ARCH_H - x_cr)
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
    m.fix(3, &[0, 2]).unwrap(); // 顶点只留竖向（对称）
    let pos = m.node_pos(3).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Arch {
        model: m,
        apex: 3,
        apex_dof,
    }
}

// ===========================================================================
// 3. Lee 框架（NAFEMS NL7，2D 共旋，与 benchmark 同一截面）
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

fn build_lee_2d(n: usize) -> LeeFrame {
    assert!(n % 5 == 0);
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [0.0, LEE_L * k as f64 / n as f64, 0.0])
            .unwrap();
    }
    let corner = n as u32 + 1;
    for k in 1..=n {
        m.add_node(
            n as u32 + 1 + k as u32,
            [LEE_L * k as f64 / n as f64, LEE_L, 0.0],
        )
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

// ===========================================================================
// 4. 单调大位移悬臂（2D 共旋，30% 挠度）
// ===========================================================================

const CANT_L: f64 = 10.0;
const CANT_E: f64 = 2.0e11;
const CANT_A: f64 = 0.01;
const CANT_I: f64 = 1.0e-4;

fn build_cantilever(n: usize) -> (Model, u32) {
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * CANT_L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame2DCorotational::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            CANT_E,
            CANT_A,
            CANT_I,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    (m, n as u32 + 1)
}

// ===========================================================================
// 验收 1：Williams 翻转架 1.5·P_first（载荷控制）
// ===========================================================================

#[test]
fn williams_load_control_above_limit_flags_snap_through() {
    // 用位移控制扫出主路径，拿到首个极限点（与 benchmark 一致）
    let (_, path) = toggle_path(build_toggle_2d(4), 0.35, 500);
    let (p_first, u_first) = first_limit_point(&path);
    let load = 1.5 * p_first;

    let t = build_toggle_2d(4);
    let mut loads = Loads::new();
    loads.insert((t.apex, 1), -load);
    let r = solve_static_nonlinear(&t.model, &loads, &opts(30, 30)).unwrap();
    let u = -r.displacements[t.apex_dof];
    println!(
        "\n=== Williams 载荷控制 1.5·P_first = {load:.4e} N（极限点 {:.4e} N @ u={u_first:.4} m）",
        p_first
    );
    println!(
        "  结果：Ok, λ={:.3}, u={u:.4} m, instability={}, snap={}, pivots={:?}",
        r.load_factor, r.instability_detected, r.snap_through_suspected, r.negative_pivots
    );
    if let Some(w) = &r.warning {
        println!("  warning: {w}");
    }
    print_pivot_sequence(&r);
    print_step_trace("Williams 载荷控制 1.5P_first", &r, t.apex_dof, -1.0);

    // 缺陷本身仍存在：返回 Ok 且落在远分支（求解器不把它们改成 Err）
    assert!(r.converged);
    assert!(
        u > 3.0 * u_first,
        "缺陷复现失败：u={u:.4} 未落在远分支（极限点 u={u_first:.4}）"
    );
    // 诊断必须把"静默跳支"标出来
    assert!(
        r.instability_detected,
        "1.5·P_first 应检测到切线刚度负主元增加（序列 {:?}）",
        r.negative_pivots
    );
    assert!(r.snap_through_suspected, "1.5·P_first 应标记疑似跳支");
    assert!(
        r.negative_pivots.iter().any(|&c| c == 0) && r.negative_pivots.iter().any(|&c| c >= 1),
        "负主元序列应出现 0 → ≥1 的变化，实际 {:?}",
        r.negative_pivots
    );
    assert!(r.warning.is_some(), "λ 达到 1 且失稳 ⇒ 必须有 warning");
}

// ===========================================================================
// 验收 2：两杆浅拱 1.2·P_cr（载荷控制）
// ===========================================================================

#[test]
fn arch_load_control_above_limit_flags_snap_through() {
    let (p_cr, w_cr) = arch_critical();
    let a = build_arch(false);
    let mut loads = Loads::new();
    loads.insert((a.apex, 1), -1.2 * p_cr);
    let r = solve_static_nonlinear(&a.model, &loads, &opts(30, 30)).unwrap();
    let w = -r.displacements[a.apex_dof];
    println!(
        "\n=== 两杆浅拱 载荷控制 1.2·P_cr = {:.4e} N（极限点 w={w_cr:.4} m）",
        1.2 * p_cr
    );
    println!(
        "  结果：Ok, λ={:.3}, w={w:.4} m, instability={}, snap={}, pivots={:?}",
        r.load_factor, r.instability_detected, r.snap_through_suspected, r.negative_pivots
    );
    if let Some(msg) = &r.warning {
        println!("  warning: {msg}");
    }
    print_pivot_sequence(&r);
    print_step_trace("浅拱 载荷控制 1.2P_cr", &r, a.apex_dof, -1.0);

    assert!(r.converged);
    assert!(
        w > 1.5 * w_cr,
        "缺陷复现失败：w={w:.4} 未落在远分支（极限点 w={w_cr:.4}）"
    );
    assert!(
        r.instability_detected,
        "1.2·P_cr 应检测到负主元增加（序列 {:?}）",
        r.negative_pivots
    );
    assert!(r.snap_through_suspected);
    assert!(
        r.negative_pivots.iter().any(|&c| c == 0) && r.negative_pivots.iter().any(|&c| c >= 1),
        "负主元序列应出现 0 → ≥1 的变化，实际 {:?}",
        r.negative_pivots
    );
    assert!(r.warning.is_some());
}

// ===========================================================================
// 验收 3：Lee 框架 0.9·P_lim（载荷控制，不能误报）
// ===========================================================================

#[test]
fn lee_load_control_below_limit_not_flagged() {
    let lee = build_lee_2d(10);
    let p_lim = LEE_REF_LIMIT_LOAD * LEE_P_REF;
    let mut loads = Loads::new();
    loads.insert((lee.load_node, 1), -0.9 * p_lim);
    let r = solve_static_nonlinear(&lee.model, &loads, &opts(30, 30)).unwrap();
    let u = -r.displacements[lee.load_dof];
    // 与位移控制路径对拍：0.9·P_lim 应落在极限点之前（u/L < 0.407）
    println!(
        "\n=== Lee 框架 载荷控制 0.9·P_lim = {:.4e} N：λ={:.3}, u/L={:.4}, instability={}, snap={}",
        0.9 * p_lim,
        r.load_factor,
        u / LEE_L,
        r.instability_detected,
        r.snap_through_suspected
    );
    println!("  pivots={:?}", r.negative_pivots);
    assert!(r.converged);
    assert!(
        u / LEE_L < LEE_REF_LIMIT_DISP,
        "0.9·P_lim 不应越过极限点位移"
    );
    assert!(
        !r.instability_detected,
        "极限点前不应检测到失稳（负主元序列 {:?}）",
        r.negative_pivots
    );
    assert!(!r.snap_through_suspected, "极限点前不应误报跳支");
    assert!(
        r.negative_pivots.iter().all(|&c| c == 0),
        "稳定路径的负主元应全为 0，实际 {:?}",
        r.negative_pivots
    );
    assert!(r.warning.is_none(), "未失稳不应有 warning");
}

// ===========================================================================
// 验收 4：单调大位移悬臂（30% 挠度，不能误报）
// ===========================================================================

#[test]
fn monotonic_large_deflection_cantilever_not_flagged() {
    let n = 10usize;
    let target = 0.3 * CANT_L;
    // 指定位移控制：端部竖向位移 30% 跨度
    let (mut m, tip) = build_cantilever(n);
    let pos = m.node_pos(tip).unwrap();
    let tip_dof = m.dof_index(pos, 1);
    m.prescribe(tip, 1, -target).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(10, 40)).unwrap();
    let disp = -r.displacements[tip_dof];
    println!(
        "\n=== 单调大位移悬臂 30% 挠度（指定位移控制）：u/L={:.4}, instability={}, snap={}",
        disp / CANT_L,
        r.instability_detected,
        r.snap_through_suspected
    );
    println!("  pivots={:?}", r.negative_pivots);
    assert!(r.converged);
    assert!((disp - target).abs() < 1e-10);
    assert!(
        !r.instability_detected,
        "单调大位移路径不应失稳（pivots {:?}）",
        r.negative_pivots
    );
    assert!(!r.snap_through_suspected);
    assert!(r.negative_pivots.iter().all(|&c| c == 0));
    assert!(r.warning.is_none());

    // 用同一构形反算所需端力，再做**载荷控制**：避免"只有位移控制不误报"的漏洞
    let load = required_load(&m, &r.displacements, tip, 1, -1.0);
    let (m2, tip2) = build_cantilever(n);
    let mut loads = Loads::new();
    loads.insert((tip2, 1), -load);
    let r2 = solve_static_nonlinear(&m2, &loads, &opts(10, 40)).unwrap();
    let disp2 = -r2.displacements[tip_dof];
    println!(
        "  载荷控制同一端力 {load:.4e} N：u/L={:.4}, instability={}, snap={}",
        disp2 / CANT_L,
        r2.instability_detected,
        r2.snap_through_suspected
    );
    println!("  pivots={:?}", r2.negative_pivots);
    assert!(rel_err(disp2, disp) < 1e-6);
    assert!(!r2.instability_detected);
    assert!(!r2.snap_through_suspected);
    assert!(r2.negative_pivots.iter().all(|&c| c == 0));
}

// ===========================================================================
// 验收 5：线性/小荷载算例（负主元全 0）
// ===========================================================================

#[test]
fn linear_and_small_load_have_zero_negative_pivots() {
    // 5a. 线性翻转架 + 小荷载（仅几何线性单元，切线刚度恒定正定）
    let p_first = first_limit_point(&toggle_path(build_toggle_2d(4), 0.35, 500).1).0;
    let t = build_toggle_2d_linear(4);
    let mut loads = Loads::new();
    loads.insert((t.apex, 1), -0.01 * p_first);
    let r = solve_static_nonlinear(&t.model, &loads, &opts(5, 30)).unwrap();
    println!(
        "\n=== 线性翻转架小荷载：pivots={:?}, instability={}, snap={}",
        r.negative_pivots, r.instability_detected, r.snap_through_suspected
    );
    assert!(r.converged);
    assert!(r.negative_pivots.iter().all(|&c| c == 0));
    assert!(!r.instability_detected && !r.snap_through_suspected && r.warning.is_none());
    // 与线性求解器一致（小荷载退化）
    let rl = solve_linear(&t.model, &loads).unwrap();
    let e = rel_err(-r.displacements[t.apex_dof], -rl.displacements[t.apex_dof]);
    println!("  与线性解相对差 {e:.2e}");
    assert!(e < 1e-8);

    // 5b. 两杆浅拱小荷载（几何非线性，但远离极限点）
    let (p_cr, _) = arch_critical();
    let a = build_arch(false);
    let mut loads = Loads::new();
    loads.insert((a.apex, 1), -0.1 * p_cr);
    let r = solve_static_nonlinear(&a.model, &loads, &opts(10, 30)).unwrap();
    println!(
        "  浅拱 0.1·P_cr：pivots={:?}, instability={}, snap={}",
        r.negative_pivots, r.instability_detected, r.snap_through_suspected
    );
    assert!(r.converged);
    assert!(r.negative_pivots.iter().all(|&c| c == 0));
    assert!(!r.instability_detected && !r.snap_through_suspected && r.warning.is_none());
}

// ===========================================================================
// 验收 6：位移控制越过载荷极限点（失稳但不跳支）
// ===========================================================================

#[test]
fn displacement_control_over_limit_instability_without_snap_through() {
    // Williams 翻转架：指定位移 0.35 m 的路径完整穿过 snap-through（载荷极限点）
    let (r, path) = toggle_path(build_toggle_2d(4), 0.35, 200);
    let (p_first, u_first) = first_limit_point(&path);
    println!("\n=== Williams 位移控制穿过极限点（P_first={p_first:.4e} N @ u={u_first:.4} m）");
    println!(
        "  instability={}, snap={}, pivots 变化点 {:?}",
        r.instability_detected,
        r.snap_through_suspected,
        r.negative_pivots.iter().filter(|&&c| c > 0).count()
    );
    print_pivot_sequence(&r);
    assert!(
        r.instability_detected,
        "位移控制越过极限点后切线刚度应出现负主元（pivots {:?}）",
        r.negative_pivots
    );
    assert!(
        !r.snap_through_suspected,
        "位移控制下路径连续、没有跳支，不应报 snap_through"
    );
    assert!(
        r.negative_pivots.iter().any(|&c| c >= 1),
        "应记录到负主元，实际 {:?}",
        r.negative_pivots
    );
    // warning 仍给出（λ=1 且有失稳），文案说明峰后段
    assert!(r.warning.is_some());
}

// ===========================================================================
// 验收 7：位移控制遇到位移极限（snap-back）→ 可操作的 Err 文案
// ===========================================================================

#[test]
fn displacement_control_snap_back_error_is_actionable() {
    // 说明：当前单元库（共旋桁架/梁、无压力/随动荷载）下，纯指定位移的保守
    // 体系总存在能量极小 ⇒ 没找到真正的"位移极限点（snap-back）"算例
    // （尝试过深拱、支座沉降、Lee 框架大位移/横向指定位移，均收敛）。
    // 后续补充：弧长法（`tests/arc_length.rs`）在 Lee 框架上找到了**载荷节点
    // 竖向位移**的折返（u/L 0.5084 → 0.4233），位移控制无法通过该折返；但在
    // 本文件关注的载荷控制失败文案上不影响结论。
    // 这里确认的是**失败路径的文案**：位移控制下 Newton 折半耗尽返回 Err 时，
    // 文案必须指出"位移控制在该自由度上已不可行、可能 snap-back"，并给出
    // 减小步长/检查约束等可操作建议（而不是只说"不收敛"）。
    let lee = build_lee_2d(10);
    let target = 0.5 * LEE_L;
    let mut lee = lee;
    lee.model.prescribe(lee.load_node, 1, -target).unwrap();
    let o = NonlinearOptions {
        load_steps: 1, // 一步加载到目标位移 ⇒ 必然折半重试
        max_iter: 4,
        max_cutbacks: 2,
        ..Default::default()
    };
    let err = solve_static_nonlinear(&lee.model, &Loads::new(), &o)
        .expect_err("位移控制步长过大时应当显式失败（不能静默返回）");
    let msg = err.to_string();
    println!("\n=== 位移控制失败文案：{msg}");
    assert!(
        msg.contains("指定位移") && msg.contains("位移控制"),
        "失败文案应说明处于位移控制，实际：{msg}"
    );
    assert!(
        msg.contains("snap-back"),
        "失败文案应提示可能遇到 snap-back（位移极限点），实际：{msg}"
    );
    assert!(
        msg.contains("减小") || msg.contains("检查"),
        "失败文案应给出可操作建议，实际：{msg}"
    );
}
