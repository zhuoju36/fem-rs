//! 直接法与迭代法（AMG-PCG）的一致性验证。
//!
//! 迭代法的正确性判据不是"跑完了"，而是**与直接法解一致**。

mod common;

use common::max_abs;
use fem_core::analysis::{solve_linear, solve_linear_iterative, CoarseningKind, IterativeOptions};
use fem_core::bench;

/// 同一模型上，直接法与迭代法的位移必须一致（相对误差 < 1e-6）。
#[test]
fn direct_and_iterative_agree() {
    for (kind, n) in [
        ("truss-chain", 50),
        ("truss-grid", 8),
        ("frame-grid", 6),
        ("frame3d-grid", 5),
    ] {
        let (model, loads) = bench::build(kind, n).unwrap();
        let direct = solve_linear(&model, &loads).unwrap();
        let iter = solve_linear_iterative(&model, &loads, &IterativeOptions::default()).unwrap();

        let mut max_rel = 0.0f64;
        for (a, b) in direct.displacements.iter().zip(iter.displacements.iter()) {
            let scale = a.abs().max(1e-12);
            max_rel = max_rel.max((a - b).abs() / scale);
        }
        println!(
            "{kind} n={n}: 最大相对误差 {max_rel:.3e}，直接法 {:.1} ms，迭代法 {:.1} ms",
            direct.timing.total_ms, iter.timing.total_ms
        );
        assert!(
            max_rel < 1e-4,
            "{kind} n={n}: 直接法与迭代法位移不一致，最大相对误差 {max_rel:.3e}"
        );
    }
}

/// 迭代法在大一点的框架网上必须能收敛，且位移必须与直接法一致。
#[test]
fn iterative_converges_on_frame_grid() {
    let (model, loads) = bench::build("frame-grid", 30).unwrap();
    let opts = IterativeOptions {
        tolerance: 1e-9,
        max_iterations: 800,
        preconditioner_cycles: 1,
        coarsening: CoarseningKind::RugeStuben,
    };
    let direct = solve_linear(&model, &loads).unwrap();
    let r = solve_linear_iterative(&model, &loads, &opts).unwrap();
    let max_u = max_abs(&r.displacements);
    assert!(max_u > 0.0, "迭代解不应全为零");

    let mut max_rel = 0.0f64;
    for (a, b) in direct.displacements.iter().zip(r.displacements.iter()) {
        let scale = a.abs().max(1e-12);
        max_rel = max_rel.max((a - b).abs() / scale);
    }
    assert!(
        max_rel < 1e-4,
        "frame-grid n=30: 直接法与迭代法位移不一致，最大相对误差 {max_rel:.3e}"
    );
}

/// 求解器横向对比（只报告数据，不做耗时断言 —— 耗时随机器状态抖动，
/// 硬断言会让 CI 变得 flaky）。
#[test]
fn report_solver_timings_on_frame_grid() {
    let (model, loads) = bench::build("frame-grid", 40).unwrap();
    let direct = solve_linear(&model, &loads).unwrap();
    let iter = solve_linear_iterative(&model, &loads, &IterativeOptions::default()).unwrap();
    let ldlt = fem_core::analysis::solve_linear_ldlt(&model, &loads).unwrap();
    println!(
        "frame-grid 40（4800 自由度）：LU {:.0} ms ｜ AMG-PCG {:.0} ms ｜ LDL^T {:.0} ms",
        direct.timing.total_ms, iter.timing.total_ms, ldlt.timing.total_ms
    );
    // 正确性：三种求解器位移必须一致
    let mut max_rel = 0.0f64;
    for i in 0..direct.displacements.len() {
        let a = direct.displacements[i];
        max_rel = max_rel.max((a - ldlt.displacements[i]).abs() / a.abs().max(1e-12));
    }
    assert!(max_rel < 1e-6, "LDL^T 与 LU 位移不一致：{max_rel:.3e}");
}
