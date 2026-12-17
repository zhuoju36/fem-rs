//! 原生命令行驱动。
//!
//! 用途：
//! 1. 快速自检（`cargo run -p fem-cli`）；
//! 2. 性能基准的驱动端；
//! 3. 后续生成与 OpenSees 对拍所需的模型/结果文件。

mod sidecar;
mod sidecar_v2;

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::truss::Truss;
use fem_core::model::Model;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // 协议 v1（服务端先发 `ready`）与 v2（客户端先发 `hello`）并行：
    //   --sidecar                  双协议入口：500ms 内收到 hello 走 v2，否则按 v1 发 ready
    //   --sidecar-v2 / --sidecar --protocol 2   严格 v2（不先发 ready）
    //   --sidecar-v1 / --sidecar --protocol 1   严格 v1
    // `--sidecar` 默认双协议是必要的：Bio 的 v2 客户端默认用 `--sidecar` 启动，而旧
    // v1 客户端也用它；见 `sidecar_v2::serve_auto` 的说明。
    let protocol_flag = args
        .iter()
        .skip(2)
        .find_map(|a| {
            if a == "--protocol=2" || a == "--sidecar-v2" || a == "--v2" {
                Some(2u8)
            } else if a == "--protocol=1" || a == "--sidecar-v1" || a == "--v1" {
                Some(1u8)
            } else {
                None
            }
        })
        .or_else(|| {
            args.windows(2).find_map(|w| {
                if w[0] == "--protocol" && w[1] == "2" {
                    Some(2u8)
                } else if w[0] == "--protocol" && w[1] == "1" {
                    Some(1u8)
                } else {
                    None
                }
            })
        });
    let explicit_v2 = matches!(
        args.get(1).map(String::as_str),
        Some("--sidecar-v2") | Some("sidecar-v2")
    );
    let explicit_v1 = matches!(
        args.get(1).map(String::as_str),
        Some("--sidecar-v1") | Some("sidecar-v1")
    );
    let sidecar_entry = args.len() >= 2 && (args[1] == "--sidecar" || args[1] == "sidecar");
    let mode = if explicit_v2 || (sidecar_entry && protocol_flag == Some(2)) {
        Some(2u8)
    } else if explicit_v1 || (sidecar_entry && protocol_flag == Some(1)) {
        Some(1u8)
    } else {
        None // 自动识别
    };
    if explicit_v2 || explicit_v1 || (sidecar_entry && protocol_flag.is_some()) {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let result = if mode == Some(2) {
            sidecar_v2::serve_v2(stdin.lock(), stdout.lock())
        } else {
            sidecar::serve_ndjson(stdin.lock(), stdout.lock())
        };
        if let Err(err) = result {
            eprintln!("femrs sidecar I/O error: {err}");
            std::process::exit(1);
        }
        return;
    }
    if sidecar_entry {
        if let Err(err) = sidecar_v2::serve_auto() {
            eprintln!("femrs sidecar I/O error: {err}");
            std::process::exit(1);
        }
        return;
    }
    if args.len() >= 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("femrs {}", fem_core::KERNEL_VERSION);
        return;
    }
    if args.len() >= 2 && args[1] == "bench" {
        bench_main(&args[2..]);
        return;
    }
    println!("femrs CLI — kernel {}", fem_core::KERNEL_VERSION);

    // ---- 例 1：单杆受拉（解析解对照）
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);

    let r = solve_linear(&model, &loads).unwrap();
    let analytic = 1000.0 * 5.0 / (200e9 * 0.01);
    println!("\n[单杆受拉]");
    println!(
        "  节点2 位移 = {:.6e} m   解析解 = {:.6e} m   相对误差 = {:.3e}",
        r.displacements[1],
        analytic,
        (r.displacements[1] - analytic).abs() / analytic
    );
    println!("  节点1 反力 = {:.6e} N  （应 = -1000）", r.reactions[0]);

    // ---- 例 2：N 段串联杆（规模伸缩性观察）
    for n_seg in [10usize, 100, 1000] {
        let mut model = Model::new(1);
        for i in 0..=n_seg {
            let x = i as f64 * 1.0;
            model.add_node(i as u32 + 1, [x, 0.0, 0.0]).unwrap();
        }
        for i in 0..n_seg {
            model
                .add_element(Box::new(Truss::new(
                    i as u32 + 1,
                    [i as u32 + 1, i as u32 + 2],
                    200e9,
                    0.01,
                    1,
                )))
                .unwrap();
        }
        model.fix(1, &[0]).unwrap();

        let mut loads = Loads::new();
        loads.insert((n_seg as u32 + 1, 0), 1000.0);

        let t0 = std::time::Instant::now();
        let r = solve_linear(&model, &loads).unwrap();
        let dt = t0.elapsed();
        let analytic = 1000.0 * n_seg as f64 / (200e9 * 0.01);
        println!(
            "[串联杆 n={n_seg:>5}]  末节点位移 {:.6e} m  相对误差 {:.3e}   用时 {:.3} ms",
            r.displacements[n_seg],
            (r.displacements[n_seg] - analytic).abs() / analytic,
            dt.as_secs_f64() * 1e3
        );
    }
}

/// 性能基准：`femrs bench <kind> <n> [<kind> <n> ...]` 或 `femrs bench --sweep`
fn bench_main(args: &[String]) {
    if args.is_empty() {
        eprintln!("用法: femrs bench <kind> <n> [kind n ...]");
        eprintln!("kind: truss-chain | truss-grid | frame-grid | frame3d-grid");
        return;
    }
    if args[0] == "--sweep" {
        let iterative = args.iter().any(|a| a == "--iterative");
        let coarsening = pick_coarsening(args);
        println!(
            "{:<14}{:>7}{:>9}{:>10}{:>11}{:>11}{:>11}{:>11}{:>9}{:>9}",
            "kind", "n", "dofs", "nnz", "fill", "asm(ms)", "sym(ms)", "num(ms)", "tot(ms)", "iters"
        );
        let suites: &[(&str, &[usize])] = &[
            ("truss-chain", &[1_000, 10_000, 100_000]),
            ("truss-grid", &[20, 50, 100, 150]),
            ("frame-grid", &[20, 50, 100, 150]),
            ("frame3d-grid", &[10, 20, 30, 40]),
        ];
        let ldlt = use_ldlt(args);
        for (kind, sizes) in suites {
            for &n in *sizes {
                let t0 = std::time::Instant::now();
                let res = if ldlt {
                    fem_core::bench::run_ldlt(kind, n)
                } else {
                    fem_core::bench::run_full(kind, n, iterative, coarsening)
                };
                match res {
                    Ok(r) => {
                        let t = r.timing;
                        println!(
                            "{:<14}{:>7}{:>9}{:>10}{:>11.3}{:>11.1}{:>11.1}{:>11.1}{:>9.1}{:>9}",
                            r.kind,
                            n,
                            r.dofs,
                            t.nnz,
                            t.fill_ratio,
                            t.assembly_ms,
                            t.symbolic_ms,
                            t.numeric_ms,
                            t.total_ms,
                            t.iterations
                        );
                    }
                    Err(e) => println!("{kind:<14}{n:>7}  失败: {e}"),
                }
                let _ = t0;
            }
        }
        if let Some(rss) = fem_core::bench::peak_rss_bytes() {
            println!("\n峰值 RSS = {:.1} MB", rss as f64 / 1048576.0);
        }
        return;
    }
    // 手动指定 kind n（跳过 -- 开头的开关，但开关本身要生效）
    let iterative = args.iter().any(|a| a == "--iterative");
    let coarsening = pick_coarsening(args);
    let filtered: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let mut it = filtered.iter();
    while let (Some(kind), Some(n)) = (it.next(), it.next()) {
        let nn = n.parse().unwrap_or(100);
        let res = if use_ldlt(args) {
            fem_core::bench::run_ldlt(kind, nn)
        } else {
            fem_core::bench::run_full(kind, nn, iterative, coarsening)
        };
        match res {
            Ok(r) => println!(
                "{kind} n={n}: dofs={} nnz={} fill={:.3} total={:.1} ms",
                r.dofs, r.timing.nnz, r.timing.fill_ratio, r.timing.total_ms
            ),
            Err(e) => println!("{kind} n={n}: 失败 {e}"),
        }
    }
}

/// 解析求解器/粗化策略开关。
fn use_ldlt(args: &[String]) -> bool {
    args.iter().any(|a| a == "--ldlt")
}

fn pick_coarsening(args: &[String]) -> fem_core::analysis::CoarseningKind {
    use fem_core::analysis::CoarseningKind;
    if args.iter().any(|a| a == "--block") {
        CoarseningKind::NodalBlock
    } else if args.iter().any(|a| a == "--noprec") {
        CoarseningKind::None
    } else if args.iter().any(|a| a == "--sa") {
        CoarseningKind::SmoothedAggregation
    } else if args.iter().any(|a| a == "--agg") {
        CoarseningKind::Aggregation
    } else {
        CoarseningKind::RugeStuben
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fem_core::analysis::CoarseningKind;

    #[test]
    fn cli_solver_flag_helpers_select_expected_modes() {
        let s = |vals: &[&str]| vals.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();

        assert!(!use_ldlt(&s(&["truss-chain", "10"])));
        assert!(use_ldlt(&s(&["truss-chain", "10", "--ldlt"])));

        assert_eq!(pick_coarsening(&s(&[])), CoarseningKind::RugeStuben);
        assert_eq!(
            pick_coarsening(&s(&["--block"])),
            CoarseningKind::NodalBlock
        );
        assert_eq!(pick_coarsening(&s(&["--noprec"])), CoarseningKind::None);
        assert_eq!(
            pick_coarsening(&s(&["--sa"])),
            CoarseningKind::SmoothedAggregation
        );
        assert_eq!(pick_coarsening(&s(&["--agg"])), CoarseningKind::Aggregation);
    }
}
