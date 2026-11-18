//! 原生命令行驱动。
//!
//! 用途：
//! 1. 快速自检（`cargo run -p fem-cli`）；
//! 2. 性能基准的驱动端；
//! 3. 后续生成与 OpenSees 对拍所需的模型/结果文件。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::truss::Truss;
use fem_core::model::Model;

fn main() {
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
    println!("  节点2 位移 = {:.6e} m   解析解 = {:.6e} m   相对误差 = {:.3e}",
        r.displacements[1], analytic, (r.displacements[1] - analytic).abs() / analytic);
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
