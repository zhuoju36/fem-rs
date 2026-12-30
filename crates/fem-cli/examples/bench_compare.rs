//! `fem-rs` 与 OpenSees 3.8.0 同模型横向性能对比基准（`fem-rs` 侧）。
//!
//! 配套的 OpenSees 侧调用脚本见仓库根目录 `scripts/bench-compare-opensees.py`
//! （该脚本不含任何 OpenSees 源码，仅在运行时调用用户本地安装的 `openseespy`）。
//!
//! 运行方式：
//! ```bash
//! cargo run -p fem-cli --profile release-native --example bench_compare -- all
//! cargo run -p fem-cli --profile release-native --example bench_compare -- rss_fg150
//! cargo run -p fem-cli --profile release-native --example bench_compare -- rss_f3d60
//! ```

use std::time::Instant;

use fem_core::analysis::{solve_linear_ldlt, Loads};
use fem_core::bench;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d::Frame3D;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

fn build_frame3d_eb(n: usize) -> (Model, Loads) {
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0]).unwrap();
        }
    }
    let (e, a, iy, iz, jt) = (200e9, 0.01, 1.0e-3, 2.0e-3, 1.0e-4);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(
                        Frame3D::new(eid, [id(i, j), id(i + 1, j)], e, 0.3, a, iy, iz, jt)
                            .with_euler_bernoulli(),
                    ))
                    .unwrap();
            }
            if j + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(
                        Frame3D::new(eid, [id(i, j), id(i, j + 1)], e, 0.3, a, iy, iz, jt)
                            .with_euler_bernoulli(),
                    ))
                    .unwrap();
            }
        }
    }
    for i in 0..n {
        model.fix(id(i, 0), &[0, 1, 2]).unwrap();
    }
    model.fix(id(0, 0), &[3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    for i in 0..n {
        loads.insert((id(i, n - 1), 2), -100.0);
    }
    (model, loads)
}

fn run_linear(kind: &str, n: usize) {
    let (model, loads) = if kind == "frame3d-grid" {
        build_frame3d_eb(n)
    } else {
        bench::build(kind, n).unwrap()
    };
    let t0 = Instant::now();
    let r = solve_linear_ldlt(&model, &loads).unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let probe_node = match kind {
        "truss-chain" => n as u32,
        _ => (n * n) as u32,
    };
    let pos = model.node_pos(probe_node).unwrap();
    let mut probe_u = 0.0f64;
    for c in 0..model.ndf {
        probe_u = probe_u.max(r.displacements[model.dof_index(pos, c)].abs());
    }
    println!(
        "LIN | {:12} n={:<6} | fem-rs LDLT  | solve={:8.2} ms (asm={:5.1} sym={:4.1} num={:6.1}) | probe_u={:.10e}",
        kind, n, wall, r.timing.assembly_ms, r.timing.symbolic_ms, r.timing.numeric_ms, probe_u
    );
}

fn run_modal_case(n: usize, q: usize) {
    let mut model = Model::new(3);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0]).unwrap();
            if j > 0 {
                model.add_nodal_mass(id(i, j), 0, 1000.0).unwrap();
                model.add_nodal_mass(id(i, j), 1, 1000.0).unwrap();
            }
        }
    }
    for i in 0..n {
        model.fix(id(i, 0), &[0, 1, 2]).unwrap();
    }
    let (e, a, inertia) = (200e9, 0.01, 1.0e-3);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(Frame2D::new(
                        eid,
                        [id(i, j), id(i + 1, j)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
            if j + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(Frame2D::new(
                        eid,
                        [id(i, j), id(i, j + 1)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
        }
    }
    let opts = ModalOptions {
        num_modes: q,
        subspace_extra: 8,
        tol: 1e-10,
        max_iter: 100,
        force_max_scalars: None,
        compute_participation: false,
    };
    let t0 = Instant::now();
    let res = solve_modal(&model, &opts).unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "MOD | frame-grid n={:<4} q={:<2} | fem-rs sub({:2}) | solve={:8.2} ms | f1={:.8} f5={:.8} f10={:.8}",
        n, q, res.iterations, wall, res.frequencies[0], res.frequencies[4], res.frequencies[9]
    );
}

fn run_nonlinear_case(nx: usize, ny: usize, load_steps: usize, lat_load: f64) {
    let mut model = Model::new(3);
    let id = |i: usize, j: usize| (j * nx + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..nx {
            model
                .add_node(id(i, j), [(i as f64) * 4.0, (j as f64) * 3.0, 0.0])
                .unwrap();
        }
    }
    for i in 0..nx {
        model.fix(id(i, 0), &[0, 1, 2]).unwrap();
    }
    let (e, a, inertia) = (200e9, 0.01, 2.0e-4);
    let mut eid = 0u32;
    for j in 0..=ny {
        for i in 0..nx {
            if j > 0 && i + 1 < nx {
                eid += 1;
                model
                    .add_element(Box::new(Frame2DCorotational::new(
                        eid,
                        [id(i, j), id(i + 1, j)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
            if j < ny {
                eid += 1;
                model
                    .add_element(Box::new(Frame2DCorotational::new(
                        eid,
                        [id(i, j), id(i, j + 1)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
        }
    }
    let mut loads = Loads::new();
    for j in 1..=ny {
        loads.insert((id(0, j), 0), lat_load / (ny as f64));
    }
    let opts = NonlinearOptions {
        load_steps,
        max_iter: 30,
        tol: 1e-8,
        ..Default::default()
    };
    let t0 = Instant::now();
    let res = solve_static_nonlinear(&model, &loads, &opts).unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let pos = model.node_pos(id(nx - 1, ny)).unwrap();
    let ux = res.displacements[model.dof_index(pos, 0)];
    let uy = res.displacements[model.dof_index(pos, 1)];
    println!(
        "NL  | frame {}x{} ({} steps) | fem-rs ({:3} it) | conv={} | solve={:8.2} ms | roof ux={:.8} uy={:.8}",
        nx, ny, load_steps, res.total_iterations, res.converged, wall, ux, uy
    );
}

fn run_transient_case(n: usize, steps: usize, dt: f64) {
    let mut model = Model::new(3);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0]).unwrap();
            if j > 0 {
                model.add_nodal_mass(id(i, j), 0, 1000.0).unwrap();
                model.add_nodal_mass(id(i, j), 1, 1000.0).unwrap();
            }
        }
    }
    for i in 0..n {
        model.fix(id(i, 0), &[0, 1, 2]).unwrap();
    }
    let (e, a, inertia) = (200e9, 0.01, 1.0e-3);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(Frame2D::new(
                        eid,
                        [id(i, j), id(i + 1, j)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
            if j + 1 < n {
                eid += 1;
                model
                    .add_element(Box::new(Frame2D::new(
                        eid,
                        [id(i, j), id(i, j + 1)],
                        e,
                        a,
                        inertia,
                    )))
                    .unwrap();
            }
        }
    }
    let mut patterns = Vec::new();
    for i in 0..n {
        patterns.push(LoadPattern {
            node: id(i, n - 1),
            comp: 0,
            series: TimeSeries::Trig {
                amp: 1000.0,
                period: 0.5,
                phase: 0.0,
            },
        });
    }
    let opts = TransientOptions {
        dt,
        steps,
        gamma: 0.5,
        beta: 0.25,
        rayleigh_mass: 0.1,
        rayleigh_stiffness: 0.002,
        initial_velocity: None,
        ground_motion: None,
    };
    let t0 = Instant::now();
    let res = solve_transient(&model, &patterns, &opts).unwrap();
    let wall = t0.elapsed().as_secs_f64() * 1e3;
    let pos = model.node_pos(id(n - 1, n - 1)).unwrap();
    let last_u = res.displacements.last().unwrap();
    let ux = last_u[model.dof_index(pos, 0)];
    println!(
        "TRN | frame-grid n={:<3} ({} steps) | fem-rs Newmark | solve={:8.2} ms | final ux={:.10e}",
        n, steps, wall, ux
    );
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if arg == "rss_fg150" {
        run_linear("frame-grid", 150);
        if let Some(rss) = bench::peak_rss_bytes() {
            println!("RSS_MB={:.1}", rss as f64 / (1024.0 * 1024.0));
        }
        return;
    }
    if arg == "rss_f3d60" {
        run_linear("frame3d-grid", 60);
        if let Some(rss) = bench::peak_rss_bytes() {
            println!("RSS_MB={:.1}", rss as f64 / (1024.0 * 1024.0));
        }
        return;
    }
    println!("=== 1. LINEAR STATIC ===");
    run_linear("truss-chain", 10000);
    run_linear("truss-chain", 100000);
    run_linear("truss-grid", 100);
    run_linear("truss-grid", 150);
    run_linear("frame-grid", 50);
    run_linear("frame-grid", 100);
    run_linear("frame-grid", 150);
    run_linear("frame3d-grid", 40);
    run_linear("frame3d-grid", 60);
    println!("=== 2. MODAL ===");
    run_modal_case(40, 10);
    run_modal_case(60, 10);
    println!("=== 3. NONLINEAR COROTATIONAL ===");
    run_nonlinear_case(10, 15, 20, 2.0e6);
    run_nonlinear_case(15, 20, 20, 2.0e6);
    println!("=== 4. TRANSIENT NEWMARK ===");
    run_transient_case(25, 500, 0.005);
    run_transient_case(40, 200, 0.005);
}
