use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::{ElemCtx, Element};
use std::time::Instant;

#[test]
fn measure_tangent_cost() {
    let coords = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let dof_index: Vec<usize> = (0..12).collect();
    let mut u = vec![0.0f64; 12];
    u[9] = 0.3;
    let el = Frame3DCorotational::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 1e-3, 1e-4);
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    let n = 200;
    let t0 = Instant::now();
    for _ in 0..n {
        let _ = el.tangent(&ctx).unwrap();
    }
    let per_elem = t0.elapsed().as_secs_f64() / n as f64;
    println!("单单元单次切线: {:.1} us", per_elem * 1e6);
    for n_elem in [100usize, 1000, 5000] {
        let per_iter = per_elem * n_elem as f64;
        println!(
            "  {} 单元: 每次迭代装配 ≈ {:.2} ms；10步×5迭代 ≈ {:.2} s",
            n_elem, per_iter * 1e3, per_iter * 50.0
        );
    }
}
