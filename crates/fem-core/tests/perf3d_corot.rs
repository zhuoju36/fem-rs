mod common;

use common::assert_rel;
use fem_core::analysis::Loads;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use std::time::Instant;

#[test]
fn measure_tangent_cost() {
    let coords = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let dof_index: Vec<usize> = (0..12).collect();
    let mut u = vec![0.0f64; 12];
    let theta = 0.3;
    u[9] = theta;
    let (e, nu, a, iy, iz, j) = (200e9, 0.3, 0.01, 1e-3, 1e-3, 1e-4);
    let el = Frame3DCorotational::new(1, [1, 2], e, nu, a, iy, iz, j);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    let n = 200;
    let t0 = Instant::now();
    let mut last = None;
    for _ in 0..n {
        last = Some(el.tangent(&ctx).unwrap());
    }
    let per_elem = t0.elapsed().as_secs_f64() / n as f64;
    println!("单单元单次切线: {:.1} us", per_elem * 1e6);
    for n_elem in [100usize, 1000, 5000] {
        let per_iter = per_elem * n_elem as f64;
        println!(
            "  {} 单元: 每次迭代装配 ≈ {:.2} ms；10步×5迭代 ≈ {:.2} s",
            n_elem,
            per_iter * 1e3,
            per_iter * 50.0
        );
    }

    let (k, f) = last.unwrap();
    assert_eq!(k.len(), 144);
    assert_eq!(f.len(), 12);
    assert!(k.iter().all(|v| v.is_finite()), "切线刚度矩阵含非有限值");
    assert!(f.iter().all(|v| v.is_finite()), "单元内力含非有限值");

    // 切线矩阵对称性
    let kmax = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for r in 0..12 {
        for c in (r + 1)..12 {
            let diff = (k[r * 12 + c] - k[c * 12 + r]).abs();
            assert!(
                diff <= 1e-5 * kmax,
                "K_t[{r},{c}] vs K_t[{c},{r}] 不对称：{diff:.3e}"
            );
        }
    }

    // 节点力与力矩自平衡（单元长为 L = 1 沿 +x）
    let fscale = f.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
    for c in 0..3 {
        assert!(
            (f[c] + f[6 + c]).abs() <= 1e-10 * fscale,
            "力平衡分量 {c} 不满足：{} + {}",
            f[c],
            f[6 + c]
        );
    }
    // 绕节点 1 的力矩平衡：M1 + M2 + (x2 - x1) × F2 = 0
    let mx = f[3] + f[9];
    let my = f[4] + f[10] - 1.0 * f[8];
    let mz = f[5] + f[11] + 1.0 * f[7];
    for (name, mval) in [("Mx", mx), ("My", my), ("Mz", mz)] {
        assert!(
            mval.abs() <= 1e-10 * fscale,
            "{name} 力矩不平衡：{mval:.3e}"
        );
    }

    // 纯扭转解析对比：T = G * J / L * theta
    let g = e / (2.0 * (1.0 + nu));
    let t_expect = g * j / 1.0 * theta;
    assert_rel(f[9], t_expect, 1e-6, "纯扭转端扭矩 f[9]");
    assert_rel(-f[3], t_expect, 1e-6, "纯扭转端扭矩 -f[3]");
}

#[test]
fn corotational3d_cantilever_equilibrium_and_tip_accuracy() {
    let (e, nu, a, i, j, l) = (200e9, 0.3, 0.01, 1.0e-3, 1.0e-4, 10.0);
    let n = 10usize;
    let theta_target = 0.5f64;
    let tip_moment = e * i / l * theta_target;

    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame3DCorotational::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            e,
            nu,
            a,
            i,
            i,
            j,
        )))
        .unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 5), tip_moment);
    let opts = NonlinearOptions {
        load_steps: 8,
        ..Default::default()
    };
    let r = solve_static_nonlinear(&m, &loads, &opts).unwrap();
    assert!(r.converged, "3D 共旋悬臂大转动未收敛");
    assert!(r.displacements.iter().all(|v| v.is_finite()));
    assert!(r.reactions.iter().all(|v| v.is_finite()));

    // 整体静力平衡（固支端反力 vs 端部弯矩）
    for (comp, &react) in r.reactions.iter().enumerate().take(5) {
        assert!(
            react.abs() <= 1e-6 * tip_moment,
            "支座非加载方向反力分量 {comp} 应为 0，实际 {:.3e}",
            react
        );
    }
    assert_rel(r.reactions[5], -tip_moment, 1e-6, "支座反弯矩 R_mz");

    // 变形形状与圆弧解析解对比（纯弯成圆弧，曲率 = theta_target / L）
    let tip = n * 6;
    let r_arc = l / theta_target;
    let ux_expect = r_arc * theta_target.sin() - l;
    let uy_expect = r_arc * (1.0 - theta_target.cos());
    assert_rel(r.displacements[tip + 5], theta_target, 0.02, "端部转角 θz");
    assert_rel(r.displacements[tip + 1], uy_expect, 0.03, "端部横向挠度 uy");
    assert_rel(r.displacements[tip], ux_expect, 0.05, "端部轴向缩短 ux");
}
