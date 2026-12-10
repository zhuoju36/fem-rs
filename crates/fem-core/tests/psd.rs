//! **刚度矩阵正定性（PSD）回归测试**。
//!
//! 有限元刚度矩阵必须半正定（单元层面）或正定（约束后）。
//! 一旦某个单元的自由度块符号写错，矩阵就会出现负特征值 ——
//! 直接法仍然能解出"结果"（静默错误），但迭代法会立刻 breakdown。
//!
//! 本项目曾因此漏掉一个 3D 框架单元的真实缺陷（最小特征值 -6.9e8）。

use fem_core::bench;
use fem_core::element::continuum::{Hex8, Quad4};
use fem_core::element::shell4::Shell4;
use fem_core::element::ElemCtx;
use fem_core::material::PlaneKind;
use fem_core::model::Model;

/// 装配模型并返回自由自由度子矩阵（稠密，行主序）。
fn free_dense(model: &Model) -> Vec<f64> {
    let n = model.n_dofs();
    let ndf = model.ndf;
    let mut dense = vec![0.0f64; n * n];
    let u0 = vec![0.0; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dof = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u0,
            dof_index: &dof,
        };
        let (k, _) = el.tangent(&ctx).unwrap();
        let nl = dof.len();
        for a in 0..nl {
            for b in 0..nl {
                dense[dof[a] * n + dof[b]] += k[a * nl + b];
            }
        }
    }
    let free: Vec<usize> = (0..n)
        .filter(|&d| !model.is_fixed(d / ndf, d % ndf))
        .collect();
    let nf = free.len();
    let mut a = vec![0.0f64; nf * nf];
    for (i, &di) in free.iter().enumerate() {
        for (j, &dj) in free.iter().enumerate() {
            a[i * nf + j] = dense[di * n + dj];
        }
    }
    a
}

fn min_eigenvalue(a: &mut [f64], nf: usize) -> f64 {
    let mut w = vec![0.0f64; nf];
    fem_linalg::symmetric_eigen(a, &mut w, nf).unwrap();
    w[0]
}

/// 各类模型（含多单元 2D / 3D 框架）约束后的刚度矩阵都必须正定。
#[test]
fn stiffness_is_positive_definite() {
    // 板壳：约束刚体位移后刚度必须正定
    {
        let mut m = Model::new(6);
        for (i, p) in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
        .iter()
        .enumerate()
        {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        m.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
            .unwrap();
        for n in 1..=4u32 {
            m.fix(n, &[2]).unwrap();
        }
        m.fix(1, &[0, 1, 3, 4, 5]).unwrap();
        m.fix(2, &[1]).unwrap();
        m.fix(4, &[0]).unwrap();
        let mut a = free_dense(&m);
        let nf = (a.len() as f64).sqrt() as usize;
        let lam_min = min_eigenvalue(&mut a, nf);
        assert!(
            lam_min > 0.0,
            "壳单元刚度矩阵非正定，最小特征值 {lam_min:.3e}"
        );
    }

    // 连续体：四边形与六面体的约束后刚度也必须正定
    for is_hex in [false, true] {
        let mut m = if is_hex { Model::new(3) } else { Model::new(2) };
        if is_hex {
            let pts = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ];
            for (i, p) in pts.iter().enumerate() {
                m.add_node(i as u32 + 1, *p).unwrap();
            }
            m.add_element(Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 200e9, 0.3)))
                .unwrap();
            for n in 1..=4u32 {
                m.fix(n, &[0, 1, 2]).unwrap();
            }
        } else {
            for (i, p) in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                .iter()
                .enumerate()
            {
                m.add_node(i as u32 + 1, [p[0], p[1], 0.0]).unwrap();
            }
            m.add_element(Box::new(Quad4::new(
                1,
                [1, 2, 3, 4],
                200e9,
                0.3,
                1.0,
                PlaneKind::Stress,
            )))
            .unwrap();
            m.fix(1, &[0, 1]).unwrap();
            m.fix(2, &[1]).unwrap();
            m.fix(4, &[0]).unwrap();
        }
        let mut a = free_dense(&m);
        let nf = (a.len() as f64).sqrt() as usize;
        let lam_min = min_eigenvalue(&mut a, nf);
        assert!(
            lam_min > 0.0,
            "连续体（hex={is_hex}）刚度矩阵非正定，最小特征值 {lam_min:.3e}"
        );
    }

    for (kind, n) in [
        ("truss-grid", 5usize),
        ("frame-grid", 5),
        ("frame3d-grid", 5),
    ] {
        let (model, _) = bench::build(kind, n).unwrap();
        let mut a = free_dense(&model);
        let nf = (a.len() as f64).sqrt() as usize;
        let lam_min = min_eigenvalue(&mut a, nf);
        assert!(
            lam_min > 0.0,
            "{kind} n={n}: 刚度矩阵非正定，最小特征值 {lam_min:.3e}"
        );
    }
}
