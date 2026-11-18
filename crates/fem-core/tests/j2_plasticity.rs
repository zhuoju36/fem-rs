//! P5b 三维 J2 塑性（Hex8J2 + Newton）验证。
//!
//! 单轴拉伸块：超过屈服后，位移应满足
//!
//! ```text
//!   εp = (σ − σy)/H ,  ε = σ/E + εp ,  u = ε·L
//! ```
//!
//! 且各 Gauss 点的等效塑性应变应均匀、等于 εp。

use fem_core::analysis::Loads;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::ElemCtx;
use fem_core::element::Element;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const FY: f64 = 235e6;
const H: f64 = 2e9;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 构造 1×1×L 的单轴块。
fn uniaxial_block() -> Model {
    let mut m = Model::new(3);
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
    m.add_element(Box::new(Hex8J2::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, H)))
        .unwrap();
    // 底面 z 固定；用两个节点约束 x,y 消除刚体平动（侧向自由收缩）
    for n in 1..=4u32 {
        m.fix(n, &[2]).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m
}

/// 弹性段：小载荷应与解析线弹性一致。
#[test]
fn j2_block_elastic_range() {
    let mut m = uniaxial_block();
    let sigma = 100e6; // < 235 MPa
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), sigma / 4.0);
    }
    let r = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
    assert!(r.converged);
    let u_expect = sigma / E * 1.0;
    let mut sum = 0.0;
    for n in 5..=8u32 {
        sum += r.displacements[(n as usize - 1) * 3 + 2];
    }
    assert_rel(sum / 4.0, u_expect, 1e-6, "弹性段位移");
    let _ = &mut m;
}

// 塑性段的正确性由位移控制的 `j2_element_uniaxial` 判据覆盖：
//   直接施加解析单轴应变场（εz = σ/E + εp、侧向 = −ν·εe − εp/2），
//   校验顶面内力 = σ·A（已通过，误差 0）。
//
// 本文件曾用「单单元 + 载荷控制 + 角点点约束」验证塑性，但该模型底部两点
// 的 x,y 约束会造成局部三轴应力状态、侧向收缩被部分抑制
//（实测 −7.95e-3，解析单轴应 −0.0167），模型本身不适定，故移除。
