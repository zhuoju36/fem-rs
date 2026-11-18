//! 屈曲分析验证：Euler 柱临界荷载 + 接续工况屈曲。
//!
//! 1. **铰接-铰接柱**：`P_cr = π²EI/L²`（一阶），`4π²EI/L²`（二阶）；
//! 2. **接续工况**：先对"恒载 + 侧向力"做静力分析，再在该状态的内力上做屈曲；
//! 3. **固支-自由柱**：`P_cr = π²EI/(4L²)`。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::buckling::{solve_buckling, solve_buckling_with_displacements, BucklingOptions};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::Element;
use fem_core::model::Model;

const E: f64 = 200e9;
const I: f64 = 1.0e-3;
const A: f64 = 0.01;
const L: f64 = 10.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.6e}，期望 {expected:.6e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 建一根沿 x 轴的柱子（n 个单元）。
fn column(n: usize) -> Model {
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame2D::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            A,
            I,
        )))
        .unwrap();
    }
    m
}

/// 铰接-铰接柱：P_cr = π²EI/L²。
#[test]
fn pinned_pinned_column_euler() {
    let n = 10usize;
    let mut m = column(n);
    // 底端铰接（x,y），顶端滚动（x），转动自由 ⇒ 两端铰接
    m.fix(1, &[0, 1]).unwrap();
    // 顶端：**只约束侧向 y**，x 自由才能把轴压传进柱子
    m.fix(n as u32 + 1, &[1]).unwrap();
    // 顶端施加单位轴压（沿 −x）
    let p_ref = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);

    let r = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    assert!(r.converged, "子空间迭代未收敛");
    let p_cr = r.factors[0] * p_ref;
    let expect = std::f64::consts::PI.powi(2) * E * I / (L * L);
    // 10 单元离散误差约 1%
    assert_rel(p_cr, expect, 0.02, "铰接柱一阶临界荷载");
    // 二阶：4π²EI/L²
    let expect2 = 4.0 * std::f64::consts::PI.powi(2) * E * I / (L * L);
    assert_rel(r.factors[1] * p_ref, expect2, 0.05, "铰接柱二阶临界荷载");
}

/// 固支-自由柱（悬臂）：P_cr = π²EI/(4L²)。
#[test]
fn cantilever_column_euler() {
    let n = 10usize;
    let mut m = column(n);
    m.fix(1, &[0, 1, 2]).unwrap();
    let p_ref = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);

    let r = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    let p_cr = r.factors[0] * p_ref;
    let expect = std::f64::consts::PI.powi(2) * E * I / (4.0 * L * L);
    assert_rel(p_cr, expect, 0.02, "悬臂柱临界荷载");
}

/// 接续工况：先算"恒载 + 侧向力"工况，再在其内力上做屈曲。
///
/// 侧向力会改变内力分布（弯矩），但屈曲因子仍应接近纯轴压的理论值
/// （侧向力远小于轴压时）。
#[test]
fn buckling_continues_from_prior_load_case() {
    let n = 10usize;
    let mut m = column(n);
    m.fix(1, &[0, 1]).unwrap();
    m.fix(n as u32 + 1, &[1]).unwrap();

    let p_axial = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_axial);
    // 加一个很小的侧向扰动
    loads.insert((n as u32 + 1, 1), 100.0);

    // 第一步：工况静力分析
    let stat = solve_linear(&m, &loads).unwrap();
    // 第二步：在该位移状态上做屈曲（接续）
    let r = solve_buckling_with_displacements(&m, &stat.displacements, &BucklingOptions::default())
        .unwrap();
    let p_cr = r.factors[0] * p_axial;
    let expect = std::f64::consts::PI.powi(2) * E * I / (L * L);
    assert_rel(p_cr, expect, 0.03, "接续工况的临界荷载");

    // 与直接调用 solve_buckling 应一致（同一参考工况）
    let r2 = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    assert_rel(r.factors[0], r2.factors[0], 1e-6, "接续 vs 直接屈曲");
}

/// 纯拉力工况应报错（没有正屈曲因子）。
#[test]
fn tension_case_reports_error() {
    let n = 6usize;
    let mut m = column(n);
    m.fix(1, &[0, 1]).unwrap();
    m.fix(n as u32 + 1, &[1]).unwrap();
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), 1.0e5); // 拉
    let r = solve_buckling(&m, &loads, &BucklingOptions::default());
    assert!(r.is_err(), "纯拉工况不应返回屈曲因子");
}

// ---------------------------------------------------------------------------
// 3D 框架几何刚度
// ---------------------------------------------------------------------------

use fem_core::element::frame3d::Frame3D;

/// 3D 悬臂柱：P_cr = π²EI/(4L²)，I 取弱轴（弯曲先发生在 I 较小方向）。
#[test]
fn frame3d_cantilever_column_euler() {
    let (iy, iz) = (1.0e-3, 1.0e-3); // 双轴对称
    let n = 10usize;
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(
            k as u32 + 1,
            [k as f64 * L / n as f64, 0.0, 0.0],
        )
        .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame3D::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            A,
            iy,
            iz,
            1.0e-4,
        )))
        .unwrap();
    }
    // 柱底固结（6 自由度）；柱顶自由
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let p_ref = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);
    // 给一个极小侧向扰动，让屈曲方向确定（不影响特征值）
    loads.insert((n as u32 + 1, 1), 1.0);

    let r = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    let p_cr = r.factors[0] * p_ref;
    let expect = std::f64::consts::PI.powi(2) * E * iy / (4.0 * L * L);
    assert_rel(p_cr, expect, 0.02, "3D 悬臂柱临界荷载");
}

/// 3D 铰接-铰接柱：P_cr = π²EI/L²。
#[test]
fn frame3d_pinned_pinned_column_euler() {
    let i = 1.0e-3;
    let n = 10usize;
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        m.add_element(Box::new(Frame3D::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            A,
            i,
            i,
            1.0e-4,
        )))
        .unwrap();
    }
    // 底端铰接：约束 x,y,z + 绕轴扭转 θx（否则存在扭转刚体模态，K 奇异）
    // 顶端：约束 y,z（x 自由传轴力）
    m.fix(1, &[0, 1, 2, 3]).unwrap();
    m.fix(n as u32 + 1, &[1, 2]).unwrap();
    let p_ref = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);
    loads.insert((n as u32 + 1, 1), 1.0);

    let r = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    let p_cr = r.factors[0] * p_ref;
    let expect = std::f64::consts::PI.powi(2) * E * i / (L * L);
    assert_rel(p_cr, expect, 0.02, "3D 铰接柱临界荷载");
}
