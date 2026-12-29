//! 屈曲分析验证：Euler 柱临界荷载 + 接续工况屈曲。
//!
//! 1. **铰接-铰接柱**：`P_cr = π²EI/L²`（一阶），`4π²EI/L²`（二阶）；
//! 2. **接续工况**：先对"恒载 + 侧向力"做静力分析，再在该状态的内力上做屈曲；
//! 3. **固支-自由柱**：`P_cr = π²EI/(4L²)`。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::buckling::{solve_buckling, solve_buckling_with_displacements, BucklingOptions};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::model::{DofState, Model};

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

/// 2D 混合释放节点同样不再阻断屈曲（frame2d 的几何刚度释放凝聚回归）。
#[test]
fn mixed_release_node_does_not_block_buckling_2d() {
    let n = 10usize;
    let p_ref = 1.0e5;
    let build = |with_dummy: bool| -> Model {
        let mut m = column(n);
        m.fix(1, &[0, 1]).unwrap();
        m.fix(n as u32 + 1, &[1]).unwrap();
        if with_dummy {
            m.add_node(12, [5.0, 1.0, 0.0]).unwrap();
            m.fix(12, &[0, 1, 2]).unwrap();
            m.add_element(Box::new(
                Frame2D::new(100, [6, 12], 1.0e6, 1.0e-6, 1.0e-10)
                    .with_releases(Releases2D::hinge(), Releases2D::fixed()),
            ))
            .unwrap();
        }
        m
    };
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);

    let base = solve_buckling(&build(false), &loads, &BucklingOptions::default()).unwrap();
    let mixed_model = build(true);
    let states = mixed_model.dof_states().unwrap();
    assert!(
        states
            .iter()
            .flat_map(|row| row.iter())
            .any(|state| *state == DofState::Conflict),
        "2D 测试模型必须真的包含混合释放节点"
    );
    let mixed = solve_buckling(&mixed_model, &loads, &BucklingOptions::default()).unwrap();
    assert!(mixed.converged, "2D 混合释放柱屈曲未收敛");
    assert_rel(
        mixed.factors[0],
        base.factors[0],
        0.01,
        "2D 混合释放柱临界荷载",
    );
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

use fem_core::element::frame3d::{Frame3D, Releases3D};

/// 3D 悬臂柱：P_cr = π²EI/(4L²)，I 取弱轴（弯曲先发生在 I 较小方向）。
#[test]
fn frame3d_cantilever_column_euler() {
    let (iy, iz) = (1.0e-3, 1.0e-3); // 双轴对称
    let n = 10usize;
    let mut m = Model::new(6);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
            .unwrap();
    }
    // 临界荷载解析式 `π²EI/(4L²)` 是**Euler–Bernoulli** 柱的结果，故显式关闭剪切变形
    // （`A_s = ∞`）；Timoshenko 柱的 `P_cr` 还含 `1/(1+P_E/(κGA))` 折减，
    // 与几何刚度无关，放在这里只会稀释判据。ν = 0.3 显式给出（内核不再缺省 0.3）。
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                0.3,
                A,
                iy,
                iz,
                1.0e-4,
            )
            .with_euler_bernoulli(),
        ))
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
    // 同上：`π²EI/L²` 是 Euler–Bernoulli 柱的解析解。
    for k in 0..n {
        m.add_element(Box::new(
            Frame3D::new(
                k as u32 + 1,
                [k as u32 + 1, k as u32 + 2],
                E,
                0.3,
                A,
                i,
                i,
                1.0e-4,
            )
            .with_euler_bernoulli(),
        ))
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

/// 混合释放节点（同一节点上部分杆端释放、部分不释放）不再阻断屈曲。
///
/// 在解析铰接柱的中间节点接一根极弱的短杆，短杆 i 端释放两个弯曲转角；
/// 该节点的全局转动自由度因此成为 `DofState::Conflict`。新内核应在同一
/// 混合释放模型上收敛并给出与无短杆基准几乎相同的临界荷载（短杆刚度只有
/// 主柱的 ~1e-6，只用来制造混合释放，不应改变物理结果）。
#[test]
fn mixed_release_node_does_not_block_buckling() {
    let i = 1.0e-3;
    let n = 10usize;
    let build = |with_dummy: bool| -> Model {
        let mut m = Model::new(6);
        for k in 0..=n {
            m.add_node(k as u32 + 1, [k as f64 * L / n as f64, 0.0, 0.0])
                .unwrap();
        }
        for k in 0..n {
            m.add_element(Box::new(
                Frame3D::new(
                    k as u32 + 1,
                    [k as u32 + 1, k as u32 + 2],
                    E,
                    0.3,
                    A,
                    i,
                    i,
                    1.0e-4,
                )
                .with_euler_bernoulli(),
            ))
            .unwrap();
        }
        m.fix(1, &[0, 1, 2, 3]).unwrap();
        m.fix(n as u32 + 1, &[1, 2]).unwrap();
        if with_dummy {
            // 固定在 (5,1,0) 的辅助节点；短杆沿 +Y 从中间节点 6 连过去。
            m.add_node(12, [5.0, 1.0, 0.0]).unwrap();
            m.fix(12, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.add_element(Box::new(
                Frame3D::new(100, [6, 12], 1.0e6, 0.3, 1.0e-6, 1.0e-10, 1.0e-10, 1.0e-12)
                    .with_releases(Releases3D::hinge(), Releases3D::fixed())
                    .with_euler_bernoulli(),
            ))
            .unwrap();
        }
        m
    };

    let p_ref = 1.0e5;
    let mut loads = Loads::new();
    loads.insert((n as u32 + 1, 0), -p_ref);
    loads.insert((n as u32 + 1, 1), 1.0);

    let base = solve_buckling(&build(false), &loads, &BucklingOptions::default()).unwrap();
    let mixed_model = build(true);
    let states = mixed_model.dof_states().unwrap();
    assert!(
        states
            .iter()
            .flat_map(|row| row.iter())
            .any(|state| *state == DofState::Conflict),
        "测试模型必须真的包含混合释放节点"
    );
    let mixed = solve_buckling(&mixed_model, &loads, &BucklingOptions::default()).unwrap();
    assert!(mixed.converged, "混合释放柱屈曲未收敛");
    assert!(
        mixed.factors.first().copied().unwrap_or(0.0) > 0.0,
        "混合释放柱应有正屈曲因子"
    );
    assert_rel(
        mixed.factors[0],
        base.factors[0],
        0.01,
        "混合释放柱临界荷载",
    );
}

// ---------------------------------------------------------------------------
// 板壳几何刚度：简支方板单向受压屈曲
// ---------------------------------------------------------------------------

use fem_core::element::shell4::Shell4;

/// 四边简支方板单向受压：N_cr = 4π²D/L²（m=n=1 模态）。
#[test]
fn simply_supported_plate_buckling() {
    let (l, t, e, nu) = (10.0f64, 0.1f64, 200e9, 0.3);
    let n = 10usize;
    let sigma_ref = 1.0e7; // 参考压应力 10 MPa
    let mut m = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            m.add_node(
                id(i, j),
                [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
            )
            .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            m.add_element(Box::new(Shell4::new(
                eid,
                [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                e,
                nu,
                t,
            )))
            .unwrap();
        }
    }
    // 四边简支：周界 w = 0（转动自由）
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                m.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    // 面内：x=0 边约束 ux；一个角点约束 uy 消除面内刚体位移
    for j in 0..=n {
        m.fix(id(0, j), &[0]).unwrap();
    }
    m.fix(id(0, 0), &[1]).unwrap();

    // x=L 边施加均匀压应力 σ_ref（节点力 = σ·t· tributary 长度）
    let mut loads = Loads::new();
    let elem_len = l / n as f64;
    for j in 0..=n {
        let trib = if j == 0 || j == n {
            elem_len * 0.5
        } else {
            elem_len
        };
        loads.insert((id(n, j), 0), -sigma_ref * t * trib);
    }

    let r = solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap();
    assert!(r.converged, "板屈曲子空间迭代未收敛");
    let sigma_cr = r.factors[0] * sigma_ref;
    // 解析：N_cr = 4π²D/L²，σ_cr = N_cr/t
    let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let sigma_expect = 4.0 * std::f64::consts::PI.powi(2) * d / (l * l * t);
    assert_rel(sigma_cr, sigma_expect, 0.05, "简支方板屈曲应力");
}
