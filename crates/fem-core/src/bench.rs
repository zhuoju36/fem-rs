//! 性能基准：模型生成器 + 求解计时。
//!
//! native 与 wasm **共用同一份代码**，保证两侧数据完全可比。
//!
//! 四个基准族：
//!
//! | kind | 描述 | 自由度 |
//! |------|------|--------|
//! | `truss-chain` | 1D 链式桁架 | `n` |
//! | `truss-grid` | 2D 桁架网（n×n 节点） | `2n²` |
//! | `frame-grid` | 2D 框架网（n×n 节点） | `3n²` |
//! | `frame3d-grid` | 3D 空间框架网（n×n 节点，平面布置） | `6n²` |

use crate::analysis::{
    solve_linear, solve_linear_iterative, solve_linear_ldlt, CoarseningKind, IterativeOptions,
    Loads, Timing,
};
use crate::element::frame2d::Frame2D;
use crate::element::frame3d::Frame3D;
use crate::element::truss::Truss;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 一次基准运行的结果。
#[derive(Debug, Clone)]
pub struct BenchReport {
    pub kind: String,
    pub nodes: usize,
    pub elements: usize,
    pub dofs: usize,
    pub timing: Timing,
    /// 最大节点位移（用于确认求解非平凡）
    pub max_abs_disp: f64,
    /// 是否使用迭代法
    pub iterative: bool,
}

/// 构造基准模型。
///
/// `kind` 取值见模块文档；`n` 的含义随族而不同（见下表）。
pub fn build(kind: &str, n: usize) -> Result<(Model, Loads)> {
    match kind {
        "truss-chain" => build_truss_chain(n),
        "truss-grid" => build_truss_grid(n),
        "frame-grid" => build_frame_grid(n),
        "frame3d-grid" => build_frame3d_grid(n),
        other => Err(FemError::Invalid(format!("unknown bench kind: {other}"))),
    }
}

/// 1D 链式桁架：`n` 个节点（自由度 = n）。
///
/// 矩阵近似三对角，填充量极小 → 作为求解器的"最好情况"下界。
fn build_truss_chain(n: usize) -> Result<(Model, Loads)> {
    let mut model = Model::new(1);
    for i in 0..n {
        model.add_node(i as u32 + 1, [i as f64, 0.0, 0.0])?;
    }
    let (e, a) = (200e9, 0.01);
    for i in 0..n.saturating_sub(1) {
        model.add_element(Box::new(Truss::new(
            i as u32 + 1,
            [i as u32 + 1, i as u32 + 2],
            e,
            a,
            1,
        )))?;
    }
    model.fix(1, &[0])?;
    let mut loads = Loads::new();
    loads.insert((n as u32, 0), 1000.0);
    Ok((model, loads))
}

/// 2D 桁架网：n×n 节点（自由度 = 2n²）。
///
/// 经典稀疏求解器基准，填充量随 n 约按 n^1.5 增长。
fn build_truss_grid(n: usize) -> Result<(Model, Loads)> {
    let mut model = Model::new(2);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0])?;
        }
    }
    let (e, a) = (200e9, 0.01);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model.add_element(Box::new(Truss::new(eid, [id(i, j), id(i + 1, j)], e, a, 2)))?;
            }
            if j + 1 < n {
                eid += 1;
                model.add_element(Box::new(Truss::new(eid, [id(i, j), id(i, j + 1)], e, a, 2)))?;
            }
        }
    }
    // 支座：左列约束 x，底行约束 y
    for j in 0..n {
        model.fix(id(0, j), &[0])?;
    }
    for i in 0..n {
        model.fix(id(i, 0), &[1])?;
    }
    let mut loads = Loads::new();
    for i in 0..n {
        loads.insert((id(i, n - 1), 1), -100.0);
    }
    Ok((model, loads))
}

/// 2D 框架网：n×n 节点（自由度 = 3n²）。
///
/// 更接近真实建筑框架；梁柱刚度差异大，填充行为与桁架网不同。
fn build_frame_grid(n: usize) -> Result<(Model, Loads)> {
    let mut model = Model::new(3);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0])?;
        }
    }
    let (e, a, inertia) = (200e9, 0.01, 1.0e-3);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model.add_element(Box::new(Frame2D::new(
                    eid,
                    [id(i, j), id(i + 1, j)],
                    e,
                    a,
                    inertia,
                )))?;
            }
            if j + 1 < n {
                eid += 1;
                model.add_element(Box::new(Frame2D::new(
                    eid,
                    [id(i, j), id(i, j + 1)],
                    e,
                    a,
                    inertia,
                )))?;
            }
        }
    }
    // 支座：底行约束平动，左下角约束转角（防止刚体转动）
    for i in 0..n {
        model.fix(id(i, 0), &[0, 1])?;
    }
    model.fix(id(0, 0), &[2])?;
    let mut loads = Loads::new();
    for i in 0..n {
        loads.insert((id(i, n - 1), 1), -100.0);
    }
    Ok((model, loads))
}

/// 3D 空间框架网：n×n 节点（自由度 = 6n²）。
///
/// 填充增长最快的一类，是 wasm32 内存墙的主要考验对象。
fn build_frame3d_grid(n: usize) -> Result<(Model, Loads)> {
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * n + i + 1) as u32;
    for j in 0..n {
        for i in 0..n {
            model.add_node(id(i, j), [i as f64, j as f64, 0.0])?;
        }
    }
    let (e, a, iy, iz, jt) = (200e9, 0.01, 1.0e-3, 2.0e-3, 1.0e-4);
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            if i + 1 < n {
                eid += 1;
                model.add_element(Box::new(Frame3D::new(
                    eid,
                    [id(i, j), id(i + 1, j)],
                    e,
                    0.3,
                    a,
                    iy,
                    iz,
                    jt,
                )))?;
            }
            if j + 1 < n {
                eid += 1;
                model.add_element(Box::new(Frame3D::new(
                    eid,
                    [id(i, j), id(i, j + 1)],
                    e,
                    0.3,
                    a,
                    iy,
                    iz,
                    jt,
                )))?;
            }
        }
    }
    // 支座：底行约束三个平动；左下角全约束（防止绕竖轴的刚体转动与扭转）
    for i in 0..n {
        model.fix(id(i, 0), &[0, 1, 2])?;
    }
    model.fix(id(0, 0), &[3, 4, 5])?;
    let mut loads = Loads::new();
    for i in 0..n {
        loads.insert((id(i, n - 1), 2), -100.0);
    }
    Ok((model, loads))
}

/// 跑一次基准（含**有效性校验**：整体平衡必须成立，否则基准模型本身有问题）。
pub fn run(kind: &str, n: usize) -> Result<BenchReport> {
    run_with(kind, n, false)
}

/// 跑一次基准（对称 LDL^T 直接法）。
pub fn run_ldlt(kind: &str, n: usize) -> Result<BenchReport> {
    let (model, loads) = build(kind, n)?;
    let nodes = model.n_nodes();
    let elements = model.elements.len();
    let r = solve_linear_ldlt(&model, &loads)?;
    let max_abs_disp = r.displacements.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    Ok(BenchReport {
        kind: kind.to_string(),
        nodes,
        elements,
        dofs: r.n_dofs,
        timing: r.timing,
        max_abs_disp,
        iterative: false,
    })
}

/// 跑一次基准；`iterative = true` 时使用 AMG 预条件共轭梯度。
pub fn run_with(kind: &str, n: usize, iterative: bool) -> Result<BenchReport> {
    run_full(kind, n, iterative, CoarseningKind::RugeStuben)
}

/// 跑一次基准（可指定 AMG 粗化策略）。
pub fn run_full(
    kind: &str,
    n: usize,
    iterative: bool,
    coarsening: CoarseningKind,
) -> Result<BenchReport> {
    let (model, loads) = build(kind, n)?;
    let nodes = model.n_nodes();
    let elements = model.elements.len();
    let r = if iterative {
        let opts = IterativeOptions {
            coarsening,
            ..Default::default()
        };
        solve_linear_iterative(&model, &loads, &opts)?
    } else {
        solve_linear(&model, &loads)?
    };

    // 有效性校验：Σ反力 + Σ外荷载 = 0（竖向）
    let applied: f64 = loads
        .iter()
        .filter(|((_, comp), _)| *comp == 1 || *comp == 2)
        .map(|(_, v)| *v)
        .sum();
    let reacted: f64 = r
        .reactions
        .iter()
        .enumerate()
        .filter(|(i, _)| i % model.ndf == 1 || i % model.ndf == 2)
        .map(|(_, v)| *v)
        .sum();
    let scale = applied.abs().max(1.0);
    if (reacted + applied).abs() / scale > 1e-6 {
        return Err(FemError::Invalid(format!(
            "基准模型无效：整体平衡不成立（ΣR = {reacted:.4}，ΣF = {applied:.4}）"
        )));
    }
    let max_abs_disp = r.displacements.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    Ok(BenchReport {
        kind: kind.to_string(),
        nodes,
        elements,
        dofs: r.n_dofs,
        timing: r.timing,
        max_abs_disp,
        iterative,
    })
}

/// 峰值常驻内存（Linux 读 `/proc/self/status` 的 VmHWM；其他平台为 `None`）。
pub fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}
