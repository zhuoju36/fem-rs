//! **Newton–Raphson 非线性静力框架**（P4/P5 的公共地基）。
//!
//! ## 结构
//!
//! ```text
//! 载荷增量循环 λ: 0 → 1
//!   └─ Newton 迭代
//!        ├─ 对每个单元 set_trial(ctx(u)) → tangent() 给出一致切线 K_t 与内力 f_int
//!        ├─ 残差 R = λ·F_ext − f_int
//!        ├─ 收敛判据：‖R‖ ≤ tol·‖λF_ext‖  且  |ΔuᵀR| ≤ tol_e·|ΔuᵀλF_ext|
//!        ├─ 解 K_t Δu = R，u += Δu
//!        └─ 不收敛 → 回退单元状态与 u，**载荷增量折半重试**
//!     └─ 收敛 → 单元 commit()，推进到下一个增量
//! ```
//!
//! 单元状态协议见 [`crate::element::Element::set_trial`]：
//! 有状态的单元在 `set_trial` 里更新试探内变量，`commit` 接受、`revert` 丢弃。

use web_time::Instant;

use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 非线性求解选项。
#[derive(Debug, Clone)]
pub struct NonlinearOptions {
    /// 每个增量步最大 Newton 迭代次数
    pub max_iter: usize,
    /// 残差相对容差（相对当前载荷水平）
    pub tol: f64,
    /// 能量相对容差（`|ΔuᵀR| ≤ tol_e·|ΔuᵀλF|`）
    pub energy_tol: f64,
    /// 初始载荷增量步数
    pub load_steps: usize,
    /// 最大折半次数（超过则判定不收敛）
    pub max_cutbacks: usize,
}

impl Default for NonlinearOptions {
    fn default() -> Self {
        Self {
            max_iter: 30,
            tol: 1e-8,
            energy_tol: 1e-10,
            load_steps: 10,
            max_cutbacks: 8,
        }
    }
}

/// 非线性求解结果。
#[derive(Debug, Clone)]
pub struct NonlinearResult {
    /// 位移（总自由度）
    pub displacements: Vec<f64>,
    /// 反力（仅被约束自由度非零）
    pub reactions: Vec<f64>,
    /// 最终达到的载荷因子
    pub load_factor: f64,
    /// 成功的增量步数
    pub steps: usize,
    /// Newton 迭代总次数
    pub total_iterations: usize,
    /// 是否收敛到 load_factor = 1
    pub converged: bool,
    /// 耗时（ms）
    pub total_ms: f64,
}

/// 载荷向量构建（集中荷载 + 分布荷载等效节点力）。
fn external_load(model: &Model, loads: &crate::analysis::Loads) -> Result<Vec<f64>> {
    let n = model.n_dofs();
    let mut f = vec![0.0f64; n];
    for (&(node, comp), &v) in loads.iter() {
        let pos = model.node_pos(node)?;
        if comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "荷载分量 {comp} 超出 ndf {}",
                model.ndf
            )));
        }
        f[model.dof_index(pos, comp)] += v;
    }
    // 分布荷载的等效节点力（与位移无关，常数）
    let zero_u = vec![0.0f64; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &zero_u,
            dof_index: &dof_index,
        };
        let fe = el.equivalent_nodal_loads(&ctx)?;
        for (a, &d) in dof_index.iter().enumerate() {
            f[d] += fe[a];
        }
    }
    Ok(f)
}

/// 一次试探组装：返回（自由自由度上的 K_t、f_int）。
struct TrialSystem {
    k: CooAssembler,
    fint: Vec<f64>,
}

fn assemble_trial(
    model: &Model,
    u: &[f64],
    free: &[usize],
    free_of: &[usize],
) -> Result<TrialSystem> {
    let nf = free.len();
    let mut k = CooAssembler::new(nf);
    let mut fint = vec![0.0f64; nf];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        el.set_trial(&ctx)?;
        let (kl, fl) = el.tangent(&ctx)?;
        let m = dof_index.len();
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa != usize::MAX {
                fint[fa] += fl[a];
            }
            for b in 0..m {
                let fb = free_of[dof_index[b]];
                if fa != usize::MAX && fb != usize::MAX {
                    k.add(fa, fb, kl[a * m + b]);
                }
            }
        }
    }
    Ok(TrialSystem { k, fint })
}

/// 非线性静力分析（Newton–Raphson + 载荷增量 + 自动折半）。
pub fn solve_static_nonlinear(
    model: &Model,
    loads: &crate::analysis::Loads,
    opts: &NonlinearOptions,
) -> Result<NonlinearResult> {
    let t0 = Instant::now();
    let n = model.n_dofs();

    // 约束检查：本框架只支持零约束（非零指定位移请用线性路径或分步处理）
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if let Some(v) = model.constraint_value(pos, c) {
                if v != 0.0 {
                    return Err(FemError::Invalid(
                        "非线性框架暂不支持非零指定位移".into(),
                    ));
                }
            }
        }
    }

    // 自由自由度
    let mut free: Vec<usize> = Vec::new();
    let mut free_of = vec![usize::MAX; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if model.constraint_value(pos, c).is_none() {
                free_of[model.dof_index(pos, c)] = free.len();
                free.push(model.dof_index(pos, c));
            }
        }
    }
    let nf = free.len();
    if nf == 0 {
        return Err(FemError::Invalid("非线性分析：没有自由自由度".into()));
    }

    let f_ext_all = external_load(model, loads)?;
    let f_ext: Vec<f64> = free.iter().map(|&g| f_ext_all[g]).collect();
    let f_ref = f_ext
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()))
        .max(1e-30);

    let mut u = vec![0.0f64; n];
    let mut applied = 0.0f64;
    let mut dlam = 1.0 / opts.load_steps.max(1) as f64;
    let mut cutbacks = 0usize;
    let mut steps = 0usize;
    let mut total_iters = 0usize;

    while applied < 1.0 - 1e-12 {
        let target = (applied + dlam).min(1.0);
        let u_saved = u.clone();
        let mut converged = false;
        let mut step_iters = 0usize;

        for _iter in 0..opts.max_iter {
            let sys = assemble_trial(model, &u, &free, &free_of)?;
            // 残差 R = λF − f_int
            let mut r = vec![0.0f64; nf];
            for i in 0..nf {
                r[i] = target * f_ext[i] - sys.fint[i];
            }
            let rnorm = r.iter().fold(0.0f64, |a, v| a + v * v).sqrt();
            let fscale = target * f_ext.iter().fold(0.0f64, |a, v| a + v * v).sqrt();
            if rnorm <= opts.tol * fscale.max(f_ref * 1e-12) {
                converged = true;
                break;
            }
            // 解 K_t Δu = R
            let (cp, ri, vals) = sys.k.to_csc();
            let factors = fem_linalg::ldlt::Ldlt::factorize(nf, &cp, &ri, &vals, None)?;
            let mut du = r.clone();
            factors.solve(&mut du)?;
            for i in 0..nf {
                u[free[i]] += du[i];
            }
            step_iters += 1;
            // 能量判据（Δu 已施加）：|ΔuᵀR| ≤ tol_e·|Δuᵀ(λF)|
            //
            // ⚠️ 必须有 `du_f` 的绝对下限保护：否则 Δu→0 时两侧同趋于 0，
            // 判据"0 ≤ 0"恒成立 → **假收敛**（Newton 停滞却被判为收敛）。
            let mut du_r = 0.0;
            let mut du_f = 0.0;
            for i in 0..nf {
                du_r += du[i] * r[i];
                du_f += du[i] * (target * f_ext[i]);
            }
            let work_scale = du_f.abs();
            if work_scale > opts.energy_tol * fscale && du_r.abs() <= opts.energy_tol * work_scale {
                converged = true;
                break;
            }
        }
        total_iters += step_iters;

        if converged {
            // 在**收敛后的位移**上重算试探状态，保证 commit 的内变量与最终 u 一致
            let _ = assemble_trial(model, &u, &free, &free_of)?;
            for el in &model.elements {
                el.commit();
            }
            applied = target;
            steps += 1;
            cutbacks = 0;
            // 成功后若折半过，可逐步恢复步长（简单策略：保持）
        } else {
            for el in &model.elements {
                el.revert();
            }
            u = u_saved;
            dlam *= 0.5;
            cutbacks += 1;
            // 死循环保护：dlam 下溢后 target 不再前进，会无限空转
            if dlam < 1e-14 {
                return Err(FemError::Invalid(format!(
                    "非线性分析不收敛：载荷因子 {applied:.6} 处增量步长已下溢（{dlam:.2e}）"
                )));
            }
            if cutbacks > opts.max_cutbacks {
                return Err(FemError::Invalid(format!(
                    "非线性分析不收敛：载荷因子 {applied:.4} 处连续折半 {} 次仍未收敛",
                    opts.max_cutbacks
                )));
            }
        }
    }

    // 反力：R = f_int − λF（约束自由度）
    let mut f_int_all = vec![0.0f64; n];
    // 重新在全局自由度上累加内力
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dof_index,
        };
        let (_, fl) = el.tangent(&ctx)?;
        for (a, &d) in dof_index.iter().enumerate() {
            f_int_all[d] += fl[a];
        }
    }
    let mut reactions = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if model.constraint_value(pos, c).is_some() {
                let d = model.dof_index(pos, c);
                reactions[d] = f_int_all[d] - 1.0 * f_ext_all[d];
            }
        }
    }

    Ok(NonlinearResult {
        displacements: u,
        reactions,
        load_factor: applied,
        steps,
        total_iterations: total_iters,
        converged: applied >= 1.0 - 1e-12,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
