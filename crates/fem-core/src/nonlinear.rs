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
//!
//! ## 线性单元与几何非线性单元**可以混用**
//!
//! 装配的是**同一个残差** `R = λF_ext − Σf_int`：线性单元贡献 `f_int = K·u − f_equiv`
//! （常数 K），共旋 / 塑性单元贡献当前构形下的内力。两者都是各自势能对位移的导数，
//! 因此混合模型的平衡方程仍然自洽，Newton 收敛到同一个势能驻点。这也是
//! **P-Delta** 建模的常用手法（近处构件用共旋、远处构件用线性）。
//!
//! ## 指定位移（`Model::prescribe`）
//!
//! 非零指定位移按**同一条 λ 路径**线性加载：第 k 步把被指定自由度的值设为
//! `λ_k·v`。因此 `λ = 0` 时刻模型处于未变形状态，路径连续，可用于：
//!
//! * 支座沉降 / 强制位移；
//! * **刚体旋转客观性检验**：把整根悬臂的端部 6 个自由度按刚体旋转后的构型指定，
//!   内力必须为零（见 `tests/corotational_nonlinear_api.rs`）。
//!
//! ## 自由度筛选
//!
//! 进入方程组的自由自由度 = `DofState::Active` ∧ 未被约束。`Unused`（无单元使用，
//! 如 3-DOF 模型里纯桁架节点的转角）与 `Released`（端部铰释放）自由度被**剔除**：
//! 前者方程恒为 0，后者内力恒为 0 —— 与线性路径的 `dof_states` 处理一致。

use web_time::Instant;

use crate::analysis::ElementForces;
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};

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

/// 单个**已收敛**载荷增量步的诊断快照（只读输出，不参与算法）。
///
/// 用于从**一次**求解恢复完整载荷-位移路径（基准测试/稳定性诊断）。
/// 折半重试的失败试探步不会出现在这里。
#[derive(Debug, Clone)]
pub struct StepSnapshot {
    /// 该步收敛后的载荷因子（外荷载与指定位移按同一 λ 缩放）
    pub load_factor: f64,
    /// 该步收敛后的**总自由度**位移向量（长度 = `Model::n_dofs()`）
    pub displacements: Vec<f64>,
    /// 该步的 Newton 迭代次数
    pub iterations: usize,
}

/// 非线性求解结果。
#[derive(Debug, Clone)]
pub struct NonlinearResult {
    /// 位移（总自由度）
    pub displacements: Vec<f64>,
    /// 反力（仅被约束自由度非零）
    pub reactions: Vec<f64>,
    /// **逐单元局部端力**（顺序 = `Model::elements`）
    ///
    /// 与线性路径同口径（见 [`ElementForces`]）；对**共旋/其它非线性单元**，
    /// 其局部坐标随构形变化，默认返回全局节点分量（未做局部变换）。
    pub element_forces: Vec<ElementForces>,
    /// 最终达到的载荷因子
    pub load_factor: f64,
    /// 成功的增量步数
    pub steps: usize,
    /// Newton 迭代总次数
    pub total_iterations: usize,
    /// **每步** Newton 迭代次数（长度 = `steps`；用于收敛性诊断）
    pub step_iterations: Vec<usize>,
    /// **每步每迭代**的相对残差历史 `‖R‖/‖λF_ext‖`（长度 = `steps`）。
    ///
    /// 第 `i` 个增量步的序列长度为 `step_iterations[i] + 1`：
    /// 第 0 项是**该步第一次迭代前**的残差（载荷增量刚加载完），末项是该步最后一次
    /// 迭代**开始时**的残差。残差判据触发时末项就是收敛残差；能量判据触发时，
    /// 末项是最后一次 Newton 修正之前的残差（修正后即判据退出）。
    ///
    /// ⚠️ 只有当 `load_steps` 足够、且没有折半重试时，"每次迭代 ≈ 一个数量级的
    /// 平方下降"才可直接从该序列读出（见 `tests/corotational_nonlinear_api.rs`）。
    pub residual_history: Vec<Vec<f64>>,
    /// **逐步诊断快照**（长度 = `steps`）：每个成功收敛的增量步记录
    /// `(载荷因子, 总位移向量, 迭代数)`，可直接拼出完整载荷-位移路径。
    ///
    /// 与 `step_iterations` 一一对应；失败/折半的试探步不记录。
    pub step_history: Vec<StepSnapshot>,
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
    /// 机器精度下**可分辨的最小力**估计 `64ε·max_e(‖K_e‖∞·(L_e+‖u_e‖∞))`。
    ///
    /// 见 [`solve_static_nonlinear`] 里对收敛判据的说明：内力由位移差算出，
    /// 坐标/位移的舍入 `ε·(L+|u|)` 被刚度放大成 `ε·k·L` 量级的**加性噪声**，
    /// 这段噪声无法靠迭代消除。判据若要求残差低于它，Newton 会永远"不收敛"。
    noise: f64,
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
    let mut noise_scale = 0.0f64;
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
        // 单元自身尺度：几何尺寸 L_e 与位移幅值
        let mut l_e = 0.0f64;
        for a in 0..coords.len() {
            for b in (a + 1)..coords.len() {
                let d = [
                    coords[b][0] - coords[a][0],
                    coords[b][1] - coords[a][1],
                    coords[b][2] - coords[a][2],
                ];
                l_e = l_e.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
        let mut u_e = 0.0f64;
        let mut k_e = 0.0f64;
        for a in 0..m {
            u_e = u_e.max(u[dof_index[a]].abs());
            for b in 0..m {
                k_e = k_e.max(kl[a * m + b].abs());
            }
        }
        noise_scale = noise_scale.max(k_e * (l_e + u_e));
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
    Ok(TrialSystem {
        k,
        fint,
        noise: 64.0 * f64::EPSILON * noise_scale,
    })
}

/// 非线性静力分析（Newton–Raphson + 载荷增量 + 自动折半）。
#[allow(clippy::too_many_lines)]
pub fn solve_static_nonlinear(
    model: &Model,
    loads: &crate::analysis::Loads,
    opts: &NonlinearOptions,
) -> Result<NonlinearResult> {
    let t0 = Instant::now();
    let n = model.n_dofs();

    // ---------- 自由度分类 ----------
    let states = model.dof_states()?;
    for (pos, row) in states.iter().enumerate() {
        for (c, st) in row.iter().enumerate() {
            if *st == DofState::Conflict {
                return Err(FemError::Invalid(format!(
                    "节点 {} 的自由度 {} 被部分相邻单元端部释放、部分未释放：\
                     请把该节点拆分为两个节点（铰接处必须分节点）",
                    model.node(pos).id,
                    c
                )));
            }
        }
    }
    let mut free: Vec<usize> = Vec::new();
    let mut free_of = vec![usize::MAX; n];
    let mut prescribed: Vec<(usize, f64)> = Vec::new();
    for (pos, row) in states.iter().enumerate() {
        for (c, st) in row.iter().enumerate() {
            let d = model.dof_index(pos, c);
            match model.constraint_value(pos, c) {
                Some(v) => {
                    if v != 0.0 {
                        prescribed.push((d, v));
                    }
                }
                None => {
                    // Unused / Released 自由度不进入方程组（与线性路径的 dof_states 一致）
                    if *st == DofState::Active {
                        free_of[d] = free.len();
                        free.push(d);
                    }
                }
            }
        }
    }
    let nf = free.len();
    let f_ext_all = external_load(model, loads)?;

    // ---------- 无自由自由度：全约束/全指定构形，直接求该构形下的内力 ----------
    if nf == 0 {
        if prescribed.is_empty() {
            return Err(FemError::Invalid("非线性分析：没有自由自由度".into()));
        }
        let mut u = vec![0.0f64; n];
        for &(d, v) in &prescribed {
            u[d] = v;
        }
        let _ = assemble_trial(model, &u, &free, &free_of)?;
        for el in &model.elements {
            el.commit();
        }
        let (f_int_all, element_forces) = crate::analysis::recover_element_forces(model, &u)?;
        let mut reactions = vec![0.0f64; n];
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                if model.constraint_value(pos, c).is_some() {
                    let d = model.dof_index(pos, c);
                    reactions[d] = f_int_all[d] - f_ext_all[d];
                }
            }
        }
        return Ok(NonlinearResult {
            displacements: u.clone(),
            reactions,
            element_forces,
            load_factor: 1.0,
            steps: 1,
            total_iterations: 0,
            step_iterations: vec![0],
            residual_history: Vec::new(),
            step_history: vec![StepSnapshot {
                load_factor: 1.0,
                displacements: u,
                iterations: 0,
            }],
            converged: true,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }

    let f_ext: Vec<f64> = free.iter().map(|&g| f_ext_all[g]).collect();
    let f_ext_norm = f_ext.iter().map(|v| v * v).sum::<f64>().sqrt();
    let f_ref = f_ext
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()))
        .max(1e-30);

    let mut u = vec![0.0f64; n];
    let mut applied = 0.0f64;
    let dlam0 = 1.0 / opts.load_steps.max(1) as f64;
    let mut dlam = dlam0;
    let mut cutbacks = 0usize;
    let mut steps = 0usize;
    let mut total_iters = 0usize;
    let mut step_iterations: Vec<usize> = Vec::new();
    let mut residual_history: Vec<Vec<f64>> = Vec::new();
    let mut step_history: Vec<StepSnapshot> = Vec::new();

    while applied < 1.0 - 1e-12 {
        let target = (applied + dlam).min(1.0);
        let u_saved = u.clone();
        // 指定位移按同一条 λ 路径加载（λ=0 时未变形，路径连续）
        for &(d, v) in &prescribed {
            u[d] = target * v;
        }
        let mut converged = false;
        let mut step_iters = 0usize;
        let mut hist: Vec<f64> = Vec::new();

        for _iter in 0..opts.max_iter {
            let sys = assemble_trial(model, &u, &free, &free_of)?;
            // 残差 R = λF − f_int
            let mut r = vec![0.0f64; nf];
            for i in 0..nf {
                r[i] = target * f_ext[i] - sys.fint[i];
            }
            let rnorm = r.iter().fold(0.0f64, |a, v| a + v * v).sqrt();
            let f_load = target * f_ext_norm;
            // 纯指定位移（无外荷载）时用内力范数作相对基准，否则判据无意义
            let fscale = if f_load > 0.0 {
                f_load
            } else {
                sys.fint.iter().fold(0.0f64, |a, v| a + v * v).sqrt()
            };
            hist.push(if fscale > 0.0 { rnorm / fscale } else { 0.0 });
            // 收敛判据 = 相对判据 + **机器精度地板**
            //
            // 地板 `sys.noise` 是"这套浮点运算根本分辨不出的残差"：内力由
            // 位移差 `(L+u)` 算出，坐标舍入 ε·(L+|u|) 经刚度 k 放大成 ε·k·L
            // 量级的加性噪声（共旋单元的轴向力 `N = EA·(l−L₀)/L` 最典型：
            // `l` 的舍入是 ε·L，于是 `N` 的噪声是 ε·EA，与荷载大小无关）。
            // 没有这条地板时，`tol` 一收紧（或载荷步一变小）求解器就会在噪声
            // 上反复"不收敛 → 折半 → 更不收敛"，最终在载荷因子 0 处假失败。
            let tol_abs = opts.tol * fscale.max(f_ref * 1e-12);
            if rnorm <= tol_abs.max(sys.noise) {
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
            step_iterations.push(step_iters);
            residual_history.push(hist);
            step_history.push(StepSnapshot {
                load_factor: applied,
                displacements: u.clone(),
                iterations: step_iters,
            });
            cutbacks = 0;
            // 折半后**逐步恢复**名义步长：否则一次折半会让后续所有步都变细，
            // 载荷步被永久切成几百步（既慢，又偏离用户给的 load_steps 语义）。
            if dlam < dlam0 {
                dlam = (dlam * 2.0).min(dlam0);
            }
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

    // 反力：R = f_int − λF（约束自由度）；顺带恢复逐单元局部端力
    let (f_int_all, element_forces) = crate::analysis::recover_element_forces(model, &u)?;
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
        element_forces,
        load_factor: applied,
        steps,
        total_iterations: total_iters,
        step_iterations,
        residual_history,
        step_history,
        converged: applied >= 1.0 - 1e-12,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
