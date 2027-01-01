//! **非线性瞬态动力分析**：HHT-α 时间积分 + Newton–Raphson。
//!
//! 求解
//! `M ü + C_eff u̇ + f_int(u) = F(t)`，其中
//!
//! * `M` 为集中质量（对角，含 `LinkEx` / `NonlinearLink` 的 `mass` /
//!   `rotInertia`）；
//! * `C_eff = C_elem,tangent + C_elem,const + α_M M + β_R K_elastic`；
//!   Rayleigh 刚度项只使用**弹性/有效刚度** `K_elastic`（不把非线性 Link 的
//!   切线刚度混入），非线性 Link 的 `effectiveDamping` 不进入非线性分析；
//! * HHT-α：`α ∈ [-1/3, 0]`，缺省 `-0.05`；`α = 0` 退化为梯形 Newmark
//!   （`β = 1/4, γ = 1/2`）；
//! * 每个时间步 Newton 迭代，残差相对容差 + 位移增量相对容差；
//! * 步内不收敛时时间子步**二分**（`revert()` 回滚全部单元状态），最小步长
//!   仍不收敛显式报错；收敛后 `commit()`；
//! * 外力复用 [`LoadPattern`] / [`TimeSeries`] / 地面运动。

use web_time::Instant;

use crate::analysis::{
    add_spring_terms, assemble_for_modal_with_reference, spring_forces as spring_force_vector,
    ElementForces,
};
use crate::assembly::CooAssembler;
use crate::dynamic_reactions::{
    compose_hht_reactions, elastic_velocity_reactions, element_damping_matrix_reactions,
    external_load_at, ground_motion_mass_reactions, nonlinear_damping_force_reactions,
    support_masks,
};
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;
use crate::state::{capture_element_states, restore_element_states, ElementState};
use crate::transient::{GroundMotion, LoadPattern, TimeSeries, TransientStepForces};

/// 非线性瞬态选项。
#[derive(Debug, Clone)]
pub struct NonlinearTransientOptions {
    /// 时间步长（名义步长）
    pub dt: f64,
    /// 步数（总时长 = dt × steps）
    pub steps: usize,
    /// Rayleigh 质量阻尼系数
    pub rayleigh_mass: f64,
    /// Rayleigh 刚度阻尼系数（只作用于弹性/有效刚度）
    pub rayleigh_stiffness: f64,
    /// HHT-α 参数（`[-1/3, 0]`；0 = 梯形 Newmark）
    pub alpha: f64,
    /// 每步最大 Newton 迭代次数
    pub max_iter: usize,
    /// 收敛相对容差
    pub tolerance: f64,
    /// 最大二分次数（每个名义步）
    pub max_cutbacks: usize,
    /// 初始速度（长度 = 总自由度数；`None` 则全零）
    pub initial_velocity: Option<Vec<f64>>,
    /// 地面运动（基底加速度，一致激励）
    pub ground_motion: Option<GroundMotion>,
}

impl Default for NonlinearTransientOptions {
    fn default() -> Self {
        Self {
            dt: 0.01,
            steps: 100,
            rayleigh_mass: 0.0,
            rayleigh_stiffness: 0.0,
            alpha: -0.05,
            max_iter: 30,
            tolerance: 1e-8,
            max_cutbacks: 12,
            initial_velocity: None,
            ground_motion: None,
        }
    }
}

/// 非线性瞬态结果（与线性 [`crate::transient::TransientResult`] 字段兼容，
/// 追加 `link_forces`）。
#[derive(Debug, Clone)]
pub struct NonlinearTransientResult {
    /// 时间点（含 t=0；时间子步二分时点数可能多于 steps+1）
    pub time: Vec<f64>,
    /// 本次求解使用的 HHT-α 参数（严格反力恢复必须用同一 α）。
    pub alpha: f64,
    /// 位移历程
    pub displacements: Vec<Vec<f64>>,
    /// 速度历程
    pub velocities: Vec<Vec<f64>>,
    /// 加速度历程
    pub accelerations: Vec<Vec<f64>>,
    /// 弹簧力历程
    pub spring_forces: Vec<Vec<f64>>,
    /// **每个时程帧开始前的已提交单元内变量**（长度 = `time.len()`）。
    ///
    /// 与位移/速度历程一一对齐：恢复第 `s` 帧的端力/应力时，导入
    /// `step_states[s]`，再按 `displacements[s]`、`velocities[s]` 做一次
    /// `set_trial`。无自由共轭以外的完整内力/应力场不保存。
    pub step_states: Vec<Vec<ElementState>>,
    /// 每步机械能 `½vᵀMv + ½uᵀf_int`（非线性时程为近似，含滞回耗能未分离）
    pub energy: Vec<f64>,
    /// **Link 局部端力 + 局部相对变形**：`link_forces[step]` 为扁平数组，每个
    /// Link 占 18 个值（12 局部端力 + 6 局部相对变形），顺序 = 模型中 Link
    /// 类单元出现顺序。
    pub link_forces: Vec<Vec<f64>>,
    /// Link 类单元编号（与 `link_forces` 每块的顺序一致）
    pub link_element_ids: Vec<u32>,
    /// Link 类单元类型标签
    pub link_kinds: Vec<String>,
    /// 累计二分次数
    pub cutbacks: usize,
    /// 分析耗时（ms）
    pub total_ms: f64,
}

struct GroundTerm {
    /// 自由自由度局部索引（`r_i = 1` 且该方向有质量）
    dofs: Vec<usize>,
    series: TimeSeries,
}

/// HHT-α + Newton 非线性瞬态求解。
#[allow(clippy::too_many_lines)]
pub fn solve_nonlinear_transient(
    model: &Model,
    patterns: &[LoadPattern],
    opts: &NonlinearTransientOptions,
) -> Result<NonlinearTransientResult> {
    if !opts.dt.is_finite() || opts.dt <= 0.0 || opts.steps == 0 {
        return Err(FemError::Invalid(
            "非线性瞬态：dt 必须 > 0 且 steps > 0".into(),
        ));
    }
    if !opts.alpha.is_finite() || !(-1.0 / 3.0..=0.0).contains(&opts.alpha) {
        return Err(FemError::InvalidOptions(format!(
            "非线性瞬态：HHT alpha 必须在 [-1/3, 0] 内，实际 {}",
            opts.alpha
        )));
    }
    if opts.max_iter == 0 {
        return Err(FemError::InvalidOptions(
            "非线性瞬态：maxIter 必须 ≥ 1".into(),
        ));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 {
        return Err(FemError::InvalidOptions(
            "非线性瞬态：tolerance 必须为正有限数".into(),
        ));
    }
    if !opts.rayleigh_mass.is_finite() || !opts.rayleigh_stiffness.is_finite() {
        return Err(FemError::InvalidOptions(
            "非线性瞬态：Rayleigh 阻尼系数必须有限".into(),
        ));
    }
    model.ensure_no_plate_or_membrane("非线性时程")?;
    model.ensure_no_tension_membrane("非线性时程")?;
    model.ensure_no_any_solid("非线性时程")?;
    // MPC 由 assemble_for_modal 拒绝（含 fixed Link 的约束）；这里显式说明。
    if !model.mpcs.is_empty() {
        return Err(FemError::NotImplementedOwned(
            "非线性瞬态不支持模型 MPC（含 Link fixed 方向的等效约束）：\
             MPC 消元尚未接入 HHT/Newton 路径"
                .into(),
        ));
    }
    for (k, p) in patterns.iter().enumerate() {
        p.series.validate().map_err(|e| match e {
            FemError::InvalidOptions(m) => FemError::InvalidOptions(format!(
                "荷载模式 #{k}（节点 {} comp {}）：{m}",
                p.node, p.comp
            )),
            other => other,
        })?;
    }
    let t0 = Instant::now();
    // 每次非线性瞬态从干净的未屈服状态开始；必须在参考弹性刚度装配前重置，
    // 防止复用已屈服模型时残留的内变量污染 `k_elastic`。
    for el in &model.elements {
        el.reset();
    }
    let asm = assemble_for_modal_with_reference(model, None)?;
    let n_full = model.n_dofs();
    let nf = asm.n_free;
    if nf == 0 {
        return Err(FemError::Invalid("非线性瞬态：没有自由自由度".into()));
    }
    let ndf = model.ndf;
    let mut free_of = vec![usize::MAX; n_full];
    for (i, &gi) in asm.free_global.iter().enumerate() {
        free_of[gi] = i;
    }
    let mass = asm.mass.clone();
    let k_elastic = &asm; // ModalAssembly 的 K 为自由自由度完整对称 CSC（弹性/有效）

    // ---- 荷载模式 → 自由自由度索引
    let mut pat_dof: Vec<Option<usize>> = Vec::with_capacity(patterns.len());
    for p in patterns {
        let pos = model.node_pos(p.node)?;
        if p.comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "荷载分量 {} 超出 ndf {}",
                p.comp, model.ndf
            )));
        }
        let gi = model.dof_index(pos, p.comp);
        pat_dof.push(if free_of[gi] == usize::MAX {
            None
        } else {
            Some(free_of[gi])
        });
    }

    // ---- 地面运动
    let ground: Option<GroundTerm> = match &opts.ground_motion {
        None => None,
        Some(gm) => {
            if gm.comp >= model.ndf {
                return Err(FemError::Dimension(format!(
                    "地面运动方向 comp={} 超出模型 ndf={}",
                    gm.comp, model.ndf
                )));
            }
            if gm.comp > GroundMotion::MAX_TRANSLATIONAL_COMP {
                return Err(FemError::InvalidOptions(format!(
                    "地面运动只支持平动方向 comp ∈ {{0,1,2}}，收到 {}",
                    gm.comp
                )));
            }
            if model.ndf == 3 && model.dim() == 2 && gm.comp == 2 {
                return Err(FemError::InvalidOptions(
                    "地面运动只支持平动方向：2D 模型 comp=2 是 θz 转角".into(),
                ));
            }
            gm.series.validate()?;
            let dofs: Vec<usize> = (0..nf)
                .filter(|&i| asm.free_global[i] % ndf == gm.comp && mass[i] > 0.0)
                .collect();
            if dofs.is_empty() {
                return Err(FemError::Invalid(format!(
                    "地面运动 {} 方向没有质量：请给单元密度或 addNodalMass",
                    gm.direction()
                )));
            }
            Some(GroundTerm {
                dofs,
                series: gm.series.clone(),
            })
        }
    };

    // ---- 常量单元阻尼（排除非线性 Link，其阻尼由 tangent_damping 提供）
    let c0 = {
        let mut coo = CooAssembler::new(nf);
        let zero_u = vec![0.0; n_full];
        for el in &model.elements {
            if el.is_nonlinear_link() || !el.has_damping() {
                continue;
            }
            let coords = model.element_coords(el.as_ref())?;
            let dof_index = model.element_dof_indices(el.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &zero_u,
                dof_index: &dof_index,
            };
            let c = el.damping(&ctx)?;
            let nl = dof_index.len();
            for a in 0..nl {
                let ra = free_of[dof_index[a]];
                if ra == usize::MAX {
                    continue;
                }
                for b in 0..nl {
                    let rb = free_of[dof_index[b]];
                    if rb == usize::MAX || c[a * nl + b] == 0.0 {
                        continue;
                    }
                    coo.add(ra, rb, c[a * nl + b]);
                }
            }
        }
        if coo.entries.is_empty() {
            None
        } else {
            let (cp, ri, vals) = coo.into_csc();
            Some((cp, ri, vals))
        }
    };
    let c0_matvec = |x: &[f64], y: &mut [f64]| {
        y.fill(0.0);
        if let Some((cp, ri, vals)) = &c0 {
            for j in 0..nf {
                let xj = x[j];
                if xj == 0.0 {
                    continue;
                }
                for p in cp[j]..cp[j + 1] {
                    y[ri[p]] += vals[p] * xj;
                }
            }
        }
    };

    // ---- 初始状态（已在参考弹性刚度装配前 reset，这里初始化运动学向量）
    let mut u = vec![0.0f64; n_full];
    let mut v = vec![0.0f64; n_full];
    if let Some(iv) = &opts.initial_velocity {
        if iv.len() != n_full {
            return Err(FemError::Dimension("初始速度长度不符".into()));
        }
        for &g in asm.free_global.iter().take(nf) {
            v[g] = iv[g];
        }
    }
    let mut a = vec![0.0f64; n_full];
    // HHT-α（α ∈ [-1/3, 0]）无条件稳定参数：β = (1 − α)² / 4，γ = (1 − 2α) / 2。
    let beta = (1.0 - opts.alpha) * (1.0 - opts.alpha) / 4.0;
    let gamma = 0.5 - opts.alpha;

    // t=0 帧开始前的已提交状态；初始 commit 之后的状态是下一帧的起点。
    let initial_state = capture_element_states(model);
    let f0 = eval_external(patterns, &pat_dof, ground.as_ref(), &mass, 0.0, nf);
    // 初始内力/阻尼（u = 0）
    let sys0 = assemble_trial(model, &u, &v, &free_of, nf)?;
    for el in &model.elements {
        el.commit();
    }
    let mut pre_state = capture_element_states(model);
    let mut vf = vec![0.0; nf];
    let mut af = vec![0.0; nf];
    for i in 0..nf {
        vf[i] = v[asm.free_global[i]];
    }
    let mut c0v0 = vec![0.0; nf];
    c0_matvec(&vf, &mut c0v0);
    let mut kelv0 = vec![0.0; nf];
    k_elastic.matvec(&vf, &mut kelv0);
    for i in 0..nf {
        let inertia = f0[i]
            - sys0.fint[i]
            - sys0.fdamp[i]
            - c0v0[i]
            - opts.rayleigh_mass * mass[i] * vf[i]
            - opts.rayleigh_stiffness * kelv0[i];
        af[i] = if mass[i] > 0.0 {
            inertia / mass[i]
        } else {
            0.0
        };
        a[asm.free_global[i]] = af[i];
    }

    let mut hist_t = vec![0.0];
    let mut hist_u = vec![u.clone()];
    let mut hist_v = vec![v.clone()];
    let mut hist_a = vec![a.clone()];
    let mut hist_spring = vec![spring_force_vector(model, &u)];
    let mut hist_energy = vec![energy_of(&mass, &vf, &sys0.fint, &vec![0.0; nf])];
    let mut hist_states = vec![initial_state];
    let (link_ids, link_kinds) = link_inventory(model);
    let mut hist_links = vec![link_forces_step(model, &u)?];

    let mut prev_fint = sys0.fint.clone();
    let mut prev_fdamp = sys0.fdamp.clone();
    let mut prev_vf = vf.clone();
    let mut prev_time = 0.0;
    let t_end = opts.dt * opts.steps as f64;
    let mut t = 0.0;
    let mut h = opts.dt;
    let mut cutbacks = 0usize;
    let mut total_cutbacks = 0usize;
    let max_total_substeps = opts.steps.saturating_mul(1024).max(10_000);
    let mut total_substeps = 0usize;

    while t < t_end - 1e-12 * t_end.max(opts.dt) {
        if total_substeps >= max_total_substeps {
            return Err(FemError::Invalid(format!(
                "非线性瞬态超过总子步上限 {max_total_substeps}（当前 t={t:.6e}/{t_end:.6e}，累计二分 {total_cutbacks} 次）；\
                 请检查本构参数或适当增大容差/减小初始 dt"
            )));
        }
        total_substeps += 1;
        let target = (t + h).min(t_end);
        let step = target - t;
        // Newmark 系数（随子步长变化）
        let c1_s = 1.0 / (beta * step * step);
        let c2_s = 1.0 / (beta * step);
        let c3_s = 1.0 / (2.0 * beta) - 1.0;
        let c4_s = gamma / (beta * step);
        let c5_s = 1.0 - gamma / beta;
        let c6_s = step * (1.0 - gamma / (2.0 * beta));
        let f_next = eval_external(patterns, &pat_dof, ground.as_ref(), &mass, target, nf);
        let f_prev = eval_external(patterns, &pat_dof, ground.as_ref(), &mass, prev_time, nf);
        let mut prev_c0v = vec![0.0; nf];
        c0_matvec(&prev_vf, &mut prev_c0v);
        let mut prev_kelv = vec![0.0; nf];
        k_elastic.matvec(&prev_vf, &mut prev_kelv);

        let u_prev_full = u.clone();
        let v_prev_full = v.clone();
        let a_prev_full = a.clone();
        let mut u_try = u_prev_full.clone();

        let mut converged_sys = None;
        let mut last_dunorm = f64::INFINITY;
        let mut a_try_full = vec![0.0; n_full];
        let mut v_try_full = vec![0.0; n_full];
        for iter in 0..=opts.max_iter {
            // Newmark 运动学（仅在自由自由度更新，约束自由度恒为 0）
            for &g in &asm.free_global {
                let du = u_try[g] - u_prev_full[g];
                a_try_full[g] = c1_s * du - c2_s * v_prev_full[g] - c3_s * a_prev_full[g];
                v_try_full[g] = c4_s * du + c5_s * v_prev_full[g] + c6_s * a_prev_full[g];
            }
            let sys = assemble_trial(model, &u_try, &v_try_full, &free_of, nf)?;
            let mut vf_try = vec![0.0; nf];
            let mut af_try = vec![0.0; nf];
            for i in 0..nf {
                vf_try[i] = v_try_full[asm.free_global[i]];
                af_try[i] = a_try_full[asm.free_global[i]];
            }
            let mut c0v = vec![0.0; nf];
            c0_matvec(&vf_try, &mut c0v);
            let mut kelv = vec![0.0; nf];
            k_elastic.matvec(&vf_try, &mut kelv);
            let mut r = vec![0.0; nf];
            let mut scale = 1.0f64;
            for i in 0..nf {
                let cur = sys.fint[i]
                    + sys.fdamp[i]
                    + c0v[i]
                    + opts.rayleigh_mass * mass[i] * vf_try[i]
                    + opts.rayleigh_stiffness * kelv[i]
                    - f_next[i];
                let prev = prev_fint[i]
                    + prev_fdamp[i]
                    + prev_c0v[i]
                    + opts.rayleigh_mass * mass[i] * prev_vf[i]
                    + opts.rayleigh_stiffness * prev_kelv[i]
                    - f_prev[i];
                r[i] = mass[i] * af_try[i] + (1.0 + opts.alpha) * cur - opts.alpha * prev;
                scale = scale
                    .max((sys.fint[i] + sys.fdamp[i] - f_next[i]).abs())
                    .max(f_next[i].abs());
            }
            let rnorm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            let unorm = u_try.iter().map(|v| v * v).sum::<f64>().sqrt();
            let tol_abs = opts.tolerance * scale;
            if !rnorm.is_finite() {
                break;
            }
            if rnorm <= tol_abs && (iter == 0 || last_dunorm <= opts.tolerance * unorm.max(1e-12)) {
                converged_sys = Some(sys);
                break;
            }
            if iter == opts.max_iter {
                break;
            }
            // Jacobian J = M c1 + (1+α)(K_t + C_t c4 + C0 c4 + α_M M c4 + β_R K_el c4)
            let mut jcoo = CooAssembler::new(nf);
            for (i, &mi) in mass.iter().enumerate().take(nf) {
                let d = mi * c1_s + (1.0 + opts.alpha) * opts.rayleigh_mass * mi * c4_s;
                if d != 0.0 {
                    jcoo.add(i, i, d);
                }
            }
            let coef = 1.0 + opts.alpha;
            for i in 0..nf {
                for p in sys.k_col_ptr[i]..sys.k_col_ptr[i + 1] {
                    let row = sys.k_row_idx[p];
                    if row >= i {
                        jcoo.add(row, i, coef * sys.k_values[p]);
                    }
                }
                for p in sys.c_col_ptr[i]..sys.c_col_ptr[i + 1] {
                    let row = sys.c_row_idx[p];
                    if row >= i {
                        jcoo.add(row, i, coef * c4_s * sys.c_values[p]);
                    }
                }
            }
            if let Some((cp, ri, vals)) = &c0 {
                for j in 0..nf {
                    for p in cp[j]..cp[j + 1] {
                        let row = ri[p];
                        if row >= j {
                            jcoo.add(row, j, coef * c4_s * vals[p]);
                        }
                    }
                }
            }
            // K_elastic（Rayleigh 刚度项）下三角
            for j in 0..nf {
                for p in k_elastic.col_ptr[j]..k_elastic.col_ptr[j + 1] {
                    let row = k_elastic.row_idx[p];
                    if row >= j {
                        jcoo.add(
                            row,
                            j,
                            coef * opts.rayleigh_stiffness * c4_s * k_elastic.values[p],
                        );
                    }
                }
            }
            let (cp, ri, vals) = jcoo.into_csc();
            let factors = match fem_linalg::ldlt::Ldlt::factorize(nf, &cp, &ri, &vals, None) {
                Ok(f) => f,
                Err(_) => break,
            };
            let mut du = r.clone();
            if factors
                .solve_with_scratch(&mut du, 1, &mut Vec::with_capacity(nf))
                .is_err()
            {
                break;
            }
            let mut max_du = 0.0f64;
            for i in 0..nf {
                let d = -du[i];
                max_du = max_du.max(d.abs());
                u_try[asm.free_global[i]] += d;
            }
            last_dunorm = max_du;
        }

        if let Some(sys) = converged_sys {
            // 直接复用收敛迭代已按最终 (u_try, v_try_full) 组装好的 sys 与单元试算态，避免重复装配
            // 先保存本帧开始前的状态，再提交本帧；恢复这一帧时用的是更新前
            // 的内变量。
            hist_states.push(pre_state);
            for el in &model.elements {
                el.commit();
            }
            pre_state = capture_element_states(model);
            u = u_try;
            v = v_try_full;
            a = a_try_full;
            t = target;
            prev_time = t;
            prev_fint = sys.fint;
            prev_fdamp = sys.fdamp;
            prev_vf = (0..nf).map(|i| v[asm.free_global[i]]).collect();
            let uf: Vec<f64> = (0..nf).map(|i| u[asm.free_global[i]]).collect();
            hist_t.push(t);
            hist_u.push(u.clone());
            hist_v.push(v.clone());
            hist_a.push(a.clone());
            hist_spring.push(spring_force_vector(model, &u));
            hist_energy.push(energy_of(&mass, &prev_vf, &prev_fint, &uf));
            hist_links.push(link_forces_step(model, &u)?);
            cutbacks = 0;
            // 二分后逐步恢复名义步长
            if h < opts.dt {
                h = (h * 2.0).min(opts.dt);
            }
        } else {
            for el in &model.elements {
                el.revert();
            }
            h *= 0.5;
            cutbacks += 1;
            total_cutbacks += 1;
            if cutbacks > opts.max_cutbacks || h < opts.dt * 1e-9 {
                return Err(FemError::Invalid(format!(
                    "非线性瞬态不收敛：t={t:.6e} 处连续二分 {} 次，步长已降至 {h:.3e}；\
                     请检查本构参数、约束或减小初始 dt",
                    cutbacks
                )));
            }
        }
    }

    Ok(NonlinearTransientResult {
        time: hist_t,
        alpha: opts.alpha,
        displacements: hist_u,
        velocities: hist_v,
        accelerations: hist_a,
        spring_forces: hist_spring,
        step_states: hist_states,
        energy: hist_energy,
        link_forces: hist_links,
        link_element_ids: link_ids,
        link_kinds,
        cutbacks: total_cutbacks,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// 按时间帧恢复的非线性时程结果。
#[derive(Debug, Clone)]
pub struct NonlinearTransientStepRecovery {
    /// 该帧的全局位移。
    pub displacements: Vec<f64>,
    /// 该帧的全局速度。
    pub velocities: Vec<f64>,
    /// 该帧的全局加速度。
    pub accelerations: Vec<f64>,
    /// 该帧的弹簧力（口径同 [`NonlinearTransientResult::spring_forces`]）。
    pub spring_forces: Vec<f64>,
    /// 该帧的支座反力（固定支座含阻尼/地面惯性项；弹簧支座为 `−k·u`）。
    pub reactions: Vec<f64>,
    /// 该帧的逐单元局部端力（顺序 = `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
}

/// 上一帧的恢复历史（严格 HHT-α 反力所需）。
///
/// `previous_state` 是**上一帧开始前**的已提交单元内变量，即完整结果里的
/// `step_states[frame - 1]`；它与上一帧的位移/速度一起重做上一帧的单元试探，
/// 得到上一帧的 `f_int` 与阻尼项，从而按 `(1+α)T_n − αT_{n−1}` 加权。
#[derive(Debug, Clone, Copy)]
pub struct NonlinearTransientPreviousFrame<'a> {
    /// 上一帧的时刻
    pub time: f64,
    /// 上一帧开始前的已提交单元状态
    pub previous_state: &'a [ElementState],
    /// 上一帧的全局位移
    pub displacements: &'a [f64],
    /// 上一帧的全局速度
    pub velocities: &'a [f64],
}

struct FrameReactionTerms {
    /// 仅固定支座自由度非零：`f_int + C0·v + f_damp,nl + β_R K_el v + M a_g − F`。
    residual: Vec<f64>,
    element_forces: Vec<ElementForces>,
    spring_forces: Vec<f64>,
    /// 仅弹簧支座自由度非零：`k_s·u + β_R·k_s·v`。
    spring_dynamic: Vec<f64>,
}

/// 重做一帧的单元试探并组装该帧在固定支座上的动态残差项 `T_n`。
///
/// 调用后模型停留在该帧的试探状态；调用方负责在需要时再恢复其它帧。
#[allow(clippy::too_many_arguments)]
fn recompute_frame_reaction_terms(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    time: f64,
    previous_state: &[ElementState],
    u: &[f64],
    v: &[f64],
    rayleigh_stiffness: f64,
    mass_full: Option<&[f64]>,
) -> Result<FrameReactionTerms> {
    let n = model.n_dofs();
    restore_element_states(model, previous_state)?;
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let vlocal: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        el.set_velocity(&vlocal);
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        el.set_trial(&ctx)?;
    }
    let (fixed, spring) = support_masks(model);
    let (f_int, element_forces) = crate::analysis::recover_element_forces(model, u)?;
    let spring_forces = spring_force_vector(model, u);
    let spring_dynamic =
        crate::dynamic_reactions::spring_dynamic_force_vector(model, u, v, rayleigh_stiffness);
    // 非线性时程的 c0 排除非线性 Link；其阻尼力由 damping_force 提供。
    let damping_matrix = element_damping_matrix_reactions(model, v, &fixed, false)?;
    let nonlinear_damping = nonlinear_damping_force_reactions(model, u, v, &fixed)?;
    let k_velocity = elastic_velocity_reactions(model, v, &fixed)?;
    let rayleigh_k_v: Vec<f64> = k_velocity
        .into_iter()
        .map(|value| value * rayleigh_stiffness)
        .collect();
    let f_external = external_load_at(model, patterns, time, &fixed)?;
    let ground_mass = match (mass_full, ground_motion) {
        (Some(mass), Some(gm)) => {
            ground_motion_mass_reactions(model, Some(gm), time, mass, &fixed)?
        }
        _ => vec![0.0; n],
    };
    let mut residual = vec![0.0; n];
    for d in 0..n {
        if fixed[d] {
            residual[d] = f_int[d]
                + damping_matrix[d]
                + nonlinear_damping[d]
                + rayleigh_k_v[d]
                + ground_mass[d]
                - f_external[d];
        }
    }
    let _ = spring;
    Ok(FrameReactionTerms {
        residual,
        element_forces,
        spring_forces,
        spring_dynamic,
    })
}

/// 从完整结果恢复某一帧的非线性时程端力、反力与弹簧力。
///
/// `frame` 是 0 起的帧下标（含 t=0）。恢复用该帧开始前的已提交状态、该帧
/// 位移和速度重做一次单元试探；速度只参与本构（如摩擦系数、非线性阻尼），
/// 不写入持久化状态（速度历程本来就在 [`NonlinearTransientResult`] 里）。
///
/// 固定支座反力严格按 HHT-α 算法平衡恢复：
///
/// ```text
///   R_n = (1+α)·T_n − α·T_{n−1}   （n ≥ 1）
///   R_0 = T_0
/// ```
///
/// `T_n` 是该帧全部动态项（内力、阻尼、Rayleigh、地面惯性、外荷载）。因此
/// 恢复第 `n` 帧还需要第 `n−1` 帧的历史；本入口直接从结果里的
/// `step_states[n−1]`、位移、速度取得，不要求调用方另传。
///
/// 调用方必须传入**重新构造的初始模型**；函数内部会按模型编号恢复状态。
pub fn recover_nonlinear_transient_step(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    result: &NonlinearTransientResult,
    frame: usize,
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
) -> Result<NonlinearTransientStepRecovery> {
    if frame >= result.time.len() {
        return Err(FemError::Invalid(format!(
            "非线性时程帧恢复：帧号 {} 越界（结果有 {} 帧）",
            frame + 1,
            result.time.len()
        )));
    }
    if result.step_states.len() != result.time.len() {
        return Err(FemError::Invalid(format!(
            "非线性时程帧恢复：结果缺少与 {} 帧对应的最小状态快照（实际 {} 份）",
            result.time.len(),
            result.step_states.len()
        )));
    }
    if result.step_states.len() != result.displacements.len()
        || result.step_states.len() != result.velocities.len()
        || result.step_states.len() != result.accelerations.len()
    {
        return Err(FemError::Dimension(
            "非线性时程帧恢复：位移/速度/加速度与状态快照的帧数不一致".into(),
        ));
    }
    let u = &result.displacements[frame];
    let v = &result.velocities[frame];
    if u.len() != model.n_dofs() || v.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "非线性时程帧恢复：第 {} 帧位移/速度长度与模型自由度数 {} 不符",
            frame + 1,
            model.n_dofs()
        )));
    }

    let previous = if frame == 0 {
        None
    } else {
        Some(NonlinearTransientPreviousFrame {
            time: result.time[frame - 1],
            previous_state: &result.step_states[frame - 1],
            displacements: &result.displacements[frame - 1],
            velocities: &result.velocities[frame - 1],
        })
    };
    let forces = recover_nonlinear_transient_step_from_state_hht(
        model,
        patterns,
        ground_motion,
        result.time[frame],
        &result.step_states[frame],
        u,
        v,
        result.alpha,
        rayleigh_mass,
        rayleigh_stiffness,
        frame == 0,
        previous.as_ref(),
        None,
    )?;
    Ok(NonlinearTransientStepRecovery {
        displacements: u.clone(),
        velocities: v.clone(),
        accelerations: result.accelerations[frame].clone(),
        spring_forces: forces.spring_forces,
        reactions: forces.reactions,
        element_forces: forces.element_forces,
    })
}

/// 非线性时程单帧恢复的严格 HHT 入口。
///
/// 传入当前帧的开始前状态、位移/速度、`alpha`、Rayleigh 系数，以及
/// **上一帧历史**。固定支座反力按 `R_n = (1+α)T_n − αT_{n−1}` 计算；
/// 上一帧历史由 [`NonlinearTransientPreviousFrame`] 提供。
///
/// * `initial_frame = true`：首帧，没有上一帧，`previous_frame` 必须为 `None`，
///   反力取 `R_0 = T_0`；
/// * `alpha = 0`：当前帧平衡，上一帧历史可省略；
/// * 其余情况（`alpha ≠ 0` 的非首帧）：`previous_frame` 必须为 `Some`，否则
///   返回明确错误。本函数不猜测历史，也不使用瞬时平衡近似。
/// * `acceleration`：调用方给出的该帧加速度，将原样放入返回值的
///   [`TransientStepForces::accelerations`]；`None` 表示不输出该列，不补零。
#[allow(clippy::too_many_arguments)]
pub fn recover_nonlinear_transient_step_from_state_hht(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    time: f64,
    previous_state: &[ElementState],
    u: &[f64],
    v: &[f64],
    alpha: f64,
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
    initial_frame: bool,
    previous_frame: Option<&NonlinearTransientPreviousFrame<'_>>,
    acceleration: Option<&[f64]>,
) -> Result<TransientStepForces> {
    let n = model.n_dofs();
    if u.len() != n || v.len() != n {
        return Err(FemError::Dimension(format!(
            "非线性时程帧恢复：位移/速度长度 {} / {} 与模型自由度数 {n} 不符",
            u.len(),
            v.len()
        )));
    }
    if !u.iter().all(|value| value.is_finite()) || !v.iter().all(|value| value.is_finite()) {
        return Err(FemError::Invalid(
            "非线性时程帧恢复：位移或速度含非有限值".into(),
        ));
    }
    if !rayleigh_stiffness.is_finite() || !rayleigh_mass.is_finite() {
        return Err(FemError::InvalidOptions(
            "非线性时程帧恢复：Rayleigh 阻尼系数必须为有限数".into(),
        ));
    }
    if !alpha.is_finite() || !(-1.0 / 3.0..=0.0).contains(&alpha) {
        return Err(FemError::InvalidOptions(format!(
            "非线性时程帧恢复：HHT alpha 必须在 [-1/3, 0] 内，实际 {alpha}"
        )));
    }
    if !time.is_finite() {
        return Err(FemError::Invalid(format!(
            "非线性时程帧恢复：时间 {time} 不是有限数"
        )));
    }
    for (k, p) in patterns.iter().enumerate() {
        p.series.validate().map_err(|e| match e {
            FemError::InvalidOptions(m) => FemError::InvalidOptions(format!(
                "非线性时程帧恢复：荷载模式 #{k}（节点 {} comp {}）：{m}",
                p.node, p.comp
            )),
            other => other,
        })?;
    }
    if let Some(gm) = ground_motion {
        gm.series.validate()?;
    }
    if let Some(a) = acceleration {
        if a.len() != n {
            return Err(FemError::Dimension(format!(
                "非线性时程帧恢复：加速度长度 {} 与模型自由度数 {n} 不符",
                a.len()
            )));
        }
        if !a.iter().all(|value| value.is_finite()) {
            return Err(FemError::Invalid(
                "非线性时程帧恢复：加速度含非有限值".into(),
            ));
        }
    }
    if let Some(prev) = previous_frame {
        if prev.displacements.len() != n || prev.velocities.len() != n {
            return Err(FemError::Dimension(format!(
                "非线性时程帧恢复：上一帧位移/速度长度 {} / {} 与模型自由度数 {n} 不符",
                prev.displacements.len(),
                prev.velocities.len()
            )));
        }
        if !prev.displacements.iter().all(|value| value.is_finite())
            || !prev.velocities.iter().all(|value| value.is_finite())
        {
            return Err(FemError::Invalid(
                "非线性时程帧恢复：上一帧位移或速度含非有限值".into(),
            ));
        }
        if !prev.time.is_finite() {
            return Err(FemError::Invalid(format!(
                "非线性时程帧恢复：上一帧时间 {} 不是有限数",
                prev.time
            )));
        }
    }
    if initial_frame && previous_frame.is_some() {
        return Err(FemError::InvalidOptions(
            "非线性时程帧恢复：首帧（initialFrame）不应再传上一帧历史".into(),
        ));
    }
    if !initial_frame && alpha != 0.0 && previous_frame.is_none() {
        return Err(FemError::InvalidOptions(
            "非线性时程帧恢复：alpha ≠ 0 的非首帧 HHT 反力需要上一帧历史".into(),
        ));
    }
    let _state_guard = crate::state::ModelStateGuard::new(model);
    // 地面运动的固定支座惯性项需要全自由度质量。质量与路径状态无关，但装配
    // 入口要求模型可线性化；先 reset_state 再装配，与求解时的参考装配一致。
    let mass_full = if ground_motion.is_some() {
        model.reset_state();
        Some(assemble_for_modal_with_reference(model, None)?.mass_full)
    } else {
        None
    };
    let (fixed, spring) = support_masks(model);
    // 先算上一帧，最后算当前帧，让模型停在当前帧的试探状态（与旧入口一致）。
    let previous_terms = match previous_frame {
        Some(prev) if !initial_frame && alpha != 0.0 => Some(recompute_frame_reaction_terms(
            model,
            patterns,
            ground_motion,
            prev.time,
            prev.previous_state,
            prev.displacements,
            prev.velocities,
            rayleigh_stiffness,
            mass_full.as_deref(),
        )?),
        _ => None,
    };
    let current = recompute_frame_reaction_terms(
        model,
        patterns,
        ground_motion,
        time,
        previous_state,
        u,
        v,
        rayleigh_stiffness,
        mass_full.as_deref(),
    )?;
    let reactions = compose_hht_reactions(
        &fixed,
        &spring,
        &current.residual,
        previous_terms.as_ref().map(|p| p.residual.as_slice()),
        alpha,
        &current.spring_dynamic,
        previous_terms.as_ref().map(|p| p.spring_dynamic.as_slice()),
    )?;
    Ok(TransientStepForces {
        element_forces: current.element_forces,
        spring_forces: current.spring_forces,
        reactions,
        accelerations: acceleration.map(<[f64]>::to_vec),
    })
}

/// 已废弃的单帧瞬时口径入口：保留签名但显式拒绝。
///
/// 旧实现只按当前帧瞬时平衡恢复反力，与 HHT-α 求解器的算法平衡不一致。
/// 严格复用求解器口径需要 `alpha` 与上一帧历史；请改用
/// [`recover_nonlinear_transient_step_from_state_hht`]（完整结果用
/// [`recover_nonlinear_transient_step`]）。这里不再用瞬时近似冒充严格反力。
#[allow(clippy::too_many_arguments)]
pub fn recover_nonlinear_transient_step_from_state(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    time: f64,
    previous_state: &[ElementState],
    u: &[f64],
    v: &[f64],
    _rayleigh_mass: f64,
    _rayleigh_stiffness: f64,
) -> Result<TransientStepForces> {
    let _ = (model, patterns, ground_motion, time, previous_state, u, v);
    Err(FemError::InvalidOptions(
        "非线性时程单帧恢复：旧的瞬时平衡口径已移除；严格 HHT-α 反力需要 alpha 与上一帧历史，\
         请改用 recover_nonlinear_transient_step_from_state_hht（或完整结果入口 \
         recover_nonlinear_transient_step）"
            .into(),
    ))
}

struct TrialSys {
    k_col_ptr: Vec<usize>,
    k_row_idx: Vec<usize>,
    k_values: Vec<f64>,
    c_col_ptr: Vec<usize>,
    c_row_idx: Vec<usize>,
    c_values: Vec<f64>,
    fint: Vec<f64>,
    fdamp: Vec<f64>,
}

fn assemble_trial(
    model: &Model,
    u: &[f64],
    v: &[f64],
    free_of: &[usize],
    nf: usize,
) -> Result<TrialSys> {
    let mut kcoo = CooAssembler::new(nf);
    let mut ccoo = CooAssembler::new(nf);
    let mut fint = vec![0.0; nf];
    let mut fdamp = vec![0.0; nf];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        // 速度输入（局部顺序）
        let vloc: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        el.set_velocity(&vloc);
        el.set_trial(&ctx)?;
        let (k, f) = el.tangent(&ctx)?;
        let fd = el.damping_force(&ctx)?;
        let ct = el.tangent_damping(&ctx)?;
        let nl = dof_index.len();
        for a in 0..nl {
            let fa = free_of[dof_index[a]];
            if fa == usize::MAX {
                continue;
            }
            fint[fa] += f[a];
            fdamp[fa] += fd[a];
            for b in 0..nl {
                let fb = free_of[dof_index[b]];
                if fb == usize::MAX {
                    continue;
                }
                if fa >= fb {
                    kcoo.add(fa, fb, k[a * nl + b]);
                    ccoo.add(fa, fb, ct[a * nl + b]);
                }
            }
        }
    }
    add_spring_terms(model, u, free_of, &mut fint, &mut kcoo);
    let (k_col_ptr, k_row_idx, k_values) = kcoo.into_csc();
    let (c_col_ptr, c_row_idx, c_values) = ccoo.into_csc();
    Ok(TrialSys {
        k_col_ptr,
        k_row_idx,
        k_values,
        c_col_ptr,
        c_row_idx,
        c_values,
        fint,
        fdamp,
    })
}

fn eval_external(
    patterns: &[LoadPattern],
    pat_dof: &[Option<usize>],
    ground: Option<&GroundTerm>,
    mass: &[f64],
    t: f64,
    nf: usize,
) -> Vec<f64> {
    let mut f = vec![0.0; nf];
    for (p, dof) in patterns.iter().zip(pat_dof.iter()) {
        if let Some(i) = dof {
            f[*i] += p.series.at(t);
        }
    }
    if let Some(g) = ground {
        let ag = g.series.at(t);
        for &i in &g.dofs {
            f[i] -= mass[i] * ag;
        }
    }
    f
}

fn energy_of(mass: &[f64], v: &[f64], fint: &[f64], u: &[f64]) -> f64 {
    let mut e = 0.0;
    for i in 0..mass.len().min(v.len()).min(fint.len()) {
        e += 0.5 * mass[i] * v[i] * v[i];
        if i < u.len() {
            e += 0.5 * u[i] * fint[i];
        }
    }
    e
}

fn link_inventory(model: &Model) -> (Vec<u32>, Vec<String>) {
    let mut ids = Vec::new();
    let mut kinds = Vec::new();
    for el in &model.elements {
        if let Some(kind) = el.link_kind() {
            ids.push(el.id());
            kinds.push(kind.to_string());
        }
    }
    (ids, kinds)
}

fn link_forces_step(model: &Model, u: &[f64]) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for el in &model.elements {
        if el.link_kind().is_none() {
            continue;
        }
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let (_, mut f_global) = el.tangent(&ctx)?;
        let f_damp = el.damping_force(&ctx)?;
        if f_damp.len() == f_global.len() {
            for (fg, &fd) in f_global.iter_mut().zip(f_damp.iter()) {
                *fg += fd;
            }
        }
        let local = el.local_end_forces(&ctx, &f_global)?;
        out.extend_from_slice(&local);
        let def = el
            .link_local_deformation(&ctx)?
            .unwrap_or_else(|| vec![0.0; 6]);
        out.extend_from_slice(&def);
    }
    Ok(out)
}
