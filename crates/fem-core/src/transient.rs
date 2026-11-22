//! **P6 瞬态动力分析**：Newmark-β 直接积分 + Rayleigh 阻尼。
//!
//! 求解 `M ü + C u̇ + K u = F(t)`，其中
//!
//! * `M` 为集中质量（对角；来自自重密度与节点集中质量）
//! * `C = α M + β_R K`（Rayleigh 阻尼）
//! * `K` 由 `analysis::assemble_for_modal` 装配 —— **包含节点弹簧支座**
//!   （`Model::add_spring`）的刚度，因此弹簧同时提供恢复力与刚度阻尼力；
//!   弹簧力 `k·u(t)` 逐时间步记录在 [`TransientResult::spring_forces`]
//! * 积分格式：Newmark-β，`β = 1/4, γ = 1/2` 即**平均加速度法**，无条件稳定
//!
//! ## 算法
//!
//! ```text
//!   K_eff = K + (γ/(βΔt))·C + 1/(βΔt²)·M          （时间步长不变 ⇒ 只分解一次）
//!   F_eff = F(t+Δt) + M·[1/(βΔt²)u + 1/(βΔt)u̇ + (1/(2β)−1)ü]
//!                 + C·[(γ/(βΔt))u + (γ/β−1)u̇ + Δt(γ/(2β)−1)ü]
//!   u_{n+1} = K_eff⁻¹ F_eff
//!   ü_{n+1} = 1/(βΔt²)(u_{n+1}−u_n) − 1/(βΔt)u̇_n − (1/(2β)−1)ü_n
//!   u̇_{n+1} = u̇_n + Δt[(1−γ)ü_n + γü_{n+1}]
//! ```
//!
//! 荷载用**时间序列**描述（常数 / 线性 / 简谐），便于从 WASM 侧传纯数据。
//!
//! ## 能力边界：本路径是**线性**的
//!
//! `K` 与 `M` 只在 `t = 0` 装配一次、之后不变，因此：
//!
//! * **不支持材料非线性的动力时程**。集中塑性铰单元
//!   （[`crate::element::frame3d_plastic::Frame3DPlastic`]）的质量为零，且其刚度
//!   会随塑性状态变化；把它放进 `solve_transient` 会被当作**常刚度**处理，
//!   结果没有物理意义（塑性耗能被静默丢弃）。
//! * 抗震**滞回**分析请用**位移控制的增量非线性静力**：
//!   [`crate::nonlinear::solve_static_nonlinear_from`]（内核）/
//!   wasm `solveNonlinearIncremental`，逐点驱动三角波或地震位移历程。真正的
//!   弹塑性 Newmark 时程需要每步重装配、迭代求解，**尚未实现**。

use web_time::Instant;

use crate::analysis::spring_forces as spring_force_vector;
use crate::assembly::CooAssembler;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 时间序列（荷载随时间变化）。
#[derive(Debug, Clone, Copy)]
pub enum TimeSeries {
    /// 常量 `f0`
    Constant(f64),
    /// 线性 `f0 + slope·t`
    Linear { f0: f64, slope: f64 },
    /// 简谐 `amp·sin(2πt/T + phase)`
    Trig { amp: f64, period: f64, phase: f64 },
}

impl TimeSeries {
    pub fn at(&self, t: f64) -> f64 {
        match *self {
            TimeSeries::Constant(v) => v,
            TimeSeries::Linear { f0, slope } => f0 + slope * t,
            TimeSeries::Trig { amp, period, phase } => {
                amp * (2.0 * std::f64::consts::PI * t / period + phase).sin()
            }
        }
    }
}

/// 荷载模式：节点 + 分量 + 时间序列。
#[derive(Debug, Clone, Copy)]
pub struct LoadPattern {
    pub node: u32,
    pub comp: usize,
    pub series: TimeSeries,
}

/// 瞬态分析选项。
#[derive(Debug, Clone)]
pub struct TransientOptions {
    /// 时间步长
    pub dt: f64,
    /// 步数（总时长 = dt × steps）
    pub steps: usize,
    /// Newmark β（1/4 = 平均加速度）
    pub beta: f64,
    /// Newmark γ（1/2）
    pub gamma: f64,
    /// Rayleigh 质量阻尼系数 α
    pub rayleigh_mass: f64,
    /// Rayleigh 刚度阻尼系数 β_R
    pub rayleigh_stiffness: f64,
    /// 初始速度（长度 = 总自由度数；`None` 则全零）
    pub initial_velocity: Option<Vec<f64>>,
}

impl Default for TransientOptions {
    fn default() -> Self {
        Self {
            dt: 0.01,
            steps: 100,
            beta: 0.25,
            gamma: 0.5,
            rayleigh_mass: 0.0,
            rayleigh_stiffness: 0.0,
            initial_velocity: None,
        }
    }
}

/// 瞬态分析结果。
#[derive(Debug, Clone)]
pub struct TransientResult {
    /// 时间点（长度 steps+1，含 t=0）
    pub time: Vec<f64>,
    /// 位移历程：`history[step]` 长度 = 总自由度数
    pub displacements: Vec<Vec<f64>>,
    /// 速度历程
    pub velocities: Vec<Vec<f64>>,
    /// 加速度历程
    pub accelerations: Vec<Vec<f64>>,
    /// **弹簧力历程** `k·u(t)`：`spring_forces[step]` 长度 = 总自由度数，
    /// 仅弹簧支座自由度非零，口径同 [`crate::analysis::LinearResult::spring_forces`]
    /// （与位移同号 = 结构作用在地面上的力）。
    ///
    /// 刚度阻尼 `C = αM + β_R K` 中的 `K` **包含**节点弹簧刚度
    /// （`analysis::assemble_for_modal` 装配，见 [`solve_transient`] 模块文档），
    /// 因此弹簧不仅提供静力刚度，也参与阻尼力。
    pub spring_forces: Vec<Vec<f64>>,
    /// 每步总能量 `½u̇ᵀMu̇ + ½uᵀKu`（无阻尼时用于能量守恒检查）
    pub energy: Vec<f64>,
    /// 分析耗时（ms）
    pub total_ms: f64,
}

/// Newmark-β 瞬态分析。
pub fn solve_transient(
    model: &Model,
    patterns: &[LoadPattern],
    opts: &TransientOptions,
) -> Result<TransientResult> {
    if opts.dt <= 0.0 || opts.steps == 0 {
        return Err(FemError::Invalid("瞬态分析：dt 必须 > 0 且 steps > 0".into()));
    }
    let t0 = Instant::now();
    let asm = crate::analysis::assemble_for_modal(model)?;
    let nf = asm.n_free;
    let (beta, gamma) = (opts.beta, opts.gamma);
    if beta <= 0.0 {
        return Err(FemError::Invalid("瞬态分析：beta 必须 > 0".into()));
    }
    let dt = opts.dt;

    // ---- 荷载源节点/分量 → 自由自由度索引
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
        pat_dof.push(asm.free_global.iter().position(|&g| g == gi));
    }

    // ---- 有效刚度 K_eff = K(1 + γβ_R/(βΔt)) + M·(αγ/(βΔt) + 1/(βΔt²))
    let scale_k = 1.0 + gamma * opts.rayleigh_stiffness / (beta * dt);
    let scale_m = opts.rayleigh_mass * gamma / (beta * dt) + 1.0 / (beta * dt * dt);
    let mut keff = CooAssembler::new(nf);
    for j in 0..nf {
        for p in asm.col_ptr[j]..asm.col_ptr[j + 1] {
            keff.add(asm.row_idx[p], j, asm.values[p] * scale_k);
        }
        keff.add(j, j, asm.mass[j] * scale_m);
    }
    let (cp, ri, vals) = keff.to_csc();
    let factors = fem_linalg::ldlt::Ldlt::factorize(nf, &cp, &ri, &vals, Some(&asm.perm))?;

    // ---- 状态的初始值
    let mut u = vec![0.0f64; nf];
    let mut v = match &opts.initial_velocity {
        Some(iv) => {
            if iv.len() != model.n_dofs() {
                return Err(FemError::Dimension("初始速度长度不符".into()));
            }
            asm.free_global.iter().map(|&g| iv[g]).collect()
        }
        None => vec![0.0f64; nf],
    };
    let mut a = vec![0.0f64; nf]; // 初始加速度：由平衡方程求解（u̇=0 时）

    // 初始加速度：M a = F(0) − C v − K u（集中质量 ⇒ 逐点除）
    let f0 = eval_load(patterns, &pat_dof, 0.0, nf);
    let mut ku0 = vec![0.0f64; nf];
    asm.matvec(&u, &mut ku0); // K·u0 = 0（u0 为零）
    let mut kv0 = vec![0.0f64; nf];
    asm.matvec(&v, &mut kv0); // K·v0（初始速度可能非零）
    for i in 0..nf {
        let cv = opts.rayleigh_mass * asm.mass[i] * v[i] + opts.rayleigh_stiffness * kv0[i];
        if asm.mass[i] > 0.0 {
            a[i] = (f0[i] - cv - ku0[i]) / asm.mass[i];
        }
    }

    let mut time = Vec::with_capacity(opts.steps + 1);
    let mut hist_u = Vec::with_capacity(opts.steps + 1);
    let mut hist_v = Vec::with_capacity(opts.steps + 1);
    let mut hist_a = Vec::with_capacity(opts.steps + 1);
    let mut hist_spring = Vec::with_capacity(opts.steps + 1);
    let mut energy = Vec::with_capacity(opts.steps + 1);

    let to_global = |local: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0f64; model.n_dofs()];
        for (i, &gi) in asm.free_global.iter().enumerate() {
            g[gi] = local[i];
        }
        g
    };
    let energy_of = |u: &[f64], v: &[f64]| -> f64 {
        let mut ku = vec![0.0f64; nf];
        asm.matvec(u, &mut ku);
        let mut e = 0.0;
        for i in 0..nf {
            e += 0.5 * asm.mass[i] * v[i] * v[i];
        }
        let mut ep = 0.0;
        for i in 0..nf {
            ep += 0.5 * u[i] * ku[i];
        }
        e + ep
    };

    time.push(0.0);
    hist_u.push(to_global(&u));
    hist_v.push(to_global(&v));
    hist_a.push(to_global(&a));
    hist_spring.push(spring_force_vector(model, &to_global(&u)));
    energy.push(energy_of(&u, &v));

    let c1 = 1.0 / (beta * dt * dt);
    let c2 = 1.0 / (beta * dt);
    let c3 = 1.0 / (2.0 * beta) - 1.0;

    for step in 0..opts.steps {
        let t_next = (step + 1) as f64 * dt;
        // 有效荷载 F_eff = F(t+Δt) + M·[c1 u + c2 v + c3 a] + C·[γ/(βΔt)u + (γ/β−1)v + Δt(γ/(2β)−1)a]
        let mut fe = eval_load(patterns, &pat_dof, t_next, nf);
        let mut cvvec = vec![0.0f64; nf];
        for i in 0..nf {
            cvvec[i] = gamma / (beta * dt) * u[i]
                + (gamma / beta - 1.0) * v[i]
                + dt * (gamma / (2.0 * beta) - 1.0) * a[i];
        }
        let mut kcv = vec![0.0f64; nf];
        if opts.rayleigh_stiffness != 0.0 {
            asm.matvec(&cvvec, &mut kcv);
        }
        for i in 0..nf {
            let mi = asm.mass[i];
            fe[i] += mi * (c1 * u[i] + c2 * v[i] + c3 * a[i]);
            fe[i] += opts.rayleigh_mass * mi * cvvec[i];
            fe[i] += opts.rayleigh_stiffness * kcv[i];
        }

        // 求解
        let mut u_next = fe;
        factors.solve(&mut u_next)?;

        // 更新加速度与速度
        let mut a_next = vec![0.0f64; nf];
        for i in 0..nf {
            a_next[i] = c1 * (u_next[i] - u[i]) - c2 * v[i] - c3 * a[i];
        }
        let mut v_next = vec![0.0f64; nf];
        for i in 0..nf {
            v_next[i] = v[i] + dt * ((1.0 - gamma) * a[i] + gamma * a_next[i]);
        }

        u = u_next;
        v = v_next;
        a = a_next;
        time.push(t_next);
        energy.push(energy_of(&u, &v));
        hist_u.push(to_global(&u));
        hist_v.push(to_global(&v));
        hist_a.push(to_global(&a));
        hist_spring.push(spring_force_vector(model, &to_global(&u)));
    }

    Ok(TransientResult {
        time,
        displacements: hist_u,
        velocities: hist_v,
        accelerations: hist_a,
        spring_forces: hist_spring,
        energy,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// 计算某时刻的荷载向量（自由自由度坐标）。
fn eval_load(patterns: &[LoadPattern], pat_dof: &[Option<usize>], t: f64, nf: usize) -> Vec<f64> {
    let mut f = vec![0.0f64; nf];
    for (p, dof) in patterns.iter().zip(pat_dof.iter()) {
        if let Some(i) = dof {
            f[*i] += p.series.at(t);
        }
    }
    f
}
