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
//! 荷载用**时间序列**描述（常数 / 线性 / 简谐 / **表格**），便于从 WASM 侧传纯数据。
//! 表格波形是离散时间-幅值点（真实地震记录），线性插值、区间外取端点值。
//!
//! ## 地面运动（基底加速度，一致激励）
//!
//! [`TransientOptions::ground_motion`] 给出基底加速度 `a_g(t)`（同样是
//! [`TimeSeries`]，因此闭式与真实记录都可用）。每个时间步的荷载向量为
//!
//! ```text
//!   f_eff(t) = f_nodal(t) − M·r·a_g(t)
//! ```
//!
//! 其中 `r` 是影响向量（`comp` 方向**平动**自由度为 1，其余 0），`M` 是
//! 本求解器实际使用的质量矩阵（当前为集中质量对角阵，见模块开头）。符号
//! 推导：设 `u` 为相对位移，
//!
//! ```text
//!   M ü + C u̇ + K u = f_nodal          （结构自身坐标，u 为相对基底位移）
//!   绝对加速度 = ü + r·a_g  ⇒ 惯性力 −M(ü + r a_g)
//!   ⇒ M ü + C u̇ + K u = f_nodal − M·r·a_g
//! ```
//!
//! 因此地震等效荷载与地面加速度**反号**（`a_g > 0` 时惯性力沿负方向）。
//! `ground_motion = None` 时不执行任何额外运算，结果与旧实现**逐位一致**。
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

use std::borrow::Cow;

use crate::analysis::{
    assemble_for_modal_with_reference, spring_forces as spring_force_vector, ElementForces,
};
use crate::assembly::CooAssembler;
use crate::dynamic_reactions::{
    compose_dynamic_reactions, elastic_velocity_reactions_with_reference,
    element_damping_matrix_reactions, external_load_at, ground_motion_mass_reactions,
    support_masks,
};
use crate::error::{FemError, Result};
use crate::model::Model;

/// 表格波形允许的最大点数（首版限制：wasm 传参 + 二分查找的工程上限）。
///
/// 超出时**显式拒绝**（错误码 `INVALID_OPTIONS`）并提示重采样，
/// 不静默截断——截断会改变输入波形的频谱含量。
pub const MAX_TABLE_POINTS: usize = 10_000;

/// 时间序列（荷载 / 地面加速度随时间变化）。
#[derive(Debug, Clone)]
pub enum TimeSeries {
    /// 常量 `f0`
    Constant(f64),
    /// 线性 `f0 + slope·t`
    Linear { f0: f64, slope: f64 },
    /// 简谐 `amp·sin(2πt/T + phase)`
    Trig { amp: f64, period: f64, phase: f64 },
    /// **表格波形**：离散时间-幅值点，**线性插值**；`t` 落在 `[times[0],
    /// times[last]]` 外时取**端点值**（不外推、不报错）。
    ///
    /// 不变量（[`TimeSeries::validate`] 强制）：`times.len() == values.len()`、
    /// 至少 2 点、`times` **严格递增**、所有值有限。请用
    /// [`TimeSeries::table`] 构造以获得即时校验。
    Table { times: Vec<f64>, values: Vec<f64> },
}

impl TimeSeries {
    /// 构造并校验表格波形（推荐入口：失败早于求解）。
    ///
    /// 校验项：长度相等、至少 2 点、≤ [`MAX_TABLE_POINTS`] 点、时间严格递增、
    /// 时间与幅值全部有限。失败返回 `INVALID_OPTIONS`（输入数据问题）。
    pub fn table(times: Vec<f64>, values: Vec<f64>) -> Result<Self> {
        let s = Self::Table { times, values };
        s.validate()?;
        Ok(s)
    }

    /// 校验时间序列参数（目前只有 `Table` 有可校验的不变量）。
    pub fn validate(&self) -> Result<()> {
        let TimeSeries::Table { times, values } = self else {
            return Ok(());
        };
        if times.len() != values.len() {
            return Err(FemError::InvalidOptions(format!(
                "时间序列表格：times 有 {} 个点、values 有 {} 个点，长度必须相等",
                times.len(),
                values.len()
            )));
        }
        if times.len() < 2 {
            return Err(FemError::InvalidOptions(format!(
                "时间序列表格：至少需要 2 个点（当前 {} 个），否则无法插值",
                times.len()
            )));
        }
        if times.len() > MAX_TABLE_POINTS {
            return Err(FemError::InvalidOptions(format!(
                "时间序列表格：点数 {} 超过上限 {MAX_TABLE_POINTS}，请先重采样（首版 wasm 传参上限）",
                times.len()
            )));
        }
        for (i, &t) in times.iter().enumerate() {
            if !t.is_finite() {
                return Err(FemError::InvalidOptions(format!(
                    "时间序列表格：第 {i} 个时间点非有限值（{t}）"
                )));
            }
        }
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(FemError::InvalidOptions(format!(
                    "时间序列表格：第 {i} 个幅值非有限值（{v}）"
                )));
            }
        }
        for i in 1..times.len() {
            if times[i] <= times[i - 1] {
                return Err(FemError::InvalidOptions(format!(
                    "时间序列表格：时间必须严格递增，第 {i} 点 t={} 不大于前一点 t={}",
                    times[i],
                    times[i - 1]
                )));
            }
        }
        Ok(())
    }

    /// 求 `t` 时刻的值。
    ///
    /// 表格波形用**二分查找**（`partition_point`，O(log n)）定位区间；
    /// 区间外取端点值。非法表格（未通过 [`TimeSeries::validate`]）上的行为未定义，
    /// 请经 [`TimeSeries::table`] 构造或由 `solve_transient` 先校验。
    pub fn at(&self, t: f64) -> f64 {
        match self {
            TimeSeries::Constant(v) => *v,
            TimeSeries::Linear { f0, slope } => f0 + slope * t,
            TimeSeries::Trig { amp, period, phase } => {
                amp * (2.0 * std::f64::consts::PI * t / period + phase).sin()
            }
            TimeSeries::Table { times, values } => {
                let n = times.len().min(values.len());
                if n == 0 {
                    return 0.0;
                }
                if n == 1 {
                    return values[0];
                }
                // 第一个 times[i] > t 的位置；i=0 ⇒ t < times[0]，i=n ⇒ t ≥ times[n-1]
                let i = times[..n].partition_point(|&x| x <= t);
                if i == 0 {
                    values[0]
                } else if i >= n {
                    values[n - 1]
                } else {
                    let (t0, t1) = (times[i - 1], times[i]);
                    let w = (t - t0) / (t1 - t0);
                    // 加权平均形式：节点处（w=0）与中点（w=0.5）都精确
                    (1.0 - w) * values[i - 1] + w * values[i]
                }
            }
        }
    }
}

/// 荷载模式：节点 + 分量 + 时间序列。
#[derive(Debug, Clone)]
pub struct LoadPattern {
    pub node: u32,
    pub comp: usize,
    pub series: TimeSeries,
}

/// **地面运动**（基底加速度，一致激励）。
///
/// 只支持**平动**方向：`comp` 0=UX、1=UY、2=UZ（转动地面运动没有工程含义，
/// 显式拒绝）。`series` 是地面加速度时程 `a_g(t)`（单位 m/s²），既可以是
/// 闭式波形，也可以是**真实地震记录表格**（[`TimeSeries::Table`]）。
#[derive(Debug, Clone)]
pub struct GroundMotion {
    /// 地面运动方向：0=UX、1=UY、2=UZ（每节点平动分量）
    pub comp: usize,
    /// 地面加速度时程 `a_g(t)`（m/s²）
    pub series: TimeSeries,
}

impl GroundMotion {
    /// 支持的最大平动分量（0=UX、1=UY、2=UZ）。
    pub const MAX_TRANSLATIONAL_COMP: usize = 2;

    /// 构造地面运动并校验方向（只支持平动）。
    ///
    /// 失败返回 `INVALID_OPTIONS`。模型 `ndf` 是否覆盖该分量由
    /// `solve_transient` 校验（构造时还拿不到模型）。
    pub fn new(comp: usize, series: TimeSeries) -> Result<Self> {
        series.validate()?;
        if comp > Self::MAX_TRANSLATIONAL_COMP {
            return Err(FemError::InvalidOptions(format!(
                "地面运动只支持平动方向 comp ∈ {{0=UX, 1=UY, 2=UZ}}，\
                 收到 comp={comp}（转动方向的地面运动没有工程含义，已拒绝）"
            )));
        }
        Ok(Self { comp, series })
    }

    /// 方向名（`UX` / `UY` / `UZ`）。
    pub fn direction(&self) -> &'static str {
        ["UX", "UY", "UZ"].get(self.comp).copied().unwrap_or("?")
    }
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
    /// **地面运动**（基底加速度，一致激励）。`None` 表示无地面运动，
    /// 此时结果与旧实现**逐位一致**。
    pub ground_motion: Option<GroundMotion>,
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
            ground_motion: None,
        }
    }
}

/// 瞬态分析结果。
#[derive(Debug, Clone)]
pub struct TransientResult {
    /// 时间点（长度 steps+1，含 t=0）
    pub time: Vec<f64>,
    /// 位移历程：`history[step]` 长度 = 总自由度数
    ///
    /// 对含悬链线索的模型，线性时程在预加载参考构形上线性化，这里是相对该
    /// 参考构形的**增量位移** `Δu`；逐帧恢复端力/反力时由
    /// [`recover_transient_step`] 内部合并成绝对位移 `u_ref + Δu`。
    pub displacements: Vec<Vec<f64>>,
    /// 速度历程
    pub velocities: Vec<Vec<f64>>,
    /// 加速度历程
    pub accelerations: Vec<Vec<f64>>,
    /// **弹簧力历程** `k·u(t)`：`spring_forces[step]` 长度 = 总自由度数，
    /// 仅弹簧支座自由度非零，口径同 [`crate::analysis::LinearResult::spring_forces`]
    /// （与位移同号 = 结构作用在地面上的力）。
    ///
    /// 对含悬链线索的模型，这里用上一条的增量位移计算（即 `k·Δu`）；
    /// [`recover_transient_step`] 返回的 `spring_forces` 则是含预加载的绝对
    /// 弹簧力 `k·(u_ref + Δu)`。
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
        return Err(FemError::Invalid(
            "瞬态分析：dt 必须 > 0 且 steps > 0".into(),
        ));
    }
    // P4.1：纯板/纯膜只交付线性静力 + 模态；时程未做动力基准，显式拒绝。
    model.ensure_no_plate_or_membrane("时程分析")?;
    model.ensure_no_tension_membrane("时程分析")?;
    // P5.1：实体单元只交付线性静力 + 模态（时程未做实体动力基准）。
    model.ensure_no_any_solid("时程分析")?;
    let t0 = Instant::now();
    // 悬链线：参考线性化动力分析 —— K、M 取自预加载平衡构形，几何 / 材料
    // 非线性只在预平衡里求解，时程积分本身是线性的（见 CatenaryCable 文档）。
    let catenary_ref = crate::analysis::catenary_reference(model)?;
    let asm = crate::analysis::assemble_for_modal_with_reference(model, catenary_ref.as_deref())?;
    let nf = asm.n_free;
    let elem_damping = asm.damping.as_ref();
    let (beta, gamma) = (opts.beta, opts.gamma);
    if beta <= 0.0 {
        return Err(FemError::Invalid("瞬态分析：beta 必须 > 0".into()));
    }
    let dt = opts.dt;

    // ---- 时程输入校验（表格波形的长度/递增/有限性；非法 ⇒ INVALID_OPTIONS）
    for (k, p) in patterns.iter().enumerate() {
        p.series.validate().map_err(|e| match e {
            FemError::InvalidOptions(m) => FemError::InvalidOptions(format!(
                "荷载模式 #{k}（节点 {} comp {}）：{m}",
                p.node, p.comp
            )),
            other => other,
        })?;
    }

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

    // ---- 地面运动：影响向量 r（comp 方向平动自由度为 1）
    //
    // 只把 `r_i = 1` 的自由自由度记下来，逐步叠加 `−m_i·a_g(t)`（集中质量
    // 对角阵 ⇒ `(M·r)_i = m_i`）。转动方向、无质量、该方向无自由自由度都显式报错。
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
                    "地面运动只支持平动方向（comp 0=UX / 1=UY / 2=UZ），\
                     收到 comp={}（ndf=6 时 comp 3..5 是转角 RX/RY/RZ；\
                     转动方向的地面运动没有工程含义，已拒绝）",
                    gm.comp
                )));
            }
            // 2D 框架（ndf=3, dim=2）的分量 2 是 θz 转角，不是 UZ：
            // 按 `Model::new_with_dim(3, 2)` 的口径，0/1 才是平动。
            if model.ndf == 3 && model.dim() == 2 && gm.comp == 2 {
                return Err(FemError::InvalidOptions(
                    "地面运动只支持平动方向：本模型是 2D 框架（ndf=3, dim=2），\
                     comp=2 是 θz 转角，请用 comp=0 (UX) 或 comp=1 (UY)"
                        .into(),
                ));
            }
            gm.series.validate()?;
            let dir = gm.direction();
            let comp_dofs: Vec<usize> = asm
                .free_global
                .iter()
                .enumerate()
                .filter(|&(_, &gi)| gi % model.ndf == gm.comp)
                .map(|(li, _)| li)
                .collect();
            if comp_dofs.is_empty() {
                return Err(FemError::InvalidOptions(format!(
                    "地面运动 {dir} 方向没有自由自由度（该方向没有单元，或全部被约束）"
                )));
            }
            let dofs: Vec<usize> = comp_dofs
                .iter()
                .copied()
                .filter(|&i| asm.mass[i] > 0.0)
                .collect();
            if dofs.is_empty() {
                return Err(FemError::Invalid(format!(
                    "地面运动需要质量矩阵：模型在 {dir} 方向没有质量。\
                     请给单元设置材料密度（自重）或添加节点集中质量（addNodalMass）；\
                     不会把无密度当作 0 静默计算"
                )));
            }
            Some(GroundTerm {
                dofs,
                series: gm.series.clone(),
            })
        }
    };

    // ---- 有效刚度 K_eff = K(1 + γβ_R/(βΔt)) + M·(αγ/(βΔt) + 1/(βΔt²))（仅装下三角）
    let scale_k = 1.0 + gamma * opts.rayleigh_stiffness / (beta * dt);
    let scale_m = opts.rayleigh_mass * gamma / (beta * dt) + 1.0 / (beta * dt * dt);
    // 单元阻尼：C_eff = C_elem + αM + β_R K，出现在 K_eff 的 γ/(βΔt)·C 项。
    let scale_c = gamma / (beta * dt);
    let mut keff = CooAssembler::with_capacity(nf, asm.values.len() / 2 + nf + 1);
    for j in 0..nf {
        for p in asm.col_ptr[j]..asm.col_ptr[j + 1] {
            let r = asm.row_idx[p];
            if r >= j {
                keff.add(r, j, asm.values[p] * scale_k);
            }
        }
        keff.add(j, j, asm.mass[j] * scale_m);
    }
    if let Some(c) = elem_damping {
        for j in 0..nf {
            for p in c.col_ptr[j]..c.col_ptr[j + 1] {
                let r = c.row_idx[p];
                if r >= j {
                    keff.add(r, j, c.values[p] * scale_c);
                }
            }
        }
    }
    let (cp, ri, vals) = keff.into_csc();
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
    let mut f0 = eval_load(patterns, &pat_dof, 0.0, nf);
    apply_ground(&mut f0, ground.as_ref(), &asm.mass, 0.0);
    let mut ku0 = vec![0.0f64; nf];
    asm.matvec(&u, &mut ku0); // K·u0 = 0（u0 为零）
    let mut kv0 = vec![0.0f64; nf];
    asm.matvec(&v, &mut kv0); // K·v0（初始速度可能非零）
    let mut cv0 = vec![0.0f64; nf];
    if let Some(c) = elem_damping {
        c.matvec(nf, &v, &mut cv0);
    }
    for i in 0..nf {
        let cv =
            opts.rayleigh_mass * asm.mass[i] * v[i] + opts.rayleigh_stiffness * kv0[i] + cv0[i];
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
    let mut ku_buf = vec![0.0f64; nf];
    let mut energy_of = |u: &[f64], v: &[f64]| -> f64 {
        asm.matvec(u, &mut ku_buf);
        let mut e = 0.0;
        for i in 0..nf {
            e += 0.5 * asm.mass[i] * v[i] * v[i];
        }
        let mut ep = 0.0;
        for i in 0..nf {
            ep += 0.5 * u[i] * ku_buf[i];
        }
        e + ep
    };

    time.push(0.0);
    let u0_global = to_global(&u);
    hist_spring.push(spring_force_vector(model, &u0_global));
    hist_u.push(u0_global);
    hist_v.push(to_global(&v));
    hist_a.push(to_global(&a));
    energy.push(energy_of(&u, &v));

    let c1 = 1.0 / (beta * dt * dt);
    let c2 = 1.0 / (beta * dt);
    let c3 = 1.0 / (2.0 * beta) - 1.0;

    // 复用时间步内的中间工作缓冲区，避免每步重复堆分配
    let mut cvvec = vec![0.0f64; nf];
    let mut kcv = vec![0.0f64; nf];
    let mut ccv = vec![0.0f64; nf];
    let mut solve_scratch = Vec::with_capacity(nf);
    let mut u_next = vec![0.0f64; nf];
    let mut a_next = vec![0.0f64; nf];
    let mut v_next = vec![0.0f64; nf];

    for step in 0..opts.steps {
        let t_next = (step + 1) as f64 * dt;
        // 有效荷载 F_eff = F(t+Δt) + M·[c1 u + c2 v + c3 a] + C·[γ/(βΔt)u + (γ/β−1)v + Δt(γ/(2β)−1)a]
        eval_load_into(patterns, &pat_dof, t_next, &mut u_next);
        apply_ground(&mut u_next, ground.as_ref(), &asm.mass, t_next);
        for i in 0..nf {
            cvvec[i] = gamma / (beta * dt) * u[i]
                + (gamma / beta - 1.0) * v[i]
                + dt * (gamma / (2.0 * beta) - 1.0) * a[i];
        }
        if opts.rayleigh_stiffness != 0.0 {
            asm.matvec(&cvvec, &mut kcv);
        } else {
            kcv.fill(0.0);
        }
        if let Some(c) = elem_damping {
            c.matvec(nf, &cvvec, &mut ccv);
        } else {
            ccv.fill(0.0);
        }
        for i in 0..nf {
            let mi = asm.mass[i];
            u_next[i] += mi * (c1 * u[i] + c2 * v[i] + c3 * a[i]);
            u_next[i] += opts.rayleigh_mass * mi * cvvec[i];
            u_next[i] += opts.rayleigh_stiffness * kcv[i];
            u_next[i] += ccv[i];
        }

        // 求解（复用回代 scratch）
        factors.solve_with_scratch(&mut u_next, 1, &mut solve_scratch)?;

        // 更新加速度与速度
        for i in 0..nf {
            a_next[i] = c1 * (u_next[i] - u[i]) - c2 * v[i] - c3 * a[i];
        }
        for i in 0..nf {
            v_next[i] = v[i] + dt * ((1.0 - gamma) * a[i] + gamma * a_next[i]);
        }

        std::mem::swap(&mut u, &mut u_next);
        std::mem::swap(&mut v, &mut v_next);
        std::mem::swap(&mut a, &mut a_next);
        time.push(t_next);
        energy.push(energy_of(&u, &v));
        let ug = to_global(&u);
        hist_spring.push(spring_force_vector(model, &ug));
        hist_u.push(ug);
        hist_v.push(to_global(&v));
        hist_a.push(to_global(&a));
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

/// 计算某时刻的节点力荷载向量（自由自由度坐标）。
fn eval_load(patterns: &[LoadPattern], pat_dof: &[Option<usize>], t: f64, nf: usize) -> Vec<f64> {
    let mut f = vec![0.0f64; nf];
    eval_load_into(patterns, pat_dof, t, &mut f);
    f
}

/// 覆写版节点力荷载求值（避免每步堆分配）。
fn eval_load_into(patterns: &[LoadPattern], pat_dof: &[Option<usize>], t: f64, f: &mut [f64]) {
    f.fill(0.0);
    for (p, dof) in patterns.iter().zip(pat_dof.iter()) {
        if let Some(i) = dof {
            f[*i] += p.series.at(t);
        }
    }
}

/// 地面运动的影响向量非零项：局部自由自由度索引 + 该方向的地面加速度时程。
struct GroundTerm {
    /// `r_i = 1` 的自由自由度局部索引（该方向有质量）
    dofs: Vec<usize>,
    /// `a_g(t)`
    series: TimeSeries,
}

/// 叠加地面运动惯性荷载 `−M·r·a_g(t)`。
///
/// `M` 为集中质量对角阵 ⇒ `(M·r)_i = mass[i]`（仅 `r_i = 1` 的分量）。
/// `ground = None` 时**不做任何运算**，保证无地面运动路径与旧实现逐位一致。
fn apply_ground(f: &mut [f64], ground: Option<&GroundTerm>, mass: &[f64], t: f64) {
    let Some(g) = ground else {
        return;
    };
    let ag = g.series.at(t);
    for &i in &g.dofs {
        f[i] -= mass[i] * ag;
    }
}

/// 按时间帧恢复的线性时程结果。
#[derive(Debug, Clone)]
pub struct TransientStepRecovery {
    /// 该帧的全局位移。
    pub displacements: Vec<f64>,
    /// 该帧的全局速度。
    pub velocities: Vec<f64>,
    /// 该帧的全局加速度。
    pub accelerations: Vec<f64>,
    /// 该帧的弹簧力。
    pub spring_forces: Vec<f64>,
    /// 该帧的支座反力（固定支座含内力和阻尼/地面惯性项；弹簧支座为 `−k·u`）。
    pub reactions: Vec<f64>,
    /// 该帧的逐单元局部端力（顺序 = `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
}

/// 单帧恢复的底层输出（不重复保存位移/速度历程）。
#[derive(Debug, Clone)]
pub struct TransientStepForces {
    /// 该帧的逐单元局部端力。
    pub element_forces: Vec<ElementForces>,
    /// 该帧的弹簧力（结构作用在弹簧/地面上）。
    pub spring_forces: Vec<f64>,
    /// 该帧的支座反力（固定支座 + 弹簧支座）。
    pub reactions: Vec<f64>,
    /// 该帧的加速度（调用方给出时原样带回；线性时程加速度是独立的历史场，
    /// 不能由位移/速度代为恢复）。
    pub accelerations: Option<Vec<f64>>,
}

/// 从线性时程结果恢复某一帧的端力、反力与弹簧力。
///
/// 线性时程不做**路径内变量**演化，因此这里**不调用** `set_trial`：保持单元
/// 在线性/有效刚度状态（`NonlinearLink` 仍是有效线性本构），与求解时装配的
/// 线性刚度同口径；端力直接由该帧位移恢复。
///
/// 悬链线索的线性时程是在预加载参考构形 `u_ref` 上线性化的，结果里的
/// `displacements` 是相对 `u_ref` 的增量 `Δu`。恢复端力/反力/弹簧力时先把
/// 两者合并成绝对位移 `u_ref + Δu`（见 [`recover_transient_step_from_state`]），
/// 因此本函数返回的 `displacements` 仍是与求解结果逐分量相同的增量，而
/// `element_forces` / `reactions` / `spring_forces` 是**含预加载的绝对量**，
/// 与线性静力同一口径。`u_ref` 由模型的悬链线预加载平衡确定（与
/// [`solve_transient`] 使用同一次 `catenary_reference`），不额外保存/传递。
pub fn recover_transient_step(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    result: &TransientResult,
    frame: usize,
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
) -> Result<TransientStepRecovery> {
    if frame >= result.time.len() {
        return Err(FemError::Invalid(format!(
            "线性时程帧恢复：帧号 {} 越界（结果有 {} 帧）",
            frame + 1,
            result.time.len()
        )));
    }
    if result.displacements.len() != result.time.len()
        || result.velocities.len() != result.time.len()
        || result.accelerations.len() != result.time.len()
    {
        return Err(FemError::Dimension(
            "线性时程帧恢复：位移/速度/加速度与时间帧数不一致".into(),
        ));
    }
    let u = &result.displacements[frame];
    let v = &result.velocities[frame];
    if u.len() != model.n_dofs() || v.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "线性时程帧恢复：第 {} 帧位移/速度长度与模型自由度数 {} 不符",
            frame + 1,
            model.n_dofs()
        )));
    }
    let forces = recover_transient_step_from_state(
        model,
        patterns,
        ground_motion,
        result.time[frame],
        u,
        v,
        rayleigh_mass,
        rayleigh_stiffness,
    )?;
    Ok(TransientStepRecovery {
        displacements: u.clone(),
        velocities: v.clone(),
        accelerations: result.accelerations[frame].clone(),
        spring_forces: forces.spring_forces,
        reactions: forces.reactions,
        element_forces: forces.element_forces,
    })
}

/// [`recover_transient_step`] 的底层形式：给单帧位移/速度/时刻，恢复端力与反力。
///
/// 与线性时程求解路径一致：不调用 `set_trial`，保留单元的线性/有效刚度。
/// 对含悬链线索的模型，`u` 是相对预加载参考构形的增量；本函数用与
/// [`solve_transient`] 相同的 `catenary_reference(model)` 求出 `u_ref`，再按
/// `u_ref + u` 的绝对构形恢复端力、弹簧力与反力。本函数要求调用方给出该帧的
/// 时刻、荷载模式、地面运动与 Rayleigh 系数，因为固定支座的动态反力还包含
/// 阻尼耦合、Rayleigh 刚度项和地面运动惯性项。
#[allow(clippy::too_many_arguments)]
pub fn recover_transient_step_from_state(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    time: f64,
    u: &[f64],
    v: &[f64],
    rayleigh_mass: f64,
    rayleigh_stiffness: f64,
) -> Result<TransientStepForces> {
    recover_transient_step_from_state_with_acceleration(
        model,
        patterns,
        ground_motion,
        time,
        u,
        v,
        rayleigh_mass,
        rayleigh_stiffness,
        None,
    )
}

/// [`recover_transient_step_from_state`] 的可选加速度形式。
///
/// 加速度是线性时程独立保存的历史场（Newmark 递推结果），无法由该帧位移/速度
/// 唯一重建；调用方从原始结果取该帧加速度传入时，原样放进返回值的
/// `accelerations`（长度必须等于模型自由度数）。`None` 表示调用方没有该字段，
/// 不补零。
#[allow(clippy::too_many_arguments)]
pub fn recover_transient_step_from_state_with_acceleration(
    model: &Model,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    time: f64,
    u: &[f64],
    v: &[f64],
    _rayleigh_mass: f64,
    rayleigh_stiffness: f64,
    acceleration: Option<&[f64]>,
) -> Result<TransientStepForces> {
    let n = model.n_dofs();
    if u.len() != n || v.len() != n {
        return Err(FemError::Dimension(format!(
            "线性时程帧恢复：位移/速度长度 {} / {} 与模型自由度数 {n} 不符",
            u.len(),
            v.len()
        )));
    }
    if !time.is_finite() {
        return Err(FemError::Invalid(format!(
            "线性时程帧恢复：时间 {time} 不是有限数"
        )));
    }
    if !u.iter().all(|value| value.is_finite()) || !v.iter().all(|value| value.is_finite()) {
        return Err(FemError::Invalid(
            "线性时程帧恢复：位移或速度含非有限值".into(),
        ));
    }
    if !rayleigh_stiffness.is_finite() || !_rayleigh_mass.is_finite() {
        return Err(FemError::InvalidOptions(
            "线性时程帧恢复：Rayleigh 阻尼系数必须为有限数".into(),
        ));
    }
    if let Some(a) = acceleration {
        if a.len() != n {
            return Err(FemError::Dimension(format!(
                "线性时程帧恢复：加速度长度 {} 与模型自由度数 {n} 不符",
                a.len()
            )));
        }
        if !a.iter().all(|value| value.is_finite()) {
            return Err(FemError::Invalid("线性时程帧恢复：加速度含非有限值".into()));
        }
    }
    for (k, p) in patterns.iter().enumerate() {
        p.series.validate().map_err(|e| match e {
            FemError::InvalidOptions(m) => FemError::InvalidOptions(format!(
                "线性时程帧恢复：荷载模式 #{k}（节点 {} comp {}）：{m}",
                p.node, p.comp
            )),
            other => other,
        })?;
    }
    if let Some(gm) = ground_motion {
        gm.series.validate()?;
    }

    let _state_guard = crate::state::ModelStateGuard::new(model);
    // 先清理复用模型上可能残留的自重/非线性试探状态，再做悬链线参考预平衡与恢复。
    model.reset_state();

    // 悬链线：线性时程的 K 在预加载参考构形上取切线；结果位移是增量。
    // 参考构形由模型自身的悬链线荷载/初应变状态唯一确定，与 solve_transient
    // 使用同一个 catenary_reference，不需要在结果或协议里额外保存。
    let reference = crate::analysis::catenary_reference(model)?;
    let u_total: Cow<'_, [f64]> = match reference.as_deref() {
        Some(u_ref) => {
            if u_ref.len() != n {
                return Err(FemError::Dimension(format!(
                    "线性时程帧恢复：悬链线参考位移长度 {} 与模型自由度数 {n} 不符",
                    u_ref.len()
                )));
            }
            Cow::Owned(u_ref.iter().zip(u).map(|(a, b)| a + b).collect())
        }
        None => Cow::Borrowed(u),
    };

    let (fixed, spring) = support_masks(model);
    // 对 NonlinearLink 始终使用线性有效刚度，避免 catenary_reference 或历史非线性求解
    // 置位 `trial_active` 后让线性时程反力/端力走非线性本构。
    let (f_int, element_forces) =
        crate::analysis::recover_linear_element_forces(model, u_total.as_ref())?;
    let spring_forces = spring_force_vector(model, u_total.as_ref());
    let spring_dynamic = crate::dynamic_reactions::spring_dynamic_force_vector(
        model,
        u_total.as_ref(),
        v,
        rayleigh_stiffness,
    );
    // 线性时程的 C 包含全部有阻尼单元（含 Link 的有效线性阻尼）。
    let damping_matrix = element_damping_matrix_reactions(model, v, &fixed, true)?;
    // Rayleigh 刚度项 K·v 的 K 必须与求解时的装配参考一致（悬链线在 u_ref
    // 处取切线；无悬链线时传 None，与旧路径逐位一致）。
    let k_velocity =
        elastic_velocity_reactions_with_reference(model, reference.as_deref(), v, &fixed)?;
    let rayleigh_k_v: Vec<f64> = k_velocity
        .into_iter()
        .map(|value| value * rayleigh_stiffness)
        .collect();
    let f_external = external_load_at(model, patterns, time, &fixed)?;
    let ground_mass = if ground_motion.is_some() {
        let asm = assemble_for_modal_with_reference(model, reference.as_deref())?;
        ground_motion_mass_reactions(model, ground_motion, time, &asm.mass_full, &fixed)?
    } else {
        vec![0.0; n]
    };
    let reactions = compose_dynamic_reactions(
        &fixed,
        &spring,
        &f_int,
        &damping_matrix,
        &vec![0.0; n],
        &rayleigh_k_v,
        &ground_mass,
        &f_external,
        &spring_dynamic,
    )?;
    Ok(TransientStepForces {
        element_forces,
        spring_forces,
        reactions,
        accelerations: acceleration.map(<[f64]>::to_vec),
    })
}
