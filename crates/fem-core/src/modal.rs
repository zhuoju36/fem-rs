//! **P3 模态分析**：广义特征值问题 `K φ = λ M φ`。
//!
//! ## 关键难点：无质量自由度
//!
//! 框架单元只有**平动**集中质量，转动自由度质量为零。此时 `M` 奇异，
//! 直接对 `K φ = λ M φ` 做子空间迭代会退化。标准做法是**静力凝聚**：
//!
//! ```text
//!   u_s = −K_ss⁻¹ K_sm u_m        （下标 m = 有质量、s = 无质量）
//!   K* = K_mm − K_ms K_ss⁻¹ K_sm ,   M* = M_mm（对角）
//! ```
//!
//! 本实现把它做成**隐式**形式：子空间迭代里每步只解
//! `K y = [M x; 0]`（右端只有 m 自由度），`K⁻¹` 自动完成静力凝聚，
//! 无需显式构造 `K*`。
//!
//! ## 算法
//!
//! **子空间迭代**：以 `p = q + extra` 维子空间 `X` 迭代
//!
//! ```text
//!   Y = K⁻¹ M X   →   M-正交化 → Rayleigh–Ritz（p×p 特征问题）→ X = Z y
//! ```
//!
//! 小型 `p×p` 对称特征问题用自带 **Jacobi** 旋转求解（确定性、无布局歧义）。
//!
//! # 参与系数与有效模态质量
//!
//! 反应谱（SRSS / CQC）按方向组合时需要每个振型对地面运动的**参与程度**。
//! 对方向 `d ∈ {X, Y, Z}` 定义方向影响向量 `r_d`：在全局自由度的**平动分量**
//! `d`（`0 = X, 1 = Y, 2 = Z`）上取 1，其余分量取 0（转动分量不参与平动激励）。
//!
//! 第 `j` 阶振型 `φ_j` 的参与系数与有效模态质量：
//!
//! ```text
//!   Γ_j^d      = φ_jᵀ M r_d / (φ_jᵀ M φ_j)
//!   m_eff,j^d  = (Γ_j^d)² · m_j ,        m_j = φ_jᵀ M φ_j
//! ```
//!
//! ## 归一化约定
//!
//! 子空间迭代的 M-正交化把每阶振型归一化为 **`φ_jᵀ M φ_j = 1`**（质量归一化），
//! 因此本实现中通常 `m_j = 1`、`Γ_j^d = φ_jᵀ M r_d`。计算仍显式除以 `m_j`，
//! 使结果不依赖归一化选择（若将来加入别的归一化，公式不变）。
//!
//! 振型的**整体符号是任意的**（特征向量只定到 `±φ`），所以 `Γ_j^d` 也会随之一并
//! 变号；SRSS/CQC 只用 `(Γ_j^d)²`（有效模态质量、累计参与比均不受影响）。
//! 需要“正参与系数”的报表请对每阶取 `|Γ|` 或按主导方向统一符号。
//!
//! ## 总质量与守恒判据
//!
//! ```text
//!   total_mass[d] = Σ_{i ∈ 自由自由度, comp(i) = d} M_ii
//! ```
//!
//! **只取自由自由度**：约束自由度上的集中质量（例如固定端节点由单元集中质量
//! 分到的一半质量）振型恒为 0，不参与振动；把它算进分母会让累计参与比永远到不了
//! 1。参与系数与 `total_mass` 用**同一份** `M_ii`，所以取全部模态时严格守恒：
//!
//! ```text
//!   Σ_j m_eff,j^d = total_mass[d]        （相对误差 < 1e-8，见
//!                                         tests/modal_participation.rs）
//! ```
//!
//! 这是参与系数实现最强的自检：它同时验证了质量矩阵、振型归一化与方向映射。
//! 工程上要求的“累计质量参与比 ≥ 90%”即
//! `cumulative_ratio[d] = Σ_{j<q} m_eff,j^d / total_mass[d]`（`total_mass[d] = 0`
//! 时定义为 0，例如二维框架的 `Z` 方向没有平动自由度）。
//!
//! ## 方向与分量的对应（重要）
//!
//! 方向 `d` 直接取全局自由度分量 `d`。对标准模型：1D 杆只有 `X`；2D 桁架/平面
//! 单元有 `X/Y`；**2D 框架的 `comp = 2` 是 `θz`（转动）而不是 `Z` 平动**，
//! 其集中质量恒为 0，故 `total_mass[Z] = 0`、`cumulative_ratio[Z] = 0`；3D 框架 /
//! 壳 / 实体有 `X/Y/Z`，转动分量 `3..5` 不进入任何方向。
//!
//! ## 无质量模态与请求阶数
//!
//! `M` 奇异（转动自由度无质量）时，广义特征问题另有 `nf − rank(M)` 个
//! “无限频率”方向。求解器把请求阶数 `q` 与子空间维数都限制在有质量的自由度数
//! `rank(M)` 以内：请求更多阶时只返回 `rank(M)` 阶（其余不是有限模态）。

use web_time::Instant;

use crate::analysis::ElementForces;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 模态分析选项。
#[derive(Debug, Clone, Copy)]
pub struct ModalOptions {
    /// 需要的模态数 `q`
    pub num_modes: usize,
    /// 子空间额外维数（`p = q + extra`，越大收敛越快但每步更贵）
    pub subspace_extra: usize,
    /// 特征值相对收敛容差
    pub tol: f64,
    /// 最大迭代次数
    pub max_iter: usize,
    /// 逐模端力 / 反力单表的标量上限；`None` 使用 [`MODAL_FORCE_MAX_SCALARS`]。
    ///
    /// 默认上限已提高到 20,000,000（B-08：2,000,000 会把 40 阶 × 4,085 根杆件
    /// 的中型高层模型整表省略，导致组合 `omissions` 非空、CSV 无法导出）。
    /// 内存敏感调用方可用 `Some(n)` 显式收紧；整表超限时仍整表省略、绝不截断。
    pub force_max_scalars: Option<usize>,
    /// 是否计算参与系数 / 有效模态质量（缺省 `true`）。
    ///
    /// 关闭时 [`ModalResult::participation`] 为 `None`，频率/振型逐位不变。
    pub compute_participation: bool,
}

impl Default for ModalOptions {
    fn default() -> Self {
        Self {
            num_modes: 10,
            subspace_extra: 8,
            tol: 1e-10,
            max_iter: 100,
            force_max_scalars: None,
            compute_participation: true,
        }
    }
}

/// 方向个数：X / Y / Z。
pub const N_DIRECTIONS: usize = 3;

/// 模态参与系数与有效模态质量（反应谱组合用）。
///
/// 定义、归一化约定与守恒判据见[模块文档](self)。
#[derive(Debug, Clone)]
pub struct ModalParticipation {
    /// 每阶每方向的参与系数，按 `[mode][dir]` 展平（`dir: 0 = X, 1 = Y, 2 = Z`）。
    ///
    /// 长度 = `模态数 × 3`；`factors[j * 3 + d] = Γ_j^d`。
    /// 符号随振型整体符号（任意）；组合只用 `Γ²`，报表可对每阶取绝对值。
    pub factors: Vec<f64>,
    /// 每阶每方向的有效模态质量（kg），布局同 [`Self::factors`]。
    ///
    /// `effective_mass[j * 3 + d] = (Γ_j^d)² · m_j`。
    pub effective_mass: Vec<f64>,
    /// 各方向的累计质量参与比（长度 3），按当前返回的全部阶数累加后的最终值。
    ///
    /// `cumulative_ratio[d] = Σ_j m_eff,j^d / total_mass[d]`；
    /// `total_mass[d] == 0` 时取 0。取全部有限模态时 → 1。
    pub cumulative_ratio: Vec<f64>,
    /// 各方向的总质量（长度 3）= 方向 `d` 的**自由自由度**集中质量之和。
    ///
    /// 与参与系数使用同一份质量；约束自由度不计（振型恒 0）。
    pub total_mass: Vec<f64>,
}

/// 模态分析结果。
#[derive(Debug, Clone)]
pub struct ModalResult {
    /// 特征值 `λ = ω²`（升序，长度 = 请求的模态数）
    pub eigenvalues: Vec<f64>,
    /// 固有频率（Hz）
    pub frequencies: Vec<f64>,
    /// 振型（每个长度 = 总自由度数；被约束自由度为 0，已归一化为 `φᵀMφ = 1`）
    pub modes: Vec<Vec<f64>>,
    /// 子空间迭代次数
    pub iterations: usize,
    /// 是否收敛
    pub converged: bool,
    /// 参与系数 / 有效模态质量（`options.compute_participation` 控制，缺省计算）
    pub participation: Option<ModalParticipation>,
    /// 分析耗时（ms）
    pub total_ms: f64,
    /// **被零刚度自动约束的全局自由度**（升序；P4.1 纯板/纯膜）。
    ///
    /// 与 [`crate::analysis::LinearResult::auto_constrained`] 同一口径：这些
    /// 自由度在模态里不作为未知量，其上质量随自由度一起消去（零刚度 + 有质量
    /// 是无限频率方向，本就不参与有限模态）。
    pub auto_constrained: Vec<usize>,
    /// **P4.2 自动生成的结点局部基**（倾斜纯板/纯膜；轴对齐/无板模型为空）。
    ///
    /// 与 [`ModalResult::auto_constrained`] 配套；`modes` 已**旋回全局**，
    /// 这里只为解释约束分量的方向。
    pub auto_local_axes: Vec<crate::analysis::AutoLocalAxis>,
}

/// 对称矩阵 Jacobi 特征分解（小规模 `p×p`，确定性）。
///
/// 返回 `(特征值升序, 特征向量按列)`。
pub(crate) fn jacobi_eigen(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    // v = 单位阵
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        // 非对角范数
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off.sqrt() < 1e-14 {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                // 旋转 A
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                // 旋转 V
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    // 特征值排序（升序），同步重排特征向量列
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| {
        a[i * n + i]
            .partial_cmp(&a[j * n + j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut w = Vec::with_capacity(n);
    let mut vecs = vec![0.0f64; n * n];
    for (new_c, &old_c) in idx.iter().enumerate() {
        w.push(a[old_c * n + old_c]);
        for r in 0..n {
            vecs[r * n + new_c] = v[r * n + old_c];
        }
    }
    (w, vecs)
}

/// solve_modal 与逐模力恢复共用的**全部**能力守卫（ADR-0076 F-05/F-17）。
///
/// 逐模端力 / 反力恢复是模态分析的派生产物：凡是模态本身不支持的模型（不
/// 支持的单元、结点局部轴、MPC），恢复入口也必须拒绝，不能在那里"算出来"
/// 一个模态分析永远不会给出的结果。集中质量在自动局部基下非各向同性的校验
/// 由 [`crate::analysis::assemble_for_modal_with_reference`] 承担（恢复入口
/// 不重新装配，故不需要重复）。
fn ensure_modal_supported(model: &Model, analysis: &str) -> Result<()> {
    // P5.2：几何非线性实体（hex8_tl）不接入模态 —— 集中质量按初始体积给出，
    // 没有 TL 一致质量/TL 刚度线性化的语义，预应力模态也未实现。线性
    // hex8/tet4 的模态（P5.1）不受影响。
    model.ensure_no_geometric_solid(analysis)?;
    model.ensure_no_tension_membrane(analysis)?;
    // P5.2b：材料非线性实体（hex8_j2）不接入模态 —— 它需要 Newton 迭代与
    // 每步 commit/rollback 的塑性状态机，模态没有"当前切线/塑性状态"语义。
    model.ensure_no_material_solid(analysis)?;
    // P4.2：**共旋**板/膜（plate4_corotational / membrane4_corotational）只接入
    // 几何非线性（非线性静力 / 弧长），模态从未实现（没有预应力/切线刚度语义）。
    // 线性 plate4/membrane4 的模态不受影响。
    model.ensure_no_corotational_plate_or_membrane(analysis)?;
    // 结点局部轴与 MPC：模态的 K/M 按全局振型建立、质量是集中对角阵，
    // 两者都接不住（与 `assemble_for_modal_with_reference` 同一 fail-closed 口径）。
    crate::analysis::ensure_no_node_axes(model)?;
    crate::mpc::ensure_no_mpc(model)?;
    Ok(())
}

/// 模态分析（子空间迭代）。
///
/// 质量来自：单元自重（材料密度）+ `Model::add_nodal_mass` 指定的节点集中质量。
pub fn solve_modal(model: &Model, opts: &ModalOptions) -> Result<ModalResult> {
    Ok(solve_modal_inner(model, opts)?.0)
}

/// 模态求解使用的 LDLᵀ 分解：旧模型走 v0.3.8 兼容实现（逐位一致），
/// 新 Link 套件模型走当前超节点实现。
enum ModalFactors {
    Current(fem_linalg::ldlt::Ldlt),
    Legacy(fem_linalg::legacy_ldlt::Ldlt),
}

impl ModalFactors {
    fn solve_with_scratch(
        &self,
        b: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> std::result::Result<(), fem_linalg::LinError> {
        match self {
            ModalFactors::Current(f) => f.solve_with_scratch(b, 1, scratch),
            ModalFactors::Legacy(f) => f.solve_with_scratch(b, 1, scratch),
        }
    }
}

/// 模态分析 + 逐模态端力 / 支座反力恢复（ADR-0075 决策 3、ADR-0076 F-05）。
///
/// 与 [`solve_modal`] 使用**同一次** `catenary_reference(model)`：先在同一悬链线
/// 预加载参考构形上求模态，再用同一份参考位移恢复逐模力。这样
/// `CatenaryCable + 塑性单元` 混合模型不会因"重新求一次预加载参考"而二次提交
/// 塑性状态（[`recover_modal_forces`] 独立调用时仍会自行求参考构形，供事后查询）。
pub fn solve_modal_with_forces(
    model: &Model,
    opts: &ModalOptions,
) -> Result<(ModalResult, ModalForces)> {
    let (result, reference) = solve_modal_inner(model, opts)?;
    let forces = recover_modal_forces_with_reference(
        model,
        &result.modes,
        &result.auto_local_axes,
        reference.as_deref(),
        opts.force_max_scalars.unwrap_or(MODAL_FORCE_MAX_SCALARS),
    )?;
    Ok((result, forces))
}

/// [`solve_modal`] 的共同实现，同时回传本次模态分析所用的悬链线参考位移。
fn solve_modal_inner(
    model: &Model,
    opts: &ModalOptions,
) -> Result<(ModalResult, Option<Vec<f64>>)> {
    let t0 = Instant::now();
    if opts.num_modes == 0 {
        return Err(FemError::InvalidOptions(
            "modal num_modes must be at least 1, got 0".into(),
        ));
    }
    if !opts.tol.is_finite() || opts.tol <= 0.0 {
        return Err(FemError::InvalidOptions(format!(
            "modal tol must be a positive finite number, got {}",
            opts.tol
        )));
    }
    if opts.max_iter == 0 {
        return Err(FemError::InvalidOptions(
            "modal max_iter must be at least 1, got 0".into(),
        ));
    }
    ensure_modal_supported(model, "模态分析")?;
    // 悬链线：先求预加载参考平衡，再在参考构形的切线刚度上做模态
    // （参考平衡只含悬链线单元自身荷载；比例 / 恒定 / 温度 / 初应变均已计入）。
    let catenary_ref = crate::analysis::catenary_reference(model)?;
    let asm = crate::analysis::assemble_for_modal_with_reference(model, catenary_ref.as_deref())?;
    let nf = asm.n_free;
    if nf == 0 {
        return Err(FemError::Invalid("模态分析：没有自由自由度".into()));
    }
    // 有质量的自由自由度数 = M 的秩。剩余自由度对应“无限频率”方向：
    // 广义特征问题只有 rank(M) 个有限模态，请求更多阶没有意义，也会让
    // M-正交化在零空间里退化。故把 q、p 都限制在 rank(M) 以内。
    let n_massed = asm.mass.iter().filter(|&&m| m > 0.0).count();
    if n_massed == 0 {
        return Err(FemError::Invalid("模态分析：自由自由度上无有效质量".into()));
    }
    let q = opts.num_modes.min(nf).min(n_massed).max(1);
    // `subspace_extra` 可能由外部配置给出极大值；用饱和加法避免 `q + extra`
    // 在 usize 上回绕成小数字（那会把子空间维度算错）。
    let p = q
        .saturating_add(opts.subspace_extra)
        .min(nf)
        .min(n_massed)
        .max(q);

    // K 的 LDL^T（符号分解一次，迭代中反复回代）
    let order_perm = asm.perm.clone();
    let factors = if model.uses_legacy_numerics() {
        ModalFactors::Legacy(fem_linalg::legacy_ldlt::Ldlt::factorize(
            nf,
            &asm.col_ptr,
            &asm.row_idx,
            &asm.values,
            Some(&order_perm),
        )?)
    } else {
        ModalFactors::Current(fem_linalg::ldlt::Ldlt::factorize(
            nf,
            &asm.col_ptr,
            &asm.row_idx,
            &asm.values,
            Some(&order_perm),
        )?)
    };

    // 初始子空间（确定性伪随机）
    let mut seed: u64 = 0x2545F4914F6CDD1D;
    let mut x: Vec<Vec<f64>> = Vec::with_capacity(p);
    for _ in 0..p {
        let mut col = vec![0.0f64; nf];
        for v in col.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f64) / (u32::MAX as f64) - 0.5;
        }
        x.push(col);
    }

    let mut lambda = vec![0.0f64; q];
    let mut converged = false;
    let mut iterations = 0;

    // 预分配并跨迭代复用工作缓冲，避免每步重复堆分配
    let mut y: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut kz: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut x_new: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut kp = vec![0.0f64; p * p];
    let mut solve_scratch: Vec<f64> = Vec::with_capacity(nf);

    #[cfg(not(target_arch = "wasm32"))]
    let n_threads = if nf.saturating_mul(p) >= 4096 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(p)
    } else {
        1
    };

    for iter in 0..opts.max_iter {
        iterations = iter + 1;
        // ---- Y = K⁻¹ M X（M 对角：M X 的每个分量乘质量；无质量自由度右端为 0）
        #[cfg(not(target_arch = "wasm32"))]
        if n_threads > 1 {
            let chunk = p.div_ceil(n_threads);
            let mass_ref = &asm.mass;
            let fac_ref = &factors;
            let first_err: std::sync::Mutex<Option<fem_linalg::LinError>> =
                std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (x_chunk, y_chunk) in x.chunks(chunk).zip(y.chunks_mut(chunk)) {
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut scratch = Vec::with_capacity(nf);
                        for (col, rhs) in x_chunk.iter().zip(y_chunk.iter_mut()) {
                            for i in 0..nf {
                                rhs[i] = mass_ref[i] * col[i];
                            }
                            if let Err(e) = fac_ref.solve_with_scratch(rhs, &mut scratch) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e.into());
            }
        } else {
            for (col, rhs) in x.iter().zip(y.iter_mut()) {
                for i in 0..nf {
                    rhs[i] = asm.mass[i] * col[i];
                }
                factors.solve_with_scratch(rhs, &mut solve_scratch)?;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (col, rhs) in x.iter().zip(y.iter_mut()) {
            for i in 0..nf {
                rhs[i] = asm.mass[i] * col[i];
            }
            factors.solve_with_scratch(rhs, &mut solve_scratch)?;
        }

        // ---- M-正交化（原地修改 Gram–Schmidt，零向量克隆）
        for a in 0..p {
            let (prev, rest) = y.split_at_mut(a);
            let va = &mut rest[0];
            for zb in prev.iter() {
                let mut c = 0.0;
                for i in 0..nf {
                    c += va[i] * asm.mass[i] * zb[i];
                }
                for i in 0..nf {
                    va[i] -= c * zb[i];
                }
            }
            let mut nrm = 0.0;
            for i in 0..nf {
                nrm += va[i] * asm.mass[i] * va[i];
            }
            nrm = nrm.sqrt();
            if nrm > 1e-300 {
                for v in va.iter_mut().take(nf) {
                    *v /= nrm;
                }
            }
        }
        let z = &y;

        // ---- Rayleigh–Ritz：Kp = Zᵀ K Z（p×p）
        kp.fill(0.0);
        #[cfg(not(target_arch = "wasm32"))]
        if n_threads > 1 {
            let chunk = p.div_ceil(n_threads);
            let asm_ref = &asm;
            std::thread::scope(|s| {
                for (z_chunk, kz_chunk) in z.chunks(chunk).zip(kz.chunks_mut(chunk)) {
                    s.spawn(move || {
                        for (col, out) in z_chunk.iter().zip(kz_chunk.iter_mut()) {
                            asm_ref.matvec(col, out);
                        }
                    });
                }
            });
        } else {
            for (col, out) in z.iter().zip(kz.iter_mut()) {
                asm.matvec(col, out);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (col, out) in z.iter().zip(kz.iter_mut()) {
            asm.matvec(col, out);
        }

        for a in 0..p {
            for b in a..p {
                let mut s = 0.0;
                for i in 0..nf {
                    s += z[a][i] * kz[b][i];
                }
                kp[a * p + b] = s;
                kp[b * p + a] = s;
            }
        }
        let (mu, y_ritz) = jacobi_eigen(&mut kp, p);

        // ---- 更新子空间：X = Z·Y_ritz（复用 x_new 缓冲）
        for col in &mut x_new {
            col.fill(0.0);
        }
        for a in 0..p {
            for j in 0..p {
                let coef = y_ritz[a * p + j];
                if coef == 0.0 {
                    continue;
                }
                for i in 0..nf {
                    x_new[j][i] += coef * z[a][i];
                }
            }
        }
        std::mem::swap(&mut x, &mut x_new);

        // ---- 收敛判断（前 q 个特征值相对变化）
        let mut change = 0.0f64;
        for k in 0..q {
            let lk = mu[k].max(0.0);
            change = change.max((lk - lambda[k]).abs() / lk.max(1e-30));
            lambda[k] = lk;
        }
        if iter > 0 && change < opts.tol {
            converged = true;
            break;
        }
    }

    // 展开振型（无质量自由度由 Z 已包含，直接取 X 的前 q 列）
    let mut modes: Vec<Vec<f64>> = Vec::with_capacity(q);
    for xk in x.iter().take(q) {
        let mut full = vec![0.0f64; model.n_dofs()];
        // X 现在是 p 列；第 k 列对应第 k 个模态（M-正交化后已归一）
        for (free_idx, &global) in asm.free_global.iter().enumerate() {
            full[global] = xk[free_idx];
        }
        modes.push(full);
    }
    // P4.2：倾斜纯板/纯膜方程组建在**自动结点局部基**上，振型是局部系的；
    // 结果契约是全局分量 ⇒ 逐结点旋回全局（`u_global = Rᵀ·u_local`）。
    // 无自动基（轴对齐/无板）时 `rot` 全 `None`，该分支不进入，振型逐位不变。
    if asm.rot.iter().any(|r| r.is_some()) {
        for mode in modes.iter_mut() {
            *mode = crate::analysis::rotate_dof_to_global(&asm.rot, model.ndf, mode);
        }
    }
    let frequencies: Vec<f64> = lambda
        .iter()
        .map(|&l| l.max(0.0).sqrt() / (2.0 * std::f64::consts::PI))
        .collect();

    // 参与系数：与振型展开用同一份自由自由度质量（`asm.mass`）
    let participation = if opts.compute_participation {
        Some(compute_participation(model.ndf, &asm, &x[..q]))
    } else {
        None
    };

    Ok((
        ModalResult {
            eigenvalues: lambda,
            frequencies,
            modes,
            iterations,
            converged,
            participation,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
            auto_constrained: asm.auto_constrained.clone(),
            auto_local_axes: asm.auto_local_axes.clone(),
        },
        catenary_ref,
    ))
}

/// 由质量归一化振型（自由自由度向量）计算参与系数与有效模态质量。
///
/// `modes_free[k][i]` 是第 `k` 阶振型在自由自由度 `i` 上的分量；方向 `d` 取
/// 全局自由度分量 `d`（见模块文档“方向与分量的对应”）。
///
/// **P4.2 倾斜纯板/纯膜**：传给本函数的振型是**方程基**（自动结点局部基）下的
/// 分量。方向影响向量 `r_d`（全局单位平动 `e_d`）在局部基下是
/// `r_local = R·e_d`，所以方向分量取 `R[comp][d]`。这等价于"先把振型旋回
/// 全局再与全局 `r_d` 做内积"，但避免额外的全局向量构造。轴对齐/无旋转时
/// `R = I`：`R[comp][d]` 恰为 `1.0`/`0.0`，与旧公式**逐位相同**。
fn compute_participation(
    ndf: usize,
    asm: &ModalAssembly,
    modes_free: &[Vec<f64>],
) -> ModalParticipation {
    let n = asm.n_free;
    let n_modes = modes_free.len();

    // 自由度 i 的局部方向分量 `(R·e_d)[comp]`：无旋转时就是 1/0。
    let dir_comp = |i: usize, d: usize| -> f64 {
        let gi = asm.free_global[i];
        let pos = gi / ndf;
        let comp = gi % ndf;
        match &asm.rot[pos] {
            None => {
                if comp == d {
                    1.0
                } else {
                    0.0
                }
            }
            Some(m) => m[comp * ndf + d],
        }
    };

    // 各方向总质量：只统计自由自由度，且与参与系数用同一份质量
    let mut total_mass = vec![0.0f64; N_DIRECTIONS];
    for (i, &mi) in asm.mass.iter().enumerate() {
        for (d, tm) in total_mass.iter_mut().enumerate() {
            let r = dir_comp(i, d);
            *tm += mi * r * r;
        }
    }

    let mut factors = vec![0.0f64; n_modes * N_DIRECTIONS];
    let mut effective_mass = vec![0.0f64; n_modes * N_DIRECTIONS];
    for (k, phi) in modes_free.iter().enumerate() {
        // m_j = φᵀ M φ（质量归一化下 ≈ 1；显式计算以保持公式一般性）
        let mut m_j = 0.0;
        for (mi, pi) in asm.mass.iter().zip(phi.iter()) {
            m_j += mi * pi * pi;
        }
        for d in 0..N_DIRECTIONS {
            // Γ = φᵀ M r_d（r_d = 全局单位平动，局部基下分量见 `dir_comp`）
            let mut g = 0.0;
            for i in 0..n {
                let r = dir_comp(i, d);
                if r != 0.0 {
                    g += asm.mass[i] * phi[i] * r;
                }
            }
            let factor = if m_j > 0.0 { g / m_j } else { 0.0 };
            factors[k * N_DIRECTIONS + d] = factor;
            effective_mass[k * N_DIRECTIONS + d] = factor * factor * m_j;
        }
    }

    let mut cumulative_ratio = vec![0.0f64; N_DIRECTIONS];
    for d in 0..N_DIRECTIONS {
        if total_mass[d] > 0.0 {
            let mut sum = 0.0;
            for k in 0..n_modes {
                sum += effective_mass[k * N_DIRECTIONS + d];
            }
            cumulative_ratio[d] = sum / total_mass[d];
        }
    }

    ModalParticipation {
        factors,
        effective_mass,
        cumulative_ratio,
        total_mass,
    }
}

/// 模态分析用的静力凝聚数据（由 `analysis` 模块装配）。
pub struct ModalAssembly {
    pub n_free: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f64>,
    /// 自由自由度上的集中质量（对角）
    pub mass: Vec<f64>,
    /// 自由自由度 → 全局自由度
    pub free_global: Vec<usize>,
    /// 被零刚度自动约束的全局自由度（P4.1/P4.2 纯板/纯膜）
    pub auto_constrained: Vec<usize>,
    /// **P4.2 自动结点局部基**（倾斜纯板/纯膜；空 = 无旋转，路径与 P4.1 逐位一致）
    pub auto_local_axes: Vec<crate::analysis::AutoLocalAxis>,
    /// 逐结点旋转块（`ndf × ndf`，全局 → 局部）；全部 `None` 时不做任何旋转
    pub rot: Vec<Option<Vec<f64>>>,
    /// 全局自由度上的集中质量（旋转振型回全局后用同一份质量算参与系数）
    pub mass_full: Vec<f64>,
    /// 每结点自由度数
    pub ndf: usize,
    /// 排序（`perm[new] = old`）
    pub perm: Vec<usize>,
    /// **单元阻尼矩阵**（自由自由度，完整对称 CSC）；`None` = 模型无单元阻尼，
    /// 线性瞬态走与旧实现**逐位相同**的路径。
    pub damping: Option<crate::modal::ModalDamping>,
}

/// 自由自由度上的单元阻尼矩阵（完整 CSC，用于 `C·v` 与有效刚度叠加）。
#[derive(Debug, Clone)]
pub struct ModalDamping {
    /// 列指针
    pub col_ptr: Vec<usize>,
    /// 行索引
    pub row_idx: Vec<usize>,
    /// 值
    pub values: Vec<f64>,
}

impl ModalDamping {
    /// `y = C x`。
    pub fn matvec(&self, n: usize, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                y[self.row_idx[p]] += self.values[p] * xj;
            }
        }
    }
}

impl ModalAssembly {
    /// `y = A x`（对称 CSC）。
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..self.n_free {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                y[self.row_idx[p]] += self.values[p] * xj;
            }
        }
    }
}

// ===========================================================================
// 逐模态单元端力 / 支座反力恢复（ADR-0075 决策 3）
// ===========================================================================

/// 逐模态端力 / 反力**单张表**的默认标量上限（ADR-0075 第 3 条）。
///
/// 上限按每张表分别计算：
/// * 端力表：`模态数 × Σ_单元(该单元局部自由度数)`；
/// * 反力表：`模态数 × 模型自由度总数`。
///
/// 超过上限时**整张表省略**并写入 [`ModalForces::omitted`]，绝不截断成"半个结果"；
/// 模态分析本身的频率 / 振型 / 参与系数结果不受影响。
///
/// B-08：原值 2,000,000 会把 40 阶 × 4,085 根杆件（2,206,560 个标量）的中型
/// 高层模型整表省略。现提高到 20,000,000；需要更紧的保护时在
/// [`ModalOptions::force_max_scalars`] 显式给出。
pub const MODAL_FORCE_MAX_SCALARS: usize = 20_000_000;

/// 逐模恢复结果中**显式没有提供**的结果量。
///
/// `quantity` 是稳定标识，供 wasm / sidecar / TS 侧分派：
///
/// | `quantity` | 含义 |
/// |---|---|
/// | `"element-stresses"` | 壳 / 实体应力（未做逐模恢复） |
/// | `"von-mises"` | 等效应力（需要多分量同时对应；逐模恢复不提供） |
/// | `"spring-reactions"` | 弹簧支座反力（本轮不纳入；见 `omitted_reaction_dofs`） |
/// | `"mode-reactions"` | 整张反力表未恢复（体积上限或自动局部基） |
/// | `"mode-element-forces"` | 整张端力表未恢复（体积上限） |
///
/// **这些量都不存在"补零"的字段**：缺省即未提供，调用方必须按 `omitted` 显式说明。
#[derive(Debug, Clone)]
pub struct ModalForceOmission {
    /// 稳定标识（见类型文档）。
    pub quantity: &'static str,
    /// 未提供的原因（可直接展示给用户）。
    pub reason: String,
}

/// 由模态振型恢复的逐模态单元端力与支座反力（未做谱组合）。
///
/// ## 物理量与口径
///
/// 对第 `j` 阶质量归一化振型 `φ_j`（`φ_jᵀ M φ_j = 1`），本结构给出
///
/// ```text
///   f_j^elem = L_e · K_t(u_ref) · φ_j      （局部坐标端力增量）
///   R_j      = (K_t(u_ref) · φ_j)|约束     （支座反力增量）
/// ```
///
/// 其中 `L_e` 是该单元的"全局节点力 → 端力"变换（与静力结果
/// [`ElementForces`] 同一实现与符号约定），`K_t(u_ref)` 是模态分析所用的切线刚度：
/// 无悬链线时 `u_ref = 0`（共旋/材料非线性单元在初始构形线性化）；有悬链线时为
/// 预加载参考构形。
///
/// **不包含**：参考构形上的静力内力 / 自重等效荷载 / 初始应变力。这些是静力
/// 基线，不属于地震模态增量；RSA 组合时由 TS 侧与静力工况另行组合。
/// 因为是**线性化增量**，端力 / 反力与模态坐标 `q_j` 成正比：
///
/// ```text
///   物理量 = q_j · f_j ,   q_j = Γ_j^d · S_a(T_j) / ω_j²   （或位移谱等效式）
/// ```
///
/// 单位：端力与反力均与静力结果同单位（平动 N、转动 N·m）**除以模态坐标的
/// 归一化因子**；乘 `q_j`（单位 m·√kg，本仓库质量归一化约定下）后得到物理量。
/// 逐模结果应保持符号（线性缩放），由上层按 SRSS / CQC / ABS 组合；内核不做任何
/// 谱组合或符号恢复。
///
/// ## 覆盖范围与缺省
///
/// * **端力**：所有能进入模态分析的单元都按与静力相同顺序、相同局部/全局口径
///   给出（2D/3D 框架/共旋梁柱/共旋桁架为局部坐标，共旋单元是目标构形局部系；
///   线性桁架 / 索 / 壳 / 实体为全局节点分量）。
/// * **反力**：只给出模型**显式约束**自由度的反力；弹簧支座反力本轮不纳入，
///   在 [`Self::omitted_reaction_dofs`] 中逐自由度列出。零刚度自动约束自由度
///   不是支座，其模态反力恒为零，不列入反力表。
/// * **倾斜纯板/纯膜自动局部基**：其约束分量按局部基定义，本轮不恢复逐模反力
///   （整张反力表省略并说明原因），端力照常恢复。
/// * 壳/实体应力、von Mises、弹簧力等不在本结果中，见 [`Self::omitted`]。
#[derive(Debug, Clone)]
pub struct ModalForces {
    /// 返回的模态阶数（= `element_forces` / `reactions` 各支的长度）。
    pub num_modes: usize,
    /// 逐模单元局部端力：`element_forces[j]` 按 `Model::elements` 顺序给出第 `j`
    /// 阶振型的端力。`None` = 因超过体积上限整表省略（原因见 [`Self::omitted`]）。
    pub element_forces: Option<Vec<Vec<ElementForces>>>,
    /// 逐模支座反力（全局分量）：`reactions[j]` 长度 = `model.n_dofs()`。
    ///
    /// 只有 [`Self::reaction_dofs`] 中的自由度是有效反力；其余分量为 0
    /// （自由自由度反力恒为 0，弹簧支座自由度是被省略的未定义项，见
    /// [`Self::omitted_reaction_dofs`]）。`None` = 整表未恢复。
    pub reactions: Option<Vec<Vec<f64>>>,
    /// 反力有效的全局自由度（升序）：模型显式约束且仍参与刚度的自由度。
    pub reaction_dofs: Vec<usize>,
    /// 被省略的弹簧支座全局自由度（升序）；这些自由度在反力表里为 0 但
    /// **不代表反力为 0**。仅在反力表已提供时有意义。
    pub omitted_reaction_dofs: Vec<usize>,
    /// 本轮显式未提供的结果量及原因（见 [`ModalForceOmission`]）。
    pub omitted: Vec<ModalForceOmission>,
}

/// 由模态结果恢复逐模态单元端力与支座反力（**不**做 SRSS / CQC / ABS 组合）。
///
/// 输入 `modal` 必须是 `solve_modal` 对同一 `model` 的结果（振型长度必须等于
/// `model.n_dofs()`）。本函数会按模态分析同一套参考构形重新求悬链线预加载参考
/// （模型含悬链线单元时），因此也适用于事后单独查询。
///
/// 与 [`solve_modal`] 执行**同一套**能力守卫（不支持的单元、结点局部轴、MPC）；
/// 并且校验振型与悬链线参考位移的分量均为有限值（ADR-0076 F-17）。若调用方同时
/// 需要模态结果，优先用 [`solve_modal_with_forces`] 以复用同一次悬链线预加载
/// 参考构形（ADR-0076 F-05）。
///
/// 不修改模型、不依赖上一次静力分析的单元状态（会清理框架单元残留的自重一致
/// 荷载状态）。逐模结果可分别取用，供 TS 侧按 SRSS / CQC / ABS 组合。
pub fn recover_modal_forces(model: &Model, modal: &ModalResult) -> Result<ModalForces> {
    ensure_modal_supported(model, "模态端力恢复")?;
    let reference = crate::analysis::catenary_reference(model)?;
    recover_modal_forces_with_reference(
        model,
        &modal.modes,
        &modal.auto_local_axes,
        reference.as_deref(),
        MODAL_FORCE_MAX_SCALARS,
    )
}

/// [`recover_modal_forces`] 的实现（显式传入悬链线参考位移与体积上限，便于
/// `solve_modal_with_forces` 复用同一份参考构形，也便于单元测试覆盖上限路径）。
///
/// 本函数同样是公开入口：旧调用方可以自行求模态并传入参考位移；它仍然强制执行
/// 全套能力守卫与有限性校验（ADR-0076 F-17），不会因为"显式传了参考位移"而绕过。
pub fn recover_modal_forces_with_reference(
    model: &Model,
    modes: &[Vec<f64>],
    auto_local_axes: &[crate::analysis::AutoLocalAxis],
    reference_u: Option<&[f64]>,
    max_scalars: usize,
) -> Result<ModalForces> {
    ensure_modal_supported(model, "模态端力恢复")?;
    let n = model.n_dofs();
    let num_modes = modes.len();
    for (j, mode) in modes.iter().enumerate() {
        if mode.len() != n {
            return Err(FemError::Dimension(format!(
                "第 {j} 阶振型长度 {} 与模型自由度数 {n} 不符",
                mode.len()
            )));
        }
        if let Some((i, &v)) = mode.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "第 {j} 阶振型第 {i} 个分量不是有限值（{v}）：无法恢复逐模端力"
            )));
        }
    }
    if let Some(u_ref) = reference_u {
        if u_ref.len() != n {
            return Err(FemError::Dimension(format!(
                "悬链线参考位移长度 {} 与模型自由度数 {n} 不符",
                u_ref.len()
            )));
        }
        if let Some((i, &v)) = u_ref.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "悬链线参考位移第 {i} 个分量不是有限值（{v}）：无法恢复逐模端力"
            )));
        }
    }
    let zero = vec![0.0f64; n];
    let u_ref: &[f64] = reference_u.unwrap_or(&zero);

    // ---- 反力自由度 / 显式省略的弹簧支座自由度
    let states = model.dof_states()?;
    let mut reaction_dofs = Vec::new();
    let mut spring_dofs = Vec::new();
    for (pos, row) in states.iter().enumerate().take(model.n_nodes()) {
        for (c, state) in row.iter().enumerate().take(model.ndf) {
            let d = model.dof_index(pos, c);
            if model.has_spring(pos, c) {
                spring_dofs.push(d);
            }
            // 显式约束且仍提供刚度 ⇒ 反力定义一致；端部释放且被约束的分量
            // （DofState::Released）在模态方程里已被剔除，没有反力可报。
            if model.is_fixed(pos, c) && state.contributes_stiffness() {
                reaction_dofs.push(d);
            }
        }
    }

    let mut omitted: Vec<ModalForceOmission> = vec![
        ModalForceOmission {
            quantity: "element-stresses",
            reason: "壳 / 实体应力不在本轮逐模恢复范围（ADR-0075 第 3 条）；不能由位移幅值反推"
                .into(),
        },
        ModalForceOmission {
            quantity: "von-mises",
            reason: "等效应力需要多分量同时对应的派生量，模态组合不保持分量相关性，本轮不提供"
                .into(),
        },
    ];

    // 倾斜纯板/纯膜的自动局部基：约束分量按局部基解释，与全局反力分量不是同一
    // 套编号；为避免给出看似全局、实则错位的反力，整张反力表显式省略。
    let reactions_supported = auto_local_axes.is_empty();
    if !reactions_supported {
        omitted.push(ModalForceOmission {
            quantity: "mode-reactions",
            reason: "模型含倾斜纯板/纯膜的自动局部基：约束分量按局部基定义，本轮不恢复其逐模反力"
                .into(),
        });
    }

    // ---- 端力表尺寸预检
    let mut element_data = Vec::with_capacity(model.elements.len());
    let mut scalars_per_mode: Option<usize> = Some(0);
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        scalars_per_mode = scalars_per_mode.and_then(|acc| acc.checked_add(dof_index.len()));
        element_data.push((coords, dof_index));
    }
    let force_scalars = scalars_per_mode.and_then(|s| num_modes.checked_mul(s));
    let force_supported = force_scalars.is_some_and(|total| total <= max_scalars);
    if !force_supported {
        let count_desc = match force_scalars {
            Some(total) => format!("{total} 个标量"),
            None => "标量数溢出 usize 上界".to_string(),
        };
        omitted.push(ModalForceOmission {
            quantity: "mode-element-forces",
            reason: format!(
                "逐模端力共 {count_desc}，超过单表上限 {max_scalars}；整表省略，不截断。\
                 可减小 numModes；支持该选项的调用可显式设置 maxForceScalars，不能靠原样重新求解改变此上限"
            ),
        });
    }

    // ---- 反力表尺寸预检
    let reaction_scalars = num_modes.checked_mul(n);
    let reactions_supported =
        reactions_supported && reaction_scalars.is_some_and(|total| total <= max_scalars);
    if auto_local_axes.is_empty() && !reactions_supported {
        let count_desc = match reaction_scalars {
            Some(total) => format!("{total} 个标量"),
            None => "标量数溢出 usize 上界".to_string(),
        };
        omitted.push(ModalForceOmission {
            quantity: "mode-reactions",
            reason: format!(
                "逐模反力共 {count_desc}，超过单表上限 {max_scalars}；整表省略，不截断。\
                 可减小 numModes；支持该选项的调用可显式设置 maxForceScalars，不能靠原样重新求解改变此上限"
            ),
        });
    }
    if reactions_supported && !spring_dofs.is_empty() {
        omitted.push(ModalForceOmission {
            quantity: "spring-reactions",
            reason: "弹簧支座反力不在本轮逐模恢复范围（ADR-0075 第 3 条）；反力表中这些自由度为零\
                     只是未定义，不代表反力为 0"
                .into(),
        });
    }

    if !force_supported && !reactions_supported {
        return Ok(ModalForces {
            num_modes,
            element_forces: None,
            reactions: None,
            reaction_dofs: Vec::new(),
            omitted_reaction_dofs: Vec::new(),
            omitted,
        });
    }

    let mut element_forces: Option<Vec<Vec<ElementForces>>> = if force_supported {
        Some(
            (0..num_modes)
                .map(|_| Vec::with_capacity(model.elements.len()))
                .collect(),
        )
    } else {
        None
    };
    let mut f_internal = if reactions_supported {
        vec![vec![0.0f64; n]; num_modes]
    } else {
        Vec::new()
    };

    for (element, (coords, dof_index)) in model.elements.iter().zip(element_data.iter()) {
        let ctx = ElemCtx {
            coords,
            u: u_ref,
            dof_index,
        };
        // 与模态装配同一参考状态：悬链线在参考构形上取切线刚度。
        if reference_u.is_some() && element.is_catenary_cable() {
            element.set_load_factor(1.0);
        }
        let (k_global, _f_at_ref) = element.tangent(&ctx)?;
        let nl = dof_index.len();
        if k_global.len() != nl * nl {
            return Err(FemError::Dimension(format!(
                "element {} returned {} stiffness entries, expected {}",
                element.id(),
                k_global.len(),
                nl * nl
            )));
        }
        // 清理框架单元残留的自重一致荷载状态（`local_end_forces` 会扣它）。
        // 模态增量不含自重，必须保证这里为空。
        let _ = element.equivalent_nodal_loads(&ctx)?;
        for (j, mode) in modes.iter().enumerate() {
            let mut u_e = vec![0.0f64; nl];
            for (a, &d) in dof_index.iter().enumerate() {
                u_e[a] = mode[d];
            }
            // 线性化端力增量：K_t(u_ref) · φ_j（不是 ε 构形下的非线性内力）。
            let mut f_global = vec![0.0f64; nl];
            for a in 0..nl {
                let row = &k_global[a * nl..(a + 1) * nl];
                let mut s = 0.0;
                for b in 0..nl {
                    s += row[b] * u_e[b];
                }
                f_global[a] = s;
            }
            if reactions_supported {
                for (a, &d) in dof_index.iter().enumerate() {
                    f_internal[j][d] += f_global[a];
                }
            }
            if let Some(tables) = element_forces.as_mut() {
                let local = element.linearized_local_end_forces(&ctx, &f_global)?;
                if local.len() != nl {
                    return Err(FemError::Dimension(format!(
                        "element {} returned {} local end forces, expected {}",
                        element.id(),
                        local.len(),
                        nl
                    )));
                }
                tables[j].push(ElementForces {
                    element_id: element.id(),
                    local,
                });
            }
        }
    }

    let reactions = if reactions_supported {
        let mut tables = Vec::with_capacity(num_modes);
        for f_int in f_internal.iter().take(num_modes) {
            let mut r = vec![0.0f64; n];
            for &d in &reaction_dofs {
                r[d] = f_int[d];
            }
            tables.push(r);
        }
        Some(tables)
    } else {
        None
    };

    Ok(ModalForces {
        num_modes,
        element_forces,
        reactions,
        reaction_dofs: if reactions_supported {
            reaction_dofs
        } else {
            Vec::new()
        },
        omitted_reaction_dofs: if reactions_supported {
            spring_dofs
        } else {
            Vec::new()
        },
        omitted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::truss::Truss;

    fn sdof_model() -> (Model, ModalResult) {
        let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
        let mut model = Model::new(1);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
            .unwrap();
        model.fix(1, &[0]).unwrap();
        model.add_nodal_mass(2, 0, m).unwrap();
        let modal = solve_modal(
            &model,
            &ModalOptions {
                num_modes: 1,
                ..Default::default()
            },
        )
        .unwrap();
        (model, modal)
    }

    /// 超过单表标量上限：整表省略（不截断），模态本身仍可正常返回。
    #[test]
    fn mode_force_tables_are_omitted_whole_over_cap() {
        let (model, modal) = sdof_model();
        let forces = recover_modal_forces_with_reference(
            &model,
            &modal.modes,
            &modal.auto_local_axes,
            None,
            1,
        )
        .unwrap();
        assert!(forces.element_forces.is_none());
        assert!(forces.reactions.is_none());
        assert!(forces
            .omitted
            .iter()
            .any(|o| o.quantity == "mode-element-forces"));
        assert!(forces
            .omitted
            .iter()
            .any(|o| o.quantity == "mode-reactions"));
        // 上限足够时两张表都应完整给出。
        let ok = recover_modal_forces_with_reference(
            &model,
            &modal.modes,
            &modal.auto_local_axes,
            None,
            2,
        )
        .unwrap();
        assert!(ok.element_forces.is_some() && ok.reactions.is_some());
    }

    /// 倾斜纯板/纯膜的自动局部基：反力整表显式省略，端力仍恢复。
    #[test]
    fn auto_local_basis_omits_reactions_explicitly() {
        let (model, modal) = sdof_model();
        let fake_axes = vec![crate::analysis::AutoLocalAxis {
            node: 1,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }];
        let forces = recover_modal_forces_with_reference(
            &model,
            &modal.modes,
            &fake_axes,
            None,
            MODAL_FORCE_MAX_SCALARS,
        )
        .unwrap();
        assert!(forces.reactions.is_none());
        assert!(forces.reaction_dofs.is_empty());
        assert!(forces.element_forces.is_some());
        assert!(forces
            .omitted
            .iter()
            .any(|o| o.quantity == "mode-reactions"));
    }
}
