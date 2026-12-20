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

/// 模态分析（子空间迭代）。
///
/// 质量来自：单元自重（材料密度）+ `Model::add_nodal_mass` 指定的节点集中质量。
pub fn solve_modal(model: &Model, opts: &ModalOptions) -> Result<ModalResult> {
    let t0 = Instant::now();
    // P5.2：几何非线性实体（hex8_tl）不接入模态 —— 集中质量按初始体积给出，
    // 没有 TL 一致质量/TL 刚度线性化的语义，预应力模态也未实现。线性
    // hex8/tet4 的模态（P5.1）不受影响。
    model.ensure_no_geometric_solid("模态分析")?;
    model.ensure_no_tension_membrane("模态分析")?;
    // P5.2b：材料非线性实体（hex8_j2）不接入模态 —— 它需要 Newton 迭代与
    // 每步 commit/rollback 的塑性状态机，模态没有"当前切线/塑性状态"语义。
    model.ensure_no_material_solid("模态分析")?;
    // P4.2：**共旋**板/膜（plate4_corotational / membrane4_corotational）只接入
    // 几何非线性（非线性静力 / 弧长），模态从未实现（没有预应力/切线刚度语义）。
    // 线性 plate4/membrane4 的模态不受影响。
    model.ensure_no_corotational_plate_or_membrane("模态分析")?;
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
    let q = opts.num_modes.min(nf).min(n_massed).max(1);
    let p = (q + opts.subspace_extra).min(nf).min(n_massed).max(q);

    // K 的 LDL^T（符号分解一次，迭代中反复回代）
    let order_perm = asm.perm.clone();
    let factors = fem_linalg::ldlt::Ldlt::factorize(
        nf,
        &asm.col_ptr,
        &asm.row_idx,
        &asm.values,
        Some(&order_perm),
    )?;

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

    for iter in 0..opts.max_iter {
        iterations = iter + 1;
        // ---- Y = K⁻¹ M X（M 对角：M X 的每个分量乘质量；无质量自由度右端为 0）
        let mut y: Vec<Vec<f64>> = Vec::with_capacity(p);
        for col in x.iter() {
            let mut rhs = vec![0.0f64; nf];
            for i in 0..nf {
                rhs[i] = asm.mass[i] * col[i];
            }
            factors.solve(&mut rhs)?;
            y.push(rhs);
        }
        // ---- M-正交化（修改 Gram–Schmidt）
        let mut zt: Vec<Vec<f64>> = Vec::with_capacity(p);
        for ya in y.iter().take(p) {
            let mut va = ya.clone();
            for zb in &zt {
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
            zt.push(va);
        }
        let z = zt;

        // ---- Rayleigh–Ritz：Kp = Zᵀ K Z（p×p）
        let mut kp = vec![0.0f64; p * p];
        let mut kz: Vec<Vec<f64>> = Vec::with_capacity(p);
        for col in z.iter() {
            let mut out = vec![0.0f64; nf];
            asm.matvec(col, &mut out);
            kz.push(out);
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

        // ---- 更新子空间：X = Z·Y_ritz
        let mut x_new: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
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
        x = x_new;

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

    Ok(ModalResult {
        eigenvalues: lambda,
        frequencies,
        modes,
        iterations,
        converged,
        participation,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
        auto_constrained: asm.auto_constrained.clone(),
        auto_local_axes: asm.auto_local_axes.clone(),
    })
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
