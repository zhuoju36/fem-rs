//! **线性特征值屈曲分析**：`(K + λ·K_g)φ = 0`。
//!
//! ## 语义：接续前一工况
//!
//! 屈曲的几何刚度 `K_g` 由**参考荷载工况下的内力状态**决定。本实现的流程就是
//! 工程常用做法：
//!
//! 1. 先用参考荷载 `loads` 做一次**静力线性分析**，得到位移 `u_ref`；
//! 2. 由 `u_ref` 逐单元计算几何刚度 `K_g`（`Element::geometric_stiffness`）；
//! 3. 解特征值问题 `(K + λ·K_g)φ = 0`，最小正特征值 `λ_cr` 即**屈曲因子**；
//!    临界荷载 = `λ_cr × 参考荷载`。
//!
//! 因此可以直接把"恒载 + 风"或"恒载 + 地震"的工况当作参考荷载，
//! 得到"在该工况内力状态下的屈曲安全系数"。
//!
//! ## 算法
//!
//! 令 `S = −K⁻¹ K_g`，则 `(K + λK_g)φ = 0 ⇔ S φ = (−1/λ) φ`。
//! **K 内积下的子空间迭代**求 `S` 的主导特征对（|μ| 最大 ⇔ λ 最小）：
//!
//! ```text
//!   W = S·Z  →  K-正交化  →  B = Zᵀ K_g Z（p×p 对称）→ 特征分解
//!   λ = −1/μ（取最小正值）
//! ```
//!
//! 小型 `p×p` 特征问题复用 `modal` 模块里自带的 Jacobi。

use web_time::Instant;

use crate::analysis::{solve_linear, Loads};
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::modal::jacobi_eigen;
use crate::model::Model;

/// 屈曲分析选项。
#[derive(Debug, Clone, Copy)]
pub struct BucklingOptions {
    /// 要提取的屈曲模态数
    pub num_modes: usize,
    /// 子空间额外维数
    pub subspace_extra: usize,
    /// 收敛容差（屈曲因子的相对变化）
    pub tol: f64,
    /// 最大迭代次数
    pub max_iter: usize,
}

impl Default for BucklingOptions {
    fn default() -> Self {
        Self {
            num_modes: 4,
            subspace_extra: 4,
            tol: 1e-10,
            max_iter: 100,
        }
    }
}

/// 屈曲分析结果。
#[derive(Debug, Clone)]
pub struct BucklingResult {
    /// 屈曲因子 λ（升序，只保留正值）
    pub factors: Vec<f64>,
    /// 屈曲模态（长度 = 总自由度；被约束自由度为 0，K-归一化）
    pub modes: Vec<Vec<f64>>,
    /// 参考工况的位移（可用于查看内力分布）
    pub reference_displacements: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub total_ms: f64,
}

/// 线性特征值屈曲分析（在参考荷载工况的应力状态上进行）。
pub fn solve_buckling(
    model: &Model,
    loads: &Loads,
    opts: &BucklingOptions,
) -> Result<BucklingResult> {
    // P4.1：纯板无膜内力、纯膜无横向位移，K_g 为 0；返回零特征值会误导。
    model.ensure_no_plate_or_membrane("线性特征值屈曲")?;
    model.ensure_no_tension_membrane("线性特征值屈曲")?;
    // P5.1：实体单元只交付线性静力 + 模态（几何刚度/屈曲归 P5.2）。
    model.ensure_no_any_solid("线性特征值屈曲")?;
    // 1) 参考工况静力分析
    let stat = solve_linear(model, loads)?;
    solve_buckling_with_displacements(model, &stat.displacements, opts)
}

/// **接续既有分析结果**做屈曲分析。
///
/// `reference_displacements` 可以来自任意前序分析：静力线性、组合工况、
/// 甚至非线性分析（此时 `K_g` 反映的是该状态的**真实内力**）。
/// 屈曲因子 λ 是在这组内力基础上的放大倍数。
pub fn solve_buckling_with_displacements(
    model: &Model,
    reference_displacements: &[f64],
    opts: &BucklingOptions,
) -> Result<BucklingResult> {
    // 旧模型（无 0.4.0 Link 套件单元）走 v0.3.8 逐位兼容实现。
    if model.uses_legacy_numerics() {
        return crate::legacy_buckling::solve_buckling_with_displacements_legacy(
            model,
            reference_displacements,
            opts,
        );
    }
    // P4.1：纯板/纯膜明确不在屈曲范围（见 solve_buckling）。
    model.ensure_no_plate_or_membrane("线性特征值屈曲")?;
    model.ensure_no_tension_membrane("线性特征值屈曲")?;
    // P5.1：实体单元只交付线性静力 + 模态（几何刚度/屈曲归 P5.2）。
    model.ensure_no_any_solid("线性特征值屈曲")?;
    let t0 = Instant::now();
    if reference_displacements.len() != model.n_dofs() {
        return Err(FemError::Dimension(
            "参考位移向量的长度必须等于模型总自由度数".into(),
        ));
    }
    // 混合释放（Conflict = 同一节点部分单元释放、部分未释放）是线性静力的
    // 合法铰接节点。frame2d/frame3d 的 `geometric_stiffness` 已按与弹性刚度
    // 相同的释放变换做 `Tᵀ·K_g·T` 凝聚，因此屈曲可以支持这种节点；其它尚
    // 未接几何刚度释放凝聚的路径（非线性 / P-Δ / 弧长 / 施工阶段）仍由各自
    // 入口的 `reject_mixed_release` 显式拒绝。
    // 2) 自由自由度上的 K 与 K_g
    // 悬链线：在参考位移处取切线刚度（参考位移通常来自 `solve_linear`，
    // 已包含悬链线预加载平衡 + 参考荷载引起的线性增量）。悬链线自身的
    // 几何刚度已包含在该切线刚度中，`geometric_stiffness` 只返回零阵，
    // 因此 `K_g` 里不含悬链线的附加荷载比例项（见 CatenaryCable 文档）。
    let asm = if model.has_catenary_cable() {
        crate::analysis::assemble_for_modal_with_reference(model, Some(reference_displacements))?
    } else {
        crate::analysis::assemble_for_modal(model)?
    };
    let nf = asm.n_free;
    let free_global = asm.free_global.clone();
    let mut free_of = vec![usize::MAX; model.n_dofs()];
    for (i, &g) in free_global.iter().enumerate() {
        free_of[g] = i;
    }

    // K_g（自由自由度）
    let u_ref = reference_displacements;
    let est_per_elem = (model.ndf * (2 * model.ndf + 1)).max(4) * 2;
    let mut kg = CooAssembler::with_capacity(nf, model.elements.len().saturating_mul(est_per_elem));
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: u_ref,
            dof_index: &dof_index,
        };
        let kgl = el.geometric_stiffness(&ctx)?;
        let m = dof_index.len();
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa == usize::MAX {
                continue;
            }
            for b in 0..m {
                let fb = free_of[dof_index[b]];
                if fb != usize::MAX {
                    kg.add(fa, fb, kgl[a * m + b]);
                }
            }
        }
    }
    let (kgcp, kgri, kgval) = kg.into_csc();
    let matvec_kg = |x: &[f64], y: &mut [f64]| {
        y.fill(0.0);
        for j in 0..nf {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in kgcp[j]..kgcp[j + 1] {
                y[kgri[p]] += kgval[p] * xj;
            }
        }
    };

    // K 的 LDL^T（一次分解，反复回代）
    let kfac = fem_linalg::ldlt::Ldlt::factorize(
        nf,
        &asm.col_ptr,
        &asm.row_idx,
        &asm.values,
        Some(&asm.perm),
    )?;

    let q = opts.num_modes.min(nf).max(1);
    let p = (q + opts.subspace_extra).min(nf).max(q);

    // 初始子空间（确定性伪随机）
    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(p);
    for _ in 0..p {
        let mut col = vec![0.0f64; nf];
        for v in col.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((seed >> 33) as f64) / (u32::MAX as f64) - 0.5;
        }
        z.push(col);
    }
    // 预分配并跨迭代复用工作缓冲，避免每步重复分配
    let mut kb_cache: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut k_tmp = vec![0.0f64; nf];
    // K-正交化初始基
    k_orthonormalize(
        &mut z,
        &mut kb_cache,
        &mut k_tmp,
        &asm.col_ptr,
        &asm.row_idx,
        &asm.values,
        nf,
    );

    let mut mu = vec![0.0f64; q];
    let mut converged = false;
    let mut iterations = 0;
    let mut w: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut kz: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut znew: Vec<Vec<f64>> = vec![vec![0.0f64; nf]; p];
    let mut b = vec![0.0f64; p * p];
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
        // W = −K⁻¹ (K_g Z)
        #[cfg(not(target_arch = "wasm32"))]
        if n_threads > 1 {
            let chunk = p.div_ceil(n_threads);
            let kfac_ref = &kfac;
            let mv_kg = &matvec_kg;
            let first_err: std::sync::Mutex<Option<fem_linalg::LinError>> =
                std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (z_chunk, w_chunk) in z.chunks(chunk).zip(w.chunks_mut(chunk)) {
                    let err_ref = &first_err;
                    s.spawn(move || {
                        let mut scratch = Vec::with_capacity(nf);
                        for (col, tmp) in z_chunk.iter().zip(w_chunk.iter_mut()) {
                            mv_kg(col, tmp);
                            for v in tmp.iter_mut() {
                                *v = -*v;
                            }
                            if let Err(e) = kfac_ref.solve_with_scratch(tmp, 1, &mut scratch) {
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
            for (col, tmp) in z.iter().zip(w.iter_mut()) {
                matvec_kg(col, tmp);
                for v in tmp.iter_mut() {
                    *v = -*v;
                }
                kfac.solve_with_scratch(tmp, 1, &mut solve_scratch)?;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (col, tmp) in z.iter().zip(w.iter_mut()) {
            matvec_kg(col, tmp);
            for v in tmp.iter_mut() {
                *v = -*v;
            }
            kfac.solve_with_scratch(tmp, 1, &mut solve_scratch)?;
        }

        // K-正交化（缓存 K·z[b]，将矩阵乘从 O(p²) 降至 O(p)）
        k_orthonormalize(
            &mut w,
            &mut kb_cache,
            &mut k_tmp,
            &asm.col_ptr,
            &asm.row_idx,
            &asm.values,
            nf,
        );
        std::mem::swap(&mut z, &mut w);

        // B = Zᵀ K_g Z
        b.fill(0.0);
        #[cfg(not(target_arch = "wasm32"))]
        if n_threads > 1 {
            let chunk = p.div_ceil(n_threads);
            let mv_kg = &matvec_kg;
            std::thread::scope(|s| {
                for (z_chunk, kz_chunk) in z.chunks(chunk).zip(kz.chunks_mut(chunk)) {
                    s.spawn(move || {
                        for (col, out) in z_chunk.iter().zip(kz_chunk.iter_mut()) {
                            mv_kg(col, out);
                        }
                    });
                }
            });
        } else {
            for (col, out) in z.iter().zip(kz.iter_mut()) {
                matvec_kg(col, out);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (col, out) in z.iter().zip(kz.iter_mut()) {
            matvec_kg(col, out);
        }
        for i in 0..p {
            for j in i..p {
                let mut s = 0.0;
                for k in 0..nf {
                    s += z[i][k] * kz[j][k];
                }
                b[i * p + j] = s;
                b[j * p + i] = s;
            }
        }
        let (eigvals, eigvecs) = jacobi_eigen(&mut b, p);
        // 推导链（注意 B 是 K_g 在 Z 上的投影，不是 S 本身）：
        //   (K+λK_g)φ=0 ⇒ Sφ = (1/λ)φ，S = −K⁻¹K_g
        //   Z 已 K-正交化 ⇒ S 在 Z 上的 Ritz 矩阵 = ZᵀK·S·Z = −ZᵀK_gZ = −B
        //   ⇒ B 的特征值 μ_B 与 S 的特征值差一个负号 ⇒ **λ = −1/μ_B**
        //   受压时 K_g 为负 ⇒ μ_B<0 ⇒ λ>0 ✓
        let mut pairs: Vec<(f64, usize)> = eigvals
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| {
                if m.abs() > 1e-300 {
                    let lam = -1.0 / m;
                    if lam > 0.0 {
                        Some((lam, i))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        pairs.sort_by(|a, b2| a.0.partial_cmp(&b2.0).unwrap_or(std::cmp::Ordering::Equal));
        if pairs.len() < q {
            return Err(FemError::Invalid(format!(
                "屈曲分析：只找到 {} 个正特征值，少于请求的 {q} 个（工况内力可能全为拉力）",
                pairs.len()
            )));
        }
        let mut change = 0.0f64;
        for k in 0..q {
            let lam = pairs[k].0;
            change = change.max((lam - mu[k]).abs() / lam.max(1e-30));
            mu[k] = lam;
        }
        // 更新子空间：先放按临界因子升序排好的正屈曲模态（保证 `modes[k]` 与
        // `factors[k]` 严格对应），其余 Ritz 向量顺次补齐。
        let mut used = vec![false; p];
        let mut order: Vec<usize> = Vec::with_capacity(p);
        for &(_, idx) in &pairs {
            used[idx] = true;
            order.push(idx);
        }
        for (idx, &is_used) in used.iter().enumerate() {
            if !is_used {
                order.push(idx);
            }
        }
        for col in &mut znew {
            col.fill(0.0);
        }
        for (dst, &src) in order.iter().enumerate() {
            for a in 0..p {
                let coef = eigvecs[a * p + src];
                if coef == 0.0 {
                    continue;
                }
                for k in 0..nf {
                    znew[dst][k] += coef * z[a][k];
                }
            }
        }
        std::mem::swap(&mut z, &mut znew);
        if iter > 0 && change < opts.tol {
            converged = true;
            break;
        }
    }

    // 组装返回：模态（全局自由度）与因子
    let nmodes = q.min(mu.len());
    let mut factors = Vec::with_capacity(nmodes);
    let mut modes = Vec::with_capacity(nmodes);
    for k in 0..nmodes {
        factors.push(mu[k]);
        let mut full = vec![0.0f64; model.n_dofs()];
        for (i, &g) in free_global.iter().enumerate() {
            full[g] = z[k][i];
        }
        modes.push(full);
    }

    Ok(BucklingResult {
        factors,
        modes,
        reference_displacements: reference_displacements.to_vec(),
        iterations,
        converged,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// K-正交化（修改 Gram–Schmidt，**K 内积** `⟨a,b⟩_K = aᵀ(K b)`）。
///
/// ⚠️ 注意：内积必须用 `K·b`（矩阵乘），不是 `K⁻¹·b`（回代）。
/// 早期版本误用 K⁻¹ 当内积，子空间迅速退化成正交随机基，特征值符号全乱。
///
/// 缓存已正交化基向量对应的 `kb_cache[b] = K·z[b]`，将每步稀疏矩阵乘次数
/// 从 `O(p²)` 降至 `O(p)`，并完全复用调用方提供的缓冲。
fn k_orthonormalize(
    z: &mut [Vec<f64>],
    kb_cache: &mut [Vec<f64>],
    kz_tmp: &mut [f64],
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    nf: usize,
) {
    let matvec_into = |x: &[f64], y: &mut [f64]| {
        y.fill(0.0);
        for j in 0..nf {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in col_ptr[j]..col_ptr[j + 1] {
                y[row_idx[p]] += values[p] * xj;
            }
        }
    };
    let p = z.len();
    for a in 0..p {
        matvec_into(&z[a], kz_tmp);
        let mut init_nrm2 = 0.0;
        for i in 0..nf {
            init_nrm2 += z[a][i] * kz_tmp[i];
        }
        if init_nrm2 <= 1e-300 {
            z[a].fill(0.0);
            kb_cache[a].fill(0.0);
            continue;
        }
        let init_nrm = init_nrm2.sqrt();
        // 两次修正 Gram–Schmidt（DGKS 再正交化）：消除单次正交化在近线性相关
        // 向量上的精度损失；直接复用已缓存的 `kb_cache[b] = K·z[b]`。
        let (z_prev, z_rest) = z.split_at_mut(a);
        let za = &mut z_rest[0];
        for _ in 0..2 {
            for b in 0..a {
                let kb = &kb_cache[b];
                let mut c = 0.0;
                for i in 0..nf {
                    c += za[i] * kb[i];
                }
                if c == 0.0 {
                    continue;
                }
                let zb = &z_prev[b];
                for i in 0..nf {
                    za[i] -= c * zb[i];
                }
            }
        }
        matvec_into(za, &mut kb_cache[a]);
        let mut nrm2 = 0.0;
        for i in 0..nf {
            nrm2 += za[i] * kb_cache[a][i];
        }
        let nrm = nrm2.max(0.0).sqrt();
        // 当 `rank(K_g) < p`（例如含轴向自由度的少自由度体系）时，多余的迭代向量
        // 落在已张成子空间内，正交化后仅剩舍入噪声；绝不能把噪声放大回单位向量
        // （否则 Z 中出现重复基向量，导致 B = Zᵀ K_g Z 特征值倍增、临界荷载减半）。
        if nrm <= 1e-12 * init_nrm || nrm <= 1e-150 {
            za.fill(0.0);
            kb_cache[a].fill(0.0);
            continue;
        }
        let inv_nrm = 1.0 / nrm;
        for v in za.iter_mut().take(nf) {
            *v *= inv_nrm;
        }
        for v in kb_cache[a].iter_mut().take(nf) {
            *v *= inv_nrm;
        }
    }
}
