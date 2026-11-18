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

use web_time::Instant;

use crate::analysis::Loads;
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
}

impl Default for ModalOptions {
    fn default() -> Self {
        Self {
            num_modes: 10,
            subspace_extra: 8,
            tol: 1e-10,
            max_iter: 100,
        }
    }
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
    /// 分析耗时（ms）
    pub total_ms: f64,
}

/// 对称矩阵 Jacobi 特征分解（小规模 `p×p`，确定性）。
///
/// 返回 `(特征值升序, 特征向量按列)`。
fn jacobi_eigen(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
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
    idx.sort_by(|&i, &j| a[i * n + i].partial_cmp(&a[j * n + j]).unwrap_or(std::cmp::Ordering::Equal));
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
    let asm = crate::analysis::assemble_for_modal(model)?;
    let nf = asm.n_free;
    if nf == 0 {
        return Err(FemError::Invalid("模态分析：没有自由自由度".into()));
    }
    let q = opts.num_modes.min(nf).max(1);
    let p = (q + opts.subspace_extra).min(nf).max(q);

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
    let mut z: Vec<Vec<f64>> = vec![Vec::new(); p];
    let mut y_ritz: Vec<f64> = Vec::new();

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
        for a in 0..p {
            let mut va = y[a].clone();
            for b in 0..a {
                let mut c = 0.0;
                for i in 0..nf {
                    c += va[i] * asm.mass[i] * zt[b][i];
                }
                for i in 0..nf {
                    va[i] -= c * zt[b][i];
                }
            }
            let mut nrm = 0.0;
            for i in 0..nf {
                nrm += va[i] * asm.mass[i] * va[i];
            }
            nrm = nrm.sqrt();
            if nrm > 1e-300 {
                for i in 0..nf {
                    va[i] /= nrm;
                }
            }
            zt.push(va);
        }
        z = zt;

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
        let (mu, vecs) = jacobi_eigen(&mut kp, p);
        y_ritz = vecs;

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
    for k in 0..q {
        let mut full = vec![0.0f64; model.n_dofs()];
        // X 现在是 p 列；第 k 列对应第 k 个模态（M-正交化后已归一）
        for (free_idx, &global) in asm.free_global.iter().enumerate() {
            full[global] = x[k][free_idx];
        }
        modes.push(full);
    }
    let frequencies: Vec<f64> = lambda
        .iter()
        .map(|&l| l.max(0.0).sqrt() / (2.0 * std::f64::consts::PI))
        .collect();

    Ok(ModalResult {
        eigenvalues: lambda,
        frequencies,
        modes,
        iterations,
        converged,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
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
