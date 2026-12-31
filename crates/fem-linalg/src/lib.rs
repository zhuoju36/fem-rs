//! `fem-linalg` —— `algebra_linear` 的**唯一隔离适配层**。
//!
//! 为什么单独一层：上游 `algebra_linear` 处于活跃开发（2.x），API 可能变动；
//! 把所有第三方调用收敛在本 crate，其余 crate 不直接依赖 `algebra_linear`，
//! 升级时只需要改这一个文件。
//!
//! wasm32 说明：`algebra_linear` 的 Cargo.toml 显式包含
//! `cfg(all(target_arch = "wasm32", target_os = "unknown"))` 依赖段，
//! 其稀疏 LU 后端为纯 Rust 实现，**不需要 BLAS / MUMPS / UMFPACK**。

pub mod blockamg;
pub mod ldlt;
pub mod legacy_ldlt;
pub mod legacy_ordering;
pub mod ordering;

pub use blockamg::{BlockAmgParams, LevelInfo as BlockLevelInfo, NodalBlockAmg};

use algebra_linear::lapack::sym::dsyev;
use algebra_linear::sparse::amgcl::{amg_setup, krylov_solve, Amg, AmgParams, SolverParams};
use algebra_linear::sparse::{LuMethod, SparseLu};

/// 线性代数错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinError {
    /// 上游稀疏求解器错误
    Sparse(String),
    /// 上游稠密分解错误
    Dense(String),
    /// 矩阵非方阵 / 维度不匹配
    Dimension(String),
}

impl std::fmt::Display for LinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinError::Sparse(m) => write!(f, "sparse solver error: {m}"),
            LinError::Dense(m) => write!(f, "dense decomposition error: {m}"),
            LinError::Dimension(m) => write!(f, "dimension mismatch: {m}"),
        }
    }
}

impl std::error::Error for LinError {}

pub type Result<T> = std::result::Result<T, LinError>;

/// Krylov 方法（由上游 `algebra_linear` 提供，此处再导出以免调用方直接依赖上游）。
pub use algebra_linear::sparse::amgcl::KrylovMethod;

/// AMG 粗化策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coarsening {
    RugeStuben,
    SmoothedAggregation,
    Aggregation,
    /// 无预条件（identity，仅用于诊断矩阵是否 SPD）
    None,
}

/// 稀疏直接求解器（稀疏 LU）。
///
/// 典型用法 —— **符号分解只做一次，数值分解可重复**：
///
/// ```
/// use fem_linalg::SparseSolver;
///
/// // 2×2 对称系统 [2 1; 1 3] x = [3; 5] => x = [0.8; 1.4]（完整 CSC）
/// let col_ptr = [0usize, 2, 4];
/// let row_idx = [0usize, 1, 0, 1];
/// let values = [2.0, 1.0, 1.0, 3.0];
/// let mut solver = SparseSolver::analyze(2, &col_ptr, &row_idx).unwrap();
/// for scale in [1.0, 2.0] {
///     let scaled: Vec<f64> = values.iter().map(|v| v * scale).collect();
///     solver.factorize(&col_ptr, &row_idx, &scaled).unwrap(); // 每个 Newton 迭代 / 载荷步
///     let mut rhs = [3.0 * scale, 5.0 * scale];
///     solver.solve(&mut rhs, 1).unwrap();                    // 原地求解（nrhs = 1）
///     assert!((rhs[0] - 0.8).abs() < 1e-12);
///     assert!((rhs[1] - 1.4).abs() < 1e-12);
/// }
/// ```
///
/// 符号分析内部会自动应用 COLAMD 列排序（填充缩减），这是稀疏 LU 填充量的关键。
pub struct SparseSolver {
    lu: SparseLu<f64>,
    n: usize,
}

impl SparseSolver {
    /// 符号分析：给定非零结构（列压缩格式），返回求解器。
    ///
    /// * `col_ptr` —— 长度 `n + 1` 的列指针（CSC）
    /// * `row_idx` —— 行索引（CSC），每列内必须升序
    pub fn analyze(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Result<Self> {
        if col_ptr.len() != n + 1 {
            return Err(LinError::Dimension(format!(
                "col_ptr length {} != n + 1 = {}",
                col_ptr.len(),
                n + 1
            )));
        }
        let lu = SparseLu::<f64>::analyze(col_ptr, row_idx, LuMethod::Simplicial)
            .map_err(|e| LinError::Sparse(format!("{e:?}")))?;
        Ok(Self { lu, n })
    }

    /// 数值分解：结构不变时可在每次迭代重复调用。
    pub fn factorize(
        &mut self,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> Result<()> {
        if values.len() != row_idx.len() {
            return Err(LinError::Dimension(format!(
                "values length {} != row_idx length {}",
                values.len(),
                row_idx.len()
            )));
        }
        self.lu
            .factorize(col_ptr, row_idx, values)
            .map_err(|e| LinError::Sparse(format!("{e:?}")))
    }

    /// 求解 `A X = B`（`B` 原地被 `X` 覆盖）。
    ///
    /// `nrhs` 是右端项列数，`b` 按**列主序**存放：第 `j` 列位于
    /// `b[j * n .. (j + 1) * n]`。单列解就是 `nrhs = 1`；没有单独的单列
    /// 签名，避免两套同义接口和两条实现路径。
    pub fn solve(&self, b: &mut [f64], nrhs: usize) -> Result<()> {
        let expected = self.n.checked_mul(nrhs).ok_or_else(|| {
            LinError::Dimension(format!("rhs 行列规模溢出：n = {} × nrhs = {nrhs}", self.n))
        })?;
        if b.len() != expected {
            return Err(LinError::Dimension(format!(
                "rhs length {} != n × nrhs = {} × {nrhs} = {expected}",
                b.len(),
                self.n
            )));
        }
        for j in 0..nrhs {
            let start = j * self.n;
            let column = &mut b[start..start + self.n];
            self.lu
                .solve(column)
                .map_err(|e| LinError::Sparse(format!("{e:?}")))?;
        }
        Ok(())
    }

    /// 上游统计（填充率、分解耗时等），用于性能诊断。
    pub fn stats(&self) -> Option<String> {
        self.lu.stats().map(|s| format!("{s:?}"))
    }

    /// 分解后的填充率 `(nnz_L + nnz_U) / nnz_A`；未分解时为 `None`。
    pub fn fill_ratio(&self) -> Option<f64> {
        self.lu.stats().map(|s| s.fill_ratio)
    }
}

/// 迭代法（AMG 预条件 Krylov）。
///
/// 与稀疏直接法相比：**内存 O(nnz)、无填充**，因此可以处理大得多的模型；
/// 代价是收敛速度依赖模型的条件数。
///
/// 典型用法：
/// ```
/// use fem_linalg::{AmgSolver, Coarsening, KrylovMethod};
///
/// // 4×4 1D 拉普拉斯（CSR 格式，对称正定），x = [1.0; 4]
/// let n = 4;
/// let row_ptr = [0usize, 2, 5, 8, 10];
/// let col_idx = [0usize, 1, 0, 1, 2, 1, 2, 3, 2, 3];
/// let values = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];
/// let rhs = [1.0, 0.0, 0.0, 1.0];
/// let mut x = vec![0.0; n];
///
/// let mut solver = AmgSolver::setup(
///     n,
///     &row_ptr,
///     &col_idx,
///     &values,
///     1,
///     Coarsening::RugeStuben,
/// ).unwrap();
/// let (iters, residual) = solver.solve(KrylovMethod::Cg, &rhs, &mut x, 1, 1e-8, 500).unwrap();
/// assert!(residual < 1e-8 && iters > 0);
/// for xi in x {
///     assert!((xi - 1.0).abs() < 1e-6);
/// }
/// ```
enum AmgBackend {
    Amg(Amg),
    /// 无预条件（identity）：保存 CSR 矩阵直接执行无预条件 CG。
    Identity {
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
    },
}

pub struct AmgSolver {
    backend: AmgBackend,
    n: usize,
}

fn csr_matvec(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    for i in 0..n {
        let mut s = 0.0f64;
        for idx in row_ptr[i]..row_ptr[i + 1] {
            s += values[idx] * x[col_idx[idx]];
        }
        y[i] = s;
    }
}

fn unpreconditioned_cg(
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<(usize, f64)> {
    let n = rhs.len();
    if n == 0 {
        return Ok((0, 0.0));
    }
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        x.fill(0.0);
        return Ok((0, 0.0));
    }
    let mut r = vec![0.0; n];
    csr_matvec(n, row_ptr, col_idx, values, x, &mut r);
    for i in 0..n {
        r[i] = rhs[i] - r[i];
    }
    let mut rz: f64 = r.iter().map(|v| v * v).sum();
    let mut rel = rz.sqrt() / b_norm;
    if rel <= tolerance {
        return Ok((0, rel));
    }
    let mut p = r.clone();
    let mut ap = vec![0.0; n];
    for iter in 1..=max_iterations {
        csr_matvec(n, row_ptr, col_idx, values, &p, &mut ap);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(pi, api)| pi * api).sum();
        if !pap.is_finite() || pap <= 0.0 {
            return Err(LinError::Dense(format!(
                "unpreconditioned CG breakdown at iter {iter}: p^T A p = {pap}"
            )));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rz_new: f64 = r.iter().map(|v| v * v).sum();
        rel = rz_new.sqrt() / b_norm;
        if rel <= tolerance {
            return Ok((iter, rel));
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Ok((max_iterations, rel))
}

impl AmgSolver {
    /// 建立 AMG 层次结构。
    ///
    /// `row_ptr` / `col_idx` / `values` 为 **CSR** 格式。
    /// 对称矩阵而言，CSC 与 CSR 数组完全相同（K = Kᵀ），故刚度矩阵可直接复用装配结果。
    ///
    /// `cycles` 为每次预条件作用执行的 multigrid 循环次数（1 = V-cycle，2 = W-cycle）。
    pub fn setup(
        n: usize,
        row_ptr: &[usize],
        col_idx: &[usize],
        values: &[f64],
        cycles: usize,
        coarsening: Coarsening,
    ) -> Result<Self> {
        if matches!(coarsening, Coarsening::None) {
            if row_ptr.len() != n + 1 || col_idx.len() != values.len() {
                return Err(LinError::Dimension(format!(
                    "CSR dimension mismatch: n={n}, row_ptr={}, col_idx={}, values={}",
                    row_ptr.len(),
                    col_idx.len(),
                    values.len()
                )));
            }
            if row_ptr.last().copied().unwrap_or(0) != col_idx.len() {
                return Err(LinError::Dimension(
                    "CSR row_ptr tail does not match col_idx length".into(),
                ));
            }
            return Ok(Self {
                backend: AmgBackend::Identity {
                    row_ptr: row_ptr.to_vec(),
                    col_idx: col_idx.to_vec(),
                    values: values.to_vec(),
                },
                n,
            });
        }
        let params = AmgParams {
            preconditioner_cycles: cycles.max(1),
            coarsening: match coarsening {
                Coarsening::RugeStuben => {
                    algebra_linear::sparse::amgcl::Coarsening::RugeStuben(Default::default())
                }
                Coarsening::SmoothedAggregation => {
                    algebra_linear::sparse::amgcl::Coarsening::SmoothedAggregation(
                        Default::default(),
                    )
                }
                Coarsening::Aggregation => {
                    algebra_linear::sparse::amgcl::Coarsening::Aggregation(Default::default())
                }
                Coarsening::None => unreachable!("handled above"),
            },
            ..Default::default()
        };
        let amg = amg_setup(row_ptr, col_idx, values, Some(params))
            .map_err(|e| LinError::Dense(format!("{e:?}")))?;
        Ok(Self {
            backend: AmgBackend::Amg(amg),
            n,
        })
    }

    /// 求解 `A X = B`（`x` 原地被解 `X` 覆盖；`x` 的初值作为迭代初值）。
    ///
    /// `rhs` / `x` 按**列主序**存放，各含 `nrhs` 列，长度均为 `n × nrhs`。
    /// 单列解就是 `nrhs = 1`；没有单独的单列签名，避免两套同义接口和两条
    /// 实现路径。返回 `(最大迭代次数, 最大相对残差)`（逐列求解后取最坏值）。
    pub fn solve(
        &mut self,
        method: KrylovMethod,
        rhs: &[f64],
        x: &mut [f64],
        nrhs: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(usize, f64)> {
        let expected = self.n.checked_mul(nrhs).ok_or_else(|| {
            LinError::Dimension(format!(
                "AMG: rhs 行列规模溢出：n = {} × nrhs = {nrhs}",
                self.n
            ))
        })?;
        if rhs.len() != expected || x.len() != expected {
            return Err(LinError::Dimension(format!(
                "AMG: rhs {} / x {} 与 n × nrhs = {} × {nrhs} = {expected} 不符",
                rhs.len(),
                x.len(),
                self.n
            )));
        }
        if nrhs == 0 {
            return Ok((0, 0.0));
        }
        let n = self.n;
        let mut max_iters = 0usize;
        let mut max_resid = 0.0f64;
        for j in 0..nrhs {
            let start = j * n;
            let rhs_col = &rhs[start..start + n];
            let x_col = &mut x[start..start + n];
            let (iters, resid) = match &mut self.backend {
                AmgBackend::Identity {
                    row_ptr,
                    col_idx,
                    values,
                } => unpreconditioned_cg(
                    row_ptr,
                    col_idx,
                    values,
                    rhs_col,
                    x_col,
                    tolerance,
                    max_iterations,
                )?,
                AmgBackend::Amg(amg) => {
                    let params = SolverParams {
                        max_iterations,
                        tolerance,
                        ..Default::default()
                    };
                    let report = krylov_solve(method, amg, rhs_col, x_col, params)
                        .map_err(|e| LinError::Dense(format!("{e:?}")))?;
                    (report.iterations, report.relative_residual)
                }
            };
            if iters > max_iters {
                max_iters = iters;
            }
            if !resid.is_finite() || (max_resid.is_finite() && resid > max_resid) {
                max_resid = resid;
            }
        }
        Ok((max_iters, max_resid))
    }
}

/// 对称矩阵特征分解（稠密）。`a` 为行主序 `n × n`，`w` 输出特征值（升序）。
///
/// 用于模态分析的投影矩阵求解与交叉验证；大模型主路径用 Lanczos + 移位求逆。
pub fn symmetric_eigen(a: &mut [f64], w: &mut [f64], n: usize) -> Result<()> {
    if a.len() != n * n || w.len() != n {
        return Err(LinError::Dimension(format!(
            "expected a: {n}x{n} and w: {n}, got a: {}, w: {}",
            a.len(),
            w.len()
        )));
    }
    dsyev(a, w, n, true).map_err(|e| LinError::Dense(format!("{e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2×2 对称系统 [2 1; 1 3] x = [3; 5]  =>  x = [0.8; 1.4]
    ///
    /// ⚠️ 关键契约：`SparseLu` 消费的是**完整矩阵**的 CSC，
    /// 不是对称矩阵的半存储（下三角）。半存储会被当成缺项的上三角矩阵求解，
    /// 静默给出错误结果 —— 这是必须写回归测试守住的地方。
    #[test]
    fn solves_small_sparse_system() {
        // 完整 CSC：col0 -> rows 0,1；col1 -> rows 0,1
        let col_ptr = [0usize, 2, 4];
        let row_idx = [0usize, 1, 0, 1];
        let values = [2.0, 1.0, 1.0, 3.0];

        let mut solver = SparseSolver::analyze(2, &col_ptr, &row_idx).unwrap();
        solver.factorize(&col_ptr, &row_idx, &values).unwrap();

        let mut rhs = [3.0, 5.0];
        solver.solve(&mut rhs, 1).unwrap();

        assert!((rhs[0] - 0.8).abs() < 1e-12, "x0 = {}", rhs[0]);
        assert!((rhs[1] - 1.4).abs() < 1e-12, "x1 = {}", rhs[1]);
    }

    #[test]
    fn solves_multiple_rhs_columns_in_place() {
        // 同一分解上解两列：K⁻¹ [3,5] = [0.8,1.4]，K⁻¹ [1,0] = [0.6,-0.2]。
        let col_ptr = [0usize, 2, 4];
        let row_idx = [0usize, 1, 0, 1];
        let values = [2.0, 1.0, 1.0, 3.0];
        let mut solver = SparseSolver::analyze(2, &col_ptr, &row_idx).unwrap();
        solver.factorize(&col_ptr, &row_idx, &values).unwrap();

        let mut rhs = [3.0, 5.0, 1.0, 0.0];
        solver.solve(&mut rhs, 2).unwrap();
        let expect = [0.8, 1.4, 0.6, -0.2];
        for (i, (got, exp)) in rhs.iter().zip(expect).enumerate() {
            assert!((got - exp).abs() < 1e-12, "第 {i} 项：{got} vs {exp}");
        }

        // 逐列求解与多列一次求解走同一因子；结果必须逐位一致。
        let mut single0 = [3.0, 5.0];
        let mut single1 = [1.0, 0.0];
        solver.solve(&mut single0, 1).unwrap();
        solver.solve(&mut single1, 1).unwrap();
        assert_eq!(rhs[0].to_bits(), single0[0].to_bits());
        assert_eq!(rhs[1].to_bits(), single0[1].to_bits());
        assert_eq!(rhs[2].to_bits(), single1[0].to_bits());
        assert_eq!(rhs[3].to_bits(), single1[1].to_bits());

        // 单列/多列签名都按 n × nrhs 校验。
        assert!(matches!(
            solver.solve(&mut [1.0, 2.0], 2),
            Err(LinError::Dimension(_))
        ));
    }

    /// 符号分解可复用：结构不变、只改数值，重复 factorize + solve 结果正确。
    #[test]
    fn reuses_symbolic_factorization() {
        let col_ptr = [0usize, 2, 4];
        let row_idx = [0usize, 1, 0, 1];
        let mut solver = SparseSolver::analyze(2, &col_ptr, &row_idx).unwrap();

        for scale in [1.0, 10.0, 0.1] {
            let values = [2.0 * scale, 1.0 * scale, 1.0 * scale, 3.0 * scale];
            solver.factorize(&col_ptr, &row_idx, &values).unwrap();
            let mut rhs = [3.0 * scale, 5.0 * scale];
            solver.solve(&mut rhs, 1).unwrap();
            assert!((rhs[0] - 0.8).abs() < 1e-10, "x0 = {}", rhs[0]);
            assert!((rhs[1] - 1.4).abs() < 1e-10, "x1 = {}", rhs[1]);
        }
    }

    #[test]
    fn sparse_solver_rejects_dimension_mismatches() {
        // analyze: col_ptr.len() != n + 1
        assert!(matches!(
            SparseSolver::analyze(2, &[0, 2], &[0, 1]),
            Err(LinError::Dimension(_))
        ));

        let col_ptr = [0usize, 2, 4];
        let row_idx = [0usize, 1, 0, 1];
        let mut solver = SparseSolver::analyze(2, &col_ptr, &row_idx).unwrap();
        assert!(solver.stats().is_none());
        assert!(solver.fill_ratio().is_none());

        // factorize: values.len() != row_idx.len()
        assert!(matches!(
            solver.factorize(&col_ptr, &row_idx, &[2.0, 1.0, 1.0]),
            Err(LinError::Dimension(_))
        ));

        solver
            .factorize(&col_ptr, &row_idx, &[2.0, 1.0, 1.0, 3.0])
            .unwrap();
        assert!(solver.stats().is_some());
        assert!(solver.fill_ratio().is_some());

        // solve: b.len() != n
        assert!(matches!(
            solver.solve(&mut [1.0], 1),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            solver.solve(&mut [1.0, 2.0, 3.0], 1),
            Err(LinError::Dimension(_))
        ));
    }

    #[test]
    fn sparse_solver_handles_n1_and_rejects_singular() {
        // n = 1
        let mut s1 = SparseSolver::analyze(1, &[0, 1], &[0]).unwrap();
        s1.factorize(&[0, 1], &[0], &[4.0]).unwrap();
        let mut rhs1 = [10.0];
        s1.solve(&mut rhs1, 1).unwrap();
        assert!((rhs1[0] - 2.5).abs() < 1e-12);

        // Zero pivot matrix [[0, 0], [0, 1]]
        let mut s_zero = SparseSolver::analyze(2, &[0, 1, 2], &[0, 1]).unwrap();
        assert!(matches!(
            s_zero.factorize(&[0, 1, 2], &[0, 1], &[0.0, 1.0]),
            Err(LinError::Sparse(_))
        ));

        // Rank-deficient singular matrix [[1, 1], [1, 1]]
        let mut s_sing = SparseSolver::analyze(2, &[0, 2, 4], &[0, 1, 0, 1]).unwrap();
        assert!(matches!(
            s_sing.factorize(&[0, 2, 4], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0]),
            Err(LinError::Sparse(_))
        ));
    }

    fn laplacian_csr(n: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut row_ptr = vec![0usize; n + 1];
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            if i > 0 {
                col_idx.push(i - 1);
                values.push(-1.0);
            }
            col_idx.push(i);
            values.push(2.0);
            if i + 1 < n {
                col_idx.push(i + 1);
                values.push(-1.0);
            }
            row_ptr[i + 1] = col_idx.len();
        }
        (row_ptr, col_idx, values)
    }

    #[test]
    fn amg_solver_solves_across_coarsenings() {
        let n = 16;
        let (row_ptr, col_idx, values) = laplacian_csr(n);
        let mut rhs = vec![0.0; n];
        rhs[0] = 1.0;
        rhs[n - 1] = 1.0;

        for coarsening in [
            Coarsening::RugeStuben,
            Coarsening::SmoothedAggregation,
            Coarsening::Aggregation,
            Coarsening::None,
        ] {
            let mut solver =
                AmgSolver::setup(n, &row_ptr, &col_idx, &values, 1, coarsening).unwrap();
            let mut x = vec![0.0; n];
            let (iters, rel_resid) = solver
                .solve(KrylovMethod::Cg, &rhs, &mut x, 1, 1e-9, 500)
                .unwrap();
            assert!(
                iters > 0 && rel_resid < 1e-9,
                "{coarsening:?}: iters={iters}, rel_resid={rel_resid}"
            );
            for (i, &xi) in x.iter().enumerate() {
                assert!((xi - 1.0).abs() < 1e-6, "{coarsening:?}: x[{i}] = {xi}");
            }
        }
    }

    #[test]
    fn amg_solver_solves_multiple_rhs_columns() {
        let n = 16;
        let (row_ptr, col_idx, values) = laplacian_csr(n);
        // 第一列 [1,0,…,0,1] 的精确解是全 1；第二列仅末项 = n+1，精确解为
        // [1,2,…,n]（tridiagonal Laplacian 的边界行）。两列一起解，验证结果不会互串。
        let mut rhs = vec![0.0; 2 * n];
        rhs[0] = 1.0;
        rhs[n - 1] = 1.0;
        rhs[2 * n - 1] = (n + 1) as f64;
        let mut x = vec![0.0; 2 * n];
        let mut solver =
            AmgSolver::setup(n, &row_ptr, &col_idx, &values, 1, Coarsening::RugeStuben).unwrap();
        let (iters, rel_resid) = solver
            .solve(KrylovMethod::Cg, &rhs, &mut x, 2, 1e-9, 500)
            .unwrap();
        assert!(
            iters > 0 && rel_resid < 1e-9,
            "iters={iters}, rel_resid={rel_resid}"
        );
        for i in 0..n {
            assert!((x[i] - 1.0).abs() < 1e-6, "第一列 x[{i}] = {}", x[i]);
            assert!(
                (x[n + i] - (i + 1) as f64).abs() < 1e-6,
                "第二列 x[{i}] = {}",
                x[n + i]
            );
        }
    }

    #[test]
    fn amg_solver_rejects_dimension_mismatch() {
        let n = 8;
        let (row_ptr, col_idx, values) = laplacian_csr(n);
        let mut solver =
            AmgSolver::setup(n, &row_ptr, &col_idx, &values, 1, Coarsening::RugeStuben).unwrap();

        let mut x = vec![0.0; n];
        assert!(matches!(
            solver.solve(KrylovMethod::Cg, &[1.0; 7], &mut x, 1, 1e-8, 50),
            Err(LinError::Dimension(_))
        ));
        let mut bad_x = vec![0.0; 9];
        assert!(matches!(
            solver.solve(KrylovMethod::Cg, &[1.0; 8], &mut bad_x, 1, 1e-8, 50),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            AmgSolver::setup(n, &row_ptr[..n], &col_idx, &values, 1, Coarsening::None),
            Err(LinError::Dimension(_))
        ));
    }

    fn verify_eigenpairs(a_orig: &[f64], evecs: &[f64], evals: &[f64], n: usize) {
        // algebra_linear::lapack::sym::dsyev stores the k-th eigenvector in row k (slice [k*n..(k+1)*n]).
        for k in 0..n {
            let vk = &evecs[k * n..(k + 1) * n];
            let mut av = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    av[i] += a_orig[i * n + j] * vk[j];
                }
            }
            let max_err = (0..n)
                .map(|i| (av[i] - evals[k] * vk[i]).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err < 1e-11, "mode {k} eigenresidual {max_err:.3e}");
            for m in 0..n {
                let vm = &evecs[m * n..(m + 1) * n];
                let dot: f64 = (0..n).map(|i| vk[i] * vm[i]).sum();
                let expected = if k == m { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-11,
                    "dot(v_{k}, v_{m}) = {dot}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn symmetric_eigen_matches_analytical_2x2_and_3x3() {
        // 2×2: [[2, 1], [1, 2]] -> eigenvalues 1.0, 3.0
        let a2_orig = [2.0, 1.0, 1.0, 2.0];
        let mut a2 = a2_orig;
        let mut w2 = [0.0; 2];
        symmetric_eigen(&mut a2, &mut w2, 2).unwrap();
        assert!((w2[0] - 1.0).abs() < 1e-12, "w2[0] = {}", w2[0]);
        assert!((w2[1] - 3.0).abs() < 1e-12, "w2[1] = {}", w2[1]);
        verify_eigenpairs(&a2_orig, &a2, &w2, 2);

        // 3×3 tridiagonal: [2, -1, 0; -1, 2, -1; 0, -1, 2]
        // analytical eigenvalues: 2 - sqrt(2), 2, 2 + sqrt(2)
        let a3_orig = [2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0];
        let mut a3 = a3_orig;
        let mut w3 = [0.0; 3];
        symmetric_eigen(&mut a3, &mut w3, 3).unwrap();
        let s2 = std::f64::consts::SQRT_2;
        let expect3 = [2.0 - s2, 2.0, 2.0 + s2];
        for k in 0..3 {
            assert!(
                (w3[k] - expect3[k]).abs() < 1e-12,
                "w3[{k}] = {}, expected {}",
                w3[k],
                expect3[k]
            );
        }
        verify_eigenpairs(&a3_orig, &a3, &w3, 3);
    }

    #[test]
    fn symmetric_eigen_rejects_dimension_mismatch() {
        let mut a = [1.0, 0.0, 0.0];
        let mut w = [0.0, 0.0];
        assert!(matches!(
            symmetric_eigen(&mut a, &mut w, 2),
            Err(LinError::Dimension(_))
        ));

        let mut a_ok = [1.0, 0.0, 0.0, 1.0];
        let mut w_bad = [0.0];
        assert!(matches!(
            symmetric_eigen(&mut a_ok, &mut w_bad, 2),
            Err(LinError::Dimension(_))
        ));
    }

    #[test]
    fn sparse_solver_handles_n0_and_rejects_nan_inf() {
        // n = 0
        let mut s0 = SparseSolver::analyze(0, &[0], &[]).unwrap();
        s0.factorize(&[0], &[], &[]).unwrap();
        let mut b0: [f64; 0] = [];
        s0.solve(&mut b0, 1).unwrap();

        // NaN / Inf values rejected cleanly
        let mut s_nan = SparseSolver::analyze(1, &[0, 1], &[0]).unwrap();
        assert!(matches!(
            s_nan.factorize(&[0, 1], &[0], &[f64::NAN]),
            Err(LinError::Sparse(_))
        ));
        assert!(matches!(
            s_nan.factorize(&[0, 1], &[0], &[f64::INFINITY]),
            Err(LinError::Sparse(_))
        ));
    }

    #[test]
    fn symmetric_eigen_handles_n0_and_n1() {
        let mut a0: [f64; 0] = [];
        let mut w0: [f64; 0] = [];
        symmetric_eigen(&mut a0, &mut w0, 0).unwrap();

        let mut a1 = [5.0];
        let mut w1 = [0.0];
        symmetric_eigen(&mut a1, &mut w1, 1).unwrap();
        assert!((w1[0] - 5.0).abs() < 1e-12);
        assert!((a1[0] - 1.0).abs() < 1e-12);
    }
}
