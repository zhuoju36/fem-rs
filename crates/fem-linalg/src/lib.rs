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
pub mod ordering;

pub use blockamg::{BlockAmgParams, LevelInfo as BlockLevelInfo, NodalBlockAmg};

use algebra_linear::lapack::sym::dsyev;
use algebra_linear::sparse::amgcl::{
    amg_setup, krylov_solve, Amg, AmgParams, SolverParams,
};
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
/// ```ignore
/// let mut solver = SparseSolver::analyze(n, &col_ptr, &row_idx)?;
/// loop {
///     solver.factorize(&col_ptr, &row_idx, &values)?; // 每个 Newton 迭代 / 载荷步
///     solver.solve(&mut rhs)?;                        // 原地求解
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

    /// 求解 `A x = b`（`b` 原地被 `x` 覆盖）。
    pub fn solve(&self, b: &mut [f64]) -> Result<()> {
        if b.len() != self.n {
            return Err(LinError::Dimension(format!(
                "rhs length {} != n = {}",
                b.len(),
                self.n
            )));
        }
        self.lu.solve(b).map_err(|e| LinError::Sparse(format!("{e:?}")))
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
/// ```ignore
/// let mut solver = AmgSolver::setup(n, &row_ptr, &col_idx, &values, 1)?;
/// let (iters, residual) = solver.solve(KrylovMethod::Cg, &rhs, &mut x, 1e-8, 500)?;
/// ```
pub struct AmgSolver {
    amg: Amg,
    n: usize,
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
        let mut params = AmgParams::default();
        params.preconditioner_cycles = cycles.max(1);
        params.coarsening = match coarsening {
            Coarsening::RugeStuben => {
                algebra_linear::sparse::amgcl::Coarsening::RugeStuben(Default::default())
            }
            Coarsening::SmoothedAggregation => {
                algebra_linear::sparse::amgcl::Coarsening::SmoothedAggregation(Default::default())
            }
            Coarsening::Aggregation => {
                algebra_linear::sparse::amgcl::Coarsening::Aggregation(Default::default())
            }
            Coarsening::None => unreachable!("None 在上面已提前返回"),
        };
        let amg = amg_setup(row_ptr, col_idx, values, Some(params))
            .map_err(|e| LinError::Dense(format!("{e:?}")))?;
        Ok(Self { amg, n })
    }

    /// 求解 `A x = rhs`（`x` 原地被覆盖）。
    ///
    /// 返回 `(迭代次数, 达到的相对残差)`。
    pub fn solve(
        &mut self,
        method: KrylovMethod,
        rhs: &[f64],
        x: &mut [f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(usize, f64)> {
        if rhs.len() != self.n || x.len() != self.n {
            return Err(LinError::Dimension(format!(
                "AMG: rhs {} / x {} 与矩阵阶数 {} 不符",
                rhs.len(),
                x.len(),
                self.n
            )));
        }
        let params = SolverParams {
            max_iterations,
            tolerance,
            ..Default::default()
        };
        let report = krylov_solve(method, &mut self.amg, rhs, x, params)
            .map_err(|e| LinError::Dense(format!("{e:?}")))?;
        Ok((report.iterations, report.relative_residual))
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
        solver.solve(&mut rhs).unwrap();

        assert!((rhs[0] - 0.8).abs() < 1e-12, "x0 = {}", rhs[0]);
        assert!((rhs[1] - 1.4).abs() < 1e-12, "x1 = {}", rhs[1]);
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
            solver.solve(&mut rhs).unwrap();
            assert!((rhs[0] - 0.8).abs() < 1e-10, "x0 = {}", rhs[0]);
            assert!((rhs[1] - 1.4).abs() < 1e-10, "x1 = {}", rhs[1]);
        }
    }
}
