//! **节点块聚合 AMG**（Nodal Block Aggregation AMG）—— **实验性**（默认不启用）。
//!
//! > ⚠️ **评估结论（2026-11-18）**：本实现在教科书级块状 SPD 系统上正确
//! > （Galerkin 恒等式、V-cycle 正定性、一维/块状拉普拉斯收敛均通过测试），
//! > 但在**真实结构刚度矩阵**上不具竞争力：2D/3D 框架网不收敛，桁架网虽收敛
//! > 却比稀疏直接法慢约 30 倍。根因与后续方向见 `PERF.md` §6。
//! > 生产路径请使用直接法，或点式 AMG（`CoarseningKind::RugeStuben` / `SmoothedAggregation`）。
//!
//! ## 为什么需要它
//!
//! 结构刚度矩阵的每个节点带 3 个（2D 框架）或 6 个（3D 框架）耦合紧密的自由度。
//! 通用点式（pointwise）AMG 把这些自由度当作彼此独立的标量未知量做 C/F 分裂或聚合，
//! 插值算子无法表达"同一节点的平移/转动强耦合"这一物理事实。后果（实测）：
//!
//! * 迭代次数随模型规模线性增长：37 → 74 → 136 → 202 次；
//! * 3D 框架上甚至不收敛（>500 次后相对残差仍在 1e-9 附近）。
//!
//! 本模块改为**按节点聚合**：一个聚合单元吸收整个节点（连同其全部 `ndf` 个自由度），
//! 粗层自然保持"平动 + 转动"的块结构 —— 这是弹性力学 AMG 的标准做法
//! （Vaněk–Mandel–Brezina 光滑聚合的块版本）。
//!
//! ## 每层算法
//!
//! 1. **聚合**：由矩阵稀疏模式建立节点邻接图，贪心地把相邻节点并入同一聚合；
//! 2. **试探插值** `P`：分段常数，按自由度分量对齐
//!    （细节点 `n` 的第 `c` 个分量 → 聚合 `a(n)` 的第 `c` 个分量）；
//! 3. **光滑插值** `P̃ = (I − ω D⁻¹ A) P`，`ω = 4/3 / λ_max(D⁻¹A)`（幂法估计）；
//! 4. **Galerkin 粗化** `A_c = P̃ᵀ A P̃`；
//! 5. 递归至粗层自由度 ≤ `coarse_enough` 后改用**稠密 LU**。
//!
//! **V-cycle** 用对称 Gauss–Seidel 作光滑子；外层是共轭梯度（PCG）——
//! 于是预条件算子必须 SPD：`A` 对称正定 + `P̃` 列满秩 ⇒ `A_c` 正定 ✓。

use crate::LinError;

/// 压缩稀疏列矩阵。对**对称**矩阵，CSC 数组同时就是 CSR，行列访问都可用。
#[derive(Debug, Clone)]
pub struct Csc {
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl Csc {
    pub fn new(n: usize, col_ptr: Vec<usize>, row_idx: Vec<usize>, values: Vec<f64>) -> Self {
        Self {
            n,
            col_ptr,
            row_idx,
            values,
        }
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// `y = A x`。
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..self.n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                y[self.row_idx[p]] += self.values[p] * xj;
            }
        }
    }

    pub fn nrows(&self) -> usize {
        self.n
    }

    pub fn ncols(&self) -> usize {
        self.n
    }

    /// 对角线。
    pub fn diagonal(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.n];
        for j in 0..self.n {
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                if self.row_idx[p] == j {
                    d[j] = self.values[p];
                }
            }
        }
        d
    }
}

/// 小型稠密 LU（部分选主元），仅用于最粗层。
#[derive(Debug, Clone)]
struct DenseLu {
    n: usize,
    lu: Vec<f64>,
    perm: Vec<usize>,
}

impl DenseLu {
    fn new(a: &[f64], n: usize) -> Result<Self, LinError> {
        let mut lu = a.to_vec();
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut piv = k;
            let mut best = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > best {
                    best = v;
                    piv = i;
                }
            }
            if best < 1e-300 {
                return Err(LinError::Dense("block-AMG: 最粗层矩阵奇异".into()));
            }
            if piv != k {
                for j in 0..n {
                    lu.swap(k * n + j, piv * n + j);
                }
                perm.swap(k, piv);
            }
            let akk = lu[k * n + k];
            for i in (k + 1)..n {
                let f = lu[i * n + k] / akk;
                lu[i * n + k] = f;
                if f != 0.0 {
                    for j in (k + 1)..n {
                        lu[i * n + j] -= f * lu[k * n + j];
                    }
                }
            }
        }
        Ok(Self { n, lu, perm })
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x = vec![0.0; n];
        for i in 0..n {
            x[i] = b[self.perm[i]];
        }
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in (i + 1)..n {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s / self.lu[i * n + i];
        }
        x
    }
}

/// 节点块聚合 AMG 的配置。
#[derive(Debug, Clone, Copy)]
pub struct BlockAmgParams {
    /// 每个聚合吸收的节点数上限
    pub nodes_per_aggregate: usize,
    /// 粗化到不超过该自由度规模时改用稠密解
    pub coarse_enough: usize,
    /// 最大层数（含最细与最粗）
    pub max_levels: usize,
    /// 每次 V-cycle 的前 / 后光滑遍数
    pub smoothing_sweeps: usize,
    /// 光滑插值的截断阈值：相对列最大值小于该比例的项被丢弃。
    /// 结构矩阵的光滑插值若完全不截断，粗层会迅速稠密化（实测算子复杂度 4.8），
    /// V-cycle 反而比细层更贵。
    pub truncation: f64,
}

impl Default for BlockAmgParams {
    fn default() -> Self {
        Self {
            nodes_per_aggregate: 4,
            coarse_enough: 64,
            max_levels: 12,
            smoothing_sweeps: 2,
            truncation: 0.1,
        }
    }
}

/// 单层规模信息（诊断用）。
#[derive(Debug, Clone, Copy)]
pub struct LevelInfo {
    pub dofs: usize,
    pub nnz: usize,
    pub aggregates: usize,
}

/// 插值算子（**非对称**）。
///
/// 同时保存 CSR（行=fine、列=coarse，用于限制/延拓）与 CSC（列=coarse、行=fine，
/// 用于 Galerkin 乘积）—— 两者不能由对方互推，必须都建。
#[derive(Debug, Clone)]
struct Prolongator {
    n_fine: usize,
    n_coarse: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    vals_csr: Vec<f64>,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    vals_csc: Vec<f64>,
}

#[derive(Debug, Clone)]
struct Level {
    a: Csc,
    /// 插值算子；最粗层为 `None`
    prolong: Option<Prolongator>,
    /// 最粗层的稠密 LU
    dense_lu: Option<DenseLu>,
}

/// 节点块聚合 AMG。
pub struct NodalBlockAmg {
    levels: Vec<Level>,
    params: BlockAmgParams,
    ndf: usize,
    info: Vec<LevelInfo>,
}

impl NodalBlockAmg {
    /// 建立层级结构。
    ///
    /// * `n` —— 细层未知量个数（必须是 `ndf` 的整数倍）
    /// * `col_ptr` / `row_idx` / `values` —— 细层矩阵 CSC（要求对称）
    /// * `ndf` —— 每节点自由度数（2D 框架 3、3D 框架 6、2D 桁架 2）
    pub fn build(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        ndf: usize,
        params: BlockAmgParams,
    ) -> Result<Self, LinError> {
        if n == 0 || ndf == 0 || n % ndf != 0 {
            return Err(LinError::Dimension(format!(
                "block-AMG: n={n} 必须是 ndf={ndf} 的整数倍"
            )));
        }
        let mut levels: Vec<Level> = Vec::new();
        let mut info: Vec<LevelInfo> = Vec::new();
        let mut a = Csc::new(n, col_ptr.to_vec(), row_idx.to_vec(), values.to_vec());

        loop {
            let diag_inv: Vec<f64> = Csc::diagonal(&a)
                .into_iter()
                .map(|d| if d.abs() > 1e-300 { 1.0 / d } else { 0.0 })
                .collect();
            let n_nodes = a.n / ndf;
            let last = a.n <= params.coarse_enough || levels.len() + 1 >= params.max_levels;

            // 聚合（最粗层不需要）
            let (agg_of_node, n_agg) = if last {
                (Vec::new(), 0)
            } else {
                let adj = node_adjacency(&a, ndf);
                aggregate(n_nodes, &adj, params.nodes_per_aggregate)
            };

            if last || n_agg >= n_nodes || n_agg == 0 {
                let dense = DenseLu::new(&dense_of(&a), a.n)?;
                info.push(LevelInfo {
                    dofs: a.n,
                    nnz: a.nnz(),
                    aggregates: n_nodes,
                });
                levels.push(Level {
                    a,
                    prolong: None,
                    dense_lu: Some(dense),
                });
                break;
            }

            let n_coarse = n_agg * ndf;
            let omega = smooth_omega(&a, &diag_inv);
            let prolong = built_prolongator(
                &a,
                &diag_inv,
                &agg_of_node,
                ndf,
                n_agg,
                omega,
                params.truncation,
            );
            let ac = galerkin(&a, &prolong, n_coarse);

            info.push(LevelInfo {
                dofs: a.n,
                nnz: a.nnz(),
                aggregates: n_agg,
            });
            levels.push(Level {
                a,
                prolong: Some(prolong),
                dense_lu: None,
            });
            a = ac;
        }

        Ok(Self {
            levels,
            params,
            ndf,
            info,
        })
    }

    /// 各层规模。
    pub fn levels(&self) -> &[LevelInfo] {
        &self.info
    }

    /// 每节点自由度数。
    pub fn ndf(&self) -> usize {
        self.ndf
    }

    /// 细层未知量个数。
    pub fn n(&self) -> usize {
        self.levels[0].a.n
    }

    /// 一次 V-cycle 预条件作用：`x ≈ A⁻¹ b`（`x` 视为零初值）。
    pub fn apply(&self, b: &[f64], x: &mut [f64]) -> Result<(), LinError> {
        if b.len() != self.n() || x.len() != self.n() {
            return Err(LinError::Dimension("block-AMG: 向量长度不符".into()));
        }
        x.fill(0.0);
        vcycle(&self.levels, &self.params, 0, b, x);
        Ok(())
    }

    /// PCG 求解 `A X = B`（`B` / `X` 按列主序存放，`X` 的列初值会被清零）。
    ///
    /// 各矩阵列长度均为 `n × nrhs`；单列就是 `nrhs = 1`。逐列求解，返回
    /// `(最大迭代次数, 最大相对残差)`。没有单独的单列 RHS 签名。
    pub fn solve_pcg(
        &self,
        b: &[f64],
        x: &mut [f64],
        nrhs: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(usize, f64), LinError> {
        let expected = self.n().checked_mul(nrhs).ok_or_else(|| {
            LinError::Dimension(format!(
                "block-AMG: 右端项行列规模溢出：n = {} × nrhs = {nrhs}",
                self.n()
            ))
        })?;
        if b.len() != expected || x.len() != expected {
            return Err(LinError::Dimension(format!(
                "block-AMG: 右端项长度不符（期望 n × nrhs = {} × {nrhs} = {expected}，实际 b={} / x={}）",
                self.n(),
                b.len(),
                x.len()
            )));
        }
        if nrhs == 0 {
            return Ok((0, 0.0));
        }
        let n = self.n();
        let mut max_iters = 0usize;
        let mut max_resid = 0.0f64;
        for j in 0..nrhs {
            let start = j * n;
            let (iters, resid) = self.solve_pcg_column(
                &b[start..start + n],
                &mut x[start..start + n],
                tolerance,
                max_iterations,
            )?;
            if iters > max_iters {
                max_iters = iters;
            }
            if !resid.is_finite() || (max_resid.is_finite() && resid > max_resid) {
                max_resid = resid;
            }
        }
        Ok((max_iters, max_resid))
    }

    /// 单列 PCG 主体；`solve_pcg` 按列调用。
    fn solve_pcg_column(
        &self,
        b: &[f64],
        x: &mut [f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(usize, f64), LinError> {
        let n = b.len();
        x.fill(0.0);
        let mut r = b.to_vec();
        let mut z = vec![0.0; n];
        let mut p = vec![0.0; n];
        let mut ap = vec![0.0; n];
        let b_norm = dot(b, b).sqrt();
        if b_norm == 0.0 {
            return Ok((0, 0.0));
        }

        self.apply(&r, &mut z)?;
        p.copy_from_slice(&z);
        let mut rz = dot(&r, &z);

        for k in 0..max_iterations {
            self.levels[0].a.matvec(&p, &mut ap);
            let pap = dot(&p, &ap);
            if !pap.is_finite() || pap <= 0.0 {
                return Err(LinError::Dense(
                    "block-AMG: 搜索方向非正定曲率（矩阵可能非 SPD）".into(),
                ));
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let r_norm = dot(&r, &r).sqrt();
            if r_norm / b_norm < tolerance {
                return Ok((k + 1, r_norm / b_norm));
            }
            self.apply(&r, &mut z)?;
            let rz_new = dot(&r, &z);
            if !rz_new.is_finite() || rz_new <= 0.0 {
                return Err(LinError::Dense(
                    "block-AMG: 预条件残差非正（预条件算子非 SPD）".into(),
                ));
            }
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        Ok((max_iterations, dot(&r, &r).sqrt() / b_norm))
    }
}

// ---------------------------------------------------------------------------
// 内部函数
// ---------------------------------------------------------------------------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn dense_of(a: &Csc) -> Vec<f64> {
    let n = a.n;
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            m[a.row_idx[p] * n + j] = a.values[p];
        }
    }
    m
}

/// 递归 V-cycle。
fn vcycle(levels: &[Level], params: &BlockAmgParams, level: usize, b: &[f64], x: &mut [f64]) {
    let lv = &levels[level];
    if let Some(lu) = &lv.dense_lu {
        let sol = lu.solve(b);
        x.copy_from_slice(&sol);
        return;
    }
    // 前光滑
    for _ in 0..params.smoothing_sweeps {
        gauss_seidel(&lv.a, x, b, true);
    }
    // 残差
    let mut ax = vec![0.0; b.len()];
    lv.a.matvec(x, &mut ax);
    let r: Vec<f64> = b.iter().zip(ax.iter()).map(|(b, a)| b - a).collect();

    let p = lv.prolong.as_ref().expect("非最粗层必有插值算子");
    // 限制：r_c = Pᵀ r（CSR：逐细行散加到粗列）
    let mut r_coarse = vec![0.0; p.n_coarse];
    for j in 0..p.n_fine {
        let rj = r[j];
        if rj == 0.0 {
            continue;
        }
        for q in p.row_ptr[j]..p.row_ptr[j + 1] {
            r_coarse[p.col_idx[q]] += p.vals_csr[q] * rj;
        }
    }
    // 粗层求解
    let mut e_coarse = vec![0.0; p.n_coarse];
    vcycle(levels, params, level + 1, &r_coarse, &mut e_coarse);
    // 延拓：x += P e_c
    for j in 0..p.n_fine {
        let mut s = 0.0;
        for q in p.row_ptr[j]..p.row_ptr[j + 1] {
            s += p.vals_csr[q] * e_coarse[p.col_idx[q]];
        }
        x[j] += s;
    }
    // 后光滑
    for _ in 0..params.smoothing_sweeps {
        gauss_seidel(&lv.a, x, b, false);
    }
}

/// 对称 Gauss–Seidel 一遍（`forward = false` 时反向扫）。
fn gauss_seidel(a: &Csc, x: &mut [f64], b: &[f64], forward: bool) {
    let n = a.n;
    let mut idx: Vec<usize> = (0..n).collect();
    if !forward {
        idx.reverse();
    }
    for i in idx {
        let mut s = b[i];
        let mut diag = 0.0;
        // 对称矩阵：第 i 列即第 i 行
        for p in a.col_ptr[i]..a.col_ptr[i + 1] {
            let j = a.row_idx[p];
            if j == i {
                diag = a.values[p];
            } else {
                s -= a.values[p] * x[j];
            }
        }
        if diag.abs() > 1e-300 {
            x[i] = s / diag;
        }
    }
}

/// 由稀疏模式建立节点邻接图（去重）。
fn node_adjacency(a: &Csc, ndf: usize) -> Vec<Vec<usize>> {
    let n_nodes = a.n / ndf;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut mark = vec![usize::MAX; n_nodes];
    for j in 0..a.n {
        let nj = j / ndf;
        for &row in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
            let ni = row / ndf;
            if ni != nj && mark[ni] != nj {
                mark[ni] = nj;
                adj[nj].push(ni);
            }
        }
    }
    adj
}

/// 聚合：从种子节点做 **BFS 生长**，得到紧凑的聚合块。
///
/// 早期实现是"星形"聚合（只吸收种子节点的直接邻居），在二维/三维网格上
/// 得到的聚合不紧凑，插值质量差、粗层迅速稠密化。BFS 生长是标准做法。
fn aggregate(n_nodes: usize, adj: &[Vec<usize>], target: usize) -> (Vec<usize>, usize) {
    let mut agg = vec![usize::MAX; n_nodes];
    let mut n_agg = 0;
    let target = target.max(1);
    for seed in 0..n_nodes {
        if agg[seed] != usize::MAX {
            continue;
        }
        let a = n_agg;
        n_agg += 1;
        agg[seed] = a;
        let mut count = 1;
        let mut frontier: Vec<usize> = vec![seed];
        while count < target && !frontier.is_empty() {
            let mut next: Vec<usize> = Vec::new();
            'outer: for &f in &frontier {
                for &j in &adj[f] {
                    if count >= target {
                        break 'outer;
                    }
                    if agg[j] == usize::MAX {
                        agg[j] = a;
                        count += 1;
                        next.push(j);
                    }
                }
            }
            frontier = next;
        }
    }
    (agg, n_agg)
}

/// 幂法估计 `λ_max(D⁻¹A)`，返回光滑参数 `ω = 4/3 / λ`。
fn smooth_omega(a: &Csc, diag_inv: &[f64]) -> f64 {
    let n = a.n;
    let mut v = vec![1.0 / (n as f64).sqrt(); n];
    let mut w = vec![0.0; n];
    let mut lam = 1.0;
    for _ in 0..12 {
        a.matvec(&v, &mut w);
        for i in 0..n {
            w[i] *= diag_inv[i];
        }
        lam = dot(&w, &v);
        let norm = dot(&w, &w).sqrt();
        if norm == 0.0 {
            return 0.0;
        }
        for wi in &mut w {
            *wi /= norm;
        }
        v.copy_from_slice(&w);
    }
    let lam = lam.abs().max(1e-12);
    (4.0 / 3.0) / lam
}

/// 试探插值（分段常数、按分量对齐）+ 光滑：`P̃ = (I − ω D⁻¹A) P`。
///
/// 关键：**每个粗自由度（聚合 a 的第 c 个分量）对应聚合内全部节点的第 c 个分量**，
/// 必须按"聚合 → 列"组织写入，否则同一列会被写多次、CSC 结构破坏。
fn built_prolongator(
    a: &Csc,
    diag_inv: &[f64],
    agg_of_node: &[usize],
    ndf: usize,
    n_agg: usize,
    omega: f64,
    omega_trunc: f64,
) -> Prolongator {
    let n = a.n;
    let n_nodes = n / ndf;
    let n_coarse = n_agg * ndf;
    let mut agg_nodes: Vec<Vec<usize>> = vec![Vec::new(); n_agg];
    for node in 0..n_nodes {
        agg_nodes[agg_of_node[node]].push(node);
    }

    let mut acc = vec![0.0f64; n];
    let mut mark = vec![usize::MAX; n];
    let mut col_ptr = vec![0usize; n_coarse + 1];
    let mut row_idx: Vec<usize> = Vec::new();
    let mut vals_csc: Vec<f64> = Vec::new();
    let mut col_rows: Vec<usize> = Vec::new();

    for (ag, nodes) in agg_nodes.iter().enumerate() {
        for c in 0..ndf {
            let coarse = ag * ndf + c;
            col_rows.clear();
            for &node in nodes {
                let fine = node * ndf + c;
                if mark[fine] != coarse {
                    mark[fine] = coarse;
                    col_rows.push(fine);
                    acc[fine] = 0.0;
                }
                acc[fine] += 1.0;
                for p in a.col_ptr[fine]..a.col_ptr[fine + 1] {
                    let r = a.row_idx[p];
                    if mark[r] != coarse {
                        mark[r] = coarse;
                        col_rows.push(r);
                        acc[r] = 0.0;
                    }
                    acc[r] += -omega * a.values[p] * diag_inv[r];
                }
            }
            col_rows.sort_unstable();
            // 截断：相对列最大值过小的项丢弃（控制粗层复杂度）
            let cmax = col_rows
                .iter()
                .map(|&r| acc[r].abs())
                .fold(0.0f64, f64::max);
            let thresh = (cmax * omega_trunc).max(1e-14);
            for &r in &col_rows {
                if acc[r].abs() > thresh {
                    row_idx.push(r);
                    vals_csc.push(acc[r]);
                }
                acc[r] = 0.0;
            }
            col_ptr[coarse + 1] = row_idx.len();
        }
    }

    // 由 CSC 建 CSR
    let nnz = row_idx.len();
    let mut row_ptr = vec![0usize; n + 1];
    for &r in &row_idx {
        row_ptr[r + 1] += 1;
    }
    for i in 0..n {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut next = row_ptr.clone();
    let mut col_idx = vec![0usize; nnz];
    let mut vals_csr = vec![0.0f64; nnz];
    for c in 0..n_coarse {
        for q in col_ptr[c]..col_ptr[c + 1] {
            let r = row_idx[q];
            let pos = next[r];
            col_idx[pos] = c;
            vals_csr[pos] = vals_csc[q];
            next[r] += 1;
        }
    }

    Prolongator {
        n_fine: n,
        n_coarse,
        row_ptr,
        col_idx,
        vals_csr,
        col_ptr,
        row_idx,
        vals_csc,
    }
}

/// Galerkin 粗化：`A_c = Pᵀ A P`。
fn galerkin(a: &Csc, p: &Prolongator, n_coarse: usize) -> Csc {
    let n = a.n;
    let mut col_ptr = vec![0usize; n_coarse + 1];
    let mut row_idx: Vec<usize> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    let mut ap = vec![0.0f64; n];
    let mut touched_ap: Vec<usize> = Vec::new();
    let mut acc = vec![0.0f64; n_coarse];
    let mut touched: Vec<usize> = Vec::new();

    for c in 0..n_coarse {
        // AP 的第 c 列：用 P 的 CSC
        touched_ap.clear();
        for q in p.col_ptr[c]..p.col_ptr[c + 1] {
            let k = p.row_idx[q];
            let pk = p.vals_csc[q];
            if pk == 0.0 {
                continue;
            }
            for p2 in a.col_ptr[k]..a.col_ptr[k + 1] {
                let r = a.row_idx[p2];
                if ap[r] == 0.0 {
                    touched_ap.push(r);
                }
                ap[r] += a.values[p2] * pk;
            }
        }
        // Pᵀ · (AP 的第 c 列)：用 P 的 CSR
        touched.clear();
        for &r in &touched_ap {
            let ar = ap[r];
            if ar == 0.0 {
                continue;
            }
            for q in p.row_ptr[r]..p.row_ptr[r + 1] {
                let ci = p.col_idx[q];
                if acc[ci] == 0.0 {
                    touched.push(ci);
                }
                acc[ci] += p.vals_csr[q] * ar;
            }
        }
        touched.sort_unstable();
        for &ci in &touched {
            if acc[ci].abs() > 1e-14 {
                row_idx.push(ci);
                values.push(acc[ci]);
            }
            acc[ci] = 0.0;
        }
        for &r in &touched_ap {
            ap[r] = 0.0;
        }
        col_ptr[c + 1] = row_idx.len();
    }
    Csc::new(n_coarse, col_ptr, row_idx, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一维 Laplacian（三对角）作为最简 SPD 测试矩阵。
    fn laplacian(n: usize) -> Csc {
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        for j in 0..n {
            if j > 0 {
                row_idx.push(j - 1);
                values.push(-1.0);
            }
            row_idx.push(j);
            // 标准 1D Dirichlet 拉普拉斯：边界对角元取 2.0（取 1.0 会奇异）
            values.push(2.0);
            if j + 1 < n {
                row_idx.push(j + 1);
                values.push(-1.0);
            }
            col_ptr[j + 1] = row_idx.len();
        }
        Csc::new(n, col_ptr, row_idx, values)
    }

    /// 块状拉普拉斯（每节点 ndf 个自由度，链式连接）
    fn block_laplacian(n_nodes: usize, ndf: usize) -> Csc {
        let n = n_nodes * ndf;
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        for node in 0..n_nodes {
            for c in 0..ndf {
                let j = node * ndf + c;
                // 对角
                row_idx.push(j);
                values.push(4.0);
                // 与自身节点的其他分量耦合
                for c2 in 0..ndf {
                    if c2 != c {
                        row_idx.push(node * ndf + c2);
                        values.push(-1.0);
                    }
                }
                // 与前后节点同分量耦合
                if node > 0 {
                    row_idx.push((node - 1) * ndf + c);
                    values.push(-1.0);
                }
                if node + 1 < n_nodes {
                    row_idx.push((node + 1) * ndf + c);
                    values.push(-1.0);
                }
                // 列内按行号排序（CSC 要求）
                let start = if j == 0 { 0 } else { col_ptr[j] };
                let mut pairs: Vec<(usize, f64)> = (start..values.len())
                    .map(|k| (row_idx[k], values[k]))
                    .collect();
                pairs.sort_by_key(|(r, _)| *r);
                let merged: Vec<(usize, f64)> = {
                    let mut out: Vec<(usize, f64)> = Vec::new();
                    for (r, v) in pairs {
                        if let Some(last) = out.last_mut() {
                            if last.0 == r {
                                last.1 += v;
                                continue;
                            }
                        }
                        out.push((r, v));
                    }
                    out
                };
                row_idx.truncate(start);
                values.truncate(start);
                for (r, v) in merged {
                    row_idx.push(r);
                    values.push(v);
                }
                col_ptr[j + 1] = row_idx.len();
            }
        }
        Csc::new(n, col_ptr, row_idx, values)
    }

    /// **Galerkin 恒等式**：`A_c y` 必须等于 `Pᵀ A (P y)`。
    #[test]
    fn galerkin_matches_definition() {
        let (n_nodes, ndf) = (120usize, 2usize);
        let a = block_laplacian(n_nodes, ndf);
        let amg = NodalBlockAmg::build(
            a.n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            ndf,
            BlockAmgParams::default(),
        )
        .unwrap();
        let p = amg.levels[0].prolong.as_ref().expect("应有插值");
        let ac = &amg.levels[1].a;
        let y: Vec<f64> = (0..p.n_coarse)
            .map(|i| ((i * 7 + 3) % 11) as f64 - 5.0)
            .collect();

        // z = P y
        let mut z = vec![0.0; p.n_fine];
        for r in 0..p.n_fine {
            for q in p.row_ptr[r]..p.row_ptr[r + 1] {
                z[r] += p.vals_csr[q] * y[p.col_idx[q]];
            }
        }
        // w = A z ; u = Pᵀ w
        let mut w = vec![0.0; p.n_fine];
        a.matvec(&z, &mut w);
        let mut u = vec![0.0; p.n_coarse];
        for r in 0..p.n_fine {
            for q in p.row_ptr[r]..p.row_ptr[r + 1] {
                u[p.col_idx[q]] += p.vals_csr[q] * w[r];
            }
        }
        // v = A_c y
        let mut v = vec![0.0; p.n_coarse];
        ac.matvec(&y, &mut v);
        for i in 0..p.n_coarse {
            assert!(
                (u[i] - v[i]).abs() <= 1e-8 * (1.0 + u[i].abs()),
                "Galerkin 不符：第 {i} 项 PᵀAP = {:.6e}，A_c = {:.6e}",
                u[i],
                v[i]
            );
        }
    }

    /// V-cycle 必须是"有效预条件"：对随机 b，`⟨M⁻¹b, b⟩ > 0` 且一次作用显著降低误差。
    #[test]
    fn vcycle_is_a_valid_preconditioner() {
        let (n_nodes, ndf) = (60usize, 2usize);
        let a = block_laplacian(n_nodes, ndf);
        let n = a.n;
        let amg = NodalBlockAmg::build(
            n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            ndf,
            BlockAmgParams::default(),
        )
        .unwrap();
        // 精确解取随机向量，右端 b = A x*
        let xs: Vec<f64> = (0..n).map(|i| ((i * 13 + 5) % 17) as f64 - 8.0).collect();
        let mut b = vec![0.0; n];
        a.matvec(&xs, &mut b);
        let mut x = vec![0.0; n];
        amg.apply(&b, &mut x).unwrap();
        let inner = dot(&x, &b);
        assert!(inner > 0.0, "V-cycle 非正定：⟨M⁻¹b, b⟩ = {inner:.3e}");
        // 误差应显著下降（单次 V-cycle 至少降到 1/3）
        let e0 = dot(&b, &b).sqrt();
        let mut err = vec![0.0; n];
        for i in 0..n {
            err[i] = x[i] - xs[i];
        }
        // 用余量 ‖b − A x‖ 判断
        let mut ax = vec![0.0; n];
        a.matvec(&x, &mut ax);
        let r: Vec<f64> = (0..n).map(|i| b[i] - ax[i]).collect();
        let rel = dot(&r, &r).sqrt() / e0;
        assert!(rel < 1.0 / 3.0, "单次 V-cycle 余量只降到 {rel:.3e}");
    }

    /// 层级必须逐层变粗。
    #[test]
    fn hierarchy_coarsens() {
        let n = 128;
        let a = laplacian(n);
        let amg = NodalBlockAmg::build(
            n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            1,
            BlockAmgParams::default(),
        )
        .unwrap();
        let levels = amg.levels();
        assert!(levels.len() >= 2, "应至少两层");
        for w in levels.windows(2) {
            assert!(
                w[1].dofs < w[0].dofs,
                "粗层规模应严格小于细层: {} -> {}",
                w[0].dofs,
                w[1].dofs
            );
        }
        assert!(
            levels.last().unwrap().dofs < levels[0].dofs,
            "最粗层应小于最细层: {} vs {}",
            levels.last().unwrap().dofs,
            levels[0].dofs
        );
        assert!(levels.last().unwrap().dofs <= BlockAmgParams::default().coarse_enough);
    }

    /// PCG 必须收敛到与直接解一致（1D Laplacian 的解析解：x = 1 对应 b = [1,0,...,0,1]）
    #[test]
    fn solves_1d_laplacian() {
        let n = 200;
        let a = laplacian(n);
        let mut b = vec![0.0; n];
        b[0] = 1.0;
        b[n - 1] = 1.0;
        let amg = NodalBlockAmg::build(
            n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            1,
            BlockAmgParams::default(),
        )
        .unwrap();
        let mut x = vec![0.0; n];
        let (iters, resid) = amg.solve_pcg(&b, &mut x, 1, 1e-10, 500).unwrap();
        assert!(resid < 1e-10, "相对残差 {resid:.3e}，迭代 {iters}");
        // 验证 A x = b
        let mut ax = vec![0.0; n];
        a.matvec(&x, &mut ax);
        for i in 0..n {
            assert!(
                (ax[i] - b[i]).abs() < 1e-8,
                "第 {i} 行残差 {}",
                ax[i] - b[i]
            );
        }
    }

    #[test]
    fn solve_pcg_solves_multiple_rhs_columns() {
        let n = 20;
        let a = laplacian(n);
        // 与 solves_1d_laplacian 同一组精确解：第一列全 1，第二列 [1,2,…,n]。
        let mut b = vec![0.0; 2 * n];
        b[0] = 1.0;
        b[n - 1] = 1.0;
        b[2 * n - 1] = (n + 1) as f64;
        let amg = NodalBlockAmg::build(
            n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            1,
            BlockAmgParams::default(),
        )
        .unwrap();
        let mut x = vec![0.0; 2 * n];
        let (iters, resid) = amg.solve_pcg(&b, &mut x, 2, 1e-10, 500).unwrap();
        assert!(resid < 1e-10, "相对残差 {resid:.3e}，迭代 {iters}");
        for i in 0..n {
            assert!((x[i] - 1.0).abs() < 1e-8, "第一列 x[{i}] = {}", x[i]);
            assert!(
                (x[n + i] - (i + 1) as f64).abs() < 1e-7,
                "第二列 x[{i}] = {}",
                x[n + i]
            );
        }
    }

    #[test]
    fn rejects_dimension_mismatches_and_handles_edge_cases() {
        let a = block_laplacian(4, 2); // n = 8

        // n = 0, ndf = 0, n % ndf != 0
        assert!(matches!(
            NodalBlockAmg::build(0, &[0], &[], &[], 2, BlockAmgParams::default()),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            NodalBlockAmg::build(
                a.n,
                &a.col_ptr,
                &a.row_idx,
                &a.values,
                0,
                BlockAmgParams::default()
            ),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            NodalBlockAmg::build(
                a.n,
                &a.col_ptr,
                &a.row_idx,
                &a.values,
                3,
                BlockAmgParams::default()
            ),
            Err(LinError::Dimension(_))
        ));

        let amg = NodalBlockAmg::build(
            a.n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            2,
            BlockAmgParams::default(),
        )
        .unwrap();
        assert_eq!(amg.n(), 8);
        assert_eq!(amg.ndf(), 2);

        // apply / solve_pcg vector length mismatches
        let mut x_bad = vec![0.0; 7];
        assert!(matches!(
            amg.apply(&[1.0; 8], &mut x_bad),
            Err(LinError::Dimension(_))
        ));
        let mut x_ok = vec![0.0; 8];
        assert!(matches!(
            amg.apply(&[1.0; 7], &mut x_ok),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            amg.solve_pcg(&[1.0; 7], &mut x_ok, 1, 1e-8, 10),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            amg.solve_pcg(&[1.0; 8], &mut x_bad, 1, 1e-8, 10),
            Err(LinError::Dimension(_))
        ));

        // Zero RHS returns (0, 0.0) and zero solution
        let mut x_zero = vec![123.0; 8];
        let (iters_zero, resid_zero) = amg.solve_pcg(&[0.0; 8], &mut x_zero, 1, 1e-10, 50).unwrap();
        assert_eq!(iters_zero, 0);
        assert_eq!(resid_zero, 0.0);
        assert!(x_zero.iter().all(|&v| v == 0.0));

        // Singular coarsest matrix rejected
        assert!(matches!(
            NodalBlockAmg::build(
                2,
                &[0, 2, 4],
                &[0, 1, 0, 1],
                &[1.0, 1.0, 1.0, 1.0],
                1,
                BlockAmgParams::default()
            ),
            Err(LinError::Dense(_))
        ));
    }

    #[test]
    fn non_convergence_returns_iters_and_residual() {
        let n = 128;
        let a = laplacian(n);
        let amg = NodalBlockAmg::build(
            n,
            &a.col_ptr,
            &a.row_idx,
            &a.values,
            1,
            BlockAmgParams::default(),
        )
        .unwrap();
        let b: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        let mut x = vec![0.0; n];
        let (iters, rel_resid) = amg.solve_pcg(&b, &mut x, 1, 1e-15, 1).unwrap();
        assert_eq!(iters, 1);
        assert!(rel_resid >= 1e-15 && rel_resid.is_finite());
    }
}
