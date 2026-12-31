//! **对称稀疏 LDL^T 分解**（上视法，up-looking）。
//!
//! 刚度矩阵是对称的，用 `LDL^T` 而不是通用 `LU` 可以做到：
//!
//! * **存储减半**：只需矩阵的下三角（对称存储）；
//! * **分解运算量约减半**：只消去一半的项；
//! * 数值上更稳（无主元交换，SPD 矩阵无需 pivot）。
//!
//! ## 算法
//!
//! 采用 Davis《Direct Methods for Sparse Linear Systems》Algorithm 4.2 的**上视法**：
//!
//! 1. 由下三角模式计算**消去树**（elimination tree）；
//! 2. 对每一行 `j`，用 `ereach` 沿消去树求出 `L` 第 `j` 行的非零模式；
//! 3. 数值：`x = A(:,j)`，按模式升序消去，得到 `L(j,i)` 与 `d(j)`。
//!
//! 由于 `L` 按行存储（每行列索引升序），上视法可以在一次扫描中完成分解，
//! 无需显式的列计数（避免了一整套符号分析的易错点）。
//!
//! ## 约定
//!
//! 输入为 `n × n` 对称矩阵的**下三角 CSC**（`row >= col`），分解前按给定置换
//! 重排为 `A_p = P A Pᵀ`；求解时自动完成 `x = Pᵀ y` 的回代。

use crate::LinError;

/// 对称稀疏 LDL^T 分解。
pub struct Ldlt {
    n: usize,
    /// 排序：`perm[new] = old`
    perm: Vec<usize>,
    /// 逆排序：`iperm[old] = new`
    iperm: Vec<usize>,
    /// L 的**列**结构：`cols[k] = [(行号, 值)]`，行号升序且 `> k`（单位下三角）。
    /// 注：曾尝试改为连续数组（列计数 + 平铺存储）以改善常数因子，
    /// 但引入了未定位的数值 bug，已回退；超节点化留作后续工作。
    cols: Vec<Vec<(usize, f64)>>,
    /// 对角因子 D
    d: Vec<f64>,
}

impl Ldlt {
    /// 分解。
    ///
    /// * `col_ptr` / `row_idx` / `values` —— **下三角** CSC（允许含上三角项，会被忽略）
    /// * `perm` —— 置换（`perm[new] = old`）；传 `None` 时用自然顺序
    pub fn factorize(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
        perm: Option<&[usize]>,
    ) -> Result<Self, LinError> {
        if n == 0 || col_ptr.len() != n + 1 || row_idx.len() != values.len() {
            return Err(LinError::Dimension("LDL^T: 输入维度不符".into()));
        }
        let perm: Vec<usize> = match perm {
            Some(p) => {
                if p.len() != n {
                    return Err(LinError::Dimension("LDL^T: 置换长度不符".into()));
                }
                p.to_vec()
            }
            None => (0..n).collect(),
        };
        let mut iperm = vec![usize::MAX; n];
        for (new, &old) in perm.iter().enumerate() {
            if old >= n {
                return Err(LinError::Dimension("LDL^T: 置换越界".into()));
            }
            if iperm[old] != usize::MAX {
                return Err(LinError::Dimension("LDL^T: 置换存在重复下标".into()));
            }
            iperm[old] = new;
        }

        // 重排后的**下三角 CSR**（每行只存列号 <= 行号 的项）
        let (arow, acol, aval) = build_lower_csr(n, col_ptr, row_idx, values, &iperm);

        // 1) 消去树
        let parent = elimination_tree(n, &arow, &acol);

        // 2) + 3) 逐行分解（上视法，L 按**列**累积）
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut d = vec![0.0f64; n];
        let mut x = vec![0.0f64; n];
        let mut mark = vec![usize::MAX; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n);

        for j in 0..n {
            // ereach：L 第 j 行涉及的列 k（< j），沿消去树向上
            stack.clear();
            for &i in &acol[arow[j]..arow[j + 1]] {
                if i >= j {
                    break;
                }
                let mut k = i;
                while k != usize::MAX && k != j && mark[k] != j {
                    mark[k] = j;
                    stack.push(k);
                    k = parent[k];
                }
            }
            stack.sort_unstable();
            stack.dedup();

            // 散布 A 的第 j 行（下三角部分：列 <= j）
            for p in arow[j]..arow[j + 1] {
                let i = acol[p];
                if i <= j {
                    x[i] = aval[p];
                }
            }
            let mut djj = x[j];
            x[j] = 0.0;

            for &k in &stack {
                let dk = d[k];
                let l = x[k] / dk;
                if !l.is_finite() {
                    return Err(LinError::Dense(format!(
                        "LDL^T: 第 {j} 行消去时出现非有限值（矩阵可能非正定）"
                    )));
                }
                x[k] = 0.0;
                djj -= l * l * dk;
                // 用 L 第 k 列更新 x（列内行号升序 ⇒ 只遍历 c < j 的前缀）
                for &(c, v) in &cols[k] {
                    if c >= j {
                        break;
                    }
                    x[c] -= v * l * dk;
                }
                cols[k].push((j, l));
            }
            d[j] = djj;
            if !djj.is_finite() || djj.abs() < 1e-300 {
                return Err(LinError::Dense(format!(
                    "LDL^T: 第 {j} 个主元无效或为零（d={djj}，矩阵奇异或含非有限值）"
                )));
            }
        }

        Ok(Self {
            n,
            perm,
            iperm,
            cols,
            d,
        })
    }

    /// 对角因子（诊断用）。
    pub fn diagonal(&self) -> &[f64] {
        &self.d
    }

    /// L 的非零总数（诊断/性能用）。
    pub fn nnz_l(&self) -> usize {
        self.cols.iter().map(|c| c.len()).sum()
    }

    /// 求解 `A X = B`（`B` 原地被 `X` 覆盖）。
    ///
    /// `nrhs` 是右端项列数，`b` 按**列主序**存放：第 `j` 列位于
    /// `b[j * n .. (j + 1) * n]`。单列解就是 `nrhs = 1`。
    pub fn solve(&self, b: &mut [f64], nrhs: usize) -> Result<(), LinError> {
        let mut scratch = Vec::new();
        self.solve_with_scratch(b, nrhs, &mut scratch)
    }

    /// 与当前 `ldlt::Ldlt` 对齐的接口；`scratch` 用于多列时复用工作向量。
    pub fn solve_with_scratch(
        &self,
        b: &mut [f64],
        nrhs: usize,
        scratch: &mut Vec<f64>,
    ) -> Result<(), LinError> {
        let n = self.n;
        let expected = n.checked_mul(nrhs).ok_or_else(|| {
            LinError::Dimension(format!("LDL^T: rhs 行列规模溢出（n = {n}，nrhs = {nrhs}）"))
        })?;
        if b.len() != expected {
            return Err(LinError::Dimension(format!(
                "LDL^T: 右端项长度 {} != n × nrhs = {n} × {nrhs} = {expected}",
                b.len()
            )));
        }
        for j in 0..nrhs {
            let start = j * n;
            let column = &mut b[start..start + n];
            self.solve_column_with_scratch(column, scratch)?;
        }
        Ok(())
    }

    fn solve_column_with_scratch(
        &self,
        b: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<(), LinError> {
        let n = self.n;
        if b.len() != n {
            return Err(LinError::Dimension("LDL^T: 右端项长度不符".into()));
        }
        // 重排：y = P b
        scratch.resize(n, 0.0);
        let y = &mut scratch[..n];
        for new in 0..n {
            y[new] = b[self.perm[new]];
        }
        // L z = y：按列散加
        for k in 0..n {
            let yk = y[k];
            if yk == 0.0 {
                continue;
            }
            for &(c, v) in &self.cols[k] {
                y[c] -= v * yk;
            }
        }
        // D
        for j in 0..n {
            y[j] /= self.d[j];
        }
        // Lᵀ x = y：按列聚加，j 逆序
        for j in (0..n).rev() {
            let mut s = y[j];
            for &(c, v) in &self.cols[j] {
                s -= v * y[c];
            }
            y[j] = s;
        }

        // 逆置换：x = Pᵀ y
        for old in 0..n {
            b[old] = y[self.iperm[old]];
        }
        Ok(())
    }
}

/// 按置换构建**下三角 CSR**（每行只保留列号 <= 行号 的项，列号升序）。
fn build_lower_csr(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    iperm: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    // 统计每行的项数。
    //
    // ⚠️ 输入只给**原矩阵的下三角**；但置换后，新下三角的项可能来自原上三角，
    // 因此这里利用对称性：对每一项 (r, c)（r >= c），映射到新序 (nr, nc)，
    // 若 nr < nc 则按对称性交换位置。
    let mut arow = vec![0usize; n + 1];
    for c in 0..n {
        for &r in &row_idx[col_ptr[c]..col_ptr[c + 1]] {
            if r < c {
                continue;
            }
            let (i, j) = (iperm[r], iperm[c]);
            let (row_new, _col_new) = if i >= j { (i, j) } else { (j, i) };
            arow[row_new + 1] += 1;
        }
    }
    for i in 0..n {
        arow[i + 1] += arow[i];
    }
    let mut acol = vec![0usize; arow[n]];
    let mut aval = vec![0.0f64; arow[n]];
    let mut next = arow.clone();
    let _ = n;
    for c in 0..n {
        let range = col_ptr[c]..col_ptr[c + 1];
        for (&r, &val) in row_idx[range.clone()].iter().zip(&values[range]) {
            if r < c {
                continue;
            }
            let (i, j) = (iperm[r], iperm[c]);
            let (row_new, col_new) = if i >= j { (i, j) } else { (j, i) };
            let pos = next[row_new];
            acol[pos] = col_new;
            aval[pos] = val;
            next[row_new] += 1;
        }
    }
    // 行内按列号升序
    for i in 0..n {
        let (s, e) = (arow[i], arow[i + 1]);
        if e - s > 1 {
            let mut tmp: Vec<(usize, f64)> = (s..e).map(|p| (acol[p], aval[p])).collect();
            tmp.sort_unstable_by_key(|(c, _)| *c);
            for (k, (c, v)) in tmp.into_iter().enumerate() {
                acol[s + k] = c;
                aval[s + k] = v;
            }
        }
    }
    (arow, acol, aval)
}

/// 消去树（Davis Algorithm 4.1），输入为下三角 CSR。
///
/// `parent[i] = min{ k > i : (k, i) 经消去树可达 }`。
/// 用"行号 k 本身作为访问标记"避免复位数组（每个 k 唯一）。
fn elimination_tree(n: usize, arow: &[usize], acol: &[usize]) -> Vec<usize> {
    let mut parent = vec![usize::MAX; n];
    let mut mark = vec![usize::MAX; n];
    for k in 0..n {
        for &col in &acol[arow[k]..arow[k + 1]] {
            let mut i = col;
            if i >= k {
                break;
            }
            // 沿 etree 向上，遇到 k 自身或已在本轮访问过的节点停止
            while i != usize::MAX && i != k && mark[i] != k {
                mark[i] = k;
                if parent[i] == usize::MAX {
                    parent[i] = k;
                }
                i = parent[i];
            }
        }
    }
    parent
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 稠密高斯消元（测试用基准）
    fn dense_solve_for_test(a: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
        let mut m = a.to_vec();
        let mut x = b.to_vec();
        for k in 0..n {
            let mut piv = k;
            for i in (k + 1)..n {
                if m[i * n + k].abs() > m[piv * n + k].abs() {
                    piv = i;
                }
            }
            if piv != k {
                for j in 0..n {
                    m.swap(k * n + j, piv * n + j);
                }
                x.swap(k, piv);
            }
            let akk = m[k * n + k];
            for i in (k + 1)..n {
                let f = m[i * n + k] / akk;
                for j in k..n {
                    m[i * n + j] -= f * m[k * n + j];
                }
                x[i] -= f * x[k];
            }
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in (i + 1)..n {
                s -= m[i * n + j] * x[j];
            }
            x[i] = s / m[i * n + i];
        }
        x
    }

    /// 构造对称矩阵的下三角 CSC
    fn lower_csc(n: usize, a: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        for j in 0..n {
            for i in j..n {
                if a[i * n + j] != 0.0 {
                    row_idx.push(i);
                    values.push(a[i * n + j]);
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }
        (col_ptr, row_idx, values)
    }

    /// 极小 3×3 三对角算例：验证 CSR/消去树/分解主元与回代精确解
    #[test]
    fn solves_tiny_3x3_tridiagonal() {
        let n = 3;
        let a = vec![4.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 4.0];
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let ldlt = Ldlt::factorize(n, &col_ptr, &row_idx, &values, None).unwrap();

        let expected_d = [4.0, 15.0 / 4.0, 56.0 / 15.0];
        for (i, (&got, &exp)) in ldlt.diagonal().iter().zip(expected_d.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-12, "d[{i}] = {got}, expected {exp}");
        }
        assert_eq!(ldlt.nnz_l(), 2);

        // A * [1.0, 2.0, 3.0] = [2.0, 4.0, 10.0]
        let mut b = [2.0, 4.0, 10.0];
        ldlt.solve(&mut b, 1).unwrap();
        let expect_x = [1.0, 2.0, 3.0];
        for i in 0..n {
            assert!(
                (b[i] - expect_x[i]).abs() < 1e-12,
                "x[{i}] = {}, expected {}",
                b[i],
                expect_x[i]
            );
        }
    }

    #[test]
    fn solves_multiple_rhs_columns_in_place() {
        let n = 2;
        let a = [2.0, 1.0, 1.0, 3.0];
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let ldlt = Ldlt::factorize(n, &col_ptr, &row_idx, &values, None).unwrap();

        let mut rhs = [3.0, 5.0, 1.0, 0.0];
        ldlt.solve(&mut rhs, 2).unwrap();
        let expect = [0.8, 1.4, 0.6, -0.2];
        for (i, (got, exp)) in rhs.iter().zip(expect).enumerate() {
            assert!((*got - exp).abs() < 1e-12, "第 {i} 项：{got} vs {exp}");
        }

        let mut single0 = [3.0, 5.0];
        let mut single1 = [1.0, 0.0];
        ldlt.solve(&mut single0, 1).unwrap();
        ldlt.solve(&mut single1, 1).unwrap();
        assert_eq!(rhs[0].to_bits(), single0[0].to_bits());
        assert_eq!(rhs[1].to_bits(), single0[1].to_bits());
        assert_eq!(rhs[2].to_bits(), single1[0].to_bits());
        assert_eq!(rhs[3].to_bits(), single1[1].to_bits());
    }

    /// 重建检验：由 L、D 重构的矩阵必须等于原矩阵（逐项）
    #[test]
    fn reconstruction_matches() {
        let n = 12;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for d in 1..=3usize {
                if i + d < n {
                    let v = 0.3 + 0.1 * (d as f64);
                    a[i * n + i + d] = v;
                    a[(i + d) * n + i] = v;
                }
            }
            a[i * n + i] = 10.0;
        }
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let f = Ldlt::factorize(n, &col_ptr, &row_idx, &values, None).unwrap();
        // 重构 A = Σ_k L(:,k)·d(k)·L(:,k)ᵀ（第 k 列的行集合含对角 1）
        let mut got = vec![0.0; n * n];
        for k in 0..n {
            let mut entries: Vec<(usize, f64)> = vec![(k, 1.0)];
            entries.extend(f.cols[k].iter().copied());
            for &(i, li) in &entries {
                for &(j, lj) in &entries {
                    got[i * n + j] += li * f.d[k] * lj;
                }
            }
        }
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                max_err = max_err.max((got[i * n + j] - a[i * n + j]).abs());
            }
        }
        assert!(max_err < 1e-12, "重构误差 {max_err:.3e}（L·D·Lᵀ ≠ A）");
    }

    /// 三对角 SPD：LDL^T 结果必须与稠密解一致
    #[test]
    fn solves_tridiagonal() {
        let n = 50;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 4.0;
            if i + 1 < n {
                a[i * n + i + 1] = -1.0;
                a[(i + 1) * n + i] = -1.0;
            }
        }
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let ldlt = Ldlt::factorize(n, &col_ptr, &row_idx, &values, None).unwrap();

        let mut b: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let expect = dense_solve_for_test(&a, n, &b);
        ldlt.solve(&mut b, 1).unwrap();
        for i in 0..n {
            assert!(
                (b[i] - expect[i]).abs() <= 1e-10 * (1.0 + expect[i].abs()),
                "第 {i} 个分量：{} vs {}",
                b[i],
                expect[i]
            );
        }
    }

    /// 随机 SPD（B + nI）与稠密解一致；带置换也要一致
    #[test]
    fn solves_with_permutation() {
        let n = 40;
        let mut a = vec![0.0; n * n];
        // 稀疏 SPD：只在 |i-j| <= 3 的带内放置随机耦合（无重复项，行列式远离 0）
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (u32::MAX as f64)
        };
        for i in 0..n {
            for d in 1..=3usize {
                if i + d < n {
                    let v = rnd() - 0.5;
                    a[i * n + i + d] = v;
                    a[(i + d) * n + i] = v;
                }
            }
        }
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                if j != i {
                    s += a[i * n + j].abs();
                }
            }
            a[i * n + i] = s + 1.0 + rnd();
        }
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let rhs: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 3.0).collect();
        let expect = dense_solve_for_test(&a, n, &rhs);
        let perms: Vec<Option<Vec<usize>>> = vec![
            None,
            Some((0..n).rev().collect()),
            Some((0..n).map(|i| (i * 7 + 3) % n).collect()),
        ];
        for (pi, perm) in perms.iter().enumerate() {
            let ldlt = Ldlt::factorize(n, &col_ptr, &row_idx, &values, perm.as_deref()).unwrap();
            let mut b = rhs.clone();
            ldlt.solve(&mut b, 1).unwrap();
            for i in 0..n {
                assert!(
                    (b[i] - expect[i]).abs() <= 1e-9 * (1.0 + expect[i].abs()),
                    "置换 #{pi} 的第 {i} 个分量：{} vs {}",
                    b[i],
                    expect[i]
                );
            }
        }
    }

    #[test]
    fn rejects_dimension_mismatches_and_bad_perm() {
        let col_ptr = [0usize, 2, 3];
        let row_idx = [0usize, 1, 1];
        let values = [4.0, 1.0, 4.0];

        // n = 0
        assert!(matches!(
            Ldlt::factorize(0, &[0], &[], &[], None),
            Err(LinError::Dimension(_))
        ));
        // col_ptr.len() != n + 1
        assert!(matches!(
            Ldlt::factorize(2, &[0, 2], &row_idx, &values, None),
            Err(LinError::Dimension(_))
        ));
        // row_idx.len() != values.len()
        assert!(matches!(
            Ldlt::factorize(2, &col_ptr, &row_idx, &[4.0, 1.0], None),
            Err(LinError::Dimension(_))
        ));
        // bad perm length
        assert!(matches!(
            Ldlt::factorize(2, &col_ptr, &row_idx, &values, Some(&[0])),
            Err(LinError::Dimension(_))
        ));
        // out-of-range perm
        assert!(matches!(
            Ldlt::factorize(2, &col_ptr, &row_idx, &values, Some(&[0, 2])),
            Err(LinError::Dimension(_))
        ));
        // duplicate perm entry
        assert!(matches!(
            Ldlt::factorize(2, &col_ptr, &row_idx, &values, Some(&[0, 0])),
            Err(LinError::Dimension(_))
        ));

        // solve: b.len() != n
        let ldlt = Ldlt::factorize(2, &col_ptr, &row_idx, &values, None).unwrap();
        assert!(matches!(
            ldlt.solve(&mut [1.0], 1),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            ldlt.solve(&mut [1.0, 2.0, 3.0], 1),
            Err(LinError::Dimension(_))
        ));
    }

    #[test]
    fn handles_n1_and_rejects_zero_pivot_or_singular() {
        // n = 1
        let ldlt1 = Ldlt::factorize(1, &[0, 1], &[0], &[5.0], None).unwrap();
        let mut b1 = [10.0];
        ldlt1.solve(&mut b1, 1).unwrap();
        assert!((b1[0] - 2.0).abs() < 1e-12);

        // Zero diagonal pivot [[0, 0], [0, 1]]
        assert!(matches!(
            Ldlt::factorize(2, &[0, 1, 2], &[0, 1], &[0.0, 1.0], None),
            Err(LinError::Dense(_))
        ));

        // Singular matrix [[1, 1], [1, 1]] -> second pivot becomes 0
        assert!(matches!(
            Ldlt::factorize(2, &[0, 2, 3], &[0, 1, 1], &[1.0, 1.0, 1.0], None),
            Err(LinError::Dense(_))
        ));

        // Coupled NaN off-diagonal triggers non-finite error during elimination
        assert!(matches!(
            Ldlt::factorize(2, &[0, 2, 3], &[0, 1, 1], &[2.0, f64::NAN, 2.0], None),
            Err(LinError::Dense(_))
        ));
        // Uncoupled NaN / Inf diagonal pivots in n = 1
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    Ldlt::factorize(1, &[0, 1], &[0], &[bad], None),
                    Err(LinError::Dense(_))
                ),
                "n=1 pivot {bad} should be rejected"
            );
        }
    }
}
