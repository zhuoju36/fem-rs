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

/// 对称稀疏 LDL^T 分解（扁平 `u32` 索引 CSC 存储）。
pub struct Ldlt {
    n: usize,
    /// 排序：`perm[new] = old`
    perm: Vec<usize>,
    /// 逆排序：`iperm[old] = new`
    iperm: Vec<usize>,
    /// 单位下三角因子 `L` 的扁平 CSC（每列仅存严格下三角 `row > col`，行号严格升序）：
    /// 相比 `Vec<Vec<(usize, f64)>>` 消除 `n` 次堆分配与扩容冗余，并将索引缩至 `u32`
    /// （单非零仅占 12 B，约省一半内存，并显著改善缓存局部性）。
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<u32>,
    l_val: Vec<f64>,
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
        if n > u32::MAX as usize {
            return Err(LinError::Dimension("LDL^T: 自由度数超出 u32 索引上限".into()));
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

        // 重排后的**下三角 CSR**（每行只存列号 <= 行号 的项，无需行内排序）
        let (arow, acol, aval) = build_lower_csr(n, col_ptr, row_idx, values, &iperm);

        // 1) 符号分析（Davis LDL）：一次扫描同步计算消去树 `parent` 与各列精确非零数 `lnz`
        let mut parent = vec![usize::MAX; n];
        let mut lnz = vec![0usize; n];
        let mut flag = vec![usize::MAX; n];
        for k in 0..n {
            flag[k] = k;
            for &col_u32 in &acol[arow[k]..arow[k + 1]] {
                let i = col_u32 as usize;
                if i >= k {
                    continue;
                }
                let mut cur = i;
                while flag[cur] != k {
                    if parent[cur] == usize::MAX {
                        parent[cur] = k;
                    }
                    lnz[cur] += 1;
                    flag[cur] = k;
                    cur = parent[cur];
                }
            }
        }

        // 按精确列计数一次性分配扁平 CSC 存储（零重分配、零冗余容量）
        let mut l_col_ptr = vec![0usize; n + 1];
        for k in 0..n {
            l_col_ptr[k + 1] = l_col_ptr[k] + lnz[k];
        }
        let nnz_l = l_col_ptr[n];
        let mut l_row_idx = vec![0u32; nnz_l];
        let mut l_val = vec![0.0f64; nnz_l];
        let mut cursor = l_col_ptr[..n].to_vec();

        // 2) 数值分解（上视法 + 消去树拓扑序 ereach，无逐行排序、无内层分支）
        let mut d = vec![0.0f64; n];
        let mut y = vec![0.0f64; n];
        let mut pattern = vec![0usize; n];
        let mut path: Vec<usize> = Vec::with_capacity(64);
        flag.fill(usize::MAX);

        for k in 0..n {
            flag[k] = k;
            let mut top = n;
            for p in arow[k]..arow[k + 1] {
                let i = acol[p] as usize;
                if i > k {
                    continue;
                }
                y[i] += aval[p];
                if i < k {
                    path.clear();
                    let mut cur = i;
                    while flag[cur] != k {
                        flag[cur] = k;
                        path.push(cur);
                        cur = parent[cur];
                    }
                    while let Some(v) = path.pop() {
                        top -= 1;
                        pattern[top] = v;
                    }
                }
            }
            let mut dkk = y[k];
            y[k] = 0.0;

            for &i in &pattern[top..n] {
                let yi = y[i];
                y[i] = 0.0;
                let di = d[i];
                let l_ki = yi / di;
                if !l_ki.is_finite() {
                    return Err(LinError::Dense(format!(
                        "LDL^T: 第 {k} 行消去时出现非有限值（矩阵可能非正定）"
                    )));
                }
                let col_start = l_col_ptr[i];
                let col_end = cursor[i];
                // L 第 i 列当前已写入项的行号均严格小于 k，且 `l_ki * di == yi`
                for p in col_start..col_end {
                    let r = l_row_idx[p] as usize;
                    y[r] -= l_val[p] * yi;
                }
                dkk -= l_ki * yi;
                l_row_idx[col_end] = k as u32;
                l_val[col_end] = l_ki;
                cursor[i] = col_end + 1;
            }
            d[k] = dkk;
            if !dkk.is_finite() || dkk.abs() < 1e-300 {
                return Err(LinError::Dense(format!(
                    "LDL^T: 第 {k} 个主元无效或为零（d={dkk}，矩阵奇异或含非有限值）"
                )));
            }
        }
        debug_assert!((0..n).all(|i| cursor[i] == l_col_ptr[i + 1]));

        Ok(Self {
            n,
            perm,
            iperm,
            l_col_ptr,
            l_row_idx,
            l_val,
            d,
        })
    }

    /// 对角因子（诊断用）。
    pub fn diagonal(&self) -> &[f64] {
        &self.d
    }

    /// L 的非零总数（诊断/性能用）。
    pub fn nnz_l(&self) -> usize {
        self.l_val.len()
    }

    /// 求解 `A x = b`（`b` 原地被覆盖）。
    pub fn solve(&self, b: &mut [f64]) -> Result<(), LinError> {
        let n = self.n;
        if b.len() != n {
            return Err(LinError::Dimension("LDL^T: 右端项长度不符".into()));
        }
        // 重排：y = P b
        let mut y = vec![0.0f64; n];
        for new in 0..n {
            y[new] = b[self.perm[new]];
        }
        // L z = y：按列连续散加
        for k in 0..n {
            let yk = y[k];
            if yk == 0.0 {
                continue;
            }
            let start = self.l_col_ptr[k];
            let end = self.l_col_ptr[k + 1];
            for p in start..end {
                y[self.l_row_idx[p] as usize] -= self.l_val[p] * yk;
            }
        }
        // D
        for j in 0..n {
            y[j] /= self.d[j];
        }
        // Lᵀ x = y：按列连续聚加，j 逆序
        for j in (0..n).rev() {
            let mut s = y[j];
            let start = self.l_col_ptr[j];
            let end = self.l_col_ptr[j + 1];
            for p in start..end {
                s -= self.l_val[p] * y[self.l_row_idx[p] as usize];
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

/// 按置换构建**下三角 CSR**（每行只保留列号 <= 行号 的项，32 位列索引，无需行内排序）。
fn build_lower_csr(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    iperm: &[usize],
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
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
            let row_new = i.max(j);
            arow[row_new + 1] += 1;
        }
    }
    for i in 0..n {
        arow[i + 1] += arow[i];
    }
    let mut acol = vec![0u32; arow[n]];
    let mut aval = vec![0.0f64; arow[n]];
    let mut next = arow[..n].to_vec();
    for c in 0..n {
        let range = col_ptr[c]..col_ptr[c + 1];
        for (&r, &val) in row_idx[range.clone()].iter().zip(&values[range]) {
            if r < c {
                continue;
            }
            let (i, j) = (iperm[r], iperm[c]);
            let (row_new, col_new) = if i >= j { (i, j) } else { (j, i) };
            let pos = next[row_new];
            acol[pos] = col_new as u32;
            aval[pos] = val;
            next[row_new] = pos + 1;
        }
    }
    (arow, acol, aval)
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
        ldlt.solve(&mut b).unwrap();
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
            for p in f.l_col_ptr[k]..f.l_col_ptr[k + 1] {
                entries.push((f.l_row_idx[p] as usize, f.l_val[p]));
            }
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
        ldlt.solve(&mut b).unwrap();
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
            ldlt.solve(&mut b).unwrap();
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
            ldlt.solve(&mut [1.0]),
            Err(LinError::Dimension(_))
        ));
        assert!(matches!(
            ldlt.solve(&mut [1.0, 2.0, 3.0]),
            Err(LinError::Dimension(_))
        ));
    }

    #[test]
    fn handles_n1_and_rejects_zero_pivot_or_singular() {
        // n = 1
        let ldlt1 = Ldlt::factorize(1, &[0, 1], &[0], &[5.0], None).unwrap();
        let mut b1 = [10.0];
        ldlt1.solve(&mut b1).unwrap();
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
