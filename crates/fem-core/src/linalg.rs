//! 小型稠密线性代数工具。
//!
//! 只服务于"单元级"的小矩阵（端部释放的静力凝聚通常只有 1–4 阶），
//! 不与 `fem-linalg` 的稀疏求解器竞争。

/// 小型稠密线性方程组求解：高斯消元 + 部分选主元。
///
/// `a` 为行主序 `n × n`（会被复制，不修改），`b` 为右端项（原地被解覆盖）。
pub fn solve_dense(a: &[f64], n: usize, b: &mut [f64]) -> Result<(), String> {
    if a.len() != n * n || b.len() != n {
        return Err(format!(
            "solve_dense: 维度不符 (a: {}, n: {n}, b: {})",
            a.len(),
            b.len()
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let mut row_scale = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0f64;
        for j in 0..n {
            let v = a[i * n + j];
            if !v.is_finite() {
                return Err(format!("solve_dense: 矩阵元素非有限值 ({v})"));
            }
            s = s.max(v.abs());
        }
        row_scale[i] = s;
    }
    for (i, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("solve_dense: 右端项[{i}] 非有限值 ({v})"));
        }
    }
    let mut m = a.to_vec();
    let mut x = b.to_vec();

    for k in 0..n {
        // 部分选主元
        let mut piv = k;
        let mut best = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        let thresh = (row_scale[piv] * 1e-13).max(1e-300);
        if !best.is_finite() || best <= thresh {
            return Err("solve_dense: 矩阵奇异（主元为 0）".to_string());
        }
        if piv != k {
            for j in 0..n {
                m.swap(k * n + j, piv * n + j);
            }
            x.swap(k, piv);
            row_scale.swap(k, piv);
        }
        let akk = m[k * n + k];
        for i in (k + 1)..n {
            let f = m[i * n + k] / akk;
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                m[i * n + j] -= f * m[k * n + j];
            }
            x[i] -= f * x[k];
        }
    }
    // 回代
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in (i + 1)..n {
            s -= m[i * n + j] * x[j];
        }
        x[i] = s / m[i * n + i];
        if !x[i].is_finite() {
            return Err(format!("solve_dense: 解向量[{i}] 非有限值（溢出或奇异）"));
        }
    }
    b.copy_from_slice(&x);
    Ok(())
}

/// 小型稠密线性方程组**多右端项**求解：`A · X = B`（高斯消元 + 部分选主元，单次分解）。
///
/// * `a` —— 行主序 `n × n` 系数矩阵（只读，不修改）；
/// * `b` —— 行主序 `n × nrhs` 右端矩阵（原地被解覆盖）；
///
/// 数值路径与逐列调用 [`solve_dense`] 逐位一致，但 `A` 只做一次消元且无逐列堆分配。
pub fn solve_dense_multi(a: &[f64], n: usize, nrhs: usize, b: &mut [f64]) -> Result<(), String> {
    if a.len() != n * n || b.len() != n * nrhs {
        return Err(format!(
            "solve_dense_multi: 维度不符 (a: {}, n: {n}, nrhs: {nrhs}, b: {})",
            a.len(),
            b.len()
        ));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let mut row_scale = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0f64;
        for j in 0..n {
            let v = a[i * n + j];
            if !v.is_finite() {
                return Err(format!("solve_dense: 矩阵元素非有限值 ({v})"));
            }
            s = s.max(v.abs());
        }
        row_scale[i] = s;
    }
    for (i, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("solve_dense: 右端项[{i}] 非有限值 ({v})"));
        }
    }
    let mut m = a.to_vec();
    let mut x = b.to_vec();

    for k in 0..n {
        let mut piv = k;
        let mut best = m[k * n + k].abs();
        for i in (k + 1)..n {
            let v = m[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        let thresh = (row_scale[piv] * 1e-13).max(1e-300);
        if !best.is_finite() || best <= thresh {
            return Err("solve_dense: 矩阵奇异（主元为 0）".to_string());
        }
        if piv != k {
            for j in 0..n {
                m.swap(k * n + j, piv * n + j);
            }
            for col in 0..nrhs {
                x.swap(k * nrhs + col, piv * nrhs + col);
            }
            row_scale.swap(k, piv);
        }
        let akk = m[k * n + k];
        for i in (k + 1)..n {
            let f = m[i * n + k] / akk;
            if f == 0.0 {
                continue;
            }
            for j in k..n {
                m[i * n + j] -= f * m[k * n + j];
            }
            let row_i = i * nrhs;
            let row_k = k * nrhs;
            for col in 0..nrhs {
                x[row_i + col] -= f * x[row_k + col];
            }
        }
    }
    for i in (0..n).rev() {
        let aii = m[i * n + i];
        let row_i = i * nrhs;
        for col in 0..nrhs {
            let mut s = x[row_i + col];
            for j in (i + 1)..n {
                s -= m[i * n + j] * x[j * nrhs + col];
            }
            let val = s / aii;
            if !val.is_finite() {
                return Err(format!("solve_dense: 解向量[{i}] 非有限值（溢出或奇异）"));
            }
            x[row_i + col] = val;
        }
    }
    b.copy_from_slice(&x);
    Ok(())
}

/// 矩阵转置相乘：`out = aᵀ · b`，`a` 为 `m × k`，`b` 为 `m × n`，`out` 为 `k × n`。
pub fn transpose_mul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * n];
    for i in 0..k {
        for j in 0..n {
            let mut s = 0.0;
            for t in 0..m {
                s += a[t * k + i] * b[t * n + j];
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// 矩阵相乘：`out = a · b`，`a` 为 `m × k`，`b` 为 `k × n`，`out` 为 `m × n`。
pub fn mat_mul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for t in 0..k {
                s += a[i * k + t] * b[t * n + j];
            }
            out[i * n + j] = s;
        }
    }
    out
}

/// 矩阵转置：`out = aᵀ`，`a` 为 `m × n`，`out` 为 `n × m`。
pub fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_2x2() {
        let a = [2.0, 1.0, 1.0, 3.0];
        let mut b = [3.0, 5.0];
        solve_dense(&a, 2, &mut b).unwrap();
        assert!((b[0] - 0.8).abs() < 1e-12);
        assert!((b[1] - 1.4).abs() < 1e-12);
    }

    #[test]
    fn detects_singular() {
        let a = [1.0, 2.0, 2.0, 4.0];
        let mut b = [1.0, 2.0];
        assert!(solve_dense(&a, 2, &mut b).is_err());
    }

    #[test]
    fn matmul_is_correct() {
        let a = [1.0, 2.0, 3.0, 4.0]; // 2x2
        let b = [5.0, 6.0, 7.0, 8.0]; // 2x2
        let c = mat_mul(&a, 2, 2, &b, 2);
        assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
        let t = transpose(&c, 2, 2);
        assert_eq!(t, vec![19.0, 43.0, 22.0, 50.0]);
    }

    #[test]
    fn solve_dense_n_zero_is_ok() {
        let a: [f64; 0] = [];
        let mut b: [f64; 0] = [];
        assert!(solve_dense(&a, 0, &mut b).is_ok());
    }

    #[test]
    fn solve_dense_dimension_mismatch_returns_err() {
        let a = [1.0, 0.0, 0.0]; // len 3 != 2*2
        let mut b = [1.0, 2.0];
        let err = solve_dense(&a, 2, &mut b).unwrap_err();
        assert!(err.contains("维度不符"), "{err}");

        let a2 = [1.0, 0.0, 0.0, 1.0];
        let mut b_short = [1.0];
        let err = solve_dense(&a2, 2, &mut b_short).unwrap_err();
        assert!(err.contains("维度不符"), "{err}");

        let mut b_nonempty = [1.0];
        let err = solve_dense(&[], 0, &mut b_nonempty).unwrap_err();
        assert!(err.contains("维度不符"), "{err}");
    }

    #[test]
    fn solve_dense_zero_pivot_singular_and_partial_pivoting() {
        // 全零矩阵 / 零主元
        let a_zero = [0.0; 4];
        let mut b = [1.0, 1.0];
        let err = solve_dense(&a_zero, 2, &mut b).unwrap_err();
        assert!(err.contains("奇异"), "{err}");

        // 3x3 线性相关（精确二进制比例：第 2 行 = 2 × 第 1 行）→ 精确零主元
        let a_exact_dep = [1.0, 2.0, 4.0, 2.0, 4.0, 8.0, 1.0, 1.0, 1.0];
        let mut b3_exact = [1.0, 2.0, 1.0];
        assert!(solve_dense(&a_exact_dep, 3, &mut b3_exact).is_err());

        // 3x3 线性相关（第 3 行 = 第 1 行 + 第 2 行，非 2 的幂次比值）：按行相对主元阈值应判为奇异
        let a_dep = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 7.0, 9.0];
        let mut b3 = [1.0, 2.0, 3.0];
        let err_dep = solve_dense(&a_dep, 3, &mut b3).unwrap_err();
        assert!(err_dep.contains("奇异"), "{err_dep}");

        // 低于阈值 1e-300 的微主元也判定奇异
        let a_tiny = [1e-305, 0.0, 0.0, 1.0];
        let mut b2 = [1.0, 1.0];
        assert!(solve_dense(&a_tiny, 2, &mut b2).is_err());

        // a[0,0] = 0 但可通过部分选主元求解
        let a_swap = [0.0, 2.0, 1.0, 1.0];
        let mut b_swap = [4.0, 3.0];
        solve_dense(&a_swap, 2, &mut b_swap).unwrap();
        assert!((b_swap[0] - 1.0).abs() < 1e-12);
        assert!((b_swap[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn solve_dense_rejects_non_finite_inputs_and_overflow() {
        let a_nan = [f64::NAN, 0.0, 0.0, 1.0];
        let mut b = [1.0, 1.0];
        let err = solve_dense(&a_nan, 2, &mut b).unwrap_err();
        assert!(err.contains("非有限值"), "{err}");

        let a_ok = [1.0, 0.0, 0.0, 1.0];
        let mut b_nan = [1.0, f64::NAN];
        let err = solve_dense(&a_ok, 2, &mut b_nan).unwrap_err();
        assert!(err.contains("右端项[1] 非有限值"), "{err}");

        let mut b_inf = [f64::INFINITY, 1.0];
        let err = solve_dense(&a_ok, 2, &mut b_inf).unwrap_err();
        assert!(err.contains("右端项[0] 非有限值"), "{err}");

        // 回代溢出成 ±inf 时同样不能静默写回 b
        let a_overflow = [1e-200, 0.0, 0.0, 1.0];
        let mut b_huge = [1e200, 1.0];
        let err = solve_dense(&a_overflow, 2, &mut b_huge).unwrap_err();
        assert!(err.contains("解向量[0] 非有限值"), "{err}");
        assert_eq!(b_huge, [1e200, 1.0]);
    }

    #[test]
    fn transpose_mul_and_transpose_rectangular() {
        // A is 3x2, B is 3x2 => A^T * B is 2x2
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let c = transpose_mul(&a, 3, 2, &b, 2);
        // col0(A)=[1,3,5], col1(A)=[2,4,6]; col0(B)=[7,9,11], col1(B)=[8,10,12]
        assert_eq!(c, vec![89.0, 98.0, 116.0, 128.0]);
        let at = transpose(&a, 3, 2);
        assert_eq!(at, vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    }
}
