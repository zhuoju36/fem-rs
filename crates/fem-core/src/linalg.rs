//! 小型稠密线性代数工具。
//!
//! 只服务于"单元级"的小矩阵（端部释放的静力凝聚通常只有 1–4 阶），
//! 不与 `fem-linalg` 的稀疏求解器竞争。

/// 小型稠密线性方程组求解：高斯消元 + 部分选主元。
///
/// `a` 为行主序 `n × n`（会被复制，不修改），`b` 为右端项（原地被解覆盖）。
pub fn solve_dense(a: &[f64], n: usize, b: &mut [f64]) -> Result<(), String> {
    if a.len() != n * n || b.len() != n {
        return Err(format!("solve_dense: 维度不符 (a: {}, n: {n}, b: {})", a.len(), b.len()));
    }
    if n == 0 {
        return Ok(());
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
        if best < 1e-300 {
            return Err("solve_dense: 矩阵奇异（主元为 0）".to_string());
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
}
