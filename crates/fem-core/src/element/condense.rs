//! 端部释放（铰接）的**静力凝聚**。
//!
//! 释放一个自由度 = 假定该自由度上的内力（力矩）为零，把该自由度从单元方程中消去。
//! 数学上：把单元自由度分为保留集 `a` 与释放集 `b`，由
//!
//! ```text
//!   K_bb · u_b = -(K_ba · u_a + f_b)
//! ```
//!
//! 回代得到 `u_b`，代回保留集方程即得凝聚后的刚度与荷载：
//!
//! ```text
//!   K_c = K_aa - K_ab · K_bb⁻¹ · K_ba
//!   f_c = f_a - K_ab · K_bb⁻¹ · f_b
//! ```
//!
//! 单元返回给装配器的仍是**完整自由度尺寸**的矩阵/向量，其中被释放的行/列（或分量）为 0，
//! 这样模型装配层无需知道释放的存在；而被释放自由度在模型层的处理见 `model::ReleaseMap`。

use crate::error::{FemError, Result};
use crate::linalg::solve_dense;

/// 静力凝聚。
///
/// * `k` —— `n × n` 行主序刚度矩阵
/// * `f` —— 长度 `n` 的内力/荷载向量
/// * `released` —— 被释放的自由度索引（升序、去重）
///
/// 返回 `(k_cond, f_cond, kept)`：`k_cond` 为 `m × m`（`m = n - |released|`），
/// `f_cond` 长度 `m`，`kept` 为保留自由度的原索引（升序）。
pub fn condense(
    k: &[f64],
    f: &[f64],
    released: &[usize],
) -> Result<(Vec<f64>, Vec<f64>, Vec<usize>)> {
    let n = f.len();
    if k.len() != n * n {
        return Err(FemError::Invalid(format!(
            "condense: 刚度维度 {} 与内力维度 {} 不符",
            k.len(),
            n
        )));
    }
    let mut rel: Vec<usize> = released.to_vec();
    rel.sort_unstable();
    rel.dedup();
    if rel.iter().any(|&r| r >= n) {
        return Err(FemError::Invalid("condense: 释放自由度索引越界".into()));
    }
    let kept: Vec<usize> = (0..n).filter(|i| !rel.contains(i)).collect();
    let m = kept.len();
    let r = rel.len();

    if r == 0 {
        return Ok((k.to_vec(), f.to_vec(), kept));
    }

    // 子块装配
    let mut kaa = vec![0.0; m * m];
    let mut kab = vec![0.0; m * r];
    let mut kbb = vec![0.0; r * r];
    let mut fa = vec![0.0; m];
    let mut fb = vec![0.0; r];

    for (i, &ki) in kept.iter().enumerate() {
        fa[i] = f[ki];
        for (j, &kj) in kept.iter().enumerate() {
            kaa[i * m + j] = k[ki * n + kj];
        }
        for (j, &kj) in rel.iter().enumerate() {
            kab[i * r + j] = k[ki * n + kj];
        }
    }
    for (i, &ki) in rel.iter().enumerate() {
        fb[i] = f[ki];
        for (j, &kj) in rel.iter().enumerate() {
            kbb[i * r + j] = k[ki * n + kj];
        }
    }

    // 求解 K_bb · X = [f_b | K_ba]，X 为 r × (r + m)
    let mut rhs = vec![0.0; r * (r + m)];
    for i in 0..r {
        rhs[i * (r + m)] = fb[i];
        for j in 0..m {
            // K_ba[j][i] = k[kept[j] * n + rel[i]]
            rhs[i * (r + m) + r + j] = k[kept[j] * n + rel[i]];
        }
    }
    // 逐列求解（每次一个右端项）
    let mut x = vec![0.0; r * (r + m)];
    for col in 0..(r + m) {
        let mut b_col = vec![0.0; r];
        for i in 0..r {
            b_col[i] = rhs[i * (r + m) + col];
        }
        solve_dense(&kbb, r, &mut b_col).map_err(FemError::Invalid)?;
        for i in 0..r {
            x[i * (r + m) + col] = b_col[i];
        }
    }

    // K_c = K_aa - K_ab · X[:, r..]
    let mut kc = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut s = kaa[i * m + j];
            for t in 0..r {
                s -= kab[i * r + t] * x[t * (r + m) + r + j];
            }
            kc[i * m + j] = s;
        }
    }
    // f_c = f_a - K_ab · X[:, 0]
    let mut fc = vec![0.0; m];
    for i in 0..m {
        let mut s = fa[i];
        for t in 0..r {
            s -= kab[i * r + t] * x[t * (r + m)];
        }
        fc[i] = s;
    }

    Ok((kc, fc, kept))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 单端转角释放：凝聚刚度 = 3EI/L³ 的"propped cantilever"经典结果。
    ///
    /// 释放 DOF 1（θ1），保留 {v1, v2, θ2}：
    /// `K_c = K_aa − K_ab K_bb⁻¹ K_ba = 3EI/L³ · [[1,-1,1],[-1,1,-1],[1,-1,1]]`
    #[test]
    fn condenses_single_rotation_release() {
        // 弯曲子块（EI/L³ 归一）：DOF [v1, t1, v2, t2]，L = 1
        let k = vec![
            12.0, 6.0, -12.0, 6.0, //
            6.0, 4.0, -6.0, 2.0, //
            -12.0, -6.0, 12.0, -6.0, //
            6.0, 2.0, -6.0, 4.0,
        ];
        let f = vec![0.0; 4];
        let (kc, _fc, kept) = condense(&k, &f, &[1]).unwrap();
        assert_eq!(kept, vec![0, 2, 3]);
        let expect = [
            [3.0, -3.0, 3.0],
            [-3.0, 3.0, -3.0],
            [3.0, -3.0, 3.0],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (kc[i * 3 + j] - expect[i][j]).abs() < 1e-12,
                    "kc[{i}][{j}] = {}，期望 {}",
                    kc[i * 3 + j],
                    expect[i][j]
                );
            }
        }
    }

    /// **重要行为**：两端弯矩都释放时，单元的横向刚度为零。
    ///
    /// 物理含义：两端无弯矩 → 梁只能保持直线形状 → 无曲率 → 无内力。
    /// 因此"简支梁"必须用**多个单元**建模（中间节点转角连续），
    /// 单个两端铰接的单元无法承担横向荷载。
    #[test]
    fn both_ends_released_gives_zero_transverse_stiffness() {
        let k = vec![
            12.0, 6.0, -12.0, 6.0, //
            6.0, 4.0, -6.0, 2.0, //
            -12.0, -6.0, 12.0, -6.0, //
            6.0, 2.0, -6.0, 4.0,
        ];
        let f = vec![0.0; 4];
        let (kc, _fc, kept) = condense(&k, &f, &[1, 3]).unwrap();
        assert_eq!(kept, vec![0, 2]);
        for v in kc.iter() {
            assert!(v.abs() < 1e-12, "kc = {kc:?}");
        }
    }

    /// 释放集为空时原样返回
    #[test]
    fn no_release_is_identity() {
        let k = vec![1.0, 2.0, 3.0, 4.0];
        let f = vec![5.0, 6.0];
        let (kc, fc, kept) = condense(&k, &f, &[]).unwrap();
        assert_eq!(kc, k);
        assert_eq!(fc, f);
        assert_eq!(kept, vec![0, 1]);
    }

    /// 凝聚后：被释放自由度上的内力为零（等价于力矩为零）
    #[test]
    fn released_dof_carries_no_force() {
        // 简单例子：k = [[2,1],[1,3]], f = [3,5]，释放 DOF 1
        let k = vec![2.0, 1.0, 1.0, 3.0];
        let f = vec![3.0, 5.0];
        let (kc, fc, kept) = condense(&k, &f, &[1]).unwrap();
        assert_eq!(kept, vec![0]);
        // K_c = 2 - 1*3⁻¹*1 = 5/3; f_c = 3 - 1*3⁻¹*5 = 4/3
        assert!((kc[0] - 5.0 / 3.0).abs() < 1e-12);
        assert!((fc[0] - 4.0 / 3.0).abs() < 1e-12);
    }
}
