//! 端部释放（铰接）的**静力凝聚**。
//!
//! 释放一个自由度 = 假定该自由度上的端力（轴力/剪力/扭矩/弯矩）为零，把该
//! 自由度从单元方程中消去。把单元自由度分为保留集 `a` 与释放集 `b`，单元
//! 平衡 `K·u = f` 分块为
//!
//! ```text
//!   K_aa·u_a + K_ab·u_b = f_a
//!   K_ba·u_a + K_bb·u_b = f_b
//! ```
//!
//! 由第二式回代得到被释放自由度的**内部位移**
//!
//! ```text
//!   u_b = K_bb⁻¹ · (f_b − K_ba·u_a)
//! ```
//!
//! （这里 `f` 是**一致节点荷载向量**；端力是 `K·u − f`，所以 `u_b` 的物理含义
//! 正是"使释放自由度上的端力为零"的那个位移。旧版本文档把 `f_b` 的符号写成
//! `+`，与实现及端力符号约定不符，已按上式更正。）
//!
//! 代回保留集方程即得凝聚后的刚度与荷载：
//!
//! ```text
//!   K_c = K_aa − K_ab · K_bb⁻¹ · K_ba
//!   f_c = f_a − K_ab · K_bb⁻¹ · f_b
//! ```
//!
//! [`condense`] 返回 `(K_c, f_c, kept)`；[`released_displacements`] 用同一套
//! 分块回代 `u_b`，供结果处理导出"释放端的实际转角/位移"。
//!
//! ## 奇异与机构
//!
//! `K_bb` 奇异 ⇔ 释放组合本身在单元内部构成机构（例如两端同时释放同一平动
//! 分量 ⇒ 刚体平移模式）。此时凝聚**无解**，本模块返回 `INVALID_MODEL`；
//! 单元层（`frame3d`）会把错误包装成带单元号、释放分量名与调整建议的
//! 可操作消息，不会把 `solve_dense` 的泛化"矩阵奇异"直接抛给调用方。
//!
//! 单元返回给装配器的仍是**完整自由度尺寸**的矩阵/向量，其中被释放的行/列
//! （或分量）为 0，这样模型装配层无需知道释放的细节；模型层对自由度状态的
//! 处理见 [`crate::model::DofState`]。
//!
//! ## 几何刚度
//!
//! [`condense_matrix`] 用同一个释放变换 `T`（`u_full = T·u_kept`）对另一张
//! 对称矩阵做 `Tᵀ·M·T` 凝聚。屈曲的几何刚度用它做端部释放凝聚；P-Δ /
//! 非线性 / 施工阶段 / 弧长路径尚未放开混合释放，遇到
//! [`crate::model::DofState::Conflict`] 仍显式拒绝（见 `frame3d` 模块文档）。

use crate::error::{FemError, Result};
use crate::linalg::solve_dense;

/// 静力凝聚。
///
/// * `k` —— `n × n` 行主序刚度矩阵
/// * `f` —— 长度 `n` 的一致节点荷载向量（端力 = `K·u − f`）
/// * `released` —— 被释放的自由度索引（未排序也可以，内部会升序去重）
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

/// 用静态凝聚的释放变换 `T` 对矩阵 `m` 做一致凝聚：`M_c = Tᵀ·M·T`。
///
/// 释放自由度由弹性刚度 `k` 的 `K_bb⁻¹·K_ba` 决定；`m` 只负责被变换的
/// 广义刚度（例如几何刚度 `K_g`），不参与释放变换本身。这对屈曲的
/// "释放端力矩恒为零"是必要的：只把释放行列清零会漏掉内部释放转角对保留
/// 自由度的几何刚度贡献。
///
/// * `k` —— `n × n` 行主序**凝聚前**的弹性刚度（决定 `T`）；
/// * `m` —— `n × n` 行主序待凝聚矩阵（例如 `K_g`）；
/// * `released` —— 被释放的自由度索引（未排序也可以）。
///
/// 返回 `(m_cond, kept)`；`m_cond` 为 `m_kept × m_kept`。释放集为空时原样
/// 返回 `m`，保证无释放路径逐位不变。
pub fn condense_matrix(
    k: &[f64],
    n: usize,
    m: &[f64],
    released: &[usize],
) -> Result<(Vec<f64>, Vec<usize>)> {
    if k.len() != n * n || m.len() != n * n {
        return Err(FemError::Invalid(format!(
            "condense_matrix: 矩阵维度不符（k: {}, m: {}, n: {n}）",
            k.len(),
            m.len()
        )));
    }
    let mut rel: Vec<usize> = released.to_vec();
    rel.sort_unstable();
    rel.dedup();
    if rel.iter().any(|&r| r >= n) {
        return Err(FemError::Invalid(
            "condense_matrix: 释放自由度索引越界".into(),
        ));
    }
    let kept: Vec<usize> = (0..n).filter(|i| !rel.contains(i)).collect();
    let m_kept = kept.len();
    if rel.is_empty() {
        return Ok((m.to_vec(), kept));
    }
    let r = rel.len();

    // K_bb · X = K_ba，X 为 r × m_kept。X 决定释放自由度：
    // u_b = −K_bb⁻¹·K_ba·u_a = −X·u_a。
    let mut kbb = vec![0.0; r * r];
    for (i, &ri) in rel.iter().enumerate() {
        for (j, &rj) in rel.iter().enumerate() {
            kbb[i * r + j] = k[ri * n + rj];
        }
    }
    let mut x = vec![0.0; r * m_kept];
    for col in 0..m_kept {
        let mut rhs = vec![0.0; r];
        for i in 0..r {
            rhs[i] = k[rel[i] * n + kept[col]];
        }
        solve_dense(&kbb, r, &mut rhs).map_err(FemError::Invalid)?;
        for i in 0..r {
            x[i * m_kept + col] = rhs[i];
        }
    }

    // T (n × m_kept)：保留自由度取单位块，释放自由度取 −X。
    let mut t = vec![0.0; n * m_kept];
    for (col, &ki) in kept.iter().enumerate() {
        t[ki * m_kept + col] = 1.0;
    }
    for row in 0..r {
        for col in 0..m_kept {
            t[rel[row] * m_kept + col] = -x[row * m_kept + col];
        }
    }

    // M_c = Tᵀ·M·T：先算 M·T（n × m_kept），再左乘 Tᵀ。
    let mut mt = vec![0.0; n * m_kept];
    for a in 0..n {
        for col in 0..m_kept {
            let mut s = 0.0;
            for c in 0..n {
                s += m[a * n + c] * t[c * m_kept + col];
            }
            mt[a * m_kept + col] = s;
        }
    }
    let m_symmetric = (0..n).all(|i| ((i + 1)..n).all(|j| m[i * n + j] == m[j * n + i]));
    let mut mc = vec![0.0; m_kept * m_kept];
    if m_symmetric {
        for row in 0..m_kept {
            for col in row..m_kept {
                let mut s = 0.0;
                for a in 0..n {
                    s += t[a * m_kept + row] * mt[a * m_kept + col];
                }
                mc[row * m_kept + col] = s;
                mc[col * m_kept + row] = s;
            }
        }
    } else {
        for row in 0..m_kept {
            for col in 0..m_kept {
                let mut s = 0.0;
                for a in 0..n {
                    s += t[a * m_kept + row] * mt[a * m_kept + col];
                }
                mc[row * m_kept + col] = s;
            }
        }
    }
    Ok((mc, kept))
}

/// 由凝聚前的单元方程回代**被释放自由度的内部位移** `u_b`。
///
/// ```text
///   u_b = K_bb⁻¹ · (f_b − K_ba·u_a)
/// ```
///
/// * `k` —— `n × n` 行主序刚度矩阵（**凝聚前**的完整单元刚度）；
/// * `f` —— 长度 `n` 的一致节点荷载向量（端力 = `K·u − f`）；
/// * `released` —— 被释放的自由度索引（与 [`condense`] 同一集合，未排序也可以）；
/// * `u` —— 长度 `n` 的端部位移；**只有保留分量 `u_a` 会被读取**（被释放分量
///   可以传入任意值，通常是 0）。
///
/// 返回按 `released` **升序去重后**排列的 `u_b`（长度 = 去重后的释放数）。
/// 它满足"释放自由度上的端力为零"：`K_bb·u_b + K_ba·u_a − f_b = 0`。
///
/// `K_bb` 奇异时返回 `INVALID_MODEL`（与 [`condense`] 同一口径，由调用方补充
/// 单元号与释放组合的诊断信息）。
pub fn released_displacements(
    k: &[f64],
    f: &[f64],
    released: &[usize],
    u: &[f64],
) -> Result<Vec<f64>> {
    let n = f.len();
    if k.len() != n * n || u.len() != n {
        return Err(FemError::Invalid(format!(
            "released_displacements: 维度不符（k: {}, f: {n}, u: {}）",
            k.len(),
            u.len()
        )));
    }
    let mut rel: Vec<usize> = released.to_vec();
    rel.sort_unstable();
    rel.dedup();
    if rel.iter().any(|&r| r >= n) {
        return Err(FemError::Invalid(
            "released_displacements: 释放自由度索引越界".into(),
        ));
    }
    let r = rel.len();
    if r == 0 {
        return Ok(Vec::new());
    }
    let kept: Vec<usize> = (0..n).filter(|i| !rel.contains(i)).collect();

    let mut kbb = vec![0.0; r * r];
    let mut rhs = vec![0.0; r];
    for (i, &ri) in rel.iter().enumerate() {
        rhs[i] = f[ri];
        for (j, &rj) in rel.iter().enumerate() {
            kbb[i * r + j] = k[ri * n + rj];
        }
        // rhs -= K_ba · u_a
        let mut s = 0.0;
        for &ka in &kept {
            s += k[ri * n + ka] * u[ka];
        }
        rhs[i] -= s;
    }
    solve_dense(&kbb, r, &mut rhs).map_err(|e| {
        FemError::Invalid(format!(
            "released_displacements: 被释放自由度的 K_bb 奇异（释放组合在单元内部构成机构）：{e}"
        ))
    })?;
    Ok(rhs)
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
        let expect = [[3.0, -3.0, 3.0], [-3.0, 3.0, -3.0], [3.0, -3.0, 3.0]];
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

    /// 矩阵凝聚用同一释放变换：`M_c = Tᵀ·M·T`，不是简单把释放行列清零。
    ///
    /// k = [[3, 1], [1, 2]]，释放 DOF 1：T = [1, −1/2]ᵀ。
    /// m = [[5, 6], [6, 7]] ⇒ M_c = 5 − 6 + 7/4 = 3/4。
    #[test]
    fn condense_matrix_transforms_by_release_operator() {
        let k = vec![3.0, 1.0, 1.0, 2.0];
        let m = vec![5.0, 6.0, 6.0, 7.0];
        let (mc, kept) = condense_matrix(&k, 2, &m, &[1]).unwrap();
        assert_eq!(kept, vec![0]);
        assert!((mc[0] - 0.75).abs() < 1e-12, "mc = {mc:?}");
        // 与用释放位移回代构造的 T 对拍：T = [1, -0.5]ᵀ
        let t = [1.0, -0.5];
        let expect =
            t[0] * m[0] * t[0] + t[0] * m[1] * t[1] + t[1] * m[2] * t[0] + t[1] * m[3] * t[1];
        assert!((mc[0] - expect).abs() < 1e-12);
    }

    #[test]
    fn condense_matrix_no_release_and_invalid_inputs() {
        let k = vec![1.0, 2.0, 3.0, 4.0];
        let m = vec![10.0, 20.0, 30.0, 40.0];
        let (mc, kept) = condense_matrix(&k, 2, &m, &[]).unwrap();
        assert_eq!(mc, m);
        assert_eq!(kept, vec![0, 1]);
        assert!(condense_matrix(&k, 2, &[1.0], &[]).is_err());
        assert!(condense_matrix(&k, 2, &m, &[2]).is_err());
    }

    #[test]
    fn condense_matrix_result_is_symmetric() {
        let k = vec![
            12.0, 6.0, -12.0, 6.0, //
            6.0, 4.0, -6.0, 2.0, //
            -12.0, -6.0, 12.0, -6.0, //
            6.0, 2.0, -6.0, 4.0,
        ];
        let m = vec![
            2.0, 0.5, 1.0, 0.0, //
            0.5, 3.0, 0.25, 1.0, //
            1.0, 0.25, 4.0, 0.5, //
            0.0, 1.0, 0.5, 2.0,
        ];
        let (mc, kept) = condense_matrix(&k, 4, &m, &[1]).unwrap();
        assert_eq!(kept, vec![0, 2, 3]);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    mc[i * 3 + j].to_bits(),
                    mc[j * 3 + i].to_bits(),
                    "对称矩阵凝聚后应逐位对称：({i},{j})"
                );
            }
        }
    }

    #[test]
    fn condense_matrix_preserves_exact_symmetry_under_ill_scaling() {
        let k = vec![
            1.2e10, 6.0e9, -1.2e10, 6.0e9, //
            6.0e9, 4.0e9, -6.0e9, 2.0e9, //
            -1.2e10, -6.0e9, 1.2e10, -6.0e9, //
            6.0e9, 2.0e9, -6.0e9, 4.0e9,
        ];
        let m = vec![
            3.6e5, 3.0e4, -3.6e5, 3.0e4, //
            3.0e4, 4.0e3, -3.0e4, -1.0e3, //
            -3.6e5, -3.0e4, 3.6e5, -3.0e4, //
            3.0e4, -1.0e3, -3.0e4, 4.0e3,
        ];
        let (mc, kept) = condense_matrix(&k, 4, &m, &[1]).unwrap();
        assert_eq!(kept, vec![0, 2, 3]);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    mc[i * 3 + j].to_bits(),
                    mc[j * 3 + i].to_bits(),
                    "大尺度差对称矩阵凝聚后应逐位对称：({i},{j})"
                );
            }
        }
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
