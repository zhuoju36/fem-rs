//! **对称稀疏超节点 LDLᵀ 分解**（左视超节点法，Supernodal Left-Looking `LDLᵀ`）。
//!
//! 刚度矩阵是对称的，用 `LDLᵀ` 而不是通用 `LU` 可以做到：
//!
//! * **存储减半**：只需矩阵的下三角（对称存储），且超节点内共享一份 `u32` 行索引；
//! * **分解运算量约减半**：只消去一半的项，超节点间用连续内存 SIMD 块更新替代逐项散加；
//! * 数值上更稳（无主元交换，支持 SPD 及带负主元的对称不定切线刚度，无需开方）。
//!
//! ## 算法
//!
//! 1. **符号分析（[`LdltSymbolic`]）**：
//!    - 由重排后的下三角模式计算消去树 `parent` 与精确列非零数 `lnz`（Davis 算法）；
//!    - 按 Liu–Ng–Peyton 充要判据（`parent[j] == j + 1 && lnz[j] == lnz[j + 1] + 1`）
//!      合并连续同模式列为**基本超节点**（宽度上限 `MAX_SNODE_W`），无需假设后序；
//!    - 一次消去树遍历生成每个超节点的升序 `u32` 行索引表，并预计算原 CSC 到 `l_val` 的散射映射。
//! 2. **左视超节点数值分解**：
//!    - 将输入矩阵下三角直接散入扁平 `l_val`（零 `aval` 副本、零面板拷贝）；
//!    - 用 Ng–Peyton 超节点列链表（`link_head / link_next / link_pos`）以 $O(\text{实际更新})$
//!      定位每个源超节点 `t < s`，对连续子块做原地 4 列展开 SIMD 乘减，对非连续子块先在
//!      小缓存内做连续 SIMD 累加再一次性散减；
//!    - 在 `l_val` 目标面板上原地完成稠密 `LDLᵀ` 分解。
//! 3. **非线性/P-Δ 符号复用**：
//!    - 同一稀疏模式重复分解时，只需调用一次 [`LdltSymbolic::analyze`]，后续迭代调用
//!      [`Ldlt::factorize_numeric`] 直接跳过消去树、超节点划分与索引映射。
//!
//! ## 约定
//!
//! 输入为 `n × n` 对称矩阵的**下三角 CSC**（`row >= col`，若含上三角项会被忽略），
//! 分解前按给定置换重排为 `A_p = P A Pᵀ`；求解时自动完成 `x = Pᵀ y` 的回代。

use crate::LinError;

/// 单个超节点的最大列宽（兼顾 SIMD 密度与对角上三角零浪费，约 < 16 KB L1 块）。
const MAX_SNODE_W: usize = 64;

/// 预计算的 `LDLᵀ` 符号结构（稀疏模式 + 置换 + 超节点划分 + CSC→`l_val` 映射）。
///
/// 在非线性 Newton 迭代、弧长法、施工阶段或 P-Δ 迭代中，当切线刚度矩阵的稀疏模式
/// 与排序置换保持不变时，可复用同一 [`LdltSymbolic`] 反复执行 [`Ldlt::factorize_numeric`]，
/// 彻底省去每轮重复的消去树构建、超节点识别与索引查找开销。
#[derive(Debug, Clone)]
pub struct LdltSymbolic {
    n: usize,
    perm: Vec<usize>,
    iperm: Vec<usize>,
    /// 严格下三角非零总数（与标量 `L` 非零数一致，用于诊断/基准对比）
    nnz_l: usize,
    /// 各超节点的起始列（长度 `n_snodes + 1`）
    s_col_ptr: Vec<usize>,
    /// 各超节点行模式在 `s_row_idx` 中的偏移（长度 `n_snodes + 1`）
    s_row_ptr: Vec<usize>,
    /// 超节点共享行索引（每超节点严格升序，前 `w_s` 项为对角块行 `j0..j1`）
    s_row_idx: Vec<u32>,
    /// 各超节点稠密块（列主序 `m_s × w_s`）在 `l_val` 中的起始偏移（长度 `n_snodes + 1`）
    s_val_ptr: Vec<usize>,
    /// 每列所属的超节点编号
    col_to_snode: Vec<usize>,
    /// 输入 CSC 长度校验指纹（原 `row_idx.len()`）
    input_nnz: usize,
    /// 输入 CSC 第 `p` 项映射到 `l_val` 的下标（上三角忽略项记为 `usize::MAX`）
    a_to_lval: Vec<usize>,
}

impl LdltSymbolic {
    /// 对给定下三角 CSC 稀疏模式与置换做一次符号分析。
    pub fn analyze(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        perm: Option<&[usize]>,
    ) -> Result<Self, LinError> {
        let mut sym = analyze_core(n, col_ptr, row_idx, perm, true)?;
        sym.input_nnz = row_idx.len();
        Ok(sym)
    }

    /// 矩阵维数 `n`。
    pub fn n(&self) -> usize {
        self.n
    }

    /// 严格下三角因子 `L` 的非零总数。
    pub fn nnz_l(&self) -> usize {
        self.nnz_l
    }

    /// 检查给定 CSC 模式是否与分析时的输入长度一致（调用方还需确保模式未变）。
    pub fn input_nnz(&self) -> usize {
        self.input_nnz
    }
}

/// 对称稀疏超节点 `LDLᵀ` 分解结果。
pub struct Ldlt {
    n: usize,
    /// 排序：`perm[new] = old`
    perm: Vec<usize>,
    /// 逆排序：`iperm[old] = new`
    iperm: Vec<usize>,
    /// 严格下三角非零总数
    nnz_l: usize,
    /// 超节点列划分（长度 `n_snodes + 1`）
    s_col_ptr: Vec<usize>,
    /// 超节点行索引偏移（长度 `n_snodes + 1`）
    s_row_ptr: Vec<usize>,
    /// 超节点共享 `u32` 行索引
    s_row_idx: Vec<u32>,
    /// 超节点数值块偏移（长度 `n_snodes + 1`）
    s_val_ptr: Vec<usize>,
    /// 超节点列主序数值块（每块大小 `m_s × w_s`，严格下三角存 `L` 的对应列）
    l_val: Vec<f64>,
    /// 对角因子 `D`
    d: Vec<f64>,
}

impl Ldlt {
    /// 一次性完成符号分析与数值分解。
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
        if row_idx.len() != values.len() {
            return Err(LinError::Dimension("LDL^T: 输入维度不符".into()));
        }
        // 单次分解无需构造 `a_to_lval` 数组：直接按 supernode 散射 values，省去 O(nnz(A)) 内存
        let sym = analyze_core(n, col_ptr, row_idx, perm, false)?;
        let total_lval = *sym.s_val_ptr.last().unwrap_or(&0);
        let mut l_val = vec![0.0f64; total_lval];

        // 直接将原下三角 CSC 散入 `l_val` 对应超节点列
        for c in 0..n {
            let range = col_ptr[c]..col_ptr[c + 1];
            let ic = sym.iperm[c];
            for (&r, &val) in row_idx[range.clone()].iter().zip(&values[range]) {
                if r < c {
                    continue;
                }
                let ir = sym.iperm[r];
                let (row_new, col_new) = if ir >= ic { (ir, ic) } else { (ic, ir) };
                let s = sym.col_to_snode[col_new];
                let j0 = sym.s_col_ptr[s];
                let rp0 = sym.s_row_ptr[s];
                let rp1 = sym.s_row_ptr[s + 1];
                let m_s = rp1 - rp0;
                let local_c = col_new - j0;
                let local_r = if row_new < sym.s_col_ptr[s + 1] {
                    row_new - j0
                } else {
                    sym.s_row_idx[rp0..rp1]
                        .binary_search(&(row_new as u32))
                        .expect("LDL^T: 符号模式缺失输入矩阵非零项")
                };
                l_val[sym.s_val_ptr[s] + local_c * m_s + local_r] += val;
            }
        }

        let d = factorize_supernodal_in_place(
            sym.n,
            &sym.s_col_ptr,
            &sym.s_row_ptr,
            &sym.s_row_idx,
            &sym.s_val_ptr,
            &sym.col_to_snode,
            &mut l_val,
        )?;

        Ok(Self {
            n: sym.n,
            perm: sym.perm,
            iperm: sym.iperm,
            nnz_l: sym.nnz_l,
            s_col_ptr: sym.s_col_ptr,
            s_row_ptr: sym.s_row_ptr,
            s_row_idx: sym.s_row_idx,
            s_val_ptr: sym.s_val_ptr,
            l_val,
            d,
        })
    }

    /// 复用已分析的 [`LdltSymbolic`]，仅对新数值 `values` 执行超节点数值分解。
    ///
    /// 调用方必须保证 `values` 对应的 `(col_ptr, row_idx)` 与创建 `sym` 时完全一致。
    pub fn factorize_numeric(sym: &LdltSymbolic, values: &[f64]) -> Result<Self, LinError> {
        if values.len() != sym.a_to_lval.len() {
            return Err(LinError::Dimension(
                "LDL^T: 数值数组长度与符号分析不匹配".into(),
            ));
        }
        let total_lval = *sym.s_val_ptr.last().unwrap_or(&0);
        let mut l_val = vec![0.0f64; total_lval];
        for (&dst, &val) in sym.a_to_lval.iter().zip(values) {
            if dst != usize::MAX {
                l_val[dst] += val;
            }
        }

        let d = factorize_supernodal_in_place(
            sym.n,
            &sym.s_col_ptr,
            &sym.s_row_ptr,
            &sym.s_row_idx,
            &sym.s_val_ptr,
            &sym.col_to_snode,
            &mut l_val,
        )?;

        Ok(Self {
            n: sym.n,
            perm: sym.perm.clone(),
            iperm: sym.iperm.clone(),
            nnz_l: sym.nnz_l,
            s_col_ptr: sym.s_col_ptr.clone(),
            s_row_ptr: sym.s_row_ptr.clone(),
            s_row_idx: sym.s_row_idx.clone(),
            s_val_ptr: sym.s_val_ptr.clone(),
            l_val,
            d,
        })
    }

    /// 对角因子（诊断用）。
    pub fn diagonal(&self) -> &[f64] {
        &self.d
    }

    /// `L` 的严格下三角非零总数（诊断/性能用）。
    pub fn nnz_l(&self) -> usize {
        self.nnz_l
    }

    /// 求解 `A X = B`（`B` 原地被 `X` 覆盖）。
    ///
    /// `nrhs` 是右端项列数，`b` 按**列主序**存放：第 `j` 列位于
    /// `b[j * n .. (j + 1) * n]`。单列解就是 `nrhs = 1`；因子只分解一次。
    pub fn solve(&self, b: &mut [f64], nrhs: usize) -> Result<(), LinError> {
        let mut scratch = Vec::new();
        self.solve_with_scratch(b, nrhs, &mut scratch)
    }

    /// 求解 `A X = B`（`B` 原地被 `X` 覆盖），复用调用方提供的 `scratch`
    /// 缓冲区；同一因子上的多列会逐列复用同一份 scratch。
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

    /// 求解单列；只做前代/回代。多列路径逐列调用它，因子不重新分解。
    fn solve_column_with_scratch(
        &self,
        b: &mut [f64],
        scratch: &mut Vec<f64>,
    ) -> Result<(), LinError> {
        let n = self.n;
        if b.len() != n {
            return Err(LinError::Dimension("LDL^T: 右端项长度不符".into()));
        }
        scratch.resize(n, 0.0);
        let y = &mut scratch[..n];

        // 重排：y = P b
        for (y_new, &old) in y.iter_mut().zip(&self.perm) {
            *y_new = b[old];
        }

        let n_snodes = self.s_col_ptr.len() - 1;

        // 1) 前代 L z = y
        for s in 0..n_snodes {
            let j0 = self.s_col_ptr[s];
            let j1 = self.s_col_ptr[s + 1];
            let w_s = j1 - j0;
            let rp0 = self.s_row_ptr[s];
            let rp1 = self.s_row_ptr[s + 1];
            let m_s = rp1 - rp0;
            let v0 = self.s_val_ptr[s];

            if w_s == 1 {
                let y0 = y[j0];
                if y0 == 0.0 {
                    continue;
                }
                let off_rows = &self.s_row_idx[(rp0 + 1)..rp1];
                let off_vals = &self.l_val[(v0 + 1)..(v0 + m_s)];
                for (&r, &lv) in off_rows.iter().zip(off_vals) {
                    y[r as usize] -= lv * y0;
                }
                continue;
            }

            // 1a) 对角块单位下三角前代
            for c in 0..w_s {
                let yc = y[j0 + c];
                if yc == 0.0 {
                    continue;
                }
                let col_off = v0 + c * m_s;
                let l_diag_sub = &self.l_val[(col_off + c + 1)..(col_off + w_s)];
                let y_diag_sub = &mut y[(j0 + c + 1)..j1];
                for (yv, &lv) in y_diag_sub.iter_mut().zip(l_diag_sub) {
                    *yv -= lv * yc;
                }
            }

            // 1b) 非对角块更新（支持连续行号 SIMD 快速路径）
            if w_s < m_s {
                let off_len = m_s - w_s;
                let off_rows = &self.s_row_idx[(rp0 + w_s)..rp1];
                let r_first = off_rows[0] as usize;
                let r_last = off_rows[off_len - 1] as usize;
                if r_last - r_first + 1 == off_len {
                    let (y_head, y_tail) = y.split_at_mut(r_first);
                    let y_sub = &mut y_tail[..off_len];
                    for c in 0..w_s {
                        let yc = y_head[j0 + c];
                        if yc == 0.0 {
                            continue;
                        }
                        let col_sub = &self.l_val[(v0 + c * m_s + w_s)..(v0 + c * m_s + m_s)];
                        for (yv, &lv) in y_sub.iter_mut().zip(col_sub) {
                            *yv -= lv * yc;
                        }
                    }
                } else {
                    for c in 0..w_s {
                        let yc = y[j0 + c];
                        if yc == 0.0 {
                            continue;
                        }
                        let col_sub = &self.l_val[(v0 + c * m_s + w_s)..(v0 + c * m_s + m_s)];
                        for (&r, &lv) in off_rows.iter().zip(col_sub) {
                            y[r as usize] -= lv * yc;
                        }
                    }
                }
            }
        }

        // 2) 对角缩放 D
        for (yj, &dj) in y.iter_mut().zip(&self.d) {
            *yj /= dj;
        }

        // 3) 回代 Lᵀ x = y
        for s in (0..n_snodes).rev() {
            let j0 = self.s_col_ptr[s];
            let j1 = self.s_col_ptr[s + 1];
            let w_s = j1 - j0;
            let rp0 = self.s_row_ptr[s];
            let rp1 = self.s_row_ptr[s + 1];
            let m_s = rp1 - rp0;
            let v0 = self.s_val_ptr[s];

            if w_s == 1 {
                let mut acc = y[j0];
                let off_rows = &self.s_row_idx[(rp0 + 1)..rp1];
                let off_vals = &self.l_val[(v0 + 1)..(v0 + m_s)];
                for (&r, &lv) in off_rows.iter().zip(off_vals) {
                    acc -= lv * y[r as usize];
                }
                y[j0] = acc;
                continue;
            }

            // 3a) 非对角块点积
            if w_s < m_s {
                let off_len = m_s - w_s;
                let off_rows = &self.s_row_idx[(rp0 + w_s)..rp1];
                let r_first = off_rows[0] as usize;
                let r_last = off_rows[off_len - 1] as usize;
                if r_last - r_first + 1 == off_len {
                    let (y_head, y_tail) = y.split_at_mut(r_first);
                    let y_sub = &y_tail[..off_len];
                    for c in 0..w_s {
                        let col_sub = &self.l_val[(v0 + c * m_s + w_s)..(v0 + c * m_s + m_s)];
                        let mut acc = 0.0;
                        for (&yv, &lv) in y_sub.iter().zip(col_sub) {
                            acc += lv * yv;
                        }
                        y_head[j0 + c] -= acc;
                    }
                } else {
                    for c in 0..w_s {
                        let col_sub = &self.l_val[(v0 + c * m_s + w_s)..(v0 + c * m_s + m_s)];
                        let mut acc = 0.0;
                        for (&r, &lv) in off_rows.iter().zip(col_sub) {
                            acc += lv * y[r as usize];
                        }
                        y[j0 + c] -= acc;
                    }
                }
            }

            // 3b) 对角块单位上三角回代
            for c in (0..w_s).rev() {
                let col_off = v0 + c * m_s;
                let l_diag_sub = &self.l_val[(col_off + c + 1)..(col_off + w_s)];
                let mut acc = y[j0 + c];
                for (&yv, &lv) in y[(j0 + c + 1)..j1].iter().zip(l_diag_sub) {
                    acc -= lv * yv;
                }
                y[j0 + c] = acc;
            }
        }

        // 逆置换：x = Pᵀ y
        for (b_old, &new) in b.iter_mut().zip(&self.iperm) {
            *b_old = y[new];
        }
        Ok(())
    }
}

/// 符号分析核心：消去树 + 精确列非零数 + 基本超节点划分 + 超节点行模式 + 可选 CSC 散射表。
fn analyze_core(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    perm: Option<&[usize]>,
    build_scatter_map: bool,
) -> Result<LdltSymbolic, LinError> {
    if n == 0 || col_ptr.len() != n + 1 {
        return Err(LinError::Dimension("LDL^T: 输入维度不符".into()));
    }
    if n > u32::MAX as usize {
        return Err(LinError::Dimension(
            "LDL^T: 自由度数超出 u32 索引上限".into(),
        ));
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

    // 1) 重排后的下三角 CSR 模式（仅存索引，不含 f64 值）
    let mut arow = vec![0usize; n + 1];
    for c in 0..n {
        let ic = iperm[c];
        for &r in &row_idx[col_ptr[c]..col_ptr[c + 1]] {
            if r < c {
                continue;
            }
            let ir = iperm[r];
            arow[ir.max(ic) + 1] += 1;
        }
    }
    for i in 0..n {
        arow[i + 1] += arow[i];
    }
    let mut acol = vec![0u32; arow[n]];
    let mut next = arow[..n].to_vec();
    for c in 0..n {
        let ic = iperm[c];
        for &r in &row_idx[col_ptr[c]..col_ptr[c + 1]] {
            if r < c {
                continue;
            }
            let ir = iperm[r];
            let (row_new, col_new) = if ir >= ic { (ir, ic) } else { (ic, ir) };
            let pos = next[row_new];
            acol[pos] = col_new as u32;
            next[row_new] = pos + 1;
        }
    }

    // 2) Davis 符号分析：一次扫描同步求消去树 `parent` 与精确列非零数 `lnz`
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
    let nnz_l: usize = lnz.iter().sum();

    // 3) 基本超节点检测（Liu–Ng–Peyton 充要判据：parent[j-1] == j && lnz[j-1] == lnz[j] + 1）
    let mut s_col_ptr: Vec<usize> = Vec::with_capacity(n / 2 + 2);
    let mut col_to_snode = vec![0usize; n];
    s_col_ptr.push(0);
    for j in 0..n {
        let cur_start = *s_col_ptr.last().unwrap();
        let merge = j > 0
            && parent[j - 1] == j
            && lnz[j - 1] == lnz[j] + 1
            && (j - cur_start) < MAX_SNODE_W;
        if !merge && j > 0 {
            s_col_ptr.push(j);
        }
        col_to_snode[j] = s_col_ptr.len() - 1;
    }
    s_col_ptr.push(n);
    let n_snodes = s_col_ptr.len() - 1;

    // 4) 按超节点首列精确分配行索引表与数值块偏移
    let mut s_row_ptr = vec![0usize; n_snodes + 1];
    let mut s_val_ptr = vec![0usize; n_snodes + 1];
    for s in 0..n_snodes {
        let j0 = s_col_ptr[s];
        let j1 = s_col_ptr[s + 1];
        let w_s = j1 - j0;
        let m_s = lnz[j0] + 1;
        s_row_ptr[s + 1] = s_row_ptr[s] + m_s;
        s_val_ptr[s + 1] = s_val_ptr[s] + m_s * w_s;
    }
    let mut s_row_idx = vec![0u32; s_row_ptr[n_snodes]];
    let mut cursor = vec![0usize; n_snodes];
    for s in 0..n_snodes {
        let rp0 = s_row_ptr[s];
        s_row_idx[rp0] = s_col_ptr[s] as u32;
        cursor[s] = rp0 + 1;
    }

    // 一次消去树扫描按严格升序写入每个超节点的全部行索引
    flag.fill(usize::MAX);
    for k in 0..n {
        flag[k] = k;
        for &col_u32 in &acol[arow[k]..arow[k + 1]] {
            let i = col_u32 as usize;
            if i >= k {
                continue;
            }
            let mut cur = i;
            while flag[cur] != k {
                flag[cur] = k;
                let s = col_to_snode[cur];
                if s_col_ptr[s] == cur {
                    let pos = cursor[s];
                    s_row_idx[pos] = k as u32;
                    cursor[s] = pos + 1;
                }
                cur = parent[cur];
            }
        }
    }
    debug_assert!((0..n_snodes).all(|s| cursor[s] == s_row_ptr[s + 1]));

    // 5) 可选：构建 CSC→l_val 直接散射表，供非线性/P-Δ 重复数值分解复用
    let a_to_lval = if build_scatter_map {
        let mut map = vec![usize::MAX; row_idx.len()];
        for c in 0..n {
            let ic = iperm[c];
            for p in col_ptr[c]..col_ptr[c + 1] {
                let r = row_idx[p];
                if r < c {
                    continue;
                }
                let ir = iperm[r];
                let (row_new, col_new) = if ir >= ic { (ir, ic) } else { (ic, ir) };
                let s = col_to_snode[col_new];
                let j0 = s_col_ptr[s];
                let rp0 = s_row_ptr[s];
                let rp1 = s_row_ptr[s + 1];
                let m_s = rp1 - rp0;
                let local_c = col_new - j0;
                let local_r = if row_new < s_col_ptr[s + 1] {
                    row_new - j0
                } else {
                    s_row_idx[rp0..rp1]
                        .binary_search(&(row_new as u32))
                        .expect("LDL^T: 符号模式缺失输入矩阵非零项")
                };
                map[p] = s_val_ptr[s] + local_c * m_s + local_r;
            }
        }
        map
    } else {
        Vec::new()
    };

    Ok(LdltSymbolic {
        n,
        perm,
        iperm,
        nnz_l,
        s_col_ptr,
        s_row_ptr,
        s_row_idx,
        s_val_ptr,
        col_to_snode,
        input_nnz: row_idx.len(),
        a_to_lval,
    })
}

/// 左视超节点原地数值分解：`l_val` 初始已填入 `A_p` 下三角，分解后原地覆写为 `L` 因子并返回 `D`。
fn factorize_supernodal_in_place(
    n: usize,
    s_col_ptr: &[usize],
    s_row_ptr: &[usize],
    s_row_idx: &[u32],
    s_val_ptr: &[usize],
    col_to_snode: &[usize],
    l_val: &mut [f64],
) -> Result<Vec<f64>, LinError> {
    let n_snodes = s_col_ptr.len() - 1;
    let mut d = vec![0.0f64; n];

    // Ng–Peyton 超节点列链表：link_head[s] 串联所有下一步更新目标为 s 的源超节点 t < s
    let mut link_head = vec![usize::MAX; n_snodes];
    let mut link_next = vec![usize::MAX; n_snodes];
    let mut link_pos = vec![0usize; n_snodes];

    let mut row_map = vec![0usize; n];
    let mut rel: Vec<usize> = Vec::with_capacity(256);
    let mut buf: Vec<f64> = Vec::new();
    let mut col_scales: Vec<f64> = Vec::with_capacity(MAX_SNODE_W);

    for s in 0..n_snodes {
        let j0 = s_col_ptr[s];
        let j1 = s_col_ptr[s + 1];
        let w_s = j1 - j0;
        let rp0 = s_row_ptr[s];
        let rp1 = s_row_ptr[s + 1];
        let m_s = rp1 - rp0;
        let v0_s = s_val_ptr[s];
        let v1_s = s_val_ptr[s + 1];

        // 切分 l_val：左侧只读已完成的 t < s，右侧原地更新当前目标超节点 s
        let (l_done, l_rest) = l_val.split_at_mut(v0_s);
        let panel = &mut l_rest[..(v1_s - v0_s)];

        // 只有在确实有源超节点更新 s 时才写入 row_map
        let mut t = link_head[s];
        if t != usize::MAX {
            for (local_r, &row_u32) in s_row_idx[rp0..rp1].iter().enumerate() {
                row_map[row_u32 as usize] = local_r;
            }
        }

        while t != usize::MAX {
            let next_t = link_next[t];
            let tj0 = s_col_ptr[t];
            let tj1 = s_col_ptr[t + 1];
            let w_t = tj1 - tj0;
            let trp0 = s_row_ptr[t];
            let trp1 = s_row_ptr[t + 1];
            let m_t = trp1 - trp0;
            let tv0 = s_val_ptr[t];
            let t_rows = &s_row_idx[trp0..trp1];

            let p0 = link_pos[t];
            let mut p1 = p0 + 1;
            while p1 < m_t && (t_rows[p1] as usize) < j1 {
                p1 += 1;
            }
            let k_rows = p1 - p0;
            let rem = m_t - p0;

            if w_t == 1 && k_rows == 1 {
                // 标量超节点更新单目标列快速路径（零缓存开销，适合桁架/链状模型）
                let col_u = (t_rows[p0] as usize) - j0;
                let src = &l_done[(tv0 + p0)..(tv0 + m_t)];
                let scale = src[0] * d[tj0];
                if scale != 0.0 {
                    let dst = &mut panel[(col_u * m_s)..((col_u + 1) * m_s)];
                    for (&r_u32, &sv) in t_rows[p0..m_t].iter().zip(src) {
                        dst[row_map[r_u32 as usize]] -= scale * sv;
                    }
                }
            } else {
                rel.clear();
                rel.extend(t_rows[p0..m_t].iter().map(|&r| row_map[r as usize]));
                let is_contiguous = rel[rem - 1] - rel[0] + 1 == rem;

                if is_contiguous {
                    // 连续子块快速路径：直接在 panel 上做 4 列展开 SIMD 乘减（零临时缓冲、零散射）
                    let r_base = rel[0];
                    for u in 0..k_rows {
                        let col_u = (t_rows[p0 + u] as usize) - j0;
                        let dst =
                            &mut panel[(col_u * m_s + r_base + u)..(col_u * m_s + r_base + rem)];
                        let mut c = 0usize;
                        while c + 4 <= w_t {
                            let c0 = tv0 + c * m_t + p0 + u;
                            let c1 = c0 + m_t;
                            let c2 = c1 + m_t;
                            let c3 = c2 + m_t;
                            let a0 = l_done[c0] * d[tj0 + c];
                            let a1 = l_done[c1] * d[tj0 + c + 1];
                            let a2 = l_done[c2] * d[tj0 + c + 2];
                            let a3 = l_done[c3] * d[tj0 + c + 3];
                            let len = rem - u;
                            let s0 = &l_done[c0..(c0 + len)];
                            let s1 = &l_done[c1..(c1 + len)];
                            let s2 = &l_done[c2..(c2 + len)];
                            let s3 = &l_done[c3..(c3 + len)];
                            for (dv, (((&v0, &v1), &v2), &v3)) in
                                dst.iter_mut().zip(s0.iter().zip(s1).zip(s2).zip(s3))
                            {
                                *dv -= a0 * v0 + a1 * v1 + a2 * v2 + a3 * v3;
                            }
                            c += 4;
                        }
                        while c < w_t {
                            let c0 = tv0 + c * m_t + p0 + u;
                            let a0 = l_done[c0] * d[tj0 + c];
                            if a0 != 0.0 {
                                let s0 = &l_done[c0..(c0 + rem - u)];
                                for (dv, &v0) in dst.iter_mut().zip(s0) {
                                    *dv -= a0 * v0;
                                }
                            }
                            c += 1;
                        }
                    }
                } else if w_t == 1 {
                    // 单源列多目标行：直接散减，省去 buf 置零与回写
                    let src = &l_done[(tv0 + p0)..(tv0 + m_t)];
                    let d0 = d[tj0];
                    for u in 0..k_rows {
                        let scale = src[u] * d0;
                        if scale == 0.0 {
                            continue;
                        }
                        let col_u = (t_rows[p0 + u] as usize) - j0;
                        let dst = &mut panel[(col_u * m_s)..((col_u + 1) * m_s)];
                        for (&r_loc, &sv) in rel[u..rem].iter().zip(&src[u..rem]) {
                            dst[r_loc] -= scale * sv;
                        }
                    }
                } else {
                    // 通用非连续超节点更新：先在连续 buf 内做 4 列展开 SIMD 乘加，再一次性散减到 panel
                    let need = k_rows * rem;
                    if buf.len() < need {
                        buf.resize(need, 0.0);
                    }
                    let acc = &mut buf[..need];
                    for u in 0..k_rows {
                        let b_u = &mut acc[(u * rem + u)..((u + 1) * rem)];
                        b_u.fill(0.0);
                        let mut c = 0usize;
                        while c + 4 <= w_t {
                            let c0 = tv0 + c * m_t + p0 + u;
                            let c1 = c0 + m_t;
                            let c2 = c1 + m_t;
                            let c3 = c2 + m_t;
                            let a0 = l_done[c0] * d[tj0 + c];
                            let a1 = l_done[c1] * d[tj0 + c + 1];
                            let a2 = l_done[c2] * d[tj0 + c + 2];
                            let a3 = l_done[c3] * d[tj0 + c + 3];
                            let len = rem - u;
                            let s0 = &l_done[c0..(c0 + len)];
                            let s1 = &l_done[c1..(c1 + len)];
                            let s2 = &l_done[c2..(c2 + len)];
                            let s3 = &l_done[c3..(c3 + len)];
                            for (bv, (((&v0, &v1), &v2), &v3)) in
                                b_u.iter_mut().zip(s0.iter().zip(s1).zip(s2).zip(s3))
                            {
                                *bv += a0 * v0 + a1 * v1 + a2 * v2 + a3 * v3;
                            }
                            c += 4;
                        }
                        while c < w_t {
                            let c0 = tv0 + c * m_t + p0 + u;
                            let a0 = l_done[c0] * d[tj0 + c];
                            if a0 != 0.0 {
                                let s0 = &l_done[c0..(c0 + rem - u)];
                                for (bv, &v0) in b_u.iter_mut().zip(s0) {
                                    *bv += a0 * v0;
                                }
                            }
                            c += 1;
                        }
                    }
                    // 一次性散减到 panel
                    for u in 0..k_rows {
                        let col_u = (t_rows[p0 + u] as usize) - j0;
                        let dst = &mut panel[(col_u * m_s)..((col_u + 1) * m_s)];
                        let b_u = &acc[(u * rem + u)..((u + 1) * rem)];
                        for (&r_loc, &bv) in rel[u..rem].iter().zip(b_u) {
                            dst[r_loc] -= bv;
                        }
                    }
                }
            }

            // 将源超节点 t 挂接到其下一个目标超节点
            if p1 < m_t {
                link_pos[t] = p1;
                let next_s = col_to_snode[t_rows[p1] as usize];
                link_next[t] = link_head[next_s];
                link_head[next_s] = t;
            }
            t = next_t;
        }

        // 在当前超节点面板 panel（m_s × w_s）上原地做稠密 LDLᵀ 分解
        for c in 0..w_s {
            let k = j0 + c;
            let col_start = c * m_s;
            let dkk = panel[col_start + c];
            if !dkk.is_finite() || dkk.abs() < 1e-300 {
                return Err(LinError::Dense(format!(
                    "LDL^T: 第 {k} 个主元无效或为零（d={dkk}，矩阵奇异或含非有限值）"
                )));
            }
            d[k] = dkk;

            // 先保存未缩放的面板行 panel[c2, c]（= L(c2, c) * d[k]），再对第 c 列做除以 dkk
            col_scales.clear();
            for c2 in (c + 1)..w_s {
                col_scales.push(panel[col_start + c2]);
            }

            let inv_d = 1.0 / dkk;
            let (col_c_slice, trailing) = panel.split_at_mut((c + 1) * m_s);
            let l_col_c = &mut col_c_slice[(col_start + c + 1)..(col_start + m_s)];
            for lv in l_col_c.iter_mut() {
                *lv *= inv_d;
                if !lv.is_finite() {
                    return Err(LinError::Dense(format!(
                        "LDL^T: 第 {k} 列消去时出现非有限值（矩阵可能非正定或含非有限项）"
                    )));
                }
            }

            // 用第 c 列更新同面板右侧列 (c+1)..w_s（纯连续 SIMD 乘减）
            let l_col_c_ro = &col_c_slice[col_start..(col_start + m_s)];
            for (idx, &scale) in col_scales.iter().enumerate() {
                if scale == 0.0 {
                    continue;
                }
                let c2 = c + 1 + idx;
                let dst = &mut trailing[(idx * m_s + c2)..((idx + 1) * m_s)];
                let src = &l_col_c_ro[c2..m_s];
                for (dv, &sv) in dst.iter_mut().zip(src) {
                    *dv -= scale * sv;
                }
            }
        }

        // 将当前超节点 s 挂接到其首个非对角目标超节点
        if w_s < m_s {
            link_pos[s] = w_s;
            let first_target = col_to_snode[s_row_idx[rp0 + w_s] as usize];
            link_next[s] = link_head[first_target];
            link_head[first_target] = s;
        }
    }

    Ok(d)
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

    /// 重建检验：由超节点 L、D 重构的矩阵必须等于原矩阵（逐项）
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
        let n_snodes = f.s_col_ptr.len() - 1;
        for s in 0..n_snodes {
            let j0 = f.s_col_ptr[s];
            let j1 = f.s_col_ptr[s + 1];
            let rp0 = f.s_row_ptr[s];
            let rp1 = f.s_row_ptr[s + 1];
            let m_s = rp1 - rp0;
            let v0 = f.s_val_ptr[s];
            for c in 0..(j1 - j0) {
                let k = j0 + c;
                let mut entries: Vec<(usize, f64)> = vec![(k, 1.0)];
                for r in (c + 1)..m_s {
                    entries.push((f.s_row_idx[rp0 + r] as usize, f.l_val[v0 + c * m_s + r]));
                }
                for &(i, li) in &entries {
                    for &(j, lj) in &entries {
                        got[i * n + j] += li * f.d[k] * lj;
                    }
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

    /// 随机 SPD（B + nI）与稠密解一致；带置换与符号复用也要一致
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
        let mut scratch = Vec::new();
        for (pi, perm) in perms.iter().enumerate() {
            let ldlt = Ldlt::factorize(n, &col_ptr, &row_idx, &values, perm.as_deref()).unwrap();
            let mut b = rhs.clone();
            ldlt.solve_with_scratch(&mut b, 1, &mut scratch).unwrap();
            for i in 0..n {
                assert!(
                    (b[i] - expect[i]).abs() <= 1e-9 * (1.0 + expect[i].abs()),
                    "置换 #{pi} 的第 {i} 个分量：{} vs {}",
                    b[i],
                    expect[i]
                );
            }

            // 同步验证符号复用路径（LdltSymbolic::analyze + Ldlt::factorize_numeric）
            let sym = LdltSymbolic::analyze(n, &col_ptr, &row_idx, perm.as_deref()).unwrap();
            let ldlt2 = Ldlt::factorize_numeric(&sym, &values).unwrap();
            assert_eq!(ldlt2.nnz_l(), ldlt.nnz_l());
            let mut b2 = rhs.clone();
            ldlt2.solve_with_scratch(&mut b2, 1, &mut scratch).unwrap();
            for i in 0..n {
                assert_eq!(
                    b2[i].to_bits(),
                    b[i].to_bits(),
                    "符号复用解与一次性分解应逐位一致"
                );
            }
        }
    }

    /// 块状 3-DOF/节点对称不定矩阵：触发多列超节点与负主元路径，对比稠密基准解
    #[test]
    fn supernodal_indefinite_block_matrix_matches_dense() {
        let n_nodes = 12usize;
        let ndf = 3usize;
        let n = n_nodes * ndf;
        let mut a = vec![0.0f64; n * n];
        let mut seed = 0x5EED_CAFEu64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (u32::MAX as f64) - 0.5
        };
        // 3x4 网格拓扑，每节点 3 DOF（天然产生宽度 >= 3 的超节点）
        let id = |x: usize, y: usize| y * 3 + x;
        for y in 0..4 {
            for x in 0..3 {
                let u = id(x, y);
                for r in 0..ndf {
                    for c in r..ndf {
                        let v = if r == c {
                            let sign = if (u + r) % 5 == 0 { -1.0 } else { 1.0 };
                            sign * (8.0 + rnd().abs() * 2.0)
                        } else {
                            rnd() * 0.4
                        };
                        a[(u * ndf + r) * n + (u * ndf + c)] = v;
                        a[(u * ndf + c) * n + (u * ndf + r)] = v;
                    }
                }
                for &(nx, ny) in &[(x + 1, y), (x, y + 1)] {
                    if nx < 3 && ny < 4 {
                        let v_node = id(nx, ny);
                        for r in 0..ndf {
                            for c in 0..ndf {
                                let v = rnd() * 0.5;
                                a[(u * ndf + r) * n + (v_node * ndf + c)] = v;
                                a[(v_node * ndf + c) * n + (u * ndf + r)] = v;
                            }
                        }
                    }
                }
            }
        }
        let (col_ptr, row_idx, values) = lower_csc(n, &a);
        let adj = crate::ordering::node_graph(n, ndf, &col_ptr, &row_idx);
        let node_ord = crate::ordering::min_degree_order(n_nodes, &adj);
        let perm = crate::ordering::node_order_to_dof(&node_ord, ndf);

        let sym = LdltSymbolic::analyze(n, &col_ptr, &row_idx, Some(&perm)).unwrap();
        let ldlt = Ldlt::factorize_numeric(&sym, &values).unwrap();
        // 确认确实形成了多列超节点
        assert!(
            ldlt.s_col_ptr.len() - 1 < n,
            "3-DOF/节点块矩阵应合并为超节点"
        );
        // 确认保留了负主元
        let neg_cnt = ldlt.diagonal().iter().filter(|&&x| x < 0.0).count();
        assert!(neg_cnt > 0, "不定矩阵应存在负主元");

        let rhs: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.25).collect();
        let expect = dense_solve_for_test(&a, n, &rhs);
        let mut x = rhs.clone();
        ldlt.solve(&mut x, 1).unwrap();
        for i in 0..n {
            assert!(
                (x[i] - expect[i]).abs() <= 1e-10 * (1.0 + expect[i].abs()),
                "x[{i}] = {} vs {}",
                x[i],
                expect[i]
            );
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
