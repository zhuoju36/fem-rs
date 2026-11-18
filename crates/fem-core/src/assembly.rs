//! 全局矩阵装配：COO（三元组）累加器 → CSC（列压缩）存储。
//!
//! 为什么走 COO 再转 CSC：
//! 1. 单元贡献天然会重复写入同一 (i, j)（多个单元共享自由度）→ COO 允许重复；
//! 2. 转换到 CSC 时按 (列, 行) 排序并**自动累加重复项**，与有限元装配语义一致；
//! 3. CSC 是 `algebra_linear::SparseLu` 的输入格式。
//!
//! 参考：`russell_sparse` 文档亦把 COO 作为 FEM 装配的一等场景。

/// COO 三元组装配器。
#[derive(Debug, Clone)]
pub struct CooAssembler {
    /// 矩阵维数（方阵）
    pub n: usize,
    /// 非零项 (行, 列, 值)
    pub entries: Vec<(usize, usize, f64)>,
}

impl CooAssembler {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            entries: Vec::new(),
        }
    }

    /// 累加一个矩阵元素。
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        if v != 0.0 {
            self.entries.push((i, j, v));
        }
    }

    /// 转为 CSC 格式：返回 `(col_ptr, row_idx, values)`。
    ///
    /// 重复项按 (列, 行) 合并求和；每列内行索引升序（`SparseLu` 要求）。
    pub fn to_csc(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut sorted = self.entries.clone();
        sorted.sort_unstable_by(|a, b| (a.1, a.0).cmp(&(b.1, b.0)));

        let mut col_ptr = vec![0usize; self.n + 1];
        let mut row_idx: Vec<usize> = Vec::with_capacity(sorted.len());
        let mut values: Vec<f64> = Vec::with_capacity(sorted.len());

        let mut cur_col = 0usize;
        // 记录上一项所属的列：只有**同一列内**的相同行索引才可合并，
        // 否则会把下一列的首项错误地并到上一列末尾（曾导致矩阵被破坏）。
        let mut last_col: Option<usize> = None;
        for (r, c, v) in sorted {
            while cur_col < c {
                col_ptr[cur_col + 1] = row_idx.len();
                cur_col += 1;
            }
            if last_col == Some(c) && row_idx.last() == Some(&r) {
                // 同一 (行, 列) 的重复项累加
                *values.last_mut().expect("values 非空") += v;
            } else {
                row_idx.push(r);
                values.push(v);
            }
            last_col = Some(c);
        }
        while cur_col < self.n {
            col_ptr[cur_col + 1] = row_idx.len();
            cur_col += 1;
        }

        (col_ptr, row_idx, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_duplicate_entries() {
        let mut asm = CooAssembler::new(2);
        asm.add(0, 0, 2.0);
        asm.add(1, 1, 3.0);
        asm.add(0, 0, 1.0); // 重复项
        asm.add(1, 0, 1.0);

        let (col_ptr, row_idx, values) = asm.to_csc();
        assert_eq!(col_ptr, vec![0, 2, 3]);
        assert_eq!(row_idx, vec![0, 1, 1]);
        assert_eq!(values, vec![3.0, 1.0, 3.0]);
    }

    #[test]
    fn skips_zero_values() {
        let mut asm = CooAssembler::new(2);
        asm.add(0, 0, 0.0);
        let (col_ptr, row_idx, values) = asm.to_csc();
        assert_eq!(col_ptr, vec![0, 0, 0]);
        assert!(row_idx.is_empty());
        assert!(values.is_empty());
    }
}
