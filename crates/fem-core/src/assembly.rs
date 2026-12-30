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

    /// 预留容量的 COO 装配器，避免装配主循环中 `Vec` 多次翻倍扩容与拷贝。
    pub fn with_capacity(n: usize, capacity: usize) -> Self {
        Self {
            n,
            entries: Vec::with_capacity(capacity),
        }
    }

    /// 累加一个矩阵元素。
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        if v != 0.0 {
            self.entries.push((i, j, v));
        }
    }

    /// 借用形式转为 CSC 格式：返回 `(col_ptr, row_idx, values)`。
    ///
    /// 使用 `O(N + E)` 按列分桶计数排序 + 列内原地排序去重（每列长度通常仅 10–40），
    /// 避免整表 `O(E log E)` 排序与重复容量浪费；每列内行索引严格升序。
    pub fn to_csc(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        csc_from_triples(self.n, self.entries.iter().copied())
    }

    /// **v0.3.8 逐位兼容**的 CSC 转换：整表按 `(列, 行)` 不稳定排序后合并重复项。
    ///
    /// 新 `into_csc` 用按列分桶稳定排序，重复项的累加顺序与旧版不同，会改变
    /// 旧模型末位浮点结果。仅旧模型兼容路径使用本方法。
    pub fn to_csc_legacy(&self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut sorted = self.entries.clone();
        sorted.sort_unstable_by_key(|a| (a.1, a.0));

        let mut col_ptr = vec![0usize; self.n + 1];
        let mut row_idx: Vec<usize> = Vec::with_capacity(sorted.len());
        let mut values: Vec<f64> = Vec::with_capacity(sorted.len());

        let mut cur_col = 0usize;
        let mut last_col: Option<usize> = None;
        for (r, c, v) in sorted {
            while cur_col < c {
                col_ptr[cur_col + 1] = row_idx.len();
                cur_col += 1;
            }
            if last_col == Some(c) && row_idx.last() == Some(&r) {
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

    /// 消费形式转为 CSC 格式：按列散射后立即释放 24 B/项 的原始 COO 三元组，
    /// 显著降低大型模型的装配峰值内存（零整表 `.clone()`）。
    pub fn into_csc(self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let n = self.n;
        let len = self.entries.len();
        if n == 0 || len == 0 {
            return (vec![0usize; n + 1], Vec::new(), Vec::new());
        }
        let mut col_ptr = vec![0usize; n + 1];
        for &(_, c, _) in &self.entries {
            col_ptr[c + 1] += 1;
        }
        for c in 0..n {
            col_ptr[c + 1] += col_ptr[c];
        }
        let mut buckets: Vec<(usize, f64)> = vec![(0, 0.0); len];
        let mut cursor = col_ptr[..n].to_vec();
        for (r, c, v) in self.entries {
            let pos = cursor[c];
            buckets[pos] = (r, v);
            cursor[c] = pos + 1;
        }
        // `self.entries` 在此处已被消费释放，仅剩 16 B/项 的 buckets
        compact_buckets_to_csc(n, &col_ptr, &mut buckets)
    }
}

fn csc_from_triples<I>(n: usize, iter: I) -> (Vec<usize>, Vec<usize>, Vec<f64>)
where
    I: ExactSizeIterator<Item = (usize, usize, f64)> + Clone,
{
    let len = iter.len();
    if n == 0 || len == 0 {
        return (vec![0usize; n + 1], Vec::new(), Vec::new());
    }
    let mut col_ptr = vec![0usize; n + 1];
    for (_, c, _) in iter.clone() {
        col_ptr[c + 1] += 1;
    }
    for c in 0..n {
        col_ptr[c + 1] += col_ptr[c];
    }
    let mut buckets: Vec<(usize, f64)> = vec![(0, 0.0); len];
    let mut cursor = col_ptr[..n].to_vec();
    for (r, c, v) in iter {
        let pos = cursor[c];
        buckets[pos] = (r, v);
        cursor[c] = pos + 1;
    }
    compact_buckets_to_csc(n, &col_ptr, &mut buckets)
}

fn compact_buckets_to_csc(
    n: usize,
    col_ptr: &[usize],
    buckets: &mut [(usize, f64)],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut write_pos = 0usize;
    let mut new_col_ptr = vec![0usize; n + 1];
    for c in 0..n {
        let start = col_ptr[c];
        let end = col_ptr[c + 1];
        if start < end {
            // 列内稳定排序：保证同一 (row, col) 重复项严格按单元插入顺序累加，
            // 跨平台/跨 Rust 版本确定性一致。
            buckets[start..end].sort_by_key(|&(r, _)| r);
            let (mut cur_r, mut cur_v) = buckets[start];
            for idx in (start + 1)..end {
                let (r, v) = buckets[idx];
                if r == cur_r {
                    cur_v += v;
                } else {
                    buckets[write_pos] = (cur_r, cur_v);
                    write_pos += 1;
                    cur_r = r;
                    cur_v = v;
                }
            }
            buckets[write_pos] = (cur_r, cur_v);
            write_pos += 1;
        }
        new_col_ptr[c + 1] = write_pos;
    }
    let mut row_idx = Vec::with_capacity(write_pos);
    let mut values = Vec::with_capacity(write_pos);
    for &(r, v) in &buckets[..write_pos] {
        row_idx.push(r);
        values.push(v);
    }
    (new_col_ptr, row_idx, values)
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

    #[test]
    fn into_csc_matches_to_csc_with_exact_capacity() {
        let mut asm = CooAssembler::with_capacity(4, 16);
        asm.add(2, 0, 1.5);
        asm.add(0, 0, 4.0);
        asm.add(2, 0, 2.5);
        asm.add(3, 2, -1.0);
        asm.add(1, 3, 5.0);
        asm.add(1, 3, -2.0);
        let expected = asm.to_csc();
        let actual = asm.into_csc();
        assert_eq!(actual, expected);
        assert_eq!(actual.1.len(), actual.1.capacity());
        assert_eq!(actual.2.len(), actual.2.capacity());
    }
}
