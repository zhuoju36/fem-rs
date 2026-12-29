//! **降填充排序**：节点图上的贪心最小度（minimum degree）。
//!
//! 稀疏直接法的填充量几乎完全由排序决定。`algebra_linear` 的 COLAMD 是私有模块
//! （无法复用），因此本模块自研一个够用的排序：
//!
//! 1. 把刚度矩阵的稀疏模式压缩成**节点图**（每节点 `ndf` 个自由度 → 节点粒度）；
//! 2. 在节点图上做贪心最小度消去：每次消去当前度最小的节点，
//!    并把它的邻居两两连边（消去产生的填充）；
//! 3. 输出 DOF 置换 = 消去序 × 每节点的 ndf 个分量。
//!
//! 在节点粒度上排序而不是自由度粒度，既更快（节点数少 `ndf` 倍），
//! 也保持了"同一节点的 3/6 个自由度相邻"的块结构，对框架类矩阵填充更友好。

/// 由 DOF 级稀疏模式构建节点邻接图（无向图，支持完整对称或仅下三角 CSC）。
pub fn node_graph(n: usize, ndf: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<Vec<usize>> {
    let n_nodes = n / ndf;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut mark = vec![usize::MAX; n_nodes];
    for j in 0..n {
        let nj = j / ndf;
        for &row in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            let ni = row / ndf;
            if ni != nj && mark[ni] != nj {
                mark[ni] = nj;
                adj[nj].push(ni);
                if row > j {
                    // 兼容仅下三角输入：补对称反向边
                    adj[ni].push(nj);
                }
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    adj
}

/// 按全局节点归组自由度并做节点级最小度排序（`perm[new] = old`）。
///
/// 即使部分节点只有部分分量进入方程组（如铰接支座、端部释放、模态/屈曲的自由
/// 自由度子集，使 `n % ndf != 0`），仍按 `dof_to_global[i] / ndf` 将同节点自由度
/// 聚合为单个图顶点排序，不再退化为自然序（可避免真实约束模型上 5–10× 的填充膨胀）。
/// 同时兼容完整对称 CSC 与仅下三角 CSC。
pub fn order_dofs_by_node(
    dof_to_global: &[usize],
    ndf: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Vec<usize> {
    let n = dof_to_global.len();
    if n == 0 || ndf == 0 {
        return (0..n).collect();
    }
    // 满节点连续映射（与旧 `node_graph` + `node_order_to_dof` 逐位一致）
    if n % ndf == 0 && dof_to_global.iter().enumerate().all(|(i, &g)| g == i) {
        let adj = node_graph(n, ndf, col_ptr, row_idx);
        let node_order = min_degree_order(n / ndf, &adj);
        return node_order_to_dof(&node_order, ndf);
    }

    let max_node = dof_to_global.iter().map(|&g| g / ndf).max().unwrap_or(0);
    let mut global_to_local = vec![usize::MAX; max_node + 1];
    let mut node_dofs: Vec<Vec<usize>> = Vec::new();
    let mut dof_to_v = vec![0usize; n];
    for (local_i, &gi) in dof_to_global.iter().enumerate() {
        let gnode = gi / ndf;
        let v = if global_to_local[gnode] == usize::MAX {
            let id = node_dofs.len();
            global_to_local[gnode] = id;
            node_dofs.push(Vec::with_capacity(ndf));
            id
        } else {
            global_to_local[gnode]
        };
        node_dofs[v].push(local_i);
        dof_to_v[local_i] = v;
    }

    let n_active = node_dofs.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_active];
    let mut mark = vec![usize::MAX; n_active];
    for j in 0..n {
        let vj = dof_to_v[j];
        for &row in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            let vi = dof_to_v[row];
            if vi != vj && mark[vi] != vj {
                mark[vi] = vj;
                adj[vj].push(vi);
                if row > j {
                    adj[vi].push(vj);
                }
            }
        }
    }
    let node_order = min_degree_order(n_active, &adj);
    let mut perm = Vec::with_capacity(n);
    for v in node_order {
        perm.extend_from_slice(&node_dofs[v]);
    }
    perm
}

/// 有序插入（返回是否新增）。
fn insert_sorted(list: &mut Vec<usize>, v: usize) -> bool {
    match list.binary_search(&v) {
        Ok(_) => false,
        Err(pos) => {
            list.insert(pos, v);
            true
        }
    }
}

/// 贪心最小度排序（节点粒度），返回节点消去序。
///
/// 实现要点（早期版本的教训）：
/// * 邻接表必须**始终保持有序**，否则"是否已相邻"的二分查找会失效，
///   填充边被反复重复插入，导致度无限膨胀、排序卡死；
/// * 用二叉堆 + 惰性删除（弹出的度与当前度不符则跳过）。
pub fn min_degree_order(n_nodes: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let mut adj: Vec<Vec<usize>> = adj.to_vec();
    for list in adj.iter_mut() {
        list.sort_unstable();
        list.dedup();
    }
    let mut removed = vec![false; n_nodes];
    let mut degree: Vec<usize> = adj.iter().map(|l| l.len()).collect();
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n_nodes);
    for (i, &deg) in degree.iter().enumerate() {
        heap.push(Reverse((deg, i)));
    }
    let mut order = Vec::with_capacity(n_nodes);

    while let Some(Reverse((d, v))) = heap.pop() {
        if removed[v] || degree[v] != d {
            continue; // 惰性删除
        }
        removed[v] = true;
        order.push(v);
        let nbrs: Vec<usize> = adj[v].iter().copied().filter(|&u| !removed[u]).collect();
        // v 被消去 → 邻居度各减 1
        for &u in &nbrs {
            degree[u] -= 1;
        }
        // 邻居两两连边（产生填充）
        for a in 0..nbrs.len() {
            let u = nbrs[a];
            for &w in &nbrs[a + 1..] {
                if insert_sorted(&mut adj[u], w) {
                    insert_sorted(&mut adj[w], u);
                    degree[u] += 1;
                    degree[w] += 1;
                }
            }
        }
        for &u in &nbrs {
            heap.push(Reverse((degree[u], u)));
        }
    }
    // 兜底
    if order.len() < n_nodes {
        for (i, &is_removed) in removed.iter().enumerate() {
            if !is_removed {
                order.push(i);
            }
        }
    }
    order
}

/// 由节点消去序生成 DOF 置换（`perm[new] = old`）。
pub fn node_order_to_dof(n_order: &[usize], ndf: usize) -> Vec<usize> {
    let mut perm = Vec::with_capacity(n_order.len() * ndf);
    for &node in n_order {
        for c in 0..ndf {
            perm.push(node * ndf + c);
        }
    }
    perm
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一维链：最小度排序应保持它（任何序填充都为 0）
    #[test]
    fn chain_graph_orders() {
        let n = 20;
        let mut adj = vec![Vec::new(); n];
        for i in 0..n - 1 {
            adj[i].push(i + 1);
            adj[i + 1].push(i);
        }
        let order = min_degree_order(n, &adj);
        assert_eq!(order.len(), n);
        let mut seen = vec![false; n];
        for &v in &order {
            assert!(!seen[v], "节点 {v} 重复");
            seen[v] = true;
        }
    }

    /// 二维网格：排序必须是一个置换，且度小的节点先消去
    #[test]
    fn grid_graph_orders() {
        let (nx, ny) = (5, 5);
        let n = nx * ny;
        let id = |i: usize, j: usize| j * nx + i;
        let mut adj = vec![Vec::new(); n];
        for j in 0..ny {
            for i in 0..nx {
                if i + 1 < nx {
                    adj[id(i, j)].push(id(i + 1, j));
                    adj[id(i + 1, j)].push(id(i, j));
                }
                if j + 1 < ny {
                    adj[id(i, j)].push(id(i, j + 1));
                    adj[id(i, j + 1)].push(id(i, j));
                }
            }
        }
        let order = min_degree_order(n, &adj);
        assert_eq!(order.len(), n);
        let mut seen = vec![false; n];
        for &v in &order {
            assert!(!seen[v], "重复");
            seen[v] = true;
        }
        // 前几个消去的节点度应较小（角点度 2）
        let deg = |v: usize| adj[v].len();
        assert!(deg(order[0]) <= 2, "首个消去节点度 = {}", deg(order[0]));
    }

    fn assert_valid_permutation(order: &[usize], n: usize) {
        assert_eq!(order.len(), n);
        let mut seen = vec![false; n];
        for &v in order {
            assert!(v < n, "out of range index {v} >= {n}");
            assert!(!seen[v], "duplicate index {v}");
            seen[v] = true;
        }
    }

    #[test]
    fn handles_empty_and_single_vertex() {
        assert!(min_degree_order(0, &[]).is_empty());
        assert!(node_graph(0, 3, &[0], &[]).is_empty());
        assert!(node_order_to_dof(&[], 3).is_empty());

        let order1 = min_degree_order(1, &[vec![]]);
        assert_eq!(order1, vec![0]);
        assert_eq!(node_order_to_dof(&order1, 3), vec![0, 1, 2]);
    }

    #[test]
    fn handles_disconnected_components_and_isolated_vertices() {
        // 0-1-2 chain, 3 isolated, 4-5-6 triangle
        let mut adj = vec![Vec::new(); 7];
        adj[0] = vec![1];
        adj[1] = vec![0, 2];
        adj[2] = vec![1];
        // adj[3] is empty (isolated)
        adj[4] = vec![5, 6];
        adj[5] = vec![4, 6];
        adj[6] = vec![4, 5];

        let order = min_degree_order(7, &adj);
        assert_valid_permutation(&order, 7);
        // Degree-0 isolated vertex must be eliminated first
        assert_eq!(order[0], 3);

        let dof_perm = node_order_to_dof(&order, 2);
        assert_valid_permutation(&dof_perm, 14);
    }

    #[test]
    fn node_graph_builds_deduplicated_node_adjacency() {
        // 2 nodes, ndf = 2 (n = 4): multiple DOF couplings between node 0 and node 1
        let col_ptr = [0usize, 3, 6, 9, 12];
        let row_idx = [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3];
        let adj = node_graph(4, 2, &col_ptr, &row_idx);
        assert_eq!(adj.len(), 2);
        assert_eq!(adj[0], vec![1]);
        assert_eq!(adj[1], vec![0]);
    }

    /// 部分约束/释放导致 `n % ndf != 0` 时，仍按全局节点聚合排序而非退化为自然序，
    /// 且兼容仅下三角 CSC 输入。
    #[test]
    fn order_dofs_by_node_handles_partial_dofs_and_lower_triangle() {
        // 3 个节点（ndf = 3），节点 0 仅保留 1 个 DOF（全局 2），节点 1 保留 2 个（3,4），
        // 节点 2 保留 2 个（6,8）⇒ n = 5（5 % 3 != 0）。
        // 链 1 -- 0 -- 2：端点 1、2 度为 1，应先于中心节点 0 被消去。
        let dof_to_global = [2usize, 3, 4, 6, 8];
        // 仅下三角 CSC：0 与 (1,2) 及 (3,4) 耦合
        let col_ptr = [0usize, 5, 7, 8, 10, 11];
        let row_idx = [0, 1, 2, 3, 4, 1, 2, 2, 3, 4, 4];
        let perm = order_dofs_by_node(&dof_to_global, 3, &col_ptr, &row_idx);
        assert_valid_permutation(&perm, 5);
        // 节点 0（局部 DOF 0）度为 2，不应最先消去（若退化为自然序则 perm[0] == 0）
        assert_ne!(perm[0], 0, "中心节点不应最先消去，实际 perm = {perm:?}");
        // 同节点的局部 DOF 应相邻
        let pos1 = perm.iter().position(|&x| x == 1).unwrap();
        let pos2 = perm.iter().position(|&x| x == 2).unwrap();
        assert_eq!(pos1.abs_diff(pos2), 1, "节点 1 的自由度应相邻");
        let pos3 = perm.iter().position(|&x| x == 3).unwrap();
        let pos4 = perm.iter().position(|&x| x == 4).unwrap();
        assert_eq!(pos3.abs_diff(pos4), 1, "节点 2 的自由度应相邻");
    }
}
