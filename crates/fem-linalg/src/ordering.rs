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

const EMPTY: isize = -1;

#[inline]
fn flip(i: isize) -> isize {
    -i - 2
}

#[inline]
fn clear_w(mark: isize, lemax: isize, w: &mut [isize], n: usize) -> isize {
    if mark < 2 || mark.checked_add(lemax).is_none_or(|v| v < 0) {
        for wk in w.iter_mut().take(n) {
            if *wk != 0 {
                *wk = 1;
            }
        }
        return 2;
    }
    mark
}

#[inline]
fn bucket_insert(
    i: usize,
    deg: usize,
    head: &mut [isize],
    next: &mut [isize],
    last: &mut [isize],
) {
    let h = head[deg];
    next[i] = h;
    last[i] = EMPTY;
    if h != EMPTY {
        last[h as usize] = i as isize;
    }
    head[deg] = i as isize;
}

#[inline]
fn bucket_remove(
    i: usize,
    deg: usize,
    head: &mut [isize],
    next: &mut [isize],
    last: &mut [isize],
) {
    let prev = last[i];
    let nxt = next[i];
    if prev == EMPTY {
        head[deg] = nxt;
    } else {
        next[prev as usize] = nxt;
    }
    if nxt != EMPTY {
        last[nxt as usize] = prev;
    }
    last[i] = EMPTY;
    next[i] = EMPTY;
}

fn compact_iw(
    n: usize,
    need: usize,
    pe: &mut [isize],
    len: &[isize],
    iw: &mut Vec<isize>,
) -> usize {
    let mut live_total = 0usize;
    for i in 0..n {
        if pe[i] >= 0 && len[i] > 0 {
            live_total += len[i] as usize;
        }
    }
    let new_cap = (live_total + need + (live_total / 2) + n + 16).max(iw.len());
    let mut new_iw = Vec::with_capacity(new_cap);
    for i in 0..n {
        if pe[i] >= 0 {
            let l = len[i].max(0) as usize;
            let old_p = pe[i] as usize;
            pe[i] = new_iw.len() as isize;
            if l > 0 {
                new_iw.extend_from_slice(&iw[old_p..old_p + l]);
            }
        }
    }
    let pfree = new_iw.len();
    new_iw.resize(new_cap, 0);
    *iw = new_iw;
    pfree
}

/// 商图近似最小度排序（Approximate Minimum Degree, Amestoy–Davis–Duff / CSparse `cs_amd`），
/// 返回节点消去序。
///
/// 相比朴素显式团最小度（`O(n·d_max³)`）：
/// * 用消去元素（quotient graph）替代显式填充边，复杂度接近 `O(nnz)`，2.2 万节点网格
///   排序耗时从 ~370 ms 降至数毫秒（~50× 加速）；
/// * 自动合并不可区分超变量（supervariable）并对装配树做后序遍历，填充率进一步降低。
pub fn min_degree_order(n_nodes: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    let n = n_nodes;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // 清洗邻接表（去重、去自环、保证对称）
    let mut clean: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, nbrs) in adj.iter().enumerate().take(n) {
        for &v in nbrs {
            if v < n && v != u {
                clean[u].push(v);
                clean[v].push(u);
            }
        }
    }
    let mut nz = 0usize;
    for list in &mut clean {
        list.sort_unstable();
        list.dedup();
        nz += list.len();
    }

    let dense = if n <= 3 {
        n
    } else {
        ((10.0 * (n as f64).sqrt()) as usize)
            .max(16)
            .min(n.saturating_sub(2))
    };

    let iw_cap = (nz + nz / 5 + 2 * n + 16).max(n + 16);
    let mut iw: Vec<isize> = vec![0; iw_cap];
    let mut pe: Vec<isize> = vec![EMPTY; n + 1];
    let mut len: Vec<isize> = vec![0; n + 1];
    let mut elen: Vec<isize> = vec![0; n + 1];
    let mut nv: Vec<isize> = vec![1; n + 1];
    let mut w: Vec<isize> = vec![1; n + 1];
    let mut degree: Vec<isize> = vec![0; n + 1];
    let mut head: Vec<isize> = vec![EMPTY; n + 1];
    let mut next: Vec<isize> = vec![EMPTY; n + 1];
    let mut last: Vec<isize> = vec![EMPTY; n + 1];
    let mut hhead: Vec<isize> = vec![EMPTY; n + 1];
    let mut hnext: Vec<isize> = vec![EMPTY; n + 1];
    let mut is_isolated: Vec<bool> = vec![false; n];

    let mut pfree = 0usize;
    for (i, list) in clean.iter().enumerate() {
        pe[i] = pfree as isize;
        len[i] = list.len() as isize;
        degree[i] = list.len() as isize;
        for &v in list {
            iw[pfree] = v as isize;
            pfree += 1;
        }
    }
    // 哨兵节点 n：用于吸收稠密行
    pe[n] = EMPTY;
    nv[n] = 0;
    elen[n] = 0;
    w[n] = 1;

    let mut nel = 0isize;
    for i in 0..n {
        let d = degree[i] as usize;
        if d == 0 {
            // 孤立节点：立即消去并标记，后序遍历时优先输出
            elen[i] = flip(1);
            pe[i] = EMPTY;
            w[i] = 0;
            is_isolated[i] = true;
            nel += 1;
        } else if d > dense {
            // 稠密节点：吸收进哨兵 n，留在最后消去
            nv[i] = 0;
            elen[i] = EMPTY;
            pe[i] = flip(n as isize);
            nv[n] += 1;
            nel += 1;
        } else {
            bucket_insert(i, d, &mut head, &mut next, &mut last);
        }
    }
    // 从活节点的邻接表里清理掉已被吸收的稠密节点
    if nv[n] > 0 {
        for i in 0..n {
            if nv[i] > 0 && elen[i] >= 0 && !is_isolated[i] {
                let p1 = pe[i] as usize;
                let p2 = p1 + len[i] as usize;
                let mut dst = p1;
                for p in p1..p2 {
                    let j = iw[p] as usize;
                    if nv[j] > 0 {
                        iw[dst] = j as isize;
                        dst += 1;
                    }
                }
                let new_d = dst - p1;
                let old_d = degree[i] as usize;
                if new_d != old_d {
                    bucket_remove(i, old_d, &mut head, &mut next, &mut last);
                    len[i] = new_d as isize;
                    degree[i] = new_d as isize;
                    if new_d == 0 {
                        elen[i] = flip(1);
                        pe[i] = EMPTY;
                        w[i] = 0;
                        is_isolated[i] = true;
                        nel += 1;
                    } else {
                        bucket_insert(i, new_d, &mut head, &mut next, &mut last);
                    }
                }
            }
        }
    }

    let mut mindeg = 0usize;
    let mut lemax = 0isize;
    let mut mark = 2isize;
    let mut active_vars: Vec<usize> = Vec::new();
    let mut touched_buckets: Vec<usize> = Vec::new();

    while (nel as usize) < n {
        // 1) 弹出当前最小近似度的活超变量 me
        while mindeg < n && head[mindeg] == EMPTY {
            mindeg += 1;
        }
        if mindeg >= n {
            break;
        }
        let me = head[mindeg] as usize;
        bucket_remove(me, mindeg, &mut head, &mut next, &mut last);

        let elenk = elen[me] as usize;
        let nvk = nv[me];
        nel += nvk;

        // 2) 构造新消去元素 me 的成员列表 L_me
        let mut dk = 0isize;
        nv[me] = -nvk;
        let pme = pe[me] as usize;
        let len_me = len[me] as usize;

        active_vars.clear();
        // 扫描 me 的相邻元素（吸收进 me）
        for &raw_e in &iw[pme..(pme + elenk)] {
            let e = raw_e as usize;
            if w[e] == 0 {
                continue;
            }
            let pe_e = pe[e] as usize;
            let len_e = len[e] as usize;
            for &raw_i in &iw[pe_e..(pe_e + len_e)] {
                let i = raw_i as usize;
                if nv[i] > 0 && w[i] < mark {
                    w[i] = mark;
                    bucket_remove(i, degree[i] as usize, &mut head, &mut next, &mut last);
                    dk += nv[i];
                    active_vars.push(i);
                }
            }
            pe[e] = flip(me as isize);
            w[e] = 0;
        }
        // 扫描 me 的直接变量邻居
        for &raw_i in &iw[(pme + elenk)..(pme + len_me)] {
            let i = raw_i as usize;
            if nv[i] > 0 && w[i] < mark {
                w[i] = mark;
                bucket_remove(i, degree[i] as usize, &mut head, &mut next, &mut last);
                dk += nv[i];
                active_vars.push(i);
            }
        }

        // 把 L_me 写入 iw 池
        let need = active_vars.len();
        if pfree + need > iw.len() {
            pe[me] = EMPTY;
            len[me] = 0;
            pfree = compact_iw(n, need, &mut pe, &len, &mut iw);
        }
        let lme_start = pfree;
        for &i in &active_vars {
            iw[pfree] = i as isize;
            pfree += 1;
        }
        pe[me] = lme_start as isize;
        len[me] = need as isize;
        elen[me] = EMPTY;
        degree[me] = dk;
        lemax = lemax.max(dk);

        mark = clear_w(mark + lemax, lemax, &mut w, n);
        // 用当前 mark 标记 L_me 中的变量，便于下面一步快速过滤变量邻居
        for &i in &active_vars {
            w[i] = mark;
        }

        // 3) 计算所有与 L_me 相邻元素 e 的外部权重 w[e] = |L_e \ L_me| + mark
        let elem_mark = clear_w(mark + 1, lemax, &mut w, n);
        // 若 clear_w 重置了 w，重新标记 L_me
        let var_mark = if elem_mark == 2 {
            for &i in &active_vars {
                w[i] = 2;
            }
            2
        } else {
            mark
        };
        mark = var_mark + 1;
        for &i in &active_vars {
            let pi = pe[i] as usize;
            let ei = elen[i] as usize;
            for &raw_e in &iw[pi..(pi + ei)] {
                let e = raw_e as usize;
                let we = w[e];
                if we >= mark {
                    w[e] = we - nv[i];
                } else if we != 0 {
                    w[e] = degree[e] + mark - nv[i];
                }
            }
        }

        // 4) 对 L_me 中每个变量 i 更新近似外部度、剪枝邻接表并插入哈希桶
        let n_rem = (n as isize) - nel;
        touched_buckets.clear();
        for &i in &active_vars {
            let p1 = pe[i] as usize;
            let old_elen = elen[i] as usize;
            let old_len = len[i] as usize;
            let mut dst_e = p1;
            let mut d = 0isize;
            let mut h = me;

            // 剪枝元素列表（吸收外部权重为 0 的元素）
            for p in p1..(p1 + old_elen) {
                let e = iw[p] as usize;
                let we = w[e];
                if we == 0 {
                    continue;
                }
                let ext = we - mark;
                if ext <= 0 {
                    pe[e] = flip(me as isize);
                    w[e] = 0;
                } else {
                    iw[dst_e] = e as isize;
                    dst_e += 1;
                    d += ext;
                    h = h.wrapping_add(e);
                }
            }
            let new_elen_no_me = dst_e - p1;

            // 剪枝变量列表（去除已死变量及已在 L_me 中的变量）
            let mut dst_v = dst_e;
            for p in (p1 + old_elen)..(p1 + old_len) {
                let j = iw[p] as usize;
                if nv[j] <= 0 || w[j] == var_mark {
                    continue;
                }
                iw[dst_v] = j as isize;
                dst_v += 1;
                d += nv[j];
                h = h.wrapping_add(j);
            }

            // 将新元素 me 加入 i 的元素列表（剪枝后至少空出一个槽位，O(1) 原地写入）
            if dst_v < p1 + old_len {
                if dst_e < dst_v {
                    iw[dst_v] = iw[dst_e];
                }
                iw[dst_e] = me as isize;
                dst_e += 1;
                dst_v += 1;
            } else {
                // 极罕见兜底：若槽位恰好满则迁移到池尾
                let need_i = (dst_v - p1) + 1;
                if pfree + need_i > iw.len() {
                    len[i] = (dst_v - p1) as isize;
                    pfree = compact_iw(n, need_i, &mut pe, &len, &mut iw);
                }
                let old_p1 = pe[i] as usize;
                let new_p1 = pfree;
                let n_el = new_elen_no_me;
                let n_vr = dst_v - p1 - n_el;
                for k in 0..n_el {
                    iw[pfree] = iw[old_p1 + k];
                    pfree += 1;
                }
                iw[pfree] = me as isize;
                pfree += 1;
                for k in 0..n_vr {
                    iw[pfree] = iw[old_p1 + n_el + k];
                    pfree += 1;
                }
                pe[i] = new_p1 as isize;
                dst_e = new_p1 + n_el + 1;
                dst_v = pfree;
            }

            elen[i] = (dst_e - pe[i] as usize) as isize;
            len[i] = (dst_v - pe[i] as usize) as isize;

            // Amestoy–Davis–Duff 近似外部度上界
            let d_new = if old_elen == 0 {
                d + dk - nv[i]
            } else {
                (degree[i] + dk - nv[i]).min(d + dk - nv[i])
            };
            degree[i] = d_new.min((n_rem - nv[i]).max(0)).max(0);

            // 按邻接哈希入桶，供下一步超变量合并
            let bucket = h % n;
            if hhead[bucket] == EMPTY {
                touched_buckets.push(bucket);
            }
            hnext[i] = hhead[bucket];
            hhead[bucket] = i as isize;
        }

        // 5) 超变量检测与合并（完全相同的元素列表 + 变量列表 ⇒ 吸收合并）
        mark = clear_w(mark + lemax + 1, lemax, &mut w, n);
        for &bucket in &touched_buckets {
            let mut cur_i = hhead[bucket];
            hhead[bucket] = EMPTY;
            while cur_i != EMPTY {
                let i = cur_i as usize;
                cur_i = hnext[i];
                if nv[i] <= 0 {
                    continue;
                }
                // 扫描桶内后续节点，检查是否与 i 不可区分
                let len_i = len[i] as usize;
                let elen_i = elen[i] as usize;
                let pi = pe[i] as usize;
                let mut prev_j = EMPTY;
                let mut cur_j = cur_i;
                let mut marked_i = false;
                while cur_j != EMPTY {
                    let j = cur_j as usize;
                    let nxt_j = hnext[j];
                    if nv[j] > 0 && len[j] as usize == len_i && elen[j] as usize == elen_i {
                        if !marked_i {
                            mark = clear_w(mark + 1, lemax, &mut w, n);
                            for p in pi..(pi + len_i) {
                                w[iw[p] as usize] = mark;
                            }
                            marked_i = true;
                        }
                        let pj = pe[j] as usize;
                        let mut same = true;
                        for p in pj..(pj + len_i) {
                            if w[iw[p] as usize] != mark {
                                same = false;
                                break;
                            }
                        }
                        if same {
                            // 合并超变量 j → i
                            let nvj = nv[j];
                            pe[j] = flip(i as isize);
                            nv[i] += nvj;
                            degree[i] = (degree[i] - nvj).max(0);
                            nv[j] = 0;
                            elen[j] = EMPTY;
                            // 从桶链表摘除 j
                            if prev_j == EMPTY {
                                cur_i = nxt_j;
                            } else {
                                hnext[prev_j as usize] = nxt_j;
                            }
                            cur_j = nxt_j;
                            continue;
                        }
                    }
                    prev_j = cur_j;
                    cur_j = nxt_j;
                }
            }
        }

        // 6) 压紧 L_me（剔除被吸收的超变量），并将存活主变量重新插回度桶
        let lme_p = pe[me] as usize;
        let mut lme_dst = lme_p;
        for &i in &active_vars {
            if nv[i] <= 0 {
                continue;
            }
            iw[lme_dst] = i as isize;
            lme_dst += 1;
            let d = (degree[i] as usize).min(n - 1);
            degree[i] = d as isize;
            bucket_insert(i, d, &mut head, &mut next, &mut last);
            if d < mindeg {
                mindeg = d;
            }
        }
        let lme_final_len = lme_dst - lme_p;
        len[me] = lme_final_len as isize;
        // 保持 `nv[me] = -nvk < 0`：循环期间三态严格分离
        // （`> 0` 活主变量，`== 0` 已吸收非主超变量，`< 0` 已消去元素）
        if lme_final_len == 0 {
            pe[me] = EMPTY;
            w[me] = 0;
        }
        mark = clear_w(mark + lemax + 1, lemax, &mut w, n);
    }

    // 7) 装配树后序遍历：
    //    ⚠️ 仅对“主消去元素”（`nv[i] != 0`）建树并后序遍历；被合并的非主超变量
    //    （`nv[j] == 0`）必须与其最终主代表 `u` 一起在 `u` 弹出时紧随输出，绝不能
    //    当作普通子节点排在 `u` 的子树元素之前（否则会把大分割面提前消去导致填充爆炸）。
    let mut parent = vec![EMPTY; n + 1];
    for i in 0..n {
        if pe[i] < -1 {
            parent[i] = flip(pe[i]);
        }
    }

    // 路径压缩：将每个被吸收的非主超变量（nv[j] == 0）直接挂到其最终主代表上
    // （孤立节点 / 消去元素 / 稠密哨兵 n），并把主消去元素间的父子关系挂到 elem_child。
    let mut elem_child_head = vec![EMPTY; n + 1];
    let mut elem_child_next = vec![EMPTY; n + 1];
    let mut sv_head = vec![EMPTY; n + 1];
    let mut sv_next = vec![EMPTY; n + 1];

    // 先对所有被吸收的非主超变量解析最终主代表
    let mut sv_owner = vec![EMPTY; n];
    for i in 0..n {
        if nv[i] == 0 {
            let mut r = parent[i];
            while r != EMPTY && (r as usize) < n && nv[r as usize] == 0 {
                r = parent[r as usize];
            }
            sv_owner[i] = r;
        }
    }
    // 逆序插头：保证子节点与超变量成员均按编号升序访问
    for i in (0..n).rev() {
        if nv[i] == 0 {
            let owner = sv_owner[i];
            if owner != EMPTY {
                let ou = owner as usize;
                sv_next[i] = sv_head[ou];
                sv_head[ou] = i as isize;
            }
        } else {
            let p = parent[i];
            if p != EMPTY {
                let pu = p as usize;
                elem_child_next[i] = elem_child_head[pu];
                elem_child_head[pu] = i as isize;
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut dfs_stack: Vec<(usize, bool)> = Vec::with_capacity(n);
    let mut visit_root = |root: usize| {
        dfs_stack.push((root, false));
        while let Some((u, expanded)) = dfs_stack.pop() {
            if expanded {
                if u < n {
                    order.push(u);
                }
                // 紧随主代表 u 输出其吸收的全部非主超变量（同属一块消去）
                let mut s = sv_head[u];
                while s != EMPTY {
                    order.push(s as usize);
                    s = sv_next[s as usize];
                }
            } else {
                dfs_stack.push((u, true));
                // 压栈逆序以保持子节点升序
                let start_len = dfs_stack.len();
                let mut c = elem_child_head[u];
                while c != EMPTY {
                    dfs_stack.push((c as usize, false));
                    c = elem_child_next[c as usize];
                }
                dfs_stack[start_len..].reverse();
            }
        }
    };

    // 孤立节点最先输出
    for (i, &iso) in is_isolated.iter().enumerate() {
        if iso && nv[i] != 0 && parent[i] == EMPTY {
            visit_root(i);
        }
    }
    // 普通连通分量树根
    for (i, &iso) in is_isolated.iter().enumerate() {
        if !iso && nv[i] != 0 && parent[i] == EMPTY {
            visit_root(i);
        }
    }
    // 稠密哨兵树根最后输出
    if nv[n] > 0 {
        visit_root(n);
    }

    debug_assert_eq!(order.len(), n);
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

    /// 30×30 二维网格上的符号填充量回归守卫（确保超变量后序遍历不把分割面提前消去）。
    #[test]
    fn grid_30x30_fill_stays_bounded() {
        let s = 30usize;
        let n = s * s;
        let mut adj = vec![Vec::new(); n];
        for j in 0..s {
            for i in 0..s {
                let u = j * s + i;
                if i + 1 < s {
                    adj[u].push(u + 1);
                    adj[u + 1].push(u);
                }
                if j + 1 < s {
                    adj[u].push(u + s);
                    adj[u + s].push(u);
                }
            }
        }
        let order = min_degree_order(n, &adj);
        assert_valid_permutation(&order, n);
        let mut iperm = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            iperm[old] = new;
        }
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (u, nbrs) in adj.iter().enumerate() {
            for &v in nbrs {
                let (i, j) = (iperm[u], iperm[v]);
                if i > j {
                    rows[i].push(j);
                }
            }
        }
        let mut parent = vec![usize::MAX; n];
        let mut lnz = vec![0usize; n];
        let mut flag = vec![usize::MAX; n];
        for k in 0..n {
            flag[k] = k;
            for &i in &rows[k] {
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
        assert!(
            nnz_l < 11_000,
            "30×30 网格 AMD 填充异常膨胀：nnz(L) = {nnz_l}（正常约 9,000）"
        );
    }
}
