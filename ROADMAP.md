# femrs — Rust 结构有限元内核 → WASM → TypeScript

> 目标：用 Rust 重写一个**自洽的、范围收敛的**结构有限元内核，编译为 WASM，供 JS/TS 直接调用。
> 本文档是路线图，不是愿望清单：每个阶段都有可验证的交付物与验收标准。

- **文档版本**：v1.0
- **基线日期**：2026-11-18
- **计划启动**：2026-11-23（W1，周一）
- **单人多线**工期：22 周 → v1.0 交付 **2027-04-23**
- **两人并行**工期：约 15 周 → v1.0 交付 **2027-03-12**

### 当前仓库状态（2026-11-18，**已编译验证**）

| 路径 | 内容 |
|------|------|
| `crates/fem-linalg/` | `SparseSolver` 封装（`analyze` / `factorize` / `solve`）+ `symmetric_eigen`（`dsyev`） |
| `crates/fem-core/` | `Model`（节点/自由度/约束）、`Element` trait、`Truss`（1D/2D/3D）、`CooAssembler`（COO→CSC，重复项累加）、`solve_linear`（静力线性） |
| `crates/fem-wasm/` | `FemModel` / `StaticResult` 绑定（`addNode` / `addTruss` / `fixNode` / `addLoad` / `solveStatic`），稳定错误码映射 |
| `crates/fem-cli/` | 原生自检与规模伸缩观察 |
| `examples/ts-app/` | TypeScript 调用示例 |

**验证结果（rustc 1.100.0 + wasm32-unknown-unknown）**

| 验证项 | 命令 | 结果 |
|--------|------|------|
| native 单元测试 | `cargo test --workspace` | ✅ **41/41 通过**（29 单元 + 7 解析解基准 + 3 整体平衡 + 2 线性代数） |
| wasm32 编译 | `cargo build -p fem-wasm --target wasm32-unknown-unknown --release` | ✅ 产物 **233 KB**（预算 1.5 MB） |
| **wasm32 测试（Node 内实跑）** | `cargo test -p fem-wasm --target wasm32-unknown-unknown` | ✅ **1/1 通过** |
| **JS 端到端调用** | wasm-bindgen 产物 + Node 脚本 | ✅ 两跨门式刚架自重工况：ΣRy 与总重量相对误差 **0**、ΣRx = 0 |
| 框架解析解基准 | `cargo test -p fem-core --test frame_analytic` | ✅ **8/8**：悬臂、简支+均布、固支+均布、固支+集中力、撑杆悬臂、空间扭转、斜梁变换、3D 双单元固支梁 |
| 刚度矩阵正定性 | `cargo test -p fem-core --test psd` | ✅ 桁架网 / 2D 框架网 / 3D 框架网约束后矩阵均正定 |
| 求解器一致性 | `cargo test -p fem-core --test solver_consistency` | ✅ 直接法与 AMG-PCG 位移一致；大框架网上迭代法更快 |
| 性能基线 | `femrs bench --sweep` + `node scripts/bench-wasm.mjs` | ✅ 见 [PERF.md](./PERF.md) |
| 错误路径 | 缺约束的模型 | ✅ 返回稳定错误码 `[MATRIX_SINGULAR]` |

> 结论：**"纯 Rust 稀疏求解器在浏览器/wasm32 中正常工作"这一最大不确定性已被实测排除。**
> 剩余工作全部是常规工程（单元库、算法、API 完善）。

### 验证过程中发现并修复的 5 个真实缺陷（务必写进 Code Review 清单）

1. **CSC 跨列误合并（严重，静默错误）**：`to_csc` 合并重复项时未校验"上一项是否同列"，
   会把下一列的首项并入上一列末尾 → **矩阵被静默破坏、结果错误但程序不报错**。
   已用 `last_col` 追踪修复，并加回归测试。
2. **`SparseLu` 消费的是完整矩阵的 CSC**（不是对称半存储）：半存储被当作缺项的上三角求解，
   实测得到 `x0 = 1.5`（正确值 0.8）而**不报任何错**。已固化进 `fem-linalg` 的测试与注释。
3. **反力符号约定**：定为 `R = f_int − f_ext`（支座对结构的作用力），
   已在代码注释与两个测试中固化，避免后续歧义。
4. **`wasm-bindgen` 不支持 `usize` 跨界**：所有 ID/数量统一改用 `u32`。
5. **`strip = true` 会破坏 wasm 特性检测**：它会剥掉 `target_features` 自定义段，
   导致 wasm-bindgen / wasm-opt 无法识别已启用特性（如 simd128）。
   已从 release profile 移除，体积优化交给 wasm-opt。

**框架单元阶段新增的 5 个缺陷（全部由解析解基准与整体平衡检查抓出）**

6. **轴向 / 扭转刚度块符号写错**：四个块全写成 `+`（应为 `[+,−;−,+]`）。
   后果：刚体平移会产生内力；水平梁因对称而侥幸未暴露。
   → 被"刚体运动不变性"测试抓住。
7. **约束自由度的右端项未清零**：约束自由度在方程中被替换为单位行，但 RHS 仍保留原荷载
   → 荷载（或自重）直接落在固定节点上时，该自由度得到 `u = F`（实测自重工况出现 **1925 m** 的位移）。
8. **反力平衡误把"等效节点荷载"当作真实外力**：等效节点荷载只是分布荷载的离散化手段，
   已被单元内力吸收，不能参与 `R = Σf_int − F_ext`。
   → 简支梁反力变成 68750/31250（应为 50000/50000）。
9. **局部刚度乘了全局位移**：`ctx.local_u()` 取回的是**全局分量**，却与**局部刚度**相乘。
   后果：非轴对齐构件（斜杆、竖柱）的内力全错，**而位移仍然完全正确**。
10. **转置写反**：`transpose_mul(a, ·)` 计算的是 `aᵀ·`，传入 `Tᵀ` 实际得到 `T·f` → 内部力被旋转错。
   水平构件因 `T = I` 侥幸通过。

> **由此总结出静力分析的正确性判据金字塔**（写进 Code Review 清单）：
>
> | 层次 | 检验什么 | 能抓出什么 |
> |------|---------|-----------|
> | 1. 位移 | 刚度矩阵对不对 | 单元刚度、装配、约束 |
> | 2. 单元内力 | 坐标系与变换对不对 | 局部/全局混用、转置错误 |
> | 3. **整体平衡** | 反力对不对 | 内力/反力的一切系统性错误 |
> | 4. **解析解对照** | 公式对不对 | 单元理论、端部释放、分布荷载 |
>
> **只做第 1 层会漏掉大量 bug**——本项目 5 个框架缺陷全部通过了位移检验，
> 却被第 2–4 层抓住。每个新单元必须同时配：刚体运动测试 + 解析解基准 + 整体平衡检查。

11. **3D 框架单元 `2L²` 项符号错**（性能测试阶段抓出）：空间框架 4×4 弯曲块的
    "转动–转动"耦合项被错误地跟着"平动–转动"的 `6L` 项一起翻符号
    → **刚度矩阵非正定**（最小特征值 −6.9×10⁸）。
    直接法仍能分解出结果（静默错误），迭代法立刻 breakdown。
    → 新增 `tests/psd.rs`：**约束后刚度矩阵必须正定**是每个单元的强制回归项。

> **另一个重要行为发现**：两端弯矩都释放的梁单元，其**横向刚度为零**
> （无弯矩 → 只能保持直线 → 无曲率 → 无内力）。
> 因此"简支梁"必须用**多个单元**建模（中间节点转角连续），
> 单个两端铰接的单元无法承担横向荷载 —— 这是端部释放实现的正确性判据。

---

## 0. 成功标准（Definition of Done）

v1.0 必须同时满足：

| # | 标准 | 验证方式 |
|---|------|----------|
| S1 | 线性静力：1D/2D/3D 单元组合模型，与解析解相对误差 < 1e-10 | CI 单元测试 |
| S2 | 线性静力：与 **OpenSees 同一模型**（同节点/同单元/同材料）对比，节点位移相对误差 < 1e-10、单元内力 < 1e-8 | CI 对拍脚本（Phase 8） |
| S3 | 非线性静力：几何非线性（杆/梁/2D 连续体）+ Newton 二次收敛（残差二次下降），有能量一致性检查 | CI 测试 |
| S4 | 模态：无质量阻尼刚体模态数为 6（3D）/ 3（2D），解析频率误差 < 1e-10 | CI 测试 |
| S5 | 瞬态动力：无阻尼自由振动能量误差 < 1e-6（Newmark 平均加速度无数值阻尼） | CI 测试 |
| S6 | WASM 包可被 `npm install` 并在 Node 18+ 与浏览器中调用，返回 `Float64Array` 结果 | `wasm-pack test --node` + 浏览器 smoke test |
| S7 | 规模：3D 实体模型 **10 万自由度**在浏览器中线性静力求解 < 20 s、内存 < 1.5 GB | Phase 8 基准 |
| S8 | API 稳定性：`femrs` npm 包 semver 1.0，TS 类型声明手写 + 自动生成双份 | 文档 |

---

## 1. 明确不做的事（Non-Goals）

写下来是为了防止范围蠕变。**任何时候想加下列内容，都要重新评估路线图。**

| 不做 | 原因 |
|------|------|
| 壳单元（shell / plate / 膜） | MITC4 + 膜/弯曲耦合 +  Drilling DOF，公式与实现量是实体单元的 3 倍，且与你的目标场景无关 |
| 接触 / 摩擦 | 非线性求解策略完全不同（需互补/增广拉格朗日），是另一个项目 |
| 显式动力学（显式积分） | 质量矩阵求逆 + 中心差分，与隐式是两个代码库 |
| 钢筋混凝土本构（损伤/粘结滑移） | 本构标定成本远高于编程成本 |
| MPI / 分布式并行 | WASM 场景无意义 |
| 施工阶段 / 预应力 / 收缩徐变 | 需要时间相关材料与状态变量体系 |
| 可靠度分析（FORM/SORM） | 与内核正交，后置 |
| 复刻 OpenSees 的 Tcl 命令面 | 600+ 条命令是 OpenSees 最大的历史包袱；我们用 TS API 取代 |

---

## 2. 技术选型（已实测验证，非推测）

### 2.1 关键依赖

| crate | 版本（2026-11 实测） | 用途 | wasm32 状态 | 依据 |
|-------|------|------|------|------|
| **algebra_linear** | 2.1.1 | **稀疏 LU 求解（内部自动 COLAMD 填充缩减排序）、AMG 预条件、稠密 LAPACK（`dsyev`）** | ✅ **纯 Rust，零外部库** | Cargo.toml 含 `cfg(all(target_arch="wasm32",target_os="unknown"))` 段（`web-time`、`wasm-bindgen-test`）；源码含 `wasm_always_uses_serial_execution` 单线程回退 |
| wasm-bindgen | 0.2.130 | JS 绑定 | ✅ | 官方 |
| wasm-bindgen-test | 0.3.80 | wasm 侧测试 | ✅ | 官方 |
| serde / serde-wasm-bindgen | 1.x / 0.6.5 | 选项对象跨语言传递 | ✅ | 官方 |
| js-sys / web-sys | 0.3.107 / 0.3.x | Float64Array 等 | ✅ | 官方 |
| num-complex / num-traits | 0.4 / 0.2 | 复数（模态/阻尼比） | ✅ | — |

**为什么直接用 `algebra_linear` 而不是 `russell_sparse`**：两者能力重叠（后者包前者），但 `russell_sparse` 额外依赖 `russell_lab`（含科学计算辅助/绘图相关依赖），徒增 wasm 体积。`algebra_linear` 本身已覆盖我们的全部线性代数需求：

- `algebra_linear::sparse::SparseLu` —— 稀疏 LU 求解器，三步 API：
  `analyze(col_ptr, row_idx, LuMethod::Simplicial)`（**符号分析**：内部自动应用 COLAMD 列排序 + 结构指纹）
  → `factorize(col_ptr, row_idx, values)`（**数值分解**，结构不变时可反复调用）
  → `solve(&mut rhs)`（原地求解）
- `algebra_linear::sparse::LuMethod` —— `Simplicial` / `Supernodal` / `auto()`；装配用 `Simplicial`（单线程、填充可控）
- `algebra_linear::lapack::sym::dsyev` —— 对称矩阵特征分解（模态投影矩阵用）
- `algebra_linear::sparse::amgcl` —— AMG 预条件（迭代法备选；wasm 上自动串行）
- ⚠️ 注意：`sparse::ordering` 是**私有模块**（`mod ordering;`），COLAMD 不能直接调用——但它已由 `analyze()` 内部自动完成，**我们无需自行实现排序**
- ⚠️ **重要契约**：`SparseLu` 消费的是**完整矩阵**的 CSC，**不是对称矩阵的半存储**（下三角）。
  半存储会被当成"缺项的上三角矩阵"求解，**静默给出错误结果而不报错**（实测 `x0=1.5`，正确值 `0.8`）。
  → 当前装配器输出全矩阵（正确，但对称问题的 nnz 与内存翻倍）。
  → **P1 优化项**：对称存储 + 分解前展开，或自研对称 LDL^T（`algebra_linear` 已有 `sparse/etree.rs` 可复用）。

### 2.2 WASM 硬约束（必须在架构设计时接受）

| 约束 | 影响 | 应对 |
|------|------|------|
| 单线程（默认） | 无法用 `rayon` 并行装配/分解 | 装配用**连续内存 + 预分配**，避免每单元堆分配；求解器走串行 LAPACK |
| 内存 4 GB 上限（wasm32） | 十万级 DOF 装配 + 分解可能触顶 | 符号分解复用、系数矩阵用 CSC 存储；规模上限实测写入文档 |
| 无文件系统 | 不能在 wasm 内读写模型文件 | **JS 侧读文件 → 传 TypedArray → wasm 侧解析**；或 JSON 描述 |
| 无 `std::time::Instant` | 计时不可用 | 用 `web-time`（wasm 兼容 shim） |
| f64 严格 IEEE754、无 FMA、无向量化重排 | **结果可复现**，优于 native x86 | 以 wasm 数值作为**唯一基准**，CI 断言 native 与 wasm 一致 |
| 无 SIMD（除非开 `simd128`） | 装配/分解速度受限 | 可选 feature 开启 `+simd128`（现代浏览器普遍支持） |

---

## 3. 范围定义

### 3.1 单元清单

| 单元 | 拓扑 | 节点 DOF | 积分 | 线性 | 几何非线性 | 材料非线性 | 优先级 |
|------|------|---------|------|------|-----------|-----------|--------|
| `Truss1D` | 2 节点 | 1 (u) | 解析 | ✅ | ✅ 共旋 | ✅ 1D 弹塑 | P0 |
| `Truss2D` / `Truss3D` | 2 节点 | 2 / 3 | 解析 | ✅ | ✅ 共旋 | ✅ | P0 |
| `Frame2D` | 2 节点 | 3 (u,v,θz) | 解析（Euler）/ Timoshenko | ✅ | ✅ 共旋 | ✅ J2 | **P0** ✅ 已实现 |
| `Frame3D` | 2 节点 | 6 | 解析（12×12） | ✅ | ✅ 共旋 | ✅ J2 | **P0** ✅ 已实现 |
| `Quad4` | 4 节点 | 2 | 2×2 Gauss | ✅ | ✅ 总 Lagrangian | ✅ von Mises | P0 |
| `Tri3` | 3 节点 | 2 | 1 点（常应力） | ✅ | ✅ 总 Lagrangian | ✅ | P1 |
| `Hex8` | 8 节点 | 3 | 2×2×2 Gauss | ✅ | ✅ 总 Lagrangian | ✅ | P0 |
| `Tet4` | 4 节点 | 3 | 1 点 | ✅ | ✅ | ✅ | P1 |

**几何非线性的实现路径是有意分级的**（难度递增）：
1. **杆/梁 → 共旋（co-rotational）**：把单元运动分解为刚体平动+旋转与局部变形，局部刚度在局部坐标组装。数学干净、易做单元级单元测试（刚体运动 → 零应变能）。
2. **2D/3D 连续体 → 总 Lagrangian（TL）**：以初始构形为参考，用第二 Piola-Kirchhoff 应力，Newton 迭代中更新形函数导数与切线刚度。工作量大但公式标准。
3. **不做** 中性面/旋转壳（超出范围）。

### 3.2 材料清单

| 材料 | 模型 | 用途 | 优先级 |
|------|------|------|--------|
| `Elastic` | 各向同性线弹性（E, ν） | 一切线性算例的基准 | P0 |
| `Elastic1D` | 1D 线弹性（E, A） | 杆 | P0 |
| `Plastic1D` | 1D 弹塑性：各向同性硬化（Ramberg–Osgood 或 1D J2 退化） | 1D 延性 | P1 |
| `VonMises` | 3D von Mises J2 + 各向同性硬化，隐式返回映射 + 一致切线 | 2D/3D 塑性 | P1 |
| `PlaneStress` / `PlaneStrain` | 2D 本构适配器（由 E,ν 构造 3D 弹性张量） | 2D 连续体 | P0 |

> 塑性一致切线（algorithmic tangent）是 Newton 二次收敛的**唯一前提**，必须写数值微分自检（见 §6.2）。

### 3.2b 什么才算"实用 MVP"（工程可用的最小内核清单）

一个能真正用于工程计算的内核，必须覆盖下面这些能力。**前 6 项是"框架内核"，已全部实现并通过解析解与整体平衡验证**；补齐后 3 项即达到"实用 MVP"。

| # | 能力 | 为什么必需 | 状态 |
|---|------|-----------|------|
| 1 | **框架单元**（2D/3D 梁柱） | 建筑与桥梁的主力构件；没有它只能算桁架 | ✅ 已实现（7 个解析解基准全过） |
| 2 | **端部释放**（每端 6 个独立开关，共 12 个） | 连续梁铰、拱肋铰、桁架节点几乎处处用到 | ✅ 已实现（静力凝聚 + 机构限制 + 释放端 `u_b` 端位移；允许同一节点部分释放（梁端铰+柱刚接）；被全部释放的自由度按支座/弹簧或机构判定处理，见 `docs/frame3d-releases.md`） |
| 3 | **分布荷载**（梁上均布荷载） | 恒载、楼面荷载的基本形式 | ✅ 已实现（等效节点荷载 + 固定端项） |
| 4 | **自重**（材料密度 → 节点荷载） | 没有自重就没有内力；重力荷载是所有抗震计算的起点 | ✅ 已实现 |
| 5 | **集中质量** | 动力分析与地震工况的必需输入 | ✅ 已实现（P6 直接可用） |
| 6 | **空间框架** | 三维结构的真实形态（不是把平面框架复制两份） | ✅ 已实现（12×12 标准刚架） |
| 7 | **模态分析** | 抗震设计（振型、周期）与屈曲分析的基础 | ⬜ Phase 3 |
| 8 | **瞬态动力** | 时程分析（超限报告的核心工况之一） | ⬜ Phase 6 |
| 9 | **材料非线性** | 弹塑性、极限状态分析 | ⬜ Phase 5 |

> **当前已达成的"框架内核"能力**：静力线性（1D/2D/3D，桁架 + 框架 + 混合模型）、
> 端部释放、均布荷载、自重与质量、JS/TS 直接调用。补齐 7–9 即为**实用 MVP**。

### 3.3 分析类型

| 分析 | 求解器 | 优先级 | 交付阶段 |
|------|--------|--------|----------|
| 静力线性 | 直接法（稀疏 LU） | **P0** | Phase 1 |
| 静力非线性 | Newton + 载荷增量（自动细分） | **P0** | Phase 4 |
| 特征值/模态 | Lanczos + 移位求逆 或 子空间迭代 + `dsyev` | **P1** | Phase 3 |
| 瞬态动力 | Newmark-β（平均加速度）+ Rayleigh 阻尼 | **P1** | Phase 6 |
| 弧长法（极限状态追踪） | Riks | P2 | Phase 8+ |
| 静力凝聚 / 子结构 | — | 不做 | — |

---

## 4. 数值算法决策

```
装配：Element::tangent(状态) → 局部矩阵 → 全局 COO 三元组累加器
                                              │
                                    每步转 CSC（列压缩）
                                              │
                        COLAMD 排序（填充缩减）→ 符号分解（一次）
                                              │
                        Newton 每次迭代：仅数值分解 → 回代求解
```

**关键性能决策**

1. **符号分解复用**：刚度矩阵的非零结构在弹性阶段恒定 → 符号分析只做一次，整个 Newton/载荷步序列复用。这是把 OpenSees 级别性能带到 wasm 的关键。

```rust
// 结构不变时：analyze 一次，之后每次迭代只 factorize + solve
let mut solver = SparseSolver::analyze(n, &col_ptr, &row_idx)?;   // 符号：COLAMD + 指纹
loop {
    solver.factorize(&col_ptr, &row_idx, &values)?;               // 数值：每次迭代
    solver.solve(&mut rhs)?;                                      // 原地回代
}
```
2. **COO 装配器**：单元贡献可能重复写入同一 (i,j) → 用 triplet 累加后转 CSC（CSC 转换天然求和）。
   ⚠️ 转 CSC 时**必须只合并同一列内的相同行索引**——否则会把下一列的首项并进上一列末尾，
   **矩阵被静默破坏**（已在实现阶段踩过并修复，见 §0.5 缺陷 1）。
   ⚠️ `SparseLu` 需要**完整矩阵**的 CSC（对称问题不能只存下三角）→ 对称存储优化列为 P1 任务。
3. **一致切线刚度**：所有单元提供解析一致切线（不是数值微分），否则 Newton 退化。
4. **收敛准则双判据**：残差范数 ‖R‖ < tol·‖F_ref‖ **且** 能量增量 ‖ΔU‖·‖R‖ < tol_E·‖F_ref‖·‖U‖（防止刚体位移导致的假收敛）。
5. **特征值**：位移谱常用前 10–30 阶 → **移位求逆 Lanczos**（每次求逆用稀疏 LU，复用符号分解）比稠密 `dsyev` 在大模型上快 1–2 个数量级；`dsyev` 仅用于投影小矩阵与验证。
6. **动力**：直接积分（Newmark-β + 迭代求解）优先；模态叠加作为优化项（前提是 Phase 3 已完成）。

---

## 5. 架构与 crate 划分

```
femrs/
├── crates/
│   ├── fem-core/        # 无 wasm 依赖的纯内核：模型、单元、材料、装配、分析类型
│   │                    #   依赖：algebra_linear, num-traits, serde(可选)
│   ├── fem-linalg/      # 薄封装 algebra_linear：稀疏 LU 包装、COLAMD、dsyev、
│   │                    #   Lanczos、装配器（CSC/COO）——隔离第三方 API 变动
│   ├── fem-wasm/        # wasm-bindgen 绑定层（仅此 crate 依赖 wasm 生态）
│   └── fem-cli/         # 原生 CLI：批处理、基准、与 OpenSees 对拍数据生成
├── examples/
│   └── ts-app/          # TS 使用示例（npm 包名 femrs）
├── tests/
│   ├── analytic/        # 解析解基准
│   ├── patch/           # patch test
│   └── parity/          # 与 OpenSees 对拍（需 docker/opensees）
└── benches/             # criterion 基准（10 万 DOF 规模）
```

**依赖方向（单向，禁止回环）**：

```
fem-wasm ──→ fem-core ──→ fem-linalg ──→ algebra_linear
fem-cli  ──→ fem-core
```

- `fem-core` **不得**依赖 wasm 生态（保证 native 与 wasm 行为一致，也便于 CI 双跑）。
- `fem-linalg` 是唯一的"第三方数学库适配层"：`algebra_linear` 升级只改这一个 crate。
- 所有错误用 `thiserror` 定义**语言无关**的错误码枚举，`fem-wasm` 负责映射为 JS 异常字符串（前端好处理）。

### 5.1 Rust 内核接口草案

```rust
// fem-core/src/model.rs
pub trait Element {
    /// 单元自由度总数
    fn ndf(&self) -> usize;
    /// 局部自由度（自由度编号, 位置）映射
    fn dofs(&self) -> &[DofRef];
    /// 返回局部刚度（一致切线）与局部内力
    fn tangent(&self, ctx: &mut ElemCtx) -> Result<(Mat, Vec), FemError>;
    /// 内部力（用于残差装配与内力输出）
    fn internal_force(&self, ctx: &mut ElemCtx) -> Result<Vec, FemError>;
}

pub trait Material {
    fn set_trial(&mut self, state: &TrialState) -> Result<(), FemError>; // 路径相关状态
    fn commit(&mut self);                                               // 步末接受
    fn tangent(&self) -> Mat;                                           // 一致切线
}
```

**Rust 特有的三个设计要点（写错会付出巨大代价）**：

1. **不要用 `Rc<RefCell<>>`**。FEM 的共享可变状态（节点位移被单元回写、材料历史变量）用借用检查硬扛必然成灾。→ 用**索引 + arena**（`Vec<Option<Node>>`、全局 DOF 编号），单元通过 `&[f64]` 读位移，通过 `&mut [f64]` 累加内力。
2. **小矩阵用固定大小数组**：`[[f64; 6]; 6]`、`[[f64; 24]; 24]`（`Copy`），不要 `Vec<f64>` 动态拼装 → 消除堆分配、利于 SIMD、借用简单。
3. **虚表用 `Box<dyn Element>`**（对象安全），但**热路径**（装配内循环）用泛型静态分发或先把 `dyn` 引用收集到 `Vec` 再批量调用。折中方案：单元实现 `Element`，装配时按类型分桶。

---

## 6. 验证与对拍策略（三个层次，缺一不可）

### 6.1 层次一：单元级数学自检（每个单元/材料）

| 自检 | 判定 | 作用 |
|------|------|------|
| 刚体运动不变性 | 施加任意刚体平移+旋转 → 应变能 = 0、应变 = 0 | 抓共旋实现错误（最容易错的环节） |
| 一致切线 vs 数值微分 | ‖K_alg − (dR/du 数值)‖ / ‖K_alg‖ < 1e-6 | 抓切线刚度错误 → 保证 Newton 二次收敛 |
| 刚度矩阵对称性 | ‖K − Kᵀ‖ < 1e-12·‖K‖ | 抓装配错误 |
| 塑性返回映射一致性 | 单调加载下 σ–ε 曲线符合理论；卸载路径斜率 = E | 抓本构错误 |
| 体积/面积保持 | TL 单元在大变形下雅可比为正 | 抓翻转 |

### 6.2 层次二：模型级解析基准

| 算例 | 解析解 |
|------|--------|
| 单杆受拉 | σ = F/A，ε = σ/E |
| 悬臂梁（Euler/Timoshenko） | δ = FL³/3EI（+FL/GAκ） |
| 轴压/扭转杆 | 解析稳定/扭转刚度 |
| 悬臂梁自重 | 解析挠度 |
| 串联弹簧 | 逐级解析 |
| 刚体模态 | 3D 恰 6 个零特征值、2D 恰 3 个 |
| 单自由度自由振动 | ω = √(k/m)，Newmark 能量守恒 |
| 悬臂梁模态 | √(βₙ²EI/(ρA L⁴)) |

### 6.3 层次三：与 OpenSees 对拍（Phase 8 必做）

方法（**不复制 OpenSees 源码**，仅对照数值结果）：

1. 同一模型分别用 **OpenSees `.tcl`** 与 **femrs JSON** 描述，节点编号/单元连接/材料参数逐项一致。
2. 先只对拍**线性弹性**（此时两者数学上应完全一致，差异应达浮点舍入级 ~1e-12 相对误差）。
3. 再对拍**几何非线性**（OpenSees 用 `Corotational` 单元）——注意单元实现差异会导致有限偏差，判据放宽并**记录差异来源**。
4. 对拍脚本输出差异报告（`tests/parity/`），纳入 CI。

> **合规提醒**：重写应基于公开教材公式（Hughes《Finite Element Methods》、Taylor & McKenna《The Geometry of Physics-Based Deformation of Structures》、Bathe）实现；不要逐行翻译 OpenSees 源码，避免许可与衍生作品问题（本项目与 OpenSees 无代码继承关系）。

### 6.4 CI 矩阵

| 目标 | 工具 | 频率 | 实测状态 |
|------|------|------|---------|
| native 单元测试 | `cargo test --workspace` | 每次 push | ✅ 已跑通（12/12） |
| **native vs wasm 数值一致性** | `cargo test --workspace` + `cargo test -p fem-wasm --target wasm32-unknown-unknown`（`.cargo/config.toml` 里配 `runner = "wasm-bindgen-test-runner"`） | 每次 push | ✅ 已跑通（wasm 1/1） |
| wasm 体积门禁 | `wasm-pack build --release` 后体积 < **1.5 MB** | 每次 push | ✅ 当前 **233 KB**（未上 wasm-opt） |
| 基准 | `criterion` | 每日 | ⬜ 待建 |
| OpenSees 对拍 | docker 拉 OpenSees 镜像 | 每日 / 手动 | ⬜ Phase 8 |

> **国内网络注意**：`static.rust-lang.org` 与 `index.crates.io` 直连会超时，
> 需配置镜像（`~/.cargo/config.toml` 使用 tuna 稀疏索引 + `RUSTUP_DIST_SERVER`）。

---

## 7. WASM 封装与 TS API 设计

### 7.1 原则

1. **Rust 内核不感知 JS**；所有跨界数据用 `serde` 结构 + `Float64Array`/`Uint32Array`。
2. **结果零拷贝优先，必要时降级为拷贝**：JS 读取 wasm 内存的视图可能因内存增长而失效 → 对外只暴露"拷贝型" `Float64Array`（`Float64Array::from(slice)`），内部计算仍全在 wasm 线性内存中完成。
3. **大模型走批量接口**：单节点 `addNode` 调用 10 万次会有跨界开销 → 提供 `setNodes(Float64Array, Float64Array)` / `setElements(Uint32Array, Uint32Array)` 的批量路径。
4. **错误可序列化**：Rust 错误 → `{ code: "MATRIX_SINGULAR", message: "...", context: {...} }`，前端可判别。

### 7.2 TS API 草案

```ts
import init, { Model, StaticOptions, ModalOptions } from "femrs";

await init();

const m = new Model();

// —— 批量建模型（推荐，大模型路径）
const coords = new Float64Array([0,0,0,  1,0,0,  0,1,0]);
const conn   = new Uint32Array([0,1, 1,2]);
m.setNodes(coords, /* ndf = */ 2);
m.setElements(conn, /* ndf = */ 2, { type: "truss2d", material: 0, area: 0.01 });

// —— 材料
m.setMaterial(0, { type: "elastic", E: 2.0e8, nu: 0.3 });

// —— 约束与荷载
m.fixNode(0, true, true);
m.addLoad(2, { fx: 0, fy: -1000, fz: 0 });

// —— 求解
const r = m.solveStatic({ nonlinear: false });
console.log(r.displacements);      // Float64Array
console.log(r.reactions);          // Float64Array
console.log(r.converged, r.iterations);

// —— 模态
const mo = m.solveModal({ numModes: 10 });
console.log(mo.frequencies);        // Float64Array (Hz)
console.log(mo.modes);              // Float64Array (nDof × nModes, 列主序)
```

### 7.3 WASM 体积与性能预算

| 指标 | 预算 | 实测 | 手段 |
|------|------|------|------|
| `.wasm` 体积 | ≤ 1.5 MB | ✅ **233 KB**（未上 wasm-opt） | `opt-level = "z"`、`lto = "fat"`、`panic = "abort"`、`codegen-units = 1`、`wasm-opt -Oz`、**不在 wasm 侧用 serde_json**（JS 侧解析 JSON） |
| 启动时间 | < 50 ms | 待测 | 不在 init 阶段做重计算；模型惰性求解 |
| 10 万 DOF 线性静力 | < 20 s | 待测 | 符号分解复用、CSC 存储、COLAMD、连续内存 |
| 内存峰值 | < 1.5 GB | 待测 | 装配器预分配、避免重复拷贝、对称存储优化（§4 优化项） |

> ⚠️ **不要在 `[profile.release]` 里设 `strip = true`**：它会剥掉 wasm 的 `target_features`
> 自定义段，导致 wasm-bindgen / wasm-opt 无法识别已启用特性。体积交给 wasm-opt 处理。

### 7.4 可选：多线程

`wasm-threads` 需要浏览器侧 COOP/COEP 头（跨源隔离），落地摩擦大 → **默认单线程**；若后续确需，打一个 `threads` feature（`wasm-bindgen-rayon` + `SharedArrayBuffer`），不进入 v1.0 关键路径。

---

## 8. 里程碑计划

图例：**D** = 交付物，**A** = 验收标准（可自动判定）

| 阶段 | 周次 | 日期 | 主题 | 交付物 | 验收标准 A |
|------|------|------|------|--------|-----------|
| **P0** ✅ | W1 | 11/23–11/27 | 环境与骨架 | rustup + `wasm32-unknown-unknown` 目标、cargo workspace、CI（native + wasm）、目录与 lint/CI 规范 | `cargo build` 与 `wasm-pack build` 均成功；CI 绿灯 |
| **P1** 🟡 | W2–W4 | 11/30–12/18 | **核心 + 线性求解器** | Node/DOF/Element trait、COO 装配器 → CSC、COLAMD+稀疏 LU 封装、`Truss`(1D/2D/3D) | 单杆解析解误差 < 1e-12 ✅；对称性自检 ✅；1000 单元线性解 99 ms ✅；**剩余**：批量接口、材料体系、对称存储优化 |
| **P1.5** ✅ | W2–W4（插入） | — | **框架内核（实用 MVP 前置）** | `Frame2D`(Euler+Timoshenko)、`Frame3D`(12×12)、端部释放静力凝聚、均布荷载、自重与集中质量、整体平衡检查 | 7 个解析解基准 < 1e-10 ✅；3 个整体平衡方程 ✅；wasm 与 JS 端到端 ✅ |
| **P2** ✅ | W5–W7 | 12/21–1/08 | **2D/3D 连续体** | `Quad4`、`Hex8`、`Tri3`、`Tet4`、平面应力/应变 `D` 矩阵、2×2 与 2×2×2 Gauss | **patch test 通过** ✅（畸变网格精确重现线性场，1e-10）；单轴拉伸精确 ✅；悬臂梁弯曲偏刚为已知特性（完全积分），已用**收敛性检验**守住 ✅ |
| **P3** ✅ | W8–W9 | 1/11–1/15 | **模态分析** | **子空间迭代** + 无质量自由度**隐式静力凝聚** + Jacobi 小型特征解 | SDOF 精确 ✅ 1e-10；悬臂/简支/轴向杆 2–3% ✅；振型质量归一化 ✅ |
| **P4** | W10–W12 | 1/18–2/12 | **非线性静力** | Newton 循环、载荷增量 + 自动细分、**共旋（杆/梁）**、总 Lagrangian（2D 连续体） | 残差二次收敛（log-log 斜率 ≈ 2）；刚体运动零应变能；与 OpenSees CorotTruss 对拍 < 1% |
| **P5** | W13–W15 | 2/15–2/26 | **材料非线性** | `Plastic1D`、von Mises J2 隐式返回映射 + 一致切线 | 一致切线 vs 数值微分 < 1e-6；单调拉伸 σ–ε 解析对照 < 1e-6（**P5.2b** 已把 J2 接到实体单元/分析路径，并修正为增量状态） |
| **P6** ✅ | W16–W17 | 3/01–3/12 | **瞬态动力** | Newmark-β 平均加速度 + Rayleigh 阻尼 + 时间序列荷载 | 能量守恒 < 1e-6 ✅；SDOF 阶跃响应 < 2% ✅；阻尼衰减对理论 ✅ |
| **P7** | W18–W19 | 3/15–3/26 | **WASM 封装** | `fem-wasm` 绑定、批量数据接口、错误映射、npm 包、TS 类型 | `wasm-pack test --node` 通过；`wasm` 体积 < 1.5 MB；TS 示例可跑 |
| **P8** | W20–W22 | 3/29–4/23 | **验证 / 性能 / 发布** | OpenSees 对拍报告、10 万 DOF 基准、规模上限文档、发布 v1.0、README + 示例集 | S1–S8 全部通过；npm 包可安装；文档完整 |

**依赖关系**：P1 → P2 → P3；P2 → P4 → P5；P3 → P6；P1..P6 → P7 → P8。

**并行可能性（两人）**：P3（模态）与 P4（非线性）可在 P2 完成后并行；P7 的接口设计可在 P4 开始时就并行冻结。

### 8a. 已交付的单元内核补丁：P4.1/P4.2 板膜 / P5.1/P5.2 实体（2026-11-26 ~ 27）

> 上表的 P2 只列到"连续体单元线性静力 MVP"。此后为"上层建模平台可安全使用"
> 补了两个**收敛范围**的内核交付；它们复用同一套 `Element` 接口与零刚度自动约束，
> 不改变既有单元语义。

| 交付 | 内容 | 能力边界 | 文档 |
|---|---|---|---|
| **P4.1** 纯板/纯膜 | `plate4` / `membrane4`（共享 shell4 积分、被抑制项精确 0）；零刚度自动约束；`autoConstrained` 输出 | 只支持轴对齐面的线性静力 + 模态；倾斜面/非线性/屈曲/时程 → 显式报错 | [docs/plate-membrane.md](./docs/plate-membrane.md) |
| **P4.2** 板膜深化 | 倾斜面**自动结点局部基**（任意平面朝向，线性静力 + 模态）；`plate4_corotational` / `membrane4_corotational` 接入非线性静力/弧长（`addPlate4Corotational` / `addMembrane4Corotational`）；`autoLocalAxisNodes` / `autoLocalAxes`；温度边界（纯膜梯度 / 面内非均匀温度显式拒绝） | 三角板/膜、屈曲/P-Δ/时程/施工阶段、随动压力 → 显式拒绝；共旋版温度不支持；旧轴对齐模型逐位不变（1818 行 to_bits + 10 组 wasm 位模式哈希） | [docs/plate-membrane.md](./docs/plate-membrane.md) |
| **P4.2b** 三角板/膜 | `Shell3Behavior::{Shell,Plate,Membrane}`（复用 CST/DKT 积木，被抑制项精确 0）；`plate3`/`membrane3`（面压/膜牵引一致节点力 `A/3`、温度梯度/均匀升温、自动局部基）；`plate3_corotational`/`membrane3_corotational` 接入非线性静力/弧长；wasm `addPlate3`/`addMembrane3`/`addPlate3Corotational`/`addMembrane3Corotational` | 三角屈曲/P-Δ/时程/阶段、随动压力、面内非均匀温度、结点实体化中间结点 → 显式拒绝/未做；共旋三角版温度不支持；旧模型 7 组内核 + 10 组 wasm 位模式哈希与 `3ef019d` 相同 | [docs/plate-membrane.md](./docs/plate-membrane.md) |
| **P5.1** 实体单元 | `hex8` / `tet4` 的 `density`、6 自由度混合模型（实体-框架 = **铰接**）、应力恢复 `solidStresses`、分析路径门禁 | 只支持线性静力 + 模态；几何非线性用 `hex8_tl`（P5.2）、材料非线性用 `hex8_j2`（P5.2b，已接线） | [docs/solid-elements.md](./docs/solid-elements.md) |
| **P5.2** 实体单元深化 | `hex8_tl` 接入非线性静力/弧长（`addHex8TL`）、实体面压力（6/4 面，外法向）、实体均匀温度、刚接 `addRigidLink`、六路径门禁；**修正 `Hex8TL` 的变分不一致**（补 `B_NL` + 正确几何刚度块） | 线性实体仍不进非线性；`hex8_tl` 不进模态/屈曲/P-Δ/时程/施工阶段；温度只均匀升温 | [docs/solid-elements.md](./docs/solid-elements.md) |
| **P5.2b** 实体材料非线性 | `hex8_j2`（2×2×2 Gauss J2 弹塑性）接入模型入口 `add_hex8_j2` / 分析路径（非线性静力 + 弧长）/ wasm `addHex8J2` / `solidStresses`（已提交塑性状态 + `equivalentPlasticStrain`）；**修正 J2 本构状态**（`J2State` 增塑性应变张量，卸载/反向/循环正确）；门禁：线性静力/模态/屈曲/P-Δ/时程/施工阶段/影响线点名 `hex8_j2`，`hex8_tl+hex8_j2` 混用拒绝；`tangent` 装配优化（debug 单次求解 16.5 s → 3.8 s） | **小应变**、仅等向线性硬化；`tet4` 材料非线性、几何+材料耦合、实体施工阶段/时程、损伤/混凝土、随动硬化 → 未做/显式拒绝；`hex8_j2` 无面压/温度；弯曲离散偏刚（悬臂首次屈服 +112%/+225%，误差随网格细化下降）；旧模型位模式对 `2bcfd0f` 逐位不变 | [docs/solid-elements.md](./docs/solid-elements.md) |

**接口一致性**：两个交付共用 `Element::suppressed_global_comps(&ctx, ndf)`、
`analysis::assemble` §3b 的"零对角 + 无荷载 → 隐式固定"规则、`autoConstrained`
结果出口与 `NOT_IMPLEMENTED` 门禁模式；各自用 `is_plate_or_membrane()` /
`is_solid()` 区分，消息文本互不覆盖。实体在 `ndf=6` 时声明转动分量
`[3,4,5]` 无刚度；与框架/壳共结点时由后者提供转动刚度 ⇒ **铰接**
（刚接需要刚性连接/MPC，归 P5.2）。

---

## 8b. 性能基线与 WASM 适用性（2026-11-18 实测）

完整数据与复现方式见 **[PERF.md](./PERF.md)**。要点：

| 结论 | 数据 |
|------|------|
| **WASM 不是瓶颈** | wasm / native 时间比 **0.65–1.68×**（大模型集中 1.1–1.4×） |
| **填充率是真正的墙** | 桁架类填充率 1.33；2D 框架 26.6；3D 框架 13.7；数值分解占总耗时 **85–95%** |
| **内存不是约束** | 6.75 万自由度框架模型 wasm 峰值 RSS 411 MB，距 4 GB 上限还有约 10 倍 |
| **浏览器可用规模** | 桁架 10 万 DOF（1.2 s）；2D 框架 1 万 DOF（2.6 s）；3D 框架 5 千 DOF（0.8 s） |
| **迭代法有边界** | 2D 框架大模型快 1.5–2.4×，但迭代数随规模线性增长；**3D 框架上 AMG-PCG 不收敛** |

**性能工作还抓出一个直接法会静默算错的单元缺陷**：3D 框架单元 4×4 弯曲块的 `2L²` 项符号错
→ 刚度矩阵最小特征值为负（−6.9×10⁸）→ 直接法仍能给出"结果"，只有迭代法会 breakdown。
已修复，并新增 `tests/psd.rs`（约束后矩阵必须正定）与 3D 双单元解析解基准。

**改进优先级（P0' 已完成并验证）**：
① ~~对称 LDL^T~~ ✅ **已完成**：框架类模型快 **2.5–3.6×**（wasm：3 万自由度 40 s → 16 s）；
② LDL^T 超节点化 🟡（列内前缀截断已完成：桁架类 1.8× 改善；稠密 front panel 待做，见 PERF.md §4d）→ ③ 嵌套剖分排序 →
④ 装配层 arena/批量接口 → ⑤ wasm SIMD128；
⑤ 若需十万级自由度迭代法，引入成熟 AMG（AMGCL/Hypre 的 elasticity 配置）而非自研。

> ✅ **对称稀疏 LDL^T（P0'）已落地**：`crates/fem-linalg/src/{ldlt,ordering}.rs`，
> 正确性由「`L·D·Lᵀ` 逐项重构 == A（1e-12）」「三对角/带状/随机 SPD 与稠密解一致」「置换一致」三项测试守住；
> 性能收益见 [PERF.md](./PERF.md) §4c。用法：`femrs bench <kind> <n> --ldlt`。

> ⚠️ **自研节点块聚合 AMG 已完成并评估**：实现正确（Galerkin 恒等式、V-cycle 正定性、
> 块状拉普拉斯收敛均通过测试），但在真实结构矩阵上 **2D/3D 框架不收敛、桁架网比直接法慢 30×**，
> 判定为不可行（根因与替代方案见 [PERF.md](./PERF.md) §4b）。代码保留为实验通道 `--block`。

## 9. 风险登记册

| ID | 风险 | 概率 | 影响 | 缓解措施 | 触发信号 |
|----|------|------|------|---------|---------|
| R1 | wasm32 内存 4 GB 上限，大模型 OOM | 中 | 高 | 符号分解复用、CSC 存储；实测规模上限写入文档；必要时提供 native 版 | Phase 8 基准超 1.5 GB |
| R2 | 一致切线写错 → Newton 退化 | **高** | 高 | 每个单元/材料强制"切线 vs 数值微分"单元测试（§6.1），CI 门禁 | 迭代次数 > 20 仍不收敛 |
| R3 | 共旋/总 Lagrangian 公式实现错误 | **高** | 高 | 刚体运动不变性测试；教材公式逐条对照；先用 1D 验证再推广到 2D/3D | 刚体运动下应变能 ≠ 0 |
| R4 | wasm 体积超标 | 中 | 中 | `opt-level="z"`+LTO+panic=abort；wasm 侧不用 serde_json | P7 体积 > 1.5 MB |
| R5 | `algebra_linear` 处于活跃开发（2.1.1，2026-10 发布），API 可能变动 | 中 | 中 | 依赖锁版本；所有调用收敛到 `fem-linalg` 一个 crate；CI 加 API 编译守卫 | 上游 breaking change |
| R6 | 隐式 Newmark 遇高频/刚体模态 → 虚假阻尼 | 中 | 中 | 平均加速度法（无条件稳定）；自由振动能量守恒测试；必要时质量缩放/HHT | 能量单调衰减 |
| R7 | 特征值在 3D 模型上收敛慢/丢模态 | 中 | 中 | 移位求逆 Lanczos + 刚体模态检查 + 与稠密 `dsyev` 小模型交叉验证 | 刚体模态数 ≠ 6 |
| R8 | 数值结果与 OpenSees 不一致（几何非线性） | **高** | 中 | 判据分级：线性要求 1e-10，非线性放宽并**逐项记录差异来源**；优先只承诺线性严格对拍 | 对拍报告超差 |
| R9 | 范围蠕变（想加壳单元/接触） | **高** | 高 | §1 Non-Goals 清单；任何新增需重估路线图 | 出现"顺手加个壳单元"的需求 |
| R10 | 单人进度滑落 | 中 | 中 | 每阶段设 A（自动可判定）；每周产出可运行增量；Phase 7 可裁剪 | 连续 2 周未完成 A |

---

## 10. 资源估算

| 角色 | 投入 | 说明 |
|------|------|------|
| 核心开发（结构力学 + Rust） | **1.0 FTE × 22 周** | 必须同时懂结构力学与非线形算法 |
| 结构力学复核（兼职） | 0.2 FTE | 公式复核、基准算例确认 |
| TS/前端对接（兼职） | 0.1 FTE | 仅 P7 |
| **总人力** | **约 5.6 人月** | v1.0 |

> 若目标是"能替代日常 80% 分析"的成熟度（增加壳单元、更多本构、弧长法、GUI），再追加 **6–10 人月**。

---

## 11. 第 1 周清单（**已完成，2026-11-18**）

```bash
# 1. 工具链（国内需走镜像，否则 static.rust-lang.org 直连超时）
export RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
export RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo install wasm-pack --locked
# crates.io 也走镜像（~/.cargo/config.toml 使用 tuna 稀疏索引）

# 2. 验证骨架（已全部通过）
cargo test --workspace                                      # ✅ 12/12
cargo run -p fem-cli                                        # ✅ 解析解精确复现
cargo test -p fem-wasm --target wasm32-unknown-unknown       # ✅ 1/1（Node 内实跑）
wasm-pack build crates/fem-wasm --target web --release        # ✅ 233 KB
```

### 下一步（P1 剩余，约 2 周）

1. **批量数据接口** `setNodes(Float64Array)` / `setElements(Uint32Array)` —— 避免 10 万次跨界调用。
2. **对称存储优化**：当前装配器输出**全矩阵** CSC（`SparseLu` 的硬性要求）→ 内存翻倍；
   实现"下三角存储 + 分解前展开"或自研对称 LDL^T。
3. **单元注册表 + 材料体系**：`Element` 工厂 + `Material` trait（`set_trial`/`commit`/`tangent`）。
4. **材料 trait 与单元解耦**：`Truss` 改为持有 `Material` 引用（支持弹性/弹塑性切换）。
5. **CI**：GitHub Actions（native + wasm32 + 体积门禁）。
6. **补齐 `Quad4`/`Hex8` 的高斯积分框架**（P2 起点）。

> **经验教训（写进 Code Review 清单）**：本次实现中出现的 5 个缺陷里，
> 有 3 个属于"**数值结果错误但不报错**"的类型（CSC 跨列误合并、半存储 CSC、反力符号），
> 只有解析解对照的单元测试能抓住它们。**每个单元/装配器都必须配一个解析解测试**，这是硬规矩。

---

## 附录 A：数值公式速查（实现时对照）

| 主题 | 公式 | 来源 |
|------|------|------|
| 共旋框架 | 局部坐标 = R(θ)·(x − x_c)；局部刚度组装后回转 | Hughes,《Finite Element Methods》Ch.2 |
| TL 连续体 | `K_T = ∫ (B + B_L)ᵀ S (B + B_L) dV`，S 为 2PK 应力 | Simo & Taylor,《A Methodology for the Continuum Simulation of Large-Strain Isotropic Elasticity》 |
| J2 返回映射 | 弹性预测 → 偏差应力投影到屈服面 → 塑性修正 → 一致切线 | Hughes,《Plasticity of Steels》 |
| 混合控制 Newton | 载荷增量自动细分 + 残差/能量双判据 | Belytschko et al.,《Nonlinear FE》 |
| Lanczos 移位求逆 | `K⁻¹M` 的对称化 `M^{1/2}K⁻¹M^{1/2}`，Cholesky 重正交 | Paige & Saunders,《Solution of Sparse Symmetric Eigenvalue Problems》 |
| Newmark 平均加速度 | β = 1/4, γ = 1/2，无条件稳定 | Newmark 1959 |

## 附录 B：目录与关键文件

见 §5。核心待写文件清单（P1 阶段）：

```
crates/fem-core/src/
  lib.rs            # FemError、Result
  model.rs          # Model, Node, DofMap
  element/mod.rs    # Element trait, ElemCtx
  element/truss.rs
  material/mod.rs   # Material trait
  material/elastic.rs
  assembly.rs       # CooAssembler -> Csc
  analysis/linear.rs
crates/fem-linalg/src/
  sparse_lu.rs      # algebra_linear::sparse::SparseLu 封装
  ordering.rs       # colamd_order 封装
  eigen.rs          # Lanczos + dsyev
crates/fem-wasm/src/
  lib.rs            # wasm_bindgen 导出
  model_js.rs
  types.rs          # serde 化的选项/结果结构
```
