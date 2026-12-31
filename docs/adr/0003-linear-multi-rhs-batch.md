# ADR-0003：线性静力的多列 RHS 批量求解（v0.4.1）

- 状态：已采纳（2026-12-31）
- 版本：workspace `0.4.0` → `0.4.1`
- 相关实现：`fem-linalg`、`fem-core::analysis`、`fem-cli::sidecar_v2`、
  `fem-wasm::static_batch`、bio `bio-struct-solver-femrs`。

## 背景

Bio 的 5199 汕头站模型有 6 个线性静力工况、6106 个节点、19412 个单元
（`frame3d` + `shell3`）。此前每个工况都重建完整模型、重新分解一次刚度矩阵，
逐工况求解耗时约 121 s；6 次分解是主要成本，而且底层求解接口只接受单列 RHS，
批量求解只能在调用方拼多次回代。

目标是把「多列 RHS」变成**唯一底层线性求解接口**，同时保留单工况语义入口
（`FactoredSystem::solve_case`、WASM `solveStaticFactored` / sidecar `solve`
等），不改变任何既有结果口径。

## 决策

### 1. `fem-linalg`：只保留多列 RHS 接口

`SparseSolver::solve`、`Ldlt::solve`、`Ldlt::solve_with_scratch`、旧模型兼容
LDLᵀ，以及迭代法的 `AmgSolver::solve` / `NodalBlockAmg::solve_pcg` 统一为：

```text
solve(b: &mut [f64], nrhs: usize)
b.len() == n * nrhs，列主序；第 i 列 = b[i*n .. (i+1)*n]
```

（迭代法保留 `rhs` / `x` 两个缓冲以支持初始猜测，但两者同样按列主序、长度均为
`n × nrhs`；返回最坏列的迭代次数 / 相对残差。）纯单列 RHS 的底层接口全部
删除，单列即 `nrhs = 1`。逐列回代的语义入口
（`FactoredSystem::solve_case`、sidecar 单列 `solve`、WASM
`solveStaticFactored`）保留：它们不是第二套单列实现，而是对多列接口的
`nrhs=1` 封装 + 单工况建模 / 结果恢复。LDLᵀ 复用同一 scratch 逐列回代；Direct
底层临时仍按列调用上游 `SparseLu::solve`（上游没有多列入口），但对外接口与
上层批量路径已经统一。

### 2. `fem-core`：一次分解、多列装配、一次回代

- `LinearCase` 描述一个工况（节点荷载 + 重力 + `gravity_elements`）。
- `FactoredSystem::linear_batch()` 返回增量构建器 `LinearCaseBatch`：
  `push_case` 装配一列 RHS，`solve` 一次回代全部列，`recover_case` 逐工况恢复
  结果。
- `FactoredSystem::solve_cases` 是一次性入口；它调用 `linear_batch`，并把
  「施加该工况荷载」的回调在第一遍（装配 RHS）和第二遍（恢复端力 / 端位移）
  各调一次。第二遍必须重新跑 `prepare_case`，以刷新单元内部由荷载派生的恢复
  缓存（例如 Frame2D 的自重端力）。
- 结果恢复仍逐工况进行；`timing.solve_ms` 是整批共享的回代时间，
  `total_ms` 是整批时间，不能跨工况相加。
- 多工况批量仍要求同一刚度基；结构签名 / 固定集合校验、MPC / 悬链线拒绝等
  既有守卫全部保留。MPC / 悬链线不能被批量，继续逐工况求解。

### 3. sidecar v2：`solve.batch`

- 新命令 `solve.batch`：已提交的结构模型 + 每工况独立荷载 op 列表。
- 服务端先对每个 case 自动 `clearLoads`，再重放该 case 的 `ops`；第一遍装配
  RHS，一次回代，第二遍重放并恢复结果。每个 case 的结果都作为 `result.open`
  帧（带 `caseId`）放进 `results.open.results`，并各自登记 `resultId` /
  `load_epoch`。
- 只支持线性静力、`solver = direct/lu`；`caseId` 唯一、结果总数受
  `maxResults` 限制；每 case 的 op 上限单独为
  `limits.maxBatchOpsPerCase`（当前 100000，与 `model.extend` 的
  `maxOpsPerChunk = 10000` 分开，避免大型模型的数万条节点荷载整批退回）。
- 批量白名单只含荷载 op（节点力、杆 / 壳 / 面压力、温度、初应变等），不含
  质量 / 荷载模式 / 地面运动 / 悬链线荷载或任何结构 op。
- 新能力位 `linear.batch-rhs`；旧 `solve` / `reuseFactor` / `model.update`
  不变。批量结果的模型停在最后一个 case，因此只有最后一个 `resultId`
  可与 `query` 的 `load_epoch` 匹配；需要实体 / 悬链线查询的模型不走该入口。

### 4. WASM：`FemStaticBatch`

`prepareStatic` / `solveStaticFactored` 继续作为单工况语义入口。新增的
`FemStaticBatch` 接受每个工况各一个**结构相同、荷载不同**的 `FemModel`：

- `addCase(model, gravity, gravityElements?)` 消费 `FemModel`；
- `solve()` 用第一个模型做一次刚度分解，其余模型只用于装配各自 RHS 和恢复
  各自结果，返回按加入顺序排列的 `StaticResult` 数组；
- 批量对象一次性使用，`solve()` 成功后释放内部模型；失败时整体失败，不返回
  部分结果。

WASM 侧没有重复实现荷载 op：调用方直接给出完整模型，避免引入第二套荷载语义。

### 5. Bio：原生 sidecar 的保守批量快路径

`FemrsSolver.solve()` 在 `runAnalysis` 之前，对本次请求的工况做一次批量
预计算（仅优化路径，不改变编排 / 依赖图 / 组合 / 状态表）：

- 资格：后端实现 `solveLinearBatch` 且握手声明 `linear.batch-rhs`；模型只含
  `frame3d` / `shell3` / `shell4`；无 MPC；无续算链；无工况强制位移；无实体 /
  悬链线 / 索内集中荷载；无实体面压；无 frame3d 温度梯度；每个 case 的 op
  数不超过 `maxBatchOpsPerCase`；
- 基模型由结构 + 约束组成，不含工况荷载；每个 case 用 `createModel` 记录器
  生成纯荷载程序，调用 `solve.batch` 一次拿回结果；
- 结果仍由既有的 `#linearCaseResult` 统一收尾（端力 / 端位移 / 质量 /
  自动约束 / 自动局部基），因此批量与逐工况不可能各算一套口径；
- 任何不满足或失败都静默回退逐工况——批量失败不会变成错误结果，最终错误由
  原路径产生。

`FemrsSolver.#solveCaseStatic` 只在本次顶层 `solve()` 内命中预计算结果；公开
的 `solveCase()` 仍逐工况求解，不会被批量缓存污染。

## 验证

- `fem-linalg`：46 个单测 + 2 个 doctest；直接法 / LDLᵀ 的多列测试断言「n 列
  结果与逐列逐位一致」，AMG / 块 AMG 多列测试用已知解析解验证两列互不串扰。
- `fem-core`：多工况测试覆盖节点力 / 分布荷载 / 壳压 / 温度 / 初始应变 /
  自重 / `gravity_elements` / 指定位移 / 集中质量，并与逐工况 `solve_case`
  逐位对拍；MPC / 悬链线 / 结构变化显式拒绝。
- `fem-cli`：sidecar `solve.batch` 与逐工况 `solve` 对拍，覆盖结果列、错误码、
  能力位与握手上限。
- `fem-wasm`：`FemStaticBatch` 与逐工况 `solveStatic` 逐位对拍；node 冒烟脚本
  覆盖 JS 绑定、`caseCount`、一次性语义与空批量。
- Bio 原生真机：`frame3d` 与 `shell3` 两工况批量与逐工况 `solveCase` 全字段
  逐位一致；协议解析测试覆盖 `results.open` / `caseId` / 畸形帧。
- 5199 同模型（6106 节点 / 19412 单元 / 6 个线性静力工况），新 sidecar 0.4.1
  实测 `solver.solve`（`includeCombinations=false`）：
  - 批量：38.037 s（一次 `solve.batch`，0 次逐工况 `solve`）；
  - 逐工况：105.216 s（6 次 `solve`）；
  - 加速 2.77×（节省 67.18 s），6 个工况的 `CaseResult` 所有字段逐位一致。

## 后果 / 边界

- 批量是**线性静力专用**优化；模态 / 屈曲 / 时程 / 非线性 / 弧长继续逐工况。
- 含 MPC / 悬链线 / 实体的模型不批量（WASM 与 sidecar 的内核批量入口明确
  拒绝；Bio 资格检查提前回退）。
- `solve.batch` 一次请求最多 `maxBatchOpsPerCase` 个 op；大型模型的数万条
  节点荷载已覆盖，但更大的模型应改用更紧凑的批量 op 编码（未实现，避免在
  本版引入第二套荷载语义）。
- 旧 `solve` / `reuseFactor` / `model.update` 与旧 API 签名保持兼容；
  0.4.1 的批量路径不改变旧结果的数值口径。
