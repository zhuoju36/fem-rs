# 原生 `femrs` sidecar 协议 v2（实现说明）

> 状态：**已实现**（`fem-rs` 本仓库 `crates/fem-cli/src/sidecar_v2/`）。
> 设计依据：`bio/docs/plans/femrs-sidecar-protocol-v2.md` 与
> `bio/docs/plans/femrs-sidecar-capability-matrix.md`（只读参考，未改动 bio 仓库）。
> v1（`--sidecar`）保持原样并在同一二进制并行可用。

## 1. 启动

```bash
femrs --sidecar              # 双协议入口（见下）：500ms 内收到 hello → v2；否则 v1
femrs --sidecar-v2           # 严格 v2：客户端先发 hello，服务端才回 ready
femrs --sidecar --protocol 2 # 等价于 --sidecar-v2
femrs --sidecar-v1           # 严格 v1：服务端先发 ready（protocolVersion = 1）
femrs --sidecar --protocol 1 # 等价于 --sidecar-v1
```

**为什么 `--sidecar` 是双协议入口**：Bio 的 v2 客户端
（`sidecar-v2-client.ts`）默认仍以 `['--sidecar']` 启动（`plugin.ts` 的
`FemrsNativeBackend({ binaryPath })` 不传 args），它要求“客户端先发 hello、
服务端不能先发 ready”；而旧 v1 客户端也以 `--sidecar` 启动、只等 ready。
两者只能靠首帧区分：v2 客户端会立刻写 `hello`，v1 客户端不会发任何东西。
因此 `--sidecar` 在 `AUTO_DETECT_GRACE`（500ms）内等一个非空首帧：
收到 `hello` 就按严格 v2 继续（**不先发 ready**）；否则按 v1 发 ready。
需要确定性握手时显式用 `--sidecar-v2` / `--sidecar-v1`（或 `--protocol`）。

> 对 Bio 侧的建议：把 `FemrsNativeBackend` 的启动参数显式设为
> `['--sidecar-v2']`（或在插件配置里暴露 args），这样不依赖 500ms 探测窗口；
> 在此之前默认的 `--sidecar` 已可直接与 `sidecar-v2-client.ts` 完成 e2e。

v2 是**破坏性协议**：`hello.protocolVersion` 必须等于 `2`，否则回
`unsupported_protocol_version` 并**退出**（不做尽力兼容）。v1 不需要
`hello`；在 v1 会话里发 `hello` 会被当作未知请求（`invalid_json`）。

## 2. 帧与生命周期

- `stdin`/`stdout`：UTF-8 NDJSON，一行一个对象；`stderr` 只放诊断。
- 服务端**串行**处理命令；v2 不提供同一进程内的并发求解。
- 会话 = 进程。`sessionId` 在 `ready` 里给出；服务端重启后所有
  `modelId` / `resultId` 失效（`unknown_model` / `unknown_result`）。
- 除 `hello` 外，任何命令都可以带 `id`（字符串）；响应原样回带，缺省为
  `null`。**`id` 不用于多路复用**。
- **致命错误**（回一条 `error` 后退出）：`invalid_json`、`unknown_message`、
  `unsupported_protocol_version`、`session_mismatch`、`hello_required`、
  `hello` 帧自身畸形。其余错误都是**非致命**的：会话继续可用。
- 读端 EOF 与服务端 `shutdown` 都会让进程正常退出。

### 2.1 命令总览

| 客户端 → 服务端 | 响应 | 说明 |
|---|---|---|
| `hello {protocolVersion, client?}` | `ready` | 必须最先发送；能力见下 |
| `ping` | `pong {kernelVersion}` | 存活探测 |
| `status` | `status {sessionId, kernelVersion, models, results}` | 诊断 |
| `model.begin {ndf, dim?, program?}` | `model {modelId, program, ndf, dim}` | `program` 缺省 `"model"`；`"staged"` 为施工阶段/续算链程序 |
| `model.extend {modelId, index, ops}` | `model.ack {modelId, index, applied}` | `index` 从 0 严格递增；每块 ≤ `maxOpsPerChunk` |
| `model.update {modelId, ops}` | `model.updated {modelId, applied}` | **仅 `program:"model"`**、commit 之后逐工况改荷载；只接受荷载 op 白名单（§4.3）；结构 op 在施加前整体拒绝；部分失败错误帧带 `applied` |
| `model.commit {modelId}` | `model.committed {counts:{ops,nodes,elements,stages}}` | 成功后模型才可求解 |
| `model.release {modelId}` | `model.released` | 同时释放该模型上的全部结果（含查询结果） |
| `solve {modelId, analysis, options?}` | `result.open` | 见 §4 |
| `solve.batch {modelId, analysis, options?, cases}` | `results.open` | 线性静力一次分解、多列 RHS 回代；每个 case 独立荷载 op，见 §4.4 |
| `result.read {resultId, column, offset, count}` | `result.data` | 见 §5 |
| `result.release {resultId}` | `result.released` | |
| `query {modelId, fromResultId, kind, args?}` | `result.open` | `kind`: `solid-stresses` / `tension-membrane` / `shell-stresses` / `catenary` / `catenary-shape`；`shell-stresses` 的 `args` 见 §6 |
| `shutdown` | `bye` | 优雅退出 |
| `cancel` | `error unsupported_feature` | v2 **不承诺**协作取消（见 §7） |
| `batch_solve` / `bench` | `error unsupported_feature` | 仅 v1 命令；v2 的多工况线性批量是 `solve.batch`（§4.4），其余用逐次 `solve` + `result.read` |

模型构建是**分块、顺序执行**的：`model.extend` 里 op 按数组顺序施加，
服务端不重排（`setFrameLoad` 必须在对应 `addFrame3D` 之后）。
任一 op 失败 → 该 `modelId` 作废（`failed=true`），错误帧带
`opIndex`（本块内的 0 基下标）与 `op`（op 名）；只能 `model.release` 后重建。
服务端不回滚已施加的 op。

## 3. 握手与能力

```json
{"type":"hello","protocolVersion":2,"client":"bio/..."}
```

```json
{"type":"ready","id":"...","protocolVersion":2,"kernelVersion":"0.3.0",
 "pid":4321,"threads":8,"sessionId":"s-...",
 "capabilities":{
   "analysis":["linear","modal","buckling","pdelta","nonlinear","arc-length","transient","nonlinear-transient","steady-state","staged-nonlinear"],
   "elements":[/* 23 个 Bio 元素类型 id，与 FEMRS_SUPPORTED_TYPES 同词表 */],
   "features":["gravity","modal.participation","staged","result.element-forces",
               "frame3d.releases","shell4.pressure","mpc","node-local-axes",
               "springs","prescribed-displacement","query.solid-stresses","query.shell-stresses", "..."],
   "limits":{"ndfMax":6,"maxOpsPerChunk":10000,"maxBatchOpsPerCase":100000,
             "maxResultValuesPerRead":1048576,"maxModels":8,"maxResults":16},
   "notes":{"response-spectrum":"...","bioAnalysisAliases":{...}}
 }}
```

- `analysis` 是**内核求解入口名**。`response-spectrum` 不在其中：它由
  `modal` 的参与系数在 TS 里组合（与设计一致）。`staged-nonlinear` 是设计
  §3.5 之外的补充命令面（`program:"staged"` 的求解入口），能力位里已声明；它
  与 Bio `FemrsSolveCall.analysis` 的 `'staged-nonlinear'`（经
  `protocolAnalysisOf` 原样透传）一致。`staged` 也接受为别名。
- `elements` 只列 Bio 的 23 类元素 id。内核还有 `truss` / `frame2d` /
  `truss-bimodular` / `catenary-cable` 等额外 op（兼容旧 `FemrsModel` 测试面、Stage 2 双模量桁架与悬链线索），
  不在 Bio 词表里，用 `features` 的 `kernel-element.truss` /
  `kernel-element.frame2d` / `kernel-element.truss-bimodular` /
  `kernel-element.catenary-cable` 标注。
- `features` 是跨分析/跨单元特性的**稳定字符串标签**（非位掩码）。未声明 = 不可用。
  完整清单见 `crates/fem-cli/src/sidecar_v2/mod.rs` 的 `FEATURES`。
  **求解选项 / 批量与结果能力**：`linear.reuse-factor`（`solve` 的 `linear.reuseFactor`，一次分解逐工况复用）、`linear.batch-rhs`（`solve.batch` 多工况矩阵 RHS，见 §4.4）、`model.load-update`（已提交模型通过 `model.update` 原地清/加荷载，注意每次修改会推进模型荷载代次，使旧 `resultId` 不可再用于派生 `query`）、`modal.participation`（模态参与系数与逐阶累计参与比）、
  `modal.mode-forces`（`includeModeForces` + 逐模端力/反力，ADR-0075）、
  `modal.mode-forces.max-scalars`（`maxForceScalars` 逐模端力/反力单表上限选项，B-08）、
  `modal.solver-options`（`subspaceExtra` 等模态收敛选项，B-06）、
  `result.step-state`（`nonlinear` / `nonlinear-transient` 结果携带逐荷载步/帧
  最小单元状态列 `stepState*`）、`result.arclength-point-results`（弧长结果
  额外给出路径点平铺的 `reactions` / `springForces` 与对齐的 `stepState*` 帧）、
  `result.staged-steps`（施工阶段逐成功步结果列）、`step-recovery`
  （`analysis:"step-recovery"` 单步恢复）、`step-recovery.batch`
  （`analysis:"step-recovery-batch"` 批量恢复），以及 `step-recovery.*` 细项
  （`arc-length` / `hht` / `accelerations` / `solid-stresses` /
  `tension-membrane` / `catenary` / `catenary-shape` / `staged`，见 §4.5）。
  **正交各向异性相关标签（Stage 1–5）**：
  - `orthotropic-2d`：`add*` 的 `ortho` 字段 + `setElementOrthotropic2D`
    （Shell3/Shell4/Plate/Membrane/TensionMembrane4 及其共旋版）；
  - `orthotropic-3d`：`add*` 的 `ortho` 字段 + `setElementOrthotropic3D`
    （`hex8` / `tet4` / `hex8-tl`）；
  - `frame3d.ortho-shear`：`addFrame3D` 的 `gY/gZ/gTorsion` +
    `setFrame3DOrthoShear`；
  - `frame3d.shear-modulus`：`setElementShearModulus`
    （`frame3d` / `frame3d-corotational`）；
  - `kernel-element.truss-bimodular`：`addTrussBimodular`（内核额外元素，不在
    Bio 23 类词表里）。
- `limits` 为硬上限（超出显式失败）。
- `notes` 是附加诊断信息（不是能力判断依据）：给出 Bio 分析类型别名
  （`nonlinear-static`→`nonlinear`、`p-delta`→`pdelta`、`time-history`→`transient`）
  与 `response-spectrum` 的说明。
- `kernelVersion` **只用于溯源/日志**，不用于推断能力；能力只认 `capabilities`。
- `threads`：进程可用并行度。**单次求解内核是单线程**；多线程只出现在 v1 的
  `batch_solve`（v1 命令，v2 不提供；v2 的多工况批量是 `solve.batch`，仍是一次分解 + 多列 RHS，不改变单线程语义）。不要据此承诺单解加速比。

## 4. 求解与结果列

`solve.analysis` 接受内核名与 Bio 别名：

| 传入 `analysis` | 内核入口 | options（camelCase，未知字段失败） |
|---|---|---|
| `linear` | `solve_linear_with` / `_ldlt` / `_iterative`；`reuseFactor:true` 时走 `assemble_and_factor_for_cases` + `solve_case` | `gravity?`, `solver?` (`direct`/`lu`/`ldlt`/`amg-pcg`/`amg`/`iterative`), `reuseFactor?` |
| `modal` | `solve_modal` | `numModes?`, `maxIter?`, `tol?`, `subspaceExtra?`, `includeModeForces?`, `maxForceScalars?` |
| `buckling` | `solve_buckling` | `numModes?`, `maxIter?`, `tol?` |
| `pdelta` / `p-delta` | `solve_p_delta` | `maxIter?`, `tol?` / `tolerance?` |
| `nonlinear` / `nonlinear-static` | `solve_static_nonlinear` | `loadSteps?`, `maxIter?`, `tol?` / `tolerance?` |
| `arc-length` | `solve_arc_length` | `maxSteps?`, `maxIter?`, `tol?` / `tolerance?`, `psi?` |
| `transient` / `time-history` | `solve_transient` | `dt`, `steps`, `rayleighMass`, `rayleighStiffness`（均必填） |
| `nonlinear-transient` / `nonlinear-time-history` | `solve_nonlinear_transient` | `dt`, `steps`, `rayleighMass`, `rayleighStiffness`, `alpha?`, `maxIter?`, `tol?`/`tolerance?` |
| `steady-state` / `harmonic` | `solve_steady_state` | `frequencies`, `rayleighMass?`, `rayleighStiffness?` |
| `staged-nonlinear`（别名 `staged`） | `solve_staged_nonlinear` | `maxIter?`, `tol?`/`tolerance?`, `substeps?` |
| `step-recovery` | `recover_*_step_from_state`（不重新求解） | `kind`, `displacements`, `velocities?`, `loadFactor?`, `initialState?`, `previousState?`, `time?`, `rayleighMass?`, `rayleighStiffness?`, `alpha?`, `initialFrame?`, `previousFrame?`, `accelerations?`, `catenaryPointsPerElement?`, `stage?`, `step?`, `uAct?`（见 §4.5） |
| `step-recovery-batch` | 同一模型上顺序多次 `recover_*_step_from_state` | `requests:[step-recovery options…]`（见 §4.5） |
| `response-spectrum` | — | `unsupported_analysis`，文案提示用 `modal` + `participation.*` |

- **`modal` 的收敛参数（B-06）**：`tol`（缺省 `1e-10`）、`maxIter`（缺省
  `100`）、`subspaceExtra`（缺省 `8`，子空间 `p = q + extra`）与内核
  `ModalOptions::default()` 一致。`tol` / `maxIter` 自协议 v2 起就有；
  `subspaceExtra` 是新增字段，握手 `features` 声明 **`modal.solver-options`**
  时才可下发（旧 sidecar 的 `ModalOptionsDto` 是 `deny_unknown_fields`，盲发会
  报 `invalid_options`）。Bio 只在用户显式请求 `subspaceExtra` 时要求该能力，
  并在旧能力下显式失败；`tol` / `maxIter` 沿用旧字段，不需要新能力位。
- 缺省值逐项对齐 `fem-wasm` 构造函数：`pdelta` 0→20/1e-6；`nonlinear`
  0→50/1e-8/10（且 `energy_tol = 0`、`max_cutbacks = 8`）；`arc-length`
  0→100/50/1e-8/0.1；`staged-nonlinear` 0→50/1e-8/4。
- **`tol` / `tolerance` 是同一参数的两种 wire 名**：Bio 的
  `optionsOf` 发 `tol`（`p-delta` / `nonlinear-static` / `arc-length` /
  `staged-nonlinear`），本实现同时接受 `tol` 与 `tolerance`；**同时给出两者**
  按歧义显式 `invalid_options`。`tolerance` 是 `fem-wasm` 的参数名，`tol` 是
  Bio v2 适配层的 wire 名（`backend-native.ts` 的 `optionsOf`）。
- 未知选项字段、缺必填项、非法值一律 `invalid_options`；重力与 `ldlt` /
  `amg-pcg` 组合**显式失败**（不静默忽略重力）。
- 求解成功返回 `result.open`：`analysis`、`resultId`、`kernelVersion`、
  `timingMs`、`columns:[{name,dtype,length,shape?}]`、`meta:{...}`。二维列
  （振型、时程历程、弧长路径、阶段结果、应力点/重心）在列描述里另带可选
  `shape:[rows,cols]`（`length = rows*cols`）；Bio 的协议解析器已接受该字段。
- **数组字段是列**（f64 / u32）；**标量字段**（`iterations`、`converged`、
  `loadFactor`、`warning`…）在 `meta`。缺省 = 内核未导出，不补 0/空数组。
- 内核 `NOT_IMPLEMENTED` → `unsupported_feature`；`INVALID_OPTIONS` →
  `invalid_options`；其余求解错误 → `solve_failed`（包含非线性不收敛、
  迭代未收敛、弧长/屈曲失败等既有分析入口的 `INVALID_MODEL`）。
  **例外**：`linear` 的 `reuseFactor` 批量路径在结构/固定集合失配时返回
  `invalid_model`（message 仍以 `[INVALID_MODEL]` 开头），供 Bio 明确丢弃/重建；
  非批量 `linear` 与其它分析仍为 `solve_failed`。`message` 以 `[KERNEL_CODE] `
  开头并保留内核原文。**不静默降级**（例如模型含 `hex8-j2` 走线性静力 →
  `unsupported_feature`）。

### 4.1 列名（与 `Femrs*Result` 字段同名）

- `linear`：`displacements`、`reactions`、`springForces`、`mpcForces`、`mass`、
  `elementForces`、`elementForceOffsets`、`elementIds`、
  `elementEndDisplacements`、`elementEndDisplacementOffsets`、
  `autoConstrained`、`autoLocalAxisNodes`、`autoLocalAxes`。
  `meta`：`ndf`、`nDofs`、`nSystemDofs`、`elementTypes`、`elementBases`。
- `modal`：`frequencies`、`eigenvalues`、`modes`（行主序扁平，行宽
  `meta.modeLength`）、`participation.factors`、`participation.effectiveMass`、
  `participation.cumulativeRatio`、`participation.cumulativeRatios`（逐阶表，
  与 wasm 同算法）、`participation.totalMass`、`autoConstrained`、
  `autoLocalAxisNodes`、`autoLocalAxes`。
  `meta`：`iterations`、`converged`、`modeLength`、`numModes`、`ndf`、
  `participation:{numModes,numDirs}`。
  - `includeModeForces: true`（缺省 `false`，既有结果不变；握手 feature
    `modal.mode-forces`）时额外给出**逐模态**（未做 SRSS / CQC / ABS 组合）
    端力与支座反力：`modeElementForces`（`[mode][element][localDof]` 展平）、
    `modeElementForceOffsets`（长度 = 模态数 + 1）、`elementForceOffsets`
    （长度 = 单元数 + 1）、`elementIds`，`meta` 中 `elementTypes` /
    `elementBases` 与静力同口径；`modeReactions`（`[mode][nDofs]` 展平）。
    `meta.modeForces = {included, numModes, elementForcesAvailable,
    reactionsAvailable, reactionDofs, omittedReactionDofs, omitted:[{quantity,reason}]}`。
  - 逐模端力是线性化增量 `K_t(u_ref)·φ_j`（局部坐标，frame2d/frame3d；Link 为
    SAP2000 局部 `(u,v,w)`，与静力端力同口径；共旋梁柱/共旋桁架为目标构形局部
    坐标系；线性桁架 / 索 / 壳 / 实体为全局节点分量），
    按 `q_j = Γ_j·S_a(T_j)/ω_j²`
    缩放后再由上层组合。壳 / 实体**应力**、von Mises、弹簧支座反力不在本轮
    范围内，在 `omitted` 中显式列出（不补零）。弹簧支座反力有效自由度只含
    显式约束（`reactionDofs`），弹簧自由度列入 `omittedReactionDofs`；
    倾斜纯板/纯膜自动局部基的约束分量按局部基定义，本轮整张反力表省略并说明。
  - 单表标量上限默认 20,000,000（B-08 后由 2,000,000 提高；端力表与反力表分别计；
    选项 `maxForceScalars` 需在握手 `features` 声明 **`modal.mode-forces.max-scalars`** 时下发，上限不超过 `u32::MAX`）；超限时整表省略、不截断，
    对应列不输出、`modeForces` 里 `*Available=false` 并带 `omitted` 原因，
    模态位移 / 振型 / 参与系数仍完整返回。
- `buckling`：`factors`、`modes`、`referenceDisplacements`；`meta`：
  `iterations`、`converged`、`modeLength`、`numModes`、`ndf`。
- `pdelta`：`displacements`、`reactions`、`springForces`、
  `elementForces`/`elementForceOffsets`/`elementIds`、`iterationHistory`；
  `meta`：`iterations`、`converged`、`nearCritical`、`amplification`、
  `negativePivots`、`ndf`，以及可选的 `criticalFactorEstimate`、`warning`
  （内核导出时才有；比 wasm 多这两个诊断）。
- `nonlinear`：`displacements`、`reactions`、`springForces`、端力三件套、
  `stepIterations`、`stepLoadFactors`、`stepDisplacements`（按步行主序扁平，
  行宽 `model.nDofs`，列描述带 `shape:[steps, nDofs]`，ADR-0076 F-17）、
  `residualHistory`、`residualOffsets`、`negativePivots`；
  `meta`：`iterations`、`steps`（内核实际步数）、`loadFactor`、`converged`、
  `instabilityDetected`、`snapThroughSuspected`、`ndf`，可选 `warning`。
- `arc-length`：`loadFactors`、`displacements`、`reactions`、`springForces`
  （均按路径点行主序扁平，行宽 `meta.dofsPerPoint`，列描述带
  `shape:[pointCount, dofsPerPoint]`；含初始点 `path[0]`、λ=0）、
  `displacementNorms`、`pointIterations`、`negativePivots`、`arcLengths`、
  `limitPoints`、`finalDisplacements`、`finalReactions`、
  `finalSpringForces`、末态端力三件套、`stepState*` 帧（长度 = `pointCount`，
  第 k 帧是求解 `path[k]` 那一步开始前的已提交最小内变量；`pointCount` 与
  `stepStateFrames` 相等）；端力不逐点重复保存，按点恢复走 §4.5；
  `meta`：`pointCount`、`dofsPerPoint`、`steps`、`converged`、
  `instabilityDetected`、`failedAttempts`、`retriedSteps`、`iterations`、
  `arcScale`、`initialRadius`、`ndf`、`stepStateFrames`、
  `stepStateElementCount`、`stepStateValueCount`，可选 `failure`。
  失败/未收敛时 `converged=false` 且 `failure` 给出原因；`path` 只包含**已收敛**
  的点（含初始点），不暴露未收敛的尝试步，因此 `path.len() == steps + 1` 恒成立。
- `transient`：`time`、`displacements`、`velocities`、`accelerations`、
  `springForces`（均按时间步行主序扁平，行宽 `meta.stateLength` 等）、`energy`；
  `meta`：`ndf`、`stateLength`、`velocityLength`、`accelerationLength`、
  `springForceLength`、`totalMs`。
- `staged`：`displacements`、`reactions`（阶段 × dofs 扁平）、`iterations`、
  `activated`、`activatedOffsets`、`elementForces`、
  `elementForceOffsets`（段偏移）、`elementIds`（**不去重**：同一单元在多个
  阶段占多段）、`elementForceStageOffsets`（阶段 → 段）、`finalDisplacements`、
  `finalReactions`；`meta`：`dofs`、`stageCount`、`converged`、
  `elementTypes`/`elementBases`（同时以 `elementForceTypes`/`elementForceBases`
  给出，对齐 `FemrsStagedResult` 字段名）。
- **端力口径**：`elementTypes` / `elementBases` 与 `elementIds` 一一对应；
  `frame3d` / `frame2d` / `frame3d-plastic` 是 `"local"`；**`Link` 也是
  `"local"`**（`Link::local_end_forces` 按 SAP2000 局部 `(u, v, w)` 体系给出；
  两结点重合且 `beta = 0` 时该局部系与全局系重合，数值不变）。
  **`frame3d-corotational` / `truss-corotational` 也是 `"local"`**，但局部轴是
  **目标构形（变形后）**的：局部 `u` 轴沿当前弦，3D 梁柱的 `v/w` 随共旋刚性
  三轴旋转（不含相对扭转）；12 元组 / `2·ndim` 元组的分量顺序与符号同线性
  `frame3d`（`N = −local[0]`，拉为正）。其余（壳、板/膜、线性桁架、索、实体）
  是 `"global"`。Bio 侧可直接用这两列构建
  `ElementLocalEndForces.bases/types`，无需再从 IR 反查。
- **端部位移口径与端力不同**：`linear` 的 `elementEndDisplacements` 中 `Link` 走
  `Element::end_displacements` 默认实现，是**全局节点分量**（标 `"global"`）；
  只有 `frame3d` / `frame2d` 是局部端面位移（标 `"local"`）。不要直接把端力的
  `elementBases` 套到端位移上。
- 端部位移只对 `linear` 导出（`pdelta` / 非线性内核结果没有该字段）。

### 4.2 模型 op

op 名与参数名逐方法对应 `FemrsModel` / `FemrsStagedModel`（camelCase）。
op 帧只允许 `{"op": "...", "args": {...}}` 两个键；`args` 的未知字段、缺必填项、
类型错误一律失败。

**普通程序（`program:"model"`）**

- 几何/质量：`addNode{id,x,y,z}`、`addNodalMass{node,comp,mass}`。
- 单元（22 个 Bio 元素 op，另加内核 `truss`、`frame2d`、`truss-bimodular`）：
  `addFrame3D`、`addFrame3DCorotational`、`addFrame3DPlastic`、
  `addTrussCorotational`、`addCable`、`addShell3`、`addShell4`、
  `addShell4Corotational`、`addPlate4`、`addMembrane4`、`addPlate3`、
  `addMembrane3`、`addPlate4Corotational`、`addMembrane4Corotational`、
  `addPlate3Corotational`、`addMembrane3Corotational`、`addTensionMembrane4`、
  `addHex8`、`addHex8TL`、`addHex8J2`、`addTet4`、`addLink`，
  以及内核额外的 `addTruss`、`addFrame2D`。
  参数与 wasm 绑定逐位一致（`addFrame3D` 的 `hinge1/hinge2`、`udlY/udlZ`、
  `density`、`nu`、`asY/asZ`、`iyz`、`oiX..ojZ`、`releaseI/releaseJ`；
  `addShell4`/板/膜/实体的 `density`、`pressure`；`addTensionMembrane4` 的
  `pressure`、`prestrainX` / `prestrainY` / `prestrainXY` 等）。共旋单元的
  `hinge/udl/density/有限剪切面积/
  iyz/偏移/非零释放` 与 wasm 一样**显式拒绝**（`unsupported_feature`）。
- **正交各向异性（创建期）**：与 v1 `ElementSpec.ortho` 同语义的 `ortho` 字段：
  - 2D 元素（`addShell3`、`addShell4`、`addShell4Corotational`、`addPlate4`、
    `addPlate3`、`addPlate3Corotational`、`addPlate4Corotational`、
    `addMembrane4`、`addMembrane3`、`addMembrane4Corotational`、
    `addMembrane3Corotational`、`addTensionMembrane4`）：
    `ortho:{e1,e2,nu12,g12,matAngle?,e3?,nu13?,nu23?,alpha1?,alpha2?,g13?,g23?}`；
    `matAngle` 缺省 0（弧度）；`e3/nu13/nu23` 三者同给或同略；`g13/g23` 成对；
    `alpha1/alpha2` 可选（只给一个时另一个按 0）。`g13/g23`（横向剪切）只支持
    `Shell4` / `Shell4Corotational` / `Plate4` / `Plate4Corotational`，其它
    2D 元素收到会**显式失败**（不静默忽略）。
  - 3D 实体（`addHex8`、`addTet4`、`addHex8TL`）：
    `ortho:{e1,e2,e3,nu12,nu23,nu13,g12,g23,g13,localAngles?:[3],
    matAxes?:[[3],[3],[3]],alpha1?,alpha2?,alpha3?}`；`localAngles` 是 3 个欧拉角，
    `matAxes` 是**嵌套 3×3**（与 v1 相同）；两者同时给时 `matAxes` 优先（与
    v1/内核一致）。
  - `addFrame3D` 另接受 `gY/gZ/gTorsion`（v1 `ElementSpec` 语义）：三者同给
    或只给 `gTorsion`（后者等价于 `setElementShearModulus`）；其它组合显式失败。
    `addFrame3DCorotational` 创建期只接受 `gTorsion` 单独给出，`gY/gZ` 显式
    `unsupported_feature`（用独立 setter）。
  - `addTrussBimodular{id,n1,n2,eTension,eCompression,a}`（Stage 2 双模量桁架，
    `TrussPlastic + BimodularElastic1D`；须用 `nonlinear` / `arc-length` 求解）。
- `ortho` 对象内的未知字段、成组/长度不合法的参数严格失败：未知字段
  `invalid_op_args`；成组/长度/不支持元素 `invalid_model`（`setter` 的语义
  校验与 wasm 一致，例如 `localAngles` 长度必须为 3、`matAxes` 必须为 9）。
- 单元后置：`setFrameLoad{id,comp:"x"|"y"|"z",q1,q2}`（`x` 为局部轴向分布荷载）、
  `setFrame3DReleases{id,releaseI,releaseJ}`、
  `setElementTemperature{id,dtUniform,dtGradient,alpha}`（`setFrameTemperature` /
  `setShellTemperature` 同义别名）、`setSolidTemperature{id,dtUniform,alpha}`、
  `setFrameSectionDepth{id,depth}`、`setElementInitialStrain{id,eps0}`、
  `setElementInitialStrain2D{id,ex,ey,gxy}`、
  `setShellMembraneLoad{id,q1,q2}`、
  `setHex8FacePressure{id,face,q}`、`setTet4FacePressure{id,face,q}`、
  `setFrame3DOrthoShear{id,gY,gZ,gTorsion}`、
  `setElementShearModulus{id,g}`、
  `setElementOrthotropic2D{id,e1,e2,nu12,g12,matAngleRad,e3?,nu13?,nu23?,
  alpha1?,alpha2?,g13?,g23?}`、
  `setElementOrthotropic3D{id,e1,e2,e3,nu12,nu23,nu13,g12,g23,g13,
  localAngles?:[3],matAxes?:[9],alpha1?,alpha2?,alpha3?}`。
  > 注意两套 `matAxes` 形状不同：创建期 `ortho.matAxes` 是**嵌套 3×3**（v1
  > `ElementSpec` 语义），`setElementOrthotropic3D.matAxes` 是**扁平 9 个数**
  > （wasm 语义）。2D 的 `matAngle`（创建期）与 `matAngleRad`（setter）都是弧度。
  > 3D setter 的 `localAngles` 与 `matAxes` 可同时给（`matAxes` 优先）；错误长度
  > 在任何成组校验之前显式失败。
- 约束/连接：`fixNode{node,comps}`、`setConstraint{node,comp,value}`
  （别名 `prescribeNode{node,comp,value}`，与 `FemrsModel.prescribeNode` /
  Bio `FEMRS_OP_ARG_NAMES` 一致）、
  `addSpring{node,comp,k}`、
  `addMPC{slave_node,slave_comp,master_nodes,master_comps,coefs,rhs}`
  （**snake_case**，与 `module.ts` 的 `addMPC` 签名一致）、
  `addRigidLink{master,slave}`、
  `setNodeAxes{node,axes:[9]}`、`clearNodeAxes{node}`。
- 荷载/时程：`addLoad{node,comp,value}`（累加）、`setLoad{...}`（覆盖）、
  `clearLoads{}`（清空节点荷载与全部单元荷载，原子：先预检后清除）、
  `clearElementLoad{id}`（清单个单元的全部单元级荷载）、
  `setElementPressure{id,pressure}`（壳/板法向压力，与 wasm 同名同语义）、
  `addPattern{node,comp,kind,a?,b?,c?}`、`addPatternTable{node,comp,times,values}`、
  `setGroundMotion{comp,kind,a?,b?,c?}`、`setGroundMotionTable{comp,times,values}`、
  `clearGroundMotion`。
  `clearLoads` / `clearElementLoad` / `setElementPressure` 的错误码：内核
  `NOT_IMPLEMENTED` → `unsupported_feature`（例如对框架调用 `setElementPressure`），
  其余（类型不匹配、未知单元、非有限压力）→ `invalid_model`；参数未知/类型错 →
  `invalid_op_args`。
- **不支持（本版）**：`addRigidDiaphragm`（会新建控制节点并返回节点号，Bio 当前
  不使用；用 `addMPC` 可等价表达刚性楼板）、`addQuad4`/`addTri3`（不在 Bio
  22 类词表与 `FemrsModel` 适配面里）、`solveNonlinearIncremental`（暖启动增量；
  Bio 当前不使用，续算链走 `staged`）、影响线/移动荷载导出。
  **逐工况清荷载/壳板压力**已接入 sidecar v2（T5）：`clearLoads` /
  `setElementPressure` / `clearElementLoad` 既可在 `model.extend` 构建期使用，
  也可在 `model.update` 里逐工况使用；配合 `solve.linear.reuseFactor` 复用同一
  次分解。详见 §4.3。

**阶段程序（`program:"staged"`）**

与 `FemrsStagedModel` 同一套 op，但 op 集合只有：
`addNode`、`fixNode`、`beginStage{gravity}`、`addFrame3D`、`addFrame3DCorotational`、
`addFrame3DPlastic`、`addTruss`、`addTrussCorotational`、`addCable{...,eps0}`、
`setFrameLoad{id,comp:number,q1,q2}`（`comp` 是数字 0/1/2，与 `FemrsStagedModel`
一致，区别于普通程序的 `"x"`/`"y"`/`"z"` 字符串）、`addLoad{node,comp,value}`。
`beginStage` 之前加单元/荷载显式失败；同一 id 重复显式失败；不支持的 op
（如 `addShell4`）返回 `invalid_op`。阶段单元可带可选 `density`（内核
`StagedFemModel` 已支持，Bio 当前未传）；共旋/塑性铰带 `density>0` 且
`gravity≠0` 时内核在求解时显式 `NOT_IMPLEMENTED`。

### 4.3 线性静力多工况复用（一次分解、逐工况荷载）

WASM 侧接口是 `FemModel.prepareStatic()` + `solveStaticFactored(gravity)`（T4）；
sidecar 侧用 `linear` 的 `reuseFactor:true` 表达同一能力，首次带
`reuseFactor:true` 的 `solve` 自动准备一次分解并求解，后续 `solve` 复用该因子。

```json
{"type":"solve","modelId":"m-1","analysis":"linear",
 "options":{"reuseFactor":true,"gravity":9.81}}
{"type":"model.update","modelId":"m-1","ops":[
  {"op":"clearLoads","args":{}},
  {"op":"setElementPressure","args":{"id":1,"pressure":-1000.0}},
  {"op":"addLoad","args":{"node":2,"comp":2,"value":-500.0}}
]}
{"type":"solve","modelId":"m-1","analysis":"linear",
 "options":{"reuseFactor":true,"gravity":9.81}}
```

**可复用范围（同一刚度基）**

- 支持：同一模型的多个线性静力工况，只有荷载（含逐工况 `gravity` 与集中质量
  变化）不同；
- 允许逐工况变化：节点荷载、分布荷载、壳/板压力、膜荷载、温度、初应变、密度
  （自重）、集中质量；
- 必须与准备时一致：节点/单元拓扑、节点坐标、材料/截面/厚度、释放、弹簧、
  节点局部轴、固定自由度集合、MPC / 悬链线状态；
- **不支持**（显式失败，供 Bio 回退逐工况 `solve`）：含 MPC（多点约束）或
  悬链线索的模型 → `unsupported_feature`；`solver` 不是 `direct`/`lu` →
  `invalid_options`；
- **sidecar Phase 1 不支持逐工况改约束**：`model.update` 不接受 `setConstraint` /
  `prescribeNode` / `fixNode`（均 `unsupported_feature`）。逐工况指定位移变化
  请用 WASM（`solveStaticFactored` 路径，固定集合不变时内核允许改数值）或
  重建模型后回退逐工况 `solve`；新增/减少支座需要重建模型。

**模型如何改荷载**：`model.commit` 之后用 `model.update {modelId, ops}`（仅
`program:"model"`；staged 程序返回 `unsupported_feature`）。
它只接受白名单 op：`addLoad`、`setLoad`、`clearLoads`、
`clearElementLoad`、`setFrameLoad`、`setShellMembraneLoad`、
`setElementPressure`、`setHex8FacePressure`、`setTet4FacePressure`、
`setElementTemperature` / `setFrameTemperature` / `setShellTemperature`、
`setSolidTemperature`、`setElementInitialStrain`、`setElementInitialStrain2D`、
`addNodalMass`，以及荷载模式/地面运动与悬链线索荷载 op。其它 op（`fixNode`、
`setConstraint`/`prescribeNode`、`addSpring`、`addMPC`、`setFrame3DReleases`、
`setElementShearModulus`、`setElementOrthotropic*`、增删节点/单元等）会在
**施加前**整体拒绝：`unsupported_feature`，带 `op`、`opIndex` 与
`applied:0`，模型与已准备因子保持不变。
>
> **部分失败**：白名单 op 运行期失败（例如对框架调 `setElementPressure`）时，
> 错误帧带 `op`、`opIndex` 与**已成功施加的 `applied` 计数**；前序 op
> **不回滚**，模型不作废，因子按下面的签名检查保留或丢弃。客户端据此决定
> 是否 `clearLoads` 重试或重建。
>
> **Cable 例外**：`Cable` 的 `eps0` 参与刚度签名（T2 `stiffness_signature`
> 约定）；`clearLoads` / `clearElementLoad` / `setElementInitialStrain` 是
> 白名单 op，但会改 `Cable.eps0`（即改刚度）。sidecar 在每次 `model.update`
> 成功或部分失败后调用内核 `FactoredSystem::structure_matches` 检查签名，
> 失配就丢弃已准备因子；下一次 `reuseFactor:true` 自动重新准备，**不会**
> 永久锁死。WASM 侧同样推荐重新调用 `prepareStatic()`。

**失效策略**：准备后若结构（拓扑、几何、刚度参数、固定集合、释放、弹簧、
局部轴、MPC/悬链线）与准备时不同，复用 `solve` 返回 `invalid_model`（消息
`[INVALID_MODEL] ...`），不会静默使用旧刚度。sidecar 协议不允许 commit 后的
结构 op，因此正常流程不会进入该状态；内核签名校验是兜底（例如模型被内部修改
或未来放宽 op 白名单）。MPC / 悬链线在准备阶段就返回 `unsupported_feature`。
准备失败不会把旧因子留下/替换为"看起来可用"的状态：缓存只在成功准备后写入；
若缓存为空，下一次 `reuseFactor:true` 会重新尝试准备。若在两次 `update`
之外发生了结构变化（仅协议外改结构才可能出现），复用会先返回 `invalid_model`
并丢弃缓存；下一次 `reuseFactor:true` 自动重新准备（若新结构仍可准备）。

**与 WASM 的对应**：`reuseFactor:true` ↔ `prepareStatic()` +
`solveStaticFactored(gravity)`；`model.update` 中的 `clearLoads` /
`setElementPressure` / `clearElementLoad` ↔ 同名 WASM 方法。Phase 1 两侧都
不支持 `gravityElements`（按单元过滤自重），需要时回退逐工况求解。

### 4.4 线性静力矩阵 RHS 批量（`solve.batch`）

`linear.reuse-factor` 仍是「一次分解 + 逐工况一次 `solve`」；`solve.batch` 则把
多个线性静力工况的 RHS 排成列主序矩阵，**一次回代全部列**，再逐工况恢复端力等
结果。适合大型模型同时计算多个荷载工况（比如 6 个静力工况）；能力位
`linear.batch-rhs`，单工况 op 上限为握手 `limits.maxBatchOpsPerCase`（当前
100000，与 `model.extend` 的分块上限分开）。

请求：

```json
{"type":"solve.batch","id":"batch-1","modelId":"m-1","analysis":"linear",
 "options":{"solver":"direct"},
 "cases":[
   {"caseId":"D","gravity":9.81,"gravityElements":[1,2],
    "ops":[
      {"op":"addLoad","args":{"node":2,"comp":1,"value":-1000}},
      {"op":"setFrameLoad","args":{"id":1,"comp":"y","q1":-100,"q2":-200}}
    ]},
   {"caseId":"L","ops":[{"op":"addLoad","args":{"node":2,"comp":1,"value":500}}]}
 ]}
```

- `analysis` 只能是 `linear` / `linear-static`；`options.solver` 只能是
  `direct` / `lu`。`cases` 至少 1 个，`caseId` 非空且必须唯一。
- 结构由已提交的 `model` 提供；`cases[].ops` **只重放荷载**。服务端对每个 case
  先执行一次 `clearLoads`，再按顺序重放 `ops`，因此每个 case 都从干净荷载
  状态开始。允许的 op：`addLoad`、`setLoad`、`clearLoads`、`clearElementLoad`、
  `setFrameLoad`、`setShellMembraneLoad`、`setElementPressure`、
  `setHex8FacePressure`、`setTet4FacePressure`、`setElementTemperature` /
  `setFrameTemperature` / `setShellTemperature` / `setSolidTemperature`、
  `setElementInitialStrain`、`setElementInitialStrain2D`。质量 / 荷载模式 /
  地面运动 / 悬链线索荷载与任何结构 op 不在批量白名单里，服务端
  `unsupported_feature`，不会静默忽略。
- `gravity` 为重力加速度（m/s²，缺省 0）；`gravityElements` 为参与自重/集中
  质量的单元 id。基模型保留全部密度，过滤由内核 `LinearCase.gravity_elements`
  在逐工况装配时完成。
- 响应是 `results.open`，其中每一项都是一个 `result.open` 帧并额外带
  `caseId`；`results` 的顺序与请求 `cases` 一致。每项都会登记一个 `resultId`，
  但 **只有最后一个工况** 的 `resultId` 仍与模型当前 `load_epoch` 匹配，可用于
  `query`；批量主要用于线性结果列恢复，需要实体应力 / 悬链线查询的模型应使用
  逐工况 `solve`。
- 结果句柄总数仍受 `maxResults`（16）限制；批量是一次全成或全败：任一工况
  准备 / 施加 / 求解失败，不会返回部分结果，已登记结果以外的模型状态可能已按
  前序 case 改变（与 `model.update` 相同）。
- 数值上与逐工况 `solve` 逐位一致；`result.open` 的 `timingMs` 是该工况结果
  恢复时间，外层 `results.open.timingMs` 是整批耗时。
- 该命令一次分解 + 一次多列回代，不重建结构；含 MPC / 悬链线索的模型仍会被
  内核拒绝，调用方应保留逐工况路径。`model.update` + `reuseFactor` 的用法不受
  影响。

**WASM 侧对应**：`FemStaticBatch`（`addCase(model, gravity, gravityElements?)` +
`solve()`）。它不重放荷载 op，而是要求调用方为每个工况各提供一个**结构相同、
荷载不同**的 `FemModel`；`solve()` 取第一个模型的刚度基分解，用多列 RHS 一次
回代，并按工况恢复结果。`addCase` 会消费 `FemModel`；批量对象一次性使用。
这条路径主要用于 WASM 侧验证与批量 API；大型模型的原生路径优先用 sidecar
`solve.batch`。

### 4.5 逐步状态与派生恢复（`step-recovery` / `step-recovery-batch`）

#### 状态列

带路径内变量的结果在适用时携带以下最小单元状态列；线性时程不保存路径内变量，
因此这些列为空：

| 列 | dtype | 说明 |
|---|---|---|
| `stepStateValues` | f64 | 各状态条目的值（只含带历史变量且非全零的单元） |
| `stepStateFrameOffsets` | u32 | 长度 = 帧数 + 1；每帧在 `stepStateElementIds` 中的区间 |
| `stepStateElementIds` | u32 | 各状态条目的单元编号 |
| `stepStateValueOffsets` | u32 | 长度 = 条目数 + 1；每个条目在 `stepStateValues` 中的区间 |

`meta` 另给 `stepStateFrames`（= `meta.steps` / 帧数）、`stepStateElementCount`、
`stepStateValueCount`。第 `k` 帧状态是“该步/帧开始前”的已提交内变量；恢复
非线性静力第 `k` 步时 `initialState` 取第 0 帧、`previousState` 取第 `k` 帧，
非线性时程第 `k` 帧的 `previousState` 取第 `k` 帧。施工阶段里 `stepState*`
按成功步展开，配合 `stageUAct*` 安装构形与阶段程序重建阶段上下文。

#### 单步恢复

`solve {analysis:"step-recovery", options:{...}}` 不重新求解，只从结果列
`stepState*` 保存的最小单元内变量恢复某一帧/步/路径点的端力（以及反力/弹簧力）。
模型程序必须与产出该结果的程序一致；状态对象与 `stepState*` 列同构，可从这些
列按帧切出。

| `kind` | 必填 options | 可选 options | 恢复输出 |
|---|---|---|---|
| `nonlinear-static` | `displacements`、`loadFactor`、`initialState`、`previousState` | `catenaryPointsPerElement` | 公共列 + 模型相关附加列（见下） |
| `arc-length` | `displacements`、`loadFactor`、`initialState`、`previousState` | — | 公共列 |
| `transient` | `displacements`、`velocities`、`time` | `rayleighMass`、`rayleighStiffness`、`accelerations` | 公共列 + `velocities` + 可选 `accelerations` |
| `nonlinear-transient` | `displacements`、`velocities`、`time`、`previousState`、`alpha` | `initialFrame`、`previousFrame`、`rayleighMass`、`rayleighStiffness`、`accelerations` | 公共列 + `velocities` + 可选 `accelerations` |
| `staged`（仅 staged 程序） | `stage`、`displacements`、`loadFactor`、`previousState`、`uAct` | `step` | 公共列 |

“公共列”指 `displacements`、`reactions`、`springForces`、`elementForces` /
`elementForceOffsets` / `elementIds`，以及 `meta.kind`、`meta.ndf`、
`meta.elementTypes`、`meta.elementBases`。

`nonlinear-static` 在模型含对应单元时按点分前缀附加列与元数据：`solidStresses.*` /
`solidStressesSkipped.*`（`hex8_tl` 应力未接通时显式标记跳过，而非补零）、
`tensionMembraneForces.*`、`catenaryForces.*`、`catenaryShapes.*`（采样点数由
`catenaryPointsPerElement` 控制，缺省 21，须在 `2..=10000` 内）。`meta.loadFactor` 回显请求
载荷因子。

`arc-length` 的帧口径：`initialState` 传 `stepState*` 的第 0 帧（分析初始状态，
同时用于判定自动局部基/自动约束）；`previousState` 传目标路径点对应的第 k 帧
（`path[k]` 开始前的状态；初始点 k=0 传第 0 帧）；`displacements`、
`loadFactor` 取弧长结果的 `displacements` 第 k 行与 `loadFactors[k]`。恢复的是
`path` 中实际存在的已收敛点；失败/未收敛的尝试步不在 `path`/`stepState*` 中，
因此不会被恢复。`meta.kind` 回显 `"arc-length"`，`meta.loadFactor` 回显请求的
载荷因子；列布局与 `nonlinear-static` 相同。

`nonlinear-transient` 按严格 HHT-α 算法恢复反力：`alpha` 必须在
`[-1/3, 0]` 内且必须显式给出（`alpha=0` 为平均加速度 Newmark）；非首帧且
`alpha ≠ 0` 必须给 `previousFrame`（含 `time` / `displacements` / `velocities` /
`state`），`initialFrame:true` 表示首帧且不得再给上一帧历史。`meta` 额外回显
`alpha`、`initialFrame`；`previousFrame` 的 `state` 与 `stepState*` 同构。

`staged` 只对 `program:"staged"` 的程序可用，不能用于 `program:"model"`；它按
`stage` 和阶段内成功步 `step`（仅用于 meta 回显）恢复，`uAct` 由
`stageUAct*` 列切出（形状同 `ElementStateDto`，空阶段传空数组）。`meta` 含
`kind`、`ndf`、`stage`、`loadFactor` 及可选 `step`；端力/反力/弹簧力口径与
该阶段末结果一致。非 staged 程序上传 `kind:"staged"` 返回 `invalid_options`。

选项/状态校验失败统一返回 `invalid_options`；未知字段、跨 `kind` 无关字段、缺失必填项、
越界状态偏移都显式失败，不静默补零或忽略。

#### 批量恢复

`solve {analysis:"step-recovery-batch", options:{requests:[<上述 options>…]}}`
在同一模型程序上顺序执行多次单步恢复，一次请求复用模型：

- 仅 `program:"model"` 可用；staged 程序直接返回 `unsupported_analysis`（在解析
  `requests` 之前判定）。
- `requests` 不能为空且不超过 4096 项；每项与单步 `step-recovery` 的 options 同构，逐项校验。
- 列按项展平，用 offsets 切分：`displacements` + `displacementOffsets`、
  `velocities` + `velocityOffsets`、`reactions` + `reactionOffsets`、
  `springForces` + `springForceOffsets`（各 offsets 长度 = 项数 + 1；
  `nonlinear-static` 项的速度区间为空）；`elementForces` +
  `elementForceOffsets`（逐单元全局值偏移）+ `elementIds` +
  `elementForceItemOffsets`（长度 = 项数 + 1，项 → 单元条目区间）。
- `meta`：`ndf`、`batchCount`、`kinds`、`items`（逐项 `{kind, loadFactor?,
  time?, rayleighMass?, rayleighStiffness?, alpha?, initialFrame?}`）、
  `elementTypes` / `elementBases`（与展平的 `elementIds` 对齐）。
- 批量只汇总公共列；`accelerations`、应力、张拉膜、悬链线等单步附加列不会在批量
  结果中展开，需要这些字段时请使用单步恢复或从原始结果列读取。
- 第 `i` 项失败时返回对应错误码，`message` 带 `step-recovery-batch 第 i 项:` 前缀
  （`i` 从 1 起）。

**WASM 侧对应**：`NonlinearResultJs` 与（`solveNonlinearTransient` 返回的）
`TransientResultJs` 暴露同名 `stepStateValues` / `stepStateFrameOffsets` /
`stepStateElementIds` / `stepStateValueOffsets` 与 `stepStateFrames` /
`stepStateElementCount` / `stepStateValueCount`（线性时程为空列，帧数 0，offsets 为 `[0]`）；
`TransientResultJs.alpha` 暴露非线性时程使用的 HHT-α 参数（线性时程为 `undefined`）；
`FemModel.stepRecovery(optionsJson)` 支持 `nonlinear-static` / `transient` /
`nonlinear-transient`（非线性时程同 sidecar 要求 `alpha` 与可选 `initialFrame` / `previousFrame`），
接受与 native 相同的 camelCase 选项（`JSON.stringify` 字符串），返回 `displacements`、
`velocities`、`reactions`、`springForces`、`elementForces` / `elementForceOffsets` /
`elementIds` / `elementTypes` / `elementBases`、`kind`、`ndf`、`loadFactor`、`time`、
`rayleighMass`、`rayleighStiffness`，且不改写模型上既有求解状态。WASM 侧当前不暴露
`accelerations`、应力查询等额外列，也不支持 `arc-length` / `staged` / 批量恢复。

## 5. 结果分块读取

```json
{"type":"result.read","resultId":"res-1","column":"displacements",
 "offset":0,"count":100000}
```

响应：

```json
{"type":"result.data","id":"...","resultId":"res-1","column":"displacements",
 "offset":0,"count":100000,"dtype":"f64","encoding":"f64le-base64",
 "data":"AAAAAAAA8D8..."}
```

- `count` 不得超过 `limits.maxResultValuesPerRead`（超出 → `invalid_query`）；
- `offset > 列长` → `invalid_query`；`offset + count` 越过列尾时**截断**并在响应
  里回带实际 `count`（客户端按 `count` 组装即可）；`count = 0` 合法（空数据）。
- f64 用**小端 IEEE-754 位模式** base64（`f64le-base64`），u32 用 `u32le-base64`；
  不做 JSON 十进制，故 `NaN` / `±Infinity` / `-0` 与内核结果逐位一致。
  查询结果里“该单元没有塑性内变量”用 `NaN` 表示（见 §6）。
- 列名未知 → `unknown_column`；结果句柄未知 → `unknown_result`。

## 6. 派生查询

`query {modelId, fromResultId, kind}` 用服务端保存的模型与源结果位移计算：

- `kind:"solid-stresses"`：列 `elementIds`、`pointOffsets`（积分点偏移，长度 =
  单元数+1）、`xi`、`eta`、`zeta`、`sigmas`（每点 6 个，共 6×点数）、
  `vonMises`、`equivalentPlasticStrains`（无塑性内变量写 `NaN`）、`plastic`
  （u32 0/1）、`centroidXi/Eta/Zeta`、`centroidSigmas`、`centroidVonMises`、
  `centroidEquivalentPlasticStrains`、`centroidPlastic`。
  `meta`：`kinds`（`"hex8"`/`"tet4"`/`"hex8_j2"`）与 `hasPlasticity`。
  这里的 `solidStresses` 只返回线性实体与 `hex8_j2`；模型含 `hex8-tl` 时会在 `meta` 中额外给出
  `skippedElementIds` / `skippedKinds` / `skippedReasons` 显式标明未接通应力恢复的单元（而非静默省略或补零）。
- `kind:"tension-membrane"`：列 `elementIds`、`nx`、`ny`、`nxy`、`sigmaX`、
  `sigmaY`、`tauXY`、`principalMax`、`principalMin`、`area`、`slack`（u32 0/1）。
- `kind:"shell-stresses"`：普通壳/板/膜（`shell4`/`shell3`、`plate4`/`plate3`、
  `membrane4`/`membrane3` 及其共旋版本）的**局部面内应力**。
  - 列：`elementIds`、`pointOffsets`（积分点偏移，长度 = 单元数+1）、`xi`、`eta`、
    `membraneStresses`（上/中面膜应力 `[σ11,σ22,σ12]`，Pa）、`membraneForces`
    （`[N11,N22,N12]`，N/m）、`bendingMoments`（`[M11,M22,M12]`，N·m/m）、
    `sigmaTop`/`sigmaBottom`（局部 `+e3`/`−e3` 侧表面应力，Pa）、`vonMisesTop`/
    `vonMisesBottom`、`elementHasMembrane`/`elementHasBending`（u32）、
    `elementThickness`、`localAxes`（每单元 9 个，行 = `e1,e2,e3`）、以及对应的
    `centroidXi/Eta/...` 逐单元代表点列。
  - **纯板**的 `membraneStresses`/`membraneForces`、**纯膜**的 `bendingMoments` 写
    `NaN`（不是 0）；`sigmaTop/Bottom` 始终由存在的项叠加给出。
  - 面内应力沿厚度线性：`σ(z)=N/t+(12z/t³)M`，`σ_top=N/t+6M/t²`、
    `σ_bottom=N/t−6M/t²`。局部轴含 `local_angle`；共旋单元用当前共旋局部轴 `R_c`。
  - 模型没有壳/板/膜单元时返回 `solve_failed`（不返回空表）。
  - `args`：`{stepIndex}`（`nonlinear` 的第 `stepIndex` 个成功荷载步，0 起，取
    `stepDisplacements` 行；或 `arc-length` 的第 `stepIndex` 个路径点，0 起，取
    `displacements` 行）或 `{frameIndex}`（`transient` / `nonlinear-transient`
    的第 `frameIndex` 帧，0 起，取 `displacements` 行；`stepIndex` 作为同义参数）。
    无 `args`：`nonlinear`/`linear`/`pdelta`/`step-recovery` 取 `displacements`（末态），
    `arc-length` 取 `finalDisplacements`，时程取最后一帧。不支持的组合/越界/未知参数 → `invalid_query`。

源结果分析白名单：`solid-stresses` / `tension-membrane` / `catenary` / `catenary-shape`
仅接受 `linear` / `pdelta` / `nonlinear` / `arc-length` / `step-recovery`
（其中 `arc-length` 取 `finalDisplacements` 与末态 `loadFactors`，`step-recovery` 复用其
`meta.loadFactor`）；`shell-stresses` 在此基础上额外接受 `transient` / `nonlinear-transient`
（按帧）。其它分析（`steady-state` / `modal` / `buckling` / `step-recovery-batch` / `query.*`）
或 `staged` 程序显式返回 `invalid_query`。`fromResultId` 必须属于同一个 `modelId`。
查询结果与模型绑定：`model.release` 时一并失效；它本身**不能**作为另一个查询的
位移源。

## 7. 取消 / 关闭 / 版本与线程

- **取消**：v2 不支持在途求解的协议内取消。内核同步单线程，服务端读不到后续命令。
  取消 = 宿主结束子进程（或杀进程）；语义是**没有部分结果**。发送 `cancel` 得到
  `unsupported_feature`（不会假装成功）。重启 = 新会话，旧句柄全部失效。
- **关闭**：`shutdown` → `bye` 后退出；`stdin` EOF 也正常退出。客户端应先 `shutdown`，
  超时再强制结束进程。
- **版本规则**：`protocolVersion` 主版本必须相等；不等直接失败并退出。
  能力按 `capabilities` 判断，不按 `kernelVersion` 推断。客户端（Bio 侧）
  **当前不校验版本**的问题在 v2 的接线里需要补齐：v2 客户端应在握手时校验
  `protocolVersion === 2`（并拒绝缺省/未知版本），把 `kernelVersion` 写入
  provenance；服务端侧已按上表失败关闭并有测试。
- **`threads`**：只与 v1 `batch_solve` 有关；单次求解单线程（v2 的 `solve.batch` 也是单线程多列 RHS 回代）。v2 的句柄/结果
  不跨会话，也不承诺并发。

## 8. 与设计的偏离（需要 Bio 侧配合的点）

1. **协议入口**：v2 用 `--sidecar-v2`（或 `--sidecar --protocol 2`）显式选择，
   不复用 `--sidecar` 的 v1 握手。Bio 的 `FemrsSidecarClient`（v1）必须继续用
   `--sidecar`；新的 v2 客户端用 `--sidecar-v2`。这样 v1 客户端不会因为服务端
   等 `hello` 而握手超时。
2. **`staged` 命令面**：设计 §3.5 未列 `staged`，本实现补充了
   `program:"staged"` + `analysis:"staged"`，并在 `capabilities.analysis` /
   `features` 声明。Bio 的 `solveStaged` 与**非线性** `solveChain` 都用
   `StagedFemModel`，可直接映射到这一命令面（线性链仍由 TS 逐工况调用）。
3. **capabilities 多两个说明性字段**：`notes`（Bio 分析别名与
   `response-spectrum` 说明）。不是能力判断依据；若 Bio 严格按设计只读
   `analysis/elements/features/limits`，忽略即可。
4. **`elements` 只列 Bio 的 22 类**；内核额外 `truss`/`frame2d` op 用
   `features.kernel-element.*` 标注，不进入路由词表。
5. **`pdelta` 的 `meta` 比 wasm 多 `amplification` / `criticalFactorEstimate` /
   `negativePivots` / `warning`**（内核已有、wasm 未导出）。只增不减。
6. **`addPattern`/`addPatternTable` 提前校验节点与分量**（wasm 在施加时不校验、
   到求解才失败）。这是更严格的早失败，不改变合法模型的结果。
7. **查询结果中的“无塑性内变量”**用 `NaN` + `hasPlasticity=false` 表示，对应
   wasm 的 `equivalentPlasticStrain: null` / `plastic: false`；Bio 重建时把
   `NaN` 映射为 `null`。
8. **元素类型/口径**额外以 `meta.elementTypes` / `meta.elementBases` 下发
   （阶段结果另给 `elementForceTypes/Bases` 别名），便于直接构建
   `ElementLocalEndForces`。
9. v2 不实现 v1 的 `batch_solve`/`bench`/`cancel`；多工况线性批量用 `solve.batch`（§4.4）；`threads` 语义见 §7。
10. 版本的**客户端侧**校验与服务端无关，仍需 Bio v2 客户端实现（见 §7）。

## 8.1 与 Bio v2 客户端（S1）的对齐核对

对照 `bio` 的 `backend-native.ts` / `sidecar-v2-protocol.ts` /
`sidecar-v2-client.ts`（本地 main `00f811e4`）：

- **握手**：`hello` → `ready`；`protocolVersion` 必须为 2，`kernelVersion`
  非空，`capabilities.analysis/elements/features` 为字符串数组、`limits` 含
  正整数。本服务端满足；`ready` 不会在 v2 会话的 `hello` 之前发出
  （`--sidecar` 双协议入口在收到 hello 时不发 v1 ready）。
- **帧**：`model.begin` → `{type:"model",modelId}`；`model.extend` →
  `{type:"model.ack",modelId,index}`；`model.commit` →
  `{type:"model.committed",modelId}`（本服务端另带 `counts`）；`solve`/`query` →
  `result.open`；`result.read` → `result.data` 回显 `resultId/column/offset/count`；
  `result.release`/`model.release` 回显 `resultId`/`modelId`；`shutdown` → `bye`。
- **op 参数名**：逐项对照 `FEMRS_OP_ARG_NAMES`。对齐项包括 `addMPC` 的
  snake_case、`addTensionMembrane4.prestrainXY`、`prescribeNode`；其余
  camelCase 名一致。Bio 表里没有的 op（如 `setFrame3DReleases`、
  `addRigidLink`、`clearNodeAxes`、`setLoad`、`clearGroundMotion`）是本服务端
  的额外能力，不影响 S1。
- **solve.options**：S1 `linear` 的 `{}` / `{gravity}` 已对齐；S2 的
  `modal`/`buckling`（`{numModes}`）、`p-delta`（`{maxIter,tol}`）、
  `nonlinear-static`（`{loadSteps,maxIter,tol}`）、`arc-length`
  （`{maxSteps,maxIter,tol,psi}`）、`time-history`（`{dt,steps,rayleighMass,
  rayleighStiffness}`）、`staged-nonlinear`（`{maxIter,tol,substeps}`）已对齐
  （`tol` 与 `tolerance` 同时接受；见 §4）。
- **分析名**：`protocolAnalysisOf` 发送 `pdelta` / `nonlinear` / `transient` /
  `staged-nonlinear`；本服务端均接受，并另接受 Bio 的工况名
  `p-delta` / `nonlinear-static` / `time-history`。
- **结果列**：S1 重建 `FemrsStaticResult` 读取的列全部存在且 dtype 正确：
  `displacements`、`reactions`（必需）、`mass`、`springForces`、
  `elementForces`+`elementForceOffsets`+`elementIds`（三者同现）、
  `elementEndDisplacements`+`elementEndDisplacementOffsets`（与 `elementIds`
  配套）、`autoConstrained`、`autoLocalAxes`+`autoLocalAxisNodes`（同现）；
  `meta.nDofs` / `meta.nSystemDofs` 为整数。Bio 的 `readColumn` 按
  `maxResultValuesPerRead` 精确请求 `count`，本服务端回显相同 count（列尾截断只
  用于客户端超额请求的情形，Bio 不会触发）。
- **启动参数**：Bio v2 客户端默认 `['--sidecar']`，本服务端已用双协议入口兼容；
  建议后续把启动参数显式设为 `['--sidecar-v2']`，去掉 500ms 探测窗口。
- **已做真实 e2e**：用 bio 本地 main `00f811e4` 的 `FemrsNativeBackend`
  （默认 `['--sidecar']`）对真实 `femrs` 二进制跑过 `frame3d` 悬臂（线性）、
  `shell4` 压力板、`link` 和 `gravity` 四种 linear 请求：握手（协议 2）、
  op 投影、`result.open`、`result.read`、`FemrsStaticResult` 重建均通过。
- **正交各向异性（v2 新增）**：v1 `ElementSpec` 的 `ortho` / `gY/gZ/gTorsion`
  语义已搬进 v2 的创建参数；wasm 的四个 setter 与 `addTrussBimodular` 已补齐。
  Bio 侧尚未为这些能力写需求标签（`deriveFemrsRequirements` 还没有 ortho 分支）；
  Bio 需按 §3.2 的 5 个新标签补需求推导（模型有正交材料/独立剪切模量时），
  否则 native 会在"能算"的情况下被 WASM 抢先路由（不会算错，只是没走 native）。
  op 名/参数名见 §4.2；`addMPC` 之外没有新的 snake_case 例外。

## 9. 本轮未覆盖（与 BiO WASM 的共同缺口 / 后续）

双方都没有或本轮不做的能力（清单，详见 Bio 能力矩阵 §7）：

- `pushover`；
- 阶段化的壳/板/膜/实体/Link、阶段化释放/弹簧/沉降/MPC/节点局部轴、阶段自重
  （共旋/塑性单元不支持 density；本实现的 staged 程序只镜像内核支持面）；
- 时程的纯板/纯膜/实体、时程能量三分量、`hex8-tl` 应力恢复；
- 非线性/模态/屈曲/P-Δ 的节点局部轴与 MPC（内核只在静力线性支持，本实现照实映射为
  `unsupported_feature`）；
- 共旋/塑性单元的原生分布荷载（内核无入口，Bio 在 JS 折算）；
- `solveNonlinearIncremental`（暖启动增量）与跨请求的求解状态——续算链当前用
  `staged` 表达；
- `addRigidDiaphragm`、`addQuad4`/`addTri3`、影响线/移动荷载（Bio 当前不使用）；
- 大结果的**内存**治理（v2 只做传输分块；结果仍整体保存在 sidecar 进程内）；
- 协议内取消 / 进度推送 / 协作式中断（需要内核检查点）；
- 结果 provenance 的 `inputHash`、`timestamp` 等由 Bio TS 组装；sidecar 只提供
  `kernelVersion`（握手与 `result.open`）与 `timingMs`。

## 10. 测试

- 协议/模型/结果单测：`crates/fem-cli/src/sidecar_v2/tests.rs`（62 项，含握手、
  版本失败关闭、能力清单、分块构建与错误定位、7 类分析 + 阶段、22 类元素 op、
  温度/初应变/面压/时程/地面运动、MPC/刚性连接/节点局部轴、派生查询、
  结果分块边界、释放；T5 线性多工况复用：旧 solve 对拍、`model.update` 逐工况
  换节点/框架/壳压/自重、结构 op 拒绝、MPC/悬链线回退、性能选项校验；
  审计修订：Cable.eps0 清荷载/初应变后缓存自愈、逐工况指定位移在 sidecar 被拒、
  部分失败 `applied`、非批量分析错误码回归）；`results.rs` 另有 1 项 `kernel_error`
  映射单测（旧分析 `INVALID_MODEL` → `solve_failed`）。
- WASM 线性批量：`crates/fem-wasm/src/tests/linear_batch.rs`（原生 7 项 + wasm32
  3 项；`prepareStatic` / `solveStaticFactored` 全字段逐位对拍、逐工况荷载、
  自重、结构失效与重新准备、MPC/悬链线、Cable.eps0 失效/重新准备、指定位移
  数值可变但固定集合不可变）。
- 真实二进制冒烟：`crates/fem-cli/tests/sidecar_v2.rs`（v2 hello→solve→read→
  shutdown、`--sidecar` 双协议对 Bio v2 客户端、v1 保持、`--sidecar-v1`、
  `--protocol 2` 入口、版本不匹配退出、stdin EOF 退出；另含真实 v2 的
  frame3d `gY/gZ/gTorsion`、shell4 `setElementOrthotropic2D`、hex8
  `setElementOrthotropic3D` 求解读取）。
- v1 回归：`crates/fem-cli/tests/sidecar.rs` 与 `src/sidecar.rs` 的原有单测不变。
- 本地必须通过：`cargo fmt --all -- --check`、
  `cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace`。
