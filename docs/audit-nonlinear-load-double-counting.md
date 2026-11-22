# 审计：非线性 / 弧长路径中的单元荷载重复计数

- 分支：`audit/nl-load-double`（基线 `cfa9223`，共旋 MITC4 壳）
- 性质：**只读审计**。未修改任何 `src/**` 实现；新增两份交付物：
  - 本报告；
  - 证据测试 `crates/fem-core/tests/audit_nl_load.rs`（7 项，可复现全部数字）。
- 触发电机：上一个任务（共旋壳）交付时留下的警告——`Shell4` 的 `f_int` 已扣
  `f_equiv`，而 `nonlinear::external_load` 又把它加进外荷载。

---

## 0. 结论（一句话）

> **修复状态**：§0–§4 描述的是**修复前**（审计时）的状态；修复已按 §4.1 实施，
> 实测数字、逐位不变证据与已知限制见 **§7 修复记录**。

**确认重复计数。** 非线性静力 `solve_static_nonlinear` 与弧长法 `solve_arc_length`
的残差是

```text
R = λ·f_ext − f_int,
f_ext = f_applied + f_equiv          （nonlinear::external_load）
f_int = K·u − f_equiv                （Shell4 / Shell4Corotational / Frame2D / Frame3D 的 tangent）
```

代入后

```text
R = λ·f_applied + (λ+1)·f_equiv − K·u
```

`f_equiv` 的净系数是 **`λ+1`**（正确应为 `λ`）。`λ = 1` 收敛时

```text
K·u = f_applied + 2·f_equiv
```

即：**压力 / 面内牵引 / 梁的 udl / 温度约束应变在非线性与弧长路径里都被算了两遍，
纯这类荷载工况的位移正好是正确解的 2 倍**（实测 `2.000000000`，见 §2 的 B2/C2/E）。
反力也同步按 2 倍荷载给出（B2 实测 `R_nl = 2·R_linear`，相对差 1.4e-11）——
这是一个"自洽的错误"：位移与反力都像是一个 `2p` 工况的正确解，所以不做
交叉核对（与手算/线性解对比）很难发现。端力不是简单的 2 倍关系（`recover_element_forces`
仍只扣一份 `f_equiv`），因而更不能当作独立校核。

**自重是另一回事：不是两次，而是丢失。** `solve_static_nonlinear` /
`solve_arc_length` 都没有 `gravity` 参数，`external_load` 只累加
`equivalent_nodal_loads()`，**从不调用 `self_weight()`**。模型带 density 但荷载表为空时，
非线性结果严格为零位移（D 实测 `max|u| = 0`）。调用方必须自己把自重折算成节点力；
折算之后与 `solve_linear_with(gravity)` 完全一致（D 实测 ratio 1.0，rel 5e-16）。

**bio 侧当前不受影响**（IR 校验对 nonlinear-static / arc-length 的
`elementLoads` / `gravity` / `temperatureLoads` 全部报 error，适配层也不施加），
所以本次审计**不需要改 bio**；但 core 的 wasm 直连用户会踩中。

---

## 1. 两条路径的口径

### 1.1 线性路径（`analysis::solve_linear`）

```text
assemble()                          analysis.rs:528
  f_applied[d] += 集中荷载            analysis.rs:573-589（真实外力）
  f_equiv[d]   += 单元 equivalent_nodal_loads()   analysis.rs:632-636
  f_applied[d] += 单元 self_weight()  analysis.rs:637-643（gravity ≠ 0，真实外力）

rhs_load = f_applied + f_equiv       analysis.rs:519-524
求解  K·u = rhs                      analysis.rs:910-912 / 1062-1071 / 1239-1241

recover_element_forces               analysis.rs:116-155
  调 element.tangent() → f_global = K·u − f_equiv   analysis.rs:137
reactions[d] = Σf_int − f_applied    analysis.rs:169-183
```

所以线性路径的解是 `K·u = f_applied + f_equiv`（**一次**）。`f_equiv` 在反力里被
抵消（`reactions` 只减 `f_applied`），符合"等效节点荷载只是离散化手段、不是节点外力"
的既有约定（analysis.rs:564-570 的注释）。

### 1.2 非线性路径（`nonlinear::solve_static_nonlinear`）

```text
external_load(model, loads)                  nonlinear.rs:298-327（每次求解调用一次，line 475）
  集中荷载 → f[d] += v                        nonlinear.rs:301-310
  单元 equivalent_nodal_loads() → f[d] += fe  nonlinear.rs:311-325   ← +f_equiv
f_ext = f_applied + f_equiv

每个 Newton 迭代：
  assemble_trial()                           nonlinear.rs:341-403
    对每个单元 el.tangent(&ctx)               nonlinear.rs:359-360
      → f_int = K·u − f_equiv                （单元内部实现，见 §1.4）
    fint[fa] += fl[a]                         nonlinear.rs:383-387
  R = target·f_ext − fint                     nonlinear.rs:578-584
```

收敛后的反力（nonlinear.rs:786-800）用的是：

```text
reactions[d] = f_int_all[d] − f_ext_all[d]    ← f_ext_all 含 f_equiv（nonlinear.rs:793）
```

`f_int_all` 来自 `analysis::recover_element_forces(model, &u)`，同样含 `−f_equiv`。

### 1.3 推导：为什么是 2 倍而不是抵消

```text
R = λ·(f_applied + f_equiv) − (K·u − f_equiv)
  = λ·f_applied + (λ+1)·f_equiv − K·u
```

`f_equiv` 在两处**符号相反**（外荷载 +，内力 −），但它们在残差里方向相同：

- `f_equiv` 出现在 `f_ext` 里是**加号**（正的外荷载）；
- `f_int` 里是 `K·u − f_equiv`，残差 `−f_int` 把它变成**加号**。

所以不是"荷载消失"，而是**同号相加两次**：净系数 `λ+1`。λ=1 时 `2·f_equiv`。

对纯压力/纯 udl/纯温度工况（`f_applied = 0`）：`K·u = 2·f_equiv`，位移恰好是
线性解的 2 倍。对混合工况：分布荷载被放大 2 倍、节点荷载正常——比例也是错的。

### 1.4 `equivalent_nodal_loads` 在非线性残差里的调用点

一次 `solve_static_nonlinear` 里，同一份 `f_equiv` 被**算两次**：

| # | 位置 | 谁调用 | 作用 |
|---|---|---|---|
| 1 | `nonlinear.rs:321`（`external_load`，在 Newton 循环前调用一次，line 475） | 求解器 → `Element::equivalent_nodal_loads` | 加到 `f_ext`（+f_equiv） |
| 2 | `nonlinear.rs:360`（`assemble_trial`，**每个 Newton 迭代**） | `Element::tangent` 的**单元内部实现**再算一遍同一向量 | 从 `f_int` 里扣（−f_equiv） |

第 2 处不是通过 trait 方法，而是各单元在 `tangent()` 内部重新调用自己的
等效荷载函数：

| 单元 | `tangent()` 里重算 `f_equiv` 的位置 | 是否扣掉 `f_equiv` |
|---|---|---|
| `Shell4` | `equivalent_load_global` → shell4.rs:956（定义在 526-541） | **是**：shell4.rs:963 `f[a] = s − f_equiv[a]` |
| `Shell4Corotational` | shell4_corotational.rs:564 | **是**：shell4_corotational.rs:890-892 `f_mat[a] -= r.feq[a]` |
| `Frame2D` | frame2d.rs:627 | **是**：frame2d.rs:635 |
| `Frame3D` | frame3d.rs:1405-1406 | **是**：frame3d.rs:1414 |
| `Truss` | —（不覆盖 `equivalent_nodal_loads`，默认恒零；无分布荷载入口） | 否（无需） |
| `Frame3DPlastic` | —（`equivalent_nodal_loads` 显式返回零，frame3d_plastic.rs:849-851；按设计不支持分布荷载/自重） | 否 |
| `Frame3DCorotational` / `Frame2DCorotational` / `TrussCorotational` | —（无 `equivalent_nodal_loads` 覆盖，默认零；也没有 udl 入口） | 否 |
| `Hex8*` / `Continuum` / `Link` | —（默认零） | 否 |

`f_equiv` 的组成（影响荷载类型矩阵）：

- `Shell4::equivalent_load_global`（shell4.rs:526-541）= **法向压力 + 面内牵引（膜荷载）+ 温度**；
- `Frame3D::local_equivalent_load`（frame3d.rs:1216-1228）= **udl（y/z，含梯形）+ 温度**；
- `Frame2D::local_equivalent_load`（frame2d.rs:504-514）= **udl + 温度**；
- `Shell4Corotational` = 压力 + 膜荷载（温度显式 NOT_IMPLEMENTED）。

`Element::equivalent_nodal_loads` 的 trait 约定本身写得很明确
（element/mod.rs:110-115）：*"装配时直接叠加到全局右端项；单元内力则按
`f_int = K·u − f_equiv` 计算"*。这条约定对**线性**路径是自洽的；错在非线性
求解器把同一个 `f_equiv` 又当成外荷载加了一遍。

---

## 2. 数值判定（A/B/C/D/E 实测）

证据测试：`crates/fem-core/tests/audit_nl_load.rs`（7 项全部通过）。

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/home/zhuoju36/software-automation/fem-wt/nlaudit/target
cargo test -p fem-core --test audit_nl_load -- --nocapture
```

方法：方式 2 的等效节点力由**带荷载单元自己的** `equivalent_nodal_loads()`
（零位移、参考构形）取出，再通过 `Loads`（`(节点, 分量) → 力`）当**节点集中力**
注入；除"荷载从单元属性变成节点力"外，模型、网格、约束完全相同。

算例设置：

- **A/B**：四边简支方板 1 m × 1 m，4×4 网格，t = 0.01 m，E = 200 GPa，ν = 0.3，
  p = −10 Pa（沿 −z）；中心节点 `w`。
- **C**：3D 悬臂梁 L = 2 m（4 单元），A = 0.01 m²，Iy = 1e-3，Iz = 2e-3，J = 1e-4，
  自由端局部 `qz = −1000 N/m`；自由端 `w`。
- **D**：同 C 的悬臂梁，ρ = 7850 kg/m³，g = 9.81 m/s²。
- **E**：单单元轴向自由杆 L = 2 m，α = 1.2e-5 /K，ΔT = +50 K；自由端轴向位移 `u`
  （解析值 α·ΔT·L = 1.2e-3 m）。

| 组 | 问题 | 方式 1 | 方式 2 | 结果 1 | 结果 2 | 比值 | 判定 |
|---|---|---|---|---|---|---|---|
| **A** | 线性壳 + 压力 | `pressure=p` + `solve_linear` | 等效节点力 + `solve_linear` | −2.169135597e−6 | −2.169135597e−6 | **1.000000000000**（rel = 0） | ✅ 线性正确 |
| **B1** | 纯节点荷载（对照） | 线性 | 非线性 | −2.169135597e−6 | −2.169135597e−6 | **1.000000000001**（rel 5.4e−13） | ✅ 非线性对节点荷载无偏 |
| **B2** | 非线性壳 + 压力 | `pressure=p` + `solve_nonlinear` | 等效节点力 + `solve_nonlinear` | **−4.338271193e−6** | −2.169135597e−6 | **2.000000000000** | ❌ **2×** |
| **C1** | 线性 frame3d + udl | `with_udl` + `solve_linear` | 等效节点力 + `solve_linear` | −1.312000000e−5 | −1.312000000e−5 | **1.000000000000**（rel = 0） | ✅ 线性正确 |
| **C2** | 非线性 frame3d + udl | `with_udl` + `solve_nonlinear` | 等效节点力 + `solve_nonlinear` | **−2.624000000e−5** | −1.312000000e−5 | **2.000000000000** | ❌ **2×** |
| **D** | 自重折算后进非线性 | `solve_linear_with(gravity=9.81)` | 自重折算成节点力 + `solve_nonlinear` | −1.010351520e−5 | −1.010351520e−5 | **1.000000000000**（rel 5.0e−16） | ✅ 折算后一次 |
| **D′** | 非线性 + density + 空荷载 | — | — | — | — | `max|u| = 0.000e0` | ⚠️ **自重丢失** |
| **E** | 非线性 frame3d + 温度 | `with_temperature` + `solve_nonlinear` | 温度等效节点力 + `solve_nonlinear` | **2.400000000e−3** | 1.200000000e−3 | **2.000000000000** | ❌ **2×**（解析 1.2e−3） |

补充（B2）：非线性压力解的反力与**线性压力解 × 2** 一致：
`max|R_nl − 2·R_lin| = 1.501e−11`（反力尺度 1.047，相对 1.4e−11）。
也就是说这个错误是"自洽"的——输出的位移与反力都对应同一个"2p 工况"的解。

结论：

- A / B1 / C1 / D 证明**线性路径正确、非线性对节点荷载与折算后的自重正确**；
- B2 / C2 / E 证明**非线性对 pressure / udl / 温度恰好放大 2 倍**；
- D′ 证明**自重不是被算两次，而是完全不进入非线性残差**（必须调用方折算）。

---

## 3. 影响面

### 3.1 分析类型 × 荷载类型

| 分析入口 | 压力/膜荷载（Shell4、Shell4Corot） | udl（Frame2D/3D） | 温度（Shell4/Frame2D/3D） | 自重（density + gravity） |
|---|---|---|---|---|
| `solve_linear(_with)` | ✅ 一次 | ✅ 一次 | ✅ 一次 | ✅ 一次（`gravity` 参数） |
| **`solve_static_nonlinear`** | ❌ **2×** | ❌ **2×** | ❌ **2×** | ⚠️ **无入口，静默不施加** |
| **`solve_arc_length`** | ❌ **2×** | ❌ **2×** | ❌ **2×** | ⚠️ **无入口，静默不施加** |
| `solve_p_delta` | ✅ 一次（线性基准解；反力只减 `f_applied`） | ✅ 一次 | ✅ 一次 | ⚠️ 无 gravity 入口（bio 已拦） |
| `solve_buckling` | ✅ 一次（参考解走 `solve_linear`） | ✅ 一次 | ✅ 一次 | ⚠️ 参考解无 gravity（bio 已拦） |
| `solve_modal` / `solve_transient` | N/A（不消费单元荷载） | N/A | N/A | 质量参与 / 瞬态无重力项（bio 显式拦） |

单元维度：

- **受影响**：`Shell4`、`Shell4Corotational`、`Frame2D`、`Frame3D`
  （凡 `tangent()` 返回 `K·u − f_equiv` 且 `equivalent_nodal_loads()` 非零的单元）。
- **不受影响**：`Truss`（无分布荷载入口）、`Frame3DPlastic`（`equivalent_nodal_loads`
  显式返回零，按设计不承担分布荷载/自重）、三种共旋梁柱、`Hex8` / 连续体 / `Link`
  （默认等效荷载恒零）。
- 弧长法共用同一个 `nonlinear::external_load`（arclength.rs:213、980）和同样的
  `tangent` 约定（arclength.rs:405、431），所以**弧长法同病**：
  `R = λ f_ref − f_int`（arclength.rs:700），`f_ref` 含 `f_equiv`
  （arclength.rs:980-981），`fint` 已扣 `f_equiv`（arclength.rs:431）。

### 3.2 bio 侧

结论：**bio 目前不会踩中这个缺陷**，但也因此**不能**做"非线性 + 板墙压力"。

- `packages/bio-struct-model/src/derive.ts` 会为壳写 `elementLoads`、为工况写
  `gravity`（与线性同一套派生），但 IR 校验会拒绝：
  - `validate.ts:1930-1960` `checkNonlinearLoadCase`（`corotationalPathOf` =
    `nonlinear-static | arc-length`，validate.ts:1684-1688）：
    - `gravity ≠ 0` → `loadcase-gravity-in-nonlinear`（validate.ts:1938-1949）；
    - `elementLoads` 非空 → `loadcase-element-loads-in-nonlinear`（validate.ts:1950-1959）；
    - 两条都**没有传 severity ⇒ 缺省 `error`**（validate.ts:172-176、617-618），
      会阻断求解。
  - `checkTemperatureLoads`（validate.ts:1758-1788）：只允许 `linear` / `p-delta`，
    `nonlinear-static` / `arc-length` 的温度报 `temperature-analysis-unsupported`（error）。
- 适配层 `packages/bio-struct-solver-femrs/src/solver.ts`：
  - `#solveNonlinearStatic` / `#solveArcLength` 用
    `#buildGeometry(femrsModel, model, undefined, 'nonlinear')`（solver.ts:649、720），
    **不施加任何单元荷载**；
  - `#applyLoads`（solver.ts:2138-2149）只加 `addLoad`（节点集中力）与温度，
    **不读 `elementLoads`、不折算自重**。
- 因此 bio 的 nonlinear-static / arc-length 只有"节点集中力 + 共旋梁柱"这一条路；
  板墙仍是线性壳（derive.ts:5656-5671 的 `shell-linear-in-nonlinear-static` warning），
  且其压力会被 IR 校验直接拒绝。
- **bio 是否需要改？** 为"保持安全"不需要改（当前是显式拒绝，不是静默算错）。
  若产品上要开放"几何非线性 + 板墙压力"，则要先修内核，再把 `loadCase` 传进
  `#buildGeometry` 并放开 IR 校验——这是后续功能工作，不是本次审计的修复项。

### 3.3 现有测试覆盖

- **没有任何既有测试**把 `solve_static_nonlinear` / `solve_arc_length` 与
  `with_pressure` / `with_udl` / `self_weight` / `gravity` / `with_temperature`
  组合起来。证据：
  - `tests/shell_pressure.rs`、`tests/shell_membrane.rs`、`tests/frame_trapezoid.rs`
    的分布荷载测试全部走 `solve_linear`；
  - `tests/shell_corotational.rs:530-650` 的压力/膜荷载只做**线性**解与
    `equivalent_nodal_loads` 对拍；
  - `tests/element_forces.rs:366-384` 的非线性端力测试只用节点集中力；
  - `tests/nonlinear_analytic.rs`、`tests/nonlinear_benchmarks.rs`、
    `tests/arc_length.rs`、`tests/stability_detection.rs` 全部只用节点力 / 指定位移。
- 因此**既有测试没有断言错误行为**，只是**没有覆盖**这些组合。
- 修复后（只改 `f_equiv ≠ 0` 的路径），既有 **381** 项 fem-core 测试
  （workspace 既有 **395** 项可运行 + 2 ignored）**全部保持通过**；数值上对
  `f_equiv = 0` 的模型**逐位不变**（证据见 §7.2）。
- 本审计文件现在 **8** 项：7 项 A/B1/B2/C1/C2/D/E 更新为修复后的正确断言，
  并新增 **F**（弧长 + 压力路径回归，验收 §4）。实测：
  `cargo test -p fem-core` = **389 passed**（381 既有 + 8 本文件），
  `cargo test --workspace` = **403 passed + 2 ignored**（395 既有可运行 + 8 本文件）。

---

## 4. 修复方案（已按本节实施，记录见 §7）

### 4.1 推荐方案：在**非线性装配器**里把 `f_equiv` 加回内力，而不是改单元 `tangent`

**不要**改 `Element::tangent` 去掉 `−f_equiv`：线性路径的反力/端力恢复依赖
`f_int = K·u − f_equiv`（analysis.rs:137、169-183；p-delta.rs:606-607 也复用同一口径）。
改这里会连带破坏线性反力、P-Δ、温度端力，影响面大得多。

在**两处**非线性装配器 + 两处反力恢复上改（共 4 个点）：

1. **拆分外荷载**：`nonlinear::external_load`（nonlinear.rs:298-327）除了
   `f_ext = f_applied + f_equiv`，再返回一份 `f_applied`（可让函数返回
   `(f_ext, f_applied)`，或单独抽出 `applied_load`）；`f_ext` 仍按 `λ` 缩放。
2. **把 `f_equiv` 加回装配内力**：
   - `nonlinear::assemble_trial`（nonlinear.rs:341-403）：在 `el.tangent()` 之后，
     再取一次 `el.equivalent_nodal_loads(&ctx)` 并 `fint[fa] += fe[a]`；
   - `arclength::assemble`（arclength.rs:375-450）：同样在 `fint[fa] += fl[a]` 处
     补加同一份等效荷载。
   这样装配出的内力就是 `K·u`，残差变为
   `R = λ(f_applied + f_equiv) − K·u`，`λ=1` 时 `K·u = f_applied + f_equiv`（一次）。
   `f_equiv = 0` 的模型是"加 0"，逐位无变化。
   （更干净但更侵入的做法：新增 `Element::internal_force()` 返回不含 `f_equiv` 的
   `K·u`；需要改 trait 和全部单元，不推荐本轮做。）
3. **反力只减施加荷载**：
   - `nonlinear.rs:793`：`reactions[d] = f_int_all[d] − λ·f_applied_all[d]`
     （与线性 analysis.rs:183 同口径）；
   - `arclength.rs:829`：同理。
   若只改残差不改反力，修好后反力会多出/少掉一份 `f_equiv`（当前恰好因为 2×
   而"看起来自洽"）。
   `element_forces`（`recover_element_forces`）不用改：`u` 修正后
   `K·u − f_equiv` 就是正确的物理端力。

### 4.2 为什么不采用"一行"的 `external_load` 改法

把 `f_equiv` 从 `f_ext` 里删掉（`external_load` 只返回集中力）会让
`λ=1` 的最终值对纯线性单元碰巧正确（`K·u = f_applied + f_equiv`），但
**荷载路径错**：`f_int` 扣的是与 `λ` 无关的常数 `f_equiv`，于是压力在**第一个增量步
就全额施加**，后续步只叠加节点力。对几何非线性 / 弧长法，路径决定分支与极限点，
这不可接受，因此不推荐，也不作为"一行修复"提交（本轮未改任何实现）。

### 4.3 温度的额外注意点

`f_equiv` 里混着温度约束应变 `f_th`（shell4.rs:534-538、frame3d.rs:1221-1226、
frame2d.rs:507-512）。按 4.1 修复后 `f_th` 会随 `λ` 线性放大——对目前能进入
非线性路径的**线性弹性**单元，终点（λ=1）正确；共旋单元与集中塑性铰单元
根本没有温度入口（显式 `NOT_IMPLEMENTED`），所以可接受。若将来要支持
"非线性 + 温度"的严格路径，应把 `f_th` 从 `f_equiv` 中拆出、作为**不随 λ 缩放**的
独立向量（温度是参考构形的约束应变，不是比例外荷载）。修复后 E 的自由膨胀
已回到 `α·ΔT·L`；但"温度按 λ 缩放"这一路径近似仍在（见 §7.5）。

### 4.4 修复后哪些数值会变

- **会变**：只有 `f_equiv ≠ 0` 且走 `solve_static_nonlinear` / `solve_arc_length` 的模型
  （pressure / 膜荷载 / udl / 温度）——位移、反力、端力都会改变（从"2 倍荷载"的
  错误状态回到正确解，见 §7.1）。
- **不变**：所有 `f_equiv = 0` 的模型（纯节点力 / 纯指定位移 / 共旋梁柱），
  加 0 与"反力减 `f_applied`（此时等于 `f_ext`）"逐位等价（实测见 §7.2）。
- **测试**：既有 381（fem-core）/ 395 可运行（workspace）项全部保持通过；
  本审计文件的 B2/C2/E 三条钉桩断言已改成 `ratio ≈ 1.0`，并新增弧长回归 F。

---

## 5. 复现

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/home/zhuoju36/software-automation/fem-wt/fixnl/target

# 审计证据（8 项，含修复回归）
cargo test -p fem-core --test audit_nl_load -- --nocapture

# 交付验证
cargo test -p fem-core && cargo test --workspace
```

## 6. 交付物

| 文件 | 说明 |
|---|---|
| `docs/audit-nonlinear-load-double-counting.md` | 本报告（含 §7 修复记录） |
| `crates/fem-core/tests/audit_nl_load.rs` | 8 项证据/回归测试（A / B1 / B2 / C1 / C2 / D / E / F） |

**修复已实施**：改动 `crates/fem-core/src/nonlinear.rs`、
`crates/fem-core/src/arclength.rs` 与上述测试文件；`element/**`、`analysis.rs`、
`pdelta.rs`、`buckling.rs`、`modal.rs`、`mpc.rs`、`transient.rs`、`fem-linalg/**`、
`fem-cli/**` 均未改动（"不动单元 tangent"是本次修复的前提，见 §4.1）。

---

## 7. 修复记录（`fix/nl-load-double`）

### 7.1 改了什么

按 §4.1 的方案实施，**没有改任何单元 `tangent`**（`element/**` 零改动）：

1. **`external_load` 拆分**（`nonlinear.rs`）：
   ```text
   // 旧：pub(crate) fn external_load(model, loads) -> Result<Vec<f64>>
   // 新：pub(crate) fn external_load(model, loads) -> Result<ExternalLoad>
   pub(crate) struct ExternalLoad {
       pub applied: Vec<f64>,   // 真实外力（集中荷载），参与反力平衡
       pub equiv:   Vec<f64>,   // 单元分布荷载等效节点力，只进残差 RHS
   }
   // ExternalLoad::total() = applied + equiv（残差 RHS 用，按 λ 缩放）
   ```
   线性路径里 `f_applied` / `f_equiv` 本来就是两支（`analysis::assemble`），
   现在非线性 / 弧长与它**同名同义**，不再混成一支。

2. **装配内力补回 `f_equiv`**（`nonlinear::assemble_trial`、
   `arclength::assemble`）：在 `el.tangent()` 之后取同一份
   `el.equivalent_nodal_loads(&ctx)`，只加回**残差**的 `fint`：
   ```text
   fint[fa] += fl[a] + f_equiv[a];   // fl = K·u − f_equiv ⇒ fint = K·u
   ```
   * 仅在 `f_equiv[a] != 0.0` 时才做这次加法 —— 无等效荷载的单元保持
     "加 0" 的旧路径，逐位不变（§7.2）。
   * 弧长法里 `fint_all`（反力）与逐单元 `local_end_forces`（端力）**不加回**
     `f_equiv`，保持 `K·u − f_equiv`，与线性路径同口径。
   * 结果：残差 `R = λ·(f_applied + f_equiv) − K·u`，`f_equiv` 净系数 = λ。

3. **反力只减真实外力**：
   * `nonlinear.rs` 收敛后反力：`reactions[d] = f_int_all[d] − λ·f_applied[d]`
     （最终 λ = `applied` = 1.0；`λ = 1` 时逐位乘 1 不变）；
     `nf == 0`（全约束）分支同样改为只减 `f_applied`；
   * `arclength.rs`：`reactions[d] = fint_all[d] − λ·f_applied[d]`，
     `Ctx::f_ext_all` 重命名为 `Ctx::f_applied_all`，`f_ref` 仍用
     `applied + equiv` 的总和（参考荷载方向不变）。
   与 `analysis.rs:183` 的线性路径**同口径**。

4. **注释**：两处装配点、两处残差、两处反力都写明
   "装配内力 = K·u，`f_equiv` 只在 RHS"，并引用本报告，防止后人把
   `f_equiv` 又加回外荷载或从残差里漏加。

5. **测试**（`tests/audit_nl_load.rs`，8 项）：
   * B2 / C2 / E 由"钉住 ratio ≈ 2.0"改为断言正确值（见 §7.3）；
   * B2 增加反力自洽：`R_nl == R_lin`（1e-9）、`R_nl ≠ 2·R_lin`、
     `ΣR_w = −p·A`（1e-9）；
   * 新增 F：弧长 + 压力，整条路径 `u(λ) = λ·u_lin`（1e-9），末态与
     "同 λ 下非线性 + 压力"一致（1e-9）；
   * A / B1 / C1 / D 保留（D 的"自重缺失"仍是显式行为，见 §7.4）。

### 7.2 逐位不变（`to_bits` 级证据）

用一个**临时证据 harness**（`tests/zz_bits_baseline.rs`，只用于本次修复、
已删除且未提交）在修复前记录 5 个**不应受影响**模型的 FNV-1a 64 位摘要
（对 `displacements` / `reactions` / `element_forces` 的 `f64::to_bits`
逐位喂入，另含 `steps` / `total_iterations` / 屈曲迭代数等整数），修复后
重跑，摘要**完全相同**：

| 模型 | 分析入口 | 修复前摘要 | 修复后摘要 | 状态 |
|---|---|---|---|---|
| 四边简支壳 + 压力（4×4，p=−10） | `solve_linear` | `b8be06810b4d5a8f` | `b8be06810b4d5a8f` | ✅ 逐位不变 |
| 悬臂柱 P-Δ（P/P_cr = 0.5，H=1e4） | `solve_p_delta` | `343a8d4bf92752aa`（2 轮） | `343a8d4bf92752aa`（2 轮） | ✅ 逐位不变 |
| 铰接-铰接柱屈曲（p_ref=1e5） | `solve_buckling` | `15d55a069c41fd23`（10 次） | `15d55a069c41fd23`（10 次） | ✅ 逐位不变 |
| 2D 共旋悬臂大位移（纯节点力，**无分布荷载**） | `solve_static_nonlinear` | `e16c0d5d5edbaca7`（5 步/18 迭代） | `e16c0d5d5edbaca7`（5 步/18 迭代） | ✅ 逐位不变 |
| 3D 共旋悬臂（纯节点力，**无分布荷载**） | `solve_static_nonlinear` | `06d75aa945932528`（5 步/10 迭代） | `06d75aa945932528`（5 步/10 迭代） | ✅ 逐位不变 |

另外 B1（非线性 vs 线性，纯节点荷载）保持在 `ratio = 1.000000000001`
（rel 5.44e−13），与修复前一致。说明本次改动只触及 `f_equiv ≠ 0` 的路径。

### 7.3 修复前后数字（B2 / C2 / E）

| 组 | 问题 | 修复前 | 修复后 | 修复后误差 |
|---|---|---|---|---|
| **B2** | 非线性壳 + pressure vs 等效节点力（板中心 `w`） | `−4.338271193e−6` vs `−2.169135597e−6`，**ratio = 2.000000000000** | **`−2.169135597e−6` vs `−2.169135597e−6`，ratio = 1.000000000000** | rel = **6.74e−14** |
| **C2** | 非线性 frame3d + udl vs 等效节点力（自由端 `w`） | `−2.624000000e−5` vs `−1.312000000e−5`，**ratio = 2.000000000000** | **`−1.312000000e−5` vs `−1.312000000e−5`，ratio = 1.000000000000** | rel = **0** |
| **E** | 非线性 frame3d + 温度（自由膨胀 `u`） | `2.400000000e−3`，**2 × 解析 `αΔtL`** | **`1.200000000e−3` = `αΔtL`**（ratio 1.0） | rel = **0** |

B2 反力自洽（验收 §5）：

```text
max|R_nl − R_lin|   = 7.389e−12   （反力尺度 1.047，相对 7.1e−12）  ✅ 与线性同口径
max|R_nl − 2·R_lin| = 1.047e0                                        ✅ 不再是 2 倍
ΣR_w = 1.000000000e1，−p·A = 1.000000000e1（rel 2.42e−14）           ✅ 修复前为 2e1
```

即修复前的"自洽的 2p 解"被替换为真正的 `p` 解：位移、反力、总反力三者同时回到正确值。

### 7.4 自重缺失的处理（**保持显式缺失，未补 gravity**）

`solve_static_nonlinear` / `solve_arc_length` 至今**没有 `gravity` 参数**，
`external_load` 只累加 `equivalent_nodal_loads()`，**不调用** `self_weight()`
（`D′` 仍实测 `max|u| = 0`）。本次**刻意不"顺手"加 gravity**：

* 那是独立的**功能**（非线性路径的重力加载与荷载路径语义），不是本缺陷的修复；
  把它塞进本次提交会把"修 2×"与"新增功能"混在一起，无法单独回归；
* `bio` 层已经在 IR 校验里显式拒绝 `nonlinear-static` / `arc-length` 的
  `gravity ≠ 0`（`loadcase-gravity-in-nonlinear`，error；见 §3.2），
  调用方不会静默踩中；
* 调用方仍可**自己**把自重折算成节点力（D 实测与 `solve_linear_with(gravity)`
  一致，rel 5.0e−16）；这条路径的 `f_applied` 只来自 `Loads`，本次修复不改变它。

因此状态是"**显式缺失 + bio 拒绝 + 调用方可折算**"，不是静默丢弃；若产品上要
开放"非线性 + 自重"，应作为后续功能单独实现（给两个入口加 `gravity` 并把
`self_weight` 累加进 `f_applied`，而不是 `f_equiv`）。

### 7.5 已知限制（本次未改，记录在案）

1. **弧长路径的中间点端力/反力仍带未缩放的 `f_equiv`**：
   `f_equiv` 是单元的"死荷载"，单元 `tangent` 给的是 `K·u − f_equiv`
   （不随 λ 缩放）。按验收指定的反力口径（`R = f_int − λ·f_applied`，
   与线性路径一致），在 `λ ≠ 1` 的**中间路径点**上：
   * 约束自由度反力会残留 `(λ−1)·f_equiv`；
   * 逐单元端力会残留 `(1−λ)·f_equiv`（相对 λ 缩放后的物理端力）。
   `λ = 1` 时两项都为零 —— 所以非线性终态（B2/C2/D/E）与弧长末态在 λ=1
   时正确；弧长在 λ ≠ 1 的中间点**位移/λ 路径**是正确的（F 实测
   `u(λ) = λ·u_lin`，rel 3.7e−13），只有端力/反力的中间值有此偏差。
   彻底修需要让 `f_equiv` 随 λ 缩放（单元接口要知道 λ）或新增
   `Element::internal_force()`；均超出"不改单元"的本次范围。
2. **温度按 λ 缩放**：`f_th` 混在 `f_equiv` 里随 λ 线性放大。对线性弹性
   单元终点正确（E 已修好 2×），但严格来说温度是参考构形的约束应变、
   不应按比例荷载缩放；见 §4.3。
3. **`shell4_corotational.rs` 的文档注释已过时**：该文件 `element/**` 顶部
   仍写着"非线性求解器把 `equivalent_nodal_loads` 加进外荷载……与 Shell4
   的既有权衡相同；需要非线性 + 压力时请把压力换算成等效节点力"。本次修复
   已统一口径，该警告不再成立；但 `element/**` 属于本次的**不可改**范围
   （"不改单元"是修复前提），故**留待后续**删除/更新该注释，避免本次提交
   触碰单元目录。

### 7.6 验证命令与结果

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/home/zhuoju36/software-automation/fem-wt/fixnl/target

cargo test -p fem-core      # 389 passed（381 既有 + 8 审计/回归）
cargo test --workspace      # 403 passed + 2 ignored（395 既有可运行 + 8）
cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
node scripts/smoke-nonlinear.mjs
node scripts/smoke-shell-corotational.mjs
node scripts/smoke-membrane.mjs
```

实测（本机）：

```text
cargo test -p fem-core   -> 389 passed; 0 failed; 0 ignored
cargo test --workspace   -> 403 passed; 0 failed; 2 ignored（均为 fem-linalg doc-test）
wasm-pack build          -> Done（pkg 就绪）
smoke-nonlinear          -> 全部通过
smoke-shell-corotational -> 全部通过（压力/膜荷载线性入口差 1e-13）
smoke-membrane           -> 全部通过
smoke-arc-length（额外） -> 全部通过（Williams 翻转架完整路径）
```

这三个 smoke 脚本主要走节点力 / 线性压力，修复对它们等价于"加 0"；
额外跑 `smoke-arc-length` 是因为本次动了弧长装配器。
