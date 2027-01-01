# 施工阶段非线性（增量续算 + 单元出生 + 状态跨阶段）

分支：`fix/staged-density-export`（基线 `3614e3f`）
内核入口：`fem_core::staged::solve_staged_nonlinear`（`crates/fem-core/src/staged.rs`）
wasm 入口：`StagedFemModel`（`crates/fem-wasm/src/lib.rs`）+ `scripts/smoke-staged-nonlinear.mjs`

## 1. 为什么需要内核原生语义

bio 的 `runStaged()`（线性部分，已合并）做的是：**每阶段用该阶段活动子模型
独立线性求解，再把增量位移/端力按 id 累加**。线性下这是正确的（叠加原理成立），
非线性下不成立。ADR-0022 给 T3 列了四项内核能力：

| # | 能力 | 本实现的落地 |
|---|---|---|
| (i) | **增量加载路径**（不再从 0 重加荷载） | `R = F_prev + λ·ΔF_k − Σ_active f_e(u)`，`λ: 0→1`，阶段间荷载连续 |
| (ii) | **单元出生 + 加入后重新装配** | 每阶段一个 `Model`（只含活动单元）；活动集单调增长；新增单元自动进入装配 |
| (iii) | **状态跨模型保留** | 按单元 id 导出/导入已提交内变量（`Element::export/import_stage_state`） |
| (iv) | **出生构形** | 每单元一份 `u_act`（安装构形），激活时固定；内力 `f = K(u − u_act)` |

## 2. 入口与语义

```rust
pub struct StagedNonlinearStage<'a> {
    pub model: &'a Model,          // 只含该阶段活动单元；结点表/ndf 全局一致
    pub loads: &'a Loads,          // 该阶段**新施加**的荷载（增量）
    pub gravity: f64,              // 该阶段**新激活**单元的自重加速度
}
pub struct StagedNonlinearOptions { pub max_iter: usize, pub tolerance: f64, pub substeps: usize }

pub fn solve_staged_nonlinear(
    stages: &[StagedNonlinearStage<'_>], options: &StagedNonlinearOptions,
) -> Result<StagedNonlinearResult>
```

* **全局自由度**：取 `stages[0].model.n_dofs()`；所有阶段的 `ndf` / 结点数 /
  `n_dofs` / 结点 id 顺序必须一致（否则 `DIMENSION_MISMATCH`）。
* **活动集单调增长**：`E(k−1) ⊆ E(k)`；拆除/钝化 → `INVALID_MODEL`。
* **阶段间荷载连续**：`ΔF_k` = 本阶段 `loads` + 本阶段新增单元的等效节点荷载
  + 新增单元自重。于是 `λ = 0` 时 `R ≈ 0`（上一阶段已收敛），不会像"冷启动"
  那样在零位移/零荷载处产生虚假的反向塑性流动。
* **反力**：`R = Σ_active f_int,e − F_applied`（`f_int,e = K(u−u_act) − f_equiv`），
  与 `solve_static_nonlinear` 同口径（`λ = 1`）。
* **结果**：`StagedNonlinearStageResult { displacements, reactions, iterations,
  converged, activated, element_forces }`（`element_forces` 是附加字段：施工阶段
  需要"下柱顶弯矩"等杆端内力，而端力依赖各单元的 `u_act`，调用方无法外部复算）。

### 2.1 与 `solve_static_nonlinear_from`（暖启动）的区别

| 入口 | 模型 | 位移起点 | 荷载 | 活动集 | 内变量 |
|---|---|---|---|---|---|
| `solve_static_nonlinear` | 1 个 | `u = 0` | λ: 0→1 | 固定 | 从零开始 |
| `solve_static_nonlinear_from` | 1 个 | `u_initial` | λ: 0→1（**重加**） | 固定 | 从已提交状态继续 |
| **`solve_staged_nonlinear`** | **每阶段 1 个** | 上一阶段末 | **增量**（不重加） | **逐阶段扩大** | **按 id 跨模型搬运** |

暖启动解决的是"同一模型、往复加载、位移续算"；本入口解决的是"**活动集变化
+ 单元出生 + 状态跨阶段**"。两者都保留内变量，但只有本入口有 `u_act`、
新结点刚体延伸与增量荷载累积。

## 3. `u_act`：每单元一份的安装构形

### 3.1 物理含义

单元**出生**（在本阶段活动集中出现）时结构已经变形。新单元在那一刻的几何
就是它的"零应力安装构形"：`u_act` 是使该单元**无应力**的那组节点位移。

* **阶段 0** 的单元：`u_act = 0`（未变形构形上出生）；
* **第 k (>0) 阶段**新激活的单元：`u_act` = 本阶段起点位移在该单元自由度上的
  采样（已知结点取上一阶段末位移，新结点取刚体延伸，约束自由度取约束值）；
* 之后**永不改变**：状态跨阶段保留时 `u_act` 连同单元 id 一起保留。

### 3.2 实现方式（为什么不在单元里加字段）

实现是**求解器侧**的：装配时把传给单元的**位移参数**换成 `u − u_act`
（`assemble_staged` 里的 `u_work`）。直线 / 共旋类单元族的 `tangent()` /
`set_trial()` 本来就只依赖位移参数，于是

* `Frame3D` / `Frame3DPlastic` / `Truss`：`f = K·(u − u_act) − f_equiv`
  （装配层再把 `f_equiv` 加回，残差里 `f_equiv` 净系数为 λ）；
* `Frame3DCorotational` / `TrussCorotational` / `Cable`：按各自共旋/索公式在
  "相对安装构形的位移"上计算。

`CatenaryCable` 是**例外**：它返回 `staged_uses_u_act() = false`，直接看实际
全局位移（不扣 `u_act`）；安装无应力状态由出生时按实际安装弦长重算无应力原长
表达，详见 §5.2。否则悬链线内部垂度会被平移的端点位移带错。

因此**出生无应力是结构性的**：激活瞬间 `u == u_act`（逐位相同），单元看到的是
零位移，内力**恰好 0**（不是近似 0）。不需要"释放初应力"的后处理。

不把 `u_act` 塞进单元内部的好处：单元数学（一致切线、返回映射、共旋公式）
一行不改，`Frame3D` / `Frame3DCorotational` / `Truss` / `Cable` 的既有逐位
性质完全保持；`u_act` 的生命周期（出生阶段、跨阶段保留）全部集中在施工阶段
求解器里。

### 3.3 刚体延伸（新结点定位）

新结点位移 = 上一阶段末构形的**刚体延伸**，由新单元的已激活端点定位：

```text
  u_new = u_a + θ_a × (X_new − X_a),     θ_new = θ_a
```

* `θ_a` 优先取**结点转角**（`ndf ≥ 6` 且三个转动分量都参与计算）；
  没有转角自由度时退化为上一阶段相邻单元的**弦转角**；都没有则 `θ_a = 0`；
* 多波推进：先定位与已激活结构相连的新单元，再用它们定位出的新结点继续扩展
  （锚点位移取**正在构建的** `u`，不是 `u_prev`，否则第二根新单元会丢掉第一根
  刚带来的位移）；
* **约束自由度不参与延伸**：支座位移由约束值决定。新构件按两点间实际位置
  "无应力安装"（否则会污染约束自由度上的内力，并联两柱就会退化成 100/100）；
* 与已激活结构完全不连通的新单元（孤岛）无定位基准，保留零位移。

用**一阶（小转角）**刚体转动是刻意的：线性梁单元的刚体位移模式正是
`u_b = u_a + θ×ΔX`（精确零刚度模式），因此 `K_e·u_act = 0` 成立，线性阶段
与"一次成型"的叠加原理**严格**一致（实测 1e-15 级）。二阶（有限转动）
刚体延伸会给线性单元引入 `O(θ²)` 的虚假安装内力（三跨悬臂上约 1e-3 量级）。

## 4. 状态跨阶段

每阶段模型是独立 `Model`，同 id 单元在新阶段里是**新对象**（内变量为初始值）。
求解器在每阶段收敛后按 id 导出**已提交**内变量，并在下一阶段模型里导入：

* 接口：`Element::export_stage_state() -> Option<Vec<f64>>` /
  `Element::import_stage_state(&self, &[f64])`（默认 `None` / 显式
  `NOT_IMPLEMENTED`）；
* `Frame3DPlastic`：4 个铰 × `(θp, β, Wp, max|M|)` = 16 个 f64，
  `import` 后 committed 与 trial 都置为该状态；
* `CatenaryCable`：出生时重算后的有效无应力原长 + 恒定分布荷载（含自重）；
  之后每阶段导入，避免重建后原长回到名义值或重复计自重；
* 导入发生在阶段内第一次 `set_trial` 之前，所以阶段交界处不会产生虚假的
  反向塑性流动；`θp` 从上一阶段**继续累积**。

## 5. 单元范围

支持（`Element::staged_supported() == true` 且 2 结点）：

* `Frame3D`（线性弹性；Newton 下小位移一步收敛）
* `Frame3DCorotational`（几何非线性）
* `Frame3DPlastic`（材料非线性 + 状态跨阶段）
* `Truss` / `TrussCorotational` / `Cable`
* `CatenaryCable`（弹性悬链线索；自重 / 全局线荷载 / 安装原长重算，见 §5.2）

显式拒绝（错误码 `NOT_IMPLEMENTED`，绝不静默降级）：

* 壳（`Shell4` / `Shell4Corotational`）——`u_act` 涉及翘曲法向，需单独设计；
* 实体（`Hex8` / 连续体）、`Link`、任何非 2 结点单元；
* MPC（刚性楼板 / 主从约束）；
* 节点弹簧支座。

其他显式拒绝（v1 不做）：

| 项 | 错误码 |
|---|---|
| 拆除 / 钝化（活动集收缩） | `INVALID_MODEL` |
| 支座移动 / 体系转换（非零指定位移） | `NOT_IMPLEMENTED` |
| 龄期 / 徐变 / 收缩 | 不做（无时间积分） |
| 阶段间改变截面/材料（同 id 单元） | 求解器只校验结点一致，参数由调用方保证一致 |
| 组合（荷载组合 / 包络） | 不做（调用方逐组合调用） |

**调用约定（重要）**：每个阶段模型里的**所有活动单元**都必须按同一套参数
重建（截面、材料、分布荷载、温度、初始应变…）。旧单元在本阶段模型里仍参与
刚度与内力，而反力/端力恢复用每个单元**自己**的 `f_equiv`。漏建旧单元的分布
荷载不影响位移（增量荷载只由新增单元贡献），但会让支座反力/端力少一份
`f_equiv`（典型表现：固定端弯矩差 `w·L_e²/12`）。

### 5.1 阶段自重：**必须给单元 `density`**（wasm 可选末位参数）

`beginStage(gravity)` 的语义是"对本阶段**新激活**单元调用
`Element::self_weight(ctx, gravity)`，把结果当作真实外力累加进 `f_applied`"。
而 `Frame3D::self_weight` / `Truss::self_weight` / `Cable::self_weight` 在
`density <= 0` 时**直接返回零**。

> ⚠️ **历史缺口**：wasm 的 `StagedElem::build` 曾**从不**调
> `with_density(...)`，于是 `beginStage(9.8)` 会**静默丢掉整阶段自重**。
> 施工阶段里自重是主要荷载——静默丢失是最坏的结果，所以现在：
>
> 1. `StagedElem` 的**每种变体**都带 `density: f64`，`build()` 一律传给单元；
> 2. wasm 的 `addFrame3D` / `addTruss` / `addCable` 在**参数末位**新增可选
>    `density`（kg/m³，缺省 / `undefined` = `0`，旧调用**逐位不变**）；
> 3. 共旋 / 塑性铰单元**数学上不支持自重**，`density > 0` 时**显式报
>    `NOT_IMPLEMENTED`**（消息说清"不支持自重"并给出替代入口），
>    **不再静默返回零**。

| 单元（wasm 入口） | `density` 支持 | `beginStage(g ≠ 0)` 且 `density > 0` |
|---|---|---|
| `addFrame3D`（线性 Timoshenko） | ✅ | 一致节点荷载 `ρ·A·L·g`（全局 −z；2D 模型 −y） |
| `addTruss`（线性桁架） | ✅ | 两端各 `ρ·A·L·g/2` |
| `addCable`（索） | ✅ | 两端各 `ρ·A·L·g/2`（同 `Truss` 口径） |
| `addCatenaryCable*`（悬链线索） | ✅ | 出生钩子按实际弦长重算原长后，把 `−ρ·A·g` 写成沿无应力弧长的**恒定分布死荷载**（不是节点力；不丢垂度） |
| `addFrame3DCorotational` | ❌（显式拒绝） | `NOT_IMPLEMENTED`：「共旋 3D 梁柱单元不支持自重…请改用线性 `addFrame3D` 承担重力，或把自重折算成结点力用 `addLoad` 施加」 |
| `addTrussCorotational` | ❌（显式拒绝） | `NOT_IMPLEMENTED`：「共旋桁架单元不支持自重…」 |
| `addFrame3DPlastic`（集中塑性铰） | ❌（显式拒绝） | `NOT_IMPLEMENTED`：「集中塑性铰单元不支持自重…请另建线性 `addFrame3D` 承担重力」 |

`density` 的取值在**建模时**校验：非负有限值，否则 `INVALID_MODEL`。

**符号/位置约定**：自重沿**全局 −z**（3D）/ **全局 −y**（2D），由单元自己的
`self_weight` 投影到局部坐标并生成一致节点荷载（含端弯矩）；对竖直杆它纯粹是
轴向均布荷载，等效为两端各 `ρ·A·L·g/2`。

**端力口径注意**：`Frame3D` 在自重路径下恢复的是**物理端力**
`f_phys = K·u − f_sw`（例如悬臂柱柱底轴力 = 整根柱重、柱顶自由端 = 0）。
若改用"把自重折算成结点力 + `density = 0`"建模，单元不知道自己承受的是分布
荷载，端力口径不同（但**位移/反力一致**，见 §6.7）。要弯矩结果请优先用
`beginStage(gravity)` + `density`。

**阶段自重的"增量"语义**：`gravity` 只作用于**本阶段新激活**单元；旧的已激活
单元的自重已在它出生的阶段计入（`f_applied` 累计），**不会重复计数**。所以
"逐阶段加两根等长柱、每阶段 `beginStage(g)`"的最终反力是 `2·ρ·A·L·g`，不是
`4·ρ·A·L·g`。

### 5.2 悬链线索（`CatenaryCable`）的施工阶段专门语义

悬链线索不是"端点位移平移即可卸载"的杆系：它的内部分布荷载和垂度由
`L_s`、端点几何与荷载共同决定。二期做了四处专门处理：

1. **不使用 `u_act`**：`staged_uses_u_act() = false`；阶段内用实际全局位移。
2. **出生重算无应力原长**：`staged_prepare_birth` 在 `u_act` 已确定、阶段 Newton
   前对本阶段新激活索执行：
   `L_s' = L_s_nominal · L_installed / L_reference`。`L_installed` 是安装时刻
   `coords + u` 的弦长；于是初始应变 `ε0 = L_s/L_ref − 1` 保持相对**安装构形**
   而不是设计构形。重算结果写入单元内部并在 §4 的阶段状态里跨阶段保留。
3. **阶段自重是索内 dead load**：同一个出生钩子按本阶段 `gravity` 把
   `−ρ·A·g` 加到恒定分布荷载（2D 沿 −y，3D 沿 −z）；`self_weight` 保持零，
   避免节点自重丢掉索的自重垂度或重复计载。显式线荷载走
   `setCatenaryDistributedLoad`（比例荷载，按阶段因子 ramp）。
4. **比例荷载按阶段 ramps**：新激活单元 `set_load_factor(λ)`；旧单元保持 `1.0`；
   求解结束 / 恢复前统一恢复 `1.0`。

`fem-wasm` 的 `StagedFemModel` 暴露 `addCatenaryCable` /
`addCatenaryCableFromStrain` / `setCatenaryDistributedLoad`；阶段端力表里该单元的
`elementForceTypes` 是 `catenary-cable`、`bases` 是 `global`。`fem-cli --sidecar`
的 staged 程序暂未接入。

## 6. 验收（实测数字）

由 `crates/fem-core/tests/staged_nonlinear.rs` / `staged_density.rs` /
`staged_element_forces.rs`（native）与 `scripts/smoke-staged-nonlinear.mjs` /
`scripts/smoke-staged-density.mjs`（wasm）覆盖。

### 6.1 单阶段 = 一次性（逐位）

两单元悬臂、端部横向力 + 扭矩 + 跨中轴力，`substeps = 5`：

| 量 | 结果 |
|---|---|
| 位移 / 反力 / 逐单元端力 | 与 `solve_static_nonlinear` 的 `to_bits` **完全相同** |
| 迭代次数 | 相同 |
| wasm 侧（`StagedFemModel.solve` vs `solveNonlinear`） | `max|Δu| = 0`、`max|ΔR| = 0` |

逐位对应的选项映射：`NonlinearOptions { max_iter: o.max_iter, tol: o.tolerance,
energy_tol: 1e-10, load_steps: o.substeps, max_cutbacks: 8 }`。

### 6.2 线性三段悬臂（解析对拍）

`EI = 1e7`、`w = 10 kN/m`，每段 3 m（2 个 Euler–Bernoulli `Frame3D` 单元），
阶段 k 加入本段单元与 UDL：

| 阶段 | 长度 | 固定端弯矩（期望 / 实测） | 端点挠度（期望 / 实测） |
|---|---|---|---|
| 1 | 3 m | 45000 / 45000 | 0.010125 / 0.010125 |
| 2 | 6 m | 180000 / 180000 | 0.162 / 0.162 |
| 3 | 9 m | 405000 / 405000 | 0.820125 / 0.820125 |

相对误差 < `1e-9`（实测 < `1e-14`）；且第 3 阶段与"一次成型"单阶段模型
逐分量差 < `1e-12`（线性叠加原理）。wasm 侧同一算例（Timoshenko）：
`0.01019520 / 0.1622808 / 0.8207568 m`，与 Timoshenko 解析
`wL⁴/(8EI) + wL²/(2κGA)` 相对误差 < `1e-14`。

### 6.3 几何非线性 + 阶段（两层柱，共旋单元）

`E = 200 GPa、A = 0.02、Iy = Iz = 2e-4、J = 1e-4`，A—B(3 m)—C(6 m)；
阶段 1：下柱 + B 处水平力 5 kN；阶段 2：上柱 + C 处水平力 5 kN + 轴力 200 kN。

| 分析 | 下柱顶弯矩（绕全局 y） | 柱顶侧移 |
|---|---|---|
| 共旋 + 逐阶段 | **16335.318422 N·m** | **1.2517461856e-2 m** |
| 共旋 + 一次成型 | 16694.511692 N·m | 1.266706211e-2 m（wasm） |
| 线性 + 逐阶段 | 15000.000000 N·m | 1.1812500000e-2 m |

**差异方向与解释**：

* 共旋 vs 线性：下柱顶弯矩放大 **8.90%**、柱顶侧移放大 **5.97%** —— 几何
  非线性把轴力 `P` 通过侧移产生的二阶弯矩（`P-Δ`）计入，二阶效应**放大**
  内力与变形；
* 逐阶段 vs 一次成型（均为共旋）：逐阶段结果**小 2.15%**（弯矩）/ **1.18%**
  （侧移）。原因：施工阶段里轴向力 `P` 在**第 2 阶段**才施加，第 1 阶段
  下柱的水平侧移是在**没有 `P`** 的构形上产生的；一次成型则让 `P` 从加载
  一开始就参与，`P-Δ` 软化作用于**全部**水平荷载历史。因此一次成型的二阶
  放大更多，柱顶侧移与下柱顶弯矩都更大。这正是"非线性下叠加原理不成立、
  施工顺序改变最终内力"的定量体现。

### 6.4 出生无应力（并联两柱）

一维并联两柱（`EA/L = 6.667e8 N/m`），阶段 1 加载 100 N：

| 情形 | 反力（柱 1 / 柱 2） | 说明 |
|---|---|---|
| 阶段 2 再加 100 N | **150 / 50** | 新柱出生无应力：只承担"出生之后"新增的变形 |
| 阶段 2 不加荷载 | **100 / 0** | 新柱内力**恰好 0**；位移与阶段 1 **逐位相同**，Newton **0 次迭代** |

若把新柱安装构形当成 `u_act = 0`（"出生即承担全部既有变形"），第二种情形会
变成 100/100、第一种会变成 100/100 —— 这就是本实现要排除的错误语义。

### 6.5 塑性铰状态跨阶段

悬臂柱（3 m，`Frame3DPlastic`，`My = 1.2e5 N·m`、`α = 0.02`，柱脚铰）：
阶段 1 加载 50 kN，阶段 2 再加 25 kN（不新增单元）：

| 量 | 值 |
|---|---|
| θp（柱脚 `rz_i`）阶段 1 | `-5.712296060485e-2 rad` |
| θp 阶段 2 | `-1.999303621170e-1 rad` |
| θp 一次性加载 75 kN | `-1.999303621170e-1 rad`（与阶段 2 一致到 `1e-8` 相对） |
| 累计塑性耗散能 Wp | `7.7116e3 J` → `3.448799e4 J`（继续累积） |

`θp` 从上一阶段**继续累积**（不是从 0 重来）；单调比例加载下最终 `θp` 与
一次性加载一致，证明状态搬运是"续算"而不是"重算"。

### 6.6 刚体延伸

斜杆 A(0,0,0)—B(2,0,1)（`Frame3D`）在阶段 1 受端部力；阶段 2 在 B 接竖直柱到
新结点 C(2,0,4)（无新荷载）：

```text
u_B = [-1.910795e-5, -1.933155e-4, 3.877491e-5] m
θ_B = [ 5.590170e-5, -2.795085e-5, -1.118034e-4] rad
θ_B × (X_C − X_B) = [3.355e-5, 8.386e-5, 0] m   （|θ×r| = 1.875e-4 m）
u_C = [-1.029605e-4, -3.610206e-4, 3.877491e-5] m
```

`u_C = u_B + θ_B × (X_C − X_B)`（误差 < `1e-12`，且**不是** 0、也**不是**纯
平动 `u_B`）；新柱转角 = `θ_B`；新柱激活瞬间内力**恰好 0**。

### 6.7 阶段自重（`density`）实测

`ρ = 7850 kg/m³、A = 0.01 m²、L = 3 m、g = 9.81 m/s²` ⇒
`ρ·A·L·g = 2310.255 N`。竖直构件、下端固定（索为顶端固定悬挂）：

| 单元 | 阶段自重反力（实测 / 期望） | 相对误差 |
|---|---|---|
| `Frame3D` | `2310.255 / 2310.255` | `0` |
| `Truss` | `2310.255 / 2310.255` | `0` |
| `Cable`（悬挂） | `2310.255 / 2310.255` | `9.7e-12` |

* **不传 `density` 时反力为 0**（与上表成对断言：证明是 `density` 生效，而不是
  "无论给不给都零"的静默丢失）；
* 与"把自重折算成结点力"的模型对比：位移 `max|Δu| = 0`、反力 `max|ΔR| = 0`
  （wasm；native 断言 1e-9）——**不丢荷载**的硬证据；
* 多阶段：两根柱各在自己出生阶段计入自重 ⇒ 最终反力 `= 2·ρ·A·L·g`
  （实测 `4620.510 / 4620.510`，不是 4 倍）；
* `Frame3D` 自重路径端力：柱底轴力 `= ρ·A·L·g`（物理内力）、柱顶自由端 `0`；
* 三类不支持自重的单元（共旋梁柱 / 共旋桁架 / 集中塑性铰）在 `density > 0` +
  `gravity ≠ 0` 时**显式 `NOT_IMPLEMENTED`**（消息含"不支持自重"）；
  `gravity = 0` 时仍可用。

### 6.8 端力导出（`elementForces`）实测

| 断言 | 结果 |
|---|---|
| 单阶段端力 vs `solveNonlinear().elementForces` | **逐位相同**（`max|Δ| = 0`）；`elementIds` / 段偏移也一致 |
| 多阶段新激活单元（第 2 阶段加柱、不加载） | 端力**恰好 0**（每一分量 `=== 0`）；旧单元 `max|Δ| = 0` |
| 偏移一致性 | `elementForceOffsets` 末项 `= elementForces.length`（`18`）；`elementForceStageOffsets` 末项 `= elementIds.length`；`elementForceOffsets.length = elementIds.length + 1` |
| `elementForceBases`（六类单元一段） | `local, local, local, global, local, global`（线性框架 / 共旋梁柱 / 塑性铰 / 桁架 / 共旋桁架 / 索） |
| `elementForceTypes` | `frame3d, frame3d-corotational, frame3d-plastic, truss, truss-corotational, cable` |
| 段长度 | `12 / 12 / 12 / 6 / 6 / 6`，`elementForceOffsets = 0,12,24,36,42,48,54` |

### 6.9 既有测试不变

`cargo test -p fem-core`：**457 项全绿**；`cargo test --workspace`：**475 项全绿**
（**462 项既有** + 本分支新增 **13** 项：`tests/staged_density.rs` 9 项、
`tests/staged_element_forces.rs` 4 项）。既有 wasm 冒烟脚本行为不变（本改动对
无阶段调用的路径完全无副作用：只是新增 trait 方法与可选末位参数）。

### 6.10 已知边界：安装初始转动下的阶段端力

新单元出生时，如果两端结点已经带有上一阶段的转角，安装构形就包含一个刚体转动。
当前 staged 用位移偏移 `u_act` 表示安装构形；单元端点位移扣掉 `u_act` 后，单元
实际看到的是设计几何加增量变形，而不是安装后的转动几何。由此：

- **位移 / 反力**仍由阶段增量路径给出，单阶段与一次性逐位一致；
- **阶段端力**（`element_forces`）在上述"带初始转动的出生"情形下，可能与按安装后
  几何作自由体取矩的结果有偏差（两层柱复核约 2%）；单阶段（`u_act = 0`）以及不使用
  `u_act` 的 `CatenaryCable` 不受此影响；
- 修复方向：让单元以安装几何作为参考（参考坐标 / 参考转动），而不是只做位移偏移；
  修复前消费方应按此边界使用阶段端力（例如只对单阶段或全悬链线索模型启用）。

## 7. wasm 侧设计：为什么是"记录 + 重放"的建模器

```ts
const st = new StagedFemModel(6);          // ndf（或 newWithDim(ndf, dim)）
st.addNode(1, 0, 0, 0);                    // 结点/约束全局（一次建全）
st.fixNode(1, [0, 1, 2, 3, 4, 5]);
st.beginStage(0);                          // 阶段 1（gravity）
st.addFrame3D(1, 1, 2, E, A, Iy, Iz, J, nu);
st.setFrameLoad(1, 1, -1e4, -1e4);         // 单元自身分布荷载（每个阶段重建）
st.addLoad(2, 0, 5000);                    // 阶段 1 的增量荷载
st.beginStage(0);                          // 阶段 2
st.addFrame3D(2, 2, 3, E, A, Iy, Iz, J, nu);
st.addLoad(3, 0, 5000);
const r = st.solve(50, 1e-8, 4);           // maxIter, tolerance, substeps
```

* 内核要求**每阶段一个 `Model`**；wasm-bindgen 不支持"导出类型数组"参数，
  让 JS 逐阶段重复建 `FemModel` 又极易漏掉旧单元（尤其旧单元的分布荷载，
  见 §5 的调用约定）。
* 因此入口是**建模器**：按施工顺序记录 `beginStage` / `add*` / `addLoad`
  调用，`solve` 时在 Rust 侧按阶段**重放**成独立的 `Model` + 增量 `Loads`，
  保证"不会漏、不会错"。这是"最不易错"的方案。
* 单元"出生阶段" = 调用 `addFrame3D`/`addTruss`/… 时的当前阶段；同一 id
  在后续阶段**自动带入**（不需要也不允许重复添加）。
* 返回扁平数组（一次跨边界拷贝）：
  `dofs / stageCount / displacements / reactions`（按阶段行主序）、
  `iterations`、`activated` + `activatedOffsets`、`converged`，另有便利
  getter `finalDisplacements` / `finalReactions`（施工完成态）。
* **逐阶段端力导出**（补上"bio 拿不到逐阶段端力 → 施工弯矩无法呈现"的缺口）：

  ```ts
  r.elementForces: Float64Array      // 所有阶段所有单元按 [stage][element] 拼接
  r.elementForceOffsets: Uint32Array // 段偏移，长度 = 总段数 + 1（末项 = elementForces.length）
  r.elementIds: Uint32Array          // 段 → 单元 id，长度 = 总段数（不去重）
  r.elementForceStageOffsets: Uint32Array // 阶段 → 段区间 [start,end)，长度 = stageCount + 1
  r.elementForceBases: string[]      // 每段 "local" / "global"
  r.elementForceTypes: string[]      // 每段类型标签（见下）
  ```

  段 = `(阶段, 该阶段模型里的单元)` 的组合；第 `s` 段：
  `elementForces.slice(elementForceOffsets[s], elementForceOffsets[s+1])`
  长度 = 该单元自由度数（框架 / 塑性铰 **12**，桁架 / 索 **6**）。

  **为什么是"两级偏移"而不是任务书建议的 `stageCount*(elementCount+1)`**：
  活动集**逐阶段单调增长**（第 k 阶段模型只含截至该阶段的活动单元），各阶段
  单元数不同，单个二维偏移数组无法自洽解码。这里用
  `elementForceOffsets`（每个**段**的绝对起止）+ `elementForceStageOffsets`
  （每个**阶段**的段区间）表达同一信息：任一段既能定位数值、也能定位阶段，
  且 `偏移末项 = 总长` 可断言（见 §6.8）。

  `elementIds` **不按 id 去重**：同一单元在每个阶段各占一段（每阶段一行），
  这样 `ids / offsets / bases / types` 严格一一对应；去重会破坏
  `[stage][element]` 的定位关系。要"每单元一份"请按 id 取最后一个阶段的段
  （施工完成态）。

  **`bases` / `types` 必须先读再解释数值**（这是踩过的坑）：

  | `types` | `bases` | 端力含义 |
  |---|---|---|
  | `frame3d` | `local` | 局部 12 元组 `[N,Vy,Vz,T,My,Mz]×2`（轴力 `N = −local[0]`） |
  | `frame3d-plastic` | `local` | 同上（塑性铰单元）；未屈服时与 `frame3d` 逐位一致 |
  | `frame3d-corotational` | `local` | 目标构形（变形后）局部 12 元组 `[N,Vy,Vz,T,My,Mz]×2`（`N = −local[0]`，拉为正）；局部 `u` 沿当前弦、`v/w` 随共旋刚性三轴旋转 |
  | `truss-corotational` | `local` | 目标构形局部 `2·ndim` 元组（`N = −local[0] = +local[ndim]`，拉为正）；局部 `u` 沿当前弦 |
  | `truss` / `cable` | `global` | 全局节点分量 |

* 支持 `Frame3D` / `Frame3DCorotational` / `Frame3DPlastic` / `Truss` /
  `TrussCorotational` / `Cable` + 单元分布荷载。壳/实体/MPC/弹簧/支座移动
  在建模器上**没有入口**（不会静默降级），对应内核会显式报错。

## 8. 验证命令

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/home/zhuoju36/software-automation/fem-wt/stgfix/target

cargo test -p fem-core            # 457 项
cargo test --workspace            # 475 项（462 既有 + 13 新增）

cd crates/fem-wasm
wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
cd ../..
node scripts/smoke-staged-nonlinear.mjs   # 含 §6.8 端力导出断言
node scripts/smoke-staged-density.mjs     # §6.7 阶段自重
```

## 9. 涉及文件

| 文件 | 改动 |
|---|---|
| `crates/fem-core/src/staged.rs` | **新增**：施工阶段入口、u_act、刚体延伸、Newton、状态搬运 |
| `crates/fem-core/src/lib.rs` | 新增 `pub mod staged` 与再导出 |
| `crates/fem-core/src/element/mod.rs` | trait 新增 `staged_supported` / `export_stage_state` / `import_stage_state`（默认拒绝） |
| `crates/fem-core/src/element/{frame3d,frame3d_corotational,frame3d_plastic,truss,truss_corotational,cable}.rs` | `staged_supported = true`；塑性单元新增 16 元铰状态导出/导入 |
| `crates/fem-core/tests/staged_nonlinear.rs` | **新增**：七组验收 |
| `crates/fem-core/src/element/{frame3d_corotational,truss_corotational,frame3d_plastic}.rs` | `density` + `with_density`；`self_weight` 在 `g != 0 && density > 0` 时显式 `NOT_IMPLEMENTED`（`g == 0` 正常返回零向量，确保无重力阶段恢复可用）；`lumped_mass` 在 `density > 0` 时显式 `NOT_IMPLEMENTED` |
| `crates/fem-core/src/staged.rs`（增量扩展） | 阶段内逐成功步历史（`steps` / `step_states` / `context`）与 `recover_staged_step` / `recover_staged_step_from_state`，支持按子步 `λ` 缩放出生自重与等效分布荷载 |
| `crates/fem-core/tests/staged_density.rs` | **新增**：阶段自重（三类单元 / 折算结点力一致性 / 多阶段不重复 / 显式拒绝） |
| `crates/fem-core/tests/staged_element_forces.rs` | **新增**：端力导出语义（单阶段逐位 / 出生端力为 0 / 固定端弯矩） |
| `crates/fem-wasm/src/lib.rs` | 新增 `StagedFemModel` / `StagedNonlinearResultJs`；`add*` 可选末位 `density`；端力两级偏移 + `bases` / `types` 导出 |
| `scripts/smoke-staged-nonlinear.mjs` | **新增**：wasm 冒烟（含端力导出断言） |
| `scripts/smoke-staged-density.mjs` | **新增**：阶段自重 wasm 冒烟 |
| `docs/staged-nonlinear.md` | 本文档 |
