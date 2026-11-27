# P4.1 / P4.2 纯板 · 纯膜 · 共旋板膜内核

- **状态**：P4.1 已实现（ADR-0029）；**P4.2 已实现**（倾斜面方向约束 + 共旋板/膜 + 温度边界）
- **日期**：P4.1 2026-11-26；P4.2 2026-11-27
- **基线**：femrs `main@fa708b0`；分支 `feat-p42-kernel`（worktree `fem-wt/p42`）
- **范围**：内核单元 + 方向约束 + 零刚度自动约束 + 几何非线性接入 + wasm 导出 +
  单元级/模型级基准。**不接 bio**（IR/派生/适配是下一任务）；三角板/膜、屈曲、
  时程、施工阶段、随动压力**未做**（触发条件见 §9）。

## 1. 交付内容

| 层 | P4.1 | P4.2（本阶段） |
|---|---|---|
| 内核单元 | `Shell4` 抽象 `ShellBehavior::{Shell, Plate, Membrane}`；`Plate4` / `Membrane4` | `Shell4Corotational` 增加 `behavior`；新增 `Plate4Corotational` / `Membrane4Corotational` 薄类型 |
| 刚度 | 被抑制项**完全不参与积分**（精确 0）：`K_shell = K_membrane + K_plate + K_drill` | 共旋层复用同一套局部刚度（只换行为构成），线性路径不变 |
| 面朝向 | 仅轴对齐平面 | **任意平面**：内核为倾斜结点自动生成局部基；同结点不同法向 → `INVALID_MODEL` |
| 自动约束 | 零对角自动约束（按全局分量） | 倾斜面在**局部基**下判定；非线性/弧长路径同样判定（`nonlinear_auto_constrained`） |
| 分析路径 | 线性静力 + 模态 | 共旋版本接入**非线性静力 + 弧长法**；其余路径显式拒绝（§5.3） |
| 温度 | 板：梯度；膜：均匀升温 | 纯膜梯度 / 面内非均匀温度显式拒绝；共旋版温度显式 `NOT_IMPLEMENTED` |
| wasm | `addPlate4` / `addMembrane4`；`autoConstrained` | `addPlate4Corotational` / `addMembrane4Corotational`；`autoLocalAxisNodes` / `autoLocalAxes` |
| 基准 | `tests/plate_membrane.rs`（22 条）+ `scripts/smoke-plate-membrane.mjs` | `tests/plate_membrane_inclined.rs`（8）+ `tests/plate_membrane_corotational.rs`（7）+ `tests/plate_membrane_temperature.rs`（5）；同一 node 冒烟脚本扩到 39 条断言 |

## 2. 单元与 API

### 2.1 Rust

```rust
use fem_core::element::plate_membrane::{Plate4, Membrane4};
use fem_core::element::plate_membrane_corotational::{
    Plate4Corotational, Membrane4Corotational,
};
use fem_core::element::shell4::{Shell4, ShellBehavior};

// 纯板（线性）：只有弯 + 剪；局部 u/v/θz 精确 0
let p = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.2).with_pressure(-1000.0);

// 纯膜（线性）：只有膜；局部 w/θx/θy/θz 精确 0
let m = Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(1000.0, 0.0);

// 共旋纯板 / 纯膜（几何非线性；接入 solve_static_nonlinear / solve_arc_length）
let pc = Plate4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.2).with_pressure(-1000.0);
let mc = Membrane4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
```

`Element` 接口（P4.2 新增/扩展，均为**默认实现不变**的增量）：

| 方法 | 语义 |
|---|---|
| `suppressed_global_comps(&ctx, ndf)` | 声明"无刚度"分量；**轴对齐**返回全局分量号，**倾斜**返回结点自动局部基下的局部分量 |
| `face_frame(&ctx)` | 纯板/纯膜的面局部基（行 = `e1/e2/e3`）；装配层据此生成自动基与冲突检测 |
| `is_plate_or_membrane()` | 纯板/纯膜（含共旋版本） |
| `is_corotational_plate_or_membrane()` | 共旋版本（P4.2 门禁用） |
| `set_nodal_temperature(&temps)` | 面内非均匀温度（结点温度场）→ 恒 `NOT_IMPLEMENTED`（P4.2 能力边界） |

**结果新增字段**（`LinearResult` / `ModalResult`）：

```rust
pub struct AutoLocalAxis { pub node: u32, pub axes: [[f64; 3]; 3] }
pub auto_local_axes: Vec<AutoLocalAxis>,   // 只有倾斜纯板/纯膜的结点；轴对齐为空
```

`auto_constrained` 仍是全局自由度下标 `d = pos*ndf + comp`。**倾斜结点**的 `comp`
是在 `auto_local_axes` 给出的局部基下解释的（局部 `0/1/2` = 面内 `e1/e2`/法向）；
轴对齐结点（无自动基）与 P4.1 完全一致。

### 2.2 wasm

```js
const m = new FemModel(6);
m.addPlate4(1, nodes, E, nu, t, 0, -q);         // P4.1（现在支持任意平面朝向）
m.addMembrane4(2, nodes2, E, nu, t, 0);
m.setShellMembraneLoad(2, q1, q2);

m.addPlate4Corotational(3, nodes3, E, nu, t, 0, -q); // P4.2（solveNonlinear / solveArcLength）
m.addMembrane4Corotational(4, nodes4, E, nu, t, 0);

const r = m.solveStatic();
r.autoConstrained;      // Uint32Array：隐式固定的全局自由度
r.autoLocalAxisNodes;   // Uint32Array：自动局部基的结点号（倾斜面；轴对齐为空）
r.autoLocalAxes;        // Float64Array：每结点 9 个（行主序 e1/e2/e3）
const mr = m.solveModal(10);   // mr 同样有 autoConstrained / autoLocalAxisNodes / autoLocalAxes
```

`pkg` 由 `wasm-pack` 生成（仓库 `.gitignore` 忽略），复现见 §8。

## 3. 倾斜面方向约束（P4.2 核心）

### 3.1 自动结点局部基

P4.1 只在**轴对齐**面上成立（被抑制的局部自由度恰好落在全局分量上，`diag(K)==0`
才是零刚度的充分判据）。倾斜面上对角不为零但平移块秩亏（ADR-0029 §1.3），
P4.1 因此显式拒绝。P4.2 的做法：

```text
对每个倾斜纯板/纯膜单元，取其面局部基 R = [e1; e2; e3]（e3 = 面法向）
对它的每个结点 pos：
    R_pos = R                                  （结点局部基）
方程组变换：K'_ab = R_a·K_ab·R_bᵀ ,  f' = R·f
零刚度自动约束在 R_pos 下判定：
    纯板： 局部 0,1（面内平动）+ 局部 5（绕法向转动）
    纯膜： 局部 2（法向平动）+ 局部 3,4,5（三个转动）
```

* **不需要用户输入**：基由面几何自动生成（`e1` 沿单元 1-2 边，`e3` = 对角线叉积法向）；
* **取哪个单元的 `e1` 无关**：纯板抑制"整个面内平动子空间 + 绕法向转动"、纯膜抑制
  "法向平动 + 整个转动子空间"，在面内 `e1/e2` 旋转下都不变；
* **轴对齐面不生成基**：`rot` 全为 `None`、装配路径与 P4.1 **逐位相同**
  （见 §7 的逐位探针）。

### 3.2 冲突规则（显式拒绝，不静默覆盖）

| 情形 | 结果 |
|---|---|
| 同一结点被**两个不同法向**的纯板/纯膜共用（至少一个是倾斜面） | `INVALID_MODEL`，点名节点、两个单元号与两个法向 |
| 轴对齐面之间法向不同（折板节点，P4.1 已定义"抑制分量并集"语义） | **保持 P4.1 行为**，不报错 |
| 用户 `setNodeAxes` 与纯板/纯膜同时出现 | `NOT_IMPLEMENTED`：两套基会互相覆盖，内核不静默选择 |
| 用户 `setNodeAxes` + 纯板/纯膜 + MPC | 显式拒绝（基不一致） |
| 翘曲（非平面）四边形 | `INCLINED_SURFACE_NOT_SUPPORTED`（方向约束只对平面有定义） |

### 3.3 局部基下的判零

倾斜结点的方程组建在局部基上，`K' = R(K_global)Rᵀ` 的浮点乘法让"局部零行"留下
`~ε·‖K‖` 的残量，因此倾斜结点用**相对该结点最大对角元的 `1e-12`** 作为零判据；
轴对齐结点仍用精确 `diag == 0.0`（P4.1 逐位不变）。荷载同口径：

* 荷载按**全局**分量输入（`addLoad` 契约不变），装配时旋到方程基后判零；
* 被抑制方向上有荷载（哪怕全局输入）→ `INVALID_MODEL`，消息注明"分量为该结点
  自动局部基下的方向"（实测见 §7 基准 12）。

### 3.4 约束 / 荷载 / 结果口径

| 数据 | 口径 |
|---|---|
| `fix` / `setConstraint` | 轴对齐结点：全局分量；**倾斜结点：自动局部基分量**（零约束/全固定边在基变换下不变）；`fixNode(node,[2])` 对倾斜板 = 固定法向平移 |
| `addLoad` | **全局分量**（既有契约），装配时旋到方程基 |
| `displacements` / `reactions` / `elementForces` | **全局分量**（倾斜结点也在恢复结果前旋回全局） |
| `auto_local_axes` | 倾斜结点的局部基，供解释 `auto_constrained` 的分量号 |
| 模态振型 | 求解在局部基，返回前逐结点旋回全局；集中质量必须**各向同性**（否则显式拒绝） |

## 4. 零刚度自动约束（线性 + 非线性）

### 4.1 线性静力 / 模态（P4.1 规则 + P4.2 局部基）

在 `analysis::assemble` 的约束集合构造阶段执行（静力与模态共用）：

```text
对每个全局自由度 d：
  前置：至少一个相邻纯板/纯膜/实体声明 d 为 suppressed
  且 diag(K)[d] 在该结点方程基下为 0（见 §3.3 的容差规则）
  且 d 没有弹簧、不参与 MPC
  则：
     若 |F_applied[d]| + |F_equiv[d]| > 0  → INVALID_MODEL（荷载无传力路径）
     否则                                 → 隐式固定为 0，列入 auto_constrained
```

要点：只由声明触发（索/端部释放等既有零刚度语义不变）；混合节点上框架/壳提供
刚度时 `diag != 0` 不自动固定；反力口径与显式支座相同。

### 4.2 非线性静力 / 弧长法

共旋纯板/纯膜的局部零刚度方向同样要移除，否则切线奇异。非线性路径用
`analysis::nonlinear_auto_constrained`（同一套规则、在 λ=1 的总荷载下检查）：

* 无自动基时用相对容差 `1e-12`（共旋一致切线在 `u=0` 有 `~ε·‖K‖` 的数值残量：
  实测纯膜转动对角 `4.6e-7` vs 平动 `9.9e9`）；
* 有自动基（倾斜面）时方程基、单元 K/f 逐结点旋转，荷载/弹簧/反力/端力按全局口径恢复；
* 被隐式固定的自由度与显式支座同口径参与反力；`autoConstrained` 不在
  `NonlinearResult` 导出（当前只在线性/模态结果里），位移可直接检查。

### 4.3 模态细节

* 振型在局部基求解后**旋回全局**输出（`u_global = Rᵀ u_local`）；
* 参与系数用方向影响向量的**局部分量** `(R·e_d)[comp]`，无旋转时与旧公式逐位相同；
* 集中质量各向同性校验：板/膜的单位面积质量只加到平动分量（等值）⇒ 通过；
  用户按分量给不等质量时 `NOT_IMPLEMENTED`（旋转基下 M 不再是集中对角阵）。

## 5. 共旋板 / 膜（几何非线性）

### 5.1 方案：共旋壳框架 + 纯板/纯膜局部刚度

`Plate4Corotational` / `Membrane4Corotational` 是
[`Shell4Corotational`](../crates/fem-core/src/element/shell4_corotational.rs) 的**薄类型**：

```text
全局位移 u ──► 扣除刚体运动（参考局部系 + 节点旋转四元数平均）
           ──► 局部变形 d ──► 局部刚度 K（Shell4 行为变体：Plate / Membrane）
           ──► 局部内力 BᵀKd ──► 变换回全局
```

* 不复制任何积分/共旋代码；`behavior` 开关只决定局部刚度构成（膜/弯/钻被抑制项精确 0）；
* 客观性、一致切线、已知局限继承共旋壳（几何项数值差分 `1e-6`，只影响收敛路径）；
* **荷载**：压力/面内牵引是**死荷载**（按参考构形）；自重/质量按参考投影面积；
* **温度**：显式 `NOT_IMPLEMENTED`（共旋下温度自由应变的客观性未实现，不静默忽略）。

### 5.2 接入路径

| 路径 | 线性 `plate4`/`membrane4` | 共旋版本 |
|---|---|---|
| 线性静力 `solveStatic` | ✅ | ✅（零构形切线） |
| 非线性静力 `solveNonlinear` / `solveNonlinearIncremental` | ❌ `NOT_IMPLEMENTED` | ✅ |
| 弧长法 `solveArcLength` | ❌ | ✅ |
| 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅，其余 ❌ | ❌（消息点名共旋与替代方案） |

门禁入口：`Model::ensure_no_linear_plate_or_membrane`（非线性/弧长，放行共旋版本）、
`ensure_no_plate_or_membrane`（其余全部）、`ensure_no_corotational_plate_or_membrane`
（模态/屈曲等单独点名共旋版本）。

### 5.3 已知局限（继承共旋壳 + 纯单元特化）

1. 局部仍是**小应变**（应变 > 1% 量级不再可信）；塑性/损伤未实现；
2. 翘曲单元按投影平面理想化 —— 纯板/纯膜**显式拒绝**翘曲面；
3. 平均旋转接近 180° 时退化为节点 1 的旋转；
4. **纯膜的大转动**：纯膜没有弯曲/钻孔刚度，转动自由度只有 `~ε·‖K‖` 的伪刚度，
   被自动约束固定 ⇒ 等价于"参考系不随结点转动"的 TL 膜；面内大位移（无大转动）
   是它的适用场景，大转动膜请用 `shell4_corotational`；
5. 温度、端部释放、截面偏移、塑性、MPC 不支持。

## 6. 荷载 / 温度 / 质量

| 能力 | plate4 | membrane4 | plate4_corotational | membrane4_corotational |
|---|---|---|---|---|
| 法向压力 `q3` | ✅ | ❌ `INVALID_MODEL` | ✅（死荷载） | ❌ `INVALID_MODEL` |
| 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` | ✅ | ❌ `INVALID_MODEL` | ✅（死荷载） |
| 均匀升温 `Δt` | ❌ `INVALID_MODEL` | ✅（σ = −EαΔt/(1−ν) 全约束，实测 1e-16） | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
| 温度梯度 `ΔT_g` | ✅ | ❌ `INVALID_MODEL`（无弯曲自由度） | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
| 面内非均匀温度（结点温度场） | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
| 自重 | 落到抑制自由度时由自动约束荷载检查报错 | 同 | 按参考投影面积；落到抑制方向同样报错 | 同 |
| 质量 | 平动集中质量 `ρtA/4` | 同 | 同（参考投影面积） | 同 |
| 几何刚度 `K_g`（屈曲） | ❌ `NOT_IMPLEMENTED` | ❌ | ❌ | ❌ |

温度语义：内核温度荷载是**单元级两个标量**（沿板厚均匀 `Δt`、沿板厚梯度 `ΔT_g`，
**面内均为常数**）。面内非均匀温度需要结点温度场/热单元，当前未实现，
`Model::set_element_nodal_temperature`（wasm 也可经模型入口）**显式拒绝**，
不会把逐单元不同的 `Δt` 当作面内梯度静默近似。`shell4` 的 Δt/ΔT_g 行为不变
（实测等效荷载：Δt → 面内平动分量、ΔT_g → 弯曲分量）；`shell3` 仍无温度入口。

## 7. 实测基准（2026-11-27，`--nocapture`）

### 7.1 倾斜面方向约束（`tests/plate_membrane_inclined.rs`）

| # | 基准 | 实测 | 容差 | 结论 |
|---|---|---|---|---|
| 1 | 倾斜纯板（法向 `(1,1,1)/√3`，4×4，简支）中心法向挠度 vs 水平参照 | `-2.719158803e-4 m`，两者相同，相对 **0**（smoke 10×10 相对 3.53e-13） | 1e-9 | ✅ |
| 2 | 倾斜纯板中心面内位移（局部基下自动约束） | `1.6e-19`（相对挠度 <1e-12） | 1e-12 | ✅ |
| 3 | 倾斜纯板模态 6 阶频率 vs 水平参照；振型已旋回全局 | `f1 = 9.269478794 Hz`（两者相同，<1e-8） | 1e-8 | ✅ |
| 4 | 倾斜纯膜面内位移 vs 水平参照（逐结点局部坐标） | `max|Δ| = 1.016e-20`（scale 4.365e-6） | 1e-9 | ✅ |
| 5 | `auto_constrained` / `auto_local_axes` 数量 | 板 3N / 膜 4N；每个倾斜结点 1 条自动基（e3 = 法向） | 精确 | ✅ |
| 6 | 用户 `setNodeAxes` + 纯板 | `NOT_IMPLEMENTED`（不静默覆盖） | 错误码 | ✅ |
| 7 | 同结点两个不同法向的纯板 | `INVALID_MODEL`，点名节点 1 + 单元 1/2 + 两个法向 | 错误码 | ✅ |
| 8 | 被抑制方向上的**全局**荷载（沿面内 `e1` 的 100 N） | `INVALID_MODEL`（消息注明"自动局部基下的方向"） | 错误码 | ✅ |
| 9 | 翘曲面 | `INCLINED_SURFACE_NOT_SUPPORTED`（不是平面四边形） | 错误码 | ✅ |
| 10 | 轴对齐模型 | `auto_local_axes` 为空、装配路径与 P4.1 逐位相同（§7.4） | — | ✅ |

### 7.2 共旋板 / 膜（`tests/plate_membrane_corotational.rs`）

| # | 基准 | 实测 | 容差 | 结论 |
|---|---|---|---|---|
| 11 | 刚体转动零内力（板/膜 × 4 个任意轴/角，含 **143°**） | `max|f| ≤ 1e-9·‖K‖·|u|`（`BᵀKd`，`d = 0`） | 1e-9 相对 | ✅ |
| 12 | 悬臂板条大挠度：线性 vs 共旋（L=10，t=0.2，q=2e5） | 4 段：`-1.830854 → -1.942270`（+6.09%）；8 段：`-1.849801 → -1.965699`（+6.27%）；16 段：`-1.859093 → -1.976929`（+6.34%） | >2% 差异 | ✅ |
| 13 | 大挠度网格收敛 | `|w8−w4| = 2.343e-2` → `|w16−w8| = 1.123e-2`（比值 **2.09**，单调收敛） | 单调 | ✅ |
| 14 | 倾斜 `(1,1,1)/√3` 与 **竖直**（+X）共旋悬臂 vs 水平参照（局部法向挠度） | 均为 `-1.965699e0 m`，与水平参照相同（<1e-7）；tip 面内位移 <1e-6·w | 1e-7 | ✅ |
| 15 | 纯膜面内拉伸 2%（8 段）：σ vs `E·ε` | `4.015123e9 Pa` vs `4.000000e9 Pa`，相对 **3.78e-3** | 2% | ✅ |
| 16 | 弧长法（共旋纯板，`psi=0.2`） | 9 个路径点，最终 `λ = 6.1213`，位移为全局分量 | 收敛 | ✅ |
| 17 | 门禁：共旋板/膜 模态/屈曲/P-Δ/时程/施工阶段 | 全部 `NOT_IMPLEMENTED`，消息点名共旋 | 错误码 | ✅ |
| 18 | 线性 `plate4` 仍在非线性路径拒绝 | `NOT_IMPLEMENTED`（消息点名"线性"） | 错误码 | ✅ |

### 7.3 温度边界（`tests/plate_membrane_temperature.rs`）

| # | 基准 | 实测 | 容差 | 结论 |
|---|---|---|---|---|
| 19 | 纯膜均匀升温 `Δt=30K` 全约束（2×2 patch） | `σ = -1.028571e8 Pa = -EαΔt/(1−ν)`，相对 **1.45e-16** | 1e-9 | ✅ |
| 20 | 纯膜温度梯度 `ΔT_g` / 纯板均匀升温 `Δt` | `INVALID_MODEL`，点名单元与"梯度/均匀" | 错误码 | ✅ |
| 21 | 面内非均匀温度（结点温度场，板/膜/shell4） | `NOT_IMPLEMENTED`，消息点名"面内非均匀" | 错误码 | ✅ |
| 22 | 共旋板/膜温度 | `NOT_IMPLEMENTED`（消息点名共旋） | 错误码 | ✅ |
| 23 | shell4 不受影响：无温度等效荷载精确 0；Δt/ΔT_g 分别产生面内/弯曲荷载；shell3 无温度入口 | 全部通过 | — | ✅ |

### 7.4 旧模型逐位不变（两道探针）

1. **内核级**：基线 worktree（`fa708b0`）与本分支分别运行同一探针（轴对齐纯板
   水平/竖直静力、倾斜 `shell4`+桁架混合静力、纯膜静力、纯板模态的频率/特征值/全部
   振型），输出 **1818 行 `to_bits`**，`cmp` **逐字节相同**。探针为临时文件，不提交。
2. **wasm 级**：基线 `fa708b0` 的 nodejs 包与本分支包分别跑同一模型，对位移/反力/
   `autoConstrained`/频率/特征值的 IEEE-754 位模式做 FNV-1a 哈希，10 组哈希**全部相同**；
   哈希已作为 `BASELINE_BITS` **冻结进** `scripts/smoke-plate-membrane.mjs`（§8），
   后续任何改动破坏旧模型数值都会在 node 冒烟里立刻失败。

### 7.5 P4.1 基准回归

`tests/plate_membrane.rs` 22 条全部通过，数值与 P4.1 文档一致（简支方板中心
`−2.779344184e-4 m` 0.30%、一阶频率 `9.516540 Hz` 0.84%、板/膜 patch 1e-13、
网格收敛 2.19 阶、纯板/纯膜 vs 完整壳 0）。**基准 14 已按 P4.2 修订**：倾斜平面
由"拒绝"改为"支持"，翘曲面仍拒绝。

## 8. 复现命令

```bash
# 内核
cd /home/zhuoju36/software-automation/fem-wt/p42
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$PWD/target
cargo test --workspace
cargo clippy -p fem-core --no-deps -- -D warnings   # 基线 87 条既有告警，新增代码 0 条
rustfmt --edition 2021 <改动的文件>                  # 只格式化改动文件

# wasm：node target（冒烟脚本）
cd crates/fem-wasm
wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
cd ../..
node scripts/smoke-plate-membrane.mjs               # 39 条断言（含旧模型逐位冻结哈希）
```

2026-11-27 实测：`cargo test --workspace` **620 passed / 0 failed / 2 ignored**
（P4.1 基线 600）；`cargo clippy -p fem-core --no-deps -- -D warnings` 报 **87** 条，
与基线 `fa708b0` 的 87 条**逐条同签名**（新增代码 0 条；`fem-wasm` 12 → 11 条，
`fem-linalg`/`fem-cli` 0 条）。wasm（nodejs/`--no-opt`）**1,261,613 B**，
基线 1,217,583 B（**+3.62%**）。

## 9. 遗留 / 未做（触发条件写清）

| 项 | 状态 | 触发条件（什么情况下必须做） |
|---|---|---|
| **三角板/膜**（`plate3` / `membrane3`） | 未实现 | 建模层需要自动/非结构化三角形网格（自由划分、复杂边界）时必须做：可复用 P4.2 的自动结点局部基与零刚度自动约束；三角板需另选 DKT/MITC3 局部刚度 |
| **屈曲 / P-Δ**（纯板/纯膜/共旋板膜） | 显式 `NOT_IMPLEMENTED` | 需要**面内预应力 + 特征值屈曲**时：纯板没有膜内力、纯膜没有横向位移，`K_g` 物理为 0；共旋版的几何刚度已含在一致切线里，屈曲请用增量加载 `solveNonlinear`。要做线性屈曲需先让纯板带膜刚度（用 `shell4`） |
| **时程 / 动力**（共旋板/膜） | 显式 `NOT_IMPLEMENTED` | 需要板/膜的地震时程或动力稳定时：共旋版没有与 Newmark 配套的质量/阻尼语义（小变形动力请用线性 `plate4`/`membrane4` 的模态；大变形动力归后续阶段） |
| **施工阶段**（共旋板/膜） | 显式 `NOT_IMPLEMENTED` | 需要分阶段安装/拆除板膜时：共旋版没有"安装构形 `u_act`"语义 |
| **随动压力**（follower pressure） | 未实现 | 需要压力始终垂直于**变形后**曲面（气动/流固、大转动薄壁）时：当前压力是死荷载（按参考构形）；实现需在共旋层把压力方向随 `R_c` 旋转 |
| **面内非均匀温度场** | 显式 `NOT_IMPLEMENTED` | 需要日照温差/局部热源引起的面内温度梯度时：需结点温度场 + 热单元/热-力耦合；纯膜即使有温度场也没有弯曲自由度承载热曲率 |
| **纯膜大转动** | 限制（见 §5.3-4） | 膜发生大转动（> 数十度）时：纯膜的转动自由度无物理刚度、被自动约束固定；改用 `shell4_corotational` |
| **转动惯量 / 一致质量** | 未做 | 需要板/膜弯曲主导的高阶模态或显式动力学时：当前只有平动集中质量 |
| **bio 接入**（IR 类型、派生、适配） | 下一任务 | 上层建模平台解锁 `plate4`/`membrane4`/共旋版本时 |
