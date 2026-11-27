# P4.1 / P4.2 纯板 · 纯膜 · 共旋板膜内核

- **状态**：P4.1 已实现（ADR-0029）；**P4.2 已实现**（倾斜面方向约束 + 共旋板/膜 + 温度边界）；
  **P4.2b 已实现**（三角板/膜 + 共旋三角板/膜）
- **日期**：P4.1 2026-11-26；P4.2 2026-11-27；P4.2b 2026-11-27
- **基线**：femrs `main@3ef019d`（P4.2 交付点）；分支 `feat-p42b-tri`（worktree `fem-wt/p42b`）
- **范围**：内核单元 + 方向约束 + 零刚度自动约束 + 几何非线性接入 + wasm 导出 +
  单元级/模型级基准。**不接 bio**（IR/派生/适配是下一任务）。P4.2b 已补齐三角板/膜与
  共旋三角板/膜；**三角单元的屈曲/P-Δ/时程/施工阶段、随动压力、面内非均匀温度、
  结点实体化后的中间结点引用仍未做**（触发条件见 §9）。

## 1. 交付内容

| 层 | P4.1 | P4.2 | P4.2b（本阶段） |
|---|---|---|---|
| 内核单元 | `Shell4` 抽象 `ShellBehavior::{Shell, Plate, Membrane}`；`Plate4` / `Membrane4` | `Shell4Corotational` 增加 `behavior`；新增 `Plate4Corotational` / `Membrane4Corotational` 薄类型 | `Shell3` 抽象 `Shell3Behavior::{Shell, Plate, Membrane}`；`Plate3` / `Membrane3`；`Shell3Corotational` + `Plate3Corotational` / `Membrane3Corotational` |
| 刚度 | 被抑制项**完全不参与积分**（精确 0）：`K_shell = K_membrane + K_plate + K_drill` | 共旋层复用同一套局部刚度（只换行为构成），线性路径不变 | 三角：CST 膜（1 点）+ DKT 弯曲（3 点）；纯板/纯膜同样精确 0；`shell3` 默认行为逐位不变 |
| 面朝向 | 仅轴对齐平面 | **任意平面**：内核为倾斜结点自动生成局部基；同结点不同法向 → `INVALID_MODEL` | 三角同 P4.2（三角形恒平面，无翘曲；零面积显式拒绝） |
| 自动约束 | 零对角自动约束（按全局分量） | 倾斜面在**局部基**下判定；非线性/弧长路径同样判定（`nonlinear_auto_constrained`） | 纯三角板 3/结点、纯三角膜 4/结点；共旋切线在参考系下清零被抑制分量的行/列（差分噪声） |
| 分析路径 | 线性静力 + 模态 | 共旋版本接入**非线性静力 + 弧长法**；其余路径显式拒绝（§5.3） | 三角同 P4.2：线性版静力+模态，共旋版非线性+弧长 |
| 温度 | 板：梯度；膜：均匀升温 | 纯膜梯度 / 面内非均匀温度显式拒绝；共旋版温度显式 `NOT_IMPLEMENTED` | 三角同 P4.1/P4.2 规则；`shell3` 仍无温度入口 |
| wasm | `addPlate4` / `addMembrane4`；`autoConstrained` | `addPlate4Corotational` / `addMembrane4Corotational`；`autoLocalAxisNodes` / `autoLocalAxes` | `addPlate3` / `addMembrane3` / `addPlate3Corotational` / `addMembrane3Corotational` |
| 基准 | `tests/plate_membrane.rs`（22 条）+ `scripts/smoke-plate-membrane.mjs` | `tests/plate_membrane_inclined.rs`（8）+ `tests/plate_membrane_corotational.rs`（7）+ `tests/plate_membrane_temperature.rs`（5）；同一 node 冒烟脚本扩到 39 条断言 | `tests/plate_membrane_tri.rs`（17）+ `tests/plate_membrane_tri_corotational.rs`（6）+ `tests/plate_membrane_tri_legacy_bits.rs`（1，7 组位模式哈希）；`scripts/smoke-plate3-membrane3.mjs` |

## 2. 单元与 API

### 2.1 Rust

```rust
use fem_core::element::plate_membrane::{Plate3, Membrane3, Plate4, Membrane4};
use fem_core::element::plate_membrane_corotational::{
    Plate3Corotational, Membrane3Corotational, Plate4Corotational, Membrane4Corotational,
};
use fem_core::element::shell3::{Shell3, Shell3Behavior};
use fem_core::element::shell4::{Shell4, ShellBehavior};

// 纯板（线性）：只有弯 + 剪；局部 u/v/θz 精确 0
let p = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.2).with_pressure(-1000.0);

// 纯膜（线性）：只有膜；局部 w/θx/θy/θz 精确 0
let m = Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(1000.0, 0.0);

// 共旋纯板 / 纯膜（几何非线性；接入 solve_static_nonlinear / solve_arc_length）
let pc = Plate4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.2).with_pressure(-1000.0);
let mc = Membrane4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);

// P4.2b 三角板 / 三角膜（DKT 弯曲 / CST 面内，复用 shell3 局部刚度积木）
let p3 = Plate3::new(1, [1, 2, 3], 200e9, 0.3, 0.2).with_pressure(-1000.0);
let m3 = Membrane3::new(2, [1, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(1000.0, 0.0);
let p3c = Plate3Corotational::new(3, [1, 2, 3], 200e9, 0.3, 0.2).with_pressure(-1000.0);
let m3c = Membrane3Corotational::new(4, [1, 3, 4], 200e9, 0.3, 0.1);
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

// P4.2b 三角板/膜（任意三角形网格；同样的自动局部基与门禁）
m.addPlate3(5, tri3, E, nu, t, 0, -q);              // 3 节点，只 DKT 弯曲
m.addMembrane3(6, tri3b, E, nu, t, 0);              // 3 节点，只 CST 面内
m.setShellMembraneLoad(6, q1, q2);
m.addPlate3Corotational(7, tri3, E, nu, t, 0, -q);  // solveNonlinear / solveArcLength
m.addMembrane3Corotational(8, tri3b, E, nu, t, 0);

const r = m.solveStatic();
r.autoConstrained;      // Uint32Array：隐式固定的全局自由度
r.autoLocalAxisNodes;   // Uint32Array：自动局部基的结点号（倾斜面；轴对齐为空）
r.autoLocalAxes;        // Float64Array：每结点 9 个（行主序 e1/e2/e3）
const mr = m.solveModal(10);   // mr 同样有 autoConstrained / autoLocalAxisNodes / autoLocalAxes
```

`pkg` 由 `wasm-pack` 生成（仓库 `.gitignore` 忽略），复现见 §8。

## 2.3 三角板 / 三角膜（P4.2b）

### 2.3.1 为什么是"复用 shell3 的积木"

`Plate3` / `Membrane3` 与 P4.1 的 `Plate4` / `Membrane4` 完全同构：**不复制**
局部刚度、局部系、质量与荷载实现，只在 `Shell3` 上加一个
`Shell3Behavior::{Shell, Plate, Membrane}` 开关：

```text
Shell3 局部刚度（18×18）
├─ 膜    CST 常应变三角（局部 u,v，1 点积分）        —— K = t·A·Bmᵀ·D·Bm
├─ 弯曲  DKT 离散 Kirchhoff 三角（局部 w,θx,θy，3 点积分，Batoz 1980）
└─ 钻孔  θz 人工小量（drilling_factor × 最大对角元，仅完整三角壳）
```

* `Shell`（缺省）= 三项全做，与 P4.2b 之前**逐位一致**（`to_bits` 测试）；
* `Plate` = 只做 DKT 弯曲；CST 膜块与钻孔**完全不参与积分**（精确 0）；
* `Membrane` = 只做 CST 膜；DKT 弯曲与钻孔**完全不参与积分**（精确 0）。

公式来源：CST 与 DKT 都是 [`shell3.rs`](../crates/fem-core/src/element/shell3.rs)
的既有实现（DKT 形状函数逐项复现 Batoz 的 `Hx/Hy` 及偏导，与 OpenSees
`ShellDKGT` 的 `shapeBend` 同组公式）；P4.2b **没有**新写任何形状函数或积分点。

### 2.3.2 自由度与零刚度方向

每节点仍 6 自由度 `(u,v,w,θx,θy,θz)`（与 `shell3`/`plate4`/`membrane4` 一致，
可在同一模型里混用三角/四边形单元）：

| 行为 | 精确 0 的局部自由度 | 自动约束数量 |
|---|---|---|
| `Plate3` | `u, v`（面内平动）+ `θz`（绕法向转动） | 3/结点 |
| `Membrane3` | `w`（法向平动）+ `θx, θy, θz` | 4/结点 |

轴对齐面上这些方向精确落在全局分量上（P4.1 路径）；倾斜面上由 P4.2 的
**自动结点局部基**处理（分量号按局部基解释，`autoLocalAxes` 给出基）。
三角形恒为平面（三点确定一个平面），因此没有四边形"翘曲面拒绝"的对应情形；
**零面积/三点共线**显式报 `DEGENERATE_ELEMENT`（消息用行为名
`shell3/plate3/membrane3`）。

### 2.3.3 面荷载 / 温度

平面三角形上的一致节点力是闭式（`Σ_i N_i = 1`、`∫N_i dA = A/3`）：

| 荷载 | 纯三角板 | 纯三角膜 |
|---|---|---|
| 法向压力 `q3` | `f_i = (A/3)·q·e3`（只落在局部 `w`） | ❌ `INVALID_MODEL` |
| 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` | `f_i = (A/3)(q1 e1 + q2 e2)`（只落在局部 `u,v`） |
| 均匀升温 `Δt` | ❌ `INVALID_MODEL` | `f = t·A·Bmᵀ·D·(αΔt·[1,1,0])` |
| 温度梯度 `ΔT_g` | `f = Σ_qp Bbᵀ·M0·(A/3)`，`M0 = Db·(αΔT_g/t·[1,1,0])` | ❌ `INVALID_MODEL` |
| 面内非均匀温度 | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |

温度本构与 P4.1/P4.2 **同一规则**：纯板只接受沿板厚的梯度（自由曲率
`κ0 = αΔT_g/t`，`bending_moment` 返回机械弯矩 `Db(κ−κ0)`），纯膜只接受均匀
升温（`membrane_stress` 返回机械应力 `D(ε−αΔt)`）。`Shell` 行为**没有**
面荷载/温度入口（P6.2 的既有能力，本次未改动），非零分量显式
`NOT_IMPLEMENTED`（不静默忽略）。

### 2.3.4 共旋三角板 / 三角膜

`Shell3Corotational` 与 `Shell4Corotational` **共用**共旋框架的全部数学：
参考局部系（`frame_from_slice` 对 3/4 点泛化）、节点旋转**四元数平均**、
矩阵对数 `log_rot`、SO(3) 左 Jacobian 逆 `J_l⁻¹`、以及"`BᵀKB` 材料项 +
转动列前向差分补几何项"的一致切线策略；只有**结点数**（3 vs 4）与
**局部刚度**（DKT/CST vs MITC4）不同。`Plate3Corotational` /
`Membrane3Corotational` 是共旋层的**薄类型**（固定行为），与 P4.2 四边形版
同构：

| | 线性 `plate3`/`membrane3` | 共旋三角版本 |
|---|---|---|
| 线性静力 | ✅ | ✅（零构形切线 ≈ 线性版，实测 K 相对差 5.3e-14） |
| 非线性静力 / 弧长 | ❌ | ✅ |
| 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅，其余 ❌ | ❌（消息点名共旋） |
| 倾斜面方向约束 | ✅（自动结点局部基） | ✅（同一套） |
| 温度 | 板梯度 / 膜均匀 | ❌ `NOT_IMPLEMENTED` |

**一处必要的数值清理**：共旋纯板的局部 `θz` 在解析上零刚度，但一致切线的
转动列用前向差分（步长 `1e-7`），差分噪声被 `1/h` 放大到 `~1e-9·‖K‖`
（三角形 DKT 比四边形 MITC4 更明显），高于非线性路径零刚度自动约束的
相对容差 `1e-12`。`Shell3Corotational::tangent` 因此在**单元参考系下**
把被抑制局部分量的行/列精确置零再变回全局 —— 纯板/纯膜本来就没有这些
刚度，置零只是去掉差分噪声；完整共旋三角壳（无被抑制分量）完全跳过、
数值逐位不变。该清理不改变内力（`f_int = BᵀKd − f_equiv` 仍走精确梯度）。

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
[`Shell4Corotational`](../crates/fem-core/src/element/shell4_corotational.rs) 的**薄类型**；
P4.2b 的 `Plate3Corotational` / `Membrane3Corotational` 同理，是
[`Shell3Corotational`](../crates/fem-core/src/element/shell3_corotational.rs) 的薄类型
（后者与 `Shell4Corotational` 共用同一套参考系/四元数平均/矩阵对数助手，见 §2.3.4）：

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

**三角单元（P4.2b）的能力表**：

| 能力 | plate3 | membrane3 | plate3_corotational | membrane3_corotational |
|---|---|---|---|---|
| 局部刚度 | DKT 弯曲（3 点） | CST 面内（1 点） | 同 plate3（共旋层） | 同 membrane3（共旋层） |
| 法向压力 `q3` | ✅ `(A/3)q·e3` | ❌ `INVALID_MODEL` | ✅（死荷载） | ❌ `INVALID_MODEL` |
| 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` | ✅ `(A/3)(q1e1+q2e2)` | ❌ `INVALID_MODEL` | ✅（死荷载） |
| 均匀升温 `Δt` | ❌ `INVALID_MODEL` | ✅（全约束 `σ = −EαΔt/(1−ν)`） | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
| 温度梯度 `ΔT_g` | ✅（热曲率 patch 无应力） | ❌ `INVALID_MODEL` | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
| 倾斜面 | ✅（自动基） | ✅（自动基） | ✅（同一套基） | ✅（同一套基） |
| 分析路径 | 静力 + 模态 | 静力 + 模态 | 非线性 + 弧长 | 非线性 + 弧长 |
| 质量 | `ρtA/3` 集中 | 同 | 参考面积 | 参考面积 |
| 屈曲/P-Δ/时程/阶段 | ❌ | ❌ | ❌ | ❌ |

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

### 7.6 三角板 / 三角膜（P4.2b）

`tests/plate_membrane_tri.rs`（17 条）与 `tests/plate_membrane_tri_corotational.rs`（6 条）
实测（`--nocapture`）：

| # | 基准 | 实测 | 容差 | 结论 |
|---|---|---|---|---|
| 24 | 刚度分解 `K_shell3(drilling=0) = K_plate3 + K_membrane3` | 最大绝对差 = **0.0**（scale 2.755e10） | 1e-12 | ✅ |
| 25 | 纯板 `u/v/θz` 行/列、纯膜 `w/θx/θy/θz` 行/列 | **精确 0.0**（轴对齐三角形） | 精确 | ✅ |
| 26 | DKT patch 常曲率（4 三角形 / 3 积分点） | 相对误差 6.21e-15 | 1e-10 | ✅ |
| 27 | CST patch 常应变（倾斜三角形，含剪应变） | 相对误差 3.99e-16 | 1e-10 | ✅ |
| 28 | 刚体转动零内力（板 K·u / 膜 f=K·u，φ=1e-4） | 相对 2.16e-16 | 1e-12 | ✅ |
| 29 | 简支方板中心挠度 vs `0.00406qL⁴/D`（n=2/4/8/16） | 误差 17.66% / 3.95% / 0.90% / 0.18%；误差比 4→8 = 4.38、8→16 = 5.02（O(h²)） | 25%（n=2）/15% + 比值 3–5.5 | ✅ |
| 30 | **对称性**：半模型（对称面 `u=θy=0`，镜像对角线网格）vs 全模型中心挠度 | 相对 1e-10 | 1e-10 | ✅ |
| 31 | 悬臂板条端部挠度 vs 梁理论 `qL³/(3EI)`（20×2） | `-3.173251e-1` vs `-3.200000e-1`，误差 0.84% | 1% | ✅ |
| 32 | 三角膜单轴拉伸位移场 `u=εx, v=−νεy` | 相对 5.4e-20；σxx = Eε = 1.0e7（相对 0） | 1e-12 | ✅ |
| 33 | 三角膜纯剪 `τ = Gγ` | `7.692307692e6` = Gγ（相对 0） | 1e-12 | ✅ |
| 34 | 三角膜均匀升温全约束 `σ = −EαΔt/(1−ν)` | `-1.028571429e8` 精确；等效荷载自平衡 | 1e-10 | ✅ |
| 35 | 三角板温度梯度**无应力 patch**（常曲率场边界指定、内部解出） | w/θ 相对 <1e-10；弯矩 2.06e-15 | 1e-9 | ✅ |
| 36 | 倾斜 `(1,1,1)/√3` 三角板静力/模态 vs 水平参照 | 逐结点位移 `Rᵀ` 映射相对 2.12e-15；f1 = 9.318220229 Hz，频率相对 1.53e-15 | 1e-9/1e-8 | ✅ |
| 37 | 倾斜三角膜静力 vs 水平参照 | 逐结点位移相对 1.26e-14；auto = 4×结点 | 1e-9 | ✅ |
| 38 | 压力 `q·A/3`、膜牵引 `(A/3)(q1,q2)` | 相对 1e-15；合力 = q·A | 1e-15 | ✅ |
| 39 | 共旋三角板大角度刚体转动零内力（板/膜 × 4 轴/角，含 143°） | `max|f| ≤ 1e-9·‖K‖·|u|` | 1e-9 相对 | ✅ |
| 40 | 共旋三角板悬臂大挠度（压力 q=2e5，nx=8）linear `−1.842962` → corot `−1.942997` | +5.43% | >2% | ✅ |
| 41 | 共旋三角板网格收敛（集中力 P=2e5，4/8/16 段）`−4.853035e-1 → −4.931662e-1 → −4.970108e-1` | `|w8−w4|=7.86e-3 → |w16−w8|=3.85e-3`（单调） | `d816<0.75·d48` | ✅ |
| 42 | 倾斜/竖直共旋三角板 vs 水平参照（局部法向挠度） | 相对 8.5e-11 | 1e-7 | ✅ |
| 43 | 共旋三角膜面内 2% 拉伸 `σ = Eε` | `4.023552e9` vs `4.0e9`（0.59%） | 2% | ✅ |
| 44 | 共旋三角板弧长法（psi=0.2） | 9 个路径点，最终 λ = 6.9897 | 收敛 | ✅ |
| 45 | 共旋三角板门禁（模态/屈曲/P-Δ/时程/阶段）+ 温度 | 全部 `NOT_IMPLEMENTED`/点名共旋 | 错误码 | ✅ |
| 46 | 共旋三角板零构形切线 vs 线性 plate3 | K 相对 5.3e-14；f_eq 逐位相同 | 1e-6 | ✅ |

## 8. 复现命令

```bash
# 内核
cd /home/zhuoju36/software-automation/fem-wt/p42b
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$PWD/target
cargo test --workspace
cargo clippy --workspace --no-deps -- -D warnings    # 既有告警条数与基线逐条同签名；新增代码 0 条
rustfmt --edition 2021 <改动的文件>                   # 只格式化改动文件

# wasm：node target（冒烟脚本）
cd crates/fem-wasm
wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
cd ../..
node scripts/smoke-plate3-membrane3.mjs             # P4.2b：三角板/膜 + 旧模型逐位冻结哈希
node scripts/smoke-plate3-membrane3.mjs --legacy-only  # 只跑旧模型位模式（可在基线包上复现）
node scripts/smoke-plate-membrane.mjs               # P4.2：四边形板/膜回归（39 条）
```

2026-11-27 实测（`feat-p42b-tri`）：`cargo test --workspace` **645 passed / 0 failed /
2 ignored**（P4.2 基线 620）；wasm（nodejs/`--no-opt`）**1,306,303 B**，
基线 `3ef019d` 1,261,613 B（**+3.54%**）。

旧模型逐位探针的复现（内核级 + wasm 级）：

```bash
# 1) 内核级：基线 3ef019d 的导出树里跑同一个测试文件
git archive 3ef019d | tar -x -C /tmp/femrs-baseline
cp crates/fem-core/tests/plate_membrane_tri_legacy_bits.rs /tmp/femrs-baseline/crates/fem-core/tests/
cd /tmp/femrs-baseline && CARGO_TARGET_DIR=$PWD/target cargo test -p fem-core \
  --test plate_membrane_tri_legacy_bits
# 2) wasm 级：基线包里跑 --legacy-only，冻结的 10 组哈希应全部 ok
cd /tmp/femrs-baseline/crates/fem-wasm && wasm-pack build --target nodejs --release \
  --no-opt --out-dir pkg --out-name femrs
cd /tmp/femrs-baseline && node scripts/smoke-plate3-membrane3.mjs --legacy-only
```

2026-11-27 实测：`cargo test --workspace` **620 passed / 0 failed / 2 ignored**
（P4.1 基线 600）；`cargo clippy -p fem-core --no-deps -- -D warnings` 报 **87** 条，
与基线 `fa708b0` 的 87 条**逐条同签名**（新增代码 0 条；`fem-wasm` 12 → 11 条，
`fem-linalg`/`fem-cli` 0 条）。wasm（nodejs/`--no-opt`）**1,261,613 B**，
基线 1,217,583 B（**+3.62%**）。

## 9. 遗留 / 未做（触发条件写清）

| 项 | 状态 | 触发条件（什么情况下必须做） |
|---|---|---|
| **三角板/膜**（`plate3` / `membrane3` / 共旋版） | ✅ **P4.2b 已实现**（§2.3 / §7.6） | 建模层需要自动/非结构化三角形网格时直接可用；能力边界与四边形版一致（不含屈曲/时程/阶段） |
| **三角单元的屈曲 / P-Δ / 时程 / 施工阶段** | 显式 `NOT_IMPLEMENTED` | 需要预应力屈曲/二阶/动力/分阶段安装时：纯三角板无膜内力（`K_g` 物理为 0）、纯三角膜无横向位移；共旋三角板/膜的几何刚度已含在一致切线里，请用增量加载 `solveNonlinear`；时程/阶段需补 Newmark 一致质量与安装构形语义 |
| **结点实体化后的中间结点引用** | 未做 | DKT 的 3 个边中点转角（`θx_k/θy_k`）由 Kirchhoff 条件**静力凝聚**在单元内部，不是模型结点。若建模层要把中点实体化为结点（用于连接/输出/局部加密），需要重新定义形函数插值与自由度映射；当前 DKT 结果恢复只给 3 个角点与 3/1 个积分点采样 |
| **屈曲 / P-Δ**（纯板/纯膜/共旋板膜） | 显式 `NOT_IMPLEMENTED` | 需要**面内预应力 + 特征值屈曲**时：纯板没有膜内力、纯膜没有横向位移，`K_g` 物理为 0；共旋版的几何刚度已含在一致切线里，屈曲请用增量加载 `solveNonlinear`。要做线性屈曲需先让纯板带膜刚度（用 `shell4`） |
| **时程 / 动力**（共旋板/膜） | 显式 `NOT_IMPLEMENTED` | 需要板/膜的地震时程或动力稳定时：共旋版没有与 Newmark 配套的质量/阻尼语义（小变形动力请用线性 `plate4`/`membrane4` 的模态；大变形动力归后续阶段） |
| **施工阶段**（共旋板/膜） | 显式 `NOT_IMPLEMENTED` | 需要分阶段安装/拆除板膜时：共旋版没有"安装构形 `u_act`"语义 |
| **随动压力**（follower pressure） | 未实现 | 需要压力始终垂直于**变形后**曲面（气动/流固、大转动薄壁）时：当前压力是死荷载（按参考构形）；实现需在共旋层把压力方向随 `R_c` 旋转 |
| **面内非均匀温度场** | 显式 `NOT_IMPLEMENTED` | 需要日照温差/局部热源引起的面内温度梯度时：需结点温度场 + 热单元/热-力耦合；纯膜即使有温度场也没有弯曲自由度承载热曲率 |
| **纯膜大转动** | 限制（见 §5.3-4） | 膜发生大转动（> 数十度）时：纯膜的转动自由度无物理刚度、被自动约束固定；改用 `shell4_corotational` |
| **转动惯量 / 一致质量** | 未做 | 需要板/膜弯曲主导的高阶模态或显式动力学时：当前只有平动集中质量 |
| **bio 接入**（IR 类型、派生、适配） | 下一任务 | 上层建模平台解锁 `plate4`/`membrane4`/共旋版本时 |

## 附录 A（ADR-0029 补充）：三角板 / 膜单元（P4.2b 裁决）

> 本仓库没有独立的 ADR 文件（ADR 编号属于上层建模平台仓库）；P4.1/P4.2 的
> 裁决记录在本文 §1–§9，本附录是 **ADR-0029 的三角单元补充**。

### A.1 三角单元不新建"积木"，只加行为开关

**裁决**：`plate3` / `membrane3` 不复制 CST/DKT 公式，而是给 `Shell3` 加
`Shell3Behavior::{Shell, Plate, Membrane}`；被抑制项完全不参与积分（精确 0），
与 P4.1 在 `Shell4` 上的做法**同构**。

**理由**：局部系、CST/DKT 公式、质量、自重、面积/体积只维护一份；行为差异
只体现在"哪些 B 矩阵参与积分"。`shell3` 的缺省 `Shell` 行为严格逐位不变
（`tests/plate_membrane_tri_legacy_bits.rs` 的 FNV 哈希冻结）。

### A.2 公式来源：CST + DKT（不引入 MITC3）

**裁决**：三角板用 **DKT**（Batoz–Bathe–Ho 1980，离散 Kirchhoff，3 点积分），
三角膜用 **CST**（常应变，1 点积分）。两者都是 `shell3` 的既有实现，P4.2b
没有新增形状函数/积分点。

**理由**：DKT 无横向剪切 ⇒ 薄板极限不锁死；厚板（跨厚比 < 10）偏刚是已知
取舍（与 `shell3` 一致，ADR-0025 已记录）。MITC3 需要边中点剪应变采样与
额外的稳定化，收益在 `t/L > 1/10` 的厚板；本阶段不做，触发条件：建模层出现
厚三角板（例如 `t/L > 0.1` 的实体化薄壁）且需要与 MITC4 对拍。

### A.3 零刚度方向与自动约束（同一套 P4.2 机制）

**裁决**：

* 纯三角板：局部 `u, v, θz` 无刚度；纯三角膜：局部 `w, θx, θy, θz` 无刚度。
  轴对齐面返回**全局**分量号（P4.1 路径，`diag == 0` 精确判定）；倾斜面返回
  **结点自动局部基**分量号（P4.2 路径，相对 `1e-12` 判定）。
* 三角形恒为平面（三点确定平面）⇒ **没有**四边形"翘曲面拒绝"的对应情形；
  零面积/三点共线在 `local_frame` 显式 `DEGENERATE_ELEMENT`。
* **共旋版本的差分噪声清理**：共旋三角板的局部 `θz` 在解析上零刚度，但一致
  切线的转动列用前向差分（`1e-7`），噪声被 `1/h` 放大到 `~1e-9·‖K‖`（DKT
  比 MITC4 明显），高于非线性自动约束的 `1e-12` 相对容差。因此
  `Shell3Corotational::tangent` 在**单元参考系**下把被抑制局部分量的行/列
  精确置零再变回全局。只作用于纯板/纯膜（完整共旋三角壳跳过），不改内力
  （内力仍由 `BᵀKd` 精确梯度给出）；被抑制方向随后被自动约束固定，故不影响
  物理结果，只让"零刚度判定"与线性版同口径。

### A.4 面编号 / 节点顺序 / 符号

三角形没有实体单元那种"面编号"（1..6/1..4）概念。三角板/膜的朝向完全由
**节点顺序**决定（与 `shell3`/`shell4` 同一约定）：

```text
e1 = normalize(p2 − p1)              （局部 1→2 边）
e3 = normalize((p2 − p1) × (p3 − p1))（1→2→3 右手定则 = 局部法向 +n）
e2 = e3 × e1
```

| 编号 | 含义 | 与荷载的关系 |
|---|---|---|
| 正面（+n） | 节点 1→2→3 右手定则指向的一侧 | `pressure > 0` 沿 +n；`pressure < 0` 向 −n 压 |
| 反面（−n） | 另一侧 | 局部 `q3 < 0` |
| 局部 `e1/e2` | 面内两个正交方向（`e1` 沿 1→2 边） | 膜牵引 `q1/q2` 沿 `e1/e2` 正向 |
| 积分点 | 弯曲 3 点（`(1/6,1/6,2/3)` 及轮换）；膜 1 点 | `bending_moment` 返回 3 个采样；`membrane_stress` 1 个 |

翻转节点顺序（1↔2）会翻转法向：压力符号与弯矩符号随之翻转 —— 这是**有向**
板/膜的正确行为，不是缺陷；建模层应保证网格朝向一致。

### A.5 荷载 / 温度分量裁决（与 P4.1/P4.2 同口径）

三角纯板只接受 `q3`（压力）与 `ΔT_g`（梯度）；三角纯膜只接受 `q1/q2`（面内
牵引）与 `Δt`（均匀升温）。非法分量在 `add_element`（`validate_model`）或
装配前显式 `INVALID_MODEL`，不静默忽略。`shell3` 保持 P6.2 的既有能力：
**没有**面荷载/温度入口（非零分量显式 `NOT_IMPLEMENTED`）。

### A.6 分析路径门禁

| 路径 | 线性 `plate3`/`membrane3` | 共旋三角版 |
|---|---|---|
| 线性静力 / 模态 | ✅ | 静力 ✅（零构形切线），模态 ❌ |
| 非线性静力 / 弧长 | ❌（点名"线性"） | ✅ |
| 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | ❌（消息点名共旋） |
| 温度 | 板梯度 / 膜均匀 | ❌ `NOT_IMPLEMENTED` |

### A.7 逐位兼容承诺（可复现）

* 内核级：`tests/plate_membrane_tri_legacy_bits.rs` 冻结 **7 组** FNV-1a 64 位
  哈希（shell3 静力、plate4、membrane4、倾斜 plate4 静力/模态、shell3 单刚、
  shell4_corotational 单刚切线），与基线 `3ef019d` 逐位相同；
* wasm 级：`scripts/smoke-plate3-membrane3.mjs --legacy-only` 冻结 **10 组**
  FNV-1a 32 位哈希（shell3/plate4/membrane4/倾斜自动基静力+模态），在基线
  wasm 包上复现相同值；
* `shell3` 的 `Shell` 行为缺省路径与引入 `Shell3Behavior` 前逐位一致
  （单测 `to_bits` + 上面的哈希）。

### A.8 未做项（触发条件）

| 项 | 触发条件 |
|---|---|
| 三角屈曲 / P-Δ | 需要预应力特征值屈曲时：纯三角板 `K_g` 物理为 0，需先用 `shell3`（完整三角壳）提供膜内力；共旋版用增量加载替代 |
| 三角时程 / 施工阶段 / 随动压力 | 需要三角板/膜动力或分阶段安装/气动压力时；需先补一致质量、安装构形、压力随 `R_c` 旋转的语义 |
| 面内非均匀温度 | 日照温差/局部热源；需结点温度场 + 热单元/热-力耦合 |
| 结点实体化后的中间结点引用 | 建模层需要把 DKT 边中点转角变成模型结点（连接/输出/加密）时；当前中点转角静力凝聚在单元内部 |
| MITC3（厚三角板） | `t/L > 0.1` 的厚板且需要与 MITC4 对拍时 |

