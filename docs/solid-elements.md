# P5.2 / P5.2b 实体单元内核（几何 + 材料非线性 / 面压力 / 温度 / 刚接）

- **状态**：P5.2 已实现；**P5.2b（材料非线性 `hex8_j2` 接线）已实现**
- **日期**：P5.2 2026-11-27；P5.2b 2026-11-27
- **基线**：femrs `main@2bcfd0f`（P4.2b 三角板/膜已合并）；
  分支 `feat-p52b-j2`（worktree `fem-wt/p52b`）
- **范围**：P5.2 —— `hex8_tl`（总 Lagrangian）接入非线性静力 / 弧长法；实体
  **面压力**（`hex8` / `hex8_tl` / `tet4`）；实体**均匀温度**（`hex8` / `tet4`）；
  实体-框架**刚接** `addRigidLink`；六条分析路径门禁重排。
  **P5.2b** —— `hex8_j2`（小应变 J2 弹塑性）接入模型入口 / 分析路径 / wasm /
  `solidStresses`，**修正 J2 本构状态**（塑性应变张量），补单轴 / 循环 / 回滚 /
  悬臂塑性基准与旧模型位模式探针。
- **不在本轮**：`tet4` 材料非线性、**几何+材料耦合**（大变形弹塑性）、实体
  施工阶段 / 时程、损伤 / 混凝土本构、随动 / 混合硬化、`hex8_j2` 的面压力 /
  温度、`hex8_tl` 的应力恢复（第二 PK / 柯西）与温度、实体网格生成。

> **命名**：`P5.2` 是**实体单元内核深化**的任务编号；`ROADMAP §8` 的 `P5`
> 指材料非线性（`Plastic1D` / J2），两者不是同一件事。

## 1. 交付内容

| 层 | 内容 |
|---|---|
| 单元 | `hex8_tl` 接入非线性路径（`validate_model` ndf=3/6、转动分量语义、密度/自重/集中质量、面压力死荷载）；`hex8` / `tet4` 增加面压力与均匀温度；**修正 `hex8_tl` 的变分一致性缺陷**（见 §6） |
| wasm | `addHex8TL(id, nodes[8], e, nu, density)`、`setHex8FacePressure(id, face, q)`、`setTet4FacePressure(id, face, q)`、`setSolidTemperature(id, dtUniform, alpha)`、`addRigidLink(master, slave)` |
| 面压力 | `hex8` / `hex8_tl` 6 个面、`tet4` 4 个面；正 `q` 沿**外法向**；2×2 Gauss（`hex8` 双线性面）/ 常法向（`tet4` 三角形面）；退化面显式报错 |
| 温度 | 只**均匀升温**：自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`，等效结点荷载 `∫BᵀDε0 dV`；应力恢复扣掉 `ε0`；梯度显式拒绝 |
| 刚接 | `Model::add_rigid_link(master, slave)`：`u_slave = u_master` 的 6 个自由度（原子回滚、成环/已约束/低维显式报错）；wasm `addRigidLink` |
| 门禁 | 线性静力：`hex8`/`tet4`/`hex8_tl` ✅；非线性/弧长：**只有 `hex8_tl`**（线性实体拒绝并点名 `hex8_tl`）；模态：线性实体 ✅、`hex8_tl` ❌；屈曲/P-Δ/时程/施工阶段：任何实体 ❌ |
| 基准（P5.2） | `crates/fem-core/tests/solid_p52.rs`（18 条）+ `tests/geometric_tl.rs`（5 条，含 2 条变分一致性回归）+ wasm native 绑定冒烟 + `scripts/smoke-solid-p52.mjs` |
| 材料单元（P5.2b） | `Hex8J2` 接入装配/Newton：`is_material_solid` 标记、`suppressed_global_comps`（ndf=6 转动分量）、`validate_model`（ndf=3/6）、密度/自重/集中质量、**应力恢复**；`tangent` 先算 `D_ep·B` 再 `Bᵀ·db`（单次求解 16.5 s → 3.8 s，debug） |
| 材料状态（P5.2b） | `J2State` 增加**塑性应变张量**（Voigt 工程剪应变）；弹性预测 `σ_tr = D:(ε − εp)`；径向返回累积 `εp` 张量与标量 `εp` —— **修复**旧实现只存标量（总应变径向返回，卸载/反向应力不连续、完全不卸载） |
| 模型入口（P5.2b） | `Model::add_hex8_j2(id, nodes, E, ν, fy, H)` / `add_hex8_j2_with_density(..., ρ)`：材料参数早期校验（`INVALID_MODEL`）、ndf 校验 |
| wasm（P5.2b） | `addHex8J2(id, nodes, e, nu, fy, h?, density?)`；`solidStresses` 每个应力点新增 `equivalentPlasticStrain` / `plastic`（线弹性单元为 `null` / `false`） |
| 门禁（P5.2b） | 线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 / 影响线 → 显式 `NOT_IMPLEMENTED` 点名 `hex8_j2`；线性 `hex8` 拒绝非线性时消息**同时**点名 `hex8_tl`（几何）与 `hex8_j2`（材料）；`hex8_tl + hex8_j2` 混用显式拒绝 |
| 基准（P5.2b） | `crates/fem-core/tests/solid_p52b.rs`（10 条）+ wasm native `solid_p52b_bindings` + `scripts/smoke-solid-p52b.mjs`；旧模型位模式（内核 4 组 + wasm 4 组）对 `2bcfd0f` 逐位不变 |

## 2. 单元与结点顺序

### 2.1 `hex8` / `hex8_tl`

- **底面**：结点 `1-2-3-4` 自底面外法向看**逆时针**；
- **顶面**：结点 `5-6-7-8` 与底面同名结点沿厚度方向一一对应；
- 参数坐标：节点 `i` 依次为
  `(-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)`。

顺序写反会使 `|J| < 0`，装配/应力恢复显式报 `DEGENERATE_ELEMENT`。
`hex8_tl` 的参考构形与 `hex8` 完全相同（同一套结点顺序、同一套 `B_L`）。

### 2.2 `tet4`

- **基面**：`1-2-3` 自顶点 `4` 看**逆时针**（基面外法向背离顶点 4）；
- 顶点 `4` 与基面构成右手四面体（体积为正）。

**Jacobian 存法（与 `hex8`/`tri3`/`quad4` 同一转置约定）**：`Tet4::b_matrix` 的
`j` 按「行 = 参数方向 ξ/η/ζ、列 = 空间坐标 x/y/z」存放，`inv3` 返回的逆的第 `r`
行就是 `∂ξ_r/∂x_vec`，因此 `∇_x N = J^{-T}·∇_ξ N` 直接用 `inv` 的行即可。

> ⚠️ **P5.1 已修复的缺陷**：曾按标准 `J` 存放却按转置约定使用，只有轴对齐
> 四面体碰巧正确。回归测试：`tet4_skewed_patch_stress`、
> `tet4_rotated_geometry_matches_analytic_stress`。

### 2.3 面编号与面压力（P5.2）

**面编号从 1 开始**；每个面的结点顺序都满足「右手定则指向**外法向**」，因此
`q > 0` 恒为把该面向**外**推（拉为正的口径）。`n0..n7` 是**单元结点数组的
下标**（0 基），不是节点号：

```text
hex8 / hex8_tl（6 个面）
  面 1：ζ = −1  [n0, n3, n2, n1]   外法向 −ζ
  面 2：ζ = +1  [n4, n5, n6, n7]   外法向 +ζ
  面 3：η = −1  [n0, n1, n5, n4]   外法向 −η
  面 4：η = +1  [n3, n7, n6, n2]   外法向 +η
  面 5：ξ = −1  [n0, n4, n7, n3]   外法向 −ξ
  面 6：ξ = +1  [n1, n2, n6, n5]   外法向 +ξ

tet4（4 个面；面 i 的对顶点是结点 i）
  面 1：对 n0  [n1, n2, n3]   外法向背离 n0
  面 2：对 n1  [n0, n3, n2]
  面 3：对 n2  [n0, n1, n3]
  面 4：对 n3  [n0, n2, n1]
```

等效结点荷载：`f_i = ∫_face N_i·q·(外法向面积向量)`。

* `hex8` / `hex8_tl`：双线性面 + 2×2 Gauss（权重 1）。平面矩形面上
  `∫N_i dA = A/4`，因此**每结点 `q·A/4`、合力 `q·A`**；平面梯形面因 2×2 Gauss
  对每个变量 3 次以内精确，同样得到 `q·A/4`；翘曲面用真实面积向量（一致到几何精度）。
* `hex8_tl`：面积向量按**初始构形**计算 ⇒ **死荷载**（方向与大小不随变形改变），
  与 `Element::equivalent_nodal_loads` 的常数语义一致。
* `tet4`：平面三角形、常法向，`f_i = q·n/6`（`|n| = 2A`，即每结点 `q·A/3`）。

退化面（零面积：四点共线/重合、三角形共线）在**装配前**显式报
`DEGENERATE_ELEMENT`，点名单元与面号；`q = 0` 的面完全跳过（不报错、不做浮点运算）。

### 2.4 均匀温度（P5.2）

只支持**均匀升温** `Δt`：自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`（工程剪应变分量为 0），
等效结点荷载 `f = ∫ Bᵀ·D·ε0 dV`（与刚度同一套 Gauss 点与 `B`）。
应力恢复扣掉同一份 `ε0`：**自由膨胀 ⇒ 零应力**，受约束才有应力。

温度梯度对实体没有唯一的「方向 / 截面高度」定义，`setElementTemperature` 给
非零梯度时显式报 `INVALID_MODEL`（与 `plate4` 拒绝非零均匀升温同一约定）。

### 2.5 实体-框架共结点 = **铰接**（不是刚接）

实体结点没有转动自由度（`comps = [0,1,2]`）。在 `ndf = 6` 的混合模型里：

* 实体结点**没有**连接框架/壳时，转动分量 `[3,4,5]` 由
  `Element::suppressed_global_comps` 声明为无刚度，装配层按 P4.1 的
  「零对角 + 无荷载 → 隐式固定」处理，并列入 `autoConstrained`；
* 实体结点**连接**框架/壳时，后者提供转动刚度 ⇒ 不自动约束 ⇒ 实体与框架在该
  结点处**铰接**（实体不传递弯矩）。

**刚接**用 `addRigidLink`（或 `addMPC`），见 §5。

### 2.6 `hex8_j2`：J2 弹塑性实体（P5.2b）

结点顺序、形状函数与 Gauss 点**与 `hex8` 完全一致**（§2.1）。材料参数：

| 参数 | 含义 | 单位 |
|---|---|---|
| `e` | 弹性模量 `E` | Pa |
| `nu` | 泊松比 `ν`（−1 < ν < 0.5） | — |
| `fy` | **初始屈服应力**（von Mises，> 0） | Pa |
| `h` | **等向硬化模量** `H`（≥ 0；`0` = 理想塑性，`H/E` = 硬化比） | Pa |
| `density` | 质量密度（只影响自重 / 集中质量，`0` = 无质量） | kg/m³ |

屈服函数与硬化（各向同性**线性**硬化，`q` = von Mises、`εp` = 等效塑性应变）：

```text
σ_tr = D:(ε − εp)                    弹性预测（扣掉已存储的塑性应变张量）
q_tr = √(3/2 · s_tr:s_tr)
Δγ   = (q_tr − (fy + H·εp)) / (3G + H)
σ    = σ_tr − 2G·Δγ·n ,  n = (3/2)·s_tr/q_tr
εp   ← εp + Δγ·n                     张量（工程剪应变 = 2·Δγ·n_ij）
εp   ← εp + Δγ                       标量（硬化变量）
```

**状态协议**（由求解器驱动，见 §6.4）：`set_trial` 从**已提交**状态出发做返回
映射，只写试探缓存；`commit` 接受（载荷步收敛）；`revert` 丢弃（不收敛 /
弧长步被拒绝）；`reset` 清零（同一模型做多次独立分析前）。

⚠️ **P5.2b 修正的本构缺陷**：旧 `J2State` 只有标量 `εp`，弹性预测用
`σ_tr = D:ε`（**总**应变）—— 等价于假设塑性应变张量恒为零，只对"从零开始的
单调比例加载"成立。实测：单轴拉伸到 `ε = 5e-3` 后卸载到 `ε = 3e-3`，旧实现
给出的仍是 `q = fy + H·εp` 的**同号**应力（完全不卸载），循环加载无法使用。
现在 `σ_tr = D:(ε − εp_tensor)`，卸载是真正的弹性回退（切线 = `D`）、反向加载
从已存储的屈服面出发、对同一总应变**幂等**（应力恢复因此不再依赖"重放增量"）。

## 3. 接口

### 3.1 Rust

```rust
use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::model::Model;

let mut m = Model::new(3);
// ... add_node ...
m.add_element(Box::new(
    Hex8::new(1, [1,2,3,4,5,6,7,8], 200e9, 0.3).with_density(7850.0),
))?;
// P5.2：面压力（6 个面，正 = 外法向）与均匀温度
m.set_element_face_pressure(1, 6, 1.0e6)?;            // 面 6 = ξ=+1
m.set_element_temperature(1, 50.0, 0.0, 1.2e-5)?;     // Δt=50K, α=1.2e-5
let r = solve_linear(&m, &Loads::new())?;
let stresses = m.solid_stresses(&r.displacements)?;   // 已扣掉热应变

// 几何非线性实体（大位移 / 大转动 / 有限应变）
let mut nl = Model::new(3);
// ... add_node ...
nl.add_element(Box::new(Hex8TL::new(1, [1,2,3,4,5,6,7,8], 200e9, 0.3)))?;
nl.set_element_face_pressure(1, 2, 1.0e6)?;           // 初始构形上的死荷载
let r = fem_core::nonlinear::solve_static_nonlinear(&nl, &Loads::new(), &opts)?;

// 材料非线性实体（小应变 J2 弹塑性，P5.2b）：
//   弹性 E=200 GPa / ν=0.3、初始屈服 fy=235 MPa、等向硬化 H=2 GPa
let mut pl = Model::new(3);
// ... add_node ...
pl.add_hex8_j2(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 235e6, 2e9)?;   // 无质量
// 或：pl.add_hex8_j2_with_density(1, nodes, 200e9, 0.3, 235e6, 2e9, 7850.0)?;
pl.fix(1, &[0,1,2])?;                                 // 位移控制 + 指定位移
pl.prescribe(5, 2, -5.0e-3)?;
let r = fem_core::nonlinear::solve_static_nonlinear(&pl, &Loads::new(), &opts)?;
let stresses = pl.solid_stresses(&r.displacements)?;    // 已提交塑性状态的 σ + εp
let eps_p = stresses[0].points[0].equivalent_plastic_strain.unwrap();
```

`Element::is_solid()`（线性实体）/ `Element::is_geometric_solid()`（`hex8_tl`）/
`Element::is_material_solid()`（`hex8_j2`）供各分析入口门禁；`Element::set_face_pressure()`
与 `Element::set_temperature()` / `set_thermal_expansion()` 是单元级入口，
`Model::set_element_face_pressure()` / `set_element_temperature()` 是对应的模型级入口。

### 3.2 wasm

```js
const m = new FemModel(3);
m.addNode(1, 0, 0, 0);
// ...
// 几何非线性实体：大变形用 solveNonlinear / solveArcLength
m.addHex8TL(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 7850.0);
// 线性实体
m.addHex8(2, [1,2,3,4,5,6,7,8], 200e9, 0.3, 7850.0);
m.addTet4(3, [1,2,3,4], 200e9, 0.3, 0.0);

// 面压力：face 从 1 开始，正 q 沿外法向；重复调用覆盖该面
m.setHex8FacePressure(2, 6, 1.0e6);
m.setTet4FacePressure(3, 1, 2.0e5);

// 均匀温度（hex8 / tet4；hex8_tl 不支持）
m.setSolidTemperature(2, 50.0, 1.2e-5);

// 刚接：slave 的 6 个自由度 = master（只在静力线性路径）
m.addRigidLink(10, 11);

// P5.2b：材料非线性实体（J2 弹塑性）。h 省略 = 0（理想塑性），density 省略 = 0
m.addHex8J2(4, [1,2,3,4,5,6,7,8], 200e9, 0.3, 235e6, 2e9, 7850.0);
m.fixNode(1, [0,1,2]);
m.prescribeNode(5, 2, -5.0e-3);
const rn = m.solveNonlinear(5, 30, 1e-8);        // 非线性静力（含塑性状态机）
const s = m.solidStresses(rn.displacements);
// s[i] = { element, kind: "hex8_j2", points: [...], centroid: {...} }
// points[k] = { xi, eta, zeta, sigma, vonMises,
//               equivalentPlasticStrain, plastic }
```

`solidStresses(disp)` 的 `sigma` 是**机械应力**（已扣掉热应变）；`hex8_tl` 不在
`solidStresses` 范围内（见 §8）。`hex8_j2` 的 σ 来自**已提交塑性状态**的返回
映射（不是弹性预测），并给出 `equivalentPlasticStrain` / `plastic`；线弹性
`hex8` / `tet4` 的这两个字段是 `null` / `false`（口径统一，不静默给 0）。

**门禁（P5.2b）**：`hex8_j2` 只进 `solveNonlinear` / `solveNonlinearIncremental` /
`solveArcLength`；`solveStatic`（线性静力）、`solveModal`、`solveBuckling`、
`solvePDelta`、`solveTransient`、施工阶段、影响线/移动荷载一律
`NOT_IMPLEMENTED` 并点名 `hex8_j2`（见 §4、§11）。

## 4. 能力表

| 能力 | hex8 | tet4 | hex8_tl | **hex8_j2** | 说明 |
|---|---|---|---|---|---|
| 线性静力 `solveStatic` | ✅ | ✅ | ✅ | ❌ | `hex8_tl` 在零构形取切线，结果与 `hex8` 一致（< 1e-11）；`hex8_j2` **拒绝**（没有 Newton/塑性状态机，屈服后按线弹性算会静默错误） |
| 非线性静力 `solveNonlinear` | ❌ | ❌ | ✅ | ✅ | `hex8_tl` 大位移/大转动/有限应变；`hex8_j2` 小应变 J2；线性实体拒绝并点名两者 |
| 增量非线性 `solveNonlinearIncremental` | ❌ | ❌ | ✅ | ✅ | 循环加载必须用它（暖启动，保持塑性状态） |
| 弧长法 `solveArcLength` | ❌ | ❌ | ✅ | ✅ | `hex8_j2` 与非线性静力在 λ = 1 处一致 |
| 模态 `solveModal` | ✅ | ✅ | ❌ | ❌ | `hex8_j2` 需要塑性状态机；`hex8_tl` 无 TL 一致质量 |
| 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | ❌ | ❌ | ❌ | 入口显式 `NOT_IMPLEMENTED`（各自点名单元） |
| 影响线 / 移动荷载 | ✅ | ✅ | ❌ | ❌ | `hex8_j2` 屈服后叠加原理不成立，显式拒绝 |
| 自重 / 集中质量 | ✅ | ✅ | ✅ | ✅ | `hex8_tl` / `hex8_j2` 按**初始**体积（每结点 `ρV₀/8`） |
| 面压力 | ✅ | ✅ | ✅ | ❌ | 6 / 4 / 6 个面；正 q 外法向；`hex8_tl` 为初始构形死荷载；`hex8_j2` 无面压入口 |
| 均匀温度 | ✅ | ✅ | ❌ | ❌ | 实体只支持均匀升温；梯度 → `INVALID_MODEL` |
| 温度梯度 | ❌ | ❌ | ❌ | ❌ | 需要截面高度定义，归壳/框架 |
| 应力恢复 `solidStresses` | ✅ | ✅ | ❌ | ✅ | 见 §7；`hex8_j2` 用已提交塑性状态 + `equivalentPlasticStrain`；`hex8_tl` 的第二 PK/柯西应力恢复未接 |
| 材料非线性（J2） | ❌ | ❌ | ❌ | ✅ | 仅 `hex8_j2`（小应变）；tet4 与几何+材料耦合未实现（§9） |
| 刚接（MPC） | — | — | — | — | `addRigidLink`：只在静力线性；见 §5 |

> **几何 + 材料混用**（同一模型 `hex8_tl` + `hex8_j2`）在非线性静力 / 弧长法
> 入口显式 `NOT_IMPLEMENTED`（`Model::ensure_no_mixed_solid_nonlinearity`）：
> 大变形弹塑性（Green 应变 + 客观应力率 + push-forward）未实现，两套运动学假设
> 混在一个 Newton 里结果不可解释。需要时拆成两个工况。

> 「实体」在模态/屈曲/P-Δ/时程/施工阶段的语义：
> **线性** `hex8`/`tet4` 的模态（P5.1）保持不变；`hex8_tl` 与任何实体的
> 屈曲/P-Δ/时程/施工阶段都显式拒绝（`ensure_no_solid` / `ensure_no_geometric_solid`
> / `ensure_no_any_solid`）。

## 5. 刚接：`addRigidLink(master, slave)`

语义：把 `slave` 的 **6 个自由度**全部绑到 `master` 同名自由度上
（`u_slave = u_master`，平动 3 + 转动 3），内部等价于 6 条 `addMPC`。

* **框架-框架**（零长度刚接 / 重合结点合并）：两段梁在重合结点处连成**刚接**，
  弯矩/剪力/轴力全传。基准：两段 `Frame3D` + `addRigidLink` 与「共用同一结点」
  的连续梁**位移逐分量一致（< 1e-12）、单元端力一致（< 1e-9）**，
  端部位移 = 梁理论 `PL³/(3EI) + PL/(GA_s)`（< 5%，含剪切）。
* **实体-框架**：⚠️ **只能约束平动**。实体结点没有转动刚度，把框架结点与一个
  重合的实体结点「刚接」并不产生**弯矩传递**——仍等价于铰接。真正的
  实体-框架刚接需要把框架转角写成两个实体结点平动的 `(u_a − u_b)/h`
  （直接用 `addMPC`），或用刚性梁单元。
* 两个结点**坐标应重合**；坐标不同时它只是「自由度相等」，不含刚臂 `θ × r` 项
  （不是带刚臂的 rigid link）。
* 前提/错误（全部 fail-closed）：`ndf >= 6` 否则 `DIMENSION_MISMATCH`；
  `master === slave` / 未知节点 / 从自由度已被 `fix` 或另一条 MPC /
  **成环** → `INVALID_MODEL`（列出环路径）。6 条约束是**原子**的：
  任何一条失败会回滚已加的约束，不留半条。
* 只在**静力线性**路径生效（与 `addMPC` 相同）：模态/瞬态/屈曲/P-Δ/非线性/弧长
  一律 `NOT_IMPLEMENTED`。

## 6. `hex8_tl`：几何非线性实体（总 Lagrangian）

公式（`F = I + ∂u/∂X`，`E = ½(FᵀF − I)`，`S = D:E`）：

```text
  f_int = ∫ Bᵀ·S dV₀                     B = B_L + B_NL(u)（δE = B·δu）
  K     = ∫ Bᵀ·D·B dV₀ + K_geo
  K_geo[(i,p)][(j,q)] = (∫ ∇N_i·∇N_j dV₀)·S_pq     （S 的 3×3 全块）
```

### ⚠️ 本轮修复的缺陷（P5.2 首版发现）

旧实现（P4b 引入）只算 `f_int = ∫B_LᵀS`、`K = ∫B_LᵀDB_L + K_geo^{diag}`，
其中旧几何刚度是 `δ_pq·(∇N_iᵀS∇N_j)`（分量对角）。这两处**都不是弱形式的导数**：

| 判据（`tests/geometric_tl.rs`） | 旧实现相对差 | 修正后 |
|---|---|---|
| 内力 vs 应变能梯度（中心差分） | **1.8e-1** | **< 1e-8** |
| 切线 vs 内力中心差分 | **6e-2** | **< 1e-8** |

后果：内力的轴向分量缺 `(1+ε)` 因子（第二 PK 应力 → 参考构形真实轴力），
Newton 退化为拟牛顿——实测每增量步 **15+ 次迭代**、细网格甚至反复折半；
修正后每步 **5–7 次**（二次收敛）。

单轴大变形判据随之更新：`f = (1+ε)·S_zz·A`（旧判据漏了 `(1+ε)`）。

### 计算实现（性能）

`K_mat = B_Lᵀ·(D·B_L)` 先算 `D·B_L`，`K_geo` 用 `(∇N_i·∇N_j)·S_pq` 的 3 个
8×8 块（不再显式构造 9×24 的 `G`）。公式不变，debug 下单单元切线
**13.2 ms → 1.26 ms**（约 10 倍），让大变形基准在 `cargo test` 里可跑。

### 与线性 `hex8` 的关系

零构形处 `B_NL = 0`、`S = 0` ⇒ `K = B_LᵀDB_L`，与线性 `hex8` 逐位相同：
`solve_linear` 用 `hex8_tl` 与 `hex8` 的位移一致（实测 < 1e-11）。

## 6.4 `hex8_j2`：材料非线性（小应变 J2）

### 装配与 Newton

`Hex8J2` 与 `hex8` 共用结点顺序、形状函数与 2×2×2 Gauss 点；区别只有本构：

```text
f_int = ∫ Bᵀ·σ dV ,   K = ∫ Bᵀ·D_ep·B dV
```

`D_ep` 是对返回映射做中心差分得到的**算法一致切线**（`material::PlasticJ2::
consistent_tangent`，构造上精确），`tangent()` 先算 `D_ep·B`（6×24）再
`Bᵀ·(D_ep·B)`，与 `hex8_tl` 同一优化（debug 下单次求解 16.5 s → 3.8 s）。

### 与求解器状态协议的配合

* **每步试探**：`assemble_trial` → `set_trial(ctx(u))`：从**已提交**状态做返回
  映射、写试探缓存（应力/切线/`εp`），**不改**已提交状态；
* **收敛**：`commit()`：试探 → 已提交（载荷步收敛后）；
* **不收敛 / 弧长步被拒绝**：`revert()`：丢弃试探，已提交状态不变 —— 下一次
  Newton / 下一个载荷步仍从上一收敛状态出发，不污染加载历史；
* **`reset()`**：全部内变量清零（`Model::reset_state()`，同一模型多次独立分析）。

`tests/solid_p52b.rs` 的 `hex8_j2_failed_step_rolls_back_committed_state` 用一次
**故意不收敛**的求解（`max_iter = 1`、`max_cutbacks = 0`）验证：失败后峰值构形
的应力恢复**逐位不变**，随后按对照路径继续加载的结果也与"从未失败"的对照
**逐位相同**。

### 与线性 `hex8` 的关系（弹性段）

零塑性应变时 `D_ep = D`，零构形切线 = 线性 `hex8` 刚度。**但 `hex8_j2` 不进
线性静力**：`solve_linear` 不调用 `set_trial`/`commit`，没有返回映射与
commit/rollback 状态机，屈服后按线弹性算会静默错误（见 §4 门禁表）。小变形
弹性请用 `hex8`；需要材料非线性才用 `hex8_j2` + `solveNonlinear` /
`solveArcLength`（弹性段与线性 `hex8` 的位移一致性由 §8 #20 覆盖）。

## 7. 应力恢复约定

- **分量顺序**：`[σxx, σyy, σzz, τxy, τyz, τzx]`，与 `d_solid` 的工程应变顺序
  `[εx, εy, εz, γxy, γyz, γzx]` 一一对应；**拉为正**，单位 Pa。
- **von Mises**：`√[½((σx−σy)²+(σy−σz)²+(σz−σx)²) + 3(τxy²+τyz²+τzx²)]`。
- **积分点**：`hex8` 用 `2×2×2` Gauss（**与刚度积分同一套点、同一 `B`**）；
  `tet4` 常应变 1 点，参数坐标取体积重心 `(1/4,1/4,1/4)`；另有参数原点
  `(0,0,0)` 的 `centroid` 代表值。
- **温度**：应力恢复扣掉 `ε0 = α·Δt·[1,1,1,0,0,0]`（自由膨胀 ⇒ 零应力）。
- **线性单元的刚体转动**：小应变张量在刚体转动下**会**虚假产生应变与应力；
  有限转动请用 `hex8_tl`（Green 应变，客观）。
- **`hex8_j2`（P5.2b）用已提交塑性状态**：每个 Gauss 点取
  `return_map(ε(u), committed_state)`，即 `σ_tr = D:(ε − εp)` + 径向返回，
  **不是**弹性预测 `D·ε`。返回映射对同一总应变幂等，因此传入非线性求解的
  **收敛位移**时，恢复的应力与单元内力使用的应力一致（差别仅来自求和顺序的
  舍入，~1e-16 相对）。
- **`equivalentPlasticStrain`（`εp`）**：`hex8_j2` 的每个应力点都给出（弹性点
  `0`）；线弹性 `hex8`/`tet4` 为 `None`（wasm：`null`）。`plastic = εp > 0`。
- **`centroid`**：在参数原点 `(0,0,0)` 取 `B`；中心点没有独立内变量，代表状态
  取 8 个 Gauss 点状态的分量算术平均（均匀应变下与任意 Gauss 点相同）。
- **路径相关性**：弹塑性应力没有"任意位移 ⇒ 应力"的单值关系。传别的位移时，
  `hex8_j2` 恢复的是"从已提交状态对该位移做一次返回映射"的增量预测。
- **`hex8_tl` 不在 `solidStresses` 范围**：它的应力是第二 PK / 柯西应力，
  需要 push-forward 与旋转处理，本轮未接（见 §9）。

## 8. 实测基准（2026-11-27）

命令：

```bash
cd /home/zhuoju36/software-automation/fem-wt/p52
export PATH=$HOME/.cargo/bin:$PATH
cargo test -p fem-core --test solid_p52 -- --nocapture
cargo test -p fem-core --test geometric_tl -- --nocapture
cargo test -p fem-core --test solid_p52b -- --nocapture      # P5.2b
node scripts/smoke-solid-p52.mjs        # 需先 wasm-pack build（见 §10）
node scripts/smoke-solid-p52b.mjs
```

| # | 基准 | 实测 | 判据 |
|---|---|---|---|
| 1 | `hex8_tl` 模型级刚体转动 30°（全指定位移） | TL `max|R| = 1.0e-5 N`；**线性** `hex8` 同构形 `max|R| = 4.808e10 N`（4.8e15 倍） | TL < 1e-6·E |
| 2 | `hex8_tl` 零构形线性静力 vs `hex8` | 位移逐分量一致（< 1e-11） | 1e-9 |
| 3 | 悬臂大挠度 `PL²/EI = 3`（L=10、截面 1×1）vs elastica | elastica `w = 6.032534 m`、`θ_tip = 0.986017 rad`；FE：`nx=8` **4.624292 m（23.34%）**、`nx=12` **5.276948 m（12.53%）**、`nx=16` **5.541159 m（8.15%）**；实测收敛阶 **p = 1.50**，Richardson 外推 **6.032534 m（0.00%）** | 单调 + 最细 < 12% + 外推 < 2% |
| 4 | 大挠度 Newton | 每增量步 **5–7** 次迭代（5 增量步收敛） | ≤ 10 |
| 5 | 面压力 `hex8` 6 个面 | 每个面合力 = `q·A` 沿外法向（相对 **0**），平面面每结点 `q·A/4`；内力 `= −f_eq`（相对 < 1e-12） | 1e-12 |
| 6 | 反对称面压力 | 面 1+2、3+4、5+6 各自合力 **< 1e-9·q**；六面同压合力 0 | 1e-9·q |
| 7 | 面压力模型级 | 立方体 x=1 面 1 MPa：反力 `Rx = −1.000000e6 N`（相对 **1.2e-16**），Ry=Rz≈0，σxx = 1 MPa，u_x = q/E | 1e-9 |
| 8 | `tet4` 4 个面 | 斜面（A=√3/2）与三个直角面：合力 = `q·A` 沿外法向（相对 **0**），每结点 `q·A/3` | 1e-12 |
| 9 | 退化面 / 越界 | 零面积面 → `DEGENERATE_ELEMENT`（点名单元与面号）；面 0/7 → `INVALID_MODEL`（点名 1..=6）；`q=0` 不报错 | 错误码 |
| 10 | 均匀温度：自由膨胀（2³ 单元 patch） | 位移 = `ε0·x`（相对 < 1e-10），`max|σ| < 1e-9·Eε0`，`max|R| = 2.4e-7 N` | 1e-9 |
| 11 | 均匀温度：单轴约束 | `σxx = −9.600000e7 Pa = −E·α·Δt`（ε0=4.8e-4，E=200 GPa），σyy=σzz≈0，`u_y=(1+ν)ε0·y` | 1e-9 |
| 12 | 均匀温度：全约束 | `σ = −1.500000e8 Pa = −E·α·Δt/(1−2ν)`（三向），x=1 面反力 = σ·A | 1e-9 |
| 13 | 温度梯度 | `setElementTemperature(id, Δt, ΔT_g≠0, α)` → `INVALID_MODEL`（点名单元 + "均匀升温"） | 错误码 |
| 14 | `tet4` 温度 | 自由膨胀零应力、单轴 `σxx = −E·α·Δt` | 1e-9 |
| 15 | 刚接 = 连续梁 | 位移逐分量一致（**0**），反力一致，单元端力一致；MPC 弯矩 `5.000e5 N·m = P·L/2`；端部挠度 = 梁理论（0%） | 1e-9 |
| 16 | 刚接错误 | 自连接 / 从自由度被 fix（前 4 条成功也必须回滚）/ 成环 → `INVALID_MODEL`；`ndf=3` → `DIMENSION_MISMATCH`；失败后 `mpcs.len()` 不变 | 错误码 |
| 17 | 门禁 | `hex8_tl`：非线性/弧长 ✅；模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED` 且点名 `hex8_tl`、单元号；线性 `hex8` 进非线性仍拒绝并点名 `hex8_tl` | 错误码 |
| 18 | 弧长法接线 | 30 步、λ 越过 1；λ=1 处 `w = 1.907021 m` vs 非线性静力 `1.911014 m`（路径插值 0.2%） | < 1% |
| 19 | wasm 冒烟（nodejs） | 大变形 `w = 4.624292 m`（相对基准 1.7e-6）、面压合力、温度应力、刚接 = 连续梁、门禁与错误码全部通过 | 全部 |

### P5.2b 实测（材料非线性，2026-11-27）

| # | 基准 | 实测 | 判据 |
|---|---|---|---|
| 20 | 弹性段 vs 线性 `hex8`（1×1×1 单轴、σ=1 MPa） | 位移逐分量一致（实测 ~1e-16 相对；LU vs LDLᵀ 舍入） | 1e-12 |
| 21 | 单轴理想塑性压缩（`H=0`、`ε=1e-2`） | `σzz = −fy = −2.350000e8 Pa`（相对 **5.1e-16**），`σxx=σyy≈0`，`σ_vm = fy`，`εp = ε − fy/E = 8.825000e-3`（1e-7 量级）；侧向膨胀 `ν·fy/E + εp/2`（1e-6） | 1e-6 |
| 22 | 单轴等向硬化拉伸（`H=2 GPa`、`ε=2e-2`） | `σ = E(fy+Hε)/(E+H) = 2.722772e8 Pa`（2e-16），`εp = (σ−fy)/H = 1.863861e-2`（6e-16）；各 Gauss 点均匀 | 1e-5 |
| 23 | 循环：拉伸 5e-3 → 卸载 3e-3 → 反向 −5e-3 | 峰值 `σ = 2.425743e8`；卸载斜率 = `E`（1e-15）、`εp` 不变（1e-15）；反向 `σ = −2.575728e8`（1e-15）、`εp = 1.128639e-2`（8e-16）；每点 `σ_vm = fy + H·εp` | 1e-4 |
| 24 | 失败回滚 | 一次 `max_iter=1, max_cutbacks=0` 的不收敛求解后：峰值构形应力恢复**逐位不变**；继续加载与"从未失败"的对照**逐位相同** | 逐位 |
| 25 | 悬臂实体塑性（L=10、1×1、`P_y=3.9167e6`、`P_lim=5.875e6 N`） | 弹性段与线性 `hex8` 一致（<1e-9）；2.0·P_lim 细网格（8×1×2）已塑性：`σ_vm = fy`、`w = 0.2623 m` vs 同荷载弹性 `0.1399 m`（**+87%**）；首次屈服实测：细网格 **8.317e6 N（+112% vs P_y）**、粗网格 **1.271e7 N（+225%）** → 网格收敛方向正确（离散偏刚，见 §11） | 见 §11 |
| 26 | 门禁 | 线性静力/模态/屈曲/P-Δ/时程/施工阶段/影响线 → `NOT_IMPLEMENTED` 且点名 `hex8_j2`、单元号；线性 `hex8` 拒绝非线性消息**同时**点名 `hex8_tl` 与 `hex8_j2`；`hex8_tl+hex8_j2` 混用拒绝（点名两个单元） | 错误码 |
| 27 | 旧模型位模式 | 内核 4 组 FNV（`hex8`/`hex8_tl`/`shell4`/`plate4`）在**基线 `2bcfd0f` 独立检出**上测得，与交付分支**逐位相同**；同一批模型在 wasm 构建（nodejs）上的 4 个哈希也与基线 wasm 构建相同 | 逐位 |
| 28 | wasm 冒烟 | `scripts/smoke-solid-p52b.mjs`：单轴理想塑性/硬化、循环卸载反向、应力字段（`equivalentPlasticStrain`/`plastic`）、路径门禁、旧模型哈希 **ALL PASS** | 全部 |

**关于大挠度的离散误差**：完全积分 `hex8` 在弯曲下偏刚（无 incompatible
modes / 减缩积分），误差 ∝ 单元尺寸（实测 p≈1.5）。因此基准判据用
**h-收敛 + Richardson 外推**，而不是「粗网格对 elastica 的绝对误差」——
外推值与解析解相差 0.00%，说明收敛到正确的解。

## 9. 未做项与触发条件

| 项 | 状态 | 触发条件 |
|---|---|---|
| `tet4` 材料非线性（`Tet4J2`） | 未实现 | 需要四面体弹塑性网格（`hex8_j2` 只覆盖六面体）：复用 `J2State`/`PlasticJ2` + 常应变 `B`，补四面体塑性基准 |
| **几何 + 材料耦合**（大变形弹塑性） | 未实现；混用**显式拒绝** | 需要 `hex8_tl` 的 TL 运动学 + 客观应力率（Jaumann/Green-Naghdi）+ `F·S·Fᵀ/J` 的 Cauchy 应力恢复；当前混用会显式 `NOT_IMPLEMENTED` |
| `hex8_j2` 的面压力 / 温度 | 未接 | 需要实体塑性的压力/热-力耦合工况；入口默认 `NOT_IMPLEMENTED` |
| `tet4_tl`（几何非线性四面体） | 未实现 | 需要四面体网格的大变形分析（`hex8_tl` 只覆盖六面体） |
| `hex8_tl` 应力恢复（第二 PK / 柯西） | 未接 `solidStresses` | 需要大变形应力云图：push-forward `σ = F·S·Fᵀ/J`、按单元输出 |
| `hex8_tl` 温度 / 材料非线性 | 不支持 | 需要热-力耦合或弹塑性大变形实体 |
| 随动硬化 / 混合硬化 / 损伤 / 混凝土本构 | 未实现（只等向线性硬化） | 需要 Bauschinger 效应（循环滞回）或混凝土压溃时：`J2State` 加背应力张量（随动）或引入损伤变量 |
| 纯指定位移控制的收敛判据 | 已知行为（非本轮改动） | `f_ext = 0` 时相对残差 `R/‖f_int‖` 恒为 1，收敛依赖机器精度地板；位移控制建议给足够多的 `load_steps`（本文件基准均如此），根治需要把判据改成"外力功/指定位移反力"参考 |
| 实体动力时程 / 施工阶段 | 保持现状（拒绝） | 需要实体动力基准（TL 一致质量、阶段化安装构形）与 `staged_supported` 语义 |
| 面压力**随动**（follower pressure） | 未实现（死荷载） | 需要流固/大变形压力跟随（如气囊、橡胶密封） |
| 实体-框架**弯矩**刚接的自动转换 | 未实现（`addRigidLink` 只做自由度相等） | 需要「实体-框架刚接」建模入口时，用多结点运动学（`θ = (u_a−u_b)/h`）构造 MPC 或引入刚性梁单元 |
| 应力恢复的节点平均 / 云图插值 / 截面内力积分 | 上层建模平台（bio） | — |

## 10. 复现命令与体积

```bash
cd /home/zhuoju36/software-automation/fem-wt/p52b
export PATH=$HOME/.cargo/bin:$PATH
cargo test --workspace
cargo clippy --workspace --no-deps --all-targets
wasm-pack build crates/fem-wasm --target nodejs --release --no-opt \
    --out-dir pkg --out-name femrs
node scripts/smoke-solid-p52.mjs
node scripts/smoke-solid-p52b.mjs
```

### wasm 体积

| 版本 | `pkg/femrs_bg.wasm` |
|---|---|
| 基线 `main@1ea5de7`（P5.2 交付点，独立 worktree 重建） | **1,182,987 B** |
| P5.2 交付 | **1,217,583 B**（+34,596 B，**+2.92%**） |
| 基线 `main@2bcfd0f`（P5.2b 起点） | **1,306,303 B** |
| P5.2b 交付 | **1,337,107 B**（+30,804 B，**+2.36%**） |

`pkg/` 由 `wasm-pack` 生成且被 `.gitignore` 忽略，不进入版本控制。

## 11. 风险与已知特性

1. **完全积分 hex8 弯曲偏刚**：大变形基准需要细网格；工程大弯曲问题建议
   `hex8_tl` + 足够细的网格，或等待减缩积分/incompatible modes 单元。
2. **线性实体不能做有限转动**：刚体转动会虚假产生应力（`hex8_tl` 才客观）。
3. **`hex8_tl` 的面压力是死荷载**：方向/大小固定，不随变形转动；大转动下
   与随动压力的差别可能显著。
4. **`hex8_tl` 只有非线性静力/弧长 + 线性静力**：模态/屈曲/P-Δ/时程/施工阶段
   显式拒绝，不做静默降级。
5. **`addRigidLink` 不是带刚臂的刚性杆**：结点应重合；实体-框架刚接仍需多结点
   运动学（见 §5）。
6. **实体温度只有均匀升温**：非零梯度显式拒绝；沿厚度的温度梯度请用壳。
7. **`ndf=6` 纯实体模型的转动自由度全部被隐式固定**（P5.1 行为不变），
   `autoConstrained` 会包含大量转动自由度，上层界面应识别并折叠。
8. **`hex8_j2` 是小应变 J2**：几何非线性（大转动/有限应变）不在本构内；大变形
   弹塑性需要几何+材料耦合（未实现，混用时显式拒绝，见 §4/§9）。
9. **`hex8_j2` 只做各向同性线性硬化**：没有 Bauschinger 效应（随动硬化）、
   混合硬化、损伤/混凝土本构。循环滞回形状只有等向硬化的效果。
10. **`hex8_j2` 不进线性静力**（即使弹性段）：`solve_linear` 不驱动
   `set_trial/commit`，没有塑性状态机。弹性小变形用 `hex8`；材料非线性用
   `solveNonlinear` / `solveNonlinearIncremental` / `solveArcLength`。
11. **`hex8_j2` 的面压力 / 温度未接**：需要这些组合时用 `hex8`（线性）或
   `hex8_tl`（几何非线性）；入口默认 `NOT_IMPLEMENTED`。
12. **离散精度**：完全积分 `hex8` 弯曲偏刚的问题同样作用于 `hex8_j2`。悬臂实体
   塑性基准实测（§8 #25）：细网格（8×1×2）首次屈服荷载比解析 `P_y` 高 **112%**，
   粗网格（4×1×2）高 **225%** —— 误差随网格细化**下降**，但 1–2 个单元沿厚度时
   不能把 `P_lim` 当绝对精度。工程塑性极限分析应做网格收敛（或至少 nz ≥ 4）。
13. **纯指定位移控制的收敛判据**（既有求解器行为）：无外荷载时相对残差
   `‖R‖/‖f_int‖ ≡ 1`，收敛依赖机器精度地板；位移控制工况建议给足
   `load_steps`（本文件基准均如此）。根治需要改判据参考，属后续任务（§9）。

## 12. 验证汇总

- `cargo test --workspace`：**656 passed / 0 failed / 2 ignored**
  （P5.2b 基线 `2bcfd0f`：645 / 2；新增 10 条 `tests/solid_p52b.rs` + 1 条
  wasm native 绑定冒烟 `solid_p52b_bindings`）；
- `cargo clippy --workspace --no-deps --all-targets`：**22 error / 93 warning**；
  基线 `2bcfd0f` 为 **23 error**（本轮把 `hex8_j2` 的 `0 * 24 + c` 改成显式
  行偏移，消掉了 1 个 `erasing_op`），**本分支新增代码零 clippy error**
  （`solid_p52b.rs`、`addHex8J2`、`hex8_j2` 的 `B` 装配、`J2State`、门禁与
  应力恢复均无新增告警）；
- `cargo fmt`：只对**本轮改动的文件**运行 `rustfmt`（`cargo fmt --all` 会重排
  基线已有的 200+ 处无关格式，不做）；`element/mod.rs` 的 `rustfmt` 会顺带
  格式化被 `mod` 引用的子模块，已把 `cable.rs` / `frame3d_corotational.rs` /
  `link.rs` 还原（与 P4.2b 相同的处理）；
- wasm 构建（nodejs CJS，`--no-opt`）+ `scripts/smoke-solid-p52.mjs`（P5.2）
  + `scripts/smoke-solid-p52b.mjs`（P5.2b）：**ALL PASS**；
- 既有基准继续通过：`tests/solid.rs`（P5.1）、`tests/solid_p52.rs`（P5.2）、
  `tests/geometric_tl.rs`（TL 变分一致性）、`tests/j2_element_*` /
  `tests/j2_plasticity.rs`（J2 单元级，**增量状态修正后仍通过**）。

## 附录 A（ADR 补充）：P5.2b 实体材料非线性接线裁决

> 本仓库没有独立的 ADR 文件（ADR 编号属于上层建模平台仓库）；P5.2b 的裁决
> 记录在本文 §1–§12，本附录是 **ADR 的实体材料非线性补充**。

### A.1 J2 状态必须是"张量 + 标量"

**裁决**：`J2State` = 塑性应变张量 `εp_tensor`（Voigt 工程剪应变）+ 等效塑性
应变 `εp`；弹性预测 `σ_tr = D:(ε − εp)`，径向返回同时更新两者。

**理由**：只用标量 `εp` 的实现（`σ_tr = D:ε`）对**从零开始的单调比例加载**
恰好正确（所以旧单元级基准能通过），但卸载/反向加载时应力不连续、甚至完全
不卸载 —— 实测单轴拉伸 5e-3 后卸载到 3e-3，旧实现仍返回 `q = σ_tr` 的**同号**
大应力。循环/回滚是 P5.2b 的硬性验收项，因此必须修状态而不是绕开。

**代价**：`J2State` 从 8 B 变成 56 B，返回映射多 6 次乘加；对 8 个 Gauss 点/
单元可忽略（`θ(1)`）。旧的 `Hex8J2` 单元级基准（`j2_element_uniaxial`）仍通过：
从零单调加载时两者数学等价，只有浮点末位不同。

### A.2 `hex8_j2` **不**进线性静力

**裁决**：`solve_linear` / `solveStatic` 对 `hex8_j2` 显式 `NOT_IMPLEMENTED`，
即使载荷在弹性段。材料非线性只走 `solveNonlinear` / `solveArcLength`。

**理由**：线性装配不调用 `set_trial`/`commit`，没有返回映射与状态机；在屈服后
把材料当线性弹性是**静默错误**（比直接拒绝危险）。弹性段一致性由
`solid_p52b.rs` 的基准覆盖：同一模型用 `solveNonlinear` 与线性 `hex8` 的位移
相对差 ~1e-16。

### A.3 应力恢复口径：已提交状态 + 幂等返回映射

**裁决**：`solidStresses` 对 `hex8_j2` 取 `return_map(ε(u), committed)`，
输出 `σ[6]`、von Mises 与 `equivalentPlasticStrain`；`centroid` 在参数原点取
`B`，代表状态取 Gauss 点状态的**分量平均**。

**理由**：弹塑性应力是路径相关的，不存在"任意位移 ⇒ 应力"的单值函数。用
**已提交状态 + 幂等返回映射**是唯一同时满足以下三条的定义：

1. 传入**收敛位移**时与单元内力使用的应力一致（差别仅求和顺序舍入，~1e-16）；
2. 不引入额外的"增量重放"状态（旧方案要缓存最近一次 `set_trial` 的起点）；
3. 对任何位移都返回"从当前已提交状态出发的增量预测"，语义可解释。

### A.4 几何 + 材料混用：本期不做，显式拒绝

**裁决**：同一模型同时含 `hex8_tl` 与 `hex8_j2` 时，非线性静力/弧长入口报
`NOT_IMPLEMENTED`（点名两个单元与"几何+材料耦合"）。

**理由**：TL 用 Green–Lagrange 应变 + 第二 PK 应力；J2 用小应变 + Cauchy
应力。把两套运动学混在一个 Newton 里，内力/切线来自不同客观性假设，结果
不可解释。耦合（有限变形弹塑性：客观应力率、push-forward、`F` 的乘法分解）
是独立任务（§9）。

### A.5 硬化模型：只做等向线性硬化

**裁决**：`H` 线性等向硬化（`fy + H·εp`），`H = 0` 为理想塑性；随动/混合硬化、
损伤、混凝土本构不做。

**理由**：本期目标是"把已存在的 `Hex8J2` 接进分析路径并用解析基准验收"，
等向硬化已足以覆盖单轴/循环/极限的验收判据；随动硬化需要背应力张量与
多段骨架，属材料库任务（§9）。

### A.6 基准口径：给误差与收敛方向，不承诺粗网格绝对精度

**裁决**：悬臂实体塑性基准**报告**离散误差（首次屈服 +112%/+225%）并断言
**网格收敛方向**（细网格误差更小、离散极限更高），不断言粗网格对解析
`P_lim` 的绝对误差。

**理由**：完全积分 `hex8` 在弯曲下偏刚（剪切/寄生应力锁定），与 P5.2 的
大挠度基准（23% 误差、p≈1.5）同一已知特性；把粗网格的绝对误差写成判据会
在网格变化时假失败。塑性极限的严格对拍需要 nz ≥ 4 的细网格与更长的运行时间，
留作后续性能优化后的补充基准。
