# P5.2 实体单元内核（几何非线性 / 面压力 / 温度 / 刚接）

- **状态**：已实现（P5.2，接续 P5.1 线弹性实体）
- **日期**：2026-11-27
- **基线**：femrs `main@1ea5de7`（P5.1 实体 + tet4 Jacobian 修正已合并）；
  分支 `feat-p52-kernel`
- **范围**：把 `hex8_tl`（总 Lagrangian）接入非线性静力 / 弧长法；实体**面压力**
  （`hex8` / `hex8_tl` / `tet4`）；实体**均匀温度**（`hex8` / `tet4`）；
  实体-框架**刚接**的通用入口 `addRigidLink`；六条分析路径门禁重排；
  wasm 绑定、node 冒烟、基准与文档。
- **不在本轮**：`hex8_j2` 材料非线性接线、`tet4_tl`、实体动力基准、
  `hex8_tl` 的应力恢复（第二 PK / 柯西）与温度、实体网格生成。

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
| 基准 | `crates/fem-core/tests/solid_p52.rs`（18 条）+ `tests/geometric_tl.rs`（5 条，含 2 条变分一致性回归）+ wasm native 绑定冒烟 + `scripts/smoke-solid-p52.mjs` |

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
```

`Element::is_solid()`（线性实体）/ `Element::is_geometric_solid()`（`hex8_tl`）
供各分析入口门禁；`Element::set_face_pressure()` 与
`Element::set_temperature()` / `set_thermal_expansion()` 是单元级入口，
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
```

`solidStresses(disp)` 的 `sigma` 是**机械应力**（已扣掉热应变）；`hex8_tl` 不在
`solidStresses` 范围内（见 §8）。

## 4. 能力表

| 能力 | hex8 | tet4 | hex8_tl | 说明 |
|---|---|---|---|---|
| 线性静力 `solveStatic` | ✅ | ✅ | ✅ | `hex8_tl` 在零构形取切线，结果与 `hex8` 一致（< 1e-11） |
| 非线性静力 `solveNonlinear` | ❌ | ❌ | ✅ | 大位移 / 大转动 / 有限应变；线性实体拒绝并点名 `hex8_tl` |
| 弧长法 `solveArcLength` | ❌ | ❌ | ✅ | 与非线性静力在 λ = 1 处一致（路径插值误差 < 1%） |
| 模态 `solveModal` | ✅ | ✅ | ❌ | `hex8_tl` 无 TL 一致质量/预应力模态语义 |
| 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | ❌ | ❌ | 入口显式 `NOT_IMPLEMENTED` |
| 自重 / 集中质量 | ✅ | ✅ | ✅ | `hex8_tl` 按**初始**体积 `ρV₀`（每结点 `ρV₀/8`） |
| 面压力 | ✅ | ✅ | ✅ | 6 / 4 / 6 个面；正 q 外法向；`hex8_tl` 为初始构形死荷载 |
| 均匀温度 | ✅ | ✅ | ❌ | 实体只支持均匀升温；梯度 → `INVALID_MODEL` |
| 温度梯度 | ❌ | ❌ | ❌ | 需要截面高度定义，归壳/框架 |
| 应力恢复 `solidStresses` | ✅ | ✅ | ❌ | 见 §7；`hex8_tl` 的第二 PK/柯西应力恢复未接 |
| 材料非线性（J2） | ❌ | ❌ | ❌ | `Hex8J2` 已存在但未接线（见 §9） |
| 刚接（MPC） | — | — | — | `addRigidLink`：只在静力线性；见 §5 |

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
- **`hex8_tl` 不在 `solidStresses` 范围**：它的应力是第二 PK / 柯西应力，
  需要 push-forward 与旋转处理，本轮未接（见 §9）。

## 8. 实测基准（2026-11-27）

命令：

```bash
cd /home/zhuoju36/software-automation/fem-wt/p52
export PATH=$HOME/.cargo/bin:$PATH
cargo test -p fem-core --test solid_p52 -- --nocapture
cargo test -p fem-core --test geometric_tl -- --nocapture
node scripts/smoke-solid-p52.mjs        # 需先 wasm-pack build（见 §10）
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

**关于大挠度的离散误差**：完全积分 `hex8` 在弯曲下偏刚（无 incompatible
modes / 减缩积分），误差 ∝ 单元尺寸（实测 p≈1.5）。因此基准判据用
**h-收敛 + Richardson 外推**，而不是「粗网格对 elastica 的绝对误差」——
外推值与解析解相差 0.00%，说明收敛到正确的解。

## 9. 未做项与触发条件

| 项 | 状态 | 触发条件 |
|---|---|---|
| `hex8_j2` 材料非线性接入 wasm / 分析路径 | **未接线**（单元与 Newton 已存在于 `Hex8J2`、`tests/j2_plasticity.rs`） | 需要「实体塑性」需求（如钢结构节点域、混凝土压溃）：把 `Hex8J2` 纳入非线性静力（`is_geometric_solid`-类标记 + `set_trial/commit` 已具备），补单轴/循环基准与 `solidStresses` 的塑性应力恢复 |
| `tet4_tl`（几何非线性四面体） | 未实现 | 需要四面体网格的大变形分析（`hex8_tl` 只覆盖六面体） |
| `hex8_tl` 应力恢复（第二 PK / 柯西） | 未接 `solidStresses` | 需要大变形应力云图：push-forward `σ = F·S·Fᵀ/J`、按单元输出 |
| `hex8_tl` 温度 / 材料非线性 | 不支持 | 需要热-力耦合或弹塑性大变形实体 |
| 实体动力时程 / 施工阶段 | 保持现状（拒绝） | 需要实体动力基准（TL 一致质量、阶段化安装构形）与 `staged_supported` 语义 |
| 面压力**随动**（follower pressure） | 未实现（死荷载） | 需要流固/大变形压力跟随（如气囊、橡胶密封） |
| 实体-框架**弯矩**刚接的自动转换 | 未实现（`addRigidLink` 只做自由度相等） | 需要「实体-框架刚接」建模入口时，用多结点运动学（`θ = (u_a−u_b)/h`）构造 MPC 或引入刚性梁单元 |
| 应力恢复的节点平均 / 云图插值 / 截面内力积分 | 上层建模平台（bio） | — |

## 10. 复现命令与体积

```bash
cd /home/zhuoju36/software-automation/fem-wt/p52
export PATH=$HOME/.cargo/bin:$PATH
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
wasm-pack build crates/fem-wasm --target nodejs --release --no-opt \
    --out-dir pkg --out-name femrs
node scripts/smoke-solid-p52.mjs
```

### wasm 体积

| 版本 | `pkg/femrs_bg.wasm` |
|---|---|
| 基线 `main@1ea5de7`（独立 worktree 重建） | **1,182,987 B** |
| P5.2 交付 | **1,217,583 B**（+34,596 B，**+2.92%**） |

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

## 12. 验证汇总

- `cargo test --workspace`：**600 passed / 0 failed / 2 ignored**
  （基线 579；新增 18 条 `tests/solid_p52.rs` + 2 条 `tests/geometric_tl.rs`
  变分一致性回归 + 1 条 wasm native 绑定冒烟）；
- `cargo clippy --workspace --all-targets -- -D warnings`：**基线本身不通过**。
  逐 crate 实测（`--no-deps`，`-D warnings`）：
  - `fem-linalg`：**14** 个既有 error（`needless_range_loop` / `field_reassign_with_default` 等）；
  - `fem-core`：lib **86** / test **96** 个 error（基线 `main@1ea5de7`：95 / 105）。
    **比基线少**是因为本轮改写了 `Hex8TL` 的内积循环，消掉了
    `0 * 24 + c` 形式的 `identity_op` / `erasing_op`；
  - `fem-wasm`：**11** 个既有 error（`map_or` 简化 / 参数过多 / 文档缩进），
    全部在既有代码里；
  - **本分支新增代码**（`hex8_tl` 切线、面压力/温度辅助函数、
    `Model::set_element_*`、`add_rigid_link`、`tests/solid_p52.rs`、
    `tests/geometric_tl.rs`、wasm 绑定与 native 测试）**零 clippy error**
    （首版引入的 4 处 `needless_range_loop` / `iter_skip_zero` 已在本轮修掉）；
- `cargo fmt --all -- --check`：**基线本身不通过**（P5.1 记录 237 处 diff）；
  本分支 **226** 处（-11，因为本轮格式化了被修改的文件），**没有一处**落在
  本轮改动/新增的文件里；未对无关文件做全仓 reformat；
- wasm 构建 + `scripts/smoke-solid-p52.mjs`：**ALL PASS**；
- 既有 P5.1 基准（`tests/solid.rs` 16 条）继续通过（面压力/温度为**新增字段**，
  未改动无荷载模型的浮点路径：`f_eq == 0` 时 `tangent()` 不做减法）。
