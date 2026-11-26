# P5.1 实体单元内核（hex8 / tet4 + 应力恢复）

- **状态**：已实现（P5.1）
- **日期**：2026-11-26
- **基线**：femrs `main@531b40d`（P4.1 纯板/纯膜已合并）；分支 `feat-p5-kernel`
- **范围**：把既有线弹性 `Hex8` / `Tet4` 补齐为上层建模平台可安全使用的能力：
  wasm `density` 参数、6 自由度混合模型的转动分量语义、实体应力恢复、
  分析路径门禁、wasm `solidStresses`、单元/模型级基准与文档。
  **不接 bio**（IR/派生/适配是下一任务），不实现几何非线性/面压力/温度（P5.2）。

> **命名说明**：本文件沿用任务编号 **P5.1**。ROADMAP §8 里的 **P5**
> 指"材料非线性"（`Plastic1D` / J2，对应 `Hex8J2`、`P5a/P5b`），
> 两者不是同一件事；P5.1 交付的是**线弹性实体**与**应力恢复**。

## 1. 交付内容

| 层 | 内容 |
|---|---|
| 单元 | 复用既有 `Hex8`（三线性、2×2×2 Gauss）与 `Tet4`（常应变、1 点）；不复制刚度代码 |
| wasm 参数 | `addHex8` / `addTet4` 末位新增 `density: f64`（同 `Shell4::with_density`，`0` = 无质量） |
| 自由度语义 | `ndf = 6` 时实体结点的转动分量 `[3,4,5]` 由内核按 P4.1 规则隐式固定；与框架共结点 = **铰接** |
| 建模校验 | `Hex8`/`Tet4` 的 `validate_model`：`ndf` 只接受 3 或 6，否则 `INVALID_MODEL` 点名单元与 ndf |
| 应力恢复 | `Model::solid_stresses(&u)`；wasm `solidStresses(disp)`；hex8 8 个 Gauss 点、tet4 常应变 1 点 + 各单元重心代表值 |
| 分析门禁 | 含实体单元时非线性静力/弧长/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`（点名单元与 `hex8_tl`） |
| 基准 | `crates/fem-core/tests/solid.rs`（16 条）+ wasm native/wasm32 绑定冒烟 + `scripts/smoke-solid.mjs` |

## 2. 单元与结点顺序

### 2.1 `hex8`

- **底面**：结点 `1-2-3-4` 自底面外法向看**逆时针**；
- **顶面**：结点 `5-6-7-8` 与底面同名结点沿厚度方向一一对应；
- 参数坐标：节点 `i` 依次为
  `(-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)`。

顺序写反会使 `|J| < 0`，装配/应力恢复显式报 `DEGENERATE_ELEMENT`。

### 2.2 `tet4`

- **基面**：`1-2-3` 自顶点 `4` 看**逆时针**（基面外法向背离顶点 4）；
- 顶点 `4` 与基面构成右手四面体（体积为正）。

**Jacobian 存法（与 `hex8`/`tri3`/`quad4` 同一转置约定）**：`Tet4::b_matrix` 的
`j` 按「行 = 参数方向 ξ/η/ζ、列 = 空间坐标 x/y/z」存放，`inv3` 返回的逆的第 `r`
行就是 `∂ξ_r/∂x_vec`，因此 `∇_x N = J^{-T}·∇_ξ N` 直接用 `inv` 的行即可。

> ⚠️ **已修复的缺陷（P5.1 首版）**：曾按「行 = 空间坐标、列 = 参数方向」（标准 J）
> 存放，却仍按转置约定用 `inv` 的行 —— 只有 Jacobian 为对角（轴对齐标准四面体）
> 时两者碰巧相同，**任何旋转 / 畸变四面体的刚度与应力都是错的**；原单轴测试用
> 标准四面体（J 对角）因此测不出来。回归测试：`tet4_skewed_patch_stress`、
> `tet4_rotated_geometry_matches_analytic_stress`（旧代码下两条都会失败）。

### 2.3 常应变位移场（tet4 的解析判据）

对**任意形状/朝向**的四面体，位移场取线性场 `u = A·x`（`A` 为常位移梯度）时，
单元内应变恒为 `sym(A)`、应力恒为 `σ = λ·tr(ε)·I + 2μ·ε` —— 与几何无关。
这正是回归测试的判据来源（也是 `hex8` 只在单 Gauss 点精确的原因）。


## 3. 接口

### 3.1 Rust

```rust
use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::model::Model;

let mut m = Model::new(3);                       // 纯实体；混合模型用 6
// ... add_node ...
m.add_element(Box::new(
    Hex8::new(1, [1,2,3,4,5,6,7,8], 200e9, 0.3)
        .with_density(7850.0),                  // 自重 / 集中质量
))?;
// ... 约束 / 荷载 ...
let r = solve_linear(&m, &loads)?;

// 应力恢复：分量 [σxx,σyy,σzz,τxy,τyz,τzx]，Pa，拉为正
let stresses = m.solid_stresses(&r.displacements)?;
for s in &stresses {
    println!("{} {}：σxx={:.3e} Pa，von Mises={:.3e} Pa",
             s.kind, s.element, s.centroid.sigma[0], s.centroid.von_mises);
}
```

`Element::suppressed_global_comps(&self, ctx, ndf)` 返回实体在 `ndf = 6`
时无刚度的转动分量 `[3,4,5]`；`Element::is_solid()` 供分析入口门禁使用。
`Element::recover_solid_stress()` 由 `Model::solid_stresses` 逐单元调用，
非实体单元返回 `None`（被跳过）。

### 3.2 wasm

```js
const m = new FemModel(6);
m.addNode(1, 0, 0, 0);
// ...
m.addHex8(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 7850.0); // 末位 density

const r = m.solveStatic();
const list = m.solidStresses(r.displacements);
// list[i] = {
//   element: 1,
//   kind: "hex8",                    // | "tet4"
//   points: [{ xi, eta, zeta,
//              sigma: [σxx,σyy,σzz,τxy,τyz,τzx], // Pa，拉为正
//              vonMises }],
//   centroid: { xi: 0, eta: 0, zeta: 0, sigma, vonMises },
// }
```

`solidStresses` 返回**普通 JS 数组**、**驼峰字段**；顺序 = 单元添加顺序，
只含实体单元。位移长度不符 → `DIMENSION_MISMATCH`；退化 Jacobian →
`DEGENERATE_ELEMENT`（点名单元），不静默返回 0 应力。

## 4. 能力表

| 能力 | hex8 | tet4 | 说明 |
|---|---|---|---|
| 线性静力 `solveStatic` | ✅ | ✅ | `ndf = 3` 纯实体 / `ndf = 6` 与框架/壳混合 |
| 模态 `solveModal` | ✅ | ✅ | 需要 `density > 0`；平动集中质量 `ρV/8`、`ρV/4`（每分量） |
| 自重 | ✅ | ✅ | `solveStaticWithGravity`，需 `density > 0` |
| 应力恢复 | ✅ | ✅ | hex8：8 个 Gauss 点；tet4：常应变 1 点；另给参数原点代表值 |
| 面压力 / 温度 / 初始应变 | ❌ | ❌ | 无对应入口（P5.2） |
| 几何非线性 | ❌ | ❌ | 用 `hex8_tl`（P5.2） |
| 材料非线性 | ❌ | ❌ | 用 `Hex8J2`（P5b） |
| 非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | ❌ | 入口 `NOT_IMPLEMENTED` |

### 4.1 实体-框架共结点 = **铰接**

实体结点没有转动自由度。`ndf = 6` 模型里：

- 实体结点**未连接**框架/壳 → 转动分量 `[3,4,5]` 精确无刚度 → 按 P4.1
  的"零对角 + 无弹簧/MPC + 无荷载 → 隐式固定"规则处理，并列入
  `autoConstrained`；
- 实体结点**连接**框架/壳 → 后者提供转动刚度 ⇒ 不自动约束 ⇒ **铰接**
  （实体不传递弯矩）；
- 在该结点转动分量上施加集中力矩 → `INVALID_MODEL`，点名节点/分量/单元。

**刚接**需要刚性连接 / MPC，归 **P5.2**；用共结点近似刚接会少传弯矩。

## 5. 与 P4.1 的接口一致性

P5.1 刻意复用 P4.1（纯板/纯膜）的同一套机制，不另起炉灶：

| 机制 | P4.1 | P5.1 实体 | 一致性 |
|---|---|---|---|
| 声明接口 | `suppressed_global_comps(&ctx)` | `suppressed_global_comps(&ctx, ndf)` | 统一签名；板/膜**忽略** ndf，返回值逐位不变 |
| 判定规则 | `diag(K)[d]==0` + 无弹簧/MPC + 无荷载 → 隐式固定 | 同 | 完全同一段代码（`analysis::assemble` §3b） |
| 有荷载 | `INVALID_MODEL` 点名节点/分量/单元 | 同，消息说明"实体无转动自由度" | 同一错误码与出口 |
| 结果出口 | `autoConstrained`（静力/模态） | 同 | 同一字段，无需新 API |
| 路径门禁 | `is_plate_or_membrane()` | `is_solid()` | 各自独立的消息文本，互不覆盖 |
| 自由度纳入 | 板/膜 `comps` 已含全部 6 分量 | 实体 `comps` 只含平动，转动分量由装配层**预收集**后纳入 | 新增预处理，既有模型不受影响 |
| 节点局部轴 | 与自动约束同时出现 → `NOT_IMPLEMENTED` | 同 | 同一分支；消息补"实体转动分量" |

> **`ndf` 参数为什么必须加**：分量号只有结合模型 `ndf` 才有物理含义
> （`ndf=3` 时没有转动分量，`ndf=6` 时 3/4/5 才是 θx/θy/θz）。板/膜只支持
> `ndf=6`，所以忽略该参数；实体同时支持 3 与 6。

## 6. 应力恢复约定

- **分量顺序**：`[σxx, σyy, σzz, τxy, τyz, τzx]`，与 `d_solid` 的工程应变顺序
  `[εx, εy, εz, γxy, γyz, γzx]` 一一对应；**拉为正**，单位 Pa。
- **von Mises**：
  `√[½((σx−σy)²+(σy−σz)²+(σz−σx)²) + 3(τxy²+τyz²+τzx²)]`。
- **积分点**：`hex8` 用 `2×2×2` Gauss，**与刚度积分同一套点、同一 `B` 矩阵**
  （`Hex8::b_matrix` 被刚度与应力共用）；`tet4` 常应变，1 个点，参数坐标取
  体积重心 `(1/4,1/4,1/4)`。
- **`centroid`**：另在参数原点 `(0,0,0)` 计算；`tet4` 因常应变与积分点相同。
- **线性单元的刚体转动**：线性 `hex8`/`tet4` 的小应变张量在刚体转动下**会**
  虚假产生应变与应力（几何非线性单元 `hex8_tl` 才用 Green 应变）。因此本
  交付的刚体不变性基准只测**平动**，不测转动。

## 7. 实测基准（2026-11-26）

命令：

```bash
cd /home/zhuoju36/software-automation/femrs
export PATH=$HOME/.cargo/bin:$PATH
cargo test -p fem-core --test solid -- --nocapture
node scripts/smoke-solid.mjs      # 需要先 wasm-pack build（见 §8）
```

| # | 基准 | 实测 | 判据 |
|---|---|---|---|
| 1 | hex8 单轴拉伸 patch（单单元） | σxx = **1.000000000000e6 Pa**（期望 1e6，相对 **0.000e0**）；横向 < 1e-3 Pa；u_x=εa、u_y=−νεa、u_z=−νεa | < 1e-9 |
| 2 | tet4 单轴拉伸 | σxx = Eε（相对 **0.000e0**）；横向 < 1e-3 Pa；重心 `(0.25,0.25,0.25)` | < 1e-9 |
| 2a | tet4 畸变四面体（Jacobian 非对角） | `u = A·x`（含剪切）→ 6 个应力分量与解析式 `λ·tr(ε)·I + 2μ·ε` 一致，相对 **< 1e-9**（旧代码下失败） | < 1e-9 |
| 2b | tet4 旋转几何 | 同一线性场在 `R·x` 几何上给出 `R·σ·Rᵀ`，相对 **< 1e-9**（旧代码下失败） | < 1e-9 |
| 3 | 静水压 p = 1 MPa | σxx=σyy=σzz=−p（相对 **0**），剪应力 0，von Mises **8.5e-11 Pa**；反算 K = **1.666666667e11 Pa** = E/(3(1−2ν)) | 1e-9 |
| 4 | 刚体平动 | max\|σ\| = **2.402e-6 Pa**（参考 E·u/L ≈ 2.2e10） | < 1e-3 Pa |
| 5 | ndf=6 纯实体自动约束 | **24** 个转动分量（8 结点 × [3,4,5]），位移=0、反力=0 | 精确 |
| 6 | 实体结点转动荷载 | `INVALID_MODEL`，点名节点 8 / 分量 3 / 单元 [1] / "实体单元" | 错误码 |
| 7 | 实体 + 框架共结点 | autoConstrained = **21**（结点 8 的转动由框架提供，不约束） | 精确 |
| 8 | 悬臂立方体一阶频率（L=B=H=1） | n=2 **545.042 Hz**、n=3 **546.680 Hz**、n=4 **544.994 Hz**；n=2→n=4 相对差 **0.009%** | < 1% |
| 9 | 细长悬臂一阶频率（L=10，截面 1×1） | 粗(10×2×2) **9.7168 Hz**、中(20×4×4) **8.5749 Hz**、细(30×6×6) **8.3355 Hz**；Euler 梁 **8.1538 Hz** → 相对 **19.2% → 5.2% → 2.2%** | 单调 + < 3% |
| 10 | 质量 / 自重 | hex8：每平动方向 Σm = **7850.0 kg** = ρV，ΣWz = **−77008.5 N** = −ρVg；tet4：每平动方向 Σm = **1308.3 kg** = ρV（V=1/6），ΣWz = −ρVg | 1e-12 |
| 11 | ndf=3 纯实体 | 可解，u_x(x=a) = ε·a（相对误差 < 1e-10） | 1e-10 |
| 12 | ndf=4 / 5 | `INVALID_MODEL` 点名 `hex8 7` 与 `ndf = 4/5` | 错误码 |
| 13 | 六条分析路径门禁 | 全部 `NOT_IMPLEMENTED`，点名单元 7 与 `hex8_tl` | 错误码 |
| 14 | 应力恢复错误路径 | 长度不符 `DIMENSION_MISMATCH`；共面退化 `DEGENERATE_ELEMENT`（点名 hex8 3） | 错误码 |
| 15 | wasm 冒烟（nodejs） | 单轴 σzz 相对 **2.33e-16**、von Mises 1 MPa、静水压 K 相对 **0**、刚体平动 max\|σ\|=2.4e-6 Pa、tet4 质量 ρV、ndf=4/自动约束/转动荷载/门禁全部通过 | 全部 |

**频率说明**：立方体 L/B=1 是**深梁**，Euler 梁理论（815 Hz）只作量级参考，
不是精度判据；真正的收敛证据用细长悬臂（L/B=10）三级网格对拍，误差单调
从 19.2% 降到 2.2%。完全积分六面体在弯曲下仍偏刚（无 incompatible modes /
减缩积分），这是已知特性。

### wasm 体积

| 版本 | `pkg/femrs_bg.wasm` |
|---|---|
| 基线 `main@531b40d`（本次构建前） | **1,171,231 B** |
| P5.1 交付 | **1,182,975 B**（+11,744 B，**+1.00%**） |

`pkg/` 由 `wasm-pack` 生成且被 `.gitignore` 忽略（与 P4.1 文档一致），
不进入版本控制；复现命令见 §8。

## 8. 复现命令

```bash
cd /home/zhuoju36/software-automation/femrs
export PATH=$HOME/.cargo/bin:$PATH

# 内核：全量测试 + clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# wasm（必须 nodejs target：bio 的 node-loader 依赖）
/home/zhuoju36/.cargo/bin/wasm-pack build crates/fem-wasm \
    --target nodejs --release --no-opt --out-dir pkg --out-name femrs
node scripts/smoke-solid.mjs
```

## 9. 遗留 / 不在 P5.1

| 项 | 归属 |
|---|---|
| 几何非线性实体（大位移/大转动/有限应变） | P5.2（`hex8_tl` 已存在；建议补 `tet4_tl`） |
| 实体-框架**刚接**（刚性连接 / MPC） | P5.2 |
| 面压力、温度、初始应变 | P5.2 |
| 实体动力时程（质量已就绪，但未做实体动力基准） | P5.2 |
| 材料非线性实体（J2） | `Hex8J2`（P5b，已存在） |
| 应力恢复的节点平均 / 云图插值 / 截面内力积分 | 上层建模平台（bio） |
| 实体网格生成 / 八叉树 / 自适应 | 不在本仓库范围 |

## 10. 风险与已知特性

1. **完全积分 hex8 弯曲偏刚 / shear locking**：网格足够细才收敛；工程上大
   弯曲问题建议 `hex8_tl` 或减缩积分单元（未交付）。
2. **线性单元刚体转动虚假应变**：不要用 `hex8`/`tet4` 做有限转动基准；
   有限转动用 `hex8_tl`。
3. **实体-框架铰接容易被误用**：共结点不会传递弯矩，需要刚接时必须用
   MPC/刚性连接（P5.2）；当前内核**没有**"实体-框架刚接"的自动转换。
4. **ndf=6 纯实体模型的转动自由度全部被隐式固定**：这是正确行为（实体没有
   转动刚度），但 `autoConstrained` 会包含大量转动自由度，上层界面应识别
   并隐藏/折叠这些自由度，避免误以为是用户支座。
5. **应力恢复只给积分点**：跨单元不平均；节点云图与峰值包络由上层处理。
6. **裸四结点四面体（tet4）刚度过高**：常应变单元在弯曲下很差，工程网格
   应使用六面体或高阶四面体（未交付）。本任务只保证线性静力/模态的
   patch 与常应变精确性。

## 11. 验证汇总

**逐位回归探针**（临时文件，不提交）：在 `main@531b40d` 独立 worktree 与
`feat-p5-kernel` 上分别运行同一探针，用 `to_bits` 输出逐字节 `cmp`：

- 纯板（3×3 网格、pressure、密度）：`autoConstrained` + 全部位移/反力，
  **193 行逐位相同**（证明 `suppressed_global_comps` 加 `ndf` 参数后
  板/膜数值行为不变）；
- `hex8`（畸变单单元，含 x/z 双向荷载）与 `tet4`：位移/反力/端力，
  **96 行逐位相同**（证明 `b_matrix` 抽取后刚度与内力计算不变）。


- `cargo test --workspace`：**577 passed / 0 failed / 2 ignored**
  （基线 559；新增 16 条 `tests/solid.rs` + 1 条 wasm native 绑定 +
  1 条 `solid_stress` 文档测试）；
- `cargo clippy --workspace --all-targets -- -D warnings`：**基线本身不通过**
  （在 `main@531b40d` 的独立 worktree 上复现）：
  - `fem-linalg`：14 个既有 error（`needless_range_loop` /
    `field_reassign_with_default` / `diag_inv` 未读等，均在本次未改动文件）；
  - `fem-core --no-deps`：**95** 个 lib error + **105** 个 test error
    （`needless_range_loop` / `identity_op` / `too_many_arguments` 等）；
  - 本分支 `fem-core --no-deps` 的 error 数**同为 95 / 105**，即没有新增
    clippy 问题；`solid_stress.rs`、`tests/solid.rs`、wasm 绑定新代码无告警。
  既存告警未在本任务中修改，以免用大规模无关改动掩盖真实差异。
- wasm 构建 + node 冒烟：`scripts/smoke-solid.mjs` **ALL PASS**；
- `cargo fmt --check`：**基线 `main@531b40d` 本身不通过**：`cargo fmt --all --
  --check` 在基线上报 **237** 处 diff（`fem-linalg`、多数 tests、`fem-cli` 等），
  本分支为 **236** 处（少 1 处 = 本分支新格式化的 `analysis.rs` 闭包；新增
  `solid_stress.rs` / `tests/solid.rs` / wasm 新代码均已格式化）。本分支**未**
  对无关文件做全仓 reformat；详见任务报告。
