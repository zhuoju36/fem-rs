# 插入语义：`addLoad` 必须累加（`setLoad` 才是覆盖）

分支：`docs/insert-semantics`
涉及代码：`crates/fem-wasm/src/lib.rs`、`crates/fem-core/src/analysis.rs`（文档）、
`crates/fem-wasm/src/lib.rs` 的 native 单测、`scripts/smoke-load-semantics.mjs`。

## 1. 缺陷

`FemModel::add_load` 旧实现是：

```rust
pub fn add_load(&mut self, node: u32, comp: u32, value: f64) {
    self.loads.insert((node, comp as usize), value);   // ← 覆盖
}
```

`Loads` 是 `HashMap<(u32, usize), f64>`（`fem-core/src/analysis.rs`），所以同一
`(node, comp)` 第二次调用会**静默替换**第一次的荷载值。但：

* 名字 `addLoad` 是"添加/累加"；
* 内核装配集中荷载的写法就是 `f_applied[d] += value`（`analysis::assemble`）；
* 线弹性分析本来就要求"同一自由度上多个来源的荷载相加"（分布荷载折算的等效
  节点力、荷载组合、逐条施加的工况）。

### 实测教训（bio 侧 4 单元悬臂）

bio 侧把一个竖向分布荷载**逐条**折算成节点力，对同一 `(node, comp)` 多次调用
`addLoad`。旧实现只保留最后一条：

* 竖向反力：正确值 **400** → 实际 **250**（静默丢失 150）；
* 位移：只有正确值的 **70%**；
* 内核和适配层都**不报错、不警告**，结果看起来完全正常。

改为累加后反力恢复 400。任何"逐条施加"的调用方都依赖累加语义。

## 2. 修复后的签名与语义

```rust
// crates/fem-wasm/src/lib.rs
#[wasm_bindgen(js_name = addLoad)]
pub fn add_load(&mut self, node: u32, comp: u32, value: f64)
    -> Result<(), wasm_bindgen::JsError>;

#[wasm_bindgen(js_name = setLoad)]
pub fn set_load(&mut self, node: u32, comp: u32, value: f64)
    -> Result<(), wasm_bindgen::JsError>;
```

| API | 语义 | 重复调用同一 `(node, comp)` |
|---|---|---|
| `addLoad(node, comp, value)` | **累加** `F += value` | `F = Σ value` |
| `setLoad(node, comp, value)` | **覆盖** `F = value` | 只保留最后一次 |

```js
m.addLoad(2, 1, -100); // F_y(2) = −100
m.addLoad(2, 1,  -50); // F_y(2) = −150（累加）
m.setLoad(2, 1, -300); // F_y(2) = −300（覆盖）
m.addLoad(2, 1,  -50); // F_y(2) = −350（从覆盖后的值继续累加）
```

`addLoad` / `setLoad` 的共同参数校验（校验失败**不修改**已有荷载）：

| 条件 | 错误码 |
|---|---|
| `node` 不存在 | `UNKNOWN_NODE` |
| `comp >= ndf` | `DIMENSION_MISMATCH` |
| `value` 非有限（NaN / ±Infinity） | `INVALID_MODEL` |

## 3. 同类 API 判定表

对内核 / wasm 里所有"看起来累加、实际覆盖（或反之）"的接口逐一核实。**只有
`addLoad` 名实相反**；其余接口的语义与名字一致，未改动。

| API | 位置 | 实际语义 | 符合名字？ | 处理 |
|---|---|---|---|---|
| `addLoad` | wasm `lib.rs:1087` | 旧：覆盖；新：累加 `entry += value` | ❌ 相反 | **本次修复** |
| `setLoad`（新增） | wasm `lib.rs:1115` | 覆盖 `insert` | ✅ | 新增，承接旧"覆盖"需求 |
| `addSpring` | wasm `:1800`；core `model.rs:432` | 并联累加 `spring[pos][comp] += k`；`k = 0` 是无操作 | ✅ | 不改；`analysis.rs` 单测 "同一自由度多次 add_spring 按并联累加" 已钉住 |
| `setConstraint` | wasm `:1651`；core `model.rs:357` | 覆盖 `constraint[pos][comp] = Some(value)` | ✅ | 不改；文档写明"重复调用覆盖" |
| `fix` / `fixNode` | core `model.rs:335`；wasm `:654` | 逐分量 `set_constraint(..., 0.0)`；重复调用幂等（覆盖为 0） | ✅ | 不改 |
| `prescribeNode` | wasm `:664` | `set_constraint` 的别名，覆盖 | ✅ | 不改 |
| `addMPC` | wasm `:1694`；core `mpc.rs:610` | **追加**一条约束（`Vec::push`）；同一从自由度重复 → `INVALID_MODEL`；同一主自由度重复出现时**系数合并** `+=` | ✅ | 不改 |
| `addRigidDiaphragm` | wasm `:1757`；core `mpc.rs:695` | 追加一组刚性楼板 MPC（每节点 3 条）；`centerNode` 省略时自动新建控制节点；对不同节点集可叠加，对同一批节点重复调用会因从自由度已被消元而报错 | ✅（添加一组约束） | 不改 |
| `addNodalMass` | wasm `:1547`；core `model.rs:470` | 累加 `nodal_mass[pos][comp] += mass` | ✅ | 不改（未做有限性校验，见 §6） |
| `addPattern` | wasm `:1377` | 追加时程荷载模式；瞬态里按 `f += Σ series.at(t)` 累加 | ✅ | 不改（未做有限性校验，见 §6） |
| `setFrameLoad` | wasm `:1074` | 按局部方向覆盖该方向的分布荷载（含 `udl_*`） | ✅ | 不改 |
| `setShellMembraneLoad` | wasm `:1209` | 覆盖膜荷载；已有 native 测试钉住"重复调用覆盖" | ✅ | 不改 |
| `setElementTemperature` / `setFrameTemperature` / `setShellTemperature` | wasm `:1129` 起 | 覆盖单元温度状态 | ✅ | 不改 |
| `setFrameSectionDepth` | wasm `:1274` | 覆盖截面高度 | ✅ | 不改 |

### 语义模糊 / 不变的观察（仅报告）

* `addMPC` 的"同一主自由度重复出现会合并系数"属于**有意设计**（文档已写明），
  不是"覆盖"陷阱；
* `fix` 会把已有非零 `setConstraint` 值改写为 0（`fix` 的语义就是钉零），
  但对同一自由度先 `fix` 再 `setConstraint` 属于调用方明确要改值，不视为陷阱；
* `addNodalMass` / `addPattern` 未校验数值有限性（与本次 `addLoad` 校验口径
  不完全一致）；不属于"名字与语义相反"，本次未改，留给后续统一输入校验。

## 4. 五组验收（实测）

模型：2D 桁架 `ndf = 2`，节点 1 全固定、节点 2 只放开轴向；
`EA/L = 200e9 × 0.01 / 2 = 1e9 N/m`，故 `u = F / 1e9`。

| # | 验收项 | 结果 |
|---|---|---|
| 1 | 同一 `(node, comp)` 两次 `addLoad(100)` ⇒ 荷载 200 | 荷载 = 200（`1e-12`）；`u = 2.000000000e-7`，期望 `2e-7`，相对误差 **1.3e-16**；反力 −200 |
| 2 | `addLoad(100)×2` 与 `addLoad(200)` **逐位相同** | 位移、反力、单元端力均 `to_bits` 相同（native 单测 + wasm 冒烟） |
| 3 | `addLoad(100)` 后 `setLoad(300)` ⇒ 300 | `u = 3.000000000e-7`；再 `addLoad(50)` ⇒ 350（`u = 3.5e-7`），证明覆盖后从新值累加 |
| 4 | 越界错误码 | 未知 node → `UNKNOWN_NODE`；`comp >= ndf` → `DIMENSION_MISMATCH`；NaN / ±Inf → `INVALID_MODEL`；`setLoad` 同口径；失败调用**不修改**已有荷载 |
| 5 | 既有调用不受影响 | `cargo test --workspace`：**403 项测试全部通过（0 failed）**（另有 4 项 doctest 通过）；全部 **20 个既有 wasm 冒烟脚本通过**；单次 `addLoad` 与直接 `Loads::insert` 逐位一致 |
| 6 | wasm 冒烟 | 新增 `scripts/smoke-load-semantics.mjs`，覆盖 1–4 及"失败不修改"，全部通过 |

## 5. 哪一处改动会让调用方行为变化

**唯一实质语义变化**：同一 `(node, comp)` 多次 `addLoad`，从"最后一次生效"变为
"求和"。

* 仓库内**没有**依赖旧覆盖语义的调用方：既有脚本里所有重复的 `addLoad(...)`
  都落在不同的模型实例 / 不同分支里；20 个既有冒烟脚本全部通过；
* 若外部调用方**故意**用两次 `addLoad` 实现"替换"，请改用 `setLoad`（这正是
  新增它的原因）；
* 其余变化只是**错误提前**：未知节点 / 分量越界以前拖到 `solveStatic` 才报
  （同样的 `UNKNOWN_NODE` / `DIMENSION_MISMATCH`），现在在 `addLoad` 时报；
  非有限荷载以前会带进装配得到 NaN / 误导性的奇异错误，现在直接
  `INVALID_MODEL`。

为什么值得：旧行为会让"逐条施加荷载"的模型静默丢荷载（bio 实测 400→250、
位移 70%），而任何错误码都没有。这种静默错误比一次显式的语义修正危险得多；
需要覆盖的调用方有 `setLoad` 这个明确的替代入口。

## 6. 复现 / 验证命令

```bash
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/home/zhuoju36/software-automation/fem-wt/sem/target

cargo test -p fem-core
cargo test --workspace

cd crates/fem-wasm
wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
cd ../..
node scripts/smoke-load-semantics.mjs
node scripts/smoke-truss.mjs   # 以及其余既有冒烟脚本
```

相关单测（`crates/fem-wasm/src/lib.rs` 的 `mod tests`）：

* `add_load_accumulates_on_same_dof`
* `add_load_twice_is_bitwise_equal_to_single_sum`
* `set_load_overwrites_existing_value`
* `single_add_load_matches_legacy_loads_map_bitwise`

错误码路径在 native 上会构造 `JsError`（wasm-bindgen 导入函数在 native 不可
调用），因此由 `scripts/smoke-load-semantics.mjs` 在真实 wasm 产物上验证。
