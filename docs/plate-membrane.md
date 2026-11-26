# P4.1 纯板 / 纯膜内核（plate4 / membrane4）

- **状态**：已实现（P4.1，ADR-0029 已接受范围）
- **日期**：2026-11-26
- **基线**：femrs `main@927c16c`；分支 `feat-p4-kernel`
- **范围**：内核单元 + 零刚度自动约束 + wasm 导出 + 单元级/模型级基准。
  **不接 bio**（IR/派生/适配是下一任务），不实现倾斜面/非线性/时程（P4.2）。

## 1. 交付内容

| 层 | 内容 |
|---|---|
| 内核单元 | `Shell4` 抽象出 `ShellBehavior::{Shell, Plate, Membrane}`；新增 `Plate4` / `Membrane4` 薄类型（共享同一套积分，不复制 1400 行、不缩放刚度） |
| 刚度 | 被抑制项**完全不参与积分**（精确 0）：`K_shell = K_membrane + K_plate + K_drill`，`K_plate` 无膜/无钻孔，`K_membrane` 无弯/剪/钻孔 |
| 自动约束 | `analysis::assemble` 里只由 plate/membrane 声明触发的**零对角自动约束**；静力与模态同时生效；结果/诊断输出 `auto_constrained` |
| 荷载/温度 | 纯板只接受法向压力 `q3` 与温度梯度 `ΔT_g`；纯膜只接受面内牵引 `q1/q2` 与均匀升温 `Δt`；非法分量 `INVALID_MODEL` |
| 倾斜面 | 法向不沿 ±X/±Y/±Z（容差 1e-9）或非平面 → `INCLINED_SURFACE_NOT_SUPPORTED` |
| 分析路径 | 纯板/纯膜只支持线性静力 + 模态；非线性/屈曲/P-Δ/时程/弧长/施工阶段入口 `NOT_IMPLEMENTED` |
| wasm | `addPlate4` / `addMembrane4`；`StaticResult.autoConstrained` / `ModalResult.autoConstrained` |
| 基准 | `crates/fem-core/tests/plate_membrane.rs`（22 条）+ `scripts/smoke-plate-membrane.mjs` |

## 2. 单元与 API

### 2.1 Rust

```rust
use fem_core::element::plate_membrane::{Plate4, Membrane4};
use fem_core::element::shell4::{Shell4, ShellBehavior};

// 纯板：只有弯 + 剪；u/v/θz 精确 0
let p = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.2)
    .with_density(7850.0)
    .with_pressure(-1000.0);          // 法向压力 q3（+n 为正）

// 纯膜：只有膜；w/θx/θy/θz 精确 0
let m = Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
    .with_membrane_load(1000.0, 0.0); // 局部面内牵引 q1/q2

// 同一套积分的行为变体（内核/测试用；完整壳仍默认 Shell）
let s = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
    .with_behavior(ShellBehavior::Shell); // 缺省 = Shell，逐位不变
```

`Element::suppressed_global_comps(&ctx)` 返回该单元声明无刚度的全局分量；
`Element::is_plate_or_membrane()` 供分析入口门禁使用。默认实现分别为空 /
`false`，既有单元行为不变。

### 2.2 wasm

```js
const m = new FemModel(6);
// addPlate4(id, nodes, e, nu, thickness, density, pressure?)
m.addPlate4(1, nodes, E, nu, t, 0, -q);
// addMembrane4(id, nodes, e, nu, thickness, density)
m.addMembrane4(2, nodes2, E, nu, t, 0);
m.setShellMembraneLoad(2, q1, q2); // 纯膜的面内牵引

const r = m.solveStatic();
r.autoConstrained;  // Uint32Array：被内核隐式固定的全局自由度 d = nodeIndex*ndf + comp
const mr = m.solveModal(10);
mr.autoConstrained; // 同口径
```

`pkg` 由 `wasm-pack` 生成（仓库 `.gitignore` 忽略），复现见 §7。

## 3. 轴对齐面（P4.1 边界）

- 法向 `e3` 必须沿 `±X/±Y/±Z`：非主分量 `|e3[j]| ≤ 1e-9`；
- 平面四边形：`|e1·e3| ≤ 1e-9`（翘曲面同样拒绝）；
- 面内 `e1/e2` **任意**（被抑制的是整个面内平动子空间 / 转动子空间，按全局轴取分量）。

拒绝错误码：`INCLINED_SURFACE_NOT_SUPPORTED`（`FemError::InclinedSurface`）。
单元在 `Model::add_element`（`validate_model`）与装配路径（`local_xy` / 荷载 / 质量）
都会复查；即使绕过 `add_element` 也不会静默求解。

倾斜面的对角非零但平移块秩亏（ADR-0029 §1.3 实测），"零对角"判定不成立，
所以 P4.1 必须显式拒绝；方向约束（结点局部轴/MPC）归 P4.2。

## 4. 零刚度自动约束（核心）

在 `analysis::assemble` 的约束集合构造阶段执行（线性静力与模态共用）：

```text
对每个全局自由度 d：
  前置：至少一个相邻 plate4/membrane4 声明 d 为 suppressed
  且 diag(K)[d] == 0（精确 0；已含弹簧贡献）
  且 d 没有弹簧、不参与 MPC
  则：
    若 |F_applied[d]| + |F_equiv[d]| > 0  → INVALID_MODEL（荷载无传力路径）
    否则                                 → 隐式固定为 0
```

要点：

1. **只由声明触发**：索/仅受拉/端部释放等既有零刚度语义不变；
2. **混合节点不误约束**：板/膜与框架、壳、桁架共享节点时，后者提供刚度
   ⇒ `diag(K) != 0` ⇒ 不自动固定，板/膜只贡献 0；
3. **有荷载必须报错**：错误消息点名节点 id、全局分量名（`ux/uy/...`）、
   荷载值、声明该分量的单元号；自重落到抑制方向同样报错；
4. **反力口径与显式支座一致**：`R = Σf_int − F_applied`；自动约束自由度
   在 `LinearResult::auto_constrained` / `ModalResult::auto_constrained` /
   wasm `autoConstrained` 中列出；
5. **fail-closed**：对角有微小非零（其他单元/数值）时不自动固定，宁可让
   求解器报奇异，也不钉住一个有刚度的自由度；结点局部轴与 P4.1 纯板/纯膜
   同时出现 → `NOT_IMPLEMENTED`（自由度基不同，归 P4.2）。

## 5. 荷载 / 温度 / 质量 / 几何刚度

| 能力 | plate4 | membrane4 |
|---|---|---|
| 法向压力 `q3` | ✅ | ❌ `INVALID_MODEL` |
| 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` | ✅ |
| 均匀升温 `Δt` | ❌ `INVALID_MODEL` | ✅ |
| 温度梯度 `ΔT_g` | ✅ | ❌ `INVALID_MODEL` |
| 自重 | 落到抑制自由度时由自动约束荷载检查报错 | 同 |
| 质量 | **同 shell4**：平动集中质量 `ρtA/4`，无转动惯量 | 同 |
| 几何刚度 `K_g` | ❌ `NOT_IMPLEMENTED` | ❌ |

温度按**分量是否非零**判断（与 `α` 是否为零无关）；非法分量在
`Element::set_temperature` / 单元校验 / 装配前显式拒绝。

## 6. 实测基准（2026-11-26，`--nocapture`）

命令：

```bash
cd /home/zhuoju36/software-automation/fem-wt/p4-kernel   # 实际路径见工作区
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$PWD/target
cargo test -p fem-core --test plate_membrane -- --nocapture
```

| # | 基准 | 实测 | 容差 | 结论 |
|---|---|---|---|---|
| 1 | `K_shell(drill=0)=K_plate+K_membrane` | 最大相对差 **0.000e0** | 1e-12 | ✅ |
| 2a | 纯板面内均匀应变 → 内力 | **0.000e0**（参考 2.0e6） | 1e-12 | ✅ |
| 2b | 纯膜横向/转角 → 内力 | **0.000e0**（参考 4.0e8） | 1e-12 | ✅ |
| 3 | 膜 patch 常应变应变能 | **2.123076923e2 J**，解析同值，相对 **2.677e-16** | 1e-10 | ✅ |
| 4 | 板 patch 常曲率应变能 | **8.150183150e1 J**，解析同值，相对 **1.820e-13**；膜内力 **0** | 1e-10 | ✅ |
| 5 | 刚体运动（板/膜） | 板 max\|f\| **1.892e-10**；膜 **8.941e-8**（相对量级 ≤1e-9） | 1e-10/1e-8 | ✅ |
| 6 | 简支方板中心挠度（10×10，L=10，t=0.2，q=1000） | **−2.779344184e-4 m**，解析 −2.770950e-4 m，相对 **3.029e-3（0.30%）** | 6% | ✅ |
| 7 | 悬臂板条端部挠度（10 段，L=10，b=1，t=0.2） | **−9.268294859e-3 m**，解析 −9.375e-3 m，相对 **1.138e-2（1.14%）** | 5% | ✅ |
| 8 | 简支方板一阶频率（10×10） | **9.516540 Hz**，解析 9.597292 Hz，相对 **8.414e-3（0.84%）** | 3% | ✅ |
| 9 | 网格收敛 O(h²)（t=0.02；4/8/16） | 相邻差值比 **4.556**，实测阶 **2.19** | 比值 3–5 | ✅ |
| 10 | 纯板 vs 完整壳（同网格、固定膜自由度） | max\|Δu\| = **0.000e0** | 1e-9 | ✅ |
| 11 | 纯膜法向压力 / 纯板面内牵引 | `INVALID_MODEL`（点名 plate4 / 法向压力） | 错误码 | ✅ |
| 12 | 纯膜 vs 完整壳面内响应 | max\|Δu\| = **0.000e0** | 1e-9 | ✅ |
| 13a | 无荷载自动约束 | 27 个自由度（2×2 板）隐式固定，位移=0、反力=0 | — | ✅ |
| 13b | 抑制自由度上有荷载 | `INVALID_MODEL`，点名节点 5 / 分量 0 / 荷载 123 / 单元 [1,2,3,4] | — | ✅ |
| 13c | 混合节点不过约束 | 桁架共享边的 u 保持自由；v/θz 与其余节点 u 仍自动约束 | — | ✅ |
| 14 | 倾斜面拒绝 | 法向 `(1,1,1)/√3` → `INCLINED_SURFACE_NOT_SUPPORTED`（板/膜） | 错误码 | ✅ |
| 13d | 面内 e1/e2 任意 / 法向 ±X | 绕 Z 旋转 30° 与未旋转模型挠度相同（1e-9）；竖直板（+X）自动约束 Y/Z/θx，法向位移与水平板一致 | 1e-9 | ✅ |
| 15 | shell4 默认路径 | 平面 + 倾斜翘曲几何，K/f 全部 `to_bits` 相等 | 逐位 | ✅ |

**shell 既有回归逐位不变**：除测试套件（`cargo test --workspace` **559 passed,
0 failed, 2 ignored**）外，另在**独立基线 worktree `927c16c`** 与当前分支上运行
同一探针，输出 1308 行 `to_bits`（平面/翘曲壳的 K/f + 2×2 壳模型位移/反力），
`cmp` **逐字节相同**。探针为临时文件，不提交。

## 7. 复现命令

```bash
# 内核
cd /home/zhuoju36/software-automation/fem-wt/p4-kernel
export PATH=$HOME/.cargo/bin:$PATH
export CARGO_TARGET_DIR=$PWD/target
cargo test --workspace

# wasm：web target（ts-app 脚本）
cd crates/fem-wasm
wasm-pack build --target web --release --no-opt --out-dir pkg --out-name femrs

# wasm：node target（冒烟脚本）
wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
cd ../..
node scripts/smoke-plate-membrane.mjs
```

`crates/fem-wasm/pkg` 被 `.gitignore` 忽略，需在本地生成；`pkg/femrs.d.ts`
含 `addPlate4` / `addMembrane4` / `autoConstrained`，可被 bio 直接调用。

## 8. 遗留 / 不在 P4.1

- **倾斜面（P4.2）**：方向约束（结点局部轴 / MPC）+ 支座/荷载投影；
- **非线性**：共旋 plate/membrane、膜的张拉几何刚度/找形、板的大位移；
- **屈曲 / P-Δ / 时程 / 弧长 / 施工阶段**：对纯板/纯膜显式 `NOT_IMPLEMENTED`；
- **转动惯量**：沿用 shell4 平动集中质量，不新增；
- **bio 接入**：IR 类型、派生、适配、界面解锁是下一任务（本任务只改 femrs）。
