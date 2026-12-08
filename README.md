# femrs

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![coverage](https://img.shields.io/badge/coverage-pending-lightgrey)](docs/coverage.md)
[![tests](https://img.shields.io/badge/tests-737%20passing-brightgreen)](#测试算例与基准验证结果)

**Rust 结构有限元内核 → WASM → TypeScript**

已支持：**桁架 / 2D 框架 / 3D 空间刚架 / 平面单元(Quad4,Tri3) / 实体单元(Hex8,Tet4)**，
**静力线性 · 模态分析 · 瞬态动力（Newmark）· 材料非线性（1D 塑性）· 几何非线性（共旋）· 屈曲分析**，
单元覆盖 **杆、框架、平面、实体、板壳**，
含端部释放（**frame3d 每端 6 个独立开关，共 12 个**，见 [docs/frame3d-releases.md](./docs/frame3d-releases.md)）、均布荷载、自重、指定位移（支座沉降）、**节点弹簧支座**、**线性 Link**、集中质量，四种求解器，浏览器内可跑十万自由度静力分析。

用 Rust 重写一个范围收敛的结构有限元内核，编译为 WebAssembly，供 JS/TS 直接调用。

> 完整设计、里程碑、验收标准与风险登记册见 **[ROADMAP.md](./ROADMAP.md)**。

---

## 为什么可行（三个已验证的技术前提）

1. **稀疏求解器不需要任何外部 C 库。**
   [`algebra_linear`](https://crates.io/crates/algebra_linear) 2.1.1 是纯 Rust 的
   BLAS/LAPACK/稀疏 LU/AMG 实现，其 Cargo.toml 显式包含
   `cfg(all(target_arch = "wasm32", target_os = "unknown"))` 依赖段，源码内置 wasm 串行回退。
   稀疏 LU、COLAMD 填充缩减排序、稠密特征分解（`dsyev`）全部可在 wasm32 原生运行。

2. **符号分解可复用。**
   `SparseLu::analyze()` 做一次符号分析（内部自动 COLAMD 排序 + 结构指纹），
   之后每次 Newton 迭代/载荷步只需 `factorize()` + `solve()`——这是把 OpenSees 级别性能
   带进浏览器的关键。

3. **wasm32 的 f64 是严格 IEEE754**，无 x87、无 FMA、无向量化重排 →
   **结果位级可复现**，比 native x86 更适合作为回归基准。

## 仓库结构

```
femrs/
├── crates/
│   ├── fem-core/     # 内核：模型、单元（桁架/2D框架/3D框架）、释放凝聚、装配、分析
│   ├── fem-linalg/   # algebra_linear 隔离适配层（稀疏 LU / 特征分解）
│   ├── fem-wasm/     # wasm-bindgen 绑定层
│   └── fem-cli/      # 原生 CLI：自检、基准、OpenSees 对拍数据
├── examples/ts-app/  # TypeScript 调用示例
└── ROADMAP.md        # 路线图
```

## 快速开始

> 国内网络：`static.rust-lang.org` 与 `index.crates.io` 直连会超时，需走镜像。
> ```bash
> export RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
> export RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup
> # ~/.cargo/config.toml 使用 tuna 稀疏索引：
> #   [source.crates-io] replace-with = "tuna"
> #   [source.tuna] registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
> ```

```bash
# 依赖
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo install wasm-pack --locked

# 原生自检
cargo test --workspace
cargo run -p fem-cli

# WASM
cargo test -p fem-wasm --target wasm32-unknown-unknown   # 在 Node 中实跑 wasm 测试
wasm-pack build crates/fem-wasm --target web --release     # 产出 .wasm（当前 233 KB）
```

## 当前进度（2026-11-18 实测）

| 阶段 | 状态 |
|------|------|
| P0 环境与骨架 | ✅ **完成并验证**：native 99/99 测试通过、wasm32 编译通过（416 KB）、Node 内 wasm 测试通过、JS 端到端调用平衡误差 **0** |
| P1 核心 + 线性求解器 | 🟡 **核心已可用**：`Model`、`Element` trait、`Truss`(1D/2D/3D)、COO→CSC 装配、稀疏 LU 静力线性。剩余：批量数据接口、材料体系、对称存储优化 |
| **P4b 总 Lagrangian** | ✅ **已实现并验证**（P5.2 修正变分一致性）：`Hex8TL`（Green–Lagrange 应变 + 第二 PK 应力 + 材料/几何刚度，完整 `B = B_L + B_NL`）。**30° 刚体转动零内力**（客观性最强判据）✅、小变形极限对线性单元 1e-6 ✅、单轴大变形对解析 **1e-12**（`(1+ε)·S_zz·A`）✅、**能量二阶差分 = 切线** < 1e-8 ✅、悬臂大挠度 vs elastica（`PL²/EI = 3`，Richardson 外推 0.00% @ 8/12/16 单元）✅；已接入 wasm `addHex8TL` 与非线性静力/弧长法 |
| **共旋梁柱（3D）** | ✅ **能量法实现并验证**：以共旋局部变形构造应变能，内力/切线由能量数值微分。三维刚体转动 0.6 rad 零内力（客观性）、小挠度极限、**θ=1 rad 大转动圆弧** 三项全过 |
| **共旋梁柱（2D）** | ✅ **已实现并验证**：大位移大转动小应变，局部（轴向伸长 + 相对弦转角）→ 共旋内力，数值一致切线。**60° 刚体转动零内力**（客观性）、小挠度极限对线性 ✅、**θ=1 rad 端部弯矩成圆弧**（曲率 M/EI，端部位置对圆弧解析解）✅ |
| **屈曲分析** | ✅ **已实现并验证**：线性特征值屈曲 `(K + λK_g)φ = 0`，**接续参考工况的内力状态**（静力/组合/非线性结果均可作为输入）。铰接柱 `π²EI/L²` 2% 内、二阶模态、悬臂柱 `π²EI/(4L²)`、**3D 框架柱**、**简支方板 `4π²D/L²`**、纯拉工况明确报错 |
| **P4a 几何非线性（共旋桁架）** | ✅ **已实现并验证**：`TrussCorotational`（大位移小应变，材料刚度 + **几何刚度** `N/l·(I−n⊗n)`）。解析切线 vs 数值切线 < 1e-5 ✅；von Mises 桁架 vs 解析平衡 1e-8 ✅；几何效应 43% ✅ |
| **板壳单元** | ✅ **已实现并验证**：`Shell4` = Q4 膜 + **MITC4** 板弯曲（协变剪应变边中点采样，**无剪切锁死**）+ 钻孔自由度 + 全局坐标变换。简支方板对 `0.00406qL⁴/D` 6% 内、悬臂板条 5% 内、刚体运动零内力 ✅ |
| **纯板/纯膜（含三角）** | ✅ **已实现并验证**（P4.1/P4.2/P4.2b）：`plate4`/`membrane4`（四边形，被抑制项精确 0）、**倾斜面自动结点局部基**（任意平面朝向，线性静力 + 模态）、`plate4_corotational`/`membrane4_corotational`（非线性静力 + 弧长）、**三角 `plate3`/`membrane3`（DKT/CST）+ 共旋三角版**。简支方板（DKT 三角 n=8）0.90%、悬臂板条 0.84%、倾斜面静力/模态与水平参照 <1e-9、旧模型位模式逐位不变 ✅ |
| **P5b 三维 J2 塑性** | ✅ **已实现并验证**：径向返回映射 + 一致切线（数值差分，构造上精确）、`Hex8J2` 单元。**位移控制单轴判据**：解析应变场（εz=0.034、侧向 −0.0167）→ 顶面内力 = σ·A **误差 0** ✅ |
| **P5.2b 实体材料非线性** | ✅ **已实现并验证**（`hex8_j2` 接线）：`addHex8J2` / `Model::add_hex8_j2`；只进 `solveNonlinear` / `solveNonlinearIncremental` / `solveArcLength`（其余路径显式 `NOT_IMPLEMENTED`）；`solidStresses` 用**已提交塑性状态**并输出 `equivalentPlasticStrain`；**修正 J2 状态**（塑性应变张量 → 卸载/反向/循环正确）。基准：单轴理想塑性 σ=fy（5e-16）、硬化 σ=E(fy+Hε)/(E+H)（2e-16）、循环卸载斜率 E + 反向屈服（1e-15）、失败步**逐位回滚**、悬臂实体塑性网格收敛、旧模型位模式对 `2bcfd0f` 逐位不变 ✅ |
| **P5a 材料非线性（1D）** | ✅ **已实现并验证**：`Plastic1D`（各向同性硬化 + 隐式返回映射 + **一致切线**）、`TrussPlastic` 单元、**Newton 框架**（载荷增量 + 残差/能量双判据 + 自动折半 + 状态回退/提交）。弹塑性杆位移对解析解 1e-8 ✅ |
| **P6 瞬态动力** | ✅ **已实现并验证**：Newmark-β 平均加速度法 + Rayleigh 阻尼；荷载用时间序列（常量/线性/简谐）描述。SDOF 阶跃响应对解析解 ✅、能量守恒 < 1e-6 ✅、阻尼衰减对理论 ✅ |
| **P3 模态分析** | ✅ **已实现并验证**：子空间迭代 + 无质量自由度隐式静力凝聚（框架转动 DOF 无质量）；自带 Jacobi 小型特征解。SDOF **精确 1e-10**、悬臂/简支/轴向杆 2–3% |
| **P2 连续体单元** | ✅ **已实现并验证**：`Quad4`(2×2 Gauss, 平面应力/应变)、`Tri3`、`Hex8`(2×2×2)、`Tet4`；**patch test 通过**（畸变网格精确重现常应变）+ 单轴拉伸精确 + 收敛性检验 |
| **指定位移** | ✅ 支持非零约束（支沉降/温度/patch test），耦合项自动移到右端项；wasm `setConstraint` |
| **弹簧支座** | ✅ `add_spring`（`addSpring`）：k 加到自由度对角，反力含弹簧力 `±k·u`；与约束冲突显式拒绝 |
| **线性 Link** | ✅ `Link`（`addLink`）：零长度两节点、**全局坐标** 6 自由度对角刚度，端力 12 元组；`k=0` = 不连接 |
| **P1.5 框架内核** | ✅ **已实现并验证**：`Frame2D`(Euler+Timoshenko)、`Frame3D`(12×12 空间刚架)、端部释放（**frame3d 每端 6 个独立开关、共 12 个**：轴力/两向剪力/扭矩/两向弯矩；静力凝聚 + 机构限制 + 释放端 `u_b` 端位移出口；见 [docs/frame3d-releases.md](./docs/frame3d-releases.md)）、梁上均布荷载、自重与集中质量；8 个解析解基准 + 3 个整体平衡 + 正定性检查全过 |
| **性能基线** | ✅ **已实测**（见 [PERF.md](./PERF.md)）：wasm/native **0.65–1.68×**；浏览器可用规模 —— 桁架 10 万 DOF / 2D 框架 1 万 DOF / 3D 框架 5 千 DOF |
| **求解器** | ✅ 四种可选：稀疏 LU（COLAMD）｜**对称稀疏 LDL^T + 节点最小度排序**（框架类快 **2.5–3.6×**）｜AMG-PCG（RS/SA）｜节点块 AMG（实验） |
| P2 2D/3D 连续体 | ⬜ `Quad4`/`Hex8`/`Tri3`/`Tet4` |
| P3 模态 | ✅ 子空间迭代 + 隐式静力凝聚（wasm: `solveModal`） |
| P4 非线性静力 | ⬜ Newton + 共旋 + 总 Lagrangian |
| P5 材料非线性 | ⬜ 1D 弹塑性 + von Mises J2 |
| P6 瞬态动力 | ✅ Newmark-β 平均加速度 + Rayleigh（wasm: `solveTransient`） |
| P7 WASM 封装 | 🟡 绑定层可用（`FemModel`/`StaticResult`），批量接口与 TS 类型包装待补 |
| P8 对拍与发布 | ⬜ OpenSees 对拍、10 万 DOF 基准、npm 发布 |

---

## 测试算例与基准验证结果

当前全仓自动化测试基线：`cargo test --workspace` **737 passed / 0 ignored**，另含 `fem-wasm` `wasm32` 测试（`cargo test -p fem-wasm --target wasm32-unknown-unknown`，13 个 `#[wasm_bindgen_test]` + 19 个原生 `#[test]`）与 **32 个** Node.js WASM 端到端冒烟脚本（`scripts/smoke-*.mjs`）。以下汇总各专业分析路径与单元类型的代表性解析解 / 参考解验证结果：

### 1. 线性静力、框架端部释放、弹簧、指定位移与 Link

| 算例 | 解析解 / 参考解 | 实测结果 / 误差 | 说明 |
|---|---|---|---|
| 桁架 / 2D·3D 框架 8 项经典解析基准 | Euler–Bernoulli / Timoshenko 挠度与内力 | 全项通过，整体平衡 `ΣR + ΣF = 0` | 含均布荷载、自重、集中荷载 |
| `Frame3D` 12 开关端部释放（含悬臂端释放） | Timoshenko 挠度、释放端内力 = 0 | 端内力精确为 0，挠度/转角对解析 | 详见 [docs/frame3d-releases.md](./docs/frame3d-releases.md) |
| 轴向杆一端固定、另一端强制位移 `δ` | 反力 `R = -EAδ/L` | 相对误差 **< 1e-12** | 指定位移与反力口径验证 |
| 两跨连续梁中支座沉降 `δ` | 中支座反力 `R = -6EIδ/L³` | 相对误差 **< 1e-10** | 支座沉降静力验证 |
| 悬臂梁端部竖向弹簧承受 `P` | 端位移 `P/(k + 3EI/L³)` | 相对误差 **< 1e-10** | 节点弹簧刚度与反力验证 |
| 零长度 `Link`（平动 `k3 = k` / 转动 `k6 = kθ`） | 与节点弹簧等价；`T = kθ·Δθ` | 相对误差 **< 1e-14** | 12 分量端力平衡 |
| 梁 + 端部弹簧 + 中支座沉降组合 | 线性叠加原理 | 逐分量 **< 1e-12** | 复合边界条件验证 |
| 非线性 `frame3d` + 均匀升温自由膨胀 | `u = α·ΔT·L = 1.2e-3 m` | `1.200000000e-3 m`（相对误差 **0**） | 详见 [docs/audit-nonlinear-load-double-counting.md](./docs/audit-nonlinear-load-double-counting.md) |

### 2. 板壳与纯板 / 纯膜单元（四边形 MITC4/Q4 & 三角形 DKT/CST）

| 算例 | 解析解 / 参考解 | 实测结果 / 误差 | 说明 |
|---|---|---|---|
| 简支方板受均布荷载（`Shell4` MITC4） | Navier 解 `0.00406 qL⁴/D` | **< 6%**（无剪切锁死） | 四边形厚薄板通用 |
| 简支方板受均布荷载（`plate3` DKT，n=8） | Navier 解 `0.00406 qL⁴/D` | **0.90%** | 三角形板单元 |
| 悬臂板条（`Shell4` / `plate3`） | 梁板解析解 | `Shell4` **< 5%**；`plate3` **0.84%** | 弯曲收敛检验 |
| 倾斜纯板（法向 `(1,1,1)/√3`，4×4 / 10×10） | 与水平参照模型一致 | 4×4 相对 **0**；10×10 相对 **3.53e-13** | 倾斜面自动结点局部基（[docs/plate-membrane.md](./docs/plate-membrane.md)） |
| 倾斜纯板 6 阶模态频率 vs 水平参照 | `f1 = 9.269478794 Hz` | **< 1e-8**（振型旋回全局） | 倾斜面动力一致性 |
| 倾斜纯膜面内位移 vs 水平参照 | 逐结点局部坐标一致 | `max|Δ| = 1.016e-20` | 局部基自动约束面外自由度 |
| 纯膜均匀升温 `Δt = 30 K` 全约束 | `σ = -EαΔt/(1-ν) = -1.028571e8 Pa` | 相对误差 **1.45e-16** | 膜热应力基准 |
| 板 / 膜刚体转动（4 组任意轴/角，含 143°） | 零内力 | `max|f| ≤ 1e-9·‖K‖·|u|` | 共旋客观性判据 |
| 悬臂板条大挠度：共旋 vs 线性（16 段） | 几何非线性大挠度显著差异 | 线性 `-1.859093` → 共旋 `-1.976929`（**+6.34%**）；倾斜/竖直与水平 **< 1e-7** | `plate4_corotational` / `plate3_corotational` |

### 3. 连续体与三维实体单元（`Quad4` / `Tri3` / `Hex8` / `Tet4` / `Hex8TL` / `Hex8J2`）

| 算例 | 解析解 / 参考解 | 实测结果 / 误差 | 说明 |
|---|---|---|---|
| `Quad4` / `Tri3` / `Hex8` / `Tet4` Patch Test | 畸变网格精确重现常应变场 | **精确通过** | 单元完备性与协调性 |
| `Hex8TL` 30° 刚体转动（总 Lagrangian） | 零内力 | `max|R| = 1.0e-5 N`（对比线性 `4.8e10 N`） | 大转动客观性验证（[docs/solid-elements.md](./docs/solid-elements.md)） |
| `Hex8TL` 单轴大变形 & 变分一致性 | `(1+ε)·S_zz·A`；内力=能量梯度、切线=内力差分 | 单轴解析 **< 1e-12**；梯度/切线 **< 1e-8** | 完整 `B = B_L + B_NL` |
| `Hex8TL` 悬臂大挠度（`PL²/EI = 3`）vs Elastica | `w = 6.032534 m` | `nx=8/12/16` 实测收敛阶 `p=1.50`，Richardson 外推 **6.032534 m（0.00%）** | 几何非线性实体基准 |
| `Hex8` / `Tet4` 面压力（立方体 1 MPa） | 合力 `q·A`，反力 `-1.000000e6 N` | 相对误差 **1.2e-16**，`σxx = 1 MPa` | 六面体 6 面与四面体 4 面 |
| `Hex8` / `Tet4` 均匀温度（自由 / 单轴 / 全约束） | 自由零应力；单轴 `-EαΔt`；全约束 `-EαΔt/(1-2ν)` | 位移 **< 1e-10**；单轴 `-9.60e7 Pa`、全约束 `-1.50e8 Pa` | 实体热力学验证 |
| 实体-梁刚接（`addRigidLink` MPC） | 与连续梁逐分量一致，`M = P·L/2 = 5.000e5 N·m` | 位移偏差 **0**，挠度 **0%** | 混合自由度连接 |

### 4. 几何非线性、弧长法与材料非线性（1D & 3D J2 塑性）

| 算例 | 解析解 / 参考解 | 实测结果 / 误差 | 说明 |
|---|---|---|---|
| `TrussCorotational` von Mises 桁架 | 解析平衡方程（几何效应 43%） | 平衡 **< 1e-8**，解析 vs 数值切线 **< 1e-5** | 大位移共旋桁架 |
| 2D / 3D 共旋梁柱纯弯大转动（`θ = 1 rad`） | 端部弯矩成精确圆弧（曲率 `M/EI`） | 60° / 0.6 rad 刚体零内力，圆弧解析全过 | 2D / 3D 大转动梁柱 |
| 弧长法（Crisfield）求解 `Hex8TL` 30 步 | `λ = 1` 处与非线性静力一致 | `w = 1.907021 m` vs `1.911014 m`（**0.2%**） | 路径跟踪越过 `λ = 1` |
| `TrussPlastic` 1D 各向同性硬化杆 | 弹塑性解析位移 | 相对误差 **< 1e-8** | Newton 增量 + 自动折半 |
| `Hex8J2` 单轴理想塑性 / 线性硬化 | `σ = fy` / `σ = E(fy+Hε)/(E+H)` | 理想塑性 **5e-16**；硬化 **2e-16** | 径向返回映射 + 一致切线 |
| `Hex8J2` 拉-卸-压循环（`5e-3 → 3e-3 → -5e-3`） | 卸载斜率 `E`、`εp` 不变、反向屈服 | 卸载 **1e-15**；反向 `σ`/`εp` **1e-15 / 8e-16** | 塑性应变张量修正 + 失败步逐位回滚 |
| `Hex8J2` 悬臂实体塑性（`2.0·P_lim`） | 塑性显著柔化 + 网格收敛方向正确 | 细网格 `w = 0.2623 m` vs 弹性 `0.1399 m`（**+87%**） | 详见 [docs/solid-elements.md](./docs/solid-elements.md) |

### 5. 模态、屈曲与瞬态动力（Newmark-β）

| 算例 | 解析解 / 参考解 | 实测结果 / 误差 | 说明 |
|---|---|---|---|
| 模态分析（SDOF / 悬臂梁 / 简支梁 / 轴向杆） | 理论固有频率 `ω = √(k/m)` 等 | SDOF **1e-10**；连续体/框架 **2–3%** | 子空间迭代 + 无质量 DOF 静力凝聚 |
| 特征值屈曲（铰接柱 / 悬臂柱 / 3D 框架柱 / 简支方板） | `π²EI/L²`、`π²EI/(4L²)`、`4π²D/L²` | 铰接柱 **< 2%**；方板与 3D 柱全部通过；纯拉显式报错 | 接续静力 / 组合 / 非线性内力状态 |
| 瞬态动力 Newmark-β（SDOF 阶跃与阻尼衰减） | 理论阶跃响应与 Rayleigh 阻尼包络 | 对解析解通过，无阻尼能量守恒 **< 1e-6** | 平均加速度法 + 常量/线性/简谐时程 |

### 6. WASM 性能基线与回归稳定性

| 算例 / 指标 | 模型规模 | 实测耗时（浏览器 WASM） | 说明 |
|---|---|---|---|
| 1D / 2D 桁架网格线性静力 | **100,000 DOF** | **1.2 s** | 填充率 ~1.33，wasm/native 0.65–1.68× |
| 2D 框架网格（对称稀疏 LDLᵀ） | **30,000 DOF** | **16 s**（1 万 DOF 约 2.6 s） | 相对稀疏 LU 提速 **2.5–3.6×** |
| 3D 空间框架网格（对称稀疏 LDLᵀ） | **9,600 DOF** | **1.1 s**（5 千 DOF 约 0.8 s） | 详见 [PERF.md](./PERF.md) |
| 旧模型位级回归（WASM & Native） | 7 组板壳 + 8 组实体旧模型哈希 | 相对 `2bcfd0f` **逐位不变（0 bit diff）** | 严格 IEEE754 可复现保证 |

### 已踩过的 10 个坑（写进 Code Review 清单）

**内核/装配层**

1. **CSC 跨列误合并** —— 会把下一列首项并进上一列，**矩阵静默变错**。
2. **`SparseLu` 只吃完整矩阵的 CSC** —— 对称半存储会被当上三角求解，**静默给错答案**。
3. **约束自由度的 RHS 未清零** —— 荷载落在固定节点上时位移 = 荷载值（自重工况出现 1925 m）。
4. **反力平衡误把"等效节点荷载"当真实外力** —— 简支梁反力 68750/31250（应 50000/50000）。

**框架单元层**

5. **轴向/扭转刚度块符号全写成 `+`** —— 刚体平移产生内力。
6. **局部刚度乘了全局位移** —— 斜杆/竖柱内力全错，**而位移完全正确**。
7. **转置写反**（`transpose_mul(Tᵀ,·)` 实得 `T·f`）—— 内部力被旋转错，水平构件侥幸通过。
8. **反力符号约定** —— 定为 `R = Σf_int − F_applied`（支座对结构的作用力）。

**WASM 层**

9. **`wasm-bindgen` 不支持 `usize` 跨界** —— 统一用 `u32`。
10. **`strip = true` 破坏 wasm 特性检测** —— 体积优化交给 wasm-opt。

### 静力分析的正确性判据金字塔（每个新单元都必须配齐）

| 层次 | 检验什么 | 能抓出什么 |
|------|---------|-----------|
| 1. 位移 | 刚度矩阵对不对 | 单元刚度、装配、约束 |
| 2. 单元内力 | 坐标系与变换对不对 | 局部/全局混用、转置错误 |
| 3. **整体平衡** | 反力对不对 | 内力/反力的一切系统性错误 |
| 4. **解析解对照** | 公式对不对 | 单元理论、端部释放、分布荷载 |

> 只做第 1 层会漏掉大量 bug —— 上面 5 个框架缺陷全部通过了位移检验，却被第 2–4 层抓住。

## 弹簧支座、指定位移与线性 Link（bio 接线约定）

### API 一览

| 内核 | wasm | 语义 |
|------|------|------|
| `Model::set_constraint(node, comp, value)` | `setConstraint(node, comp, value)` | 把该自由度**强约束**到 `value`；`0` 即固定（`fix` / `fixNode` 是它的特例） |
| `Model::fix(node, &[...])` | `fixNode(node, comps[])` | 约束为 0（内部逐分量调用 `set_constraint`） |
| `Model::add_spring(node, comp, k)` | `addSpring(node, comp, k)` | 该自由度到地面的弹簧（`k > 0`；多次添加**并联**累加） |
| `Link::new(id, n1, n2, [k1..k6])` | `addLink(id, n1, n2, k1..k6)` | 零长度两节点、全局坐标 6 自由度对角刚度的线性连接 |

### 单位与符号（bio 侧必读）

* **指定位移**：沿该自由度的**全局正方向**，平动 m、转动 rad。
  竖向沉降若按"向下为正"定义，而全局 Z（或 2D 的全局 y）向上，则要**取负号**：
  向下沉降 `δ` → `setConstraint(node, 2, -δ)`（3D 全局 Z）或 `(node, 1, -δ)`（2D 全局 y）。
* **弹簧刚度**：平动 `comp = 0/1/2` → **N/m**；转动 `comp = 3/4/5` → **N·m/rad**。
  与 bio 的 `Restraint.springs` / `Support.springs`（6 分量）一一对应，可直接逐分量循环传入。
* **Link 的 6 个刚度**：`k1..k3` 是**全局 X/Y/Z 平动**刚度（N/m），
  `k4..k6` 是**绕全局 X/Y/Z 的转动**刚度（N·m/rad）。力矩正方向按**右手定则**；
  两节点相对转角 `θ2 − θ1` 的符号决定扭矩方向。

### 反力口径（推导见 `analysis.rs` 的 `LinearResult::reactions`）

对任意自由度 `d`，节点平衡 `F_applied[d] + R[d] − Σ f_int[d] = 0`，故

```text
R = Σ f_int − F_applied        // 支座对结构的作用力（固定支座、指定位移支座、弹簧支座统一）
```

* **指定位移不改变这个式子**：约束只把该行换成 `u_d = value`，耦合项移到右端，
  求解后节点平衡仍然成立 → 沉降支座反力同样正确
  （轴向杆例：固定端 `R = −EAδ/L`；两跨梁中支座 `R = −6EIδ/L³`）。
* **弹簧不是单元、不产生 `f_int`**，节点平衡多出 `−k·u_d` 一项，于是
  `R = Σ f_int − F_applied = −k·u_d`（**地面经弹簧作用在结构上的力**）。
* 同时提供 `spring_forces`（wasm `springForces`）`= k·u`：
  **与位移同号**，即**结构作用在弹簧/地面上的力**（工程设计里"弹簧反力"的惯用口径）。
  弹簧自由度上恒有 `spring_forces[d] = −reactions[d]`。
* 全模型平衡校核：`Σ reactions = −Σ F_applied`（含弹簧支座、含指定位移）。

### `k = 0` 的语义

* **节点弹簧**：`add_spring(..., 0.0)` 是**无操作**（不连接），便于把 6 分量刚度向量
  原样循环传入；
* **Link**：`k_c = 0` 表示该分量**不连接**（**不是**无穷大刚度）。
  ⚠️ 若某个自由度既没有 Link 刚度、也没有其它单元/约束提供刚度，整体矩阵会**奇异**
  （明确报 `MATRIX_SINGULAR`）—— 必须由其它单元或约束补上刚度；
* **约束 + 弹簧**：同一自由度既约束又加弹簧 → 显式报 `INVALID_MODEL`
  （约束了还加弹簧在物理上矛盾），两个设置方向都拒绝。

### 数值提示：不要用大刚度模拟刚接

Link（与节点弹簧）常被用来表达弹性连接。**不要**用 `k = 1e15` 之类的大刚度
模拟刚性连接：与相邻单元刚度的量级差过大会把整体刚度矩阵的条件数恶化到
`1e8` 以上，求解精度与迭代法（AMG-PCG）收敛都会受损。
**经验上弹性连接刚度与相邻构件刚度的量级差不超过 3 个数量级**；
真正的刚接请**共用节点**（固结），而不是大刚度 Link。

### 与各分析路径的兼容性

| 路径 | 指定位移 | 节点弹簧 | Link |
|------|---------|---------|------|
| `solve_linear` / `solve_linear_with`（含自重） | ✅ | ✅ | ✅ |
| `solve_linear_ldlt` | ✅ | ✅ | ✅ |
| `solve_linear_iterative`（AMG-PCG） | ✅（普通 AMG 路径；节点块 AMG 显式拒绝非零指定位移） | ✅ | ✅ |
| `solve_modal`（模态） | 固定自由度剔除；弹簧/Link 只加刚度、**不加质量** | ✅ | ✅ |
| `solve_transient`（时程） | 初始条件按 `u₀ = 0`（指定位移不自动变成初始条件） | ✅ | ✅ |
| `solve_buckling`（屈曲） | ✅（可作为参考工况的一部分） | ✅（参与 K） | ✅（Link 的几何刚度按 0 处理：弹簧无轴力） |
| `solve_static_nonlinear`（Newton） | ⛔ 非零指定位移显式拒绝 | ⛔ **不包含**（Newton 装配只遍历单元） | ✅（作为单元参与） |

### Link 的端力

`solveStatic().elementForces` 中 Link 给出 **12 元组**，顺序
`[Fx1,Fy1,Fz1,Mx1,My1,Mz1, Fx2,Fy2,Fz2,Mx2,My2,Mz2]`，全部是**全局分量**，
符号与其它单元一致（**节点作用在单元上的力**）；节点2 一侧与节点1 **等值反号**。

### 验收数值（`cargo test -p fem-core`，2026-11-21）

| 指标 | 解析/参考 | 实测误差 |
|------|-----------|---------|
| 轴向杆一端固定、另一端强制位移 δ 的反力 | `EAδ/L` | < 1e-12 |
| 两跨连续梁中支座沉降 δ 的反力 | `6EIδ/L³` | < 1e-10 |
| 悬臂梁端部竖向弹簧承受 P 的端位移 | `P/(k + 3EI/L³)` | < 1e-10 |
| Link `k3 = k` 与节点弹簧等价 | 位移/反力逐位一致 | < 1e-14 |
| Link `k6 = kθ` 传递扭矩 | `T = kθ·Δθ` | < 1e-14 |
| 梁 + 端部弹簧 + 中支座沉降 | 线性叠加 | 逐分量 < 1e-12 |

## 性能一句话

**WASM 适合跑这个内核**：wasm/native 时间比 0.65–1.68×，内存远未触及 4 GB 上限；
真正的瓶颈是**稀疏直接法的填充率**（2D 框架网 26.6×），而非 wasm 本身。

已通过**对称 LDL^T**把框架类的分解时间压到原来的 1/2.5–1/3.6：
浏览器里 3 万自由度 2D 框架从 40 s 降到 **16 s**，9.6 千自由度 3D 框架从 3.9 s 降到 **1.1 s**。
浏览器内可用规模：桁架 10 万自由度（1.2 s）/ 2D 框架 3 万自由度（16 s）/ 3D 框架 1 万自由度（1.1 s）。
详见 [PERF.md](./PERF.md)。

## 许可

本项目采用 **[MIT License](LICENSE)** 开源许可。

本项目为独立实现，不包含 OpenSees 的任何代码。
有限元公式依据公开教材（Hughes / Taylor & McKenna / Bathe）实现。
