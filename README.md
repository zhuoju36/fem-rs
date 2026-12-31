# fem-rs

简体中文 | [English](README.en.md)

[![CI](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/coverage.json)](docs/coverage.md)
[![tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/tests.json)](#测试算例与基准验证结果)

**纯 Rust 高性能结构有限元内核 → Native Sidecar / WebAssembly → TypeScript**

> **性能亮点（纯 Rust 零 C/Fortran 依赖，单机实测全面领先官方 C++ OpenSees 3.8.0）**：
> - **67,500 DOF 2D 框架静力**：纯求解 **220–258 ms**（含全量 44,700 根杆件内力与反力恢复 **344 ms**），峰值内存 **99.3 MB** —— 相比 OpenSees 3.8.0 最快求解器 `SparseSYM`（`969 ms / 161 MB`）提速 **2.8×–4.4×**、省 **38%–58%** 内存；
> - **21,600 DOF 3D 空间框架静力**：纯求解 **50–68 ms**（含全量端力 **91 ms**），峰值内存 **28.0 MB** —— 比 OpenSees `SparseSYM`（`291 ms / 74.7 MB`）快 **3.2×–5.8×**、省 **62.5%** 内存；
> - **10,800 DOF 模态分析（前 10 阶）**：**395 ms**（vs OpenSees ARPACK `671 ms`，**1.7×**，频率 8 位一致）；
> - **500 步 Newmark-β 动力时程**：**73 ms**（vs OpenSees `SparseSYM -factorOnce` `542 ms`，**7.4×**，末态位移 11 位一致）。
> - 详见下方 **[性能与 OpenSees 3.8.0 横向实测对比](#性能与-opensees-380-横向实测对比)**，一键可复现。

已支持：**桁架 / 2D 框架 / 3D 空间刚架 / 平面单元(Quad4,Tri3) / 实体单元(Hex8,Tet4)**，
**静力线性 · 模态分析 · 瞬态动力（Newmark）· 非线性瞬态（HHT-α + Newton）· 稳态谐波 · 材料非线性（1D 塑性 / 3D J2 塑性 / Link 本构）· 几何非线性（共旋 / Total Lagrangian）· 弧长法 · P-Δ · 施工阶段 · 屈曲分析**，
单元覆盖 **杆、索/悬链线、框架、平面、实体、板壳**，
含端部释放（**frame3d 每端 6 个独立开关，共 12 个**，见 [docs/frame3d-releases.md](./docs/frame3d-releases.md)）、均布荷载、自重、指定位移（支座沉降）、**节点弹簧支座**、**Link（线性扩展 + 非线性本构：多线弹性/塑性、Gap、Hook、Damper、Wen、橡胶/摩擦摆隔震器）**、集中质量，内置自研**左视超节点 `LDLᵀ` + 商图 AMD 降填充排序**，并支持**线性静力多工况批量求解**（一次分解 + 多列 RHS：WASM `FemStaticBatch` / sidecar `solve.batch`，见 [ADR-0003](./docs/adr/0003-linear-multi-rhs-batch.md)）；原生可作高速计算引擎，亦可直接编译为轻量 WASM 在浏览器内运行十万自由度分析（详见 [ADR-0002](./docs/adr/0002-link-suite-and-nonlinear-dynamics.md)）。

用 Rust 编写的一个范围收敛的结构有限元内核，可编译为 WebAssembly，供 JS/TS 直接调用，亦可编译为本地使用的高性能有限元分析内核。

> 完整设计、里程碑、验收标准与风险登记册见 **[ROADMAP.md](./ROADMAP.md)**。

---

## 可行性与高性能架构

1. **纯 Rust 自研超节点稀疏直接法，零外部 C/Fortran 依赖。**
   - `fem-linalg` 内置纯 Rust **左视超节点 `LDLᵀ`（Supernodal Left-Looking `LDLᵀ`）** 与 **商图近似最小度（Quotient-Graph AMD，含超变量合并与装配树后序遍历）**，同一超节点多列共享 `u32` 行索引、原地散射免副本、4 列展开连续 SIMD 块更新，同时支持 SPD 与带负主元的对称不定切线刚度；
   - 通用非对称稀疏 LU 与 AMG 迭代则由纯 Rust [`algebra_linear`](https://crates.io/crates/algebra_linear) 2.1.1 提供，原生与 `wasm32` 共用同一份代码。

2. **符号分解复用 + 零拷贝装配 + 原生子空间并行。**
   - `LdltSymbolic` 一次分析即可缓存消去树、超节点划分与 CSC→`l_val` 直接散射表，非线性 Newton、弧长法、施工阶段与 P-Δ 迭代中直接跳过重复符号分析；
   - 装配采用零拷贝分桶 CSC（`CooAssembler::into_csc`）+ 对称下三角直装，模态/屈曲子空间迭代在原生端使用零依赖 `std::thread::scope` 并行回代与矩阵乘，WASM 端自动回退单线程零体积膨胀。

3. **wasm32 的 f64 是严格 IEEE754**，无 x87、无 FMA、无向量化重排 →
   **结果位级可复现**，比 native x86 更适合作为回归基准。

## 可靠性

1. 与成熟的开源库（如OpenSees）严密对拍检验

2. 现代构建方式，自动化测试质量保证

3. 大量成熟算例检验，确保计算证确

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

## 测试算例与基准验证结果

当前全仓自动化测试基线：`cargo test --workspace` **1037 passed / 0 ignored**，另含 `fem-wasm` `wasm32` 测试（`cargo test -p fem-wasm --target wasm32-unknown-unknown`，21 个 wasm32 测试）与 **32 个** Node.js WASM 端到端冒烟脚本（`scripts/smoke-*.mjs`）。以下汇总各专业分析路径与单元类型的代表性解析解 / 参考解验证结果：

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

### 4b. 正交各向异性本构与一/二/三维单元（`Orthotropic2D/3D` & `BimodularElastic1D`）

* **材料本构**：`Orthotropic2D`（工程 4 常数 + 平面应变可选面外参数 `e3/nu13/nu23` + `[alpha1, alpha2]`，支持任意主轴转角）、`Orthotropic3D`（独立 9 常数 + Sylvester 正定性校核 + `[alpha1, alpha2, alpha3]`，支持欧拉角 / 显式右手正交基 `mat_axes` 旋转）与 `BimodularElastic1D`（一维双模量受拉/受压异性弹性）。
* **覆盖单元**：1D（`Frame3D` 解耦剪切 `G_y / G_z / G_torsion`、`Frame3DCorotational`、`TrussPlastic` 双模量）、2D（`Quad4` / `Tri3` / `Shell4` MITC4 解耦横剪 `G13/G23` 与完整 `D16/D26` / `Shell3` / `Plate*` / `Membrane*` / `TensionMembrane4` 及对应共旋壳/板/膜）、3D（`Hex8` / `Tet4` / `Hex8TL` 及实体局部应力恢复）。
* **跨界接口**：`fem-wasm` 提供 `addTrussBimodular`、`setFrame3DOrthoShear`、`setElementShearModulus`、`setElementOrthotropic2D`、`setElementOrthotropic3D`；`femrs --sidecar` JSON 协议已内置兼容字段。

### 4c. 弹性悬链线索单元（`CatenaryCable`，ADR-0001）

* **单元能力**：2D / 3D 弹性悬链线索单元（[`docs/adr/0001-catenary-cable-element.md`](./docs/adr/0001-catenary-cable-element.md)），支持沿无应力弧长的全局比例均布荷载 `distributed_load` 与恒定自重/死荷载 `dead_load`、单元内部局部牛顿协调求解与精确解析柔度求逆一致切线刚度 `K_t = J⁻¹`、无荷载直线退化与弧长垂度采样（`sample_points`）。
* **基准验证**：Irvine 水平与不等高弹性悬链线解析解对拍（水平张力 `H` 与跨中垂度 `< 1e-10`）、3D 斜悬链线中心差分切线验证（`< 1e-7`）、4/16/64 段直线 `Cable` 向单根 `CatenaryCable` 收敛对照（`< 1e-3`）及整体平衡 `ΣR + ΣF + ΣW = 0`。
* **跨界接口**：`fem-wasm` 提供 `addCatenaryCable` / `addCatenaryCableFromStrain` / `setCatenaryDistributedLoad` / `catenaryResults` / `sampleCatenaryPoints`；`femrs --sidecar` 协议 v2 已暴露同口径 op 与 `query(kind="catenary")`。
* **施工阶段**：`CatenaryCable` 可在非线性施工阶段按阶段激活；出生时按实际安装弦长重算无应力原长，并把本阶段自重写成沿无应力弧长的恒定分布死荷载（`StagedFemModel.addCatenaryCable*` / `setCatenaryDistributedLoad`）。施工阶段端力随内核阶段结果导出；原生侧车的 staged 程序暂未接 catenary。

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

## 性能与 OpenSees 3.8.0 横向实测对比

![fem-rs vs OpenSees 3.8.0 性能与内存对比](docs/images/benchmark-vs-opensees.png)

在同机环境（AMD EPYC 9754 2 vCPU，Linux x86_64）下，使用完全一致的拓扑、截面、约束与荷载，将 `fem-rs`（`--profile release-native`，自研超节点 `LDLᵀ` + 商图 AMD）与官方 **OpenSees 3.8.0**（C++ 内核，通过外部 `openseespy` 调用，**仅计时 C++ 求解阶段，完全排除 Python 建模开销**）做了 4 大类能力全面对拍，且始终拿 **OpenSees 最快求解器**（从 `SparseSYM` / `UmfPack` / `Mumps` / `BandSPD` 中择优）作参照：

### 1. 线性静力分析（速度 & 峰值内存 RSS）

> 注：`fem-rs`「总耗时」包含**全量单元端力 + 支座反力恢复**（`frame-grid 150` 含 44,700 根杆件）；OpenSees `analyze(1)` 仅解出节点位移，与下表 `fem-rs`「纯求解 (`asm+sym+num`)」口径一致。

| 算例 | 自由度 | 位移精度对拍 | `fem-rs` 纯求解 / 总耗时 | OpenSees 3.8 最快 | OpenSees `UmfPack` | `fem-rs` 提速 |
|---|---:|---|---:|---:|---:|---:|
| `truss-chain 100k` | 100,000 | 9 位一致 | 88.7 / **256.6 ms** | 287.7 ms (`BandSPD`) | 445.0 ms | **1.1×（纯求解 3.2×）** |
| `truss-grid 150` | 45,000 | 11 位一致 | 32.8 / **82.9 ms** | 355.7 ms (`SparseSYM`) | 412.1 ms | **4.3×（纯求解 10.8×）** |
| `frame-grid 50` | 7,500 | 11 位一致 | 11.9 / **18.4 ms** | 35.5 ms (`SparseSYM`) | 48.4 ms | **1.9×（纯求解 3.0×）** |
| `frame-grid 100` | 30,000 | 11 位一致 | 72.0 / **99.3 ms** | 273.3 ms (`SparseSYM`) | 390.8 ms | **2.8×（纯求解 3.8×）** |
| **`frame-grid 150`** | **67,500** | **11 位一致** | **258.4 / 344.1 ms** | **968.6 ms** (`SparseSYM`) | 1,299.3 ms (`Mumps` 1,224 ms) | **2.8×（纯求解 3.7×）** |
| `frame3d-grid 40` | 9,600 | 9 位一致 | 24.1 / **34.9 ms** | 89.3 ms (`SparseSYM`) | 121.8 ms (`Mumps` 148 ms) | **2.6×（纯求解 3.7×）** |
| **`frame3d-grid 60`** | **21,600** | **9 位一致** | **67.5 / 91.3 ms** | **291.4 ms** (`SparseSYM`) | 432.6 ms (`Mumps` 458 ms) | **3.2×（纯求解 4.3×）** |

**独立进程峰值内存（VmHWM / RSS）：**

| 算例 | `fem-rs` | OpenSees `SparseSYM` | OpenSees `Mumps` | OpenSees `UmfPack` | 内存节省 |
|---|---:|---:|---:|---:|---:|
| **`frame-grid 150`** (67.5k DOF) | **99.3 MB** | 161.1 MB | 222.7 MB | 234.2 MB | **-38.4% ~ -57.6%** |
| **`frame3d-grid 60`** (21.6k DOF) | **28.0 MB** | 74.7 MB | — | 96.0 MB | **-62.5% ~ -70.8%** |

### 2. 模态、共旋非线性与 Newmark-β 动力时程

| 分析类型与算例 | 精度对拍 | `fem-rs` | OpenSees 3.8 最快 | `fem-rs` 提速 |
|---|---|---:|---:|---:|
| **模态前 10 阶** `frame-grid 40` (4,800 DOF) | `f₁/f₅/f₁₀` **8 位一致** | **165.2 ms** | 169.9 ms (`eigen`) | **1.03×** |
| **模态前 10 阶** `frame-grid 60` (10,800 DOF) | `f₁/f₅/f₁₀` **8 位一致** | **394.6 ms** | 671.1 ms (`eigen`) | **1.70×** |
| **共旋非线性** `10×15` 框 (20 步 / 60 it) | 顶层大位移 `~1.5e-5` | **39.7 ms** | 47.5 ms (`SparseSYM`) / 88.8 ms (`UmfPack`) | **1.20×**（vs UmfPack **2.24×**） |
| **共旋非线性** `15×20` 框 (20 步 / 60 it) | 顶层大位移 `~1.3e-5` | **87.6 ms** | 99.7 ms (`SparseSYM`) / 189.3 ms (`UmfPack`) | **1.14×**（vs UmfPack **2.16×**） |
| **Newmark-β 时程** `frame-grid 25` (500 步) | 末态位移 **11 位一致** | **73.4 ms** | 541.5 ms (`SparseSYM -factorOnce`) | **7.4×**（vs 默认 **27.4×**） |
| **Newmark-β 时程** `frame-grid 40` (200 步) | 末态位移 **11 位一致** | **95.1 ms** | 652.1 ms (`SparseSYM -factorOnce`) | **6.9×**（vs 默认 **30.0×**） |

### 复现命令（零 OpenSees 源码依赖）

```bash
# 1) 运行 fem-rs 原生高性能基准（crates/fem-cli/examples/bench_compare.rs）
cargo run -p fem-cli --profile release-native --example bench_compare -- all
cargo run -p fem-cli --profile release-native --example bench_compare -- rss_fg150
cargo run -p fem-cli --profile release-native --example bench_compare -- rss_f3d60

# 2) （可选）在独立虚拟环境中安装 openseespy 后运行同模型对拍脚本（scripts/bench-compare-opensees.py）
python3 -m venv .venv && .venv/bin/pip install openseespy
.venv/bin/python scripts/bench-compare-opensees.py all
.venv/bin/python scripts/bench-compare-opensees.py rss_fg150 SparseSYM
```

**浏览器 WASM 侧**：同一套纯 Rust 超节点 `LDLᵀ` 与商图 AMD 排序零修改直接编译到 `wasm32`，`[profile.release]` 保持 `opt-level = "z"` 控制体积，适合在浏览器内直接完成中大型结构交互式求解。历史演进详见 [PERF.md](./PERF.md)。

## 许可

本项目采用 **[MIT License](LICENSE)** 开源许可。

本项目为独立实现，不包含其他开源项目的任何代码。
有限元公式参考公开教材（Hughes / Taylor & McKenna / Bathe）实现。
