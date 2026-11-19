# femrs

**Rust 结构有限元内核 → WASM → TypeScript**

已支持：**桁架 / 2D 框架 / 3D 空间刚架 / 平面单元(Quad4,Tri3) / 实体单元(Hex8,Tet4)**，
**静力线性 · 模态分析 · 瞬态动力（Newmark）· 材料非线性（1D 塑性）· 几何非线性（共旋）· 屈曲分析**，
单元覆盖 **杆、框架、平面、实体、板壳**，
含端部释放、均布荷载、自重、指定位移/集中质量，四种求解器，浏览器内可跑十万自由度静力分析。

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
| **P4b 总 Lagrangian** | ✅ **已实现并验证**：`Hex8TL`（Green–Lagrange 应变 + 第二 PK 应力 + 材料/几何刚度）。**30° 刚体转动零内力**（客观性最强判据）✅、小变形极限对线性单元 1e-6 ✅、单轴大变形对解析 1e-6 ✅ |
| **共旋梁柱（3D）** | 🟡 **能量法实现**：以共旋局部变形构造应变能，内力/切线由能量数值微分。**三维刚体转动 0.6 rad 零内力**（客观性 ✅）、小挠度极限对线性 Frame3D ✅；大转动圆弧判据待修（初始构形数值切线秩亏） |
| **共旋梁柱（2D）** | ✅ **已实现并验证**：大位移大转动小应变，局部（轴向伸长 + 相对弦转角）→ 共旋内力，数值一致切线。**60° 刚体转动零内力**（客观性）、小挠度极限对线性 ✅、**θ=1 rad 端部弯矩成圆弧**（曲率 M/EI，端部位置对圆弧解析解）✅ |
| **屈曲分析** | ✅ **已实现并验证**：线性特征值屈曲 `(K + λK_g)φ = 0`，**接续参考工况的内力状态**（静力/组合/非线性结果均可作为输入）。铰接柱 `π²EI/L²` 2% 内、二阶模态、悬臂柱 `π²EI/(4L²)`、**3D 框架柱**、**简支方板 `4π²D/L²`**、纯拉工况明确报错 |
| **P4a 几何非线性（共旋桁架）** | ✅ **已实现并验证**：`TrussCorotational`（大位移小应变，材料刚度 + **几何刚度** `N/l·(I−n⊗n)`）。解析切线 vs 数值切线 < 1e-5 ✅；von Mises 桁架 vs 解析平衡 1e-8 ✅；几何效应 43% ✅ |
| **板壳单元** | ✅ **已实现并验证**：`Shell4` = Q4 膜 + **MITC4** 板弯曲（协变剪应变边中点采样，**无剪切锁死**）+ 钻孔自由度 + 全局坐标变换。简支方板对 `0.00406qL⁴/D` 6% 内、悬臂板条 5% 内、刚体运动零内力 ✅ |
| **P5b 三维 J2 塑性** | ✅ **已实现并验证**：径向返回映射 + 一致切线（数值差分，构造上精确）、`Hex8J2` 单元。**位移控制单轴判据**：解析应变场（εz=0.034、侧向 −0.0167）→ 顶面内力 = σ·A **误差 0** ✅ |
| **P5a 材料非线性（1D）** | ✅ **已实现并验证**：`Plastic1D`（各向同性硬化 + 隐式返回映射 + **一致切线**）、`TrussPlastic` 单元、**Newton 框架**（载荷增量 + 残差/能量双判据 + 自动折半 + 状态回退/提交）。弹塑性杆位移对解析解 1e-8 ✅ |
| **P6 瞬态动力** | ✅ **已实现并验证**：Newmark-β 平均加速度法 + Rayleigh 阻尼；荷载用时间序列（常量/线性/简谐）描述。SDOF 阶跃响应对解析解 ✅、能量守恒 < 1e-6 ✅、阻尼衰减对理论 ✅ |
| **P3 模态分析** | ✅ **已实现并验证**：子空间迭代 + 无质量自由度隐式静力凝聚（框架转动 DOF 无质量）；自带 Jacobi 小型特征解。SDOF **精确 1e-10**、悬臂/简支/轴向杆 2–3% |
| **P2 连续体单元** | ✅ **已实现并验证**：`Quad4`(2×2 Gauss, 平面应力/应变)、`Tri3`、`Hex8`(2×2×2)、`Tet4`；**patch test 通过**（畸变网格精确重现常应变）+ 单轴拉伸精确 + 收敛性检验 |
| **指定位移** | ✅ 支持非零约束（支沉降/温度/patch test），耦合项自动移到右端项 |
| **P1.5 框架内核** | ✅ **已实现并验证**：`Frame2D`(Euler+Timoshenko)、`Frame3D`(12×12 空间刚架)、端部释放（铰接/销轴，静力凝聚）、梁上均布荷载、自重与集中质量；8 个解析解基准 + 3 个整体平衡 + 正定性检查全过 |
| **性能基线** | ✅ **已实测**（见 [PERF.md](./PERF.md)）：wasm/native **0.65–1.68×**；浏览器可用规模 —— 桁架 10 万 DOF / 2D 框架 1 万 DOF / 3D 框架 5 千 DOF |
| **求解器** | ✅ 四种可选：稀疏 LU（COLAMD）｜**对称稀疏 LDL^T + 节点最小度排序**（框架类快 **2.5–3.6×**）｜AMG-PCG（RS/SA）｜节点块 AMG（实验） |
| P2 2D/3D 连续体 | ⬜ `Quad4`/`Hex8`/`Tri3`/`Tet4` |
| P3 模态 | ✅ 子空间迭代 + 隐式静力凝聚（wasm: `solveModal`） |
| P4 非线性静力 | ⬜ Newton + 共旋 + 总 Lagrangian |
| P5 材料非线性 | ⬜ 1D 弹塑性 + von Mises J2 |
| P6 瞬态动力 | ✅ Newmark-β 平均加速度 + Rayleigh（wasm: `solveTransient`） |
| P7 WASM 封装 | 🟡 绑定层可用（`FemModel`/`StaticResult`），批量接口与 TS 类型包装待补 |
| P8 对拍与发布 | ⬜ OpenSees 对拍、10 万 DOF 基准、npm 发布 |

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

## 性能一句话

**WASM 适合跑这个内核**：wasm/native 时间比 0.65–1.68×，内存远未触及 4 GB 上限；
真正的瓶颈是**稀疏直接法的填充率**（2D 框架网 26.6×），而非 wasm 本身。

已通过**对称 LDL^T**把框架类的分解时间压到原来的 1/2.5–1/3.6：
浏览器里 3 万自由度 2D 框架从 40 s 降到 **16 s**，9.6 千自由度 3D 框架从 3.9 s 降到 **1.1 s**。
浏览器内可用规模：桁架 10 万自由度（1.2 s）/ 2D 框架 3 万自由度（16 s）/ 3D 框架 1 万自由度（1.1 s）。
详见 [PERF.md](./PERF.md)。

## 许可

本项目为独立实现，不包含 OpenSees 的任何代码。
有限元公式依据公开教材（Hughes / Taylor & McKenna / Bathe）实现。
