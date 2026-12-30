# ADR-0002：Link 能力套件、单元阻尼、非线性时程与稳态谐波（v0.4.0）

- 状态：已采纳（2026-12-31）
- 版本：workspace `0.3.10` → `0.4.0`
- 共享契约：`bio/docs/plans/struct-link-suite-v10-implementation.md` §3/§4

## 背景

v10 结构文档需要 Link 的线性扩展（耦合矩阵、质量、局部轴、固定自由度、
频变属性）、逐自由度非线性本构、非线性瞬态以及稳态谐波。约束是**不破坏**
旧 `addLink` 与旧 `solveTransient` 的签名与既有模型数值（逐位不变）。

## 决策

### 1. 旧 API 逐位不变

旧 `Link::new` / `addLink` 的刚度、局部轴（SAP frame + Link Angle）与端力
口径保持不动；旧 `solveTransient` 在模型无单元阻尼时走原代码路径
（`ModalAssembly::damping = None`），结果逐位不变。`link.rs` 中与实现矛盾的
"全局轴"旧注释已更正（零长 `beta=0` 仍为全局轴，零长 `beta≠0` 绕全局 X）。

**0.4.0 旧模型数值兼容路径**：0.3.9/0.3.10 的装配（旧 `to_csc` → 分桶稳定排序）、
LDLᵀ（上视法 → 扁平/超节点）与排序（贪心最小度 → 商图 AMD）性能重构改变了旧
模型末位浮点；bio 的冻结基准来自 v0.3.8。为恢复旧模型逐位一致，凡模型**不含**
0.4.0 新增 Link 单元（`LinkEx` / `NonlinearLink`）时：

* 线性静力直接法/批量复用使用 v0.3.8 的整表排序 `CooAssembler::to_csc_legacy`
  （`constrained_coo` 的旧顺序）；
* 线性 LDLᵀ、模态、屈曲使用 `fem-linalg` 的 `legacy_ldlt`（v0.3.8 上视法）与
  `legacy_ordering`（v0.3.8 节点图最小度）；
* 屈曲使用 v0.3.8 子空间迭代（保留 0.3.9 的秩亏保护；满秩时该保护不触发）。

含 `LinkEx` / `NonlinearLink` 的新模型仍走当前优化实现。fem-rs 自身的位模式
基准（`plate_membrane_tri_legacy_bits` / `solid_p52b`）随之恢复为 v0.3.8 实测值，
并非放宽期望或掩盖变化。

### 2. `Element` trait 扩展（全部带默认实现）

`elastic_stiffness`、`damping`、`has_damping`、`set_velocity`、
`damping_force`、`tangent_damping`、`frequency_response`、
`is_nonlinear_link`、`link_kind`、`link_local_deformation`。
默认实现使所有既有单元行为不变。

线性装配改用 `elastic_stiffness`（默认转调 `tangent`，逐位不变）；线性瞬态
叠加 `C_elem`：`C_eff = C_elem + αM + β_R K`，无阻尼模型不进入额外路径。

### 3. 线性扩展 Link（`LinkEx` / `addLinkEx`）

- 局部 6×6 对角或耦合 `k`/`c`，`K_global = Rᵀ K_local R`；
- 非零长按 SAP frame + `beta`；零长缺省全局轴，显式 `axes` 可指定任意方向；
- `mass`/`rotInertia` 进集中质量（两端各半）；`weight` 为总自重（N），
  `self_weight(g≠0)` 按全局 −Z 各半施加；
- `fixed[d]` 通过**模型 MPC**（`u2[d] = u1[d]`）实现而非大刚度；该方向单元
  矩阵行/列清零。MPC 只在支持 MPC 的分析可用；模态/瞬态/非线性路径会显式
  拒绝（`NOT_IMPLEMENTED`），不静默忽略；
- `pDelta` 四项 `[PDM2I,PDM2J,PDM3I,PDM3J]` 已解析但几何刚度**未实现**，
  非零时显式 `NOT_IMPLEMENTED`；
- `frequencyDependent` 的 6×6 复 K/C 矩阵供稳态谐波使用，频率间线性插值。

### 4. 非线性 Link（`NonlinearLink` / `addNonlinearLink`）

逐自由度 `effectiveStiffness/effectiveDamping` 供线性分析；非线性分析用
本构。已实现：

- `multi-linear-elastic`（严格升序 + 非降斜率折线）；
- `multi-linear-plastic`（**双线性随动硬化**，`hysteresis=kinematic`）；
  `takeda`/`pivot` 与多点（>2）骨架显式 `NOT_IMPLEMENTED`；
- `gap` / `hook`（初始开口，单压/单拉，刚度或折线）；
- `damper`（`F=C·sign(v)|v|^α`，零速附近平滑正则化；静力 v=0 ⇒ 0）；
- `plastic-wen`（β=γ=0.5 标准参数化，隐式更新滞回量 z）；
- `rubber-isolator`（U2/U3 双轴随动硬化、径向回映与一致切线）；
- `high-damping-rubber-isolator`：以**等效双轴随动硬化滞回**实现；CSI
  S-TN-LNK-001 的变形历史 DHI 模型**未实现**（不冒充）；退化参数非零时
  `NOT_IMPLEMENTED`；
- `friction-isolator` / `tc-friction-isolator`：摩擦摆水平随动硬化
  （屈服力 `μ(v)N`、屈服后 `N/R`）、竖向 U1 弹性与抗拔、tc 受拉侧
  `tensionStiffness`/`tensionYieldStrength`。

状态协议：`set_trial` 从已提交内变量 + 当前位移/速度算试探力与一致切线，
`commit` 接受并累计耗能，`revert` 丢弃试探量。

### 5. 非线性瞬态（`nonlinear_transient`）

HHT-α（`α∈[-1/3,0]`，缺省 -0.05；α=0 为梯形 Newmark）+ 每步 Newton。
收敛判据为残差相对容差 + 位移增量相对容差；不收敛时时间子步二分
（`revert()` 全部单元状态），超过 `max_cutbacks` 或步长过小显式报错；
收敛后 `commit()`。阻尼：
`C_eff = C_elem,tangent + C_elem,const + α_M M + β_R K_elastic`，其中
Rayleigh 刚度项只用 `K_elastic`（Link 的有效/弹性刚度），不混入非线性切线；
非线性 Link 的 `effectiveDamping` 不进入非线性分析。支持节点荷载时间序列与
地面运动。结果兼容 `TransientResult` 并追加 `linkForces`（每 Link 12 局部
端力 + 6 局部相对变形）。

### 6. 稳态谐波（`steady_state`）

对每个频率解 `(K(ω) − ω²M + iωC(ω))U = F(ω)`，用实数增广系统
`[[A,−B],[B,A]]` + 通用稀疏 LU（增广矩阵非对称，不能用 LDLᵀ）。
单元属性默认取 `elastic_stiffness` / `damping`，`frequency_response`
存在时按其 6×6 频变矩阵。荷载：`loads` 为同相位实幅值，`patterns` 的
`Constant` 各频率生效、`Trig` 仅在其自振频率处生效，`Linear/Table` 显式拒绝；
地面运动按复加速度幅值 `−M r A_g`。返回实/虚部、幅值与相位。

## 已知限制

- 多点（>2）随动硬化骨架、Takeda/Pivot 未实现；
- HDR 为等效滞回，不是 DHI 变形历史模型；退化参数未实现；
- `pDelta` 几何刚度未实现（显式报错）；
- 摩擦摆速度相关摩擦系数仅以当前速度取值，未提供其速度导数切线；
- 非线性瞬态的 MPC（含 Link `fixed`）未接入，模型含 MPC 时显式拒绝；
- 非线性瞬态结果时间点为实际接受的子步（二分时点数可多于 steps+1）。

## 验证

- `cargo test --workspace`（含新增 `link_suite`、单元测试、sidecar/wasm 绑定测试）；
- `cargo clippy --workspace --all-targets -- -D warnings`；
- `cargo fmt --check`；
- native `cargo build -p fem-cli --profile release-native --bin femrs`
  与 wasm `wasm-pack build --target nodejs --release`。
