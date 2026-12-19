# ADR-0001：带分布荷载的二维/三维弹性悬链线索单元（`CatenaryCable`）

- **状态**：已接受（2026-12-18）；施工阶段二期支持于 2026-12-19 完成
- **影响范围**：`fem-core`（`element::catenary`、`Element` trait、`nonlinear`、`model`）、`fem-wasm`、`fem-cli`（sidecar）
- **关联现状**：`crates/fem-core/src/element/cable.rs`（现有直线只受拉索 `Cable`）

---

## 1. 背景与动机

目前 `fem-rs` 中的 [`Cable`](../crates/fem-core/src/element/cable.rs) 是**两节点直线共旋只受拉杆单元**：

1. 本构为工程应变 `ε = (l − L₀)/L₀`、一致切线 `K = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)`；
2. 未覆盖 `Element::set_local_distributed_load`，调用会显式返回 `NOT_IMPLEMENTED`；
3. `self_weight` 仅将自重 `ρ·A·L·g` 按 `0.5·ρ·A·L·g` 集中等效到两端节点。

因此，单根 `Cable` 单元无法形成悬链线垂度：在斜拉桥拉索、悬索桥主缆、大跨索网边索或输电线等垂度显著或需要单单元直接施加均布荷载的场景下，用户只能把每根索人为密分为多段直线索来逼近垂度，增加自由度数且无法直接由无应力长度 / 水平张力解析控制悬链线形态。

为在单单元级别精确模拟**均布荷载 / 自重作用下的二维与三维弹性悬链线**，本文决定在 `fem-rs` 中新增纯 Rust 的弹性悬链线索单元 `CatenaryCable`。

---

## 2. 设计决策

### 2.1 独立新建 `CatenaryCable`，不修改既有 `Cable`

- 新增模块 `crates/fem-core/src/element/catenary.rs`，对外导出 `CatenaryCable`。
- 既有 `Cable` / `Truss` / `TrussCorotational` 保持零改动（保证既有回归基准逐位不变）。
- 原因：`Cable` 与 `CatenaryCable` 的参数口径不同（前者基于初始坐标弦长 `L₀` + `ε0` + 直线共旋主动集；后者基于**无应力长度 `L_s`** + **沿无应力弧长的均布荷载矢量 `w`** + 单元内部非线性柔度迭代），强行合并会引入歧义分支与隐式退化风险。

### 2.2 数学公式（净室 2D / 3D 弹性悬链线，Irvine / Jayaraman–Knudson 体系）

采用 Lagrange 弧长坐标 `s ∈ [0, L_s]`（`L_s > 0` 为无应力原长）：

1. **力学平衡与端力符号**
   - 设全局均布荷载集度为 `w = (w_x, w_y, w_z)`（单位：N/m，**按无应力弧长 `s` 均布**，2D 时 `w_z = 0`）。
   - 设节点 1、节点 2 作用在索上的端力分别为 `F₁`、`F₂`（即返回给结构装配的单元内力 `f_int = [F₁; F₂]`）。
   - 整体平衡满足：
     ```text
     F₁ + F₂ + w · L_s = 0   ⇒   F₂ = −F₁ − w · L_s
     ```
   - 任意弧长截面 `s` 处的索内张力矢量为：
     ```text
     T(s) = −(F₁ + w · s),   a := T(0) = −F₁,   b := T(L_s) = F₂ = a − w · L_s
     ```
     各点张力标量 `T₀ = |a|`、`T₁ = |b|`。

2. **变形协调方程（闭式弹性悬链线方程）**
   - 由小应变弹性伸长 + 几何切向积分 `dx/ds = T(s) · (1/|T(s)| + 1/(EA))`：
     设变形后弦矢量 `ΔX = (x₂ + u₂) − (x₁ + u₁)`。
   - 当 `|w| > 0` 时，令单位荷载方向 `u_w = w / |w|`，端张力沿 `u_w` 与垂直 `u_w` 分解为 `a = t_⊥ + α₀ u_w`、`b = t_⊥ + α₁ u_w`（其中 `t_⊥ = a − (a·u_w)u_w`、`α₀ = a·u_w`、`α₁ = b·u_w = α₀ − |w|L_s`），弦矢量解析积分 `X(a)` 为：
     ```text
     X(a) = (L_s / (2EA)) · (a + b)
          + ((T₀ − T₁) / |w|) · u_w
          + (t_⊥ / |w|) · [asinh(α₀ / |t_⊥|) − asinh(α₁ / |t_⊥|)]
     ```
     （使用稳定对数/反双曲形式避免 `α < 0` 时的有效数字抵消。）

3. **一致切线刚度矩阵（解析柔度求逆）**
   - 柔度矩阵 `J = ∂X / ∂a = −∂X / ∂F₁` 恒为对称正定矩阵：
     ```text
     J = (L_s / (EA)) · I + ∫₀^{L_s} (1 / |T(s)|) · (I − t̂(s)⊗t̂(s)) ds
     ```
   - 由于 `∂ΔX/∂u₁ = −I`、`∂ΔX/∂u₂ = +I` 且 `F₂ = −F₁ − w·L_s`（`w·L_s` 与节点位移无关），单元 `2·ndim × 2·ndim` 一致切线刚度矩阵精确对称：
     ```text
     K₁₁ = J⁻¹,   K_t = [ K₁₁, −K₁₁ ; −K₁₁, K₁₁ ]
     ```

4. **局部 Newton 求解与病态/退化分支（诚实稳健）**
   - 在单元内部对 `r(a) = X(a) − ΔX = 0` 执行阻尼 Newton（配线性搜索与初值估计：弦向紧索初值 + 浅垂度抛物线近似 `H ≈ |w|L_s² / sqrt(24·max(L_s²−|ΔX|², …))`）。
   - **退化分支显式消奇异**（禁止出现 `0/0` 或 `NaN`）：
     1. **`|w_eff| = 0`（无分布荷载）**：平滑退化为直线紧/松索（`|ΔX| > L_s` 时 `N = EA·(|ΔX| − L_s)/L_s`；松弛 `|ΔX| ≤ L_s` 时 `f_int = 0` 并启用与 `Cable` 相同的横向小正则刚度 `k_reg = ratio·EA/L_s`）；
     2. **`|t_⊥| → 0`（荷载平行于弦线，如竖直吊索或纯轴向受拉）**：`asinh` 横向项与 `J` 中 `1/|T|` 积分改用无奇异 Taylor/Gauss 求积过渡；
     3. **全局局部迭代不收敛**：返回 `Err(FemError::NonConvergent / Invalid)`，绝不静默伪造内力。

---

### 2.3 荷载组合、载荷因子 `λ` 与全局平衡

1. **两类分布式载荷口径**
   - `distributed_load: [f64; 3]`（全局 N/m，沿无应力弧长，2D 忽略 `z` 分量并校验有限性）；
   - `density: f64`（材料密度 kg/m³），配合重力荷载（默认自重加速度 `g` 或显式设置自重矢量 `−ρAg` 沿 2D `−y` / 3D `−z`）。
   - 为避免在非线性求解中出现“节点外荷载按 `λ: 0 → 1` 加载、但索内部分布荷载在 `λ = 0` 一步突变”或 `f_equiv` 重复计入的问题：
     - 在 [`Element`](../crates/fem-core/src/element/mod.rs) trait 增加默认空实现方法：
       ```rust
       fn set_load_factor(&self, _lambda: f64) {}
       ```
       （采用 `&self` + `Cell<f64>`，不修改 `ElemCtx` 字段，避免破坏既有 ~50 个测试与外部调用点。）
     - `solve_static_nonlinear` / `solve_static_nonlinear_from` 在装配试探前调用 `el.set_load_factor(target)`（求解结束及 `reset()` 恢复为 `1.0`），`CatenaryCable` 将可比例加载的分布荷载按 `w_eff = λ · w_prop + w_dead` 参与内部平衡；
     - `CatenaryCable::nonlinear_equivalent_nodal_loads` 返回全 `0`（因为分布荷载平衡力已直接包含在 `tangent()` 返回的 `f_int = [F₁; F₂]` 中），从而确保 `solve_static_nonlinear` 中：
       - 自由节点平衡 `Σ f_int = λ·F_applied` 精确成立；
       - 支座反力 `R = Σ f_int − λ·F_applied` 自动满足全结构总平衡 `Σ R + Σ F_applied + Σ(w_eff · L_s) = 0`。
     - 若需**恒定自重（死荷载，不随 `λ` 缩放）+ 比例活载 `λ·F_applied`**，提供独立配置区分恒载（`dead_distributed_load` / `with_dead_load` / 自重）与比例分布荷载（`distributed_load`），满足先自重找形/悬垂再加活载的实际工程工况。

2. **无应力长度 `L_s` 初始化**
   - `CatenaryCable::new(id, nodes, e, a, l_s, ndim)`：直接指定无应力原长 `l_s > 0`；
   - `CatenaryCable::from_initial_strain(id, nodes, e, a, eps0, ndim, coords)`：由节点几何弦长 `L₀` 按 `L_s = L₀·(1 + ε0)` 初始化（保持与 `Cable`/`Truss` 一致的符号约定：`ε0 < 0` 为预张、`ε0 > 0` 为预松弛余长）。

3. **质量属性与跨分析路径门禁（Fail-Closed）**
   - `lumped_mass`：按 `0.5 · density · A · L_s` 均匀分配到两端平动自由度。
   - **v1 允许路径**：`solve_static_nonlinear` / `solve_static_nonlinear_from`（完整几何非线性 + 分布荷载悬链线平衡）。
   - **v1 显式门禁路径**：在 `Element` 增加 `fn is_catenary_cable(&self) -> bool { false }` 及 `Model::ensure_no_catenary_cable(analysis)`，对以下路径在入口显式返回 `FemError::NotImplemented`（不静默按线性直杆降级）：
     - `solve_linear` / `influence`（含显著分布荷载或松弛余长的悬链线无固定初始线弹性刚度意义）；
     - `solve_modal` / `solve_buckling` / `solve_p_delta` / `solve_transient`（依赖零构形线性切线/屈曲/时程积分尚未接入）；
     - `solve_arc_length`（`R = λ·F_ref − f_int(u)` 未纳入 `∂f_int/∂λ` 项）；
     - ~~`solve_staged_nonlinear`~~：二期已支持，见 §2.4；`CatenaryCable` 以安装构形重算无应力原长并直接使用实际位移（不套 `u_act`）。

### 2.4 施工阶段（二期，2026-12-19）

施工阶段的坑不在"活动集"本身，而在悬链线索的参考构形和自重不是节点力：

- **不用 `u_act` 位移平移**：`CatenaryCable` 返回 `staged_uses_u_act() = false`。直线 / 共旋单元把 `u − u_act` 作为安装无应力状态；悬链线索的内部垂度由端点几何和无应力原长决定，平移端点位移会让索形、方向与初始张力都错。索直接看全局位移。
- **出生时重算无应力原长**：新激活索的端点位置可能已偏离设计构形。`staged_prepare_birth` 按实际安装弦长 `L_inst` 重算 `L_s' = L_s_nominal · L_inst / L_ref`，保持初始应变 `ε0` 相对安装构形不变（`L_s/L_ref = 1 + ε0`）。重算后写入 `staged_l_s`，跨阶段由 `export_stage_state` / `import_stage_state` 保留。
- **阶段自重是索内 dead load**：同一出生钩子按本阶段 `gravity` 把 `−ρ·A·g` 加到 `staged_dead_load`（2D 沿 −y、3D 沿 −z）。不是节点自重：节点自重会丢掉索的自重垂度；`nonlinear_equivalent_nodal_loads` 仍返回 0，恒载直接进入 `tangent()` 的 `f_int`。
- **比例荷载按阶段 ramp**：`solve_staged_nonlinear` 对本阶段新激活单元设置 `set_load_factor(λ)`，前序阶段已激活单元保持 `1.0`；求解结束 / 恢复前统一恢复 `1.0`。`dead_load` 不随 λ 变化。
- **结果**：阶段结果沿用内核的逐阶段端力导出，并新增 `elementForceTypes` 的 `catenary-cable`；`fem-wasm` 增加 `StagedFemModel.addCatenaryCable` / `addCatenaryCableFromStrain` / `setCatenaryDistributedLoad`。
- **范围边界**：`fem-cli --sidecar` 的 staged 程序尚未实现 catenary 入口；Bio 的 cable 模型因 `query.catenary-shape` 能力要求固定走 WASM。

---

## 3. WASM 与 Sidecar 接口规划

1. **`fem-wasm`**
   - `FemModel.addCatenaryCable(id, n1, n2, e, a, unstressedLength, density?, wx?, wy?, wz?)`
   - `FemModel.addCatenaryCableFromStrain(id, n1, n2, e, a, eps0, density?, wx?, wy?, wz?)`
   - `FemModel.setCatenaryDistributedLoad(id, wx, wy, wz, proportional?)`
   - 端内力 `elementForces` / `cableStates` 按统一端力出口返回节点力 `[F₁; F₂]`，使 JS/TS 端可直接绘制悬链线支座反力与轴向拉压状态（可新增悬链线中点/弧线采样辅助方法供前端渲染真实垂度曲线）。
2. **`fem-cli --sidecar`**
   - 若后续扩展 `--sidecar` 非线性分析时，按同名字段 `kind: "catenary"` 接入。

---

## 4. 分阶段实施计划与验收标准

### Stage 1：核心内核与数学验证（`fem-core`）
- 新增 `crates/fem-core/src/element/catenary.rs`，实现 2D/3D 弹性悬链线解析协调方程、局部 Newton 求解、解析柔度矩阵 `J` 与一致切线 `K_t = J⁻¹`、退化分支处理与参数校验；
- 在 `Element` trait 加入 `set_load_factor` 与 `is_catenary_cable`；接入 `nonlinear.rs` 荷载步及各非支持路径的 `ensure_no_catenary_cable` 门禁；
- 新增独立集成测试 `crates/fem-core/tests/catenary_analytic.rs`，至少覆盖：
  1. Irvine 水平/高差弹性悬链线经典解析解对拍（水平力 `H`、支座反力、跨中垂度，相对误差 `< 1e-10`）；
  2. 一致切线刚度中心差分校验（2D/3D 斜悬链线，相对误差 `< 1e-6`）；
  3. **多段 `Cable` 收敛对照**：N = 4 / 16 / 64 / 128 段直线 `Cable` 模型在自重/均布荷载下向单根 `CatenaryCable` 精确解单调收敛；
  4. `w → 0` 退化回 `Cable`（张紧 & 松弛）；竖直荷载平行于竖直弦线无 `NaN` / 无奇异；
  5. 比例分布荷载 `w_prop`、恒定自重 `w_dead` 与自由节点集中荷载 `F_applied` 耦合平衡、`Σ R + Σ F + Σ W = 0`；
  6. 非支持路径门禁测试（全部显式返回 `NotImplemented`）。

### Stage 2：WASM 绑定、端到端冒烟与文档更新
- 在 `fem-wasm` 暴露 `addCatenaryCable` / `setCatenaryDistributedLoad` 及可选悬链线几何点采样（`sampleCatenaryPoints`）；
- 增加 `crates/fem-wasm` wasm32 单测与 `scripts/smoke-catenary.mjs` Node 端到端冒烟脚本；
- 更新 `README.md` / `README.en.md` 单元与基准验证列表。

### Stage 2b：施工阶段（二期，已实施）

- `fem-core`：`staged_supported` / `staged_uses_u_act` / `staged_prepare_birth` 与悬链线索阶段状态导出；阶段端力继续由 `solve_staged_nonlinear` 导出；验收见 `crates/fem-core/tests/staged_catenary.rs`。
- `fem-wasm`：`StagedFemModel` 的 `addCatenaryCable` / `addCatenaryCableFromStrain` / `setCatenaryDistributedLoad`，以及 wasm 覆盖测试。
- Bio 适配层与文档派生同步接线（悬链线索可在 `staged-construction` 中按阶段激活）；侧车（native）阶段程序的 catenary 入口留作后续。
