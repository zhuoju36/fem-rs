# ADR-0004：非零长 Two-Joint Link 的剪切位置耦合运动学（`dj2`/`dj3`）并废除旧点弹簧近似

- 状态：已采纳（待实施，2026-12-31）
- 目标版本：`0.4.x`（破坏性修正非零长 Link 力学缺陷，**不保留旧错误实现的兼容分支**）
- 相关实现：`fem-core::element::{link, link_extended, link_nonlinear, link_params}`、`fem-core::model`、`fem-cli::sidecar_v2`、`fem-wasm`
- 关联：Bio [ADR-0104](../../../bio/docs/adr/0104-link-shear-location-and-kinematics.md)；[ADR-0002](0002-link-suite-and-nonlinear-dynamics.md)

## 背景

审计发现（`F-C9`），当前 `fem-rs` 的全部三个 Link 单元实现——`Link`（`link.rs`）、`LinkEx`（`link_extended.rs`）和 `NonlinearLink`（`link_nonlinear.rs`）——都把局部相对变形与局部刚度阵硬编码为零长点弹簧形式：

```text
d_loc = u_j - u_i
K_loc = [[ K6, -K6 ],
         [-K6,  K6 ]]
```

当 Link 为**零长**（$L = \|\mathbf{x}_j - \mathbf{x}_i\| = 0$）或 1-Joint 接地时，该公式正确；但当 Two-Joint Link 具有**非零几何长度** $L > 0$（例如有物理高度的隔震支座、非零长耗能连梁、带物理长度的粘滞阻尼器）时，上述实现违反两项基本力学公理：

1. **违反自由体静力平衡（力矩不闭合）**：产生局部剪力 $V_2 = k_2 (u_{2j} - u_{2i})$ 时，节点端力仅含 $f_{i,2} = -V_2$ 与 $f_{j,2} = +V_2$，两端弯矩 $M_{i,3} = M_{j,3} = 0$。间距为 $L$ 的反向剪力形成未平衡力偶 $\sum M_3 = V_2 L \neq 0$，导致整体支座反力矩失真。
2. **违反刚体位移不变性（刚体转动产生虚假剪力）**：对长度为 $L$ 的 Link 施加绕 $i$ 端的微小刚体转动 $\theta_3$（$u_{2i}=0,\ u_{2j}=L\theta_3,\ r_{3i}=r_{3j}=\theta_3$），真实剪切变形应为 0，但旧公式算出 $d_2 = L\theta_3 \neq 0$，产生虚假剪力 $k_2 L\theta_3$，污染静力内力、模态频率与动力响应。

同时，固定自由度 `fixed[d] = true` 的局部轴 MPC 若仅约束平动 $u_{2j} - u_{2i} = 0$ 而不含转角项，在 $L > 0$ 时同样会锁死刚体转动。

## 决策

### 1. 彻底舍弃旧错误实现，不保留向后兼容路径

- `Link`、`LinkEx`、`NonlinearLink` **全部统一切换**到精确的刚臂-弹簧耦合运动学矩阵 $B$（$6 \times 12$）。
- **不保留**任何 `legacy` 开关、旧公式降级分支或 v0.3.8 逐位兼容豁免（旧实现属于物理错误而非可接受的数值口径差异）；既有非零长 `Link` 测试同步更新为满足静力平衡与刚体零内力的精确基准。
- **零长特例自然一致**：当 $L = 0$（或 1-Joint 接地 Link）时，$B$ 自动退化为 $[-I_6\;\; I_6]$，与原公式逐位一致。

### 2. 精确运动学公式（对齐 SAP2000 *Shear Deformation Locations*）

引入剪切弹簧位置参数 `shear_distance: [f64; 2]` $= [d_{j2}, d_{j3}]$（单位：m，对应 SAP2000 的 `DJ2` / `DJ3`，表示局部 2、3 方向剪切弹簧距 $j$ 端的距离）。

#### 2.1 标准情形：局部 1 轴沿连线 $i \to j$（$\mathbf{r}_{\text{loc}} = [L, 0, 0]^T$）

记 $L = \|\mathbf{x}_j - \mathbf{x}_i\|_2$：
- 若 $L \le 10^{-12}$（零长 Link）：遵循 SAP2000 约定，忽略 `dj2`/`dj3`，取 $d_{i2} = d_{j2} = d_{i3} = d_{j3} = 0$。
- 若 $L > 10^{-12}$：令 $d_{i2} = L - d_{j2}$、$d_{i3} = L - d_{j3}$（对任意有限实数 $d_j$ 均恒有 $d_i + d_j = L$）。

局部广义相对变形 $d_{\text{loc}} = B\,u_{\text{loc}}$（$u_{\text{loc}} = [u_{1i},u_{2i},u_{3i},r_{1i},r_{2i},r_{3i},u_{1j},u_{2j},u_{3j},r_{1j},r_{2j},r_{3j}]^T$）：

```text
d1 = (u1j - u1i)
d2 = (u2j - u2i) - di2 * r3i - dj2 * r3j
d3 = (u3j - u3i) + di3 * r2i + dj3 * r2j
d4 = (r1j - r1i)
d5 = (r2j - r2i)
d6 = (r3j - r3i)
```

对应的 $6 \times 12$ 运动学矩阵 $B$（行序 `U1, U2, U3, R1, R2, R3`）：

- 第 0 行（`U1`）：$B_{0,0}=-1,\ B_{0,6}=+1$
- 第 1 行（`U2`）：$B_{1,1}=-1,\ B_{1,5}=-d_{i2},\ B_{1,7}=+1,\ B_{1,11}=-d_{j2}$
- 第 2 行（`U3`）：$B_{2,2}=-1,\ B_{2,4}=+d_{i3},\ B_{2,8}=+1,\ B_{2,10}=+d_{j3}$
- 第 3 行（`R1`）：$B_{3,3}=-1,\ B_{3,9}=+1$
- 第 4 行（`R2`）：$B_{4,4}=-1,\ B_{4,10}=+1$
- 第 5 行（`R3`）：$B_{5,5}=-1,\ B_{5,11}=+1$

由虚功原理 $f_{\text{loc}} = B^T q$，局部剪力 $V_2 = q_2,\ V_3 = q_3$ 自动产生平衡端弯矩：

```text
fi2 = -V2,   fj2 = +V2,   Mi3 = -di2 * V2,   Mj3 = -dj2 * V2
fi3 = -V3,   fj3 = +V3,   Mi2 = +di3 * V3,   Mj2 = +dj3 * V3
```

校验：
- 静力平衡：对 $i$ 端取矩 $M_{i3} + M_{j3} + L f_{j2} = -(d_{i2}+d_{j2})V_2 + L V_2 \equiv 0$，$M_{i2} + M_{j2} - L f_{j3} = (d_{i3}+d_{j3})V_3 - L V_3 \equiv 0$。
- 刚体转动不变性：对任意小刚体转角 $\boldsymbol{\theta}$，$\mathbf{u}_j - \mathbf{u}_i = \boldsymbol{\theta} \times \mathbf{r}$ 代入后 $d_{\text{loc}} \equiv \mathbf{0}$。

#### 2.2 一般情形：显式 `axes` 与节点连线不共线（$\mathbf{r}_{\text{loc}} = R(\mathbf{x}_j - \mathbf{x}_i) = [r_1, r_2, r_3]^T$）

当用户通过 `with_axes` / `with_axes_frame` 为非零长 Link 指定了与连线 $\mathbf{x}_j - \mathbf{x}_i$ 不平行的局部轴时，不能只用标量 $L$ 代替 $\mathbf{r}_{\text{loc}}$（否则绕 1 轴或其余轴的刚体转动仍会破坏不变性）。

通用三维刚臂公式（与 2.1 在 $\mathbf{r}_{\text{loc}} = [L,0,0]^T$ 时**精确重合**）：
- 设连线单位方向在局部系下为 $\hat{\mathbf{e}} = \mathbf{r}_{\text{loc}} / L$（$L = \|\mathbf{r}_{\text{loc}}\|_2 > 10^{-12}$）；
- 记各平动自由度 $a \in \{0, 1, 2\}$ 对应的 $j$ 端刚臂偏移标量 $s_a$：
  - $s_0 = 0$（轴向无剪切位置参数，沿 $j$ 端或中点对纯沿轴连线无影响，对斜轴取中点或 $j$ 端均满足 $\mathbf{r}_{i,a} + \mathbf{r}_{j,a} = \mathbf{r}_{\text{loc}}$，统一取 $s_0 = 0$ 使 $\mathbf{r}_{j,0} = \mathbf{0},\ \mathbf{r}_{i,0} = \mathbf{r}_{\text{loc}}$）；
  - $s_1 = d_{j2}$，$\mathbf{r}_{j,1} = s_1 \hat{\mathbf{e}}$，$\mathbf{r}_{i,1} = \mathbf{r}_{\text{loc}} - \mathbf{r}_{j,1}$；
  - $s_2 = d_{j3}$，$\mathbf{r}_{j,2} = s_2 \hat{\mathbf{e}}$，$\mathbf{r}_{i,2} = \mathbf{r}_{\text{loc}} - \mathbf{r}_{j,2}$；
- 在弹簧点处的相对平动位移第 $a$ 分量：
  $$d_a = (\mathbf{u}_j - \mathbf{u}_i)_a - (\boldsymbol{\theta}_i \times \mathbf{r}_{i,a})_a - (\boldsymbol{\theta}_j \times \mathbf{r}_{j,a})_a$$
  利用标量三重积恒等式 $(\boldsymbol{\theta} \times \mathbf{v}) \cdot \mathbf{e}_a = (\mathbf{v} \times \mathbf{e}_a) \cdot \boldsymbol{\theta}$，可直接写出 $B$ 前 3 行的转角列：
  $$B_{a, 3..6} = -(\mathbf{r}_{i,a} \times \mathbf{e}_a)^T, \qquad B_{a, 9..12} = -(\mathbf{r}_{j,a} \times \mathbf{e}_a)^T$$

验证：
1. **退化到 2.1（$\mathbf{r}_{\text{loc}} = [L, 0, 0]^T$）**：
   - $a = 0$（`U1`）：$[L,0,0]^T \times [1,0,0]^T = \mathbf{0} \implies$ 无转角项；
   - $a = 1$（`U2`）：$-([d_{i2},0,0]^T \times [0,1,0]^T) = [0,0,-d_{i2}]^T \implies -d_{i2}\, r_{3i} - d_{j2}\, r_{3j}$；
   - $a = 2$（`U3`）：$-([d_{i3},0,0]^T \times [0,0,1]^T) = [0,+d_{i3},0]^T \implies +d_{i3}\, r_{2i} + d_{j3}\, r_{2j}$。
2. **任意局部轴 `axes` 下的刚体转动不变性**：对任意小转角 $\boldsymbol{\theta}$，$\mathbf{u}_j - \mathbf{u}_i = \boldsymbol{\theta} \times \mathbf{r}_{\text{loc}}$，
   $$d_a = (\boldsymbol{\theta} \times (\mathbf{r}_{\text{loc}} - \mathbf{r}_{i,a} - \mathbf{r}_{j,a}))_a \equiv 0$$
3. **任意局部轴 `axes` 下的六分量静力平衡（对 $i$ 端取矩）**：
   - $\mathbf{f}_i + \mathbf{f}_j = \mathbf{0}$；
   - $\mathbf{M}_i + \mathbf{M}_j + \mathbf{r}_{\text{loc}} \times \mathbf{f}_j = \sum_{a=0}^{2} q_a \big(-(\mathbf{r}_{i,a} \times \mathbf{e}_a) - (\mathbf{r}_{j,a} \times \mathbf{e}_a) + \mathbf{r}_{\text{loc}} \times \mathbf{e}_a\big) \equiv \mathbf{0}$。

### 3. 默认值约定

- **`shear_distance` 缺省值为 `[0.0, 0.0]`**（即 $d_{j2} = 0, d_{j3} = 0$，剪切弹簧位于 $j$ 端），与 SAP2000 默认值完全一致：
  - 导入省略 `DJ` 列的 S2K 文件时与 SAP2000 数值完全一致；
  - 对称隔震支座 / 需两端均分弯矩的模型由建模侧显式设置 $d_{j2} = d_{j3} = L / 2$。
- **参数校验**：`dj2`、`dj3` 必须为有限实数（允许任意有限实数，不强限 $[0, L]$，与 SAP2000 一致；NaN/Inf 显式拒绝）。

### 4. 对刚度、阻尼、非线性本构、MPC 与结果恢复的统一约束

1. **线性刚度 / 阻尼 / 频变矩阵**：
   - 公共辅助函数 `link_kinematic_b(r_loc: [f64; 3], shear_distance: [f64; 2]) -> [[f64; 12]; 6]`；
   - $K_{\text{loc}} = B^T K_6 B$，$C_{\text{loc}} = B^T C_6 B$，再经 $T^T (\cdot) T$ 转到全局坐标。
2. **非线性本构（`NonlinearLink`）**：
   - $d_{\text{loc}} = B\,u_{\text{loc}}$，$\dot{d}_{\text{loc}} = B\,\dot{u}_{\text{loc}}$；
   - $f_{\text{loc}} = B^T q$，$K_{t,\text{loc}} = B^T K_{t,6} B$，$C_{t,\text{loc}} = B^T C_{t,6} B$；
   - 滞回耗能 $\sum q \cdot \Delta d$ 与广义位移 $d_{\text{loc}}$ 严格能量共轭。
3. **固定自由度 `fixed` 的 MPC 约束（`model.rs`）**：
   - `add_link_ex` / `add_nonlinear_link` 在为 `fixed[d] = true` 生成线性 MPC 时，约束方程系数直接取局部行 $B_d$ 经 $T$ 旋转到全局坐标后的行向量 $(B_d T)\,u_{\text{global}} = 0$（而非仅约束平动 $R_d (u_j - u_i) = 0$）；
   - 这样对非零长 Link 固结 `U2`/`U3` 时，既消除了相对剪切变形，又不会错误锁死刚体转动，且与刚度矩阵置零的第 $d$ 行/列完全一致。
4. **结果口径**：
   - `link_local_deformation` 返回广义相对变形 $d_{\text{loc}} = B\,u_{\text{loc}}$；
   - `local_end_forces` 仍返回两端 12 分量局部端力 $f_{\text{loc}} = B^T q$（非零长且有剪力时自然包含平衡弯矩）。

### 5. 接口变更清单

- `fem-core`：
  - `Link`、`LinkEx`、`NonlinearLink` 增加 `shear_distance: [f64; 2]` 字段与 `.with_shear_distance([dj2, dj3])` 构造器；
  - `LinkExParams` / `NonlinearLinkParams` 增加 `#[serde(default)] pub shear_distance: [f64; 2]`（JSON 字段 `shearDistance`）；
  - `Model::add_link` 保持默认 `[0.0, 0.0]`（亦可通过 `Link::with_shear_distance` 配置）。
- `fem-cli`（sidecar v2）：
  - `addLink`、`addLinkEx`、`addNonlinearLink` 接受可选 `shearDistance: [number, number]`（默认 `[0, 0]`）。
- `fem-wasm`：
  - `addLink` / `addLinkEx` / `addNonlinearLink` 接受可选 `shearDistance`（默认 `[0, 0]`）。

## 被否方案

- **保留旧 `Link`（0.3.8）为点弹簧近似，仅在 `LinkEx`/`NonlinearLink` 启用 $B^T K_6 B$**：会产生两套互相矛盾的力学模型，且旧 `Link` 继续违反静力平衡和刚体不变性，已明确否决。
- **默认 `dj = L/2`**：与 SAP2000 默认 `DJ = 0` 不一致，会导致所有未显式写 `DJ` 的 S2K 导入模型端弯矩分配与 SAP2000 对拍失败。
- **仅实现沿局部 1 轴标量公式并禁止显式斜 `axes`**：工程上存在局部轴不与节点连线重合的斜置支座，采用 $\mathbf{r}_{\text{loc}} = R(\mathbf{x}_j - \mathbf{x}_i)$ 向量叉乘公式只需多写十余行代码，即可无条件保证任意局部轴下的刚体不变性与六分量静力平衡。

## 验证计划

1. **刚体转动零内力测试**：对水平、竖向、任意三维倾斜及显式旋转 `axes` 的非零长 `Link` / `LinkEx` / `NonlinearLink`，施加三轴小刚体转动 $\boldsymbol{\theta}$，验证 $d_{\text{loc}} = 0$、$f_{\text{global}} = 0$（精度 $< 10^{-12}$）。
2. **自由体六分量静力平衡测试**：任意非零位移下验证 $\mathbf{f}_i + \mathbf{f}_j = \mathbf{0}$ 且 $\mathbf{M}_i + \mathbf{M}_j + (\mathbf{x}_j - \mathbf{x}_i) \times \mathbf{f}_j = \mathbf{0}$（对任意 `dj2`/`dj3`、包括 `0`、`L/2`、负值与 $>L$）。
3. **SAP2000 解析对拍**：悬臂柱顶接长度 $L$ 的剪切 Link（分别设 `dj = 0` 与 `dj = L/2`），验证端弯矩与位移解析解一致。
4. **固定自由度 MPC 刚体模态测试**：非零长 Link 设置 `fixed[U2] = true` 后，施加刚体转动不产生虚假内力，且广义相对剪变形精确为 0。
5. **零长 Link 回归测试**：$L = 0$（含传非零 `dj`）及 1-Joint 接地 Link 结果与原零长结果逐位一致。
