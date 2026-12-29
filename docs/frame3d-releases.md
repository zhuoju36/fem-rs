# `frame3d` 端部释放：每端 6 个独立开关（共 12 个）

> 对应内核：`crates/fem-core/src/element/frame3d.rs`、`condense.rs`、`model.rs`
> 对应 wasm：`crates/fem-wasm/src/lib.rs`（`addFrame3D` 尾部参数 / `setFrame3DReleases`）
> 本文件是**对外口径**；实现细节与推导见 `frame3d.rs` 模块文档。

## 1. 12 个独立开关

`frame3d` 是 2 节点、每节点 6 自由度的空间梁柱单元，局部自由度顺序：

```text
[u1, v1, w1, rx1, ry1, rz1,  u2, v2, w2, rx2, ry2, rz2]
 └──────── i 端 ────────┘    └──────── j 端 ────────┘
   局部 ux,uy,uz,rx,ry,rz       同序
```

两端**各自**有 6 个独立释放开关（`Releases3D`），合计 12 个：

| 开关 | 局部 DOF | 释放的端力 | wasm 位 |
|---|---|---|---|
| `axial` | `ux` | 轴力 `N` | bit 0 |
| `shear_y` | `uy` | 局部 y 向剪力 `V_y` | bit 1 |
| `shear_z` | `uz` | 局部 z 向剪力 `V_z` | bit 2 |
| `torsion` | `rx` | 扭矩 `T` | bit 3 |
| `bend_y` | `ry` | 绕 y 弯矩 `M_y` | bit 4 |
| `bend_z` | `rz` | 绕 z 弯矩 `M_z` | bit 5 |

位掩码（每端一个 `u32`）：`Releases3D::bits()` / `from_bits()`；
`hinge()` = `0x30`（球铰：`ry+rz`）、`pin()` = `0x39`
（销轴：`ux+rx+ry+rz`）—— 这两个快捷构造的语义与旧版**完全一致**。

## 2. 允许 / 禁止组合（机构限制）

释放 = 假定该端力为零，用**静力凝聚**把该自由度从单元方程中消去
（刚度与荷载一并凝聚到保留自由度）。不是任意组合都物理可解：

| 组合 | 结果 | 原因 |
|---|---|---|
| 两端同时释放**同一平动分量**（`ux` / `uy` / `uz`） | ❌ `INVALID_MODEL` | 该方向两端都没有力边界 ⇒ 刚体平移（机构） |
| 两端同时释放**扭转** `rx` | ❌ `INVALID_MODEL` | 绕杆轴刚体转动（机构） |
| 两端同时释放**弯曲**（`ry` / `rz`） | ✅ 允许 | 标准两端铰接 |
| 单端释放任意分量 | ✅ 允许 | 常规铰接/滑动连接 |
| 一端释放平动 + 另一端释放弯曲 | ✅ 允许 | 只要 `K_bb` 非奇异 |

错误消息会给出**单元号、分量名与处理建议**（只释放一端 / 改用桁架单元 /
拆节点）。此外，凝聚时 `K_bb` 奇异（释放组合本身在单元内部构成机构）也会
返回 `INVALID_MODEL` 并列出释放组合，**不会**把求解器的泛化"矩阵奇异"抛出来。

> ⚠️ 单个"两端铰接"的单元横向刚度为零（无曲率 ⇒ 无弯矩）。简支梁必须用
> **多个单元**建模，这是正确性判据而不是缺陷。


### 整体零能机构与近奇异保护（`fix-hinge-singular`）

单个自由度"有刚度"**不等于**整体结构没有机构。最典型的是**三铰共线**：

```text
  A ────── M ────── B       A/B 只约束平动（转角自由）
        ↑ 内部铰            M 两侧单元都释放弯曲（ry+rz 或 rz）
```

两半跨各自都是"两端无弯矩"的构件，在 M 处共用竖向位移、在 A/B 处可自由
转动 ⇒ 结构可以像"折尺"一样整体折叠。精确刚度矩阵**奇异**；但浮点消元的
舍入会让稀疏 LU / LDLᵀ **成功分解**，旧版因此静默返回 `1e11` 量级的伪位移，
且不报机构（`fix-hinge-singular` 修复的正是这一点）。

修复后（线性静力 / LDLᵀ / 复用分解三条路径同一口径）：

* 只要模型含**端部释放**（`Released` 或 `Conflict`），求解前做**对角缩放
  条件数**探测：
  `B = D^{-1/2}·K·D^{-1/2}`，`D = diag(K)`；`λ_min` 用 2 步逆迭代估计，
  `λ_max` 用 Gershgorin 行和上界。`cond(B) > 1e12` ⇒ 判零能机构；
* 直接返回 `INVALID_MODEL`，消息给出：条件数估计、**零能模式位移最大的
  节点/自由度/相邻单元**、常见原因（三铰共线）与建议（约束至少一个支座
  转角、加转动弹簧、把简支梁改为"只在支座端释放 + 跨中连续"、每跨至少
  划分 2 个单元）；
* **不会**用截断/清零把伪解"修"成 0 —— 是机构就显式报机构。

> ✅ 合法且有限的相关模型：
> * **只在支座端释放弯曲**（跨中节点连续）⇒ 真正的简支梁：
>   `5qL⁴/(384EI)`、`PL³/(48EI)`；
> * **内部铰 + 至少一个支座转动约束**（固端-铰-铰）⇒
>   `7qL⁴/(384EI)`（每跨 `L/2`，Euler–Bernoulli）；
> * 单侧内部铰 + 另一侧连续、支座转动有约束 ⇒ 有限，铰端弯矩 0。

## 3. 模型层语义：部分释放是合法的

端部释放是**单元端部**的属性，所以同一节点上"某梁端铰接、某柱刚接"是正常的
铰接节点，**不需要拆节点**。`Model::dof_states()`：

| 状态 | 含义 | 线性静力 |
|---|---|---|
| `Active` | 至少一个相邻单元未释放该分量 | 进入方程组 |
| `Conflict` | **部分**相邻单元释放、部分未释放 | **允许**，进入方程组（释放单元贡献 0，未释放单元正常） |
| `Released` | **全部**相邻单元都释放该分量 | 无单元刚度来源：有支座/弹簧按约束/弹簧；无支座见下 |
| `Unused` | 没有单元使用（如纯桁架节点转角） | 剔除（有弹簧时进入） |

`Conflict` 仅作诊断，**不再报错**（旧版要求"铰接处必须分节点"，现已放开）。

### `Released` + 无支座 = 机构？

* **转动分量**（`rx/ry/rz`）：`Released` 就是铰接语义 —— 两根构件在节点处各有
  独立的端部转角（单元内部已凝聚），节点转角不是物理自由度。因此"简支梁支座
  只约束平动、转角全部 Released"是**合法模型**，不报机构。
* **平动分量** + 节点上有 **≥2 个相邻单元**都释放了它 + 无支座/弹簧：
  节点沿该方向可自由漂移 ⇒ `INVALID_MODEL` 机构错误（消息给节点号、分量名、
  相邻单元编号与建议），在装配/检查阶段就报，**不留给求解器报奇异矩阵**。
* **单构件自由端**释放任意平动分量：该端本来就不传这个方向的力（端力恒 0 是
  自然的），释放是 no-op，不报错。

### `Released` + 支座约束

允许：位移按约束（0）或弹簧平衡，构件释放端内力仍为 0。
**非零指定位移**施加在 `Released` 自由度上没有力学意义（该自由度已被凝聚），
显式报 `INVALID_MODEL`。

### 不做"隐式约束为 0"

被释放的**节点**自由度不进入方程组，`LinearResult::displacements` 上恒为 0。
这**不是**把铰接端约束为 0：构件端部的真实转角由单元内部回代
`u_b = K_bb⁻¹(f_b − K_ba·u_a)` 得到，见第 4 节。

## 4. 结果口径：端力、端位移、反力

* **端力**：被释放的分量恒为 0（`local_end_forces` / wasm `elementForces`）。
  非释放分量不受影响（凝聚只消去释放自由度）。符号约定与既有口径一致。
* **端位移**（本版新增出口）：
  * 内核：`LinearResult::element_end_displacements`（`ElementEndDisplacements`，
    逐单元局部端位移；2D/3D 框架含释放端 `u_b` 回代值）；
  * 单单元：`Element::end_displacements` / `Frame3D::local_end_displacements`；
  * wasm：`solveStatic().elementEndDisplacements` +
    `elementEndDisplacementOffsets`（与 `elementIds` 对齐，扁平数组）。
  * **画变形图/内力图必须用它**：铰接节点的节点转角不是物理量，简支梁端部的
    真实转角只在端位移里。
* **荷载与平衡**：分布荷载、温度、初始应变、自重都先经**同一套凝聚**
  分配到保留自由度，释放端荷载不会丢；整体平衡
  `ΣR = −ΣF_applied`（离散意义下严格成立，测试覆盖 UDL / 集中荷载 / 扭转）。
* **反力**：支座反力口径不变（`R = Σf_int − F_applied`）。

## 5. wasm / TS 用法

### 添加单元时给释放

```ts
// 旧调用完全不变（hinge1/hinge2 = 球铰 ry+rz）
model.addFrame3D(1, 1, 2, E, A, Iy, Iz, J, true, false);

// 新增：尾部两个可选位掩码（每端 6 位）
// bit 0..5 = ux, uy, uz, rx, ry, rz
model.addFrame3D(1, 1, 2, E, A, Iy, Iz, J, false, false,
  undefined, undefined, undefined, undefined, undefined, undefined,
  undefined, undefined, undefined, undefined, undefined, undefined,
  undefined,
  0b100000,   // i 端：释放 rz（绕 z 弯矩）
  0);         // j 端：固接
```

> 与 `hinge1/hinge2` 同时给出时取**并集**（不会静默忽略 hinge）。

### 修改已添加单元的释放

```ts
model.setFrame3DReleases(id, 0, 0b110000); // j 端球铰
```

非法位（≥ bit 6）→ `INVALID_MODEL`；机构组合 → `INVALID_MODEL`（失败不改原
状态）；未知单元 → `UNKNOWN_ELEMENT`；非 `frame3d` 单元 → `NOT_IMPLEMENTED`。

### 读取端位移

```ts
const r = model.solveStatic();
const ids = r.elementIds;                 // 单元号
const off = r.elementEndDisplacementOffsets; // 长度 = 单元数 + 1
const ed = r.elementEndDisplacements;     // 第 e 个单元: ed[off[e] .. off[e+1]]
// frame3d：12 元组 [u,v,w,rx,ry,rz]×2（释放端为 u_b 回代值）
```

## 6. 迁移说明（旧行为不变 / 变化点）

* **旧 `hinge1/hinge2` 行为不变**：映射仍是 `ry+rz`；省略新参数的调用结果
  **逐位一致**。
* `Releases3D::hinge()` / `pin()` / `fixed()` 语义不变；新增 `shear_y/shear_z`
  字段后需要结构体字面量赋值的调用方需补 `..Default::default()`（或改用
  `from_bits`）。
* **不再要求铰接处拆节点**：同一节点"部分单元释放、部分不释放"由
  `Conflict` 状态正常运行（例如梁端铰 + 柱刚接）。旧版会报
  `INVALID_MODEL: 请把该节点拆分为两个节点` —— 该限制已取消。
* **Released + 支座约束 0** 由"报错"改为"允许"（位移按约束、端力 0）。
* 非线性静力 / 弧长法 / 施工阶段 / P-Δ 仍对**混合释放**（`Conflict`）显式报
  `INVALID_MODEL`（这些路径的自由度分类没有做一致的释放凝聚，fail-closed；
  建议拆节点或改用线性静力）。全部相邻单元释放的 `Released` 自由度在这些
  路径里仍按"剔除自由度"处理。
* 模态 / 瞬态 / 影响线与线性静力走**同一套凝聚后的 K**，因此自动支持混合释放
  （它们不含几何刚度 `K_g`）。**屈曲**的 `K_g` 现在也用与 K 相同的释放变换
  做 `Tᵀ·K_g·T` 凝聚，因此同样支持混合释放；P-Δ 仍未放开混合释放（见上一条）。
* 节点局部坐标轴（`setNodeAxes`）与端部释放可以同时使用；MPC 落在
  `Released` 自由度上"允许但无意义"（该自由度没有刚度，见 `mpc` 模块文档）。

## 7. 验证清单

`cargo test --workspace` 覆盖（新增 24 条：22 条内核 + 2 条 wasm 绑定测试，
其中 1 条 wasm 绑定测试只在 wasm32 运行；既有测试全部保持通过）：

| 测试 | 校验 |
|---|---|
| `releases3d_bits_cover_twelve_switches` | 64 个掩码往返、hinge=0x30、pin=0x39、非法位 |
| `released_local_dofs_maps_all_twelve` | 12 个局部 DOF 映射（含新增 1/2、7/8） |
| `forbidden_double_release_combinations_are_mechanisms` | ux/uy/uz/rx 两端释放拒绝；弯曲允许 |
| `single_end_release_matches_closed_form_condensation` | shear/bend/axial/torsion 的 K_c 闭式逐元素 |
| `released_end_force_components_are_zero` | 12 个单端释放端力 0 |
| `end_displacements_back_substitution_is_consistent` | u_b 回代后释放端力 0、非释放端力一致 |
| `singular_kbb_is_wrapped_with_actionable_message` | 奇异消息含单元号/组合/建议 |
| `simply_supported_two_element_beam_udl` | `5qL⁴/384EIz`、`±qL³/24EIz`、ΣR、端弯矩 0 |
| `simply_supported_two_element_beam_point_load` | `PL³/48EIz`、R=P/2、ΣR=P |
| `cantilever_tip_bend_{y,z}_release_is_noop` | Timoshenko 挠度、端弯矩 0、端转角解析值 |
| `shear_{y,z}_release_leaves_moment_couple_only` | 只有弯矩偶 `EI/L`、两端剪力 0 |
| `axial_release_at_one_end_carries_no_axial_force` | 轴力 0、`u_b = −αΔtL` |
| `double_translation_or_torsion_release_is_invalid_model` | 4 条机构错误 |
| `all_adjacent_release_without_support_is_mechanism` | 无支座机构；加支座后允许、端力 0 |
| `both_end_bending_release_is_allowed` | 两端铰接允许、端弯矩 0 |
| `partial_release_beam_hinge_column_rigid` | 部分释放允许、梁端 0、柱顶传力、ΣR |
| `partial_release_torsion_transfers_only_through_rigid_member` | 扭转只经刚性轴、`TL/GJ` |
| `released_dof_with_support_constraint` | Released+约束 0 允许；非零指定位移拒绝 |
| `released_dof_with_spring_support` | Released+弹簧：位移 P/k、弹簧力 P、端力 0 |
| `internal_hinge_in_2d_frame_model_new3_is_not_mechanism` | `Model::new(3)` 的 2D 框架内部铰不被机构检查误杀（ndf=3 的分量 2 = θz） |
| `frame3d_release_bits_binding` / `..._wasm_runtime` | wasm 位掩码入口/端位移/错误路径 |
| `internal_hinge_with_free_support_rotations_is_mechanism` | 三铰共线（EB/Timo × 均布/集中）⇒ 直接法 / LDLᵀ / 复用分解都 `INVALID_MODEL`；消息含节点/自由度/相邻单元/建议 |
| `internal_hinge_single_bending_axis_is_still_mechanism` | 只释放 `rz` 同样机构（与释放分量数无关） |
| `internal_hinge_2d_frame_is_mechanism` | 2D 框架（ndf=3）内部铰 + 支座 θz 自由同样显式报机构 |
| `elements_hinged_at_both_ends_are_mechanism` | 两端都铰（单元横向刚度 0）⇒ 显式机构，不返回伪解 |
| `internal_hinge_with_one_fixed_support_rotation_matches_analytic` | 固端-铰-铰内部铰：`7qL⁴/384EI`、R=3qL/4+qL/4、铰端弯矩 0、u_b 回代一致 |
| `single_sided_internal_release_is_finite` | 单侧内部铰对照：有限、铰端弯矩 0、ΣR |
| `support_hinge_simply_supported_beam_still_matches_analytic` | 支座端释放简支梁：`5qL⁴/384EI`、`PL³/48EI`（修复不误杀） |
