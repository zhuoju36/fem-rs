//! 空间框架单元（2 节点，每节点 6 自由度：`u, v, w, rx, ry, rz`）。
//!
//! 结构工程中最常用的空间梁柱单元（12 自由度、12×12 局部刚度矩阵）。
//!
//! **局部坐标**：`e1` 轴由节点 1 指向节点 2；`e2` 轴取全局 x–y 平面内与 `e1`
//! 垂直的方向；`e3` 轴由 `e3 = e1 × e2` 确定（右手系）。
//! 局部轴命名按 **ADR-0021**（bio 仓 `docs/adr/0021-sign-conventions.md`）统一为
//! `e1, e2, e3`。
//!
//! **局部自由度顺序**：`[u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]`。
//!
//! # 端部释放（每端 6 个独立开关，共 12 个）
//!
//! [`Releases3D`] 对 i、j 两端**各自**提供 6 个独立开关，与局部自由度一一对应：
//!
//! | 开关 | 局部 DOF | 释放的端力 | wasm 位掩码 |
//! |---|---|---|---|
//! | [`Releases3D::axial`] | `ux` | 轴力 `N` | bit 0 |
//! | [`Releases3D::shear_y`] | `uy` | 局部 y 向剪力 `V_y` | bit 1 |
//! | [`Releases3D::shear_z`] | `uz` | 局部 z 向剪力 `V_z` | bit 2 |
//! | [`Releases3D::torsion`] | `rx` | 扭矩 `T` | bit 3 |
//! | [`Releases3D::bend_y`] | `ry` | 绕 y 弯矩 `M_y` | bit 4 |
//! | [`Releases3D::bend_z`] | `rz` | 绕 z 弯矩 `M_z` | bit 5 |
//!
//! [`Releases3D::hinge`]（球铰：`ry + rz`）与 [`Releases3D::pin`]
//! （销轴：`ux + rx + ry + rz`）保留为**快捷构造**，语义不变。
//! 位掩码用 [`Releases3D::from_bits`] / [`Releases3D::bits`]；wasm 入口
//! `addFrame3D(..., release_i?, release_j?)` 与 `setFrame3DReleases` 传的就是它。
//!
//! ## 允许 / 禁止组合（机构限制）
//!
//! 释放 = 假定该端力为零，用**静力凝聚**把该自由度从单元方程中消去
//! （见 [`super::condense`]），刚度与荷载一并凝聚到保留自由度。并非任意组合
//! 都物理可解：
//!
//! * **禁止**：两端同时释放**同一平动分量**（`axial` = 局部 x、`shear_y` = 局部 y、
//!   `shear_z` = 局部 z）。该分量两端都没有力边界 ⇒ 构件沿该方向可自由漂移
//!   （刚体平移），是机构 → `INVALID_MODEL`，消息说明分量与处理建议。
//! * **禁止**：两端同时释放**扭转** `torsion`（`rx`）—— 构件绕自身轴可自由
//!   转动（刚体扭转），同样是机构。
//! * **允许**：两端同时释放**弯曲**（`bend_y` / `bend_z`）—— 标准"两端铰接"。
//!   注意单个两端铰接的单元横向刚度为零（无曲率 ⇒ 无弯矩），简支梁必须用
//!   **多个单元**建模；这是正确性判据，不是缺陷（见 `condense.rs` 的测试）。
//! * 其它组合（单端释放任意分量、一端释放平动 + 另一端释放弯曲等）在
//!   `K_bb` 非奇异的范围内允许；若释放组合本身让 `K_bb` 奇异，凝聚入口返回
//!   `INVALID_MODEL` 并列出**释放组合**与建议，不会把 `solve_dense` 的泛化
//!   "矩阵奇异"消息直接抛给调用方。
//!
//! 释放是**单元端部**的属性，因此同一节点上"某梁端铰接、某柱刚接"完全合法
//! （模型层不再要求拆节点），见 [`crate::model::DofState::Conflict`]。
//!
//! ## 结果口径
//!
//! * 被释放的**端力分量恒为 0**（[`Element::local_end_forces`] 对应分量为 0）；
//! * 释放端的**实际端位移**（含被凝聚掉的内部 `u_b`）由
//!   [`Frame3D::local_end_displacements`] 给出（模型层经
//!   [`Element::end_displacements`] / `LinearResult::element_end_displacements`
//!   导出）。画变形图/内力图必须用它：被释放的**节点**自由度不进入方程组，
//!   `LinearResult::displacements` 上该分量为 0，**不是**构件端部的真实转角；
//! * 端部刚域偏移与释放的先后：**先凝聚、后刚臂**（释放作用在构件端面）。
//!
//! ## 非线性 / 施工阶段 / 弧长路径
//!
//! 这些路径**不支持**"同一节点上部分单元释放、部分未释放"的**混合释放**：
//! 遇到 [`crate::model::DofState::Conflict`] 显式报 `INVALID_MODEL`
//! （建议拆节点或改用线性静力），不会静默按错误刚度计算。
//! 全部相邻单元都释放（[`crate::model::DofState::Released`]）的释放在这些
//! 路径里仍按"剔除自由度"处理（与线性路径同口径）。
//!
//! **默认行为：Timoshenko（含剪切变形）**。
//!
//! 剪切面积默认取 `A_s = κ·A`（矩形截面 `κ = 5/6`，见 [`SHEAR_FACTOR_RECT`]），
//! 剪切模量 `G = E/(2(1+ν))` 由构造函数的 `nu` 决定（内核**不再**假定 `ν = 0.3`）。
//! 把剪切面积显式设为 `f64::INFINITY`（[`Frame3D::with_euler_bernoulli`]）即退化为
//! Euler–Bernoulli，作为与经典解对拍的开关。
//!
//! **局部刚度矩阵组成**（Timoshenko，`φ = 12·E·I/(G·A_s·L²)`）：
//!
//! * 轴向（`u1, u2`）：`EA/L`
//! * 扭转（`rx1, rx2`）：`GJ/L`，`G = E/(2(1+ν))`
//! * 绕 z 弯曲（`v, rz`）：`EIz/(L³(1+φ_z)) · [12, 6L, -12, 6L; 6L, (4+φ_z)L², -6L, (2-φ_z)L²; …]`，
//!   `φ_z = 12·E·Iz/(G·A_sy·L²)`（横向剪力沿局部 y ⇒ 用 `A_sy`）
//! * 绕 y 弯曲（`w, ry`）：`EIy/(L³(1+φ_y)) · [12, -6L, -12, -6L; -6L, (4+φ_y)L², 6L, (2-φ_y)L²; …]`，
//!   `φ_y = 12·E·Iy/(G·A_sz·L²)`（横向剪力沿局部 z ⇒ 用 `A_sz`）
//!   （`ry` 与 `w` 的符号约定：绕 +y 的转动使梁向 −z 弯曲，故 `6L` 项符号与绕 z 弯曲相反）
//!
//! `φ = 0` 时 `(4+φ, 2-φ) → (4, 2)`、`1/(1+φ) → 1`，即 Euler–Bernoulli 刚度块。
//! 注意 Timoshenko 刚度块的 `1/(1+φ)` 因子不可省：缺了它悬臂端部挠度会算成
//! `PL³(4+φ)/(12EI(1+φ))`，而正确解是 `PL³(4+φ)/(12EI) = PL³/3EI + PL/(κGA)`。
//!
//! # 惯性积 `Iyz`（斜交截面 / 非主轴弯曲）
//!
//! ## 定义（全内核唯一的符号约定）
//!
//! 取局部截面坐标 `(y, z)`，`x` 沿杆轴：
//!
//! ```text
//!   Iy = ∫_A z² dA,    Iz = ∫_A y² dA,    Iyz = +∫_A y·z dA
//! ```
//!
//! **本内核统一取 `Iyz = +∫_A y·z dA`**（既不是 `−∫y z dA`，也不是
//! `∫|y z| dA` 之类的变体）。`Iyz` 的**符号**完全由这一条定义、加上局部轴的
//! 右手系决定；下面给出"从定义到矩阵元素"的完整推导，
//! 任何一步翻转都会让斜交梁的耦合方向反号（结果仍然"像模像样"，只是错的）。
//!
//! ## 从定义到矩阵元素
//!
//! 1. **截面运动学**（局部右手系，`θ_y / θ_z` 为绕 `+y / +z` 的转角）：
//!    截面上一点 `(y, z)` 的轴向位移
//!
//!    ```text
//!      u_x(x,y,z) = u(x) + θ_y·z − θ_z·y
//!    ```
//!
//!    （`θ_z × (0,y,z)` 给出 `−θ_z·y`，`θ_y × (0,y,z)` 给出 `+θ_y·z`），
//!    故 `ε_x = u' + θ_y'·z − θ_z'·y`。
//!
//! 2. **应变能**（截面形心在原点 ⇒ `∫y dA = ∫z dA = 0`，轴力与弯曲不耦合）：
//!
//!    ```text
//!      U = ½∫_0^L E·∫_A ε_x² dA dx
//!        = ½∫_0^L E·[ Iy·θ_y'² − 2·Iyz·θ_y'θ_z' + Iz·θ_z'² ] dx
//!    ```
//!
//! 3. **换到本内核的"标准转角"** `ψ_y := −θ_y`、`ψ_z := θ_z`
//!    （Euler–Bernoulli 下即 `ψ_y = w'`、`ψ_z = v'`，与既有弯曲块的
//!    `flipped` 符号约定一致，见 [`Frame3D::add_bending_block`]）：
//!
//!    ```text
//!      U = ½∫_0^L [ ψ_y' ψ_z' ]·E·[ Iy   Iyz ]·[ ψ_y' ] dx
//!                                  [ Iyz  Iz  ]  [ ψ_z' ]
//!    ```
//!
//!    即**弯矩–曲率关系**（记 `κ_y := ψ_y' = −θ_y'`、`κ_z := ψ_z' = θ_z'`，
//!    截面弯矩 `M_y := −f_ry = ∫σ_x·z dA`、`M_z := +f_rz = −∫σ_x·y dA`）：
//!
//!    ```text
//!      [ M_y ]     [ Iy   Iyz ] [ κ_y ]
//!      [ M_z ] = E·[ Iyz  Iz  ] [ κ_z ]
//!    ```
//!
//!    **耦合项 `+E·Iyz` 正是定义 `Iyz = +∫y z dA` 的直接结果**：
//!    `∂U/∂ψ_y' = E·(Iy·ψ_y' + Iyz·ψ_z')`、
//!    `∂U/∂ψ_z' = E·(Iyz·ψ_y' + Iz·ψ_z')`。
//!    若把定义改成 `−∫y z dA`，两个耦合项**同时**变号 ——
//!    这等价于把 `ψ_z` 反号，也就是把**另一个弯曲平面**的转角定义反了；
//!    同一份 `Iy, Iz, Iyz` 数据配错定义，得到的正是**镜像的耦合方向**。
//!
//! 4. **12 自由度离散**：把上式代回 `(v, rz)`（绕 z 弯曲）与 `(w, ry)`（绕 y 弯曲）
//!    两个平面对，`Iyz` 只出现在这两个平面**之间**。注意 `ry` 与 `ψ_y = −θ_y`
//!    差一个符号，所以 `(ry, w)` 相关元素相对 `(rz, v)` 元素还要乘 `−1`：
//!    实现里用 `SGN = [1, −1, 1, 1, 1, −1, 1, 1]` 一次做掉，避免逐元素手写符号。
//!
//! ## 耦合下的 Timoshenko `φ`：推导与理由
//!
//! 耦合后**不能**"每个平面各取一个 `φ` 再拼起来"：`φ = 12EI/(G·A_s L²)` 里的
//! `EI` 在耦合后不再是对角量，而 `s = G·A_s·γ` 仍按方向独立。本实现直接取
//! **精确解形式的单元刚度**（对端部集中荷载精确），推导如下。
//!
//! 记 `ψ = (ψ_y, ψ_z)`、`d = (v, w)`、`γ = (v' − ψ_z, w' − ψ_y)`，
//!
//! ```text
//!   C = E·[ Iy   Iyz ]  （对称正定，要求 Iy·Iz > Iyz²）
//!          [ Iyz  Iz  ]
//!   S = diag(G·A_sy, G·A_sz)        （A_sy 承担 v 向剪力 ⇒ 绕 z 弯曲，与原实现同口径）
//!   U = ½∫[ ψ'ᵀ·C·ψ' + γᵀ·S·γ ] dx
//! ```
//!
//! 平衡给出 `s = S·γ = const`、`m' = −s`（`m = C·ψ'`），故 `m` 沿 `x` 线性、
//! `ψ` 二次、`d` 三次 —— 这与经典 Timoshenko 单元（`v` 三次 + `ψ` 二次）的
//! **精确解空间完全相同**，因此以两端 8 个节点值为参数解出的刚度就是精确刚度。
//!
//! 实现上把两个平面写进同一套 2×2 记号（令 `ψ′ = (ψ_z, ψ_y)`，使
//! `d' = ψ′ + S⁻¹s` 不带置换矩阵，`C′ = E·[[Iz, Iyz],[Iyz, Iy]]`），记
//!
//! ```text
//!   H = (L³/12)·C′⁻¹ + L·S⁻¹          （**对称**）
//!   Δψ′ = ψ′₂ − ψ′₁,   Δd = d₂ − d₁,   B = Δd − L·ψ′₁
//!   s   = H⁻¹·(B − ½L·Δψ′)
//!   m₀  = C′·Δψ′/L + ½L·s ,   m_L = C′·Δψ′/L − ½L·s
//!   f₁  = −[m₀; s],   f₂ = [m_L; s]
//! ```
//!
//! `Iyz = 0` 时 `H` 退化为 `diag(L³/(12EIz) + L/(G·A_sy), L³/(12EIy) + L/(G·A_sz))`，
//! 上式**逐项还原**成经典 `φ` 修正块（测试
//! `coupled_block_reduces_to_classic_phi_block` 严格比较全部 64 个元素）；
//! 纯弯（`s = 0`）时严格给出 `m = C·ψ'`，即上面的 2×2 弯矩–曲率关系。
//!
//! **为什么不用"把两个 `φ` 取平均/只作用在对角"的近似**：那样在 `Iyz ≠ 0` 时
//! 既不保证对称，也不满足纯弯退化 —— 纯弯下会给出偏差 `O(Iyz²/(Iy·Iz))` 的伪刚度，
//! 而纯弯恰恰是斜交梁最常被使用的状态。精确解形式在 `Iyz → 0` 时连续退化为
//! 既有实现（`Iyz == 0` 走独立分支 ⇒ 与旧实现**逐位**一致，见字段 `iyz` 的文档）。
//!
//! **显式说明的歧义点**：`A_sy / A_sz` 是标量近似，真实截面的剪切修正系数并不随
//! 轴旋转（它本身是方向相关的近似量）。本实现在**调用方给定的局部 y/z 方向**上
//! 直接使用 `A_sy / A_sz`，不对它们做任何旋转；若调用方按主惯性轴给剪切面积，
//! 请同时按同一组轴给 `Iy / Iz / Iyz`。对矩形截面（`A_sy = A_sz = κA`）两者无差别，
//! 旋转矩形的验收测试即覆盖这一情形。
//!
//! ## 几何刚度（P-Δ）与 `Iyz`：**无关**（不是"未实现"，而是本来就不含）
//!
//! 几何刚度来自轴力 `N = ∫σ_x dA` 通过横向挠曲斜率做的二阶功：
//!
//! ```text
//!   Π₂ = ½∫N·[ (v')² + (w')² ] dx
//! ```
//!
//! 该式**对 `v / w` 对角**，且**不含 `Iy / Iz / Iyz`**（轴力是截面积分，
//! 不是惯性矩）。因此 `Iyz ≠ 0` 时几何刚度矩阵与 `Iyz = 0` 时**完全相同**，
//! 不存在需要补的耦合项 —— 补一个反而是错的。测试
//! `geometric_stiffness_is_independent_of_iyz` 对此给出逐位证据。
//!
//! # 分布荷载的形函数与符号约定
//!
//! 单元支持**横向**的线性分布荷载（局部 y / z），两端集度 `q1`（节点 1）、
//! `q2`（节点 2）：
//!
//! ```text
//!   q(s) = q1 + (q2 − q1)·s/L,     s ∈ [0, L]（节点 1 → 节点 2）
//! ```
//!
//! * `q1 / q2` 单位 **力/长度**，沿局部 **+y**（[`Frame3D::udl_y`]）或
//!   **+z**（[`Frame3D::udl_z`]）；向下压局部 +y 梁就传负值；
//! * `q1 == q2 = q` 即**均布**（[`Frame3D::with_udl`]）（三角形取 `q1 = 0`
//!   或 `q2 = 0`，梯形取两者不等）；
//! * 局部轴：`x` 由节点 1 指向节点 2，`y` 在全局 x–y 平面内与 `x` 垂直，
//!   `z = x × y`（右手系）。**正集度沿轴的 + 方向**，所以"重力方向"的荷载
//!   要按 `−g` 投影到局部轴后再传（自重路径就是这么做的）。
//!
//! ## Hermite 形函数与一致节点荷载
//!
//! 等截面梁的横向位移用三次 Hermite 插值（`ξ = s/L`，转角取 `θ = dv/ds`）：
//!
//! ```text
//!   N1 = 1 − 3ξ² + 2ξ³          N2 = L(ξ − 2ξ² + ξ³)
//!   N3 = 3ξ² − 2ξ³              N4 = L(−ξ² + ξ³)
//! ```
//!
//! 一致节点荷载为 `f_i = ∫₀^L q(s)·N_i(s) ds`。所需的积分（独立于 `q1/q2`）：
//!
//! ```text
//!   ∫₀¹ N1 dξ = 1/2      ∫₀¹ ξ·N1 dξ = 3/20
//!   ∫₀¹ N2/L dξ = 1/12   ∫₀¹ ξ·N2/L dξ = 1/30
//!   ∫₀¹ N3 dξ = 1/2      ∫₀¹ ξ·N3 dξ = 7/20
//!   ∫₀¹ N4/L dξ = −1/12  ∫₀¹ ξ·N4/L dξ = −1/20
//! ```
//!
//! 代入 `q(ξ) = q1 + (q2−q1)·ξ` 得**梯形闭式**（`q1` 在 `s = 0`、`q2` 在 `s = L`）：
//!
//! ```text
//!   剪力  f_v1 = L(7q1 + 3q2)/20          f_v2 = L(3q1 + 7q2)/20
//!   弯矩  f_θ1 = +L²(3q1 + 2q2)/60        f_θ2 = −L²(2q1 + 3q2)/60
//! ```
//!
//! 校验：`q1 = q2 = q` 时回到 `qL/2`、`±qL²/12`；`q1 = 0, q2 = q0`（三角形）时
//! `f_v1 = 3q0L/20`、`f_v2 = 7q0L/20` —— 两者之和恒为
//! `L(q1+q2)/2`（荷载合力），这是任何一致荷载都必须满足的**平衡**条件。
//! 注意 `f_v` 是**单元节点上的一致荷载**，不是简支梁的支座反力：
//! 两端固支时它才直接等于固端剪力（三角形时 `3:7`）；简支梁的支座反力由
//! 静力平衡是 `1:2`（`q0L/6`、`q0L/3`），差的那部分正是由释放端弯矩的
//! 静力凝聚 + 整体装配"重新分配"出来的（测试
//! `triangular_simply_supported_matches_analytic` 验证 1:2）。
//!
//! ## 到 12 自由度的映射（符号）
//!
//! * **局部 y 平面**（`v, rz`）：`rz = dv/ds`，闭式**直接**填
//!   `f[1] = f_v1`、`f[5] = f_θ1`、`f[7] = f_v2`、`f[11] = f_θ2`；
//! * **局部 z 平面**（`w, ry`）：右手系下 `ry = −dw/ds`（绕 +y 的转动使梁向 −z
//!   弯曲），故力矩分量**取反**：`f[2] = f_v1`、`f[4] = −f_θ1`、`f[8] = f_v2`、
//!   `f[10] = −f_θ2`。与均布路径的 `f[4] = −qzL²/12`、`f[10] = +qzL²/12` 一致。
//!
//! ## 端力一致性与自重
//!
//! 梯形荷载走与均布/自重**相同**的机制：装配层把 [`Element::equivalent_nodal_loads`]
//! 当外荷载，[`Element::tangent`] 用 `f_int = K·u − f_equiv` 扣掉它，所以
//! `local_end_forces` 报出的就是物理端力（不会再被扣一次）。自重仍是**均布**，
//! 内部以 `(q, q)` 调用同一闭式，行为不变。
//!
//! **逐位兼容**：`q1 == q2` 时直接走改造前的 `qL/2`、`±qL²/12` 表达式
//! （不走梯形闭式），因此均布荷载与旧实现 `to_bits` 级一致 —— 梯形闭式在代数上
//! 等于均布，但 `l*(10q)/20` 与 `q*l/2` 的舍入可能不同。
//!
//! ## 与固端弯矩的独立核对（力法）
//!
//! 两端固支梁的固端弯矩可由力法（去掉转动约束、用单位弯矩的虚功）独立写出：
//!
//! ```text
//!   M_A = −∫₀^L q(x)·x(L−x)²/L² dx = −L²(3q1 + 2q2)/60
//!   M_B = −∫₀^L q(x)·x²(L−x)/L² dx = −L²(2q1 + 3q2)/60
//! ```
//!
//! 与上面的 `f_θ1`、`f_θ2` 只差符号约定（`f_θ` 是"节点作用在单元上的力矩"，
//! 而 `M_A/M_B` 是"外荷载产生的固端弯矩"，两者反号）。测试
//! `trapezoid_fixed_end_moments_match_force_method` 对本式做对拍。
//!
//! # 端部刚域偏移（`offset_i / offset_j`）
//!
//! ## 语义
//!
//! **构件端面相对节点（单元端点）的刚臂偏移，全局坐标**。取全局坐标的理由与
//! [`Link`](super::link::Link) 一致：局部系随几何转动，若偏移按局部坐标解释，
//! 改变截面朝向或杆件方位时偏移会"跟着转"，同样的输入描述的是不同的构件 ——
//! 这是最难察觉的一类建模错误。`offset_i = [e, 0, 0]` 永远是全局 `+x` 方向。
//!
//! 记 `r_i = offset_i`：构件 i 端面位于 `x_node_i + r_i`。
//! **刚臂是纯运动学连杆**：构件自身的弹性长度仍是两节点间距 `L`，偏移**不改变 `L`**
//! （要缩短构件，请在偏移点建节点）。这就是 `K_node = Aᵀ·K_member·A` 的含义。
//!
//! ## 变换矩阵
//!
//! 小转动下（`θ` 为节点转角，`S = skew(r) = [[0,−r_z,r_y],[r_z,0,−r_x],[−r_y,r_x,0]]`）：
//!
//! ```text
//!   u_m = u_n + θ × r = u_n − S·θ ,        θ_m = θ_n
//!
//!        [ I   −S ]                        [ q_m,i ]   [ A₆(r_i)   0      ] [ q_n,i ]
//!   A₆ = [ 0    I ] ,          q_m =      [ q_m,j ] = [   0     A₆(r_j) ] [ q_n,j ]
//! ```
//!
//! `A` 为 12×12（两块 6×6 块对角），`q = (u_x,u_y,u_z,θ_x,θ_y,θ_z)`。
//! 刚度与等效荷载：
//!
//! ```text
//!   K_node = Aᵀ·K_member·A ,    f_node = Aᵀ·f_member
//! ```
//!
//! ## 端力反变换（只报构件端面）
//!
//! ```text
//!   F_m = F_n ,    M_m = M_n − r × F_n      ⇔   f_member = A⁻ᵀ·f_node
//! ```
//!
//! 等价的节点侧关系是 **`M_node = M_member + r × F_member`** —— 刚臂把构件端面的
//! 力原样搬到节点，并把"力 × 偏心"的力矩加到节点上。
//! [`Element::local_end_forces`] 报的是**构件端面**的力；
//! **刚臂内部的弯矩/剪力不输出**（刚臂是刚体，内部无内力，端力只在构件端面有定义）。
//!
//! 例（验收测试 `offset_axial_eccentricity_gives_node_moment`）：沿全局 `x` 的悬臂、
//! 节点在 `z = 0`、i 端轴向偏心 `r_i = (e,0,0)`、端部竖向力 `P`（全局 `z`）⇒
//! 构件端面弯矩 `P·L`，而节点弯矩 `M_y = P·L + P·e`（`(e,0,0)×(0,0,−P) = (0, e·P, 0)`）。
//!
//! ## 与端部释放的次序
//!
//! **先释放（在构件端面上静力凝聚）→ 再上刚臂**：
//! `K_member(12×12) → condense(释放自由度) → 旋转 T → Aᵀ(·)A`。
//! 物理上铰在**构件端面**而不是节点上；若先上刚臂再释放，被凝聚掉的会是**节点**的
//! 转角（刚臂平移使节点力矩 ≠ 构件端面力矩），出来的零弯矩落在错误的面。
//! 测试 `offset_with_release_moves_hinge_to_member_end` 验证：端部铰 + 偏心时
//! 构件端面弯矩为 0，而节点处仍有偏心弯矩 `r × F`。
//!
//! ⚠️ **模型层的既有行为（不是本单元的选择）**：`Model` 把"被端部释放的自由度"
//! 直接从方程组里**剔除**（见 `model::DofState`），因此该节点的转角解恒为 0。
//! 于是铰端的刚臂只保留平动传递（`u_m = u_n`），转动耦合 `θ × r` 在铰端不参与。
//! 端部铰 + 大偏心请**拆节点**建模（或改用偏移点建节点），否则偏心转动效应会丢失。
//!
//! ## 自重与等效节点荷载
//!
//! 一致节点荷载先在**构件局部系**生成（含端弯矩），经释放凝聚、`T` 旋转后，
//! 再过 `Aᵀ` 变换到节点：`f_node = Aᵀ·Tᵀ·f_member`。
//! 于是偏心构件在节点上得到**附加节点弯矩** `r × F`（分布力合力对节点的矩），
//! 总反力仍严格等于总重量（测试 `offset_self_weight_equilibrium`）。
//!
//! ## 质量
//!
//! [`Element::lumped_mass`] 仍按"每端一半"放到**节点**上：集中质量模型里质量
//! 本来就挂在节点上，刚臂只影响刚度与荷载，不移动集中质量、也不产生转动惯量。
//!
//! ## 几何一致性的边界（显式说明，不是"未实现"）
//!
//! 本实现把偏移当作**纯运动学连杆**：构件仍在**节点连线上**、弹性长度仍是节点间距
//! `L`、局部轴仍由节点连线定义（这正是 `K_node = Aᵀ·K_member·A` 的含义）。
//! 由此产生一条必须知道的限制：
//!
//! * **刚体运动**：`r_i = r_j`（整根构件被平移）时，刚体平移/转动都**严格**不产生内力；
//!   `r_i ≠ r_j` 时构件在模型里仍按节点连线定位，而刚臂把它的端面放到了
//!   `x_node + r`，两者差一个 `O(r_j − r_i)` 的几何错位 —— 整体刚体转动会带来
//!   该量级的伪变形。**线性静力分析（支座已约束、无整体刚体位移）不受影响**，
//!   但不要指望这个单元在"整体刚体转动"下内力严格为零。
//! * **构件长度**：偏移**不缩短**构件。要建"截面从柱边开始"的真实构件，
//!   **请在偏移点建节点**（此时 `offset = 0`，模型完全精确），
//!   或按 `L_member = L − e_i − e_j` 另行换算截面/刚度。
//! * 侧向偏移在两端不同（两端偏移之差不为零且不沿杆轴）等价于一根**斜置**构件；
//!   本模型按节点连线定向，属于小偏心的近似处理 —— 这种建模请优先用偏移点建节点。
//!
//! 没有把这些组合做成 `NOT_IMPLEMENTED` 的理由：它们的运动学（`A` / `A⁻ᵀ`）是
//! **精确**的，误差只来自"构件位置按节点连线理想化"这一条建模约定，
//! 而这正是 `K_node = Tᵀ·K_member·T` 这一提法本身指定的约定；
//! 强行拒绝会挡住"两端同偏移"这种完全精确的常用建模。
//!
//! ## 零值与逐位一致
//!
//! `Iyz == +0.0`（缺省）与 `offset_i == offset_j == [0,0,0]`（缺省）都走
//! **独立分支**：完全不经过新增的 2×2 / 刚臂运算，因此与改造前的实现
//! **逐位一致**（`assert_eq!` 级别的测试：`zero_iyz_is_bit_identical_to_legacy`、
//! `zero_offset_is_bit_identical_to_legacy`）。
//!
//! # 温度荷载
//!
//! 温度产生的是**约束应变（初应变）**，不是外力。受约束时才有内力，自由时
//! **内力为零**。实现与分布荷载同一机制（等效节点荷载）：
//!
//! ```text
//!   f_th = ∫ Bᵀ·D·ε0 dV        （热荷载向量，进入 RHS 的 f_equiv）
//!   f_int = K·u − f_th          （受约束时非零）
//!   R = Σ f_int − F_applied     （反力，热应力已含在 f_int 里）
//! ```
//!
//! `α` 是**线膨胀系数**（1/K），由调用方按材料给出（`with_thermal_expansion(α)`；
//! 内核**不查表**、也不要求 `Material` 结构体带 α）。温度状态由
//! `with_temperature(Δt, ΔT_g)` 给出。
//!
//! ## 均匀升温 `Δt`（沿截面常数）
//!
//! 自由轴向应变 `ε0 = α·Δt`，B 矩阵轴向分量为 `[−1/L, +1/L]`：
//!
//! ```text
//!   f_th = EA·α·Δt·[−1, +1]   （自由度 u1, u2）
//! ```
//!
//! 两端固定时 `f_int = −f_th`，轴力 `N = −local[0] = −EA·α·Δt`（**压**）；
//! 一端固定一端自由时 `u₂ = α·Δt·L`、`f_int ≡ 0`。
//!
//! ## 温度梯度 `ΔT_g`（沿局部 **+z**，即截面高度方向）
//!
//! 定义 `ΔT_g = T(+h_z/2) − T(−h_z/2)`（**+z 侧更热为正**），`h_z` 为截面沿
//! 局部 z 的高度。截面内自由应变 `ε0(z) = α·ΔT_g·z/h_z`。按本单元运动学
//! `ε_x = u′ − κ_y·z − κ_z·y`（`κ_y = ψ_y′ = w″`），令机械应变为零得**自由曲率**
//!
//! ```text
//!   κ_y0 = −α·ΔT_g/h_z          （绕 y 弯曲，即 x–z 平面内挠曲）
//!   κ_z0 = 0
//! ```
//!
//! 即 +z 侧更热时构件向 **−z 侧拱起**（水平梁"上热下冷"时向上拱）。
//! 热弯矩矢量（`κ0′ = (κ_z0, κ_y0)`，`C′ = E·[[Iz,Iyz],[Iyz,Iy]]` 同耦合弯曲）：
//!
//! ```text
//!   m0 = C′·κ0′ = E·(Iyz·κ_y0, Iy·κ_y0)     （分量 M_z, M_y）
//! ```
//!
//! 一致热荷载在 8 个弯曲自由度 `[rz1,ry1, v1,w1, rz2,ry2, v2,w2]` 上为
//! （`SGN = [1,−1]` 是 `M_y ↔ −f_ry` 的符号约定，与刚度矩阵同一套）：
//!
//! ```text
//!   f_th(node 1) = −SGN·[M_z, M_y] ,   f_th(node 2) = +SGN·[M_z, M_y]
//!                ⇒ f_rz1 = −M_z = −E·Iyz·κ_y0
//!                  f_ry1 = +M_y = +E·Iy·κ_y0
//!                  f_rz2 = +M_z ,  f_ry2 = −M_y        （v、w 分量为 0）
//! ```
//!
//! 两端固定（`u = 0`）时 `f_int = −f_th`，于是
//!
//! ```text
//!   local[4]  = f_ry1 = +E·Iy·α·ΔT_g/h_z
//!   local[10] = f_ry2 = −E·Iy·α·ΔT_g/h_z
//! ```
//!
//! 物理端弯矩（`M_y = −f_ry`，右手定则 +y 为正）为
//! `M_y = −local[4] = −E·Iy·α·ΔT_g/h_z`；`Iyz ≠ 0` 时还会伴随
//! `M_z = ±E·Iyz·α·ΔT_g/h_z`（**耦合弯曲下热曲率也产生 M_z**），本实现一并给出
//! （不是近似：见下面的推导）。
//!
//! ### 闭式推导（含 `Iyz`）
//!
//! 把模块文档"耦合下的 Timoshenko φ"里的本构换成 `m = C′(ψ′ − κ0′)`，
//! 重新积分 `∫ψ dx`：`κ0′` 只通过 `Σ = m₀ + m_L` 进入，`s = H⁻¹(B − ½LΔψ′)`
//! **完全不变**，而 `Σ = 2C′(Δψ′/L − κ0′)`。于是
//! `m₀ = C′(Δψ′/L − κ0′) + ½Ls`、`m_L = C′(Δψ′/L − κ0′) − ½Ls` ——
//! 热项就是在两端各叠一个 `∓C′κ0′`。这与 `Iyz = 0` 的经典结果
//! `f_th = EI·κ0·[0,−1,0,+1]` 一致（见验收测试）。
//!
//! ## 截面高度 `h_z`
//!
//! 构造参数没有 `h_z`：优先 `with_section_depth(h_z)`（沿局部 **z** 的高度）；
//! 未给出时按**矩形等效** `h_z = sqrt(12·Iy/A)` 反算（对矩形精确，对其它截面是
//! 等效高度）。梯度 ≠ 0 且无法反算时显式报错（不静默假设）。
//!
//! 单元**添加之后**要改高度时用 [`Element::set_section_depth`]（与 builder 同语义），
//! 这是建模层（wasm `setFrameSectionDepth`）的入口；**不要**在调用方缩放
//! `ΔT_g` 去抵消错误的 `h_z`。
//!
//! ## 与外荷载的区别
//!
//! `f_th` 与 `udl_*` 的等效节点荷载一样进入 `f_equiv`，**不参与反力平衡**；
//! 温度不是外力，不能按集中力施加（否则反力与内力都错）。
//!
//! ## 逐位兼容
//!
//! `α == 0` 或 `Δt == ΔT_g == 0` 时热荷载分支被**完全跳过**，不产生额外
//! 浮点运算，与改造前逐位一致（`tests/thermal_analytic.rs` 的 `to_bits` 对拍）。
//!
//! # 初始应变（预应力）
//!
//! [`Frame3D::with_initial_strain`] 给出**均匀初始（无应力）应变** `ε0`
//! （无量纲）。它与温度均匀分量数学等价（`ε0 ↔ α·Δt`），但**不经过线膨胀
//! 系数**：`α` 可以保持 0，因此"预应力工况"与"温度工况"在模型层可区分，
//! 且量纲正确（应变是无量纲数，不是温度）。
//!
//! ```text
//!   f_pres = ∫ Bᵀ·D·ε0 dV = EA·ε0·[−1, 0, …, 0, +1]   （u1, u2）
//!   f_int  = K·u − f_th − f_pres
//! ```
//!
//! 两端固定、`u = 0` 时轴力 `N = −local[0] = −EA·ε0`；**`ε0 < 0`（无应力长度
//! 更短）= 预张，`N > 0`**；`ε0 > 0` = 预压。一端固定一端自由时杆件伸长
//! `ε0·L`、内力为零。
//!
//! 与温度**可共存**：`ε_eff = α·Δt + ε0`，两个等效荷载相加。只支持**沿杆长
//! 常数**的均匀初始应变；沿截面高度的梯度是**曲率**（不是轴向初应变），
//! 仍由温度梯度分支处理。
//!
//! ## 已知局限
//!
//! * 不支持锚固滑移、预应力筋与混凝土的**无粘结/有粘结**差异（等效荷载法
//!   一律按有粘结、应变沿杆长常数处理）；
//! * 不支持沿杆长变化的初始应变（分段常数请拆成多个单元）；
//! * 不支持初始曲率/初始弯矩（只有轴向初应变这一种"无应力状态"）；
//! * 线性屈曲的 `K_g` 含预应力轴力，但**不**做几何非线性重分布（要重分布请用
//!   共旋/非线性路径）。

use super::condense::{condense, released_displacements};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, transpose};

/// 空间框架端部释放：**每端 6 个独立开关，共 12 个**。
///
/// 开关与局部自由度的对应见模块文档"端部释放"：
/// `axial → ux`、`shear_y → uy`、`shear_z → uz`、`torsion → rx`、
/// `bend_y → ry`、`bend_z → rz`。
///
/// # 机构限制
///
/// * 两端同时释放**同一平动分量**（`axial` / `shear_y` / `shear_z`）→
///   构件沿该方向可自由漂移（刚体平移），[`Element::tangent`] 等入口返回
///   `INVALID_MODEL`；
/// * 两端同时释放**扭转** `torsion` → 绕杆轴的刚体扭转，同样报机构错误；
/// * 两端同时释放**弯曲** `bend_y` / `bend_z` 是允许的（标准两端铰接）。
///
/// 详细说明、结果口径与位掩码定义见模块文档。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Releases3D {
    /// 释放轴向（局部 `ux`，轴力 `N`）
    pub axial: bool,
    /// 释放**局部 y 向平动**（`uy`，局部 y 向剪力 `V_y`）—— 本版新增
    pub shear_y: bool,
    /// 释放**局部 z 向平动**（`uz`，局部 z 向剪力 `V_z`）—— 本版新增
    pub shear_z: bool,
    /// 释放扭转（局部 `rx`，扭矩 `T`）
    pub torsion: bool,
    /// 释放绕 y 轴的弯矩（局部 `ry`，`M_y`）
    pub bend_y: bool,
    /// 释放绕 z 轴的弯矩（局部 `rz`，`M_z`）
    pub bend_z: bool,
}

impl Releases3D {
    /// 固结端。
    pub fn fixed() -> Self {
        Self::default()
    }
    /// 铰接端（释放绕 y、绕 z 的弯矩；轴力、剪力与扭矩仍传递 —— 即"球铰"）。
    pub fn hinge() -> Self {
        Self {
            bend_y: true,
            bend_z: true,
            ..Self::default()
        }
    }
    /// 销轴端（释放轴向、两向弯矩与扭转；两个横向平动仍传递）。
    pub fn pin() -> Self {
        Self {
            axial: true,
            torsion: true,
            bend_y: true,
            bend_z: true,
            ..Self::default()
        }
    }

    /// **位掩码的全部合法位**（bit 0..5 对应 `ux, uy, uz, rx, ry, rz`）。
    pub const ALL_BITS: u32 = 0b11_1111;

    /// 单端的位掩码：bit 0 = `ux`、bit 1 = `uy`、bit 2 = `uz`、
    /// bit 3 = `rx`、bit 4 = `ry`、bit 5 = `rz`。
    ///
    /// wasm 入口 `addFrame3D(..., release_i?, release_j?)` /
    /// `setFrame3DReleases` 直接用这个编码。
    pub fn bits(&self) -> u32 {
        (self.axial as u32)
            | ((self.shear_y as u32) << 1)
            | ((self.shear_z as u32) << 2)
            | ((self.torsion as u32) << 3)
            | ((self.bend_y as u32) << 4)
            | ((self.bend_z as u32) << 5)
    }

    /// 由**位掩码**构造（bit 0..5 含义同 [`Releases3D::bits`]）。
    ///
    /// 超出 [`Releases3D::ALL_BITS`] 的位视为非法（`INVALID_MODEL`）——
    /// 不静默忽略，否则调用方传错位序会得到"看起来正常但释放错了分量"的结果。
    pub fn from_bits(bits: u32) -> Result<Self> {
        if bits & !Self::ALL_BITS != 0 {
            return Err(FemError::Invalid(format!(
                "Releases3D::from_bits: 非法位掩码 0x{bits:X}（只允许 bit 0..5，\
                 即 0x{:X}；对应 ux, uy, uz, rx, ry, rz）",
                Self::ALL_BITS
            )));
        }
        Ok(Self {
            axial: bits & (1 << 0) != 0,
            shear_y: bits & (1 << 1) != 0,
            shear_z: bits & (1 << 2) != 0,
            torsion: bits & (1 << 3) != 0,
            bend_y: bits & (1 << 4) != 0,
            bend_z: bits & (1 << 5) != 0,
        })
    }

    /// 两个释放集的**并集**（用于 wasm `hinge1` 与位掩码同时给出时合并）。
    pub fn union(self, other: Self) -> Self {
        Self {
            axial: self.axial || other.axial,
            shear_y: self.shear_y || other.shear_y,
            shear_z: self.shear_z || other.shear_z,
            torsion: self.torsion || other.torsion,
            bend_y: self.bend_y || other.bend_y,
            bend_z: self.bend_z || other.bend_z,
        }
    }

    /// 是否没有任何释放（固结端）。
    pub fn is_empty(&self) -> bool {
        self.bits() == 0
    }
}

/// 矩形截面的剪切修正系数 `κ = 5/6`。
///
/// 剪切面积默认取 `A_s = κ·A`。非矩形截面（工字钢、圆管等）由调用方用
/// [`Frame3D::with_shear_areas`] / [`Frame3D::with_shear`] 显式给出 `A_s`。
pub const SHEAR_FACTOR_RECT: f64 = 5.0 / 6.0;

/// 对称 2×2 矩阵求逆（行主序 `[m00, m01, m10, m11]`，要求 `m01 == m10`）。
///
/// 只用于耦合弯曲的 `C′`、`H`（两者解析对称）：返回的逆矩阵**严格对称**
/// （`[m01]` 与 `[m10]` 写同一个表达式），因此 8×8 弯曲块严格对称。
fn inv2(m: [f64; 4]) -> [f64; 4] {
    let det = m[0] * m[3] - m[1] * m[1];
    if det == 0.0 {
        // 调用方已在 `check_iyz` 拒绝非正定截面；这里只防 0 除（结果不会更坏）
        return [0.0; 4];
    }
    let inv = 1.0 / det;
    let off = -m[1] * inv;
    [m[3] * inv, off, off, m[0] * inv]
}

/// 空间框架单元。
#[derive(Debug, Clone)]
pub struct Frame3D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 泊松比 `ν`：`G = E/(2(1+ν))`，同时用于**扭转**刚度 `GJ` 与**剪切**刚度 `G·A_s`
    pub nu: f64,
    /// 截面面积
    pub a: f64,
    /// 绕 y 轴的惯性矩（用于绕 y 弯曲）
    pub iy: f64,
    /// 绕 z 轴的惯性矩（用于绕 z 弯曲）
    pub iz: f64,
    /// 扭转常数
    pub j: f64,
    /// **惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标；缺省 `0` = 主惯性轴）。
    ///
    /// 符号约定见模块文档"惯性积 `Iyz`"一节：正的 `Iyz` 使
    /// `[M_y; M_z] = E·[[Iy, Iyz],[Iyz, Iz]]·[κ_y; κ_z]` 的**耦合项为正**，
    /// 其中 `κ_y = −θ_y'`、`κ_z = θ_z'`。
    ///
    /// * `Iyz == +0.0`（缺省）：**完全走改造前的代码路径**，与旧实现逐位一致；
    /// * `Iyz ≠ 0`：弯曲用耦合的 2×2 刚度（`C = E·[[Iy,Iyz],[Iyz,Iz]]`）+ 精确解形式的
    ///   Timoshenko `φ`（见模块文档）；
    /// * 物理上必须 `Iy·Iz − Iyz² > 0`（否则截面惯性矩矩阵非正定）——
    ///   违反时求解入口返回 [`FemError::Invalid`]，不给出可疑数值。
    ///
    /// 几何刚度（P-Δ）与 `Iyz` **无关**：它只含轴力与横向斜率，不含惯性矩。
    pub iyz: f64,
    /// **构件 i 端端面相对节点的刚臂偏移（全局坐标）**，缺省 `[0,0,0]`。
    ///
    /// 语义与变换矩阵见模块文档"端部刚域偏移"：构件端面位于 `x_node + offset_i`，
    /// `K_node = Aᵀ·K_member·A`，端力报**构件端面**的力（刚臂内部不输出内力）。
    /// 全零时走改造前的代码路径，与旧实现逐位一致。
    pub offset_i: [f64; 3],
    /// **构件 j 端端面相对节点的刚臂偏移（全局坐标）**，缺省 `[0,0,0]`。
    pub offset_j: [f64; 3],
    /// 局部 y 向剪切面积 `A_sy`：承担局部 y 向剪力，用于**绕 z** 弯曲；默认 `κ·A`
    pub as_y: f64,
    /// 局部 z 向剪切面积 `A_sz`：承担局部 z 向剪力，用于**绕 y** 弯曲；默认 `κ·A`
    pub as_z: f64,
    /// 剪切模量显式覆盖；`None` → `E/(2(1+ν))`
    pub g_override: Option<f64>,
    /// 两端释放
    pub releases: [Releases3D; 2],
    /// 局部 y 方向**分布荷载的两端集度** `(q1, q2)`（力/长度，沿局部 +y）。
    ///
    /// `q1` 在节点 1（`s = 0`）、`q2` 在节点 2（`s = L`），中间按
    /// `q(s) = q1 + (q2 − q1)·s/L` 线性变化。`q1 == q2` 即**均布**荷载
    /// （与改造前的 `udl_y` 逐位一致，见模块文档"分布荷载的形函数与符号约定"）。
    pub udl_y: Option<(f64, f64)>,
    /// 局部 z 方向**分布荷载的两端集度** `(q1, q2)`（力/长度，沿局部 +z）。
    ///
    /// 语义与 [`Frame3D::udl_y`] 相同。
    pub udl_z: Option<(f64, f64)>,
    /// 材料密度（kg/m³）
    pub density: f64,
    /// **线膨胀系数** `α`（1/K）；`0`（缺省）= 不参与温度荷载。
    ///
    /// 由调用方按材料给出（[`Self::with_thermal_expansion`]）：内核不查材料表。
    pub alpha: f64,
    /// **均匀升温** `Δt`（沿截面常数，K）；缺省 `0`。
    pub dt_uniform: f64,
    /// **温度梯度** `ΔT_g = T(+z) − T(−z)`（K）；缺省 `0`。
    ///
    /// 沿局部 **+z**（截面高度方向），`+z` 侧更热为正；产生绕 y 的自由曲率
    /// `κ_y0 = −α·ΔT_g/h_z`（见模块文档"温度荷载"）。
    pub dt_gradient: f64,
    /// 截面沿局部 **z** 的高度 `h_z`（m）；`None` → 按 `sqrt(12·Iy/A)` 反算。
    ///
    /// 仅温度梯度 ≠ 0 时使用；非矩形截面请用 [`Self::with_section_depth`] 显式给出。
    pub section_depth: Option<f64>,
    /// **均匀初始（无应力）应变** `ε0`（无量纲），即轴向预应力；缺省 `0`。
    ///
    /// 力学上等价于均匀温度应变 `α·Δt = ε0`，但**不经过线膨胀系数**
    /// （无量纲、`α` 可保持 0），因此预应力工况与温度工况可区分、可共存
    /// （`ε_eff = α·Δt + ε0`，等效节点荷载相加）。只支持**沿杆长常数**的
    /// 初始应变；沿截面高度的梯度是**曲率**（不是轴向初应变），不属于本字段。
    ///
    /// 符号：`ε0 < 0` = **预张**（无应力长度更短，构件受拉，轴力 `N > 0`）；
    /// `ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    /// 详见模块文档"初始应变（预应力）"。
    pub eps0: f64,
    /// **最近一次自重装配**装入的一致节点荷载（全局分量，长度 12；空 = 无自重）。
    ///
    /// 装配层把 [`Element::self_weight`] 的返回值当作**真实外力**累加进 `f_applied`，
    /// 因此单元内力 `f_int = K·u` 里**不含**这份分布自重的贡献。端力恢复
    /// （[`Element::local_end_forces`]）必须把它扣掉才是物理端力 ——
    /// 否则根部/跨中弯矩会按 `~1/n²`（`n` = 单元数）偏小，粗网格上偏不安全。
    ///
    /// 生命周期：`equivalent_nodal_loads()`（装配每个单元的第一步）清零，
    /// `self_weight()` 重新装入 —— 所以换工况（包括 `gravity = 0`）重新装配后
    /// 不会残留上一个工况的自重。
    self_weight_applied: std::cell::RefCell<Vec<f64>>,
}

impl Frame3D {
    /// 固结端空间框架单元，**默认 Timoshenko**。
    ///
    /// 默认 `A_s = κ·A`（矩形截面 `κ = 5/6`），`G = E/(2(1+ν))`。
    /// `nu` **必须由调用方给出** —— 内核不再把 `ν` 写死成 0.3；
    /// `G(ν)` 同时进入扭转刚度 `GJ` 与剪切刚度 `G·A_s`。
    ///
    /// 需要 Euler–Bernoulli 时链式调用 [`Self::with_euler_bernoulli`]；
    /// 需要非矩形截面的剪切面积时用 [`Self::with_shear_areas`]。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
    ) -> Self {
        let as_ = SHEAR_FACTOR_RECT * a;
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            a,
            iy,
            iz,
            j,
            iyz: 0.0,
            offset_i: [0.0; 3],
            offset_j: [0.0; 3],
            as_y: as_,
            as_z: as_,
            g_override: None,
            releases: [Releases3D::fixed(), Releases3D::fixed()],
            udl_y: None,
            udl_z: None,
            density: 0.0,
            alpha: 0.0,
            dt_uniform: 0.0,
            dt_gradient: 0.0,
            section_depth: None,
            eps0: 0.0,
            self_weight_applied: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// 设置**惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标）。
    ///
    /// 符号约定与推导见模块文档"惯性积 `Iyz`"一节；`Iyz` 缺省为 `0`
    /// （主惯性轴，弯曲两向解耦）。要求 `Iy·Iz > Iyz²`，否则截面惯性矩矩阵
    /// 非正定，求解会显式报错。
    ///
    /// 单位：长度⁴（与 `Iy / Iz` 相同）。
    pub fn with_iyz(mut self, iyz: f64) -> Self {
        self.iyz = iyz;
        self
    }

    /// 设置两端**刚域偏移**（构件端面相对节点的刚臂，**全局坐标**，缺省零）。
    ///
    /// `oi = offset_i` 是构件 i 端面相对节点 1 的偏移、`oj` 是构件 j 端面相对
    /// 节点 2 的偏移；变换见模块文档"端部刚域偏移"。两端都给 `[0.0;3]` 即
    /// 退化为无偏移（与旧实现逐位一致）。
    pub fn with_offsets(mut self, oi: [f64; 3], oj: [f64; 3]) -> Self {
        self.offset_i = oi;
        self.offset_j = oj;
        self
    }

    /// 设置端部释放。
    pub fn with_releases(mut self, r1: Releases3D, r2: Releases3D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 显式给出剪切模量与两个方向的剪切面积（覆盖默认的 `G(ν)` 与 `κ·A`）。
    ///
    /// `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    /// 传 `f64::INFINITY` 即忽略该方向的剪切变形（Euler–Bernoulli）。
    pub fn with_shear(mut self, g: f64, as_y: f64, as_z: f64) -> Self {
        self.g_override = Some(g);
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖两个方向的剪切面积；`G` 仍由 `ν` 计算。
    ///
    /// `as_y` 用于**绕 z** 弯曲，`as_z` 用于**绕 y** 弯曲；
    /// `f64::INFINITY` → 该方向退化为 Euler–Bernoulli。
    pub fn with_shear_areas(mut self, as_y: f64, as_z: f64) -> Self {
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖剪切模量 `G`；剪切面积保持当前值（默认 `κ·A`）。
    pub fn with_shear_modulus(mut self, g: f64) -> Self {
        self.g_override = Some(g);
        self
    }

    /// 覆盖泊松比 `ν`（同时改变 `G`、扭转刚度与剪切刚度）。
    pub fn with_nu(mut self, nu: f64) -> Self {
        self.nu = nu;
        self
    }

    /// 退化为 Euler–Bernoulli（两个方向都令 `A_s = ∞` ⇒ `φ = 0`）。
    ///
    /// 用于与经典梁理论对拍：此时刚度块与忽略剪切变形的旧实现完全一致。
    pub fn with_euler_bernoulli(mut self) -> Self {
        self.as_y = f64::INFINITY;
        self.as_z = f64::INFINITY;
        self
    }

    /// 剪切模量 `G = E/(2(1+ν))`（或显式覆盖值）。
    ///
    /// 扭转刚度 `GJ/L` 与剪切参数 `φ` 都用它。内核**不**提供缺省 `ν`：
    /// `ν` 由 [`Frame3D::new`] 的 `nu` 参数给出。
    pub fn shear_modulus(&self) -> f64 {
        match self.g_override {
            Some(g) => g,
            None => self.e / (2.0 * (1.0 + self.nu)),
        }
    }

    /// 设置局部 y / z 方向的**均布**荷载（力/长度）。
    ///
    /// 等价于 `with_trap_y(wy, wy).with_trap_z(wz, wz)`；内部把两端集度写成
    /// `(w, w)`。需要线性变化的梯形/三角形荷载时改用
    /// [`Self::with_trap_y`] / [`Self::with_trap_z`]。
    pub fn with_udl(mut self, wy: f64, wz: f64) -> Self {
        self.udl_y = Some((wy, wy));
        self.udl_z = Some((wz, wz));
        self
    }

    /// 设置局部 y 方向**线性分布荷载**：两端集度 `q1`（节点 1）、`q2`（节点 2）。
    ///
    /// 集度沿局部 **+y**，中间按 `q(s) = q1 + (q2 − q1)·s/L` 线性变化；
    /// `q1 == q2` 退化为均布（与 [`Self::with_udl`] 的同方向分量**逐位一致**）。
    /// 一致节点荷载的闭式与符号约定见模块文档
    /// "分布荷载的形函数与符号约定"。
    pub fn with_trap_y(mut self, q1: f64, q2: f64) -> Self {
        self.udl_y = Some((q1, q2));
        self
    }

    /// 设置局部 z 方向**线性分布荷载**：两端集度 `q1`（节点 1）、`q2`（节点 2）。
    ///
    /// 集度沿局部 **+z**；语义与 [`Self::with_trap_y`] 相同。
    pub fn with_trap_z(mut self, q1: f64, q2: f64) -> Self {
        self.udl_z = Some((q1, q2));
        self
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置**线膨胀系数** `α`（1/K），用于温度荷载。
    ///
    /// `α` 是**单元级输入**（内核不查材料表，也不改 `Material` 结构体）：
    /// 需要温度工况时由建模层把材料 α 显式传进来。缺省 `0`（不参与温度荷载）。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// 设置**温度荷载状态**：均匀升温 `dt_uniform`（K）与温度梯度 `dt_gradient`（K）。
    ///
    /// * `dt_uniform` —— 沿截面常数，产生自由轴向应变 `α·dt_uniform`；
    /// * `dt_gradient = T(+z) − T(−z)` —— 沿局部 **+z**（截面高度方向），
    ///   `+z` 侧更热为正，产生绕 y 的自由曲率 `κ_y0 = −α·dt_gradient/h_z`。
    ///
    /// 单独的 `dt_gradient ≠ 0` 需要截面高度：优先 [`Self::with_section_depth`]，
    /// 否则按 `sqrt(12·Iy/A)` 反算（矩形截面精确）。闭式与符号见模块文档"温度荷载"。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        self
    }

    /// 设置截面沿局部 **z** 的**高度** `h_z`（m），温度梯度用。
    ///
    /// 非矩形截面（工字钢等）请显式给出真实高度；不给出时按 `h_z = sqrt(12·Iy/A)`
    /// 反算（只对矩形精确）。
    pub fn with_section_depth(mut self, h_z: f64) -> Self {
        self.section_depth = Some(h_z);
        self
    }

    /// 设置**均匀初始（无应力）应变** `ε0`（无量纲），即轴向预应力。
    ///
    /// 与 [`Self::with_temperature`] 的均匀分量力学等价（`ε0 ↔ α·Δt`），但
    /// **不经过线膨胀系数**（无量纲；`α` 可保持 0），因此预应力工况与温度工况
    /// 可区分，且可**共存**（等效节点荷载相加，`ε_eff = α·Δt + ε0`）。
    ///
    /// 符号：`ε0 < 0` = **预张**（无应力长度更短，轴力 `N > 0`）；
    /// `ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    ///
    /// 只支持**沿杆长常数**的均匀初始应变；沿截面高度的温度梯度是曲率，
    /// 不是轴向初应变，仍由 [`Self::with_temperature`] 的梯度分量处理。
    /// 完整推导与已知局限见模块文档"初始应变（预应力）"。
    pub fn with_initial_strain(mut self, eps0: f64) -> Self {
        self.eps0 = eps0;
        self
    }

    /// 初始应变是否**生效**（`ε0 != 0`）；`false` 时预应力分支被完全跳过，
    /// 保证与改造前**逐位一致**。
    pub fn initial_strain_active(&self) -> bool {
        self.eps0 != 0.0
    }

    /// 校验初始应变是有限值。
    fn check_initial_strain(&self) -> Result<()> {
        if !self.eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的初始应变 eps0 必须是有限值，实际 {}",
                self.id, self.eps0
            )));
        }
        Ok(())
    }

    /// 温度荷载是否**生效**（α 与温度都非零）；`false` 时热分支被完全跳过。
    pub fn thermal_active(&self) -> bool {
        self.alpha != 0.0 && (self.dt_uniform != 0.0 || self.dt_gradient != 0.0)
    }

    /// 校验温度参数（有限值；显式截面高度须为正）。
    fn check_thermal(&self) -> Result<()> {
        if !self.alpha.is_finite() || !self.dt_uniform.is_finite() || !self.dt_gradient.is_finite()
        {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的温度参数必须是有限值：alpha = {}, dt_uniform = {}, dt_gradient = {}",
                self.id, self.alpha, self.dt_uniform, self.dt_gradient
            )));
        }
        if let Some(h) = self.section_depth {
            if !h.is_finite() || h <= 0.0 {
                return Err(FemError::Invalid(format!(
                    "frame3d {} 的截面高度必须是正的有限值，实际 {h}",
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// 温度梯度用的截面高度 `h_z`：显式值优先，否则矩形等效 `sqrt(12·Iy/A)`。
    fn effective_depth_z(&self) -> Result<f64> {
        if let Some(h) = self.section_depth {
            return Ok(h);
        }
        if self.a > 0.0 && self.iy > 0.0 {
            Ok((12.0 * self.iy / self.a).sqrt())
        } else {
            Err(FemError::Invalid(format!(
                "frame3d {} 有温度梯度但无截面高度：请用 with_section_depth(h_z) 显式给出，\
                 或提供正的 A、Iy 以按矩形等效 h_z = sqrt(12·Iy/A) 反算（A = {}, Iy = {}）",
                self.id, self.a, self.iy
            )))
        }
    }

    /// 温度荷载的**局部等效节点荷载**（12 分量）。
    ///
    /// 闭式与推导见模块文档"温度荷载"：均匀升温只进轴向；
    /// 梯度沿 +z 产生自由曲率 `κ_y0 = −α·ΔT_g/h_z`，在两端各加
    /// `∓SGN·C′κ0′`（`C′κ0′ = E·(Iyz, Iy)·κ_y0`）。
    ///
    /// 未生效时返回全零，且**不执行任何浮点运算**。
    fn local_thermal_load(&self, _l: f64) -> Result<[f64; 12]> {
        let mut f = [0.0; 12];
        if !self.thermal_active() {
            return Ok(f);
        }
        self.check_thermal()?;
        // 均匀升温：ε0 = α·Δt
        let n0 = self.e * self.a * self.alpha * self.dt_uniform;
        f[0] = -n0;
        f[6] = n0;
        if self.dt_gradient != 0.0 {
            let h = self.effective_depth_z()?;
            // 自由曲率（绕 y）：κ_y0 = −α·ΔT_g/h_z
            let k_y0 = -self.alpha * self.dt_gradient / h;
            // 热弯矩矢量 m0 = C′·κ0′，κ0′ = (κ_z0, κ_y0) = (0, κ_y0)
            let m_z = self.e * self.iyz * k_y0;
            let m_y = self.e * self.iy * k_y0;
            // 节点 1：f = −SGN·[M_z, M_y]，SGN = (1, −1) ⇒ f_rz = −M_z, f_ry = +M_y
            f[5] = -m_z;
            f[4] = m_y;
            // 节点 2：f = +SGN·[M_z, M_y] ⇒ f_rz = +M_z, f_ry = −M_y
            f[11] = m_z;
            f[10] = -m_y;
        }
        Ok(f)
    }

    /// 初始应变（预应力）的**局部等效节点荷载**（12 分量）。
    ///
    /// 均匀初始应变 `ε0` 只进轴向，与均匀升温同一积分：
    ///
    /// ```text
    ///   f_pres = EA·ε0·[−1, 0,…,0, +1]      （自由度 u1 与 u2）
    /// ```
    ///
    /// 于是 `f_int = K·u − f_th − f_pres`，受约束时产生轴力 `N = −EA·ε0`
    /// （`u = 0`、两端固定）。未生效时返回全零，且**不执行任何浮点运算**。
    fn local_initial_strain_load(&self) -> Result<[f64; 12]> {
        let mut f = [0.0; 12];
        if !self.initial_strain_active() {
            return Ok(f);
        }
        self.check_initial_strain()?;
        let n0 = self.e * self.a * self.eps0;
        f[0] = -n0;
        f[6] = n0;
        Ok(f)
    }

    /// 单元长度。
    pub fn length(&self, ctx: &ElemCtx) -> Result<f64> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
                self.id
            )));
        }
        Ok(l)
    }

    /// 被释放的局部自由度索引（升序）。
    ///
    /// 局部索引：i 端 `0..6` = `ux, uy, uz, rx, ry, rz`，j 端 `6..12` 同序。
    fn released_local_dofs(&self) -> Vec<usize> {
        let mut v = Vec::with_capacity(12);
        for (end, r) in self.releases.iter().enumerate() {
            let base = 6 * end;
            for (bit, on) in [
                (0usize, r.axial),
                (1, r.shear_y),
                (2, r.shear_z),
                (3, r.torsion),
                (4, r.bend_y),
                (5, r.bend_z),
            ] {
                if on {
                    v.push(base + bit);
                }
            }
        }
        v
    }

    /// 释放分量的可读名称（`i.ux`、`j.rz` …），用于错误消息与诊断。
    pub fn released_dof_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (end, r) in self.releases.iter().enumerate() {
            for (bit, on) in [
                (0usize, r.axial),
                (1, r.shear_y),
                (2, r.shear_z),
                (3, r.torsion),
                (4, r.bend_y),
                (5, r.bend_z),
            ] {
                if on {
                    // 静态字符串按 end 分组，避免运行期分配格式串
                    out.push(match (end, bit) {
                        (0, 0) => "i.ux",
                        (0, 1) => "i.uy",
                        (0, 2) => "i.uz",
                        (0, 3) => "i.rx",
                        (0, 4) => "i.ry",
                        (0, 5) => "i.rz",
                        (1, 0) => "j.ux",
                        (1, 1) => "j.uy",
                        (1, 2) => "j.uz",
                        (1, 3) => "j.rx",
                        (1, 4) => "j.ry",
                        _ => "j.rz",
                    });
                }
            }
        }
        out
    }

    /// **机构限制**：两端同时释放同一平动分量或扭转 ⇒ 刚体平移/扭转，返回
    /// `INVALID_MODEL`（可操作消息）。
    ///
    /// 两端同时释放**弯曲**是允许的（标准两端铰接），这里不拦。
    /// 该检查在 [`Element::validate_model`]（建模期）与每次凝聚前都会执行。
    pub fn check_release_mechanism(&self) -> Result<()> {
        let [i, j] = self.releases;
        for (comp, a, b) in [
            ("轴向 ux", i.axial, j.axial),
            ("横向平动 uy", i.shear_y, j.shear_y),
            ("横向平动 uz", i.shear_z, j.shear_z),
            ("扭转 rx", i.torsion, j.torsion),
        ] {
            if a && b {
                let hint = if comp.starts_with("扭转") {
                    "构件绕自身轴可自由转动（刚体扭转），成为机构。请只释放一端，\
                     或改用可传递扭矩的连接构造"
                } else {
                    "构件沿该方向可自由漂移（刚体平移），成为机构。请只释放一端；\
                     若确实需要完全自由的端部，请改用桁架单元或把铰接处拆成两个节点"
                };
                return Err(FemError::Invalid(format!(
                    "frame3d {}: 两端同时释放了同一分量「{comp}」⇒ {hint}",
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// 凝聚（含机构检查 + 可操作的奇异诊断）。
    ///
    /// `K_bb` 奇异说明"释放组合本身在单元内部构成机构"（除两端同名平动/扭转
    /// 之外理论不会发生，但浮点组合与将来新增自由度仍需兜底）：把
    /// `solve_dense` 的泛化消息包装成**带单元号与释放组合**的 `INVALID_MODEL`。
    fn condense_local(&self, k: &[f64], f: &[f64]) -> Result<(Vec<f64>, Vec<f64>, Vec<usize>)> {
        self.check_release_mechanism()?;
        let released = self.released_local_dofs();
        condense(k, f, &released).map_err(|e| match e {
            FemError::Invalid(detail) => FemError::Invalid(format!(
                "frame3d {}: 端部释放组合 [{}] 使静力凝聚的 K_bb 奇异\
                 （该组合在单元内部构成机构）：{detail}。请调整释放组合：\
                 不要两端同时释放同一平动分量或扭转，或把铰接处拆成两个节点、\
                 改用桁架单元",
                self.id,
                self.released_dof_names().join(", ")
            )),
            other => other,
        })
    }

    /// 局部刚度矩阵（12×12，含凝聚结果）。
    fn local_stiffness(&self, l: f64) -> Vec<f64> {
        let n = 12;
        let mut k = vec![0.0; n * n];
        // 轴向：[EA/L, -EA/L; -EA/L, EA/L]
        let ea_l = self.e * self.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 6, -ea_l),
            (6, 0, -ea_l),
            (6, 6, ea_l),
        ] {
            k[i * n + j] += v;
        }
        // 扭转：[GJ/L, -GJ/L; -GJ/L, GJ/L]，G = E/(2(1+ν))
        let gj_l = self.j * self.shear_modulus() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }

        // ⚠️ `Iyz == 0.0` 必须**逐位**与改造前的实现一致（硬要求）。
        // 这里用独立分支而不是"令 Iyz = 0 走通用公式"：通用公式里的 2×2 求逆
        // 会引入与旧代码不同的浮点运算顺序，导致最后一位不同。
        // `-0.0 == 0.0` 在 IEEE 比较里为真，故 `−0.0` 也走这条分支。
        if self.iyz != 0.0 {
            self.add_coupled_bending_block(&mut k, l);
            return k;
        }
        // ↓↓↓ 以下为改造前的原始路径，不得修改（零值回归的基线）↓↓↓
        // Timoshenko 剪切参数。`A_s = ∞` → φ = 0 → Euler–Bernoulli。
        // 绕 z 弯曲的横向剪力沿局部 y，用 A_sy；绕 y 弯曲的横向剪力沿局部 z，用 A_sz。
        let g = self.shear_modulus();
        let phi_z = Self::phi(self.e, self.iz, g, self.as_y, l);
        let phi_y = Self::phi(self.e, self.iy, g, self.as_z, l);
        // 绕 z 弯曲：v(1,7) 与 rz(5,11)
        self.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], self.iz, phi_z, false);
        // 绕 y 弯曲：w(2,8) 与 ry(4,10)
        self.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], self.iy, phi_y, true);
        k
    }

    /// 截面惯性矩矩阵是否正定：`Iy·Iz > Iyz²`。
    ///
    /// 违反时 2×2 弯曲刚度矩阵非正定（耦合方向会给出负特征值），
    /// 求解会发散或给出无意义的位移 —— 这里**显式拒绝**，不给可疑数值。
    fn check_iyz(&self) -> Result<()> {
        if self.iyz != 0.0 && self.iy * self.iz <= self.iyz * self.iyz {
            return Err(FemError::Invalid(format!(
                "frame3d {}: 惯性积 Iyz={} 违反截面惯性矩矩阵正定条件 \
                 Iy·Iz > Iyz²（Iy={}, Iz={}）；Iyz 的定义是 +∫y·z dA，\
                 请检查符号与主惯性轴旋转公式",
                self.id, self.iyz, self.iy, self.iz
            )));
        }
        Ok(())
    }

    /// **耦合弯曲子块**（`Iyz ≠ 0`）：两个弯曲平面之间的 8×8 精确刚度。
    ///
    /// 推导见模块文档"耦合下的 Timoshenko `φ`"。要点：
    ///
    /// * 自由度按 `[ψ′₁, d₁, ψ′₂, d₂]` 排列，`ψ′ = (ψ_z, ψ_y) = (rz, −ry)`、
    ///   `d = (v, w)`；这样 `d' = ψ′ + S⁻¹s` 里不出现置换矩阵，且所有 2×2
    ///   矩阵（`C′`、`H`、`H⁻¹`）都是**对称**的 ⇒ 8×8 严格对称；
    /// * `H = (L³/12)·C′⁻¹ + L·S⁻¹`（`Iyz = 0` 时即经典 `φ` 的
    ///   `L³(1+φ)/(12EI)`），`s = H⁻¹(Δd − L·ψ′₁ − ½L·Δψ′)`；
    /// * `A_sy` 进 `S` 的第 0 分量（v 向剪力 ⇒ 绕 z 弯曲），`A_sz` 进第 1 分量，
    ///   与 [`Self::add_bending_block`] 的配对完全一致；`A_s = ∞ ⇒ 1/A_s = 0`，
    ///   自动退化为 Euler–Bernoulli（无需额外分支）。
    fn add_coupled_bending_block(&self, k: &mut [f64], l: f64) {
        let n = 12;
        // 12 自由度下标：block0 = ψ′₁ = (rz1, ry1)、block1 = d₁ = (v1, w1)、
        //                    block2 = ψ′₂ = (rz2, ry2)、block3 = d₂ = (v2, w2)
        const IDX: [usize; 8] = [5, 4, 1, 2, 11, 10, 7, 8];
        // ψ′_y = ψ_y = −θ_y = −ry ⇒ 第 1、5 个分量反号（K 用 s_a·s_b，
        // 端力用 s_a，两者一致）。
        const SGN: [f64; 8] = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];

        // C′ = E·[[Iz, Iyz], [Iyz, Iy]]（ψ′ 基下的弯曲刚度，对称正定）
        let cp = [
            self.e * self.iz,
            self.e * self.iyz,
            self.e * self.iyz,
            self.e * self.iy,
        ];
        let cpi = inv2(cp);
        // S⁻¹ = diag(1/(G·A_sy), 1/(G·A_sz))；A_s = ∞ ⇒ 0（Euler–Bernoulli）
        let g = self.shear_modulus();
        let si = [1.0 / (g * self.as_y), 0.0, 0.0, 1.0 / (g * self.as_z)];
        // H = (L³/12)·C′⁻¹ + L·S⁻¹（对称）
        let c1 = l * l * l / 12.0;
        let h = [
            c1 * cpi[0] + l * si[0],
            c1 * cpi[1],
            c1 * cpi[1],
            c1 * cpi[3] + l * si[3],
        ];
        let hi = inv2(h);
        // Cn′ = C′/L
        let cn = [cp[0] / l, cp[1] / l, cp[1] / l, cp[3] / l];
        // W = (L²/4)·H⁻¹ ,  V = (L/2)·H⁻¹
        let wq = l * l / 4.0;
        let w = [wq * hi[0], wq * hi[1], wq * hi[1], wq * hi[3]];
        let v = [
            l / 2.0 * hi[0],
            l / 2.0 * hi[1],
            l / 2.0 * hi[1],
            l / 2.0 * hi[3],
        ];
        let sum_cn_w = [cn[0] + w[0], cn[1] + w[1], cn[1] + w[1], cn[3] + w[3]];
        let neg_cn_w = [-cn[0] + w[0], -cn[1] + w[1], -cn[1] + w[1], -cn[3] + w[3]];
        let neg_v = [-v[0], -v[1], -v[1], -v[3]];
        let neg_hi = [-hi[0], -hi[1], -hi[1], -hi[3]];
        // 4×4 块结构（每块 2×2）。对称位置**复用同一个数组** ⇒ 严格对称。
        let blk = [
            [sum_cn_w, v, neg_cn_w, neg_v],
            [v, hi, v, neg_hi],
            [neg_cn_w, v, sum_cn_w, neg_v],
            [neg_v, neg_hi, neg_v, hi],
        ];
        for (bi, blk_i) in blk.iter().enumerate() {
            for (bj, m) in blk_i.iter().enumerate() {
                for a in 0..2 {
                    let ia = IDX[2 * bi + a];
                    for b in 0..2 {
                        let ib = IDX[2 * bj + b];
                        k[ia * n + ib] += SGN[2 * bi + a] * SGN[2 * bj + b] * m[a * 2 + b];
                    }
                }
            }
        }
    }

    /// Timoshenko 剪切参数 `φ = 12·E·I/(G·A_s·L²)`。
    ///
    /// `A_s = f64::INFINITY`（对拍开关）→ `φ = 0`，弯曲块退化为 Euler–Bernoulli。
    fn phi(e: f64, i: f64, g: f64, as_: f64, l: f64) -> f64 {
        if as_.is_finite() {
            12.0 * e * i / (g * as_ * l * l)
        } else {
            0.0
        }
    }

    /// 追加一个 4×4 弯曲子块。
    ///
    /// `flipped = true`（绕 y 弯曲）时转角分量的符号取反（`ry` 与 `w` 的右手系约定）。
    fn add_bending_block(
        &self,
        k: &mut [f64],
        l: f64,
        idx: &[usize; 4],
        inertia: f64,
        phi: f64,
        flipped: bool,
    ) {
        let n = 12;
        let s = if flipped { -1.0 } else { 1.0 };
        // Timoshenko：EI/(L³(1+φ))；φ = 0 时即 Euler–Bernoulli 的 EI/L³。
        let scale = self.e * inertia / (l * l * l * (1.0 + phi));
        // 局部 4×4。**只有耦合"平动–转动"的 6L 项随绕 y / 绕 z 改变符号**；
        // 转动–转动的 (4+φ)L² / (2-φ)L² 项在两种弯曲中都是 **正号**（曾经误跟着翻符号，
        // 导致刚度矩阵非正定：最小特征值 -6.9e8，迭代法直接 breakdown）。
        // φ 只进入转动–转动项与 1/(1+φ) 因子，不进入 6L 项的符号。
        let bb = [
            [12.0, s * 6.0 * l, -12.0, s * 6.0 * l],
            [
                s * 6.0 * l,
                (4.0 + phi) * l * l,
                -s * 6.0 * l,
                (2.0 - phi) * l * l,
            ],
            [-12.0, -s * 6.0 * l, 12.0, -s * 6.0 * l],
            [
                s * 6.0 * l,
                (2.0 - phi) * l * l,
                -s * 6.0 * l,
                (4.0 + phi) * l * l,
            ],
        ];
        for (a, &ia) in idx.iter().enumerate() {
            for (b, &ib) in idx.iter().enumerate() {
                k[ia * n + ib] += scale * bb[a][b];
            }
        }
    }

    /// 全局变换矩阵 T（12×12，块对角 4 个 3×3）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 12]; 12]> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
                self.id
            )));
        }
        let e1 = [dx / l, dy / l, dz / l];
        let h = (dx * dx + dy * dy).sqrt();
        let e2 = if h > 1e-12 {
            [-dy / h, dx / h, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        // e3 = e1 × e2
        let e3 = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        // R 的行 = e1, e2, e3（v_local = R·v_global）
        let r = [
            [e1[0], e1[1], e1[2]],
            [e2[0], e2[1], e2[2]],
            [e3[0], e3[1], e3[2]],
        ];
        let mut t = [[0.0f64; 12]; 12];
        for b in 0..4 {
            for i in 0..3 {
                for j in 0..3 {
                    t[b * 3 + i][b * 3 + j] = r[i][j];
                }
            }
        }
        Ok(t)
    }

    /// **线性分布荷载的 Hermite 一致节点荷载**（一个弯曲平面）。
    ///
    /// 输入两端集度 `q1`（`s = 0`）、`q2`（`s = L`），荷载沿该弯曲平面的
    /// **正向平动轴**；返回 `(f_v1, f_θ1, f_v2, f_θ2)`，其中 `θ = dv/ds`
    /// （标准 Hermite 转角，**不是** `ry`）。闭式：
    ///
    /// ```text
    ///   f_v1 = L(7q1 + 3q2)/20        f_θ1 = +L²(3q1 + 2q2)/60
    ///   f_v2 = L(3q1 + 7q2)/20        f_θ2 = −L²(2q1 + 3q2)/60
    /// ```
    ///
    /// 推导（`ξ = s/L`，`N1 = 1−3ξ²+2ξ³`、`N2 = L(ξ−2ξ²+ξ³)`、
    /// `N3 = 3ξ²−2ξ³`、`N4 = L(−ξ²+ξ³)`）：
    ///
    /// ```text
    ///   ∫₀¹ N1 dξ = 1/2      ∫₀¹ ξN1 dξ = 3/20
    ///   ∫₀¹ N2/L dξ = 1/12   ∫₀¹ ξN2/L dξ = 1/30
    ///   ∫₀¹ N3 dξ = 1/2      ∫₀¹ ξN3 dξ = 7/20
    ///   ∫₀¹ N4/L dξ = −1/12  ∫₀¹ ξN4/L dξ = −1/20
    /// ```
    ///
    /// 代入 `q(ξ) = q1 + (q2−q1)ξ` 再乘 `L`（剪力）/ `L²`（弯矩）即得。
    ///
    /// **`q1 == q2` 时走均布分支**：直接 `qL/2`、`±qL²/12`，与改造前
    /// `local_consistent_load` 的表达式完全相同 ⇒ 浮点逐位一致
    /// （梯形闭式在代数上等于均布，但 `l*(10q)/20` 与 `q*l/2` 的舍入不同）。
    fn trapezoid_hermite(q1: f64, q2: f64, l: f64) -> (f64, f64, f64, f64) {
        if q1 == q2 {
            let q = q1;
            (
                q * l / 2.0,
                q * l * l / 12.0,
                q * l / 2.0,
                -q * l * l / 12.0,
            )
        } else {
            (
                l * (7.0 * q1 + 3.0 * q2) / 20.0,
                l * l * (3.0 * q1 + 2.0 * q2) / 60.0,
                l * (3.0 * q1 + 7.0 * q2) / 20.0,
                -l * l * (2.0 * q1 + 3.0 * q2) / 60.0,
            )
        }
    }

    /// **局部一致节点荷载**（12 分量）：局部轴向均布 `qx` +
    /// 局部 y / z 向线性分布荷载 `qy = (q1, q2)`、`qz = (q1, q2)`。
    ///
    /// 与经典梁单元的一致节点荷载同口径（Hermite 形函数积分）：
    ///
    /// * 轴向均布 `qx`：两端各 `qx·L/2`（无端弯矩）；
    /// * 局部 y 向分布 `qy`：闭式见 [`Self::trapezoid_hermite`]，
    ///   直接对应 `(v1, rz1, v2, rz2)`（`rz = dv/ds`）；
    /// * 局部 z 向分布 `qz`：同一闭式，但 `ry = −dw/ds`，故
    ///   两个力矩分量**取反**（`f_ry = −f_θ`）。
    ///
    /// 一致荷载与"半半集中"的差别正在于端弯矩项：少了它，杆件根部/跨中的弯矩
    /// 会按 `~1/n²` 偏小（`n` = 单元数），重力工况的承载力验算偏不安全。
    fn local_consistent_load(qx: f64, qy: (f64, f64), qz: (f64, f64), l: f64) -> [f64; 12] {
        let mut f = [0.0; 12];
        // 轴向：均布轴力只产生两端 qx·L/2
        f[0] = qx * l / 2.0;
        f[6] = qx * l / 2.0;
        // 局部 y（绕 z 弯曲）：rz = dv/ds
        let (v1, t1, v2, t2) = Self::trapezoid_hermite(qy.0, qy.1, l);
        f[1] = v1;
        f[5] = t1;
        f[7] = v2;
        f[11] = t2;
        // 局部 z（绕 y 弯曲）：ry = −dw/ds ⇒ 力矩取反
        let (w1, a1, w2, a2) = Self::trapezoid_hermite(qz.0, qz.1, l);
        f[2] = w1;
        f[4] = -a1;
        f[8] = w2;
        f[10] = -a2;
        f
    }

    /// 局部分布荷载 + 温度 + 初始应变（预应力）的等效节点荷载（12 个分量）。
    ///
    /// 各分支未生效时**原样返回**上一级结果（不执行额外浮点运算 ⇒ 逐位一致）。
    /// 温度与初始应变**可共存**：两者都进轴向，等效荷载线性相加
    /// （`ε_eff = α·Δt + ε0`）。
    fn local_equivalent_load(&self, l: f64) -> Result<Vec<f64>> {
        // `udl_*` 为 `None` 时对应方向无荷载（取 (0,0) 与原先"不写该分量"等价）
        let qy = self.udl_y.unwrap_or((0.0, 0.0));
        let qz = self.udl_z.unwrap_or((0.0, 0.0));
        let mut f = Self::local_consistent_load(0.0, qy, qz, l).to_vec();
        if self.thermal_active() {
            let th = self.local_thermal_load(l)?;
            for (fi, ti) in f.iter_mut().zip(th.iter()) {
                *fi += ti;
            }
        }
        if self.initial_strain_active() {
            let pr = self.local_initial_strain_load()?;
            for (fi, pi) in f.iter_mut().zip(pr.iter()) {
                *fi += pi;
            }
        }
        Ok(f)
    }

    /// 自重的一致节点荷载（局部坐标，12 分量）。
    ///
    /// 自重是**沿全局 −z 的体荷载**（单位长度力 `w = ρ·A·g`）。对斜杆/竖杆，它同时有
    /// 局部 x（轴向）与局部 y/z（横向）分量：把全局重力矢量投影到局部坐标轴即可。
    fn local_self_weight(&self, ctx: &ElemCtx, t: &[[f64; 12]; 12], g: f64) -> Result<Vec<f64>> {
        let l = self.length(ctx)?;
        // 单位长度自重（沿全局 −z）：w = ρ·A·g
        let w = self.density * self.a * g;
        // T 的每节点 3×3 块的行即局部坐标轴（e1, e2, e3）。
        // q_axis = w·(axis · (0,0,−1)) = −w·axis_z
        let qx = -w * t[0][2];
        let qy = -w * t[1][2];
        let qz = -w * t[2][2];
        Ok(Self::local_consistent_load(qx, (qy, qy), (qz, qz), l).to_vec())
    }

    /// 两端刚臂偏移是否全零（⇒ 走改造前的代码路径，逐位一致）。
    fn arm_is_identity(&self) -> bool {
        self.offset_i == [0.0; 3] && self.offset_j == [0.0; 3]
    }

    /// 刚臂运动学矩阵 `A`（12×12，`q_member = A·q_node`）。
    ///
    /// 每节点 6×6 块：
    ///
    /// ```text
    ///        [ I   −S ]        S = skew(r) = [[0,−rz,ry],[rz,0,−rx],[−ry,rx,0]]
    ///   A₆ = [ 0    I ]        u_m = u_n + θ×r = u_n − S·θ ,  θ_m = θ_n
    /// ```
    ///
    /// 理由：构件端面位于 `x_node + r`，节点平移 `u_n` 与转动 `θ_n` 使端面位移为
    /// `u_n + θ_n×r`；转动本身刚性传递（`θ_m = θ_n`）。
    fn arm_matrix(&self) -> [[f64; 12]; 12] {
        let mut a = [[0.0f64; 12]; 12];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for (blk, r) in [self.offset_i, self.offset_j].iter().enumerate() {
            let s = [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]];
            let off = blk * 6;
            for i in 0..3 {
                for j in 0..3 {
                    a[off + i][off + 3 + j] = -s[i][j];
                }
            }
        }
        a
    }

    /// 刚臂**端力**矩阵 `A⁻ᵀ`（12×12，`f_member = A⁻ᵀ·f_node`）。
    ///
    /// `A₆ = [[I,−S],[0,I]]` ⇒ `A₆⁻ᵀ = [[I,0],[−S,I]]`，即
    ///
    /// ```text
    ///   F_m = F_n ,    M_m = M_n − r × F_n  = M_n − S·F_n
    /// ```
    ///
    /// 等价地 `M_node = M_member + r × F_member`（刚臂把力原样搬到节点，
    /// 并把"力 × 偏心"的力矩加到节点上）。
    fn arm_force_matrix(&self) -> [[f64; 12]; 12] {
        let mut b = [[0.0f64; 12]; 12];
        for (i, row) in b.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for (blk, r) in [self.offset_i, self.offset_j].iter().enumerate() {
            let s = [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]];
            let off = blk * 6;
            for i in 0..3 {
                for j in 0..3 {
                    b[off + 3 + i][off + j] = -s[i][j];
                }
            }
        }
        b
    }

    /// 把 12×12 节点侧矩阵 `m` 变换到**构件**侧：`Aᵀ·m·A`。
    fn to_member(&self, m: &[f64]) -> Vec<f64> {
        if self.arm_is_identity() {
            return m.to_vec();
        }
        let a = self.arm_matrix();
        let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
        let a_t = transpose(&a_flat, 12, 12);
        let tmp = mat_mul(&a_t, 12, 12, m, 12);
        mat_mul(&tmp, 12, 12, &a_flat, 12)
    }

    /// 把 12 维节点侧向量 `v` 变换到**构件**侧：`A⁻ᵀ·v`（端力反变换）。
    fn force_to_member(&self, v: &[f64]) -> Vec<f64> {
        if self.arm_is_identity() {
            return v.to_vec();
        }
        let b = self.arm_force_matrix();
        let b_flat: Vec<f64> = b.iter().flatten().copied().collect();
        mat_mul(&b_flat, 12, 12, v, 1)
    }

    /// 把 12 维节点侧向量 `v` 变换到**构件**侧的运动学：`A·v`。
    fn motion_to_member(&self, v: &[f64]) -> Vec<f64> {
        if self.arm_is_identity() {
            return v.to_vec();
        }
        let a = self.arm_matrix();
        let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
        mat_mul(&a_flat, 12, 12, v, 1)
    }

    /// 构件侧的等效节点荷载（全局分量）变换到节点侧：`f_node = Aᵀ·f_member`。
    ///
    /// 零偏移时原样返回（⇒ 与改造前逐位一致）。
    fn equivalent_load_to_node(&self, f_member: &[f64]) -> Vec<f64> {
        if self.arm_is_identity() {
            return f_member.to_vec();
        }
        let a = self.arm_matrix();
        let a_flat: Vec<f64> = a.iter().flatten().copied().collect();
        let a_t = transpose(&a_flat, 12, 12);
        mat_mul(&a_t, 12, 12, f_member, 1)
    }

    /// 单元**局部端部位移**（12 分量，含被释放自由度的内部回代值 `u_b`）。
    ///
    /// 释放自由度不在模型方程组里（`LinearResult::displacements` 上恒为 0），
    /// 但构件端部实际会转动/平动。由凝聚前的单元方程
    ///
    /// ```text
    ///   K_bb·u_b = f_b − K_ba·u_a
    /// ```
    ///
    /// 回代得到 `u_b`，其中 `f` 是**一致节点荷载**（分布荷载、温度、初始应变、
    /// 自重；自重由装配层的 `self_weight` 记录下来）。它与
    /// [`Element::local_end_forces`] 的"释放端力恒为 0"严格配套：
    /// `K_bb·u_b + K_ba·u_a − f_b = 0`。
    ///
    /// 端部刚域偏移按 `q_member = A·q_node`、`u_local = T·q_member` 变换
    /// （与端力同一套 `T`），返回的是**构件端面**的位移/转角。
    ///
    /// 画变形图/内力图请用它，而不是被释放的**节点**自由度：铰接节点的转角
    /// 不是物理量（两根构件各自有独立的端部转角）。
    pub fn local_end_displacements(&self, ctx: &ElemCtx) -> Result<[f64; 12]> {
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let u_member = self.motion_to_member(&ctx.local_u());
        let mut u_local = [0.0f64; 12];
        for (i, row) in t.iter().enumerate() {
            let mut s = 0.0;
            for (j, tij) in row.iter().enumerate() {
                s += tij * u_member[j];
            }
            u_local[i] = s;
        }
        let released = self.released_local_dofs();
        if released.is_empty() {
            return Ok(u_local);
        }
        // 一致节点荷载（释放端回代需要 f_b）；自重是装配层单独施加的，也要算进来。
        let mut f = self.local_equivalent_load(l)?;
        let sw = self.self_weight_applied.borrow();
        if sw.len() == 12 {
            let f_member = self.force_to_member(&sw);
            for (i, row) in t.iter().enumerate() {
                let mut s = 0.0;
                for (j, tij) in row.iter().enumerate() {
                    s += tij * f_member[j];
                }
                f[i] += s;
            }
        }
        let k = self.local_stiffness(l);
        let ub = released_displacements(&k, &f, &released, &u_local)?;
        for (idx, &dof) in released.iter().enumerate() {
            u_local[dof] = ub[idx];
        }
        Ok(u_local)
    }
}

impl Element for Frame3D {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    /// 建模期早失败：两端同时释放同一平动分量/扭转属于机构，
    /// [`Model::add_element`](crate::model::Model::add_element) 就会报
    /// `INVALID_MODEL`（不必等到求解）。
    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        super::validate_positive("frame3d", self.id, "E", self.e)?;
        super::validate_poisson("frame3d", self.id, self.nu)?;
        super::validate_positive("frame3d", self.id, "A", self.a)?;
        super::validate_positive("frame3d", self.id, "Iy", self.iy)?;
        super::validate_positive("frame3d", self.id, "Iz", self.iz)?;
        super::validate_positive("frame3d", self.id, "J", self.j)?;
        self.check_release_mechanism()
    }

    /// 单元**局部端位移**（含释放端的内部回代 `u_b`），见
    /// [`Frame3D::local_end_displacements`]。
    fn end_displacements(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(self.local_end_displacements(ctx)?.to_vec())
    }

    /// 用两端**位掩码**设置释放（bit 0..5 = `ux, uy, uz, rx, ry, rz`）。
    ///
    /// 失败（非法位 / 机构组合）时保持原释放集不变。
    fn set_release_bits(&mut self, release_i: u32, release_j: u32) -> Result<()> {
        let ri = Releases3D::from_bits(release_i)?;
        let rj = Releases3D::from_bits(release_j)?;
        let saved = self.releases;
        self.releases = [ri, rj];
        if let Err(e) = self.check_release_mechanism() {
            self.releases = saved;
            return Err(e);
        }
        Ok(())
    }

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let k_local = self.local_stiffness(l);
        let f_local = self.local_equivalent_load(l)?;

        // 凝聚前先做机构检查；K_bb 奇异时给出带单元号与释放组合的可操作错误
        let (k_cond, f_cond, kept) = self.condense_local(&k_local, &f_local)?;
        let m = kept.len();
        let mut k_full = vec![0.0; 144];
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 12 + kj] = k_cond[i * m + j];
            }
        }

        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
        let k_member_global = mat_mul(&tmp, 12, 12, &t_flat, 12);
        // 刚臂：K_node = Aᵀ·K_member·A（零偏移时原样返回 ⇒ 逐位一致）
        let k_global = self.to_member(&k_member_global);

        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // ⚠️ 关键：`ctx.local_u()` 取回的是**全局分量**（元素自由度顺序），
        // 必须与**全局刚度矩阵** k_global 配对使用；
        // 若改用局部刚度 k_full 直接乘全局位移，非轴对齐构件的内力会全错，
        // 而位移仍然正确 —— 这类 bug 只在反力上暴露，极难察觉。
        let f_equiv_member = mat_mul(&t_t, 12, 12, &f_full, 1);
        let f_equiv_global = self.equivalent_load_to_node(&f_equiv_member);
        let u_global = ctx.local_u();
        let mut f_int = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += k_global[i * 12 + j] * u_global[j];
            }
            f_int[i] = s - f_equiv_global[i];
        }

        Ok((k_global, f_int))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 装配每单元的第一步：清掉上一个工况残留的自重一致荷载
        //（`gravity = 0` 时 `self_weight` 不会被调用，这里清不掉就会污染端力恢复）。
        self.self_weight_applied.borrow_mut().clear();
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let f_local = self.local_equivalent_load(l)?;
        // 与 tangent 同一套机构检查与奇异诊断
        let (_kc, fc, kept) = self.condense_local(&self.local_stiffness(l), &f_local)?;
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = fc[i];
        }
        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_member = mat_mul(&t_t, 12, 12, &f_full, 1);
        // 释放作用在**构件端面** ⇒ 凝聚先于刚臂；这里再经 Aᵀ 搬到节点
        Ok(self.equivalent_load_to_node(&f_member))
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        // 端力与位移用同一个 T 变换：f_local = T · f_global（T 正交）。
        // 被释放自由度的行/列在内力向量中已经为 0，变换后仍为 0。
        //
        // 自重是**分布荷载**：装配层把它的等效节点荷载当作外力加进了 `f_applied`，
        // 所以 `f_int = K·u` 里不含这份自重的弯曲贡献。恢复物理端力
        // `f_phys = K·u − f_selfweight` 必须扣掉它 —— 否则固定端/跨中弯矩会按
        // `~1/n²` 偏小（见字段 `self_weight_applied` 的文档）。
        //
        // **端部刚域**：本入口报的是**构件端面**的力（刚臂内部不输出内力）。
        // 先在节点分量下扣掉自重，再 `A⁻ᵀ` 换成构件端面的力
        // （`M_member = M_node − r×F`），最后旋转到局部系。
        // 零偏移时 `A⁻ᵀ = I`，与原实现**逐位一致**。
        let t = self.transform(ctx)?;
        let sw = self.self_weight_applied.borrow();
        let n_sw = if sw.len() == 12 { 12 } else { 0 };
        let mut f_node = vec![0.0; 12];
        for j in 0..12 {
            f_node[j] = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
        }
        let f_member = self.force_to_member(&f_node);
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * f_member[j];
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.check_iyz()?;
        // 标准 3D 梁柱几何刚度（P-Δ）：轴力 N 在两个弯曲平面内改变横向刚度。
        // 局部自由度：u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2
        //
        // **与 `Iyz` 无关**（见模块文档"几何刚度（P-Δ）与 Iyz：无关"）：
        // 二阶功 `½∫N[(v')²+(w')²]dx` 对 v/w 对角，且**不含** Iy/Iz/Iyz ——
        // 轴力是截面积分、不是惯性矩。所以 Iyz≠0 时**不需要补耦合项**
        // （补反而是错的），也**不需要拒绝**：矩阵本来就与 Iyz 无关。
        // 端部刚域只做一致的 `Aᵀ(·)A` 变换（轴力由**构件**局部位移算出）。
        const K1: [[f64; 4]; 4] = [
            [36.0, 3.0, -36.0, 3.0],
            [3.0, 4.0, -3.0, -1.0],
            [-36.0, -3.0, 36.0, -3.0],
            [3.0, -1.0, -3.0, 4.0],
        ];
        const K2: [[f64; 4]; 4] = [
            [36.0, -3.0, -36.0, -3.0],
            [-3.0, 4.0, 3.0, -1.0],
            [-36.0, 3.0, 36.0, 3.0],
            [-3.0, -1.0, 3.0, 4.0],
        ];
        let t = self.transform(ctx)?;
        // 构件侧位移：q_member = A·q_node，再旋转到构件局部系
        let u_global = ctx.local_u();
        let u_member = self.motion_to_member(&u_global);
        let mut ul = [0.0f64; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u_member[j];
            }
            ul[i] = s;
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l =
            ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} 长度为零",
                self.id
            )));
        }
        // 轴力 N = EA·(ε_mech − ε0)；初始应变参与时屈曲分析的几何刚度必须含
        // 预应力（否则预张构件的 K_g 会少一项）。ε0 = 0 时与原实现逐位一致。
        let mut force = self.e * self.a * (ul[6] - ul[0]) / l;
        if self.initial_strain_active() {
            self.check_initial_strain()?;
            force -= self.e * self.a * self.eps0;
        }
        let f = force / (30.0 * l);
        let idx1 = [1usize, 5, 7, 11]; // xz 平面：v, θz
        let idx2 = [2usize, 4, 8, 10]; // xy 平面：w, θy
        let mut kl = [[0.0f64; 12]; 12];
        for a in 0..4 {
            for b in 0..4 {
                let pow_a = if a % 2 == 1 { 1 } else { 0 };
                let pow_b = if b % 2 == 1 { 1 } else { 0 };
                let mut lp = 1.0f64;
                for _ in 0..(pow_a + pow_b) {
                    lp *= l;
                }
                kl[idx1[a]][idx1[b]] = f * K1[a][b] * lp;
                kl[idx2[a]][idx2[b]] = f * K2[a][b] * lp;
            }
        }
        let mut kg = vec![0.0f64; 144];
        for a in 0..12 {
            for b in 0..12 {
                let mut s = 0.0;
                for c in 0..12 {
                    for d in 0..12 {
                        s += t[c][a] * kl[c][d] * t[d][b];
                    }
                }
                kg[a * 12 + b] = s;
            }
        }
        // 刚臂：K_node = Aᵀ·K_member·A（零偏移原样返回 ⇒ 逐位一致）
        Ok(self.to_member(&kg))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 || g == 0.0 {
            self.self_weight_applied.borrow_mut().clear();
            return Ok(f);
        }
        self.check_iyz()?;
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let f_local = self.local_self_weight(ctx, &t, g)?;
        // 端部释放：与局部均布荷载同一口径（静力凝聚，释放端力为 0）
        let (_kc, fc, kept) = self.condense_local(&self.local_stiffness(l), &f_local)?;
        let mut f_cond = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        // 局部 → 全局：f_global = Tᵀ · f_local（与 equivalent_nodal_loads 同口径）
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_member = mat_mul(&t_t, 12, 12, &f_cond, 1);
        // 刚臂：自重的等效荷载同样经 Aᵀ 搬到节点（于是偏心构件得到
        // **附加节点弯矩** r × F —— 分布力合力对节点的矩）
        let f_global = self.equivalent_load_to_node(&f_member);
        // 记下这份一致荷载：端力恢复要从 `K·u` 里扣掉它（见字段文档）
        *self.self_weight_applied.borrow_mut() = f_global.clone();
        Ok(f_global)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 集中质量：每端一半放到**节点**上。端部刚域**不**移动集中质量、
        // 也不产生转动惯量（刚臂只影响刚度与荷载；质量本来就在节点上）。
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let l = self.length(ctx)?;
        let half = 0.5 * self.density * self.a * l;
        // 平动自由度为分量 0/1/2 → 局部索引 0..2（节点1）与 6..8（节点2）
        for i in [0usize, 1, 2, 6, 7, 8] {
            m[i] += half;
        }
        Ok(m)
    }

    fn released_dofs(&self) -> Vec<bool> {
        let mut v = vec![false; 12];
        for &r in &self.released_local_dofs() {
            v[r] = true;
        }
        v
    }

    fn set_local_distributed_load(&mut self, comp: usize, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的分布荷载集度必须是有限值：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        match comp {
            1 => self.udl_y = Some((q1, q2)),
            2 => self.udl_z = Some((q1, q2)),
            other => {
                return Err(FemError::Invalid(format!(
                    "frame3d {} 的局部分布荷载方向只能是 1（局部 y）或 2（局部 z），\
                     实际 {other}（0 为轴向，当前不提供线性轴力分布荷载）",
                    self.id
                )))
            }
        }
        Ok(())
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的线膨胀系数必须是有限值，实际 {alpha}",
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的温度必须是有限值：dt_uniform = {dt_uniform}, \
                 dt_gradient = {dt_gradient}",
                self.id
            )));
        }
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        Ok(())
    }

    /// 在单元添加**之后**设置截面高度，供建模层（wasm `setFrameSectionDepth`）使用。
    ///
    /// 语义与 builder [`Frame3D::with_section_depth`] **完全相同**（复用同一构造，
    /// 不改温度实现）：只写 `section_depth` 字段，温度梯度下一次装配时生效。
    /// `depth` 必须是**正的有限值**，否则显式报 `INVALID_MODEL`（不静默接受）。
    fn set_section_depth(&mut self, depth: f64) -> Result<()> {
        if !depth.is_finite() || depth <= 0.0 {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的截面高度必须是正的有限值，实际 {depth}",
                self.id
            )));
        }
        // 复用 builder，保证与构造期 `with_section_depth` 逐位同一语义
        *self = self.clone().with_section_depth(depth);
        Ok(())
    }

    /// 在单元添加**之后**设置均匀初始应变（预应力），供建模层
    /// （wasm `setElementInitialStrain`）使用。语义与 builder
    /// [`Frame3D::with_initial_strain`] 完全相同；非有限值显式报 `INVALID_MODEL`。
    fn set_initial_strain(&mut self, eps0: f64) -> Result<()> {
        if !eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame3d {} 的初始应变 eps0 必须是有限值，实际 {eps0}",
                self.id
            )));
        }
        self.eps0 = eps0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{solve_linear, solve_linear_with, Loads};
    use crate::model::Model;

    fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>) -> ElemCtx<'static> {
        let dof: Vec<usize> = (0..12).collect();
        let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new(dof));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 沿 x 轴的单元：局部坐标系应与全局一致（e2 = (0,1,0), e3 = (0,0,1)）
    #[test]
    fn axis_aligned_transform_is_identity() {
        let f = Frame3D::new(1, [1, 2], 1.0, 0.3, 1.0, 1.0, 1.0, 1.0);
        let c = ctx([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        for i in 0..12 {
            for j in 0..12 {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (t[i][j] - expect).abs() < 1e-12,
                    "T[{i}][{j}] = {}",
                    t[i][j]
                );
            }
        }
    }

    /// 刚体平移不产生内力
    #[test]
    fn rigid_translation_gives_no_internal_force() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let c = ctx(
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        );
        let (_, f_int) = f.tangent(&c).unwrap();
        let tol = 1e-6;
        for (i, v) in f_int.iter().enumerate() {
            assert!(v.abs() < tol, "f[{i}] = {v}");
        }
    }

    /// 局部刚度矩阵对称
    #[test]
    fn local_stiffness_is_symmetric() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let k = f.local_stiffness(5.0);
        for i in 0..12 {
            for j in 0..12 {
                assert!(
                    (k[i * 12 + j] - k[j * 12 + i]).abs() <= 1e-9 * (1.0 + k[i * 12 + j].abs()),
                    "K[{i}][{j}] 不对称"
                );
            }
        }
    }

    /// 局部 12×12 矩阵的行主序索引。
    fn at(row: usize, col: usize) -> usize {
        row * 12 + col
    }

    /// 绕 z 弯曲子块：Euler 时 `k(v1, rz1) = 6EIz/L²`（正号）；
    /// Timoshenko 时为 `6EIz/(L²(1+φ_z))`，且绕 y 的 6L 项符号相反。
    #[test]
    fn bending_about_z_block() {
        let l = 5.0;
        let (e, a, iy, iz) = (200e9, 0.01, 1e-3, 2e-3);
        let eiz = e * iz;
        let eiy = e * iy;

        // ── Euler–Bernoulli 对拍开关：A_s = ∞ → φ = 0 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3).with_euler_bernoulli();
        let k = f.local_stiffness(l);
        // v1 = index 1, rz1 = index 5
        let expect = 6.0 * eiz / (l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        // w1 = index 2, ry1 = index 4 → 绕 y 弯曲，符号为负
        let expect = 6.0 * eiy / (l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);

        // ── 默认 Timoshenko：6L 项被 1/(1+φ) 折减 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3);
        let g = f.shear_modulus();
        let as_ = SHEAR_FACTOR_RECT * a;
        let phi_z = 12.0 * e * iz / (g * as_ * l * l);
        let phi_y = 12.0 * e * iy / (g * as_ * l * l);
        let k = f.local_stiffness(l);
        let expect = 6.0 * eiz / ((1.0 + phi_z) * l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        let expect = 6.0 * eiy / ((1.0 + phi_y) * l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);
        // 转动–转动项 (4+φ)L²·EI/(L³(1+φ))：k(v1, v1) 只用 φ_z
        let k11 = eiz / (l * l * l * (1.0 + phi_z)) * 12.0;
        assert!((k[at(1, 1)] - k11).abs() / k11 < 1e-12);
        // 对称
        assert!((k[at(1, 5)] - k[at(5, 1)]).abs() < 1e-9 * k[at(1, 1)].abs().max(1.0));
    }

    /// 自重一致节点荷载（水平构件）：重量全在局部 z，剪力 `wL/2` + 端弯矩 `±wL²/12`。
    #[test]
    fn self_weight_local_vector_horizontal_member() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        // 局部 z 向（绕 y 弯曲）：剪力 −wL/2，端弯矩 ry1 = +wL²/12、ry2 = −wL²/12
        assert!((fl[2] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[4] - w * l * l / 12.0).abs() < 1e-12);
        assert!((fl[8] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[10] + w * l * l / 12.0).abs() < 1e-12);
        // 其余分量为 0（水平梁无轴向/局部 y 分量）
        for (i, v) in fl.iter().enumerate() {
            if ![2usize, 4, 8, 10].contains(&i) {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
        // 合力 = 总重（方向为全局 −z），端弯矩自平衡
        let total: f64 = [fl[2], fl[8]].iter().sum();
        assert!((total + w * l).abs() < 1e-12);
    }

    /// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`，无端弯矩。
    #[test]
    fn self_weight_local_vector_vertical_member_is_axial() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [0.0, 0.0, l]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[6] + w * l / 2.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if i != 0 && i != 6 {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
    }
    // =====================================================================
    // 冻结的"改造前"实现（零值回归的逐位基线）
    // =====================================================================

    /// **改造前的 `local_stiffness`**（逐字副本，不得改动）。
    fn legacy_local_stiffness(f: &Frame3D, l: f64) -> Vec<f64> {
        let n = 12;
        let mut k = vec![0.0; n * n];
        let ea_l = f.e * f.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 6, -ea_l),
            (6, 0, -ea_l),
            (6, 6, ea_l),
        ] {
            k[i * n + j] += v;
        }
        let gj_l = f.j * f.shear_modulus() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }
        let g = f.shear_modulus();
        let phi_z = Frame3D::phi(f.e, f.iz, g, f.as_y, l);
        let phi_y = Frame3D::phi(f.e, f.iy, g, f.as_z, l);
        f.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], f.iz, phi_z, false);
        f.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], f.iy, phi_y, true);
        k
    }

    /// **改造前的 `tangent`**（逐字副本）。
    fn legacy_tangent(f: &Frame3D, c: &ElemCtx) -> (Vec<f64>, Vec<f64>) {
        let l = f.length(c).unwrap();
        let k_local = legacy_local_stiffness(f, l);
        let f_local = f.local_equivalent_load(l).unwrap();
        let released = f.released_local_dofs();
        let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released).unwrap();
        let m = kept.len();
        let mut k_full = vec![0.0; 144];
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 12 + kj] = k_cond[i * m + j];
            }
        }
        let t = f.transform(c).unwrap();
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
        let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);
        let f_equiv = mat_mul(&t_t, 12, 12, &f_full, 1);
        let u = c.local_u();
        let mut f_int = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += k_global[i * 12 + j] * u[j];
            }
            f_int[i] = s - f_equiv[i];
        }
        (k_global, f_int)
    }

    /// **改造前的 `equivalent_nodal_loads`**（逐字副本）。
    fn legacy_equivalent_nodal_loads(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
        f.self_weight_applied.borrow_mut().clear();
        let l = f.length(c).unwrap();
        let f_local = f.local_equivalent_load(l).unwrap();
        let released = f.released_local_dofs();
        let (_kc, fc, kept) = condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = fc[i];
        }
        let t = f.transform(c).unwrap();
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        mat_mul(&t_t, 12, 12, &f_full, 1)
    }

    /// **改造前的 `self_weight`**（逐字副本）。
    fn legacy_self_weight(f: &Frame3D, c: &ElemCtx, g: f64) -> Vec<f64> {
        if f.density <= 0.0 || g == 0.0 {
            f.self_weight_applied.borrow_mut().clear();
            return vec![0.0; 12];
        }
        let l = f.length(c).unwrap();
        let t = f.transform(c).unwrap();
        let f_local = f.local_self_weight(c, &t, g).unwrap();
        let released = f.released_local_dofs();
        let (_kc, fc, kept) = condense(&legacy_local_stiffness(f, l), &f_local, &released).unwrap();
        let mut f_cond = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_global = mat_mul(&t_t, 12, 12, &f_cond, 1);
        *f.self_weight_applied.borrow_mut() = f_global.clone();
        f_global
    }

    /// **改造前的 `local_end_forces`**（逐字副本）。
    fn legacy_local_end_forces(f: &Frame3D, c: &ElemCtx, f_global: &[f64]) -> Vec<f64> {
        let t = f.transform(c).unwrap();
        let sw = f.self_weight_applied.borrow();
        let n_sw = if sw.len() == 12 { 12 } else { 0 };
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                let fj = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        out
    }

    /// **改造前的 `geometric_stiffness`**（逐字副本）。
    fn legacy_geometric_stiffness(f: &Frame3D, c: &ElemCtx) -> Vec<f64> {
        const K1: [[f64; 4]; 4] = [
            [36.0, 3.0, -36.0, 3.0],
            [3.0, 4.0, -3.0, -1.0],
            [-36.0, -3.0, 36.0, -3.0],
            [3.0, -1.0, -3.0, 4.0],
        ];
        const K2: [[f64; 4]; 4] = [
            [36.0, -3.0, -36.0, -3.0],
            [-3.0, 4.0, 3.0, -1.0],
            [-36.0, 3.0, 36.0, 3.0],
            [-3.0, -1.0, 3.0, 4.0],
        ];
        let t = f.transform(c).unwrap();
        let u_global = c.local_u();
        let mut ul = [0.0f64; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u_global[j];
            }
            ul[i] = s;
        }
        let p1 = c.coords[0];
        let p2 = c.coords[1];
        let l =
            ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
        let force = f.e * f.a * (ul[6] - ul[0]) / l;
        let ff = force / (30.0 * l);
        let idx1 = [1usize, 5, 7, 11];
        let idx2 = [2usize, 4, 8, 10];
        let mut kl = [[0.0f64; 12]; 12];
        for a in 0..4 {
            for b in 0..4 {
                let pow_a = if a % 2 == 1 { 1 } else { 0 };
                let pow_b = if b % 2 == 1 { 1 } else { 0 };
                let mut lp = 1.0f64;
                for _ in 0..(pow_a + pow_b) {
                    lp *= l;
                }
                kl[idx1[a]][idx1[b]] = ff * K1[a][b] * lp;
                kl[idx2[a]][idx2[b]] = ff * K2[a][b] * lp;
            }
        }
        let mut kg = vec![0.0f64; 144];
        for a in 0..12 {
            for b in 0..12 {
                let mut s = 0.0;
                for cc in 0..12 {
                    for d in 0..12 {
                        s += t[cc][a] * kl[cc][d] * t[d][b];
                    }
                }
                kg[a * 12 + b] = s;
            }
        }
        kg
    }

    // =====================================================================
    // 通用断言工具
    // =====================================================================

    fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
        let e = expected.abs().max(1e-300);
        let err = (actual - expected).abs() / e;
        assert!(
            err < tol,
            "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, 相对误差 {err:.3e} > {tol:.1e}"
        );
    }

    /// 以 `scale` 为分母的相对误差（用于期望值 ≈ 0 的场合）。
    fn assert_rel_scale(actual: f64, expected: f64, scale: f64, tol: f64, what: &str) {
        let err = (actual - expected).abs() / scale.abs().max(1e-300);
        assert!(
            err < tol,
            "{what}: 实际 {actual:.15e}, 期望 {expected:.15e}, \
             相对(scale={scale:.3e})误差 {err:.3e} > {tol:.1e}"
        );
    }

    /// 逐位一致（`f64::to_bits`；`-0.0` 与 `+0.0` 也算不同）。
    fn assert_bit_eq(actual: &[f64], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}[{i}]: 实际 {a:.17e} vs 期望 {b:.17e} —— 不是逐位一致"
            );
        }
    }

    // =====================================================================
    // 惯性积 Iyz —— 截面工具
    // =====================================================================

    /// 主轴矩形（宽 `by` 沿 y0、高 `hz` 沿 z0）绕杆轴转 β 后的 `(Iy, Iz, Iyz)`：
    ///
    /// `y = y0·c + z0·s`，`z = −y0·s + z0·c`（坐标轴绕 x 转 +β，右手系）
    /// ⇒ `Iy = I_y0·c² + I_z0·s²`、`Iz = I_z0·c² + I_y0·s²`、
    ///   `Iyz = s·c·(I_y0 − I_z0)`，
    /// 其中 `I_y0 = ∫z0² dA = by·hz³/12`、`I_z0 = ∫y0² dA = hz·by³/12`。
    fn rotated_rect(by: f64, hz: f64, beta: f64) -> (f64, f64, f64) {
        let i_y0 = by * hz * hz * hz / 12.0;
        let i_z0 = hz * by * by * by / 12.0;
        let (s, c) = beta.sin_cos();
        (
            i_y0 * c * c + i_z0 * s * s,
            i_z0 * c * c + i_y0 * s * s,
            s * c * (i_y0 - i_z0),
        )
    }

    /// **纤维数值积分**（中点法）：`n×n` 根纤维、每根面积 `da`，在主轴矩形上
    /// 求和 `Iy = Σz²da`、`Iz = Σy²da`、`Iyz = Σy·z·da`。误差 `O(h²)`。
    fn fiber_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
        let (s, c) = beta.sin_cos();
        let hy = by / n as f64;
        let hz_step = hz / n as f64;
        let da = hy * hz_step;
        let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let y0 = -by / 2.0 + (i as f64 + 0.5) * hy;
            // 逐行累加再汇总：n² 次求和的舍入降到 ~n_rows·eps
            let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
            for j in 0..n {
                let z0 = -hz / 2.0 + (j as f64 + 0.5) * hz_step;
                let y = y0 * c + z0 * s;
                let z = -y0 * s + z0 * c;
                ry += z * z;
                rz += y * y;
                ryz += y * z;
            }
            iy += ry * da;
            iz += rz * da;
            iyz += ryz * da;
        }
        (iy, iz, iyz)
    }

    /// **网格（复合 Simpson）数值积分**：被积函数对 `(y0,z0)` 是二次的，
    /// 复合 Simpson 对二次多项式精确 ⇒ 与解析旋转公式的偏差应到机器精度。
    fn grid_second_moments(by: f64, hz: f64, beta: f64, n: usize) -> (f64, f64, f64) {
        assert!(n % 2 == 0, "Simpson 需要偶数段");
        let (s, c) = beta.sin_cos();
        let hy = by / n as f64;
        let hz_step = hz / n as f64;
        let coef = |i: usize| -> f64 {
            if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            }
        };
        let (mut iy, mut iz, mut iyz) = (0.0, 0.0, 0.0);
        for i in 0..=n {
            let y0 = -by / 2.0 + i as f64 * hy;
            let wy = hy / 3.0 * coef(i);
            let (mut ry, mut rz, mut ryz) = (0.0, 0.0, 0.0);
            for j in 0..=n {
                let z0 = -hz / 2.0 + j as f64 * hz_step;
                let wz = hz_step / 3.0 * coef(j);
                let y = y0 * c + z0 * s;
                let z = -y0 * s + z0 * c;
                ry += wz * z * z;
                rz += wz * y * y;
                ryz += wz * y * z;
            }
            iy += wy * ry;
            iz += wy * rz;
            iyz += wy * ryz;
        }
        (iy, iz, iyz)
    }

    /// 沿全局 x 的悬臂（节点 1 全固结、节点 2 自由）。
    fn cantilever_along_x(el: Frame3D, l: f64) -> Model {
        let mut model = Model::new(6);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model
    }

    // =====================================================================
    // 验收 Iyz-1：旋转矩形的纤维/网格数值积分 ↔ 解析旋转公式（< 1e-8）
    // =====================================================================

    #[test]
    fn rotated_rect_iyz_from_numerical_integration_matches_rotation_formula() {
        let (by, hz) = (0.40, 0.20);
        let mut worst_simpson = 0.0f64;
        let mut worst_richardson = 0.0f64;
        for beta_deg in [0.0f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
            let beta = beta_deg.to_radians();
            let (iy, iz, iyz) = rotated_rect(by, hz, beta);
            let scale = iy.abs().max(iz.abs());

            // (a) Simpson 网格
            let (gy, gz, gyz) = grid_second_moments(by, hz, beta, 200);
            // (b) 纤维中点求和 + Richardson 外推（中点误差 O(h²) ⇒ 外推后 O(h⁴)）
            let n = 800;
            let (fy1, fz1, fyz1) = fiber_second_moments(by, hz, beta, n);
            let (fy2, fz2, fyz2) = fiber_second_moments(by, hz, beta, 2 * n);
            let rich = |a: f64, b: f64| (4.0 * b - a) / 3.0;
            let (ry, rz, ryz) = (rich(fy1, fy2), rich(fz1, fz2), rich(fyz1, fyz2));

            for (name, got, want) in [
                ("Iy(Simpson)", gy, iy),
                ("Iz(Simpson)", gz, iz),
                ("Iyz(Simpson)", gyz, iyz),
                ("Iy(纤维+Rich)", ry, iy),
                ("Iz(纤维+Rich)", rz, iz),
                ("Iyz(纤维+Rich)", ryz, iyz),
            ] {
                let err = (got - want).abs() / scale;
                assert!(
                    err < 1e-8,
                    "β={beta_deg}° {name}: 数值 {got:.15e} vs 解析 {want:.15e}，\
                     相对误差 {err:.3e} > 1e-8"
                );
                if name.ends_with("Rich)") {
                    worst_richardson = worst_richardson.max(err);
                } else {
                    worst_simpson = worst_simpson.max(err);
                }
            }
        }
        // 纤维中点法本身的收敛阶：n → 2n 应使误差降到 1/4 附近
        let beta = 30f64.to_radians();
        let (iy, _, _) = rotated_rect(by, hz, beta);
        let (a1, _, _) = fiber_second_moments(by, hz, beta, 200);
        let (a2, _, _) = fiber_second_moments(by, hz, beta, 400);
        let err_n200 = (a1 - iy).abs();
        let err_n400 = (a2 - iy).abs();
        println!(
            "纤维中点积分（Iy, β=30°）：n=200 误差 {err_n200:.3e}，n=400 误差 {err_n400:.3e}，\
             比值 {:.2}（O(h²) 理论 4）",
            err_n200 / err_n400
        );
        assert!(
            err_n200 / err_n400 > 3.5 && err_n200 / err_n400 < 4.5,
            "中点法收敛阶不是 O(h²)"
        );
        println!(
            "截面数值积分最大偏差：Simpson {worst_simpson:.3e}，\
             纤维+Richardson {worst_richardson:.3e}（要求 < 1e-8）"
        );
    }

    // =====================================================================
    // 验收 Iyz-2：端弯矩 → 反算曲率 ↔ 2×2 解析系统（< 1e-10）
    // =====================================================================

    #[test]
    fn rotated_rect_moment_curvature_matches_analytic_2x2() {
        let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
        let a = by * hz;
        let beta = 30f64.to_radians();
        let (iy, iz, iyz) = rotated_rect(by, hz, beta);
        assert!(iyz < 0.0, "本例 Iyz 应为负（by > hz ⇒ I_y0 < I_z0）");

        let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
        let mut model = cantilever_along_x(el, l);
        // 节点 2：约束轴向 u 与扭转 θx，保留 v, w, ry, rz（纯弯子系统）
        model.fix(2, &[0, 3]).unwrap();

        let (m_ry, m_rz) = (2.0e4, -3.0e4);
        let mut loads = Loads::new();
        loads.insert((2, 4), m_ry);
        loads.insert((2, 5), m_rz);
        let res = solve_linear(&model, &loads).unwrap();

        // 自由度顺序：节点 2 → 10 = ry2、11 = rz2
        let (ry2, rz2) = (res.displacements[10], res.displacements[11]);
        // 模块文档符号约定：κ_y = −ry2/L、κ_z = rz2/L；M_y = −f_ry、M_z = f_rz
        let (m_y, m_z) = (-m_ry, m_rz);
        let (k_y, k_z) = (-ry2 / l, rz2 / l);

        // 2×2 解析系统：M = E·[[Iy, Iyz],[Iyz, Iz]]·κ ⇒ κ = (E·C)⁻¹·M
        let det = iy * iz - iyz * iyz;
        let ky_exp = (iz * m_y - iyz * m_z) / (e * det);
        let kz_exp = (-iyz * m_y + iy * m_z) / (e * det);
        let kref = ky_exp.abs().max(kz_exp.abs());
        assert!(
            (k_y - ky_exp).abs() / kref < 1e-10,
            "κ_y 与 2×2 解析系统不符：实际 {k_y:.15e}，解析 {ky_exp:.15e}，相对误差 {:.3e}",
            (k_y - ky_exp).abs() / kref
        );
        assert!(
            (k_z - kz_exp).abs() / kref < 1e-10,
            "κ_z 与 2×2 解析系统不符：实际 {k_z:.15e}，解析 {kz_exp:.15e}，相对误差 {:.3e}",
            (k_z - kz_exp).abs() / kref
        );
        // 反向：把实测曲率代回 2×2 弯矩–曲率关系
        assert_rel_scale(
            e * (iy * k_y + iyz * k_z),
            m_y,
            e * det * kref,
            1e-10,
            "代回 M_y",
        );
        assert_rel_scale(
            e * (iyz * k_y + iz * k_z),
            m_z,
            e * det * kref,
            1e-10,
            "代回 M_z",
        );
        // 纯弯退化（s = 0 ⇒ 无剪切）：v2 = ½L²κ_z、w2 = ½L²κ_y
        assert_rel_scale(
            res.displacements[7],
            0.5 * l * l * k_z,
            l * l * kref,
            1e-10,
            "v2=½L²κz",
        );
        assert_rel_scale(
            res.displacements[8],
            0.5 * l * l * k_y,
            l * l * kref,
            1e-10,
            "w2=½L²κy",
        );

        println!(
            "β=30°: Iy={iy:.9e} Iz={iz:.9e} Iyz={iyz:.9e}；\
             κ 实测 ({k_y:.9e}, {k_z:.9e}) vs 解析 ({ky_exp:.9e}, {kz_exp:.9e})"
        );
    }

    // =====================================================================
    // 验收 Iyz-3：纯弯退化 —— 只加 M_y 时 κ_z ≠ 0 且满足解析关系
    // =====================================================================

    #[test]
    fn rotated_rect_pure_moment_my_produces_kappa_z() {
        let (e, nu, by, hz, l, j) = (2.0e11, 0.3, 0.40, 0.20, 4.0, 1.0e-3);
        let a = by * hz;
        let beta = 30f64.to_radians();
        let (iy, iz, iyz) = rotated_rect(by, hz, beta);
        let el = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j).with_iyz(iyz);
        let mut model = cantilever_along_x(el, l);
        model.fix(2, &[0, 3]).unwrap();

        // **只加 M_y**（M_z = 0）
        let m_y = 2.0e4;
        let mut loads = Loads::new();
        loads.insert((2, 4), -m_y); // f_ry2 = −M_y
        let res = solve_linear(&model, &loads).unwrap();
        let (k_y, k_z) = (-res.displacements[10] / l, res.displacements[11] / l);

        let det = iy * iz - iyz * iyz;
        let ky_exp = iz * m_y / (e * det);
        let kz_exp = -iyz * m_y / (e * det);
        assert!(
            k_z.abs() > 0.1 * k_y.abs(),
            "耦合消失：κ_z={k_z:.3e}，κ_y={k_y:.3e}"
        );
        assert_rel(k_y, ky_exp, 1e-10, "κ_y（纯 M_y）");
        assert_rel(k_z, kz_exp, 1e-10, "κ_z（纯 M_y 的耦合曲率）");
        // M_z = 0 的分量关系：E·(Iyz·κ_y + Iz·κ_z) = 0
        let scale = e * iyz.abs() * k_y.abs();
        assert_rel_scale(
            e * (iyz * k_y + iz * k_z),
            0.0,
            scale,
            1e-10,
            "M_z=0 分量关系",
        );
        println!(
            "纯 M_y={m_y:e}: κ_y={k_y:.9e}, κ_z={k_z:.9e}（κ_z/κ_y = {:.6}）",
            k_z / k_y
        );
    }

    // =====================================================================
    // 验收 Iyz-4：β=0 与 β=90°（Iyz=0）与不带 Iyz 的实现逐位一致
    // =====================================================================

    #[test]
    fn iyz_zero_at_beta_0_and_90_is_bit_identical() {
        let (by, hz) = (0.40, 0.20);
        let i_y0 = by * hz * hz * hz / 12.0;
        let i_z0 = hz * by * by * by / 12.0;

        // β = 0：sinβ = 0 ⇒ Iyz = ±0.0（数值上就是零）
        let (iy0, iz0, iyz0) = rotated_rect(by, hz, 0.0);
        assert_eq!(iyz0, 0.0);
        // β = 90°：解析上 Iyz 严格为 0，这里用**精确**值
        // （cos(π/2) = 6.1e-17 ≠ 0，若直接用公式会得到 1e-20 量级的伪耦合）
        let (iy90, iz90, iyz90) = (i_z0, i_y0, 0.0);
        let (iy_r, iz_r, _) = rotated_rect(by, hz, std::f64::consts::FRAC_PI_2);
        assert_rel(iy_r, iy90, 1e-15, "β=90° Iy = I_z0");
        assert_rel(iz_r, iz90, 1e-15, "β=90° Iz = I_y0");

        let l = 4.0;
        let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
        let u = [
            0.0, 1e-5, -2e-5, 1e-6, 3e-6, -4e-6, 2e-5, -1e-5, 5e-6, -2e-6, 7e-6, 1e-6,
        ];
        for (tag, iy, iz, iyz) in [("β=0", iy0, iz0, iyz0), ("β=90°", iy90, iz90, iyz90)] {
            let c = ctx(coords, u.to_vec());
            // 显式 with_iyz(0) 与完全不调用 builder（缺省 0）
            let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4)
                .with_iyz(iyz)
                .with_density(7850.0);
            let without =
                Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4).with_density(7850.0);
            let (k1, f1) = with.tangent(&c).unwrap();
            let (k0, f0) = without.tangent(&c).unwrap();
            assert_bit_eq(&k1, &k0, &format!("{tag}: K(Iyz=0) vs 缺省"));
            assert_bit_eq(&f1, &f0, &format!("{tag}: f_int(Iyz=0) vs 缺省"));
            // 与**冻结的旧实现**逐位一致
            let (kl, fl) = legacy_tangent(&without, &c);
            assert_bit_eq(&k1, &kl, &format!("{tag}: K vs 旧实现"));
            assert_bit_eq(&f1, &fl, &format!("{tag}: f_int vs 旧实现"));

            // Iyz=0 ⇒ 两平面解耦：只加 M_y 不应产生 κ_z
            let mut model = cantilever_along_x(
                Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-4).with_iyz(iyz),
                l,
            );
            model.fix(2, &[0, 3]).unwrap();
            let mut loads = Loads::new();
            loads.insert((2, 4), 1.0e4);
            let r = solve_linear(&model, &loads).unwrap();
            let kz = r.displacements[11] / l;
            let ky = -r.displacements[10] / l;
            assert!(
                kz.abs() < 1e-12 * ky.abs(),
                "{tag}: Iyz=0 时 M_y 不应产生 κ_z（κ_z={kz:.3e}, κ_y={ky:.3e}）"
            );
        }
    }

    // =====================================================================
    // 验收 Iyz-5：Iyz = 0 时与改造前**逐位一致**（全链路）
    // =====================================================================

    #[test]
    fn zero_iyz_is_bit_identical_to_legacy() {
        let cases: [(&str, Frame3D); 5] = [
            (
                "轴对齐 + udl + 自重",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                    .with_udl(1234.0, -567.0)
                    .with_density(7850.0),
            ),
            (
                "斜杆 + 释放",
                Frame3D::new(1, [1, 2], 30e9, 0.2, 0.12, 4e-4, 9e-4, 3e-4)
                    .with_releases(Releases3D::hinge(), Releases3D::pin())
                    .with_density(2500.0),
            ),
            (
                "Euler–Bernoulli 对拍开关",
                Frame3D::new(1, [1, 2], 210e9, 0.25, 0.02, 2e-4, 5e-4, 1e-5)
                    .with_euler_bernoulli()
                    .with_udl(-800.0, 0.0),
            ),
            (
                "显式剪切面积/模量",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.05, 1e-3, 3e-3, 1e-3)
                    .with_shear(70e9, 0.04, 0.035)
                    .with_density(1000.0),
            ),
            (
                "竖直构件 + 自重",
                Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_density(7850.0),
            ),
        ];
        let geoms = [
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, -2.0, 0.5], [4.0, 1.0, -2.5]],
        ];
        let u = [
            1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
        ];
        for (tag, el) in cases.iter() {
            for coords in geoms {
                // 每个用例两个独立实例（`self_weight_applied` 是内部状态）
                let (a, b) = (el.clone(), el.clone());
                let c = ctx(coords, u.to_vec());

                let (k_new, f_new) = a.tangent(&c).unwrap();
                let (k_old, f_old) = legacy_tangent(&b, &c);
                assert_bit_eq(&k_new, &k_old, &format!("{tag}: K"));
                assert_bit_eq(&f_new, &f_old, &format!("{tag}: f_int"));

                let q_new = a.equivalent_nodal_loads(&c).unwrap();
                let q_old = legacy_equivalent_nodal_loads(&b, &c);
                assert_bit_eq(&q_new, &q_old, &format!("{tag}: equivalent_nodal_loads"));

                let sw_new = a.self_weight(&c, 9.81).unwrap();
                let sw_old = legacy_self_weight(&b, &c, 9.81);
                assert_bit_eq(&sw_new, &sw_old, &format!("{tag}: self_weight"));

                let fe_new = a.local_end_forces(&c, &f_new).unwrap();
                let fe_old = legacy_local_end_forces(&b, &c, &f_old);
                assert_bit_eq(&fe_new, &fe_old, &format!("{tag}: local_end_forces"));

                let kg_new = a.geometric_stiffness(&c).unwrap();
                let kg_old = legacy_geometric_stiffness(&b, &c);
                assert_bit_eq(&kg_new, &kg_old, &format!("{tag}: geometric_stiffness"));

                assert_bit_eq(
                    &a.lumped_mass(&c).unwrap(),
                    &b.lumped_mass(&c).unwrap(),
                    &format!("{tag}: lumped_mass"),
                );
            }
        }
        println!("零 Iyz 全链路逐位一致：{} 个工况 × 4 种几何", cases.len());
    }

    // =====================================================================
    // 验收 Iyz-6：耦合块在 Iyz=0 时**逐项**还原经典 φ 块
    // =====================================================================

    #[test]
    fn coupled_block_reduces_to_classic_phi_block() {
        let l = 3.7;
        let (e, nu, a) = (200e9, 0.3, 0.012);
        for (iy, iz) in [(1e-3, 2e-3), (5e-4, 5e-4), (2e-3, 1e-4)] {
            for (as_y, as_z) in [
                (SHEAR_FACTOR_RECT * a, SHEAR_FACTOR_RECT * a),
                (f64::INFINITY, f64::INFINITY),
                (0.02, 0.005),
            ] {
                let el =
                    Frame3D::new(1, [1, 2], e, nu, a, iy, iz, 1e-4).with_shear_areas(as_y, as_z);
                // 直接调用耦合块（绕开 `iyz == 0` 分支），Iyz 缺省即 0
                let mut k_coupled = vec![0.0; 144];
                el.add_coupled_bending_block(&mut k_coupled, l);

                // 冻结的经典基准：两项独立弯曲块
                let mut k_classic = vec![0.0; 144];
                let g = el.shear_modulus();
                let phi_z = Frame3D::phi(e, iz, g, as_y, l);
                let phi_y = Frame3D::phi(e, iy, g, as_z, l);
                el.add_bending_block(&mut k_classic, l, &[1usize, 5, 7, 11], iz, phi_z, false);
                el.add_bending_block(&mut k_classic, l, &[2usize, 4, 8, 10], iy, phi_y, true);

                let scale = k_classic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for i in 0..144 {
                    let err = (k_coupled[i] - k_classic[i]).abs() / scale;
                    assert!(
                        err < 1e-13,
                        "Iyz=0 时耦合块未还原经典 φ 块：K[{i}] 耦合 {:.15e} vs 经典 {:.15e}\
                         （相对 {err:.3e}）",
                        k_coupled[i],
                        k_classic[i]
                    );
                }
            }
        }
    }

    /// 耦合刚度：严格对称 + 6 个刚体模态。
    #[test]
    fn coupled_stiffness_is_symmetric_and_has_rigid_body_modes() {
        let (by, hz, l) = (0.40, 0.20, 4.0);
        let (iy, iz, iyz) = rotated_rect(by, hz, 35f64.to_radians());
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
        let k = f.local_stiffness(l);

        // 1) 对称（三类 2×2 块都对称 ⇒ 8×8 严格对称）
        let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in 0..12 {
            for j in 0..12 {
                let d = (k[i * 12 + j] - k[j * 12 + i]).abs();
                assert!(
                    d <= 1e-14 * scale,
                    "K[{i}][{j}] 不对称：{:.6e} vs {:.6e}",
                    k[i * 12 + j],
                    k[j * 12 + i]
                );
            }
        }

        // 2) 6 个刚体模态（3 平移 + 3 转动）内力为零
        let mut modes: Vec<[f64; 12]> = Vec::new();
        for ax in 0..3 {
            let mut m = [0.0f64; 12];
            m[ax] = 1.0;
            m[6 + ax] = 1.0;
            modes.push(m);
        }
        for ax in 0..3 {
            let mut m = [0.0f64; 12];
            m[3 + ax] = 1.0;
            m[9 + ax] = 1.0;
            match ax {
                0 => {}         // θx × (L,0,0) = 0
                1 => m[8] = -l, // θy：w = −θy·L
                _ => m[7] = l,  // θz：v = +θz·L
            }
            modes.push(m);
        }
        for (t, u) in modes.iter().enumerate() {
            let mut fv = [0.0f64; 12];
            for i in 0..12 {
                for j in 0..12 {
                    fv[i] += k[i * 12 + j] * u[j];
                }
            }
            let nrm = f64::sqrt(u.iter().map(|v| v * v).sum::<f64>());
            for i in 0..12 {
                assert!(
                    fv[i].abs() <= 1e-12 * scale * nrm,
                    "刚体模态 {t} 的第 {i} 个内力分量不为零：{:.6e}",
                    fv[i]
                );
            }
        }
    }

    // =====================================================================
    // 验收 Iyz-7：几何刚度（P-Δ）与 Iyz 无关（逐位）
    // =====================================================================

    #[test]
    fn geometric_stiffness_is_independent_of_iyz() {
        let (by, hz) = (0.40, 0.20);
        let (iy, iz, iyz) = rotated_rect(by, hz, 30f64.to_radians());
        let coords = [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]]; // 斜杆，覆盖变换
        let mut u = [0.0f64; 12];
        u[0] = -1e-4; // 轴向伸长 ⇒ 轴力
        u[6] = 1e-4;
        u[1] = 3e-5;
        u[5] = 2e-5;
        u[8] = -4e-5;
        u[10] = 1e-5;
        let c = ctx(coords, u.to_vec());
        let with = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3).with_iyz(iyz);
        let without = Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3);
        assert_bit_eq(
            &with.geometric_stiffness(&c).unwrap(),
            &without.geometric_stiffness(&c).unwrap(),
            "几何刚度与 Iyz 无关",
        );
        // 同时确认它不是零矩阵（否则"一致"没有区分度）
        let kg = with.geometric_stiffness(&c).unwrap();
        assert!(
            kg.iter().any(|v| v.abs() > 0.0),
            "几何刚度全零，测试无区分度"
        );
    }

    // =====================================================================
    // 验收 Iyz-8：非正定截面显式拒绝
    // =====================================================================

    #[test]
    fn invalid_iyz_is_rejected_not_silently_computed() {
        let c = ctx([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], vec![0.0; 12]);
        let bad = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4).with_iyz(0.01);
        let err = bad.tangent(&c).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "错误码应为 INVALID_MODEL");
        // 边界内不报错
        let ok = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_iyz(0.99 * (1e-3 * 2e-3f64).sqrt());
        assert!(ok.tangent(&c).is_ok(), "正定截面不应被拒绝");
    }

    // =====================================================================
    // 端部刚域偏移（任务二）
    // =====================================================================

    /// 零偏移时全链路与改造前**逐位一致**（`Iyz = 0`，即完全走旧路径）。
    #[test]
    fn zero_offset_is_bit_identical_to_legacy() {
        let mk = |oi: [f64; 3], oj: [f64; 3]| {
            Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                .with_udl(500.0, -300.0)
                .with_density(7850.0)
                .with_releases(Releases3D::fixed(), Releases3D::hinge())
                .with_offsets(oi, oj)
        };
        let coords = [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]];
        let u = [
            1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
        ];
        let c = ctx(coords, u.to_vec());
        let a = mk([0.0; 3], [0.0; 3]);
        let b = mk([0.0; 3], [0.0; 3]);
        let (k_new, f_new) = a.tangent(&c).unwrap();
        let (k_old, f_old) = legacy_tangent(&b, &c);
        assert_bit_eq(&k_new, &k_old, "零偏移：K");
        assert_bit_eq(&f_new, &f_old, "零偏移：f_int");
        assert_bit_eq(
            &a.equivalent_nodal_loads(&c).unwrap(),
            &legacy_equivalent_nodal_loads(&b, &c),
            "零偏移：equivalent_nodal_loads",
        );
        assert_bit_eq(
            &a.self_weight(&c, 9.81).unwrap(),
            &legacy_self_weight(&b, &c, 9.81),
            "零偏移：self_weight",
        );
        assert_bit_eq(
            &a.local_end_forces(&c, &f_new).unwrap(),
            &legacy_local_end_forces(&b, &c, &f_old),
            "零偏移：local_end_forces",
        );
        assert_bit_eq(
            &a.geometric_stiffness(&c).unwrap(),
            &legacy_geometric_stiffness(&b, &c),
            "零偏移：geometric_stiffness",
        );
        // 显式给零偏移与完全不调用 builder 也逐位一致
        let default = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_udl(500.0, -300.0)
            .with_density(7850.0)
            .with_releases(Releases3D::fixed(), Releases3D::hinge());
        assert_bit_eq(
            &a.tangent(&c).unwrap().0,
            &default.tangent(&c).unwrap().0,
            "显式零偏移 vs 缺省",
        );
        println!("零偏移全链路逐位一致：K/f_int/等效荷载/自重/端力/几何刚度");
    }

    /// **验收**：悬臂 + i 端轴向刚臂 e + 端部竖向力 P
    /// ⇒ 构件端面弯矩 `P·L`、节点弯矩 `P·(L+e)`、端部挠度按刚臂运动学对拍。
    #[test]
    fn offset_base_eccentricity_member_moment_and_node_moment() {
        let (e_mod, nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
        let a = by * hz;
        let iy = by * hz * hz * hz / 12.0;
        let as_z = SHEAR_FACTOR_RECT * a;
        let g = e_mod / (2.0 * (1.0 + nu));
        let el = Frame3D::new(1, [1, 2], e_mod, nu, a, iy, hz * by * by * by / 12.0, 1e-3)
            .with_offsets([ecc, 0.0, 0.0], [0.0; 3]);
        let model = cantilever_along_x(el, l);
        let mut loads = Loads::new();
        loads.insert((2, 2), -p); // 全局 z 向下
        let res = solve_linear(&model, &loads).unwrap();
        let ef = &res.element_forces[0].local;
        let fscale = p * l;

        // (1) 构件端面：i 端剪力 +P、弯矩 −P·L；j 端剪力 −P、弯矩 0
        assert_rel(ef[2], p, 1e-12, "构件端面 i 剪力 = P");
        assert_rel(ef[4], -p * l, 1e-12, "构件端面 i 弯矩 = −P·L");
        assert!(
            ef[10].abs() < 1e-12 * fscale,
            "构件端面 j 弯矩应为 0：{}",
            ef[10]
        );
        assert_rel(ef[8], -p, 1e-12, "构件端面 j 剪力 = −P");

        // (2) 节点处：M_node = M_member + r×F，r_i=(e,0,0)、F_i=(0,0,P)
        //     ⇒ r×F = (0,−eP,0) ⇒ M_y,node = −P·L − P·e = −P(L+e)
        assert_rel(
            res.reactions[4],
            -p * (l + ecc),
            1e-12,
            "节点 i 弯矩 = −P(L+e)",
        );
        assert_rel(res.reactions[2], p, 1e-12, "节点 i 竖向反力 = P");
        assert_rel(
            res.reactions[4] - (-p * l),
            -p * ecc,
            1e-12,
            "节点附加弯矩 = −P·e",
        );

        // (3) 刚臂不改变构件弹性长度 ⇒ 端部挠度与无偏移悬臂相同
        let w_expect = -(p * l * l * l / (3.0 * e_mod * iy) + p * l / (g * as_z));
        assert_rel(
            res.displacements[8],
            w_expect,
            1e-12,
            "端部挠度（手算 Timoshenko）",
        );
        println!(
            "i 端偏心 e={ecc}: 构件端面弯矩 {:+.9e}（=−PL={:.3e}），\
             节点弯矩 {:+.9e}（=−P(L+e)={:.3e}），端部挠度 {:.9e}（解析 {:.9e}）",
            ef[4],
            -p * l,
            res.reactions[4],
            -p * (l + ecc),
            res.displacements[8],
            w_expect
        );
    }

    /// **验收**：j 端轴向刚臂 ⇒ 构件端面 j 出现 `+P·e` 弯矩、i 端 `−(L+e)·P`；
    /// 节点 2 无外加弯矩 ⇒ 节点弯矩为 0；位移按刚臂运动学手算对拍（< 1e-10）。
    #[test]
    fn offset_tip_eccentricity_hand_kinematics() {
        let (e_mod, nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
        let a = by * hz;
        let iy = by * hz * hz * hz / 12.0;
        let as_z = SHEAR_FACTOR_RECT * a;
        let g = e_mod / (2.0 * (1.0 + nu));
        let el = Frame3D::new(1, [1, 2], e_mod, nu, a, iy, hz * by * by * by / 12.0, 1e-3)
            .with_offsets([0.0; 3], [-ecc, 0.0, 0.0]);
        let model = cantilever_along_x(el, l);
        let mut loads = Loads::new();
        loads.insert((2, 2), -p);
        let res = solve_linear(&model, &loads).unwrap();
        let ef = &res.element_forces[0].local;

        // 构件端面 j：M_node2 = 0（自由节点）⇒ M_m,j = −r_j×F = +P·e（绕 y）
        assert_rel(ef[10], p * ecc, 1e-12, "构件端面 j 弯矩 = +P·e");
        assert_rel(ef[4], -p * (l + ecc), 1e-12, "构件端面 i 弯矩 = −P(L+e)");
        // 自由节点 2 无外加弯矩 ⇒ 节点 2 反力弯矩为 0（节点平衡）
        assert!(
            res.reactions[10].abs() < 1e-10 * p * l,
            "节点 2 弯矩应为 0：{}",
            res.reactions[10]
        );
        // 手算刚臂运动学：u_node2 = u_member,j + r_j × θ_j
        let phi_y = 12.0 * e_mod * iy / (g * as_z * l * l);
        let m_tip = p * ecc;
        let w_j = -p * l * l * l * (4.0 + phi_y) / (12.0 * e_mod * iy)
            - m_tip * l * l / (2.0 * e_mod * iy);
        let ry_j = p * l * l / (2.0 * e_mod * iy) + m_tip * l / (e_mod * iy);
        let w_node2 = w_j - ecc * ry_j; // (−e,0,0)×(0,ry,0) = (0,0,−e·ry)
        assert_rel(
            res.displacements[8],
            w_node2,
            1e-10,
            "端部挠度（刚臂运动学手算）",
        );
        assert_rel(res.displacements[10], ry_j, 1e-10, "端部转角（手算）");
        println!(
            "j 端偏心 e={ecc}: 端面 j 弯矩 {:+.9e}（=+Pe），端面 i 弯矩 {:+.9e}\
             （=−P(L+e)={:.9e}），w_node2={:.9e}（手算 {:.9e}）",
            ef[10],
            ef[4],
            -p * (l + ecc),
            res.displacements[8],
            w_node2
        );
    }

    /// 一般关系：`M_node = M_member + r × F`、`F_node = F_member`（两端、多组任意偏移）。
    #[test]
    fn offset_node_moment_equals_member_moment_plus_r_cross_f() {
        let (e_mod, nu, l) = (2.0e11, 0.3, 3.5);
        let (by, hz) = (0.25, 0.35);
        let a = by * hz;
        let u = [
            0.0, 2e-5, -3e-5, 0.0, 4e-6, -5e-6, 0.0, 1e-5, 2e-5, 0.0, -3e-6, 6e-6,
        ];
        let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]]; // 沿 x ⇒ 局部系 = 全局系
        let offsets = [
            ([0.1, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([0.0, 0.2, 0.0], [0.0, 0.0, 0.0]),
            ([0.0, 0.0, 0.3], [0.0, 0.0, 0.0]),
            ([0.1, 0.2, 0.3], [-0.15, 0.05, -0.25]),
            ([0.0, 0.0, 0.0], [0.0, -0.2, 0.0]),
        ];
        let c = ctx(coords, u.to_vec());
        for (oi, oj) in offsets {
            let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
                .with_euler_bernoulli()
                .with_offsets(oi, oj);
            let (k, f_int) = el.tangent(&c).unwrap();
            let ef = el.local_end_forces(&c, &f_int).unwrap();
            let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()))
                * u.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (blk, r) in [(0usize, oi), (1usize, oj)] {
                let f_m = [ef[blk * 6], ef[blk * 6 + 1], ef[blk * 6 + 2]];
                let m_m = [ef[blk * 6 + 3], ef[blk * 6 + 4], ef[blk * 6 + 5]];
                let f_n = [f_int[blk * 6], f_int[blk * 6 + 1], f_int[blk * 6 + 2]];
                let m_n = [f_int[blk * 6 + 3], f_int[blk * 6 + 4], f_int[blk * 6 + 5]];
                let cr = [
                    r[1] * f_m[2] - r[2] * f_m[1],
                    r[2] * f_m[0] - r[0] * f_m[2],
                    r[0] * f_m[1] - r[1] * f_m[0],
                ];
                for i in 0..3 {
                    assert_rel_scale(f_n[i], f_m[i], scale, 1e-12, "F_node = F_member");
                    assert_rel_scale(m_n[i], m_m[i] + cr[i], scale, 1e-12, "M_node = M_m + r×F");
                }
            }
        }
    }

    /// **验收**：端部铰（释放）+ 偏心 ⇒ 铰在**构件端面**（端面弯矩为 0），
    /// 而节点侧仍有偏心弯矩 `r × F`。
    ///
    /// 用单元级检验（`tangent` 给出的节点侧内力 + `local_end_forces` 给出的构件端面力）：
    /// 模型层不允许约束"已被端部释放"的自由度，所以"节点弯矩"只能在单元级观察
    /// （节点侧内力 = `Aᵀ·f_member`；铰释放掉的是**构件端面**弯矩，不是节点弯矩）。
    #[test]
    fn offset_with_release_moves_hinge_to_member_end() {
        let (e_mod, nu, l, ecc) = (2.0e11, 0.3, 4.0, 0.3);
        let (by, hz) = (0.3, 0.4);
        let a = by * hz;
        let el = Frame3D::new(
            1,
            [1, 2],
            e_mod,
            nu,
            a,
            by * hz * hz * hz / 12.0,
            hz * by * by * by / 12.0,
            1e-3,
        )
        .with_releases(Releases3D::fixed(), Releases3D::hinge())
        .with_offsets([0.0; 3], [-ecc, 0.0, 0.0]);
        // 悬臂位移场：端部横向位移 + 转角（沿 x ⇒ 局部系 = 全局系）
        let u = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1e-3, 0.0, 2e-4, 0.0,
        ];
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.to_vec());
        let (k, f_int) = el.tangent(&c).unwrap();
        let ef = el.local_end_forces(&c, &f_int).unwrap();
        let fscale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()))
            * u.iter().fold(0.0f64, |m, v| m.max(v.abs()));

        // (1) 铰在**构件端面**：端面 j 的弯矩分量严格为 0
        assert!(
            ef[10].abs() < 1e-12 * fscale,
            "构件端面 j 弯矩应为 0（铰在端面）：{:.3e}",
            ef[10]
        );
        assert!(
            ef[11].abs() < 1e-12 * fscale,
            "构件端面 j 弯矩应为 0（铰在端面）：{:.3e}",
            ef[11]
        );
        // (2) 节点侧：M_node = M_member + r×F，r_j = (−e,0,0)
        //     ⇒ 节点 ry 分量 = 0 + (r×F)_y ≠ 0（偏心弯矩确实落在节点上）
        let f_m = [ef[6], ef[7], ef[8]];
        let r = [-ecc, 0.0, 0.0];
        let cr = [
            r[1] * f_m[2] - r[2] * f_m[1],
            r[2] * f_m[0] - r[0] * f_m[2],
            r[0] * f_m[1] - r[1] * f_m[0],
        ];
        assert!(
            f_int[10].abs() > 1e-6 * fscale,
            "节点侧弯矩不应被释放掉：{:.3e}",
            f_int[10]
        );
        assert_rel_scale(f_int[10], cr[1], fscale, 1e-12, "节点 2 弯矩 = r×F");
        assert_rel_scale(f_int[6], f_m[0], fscale, 1e-12, "F_node = F_member");
        assert_rel_scale(f_int[7], f_m[1], fscale, 1e-12, "F_node = F_member");
        assert_rel_scale(f_int[8], f_m[2], fscale, 1e-12, "F_node = F_member");
        println!(
            "端部铰 + 偏心：构件端面 j 弯矩 {:.3e}/{:.3e}（=0），\
             节点侧弯矩 {:.6e}（= r×F）",
            ef[10], ef[11], f_int[10]
        );
    }

    /// **验收**：带偏心构件的自重 ⇒ 总反力 = 总重量（平衡仍成立，< 1e-12）。
    #[test]
    fn offset_self_weight_equilibrium() {
        let (e_mod, nu, l, rho, g) = (2.0e11, 0.3, 4.0, 7850.0, 9.81);
        let (by, hz) = (0.3, 0.4);
        let a = by * hz;
        let total_w = rho * a * l * g;
        for (oi, oj) in [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([0.3, 0.0, 0.0], [-0.3, 0.0, 0.0]),
            ([0.0, 0.2, 0.25], [0.0, -0.1, 0.15]),
        ] {
            let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
                .with_density(rho)
                .with_offsets(oi, oj);
            let model = cantilever_along_x(el, l);
            let res = solve_linear_with(&model, &Loads::new(), g).unwrap();
            // 唯一约束在节点 1：总竖向反力 = 总重量
            assert_rel(res.reactions[2], total_w, 1e-12, "总竖向反力 = 总重量");
            assert!(
                res.reactions[0].abs() < 1e-12 * total_w,
                "自重不应产生水平反力：{}",
                res.reactions[0]
            );
            assert!(
                res.reactions[1].abs() < 1e-12 * total_w,
                "自重不应产生 y 向反力：{}",
                res.reactions[1]
            );
        }
        println!("自重平衡：总重 {total_w:.9e}，3 组偏心均闭合（< 1e-12）");
    }

    /// 均布荷载的等效节点荷载经同一刚臂变换：合力与**合力矩**不变，
    /// 且偏心构件得到附加节点弯矩。
    #[test]
    fn offset_udl_equivalent_load_keeps_resultant() {
        let (e_mod, nu, l, q) = (2.0e11, 0.3, 4.0, -1200.0);
        let (by, hz) = (0.3, 0.4);
        let a = by * hz;
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
        let el = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4)
            .with_udl(0.0, q)
            .with_offsets([0.2, 0.1, 0.0], [-0.05, 0.0, 0.3]);
        let el0 = Frame3D::new(1, [1, 2], e_mod, nu, a, 2e-4, 5e-4, 1e-4).with_udl(0.0, q);
        let f = el.equivalent_nodal_loads(&c).unwrap();
        let f0 = el0.equivalent_nodal_loads(&c).unwrap();

        // 合力 = q·L
        assert_rel(f[2] + f[8], q * l, 1e-12, "等效荷载合力 = q·L");
        // 合力矩（关于原点）应与无偏移一致：刚臂是刚体变换
        let moment = |fv: &[f64]| -> [f64; 3] {
            let mut m = [fv[3] + fv[9], fv[4] + fv[10], fv[5] + fv[11]];
            let xs = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
            for (blk, rr) in xs.iter().enumerate() {
                let ff = [fv[blk * 6], fv[blk * 6 + 1], fv[blk * 6 + 2]];
                m[0] += rr[1] * ff[2] - rr[2] * ff[1];
                m[1] += rr[2] * ff[0] - rr[0] * ff[2];
                m[2] += rr[0] * ff[1] - rr[1] * ff[0];
            }
            m
        };
        // 刚臂是刚体变换：节点侧荷载对原点的合力矩
        //   Σ( x_node × F_node + M_node ) = Σ( x_member × F_member + M_member )
        // 其中 x_member = x_node + offset。逐项展开即
        //   M_node_sys = M_member_sys + Σ r × F_member ，
        // 这里就按这个精确恒等式断言（多出来的 Σ r×F 正是"力 × 偏心"的力偶）。
        let (m_new, m_old) = (moment(&f), moment(&f0));
        let mut extra = [0.0f64; 3];
        for (blk, r) in [(0usize, [0.2, 0.1, 0.0]), (1usize, [-0.05, 0.0, 0.3])] {
            let fm = [f0[blk * 6], f0[blk * 6 + 1], f0[blk * 6 + 2]];
            extra[0] += r[1] * fm[2] - r[2] * fm[1];
            extra[1] += r[2] * fm[0] - r[0] * fm[2];
            extra[2] += r[0] * fm[1] - r[1] * fm[0];
        }
        let scale = (q * l * l).abs();
        for k in 0..3 {
            assert_rel_scale(m_new[k] - m_old[k], extra[k], scale, 1e-12, "刚臂力矩关系");
        }
        // 偏心 ⇒ 附加节点弯矩非零
        let add = f[3].abs() + f[4].abs() + f[5].abs() + f[9].abs() + f[10].abs() + f[11].abs();
        assert!(
            add > 1e-6 * scale,
            "偏心构件的等效节点荷载应含附加节点弯矩：{add:.3e}"
        );
    }

    /// 刚体平移 + `Iyz ≠ 0` + 偏心：不产生内力。
    #[test]
    fn offset_rigid_translation_gives_no_internal_force() {
        let el = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_iyz(3e-4)
            .with_offsets([0.1, -0.2, 0.3], [-0.15, 0.05, -0.25]);
        let c = ctx(
            [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
            vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        );
        let (k, f_int) = el.tangent(&c).unwrap();
        let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (i, v) in f_int.iter().enumerate() {
            assert!(v.abs() < 1e-12 * scale, "刚体平移内力 f[{i}] = {v}");
        }
        // 刚体转动也不产生内力：θy = 1 ⇒ u = (0,0,−L)（沿 x 的构件）。
        // ⚠️ 纯连杆刚臂模型下这一条**只在两端偏移相同的"构件整体平移"时严格成立**
        //    （见模块文档"端部刚域偏移 / 几何一致性的边界"）：两端偏移不等时，
        //    构件在模型里仍按节点连线定位，刚体转动会带来 O(偏移/长度) 的伪变形。
        //    下面用 r_i = r_j（构件整体平移）验证严格成立的那一支。
        let l = 5.0;
        let rel = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_iyz(3e-4)
            .with_offsets([0.1, -0.2, 0.3], [0.1, -0.2, 0.3]);
        let c2 = ctx(
            [[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -l, 0.0, 1.0, 0.0],
        );
        let (k2, f2) = rel.tangent(&c2).unwrap();
        let scale2 = k2.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
        for (i, v) in f2.iter().enumerate() {
            assert!(v.abs() < 1e-12 * scale2, "刚体转动内力 f[{i}] = {v}");
        }
    }

    /// `Iyz ≠ 0` 与偏移**同时**启用：全局刚度对称、模型可解。
    #[test]
    fn iyz_and_offset_together_are_consistent() {
        let (by, hz, l) = (0.40, 0.20, 4.0);
        let (iy, iz, iyz) = rotated_rect(by, hz, 30f64.to_radians());
        let mk = || {
            Frame3D::new(1, [1, 2], 200e9, 0.3, by * hz, iy, iz, 1e-3)
                .with_iyz(iyz)
                .with_offsets([0.15, 0.0, 0.0], [-0.2, 0.1, 0.05])
                .with_density(7850.0)
        };
        let c = ctx(
            [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
            vec![
                1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
            ],
        );
        let (k, _) = mk().tangent(&c).unwrap();
        let scale = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in 0..12 {
            for j in 0..12 {
                let d = (k[i * 12 + j] - k[j * 12 + i]).abs();
                assert!(d <= 1e-12 * scale, "K[{i}][{j}] 不对称：{d:.3e}");
            }
        }
        let mut model = cantilever_along_x(mk(), l);
        model.fix(2, &[0]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 2), -1000.0);
        let res = solve_linear_with(&model, &loads, 9.81).unwrap();
        assert!(res.displacements.iter().all(|v| v.is_finite()));
        println!(
            "Iyz+偏移：端部 w={:.6e}、节点 1 反力 M_y={:.6e}、M_z={:.6e}",
            res.displacements[8], res.reactions[4], res.reactions[5]
        );
    }

    // ==================================================================
    // 端部释放：每端 6 个独立开关（共 12）/ 位掩码 / 机构 / 凝聚
    // ==================================================================

    fn rel(bits: u32) -> Releases3D {
        Releases3D::from_bits(bits).unwrap()
    }

    /// 沿 x 轴的 EB 单元（剪切面积为 ∞ ⇒ 与经典梁闭式解对拍）。
    fn release_el(r1: Releases3D, r2: Releases3D) -> Frame3D {
        Frame3D::new(1, [1, 2], 200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3)
            .with_euler_bernoulli()
            .with_releases(r1, r2)
    }

    fn position_of(kept: &[usize], dof: usize) -> usize {
        kept.iter().position(|&k| k == dof).unwrap()
    }

    /// 位掩码覆盖 12 个开关；hinge/pin 位序不变；非法位显式拒绝。
    #[test]
    fn releases3d_bits_cover_twelve_switches() {
        for bits in 0..64u32 {
            let r = Releases3D::from_bits(bits).unwrap();
            assert_eq!(r.bits(), bits, "位掩码 0x{bits:X} 往返不一致");
        }
        assert_eq!(Releases3D::hinge().bits(), 0x30, "球铰 = ry+rz = 0x30");
        assert_eq!(Releases3D::pin().bits(), 0x39, "销轴 = ux+rx+ry+rz = 0x39");
        assert!(Releases3D::fixed().is_empty());
        // union：hinge + (ux+rx) = pin
        assert_eq!(Releases3D::hinge().union(rel(0x09)).bits(), 0x39);
        for bits in [0x40u32, 0x80, 0x1000, u32::MAX] {
            let err = Releases3D::from_bits(bits).unwrap_err();
            assert_eq!(err.code(), "INVALID_MODEL");
            assert!(format!("{err}").contains("位掩码"));
        }
    }

    /// `released_local_dofs` 覆盖全部 12 个局部自由度（含新增的 1/2、7/8）。
    #[test]
    fn released_local_dofs_maps_all_twelve() {
        for end in 0..2usize {
            for bit in 0..6usize {
                let masks = if end == 0 {
                    [1u32 << bit, 0u32]
                } else {
                    [0u32, 1u32 << bit]
                };
                let f = release_el(rel(masks[0]), rel(masks[1]));
                assert_eq!(
                    f.released_local_dofs(),
                    vec![end * 6 + bit],
                    "end {end} bit {bit} 映射错误"
                );
                assert_eq!(f.released_dof_names().len(), 1);
            }
        }
        // i 端球铰 + j 端销轴（既有组合）：4/5 + 6/9/10/11
        let f = release_el(Releases3D::hinge(), Releases3D::pin());
        assert_eq!(f.released_local_dofs(), vec![4, 5, 6, 9, 10, 11]);
        assert_eq!(
            f.released_dof_names(),
            vec!["i.ry", "i.rz", "j.ux", "j.rx", "j.ry", "j.rz"]
        );
    }

    /// 两端同时释放同一平动分量 / 扭转 ⇒ 机构（INVALID_MODEL）；弯曲允许。
    #[test]
    fn forbidden_double_release_combinations_are_mechanisms() {
        for (bits, name) in [(0x01u32, "ux"), (0x02, "uy"), (0x04, "uz"), (0x08, "rx")] {
            let f = release_el(rel(bits), rel(bits));
            let err = f.check_release_mechanism().unwrap_err();
            assert_eq!(err.code(), "INVALID_MODEL", "0x{bits:X} 应拒绝");
            let msg = format!("{err}");
            assert!(msg.contains("机构"), "0x{bits:X} 消息应说明机构：{msg}");
            assert!(msg.contains(name), "0x{bits:X} 消息应含分量 {name}：{msg}");
            assert!(msg.contains("frame3d 1"), "消息应含单元号：{msg}");
            // 每次凝聚入口（tangent）也必须拒绝
            let c = ctx([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], vec![0.0; 12]);
            assert_eq!(f.tangent(&c).unwrap_err().code(), "INVALID_MODEL");
        }
        // 弯曲两端释放（标准铰接）允许
        for bits in [0x10u32, 0x20, 0x30] {
            release_el(rel(bits), rel(bits))
                .check_release_mechanism()
                .unwrap_or_else(|e| panic!("两端弯曲释放 0x{bits:X} 应允许：{e}"));
        }
    }

    /// 单端释放的凝聚刚度对**闭式解**（EB 纯弯/轴/扭子块）。
    #[test]
    fn single_end_release_matches_closed_form_condensation() {
        let l = 4.0;
        let f0 = vec![0.0; 12];
        let eiz = 200e9 * 3.6e-4; // EIz
        let eiy = 200e9 * 6.4e-4; // EIy
        let ea = 200e9 * 0.12;
        let gj = 200e9 / (2.0 * 1.3) * 1e-3;

        // 1) 释放 i 端 shear_y（局部 1）：[rz1, v2, rz2] = (EIz/L)[[1,0,-1],[0,0,0],[-1,0,1]]
        let e = release_el(rel(0x02), rel(0));
        let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
        let (p1, p2, p3) = (
            position_of(&kept, 5),
            position_of(&kept, 7),
            position_of(&kept, 11),
        );
        let scale = eiz / l;
        assert!((kc[p1 * kept.len() + p1] - scale).abs() < 1e-9 * scale);
        assert!((kc[p1 * kept.len() + p2]).abs() < 1e-9 * scale);
        assert!((kc[p1 * kept.len() + p3] + scale).abs() < 1e-9 * scale);
        assert!((kc[p2 * kept.len() + p2]).abs() < 1e-9 * scale);
        assert!((kc[p3 * kept.len() + p3] - scale).abs() < 1e-9 * scale);

        // 2) 释放 i 端 shear_z（局部 2）：[ry1, w2, ry2] = (EIy/L)[[1,0,-1],[0,0,0],[-1,0,1]]
        let e = release_el(rel(0x04), rel(0));
        let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
        let (p1, p2, p3) = (
            position_of(&kept, 4),
            position_of(&kept, 8),
            position_of(&kept, 10),
        );
        let scale = eiy / l;
        assert!((kc[p1 * kept.len() + p1] - scale).abs() < 1e-9 * scale);
        assert!((kc[p1 * kept.len() + p3] + scale).abs() < 1e-9 * scale);
        assert!((kc[p2 * kept.len() + p2]).abs() < 1e-9 * scale);
        assert!((kc[p3 * kept.len() + p3] - scale).abs() < 1e-9 * scale);

        // 3) 释放 i 端 bend_z（局部 5）：propped cantilever 闭式 3EI/L³ 模式
        let e = release_el(rel(0x20), rel(0));
        let (kc, _, kept) = condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
        let (p1, p2, p3) = (
            position_of(&kept, 1),
            position_of(&kept, 7),
            position_of(&kept, 11),
        );
        // K_c[v1,v2,θ2] = (EIz/L³)·[[3,−3,3L],[−3,3,−3L],[3L,−3L,3L²]]
        let scale = eiz / (l * l * l);
        let expect = [
            [3.0, -3.0, 3.0 * l],
            [-3.0, 3.0, -3.0 * l],
            [3.0 * l, -3.0 * l, 3.0 * l * l],
        ];
        for (a, ia) in [p1, p2, p3].iter().enumerate() {
            for (b, ib) in [p1, p2, p3].iter().enumerate() {
                let want = scale * expect[a][b];
                let got = kc[ia * kept.len() + ib];
                assert!(
                    (got - want).abs() < 1e-9 * scale * (1.0 + l * l),
                    "释放 rz1 的 K_c[{ia}][{ib}] = {got}，期望 {want}"
                );
            }
        }

        // 4) 单端轴向/扭转释放：保留端对应刚度归零（另一端已无传递路径）
        for (bits, kept_dof, ref_scale) in [(0x01u32, 6usize, ea / l), (0x08, 9, gj / l)] {
            let e = release_el(rel(bits), rel(0));
            let (kc, _, kept) =
                condense(&e.local_stiffness(l), &f0, &e.released_local_dofs()).unwrap();
            let p = position_of(&kept, kept_dof);
            assert!(
                kc[p * kept.len() + p].abs() < 1e-9 * ref_scale,
                "0x{bits:X} 释放后保留端刚度应为 0，实际 {}",
                kc[p * kept.len() + p]
            );
        }
    }

    /// 两端弯曲释放（标准铰）：横向刚度为零、端弯矩为零；单端释放的
    /// 端力分量恒为 0（12 个开关逐一遍历）。
    #[test]
    fn released_end_force_components_are_zero() {
        let l = 4.0;
        // 任意非零节点位移（含刚体分量），逐个单端释放检查释放分量为 0
        let u = vec![
            1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4, //
            -1e-3, 2e-3, -3e-3, -1e-4, 2e-4, -3e-4,
        ];
        for end in 0..2usize {
            for bit in 0..6usize {
                let masks = if end == 0 {
                    [1u32 << bit, 0u32]
                } else {
                    [0u32, 1u32 << bit]
                };
                let e = release_el(rel(masks[0]), rel(masks[1]));
                let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.clone());
                let (_k, f_int) = e.tangent(&c).unwrap();
                let local = e.local_end_forces(&c, &f_int).unwrap();
                let dof = end * 6 + bit;
                let force_scale = f_int.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1.0);
                assert!(
                    local[dof].abs() < 1e-9 * force_scale,
                    "end {end} bit {bit}（局部 {dof}）端力应为 0，实际 {}",
                    local[dof]
                );
            }
        }
    }

    /// `local_end_displacements` 的 `u_b` 回代与凝聚严格配套：
    /// 用回代后的完整局部位移乘**凝聚前**刚度，非释放分量与 `local_end_forces`
    /// 一致，释放分量为 0（`K_bb·u_b + K_ba·u_a − f_b = 0`）。
    #[test]
    fn end_displacements_back_substitution_is_consistent() {
        let l = 4.0;
        let u = vec![
            1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4, -1e-3, 2e-3, -3e-3, -1e-4, 2e-4, -3e-4,
        ];
        let cases = [
            (0x20u32, 0u32),
            (0x10, 0),
            (0x02, 0),
            (0, 0x30),
            (0, 0x01),
            (0x04, 0x08),
        ];
        for (r1, r2) in cases {
            let e = release_el(rel(r1), rel(r2));
            let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u.clone());
            let (_k, f_int) = e.tangent(&c).unwrap();
            let local_forces = e.local_end_forces(&c, &f_int).unwrap();
            let ed = e.local_end_displacements(&c).unwrap();
            assert_eq!(ed.len(), 12);
            // 轴上单元 T = I：局部位移就是节点全局位移（释放端替换为 u_b）
            let mut u_local = u.clone();
            let released = e.released_local_dofs();
            for &d in &released {
                u_local[d] = ed[d];
                assert!(
                    ed[d].is_finite(),
                    "释放端 {d} 的 u_b 应有限（r1=0x{r1:X}, r2=0x{r2:X}）"
                );
            }
            // 完全局部刚度（凝聚前）乘回代位移 == 物理端力
            let k_full = e.local_stiffness(l);
            let mut f_phys = [0.0f64; 12];
            for (i, fi) in f_phys.iter_mut().enumerate() {
                for (j, uj) in u_local.iter().enumerate() {
                    *fi += k_full[i * 12 + j] * uj;
                }
            }
            let force_scale = f_phys.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
            for &d in &released {
                assert!(
                    f_phys[d].abs() < 1e-9 * force_scale,
                    "回代后释放端 {d} 的端力应为 0，实际 {}",
                    f_phys[d]
                );
            }
            for i in 0..12 {
                if released.contains(&i) {
                    continue;
                }
                assert!(
                    (f_phys[i] - local_forces[i]).abs() < 1e-8 * force_scale,
                    "非释放端力[{i}] 不一致：回代 {} vs 凝聚 {}",
                    f_phys[i],
                    local_forces[i]
                );
            }
        }
    }

    /// 释放组合本身让 `K_bb` 奇异时：错误带上单元号、释放组合与建议，
    /// 不是 `solve_dense` 的泛化消息。
    #[test]
    fn singular_kbb_is_wrapped_with_actionable_message() {
        let e = release_el(rel(0x02), rel(0));
        let zero_k = vec![0.0; 144];
        let zero_f = vec![0.0; 12];
        let err = e.condense_local(&zero_k, &zero_f).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL");
        let msg = format!("{err}");
        assert!(msg.contains("frame3d 1"), "{msg}");
        assert!(msg.contains("i.uy"), "应列出释放组合：{msg}");
        assert!(msg.contains("K_bb"), "应说明 K_bb 奇异：{msg}");
        assert!(msg.contains("请调整释放组合"), "应给可操作建议：{msg}");
    }
}
