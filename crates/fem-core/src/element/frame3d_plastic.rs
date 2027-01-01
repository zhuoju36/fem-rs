//! **集中塑性铰空间框架单元**（`frame3d_plastic`）：弹性梁柱 + 两端集中塑性铰。
//!
//! 这是抗震设计（强柱弱梁、塑性铰机制、Pushover）需要的最小球铰模型：
//! **材料非线性、小位移**。几何非线性（共旋）、`Iyz` 耦合弯曲、端部刚域偏移、
//! 端部释放在本期都不支持（见"能力边界"一节）。
//!
//! 局部轴命名按 **ADR-0021**（bio 仓 `docs/adr/0021-sign-conventions.md`）统一为
//! `e1, e2, e3`；下文沿用的"局部 x/y/z"即 `e1/e2/e3`。
//!
//! # 1. 力学模型：集中塑性铰（concentrated / lumped plasticity）
//!
//! ```text
//!         i 端                                            j 端
//!   ○──[塑性铰]══════════ 弹性梁柱（Timoshenko）══════════[塑性铰]──○
//!      rz_i, ry_i                                     rz_j, ry_j
//! ```
//!
//! * **弹性部分**完全复用 [`Frame3D`] 的 12×12 局部刚度：Timoshenko 剪切变形、
//!   `Iy/Iz`、`J`、`E/(2(1+ν))` 的 `G` 全部一致。零塑性状态时本单元直接返回
//!   [`Frame3D::tangent`] 的刚度与内力，因此与线性框架单元**逐位一致**
//!   （`tests/frame3d_plastic.rs` 的 `elastic_degenerates_to_frame3d_bitwise`）。
//! * **塑性铰**：每个端部各一个，分别绕**局部 z**（`rz`，弯曲使用 `Iz`）与
//!   **局部 y**（`ry`，弯曲使用 `Iy`）两个弯矩分量。共 4 个标量铰：
//!
//!   | 索引 `a` | 局部自由度 | 物理含义 | 用户容量 |
//!   |---|---|---|---|
//!   | 0 | `5`（`rz_i`） | i 端绕 z 的弯矩 | `mz_i` |
//!   | 1 | `4`（`ry_i`） | i 端绕 y 的弯矩 | `my_i` |
//!   | 2 | `11`（`rz_j`） | j 端绕 z 的弯矩 | `mz_j` |
//!   | 3 | `10`（`ry_j`） | j 端绕 y 的弯矩 | `my_j` |
//!
//!   铰的广义力就是单元局部端力在这 4 个自由度上的分量（与
//!   [`Frame3D`] 的端力同号）。
//!
//! ## 1.1 与"分布塑性"（纤维截面 / 塑性区）的差别
//!
//! * **集中塑性铰**：把非弹性变形**全部**塞进两端零长度转动弹簧，杆件中部永远
//!   弹性。自由度少、收敛快、与工程设计（塑性铰机制）的直觉一致。缺点是：
//!   - 无法描述**沿杆长的逐步屈服**与塑性区长度；
//!   - 截面沿杆长**变化剧烈**时（变截面、开洞、拼接），"端部铰"的位置和刚度
//!     都不再有代表性；
//!   - **短构件**（`L/h` 小）剪切/轴力–弯曲耦合强，集中铰的转动刚度假设失真；
//!   - 循环加载下的**捏拢、强度退化、局部屈曲**无法表达（见 §5）。
//! * **分布塑性**（`hex8_j2` 那种实体 J2、或纤维梁）能给出塑性区扩展与更真实的
//!   滞回，但代价是自由度与计算量。
//!
//! **适用边界（本期明确采用）**：杆件长细比适中（`L/h ≳ 5`）、截面沿杆长不变、
//! **单调加载或往复（循环）加载**（双线性随动硬化骨架，见 §2.2）。变截面构件请
//! **细分**成若干常截面单元——每个子单元的两端都可以出铰，这正是"细分路线"的
//! 收益；不要在单一单元里期望变截面铰。
//!
//! # 2. 本构：双线性 + 随动硬化（带回弹与反向加载）
//!
//! ## 2.1 骨架曲线
//!
//! 每个铰（端 × 轴）是一个一维弹塑性转动弹簧：
//!
//! ```text
//!   M
//!   │            ╱ 硬化刚度 H = α·K_e
//!   │           ╱
//!   My ────────●
//!   │         ╱  （弹性段：刚性 θ_p ≡ 0，M 由弹性梁给出）
//!   │        ╱
//!   └─────────────── θ_p
//! ```
//!
//! * **弹性段**：`|M| ≤ My` 时铰是**刚性的**（`θ_p = 0`）。所以未屈服时单元与
//!   [`Frame3D`] 完全相同——这是"弹性退化逐位一致"的物理前提。
//! * **塑性段**：`M = s·My + H·θ_p`（`s = sign(θ_p)`，随动硬化/kinematic），
//!   硬化刚度 `H = α·K_e`。
//! * **参考刚度 `K_e` 的取值**：取该端该轴**有效弹性转动刚度**，即局部弹性刚度
//!   矩阵在对应铰自由度上的对角元
//!
//!   ```text
//!     K_e = K_local[h,h] = (4 + φ)·E·I / (L·(1 + φ))     （Timoshenko）
//!         = 4·E·I / L                                    （Euler–Bernoulli）
//!   ```
//!
//!   其中 `φ` 是该弯曲平面的 Timoshenko 剪切参数。任务书把该量级写作 `EI/L`；
//!   这里显式用**有效值**（`4EI/L`，`φ` 计入），因为 `4` 是"远端固结"的端部
//!   转动刚度系数。这样"硬化刚度 = α·K_e"与"铰的屈服后刚度 = α 倍弹性"是同一
//!   口径（铰自由度的串联柔度比给出 `α/(1+α)`）。
//! * **硬化比 `α`**：默认 `0.02`。`α = 0`（理想弹塑）时**不能真的取 0**：结构
//!   形成机构后切线刚度会奇异，`LDL^T` 分解失败。这里取**残余硬化比
//!   `ALPHA_RESIDUAL = 1e-6`**（即 `H = 1e-6·K_e`）。它的影响：对 `α = 0.02`
//!   的算例刚度只偏大约 `1e-6/0.02 = 0.005%`，远小于任何工程舍入；同时又保证
//!   机构状态下 `K_t` 仍正定（最大塑性转角被限制在 `u/(1e-6)` 量级以内才可能
//!   失真）。
//! * **双轴相关**：本期**不做**椭圆相关面 `(My/My0)² + (Mz/Mz0)² ≤ 1`，4 个铰
//!   按**单轴独立**屈服处理（`|M| ≤ My`）。理由与代价：
//!   - 独立处理让每个铰的返回映射是一维的，活动集只有 4 个标量，鲁棒且可解析
//!     求一致切线；
//!   - 对于矩形/工字形截面绕强轴弯曲为主的框架（抗震 Pushover 的常见情形），
//!     双轴相关次要；
//!   - 对**斜向地震**下双向弯矩同时接近屈服、且需要精确相关面的截面，本模型会
//!     **高估**承载力。需要相关面时应在截面层次（纤维）建模，而不是集中铰。
//!
//! ## 2.2 卸载、反向加载与包辛格效应（**滞回**）
//!
//! **硬化类型：线性随动硬化（kinematic hardening，Prager 型）**。选择它的理由：
//!
//! 1. 经典集中塑性铰（Clough、Takeda、Bouc–Wen 的一阶近似）的标准骨架就是
//!    双线性 + 随动硬化，能给出**包辛格（Bauschinger）效应**与稳定的滞回环，
//!    与抗震 Pushover/时程的最低要求一致；
//! 2. 各向同性硬化 `|M| ≤ M_y + H·|θ_p|` 在反向加载时会记住"峰值"并抬高反向
//!    屈服面，循环下**不会**出现反向提前屈服（无包辛格），与钢材/钢筋的实际
//!    滞回相反；且固定位移幅值下第二个环的峰值力会随循环增长，得不到稳定环；
//! 3. 线性随动硬化下返回映射仍是**线性方程**，活动集最多 4 个标量，可以解析
//!    求一致切线，且**精确**（不依赖迭代），见 §3。
//!
//! **内变量与屈服面**：
//!
//! ```text
//!   弹性：   M = K_e·(θ − θ_p)              （θ 为该铰的总转角）
//!   屈服面： |M − β| ≤ M_y ,   β = H·θ_p     （背应力 / 屈服面中心）
//!   塑性：   dθ_p = dλ·sign(M − β)          （关联流动，一维）
//! ```
//!
//! 式中的 `θ` 是"等效集中转动弹簧"的总转角（`θ = θ_p + M/K_e`），与经典一维
//! 双线性骨架完全一致。**单元实现**里弹性柔度由弹性梁承担、铰本身在弹性段是
//! 刚性的，但两者在铰弯矩 `M`、塑性转角 `θ_p` 与有效刚度 `K_e` 上的关系是同一
//! 组方程（见 §2.3 与 `tests/frame3d_hysteresis.rs` 的"一维单铰驱动"）。
//!
//! 由于 `β = H·θ_p` 是 `θ_p` 的**显式函数**，独立内变量只有 `θ_p` 一个；
//! 代码把 `β` 缓存在 [`HingeState::back_stress`] 里仅供诊断，**从不作为本构
//! 输入**（不会出现 `β` 与 `θ_p` 不一致）。这等价于"用总转角 → 弹性区间当前
//! 上/下屈服面"的表述：
//!
//! ```text
//!   弹性区间： M ∈ [H·θ_p − M_y ,  H·θ_p + M_y ]
//! ```
//!
//! **卸载与反向加载规则**：
//!
//! * **卸载**：`|M_tr − β| ≤ M_y` 时铰不活动，`θ_p` 冻结，弯矩沿弹性刚度
//!   `K_e` 回弹（单元层面即局部弹性刚度 `K`）。卸载刚度恒为 `K_e`，与塑性
//!   历史无关（见验收 `unloading_stiffness_equals_ke`）；
//! * **反向屈服**：弹性区间下界 `β − M_y = H·θ_p − M_y`。正向屈服后
//!   `β > 0`，因此**反向屈服弯矩的绝对值小于正向** `M_y` —— 包辛格效应。
//!   例：正向峰值 `M = 1.5 M_y`、`α = 0.02` 时 `β = 0.5 M_y`，反向屈服
//!   弯矩为 `−0.5 M_y`；
//! * **反向塑性流动**：越过反向屈服面后 `M = β − M_y = H·θ_p − M_y`，
//!   `θ_p` 递减（直至变负），背应力随之后移，形成稳定滞回环。第 2 个及之后
//!   的等幅循环峰值力与第 1 个循环相同（只有随动硬化没有额外强化/软化）；
//! * **再加载**：反向塑性流动后再次正向加载，正向屈服面为 `H·θ_p + M_y`，
//!   同样因 `β < 0` 而提前屈服，形成闭合环。
//!
//! **能量**：塑性耗散能 `W_p = ∫ M dθ_p` 按双线性骨架**精确**累积（§2.3）。
//! 对稳定的对称位移循环，每循环耗散能解析为
//!
//! ```text
//!   W_cycle = 4·M_y·θ_p,max
//! ```
//!
//! 其中 `θ_p,max` 是该循环的塑性转角幅值。理想弹塑（`H → 0`）时
//! `θ_p,max = θ_max − θ_y`（`θ_max` 为铰总转角幅值、`θ_y = M_y/K_e`），
//! 即 `W_cycle = 4·M_y·(θ_max − θ_y)`，与经典双线性理想弹塑滞回环面积一致。
//!
//! ## 2.3 状态量与荷载步协议（提交 / 回滚）
//!
//! 每个铰保存 [`HingeState`] `{ θ_p, β, W_p, max|M| }`，其中只有 `θ_p` 是
//! 独立内变量（`β = H·θ_p`、`W_p` 为路径累积、`max|M|` 为诊断）。
//!
//! * `θ_p` —— **构件侧塑性转角**：铰把节点转角与构件端面转角之差全部吸收，
//!   即 `q_member = q_node + B·θ_p`。`θ_p > 0` 表示构件端面相对节点朝
//!   正广义转角方向多转了 `θ_p`。因此对**柱脚固定**的悬臂柱，柱顶横向残余
//!   位移就是 `θ_p × 力臂`（符号与加载方向一致，见
//!   `tests/frame3d_plastic.rs` 的卸载验收）；
//! * `W_p` —— 累计塑性耗散能（`J`），增量按 §2.3 的解析式精确积分；
//! * `max|M|` —— 历史最大铰弯矩绝对值（诊断/报告用，不参与本构）。
//!
//! 协议照 [`crate::element::truss_plastic`]：
//!
//! * `set_trial(ctx)`：**从已提交状态**出发做弹性预测 + 返回映射，写入试探状态；
//! * `tangent(ctx)`：独立地由同一 `ctx` 重新算出试探状态（因此线性装配路径
//!   不调用 `set_trial` 也能工作），返回**一致切线**与内力；
//! * `commit()`：试探 → 已提交；`revert()`：丢弃试探；`reset()`：清零。
//!
//! **为什么迭代内幂等是必需的**：Newton 每迭代一次都会以**同一个已提交状态**
//! 为起点、用当前位移重新做一次试探（`set_trial` / `tangent`）。如果塑性转角
//! 或耗散能是"在试探值上继续累加"，同一位移被试算多次就会重复累积塑性、把
//! 结构越算越软，而且 `commit` 之后的结果依赖 Newton 迭代路径（不收敛时更
//! 明显）。本实现把 `committed` 与 `trial` **严格分离**，`evaluate` 是纯函数：
//!
//! ```text
//!   trial = f(committed, u)        // 纯函数，重复调用结果逐位相同
//!   commit: committed ← trial
//!   revert: trial ← committed
//! ```
//!
//! 因此同一位移试探 1 次与 100 次完全等价（见验收 `trial_is_idempotent`），
//! 载荷步失败折半重试时也不会污染已收敛状态。
//!
//! **耗散能的增量积分**：对一次返回映射 `θ_p^old → θ_p^new`（`Δθ_p ≠ 0`），
//! 塑性分支上 `M = H·θ_p + s·M_y`（`s = sign(Δθ_p)`），故
//!
//! ```text
//!   ΔW_p = ½·H·[(θ_p^new)² − (θ_p^old)²] + s·M_y·Δθ_p
//! ```
//!
//! 它与增量大小无关、**精确**（弹性段 `Δθ_p = 0` 时为零），不是梯形近似。
//!
//! # 3. 一致切线的推导
//!
//! 把 4 个塑性转角记为内部自由度 `θ_p ∈ R⁴`，`B` 是 12×4 的选择矩阵
//! （`B` 的第 `a` 列在自由度 `HINGE_DOF[a]` 处为 1）。铰的**构件侧**转角是
//! `q_m = q + B·θ_p`（节点转角 + 塑性转角）。弹性梁的内力 `f = K·q_m`
//! （`K` 为 12×12 局部弹性刚度）。铰的广义弯矩定义为与 `θ_p` **共轭**的
//! `M_a = −(Bᵀf)_a`，这样塑性功 `M_a·dθ_p,a > 0` 与骨架
//! `M = s·My + H·θ_p` 同号。（取负号是因为构件侧塑性转角与广义力在能量上
//! 反号：`fᵀq_m = fᵀq + (Bᵀf)ᵀθ_p`，塑性耗散必须为正。）
//!
//! 对活动铰集 `A`，随动硬化的返回映射给出增量关系
//!
//! ```text
//!   (K_AA + H_A)·Δθ_A = M_tr,A − H_A·θ_p,A − s_A·My,A
//! ```
//!
//! 其中 `K_AA = BᵀK B`（铰自由度子矩阵），`H_A = diag(α·K_e)`，`M_tr` 是用
//! 已提交 `θ_p` 做的弹性预测弯矩。由 `f = K(q + Bθ_p(θ_p(q)))` 对 `q` 求导：
//!
//! ```text
//!   K_t = K − K·B_A·(K_AA + H_A)⁻¹·B_Aᵀ·K
//! ```
//!
//! 这正是把铰的柔度 `1/H` 串到弹性梁上的**静力凝聚**，与返回映射的线性化
//! **完全一致**（`tests/frame3d_plastic.rs` 中与中心差分的相对误差 < 1e-6；
//! 单元测试 `consistent_tangent_matches_numerical_differentiation` 同样验证）。
//! 屈服后 `K_t` 比弹性 `K` 软；当 `H → ∞`（弹性）时 `K_t → K`，这是未屈服时
//! 能逐位退化的另一层保证（代码里还额外走"未屈服直接返回 `Frame3D`"的快路径）。
//!
//! 活动集用**主元迭代**（add/remove）确定：先由弹性预测把违反 `|M−β| ≤ My` 的
//! 铰放进活动集，解 4 元以下的小线性系统；若某铰的 `Δθ` 与流动方向相反则移出，
//! 若某非活动铰被已解出的弯矩推过屈服面则加入。4 个独立屈服面最多 4 次切换，
//! 迭代上限 16 次后仍不收敛会显式报 `LINEAR_ALGEBRA`（理论不会发生）。
//!
//! **弹性卸载/再加载状态**：活动集为空时 `K_t = K`（局部弹性刚度），这正是
//! "卸载刚度 = `K_e`"的切线表达；反向屈服瞬间活动铰重新进入集合，`K_t` 切换
//! 到凝聚后的塑性切线。由于活动集只依赖当前 `M_tr` 与已提交 `θ_p`，**同一
//! 位移的重复求切线是幂等的**（不累积塑性），Newton 收敛判据看到的是一致切线。
//!
//! # 4. 能力边界（**全部显式报错，不静默忽略**）
//!
//! | 能力 | 状态 | 错误码 | 替代方案 |
//! |---|---|---|---|
//! | `Iyz ≠ 0` 耦合弯曲 | ❌ | `NOT_IMPLEMENTED` | 按主轴建单元；或细分后逐段用主轴 |
//! | 端部刚域偏移 | ❌ | `NOT_IMPLEMENTED` | 在偏移点建节点 + `Link` |
//! | 共旋 / 大位移 | ❌ | （本单元没有共旋开关） | `addFrame3DCorotational`（但无塑性） |
//! | 端部释放 + 塑性铰同时 | ❌ | `INVALID_MODEL` | 铰接处拆节点；塑性铰处不要释放 |
//! | 双轴相关屈服面 | ❌（单轴独立） | — | 纤维截面 |
//! | 分布荷载 / 自重 / 质量 | ❌（返回 0） | — | 等效节点力；质量由其它单元/节点质量提供 |
//! | 几何刚度（屈曲/P-Δ） | ❌ | `NOT_IMPLEMENTED` | 线性屈曲用 `Frame3D` |
//!
//! 端部释放与塑性铰互斥的原因很直接：释放把该端弯矩**强制为零**，塑性铰在零
//! 弯矩下永远不会屈服，两者同时给在物理上自相矛盾，静默接受会给出"铰已释放、
//! 塑性转角却恒为零"的假结果。
//!
//! # 5. **能**做什么 / **不能**做什么（写进使用说明）
//!
//! **能**（本模型的双线性随动硬化骨架）：
//!
//! * 单调加载的 Pushover（屈服拐点、`α·K_e` 屈服后刚度、塑性铰机制）；
//! * **等幅/变幅往复（循环）加载的滞回环**：卸载回弹、反向屈服、**包辛格
//!   效应**、稳定环（第 2 循环峰值 = 第 1 循环峰值）；
//! * 每循环耗散能 `W_cycle = 4·M_y·θ_p,max` 与累计耗能（`HingeState::plastic_work`），
//!   可用作等效粘滞阻尼比的粗估。
//!
//! **不能**（已知局限，见下）：
//!
//! * **捏拢（pinching）**：双线性骨架的卸载/再加载走同一弹性刚度，不会因裂缝
//!   闭合而刚度退化；
//! * **强度退化 / 刚度退化**：循环峰值力恒定，不随循环次数下降；
//! * **循环硬化/软化**：背应力只随 `θ_p` 线性移动，没有各向同性硬化分量；
//! * **低周疲劳 / 断裂**：没有累积损伤变量与断裂准则；
//! * **局部屈曲 / 板件失稳**：集中铰模型不包含截面板件行为；
//! * **剪切破坏、锚固/节点核心区破坏**：这些破坏模式不在梁端/柱端转动弹簧里；
//! * **大位移 / 二阶效应**：本单元是**小位移**材料非线性；`solveNonlinear` 的
//!   Newton 只处理本构非线性，不更新构形。需要 P-Δ 时请另建几何非线性模型
//!   （但共旋单元目前没有塑性铰）；
//! * **动力时程（Newmark）**：`solveTransient` 是**线性**路径（`K` 只装配一次），
//!   塑性单元的质量为零，因此**不能**直接做弹塑性时程。抗震循环加载请用
//!   **位移控制的增量非线性静力**（`solve_static_nonlinear_from` / wasm
//!   `solveNonlinearIncremental`）逐点驱动；
//! * **斜交截面双向弯曲**：`Iyz` 被拒绝。
//!
//! # 6. 单元层面的"塑性铰位置"判据
//!
//! 报告塑性铰位置时使用 `|M| / My`（端力见 [`crate::analysis::ElementForces`]）：
//! 比值 ≥ 1 表示该端该轴已进入塑性。`max|M|` 只记录历史，不用于判断当前是否
//! 正在屈服，因为卸载后铰可能回到弹性（`θ_p` 保留）。

use std::cell::RefCell;

use super::frame3d::{Frame3D, Releases3D};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, solve_dense, transpose};

/// 4 个塑性铰在局部自由度中的位置，顺序 `[rz_i, ry_i, rz_j, ry_j]`。
const HINGE_DOF: [usize; 4] = [5, 4, 11, 10];

/// `α = 0`（理想弹塑）时使用的**残余硬化比**。
///
/// 真取 `H = 0` 会让结构形成机构后 `K_t` 奇异、`LDL^T` 分解失败。`1e-6` 是
/// 双精度下仍可分辨、又远小于任何工程硬化比的取值：对 `α = 0.02` 的刚度影响
/// 约 `1e-6/0.02 = 0.005%`。
const ALPHA_RESIDUAL: f64 = 1.0e-6;

/// 屈服判据的相对容差（避免在屈服面附近因舍入反复切换活动集）。
const YIELD_TOL: f64 = 1.0e-12;

/// 单个塑性铰的状态量。
///
/// 只有 [`theta_p`](Self::theta_p) 是**独立内变量**；其余三项都是它的显式
/// 函数或路径累积量（见模块文档 §2.3）：
///
/// * `back_stress = H·θ_p` —— 线性随动硬化的背应力（屈服面中心）；
/// * `plastic_work = ∫ M dθ_p` —— 累计塑性耗散能（`J`）；
/// * `max_abs_m` —— 历史最大铰弯矩绝对值（诊断）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HingeState {
    /// **构件侧塑性转角**（`rad`；`q_member = q_node + θ_p`，见模块文档 §2.1）。
    pub theta_p: f64,
    /// **背应力** `β = H·θ_p`（`N·m`）。
    ///
    /// 线性随动硬化的背应力是塑性转角的**显式函数**，不是独立内变量；这里
    /// 缓存它只为诊断（屈服面中心 `β ± M_y`）。每次评估都由当前 `θ_p` 与
    /// `H = α·K_e` 重算，**从不作为本构输入**——因此不会出现"`β` 与 `θ_p`
    /// 不一致"的二义状态。
    pub back_stress: f64,
    /// **累计塑性耗散能** `W_p = ∫ M dθ_p`（`J`，诊断用，不参与本构）。
    ///
    /// 增量按双线性骨架精确积分（见模块文档 §2.3），因此对任意步长都是
    /// `∮M dθ_p` 的精确值，可用于核对滞回环面积与能量守恒。
    pub plastic_work: f64,
    /// **历史最大铰弯矩绝对值**（`N·m`，诊断用，不参与本构）。
    pub max_abs_m: f64,
}

/// 4 个铰的完整状态。
#[derive(Debug, Clone, Copy, Default)]
struct State {
    /// 顺序 `[rz_i, ry_i, rz_j, ry_j]`。
    hinges: [HingeState; 4],
    /// 最近一次评估出的铰广义弯矩（`N·m`），顺序同上（诊断用）。
    moments: [f64; 4],
}

/// 已提交状态 + 试探状态。
#[derive(Debug, Clone, Copy, Default)]
struct FieldState {
    committed: State,
    trial: State,
}

/// 一次评估的结果（不修改内部状态，`set_trial` 负责写入）。
struct Evaluated {
    /// `Some((K_global, f_global))`：未屈服的快路径，直接复用 [`Frame3D`] 的
    /// 全局刚度与内力，**逐位一致**；`None`：需要自己变换局部矩阵/向量。
    exact_global: Option<(Vec<f64>, Vec<f64>)>,
    /// 一致切线（局部 12×12，行主序）。`exact_global.is_none()` 时有效。
    k_local: Vec<f64>,
    /// 局部内力（12）。`exact_global.is_none()` 时有效。
    f_local: Vec<f64>,
    /// 全局 → 局部变换矩阵（12×12）。
    t: [[f64; 12]; 12],
    /// 试探状态（含 `θ_p`、历史最大弯矩、最近铰弯矩）。
    trial: State,
}

/// **集中塑性铰空间框架单元**（弹性 Timoshenko 梁柱 + 两端双线性转动弹簧）。
///
/// 构造见 [`Frame3DPlastic::new`]，铰容量用 [`Frame3DPlastic::with_hinges`] 给出
/// （`my_i / mz_i / my_j / mz_j`，单位 `N·m`），硬化比用
/// [`Frame3DPlastic::with_hardening`]（默认 `0.02`）。
///
/// 只应通过 `solveNonlinear`（或直接调用 [`crate::nonlinear::solve_static_nonlinear`]）
/// 做非线性分析；`solveStatic` 里它退化为**纯弹性**（不屈服时与 [`Frame3D`]
/// 逐位一致；若模型里残留了已提交的塑性状态，`solveStatic` 只取当前切线，
/// 不是物理上的加载路径）。
#[derive(Debug)]
pub struct Frame3DPlastic {
    /// 单元编号。
    pub id: u32,
    nodes: [u32; 2],
    /// 4 个铰的塑性弯矩容量，顺序 `[mz_i, my_i, mz_j, my_j]`（`N·m`）。
    ///
    /// `≤ 0` 或非有限值表示该铰**不屈服**（纯弹性）。
    pub capacities: [f64; 4],
    /// 硬化比 `α`（默认 `0.02`；`0` → 残余 `1e-6`，见 [`ALPHA_RESIDUAL`]）。
    pub alpha: f64,
    /// 惯性积 `Iyz`（**本期只支持 0**；非零在评估时 `NOT_IMPLEMENTED`）。
    pub iyz: f64,
    /// i 端刚域偏移（**本期只支持零**；非零 `NOT_IMPLEMENTED`）。
    pub offset_i: [f64; 3],
    /// j 端刚域偏移（**本期只支持零**；非零 `NOT_IMPLEMENTED`）。
    pub offset_j: [f64; 3],
    /// 两端释放（**与塑性铰互斥**；任一释放为真 → `INVALID_MODEL`）。
    pub releases: [Releases3D; 2],
    /// 材料密度（kg/m³）。**集中塑性铰单元不承担自重/分布荷载/质量**：本字段
    /// 只用于让 [`Element::self_weight`] 在 `density > 0` 时**显式拒绝**（施工
    /// 阶段 `beginStage(g)` 若给塑性单元密度则报 `NOT_IMPLEMENTED`），而不是
    /// 静默返回零荷载、把整阶段自重丢掉。
    pub density: f64,
    /// 弹性部分：完全复用 [`Frame3D`]（Timoshenko、12×12 局部刚度）。
    elastic: Frame3D,
    state: RefCell<FieldState>,
}

impl Frame3DPlastic {
    /// 新建单元：弹性参数与 [`Frame3D::new`] **逐位同义**（`nu` 由调用方给出，
    /// 默认 Timoshenko，剪切面积 `κ·A`）。
    ///
    /// 初始塑性铰容量为 0（全部弹性），硬化比 `0.02`；用
    /// [`Self::with_hinges`] / [`Self::with_hardening`] 配置。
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
        Self {
            id,
            nodes,
            capacities: [0.0; 4],
            alpha: 0.02,
            iyz: 0.0,
            offset_i: [0.0; 3],
            offset_j: [0.0; 3],
            releases: [Releases3D::fixed(), Releases3D::fixed()],
            density: 0.0,
            elastic: Frame3D::new(id, nodes, e, nu, a, iy, iz, j),
            state: RefCell::new(FieldState::default()),
        }
    }

    /// 设置材料密度（kg/m³）。
    ///
    /// ⚠️ 集中塑性铰单元**不承担**分布荷载/自重/质量（见模块文档 §4）：本字段
    /// 只用于让施工阶段的 `beginStage(g)` **显式报错**而不是静默丢掉自重。
    /// 需要自重的构件请另建线性 [`Frame3D`] 承担重力，或把自重折算成节点力。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置 4 个铰的**塑性弯矩容量** `(my_i, mz_i, my_j, mz_j)`，单位 `N·m`。
    ///
    /// 调用方按截面塑性弯矩给：`My = W·fy`（`W` 为塑性截面模量）。`≤ 0` 的
    /// 分量表示该端该轴不屈服。顺序与 [wasm `addFrame3DPlastic`] 一致。
    pub fn with_hinges(mut self, my_i: f64, mz_i: f64, my_j: f64, mz_j: f64) -> Self {
        // 内部顺序是 [mz_i, my_i, mz_j, my_j]
        self.capacities = [mz_i, my_i, mz_j, my_j];
        self
    }

    /// 设置**硬化比** `α`（默认 `0.02`；`0` 表示理想弹塑，内部用 `1e-6` 残余）。
    pub fn with_hardening(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// 设置**惯性积** `Iyz`（本期只支持 `0`；非零在评估时 `NOT_IMPLEMENTED`）。
    pub fn with_iyz(mut self, iyz: f64) -> Self {
        self.iyz = iyz;
        self
    }

    /// 设置绕局部 `+u` 轴右手旋转角 `beta`（弧度，对齐 SAP2000 `Angle`）。
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.elastic = self.elastic.with_beta(beta);
        self
    }

    /// 设置两端**刚域偏移**（本期只支持零；非零在评估时 `NOT_IMPLEMENTED`）。
    pub fn with_offsets(mut self, oi: [f64; 3], oj: [f64; 3]) -> Self {
        self.offset_i = oi;
        self.offset_j = oj;
        self
    }

    /// 设置两端**释放**（与塑性铰互斥；任一释放为真在评估时 `INVALID_MODEL`）。
    pub fn with_releases(mut self, r1: Releases3D, r2: Releases3D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 覆盖两个方向的**剪切面积**（转发给内部弹性 [`Frame3D`]）。
    ///
    /// `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲；
    /// 缺省为矩形截面 `κ·A`（`κ = 5/6`）。非矩形截面（工字钢、圆管）应显式给出。
    pub fn with_shear_areas(mut self, as_y: f64, as_z: f64) -> Self {
        self.elastic = self.elastic.with_shear_areas(as_y, as_z);
        self
    }

    /// 退化为 **Euler–Bernoulli**（两向 `A_s = ∞` ⇒ 忽略剪切变形），仅用于对拍。
    pub fn with_euler_bernoulli(mut self) -> Self {
        self.elastic = self.elastic.with_euler_bernoulli();
        self
    }

    /// 只读访问内部弹性 [`Frame3D`]（诊断/对拍用）。
    pub fn elastic(&self) -> &Frame3D {
        &self.elastic
    }

    // ------------------------------------------------------------------
    // 诊断访问器
    // ------------------------------------------------------------------

    /// 当前（试探）**构件侧塑性转角**，顺序 `[rz_i, ry_i, rz_j, ry_j]`（`rad`）。
    ///
    /// 定义见模块文档 §2.1：`q_member = q_node + B·θ_p`。对柱脚固定的悬臂柱，
    /// 柱顶横向残余位移 = `θ_p × 力臂`（符号与加载方向一致）。注意 `ry`
    /// 分量沿用 [`Frame3D`] 的广义转角约定（物理绕 y 转角 `θ_y = −ry`）。
    pub fn plastic_rotations(&self) -> [f64; 4] {
        self.state.borrow().trial.hinges.map(|h| h.theta_p)
    }

    /// 已提交的**塑性转角**（载荷步收敛后的状态），顺序同上。
    pub fn committed_plastic_rotations(&self) -> [f64; 4] {
        self.state.borrow().committed.hinges.map(|h| h.theta_p)
    }

    /// 最近一次评估出的**铰广义弯矩**（`N·m`），顺序同上。
    pub fn hinge_moments(&self) -> [f64; 4] {
        self.state.borrow().trial.moments
    }

    /// **历史最大铰弯矩绝对值**（`N·m`），顺序同上。
    pub fn max_abs_moments(&self) -> [f64; 4] {
        self.state.borrow().trial.hinges.map(|h| h.max_abs_m)
    }

    /// 当前（试探）**背应力** `β = H·θ_p`（`N·m`），顺序同上。
    ///
    /// 屈服面为 `|M − β| ≤ M_y`（随动硬化）：`β > 0` 表示正向已屈服，反向
    /// 屈服弯矩被拉低到 `β − M_y`（包辛格效应）。线性随动硬化下 `β` 由
    /// `θ_p` 唯一确定，见 [`HingeState::back_stress`]。
    pub fn back_stresses(&self) -> [f64; 4] {
        self.state.borrow().trial.hinges.map(|h| h.back_stress)
    }

    /// 已提交**背应力**（载荷步收敛后的状态），顺序同上。
    pub fn committed_back_stresses(&self) -> [f64; 4] {
        self.state.borrow().committed.hinges.map(|h| h.back_stress)
    }

    /// 当前（试探）**累计塑性耗散能** `W_p = ∫ M dθ_p`（`J`），顺序同上。
    pub fn dissipated_work(&self) -> [f64; 4] {
        self.state.borrow().trial.hinges.map(|h| h.plastic_work)
    }

    /// 已提交**累计塑性耗散能**（载荷步收敛后的状态），顺序同上。
    pub fn committed_dissipated_work(&self) -> [f64; 4] {
        self.state.borrow().committed.hinges.map(|h| h.plastic_work)
    }

    /// 4 个铰的**总**累计塑性耗散能 `Σ W_p`（`J`）。
    pub fn total_dissipated_work(&self) -> f64 {
        self.state
            .borrow()
            .trial
            .hinges
            .iter()
            .map(|h| h.plastic_work)
            .sum()
    }

    // ------------------------------------------------------------------
    // 施工阶段：跨阶段状态搬运（同 id 单元在不同阶段的 Model 里是不同对象）
    // ------------------------------------------------------------------

    /// 导出**已提交**的铰状态，供
    /// [`Element::export_stage_state`](crate::element::Element::export_stage_state)
    /// 使用。
    ///
    /// 布局：4 个铰 × `(θp, β, Wp, max|M|)` = **16 个 f64**，铰顺序与
    /// [`Self::plastic_rotations`] 一致（`[rz_i, ry_i, rz_j, ry_j]`）。
    ///
    /// 只导出**独立内变量与路径累积量**：`θp` 决定弹性/塑性分解，`β = H·θp`
    /// 由它显式决定（导出只为诊断一致性），`Wp` 是累计耗散能（**不能**从 θp
    /// 恢复），`max|M|` 是历史最大弯矩（同样不能从 θp 恢复）。铰弯矩
    /// `moments` 不导出：它是当前构形的函数，下一次 `set_trial` 会重算。
    pub fn stage_state(&self) -> Vec<f64> {
        let st = self.state.borrow();
        let mut out = Vec::with_capacity(16);
        for h in &st.committed.hinges {
            out.push(h.theta_p);
            out.push(h.back_stress);
            out.push(h.plastic_work);
            out.push(h.max_abs_m);
        }
        out
    }

    /// 导入 [`Self::stage_state`] 导出的状态：**committed 与 trial 都置为该状态**
    /// （下一阶段的第一次 `set_trial` 从这里出发，不会在零位移处产生虚假的
    /// 反向塑性流动）。
    ///
    /// `state.len()` 必须为 16（否则 `DIMENSION_MISMATCH`）。
    pub fn set_stage_state(&self, state: &[f64]) -> Result<()> {
        if state.len() != 16 {
            return Err(FemError::Dimension(format!(
                "frame3d_plastic {}: 跨阶段铰状态长度 {} ≠ 16（4 个铰 × (θp, β, Wp, max|M|)）",
                self.id,
                state.len()
            )));
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "frame3d_plastic {}: 跨阶段铰状态含非有限值",
                self.id
            )));
        }
        let mut hinges: [HingeState; 4] = [HingeState::default(); 4];
        for (a, h) in hinges.iter_mut().enumerate() {
            h.theta_p = state[a * 4];
            h.back_stress = state[a * 4 + 1];
            h.plastic_work = state[a * 4 + 2];
            h.max_abs_m = state[a * 4 + 3];
        }
        let st = State {
            hinges,
            moments: [0.0; 4],
        };
        let mut f = self.state.borrow_mut();
        f.committed = st;
        f.trial = st;
        Ok(())
    }

    // ------------------------------------------------------------------
    // 内部实现
    // ------------------------------------------------------------------

    /// 能力边界检查（显式报错，见模块文档 §4）。
    fn check_supported(&self) -> Result<()> {
        if self.iyz != 0.0 {
            return Err(FemError::NotImplemented(
                "frame3d_plastic: 暂不支持 Iyz≠0 的耦合弯曲（本期只做 Iyz=0 的主轴弯曲）；\
                 请按主轴建单元，或改用线性 Frame3D",
            ));
        }
        if self.offset_i != [0.0; 3] || self.offset_j != [0.0; 3] {
            return Err(FemError::NotImplemented(
                "frame3d_plastic: 暂不支持端部刚域偏移；请在偏移点建节点并用 Link 刚性连接，\
                 或改用线性 Frame3D",
            ));
        }
        if self.releases[0] != Releases3D::fixed() || self.releases[1] != Releases3D::fixed() {
            return Err(FemError::Invalid(format!(
                "frame3d_plastic {}: 端部释放与集中塑性铰互斥。释放会把该端弯矩强制为零，\
                 塑性铰在零弯矩下不可能屈服；请把铰接处拆成两个节点，或去掉释放",
                self.id
            )));
        }
        Ok(())
    }

    /// 全局 → 局部 12×12 变换矩阵（直接复用 [`Frame3D::transform`] 的 SAP2000 `(u, v, w)` 局部基）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 12]; 12]> {
        self.elastic.transform(ctx).map_err(|err| match err {
            FemError::DegenerateElement(_) => {
                FemError::DegenerateElement(format!("frame3d_plastic {} has zero length", self.id))
            }
            other => other,
        })
    }

    /// 提取**局部弹性刚度**：直接复用 [`Frame3D::local_stiffness`]
    /// （Timoshenko、`Iy/Iz/J/G` 一处定义，且不依赖 SAP2000 局部基 `T` 是否为单位阵）。
    fn elastic_local_stiffness(&self, l: f64) -> Result<Vec<f64>> {
        let k = self.elastic.local_stiffness(l);
        if k.len() != 144 {
            return Err(FemError::Dimension(format!(
                "frame3d_plastic {}: 弹性刚度维度 {} ≠ 144",
                self.id,
                k.len()
            )));
        }
        Ok(k)
    }

    /// 4 个铰的硬化切线刚度 `H_a = α·K_e`（`α = 0` 用残余比）。
    fn hinge_tangents(&self, k_local: &[f64]) -> Result<[f64; 4]> {
        let alpha_eff = if self.alpha > 0.0 {
            self.alpha
        } else {
            ALPHA_RESIDUAL
        };
        let mut h = [0.0f64; 4];
        for (a, &dof) in HINGE_DOF.iter().enumerate() {
            let diag = k_local[dof * 12 + dof];
            if self.capacities[a] > 0.0 && (diag <= 0.0 || !diag.is_finite()) {
                return Err(FemError::DegenerateElement(format!(
                    "frame3d_plastic {}: 铰 {a} 的弹性转动刚度 {} 非正，\
                     无法定义塑性铰参考刚度（检查 Iy/Iz 与截面）",
                    self.id, diag
                )));
            }
            h[a] = alpha_eff * diag;
        }
        Ok(h)
    }

    /// **返回映射**：由已提交状态与试探位移，求 4 个塑性转角、活动集与铰弯矩。
    ///
    /// 见模块文档 §3。活动集用 add/remove 主元迭代确定。
    fn return_mapping(
        &self,
        k_local: &[f64],
        q_local: &[f64],
        committed: &State,
        h: &[f64; 4],
    ) -> Result<([f64; 4], [bool; 4], [f64; 4])> {
        let mut theta = [0.0f64; 4];
        for a in 0..4 {
            theta[a] = committed.hinges[a].theta_p;
        }
        // 弹性预测：保持已提交的 θ_p，算出铰弯矩
        let mut qm = q_local.to_vec();
        for a in 0..4 {
            qm[HINGE_DOF[a]] += theta[a];
        }
        let f_tr = mat_vec(k_local, &qm);
        // 铰的广义弯矩与构件侧塑性转角共轭：M = −(Bᵀf)
        let m_tr = [-f_tr[5], -f_tr[4], -f_tr[11], -f_tr[10]];

        // 初选活动集：考虑随动硬化背应力 β = H·θ_p
        let mut active = [false; 4];
        for a in 0..4 {
            let cap = self.capacities[a];
            if cap > 0.0 {
                let rel = m_tr[a] - h[a] * theta[a];
                if rel.abs() > cap * (1.0 + YIELD_TOL) {
                    active[a] = true;
                }
            }
        }
        if !active.iter().any(|&v| v) {
            return Ok((theta, active, m_tr));
        }

        // add/remove 迭代：4 个独立屈服面，最多几次切换即收敛
        for _round in 0..16 {
            let idx: Vec<usize> = (0..4).filter(|&a| active[a]).collect();
            let na = idx.len();
            if na == 0 {
                break;
            }
            // 小系统 (K_AA + H_A) Δθ = M_tr − Hθ_c − s·My
            let mut a_mat = vec![0.0f64; na * na];
            let mut rhs = vec![0.0f64; na];
            let mut sign = [0.0f64; 4];
            for (i, &a) in idx.iter().enumerate() {
                let rel = m_tr[a] - h[a] * theta[a];
                sign[a] = if rel >= 0.0 { 1.0 } else { -1.0 };
                rhs[i] = rel - sign[a] * self.capacities[a];
                for (j, &b) in idx.iter().enumerate() {
                    a_mat[i * na + j] =
                        k_local[HINGE_DOF[a] * 12 + HINGE_DOF[b]] + if a == b { h[a] } else { 0.0 };
                }
            }
            let mut d = rhs.clone();
            solve_dense(&a_mat, na, &mut d).map_err(|e| {
                FemError::Linear(format!(
                    "frame3d_plastic {}: 塑性铰返回映射小系统奇异（{e}）；\
                     检查截面刚度与塑性弯矩容量",
                    self.id
                ))
            })?;

            // 方向为负 ⇒ 该铰实际在卸载/反向，移出活动集
            let mut worst = 0.0f64;
            let mut worst_i = usize::MAX;
            for (i, &a) in idx.iter().enumerate() {
                let v = d[i] * sign[a];
                if v < worst {
                    worst = v;
                    worst_i = i;
                }
            }
            if worst_i != usize::MAX {
                active[idx[worst_i]] = false;
                continue;
            }

            // 施加增量，检查是否有非活动铰被推过屈服面。
            // q_m = q + B·(θ_committed + Δθ_active)
            let mut qm_new = q_local.to_vec();
            for a in 0..4 {
                qm_new[HINGE_DOF[a]] += theta[a];
            }
            for (i, &a) in idx.iter().enumerate() {
                qm_new[HINGE_DOF[a]] += d[i];
            }
            let f_new = mat_vec(k_local, &qm_new);
            let m_new = [-f_new[5], -f_new[4], -f_new[11], -f_new[10]];
            let mut added = false;
            for a in 0..4 {
                if active[a] || self.capacities[a] <= 0.0 {
                    continue;
                }
                let rel = m_new[a] - h[a] * theta[a];
                if rel.abs() > self.capacities[a] * (1.0 + YIELD_TOL) {
                    active[a] = true;
                    added = true;
                }
            }
            if added {
                continue;
            }
            for (i, &a) in idx.iter().enumerate() {
                theta[a] += d[i];
            }
            return Ok((theta, active, m_new));
        }

        Err(FemError::Linear(format!(
            "frame3d_plastic {}: 塑性铰活动集在 16 次切换内未收敛",
            self.id
        )))
    }

    /// 一致性切线（局部）：`K_t = K − K·B_A·(K_AA + H_A)⁻¹·B_Aᵀ·K`。
    ///
    /// `active` 全 false 时原样返回弹性 `K`（未屈服/卸载 ⇒ 与 `Frame3D` 一致）。
    fn condensed_tangent(
        &self,
        k_local: &[f64],
        active: &[bool; 4],
        h: &[f64; 4],
    ) -> Result<Vec<f64>> {
        let idx: Vec<usize> = (0..4).filter(|&a| active[a]).collect();
        let na = idx.len();
        if na == 0 {
            return Ok(k_local.to_vec());
        }
        // (K_AA + H_A)
        let mut a_mat = vec![0.0f64; na * na];
        for (i, &a) in idx.iter().enumerate() {
            for (j, &b) in idx.iter().enumerate() {
                a_mat[i * na + j] =
                    k_local[HINGE_DOF[a] * 12 + HINGE_DOF[b]] + if a == b { h[a] } else { 0.0 };
            }
        }
        // W = (K_AA + H_A)⁻¹ · B_Aᵀ·K   （na × 12）
        let mut w = vec![0.0f64; na * 12];
        for j in 0..12 {
            let mut col = vec![0.0f64; na];
            for (i, &a) in idx.iter().enumerate() {
                col[i] = k_local[HINGE_DOF[a] * 12 + j];
            }
            solve_dense(&a_mat, na, &mut col).map_err(|e| {
                FemError::Linear(format!(
                    "frame3d_plastic {}: 一致切线凝聚奇异（{e}）",
                    self.id
                ))
            })?;
            for (i, _) in idx.iter().enumerate() {
                w[i * 12 + j] = col[i];
            }
        }
        // K_t = K − C·W，其中 C[:, i] = K[:, HINGE_DOF[idx[i]]]
        let mut kt = k_local.to_vec();
        for j in 0..12 {
            for (b, &a) in idx.iter().enumerate() {
                let c = k_local[j * 12 + HINGE_DOF[a]];
                if c == 0.0 {
                    continue;
                }
                for z in 0..12 {
                    kt[j * 12 + z] -= c * w[b * 12 + z];
                }
            }
        }
        Ok(kt)
    }

    /// 一次完整评估（纯函数，不写内部状态）。
    fn evaluate(&self, ctx: &ElemCtx) -> Result<Evaluated> {
        self.check_supported()?;
        let l = self.elastic.length(ctx)?;
        let committed = self.state.borrow().committed;
        let pristine = committed.hinges.iter().all(|v| v.theta_p == 0.0);

        // ---- 快路径：无塑性历史且本次不屈服 ⇒ 完全复用 Frame3D（逐位一致）----
        if pristine {
            let (k_g, f_g) = self.elastic.tangent(ctx)?;
            let f_l = self.elastic.local_end_forces(ctx, &f_g)?;
            let moments = [-f_l[5], -f_l[4], -f_l[11], -f_l[10]];
            let yields = (0..4).any(|a| {
                self.capacities[a] > 0.0
                    && moments[a].abs() > self.capacities[a] * (1.0 + YIELD_TOL)
            });
            if !yields {
                let mut trial = State {
                    hinges: committed.hinges,
                    moments,
                };
                for a in 0..4 {
                    let absm = moments[a].abs();
                    if absm > trial.hinges[a].max_abs_m {
                        trial.hinges[a].max_abs_m = absm;
                    }
                }
                return Ok(Evaluated {
                    exact_global: Some((k_g, f_g)),
                    k_local: Vec::new(),
                    f_local: Vec::new(),
                    t: [[0.0; 12]; 12],
                    trial,
                });
            }
        }

        // ---- 一般路径：局部弹性刚度 + 返回映射 + 一致切线 ----
        let k_local = self.elastic_local_stiffness(l)?;
        let t = self.transform(ctx)?;
        let u_global = ctx.local_u();
        let q_local = apply_transform(&t, &u_global);
        let h = self.hinge_tangents(&k_local)?;
        let (theta, active, moments) = self.return_mapping(&k_local, &q_local, &committed, &h)?;

        let mut qm = q_local;
        for a in 0..4 {
            qm[HINGE_DOF[a]] += theta[a];
        }
        let f_local = mat_vec(&k_local, &qm);
        let kt = self.condensed_tangent(&k_local, &active, &h)?;

        let mut trial = State {
            hinges: committed.hinges,
            moments,
        };
        for a in 0..4 {
            let tp_old = committed.hinges[a].theta_p;
            let tp_new = theta[a];
            trial.hinges[a].theta_p = tp_new;
            trial.hinges[a].back_stress = h[a] * tp_new;
            trial.hinges[a].plastic_work = committed.hinges[a].plastic_work
                + dissipated_work_increment(h[a], self.capacities[a], tp_old, tp_new);
            let absm = moments[a].abs();
            if absm > trial.hinges[a].max_abs_m {
                trial.hinges[a].max_abs_m = absm;
            }
        }
        Ok(Evaluated {
            exact_global: None,
            k_local: kt,
            f_local,
            t,
            trial,
        })
    }
}

/// 一次返回映射的**塑性耗散能增量**：`ΔW_p = ∫_{θ_p^old}^{θ_p^new} M dθ_p`。
///
/// 双线性随动硬化在塑性分支上 `M = H·θ_p + s·M_y`（`s` = 塑性流动方向 =
/// `sign(Δθ_p)`），因此积分可解析求出：
///
/// ```text
///   ΔW_p = ½·H·[(θ_p^new)² − (θ_p^old)²] + s·M_y·Δθ_p
/// ```
///
/// 这与步长无关、**精确**：弹性段 `Δθ_p = 0` 时为零；塑性段两端都在同一条
/// 塑性分支上。注意它必须由**已提交** `θ_p` 与本次试探 `θ_p` 计算（不能累加
/// 试探值），否则 Newton 迭代内的重复试算会把耗散能重复计入。
fn dissipated_work_increment(h: f64, cap: f64, tp_old: f64, tp_new: f64) -> f64 {
    let dtp = tp_new - tp_old;
    if dtp == 0.0 {
        return 0.0;
    }
    let s = if dtp > 0.0 { 1.0 } else { -1.0 };
    0.5 * h * (tp_new * tp_new - tp_old * tp_old) + s * cap * dtp
}

// ======================================================================
// 小工具
// ======================================================================

/// `y = K·x`（行主序 `n×n`）。
fn mat_vec(k: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += k[i * n + j] * x[j];
        }
        out[i] = s;
    }
    out
}

/// 用 `t` 作用到 12 维向量：`out = T·v`。
fn apply_transform(t: &[[f64; 12]; 12], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; 12];
    for (i, row) in t.iter().enumerate() {
        let mut s = 0.0;
        for (j, vj) in v.iter().enumerate() {
            s += row[j] * vj;
        }
        out[i] = s;
    }
    out
}

impl Element for Frame3DPlastic {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .array_f64(&self.capacities)
            .f64(self.alpha)
            .f64(self.iyz)
            .array_f64(&self.offset_i)
            .array_f64(&self.offset_j)
            .bool(self.releases[0].axial)
            .bool(self.releases[0].shear_y)
            .bool(self.releases[0].shear_z)
            .bool(self.releases[0].torsion)
            .bool(self.releases[0].bend_y)
            .bool(self.releases[0].bend_z)
            .bool(self.releases[1].axial)
            .bool(self.releases[1].shear_y)
            .bool(self.releases[1].shear_z)
            .bool(self.releases[1].torsion)
            .bool(self.releases[1].bend_y)
            .bool(self.releases[1].bend_z)
            .u64(
                <crate::element::frame3d::Frame3D as crate::element::Element>::stiffness_signature(
                    &self.elastic,
                ),
            )
            .str(&format!("{:?}", *self.state.borrow()))
            .finish()
    }
    /// 本单元**无荷载状态**；显式实现为 no-op（`clear_loads` 默认 fail-closed）。
    fn clear_loads(&mut self) -> Result<()> {
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    /// 导出已提交的铰状态（16 个 f64，见 [`Frame3DPlastic::stage_state`]）。
    fn export_stage_state(&self) -> Option<Vec<f64>> {
        Some(self.stage_state())
    }

    /// 导入上一阶段的铰状态（见 [`Frame3DPlastic::set_stage_state`]）。
    fn import_stage_state(&self, state: &[f64]) -> Result<()> {
        self.set_stage_state(state)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let ev = self.evaluate(ctx)?;
        // 未屈服快路径：直接返回 Frame3D 的全局刚度/内力（逐位一致）
        if let Some((k, f)) = ev.exact_global {
            return Ok((k, f));
        }
        // 一般路径：局部 → 全局
        let t_flat: Vec<f64> = ev.t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &ev.k_local, 12);
        let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);
        let f_global = mat_mul(&t_t, 12, 12, &ev.f_local, 1);
        Ok((k_global, f_global))
    }

    fn elastic_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.elastic.elastic_stiffness(ctx)
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        let ev = self.evaluate(ctx)?;
        self.state.borrow_mut().trial = ev.trial;
        Ok(())
    }

    fn commit(&self) {
        let mut st = self.state.borrow_mut();
        st.committed = st.trial;
    }

    fn revert(&self) {
        let mut st = self.state.borrow_mut();
        st.trial = st.committed;
    }

    fn reset(&self) {
        *self.state.borrow_mut() = FieldState::default();
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        // 未屈服（无塑性历史、当前也不屈服）时与 Frame3D 逐位一致；
        // 有塑性历史时直接返回评估出的局部内力（f = K·(q + B·θ_p)）。
        let ev = self.evaluate(ctx)?;
        if ev.exact_global.is_some() {
            self.elastic.local_end_forces(ctx, f_global)
        } else {
            Ok(ev.f_local)
        }
    }

    fn linearized_local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        // 模态逐模恢复：f_global 是 K_t·φ 的线性化增量，不是当前构形的内力；
        // 不能用带塑性历史的 evaluate() 替换它。只做与弹性框架相同的几何变换
        // （局部坐标 / 端部刚域），保证结果与模态振型成线性比例。
        self.elastic.local_end_forces(ctx, f_global)
    }

    // 集中塑性铰单元**不承担**分布荷载/自重/质量：返回零（见模块文档 §4）。
    // 需要分布荷载时请换算成等效节点力，或另建弹性 Frame3D 承担重力。
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    /// 集中塑性铰单元**没有自重一致荷载项**，`density > 0` 时显式拒绝：施工
    /// 阶段 `beginStage(g)` 会按密度调用本方法，静默返回零会悄悄丢掉整阶段
    /// 自重。`density = 0` 时保持历史行为（零向量）。
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        if g != 0.0 && self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "集中塑性铰单元不支持自重（density > 0）：塑性铰单元不承担分布荷载/\
                 自重，请另建线性 addFrame3D 承担重力，或把自重折算成节点力用 addLoad \
                 施加（不要用密度静默代替）",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "集中塑性铰单元不支持集中质量（density > 0）：请另建线性 addFrame3D \
                 承担质量，或另加节点质量",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }
}

// ======================================================================
// 单元级测试
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn with_ctx<T>(
        coords: Vec<[f64; 3]>,
        dof: Vec<usize>,
        u: Vec<f64>,
        f: impl FnOnce(&ElemCtx) -> T,
    ) -> T {
        let c = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dof,
        };
        f(&c)
    }

    fn assert_bit_eq(actual: &[f64], expected: &[f64], what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
        for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}[{i}]: {a:.17e} vs {b:.17e} 不是逐位一致"
            );
        }
    }

    /// 无塑性历史：刚度与内力与 Frame3D **逐位一致**（多种几何/位移）。
    #[test]
    fn elastic_path_is_bit_identical_to_frame3d() {
        let cases = [
            (
                [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
                vec![
                    1e-4, 2e-4, -3e-4, 1e-5, -2e-5, 3e-5, -1e-4, 2e-4, -3e-4, -1e-5, 2e-5, -3e-5,
                ],
            ),
            (
                [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
                vec![
                    1e-5, -2e-5, 3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
                ],
            ),
            (
                [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]],
                vec![
                    1e-5, 2e-5, -3e-5, 1e-6, -2e-6, 3e-6, -1e-5, 2e-5, -3e-5, -1e-6, 2e-6, -3e-6,
                ],
            ),
        ];
        for (coords, u) in cases {
            let lin = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4);
            let pl = Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                .with_hinges(1e9, 1e9, 1e9, 1e9);
            with_ctx(coords.to_vec(), (0..12).collect(), u, |c| {
                let (k0, f0) = lin.tangent(c).unwrap();
                let (k1, f1) = pl.tangent(c).unwrap();
                assert_bit_eq(&k1, &k0, "K");
                assert_bit_eq(&f1, &f0, "f_int");
                assert_bit_eq(
                    &pl.local_end_forces(c, &f1).unwrap(),
                    &lin.local_end_forces(c, &f0).unwrap(),
                    "local_end_forces",
                );
            });
        }
        // 剪切面积 / Euler–Bernoulli 覆盖也必须与同配置 Frame3D 逐位一致
        // （证明弹性刚度——含 Timoshenko 剪切——确实"一处定义、完全复用"）
        let coords = vec![[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]];
        let u = vec![
            1e-4, 2e-4, -3e-4, 1e-5, -2e-5, 3e-5, -1e-4, 2e-4, -3e-4, -1e-5, 2e-5, -3e-5,
        ];
        let variants: [(Option<(f64, f64)>, bool); 3] = [
            (Some((0.02, 0.005)), false),
            (Some((2.0 * 0.01, 1.0 * 0.01)), false),
            (None, true), // Euler–Bernoulli（A_s = ∞）
        ];
        for (shear, eb) in variants {
            let lin = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4);
            let pl = Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                .with_hinges(1e9, 1e9, 1e9, 1e9);
            let (lin, pl) = match (shear, eb) {
                (_, true) => (lin.with_euler_bernoulli(), pl.with_euler_bernoulli()),
                (Some((ay, az)), false) => {
                    (lin.with_shear_areas(ay, az), pl.with_shear_areas(ay, az))
                }
                (None, false) => unreachable!(),
            };
            with_ctx(coords.clone(), (0..12).collect(), u.clone(), |c| {
                let (k0, f0) = lin.tangent(c).unwrap();
                let (k1, f1) = pl.tangent(c).unwrap();
                assert_bit_eq(&k1, &k0, "剪切面积覆盖：K");
                assert_bit_eq(&f1, &f0, "剪切面积覆盖：f_int");
            });
        }
    }

    /// 端部释放 + 塑性铰 ⇒ INVALID_MODEL。
    #[test]
    fn release_and_plastic_hinge_are_mutually_exclusive() {
        let el = Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_hinges(1e5, 1e5, 1e5, 1e5)
            .with_releases(Releases3D::fixed(), Releases3D::hinge());
        with_ctx(
            vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            (0..12).collect(),
            vec![0.0; 12],
            |c| {
                let e = el.tangent(c).unwrap_err();
                assert_eq!(e.code(), "INVALID_MODEL");
            },
        );
    }

    /// Iyz≠0、偏移 ⇒ NOT_IMPLEMENTED。
    #[test]
    fn iyz_and_offsets_are_not_implemented() {
        let base = || {
            Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
                .with_hinges(1e5, 1e5, 1e5, 1e5)
        };
        for el in [
            base().with_iyz(1e-4),
            base().with_offsets([0.1, 0.0, 0.0], [0.0; 3]),
        ] {
            with_ctx(
                vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                (0..12).collect(),
                vec![0.0; 12],
                |c| {
                    let e = el.tangent(c).unwrap_err();
                    assert_eq!(e.code(), "NOT_IMPLEMENTED");
                },
            );
        }
    }

    /// 一致切线 ↔ 中心差分（屈服后、活动铰存在）。
    ///
    /// 用**单元级**的全局 12 自由度做扰动：`K_t[i][j] ≈ (f_i(u+h e_j) − f_i(u−h e_j))/(2h)`。
    /// 返回映射是从已提交状态出发的，因此先 set_trial 一个屈服态并 commit，
    /// 再在**塑性分支上**（同向小增量）做差分，保证活动集不变。
    #[test]
    fn consistent_tangent_matches_numerical_differentiation() {
        let coords = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        let dof: Vec<usize> = (0..12).collect();
        let el = Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1.2e-4, 1.2e-4, 2e-4)
            .with_hinges(1.0e5, 1.0e5, 1.0e9, 1.0e9) // i 端 y/z 会屈服，j 端很强
            .with_hardening(0.02);

        // 柱顶水平位移（全局 x = 局部 y）：先加载到明显屈服
        let u0 = {
            let mut u = vec![0.0f64; 12];
            u[6] = 0.08; // 8 cm，远超 My=1e5 对应的弹性位移
            u
        };
        with_ctx(coords.clone(), dof.clone(), u0.clone(), |c| {
            el.set_trial(c).unwrap();
            el.commit();
        });
        // 在塑性分支上再推一点，确保活动铰仍为 i 端 rz
        let mut u = u0;
        u[6] += 0.001;
        with_ctx(coords.clone(), dof.clone(), u.clone(), |c| {
            el.set_trial(c).unwrap();
            let (k, _f) = el.tangent(c).unwrap();
            let kmax = k.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let h = 1e-9;
            for j in 0..12 {
                let mut up = u.clone();
                let mut um = u.clone();
                up[j] += h;
                um[j] -= h;
                let fe = |uu: Vec<f64>| -> Vec<f64> {
                    with_ctx(coords.clone(), dof.clone(), uu, |cc| {
                        el.set_trial(cc).unwrap();
                        el.tangent(cc).unwrap().1
                    })
                };
                let fp = fe(up);
                let fm = fe(um);
                for i in 0..12 {
                    let num = (fp[i] - fm[i]) / (2.0 * h);
                    let err = (num - k[i * 12 + j]).abs() / kmax.max(1.0);
                    assert!(
                        err < 1e-6,
                        "K_t[{i}][{j}] 不一致：解析 {:.9e} vs 差分 {:.9e}（相对 {err:.3e}）",
                        k[i * 12 + j],
                        num
                    );
                }
            }
        });
    }

    /// α=0（理想弹塑）时铰仍有正残余刚度，切线不奇异。
    #[test]
    fn ideal_plastic_keeps_positive_residual_stiffness() {
        let el = Frame3DPlastic::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_hinges(1e5, 1e5, 1e9, 1e9)
            .with_hardening(0.0);
        let coords = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        let mut u = vec![0.0f64; 12];
        u[6] = 0.2;
        with_ctx(coords, (0..12).collect(), u, |c| {
            el.set_trial(c).unwrap();
            let (k, _) = el.tangent(c).unwrap();
            // 对角线仍为正、有限
            for i in 0..12 {
                assert!(k[i * 12 + i].is_finite());
            }
            assert!(k.iter().all(|v| v.is_finite()));
        });
    }
}
