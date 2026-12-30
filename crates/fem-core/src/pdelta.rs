//! **P-Δ 二阶分析**（线性单元 + 应力刚度迭代）。
//!
//! ## 与另外三条路径的分工
//!
//! | 路径 | 假定 | 入口 |
//! |------|------|------|
//! | 一阶线性 | 无几何非线性 | [`crate::analysis::solve_linear`] |
//! | **P-Δ（二阶）** | 线性单元 + **应力刚度 `K_g`**：小转角、平衡写在**未变形构形**上 | [`solve_p_delta`] |
//! | 大位移（几何精确） | 共旋单元 + Newton：平衡写在**变形后构形**上 | [`crate::nonlinear::solve_static_nonlinear`] |
//! | 线性屈曲 | `(K_L + λ·K_g)φ = 0` 的特征值 | [`crate::buckling::solve_buckling`] |
//!
//! P-Δ **不是**"简化版大位移"，二者不可互相替代：
//!
//! * P-Δ 把二阶效应压缩成**轴力对横向刚度的折减**（`K_g`），轴向/弯曲仍按
//!   未变形构形线性化。它能捕捉"轴压放大侧移"（真正的 P-Δ 效应）与
//!   **一阶** 失稳前的刚度退化，但**不能**捕捉大转角、屈曲后路径、
//!   结构大变形后的内力重分布。
//! * 共旋（几何精确）单元捕捉大转动与变形后平衡，但代价是 Newton 迭代、
//!   荷载步与收敛风险。
//!
//! 工程判据：**侧移 < 跨度/50 且构件转角 < 1/100** 时 P-Δ 足够；越过这个量级，
//! 或需要极限承载力/屈曲后行为时，应改用 [`crate::nonlinear::solve_static_nonlinear`]。
//!
//! ## 迭代格式
//!
//! 标准应力刚度迭代：
//!
//! ```text
//! u₀ = u_linear                        （K_L·u = F 的线性解）
//! 重复 k = 1, 2, …：
//!     K_t = K_L + K_g(u_{k−1})         ← K_g 由**上一轮位移**对应的单元内力算
//!     solve K_t · u = F
//!     直到 ‖u_k − u_{k−1}‖ / ‖u_k‖ < tolerance
//! ```
//!
//! 实现上写成**修正形式**（与上式逐点等价，但数值与工程语义都更稳）：
//!
//! ```text
//! (K_L + K_g) · Δ_k = − K_g · u_linear      Δ 在约束自由度上为 0
//! u_k = u_linear + Δ_k
//! ```
//!
//! 推导：`K_L·u_linear = F` ⇒ `(K_L+K_g)(u_linear+Δ) = F ⇔ (K_L+K_g)Δ = −K_g·u_linear`。
//! 这样做有两个确定的收益：
//!
//! 1. **线性退化是精确的**：`K_g = 0` 时 `Δ ≡ 0`，`u_PΔ` 与 `u_linear` **逐位相等**
//!    （不是"差一点点"），因此 P-Δ 不会污染纯一阶结果；
//! 2. **指定位移 / 支座沉降自动正确**：`u_linear` 已经精确满足非零指定位移，
//!    修正量在约束自由度上为 0，P-Δ 解的约束值与线性解一致。
//! 3. 右端只有 `−K_g·u_linear`，不依赖 `f_equiv`（分布荷载的等效节点荷载）的
//!    重复装配，减少一处可能与线性路径不一致的地方。
//!
//! `K_L` 直接复用 [`crate::analysis::assemble_for_modal`]：它与线性静力**同一套装配**
//! （端部释放 / 无人使用的自由度 / 弹簧支座 / 节点图最小度排序全部一致），
//! `K_g` 逐单元由 [`crate::element::Element::geometric_stiffness`] 装配到自由自由度上。
//!
//! ## `K_g` 的输入约定（重要）
//!
//! [`crate::element::Element::geometric_stiffness`] 接收一个 [`ElemCtx`]，**自己**从 `ctx.u`（该单元的
//! 全局位移）算单元内力，**不需要外部传轴力**：
//!
//! * `frame2d` / `frame3d`：局部轴向位移 `EA·(u₂−u₁)/L`（**拉为正**）算轴力 `N`，
//!   再给标准梁柱几何刚度 `N/(30L)·[36, 3L, −36, …]`（与 `Iyz`、剪切变形无关）；
//! * `truss`（2D/3D）：由**变形后长度**算工程应变 `ε = (ℓ−ℓ₀)/ℓ₀`、`N = EAε`，
//!   `K_g = (N/ℓ)(I − n⊗n)`；
//! * `shell4`：由**面内应变** → 膜内力 `(Nx, Ny, Nxy)`，`K_g = ∫ ∇wᵀ·N·∇w`（只折减横向刚度）；
//! * `link`：恒为 0（零长度弹簧、没有轴力）；
//! * 实体单元（`quad4`/`tri3`/`hex8`/`tet4`）与**共旋**单元
//!   （`frame2d_corotational`/`frame3d_corotational`/`truss_corotational`）
//!   **不提供** `K_g`；P-Δ 遇到它们会明确报 `NOT_IMPLEMENTED`，绝不静默忽略
//!   （静默忽略 = 无声地退化成了一阶分析，这是最危险的错误）。
//!
//! ## 不收敛 / 近临界
//!
//! P-Δ 的迭代在荷载接近临界值时**必然**恶化（放大系数 `1/(1−P/P_cr) → ∞`），
//! 越过临界值后切线刚度 `K_t` 不再正定，迭代格式失去意义。本模块的约定：
//!
//! * **不返回 `Err`**（除非模型/装配本身非法）：`max_iter` 用尽时返回**最后一轮结果**，
//!   `converged = false`；调用方必须读 [`PDeltaResult::converged`]。
//! * 每轮对 `K_t` 做 `LDL^T` 分解，取对角因子 `D` 的**负主元数**
//!   （Sylvester 惯性定理 ⇒ 负主元数 = `K_t` 的负特征值个数）。一旦出现负主元或
//!   分解奇异，说明该荷载下 P-Δ 意义下的切线刚度已失稳 ⇒ **立即停止**、
//!   `converged = false`、`near_critical = true`、返回**最后一个稳定迭代值**
//!   （不是发散后的值），并在 [`PDeltaResult::warning`] 给出文案。
//!   这与线性屈曲的临界荷载一致：`P ≥ P_cr` 时 P-Δ 不返回"看起来正常"的解。
//! * [`PDeltaResult::near_critical`] 的触发条件（任一满足）：
//!   1. 切线刚度出现负主元 / 分解奇异（已在临界值上）；
//!   2. 迭代在 `max_iter` 内未收敛；
//!   3. **临界因子估计** `λ_cr^est < 1/0.6 ≈ 1.67`（见下），即按本荷载工况
//!      `P/P_cr ≳ 0.6`；
//!   4. 第 **2 轮及以后**某轮相对位移变化 `> 0.1` 且相对上一轮**继续增大**
//!      （"突然变大"；第 1 轮本来就是 `K_g(u_linear)` 的一次性修正，天然可以
//!      很大，不作为判据）。
//!
//! ### 临界因子估计 `λ_cr^est`（`critical_factor_estimate`）
//!
//! 每轮解出修正量 `Δ` 后，用 **Rayleigh 商**估计当前荷载工况的临界因子：
//!
//! ```text
//! λ_cr^est = − (Δᵀ K_L Δ) / (Δᵀ K_g Δ)
//! ```
//!
//! 它是广义特征问题 `K_L φ = λ(−K_g)φ` 在测试向量 `Δ` 上的 Rayleigh 商。
//! 临界附近 `Δ` 被最软模态主导，因此 `λ_cr^est → λ_cr`；远离临界时
//! `λ_cr^est ≥ λ_cr`（Rayleigh 商是特征值的上界），偏保守地**晚**报警而不是
//! 天天误报。`λ_cr^est` 是"把当前荷载工况乘多少倍才屈曲"，与
//! [`crate::buckling::solve_buckling`] 的 `factors[0]` **同一口径**，可直接互相对照。
//! 无轴压/全受拉时 `ΔᵀK_gΔ ≥ 0`，无临界问题，该字段为 `None`。
//!
//! ⚠️ 注意 [`PDeltaResult::amplification`]（`‖u‖/‖u_linear‖`）会被**轴向压缩**分量
//! 稀释：框架柱顶的竖向压缩常常比侧移大一个量级，此时 `amplification ≈ 1` 并不代表
//! "没有二阶效应"。判断临界远近请读 `critical_factor_estimate`。
//!
//! ## 适用范围（给 bio 侧写文档用）
//!
//! * **适用**：钢结构/混凝土框架的**二阶内力与侧移**（P-Δ 效应主导）、
//!   轴压构件的**弯矩放大**（`δ = u₁/(1−P/P_cr)`）、桁架/网架的**应力刚度**折减、
//!   板壳的**膜应力对横向刚度**的折减；
//! * **不适用**：需要几何精确的大位移/大转角（> 1/100 构件转角）、
//!   极限承载力与屈曲后路径、塑性铰后的重分布、索/膜这类**刚度由几何决定**的结构；
//!   这些请用 [`crate::nonlinear::solve_static_nonlinear`]（共旋 + Newton）。
//! * **临界附近**必须做屈曲分析：P-Δ 只能告诉你"放大了多少"，不能给出
//!   `λ_cr`；`near_critical = true` 时请调用
//!   [`crate::buckling::solve_buckling`] 确认临界荷载。
//!
//! ## 数值性质
//!
//! * 线性路径**零改动**：本模块只读 `solve_linear` / `assemble_for_modal` 的公开结果，
//!   不修改任何既有装配与求解代码；`K_g = 0` 时 `u_PΔ ≡ u_linear`（逐位相等）。
//! * 每轮重新装配 `K_t`（COO→CSC），不缓存稀疏模式：与屈曲/非线性同一量级，
//!   单轮成本 ≈ 一次线性静力分析。

use web_time::Instant;

use crate::analysis::{
    assemble_for_modal, assemble_for_modal_with_reference, solve_linear, ElementForces, Loads,
};
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;

/// P-Δ 分析选项。
#[derive(Debug, Clone, Copy)]
pub struct PDeltaOptions {
    /// 最大迭代轮数（用尽即 `converged = false`，返回最后一轮结果，不报错）。
    pub max_iter: usize,
    /// 相对位移收敛容差 `‖u_k − u_{k−1}‖ / ‖u_k‖ < tolerance`
    /// （自由自由度的 2-范数）。
    pub tolerance: f64,
}

impl Default for PDeltaOptions {
    fn default() -> Self {
        Self {
            max_iter: 20,
            tolerance: 1e-6,
        }
    }
}

/// 临界因子阈值：`λ_cr^est < 1/0.6 ≈ 1.667` 即判 `near_critical`。
///
/// 1/0.6 对应 `P/P_cr = 0.6`（即放大系数 `1/(1−0.6) = 2.5`）：这是"接近临界"
/// 的经验分界，同时保证 `P/P_cr = 0.5` 这类正常设计算例**不会**被误标为近临界。
const NEAR_CRITICAL_LAMBDA: f64 = 1.0 / 0.6;

/// 单轮相对位移变化阈值（"突然变大"），只在第 2 轮及以后作为判据。
const NEAR_CRITICAL_CHANGE: f64 = 0.1;

/// P-Δ 分析结果。
///
/// 字段命名与 [`crate::analysis::LinearResult`] 对齐（`displacements` / `reactions` /
/// `spring_forces` / `element_forces`），外加 P-Δ 特有的迭代诊断。
#[derive(Debug, Clone)]
pub struct PDeltaResult {
    /// 最终构形的全局位移（长度 = 总自由度数；约束自由度上为约束值）。
    ///
    /// 收敛时为 P-Δ 平衡解；未收敛时为**最后一轮迭代值**；切线刚度失稳时
    /// 为**最后一个稳定迭代值**（见 [`Self::converged`] / [`Self::near_critical`]）。
    pub displacements: Vec<f64>,

    /// 支座对结构的作用力（长度 = 总自由度数）。
    ///
    /// 口径与 [`crate::analysis::LinearResult::reactions`] 一致
    /// （`R = Σ f_int − F_applied`，只对被约束与弹簧支座自由度非零），
    /// 但 P-Δ 的**内力含几何刚度项**：
    ///
    /// ```text
    /// f_int = K_L·u + K_g(u)·u        （不是只有 K_L·u）
    /// ```
    ///
    /// 这是必须的：只取 `K_L·u` 的一阶端力**不满足整体平衡**
    /// （悬臂柱 `P/P_cr = 0.5` 时根部剪力会给出 `1.85·H` 而不是 `H`），
    /// 因为 `K_g·u` 正是 P-Δ 剪力/弯矩项。含 `K_g·u` 后
    /// `Σ 反力 = −Σ 外荷载`、且支座弯矩 = `H·L + P·u_tip`（二阶平衡）**逐位成立**。
    /// 对单根柱，该端力收敛到经典梁柱解（`K_L·u` 只收敛到"弹性部分"）。
    pub reactions: Vec<f64>,

    /// 弹簧力 `k·u`（与位移同号 = 结构作用在地面上的力；仅弹簧自由度非零）。
    ///
    /// 与 `reactions` 在弹簧自由度上恒为相反数。
    pub spring_forces: Vec<f64>,

    /// 逐单元局部端力（顺序 = `Model::elements`，符号约定见 [`ElementForces`]）。
    ///
    /// 由**最终位移**恢复，分量 = 一阶弹性端力 `K_L·u` **加上**几何刚度项
    /// `K_g(u)·u`（与 [`Self::reactions`] 同一口径）：
    ///
    /// * **轴力 `N`** 与一阶结果相同（P-Δ 不改变轴力）；
    /// * **弯矩/剪力是二阶值**：悬臂柱 `P/P_cr = 0.5` 时柱底弯矩
    ///   `= H·L + P·u_tip`（一阶只有 `H·L`），与经典梁柱解相差 < 1%；
    /// * `K_g = 0` 的模型（无轴力/`link`）与线性路径**逐位相同**。
    pub element_forces: Vec<ElementForces>,

    /// 实际执行的迭代轮数。
    ///
    /// 第 1 轮 = `K_g(u_linear)` 的一次修正（线性解是第 0 轮起点）；
    /// 无轴力的模型 1 轮即收敛。
    pub iterations: usize,

    /// **是否收敛**（`‖u_k − u_{k−1}‖/‖u_k‖ < tolerance`）。
    ///
    /// `false` 有两种含义，用 [`Self::near_critical`] 区分：
    /// * `near_critical = false`：迭代次数不够（可以调大 `max_iter`）；
    /// * `near_critical = true`：切线刚度已失稳/放大失控（**结果不可用于设计**）。
    pub converged: bool,

    /// **荷载是否接近/越过临界值**（结果不可按一阶或正常二阶设计使用）。
    ///
    /// 触发条件见模块文档"不收敛 / 近临界"一节。为 `true` 时：
    /// 请对同一荷载工况调用 [`crate::buckling::solve_buckling`] 求 `λ_cr`，
    /// 降低轴压直至 `P/P_cr` 落入设计允许范围，或改用
    /// [`crate::nonlinear::solve_static_nonlinear`] 做大位移分析。
    pub near_critical: bool,

    /// 位移放大比 `‖u‖/‖u_linear‖`（自由自由度 2-范数；无荷载时为 1）。
    ///
    /// ⚠️ **会被轴向压缩分量稀释**：框架柱顶竖向压缩通常远大于侧移，
    /// 此时 `amplification ≈ 1` 也不代表没有二阶效应。判断临界远近请读
    /// [`Self::critical_factor_estimate`]。
    pub amplification: f64,

    /// **临界因子估计** `λ_cr^est = −(ΔᵀK_LΔ)/(ΔᵀK_gΔ)`（Rayleigh 商）。
    ///
    /// 含义：把**当前荷载工况**整体放大 `λ_cr^est` 倍时结构屈曲，与
    /// [`crate::buckling::solve_buckling`] 的 `factors[0]` 同一口径。
    /// `None` = 无轴压或全受拉（`ΔᵀK_gΔ ≥ 0`），没有屈曲问题。
    pub critical_factor_estimate: Option<f64>,

    /// 最后一个切线的负主元数（`0` = 正定）。
    pub negative_pivots: usize,

    /// 可操作的建议文案（`None` = 无警告）。
    pub warning: Option<String>,

    /// 每轮迭代的相对位移变化 `‖u_k − u_{k−1}‖/‖u_k‖`（诊断用）。
    ///
    /// 长度 = [`Self::iterations`]。第 1 项天然可以很大（那是相对线性解的一次
    /// P-Δ 修正，量级 ≈ `P/P_cr`），**收敛性看最后一项**。
    pub iteration_history: Vec<f64>,

    /// 分析耗时（ms）。
    pub total_ms: f64,
}

/// **P-Δ 二阶分析**（线性单元 + 应力刚度迭代）。
///
/// 迭代格式、`K_g` 输入约定、不收敛/近临界策略、支持单元与适用范围见[模块文档](self)。
///
/// # 例
///
/// ```no_run
/// use fem_core::analysis::Loads;
/// use fem_core::element::frame2d::Frame2D;
/// use fem_core::model::Model;
/// use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
///
/// let mut m = Model::new(3);
/// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
/// m.add_node(2, [0.0, 5.0, 0.0]).unwrap();
/// m.add_element(Box::new(Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3))).unwrap();
/// m.fix(1, &[0, 1, 2]).unwrap();
///
/// let mut loads = Loads::new();
/// loads.insert((2, 0), 1.0e3);    // 侧向力 H
/// loads.insert((2, 1), -1.0e6);   // 轴压 P
///
/// let r = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
/// if r.converged && !r.near_critical {
///     println!("放大系数 ≈ {:.3}", r.amplification);
/// }
/// ```
pub fn solve_p_delta(model: &Model, loads: &Loads, opts: &PDeltaOptions) -> Result<PDeltaResult> {
    // 结点局部坐标轴目前只支持线性静力：P-Δ 的几何刚度建立在**全局**位移/振型上，
    // 局部轴会改变刚体旋转的度量 —— fail-closed，在入口显式拒绝（不靠下游兜底）。
    crate::analysis::ensure_no_node_axes(model)?;
    // P4.1：纯板/纯膜没有几何刚度（K_g 物理上为 0），不在 P-Δ 范围。
    model.ensure_no_plate_or_membrane("P-Δ 二阶分析")?;
    model.ensure_no_tension_membrane("P-Δ 二阶分析")?;
    // P5.1：实体单元只交付线性静力 + 模态（P-Δ 需要几何刚度，实体归 P5.2）。
    model.ensure_no_any_solid("P-Δ 二阶分析")?;
    // 混合释放（Conflict）是线性静力的合法铰接节点，屈曲路径已通过几何刚度
    // 释放凝聚支持它；P-Δ 仍沿用旧的自由度分类（只处理 Active/Released），
    // 尚未验证混合释放的二阶刚度与位移回代，因此继续 fail-closed（拆节点或
    // 改用线性静力/屈曲）。
    model.reject_mixed_release("P-Δ 二阶分析")?;
    let t0 = Instant::now();
    let max_iter = opts.max_iter.max(1);
    let tol = if opts.tolerance > 0.0 && opts.tolerance.is_finite() {
        opts.tolerance
    } else {
        PDeltaOptions::default().tolerance
    };

    // ---- 0. 线性基准解：P-Δ 的起点，也承载了所有约束/指定位移/弹簧/单元类型
    //         （`solve_linear` 顺带完成模型合法性校验与自由度筛选）
    let linear = solve_linear(model, loads)?;
    let n = model.n_dofs();
    let u_lin = linear.displacements;
    let f_applied = applied_load_vector(model, loads);

    // ---- 1. 自由自由度上的 K_L（与线性路径**同一套装配**）
    let n_free = count_free_dofs(model)?;
    if n_free == 0 {
        // 没有自由自由度（全部被约束）：位移严格等于线性解 —— 没有可迭代的
        // 未知量，P-Δ 修正量为 0。反力/端力仍按统一口径恢复（含 K_g·u 项）。
        let (reactions, spring_forces, element_forces) = finalize(model, &u_lin, &f_applied)?;
        return Ok(PDeltaResult {
            displacements: u_lin,
            reactions,
            spring_forces,
            element_forces,
            iterations: 0,
            converged: true,
            near_critical: false,
            amplification: 1.0,
            critical_factor_estimate: None,
            negative_pivots: 0,
            warning: None,
            iteration_history: Vec::new(),
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }
    // 悬链线：K_L 取参考位移（线性解 = 预加载平衡 + 参考荷载增量）处的切线
    // 刚度；悬链线自身的几何刚度已含在切线内，`geometric_stiffness` 返回零阵。
    let asm = if model.has_catenary_cable() {
        assemble_for_modal_with_reference(model, Some(&u_lin))?
    } else {
        assemble_for_modal(model)?
    };
    let nf = asm.n_free;
    debug_assert_eq!(nf, n_free);
    let free_global = asm.free_global.clone();
    let mut free_of = vec![usize::MAX; n];
    for (a, &g) in free_global.iter().enumerate() {
        free_of[g] = a;
    }
    // K_L 的稀疏项（自由自由度、完整对称）
    let k_base: Vec<(usize, usize, f64)> = {
        let mut out = Vec::with_capacity(asm.values.len());
        for j in 0..nf {
            for p in asm.col_ptr[j]..asm.col_ptr[j + 1] {
                out.push((asm.row_idx[p], j, asm.values[p]));
            }
        }
        out
    };

    // ---- 2. 应力刚度迭代
    //
    // 第 0 轮 = 线性解；每轮用**上一轮总位移**的单元内力组装 K_g，解修正量 Δ。
    let base_norm = free_norm(&u_lin, &free_global);
    let mut u = u_lin.clone();
    let mut iterations = 0usize;
    let mut converged = false;
    let mut near_critical = false;
    let mut negative_pivots = 0usize;
    let mut warning: Option<String> = None;
    let mut history: Vec<f64> = Vec::new();
    let mut amplification = 1.0f64;
    // 临界因子估计：Rayleigh 商 −(ΔᵀK_LΔ)/(ΔᵀK_gΔ)，见模块文档
    let mut critical_factor_estimate: Option<f64> = None;

    for k in 1..=max_iter {
        // (a) K_g(u_{k−1}) 的自由自由度块 + 右端 −(K_g·u_linear)|free
        let (kg, mut rhs) = geometric_stiffness_and_rhs(model, &u, &u_lin, &free_of, nf)?;

        // (b) K_t = K_L + K_g（仅装下三角），LDL^T 分解（复用与线性路径一致的节点排序）
        let mut kt = CooAssembler::with_capacity(nf, k_base.len() / 2 + kg.entries.len());
        for &(i, j, v) in &k_base {
            if i >= j {
                kt.add(i, j, v);
            }
        }
        for &(i, j, v) in &kg.entries {
            if i >= j {
                kt.add(i, j, v);
            }
        }
        let (col_ptr, row_idx, values) = kt.into_csc();
        let factors = match fem_linalg::ldlt::Ldlt::factorize(
            nf,
            &col_ptr,
            &row_idx,
            &values,
            Some(&asm.perm),
        ) {
            Ok(f) => f,
            Err(e) => {
                // 切线刚度奇异（P-Δ 意义下的临界点）：保留上一个稳定迭代值，
                // 不把病态回代结果当成解返回。
                near_critical = true;
                warning = Some(near_critical_warning(&format!(
                    "P-Δ 切线刚度 K_L + K_g 在自由自由度上奇异（{e}）"
                )));
                break;
            }
        };
        negative_pivots = factors.diagonal().iter().filter(|&&d| d < 0.0).count();
        if negative_pivots > 0 {
            near_critical = true;
            warning = Some(near_critical_warning(&format!(
                "P-Δ 切线刚度出现 {negative_pivots} 个负主元（K_t 已非正定，\
                 负特征值 {negative_pivots} 个）"
            )));
            break;
        }

        // (c) 解修正量并更新 u = u_linear + Δ
        factors.solve(&mut rhs)?;
        // Rayleigh 商估计临界因子（K_g 受压时 ΔᵀK_gΔ < 0）
        let delta = rhs.clone();
        let mut quad_k = 0.0f64;
        for &(i, j, v) in &k_base {
            quad_k += v * delta[i] * delta[j];
        }
        let mut quad_kg = 0.0f64;
        for &(i, j, v) in &kg.entries {
            quad_kg += v * delta[i] * delta[j];
        }
        if quad_kg < 0.0 && quad_k > 0.0 {
            let est = -quad_k / quad_kg;
            if est.is_finite() && est > 0.0 {
                critical_factor_estimate = Some(est);
            }
        }
        let mut u_new = u_lin.clone();
        for (a, &g) in free_global.iter().enumerate() {
            u_new[g] += rhs[a];
        }
        if !u_new.iter().all(|v| v.is_finite()) {
            near_critical = true;
            warning = Some(near_critical_warning("P-Δ 迭代出现了非有限位移"));
            break;
        }
        iterations = k;
        let change = relative_change(&u_new, &u, &free_global);
        history.push(change);
        let nrm = free_norm(&u_new, &free_global);
        amplification = if base_norm > 0.0 {
            nrm / base_norm
        } else {
            1.0
        };
        // 上一轮的变化量（第 1 轮没有"上一轮"）
        let previous_change = if history.len() >= 2 {
            history[history.len() - 2]
        } else {
            f64::INFINITY
        };
        u = u_new;

        // (d) 收敛 / 失稳判据
        if change < tol {
            converged = true;
            break;
        }
        // "突然变大"：第 2 轮及以后（第 1 轮是从线性解出发的一次性修正，
        // 天然可以很大，不是失稳证据）相对变化超阈值且仍在增大。
        if k >= 2 && change > NEAR_CRITICAL_CHANGE && change >= previous_change {
            near_critical = true;
            if warning.is_none() {
                warning = Some(near_critical_warning(&format!(
                    "第 {k} 轮相对位移变化 {change:.3e} 继续变大（> {NEAR_CRITICAL_CHANGE}）"
                )));
            }
        }
    }

    // ---- 3. 收敛性/近临界的收尾判定
    if !converged {
        near_critical = true;
        if warning.is_none() {
            let detail = match history.last() {
                Some(c) => format!("最后相对变化 {c:.3e}"),
                None => "第一轮修正即失败".to_string(),
            };
            warning = Some(near_critical_warning(&format!(
                "P-Δ 迭代在 max_iter = {max_iter} 轮内未收敛（{detail}）"
            )));
        }
    } else if let Some(lam) = critical_factor_estimate {
        if lam < NEAR_CRITICAL_LAMBDA {
            near_critical = true;
            if warning.is_none() {
                warning = Some(near_critical_warning(&format!(
                    "临界因子估计 λ_cr^est = {lam:.3} < {NEAR_CRITICAL_LAMBDA:.3}\
                     （按本荷载工况 P/P_cr ≈ {:.2}）",
                    1.0 - 1.0 / lam.max(1.0 + 1e-12)
                )));
            }
        }
    }

    let (reactions, spring_forces, element_forces) = finalize(model, &u, &f_applied)?;

    Ok(PDeltaResult {
        displacements: u,
        reactions,
        spring_forces,
        element_forces,
        iterations,
        converged,
        near_critical,
        amplification,
        critical_factor_estimate,
        negative_pivots,
        warning,
        iteration_history: history,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// 近临界文案（统一格式：先说检测到什么，再说该怎么做）。
fn near_critical_warning(what: &str) -> String {
    format!(
        "{what}。荷载接近临界值，请做屈曲分析确认：\
         （1）对同一荷载工况调用 solveBuckling 得到临界因子 λ_cr；\
         （2）若 λ_cr ≲ 1，P-Δ 的假定已失效（P ≥ P_cr），必须降低轴压或加密支撑；\
         （3）需要精确的失稳后/大位移行为，请改用 solveStaticNonlinear（共旋 + Newton）。"
    )
}

/// 自由自由度的 2-范数。
fn free_norm(u: &[f64], free_global: &[usize]) -> f64 {
    let mut s = 0.0f64;
    for &g in free_global {
        s += u[g] * u[g];
    }
    s.sqrt()
}

/// 相对位移变化 `‖u_new − u_old‖ / ‖u_new‖`（自由自由度）。
fn relative_change(u_new: &[f64], u_old: &[f64], free_global: &[usize]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &g in free_global {
        let d = u_new[g] - u_old[g];
        num += d * d;
        den += u_new[g] * u_new[g];
    }
    let (num, den) = (num.sqrt(), den.sqrt());
    if den == 0.0 {
        // 全零位移：变化量也必然为 0 才算收敛
        if num == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        num / den
    }
}

/// 统计进入方程组的**自由**自由度个数（口径与 `analysis::assemble` 一致：
/// `Active` 或挂了弹簧的自由度进入系统，再剔除被约束的自由度）。
fn count_free_dofs(model: &Model) -> Result<usize> {
    let states = model.dof_states()?;
    let mut count = 0usize;
    for (pos, node_states) in states.iter().enumerate().take(model.n_nodes()) {
        for (c, state) in node_states.iter().enumerate().take(model.ndf) {
            let in_system = state.contributes_stiffness() || model.has_spring(pos, c);
            if in_system && !model.is_fixed(pos, c) {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// 全局自由度上的**真实外荷载** `F_applied`（集中荷载；本入口不计自重）。
///
/// 只用于反力 `R = Σf_int − F_applied`；`f_equiv`（单元分布荷载的等效节点荷载）
/// 按线性路径的口径**不参与**反力平衡，因此这里不累加。
fn applied_load_vector(model: &Model, loads: &Loads) -> Vec<f64> {
    let n = model.n_dofs();
    let mut f = vec![0.0f64; n];
    for (&(node, comp), &value) in loads.iter() {
        // `solve_linear` 已校验过荷载落在有效自由度上，这里只需按同一映射累加。
        let pos = match model.node_pos(node) {
            Ok(p) => p,
            Err(_) => continue,
        };
        if comp >= model.ndf {
            continue;
        }
        f[model.dof_index(pos, comp)] += value;
    }
    f
}

/// 由最终位移恢复**反力 / 弹簧力 / 逐单元端力**（P-Δ 的二阶口径）。
///
/// 关键点：P-Δ 的内力 = `K_L·u + K_g(u)·u`，**不能**只取 `K_L·u`。
/// 一阶弹性端力 `K_E·u` 不含 P-Δ 剪力/弯矩项，用它算反力会违反整体平衡
/// （悬臂柱 `P/P_cr = 0.5`：根部剪力 1852 H 而非 1000 H）。含 `K_g·u` 之后：
///
/// * `Σ 反力 = −Σ 外荷载`（离散意义下逐位成立，因为 `(K_L+K_g)u = F`）；
/// * 悬臂柱柱底弯矩 `= H·L + P·u_tip`，与经典梁柱解一致（网格收敛）；
/// * `K_g = 0` 时退化为线性路径的 `recover_results`，结果逐位相同。
fn finalize(
    model: &Model,
    u: &[f64],
    f_applied: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<ElementForces>)> {
    let n = model.n_dofs();
    let mut f_internal = vec![0.0f64; n];
    let mut element_forces = Vec::with_capacity(model.elements.len());
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let m = dof_index.len();
        // 一阶弹性内力 f_E = K_E·u − f_equiv（与线性路径同口径）
        let (_k, f_e) = element.tangent(&ctx)?;
        if f_e.len() != m {
            return Err(FemError::Dimension(format!(
                "单元 {} 的内力向量长度 {} 与自由度数 {m} 不符",
                element.id(),
                f_e.len()
            )));
        }
        // 几何刚度内力 f_G = K_g(u)·u（P-Δ 剪力/弯矩项）
        let kgl = element.geometric_stiffness(&ctx).map_err(|e| match e {
            FemError::NotImplemented(_) => FemError::NotImplemented(
                "P-Δ 需要单元的几何刚度 K_g：仅 frame2d / frame3d / truss / shell4 / link \
                 提供；实体单元与共旋单元没有 K_g。大位移分析请用 solve_static_nonlinear",
            ),
            other => other,
        })?;
        if kgl.len() != m * m {
            return Err(FemError::Dimension(format!(
                "单元 {} 的几何刚度返回 {} 项，期望 {}（{}×{}）",
                element.id(),
                kgl.len(),
                m * m,
                m,
                m
            )));
        }
        let ul = ctx.local_u();
        let mut f_total = f_e;
        for a in 0..m {
            let mut s = 0.0f64;
            for b in 0..m {
                s += kgl[a * m + b] * ul[b];
            }
            f_total[a] += s;
        }
        for (a, &d) in dof_index.iter().enumerate() {
            f_internal[d] += f_total[a];
        }
        let local = element.local_end_forces(&ctx, &f_total)?;
        if local.len() != m {
            return Err(FemError::Dimension(format!(
                "单元 {} 返回 {} 个局部端力，期望 {m}",
                element.id(),
                local.len()
            )));
        }
        element_forces.push(ElementForces {
            element_id: element.id(),
            local,
        });
    }

    let mut reactions = vec![0.0f64; n];
    let mut spring_forces = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let d = model.dof_index(pos, c);
            if model.is_fixed(pos, c) {
                reactions[d] = f_internal[d] - f_applied[d];
            } else if model.has_spring(pos, c) {
                // 节点平衡：F_applied − Σf_int + (−k·u) = 0 ⇒ R = Σf_int − F_applied = −k·u
                spring_forces[d] = model.spring_stiffness(pos, c) * u[d];
                reactions[d] = f_internal[d] - f_applied[d];
            }
        }
    }
    Ok((reactions, spring_forces, element_forces))
}

/// 组装 `K_g(u_prev)` 的**自由自由度块**，并算出修正右端 `−(K_g·u_linear)|free`。
///
/// 两个量都来自**同一份**单元 `geometric_stiffness` 返回值，避免重复计算：
///
/// * 左端矩阵只保留自由-自由块（修正量 Δ 在约束自由度上为 0，见模块文档）；
/// * 右端用**单元局部**的 `K_g,u · u_linear,u` 再散射到自由行 —— 因此
///   `K_g` 的"自由行 × 约束列"耦合项（指定位移时非零）**不会漏掉**，
///   这是不能简单用 `K_g,ff · u_lin,free` 代替的地方。
fn geometric_stiffness_and_rhs(
    model: &Model,
    u_prev: &[f64],
    u_lin: &[f64],
    free_of: &[usize],
    nf: usize,
) -> Result<(CooAssembler, Vec<f64>)> {
    let est_per_elem = (model.ndf * (2 * model.ndf + 1)).max(4) * 2;
    let mut kg = CooAssembler::with_capacity(nf, model.elements.len().saturating_mul(est_per_elem));
    let mut rhs = vec![0.0f64; nf];
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;

        // K_g 由**上一轮总位移**对应的单元内力决定
        let ctx_prev = ElemCtx {
            coords: &coords,
            u: u_prev,
            dof_index: &dof_index,
        };
        let kgl = element
            .geometric_stiffness(&ctx_prev)
            .map_err(|e| match e {
                FemError::NotImplemented(_) => FemError::NotImplemented(
                    "P-Δ 需要单元的几何刚度 K_g：仅 frame2d / frame3d / truss / shell4 / link \
                 提供；实体单元与共旋单元没有 K_g。大位移分析请用 solve_static_nonlinear",
                ),
                other => other,
            })?;
        let m = dof_index.len();
        if kgl.len() != m * m {
            return Err(FemError::Dimension(format!(
                "单元 {} 的几何刚度返回 {} 项，期望 {}（{}×{}）",
                element.id(),
                kgl.len(),
                m * m,
                m,
                m
            )));
        }

        // 左端：K_g 的自由-自由块
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa == usize::MAX {
                continue;
            }
            for b in 0..m {
                let fb = free_of[dof_index[b]];
                if fb != usize::MAX {
                    kg.add(fa, fb, kgl[a * m + b]);
                }
            }
        }

        // 右端：W = K_g · u_linear（单元局部），只散射自由行
        let ctx_lin = ElemCtx {
            coords: &coords,
            u: u_lin,
            dof_index: &dof_index,
        };
        let ul = ctx_lin.local_u();
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa == usize::MAX {
                continue;
            }
            let mut s = 0.0f64;
            for b in 0..m {
                s += kgl[a * m + b] * ul[b];
            }
            rhs[fa] -= s;
        }
    }
    Ok((kg, rhs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::frame2d::Frame2D;

    /// 无轴力的纯弯曲梁：K_g ≡ 0 ⇒ P-Δ 与线性解**逐位相等**（1 轮收敛）。
    #[test]
    fn pure_bending_degenerates_bitwise_to_linear() {
        let (e, a, i, l) = (200e9, 0.01, 1.0e-3, 5.0);
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
            .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 1), -1000.0);

        let lin = solve_linear(&m, &loads).unwrap();
        let r = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
        assert!(r.converged && !r.near_critical);
        assert_eq!(r.iterations, 1);
        assert_eq!(r.displacements, lin.displacements, "K_g = 0 时应逐位相等");
        assert_eq!(r.reactions, lin.reactions);
        assert!((r.amplification - 1.0).abs() < 1e-15);
    }
}
