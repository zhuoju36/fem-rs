//! **弧长法（Crisfield 球面弧长）**：跟踪越过极限点的完整平衡路径。
//!
//! [`solve_static_nonlinear`](crate::nonlinear::solve_static_nonlinear) 是**载荷
//! 控制**：载荷因子 `λ` 是给定的自变量，每个增量步要求 `λ` 前进到目标值。给定
//! 荷载超过结构极限荷载时，主平衡路径上不存在解，Newton 只能收敛到**跳跃后**
//! 的另一条分支（见 `nonlinear` 模块文档）—— 无论迭代多收敛，路径都是错的。
//!
//! 本模块把 `λ` 也变成**未知量**，用一条**弧长约束**补足方程数：
//!
//! ```text
//!   平衡：R(u, λ) = λ·F_ref − f_int(u) = 0                    （nf 个方程）
//!   约束：‖Δu‖² + ψ²·Δλ² = Δs²                                （1 个方程）
//! ```
//!
//! 其中 `Δu = u − u_0`、`Δλ = λ − λ_0` 是相对**上一个收敛点** (u₀, λ₀) 的增量，
//! `Δs` 是本步弧长半径。这样即使 `K_t` 在极限点奇异/不定，方程组仍是
//! "nf + 1 个未知量、nf + 1 个方程"，可以继续追踪 `λ` 的**下降段**。
//!
//! ## 为什么是"球面"而不是"柱面"
//!
//! * **柱面（Riks）**：约束只含位移 `‖Δu‖² = Δs²`。极限点附近 `Δu` 的方向会
//!   趋于零空间模态，`Δλ` 的变化完全不受约束，snap-through 急剧时容易一步跳过
//!   整段下降段；
//! * **球面（Crisfield）**：约束把 `λ`（经尺度 ψ 折算成长度）也算进球面。极限
//!   点附近 `‖K_t⁻¹F‖` 变大 ⇒ 同样 `Δs` 下 `Δλ` 自动变小，步长在**载荷方向**上
//!   自动收紧，越过极值点后 `λ` 可以平滑地反号/下降。
//!
//! ## 尺度 ψ：把 λ 折算成长度
//!
//! 球面约束要求两项同量纲。取
//!
//! ```text
//!   ψ = ‖K₀⁻¹·F_ref‖₂      （未变形构形、单位载荷因子下的线弹性位移范数）
//! ```
//!
//! 于是 `ψ·Δλ` 与 `‖Δu‖` 同为长度，`Δλ = 1`（跑完整条参考荷载）对应位移量级 ψ。
//! 用户给的 [`ArcLengthOptions::psi`] 是**首个增量步的载荷因子**：初始弧长
//! `Δs₀ = psi·ψ·√2`，于是首步预测恰好满足 `Δλ = psi`、`‖Δu‖ = psi·ψ`，
//! 两项在球面上等权（见 [`solve_arc_length`] 的推导）。
//!
//! ## Newton 迭代：每步两次回代
//!
//! 在第 i 次修正上，把位移修正拆成"残差部分"与"载荷方向部分"：
//!
//! ```text
//!   K_t·δu_R = R                      （残差，每个迭代都要解）
//!   K_t·δu_F = F_ref                  （载荷方向，与 R 无关）
//!   δu = δu_R + δλ·δu_F
//!   Δu_i = Δu_{i−1} + δu ,   Δλ_i = Δλ_{i−1} + δλ
//! ```
//!
//! 代入球面约束得到关于 `δλ` 的**二次方程** `a·δλ² + b·δλ + c = 0`：
//!
//! ```text
//!   p = Δu_{i−1} + δu_R
//!   a = ‖δu_F‖² + ψ²
//!   b = 2·(p·δu_F + ψ²·Δλ_{i−1})
//!   c = ‖p‖² + ψ²·Δλ_{i−1}² − Δs²
//! ```
//!
//! 取根规则（[`pick_dlam`]）：
//!
//! 1. 两根中先排除"使本步载荷增量**反号**"的根（它对应沿球面跳到另一侧的伪解，
//!    Crisfield 的 trivial root 问题）；
//! 2. 剩余两根方向都一致/都不一致时，取离**增广系统 Newton 线性化根**最近的根：
//!
//!    ```text
//!      δλ_N = −(½g + Δu·δu_R) / (Δu·δu_F + ψ²Δλ) ,   g = ‖Δu‖² + ψ²Δλ² − Δs²
//!    ```
//!
//!    极限点附近 `δu_F = K⁻¹F` 极大，但分母同比放大 ⇒ `δλ_N` 条件数良好，能稳定
//!    指向"正确分支上的那一小步"；二次方程的两根则落在球面与两条分支的交点上。
//!    实测（两杆浅拱）：改用离 `−c/b` 最近（而不是离 `δλ_N` 最近）的根，迭代总数
//!    是现在的 **4 倍以上**，极限点后的下降段还会来回振荡。
//!
//! 二次求根用**数值稳定形式**（`q = −½(b+sign(b)√D)`，小根取 `c/q`）：极限点附近
//! `b` 极大，直接 `(−b ± √D)/(2a)` 会灾难性抵消（实测残差会卡在 `1e-7` 的
//! 2-循环、弧长被迫缩到 `1e-5` 才收敛）。判别式 `D < 0` 表示球面与线性化平衡
//! 流形不相交：首个迭代出现时**折半弧长重试**；迭代中后段出现时用 `δλ_N` 继续。
//!
//! ## 自适应弧长
//!
//! 目标迭代数 [`DESIRED_ITERATIONS`]（5）。每步收敛后按
//!
//! ```text
//!   factor = clamp( sqrt(DESIRED_ITERATIONS / iters), 0.5, 1.5 )
//!   Δs ← clamp(Δs·factor, Δs₀·1e-6, Δs₀·50)
//! ```
//!
//! 调整（`adaptive = false` 时固定 Δs）。收敛快（光滑段）自动放大，极限点附近
//! Newton 变慢（见下节）自动缩小；某步即使缩小后仍不收敛则折半重试（最多
//! [`MAX_CUTBACKS`] 次），因此**不会**因为一步太大而失去整条路径。
//!
//! ### 极限点附近为什么收敛慢
//!
//! 极限点处 `K_t` 恰好奇异；其邻域内最小特征值 → 0，`‖K_t⁻¹F‖ → ∞。于是
//! 同样 `Δs` 对应的 `Δλ ∝ Δs/‖K_t⁻¹F‖` 趋于 0，路径在 (u, λ) 平面内几乎
//! 竖直，弧长约束把步长几乎全部"花"在位移上；同时 Newton 的收敛半径 ∝
//! 最小特征值，线性化误差被 `1/λ_min` 放大，迭代数从光滑段的 2–5 次涨到
//! 8–11 次（Lee 框架折返点实测）；继续放大步长则会触发残差停滞（6–8 次迭代后
//! 判停滞并折半）。这也是自适应必须缩小 + 允许折半的原因，而不是模型/单元有 bug。
//!
//! ## 方向守卫与路径连续性（实测）
//!
//! 每个被接受的点满足（或近似满足）`‖Δu_k‖² + ψ²Δλ_k² = Δs_k²`，且 `Δs_k`
//! 相对 `Δs_{k−1}` 的变化被限制在 `[0.5, 1.5]` 倍。基准实测：**达成率
//! 恒为 1.000**，相邻步长比 ≤ 1.500（`tests/arc_length.rs` 的
//! `check_continuity`）。因此相邻路径点之间的"距离"有界 ⇒ **不会静默跳支**：
//! 载荷控制那种"一步跳到远分支"的位移突跳，在弧长法里表现为球面不相交
//! （`D < 0` ⇒ 折半）或方向反向（⇒ 拒绝），而不是静默接受。
//!
//! ### 方向守卫（`StepFailure::Reversal`）—— 实测教训
//!
//! 球面在**尖锐折返点**附近可能与平衡路径有**三个**交点（折返两侧 + 身后）。
//! 二次方程只能保证"载荷增量不反号"，不足以保证"位移向前"。早期实现没有方向
//! 守卫时，Lee 框架的 snap-back 折返点会让路径**掉头**：λ 从 −9.47 又沿同一
//! 分支爬回 18.58（约 130 步 retrace），`converged` 仍然为 `true` —— 这是比
//! 载荷控制跳支更隐蔽的错误。
//!
//! 现在的守卫：收敛点相对上一步的**相邻增量夹角 > 90°** 即拒绝该步并折半重试。
//! 加上守卫后 Lee 框架的折返被正确穿过（200 步、21 次失败尝试、全部恢复）。
//!
//! ## 实测（`tests/arc_length.rs`，debug 构建）
//!
//! | 算例 | 单元 / 网格 | steps / psi | 极限点 | 下降段 | 迭代 / 失败尝试 |
//! |---|---|---|---|---|---|
//! | 两杆浅拱 | `TrussCorotational`，1 个自由自由度 | 150 / 0.1 | λ*=1.000001、w*=0.423646 m（闭合解 0.423607） | λ 到 −0.99987（对称点 w=1.571 m） | 307 / 12 |
//! | Williams 翻转架 | `Frame2DCorotational`，8 单元 | 120 / 0.05 | λ*=1.000018、u*=0.039726 m（位移控制 P_first=1.366047e5 N @ 0.039900 m） | λ 到 −0.229（u=0.2 m 处 λ=−0.212），二次上升 λ_max=278 | 412 / 11 |
//! | Williams 3D | `Frame3DCorotational`，4 单元 | 60 / 0.05 | λ*=1.000057（3D 位移控制 P_first=1.994663e5 N） | λ 显著下降 | 209 / 11 |
//! | Lee 框架（NAFEMS NL7） | `Frame2DCorotational`，n=20 | 200 / 1.0 | λ*=18.584（NAFEMS 18.552，0.17%）@ u/L=0.406；位移控制同网格 18.5812 | λ_min=−9.469；u/L 折返 0.5084→0.4233；第二参考点 (31.887, 0.784) 路径穿过 @ u/L≈0.781 | 1003 / 21 |
//! | 大挠度悬臂（无极限点） | `Frame3DCorotational`，n=10 | 6 / 0.1 | 无极限点 | — | 21 / 0 |
//! | 小荷载悬臂 | `Frame3DCorotational`，n=8 | 3 / 0.01 | 无极限点 | — | — |
//!
//! * 浅拱**逐点**与闭合解对拍：每个路径点都精确落在 `P(w)` 上，最大相对误差
//!   **6.5e-9**（直杆桁架单元无离散误差）；
//! * Lee 框架用三点二次插值定位极限点（与 Abaqus/NAFEMS 文档的"从最近点插值"
//!   做法一致）：`λ*=18.5843 vs 18.552`（0.17%）、`u/L=0.40599 vs 0.407`（0.25%）；
//! * 无极限点算例：弧长末态与**同一 λ** 的载荷控制解相对差
//!   **3.2e-12**（大挠度）与 **1.8e-10**（小荷载）——两者解的是同一个平衡方程；
//!   小荷载与线性解差 3.1e-5 是**物理**几何非线性 `O((u/L)²)`，不是求解器误差。
//!
//! ## 适用边界：弧长 vs 载荷控制 vs 位移控制
//!
//! | 场景 | 推荐 | 原因 |
//! |---|---|---|
//! | 单调加载、远离极限点（日常设计荷载） | **载荷控制** [`solve_static_nonlinear`](crate::nonlinear::solve_static_nonlinear) | 直接给出 λ=1 的解，步数最少；弧长法要绕路且终点不一定落在 λ=1 |
//! | 需要越过**载荷**极限点（snap-through）、画出完整 `P(u)` | **弧长法**（本模块） | λ 是未知量，可以下降；球面约束自动收紧步长 |
//! | 位移单调、只想扫一条 `P(u)` 曲线 | **位移控制**（`Model::prescribe` + `solve_static_nonlinear`） | 最省事、最稳；但要求所控位移在主路径上单调，遇到**位移**极限点（snap-back）会切线奇异 |
//! | 有非零指定位移的混合工况 | 载荷控制 / 位移控制 | 弧长法要求载荷是**比例加载**的单一参考向量 `F_ref`（见下） |
//! | 屈曲/分支点附近（多条平衡路径） | 特征值屈曲 [`solve_buckling`](crate::buckling::solve_buckling) 定位，再用弧长法追踪**选定**分支 | 弧长法只会沿初始切线方向走一条分支，不能自动找分支 |
//!
//! ## 失效情形（弧长法也会失败）
//!
//! ### 1. Snap-back（位移极限点）—— 能走，但有代价；更尖锐时会失败
//!
//! **现象**：路径在 (u, λ) 平面里折返（某个位移分量的走势反转），所以
//! "给定位移"或"给定荷载"都可能对应多个解 —— Abaqus 的 NL7 文档原文就是
//! *"it is not possible to obtain the solution at particular values of load or
//! displacement"*。球面弧长在**多数** snap-back 上仍能走（这正是它比柱面强的
//! 场景）：本仓库 Lee 框架的折返（u/L 从 0.5084 退回 0.4233）被完整追踪，
//! 代价是折返点附近大量折半（200 步里 21 次失败尝试，全部靠折半恢复）。
//!
//! **会失败的情况**：折返足够尖锐，以至于球面与两条分支的交点落到最小弧长
//! 半径以下也分不开 —— 每次尝试都收敛到"身后"的点（`Reversal`）或残差停滞
//! （`Stagnation`），折半 `MAX_CUTBACKS` 次后追踪停止，返回
//! `converged = false` + 已收敛的路径 + `failure` 文案。此时**不要**把
//! `converged = false` 当成"数值 bug"：那是这条路径在当前控制方式下确实
//! 走不过去的信号。
//!
//! **建议**：减小 [`ArcLengthOptions::psi`]（相邻增量夹角更小，方向守卫更容易
//! 满足）、增大 `max_steps`、必要时调大 [`MAX_CUTBACKS`]；若折返只发生在某一个
//! 位移分量上，改用**位移控制**并选一个沿折返单调的位移作控制变量。本仓库的
//! 三组基准都没触发 `converged = false`（Lee n=40/80 细分网格也只失败 30/19 次
//! 即恢复），所以这条边界是"机制上存在"而非"实测复现"。
//!
//! ### 2. 强软化 / 材料失稳
//!
//! 切线刚度负定区间很宽时，球面可能与远端平衡态相交；虽然方向守卫会拒绝反向的
//! 解，但可能收敛到"另一条分支上的前向点"。表现为迭代数暴涨或路径振荡。
//! 减小 `psi` 通常有效；必要时用位移控制/阻尼。
//!
//! ### 3. 分叉 / 跳跃到另一条路径
//!
//! 球面约束只保证"离上一点不远"，**不保证**沿同一分支。分支点附近应先用特征值
//! 屈曲（[`solve_buckling`](crate::buckling::solve_buckling)）定位，再用弧长法
//! 从分支点小步推进；本实现不会自动找分支。
//!
//! ### 4. 输入层面直接 `Err`（不是"走不动"）
//!
//! * 参考荷载在自由自由度上恒为 0 —— 载荷方向与 ψ 都无法定义；
//! * 未变形构形切线奇异（机构/约束不足）—— 无法建立首个预测步；
//! * **非零指定位移** —— 弧长法要求载荷是比例加载的单一参考向量 `F_ref`；
//!   指定位移若也按 λ 缩放会引入 λ–位移耦合项，破坏标准推导。改用载荷控制或
//!   位移控制（不静默忽略）；
//! * 没有自由自由度、`psi ≤ 0`/非有限、元素 `tangent` 报错。
//!
//! ## 单元状态
//!
//! 与 `nonlinear` 模块完全一致：`set_trial` 试探、收敛后 `commit`、不收敛
//! `revert`。因此有状态单元（塑性铰等）在半步折半时不会污染已提交状态。
//! 与 `solve_static_nonlinear` 一样，**不**自动 `reset`：同一模型上连续调用会
//! 接着上次的已提交状态继续。

use web_time::Instant;

use crate::analysis::{add_spring_terms, check_spring_constraint_conflicts, ElementForces, Loads};
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};
use crate::nonlinear::{external_load, CachedLdlt};
use crate::state::{capture_element_states, restore_element_states, ElementState};

/// 自适应目标迭代数：每步收敛后按 `sqrt(目标/实际)` 缩放弧长。
pub const DESIRED_ITERATIONS: f64 = 5.0;

/// 弧长单步**放大**上限（收敛快时每步最多 ×1.5）。
pub const GROWTH_MAX: f64 = 1.5;

/// 弧长单步**缩小**下限（收敛慢时每步最多 ×0.5）。
pub const SHRINK_MIN: f64 = 0.5;

/// 弧长半径下限（相对初始半径 `Δs₀`）。
pub const RADIUS_MIN_RATIO: f64 = 1e-6;

/// 弧长半径上限（相对初始半径 `Δs₀`）。
///
/// 上限同时是**路径分辨率**的地板：`Δs` 再大，一步就能跨过整个 snap-through
/// 区段。取 50 倍初始半径在基准算例上既能走到远分支，又能分辨极限点邻域
/// （实测见 `tests/arc_length.rs`）。
pub const RADIUS_MAX_RATIO: f64 = 50.0;

/// 单步最多折半次数（超过则停止追踪，返回 `converged = false`）。
pub const MAX_CUTBACKS: usize = 10;

/// 停滞检测：至少迭代这么多次后才允许判停滞。
pub const STAGNATION_MIN_ITER: usize = 6;

/// 停滞检测：当前相对残差 > 历史最好值 × 该倍数 ⇒ 判定停滞并折半。
pub const STAGNATION_RATIO: f64 = 2.0;

/// 弧长法选项。
#[derive(Debug, Clone)]
pub struct ArcLengthOptions {
    /// 最大增量步数（成功步；不含初始点）
    pub max_steps: usize,
    /// 每步最大 Newton 迭代次数
    pub max_iter: usize,
    /// 残差相对容差：`‖R‖ ≤ tol·max(‖λF_ref‖, ‖f_int‖)`
    pub tol: f64,
    /// **首个增量步的载荷因子**（`λ` 的初始步长）。
    ///
    /// 初始弧长取 `Δs₀ = psi·ψ·√2`（`ψ = ‖K₀⁻¹F_ref‖`），于是首个预测步
    /// 恰好是 `Δλ = psi`。`psi` 是**最大**首步：某步不收敛时按折半缩小。
    ///
    /// 经验值：`0.05–0.2`（约 5–20 步跑完参考荷载）。太小则步数浪费，太大则
    /// 首步就要折半。必须为有限正值。
    pub psi: f64,
    /// 是否自适应调整弧长（默认 `true`；`false` 时全程用初始半径）。
    pub adaptive: bool,
}

impl Default for ArcLengthOptions {
    fn default() -> Self {
        Self {
            max_steps: 100,
            max_iter: 50,
            tol: 1e-8,
            psi: 0.1,
            adaptive: true,
        }
    }
}

/// 路径上的一个**已收敛**点（完整状态 + 诊断）。
#[derive(Debug, Clone)]
pub struct ArcLengthPoint {
    /// 载荷因子 `λ`（外荷载 = `λ·F_ref`）。
    ///
    /// 越过极限点后**可以下降**、甚至可以反号 —— 这是弧长法与载荷控制最本质的
    /// 区别，也是"没有跳支"的直接证据。
    pub load_factor: f64,
    /// 总自由度位移向量（长度 = `Model::n_dofs()`；被约束分量为 0）
    pub displacements: Vec<f64>,
    /// 反力（仅被约束自由度非零；`R = f_int − λ·f_applied`，与线性路径同口径：
    /// `f_int` 含 `−f_equiv`，等效节点荷载不参与反力平衡）
    pub reactions: Vec<f64>,
    /// **弹簧力** `k·u`（长度 = 总自由度数；仅弹簧支座自由度非零，口径同
    /// [`crate::nonlinear::NonlinearResult::spring_forces`]：与位移同号 =
    /// 结构作用在地面上的力）。
    pub spring_forces: Vec<f64>,
    /// 该构形下的逐单元局部端力（口径同 [`ElementForces`]）
    pub element_forces: Vec<ElementForces>,
    /// 该增量步的 Newton 迭代次数
    pub iterations: usize,
    /// 该构形切线刚度 `K_t` 的负主元数（= 负特征值个数，口径同
    /// [`crate::nonlinear::NonlinearResult::negative_pivots`]）
    pub negative_pivots: usize,
}

/// 弧长法结果：一条**连续**的平衡路径。
#[derive(Debug, Clone)]
pub struct ArcLengthResult {
    /// 路径点，`path[0]` 是初始未变形状态（λ = 0，u = 0）。
    ///
    /// 因此 `path.len() == steps + 1`。带初始点是为了让调用方**不必**自己补
    /// 原点就能直接画 `λ–u` 曲线，也让连续性判据覆盖"从 0 出发"的第一段。
    pub path: Vec<ArcLengthPoint>,
    /// **每个路径点对应的最小单元内变量快照**（长度 = `path.len()`）。
    ///
    /// `step_states[k]` 是求解出 `path[k]` 的那一步**开始前**的已提交状态
    /// （`k = 0` 为分析开始时的初始状态）。只含有历史变量的单元；初始状态为零
    /// 的单元省略。恢复第 `k` 个路径点的端力/反力时，先导入 `step_states[k]`
    /// （自动局部基与自动约束由 `step_states[0]` 判定），再按
    /// `path[k].displacements`、`path[k].load_factor` 做一次 `set_trial`，与
    /// 求解时同口径；完整端力/应力场不在这里重复保存。
    ///
    /// 失败/未收敛的尝试步不产生路径点，因此不会出现在这里；`path` 与
    /// `step_states` 始终一一对齐（含初始点）。
    pub step_states: Vec<Vec<ElementState>>,
    /// 是否完成了请求的 `max_steps` 步。
    ///
    /// 注意：**不是**"收敛到 λ = 1"——弧长法没有目标载荷因子，它只负责把路径
    /// 追踪 `max_steps` 步。某步折半 `MAX_CUTBACKS` 次仍不收敛时提前结束并置
    /// `false`，此时 `path` 里**已收敛的点仍然有效**（可用），原因见
    /// [`Self::failure`]。
    pub converged: bool,
    /// 成功的增量步数（= `path.len() − 1`）
    pub steps: usize,
    /// Newton 迭代总次数
    pub total_iterations: usize,
    /// 耗时（ms）
    pub total_ms: f64,
    /// 载荷因子尺度 `ψ = ‖K₀⁻¹F_ref‖`（球面约束里 λ 的折算长度）
    pub arc_scale: f64,
    /// 初始弧长半径 `Δs₀ = psi·ψ·√2`
    pub initial_radius: f64,
    /// 每个成功步**实际使用**的弧长半径 `Δs_k`（长度 = `steps`，自适应历史）
    pub arc_lengths: Vec<f64>,
    /// 每步每迭代的相对残差 `‖R‖/max(‖λF‖, ‖f_int‖)`（长度 = `steps`）
    pub residual_history: Vec<Vec<f64>>,
    /// 是否检测到失稳：负主元数在路径上增加过（跨过极限点的切线判据）
    pub instability_detected: bool,
    /// **末态弹簧力** `k·u`（长度 = 总自由度数；口径同
    /// [`crate::nonlinear::NonlinearResult::spring_forces`]）。
    ///
    /// 恒等于 `path.last().spring_forces`；逐点弹簧力见
    /// [`ArcLengthPoint::spring_forces`]。
    pub final_spring_forces: Vec<f64>,
    /// 路径上的**载荷极限点**在 `path` 里的下标（`λ` 的局部极大）。
    ///
    /// 含反向后的极小（`λ` 的局部极小）**不**列入；判断下降段/二次上升请看
    /// [`Self::path`] 的 `load_factor` 序列。
    pub limit_points: Vec<usize>,
    /// 失败（未收敛）的尝试步总数（每次失败后弧长折半重试）
    pub failed_attempts: usize,
    /// 至少折半重试过一次的**成功步**数
    pub retried_steps: usize,
    /// 使用"无实根→线性化根"回退的步数（球面未严格达成；半径达成率会偏离 1）
    pub fallback_steps: usize,
    /// 提前结束（`converged = false`）时的可操作原因
    pub failure: Option<String>,
}

// ---------------------------------------------------------------------------
// 内部：装配
// ---------------------------------------------------------------------------

/// 一次试探装配的结果（自由自由度上的 K_t、f_int，可选的全量内力/端力）。
struct Assembled {
    k: CooAssembler,
    /// 自由自由度上的**装配内力 K·u**（已把单元 tangent 扣掉的 `f_equiv` 加回；
    /// 见 [`assemble`] 的注释）。残差 `R = λ·F_ref − fint` 用它。
    fint: Vec<f64>,
    /// 机器精度下可分辨的最小力（口径同 [`crate::nonlinear`] 的 `TrialSystem::noise`）
    noise: f64,
    /// 全自由度内力（`want_forces = true` 时给出；用于反力）
    fint_all: Option<Vec<f64>>,
    /// 逐单元局部端力（`want_forces = true` 时给出）
    forces: Option<Vec<ElementForces>>,
    /// `∂f_int/∂λ`（自由自由度上）：悬链线比例单元荷载随 λ 变化产生的内力导数，
    /// 作为弧长切线载荷方向 `F_ref − ∂f_int/∂λ` 的修正项。
    dfint_dlam: Vec<f64>,
}

/// 一次试探装配：`set_trial(ctx(u))` → `tangent()`。
///
/// 与 `nonlinear::assemble_trial` 同一套口径（噪声地板、单元状态协议），额外
/// 支持可选的全量内力/端力恢复，避免每个收敛点再跑一遍
/// [`crate::analysis::recover_element_forces`]。
fn assemble(
    model: &Model,
    u: &[f64],
    lam: f64,
    free: &[usize],
    free_of: &[usize],
    want_forces: bool,
    rotation: &crate::analysis::NonlinearRotation,
) -> Result<Assembled> {
    let nf = free.len();
    let est_per_elem = (model.ndf * (2 * model.ndf + 1)).max(4);
    let mut k = CooAssembler::with_capacity(nf, model.elements.len().saturating_mul(est_per_elem));
    let mut fint = vec![0.0f64; nf];
    let mut dfint_dlam = vec![0.0f64; nf];
    let mut fint_all = if want_forces {
        Some(vec![0.0f64; model.n_dofs()])
    } else {
        None
    };
    let mut forces = if want_forces {
        Some(Vec::with_capacity(model.elements.len()))
    } else {
        None
    };
    let mut noise_scale = 0.0f64;
    // P4.2：`u` 是方程基（倾斜纯板/纯膜的自动局部基）位移；单元只认全局位移。
    let u_global_storage;
    let u_global: &[f64] = if rotation.has_any {
        u_global_storage = crate::analysis::rotate_dof_to_global(&rotation.rot, model.ndf, u);
        &u_global_storage
    } else {
        u
    };
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: u_global,
            dof_index: &dof_index,
        };
        // 弧长法的 λ 是未知量：悬链线比例单元荷载必须随 λ 更新，且切线载荷
        // 方向需要 ∂f_int/∂λ（见 Ctx::assemble 的用法）。
        el.set_load_factor(lam);
        el.set_trial(&ctx)?;
        let (kl_global, fl_global) = el.tangent(&ctx)?;
        let df_lam_global = el.load_factor_derivative(&ctx)?;
        let df_lam_rot = if rotation.has_any {
            crate::analysis::rotate_element_vector(
                model,
                el.as_ref(),
                &rotation.rot,
                &df_lam_global,
                dof_index.len(),
            )?
        } else {
            None
        };
        let df_lam: &[f64] = df_lam_rot.as_deref().unwrap_or(&df_lam_global);
        let kl_rot = if rotation.has_any {
            crate::analysis::rotate_element_stiffness(
                model,
                el.as_ref(),
                &rotation.rot,
                &kl_global,
                dof_index.len(),
            )?
        } else {
            None
        };
        let fl_rot = if rotation.has_any {
            crate::analysis::rotate_element_vector(
                model,
                el.as_ref(),
                &rotation.rot,
                &fl_global,
                dof_index.len(),
            )?
        } else {
            None
        };
        let kl: &[f64] = kl_rot.as_deref().unwrap_or(&kl_global);
        let fl: &[f64] = fl_rot.as_deref().unwrap_or(&fl_global);
        // ⚠️ 装配内力 = **K·u**：把单元 `tangent()` 扣掉的等效节点荷载加回来。
        //
        // `Element::tangent` 按 trait 约定返回 `f_int = K·u − f_equiv`（线性路径
        // 靠它恢复端力/反力），而弧长残差是
        //     R = λ·F_ref − f_int_assembled，F_ref = f_applied + f_equiv。
        // 若直接用 `fl`，同一份 `f_equiv` 在 R 中出现两次（净系数 λ+1，λ=1 时
        // pressure / udl / 温度被算两遍，路径与极限点都被扭曲）。这里补回
        // `f_equiv`，使 `fint == K·u`；见
        // `docs/audit-nonlinear-load-double-counting.md`。
        //
        // ⚠️ 只补给**残差**：`fint_all` 与逐单元端力按当前载荷因子 λ 恢复为
        // `K·u − λ·f_equiv = fl_global + (1 − λ)·f_equiv_global`（全局基），
        // 保证 `λ = 0` 时零荷载端力/反力精确为零、`λ = 1` 时与线性路径逐位一致。
        let f_equiv_global = el.nonlinear_equivalent_nodal_loads(&ctx)?;
        let f_equiv_rot = if rotation.has_any {
            crate::analysis::rotate_element_vector(
                model,
                el.as_ref(),
                &rotation.rot,
                &f_equiv_global,
                dof_index.len(),
            )?
        } else {
            None
        };
        let f_equiv: &[f64] = f_equiv_rot.as_deref().unwrap_or(&f_equiv_global);
        let m = dof_index.len();
        // 单元自身尺度：几何尺寸 L_e 与位移幅值（噪声地板，见 nonlinear.rs）
        let mut l_e = 0.0f64;
        for a in 0..coords.len() {
            for b in (a + 1)..coords.len() {
                let d = [
                    coords[b][0] - coords[a][0],
                    coords[b][1] - coords[a][1],
                    coords[b][2] - coords[a][2],
                ];
                l_e = l_e.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
            }
        }
        let mut u_e = 0.0f64;
        let mut k_e = 0.0f64;
        for a in 0..m {
            u_e = u_e.max(u_global[dof_index[a]].abs());
            for b in 0..m {
                k_e = k_e.max(kl[a * m + b].abs());
            }
        }
        noise_scale = noise_scale.max(k_e * (l_e + u_e));
        let f_phys_global_owned: Option<Vec<f64>> = if want_forces
            && (lam - 1.0).abs() != 0.0
            && f_equiv_global.iter().any(|&v| v != 0.0)
        {
            let scale = 1.0 - lam;
            let mut v = fl_global.clone();
            for a in 0..m {
                if f_equiv_global[a] != 0.0 {
                    v[a] += scale * f_equiv_global[a];
                }
            }
            Some(v)
        } else {
            None
        };
        let f_phys_global: &[f64] = f_phys_global_owned.as_deref().unwrap_or(&fl_global);
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa != usize::MAX {
                // 无等效荷载（`f_equiv[a] == 0.0`）时跳过加法 ⇒ 逐位一致。
                if f_equiv[a] != 0.0 {
                    fint[fa] += fl[a] + f_equiv[a];
                } else {
                    fint[fa] += fl[a];
                }
            }
            if let Some(all) = fint_all.as_mut() {
                // 反力口径（全局基）：`K·u − λ·f_equiv`（与 `nonlinear_reactions` 全局基一致）。
                all[dof_index[a]] += f_phys_global[a];
            }
            if fa != usize::MAX {
                dfint_dlam[fa] += df_lam[a];
            }
            for b in 0..m {
                let fb = free_of[dof_index[b]];
                if fa != usize::MAX && fb != usize::MAX && fa >= fb {
                    k.add(fa, fb, kl[a * m + b]);
                }
            }
        }
        if let Some(list) = forces.as_mut() {
            list.push(ElementForces {
                element_id: el.id(),
                local: el.local_end_forces(&ctx, f_phys_global)?,
            });
        }
    }
    // 节点弹簧：残差加 `k·u`、切线对角加 `k`（仅自由自由度）
    add_spring_terms(model, u, free_of, &mut fint, &mut k);
    Ok(Assembled {
        k,
        fint,
        noise: 64.0 * f64::EPSILON * noise_scale,
        fint_all,
        forces,
        dfint_dlam,
    })
}

// ---------------------------------------------------------------------------
// 内部：小工具
// ---------------------------------------------------------------------------

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// 二次方程 `a·δλ² + b·δλ + c = 0` 的取根（球面弧长约束）。
///
/// 返回 `(δλ, 是否回退)`；`回退 = true` 表示判别式 `< 0`，改用 Newton 线性化根
/// （`b ≈ 0` 时取顶点 `−b/(2a)`），此时该步最终点可能偏离球面。
///
/// ## 取根规则（两步）
///
/// 1. **方向一致**：排除使本步总载荷增量**反号**的根（`δλ·Δλ_pred < 0`）。
///    该根是球面另一侧的交点（Crisfield 的 trivial root）：沿它走会把路径拉回
///    已走过的分支，或者在极限点附近让迭代在上升/下降两条分支之间来回跳。
///    `Δλ_pred` 来自本步切向预测（切向在越过极限点后自动反号），所以"下降段"
///    不需要额外分支判断；
/// 2. **离 Newton 线性化根最近**：两根方向都一致（或都不一致）时，取离
///    `δλ_N` 最近的根。`δλ_N` 是对**增广系统**（平衡 + 球面约束）做一次 Newton
///    得到的修正量：
///
///    ```text
///      δλ_N = −(½g + Δu·δu_R) / (Δu·δu_F + ψ²Δλ) ,  g = ‖Δu‖² + ψ²Δλ² − Δs²
///    ```
///
///    极限点附近 `δu_F = K⁻¹F → ∞`，但分母同比放大 ⇒ `δλ_N` 条件数良好，
///    能稳定地指向"正确分支上的那一小步"；二次方程的两个根则分别落在球面与
///    两条分支的交点上。实测（两杆浅拱）：直接取离 `−c/b` 最近的根会在极限点
///    附近反复停滞，迭代总数为 Newton 口径的 **4 倍以上**；取离 `δλ_N` 最近的
///    根则 150 步仅 289 次迭代。
///
/// 二次方程用**数值稳定形式**求根（`q = −½(b+sign(b)√D)`，小根取 `c/q`）：
/// 极限点附近 `b` 极大，直接 `(−b ± √D)/(2a)` 会灾难性抵消。
///
/// 返回的根**严格满足球面约束**（判别式 ≥ 0 时），因此收敛点落在弧长球面上；
/// `δλ_N` 只参与"选哪个根"，不参与球面达成。
fn pick_dlam(a: f64, b: f64, c: f64, dlam_pred: f64, dlam_newton: f64) -> (f64, bool) {
    debug_assert!(a > 0.0, "球面约束的二次项系数 a = ‖δu_F‖² + ψ² 必须为正");
    let disc = b * b - 4.0 * a * c;
    if !disc.is_finite() || disc < 0.0 {
        // 无实根：球面与线性化平衡流形不相交。用 Newton 线性化根
        // （b ≈ 0 时退化为二次函数顶点）。
        let fallback = if dlam_newton.is_finite() {
            dlam_newton
        } else if b.abs() > 1e-300 {
            -c / b
        } else {
            -b / (2.0 * a)
        };
        return (fallback, true);
    }
    // **数值稳定的二次求根**：直接算 `(−b ± √D)/(2a)` 在极限点附近会灾难性
    // 抵消 —— 那里 `δu_F = K⁻¹F` 极大，`a ~ ‖δu_F‖²`、`b ~ δu_F`、`c ~ Δs²`，
    // 两个根相差 ~‖δu_F‖ 量级，小根由两个巨大数相减得到，精度几乎全丢
    // （实测：极限点上残差卡在 1e-7 的 2-循环，弧长被迫缩到 1e-5 才收敛）。
    // 用 `q = −½(b + sign(b)√D)`，小根取 `c/q`，避免抵消。
    let sq = disc.sqrt();
    let q = -0.5 * (b + if b >= 0.0 { sq } else { -sq });
    let (r1, r2) = if q != 0.0 {
        (q / a, c / q)
    } else {
        let r = -b / (2.0 * a);
        (r, r)
    };
    let forward1 = r1 * dlam_pred > 0.0;
    let forward2 = r2 * dlam_pred > 0.0;
    match (forward1, forward2) {
        (true, false) => (r1, false),
        (false, true) => (r2, false),
        // 两根同向（或同反向）：取离 Newton 线性化根最近的
        _ => {
            if (r1 - dlam_newton).abs() <= (r2 - dlam_newton).abs() {
                (r1, false)
            } else {
                (r2, false)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 内部：一步的尝试
// ---------------------------------------------------------------------------

/// 求解上下文（借用模型/自由度布局/参考荷载）。
struct Ctx<'a> {
    model: &'a Model,
    free: &'a [usize],
    free_of: &'a [usize],
    /// P4.2：自动结点局部基（倾斜纯板/纯膜）
    rotation: &'a crate::analysis::NonlinearRotation,
    /// P4.2：被零刚度自动约束的全局自由度（与显式支座同口径参与反力）
    auto_fixed: &'a [bool],
    /// 自由自由度上的参考荷载 `F_ref = f_applied + f_equiv`
    f_ref: &'a [f64],
    /// 全自由度上的**真实外力** `f_applied`（反力用；不含等效节点荷载）
    f_applied_all: &'a [f64],
    f_ref_norm: f64,
    /// 载荷因子尺度 ψ
    psi: f64,
    nf: usize,
    /// 复用的节点级 AMD 置换 + `LDLᵀ` 超节点符号分析缓存
    solver: std::cell::RefCell<CachedLdlt>,
}

impl<'a> Ctx<'a> {
    fn assemble(&self, u: &[f64], lam: f64, want_forces: bool) -> Result<Assembled> {
        assemble(
            self.model,
            u,
            lam,
            self.free,
            self.free_of,
            want_forces,
            self.rotation,
        )
    }
}

/// 一个成功步的完整数据。
struct StepData {
    /// 总自由度位移
    u: Vec<f64>,
    lam: f64,
    iters: usize,
    hist: Vec<f64>,
    /// 达成半径 `sqrt(‖Δu‖² + ψ²Δλ²)`（回退步可能小于请求的 Δs）
    achieved_radius: f64,
    /// `None` = 收敛构形的切线奇异到不可分解（稳定性边界）
    negative_pivots: Option<usize>,
    reactions: Vec<f64>,
    spring_forces: Vec<f64>,
    element_forces: Vec<ElementForces>,
}

/// 一步失败的原因（调用方据此折半重试或停止）。
enum StepFailure {
    /// 迭代次数用尽
    MaxIterations,
    /// 残差停滞（连续多次不再下降）—— 极限点附近的典型表现
    Stagnation,
    /// 切线刚度分解失败（奇异/非正定）
    SingularTangent,
    /// 首个迭代时球面与线性化平衡流形无交点（半径过大）
    NoRealRoot,
    /// 收敛点相对上一步**倒退**（相邻增量夹角 > 90°）—— 步长跨过了尖锐折返点，
    /// 收敛到了身后的分支；折半重试
    Reversal,
}

/// 失败步的完整信息（含已消耗的迭代数，便于诚实统计总代价）。
struct FailedStep {
    reason: StepFailure,
    iters: usize,
}

/// 从 `(u_start, lam_start)` 出发、以弧长 `ds` 尝试走一步。
///
/// 成功时返回 `StepData`（**尚未 commit 单元状态**，由调用方决定）；失败时
/// 调用方负责 `revert`。本函数不修改 `u_start`（内部拷贝）。
fn attempt_step(
    cx: &Ctx,
    u_start: &[f64],
    lam_start: f64,
    ds: f64,
    prev: Option<(&[f64], f64)>,
    opts: &ArcLengthOptions,
) -> Result<std::result::Result<StepData, FailedStep>> {
    let nf = cx.nf;
    let mut u = u_start.to_vec();
    let mut lam = lam_start;

    // ---------- 预测步 ----------
    // 切向 (u_t, 1)：解 K_t·u_t = F_ref。用上一步增量方向判定"继续向前"
    // （越过极限点后 u_t 在零空间模态上的分量反号，λ 分量随之反号）。
    let start = cx.assemble(u_start, lam_start, false)?;
    let (du_pred, dlam_pred) = {
        let mut du_pred: Option<Vec<f64>> = None;
        let mut dlam_pred = 0.0f64;
        let (cp, ri, vals) = start.k.into_csc();
        if nf > 0 {
            let mut solver = cx.solver.borrow_mut();
            if let Ok(factors) = solver.factorize(nf, &cp, &ri, &vals) {
                // 切线载荷方向 = F_ref − ∂f_int/∂λ（悬链线比例单元荷载随 λ 变化）。
                let mut ut: Vec<f64> = (0..nf).map(|i| cx.f_ref[i] - start.dfint_dlam[i]).collect();
                if solver.solve(&factors, &mut ut).is_ok() && ut.iter().all(|v| v.is_finite()) {
                    let ut2 = dot(&ut, &ut);
                    // 与上一步增量（尺度内积）同向；首步取 λ 增大方向。
                    let mut s = 1.0f64;
                    if let Some((du_prev, dlam_prev)) = prev {
                        let dir = dot(&ut, du_prev) + cx.psi * cx.psi * dlam_prev;
                        if dir < 0.0 {
                            s = -1.0;
                        }
                    }
                    let dl = s * ds / (ut2 + cx.psi * cx.psi).sqrt();
                    du_pred = Some(ut.iter().map(|v| dl * v).collect());
                    dlam_pred = dl;
                }
            }
        }
        match du_pred {
            Some(d) => (d, dlam_pred),
            None => {
                // 切向奇异（极限点正上方）：退化为"沿上一步方向"预测。
                // 首步没有上一步方向可借 ⇒ 初始切线奇异，无法起步。
                match prev {
                    Some((du_prev, dlam_prev)) => {
                        let r = (dot(du_prev, du_prev) + cx.psi * cx.psi * dlam_prev * dlam_prev)
                            .sqrt();
                        if !(r.is_finite() && r > 0.0) {
                            return Err(FemError::Invalid(
                                "弧长法：上一步增量为零/非有限，无法建立预测步".into(),
                            ));
                        }
                        let s = ds / r;
                        (
                            du_prev.iter().map(|v| s * v).collect::<Vec<f64>>(),
                            s * dlam_prev,
                        )
                    }
                    None => {
                        return Err(FemError::Invalid(
                            "弧长法：未变形构形的切线刚度奇异/非正定，无法建立首个预测步。\
                             请检查约束是否充分（是否存在机构自由度）、荷载是否施加在自由自由度上"
                                .into(),
                        ))
                    }
                }
            }
        }
    };
    for i in 0..nf {
        u[cx.free[i]] += du_pred[i];
    }
    lam += dlam_pred;

    // ---------- Newton 修正 ----------
    let mut hist: Vec<f64> = Vec::new();
    let mut iters = 0usize;
    let mut r_best = f64::INFINITY;
    let mut converged = false;
    for it in 0..opts.max_iter {
        let sys = cx.assemble(&u, lam, false)?;
        // 残差 R = λ·F_ref − f_int_assembled（`F_ref = f_applied + f_equiv`；
        // `sys.fint` 是装配内力 **K·u**，`assemble` 已把单元 tangent 扣掉的
        // `f_equiv` 加回，故 `f_equiv` 净系数为 λ 而不是 λ+1）。
        let mut r = vec![0.0f64; nf];
        for i in 0..nf {
            r[i] = lam * cx.f_ref[i] - sys.fint[i];
        }
        let rnorm = norm(&r);
        let fint_norm = norm(&sys.fint);
        let fscale = (lam * cx.f_ref_norm).abs().max(fint_norm);
        let rel = if fscale > 0.0 { rnorm / fscale } else { 0.0 };
        hist.push(rel);
        // 收敛判据 = 相对残差 + 机器精度地板（口径同 solve_static_nonlinear）
        let tol_abs = (opts.tol * fscale).max(sys.noise);
        if rnorm <= tol_abs {
            converged = true;
            break;
        }
        // 停滞检测：极限点附近球面与平衡路径的交点成对出现，二次方程的取根会
        // 在两点间来回（残差 2-循环）。继续迭代只会烧掉 max_iter，**尽早折半**
        // 才是正确响应（半径越小、两条分支越靠近，最终能收敛）。
        if it >= STAGNATION_MIN_ITER {
            if rel < r_best {
                r_best = rel;
            } else if rel > STAGNATION_RATIO * r_best {
                return Ok(Err(FailedStep {
                    reason: StepFailure::Stagnation,
                    iters,
                }));
            }
        }
        // 双右端回代：K_t·δu_R = R, K_t·δu_F = F_ref（复用超节点符号分析与回代工作区）
        let (cp, ri, vals) = sys.k.into_csc();
        let mut solver = cx.solver.borrow_mut();
        let factors = match solver.factorize(nf, &cp, &ri, &vals) {
            Ok(f) => f,
            Err(_) => {
                return Ok(Err(FailedStep {
                    reason: StepFailure::SingularTangent,
                    iters,
                }))
            }
        };
        let mut du_r = r;
        if solver.solve(&factors, &mut du_r).is_err() {
            return Ok(Err(FailedStep {
                reason: StepFailure::SingularTangent,
                iters,
            }));
        }
        // K_t·δu_F = F_ref − ∂f_int/∂λ（λ 是未知量；悬链线比例荷载随 λ 变）。
        let mut du_f: Vec<f64> = (0..nf).map(|i| cx.f_ref[i] - sys.dfint_dlam[i]).collect();
        if solver.solve(&factors, &mut du_f).is_err() {
            return Ok(Err(FailedStep {
                reason: StepFailure::SingularTangent,
                iters,
            }));
        }
        drop(solver);

        // 球面约束 → δλ 的二次方程
        let du_tot: Vec<f64> = cx.free.iter().map(|&g| u[g] - u_start[g]).collect();
        let dlam_tot = lam - lam_start;
        let p: Vec<f64> = du_tot.iter().zip(du_r.iter()).map(|(a, b)| a + b).collect();
        let a = dot(&du_f, &du_f) + cx.psi * cx.psi;
        let b = 2.0 * (dot(&p, &du_f) + cx.psi * cx.psi * dlam_tot);
        let c = dot(&p, &p) + cx.psi * cx.psi * dlam_tot * dlam_tot - ds * ds;
        // 线性化（Newton）约束根：对增广系统做一次 Newton
        //   g/2 + Δu·δu_R + δλ(Δu·δu_F + ψ²Δλ) = 0
        // 极限点附近 `δu_F = K⁻¹F` 极大但分母同比放大 ⇒ 这个根**条件数良好**，
        // 用它来从二次方程的两根里挑"沿正确分支"的那一个。
        let g = dot(&du_tot, &du_tot) + cx.psi * cx.psi * dlam_tot * dlam_tot - ds * ds;
        let denom = dot(&du_tot, &du_f) + cx.psi * cx.psi * dlam_tot;
        let dlam_newton = if denom.abs() > 1e-300 {
            -(0.5 * g + dot(&du_tot, &du_r)) / denom
        } else {
            0.0
        };
        let (dlam, fb) = pick_dlam(a, b, c, dlam_pred, dlam_newton);
        if fb && it == 0 {
            // 首迭代就无实根 ⇒ 半径过大，交给调用方折半（迭代中后段回退则继续）
            return Ok(Err(FailedStep {
                reason: StepFailure::NoRealRoot,
                iters,
            }));
        }
        if !dlam.is_finite() {
            return Ok(Err(FailedStep {
                reason: StepFailure::NoRealRoot,
                iters,
            }));
        }

        for i in 0..nf {
            u[cx.free[i]] += du_r[i] + dlam * du_f[i];
        }
        lam += dlam;
        iters += 1;
    }
    if !converged {
        return Ok(Err(FailedStep {
            reason: StepFailure::MaxIterations,
            iters,
        }));
    }

    // ---------- 方向守卫：收敛点必须"向前" ----------
    // 弧长球面在尖锐折返点附近可能与路径有三个交点（折返两侧 + 身后），
    // 二次方程取根只能保证"大致向前"，仍可能收敛到身后的点（实测 Lee 框架的
    // snap-back 折返点：路径会掉头沿原分支retrace，λ 又从 −9.5 爬回 18.6）。
    // 因此拿**相邻增量夹角**做最后一道守卫：与上一步增量反向（>90°）即拒绝。
    if let Some((du_prev, dlam_prev)) = prev {
        let du_now: Vec<f64> = cx.free.iter().map(|&g| u[g] - u_start[g]).collect();
        let dlam_now = lam - lam_start;
        let cos_num = dot(&du_now, du_prev) + cx.psi * cx.psi * dlam_now * dlam_prev;
        if cos_num < 0.0 {
            return Ok(Err(FailedStep {
                reason: StepFailure::Reversal,
                iters: iters + 1,
            }));
        }
    }

    // ---------- 收敛：全量内力/端力、负主元、达成半径 ----------
    let full = cx.assemble(&u, lam, true)?;
    let np = cx.solver.borrow_mut().negative_pivots(full.k, nf);
    let fint_all = full.fint_all.expect("want_forces 应给出全量内力");
    // P4.2：弹簧力在结点局部系 → 全局（无自动基时原样返回）。
    let spring_forces_v =
        crate::analysis::spring_forces_rotated(cx.model, &cx.rotation.rot, cx.rotation.has_any, &u);
    // 与线性路径（analysis.rs:183）同口径：反力只减**真实外力** `λ·f_applied`；
    // `fint_all` 为 `K·u − f_equiv`，等效节点荷载不参与反力平衡。有自动局部基
    // 的结点按整结点全局平衡输出。
    let reactions = crate::analysis::nonlinear_reactions(
        cx.model,
        &cx.rotation.rot,
        cx.rotation.has_any,
        cx.auto_fixed,
        &fint_all,
        cx.f_applied_all,
        lam,
        &spring_forces_v,
    );
    let du_final: Vec<f64> = cx.free.iter().map(|&g| u[g] - u_start[g]).collect();
    let dlam_final = lam - lam_start;
    let achieved_radius =
        (dot(&du_final, &du_final) + cx.psi * cx.psi * dlam_final * dlam_final).sqrt();
    Ok(Ok(StepData {
        u,
        lam,
        iters,
        hist,
        achieved_radius,
        negative_pivots: np,
        reactions,
        spring_forces: spring_forces_v,
        element_forces: full.forces.expect("want_forces 应给出端力"),
    }))
}

// ---------------------------------------------------------------------------
// 公共入口
// ---------------------------------------------------------------------------

/// **弧长法静力分析**（Crisfield 球面弧长 + 自适应 + 折半重试）。
///
/// ## 参数
///
/// * `model` —— 模型（单元状态协议与 [`crate::nonlinear::solve_static_nonlinear`] 一致）；
/// * `loads` —— **参考荷载** `F_ref`。弧长法的载荷因子 `λ` 是它的倍数：
///   实际荷载 = `λ·F_ref`，`λ` 可以大于 1、可以下降、可以反号；
/// * `opts` —— 见 [`ArcLengthOptions`]。
///
/// ## 返回
///
/// [`ArcLengthResult`]：一条从 `λ = 0` 出发的连续路径。`path[0]` 是初始点，
/// 之后每个点都是一个**已收敛**的平衡态（残差满足 `opts.tol`）。
///
/// ## 尺度 ψ 与初始弧长
///
/// ```text
///   ψ   = ‖K₀⁻¹·F_ref‖          （未变形构形的线弹性位移范数）
///   Δs₀ = psi·ψ·√2              （初始弧长半径）
///   首步预测：Δλ = Δs₀/√(‖u_t‖² + ψ²) = psi,  Δu = psi·u_t
/// ```
///
/// 因此 [`ArcLengthOptions::psi`] 就是"首个增量步的载荷因子"，与模型单位制无关。
///
/// ## 错误（`Err`，不是 `converged = false`）
///
/// * 没有自由自由度（全约束/全指定构形）—— 没有方程可解；
/// * 参考荷载在自由自由度上恒为 0 —— `ψ` 与预测方向都无法定义；
/// * **非零指定位移**（`Model::prescribe`）—— 弧长法要求比例加载的单一参考
///   荷载向量，指定位移按 λ 缩放会引入 λ–位移耦合项，破坏标准推导。请改用
///   载荷控制（[`crate::nonlinear::solve_static_nonlinear`]）或位移控制；
/// * 未变形构形切线奇异（机构、约束不足）—— 无法建立首个预测步；
/// * 单元 `tangent` 返回错误（退化单元等）。
///
/// 某一步折半 [`MAX_CUTBACKS`] 次仍不收敛时**不**报错：提前结束并返回
/// `converged = false` + 已收敛的路径（`failure` 说明原因）—— 已走通的那段
/// 路径是有效的，调用方通常还想用它。
///
/// ## 未变形构形的单元状态
///
/// 起点 `path[0]` 只做一次试探装配（`set_trial`）后立即 `revert`，**不** commit，
/// 因此不会覆盖调用方已有的已提交内变量。
pub fn solve_arc_length(
    model: &Model,
    loads: &Loads,
    opts: &ArcLengthOptions,
) -> Result<ArcLengthResult> {
    let t0 = Instant::now();
    let n = model.n_dofs();

    // 结点局部坐标轴：弧长法自建装配、约束处理写在**全局**自由度上，局部轴目前
    // 只在线性静力里实现 —— 显式拒绝（fail-closed）。
    crate::analysis::ensure_no_node_axes(model)?;
    // P4.1：纯板/纯膜只支持线性静力 + 模态（弧长法需要共旋板/膜，P4.2）。
    model.ensure_no_linear_plate_or_membrane("弧长法")?;
    model.ensure_no_tension_membrane("弧长法")?;
    // P5.1：实体单元只交付线性静力 + 模态（弧长法需要几何非线性实体，P5.2）。
    model.ensure_no_solid("弧长法")?;
    // P5.2b：几何非线性（hex8_tl）与材料非线性（hex8_j2）不能混用。
    model.ensure_no_mixed_solid_nonlinearity("弧长法")?;

    // 弹簧支座 + 位移约束的防御性断言（Model API 已双向拒绝）
    check_spring_constraint_conflicts(model)?;

    // ---------- 参数校验 ----------
    if !(opts.psi.is_finite() && opts.psi > 0.0) {
        return Err(FemError::Invalid(format!(
            "弧长法：psi 必须是有限正值（首个增量步的载荷因子），实际 {}",
            opts.psi
        )));
    }
    if !(opts.tol.is_finite() && opts.tol > 0.0) {
        return Err(FemError::Invalid(format!(
            "弧长法：tol 必须是有限正值，实际 {}",
            opts.tol
        )));
    }

    // ---------- 自由度分类（与 nonlinear 模块同口径） ----------
    // 混合释放（Conflict）是线性静力的合法铰接节点；弧长自由由度分类只处理
    // Active/Released，显式拒绝而不是漏掉刚度（fail-closed）。
    model.reject_mixed_release("弧长法")?;
    model.check_release_mechanisms()?;
    let states = model.dof_states()?;

    // **P4.2 自动结点局部基**（倾斜共旋纯板/纯膜）：与非线性静力同一套基。
    let rotation = crate::analysis::nonlinear_rotation(model)?;
    let ext = external_load(model, loads)?;
    // P4.2 零刚度自动约束：在方程基下判定，有荷载无传力路径 → INVALID_MODEL。
    let auto_fixed_dofs =
        crate::analysis::nonlinear_auto_constrained(model, &rotation, &ext.total())?;
    let mut auto_fixed = vec![false; n];
    for &d in &auto_fixed_dofs {
        auto_fixed[d] = true;
    }

    let mut free: Vec<usize> = Vec::new();
    let mut free_of = vec![usize::MAX; n];
    let mut prescribed: Vec<(usize, f64)> = Vec::new();
    for (pos, row) in states.iter().enumerate() {
        for (c, st) in row.iter().enumerate() {
            let d = model.dof_index(pos, c);
            if auto_fixed[d] {
                continue;
            }
            match model.constraint_value(pos, c) {
                Some(v) => {
                    if v != 0.0 {
                        prescribed.push((d, v));
                    }
                }
                None => {
                    // 与线性/非线性路径同口径：挂了弹簧的自由度必须进入方程组
                    if *st == DofState::Active || model.has_spring(pos, c) {
                        free_of[d] = free.len();
                        free.push(d);
                    }
                }
            }
        }
    }
    let nf = free.len();
    if nf == 0 {
        return Err(FemError::Invalid(
            "弧长法：没有自由自由度（全约束或全指定位移构形）。\
             请至少保留一个自由自由度，或改用位移控制"
                .into(),
        ));
    }
    if !prescribed.is_empty() {
        return Err(FemError::Invalid(format!(
            "弧长法不支持非零指定位移（模型里有 {} 个指定自由度）。\
             弧长法要求载荷是比例加载的单一参考向量 F_ref；指定位移按 λ 缩放会引入 \
             λ–位移耦合项，破坏标准弧长推导。请改用载荷控制（solve_static_nonlinear）\
             或位移控制（Model::prescribe + solve_static_nonlinear）",
            prescribed.len()
        )));
    }

    // ---------- 参考荷载与初始切向（定 ψ） ----------
    //
    // `F_ref` 是残差 RHS 的**总外荷载** `f_applied + f_equiv`（按 λ 缩放）；
    // 反力只减真实外力 `f_applied`（`Ctx::f_applied_all`），与线性路径同口径。
    // 有自动局部基时右端项/切向在方程基上，荷载先旋到局部基。
    let f_ext_all = ext.total();
    let f_ext_all_sys = if rotation.has_any {
        crate::analysis::rotate_dof_to_local(&rotation.rot, model.ndf, &f_ext_all)
    } else {
        f_ext_all.clone()
    };
    let f_ref: Vec<f64> = free.iter().map(|&g| f_ext_all_sys[g]).collect();
    let f_ref_norm = norm(&f_ref);
    for el in &model.elements {
        el.clear_staged_state();
    }
    // 每步开始前的最小内变量状态：恢复该路径点时先导入它，再按该点位移与
    // 载荷因子评估。`path[0]`（λ=0）对应分析开始时的状态。
    let mut pre_state = capture_element_states(model);
    struct ArcLengthLoadFactorGuard<'a>(&'a Model);
    impl Drop for ArcLengthLoadFactorGuard<'_> {
        fn drop(&mut self) {
            for el in &self.0.elements {
                el.set_load_factor(1.0);
            }
        }
    }
    let _load_factor_guard = ArcLengthLoadFactorGuard(model);
    let u0 = vec![0.0f64; n];
    let (psi, cached_perm) = {
        let sys0 = assemble(model, &u0, 0.0, &free, &free_of, false, &rotation)?;
        // 载荷方向包含悬链线比例单元荷载对 λ 的导数（若存在）：λ 在弧长法里
        // 是未知量，比例线荷载 / 集中荷载直接进入悬链线内力，必须进入切线。
        let f_dir: Vec<f64> = (0..nf).map(|i| f_ref[i] - sys0.dfint_dlam[i]).collect();
        let f_dir_norm = norm(&f_dir);
        if !(f_dir_norm.is_finite() && f_dir_norm > 0.0) {
            return Err(FemError::Invalid(
                "弧长法：参考荷载（含悬链线比例单元荷载对 λ 的导数）在自由自由度上\n\
                 恒为 0，无法确定载荷方向与弧长尺度 ψ"
                    .into(),
            ));
        }
        let (cp, ri, vals) = sys0.k.into_csc();
        let perm = fem_linalg::ordering::order_dofs_by_node(&free, model.ndf, &cp, &ri);
        let mut solver = CachedLdlt::new(perm);
        let factors = solver.factorize(nf, &cp, &ri, &vals).map_err(|e| {
            FemError::Invalid(format!(
                "弧长法：未变形构形的切线刚度奇异/非正定（{e}），无法建立首个预测步。\
                 请检查约束是否充分（是否存在机构自由度）、荷载是否施加在自由自由度上"
            ))
        })?;
        let mut ut = f_dir;
        solver.solve(&factors, &mut ut)?;
        for el in &model.elements {
            el.revert();
        }
        let s = norm(&ut);
        if !(s.is_finite() && s > 0.0) {
            return Err(FemError::Invalid(
                "弧长法：参考荷载下的线性位移为零，无法确定弧长尺度 ψ".into(),
            ));
        }
        (s, solver)
    };
    let ds0 = opts.psi * psi * std::f64::consts::SQRT_2;
    let ds_min = ds0 * RADIUS_MIN_RATIO;
    let ds_max = ds0 * RADIUS_MAX_RATIO;

    let cx = Ctx {
        model,
        free: &free,
        free_of: &free_of,
        rotation: &rotation,
        auto_fixed: &auto_fixed,
        f_ref: &f_ref,
        f_applied_all: &ext.applied,
        f_ref_norm,
        psi,
        nf,
        solver: std::cell::RefCell::new(cached_perm),
    };

    // ---------- 起点 path[0]（λ = 0，u = 0） ----------
    let initial_np = {
        let sys = cx.assemble(&u0, 0.0, true)?;
        let np = cx
            .solver
            .borrow_mut()
            .negative_pivots(sys.k, nf)
            .unwrap_or(0);
        let fint_all = sys.fint_all.expect("want_forces");
        let spring_forces_v =
            crate::analysis::spring_forces_rotated(model, &rotation.rot, rotation.has_any, &u0);
        let reactions = crate::analysis::nonlinear_reactions(
            model,
            &rotation.rot,
            rotation.has_any,
            &auto_fixed,
            &fint_all,
            &ext.applied,
            0.0,
            &spring_forces_v,
        );
        let point = ArcLengthPoint {
            load_factor: 0.0,
            displacements: u0.clone(),
            reactions,
            spring_forces: spring_forces_v,
            element_forces: sys.forces.expect("want_forces"),
            iterations: 0,
            negative_pivots: np,
        };
        for el in &model.elements {
            el.revert();
        }
        (np, point)
    };
    let (mut previous_np, initial_point) = initial_np;

    let mut path: Vec<ArcLengthPoint> = Vec::with_capacity(opts.max_steps + 1);
    path.push(initial_point);
    let mut step_states: Vec<Vec<ElementState>> = Vec::with_capacity(opts.max_steps + 1);
    step_states.push(pre_state.clone());
    let mut arc_lengths: Vec<f64> = Vec::with_capacity(opts.max_steps);
    let mut residual_history: Vec<Vec<f64>> = Vec::with_capacity(opts.max_steps);
    let mut total_iters = 0usize;
    let mut failed_attempts = 0usize;
    let mut retried_steps = 0usize;
    let mut cutbacks = 0usize;
    let mut fallback_steps = 0usize;
    let mut instability_detected = false;
    let mut failure: Option<String> = None;

    let mut u = u0;
    let mut lam = 0.0f64;
    let mut ds = ds0;
    let mut prev_dir: Option<(Vec<f64>, f64)> = None;
    let mut steps = 0usize;

    'steps: for _ in 0..opts.max_steps {
        let mut step_cutbacks = 0usize;
        // 本步失败过的最大半径：成功后把下一段半径压在它之下（×0.9），
        // 既能逼近"刚好能收敛"的最大步长，又不会立刻再撞墙。
        let mut last_fail_radius: Option<f64> = None;
        loop {
            // ⚠️ 每次重试都取**当前** ds（折半后必须用更小的半径重试）
            let ds_used = ds;
            let prev_borrow = prev_dir.as_ref().map(|(d, l)| (d.as_slice(), *l));
            match attempt_step(&cx, &u, lam, ds_used, prev_borrow, opts)? {
                Ok(data) => {
                    // 负主元：分解失败 ⇒ 切线奇异到不可分解 = 稳定性边界
                    let np = match data.negative_pivots {
                        Some(c) => c,
                        None => {
                            instability_detected = true;
                            previous_np
                        }
                    };
                    if np > previous_np {
                        instability_detected = true;
                    }
                    previous_np = np;
                    // 先记下本步开始前的已提交状态，再提交本步；恢复这一点时用
                    // 更新前的状态（与 `nonlinear` 的 step_states 同口径）。
                    step_states.push(pre_state.clone());
                    for el in &model.elements {
                        el.commit();
                    }
                    pre_state = capture_element_states(model);
                    let dlam_step = data.lam - lam;
                    let du_step: Vec<f64> = free.iter().map(|&g| data.u[g] - u[g]).collect();
                    // 达成半径偏离请求值时提示（球面回退步）
                    if (data.achieved_radius - ds_used).abs() > 0.05 * ds_used {
                        fallback_steps += 1;
                    }
                    path.push(ArcLengthPoint {
                        load_factor: data.lam,
                        displacements: if cx.rotation.has_any {
                            crate::analysis::rotate_dof_to_global(
                                &cx.rotation.rot,
                                cx.model.ndf,
                                &data.u,
                            )
                        } else {
                            data.u.clone()
                        },
                        reactions: data.reactions,
                        spring_forces: data.spring_forces,
                        element_forces: data.element_forces,
                        iterations: data.iters,
                        negative_pivots: np,
                    });
                    arc_lengths.push(ds_used);
                    residual_history.push(data.hist);
                    total_iters += data.iters;
                    steps += 1;
                    if step_cutbacks > 0 {
                        retried_steps += 1;
                    }
                    cutbacks = 0;
                    u = data.u;
                    lam = data.lam;
                    prev_dir = Some((du_step, dlam_step));
                    // 自适应：收敛快放大、慢缩小；本步失败过则把半径压在
                    // "失败半径 ×0.9" 之下（失败是半径过大导致 ⇒ 这是可用的上界）。
                    if opts.adaptive {
                        let it = data.iters.max(1) as f64;
                        let factor = (DESIRED_ITERATIONS / it)
                            .sqrt()
                            .clamp(SHRINK_MIN, GROWTH_MAX);
                        let mut next = ds * factor;
                        if let Some(dsf) = last_fail_radius {
                            next = next.min(0.9 * dsf);
                        }
                        ds = next.clamp(ds_min, ds_max);
                    }
                    break;
                }
                Err(fail) => {
                    for el in &model.elements {
                        el.revert();
                    }
                    total_iters += fail.iters;
                    failed_attempts += 1;
                    last_fail_radius = Some(ds);
                    cutbacks += 1;
                    step_cutbacks += 1;
                    ds *= 0.5;
                    if ds < ds_min || cutbacks > MAX_CUTBACKS {
                        let why = match fail.reason {
                            StepFailure::MaxIterations => format!(
                                "第 {} 步连续折半 {} 次仍不收敛（max_iter = {}）",
                                steps + 1,
                                cutbacks,
                                opts.max_iter
                            ),
                            StepFailure::Stagnation => format!(
                                "第 {} 步残差停滞（极限点附近球面向两侧分支来回），折半 {} 次仍未收敛",
                                steps + 1,
                                cutbacks
                            ),
                            StepFailure::SingularTangent => format!(
                                "第 {} 步切线刚度奇异到不可分解（可能恰在极限点/位移极限点）",
                                steps + 1
                            ),
                            StepFailure::NoRealRoot => format!(
                                "第 {} 步球面约束无实根（弧长半径缩小到 {:.3e} 仍不相交）",
                                steps + 1,
                                ds
                            ),
                            StepFailure::Reversal => format!(
                                "第 {} 步始终收敛到上一步身后的分支（sharp snap-back 折返点），                                 弧长半径缩小到 {:.3e} 仍无法向前",
                                steps + 1,
                                ds
                            ),
                        };
                        failure = Some(format!(
                            "{why}。已收敛的 {} 个路径点仍然有效；\
                             可减小 psi、增大 max_steps、或改用位移控制",
                            steps
                        ));
                        break 'steps;
                    }
                }
            }
        }
    }

    // ---------- 载荷极限点（λ 的局部极大） ----------
    let mut limit_points = Vec::new();
    for k in 1..path.len().saturating_sub(1) {
        let (a, b, c) = (
            path[k - 1].load_factor,
            path[k].load_factor,
            path[k + 1].load_factor,
        );
        if b > a && b >= c {
            limit_points.push(k);
        }
    }

    // 弧长法把 λ 留在末态路径点（未必是 1）；分析结束后把单元的载荷因子恢复
    // 到 1.0，避免污染同一模型上后续的线性 / 非线性分析（悬链线比例荷载按 λ
    // 缩放，若残留 λ≠1 会让后续分析少/多算荷载）。
    for el in &model.elements {
        el.set_load_factor(1.0);
    }

    Ok(ArcLengthResult {
        converged: failure.is_none() && steps == opts.max_steps,
        // 末态弹簧力 = 最后一个路径点的弹簧力（path 至少含初始点）
        final_spring_forces: path
            .last()
            .map(|p| p.spring_forces.clone())
            .unwrap_or_else(|| vec![0.0f64; n]),
        path,
        step_states,
        steps,
        total_iterations: total_iters,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
        arc_scale: psi,
        initial_radius: ds0,
        arc_lengths,
        residual_history,
        instability_detected,
        limit_points,
        failed_attempts,
        retried_steps,
        fallback_steps,
        failure,
    })
}

// ---------------------------------------------------------------------------
// 按路径点恢复
// ---------------------------------------------------------------------------

/// 按路径点恢复的弧长法结果（某个已收敛点的完整输出）。
///
/// 位移/载荷因子来自路径点本身；反力、弹簧力与端力由该点开始前的最小单元
/// 内变量快照 + 该点位移/载荷因子重新评估，口径与 [`solve_arc_length`] 一致。
#[derive(Debug, Clone)]
pub struct ArcLengthPointRecovery {
    /// 该路径点的载荷因子 `λ`。
    pub load_factor: f64,
    /// 该路径点的总自由度位移（全局分量）。
    pub displacements: Vec<f64>,
    /// 该路径点的支座反力（口径同 [`ArcLengthPoint::reactions`]）。
    pub reactions: Vec<f64>,
    /// 该路径点的弹簧力（口径同 [`ArcLengthPoint::spring_forces`]）。
    pub spring_forces: Vec<f64>,
    /// 该路径点的逐单元局部端力（顺序 = `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
}

/// 从保存的最小单元内变量恢复**某个弧长路径点**的完整结果。
///
/// `point` 是 **0 起的已收敛路径点下标**（与 `result.path` 一致；`0` 是
/// 初始点 `λ = 0`）。只恢复 `path` 中实际存在的已收敛点；失败/未收敛的尝试
/// 步没有路径点，因此不会被暴露。
///
/// `model` 必须是本次分析同一份**初始模型**（内部会调用
/// `restore_element_states`，先清掉模型上可能残留的上一轮求解状态）。
/// `loads` 是原分析的参考荷载。
pub fn recover_arc_length_point(
    model: &Model,
    loads: &Loads,
    result: &ArcLengthResult,
    point: usize,
) -> Result<ArcLengthPointRecovery> {
    if point >= result.path.len() {
        return Err(FemError::Invalid(format!(
            "弧长点恢复：点号 {} 越界（结果有 {} 个已收敛路径点）",
            point,
            result.path.len()
        )));
    }
    if result.step_states.len() != result.path.len() {
        return Err(FemError::Invalid(format!(
            "弧长点恢复：结果缺少与 {} 个路径点对应的最小状态快照（实际 {} 份）",
            result.path.len(),
            result.step_states.len()
        )));
    }
    let target = &result.path[point];
    if target.displacements.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "弧长点恢复：第 {} 个路径点位移长度 {} 与模型自由度数 {} 不符",
            point + 1,
            target.displacements.len(),
            model.n_dofs()
        )));
    }
    recover_arc_length_point_from_state(
        model,
        loads,
        &result.step_states[0],
        &result.step_states[point],
        &target.displacements,
        target.load_factor,
    )
}

/// [`recover_arc_length_point`] 的底层形式：直接给初始状态、该点开始前状态、
/// 目标位移和载荷因子。侧车/服务端在没有完整 `ArcLengthResult` 对象时使用它。
///
/// `initial_state` 是本次分析开始时的状态（用于判定自动局部基与自动约束）；
/// `previous_state` 是求解该路径点那一步开始前的已提交状态（初始点传
/// `initial_state` 即可）。两者都来自 [`ArcLengthResult::step_states`] 的对应帧。
pub fn recover_arc_length_point_from_state(
    model: &Model,
    loads: &Loads,
    initial_state: &[ElementState],
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
) -> Result<ArcLengthPointRecovery> {
    if displacements.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "弧长点恢复：位移长度 {} 与模型自由度数 {} 不符",
            displacements.len(),
            model.n_dofs()
        )));
    }
    if !load_factor.is_finite() {
        return Err(FemError::Invalid(format!(
            "弧长点恢复：载荷因子必须是有限数，实际 {load_factor}"
        )));
    }
    if !displacements.iter().all(|v| v.is_finite()) {
        return Err(FemError::Invalid("弧长点恢复：位移含非有限值".into()));
    }
    let _state_guard = crate::state::ModelStateGuard::new(model);
    // 自动局部坐标基与自动约束是在“分析初始状态”上判定的，不是当前步状态。
    restore_element_states(model, initial_state)?;
    let rotation = crate::analysis::nonlinear_rotation(model)?;
    let ext = external_load(model, loads)?;
    let f_ext_all = ext.total();
    let auto_fixed_list =
        crate::analysis::nonlinear_auto_constrained(model, &rotation, &f_ext_all)?;
    let mut auto_fixed = vec![false; model.n_dofs()];
    for dof in auto_fixed_list {
        if dof >= auto_fixed.len() {
            return Err(FemError::Dimension(format!(
                "弧长点恢复：自动约束自由度 {dof} 超出模型自由度 {}",
                auto_fixed.len()
            )));
        }
        auto_fixed[dof] = true;
    }

    restore_element_states(model, previous_state)?;
    // 静力速度恒为零；弧长法把 λ 作为未知量，单元内比例荷载必须按该点 λ 取值。
    for el in &model.elements {
        el.set_velocity(&vec![0.0; el.n_local()]);
        el.set_load_factor(load_factor);
    }

    let u_global = displacements;
    // 与求解收敛时的最后一次 set_trial 同口径：从该点开始前的已提交状态，
    // 对目标点位移做一次试探。有状态单元把试探结果缓存在单元内部，不能只
    // 调用 recover_element_forces（它只读 tangent 缓存）。
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: u_global,
            dof_index: &dof_index,
        };
        el.set_trial(&ctx)?;
    }

    let (f_int_all, element_forces) =
        crate::analysis::recover_element_forces_at_load_factor(model, u_global, load_factor)?;
    // `spring_forces_rotated` 接收方程基（自动局部基）位移；路径点存的是全局
    // 位移，先旋回局部方程基，避免有自动基的结点把弹簧力算错。
    let u_local: Vec<f64> = if rotation.has_any {
        crate::analysis::rotate_dof_to_local(&rotation.rot, model.ndf, u_global)
    } else {
        u_global.to_vec()
    };
    let spring_forces =
        crate::analysis::spring_forces_rotated(model, &rotation.rot, rotation.has_any, &u_local);
    let reactions = crate::analysis::nonlinear_reactions(
        model,
        &rotation.rot,
        rotation.has_any,
        &auto_fixed,
        &f_int_all,
        &ext.applied,
        load_factor,
        &spring_forces,
    );

    Ok(ArcLengthPointRecovery {
        load_factor,
        displacements: displacements.to_vec(),
        reactions,
        spring_forces,
        element_forces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 按生产代码的方式组装一次"首迭代"的二次方程，返回 `(a, b, c, δλ_N)`。
    ///
    /// `u_t` 是切向（`K⁻¹F`）、`du_r` 是残差修正、`dlam_pred` 是预测载荷增量；
    /// 球面半径取预测步实际达到的半径（首迭代 `c ≈ 2Δu·δu_R`，很小）。
    fn quad_for(u_t: &[f64], dlam_pred: f64, du_r: &[f64], psi: f64) -> (f64, f64, f64, f64) {
        let du_pred: Vec<f64> = u_t.iter().map(|v| dlam_pred * v).collect();
        let ut2 = dot(u_t, u_t);
        let a = ut2 + psi * psi;
        let ds2 = dot(&du_pred, &du_pred) + psi * psi * dlam_pred * dlam_pred;
        let p: Vec<f64> = du_pred
            .iter()
            .zip(du_r.iter())
            .map(|(x, y)| x + y)
            .collect();
        let b = 2.0 * (dot(&p, u_t) + psi * psi * dlam_pred);
        let c = dot(&p, &p) + psi * psi * dlam_pred * dlam_pred - ds2;
        // 首迭代：Δu = du_pred，g = 0
        let g = dot(&du_pred, &du_pred) + psi * psi * dlam_pred * dlam_pred - ds2;
        let denom = dot(&du_pred, u_t) + psi * psi * dlam_pred;
        let dlam_newton = if denom.abs() > 1e-300 {
            -(0.5 * g + dot(&du_pred, du_r)) / denom
        } else {
            0.0
        };
        (a, b, c, dlam_newton)
    }

    /// 首迭代：`Δλ_tot = Δλ_pred`、`c ≈ 0` 时，必须选中 `δλ ≈ 0` 的根，
    /// 而不是 `−2Δλ_pred` 的反向根（Crisfield trivial root）。
    #[test]
    fn pick_root_avoids_reversal() {
        let psi = 1.0;
        let u_t = [2.0f64, -1.0];
        let dlam_pred = 0.3;
        let du_r = [1e-9f64, 0.0];
        let (a, b, c, dlam_newton) = quad_for(&u_t, dlam_pred, &du_r, psi);
        let (dl, fb) = pick_dlam(a, b, c, dlam_pred, dlam_newton);
        assert!(!fb, "小残差时不应回退");
        assert!(
            dl.abs() < 1e-6,
            "应取 δλ≈0 的根（把点拉回球面），实际 {dl:.3e}"
        );
        // 反向根在 −2Δλ_pred 附近，绝不能被选中
        assert!((dl + 2.0 * dlam_pred).abs() > 0.1);
    }

    /// 越过极限点后 `Δλ_pred < 0`，取根规则同样不能选到"反向"（λ 增大）的根。
    #[test]
    fn pick_root_after_limit_point() {
        let psi = 1.0;
        let u_t = [1.0f64, 3.0];
        let dlam_pred = -0.2;
        let du_r = [-1e-9f64, 0.0];
        let (a, b, c, dlam_newton) = quad_for(&u_t, dlam_pred, &du_r, psi);
        let (dl, fb) = pick_dlam(a, b, c, dlam_pred, dlam_newton);
        assert!(!fb);
        assert!(dl.abs() < 1e-6, "下降段也应取 δλ≈0 的根，实际 {dl:.3e}");
        assert!(
            dlam_pred + dl < 0.0,
            "总增量应保持下降方向（实际 {:.3e}）",
            dlam_pred + dl
        );
    }

    /// 判别式 < 0 时回退到 Newton 线性化根，并标记 fallback。
    #[test]
    fn pick_root_falls_back_without_real_root() {
        let a = 2.0;
        let b = 1.0;
        let c = 10.0; // b² − 4ac = 1 − 80 < 0
        let newton = -0.25;
        let (dl, fb) = pick_dlam(a, b, c, 0.5, newton);
        assert!(fb);
        assert!((dl - newton).abs() < 1e-12, "应退回 Newton 线性化根");
    }

    /// 球面半径显著大于预测步时，两根都"向前" ⇒ 取离 Newton 根最近的根。
    #[test]
    fn pick_root_prefers_branch_near_newton_root() {
        let a = 6.0f64;
        let b = 3.6f64;
        let c = -0.46f64;
        let roots = {
            let sq = (b * b - 4.0 * a * c).sqrt();
            let q = -0.5 * (b + sq);
            (q / a, c / q)
        };
        let (near, _) = if (roots.0 - 0.1).abs() < (roots.1 - 0.1).abs() {
            (roots.0, roots.1)
        } else {
            (roots.1, roots.0)
        };
        let (dl, fb) = pick_dlam(a, b, c, 0.3, 0.1);
        assert!(!fb);
        assert!((dl - near).abs() < 1e-12);
    }
}
