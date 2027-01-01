//! **Newton–Raphson 非线性静力框架**（P4/P5 的公共地基）。
//!
//! ## 结构
//!
//! ```text
//! 载荷增量循环 λ: 0 → 1
//!   └─ Newton 迭代
//!        ├─ 对每个单元 set_trial(ctx(u)) → tangent() 给出一致切线 K_t 与内力 f_int
//!        ├─ 残差 R = λ·F_ext − f_int
//!        ├─ 收敛判据：‖R‖ ≤ tol·‖λF_ext‖  且  |ΔuᵀR| ≤ tol_e·|ΔuᵀλF_ext|
//!        ├─ 解 K_t Δu = R，u += Δu
//!        └─ 不收敛 → 回退单元状态与 u，**载荷增量折半重试**
//!     └─ 收敛 → 单元 commit()，推进到下一个增量
//! ```
//!
//! 单元状态协议见 [`crate::element::Element::set_trial`]：
//! 有状态的单元在 `set_trial` 里更新试探内变量，`commit` 接受、`revert` 丢弃。
//!
//! ## 稳定性诊断（负主元 / 跳支）
//!
//! 载荷控制下若给定荷载超过结构的极限荷载，主平衡路径上**不存在**解。本入口是
//! **载荷控制**（λ 是给定的），Newton 可能静默收敛到**跳跃后**的另一条平衡分支
//! （`Ok`、λ=1、残差小，但路径错误）。要**连续**跟踪越过极限点的路径请改用
//! 弧长法 [`crate::arclength::solve_arc_length`]（λ 变未知量、可下降/反号）。
//! 为让"能算但算错"在载荷控制的结果里可见：
//!
//! * 每个成功增量步收敛后，对切线刚度 `K_t` 做 `LDL^T` 分解，统计 `D` 的
//!   负主元数（= 负特征值个数）→ [`NonlinearResult::negative_pivots`]；
//! * 负主元数相对上一步增加 ⇒ 跨过极限点 → [`NonlinearResult::instability_detected`]；
//! * 载荷控制下失稳、或某步位移增量突跳（> 前一步的
//!   [`SNAP_JUMP_RATIO`] 倍）⇒ [`NonlinearResult::snap_through_suspected`]；
//! * λ 达到 1 且失稳 ⇒ [`NonlinearResult::warning`] 给出可操作文案。
//!
//! 这些字段**只读**、不改变求解结果（默认仍返回 `Ok`，保持向后兼容）；是否把
//! 疑似跳支判为致命由调用方决定。详见 [`NonlinearResult`] 的字段文档。
//!
//! ## 线性单元与几何非线性单元**可以混用**
//!
//! 装配的是**同一个残差** `R = λ·F_ext − Σf_int`：线性单元贡献
//! `f_int = K·u − f_equiv`（常数 K），共旋 / 塑性单元贡献当前构形下的内力。
//! 两者都是各自势能对位移的导数，因此混合模型的平衡方程仍然自洽，Newton 收敛到
//! 同一个势能驻点。这也是 **P-Delta** 建模的常用手法（近处构件用共旋、远处构件用线性）。
//!
//! ⚠️ **等效节点荷载 `f_equiv` 只在 RHS**：`Element::tangent` 按 trait 约定返回
//! `K·u − f_equiv`（线性路径靠它恢复端力/反力），但非线性装配器
//! `assemble_trial` 会把同一份 `f_equiv` **加回**内部力，使参与残差的是
//! `K·u`。于是 `R = λ·(f_applied + f_equiv) − K·u`，`f_equiv` 净系数为 λ。
//! 若装配时漏加（或反过来从 `external_load` 删掉 `f_equiv`），pressure / udl /
//! 温度会被算两遍或破坏荷载路径，见 `docs/audit-nonlinear-load-double-counting.md`。
//!
//! ## 指定位移（`Model::prescribe`）
//!
//! 非零指定位移按**同一条 λ 路径**线性加载：第 k 步把被指定自由度的值设为
//! `λ_k·v`。因此 `λ = 0` 时刻模型处于未变形状态，路径连续，可用于：
//!
//! * 支座沉降 / 强制位移；
//! * **刚体旋转客观性检验**：把整根悬臂的端部 6 个自由度按刚体旋转后的构型指定，
//!   内力必须为零（见 `tests/corotational_nonlinear_api.rs`）。
//!
//! ## 自由度筛选
//!
//! 进入方程组的自由自由度 = `DofState::Active` ∧ 未被约束，**或挂了节点弹簧**
//! （`Model::add_spring`：弹簧本身就是该自由度的刚度来源，即使没有单元使用它，
//! 例如半刚性连接的铰接端转动自由度）。`Unused`（无单元使用，如 3-DOF 模型里
//! 纯桁架节点的转角）与 `Released`（端部铰释放）且**没有弹簧**的自由度被剔除：
//! 前者方程恒为 0，后者内力恒为 0 —— 与线性路径的 `dof_states` 处理一致。
//!
//! ## 节点弹簧（弹性支座）
//!
//! 弹簧**不是单元**，但在非线性装配里与单元同等地进入平衡方程：
//!
//! ```text
//!   R = λF − (Σ_单元 f_int + K_s·u) ,   (K_s·u)[d] = k_d·u[d]
//!   K_t[d][d] += k_d
//! ```
//!
//! 只有**自由自由度**叠加弹簧；被约束/指定位移的自由度不叠加（`set_constraint`
//! 与 `add_spring` 双向拒绝"同自由度约束 + 弹簧"，求解入口另有防御性断言
//! [`crate::analysis::check_spring_constraint_conflicts`]）。
//! 弹簧力 `k·u`（结构作用在地面上）与反力 `−k·u` 的口径与线性路径一致，
//! 见 [`NonlinearResult::spring_forces`]。

use web_time::Instant;

use crate::analysis::{add_spring_terms, check_spring_constraint_conflicts, ElementForces};
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};
use crate::state::{capture_element_states, restore_element_states, ElementState};

/// 非线性求解选项。
#[derive(Debug, Clone)]
pub struct NonlinearOptions {
    /// 每个增量步最大 Newton 迭代次数
    pub max_iter: usize,
    /// 残差相对容差（相对当前载荷水平）
    pub tol: f64,
    /// 能量相对容差（`|ΔuᵀR| ≤ tol_e·|ΔuᵀλF|`）
    pub energy_tol: f64,
    /// 初始载荷增量步数
    pub load_steps: usize,
    /// 最大折半次数（超过则判定不收敛）
    pub max_cutbacks: usize,
}

impl Default for NonlinearOptions {
    fn default() -> Self {
        Self {
            max_iter: 30,
            tol: 1e-8,
            energy_tol: 1e-10,
            load_steps: 10,
            max_cutbacks: 8,
        }
    }
}

/// 单个**已收敛**载荷增量步的诊断快照（只读输出，不参与算法）。
///
/// 用于从**一次**求解恢复完整载荷-位移路径（基准测试/稳定性诊断）。
/// 折半重试的失败试探步不会出现在这里。
#[derive(Debug, Clone)]
pub struct StepSnapshot {
    /// 该步收敛后的载荷因子（外荷载与指定位移按同一 λ 缩放）
    pub load_factor: f64,
    /// 该步收敛后的**总自由度**位移向量（长度 = `Model::n_dofs()`）
    pub displacements: Vec<f64>,
    /// 该步的 Newton 迭代次数
    pub iterations: usize,
}

/// 位移增量突跳阈值：某步位移增量范数超过前一步的 `K` 倍即视为疑似跳支。
///
/// **取值依据（实测）**：
///
/// * 平滑平衡路径上，相邻载荷步的位移增量同量级。步长即使因自动折半再逐步
///   恢复，单步增量比最多到 2（恢复逻辑见 [`solve_static_nonlinear`]）；
/// * 极限点附近切线刚度 → 0 会让增量**连续**放大，但这是同一分支上的连续
///   放大；真正跨越到跳跃后分支时，位移会放大到前一步的十几倍以上；
/// * 本仓库实测（`tests/stability_detection.rs`）：两个真实的载荷控制跳支算例
///   （Williams 1.5·P_first、两杆浅拱 1.2·P_cr，各 30 步）的相邻增量比分别为
///   **19.9** 与 **18.9**；所有"不能误报"的路径（Lee 0.9·P_lim、30% 挠度悬臂、
///   线性/小荷载、位移控制路径）的相邻增量比均 **< 5**；
/// * 任务书建议 K = 20，但上述两个真实缺陷的比值恰好卡在 20 以下（上一增量
///   已因接近极限点而放大），K = 20 会漏报。取 **10**：仍比已观测的
///   "平滑放大"上限（< 5）高一倍，同时能抓住真实的跳支；
/// * 比值与步长有关（步越小、跳跃步的比值越大），所以它只是**辅助判据**；
///   主判据是切线刚度负主元（见 [`NonlinearResult::negative_pivots`]）。
///
/// 判据用**位移增量范数之比**（无量纲），因此与模型尺度、单位制无关；
/// 分母另有相对地板 [`SNAP_JUMP_REL_FLOOR`] 防止除零放大。
pub const SNAP_JUMP_RATIO: f64 = 10.0;

/// 位移增量相对地板：前一步增量小于当前位移范数的这个比例时，视为数值零，
/// 用该地板作分母。避免"前一步几乎没动、这一步动了 1e-8"被误判成跳支。
pub const SNAP_JUMP_REL_FLOOR: f64 = 1e-6;

/// 非线性求解结果。
///
/// ## 稳定性诊断（只读输出，不改变求解算法）
///
/// 载荷控制下，若用户给定的荷载超过结构极限荷载，主路径上**不存在**平衡解。
/// 本入口是载荷控制，Newton 可能"收敛"到跳跃后的另一条平衡分支并返回
/// `Ok`——结果位移有限、残差很小，但荷载-位移路径是错的。需要真实路径时改用
/// 弧长法 [`crate::arclength::solve_arc_length`]。为了不让这种错误静默通过，
/// 结果里附带四个诊断字段：
///
/// * [`Self::negative_pivots`]：逐增量步的切线刚度负主元数；
/// * [`Self::instability_detected`]：负主元数是否在加载过程中增加过；
/// * [`Self::snap_through_suspected`]：是否疑似跳支（负主元增加/位移突跳）；
/// * [`Self::warning`]：λ 达到 1 且失稳时的可操作文案。
///
/// **调用方（bio）应该怎么用**：`snap_through_suspected == true` 或
/// `warning.is_some()` 表示"这次结果可能落在跳跃后的分支，不能当作普通
/// 非线性结果使用"。求解器**不会**自动把它改成 `Err`（是否致命属于调用方
/// 的工程判断，某些场景下只需要跳跃后的稳定构形）；建议 bio 侧：
///
/// 1. 对静力设计结果，把 `snap_through_suspected == true` 判为**不可用**，
///    向用户给出明确提示（而不是展示位移云图）；
/// 2. 需要越过极限点的真实路径时，改用**指定位移控制**（位移单调的情形）
///    或弧长法 [`crate::arclength::solve_arc_length`]（λ 可下降，能追踪
///    snap-through / snap-back 的完整路径）；
/// 3. 对 `warning.is_some()` 的结果，至少同时检查
///    [`Self::step_history`] 的载荷-位移路径是否非单调。
#[derive(Debug, Clone)]
pub struct NonlinearResult {
    /// 位移（总自由度）
    pub displacements: Vec<f64>,
    /// 反力（被约束自由度与**弹簧支座**自由度非零；其余为 0）
    ///
    /// * 被约束自由度：`R = Σ f_int(单元) − λ·F_applied`，其中 `F_applied` 是
    ///   **真实外力**（集中荷载），**不含**单元分布荷载的等效节点荷载
    ///   `f_equiv`；`f_int(单元) = K·u − f_equiv`，因此与线性路径
    ///   [`crate::analysis::LinearResult::reactions`] 同口径；
    /// * 弹簧支座自由度：同一公式，由节点平衡化简为 `R = −k·u`
    ///   （地面通过弹簧作用在结构上的力），与线性路径 [`crate::analysis::LinearResult::reactions`]
    ///   同口径。
    pub reactions: Vec<f64>,
    /// **弹簧力** `k·u`（长度 = 总自由度数；仅弹簧支座自由度非零）。
    ///
    /// 符号：**与位移同号**，即**结构作用在弹簧/地面上**的力；与
    /// [`crate::analysis::LinearResult::spring_forces`] 同口径，
    /// 弹簧自由度上 `spring_forces[d] = −reactions[d]`。
    ///
    /// 弹簧不是单元，因此不出现在 [`Self::element_forces`] 里；该向量在
    /// **弹簧被真正纳入非线性装配**后才有意义（此前非线性路径静默忽略弹簧，
    /// 恒为零）。单位：平动 N、转动 N·m。
    pub spring_forces: Vec<f64>,
    /// **逐单元局部端力**（顺序 = `Model::elements`）
    ///
    /// 与线性路径同口径（见 [`ElementForces`]）；共旋梁柱/共旋桁架按**目标
    /// 构形局部坐标系**输出（变形后局部轴见 `Element::local_end_axes`），
    /// 其余无局部转角坐标的单元（线性桁架/索/壳/实体）仍为全局节点分量。
    pub element_forces: Vec<ElementForces>,
    /// 最终达到的载荷因子
    pub load_factor: f64,
    /// 成功的增量步数
    pub steps: usize,
    /// Newton 迭代总次数
    pub total_iterations: usize,
    /// **每步** Newton 迭代次数（长度 = `steps`；用于收敛性诊断）
    pub step_iterations: Vec<usize>,
    /// **每步每迭代**的相对残差历史 `‖R‖/‖λF_ext‖`（长度 = `steps`）。
    ///
    /// 第 `i` 个增量步的序列长度为 `step_iterations[i] + 1`：
    /// 第 0 项是**该步第一次迭代前**的残差（载荷增量刚加载完），末项是该步最后一次
    /// 迭代**开始时**的残差。残差判据触发时末项就是收敛残差；能量判据触发时，
    /// 末项是最后一次 Newton 修正之前的残差（修正后即判据退出）。
    ///
    /// ⚠️ 只有当 `load_steps` 足够、且没有折半重试时，"每次迭代 ≈ 一个数量级的
    /// 平方下降"才可直接从该序列读出（见 `tests/corotational_nonlinear_api.rs`）。
    pub residual_history: Vec<Vec<f64>>,
    /// **逐步诊断快照**（长度 = `steps`）：每个成功收敛的增量步记录
    /// `(载荷因子, 总位移向量, 迭代数)`，可直接拼出完整载荷-位移路径。
    ///
    /// 与 `step_iterations` 一一对应；失败/折半的试探步不记录。
    pub step_history: Vec<StepSnapshot>,
    /// **每个成功步开始前的已提交单元内变量**（长度 = `steps`）。
    ///
    /// 只含有历史变量的单元；初始状态为零的单元在快照中省略。恢复第 `k`
    /// 步的端力/应力时，先导入 `step_states[k]`，再用该步位移（及速度）做一次
    /// `set_trial`，与求解时同口径。完整端力/应力场不在这里重复保存。
    ///
    /// 对无自由自由度/参考预平衡产生的合成步，仍给出一个与 `step_history`
    /// 对齐的条目。
    pub step_states: Vec<Vec<ElementState>>,
    /// **每个成功增量步的切线刚度负主元数**（长度 = `steps`；0 = 稳定）。
    ///
    /// 读取方式：每次增量步收敛后，对当前构型的**一致切线刚度** `K_t` 做
    /// `LDL^T` 分解（[`fem_linalg::ldlt::Ldlt::factorize`]），取对角因子 `D` 中
    /// `d < 0` 的个数（[`fem_linalg::ldlt::Ldlt::diagonal`]，只读接口，未改动
    /// 数值算法）。由 Sylvester 惯性定理，换序不改变惯性，因此负主元数 =
    /// `K_t` 的负特征值个数：
    ///
    /// * `0` —— 当前构型稳定（`K_t` 正定）；
    /// * `> 0` —— 当前构型不稳定（`K_t` 不定/负定）；
    /// * 相对上一步**增加** —— 加载路径跨过了极限点。
    ///
    /// **为什么个别步取"收敛构型 ∪ 位移增量中点"的较大值**：载荷控制下若一个
    /// 增量步**一步跨过整个不稳定区间**，收敛构型可能已经重新落回稳定的远分支，
    /// 只看收敛构型会漏掉"这一步跨过了失稳"（两杆浅拱 1.2·P_cr 就是这样：
    /// 收敛构型负主元全为 0，但求解器确实已跳到远分支）。对这种**位移增量突跳**
    /// 的步，额外在 `u_prev + Δu/2` 处评估一次切线刚度，两采样点中**较大**的
    /// 负主元数记作该步的值。中点代表该增量跨越的中间构型；该采样只读取切线，
    /// 不参与求解。
    ///
    /// 只在"疑似跳支步"上做中点检查是刻意的：多自由度结构的位移插值构型会
    /// **偏离平衡路径**，在极限点附近其切线可能不定、而平衡构型本身仍稳定
    /// （实测 Lee 框架 0.9·P_lim 若每步都做中点检查会从第 22 步起误报 1 个负
    /// 主元）。连续小步没有跳支 ⇒ 不触发中点检查，因此不会误报。
    ///
    /// 完全由指定位移约束、没有自由自由度的模型（`nf == 0`）没有切线系统可
    /// 诊断，此时该向量为空。
    ///
    /// 若某步的采样点 `LDL^T` 分解都因零主元/非有限值失败（切线恰好奇异），
    /// 该步记录上一步的计数并直接置位 [`Self::instability_detected`]（奇异本身
    /// 即稳定性边界）；分解失败的步不会伪造一个负主元数。
    pub negative_pivots: Vec<usize>,
    /// **是否检测到失稳**：负主元数在加载过程中增加过（含初始构型基线）。
    ///
    /// 初始构型（λ = 0）的负主元数作为基线；任一成功增量步
    /// [`Self::negative_pivots`] 的计数超过前一步即置 `true`。该计数取
    /// "收敛构型"与"位移增量中点构型"两者中的较大值（见
    /// [`Self::negative_pivots`] 的说明），因此**一步跨过整个不稳定区间**的
    /// 载荷控制跳支也能被检出，而不依赖收敛构型恰好停在不定分支上。
    ///
    /// 它只说明"路径跨过了切线刚度奇异点/极限点"，**不区分**加载控制方式，
    /// 也不单独说明结果是否落在远分支（那由
    /// [`Self::snap_through_suspected`] 结合载荷/位移控制判断）。
    pub instability_detected: bool,
    /// **是否疑似跳支**：结果可能落在跳跃后的平衡分支上（而非用户载荷对应的
    /// 主路径解）。
    ///
    /// 判定（两者取或）：
    ///
    /// 1. [`Self::instability_detected`] `== true` **且本次分析是载荷控制**
    ///    （自由自由度上有外荷载）。载荷控制下越过极限点后，用户要求的荷载在
    ///    主分支上不存在，求解器可能已经落到远分支；纯指定位移控制下加载参数
    ///    就是位移、路径连续，越过**载荷**极限点并不意味着换支，因此该条在
    ///    纯位移控制下**不触发**（否则会误报"跳支"——见
    ///    `tests/stability_detection.rs` 的位移控制验收）；
    /// 2. **位移增量突跳**：某增量步的位移增量范数 > 前一步的
    ///    [`SNAP_JUMP_RATIO`] 倍（相对量，见该常量的取值依据）。
    pub snap_through_suspected: bool,
    /// 载荷因子达到 1、但加载过程中检测到失稳时的**可操作警告**。
    ///
    /// 仅当 `converged == true && instability_detected == true` 时非空；文案
    /// 说明"载荷已超过极限点，结果可能落在跳跃后的分支"。按约定求解器**不会**
    /// 因此返回 `Err`——是否致命由调用方判断（见类型级文档的 bio 使用建议）。
    pub warning: Option<String>,
    /// 是否收敛到 load_factor = 1
    pub converged: bool,
    /// 耗时（ms）
    pub total_ms: f64,
}

/// **拆分后的外荷载**（全局自由度坐标）。
///
/// 单元分布荷载（pressure / 膜荷载 / udl / 温度）在 trait 约定里折成等效节点
/// 荷载 `f_equiv`，它与真实节点外力 `f_applied` 的口径不同：
///
/// * [`Self::applied`] —— **真实外力**（集中荷载）：参与反力平衡
///   （`reactions = Σ f_int − λ·f_applied`）；
/// * [`Self::equiv`] —— 单元分布荷载的**等效节点荷载**：只是离散化手段，进入
///   残差 RHS `λ·(f_applied + f_equiv)`，**不**参与反力平衡。
///
/// 这两支必须分开：残差需要两支之和，反力只能减 `applied`。早期版本把
/// `f_equiv` 混进"外荷载"并在残差装配里再被单元 `tangent` 扣一次，导致
/// pressure / udl / 温度在非线性与弧长路径上被算两遍（见
/// `docs/audit-nonlinear-load-double-counting.md`）。
pub(crate) struct ExternalLoad {
    /// 真实外力（集中荷载）
    pub applied: Vec<f64>,
    /// 单元分布荷载的等效节点荷载
    pub equiv: Vec<f64>,
}

impl ExternalLoad {
    /// 残差 RHS 的外荷载 `f_applied + f_equiv`（进入 `R = λ·F − f_int`）。
    pub fn total(&self) -> Vec<f64> {
        let mut f = self.applied.clone();
        for (a, b) in f.iter_mut().zip(self.equiv.iter()) {
            *a += b;
        }
        f
    }
}

/// 载荷向量构建：**分别**给出真实外力（集中荷载）与单元分布荷载等效节点力。
pub(crate) fn external_load(model: &Model, loads: &crate::analysis::Loads) -> Result<ExternalLoad> {
    let n = model.n_dofs();
    let mut applied = vec![0.0f64; n];
    let mut equiv = vec![0.0f64; n];
    for (&(node, comp), &v) in loads.iter() {
        let pos = model.node_pos(node)?;
        if comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "荷载分量 {comp} 超出 ndf {}",
                model.ndf
            )));
        }
        if !v.is_finite() {
            return Err(FemError::Invalid(format!(
                "节点 {node} 分量 {comp} 荷载值必须有限（收到 {v}）"
            )));
        }
        applied[model.dof_index(pos, comp)] += v;
    }
    // 分布荷载的等效节点力（与位移无关，常数）
    let zero_u = vec![0.0f64; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &zero_u,
            dof_index: &dof_index,
        };
        // 非线性装配的专门入口：只拉索把初应变放进内力，这里返回 0。
        let fe = el.nonlinear_equivalent_nodal_loads(&ctx)?;
        for (a, &d) in dof_index.iter().enumerate() {
            equiv[d] += fe[a];
        }
    }
    Ok(ExternalLoad { applied, equiv })
}

/// 一次试探组装：返回（自由自由度上的 K_t、f_int）。
struct TrialSystem {
    k: CooAssembler,
    fint: Vec<f64>,
    /// 机器精度下**可分辨的最小力**估计 `64ε·max_e(‖K_e‖∞·(L_e+‖u_e‖∞))`。
    ///
    /// 见 [`solve_static_nonlinear`] 里对收敛判据的说明：内力由位移差算出，
    /// 坐标/位移的舍入 `ε·(L+|u|)` 被刚度放大成 `ε·k·L` 量级的**加性噪声**，
    /// 这段噪声无法靠迭代消除。判据若要求残差低于它，Newton 会永远"不收敛"。
    noise: f64,
}

fn assemble_trial(
    model: &Model,
    u: &[f64],
    free: &[usize],
    free_of: &[usize],
    rotation: &crate::analysis::NonlinearRotation,
) -> Result<TrialSystem> {
    let nf = free.len();
    let est_per_elem = (model.ndf * (2 * model.ndf + 1)).max(4);
    let mut k = CooAssembler::with_capacity(nf, model.elements.len().saturating_mul(est_per_elem));
    let mut fint = vec![0.0f64; nf];
    let mut noise_scale = 0.0f64;
    // P4.2：`u` 是**方程基**（倾斜纯板/纯膜结点在自动局部基下）的位移；单元
    // `tangent` 只认全局位移，所以先旋回全局。无自动基时直接借用 `u`。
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
        el.set_trial(&ctx)?;
        let (kl_global, fl_global) = el.tangent(&ctx)?;
        // 单元切线/内力旋到方程基（逐结点块对角变换；无自动基时为 `None`）。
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
        // trait 约定（`element/mod.rs`）：`tangent()` 返回 `f_int = K·u − f_equiv`，
        // 使线性路径能恢复正确的端力/反力。而非线性残差是
        //     R = λ·(f_applied + f_equiv) − f_int_assembled，
        // 若直接拿 `fl` 当内力，同一份 `f_equiv` 会在 R 里出现两次
        // （净系数 λ+1；λ=1 时 pressure/udl/温度被算成 2 倍）。
        // 所以这里补回同一份 `f_equiv`，令 `fint == K·u`。
        //
        // **`f_equiv` 只允许出现在 RHS**：既不能在这里漏加，也不能从
        // [`external_load`] 里删掉（删掉会让分布荷载在第一个增量步就全额施加、
        // 破坏荷载路径）。详见 `docs/audit-nonlinear-load-double-counting.md`。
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
        // 单元自身尺度：几何尺寸 L_e 与位移幅值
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
        for a in 0..m {
            let fa = free_of[dof_index[a]];
            if fa != usize::MAX {
                // 无等效荷载（`f_equiv[a] == 0.0`，绝大多数单元）时跳过加法，
                // 保证 f_equiv = 0 的模型与旧实现**逐位一致**。
                if f_equiv[a] != 0.0 {
                    fint[fa] += fl[a] + f_equiv[a];
                } else {
                    fint[fa] += fl[a];
                }
            }
            for b in 0..m {
                let fb = free_of[dof_index[b]];
                if fa != usize::MAX && fb != usize::MAX && fa >= fb {
                    k.add(fa, fb, kl[a * m + b]);
                }
            }
        }
    }
    // 节点弹簧：残差加 `k·u`、切线对角加 `k`（仅自由自由度；无弹簧时零作用）
    add_spring_terms(model, u, free_of, &mut fint, &mut k);
    Ok(TrialSystem {
        k,
        fint,
        noise: 64.0 * f64::EPSILON * noise_scale,
    })
}

/// 复用符号分析与回代工作区的 `LDLᵀ` 缓存（供非线性/弧长/施工阶段/P-Δ 共享）。
///
/// 当切线刚度矩阵的稀疏模式 `(col_ptr, row_idx)` 与前一步一致时，直接跳过消去树构建、
/// 超节点识别与索引散射表生成，仅执行数值分解与零分配回代；若模式意外变化（如单向
/// 接触/单元开关），自动重新分析，确保绝对安全。
pub(crate) struct CachedLdlt {
    perm: Vec<usize>,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    sym: Option<fem_linalg::ldlt::LdltSymbolic>,
    scratch: Vec<f64>,
}

impl CachedLdlt {
    pub(crate) fn new(perm: Vec<usize>) -> Self {
        Self {
            perm,
            col_ptr: Vec::new(),
            row_idx: Vec::new(),
            sym: None,
            scratch: Vec::new(),
        }
    }

    pub(crate) fn factorize(
        &mut self,
        nf: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &[f64],
    ) -> std::result::Result<fem_linalg::ldlt::Ldlt, fem_linalg::LinError> {
        let reuse = self.sym.is_some()
            && self.col_ptr.as_slice() == col_ptr
            && self.row_idx.as_slice() == row_idx;
        if !reuse {
            let sym =
                fem_linalg::ldlt::LdltSymbolic::analyze(nf, col_ptr, row_idx, Some(&self.perm))?;
            self.col_ptr.clear();
            self.col_ptr.extend_from_slice(col_ptr);
            self.row_idx.clear();
            self.row_idx.extend_from_slice(row_idx);
            self.sym = Some(sym);
        }
        fem_linalg::ldlt::Ldlt::factorize_numeric(self.sym.as_ref().unwrap(), values)
    }

    pub(crate) fn solve(
        &mut self,
        factors: &fem_linalg::ldlt::Ldlt,
        rhs: &mut [f64],
    ) -> std::result::Result<(), fem_linalg::LinError> {
        factors.solve_with_scratch(rhs, 1, &mut self.scratch)
    }

    pub(crate) fn negative_pivots(&mut self, k: CooAssembler, nf: usize) -> Option<usize> {
        let (col_ptr, row_idx, values) = k.into_csc();
        let factors = self.factorize(nf, &col_ptr, &row_idx, &values).ok()?;
        Some(factors.diagonal().iter().filter(|&&d| d < 0.0).count())
    }
}

/// 位移向量的欧氏范数。
fn displacement_norm(u: &[f64]) -> f64 {
    u.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// 非线性静力分析（Newton–Raphson + 载荷增量 + 自动折半）。
///
/// 从**未变形构形**（`u = 0`）出发，载荷因子 `λ` 从 0 单调加到 1。指定位移
/// 也按同一条 `λ` 路径从 0 加到给定值。
///
/// 需要**往复/循环加载**（地震滞回、先推后拉）时用
/// [`solve_static_nonlinear_from`] 从上一收敛构形**暖启动**——本函数每次调用
/// 都从 `u = 0` 重新开始，对有状态单元（塑性铰）而言 `u = 0` 与已提交的塑性
/// 转角不构成物理构形，反复调用会得到错误的加载路径。
pub fn solve_static_nonlinear(
    model: &Model,
    loads: &crate::analysis::Loads,
    opts: &NonlinearOptions,
) -> Result<NonlinearResult> {
    solve_static_nonlinear_impl(model, loads, None, opts, false)
}

/// **增量（暖启动）非线性静力分析**：从给定位移构形 `u_initial` 出发加载到
/// `λ = 1`。
///
/// 与 [`solve_static_nonlinear`] 的唯一区别是**起点**：位移从 `u_initial`
/// 出发，指定位移沿 `λ` 从 `u_initial[d]` **线性过渡**到目标值；
/// `u_initial = 0` 时与 [`solve_static_nonlinear`] **逐位等价**。
///
/// ## 为什么需要它（往复加载的状态一致性）
///
/// 有状态单元（[`crate::element::frame3d_plastic::Frame3DPlastic`] 的塑性铰）
/// 的内变量只按 `(已提交状态, 当前位移)` 的**增量**演化。若每次循环都从
/// `u = 0` 重新开始，求解器会把"从零位移到目标位移"当作本次增量：`u = 0`
/// 配上已存储的塑性转角并不是任何物理加载路径上的构形，返回映射会在零位移处
/// 产生虚假的反向塑性流动，滞回环面积/耗能随之错误。
///
/// 暖启动把上一收敛构形的**全部位移**作为起点，于是每次调用只推进
/// `u_initial → u_target` 这一段，与真实加载历史一致。典型用法：
///
/// ```text
///   let mut u = vec![0.0; model.n_dofs()];
///   for target in [0.1, 0.2, 0.1, 0.0, -0.1, 0.0, 0.1] {   // 三角波
///       model.prescribe(node, comp, target)?;
///       let r = solve_static_nonlinear_from(&model, &loads, &u, &opts)?;
///       u = r.displacements;                              // 下一段起点
///       // 记录 r.reactions / 单元端力 → 滞回环
///   }
/// ```
///
/// ## 语义
///
/// * 指定位移：第 k 个载荷步取 `u0[d] + λ_k·(v − u0[d])`（`λ` 从 0 到 1），
///   因此 `λ = 0` 时构形就是 `u_initial`、`λ = 1` 时恰好等于目标值；
/// * 外荷载：仍按 `λ` 从 0 加到 1（**不是**从上一荷载增量）。纯位移控制的
///   循环加载应把 `loads` 置空；力控制的往复加载请改用指定位移控制，或
///   对每个分支单独建模；
/// * 其余（载荷步、自动折半、收敛判据、稳定性诊断、`commit`/`revert`）与
///   [`solve_static_nonlinear`] 完全一致。
///
/// ## 错误
///
/// `u_initial.len()` 必须等于 `model.n_dofs()`。
pub fn solve_static_nonlinear_from(
    model: &Model,
    loads: &crate::analysis::Loads,
    u_initial: &[f64],
    opts: &NonlinearOptions,
) -> Result<NonlinearResult> {
    let n = model.n_dofs();
    if u_initial.len() != n {
        return Err(FemError::Dimension(format!(
            "增量非线性静力：初始位移长度 {} ≠ 总自由度数 {n}。\
             请传入上一收敛构形的完整位移向量（NonlinearResult::displacements）",
            u_initial.len()
        )));
    }
    if u_initial.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Invalid(
            "增量非线性静力：初始位移含非有限值（NaN/Inf）".into(),
        ));
    }
    solve_static_nonlinear_impl(model, loads, Some(u_initial), opts, false)
}

/// **悬链线预加载参考平衡**（供线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 影响线
/// 等"在预加载构形上线性化"的路径调用）。
///
/// 求解 `Σ f_int(u) = 0`，其中悬链线单元按其**全部单元荷载**（恒定 dead load、
/// 比例 distributed_load / 线荷载 / 集中荷载、温度与初始应变）在当前 `λ = 1`
/// 下平衡；其余线性单元只有常切线刚度。结点荷载与其它单元的等效节点荷载
/// **不**参与参考平衡（它们是后续增量荷载）。
///
/// 返回参考位移；模型没有悬链线单元时返回零位移。
pub(crate) fn solve_preload_equilibrium(model: &Model) -> Result<Vec<f64>> {
    if !model.has_catenary_cable() {
        return Ok(vec![0.0; model.n_dofs()]);
    }
    let opts = NonlinearOptions {
        load_steps: 1,
        max_iter: 80,
        tol: 1e-11,
        energy_tol: 1e-12,
        max_cutbacks: 12,
    };
    let result =
        solve_static_nonlinear_impl(model, &crate::analysis::Loads::new(), None, &opts, true)?;
    if !result.converged {
        return Err(FemError::Invalid(
            "悬链线预加载参考平衡未收敛：无法为后续线性化分析建立平衡构形".into(),
        ));
    }
    Ok(result.displacements)
}

/// [`solve_static_nonlinear`] / [`solve_static_nonlinear_from`] 的公共实现。
///
/// `u_initial = None` 等价于全零初始位移（即旧入口的语义，逐位一致）。
#[allow(clippy::too_many_lines)]
fn solve_static_nonlinear_impl(
    model: &Model,
    loads: &crate::analysis::Loads,
    u_initial: Option<&[f64]>,
    opts: &NonlinearOptions,
    reference_only: bool,
) -> Result<NonlinearResult> {
    let t0 = Instant::now();
    let n = model.n_dofs();
    // 静力分析速度恒为零：清掉可能残留自上一轮时程的速度输入（速度相关
    // 本构如 Damper / 摩擦系数在静力下应按 v = 0 取值）。
    for el in &model.elements {
        el.set_velocity(&vec![0.0; el.n_local()]);
    }
    if u_initial.is_none() {
        for el in &model.elements {
            el.clear_staged_state();
        }
    }
    // 本步求解前的最小内变量状态：恢复时先导入它，再按该步位移评估。
    // 在初始切线诊断之前采集，是因为诊断的 set_trial/revert 不会改已提交状态。
    let mut pre_state = capture_element_states(model);
    let mut step_states: Vec<Vec<ElementState>> = Vec::new();

    // 结点局部坐标轴：Newton 装配/残差写在**全局**自由度上，局部轴目前只在线性
    // 静力里实现 —— 显式拒绝（fail-closed），绝不静默按全局轴算错。
    crate::analysis::ensure_no_node_axes(model)?;
    // 参考预平衡（仅悬链线预加载）：线性 / 模态等路径在零构形上先求悬链线的
    // 预加载平衡，再把线性单元按各自切线刚度并入同一个 Newton。这里只跳过
    // "非线性静力专属"的单元类型门禁（线性板/壳、线性实体在参考平衡里只有
    // 常切线刚度，Newton 可以安全使用）；其余门禁保持不变。
    if !reference_only {
        // P4.1：纯板/纯膜只支持线性静力 + 模态（非线性需要共旋板/膜，P4.2）。
        model.ensure_no_linear_plate_or_membrane("非线性静力")?;
        // P5.1：实体单元只交付线性静力 + 模态（几何非线性用 hex8_tl，P5.2）。
        model.ensure_no_solid("非线性静力")?;
        // P5.2b：`hex8_tl`（几何非线性）与 `hex8_j2`（材料非线性）不能混用：
        // 几何+材料耦合（有限变形弹塑性）未实现，两套运动学假设混在一个 Newton
        // 里结果不可解释。
        model.ensure_no_mixed_solid_nonlinearity("非线性静力")?;
    }

    // 弹簧支座 + 位移约束的防御性断言（Model API 已双向拒绝，这里守住求解入口）
    check_spring_constraint_conflicts(model)?;

    // **P4.2 自动结点局部基**：倾斜纯板/纯膜（共旋版本）的零刚度方向不在全局轴上，
    // Newton 方程组建在该基上（与线性静力同一套基）。无纯板/纯膜时 `has_any=false`，
    // 整条旋转路径跳过、数值与旧实现**逐位相同**。
    let rotation = crate::analysis::nonlinear_rotation(model)?;

    // ---------- 自由度分类 ----------
    // 混合释放（Conflict = 同一节点部分单元释放、部分未释放）是线性静力的
    // 合法铰接节点，但本路径的自由度分类只处理 Active/Released：显式拒绝，
    // 不静默漏掉这些自由度的单元刚度（fail-closed）。
    model.reject_mixed_release("非线性静力")?;
    model.check_release_mechanisms()?;
    let states = model.dof_states()?;

    // 外荷载（全局分量）先算：零刚度自动约束的"荷载无传力路径"检查要用它。
    // 参考预平衡模式：只保留悬链线单元自身的荷载（它们在单元内力里，按 λ
    // 缩放）；其余单元的等效节点荷载 / 结点荷载属于"施加荷载"，留给后续的
    // 线性增量分析，因此这里把外荷载清零。
    let ext = if reference_only {
        ExternalLoad {
            applied: vec![0.0; n],
            equiv: vec![0.0; n],
        }
    } else {
        external_load(model, loads)?
    };
    // `f_ext_all` = 残差 RHS 用的总外荷载 `f_applied + f_equiv`（按 λ 缩放）；
    // `f_applied_all` = **真实外力**，只用于反力（`R = Σf_int − λ·f_applied`）。
    let f_ext_all = ext.total();
    let f_applied_all = &ext.applied;

    // **P4.2 零刚度自动约束**（与线性路径同口径）：共旋纯板/纯膜在共旋层的
    // 局部零刚度方向（倾斜面在自动局部基下）同样要隐式固定，否则切线奇异。
    let auto_fixed_dofs =
        crate::analysis::nonlinear_auto_constrained(model, &rotation, &f_ext_all)?;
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
                    // Unused / Released 自由度不进入方程组（与线性路径的 dof_states 一致）；
                    // 例外：挂了弹簧的自由度必须进入 —— 弹簧本身就是它的刚度来源。
                    if *st == DofState::Active || model.has_spring(pos, c) {
                        free_of[d] = free.len();
                        free.push(d);
                    }
                }
            }
        }
    }
    let nf = free.len();
    // 残差右端项必须与方程基一致：倾斜结点的荷载旋到自动局部基。
    let f_ext_all_sys = if rotation.has_any {
        crate::analysis::rotate_dof_to_local(&rotation.rot, model.ndf, &f_ext_all)
    } else {
        f_ext_all.clone()
    };

    // ---------- 无自由自由度：全约束/全指定构形，直接求该构形下的内力 ----------
    if nf == 0 {
        if prescribed.is_empty() {
            if reference_only {
                // 参考预平衡：全约束构形下位移恒为 0，不需要解方程。
                // 线性化路径仍可在此基础上组装切线（例如两端固定的预张索）。
                let u = vec![0.0f64; n];
                let (_, element_forces) = crate::analysis::recover_element_forces(model, &u)?;
                return Ok(NonlinearResult {
                    displacements: u.clone(),
                    reactions: vec![0.0; n],
                    spring_forces: vec![0.0; n],
                    element_forces,
                    load_factor: 1.0,
                    steps: 1,
                    total_iterations: 0,
                    step_iterations: vec![0],
                    residual_history: Vec::new(),
                    step_history: vec![StepSnapshot {
                        load_factor: 1.0,
                        displacements: u,
                        iterations: 0,
                    }],
                    step_states: vec![pre_state],
                    negative_pivots: Vec::new(),
                    instability_detected: false,
                    snap_through_suspected: false,
                    warning: None,
                    converged: true,
                    total_ms: t0.elapsed().as_secs_f64() * 1e3,
                });
            }
            return Err(FemError::Invalid("非线性分析：没有自由自由度".into()));
        }
        let mut u = vec![0.0f64; n];
        for &(d, v) in &prescribed {
            u[d] = v;
        }
        for el in &model.elements {
            el.set_load_factor(1.0);
        }
        let _ = assemble_trial(model, &u, &free, &free_of, &rotation)?;
        for el in &model.elements {
            el.commit();
        }
        let u_global = if rotation.has_any {
            crate::analysis::rotate_dof_to_global(&rotation.rot, model.ndf, &u)
        } else {
            u.clone()
        };
        let (f_int_all, element_forces) =
            crate::analysis::recover_element_forces(model, &u_global)?;
        let spring_forces_v =
            crate::analysis::spring_forces_rotated(model, &rotation.rot, rotation.has_any, &u);
        // 与线性路径 analysis.rs:183 同口径：反力只减**真实外力**（λ = 1）；
        // 单元等效节点荷载不参与反力平衡。
        let reactions = crate::analysis::nonlinear_reactions(
            model,
            &rotation.rot,
            rotation.has_any,
            &auto_fixed,
            &f_int_all,
            f_applied_all,
            1.0,
            &spring_forces_v,
        );
        return Ok(NonlinearResult {
            displacements: u_global.clone(),
            reactions,
            spring_forces: spring_forces_v,
            element_forces,
            load_factor: 1.0,
            steps: 1,
            total_iterations: 0,
            step_iterations: vec![0],
            residual_history: Vec::new(),
            step_history: vec![StepSnapshot {
                load_factor: 1.0,
                displacements: u_global,
                iterations: 0,
            }],
            step_states: vec![pre_state],
            // 没有自由自由度 ⇒ 没有可分解的切线系统；稳定性诊断为空。
            negative_pivots: Vec::new(),
            instability_detected: false,
            snap_through_suspected: false,
            warning: None,
            converged: true,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }

    let f_ext: Vec<f64> = free.iter().map(|&g| f_ext_all_sys[g]).collect();
    let f_ext_norm = f_ext.iter().map(|v| v * v).sum::<f64>().sqrt();
    let f_ref = f_ext.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-30);

    // 起点：旧入口从零位移开始；暖启动入口从上一收敛构形开始（见
    // `solve_static_nonlinear_from` 的文档）。`u_initial = None` 时与旧实现
    // **逐位一致**。暖启动的 `u_initial` 按**全局**分量给出（上一结果口径），
    // 有自动局部基时先旋到方程基（与 `prescribed` 的局部分量一致）。
    let u_initial_local = match u_initial {
        Some(u0) => Some(if rotation.has_any {
            crate::analysis::rotate_dof_to_local(&rotation.rot, model.ndf, u0)
        } else {
            u0.to_vec()
        }),
        None => None,
    };
    let mut u = match &u_initial_local {
        Some(u0) => u0.clone(),
        None => vec![0.0f64; n],
    };
    let u_start: Option<Vec<f64>> = u_initial_local.clone();
    let mut applied = 0.0f64;
    let dlam0 = 1.0 / opts.load_steps.max(1) as f64;
    let mut dlam = dlam0;
    let mut cutbacks = 0usize;
    let mut steps = 0usize;
    let mut total_iters = 0usize;
    let mut step_iterations: Vec<usize> = Vec::new();
    let mut residual_history: Vec<Vec<f64>> = Vec::new();
    let mut step_history: Vec<StepSnapshot> = Vec::new();

    // ---------- 稳定性诊断状态 + 复用 AMD 置换与 LDLᵀ 符号分析 ----------
    // λ = 0 初始构型的负主元数作为"是否增加"的基线，同时复用其稀疏模式计算一次
    // 节点级 AMD 置换与超节点符号分析，供后续全部 Newton 迭代步与负主元探针共享。
    let (initial_negative_pivots, mut cached_ldlt) = {
        for el in &model.elements {
            el.set_load_factor(0.0);
        }
        let sys = assemble_trial(model, &u, &free, &free_of, &rotation)?;
        let (cp, ri, vals) = sys.k.into_csc();
        let perm = fem_linalg::ordering::order_dofs_by_node(&free, model.ndf, &cp, &ri);
        let mut solver = CachedLdlt::new(perm);
        let c = solver
            .factorize(nf, &cp, &ri, &vals)
            .ok()
            .map(|f| f.diagonal().iter().filter(|&&d| d < 0.0).count())
            .unwrap_or(0);
        for el in &model.elements {
            el.revert();
            el.set_load_factor(1.0);
        }
        (c, solver)
    };
    let mut negative_pivots: Vec<usize> = Vec::with_capacity(opts.load_steps.max(1));
    let mut previous_negative_pivots = initial_negative_pivots;
    let mut instability_detected = false;
    // 首次失稳/突跳发生在第几个成功增量步（1 基；用于 warning 文案）
    let mut instability_step: Option<usize> = None;
    let mut displacement_jump = false;
    let mut jump_step: Option<usize> = None;
    let mut prev_u_converged = u.clone();
    let mut prev_du_norm: Option<f64> = None;

    while applied < 1.0 - 1e-12 {
        let target = (applied + dlam).min(1.0);
        for el in &model.elements {
            el.set_load_factor(target);
        }
        let u_saved = u.clone();
        // 指定位移按同一条 λ 路径加载：
        // * 旧入口（u_start = None）：`u[d] = λ·v`（λ=0 未变形，路径连续）；
        // * 暖启动入口：`u[d] = u0[d] + λ·(v − u0[d])`（λ=0 即上一构形）。
        //   逐位比较时 `None` 分支与旧实现完全相同。
        for &(d, v) in &prescribed {
            u[d] = match &u_start {
                Some(u0) => u0[d] + target * (v - u0[d]),
                None => target * v,
            };
        }
        let mut converged = false;
        let mut step_iters = 0usize;
        let mut hist: Vec<f64> = Vec::new();

        for _iter in 0..opts.max_iter {
            let sys = assemble_trial(model, &u, &free, &free_of, &rotation)?;
            // 残差 R = λ·(f_applied + f_equiv) − f_int_assembled
            //
            // ⚠️ `sys.fint` 是**装配内力 K·u**（`assemble_trial` 已把单元
            // `tangent()` 扣掉的 `f_equiv` 加回），不是单元返回值 `K·u − f_equiv`。
            // `f_equiv` 的净系数因此是 λ（正确），而不是修复前的 λ+1。
            let mut r = vec![0.0f64; nf];
            for i in 0..nf {
                r[i] = target * f_ext[i] - sys.fint[i];
            }
            let rnorm = r.iter().fold(0.0f64, |a, v| a + v * v).sqrt();
            let f_load = target * f_ext_norm;
            // 纯指定位移（无外荷载）时用内力范数作相对基准，否则判据无意义
            let fscale = if f_load > 0.0 {
                f_load
            } else {
                sys.fint.iter().fold(0.0f64, |a, v| a + v * v).sqrt()
            };
            hist.push(if fscale > 0.0 { rnorm / fscale } else { 0.0 });
            // 收敛判据 = 相对判据 + **机器精度地板**
            //
            // 地板 `sys.noise` 是"这套浮点运算根本分辨不出的残差"：内力由
            // 位移差 `(L+u)` 算出，坐标舍入 ε·(L+|u|) 经刚度 k 放大成 ε·k·L
            // 量级的加性噪声（共旋单元的轴向力 `N = EA·(l−L₀)/L` 最典型：
            // `l` 的舍入是 ε·L，于是 `N` 的噪声是 ε·EA，与荷载大小无关）。
            // 没有这条地板时，`tol` 一收紧（或载荷步一变小）求解器就会在噪声
            // 上反复"不收敛 → 折半 → 更不收敛"，最终在载荷因子 0 处假失败。
            let tol_abs = opts.tol * fscale.max(f_ref * 1e-12);
            if !rnorm.is_finite() || !tol_abs.is_finite() {
                return Err(FemError::Invalid(format!(
                    "非线性残差非有限（rnorm={rnorm}, tol_abs={tol_abs}）"
                )));
            }
            if rnorm <= tol_abs.max(sys.noise) {
                converged = true;
                break;
            }
            // 解 K_t Δu = R（复用首步算好的 AMD 节点置换）
            //
            // 若在步内试探迭代（`_iter > 0` 或非初始步）发散导致切线奇异，
            // 跳出本步循环触发 `revert + dlam *= 0.5` 折半重试（与弧长法同口径）；
            // 仅在初始未变形构形首步首迭代即奇异时直接向上报错。
            let (cp, ri, vals) = sys.k.into_csc();
            let factors = match cached_ldlt.factorize(nf, &cp, &ri, &vals) {
                Ok(f) => f,
                Err(e) => {
                    if steps == 0 && _iter == 0 && cutbacks == 0 {
                        return Err(e.into());
                    }
                    break;
                }
            };
            let mut du = r.clone();
            if let Err(e) = cached_ldlt.solve(&factors, &mut du) {
                if steps == 0 && _iter == 0 && cutbacks == 0 {
                    return Err(e.into());
                }
                break;
            }
            for i in 0..nf {
                u[free[i]] += du[i];
            }
            step_iters += 1;
            // 能量判据（Δu 已施加）：|ΔuᵀR| ≤ tol_e·|Δuᵀ(λF)|
            //
            // ⚠️ 必须有 `du_f` 的绝对下限保护：否则 Δu→0 时两侧同趋于 0，
            // 判据"0 ≤ 0"恒成立 → **假收敛**（Newton 停滞却被判为收敛）。
            let mut du_r = 0.0;
            let mut du_f = 0.0;
            for i in 0..nf {
                du_r += du[i] * r[i];
                du_f += du[i] * (target * f_ext[i]);
            }
            let work_scale = du_f.abs();
            if work_scale > opts.energy_tol * fscale && du_r.abs() <= opts.energy_tol * work_scale {
                converged = true;
                break;
            }
        }
        total_iters += step_iters;

        if converged {
            // ---------- 稳定性诊断（只读；不参与求解决策） ----------
            // 位移增量范数（用于突跳判定与"疑似跳支步"的切线跨越检查）
            let du_norm = {
                let mut s = 0.0f64;
                for i in 0..n {
                    let d = u[i] - prev_u_converged[i];
                    s += d * d;
                }
                s.sqrt()
            };
            // 相邻增量比是否突变（相对量；见 SNAP_JUMP_RATIO）
            let jump_now = match prev_du_norm {
                Some(prev) => {
                    let u_norm = displacement_norm(&u);
                    du_norm > SNAP_JUMP_RATIO * prev.max(SNAP_JUMP_REL_FLOOR * u_norm)
                }
                None => false,
            };

            // 探针 A（仅对"疑似跳支步"）：位移增量中点 `u_prev + Δu/2`。
            //
            // 为什么只在跳支步上探：载荷控制下一步跨过整个不稳定区间时，收敛构型
            // 会重新落回稳定的远分支（负主元仍为 0），只看收敛构型会漏报
            // （两杆浅拱 1.2·P_cr 即如此）。但反过来，在**所有**步上做线性插值
            // 中点检查会误报：多自由度结构的插值构型偏离平衡路径，其切线在极限点
            // 附近可能不定，而平衡构型本身仍稳定（实测 Lee 0.9·P_lim 从第 22 步
            // 起会因此误报）。所以中点检查只用于**已经出现位移突跳的步**，确认
            // 该步确实跨过了不稳定构型。
            let mid_count = if jump_now && du_norm > 0.0 {
                let u_mid: Vec<f64> = u
                    .iter()
                    .zip(prev_u_converged.iter())
                    .map(|(a, b)| 0.5 * (a + b))
                    .collect();
                match assemble_trial(model, &u_mid, &free, &free_of, &rotation) {
                    Ok(sys_mid) => cached_ldlt.negative_pivots(sys_mid.k, nf),
                    // 诊断探针失败不影响求解；收敛构型那一次仍会记录
                    Err(_) => None,
                }
            } else {
                None
            };

            // 探针 B：收敛构型。顺带重算试探状态，保证 commit 的内变量与最终 u 一致。
            let sys = assemble_trial(model, &u, &free, &free_of, &rotation)?;
            let conv_count = cached_ldlt.negative_pivots(sys.k, nf);
            let converged_singular = conv_count.is_none();
            let count = match (conv_count, mid_count) {
                (Some(c), Some(m)) => c.max(m),
                (Some(c), None) => c,
                (None, Some(m)) => m,
                // 两个采样点都分解失败（切线奇异到不可分解）⇒ 稳定性边界
                (None, None) => previous_negative_pivots,
            };
            if converged_singular || count > previous_negative_pivots {
                instability_detected = true;
                if instability_step.is_none() {
                    instability_step = Some(steps + 1);
                }
            }
            previous_negative_pivots = count;
            negative_pivots.push(count);

            if jump_now {
                displacement_jump = true;
                if jump_step.is_none() {
                    jump_step = Some(steps + 1);
                }
            }
            prev_du_norm = Some(du_norm);
            prev_u_converged.clone_from(&u);

            // 先记下本步开始前的已提交状态，再提交本步；恢复这一步时用的
            // 是更新前的状态。
            step_states.push(pre_state);
            for el in &model.elements {
                el.commit();
            }
            pre_state = capture_element_states(model);
            applied = target;
            steps += 1;
            step_iterations.push(step_iters);
            residual_history.push(hist);
            let u_snapshot = if rotation.has_any {
                crate::analysis::rotate_dof_to_global(&rotation.rot, model.ndf, &u)
            } else {
                u.clone()
            };
            step_history.push(StepSnapshot {
                load_factor: applied,
                displacements: u_snapshot,
                iterations: step_iters,
            });
            cutbacks = 0;
            // 折半后**逐步恢复**名义步长：否则一次折半会让后续所有步都变细，
            // 载荷步被永久切成几百步（既慢，又偏离用户给的 load_steps 语义）。
            if dlam < dlam0 {
                dlam = (dlam * 2.0).min(dlam0);
            }
        } else {
            for el in &model.elements {
                el.revert();
            }
            u = u_saved;
            dlam *= 0.5;
            cutbacks += 1;
            // 可操作的失败提示：位移控制下的"无解"通常是指定位移越过了位移
            // 极限点（snap-back），与载荷控制越过极限荷载的成因不同。
            let hint = if prescribed.is_empty() {
                "常见原因：载荷已超过极限荷载、结构接近机构、或增量步长过大。\
                 可减小载荷步重试；要跟踪越过极限点的完整路径请改用弧长法 \
                 （fem-core `solve_arc_length`，wasm `solveArcLength`），\
                 或改用指定位移控制。"
            } else {
                "当前工况含指定位移（位移控制）：位移控制在该自由度上已不可行，\
                 可能遇到 snap-back（位移极限点）——该自由度的指定位移在主平衡路径上\
                 不存在。请减小指定位移的总量/步长、检查约束与支座条件，\
                 或改用载荷控制。"
            };
            // 死循环保护：dlam 下溢后 target 不再前进，会无限空转
            if dlam < 1e-14 {
                for el in &model.elements {
                    el.set_load_factor(1.0);
                }
                return Err(FemError::Invalid(format!(
                    "非线性分析不收敛：载荷因子 {applied:.6} 处增量步长已下溢（{dlam:.2e}）。{hint}"
                )));
            }
            if cutbacks > opts.max_cutbacks {
                for el in &model.elements {
                    el.set_load_factor(1.0);
                }
                return Err(FemError::Invalid(format!(
                    "非线性分析不收敛：载荷因子 {applied:.4} 处连续折半 {} 次仍未收敛。{hint}",
                    opts.max_cutbacks
                )));
            }
        }
    }

    // ---------- 稳定性诊断汇总（只读输出，不改变返回值：仍返回 Ok） ----------
    // "载荷控制" = 自由自由度上有外荷载。纯指定位移控制的加载参数就是位移，
    // 路径连续，越过载荷极限点并不意味着跳到另一条分支，所以判据 1 不触发。
    let load_controlled = f_ext_norm > 0.0;
    let snap_through_suspected = (instability_detected && load_controlled) || displacement_jump;
    let converged_flag = applied >= 1.0 - 1e-12;
    let warning = if converged_flag && instability_detected {
        let step = instability_step.unwrap_or(steps.max(1));
        let jump = match jump_step {
            Some(k) => format!("，且第 {k} 步位移增量超过前一步 {SNAP_JUMP_RATIO:.0} 倍"),
            None => String::new(),
        };
        Some(format!(
            "载荷因子已达 1，但第 {step} 个成功增量步起切线刚度出现负主元（结构已越过极限点{jump}）。\
             载荷控制下给定荷载在主平衡路径上可能不存在，返回的位移/内力可能落在跳跃后的分支；\
             纯位移控制下路径连续，但当前构形已处于峰后（软化/不稳定）段。\
             请结合 snap_through_suspected 判断，必要时改用位移控制或弧长法复核。"
        ))
    } else {
        None
    };

    // 反力：R = f_int(单元) − λ·F_applied（约束自由度）；顺带恢复逐单元局部端力。
    //
    // 与线性路径（analysis.rs:183）**同口径**：
    // * `f_int_all` 来自 `recover_element_forces` → `K·u − f_equiv`；
    // * 只减**真实外力** `λ·f_applied`，**不**减等效节点荷载 `f_equiv`
    //   （那只是离散化手段，已在 `f_int_all` 里扣过一次）。
    // 若这里减的是 `f_applied + f_equiv`，反力会少一份 f_equiv（修复前因位移
    // 已是 2 倍而恰好"看起来自洽"，见审计报告 §2 的 B2）。
    //
    // 弹簧自由度：同一公式由节点平衡化简为 `−k·u`（弹簧力 `k·u` 的相反数）；
    // 弹簧内力不进入 `element_forces`（弹簧不是单元）。
    // P4.2：方程基位移先旋回全局，再做结果恢复（单元端力/反力都是全局口径）。
    let u_global = if rotation.has_any {
        crate::analysis::rotate_dof_to_global(&rotation.rot, model.ndf, &u)
    } else {
        u.clone()
    };
    let (f_int_all, element_forces) = crate::analysis::recover_element_forces(model, &u_global)?;
    let spring_forces_v =
        crate::analysis::spring_forces_rotated(model, &rotation.rot, rotation.has_any, &u);
    // 反力：最终 λ 已达到 1；`applied` 在此为 1.0（逐位乘以 1.0 不变）。
    // 有自动局部基的结点按整结点**全局**平衡输出（与线性路径同口径）；
    // 隐式固定的零刚度自由度与显式支座同口径参与反力。
    let reactions = crate::analysis::nonlinear_reactions(
        model,
        &rotation.rot,
        rotation.has_any,
        &auto_fixed,
        &f_int_all,
        f_applied_all,
        applied,
        &spring_forces_v,
    );

    Ok(NonlinearResult {
        displacements: u_global,
        reactions,
        spring_forces: spring_forces_v,
        element_forces,
        load_factor: applied,
        steps,
        total_iterations: total_iters,
        step_iterations,
        residual_history,
        step_history,
        step_states,
        negative_pivots,
        instability_detected,
        snap_through_suspected,
        warning,
        converged: converged_flag,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// 逐步恢复的附加结果选项。
#[derive(Debug, Clone, Copy)]
pub struct NonlinearStepRecoveryOptions {
    /// 悬链线索形采样点数（含两端；缺省 21，与完整结果 / Bio 默认一致）。
    pub catenary_shape_points: usize,
}

impl Default for NonlinearStepRecoveryOptions {
    fn default() -> Self {
        Self {
            catenary_shape_points: DEFAULT_CATENARY_SHAPE_POINTS,
        }
    }
}

/// 悬链线索形恢复的默认采样点数（含两端）。
pub const DEFAULT_CATENARY_SHAPE_POINTS: usize = 21;

/// 按荷载步恢复的非线性静力结果。
///
/// 端力与最终结果同口径（[`ElementForces`]）；附加字段只在该路径本来会产出的
/// 情况下给出（模型没有相关单元时为 `None`，不是空数组 / 0）：
///
/// * 实体应力：`hex8_j2` 等可恢复实体在目标步已提交状态下的应力；
/// * `solid_stresses_skipped`：`hex8_tl` 等明确未接通应力恢复的实体（不冒充 0）；
/// * 张拉膜结果、悬链线索力与索形：目标步位移与荷载因子下的结果。
#[derive(Debug, Clone)]
pub struct NonlinearStepRecovery {
    /// 该步的总自由度位移（全局分量，与 `step_history[k].displacements` 相同）。
    pub displacements: Vec<f64>,
    /// 该步的支座反力（口径同 [`NonlinearResult::reactions`]）。
    pub reactions: Vec<f64>,
    /// 该步的弹簧力（口径同 [`NonlinearResult::spring_forces`]）。
    pub spring_forces: Vec<f64>,
    /// 该步的逐单元局部端力（顺序 = `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
    /// 该步的实体应力（模型有可恢复实体时给出；口径同 [`Model::solid_stresses`]）。
    pub solid_stresses: Option<Vec<crate::solid_stress::SolidElementStress>>,
    /// 不能恢复应力的实体单元（目前是 `hex8_tl`；模型有这类单元时给出）。
    pub solid_stresses_skipped: Option<Vec<crate::solid_stress::SolidStressSkip>>,
    /// 该步的张拉膜结果（模型有 `tension_membrane4` 时给出）。
    pub tension_membrane_forces:
        Option<Vec<crate::element::tension_membrane::TensionMembraneResult>>,
    /// 该步的悬链线索端力 / 张力 / 松弛（模型有 `CatenaryCable` 时给出）。
    pub catenary_forces: Option<Vec<crate::element::catenary::CatenaryElementResult>>,
    /// 该步的悬链线索形采样（模型有 `CatenaryCable` 时给出）。
    pub catenary_shapes: Option<Vec<crate::element::catenary::CatenaryShape>>,
}

/// 从保存的最小单元内变量恢复**某个非线性静力荷载步**的端力与反力。
///
/// `step` 是 **0 起的成功荷载步下标**（与 `result.step_history` 一致）。
/// 端力由“该步开始前的已提交状态 + 该步位移”重做一次单元试探得到；因此
/// 调用方不需要保存每个构件的逐步内力/应力场。
///
/// `model` 必须是本次分析同一份**初始模型**（`Model::reset_state()` 会在内部
/// 调用，因此即使模型上残留上一轮求解状态也不会污染结果）。`loads` 是原分析
/// 的荷载（不含载荷因子，因子取 `step_history[step].load_factor`）。
///
/// 反力/弹簧力的口径与 [`solve_static_nonlinear`] 的最终结果一致；含自动
/// 局部坐标基时按整结点全局平衡输出。
pub fn recover_nonlinear_step(
    model: &Model,
    loads: &crate::analysis::Loads,
    result: &NonlinearResult,
    step: usize,
) -> Result<NonlinearStepRecovery> {
    if step >= result.step_history.len() {
        return Err(FemError::Invalid(format!(
            "非线性步恢复：步号 {} 越界（结果有 {} 个成功步）",
            step + 1,
            result.step_history.len()
        )));
    }
    if result.step_states.len() != result.step_history.len() {
        return Err(FemError::Invalid(format!(
            "非线性步恢复：结果缺少与 {} 个成功步对应的最小状态快照（实际 {} 份）",
            result.step_history.len(),
            result.step_states.len()
        )));
    }
    let target = &result.step_history[step];
    if target.displacements.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "非线性步恢复：第 {} 步位移长度 {} 与模型自由度数 {} 不符",
            step + 1,
            target.displacements.len(),
            model.n_dofs()
        )));
    }
    recover_nonlinear_step_from_state(
        model,
        loads,
        &result.step_states[0],
        &result.step_states[step],
        &target.displacements,
        target.load_factor,
    )
}

/// [`recover_nonlinear_step`] 的底层形式：直接给初始状态、该步开始前状态、
/// 目标位移和载荷因子。侧车/服务端在没有完整 `NonlinearResult` 对象时使用它。
///
/// 不含“从结果里取第 k 步”的校验；调用方保证 `previous_state` 是该步开始前
/// 的已提交状态，`initial_state` 是本次分析开始时的状态（用于判定自动局部基
/// 与自动约束）。
pub fn recover_nonlinear_step_from_state(
    model: &Model,
    loads: &crate::analysis::Loads,
    initial_state: &[ElementState],
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
) -> Result<NonlinearStepRecovery> {
    recover_nonlinear_step_from_state_with_options(
        model,
        loads,
        initial_state,
        previous_state,
        displacements,
        load_factor,
        &NonlinearStepRecoveryOptions::default(),
    )
}

/// [`recover_nonlinear_step_from_state`] 的可选参数形式（当前只有索形采样点数）。
pub fn recover_nonlinear_step_from_state_with_options(
    model: &Model,
    loads: &crate::analysis::Loads,
    initial_state: &[ElementState],
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
    options: &NonlinearStepRecoveryOptions,
) -> Result<NonlinearStepRecovery> {
    recover_nonlinear_step_from_state_impl(
        model,
        loads,
        initial_state,
        previous_state,
        displacements,
        load_factor,
        options,
        true,
    )
}

/// 仅恢复非线性静力该步的核心结果（位移 / 反力 / 弹簧力 / 单元端力），跳过
/// 实体应力、张拉膜、悬链线索力/索形等派生附加结果的二次计算。
///
/// 供 `step-recovery-batch` 与 WASM `stepRecovery` 等只消费公共列的路径使用，
/// 返回结果中附加字段固定为 `None`。
pub fn recover_nonlinear_step_forces_from_state(
    model: &Model,
    loads: &crate::analysis::Loads,
    initial_state: &[ElementState],
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
) -> Result<NonlinearStepRecovery> {
    recover_nonlinear_step_from_state_impl(
        model,
        loads,
        initial_state,
        previous_state,
        displacements,
        load_factor,
        &NonlinearStepRecoveryOptions::default(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn recover_nonlinear_step_from_state_impl(
    model: &Model,
    loads: &crate::analysis::Loads,
    initial_state: &[ElementState],
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
    options: &NonlinearStepRecoveryOptions,
    include_derived: bool,
) -> Result<NonlinearStepRecovery> {
    if displacements.len() != model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "非线性步恢复：位移长度 {} 与模型自由度数 {} 不符",
            displacements.len(),
            model.n_dofs()
        )));
    }
    if !load_factor.is_finite() {
        return Err(FemError::Invalid(format!(
            "非线性步恢复：载荷因子必须是有限数，实际 {load_factor}"
        )));
    }
    if !displacements.iter().all(|v| v.is_finite()) {
        return Err(FemError::Invalid("非线性步恢复：位移含非有限值".into()));
    }
    let _state_guard = crate::state::ModelStateGuard::new(model);
    // 自动局部坐标基与自动约束是在“分析初始状态”上判定的，不是当前步状态。
    // 先用分析初始状态重建它，再切换到目标步开始前的快照。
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
                "非线性步恢复：自动约束自由度 {dof} 超出模型自由度 {}",
                auto_fixed.len()
            )));
        }
        auto_fixed[dof] = true;
    }

    restore_element_states(model, previous_state)?;
    let u_global = displacements;
    for el in &model.elements {
        el.set_velocity(&vec![0.0; el.n_local()]);
        el.set_load_factor(load_factor);
    }
    // 与求解收敛时的最后一次 set_trial 同口径：从该步开始前的已提交状态，
    // 对目标步位移做一次试探。J2 / 桁架塑性等把试探结果缓存在单元内部，
    // 不能只调用 recover_element_forces（它只读 tangent 缓存）。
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
    let (
        solid_stresses,
        solid_stresses_skipped,
        tension_membrane_forces,
        catenary_forces,
        catenary_shapes,
    ) = if include_derived {
        // 将目标步的试探状态提交：`hex8_j2` 的应力恢复读“已提交”塑性状态
        // （`Model::solid_stresses` 与求解结束时同口径），未提交会拿到上一步状态。
        for el in &model.elements {
            el.commit();
        }
        let (solid_stresses_all, solid_stresses_skipped_all) =
            model.solid_stresses_with_skips(u_global)?;
        let tension_all = model.tension_membrane_results(u_global)?;
        let catenary_forces_all = if model.has_catenary_cable() {
            model.catenary_results_at(u_global, load_factor)?
        } else {
            Vec::new()
        };
        let catenary_shapes_all = if catenary_forces_all.is_empty() {
            Vec::new()
        } else {
            model.catenary_shapes_at(u_global, options.catenary_shape_points, load_factor)?
        };
        (
            (!solid_stresses_all.is_empty()).then_some(solid_stresses_all),
            (!solid_stresses_skipped_all.is_empty()).then_some(solid_stresses_skipped_all),
            (!tension_all.is_empty()).then_some(tension_all),
            (!catenary_forces_all.is_empty()).then_some(catenary_forces_all),
            (!catenary_shapes_all.is_empty()).then_some(catenary_shapes_all),
        )
    } else {
        (None, None, None, None, None)
    };
    // spring_forces_rotated 接收的是方程基（自动局部基）位移；step_history 存的是
    // 全局位移，这里先旋回局部方程基，避免有自动基的结点把弹簧力算错。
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

    Ok(NonlinearStepRecovery {
        displacements: displacements.to_vec(),
        reactions,
        spring_forces,
        element_forces,
        solid_stresses,
        solid_stresses_skipped,
        tension_membrane_forces,
        catenary_forces,
        catenary_shapes,
    })
}
