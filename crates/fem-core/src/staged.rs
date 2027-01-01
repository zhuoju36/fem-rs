//! **施工阶段非线性求解**：增量续算 + 单元出生 + 状态跨阶段。
//!
//! 这是 bio 施工阶段 T3（非线性）的内核入口。线性施工阶段可以用"逐阶段对
//! **活动子模型**独立求解、再把增量位移/端力按 id 累加"（叠加原理成立），
//! 非线性下叠加原理不成立，必须由内核提供"增量续算 + 单元出生"的原生语义。
//!
//! # 1. 入口与数据模型
//!
//! ```text
//!   stages[k] = { model: 只含第 k 阶段**活动单元**的 Model（结点表全局一致）,
//!                 loads: 第 k 阶段**新施加**的荷载（增量）,
//!                 gravity: 第 k 阶段新激活单元的自重加速度 g }
//! ```
//!
//! * 所有阶段模型的 `ndf`、结点数、`n_dofs`、**结点 id 顺序**必须一致
//!   （否则 `DIMENSION_MISMATCH`）。全局自由度布局取 `stages[0].model`；
//! * 活动集**单调增长**：`E(k-1) ⊆ E(k)`（v1 只允许"新增单元"，拆除/钝化
//!   显式报错，见 §5）；
//! * 同 id 单元在相邻阶段模型里必须引用**相同的结点**（截面/材料参数求解器
//!   无法校验，约定按同参数重建）；
//! * `loads` 是**增量**：第 k 阶段把 `f_applied = Σ_{j≤k} loads_j` 作为总外荷载。
//!   这与 bio `runStaged()` 的"每阶段施加该阶段荷载、增量累加"一致。
//!   单元自身的**分布荷载**（`with_udl` / `set_local_distributed_load`）与
//!   **自重**在**该单元出生的阶段**一次性计入，之后不再重复（见 §2.4）。
//!
//! # 2. 语义（必须严格实现的四条）
//!
//! ## 2.1 全局自由度与结点编号
//!
//! 结点编号与 `ndf` 全局一致；`dof_index = 结点位置 × ndf + 分量`，与
//! [`crate::model::Model`] 相同。本阶段尚未激活的结点，其自由度在本阶段
//! 模型里是 `Unused`，**不进入方程组**——这就是"活动集变化"在求解层面的表现。
//!
//! ## 2.2 初始构形与刚体延伸
//!
//! 每阶段开始时：
//!
//! * **已激活**结点的位移 = 上一阶段末的位移（原样保留）；
//! * **本阶段新激活**结点的位移 = 上一阶段末构形的**刚体延伸**：
//!   由新单元的已激活端点定位，只做**平动 + 刚体转动**（一阶）：
//!
//!   ```text
//!     u_new = u_a + θ_a × (X_new − X_a),   θ_new = θ_a
//!   ```
//!
//!   其中 `a` 是新单元最近的已激活结点，`θ_a` 取该结点的**结点转角**
//!   （`ndf ≥ 6` 且三个转动分量都参与计算时），否则退化为上一阶段相邻
//!   单元弦的转角（小转角下二者等价）；都没有则 `θ_a = 0`（纯平动）。
//!   约束自由度**不**参与延伸：支座的位移由约束值（0）给出，不会被刚体延伸
//!   覆盖（否则会污染约束自由度上的内力）。
//!
//! 采用**一阶（小转角）**刚体转动是刻意的：线性梁单元的刚体位移模式是
//! `u_b = u_a + θ×ΔX` 的**精确**零刚度模式，因此 `K_e·u_act = 0` 逐位成立，
//! 线性阶段的结果与"一次成型"的一步分析**完全一致**（叠加原理）。二阶
//! （有限转动）刚体延伸会让线性单元产生 `O(θ²)` 的虚假安装内力；共旋单元
//! 的安装构形因此是一阶刚体转动（见 §5 已知局限）。
//!
//! ## 2.3 `u_act`：每个单元一份的**安装构形**，激活时固定
//!
//! 本模块给每个单元维护一份 `u_act`（单元局部自由度顺序）：
//!
//! * **阶段 0** 的单元：`u_act = 0`（在未变形构形上出生）；
//! * **第 k (>0) 阶段**新激活的单元：`u_act =` 本阶段起点位移在该单元
//!   自由度上的采样（已知结点取上一阶段末位移，新结点取刚体延伸）；
//! * 之后**永不改变**：状态跨阶段保留时，`u_act` 连同单元 id 一起保留。
//!
//! 内力按 `f = K·(u − u_act)` 计算（共旋 / 索单元按其自身语义，见下）。
//! 实现方式是在装配时把传给单元的**位移参数**替换为 `u − u_act`
//! （`staged::assemble_staged` 里的 `u_work`）：四个受支持单元族的
//! `tangent()` / `set_trial()` 本来就只依赖"位移参数"，所以
//!
//! * `Frame3D` / `Frame3DPlastic` / `Truss`：`f = K·(u − u_act) − f_equiv`
//!   （装配层再把 `f_equiv` 加回，残差里 `f_equiv` 净系数为 λ）；
//! * `Frame3DCorotational` / `TrussCorotational` / `Cable`：按各自的
//!   **共旋 / 索**公式在"相对安装构形的位移"上计算——出生瞬间参数为零，
//!   内力**恰好为 0**（不是近似 0）。
//!
//! 因此"出生无应力"是**结构性**的：激活瞬间 `u == u_act`（逐位），
//! 单元看到的是零位移。不需要任何"释放初应力"的后处理。
//!
//! ## 2.4 阶段内加载路径
//!
//! 阶段内做 Newton（子步数 = [`StagedNonlinearOptions::substeps`]）：
//!
//! ```text
//!   第 k 阶段：R(u) = F_prev + λ·ΔF_k − Σ_active f_e(u) ,   λ: 0 → 1
//!   F_prev  = Σ_{j<k} ΔF_j   （上一阶段末的累计总外荷载，含等效节点荷载）
//!   ΔF_k    = 本阶段 loads + **本阶段新激活单元**的等效节点荷载与自重
//! ```
//!
//! 于是 `λ = 0` 时 `u = u_prev` 且 `R = F_prev − Σ f_e(u_prev) ≈ 0`（上一阶段
//! 已收敛），加载路径从上一阶段末**连续**推进——这是"单元出生 + 增量续算"
//! 与 [`crate::nonlinear::solve_static_nonlinear_from`]（暖启动）在**荷载
//! 路径**上的关键差别：那里外荷载每次都按 λ 从 0 加到 1（"同一模型、位移
//! 续算、荷载重加"），本入口是"**活动集变化 + 单元出生 + 荷载增量 + 状态
//! 跨阶段**"。
//!
//! ⚠️ **每个阶段模型里的所有活动单元都必须按同一套参数重建**（截面、材料、
//! 分布荷载 `with_udl` / 温度 / 初始应变 …）：旧单元在本阶段模型里仍然参与
//! 刚度与内力，而反力 / 端力恢复用的是每个单元**自己**的 `f_equiv`
//! （`f_int = K·(u−u_act) − f_equiv`）。漏建旧单元的分布荷载不会影响位移
//! （增量荷载只由**新增单元**贡献，不会重复计数），但会让支座反力与端力
//! 少掉那份 `f_equiv`（典型表现：固定端弯矩差 `w·L_e²/12`）。
//! 求解器只校验结点一致，无法校验参数；这是 v1 的调用约定。
//!
//! # 3. 跨阶段状态保留
//!
//! 每阶段模型是独立的 `Model`，同一 id 的单元在下一阶段里是**新对象**。
//! 求解器在每阶段收敛后按 id 调用
//! [`Element::export_stage_state`](crate::element::Element::export_stage_state)
//! 导出**已提交**内变量，并在下一阶段模型里用
//! [`Element::import_stage_state`](crate::element::Element::import_stage_state)
//! 导入。目前唯一有内变量的受支持单元是
//! [`Frame3DPlastic`](crate::element::frame3d_plastic::Frame3DPlastic)：
//! 4 个铰的 `θp / β / Wp / max|M|`（16 个 f64）跨阶段搬运，`θp` 从上一阶段
//! **继续累积**，不会从 0 重来（也就不会在阶段交界处产生虚假的反向塑性流动）。
//!
//! # 4. 反力口径
//!
//! 与 [`crate::nonlinear::solve_static_nonlinear`] 一致（`λ = 1`）：
//!
//! ```text
//!   R = Σ_active f_int,e − F_applied       （只对被约束自由度）
//!   f_int,e = f_e(u) = tangent() 返回的内力（= K(u−u_act) − f_equiv）
//! ```
//!
//! 单元分布荷载的等效节点力 `f_equiv` 不参与反力平衡（它已在 `f_int` 里扣过
//! 一次）；自重按 `f_applied` 计（与线性路径同口径）；若模型含弹簧支座或 MPC，
//! 按与静力分析一致的支座/传递口径计入反力（见 §5）。
//!
//! # 5. 已知局限（显式不做，遇到即报错，绝不静默降级）
//!
//! | 项 | 处理 |
//! |---|---|
//! | 线性壳（`Shell4` / `Shell3`）、`Link`、节点弹簧支座、线性 MPC / 刚性楼板 | ✅ **已支持**（`Shell4` / `Shell3` / `Link` 按 `u_act` 出生无应力；MPC 做 `TᵀKT` 凝聚与支座反力传递；`k > 0` 阶段暂不支持 `rhs ≠ 0`） |
//! | 共旋壳（`Shell4Corotational`）、纯板/纯膜、实体（`Hex8` / `Tet4`） | `NOT_IMPLEMENTED` |
//! | 拆除 / 钝化（活动集收缩） | `INVALID_MODEL`（只允许新增单元） |
//! | 支座移动 / 体系转换（非零指定位移） | `NOT_IMPLEMENTED` |
//! | 阶段间改变截面/材料（同 id 单元） | 求解器只校验结点一致，参数由调用方保证一致（v1 只允许"新增单元"） |
//! | 龄期 / 徐变 / 收缩 | 不做（没有时间积分） |
//! | 组合（荷载组合 / 包络） | 不做（由调用方逐组合调用） |
//! | 共旋单元的**有限转动**安装构形 | v1 用一阶刚体转动（§2.2）；安装时已有有限转角且后续大转动的组合会有二阶误差 |
//!
//! 另外：纯桁架模型（`ndf ≤ 3`，结点没有转角自由度）的刚体延伸只能取
//! "相邻单元弦的转角"或纯平动；对**铰接节点**而言"刚体转动"本身没有唯一
//! 定义，这是物理上的模型选择，不是数值近似。
//!
//! # 6. 与相邻入口的分工
//!
//! | 入口 | 模型 | 位移起点 | 荷载 | 活动集 | 内变量 |
//! |---|---|---|---|---|---|
//! | `solve_static_nonlinear` | 一个 | `u = 0` | λ: 0→1 | 固定 | 从零开始 |
//! | `solve_static_nonlinear_from` | 一个 | `u_initial` | λ: 0→1（重加） | 固定 | 从已提交状态继续 |
//! | **`solve_staged_nonlinear`** | **每阶段一个** | 上一阶段末 | **增量** | **逐阶段扩大** | **按 id 跨模型搬运** |
//!
//! # 7. 单阶段 = 一次性（逐位等价）
//!
//! `stages.len() == 1` 且 `gravity == 0` 时，本入口与
//! [`crate::nonlinear::solve_static_nonlinear`] 在如下选项下**逐位一致**
//! （位移与反力 `to_bits` 相同，见 `tests/staged_nonlinear.rs`）：
//!
//! ```text
//!   NonlinearOptions { max_iter: o.max_iter, tol: o.tolerance,
//!                      energy_tol: 1e-10, load_steps: o.substeps,
//!                      max_cutbacks: 8 }
//! ```
//!
//! 即 `energy_tol / max_cutbacks` 取 [`crate::nonlinear::NonlinearOptions`]
//! 的**缺省值**；本模块单个阶段的 Newton 循环与该入口逐步同构（同一收敛
//! 判据、同一机器精度地板、同一自动折半）。`gravity ≠ 0` 时多一份自重
//! （`solve_static_nonlinear` 本身不处理重力）。

use std::collections::{HashMap, HashSet};

use crate::analysis::{add_spring_terms, ElementForces, Loads};
use crate::assembly::CooAssembler;
use crate::element::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};
use crate::mpc::{build_reduction, MpcReduction};
use crate::state::{capture_element_states, restore_element_states, ElementState};

/// 能量收敛判据的相对容差（与
/// [`crate::nonlinear::NonlinearOptions::default`] 的 `energy_tol` 相同）。
///
/// 放在这里（而不是暴露成选项）是为了让 `solve_staged_nonlinear` 的收敛
/// 行为**只**由 [`StagedNonlinearOptions::tolerance`] 决定，同时与
/// `solve_static_nonlinear` 的缺省设置逐位对齐（见模块文档 §7）。
const ENERGY_TOL: f64 = 1e-10;

/// 最大自动折半次数（与 [`crate::nonlinear::NonlinearOptions::default`] 一致）。
const MAX_CUTBACKS: usize = 8;

/// 一个施工阶段的输入。
///
/// `model` **只含该阶段的活动单元**（活动集单调增长，见模块文档 §1），
/// 但结点表与 `ndf` 是全局的；`loads` 是该阶段**新施加**的荷载（增量）；
/// `gravity` 只作用于**本阶段新激活单元**的自重。
pub struct StagedNonlinearStage<'a> {
    /// 该阶段的活动子模型（结点表/`ndf` 全局一致）。
    pub model: &'a Model,
    /// 该阶段**新施加**的集中荷载（增量；不是累计值）。
    pub loads: &'a Loads,
    /// 该阶段新激活单元的自重加速度（`0` = 不计自重；单位 m/s²，
    /// 只在 `model` 的元素带密度/自重时才产生荷载）。
    pub gravity: f64,
}

/// 施工阶段非线性求解选项。
#[derive(Debug, Clone)]
pub struct StagedNonlinearOptions {
    /// 每个子步最大 Newton 迭代次数。
    pub max_iter: usize,
    /// 残差相对容差（相对当前子步的增量荷载水平；与
    /// [`crate::nonlinear::NonlinearOptions::tol`] 同口径，另有机器精度地板）。
    pub tolerance: f64,
    /// 每阶段内的荷载子步数（**≥ 1**；`1` = 一个子步加载到该阶段目标）。
    pub substeps: usize,
}

impl Default for StagedNonlinearOptions {
    fn default() -> Self {
        Self {
            max_iter: 30,
            tolerance: 1e-8,
            substeps: 4,
        }
    }
}

/// 施工阶段内一个**成功收敛的增量步**（阶段内步）的结果。
///
/// 阶段内步号从 `0` 开始，按**成功步**递增（折半重试的失败试探步不出现）。
/// 线性阶段的 `steps` 恒为 1 项（阶段末、`load_factor = 1`）；非线性阶段按
/// 实际成功增量步逐一给出，最后一项就是阶段末结果。
#[derive(Debug, Clone)]
pub struct StagedStepResult {
    /// 阶段内载荷因子 `λ`（相对本阶段增量；`0 < λ ≤ 1`，阶段末 = 1）。
    pub load_factor: f64,
    /// 该步收敛后的全局位移（长度 = 总自由度数）。
    pub displacements: Vec<f64>,
    /// 该步的支座反力（口径同阶段末 `reactions`，但外荷载按 `λ` 计入）。
    pub reactions: Vec<f64>,
    /// 该步的弹簧力（结构作用在弹簧/地面上的力；仅弹簧支座自由度非零）。
    pub spring_forces: Vec<f64>,
    /// 该步的逐单元局部端力（顺序 = 阶段 `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
    /// 该步成功收敛所用的 Newton 迭代次数。
    pub iterations: usize,
}

/// 恢复施工阶段内某一步（端力/反力/弹簧力）所需的**阶段级上下文**。
///
/// 内变量本身走 [`crate::state::ElementState`]（每步开始前的快照）；本结构
/// 保存无法从内变量重建、但端力恢复需要的安装/荷载上下文：
///
/// * `u_act`：各单元安装构形（只含非零项；线性/共旋单元按 `u − u_act` 计算）；
/// * `birth_gravity`：单元出生阶段的自重加速度（只含非零项，用于端力扣自重）；
/// * `new_ids`：本阶段新激活单元（阶段内载荷因子只缩放这些单元的比例荷载）；
/// * `applied_before` / `applied_increment`：本阶段起点累计真实外荷载（集中
///   荷载 + 自重）与本阶段增量，用于按 `λ` 恢复反力；
///
/// `u_act` 由调用方按结果里的阶段安装构形传入（见
/// [`StagedNonlinearStageResult::context`]）；其余字段可由
/// [`staged_stage_context`] 从原始阶段输入重建。
#[derive(Debug, Clone)]
pub struct StagedStageContext {
    pub new_ids: Vec<u32>,
    pub u_act: Vec<(u32, Vec<f64>)>,
    pub birth_gravity: Vec<(u32, f64)>,
    pub applied_before: Vec<f64>,
    pub applied_increment: Vec<f64>,
}

/// 按荷载步恢复的施工阶段内步结果。
#[derive(Debug, Clone)]
pub struct StagedStepRecovery {
    /// 该步的全局位移（与输入位移相同）。
    pub displacements: Vec<f64>,
    /// 该步的支座反力。
    pub reactions: Vec<f64>,
    /// 该步的弹簧力。
    pub spring_forces: Vec<f64>,
    /// 该步的逐单元局部端力（顺序 = 阶段 `Model::elements`）。
    pub element_forces: Vec<ElementForces>,
}

/// 单个阶段的求解结果。
#[derive(Debug, Clone)]
pub struct StagedNonlinearStageResult {
    /// 该阶段末的**全局**位移向量（长度 = `stages[0].model.n_dofs()`）。
    ///
    /// 全局 dof 布局，因此各阶段的向量是**同一套自由度**上的值，可直接逐位
    /// 比较/相减。
    pub displacements: Vec<f64>,
    /// 该阶段末的支座反力（口径见模块文档 §4；非约束自由度上为 0）。
    pub reactions: Vec<f64>,
    /// 该阶段末的**弹簧力**（结构作用在弹簧/地面上的力；仅弹簧支座自由度非零）。
    pub spring_forces: Vec<f64>,
    /// 该阶段 Newton 迭代总次数（含自动折半重试的迭代，与
    /// [`crate::nonlinear::NonlinearResult::total_iterations`] 同口径）。
    pub iterations: usize,
    /// 该阶段是否收敛到 `λ = 1`（成功返回时恒为 `true`；不收敛会报错）。
    pub converged: bool,
    /// 本阶段**新激活**的单元 id（相对上一阶段新增；按阶段模型中的顺序）。
    pub activated: Vec<u32>,
    /// 该阶段末的**逐单元局部端力**（顺序 = 该阶段 `Model::elements`；
    /// 口径同 [`ElementForces`]，供施工阶段内力/弯矩校核）。
    ///
    /// 这是对任务书结果结构的**附加字段**（只增不改）：施工阶段验收需要
    /// "下柱顶弯矩"等杆端内力，而端力取决于各单元的 `u_act`，调用方无法在
    /// 外部复算。
    pub element_forces: Vec<ElementForces>,
    /// **阶段内成功步**（线性阶段只有 1 项 = 阶段末；非线性阶段逐成功增量步）。
    ///
    /// 最后一项恒等于本阶段末结果（`displacements` / `reactions` / `spring_forces`
    /// / `element_forces`）。失败/折半试探步不记录；不收敛时整个求解返回错误，
    /// 不会返回不完整阶段。
    pub steps: Vec<StagedStepResult>,
    /// 与 [`Self::steps`] 一一对应的“该步开始前的已提交最小单元状态”。
    ///
    /// 用 [`recover_staged_step`] 可只看这些状态重做一次单元试探，恢复该步的
    /// 端力/反力/弹簧力，而不必保存每步的完整内力场。
    pub step_states: Vec<Vec<ElementState>>,
    /// 恢复本阶段内步所需的最小上下文（见 [`StagedStageContext`]）。
    pub context: StagedStageContext,
}

/// 施工阶段非线性分析结果。
#[derive(Debug, Clone)]
pub struct StagedNonlinearResult {
    /// 逐阶段结果（顺序与输入 `stages` 一致）。
    pub stages: Vec<StagedNonlinearStageResult>,
    /// 所有阶段是否都收敛（成功返回时恒为 `true`；任一阶段不收敛会报错）。
    pub converged: bool,
}

/// **施工阶段非线性分析**：逐阶段"增量续算 + 单元出生"，内变量按单元 id 跨阶段保留。
///
/// 详细语义见[模块文档](self)：
///
/// * 全局自由度取 `stages[0].model.n_dofs()`，结点编号全局一致；
/// * 每阶段起点：已激活结点保留上一阶段末位移，新激活结点取**刚体延伸**；
/// * 新单元安装构形 `u_act` 固定，内力 `f = K(u − u_act)` ⇒ **出生无应力**；
/// * 残差 `R = F_prev + λ·ΔF_k − Σ_active f_e(u)`，阶段内可分子步；
/// * `Frame3DPlastic` 的铰状态（`θp / β / Wp`）跨阶段搬运；
/// * 反力口径与 [`crate::nonlinear::solve_static_nonlinear`] 一致。
///
/// # 错误
///
/// * `DIMENSION_MISMATCH`：各阶段 `ndf` / 结点数 / `n_dofs` / 结点 id 不一致；
///   `Loads` 分量越界；
/// * `INVALID_MODEL`：阶段为空、选项非法（`substeps == 0` 等）、活动集收缩
///   （拆除/钝化）、同 id 单元结点不一致、荷载施加在无效自由度上、某阶段
///   不可平衡（全约束但有外荷载）、含**非零指定位移**（支座移动）；
/// * `NOT_IMPLEMENTED`：含共旋壳/纯板/纯膜/实体等不支持阶段化的对象；
/// * `MATRIX_SINGULAR` / `LINEAR_ALGEBRA`：切线矩阵奇异（结构失稳等）；
/// * 不收敛（迭代超限且折半耗尽）报 `INVALID_MODEL`，消息给出阶段号与载荷因子。
pub fn solve_staged_nonlinear(
    stages: &[StagedNonlinearStage<'_>],
    options: &StagedNonlinearOptions,
) -> Result<StagedNonlinearResult> {
    // 结点局部坐标轴：施工阶段按**全局**自由度做残差/平衡，局部轴目前只在线性
    // 静力里实现 —— 任一阶段含局部轴就显式拒绝（fail-closed）。
    for stage in stages {
        crate::analysis::ensure_no_node_axes(stage.model)?;
        // P4.1：纯板/纯膜不支持施工阶段（阶段化要求 2 结点/安装构形语义）。
        stage.model.ensure_no_plate_or_membrane("施工阶段分析")?;
        stage.model.ensure_no_tension_membrane("施工阶段分析")?;
        // P5.1：实体单元只交付线性静力 + 模态（阶段化要求 2 结点/安装构形，P5.2）。
        stage.model.ensure_no_any_solid("施工阶段分析")?;
    }
    validate(stages, options)?;

    // 每次完整施工阶段序列都从干净的单元状态起步（防止同一批 Model 被反复调用时
    // 复用上一轮 `staged_born` / 塑性铰历史）；若途中出错，则由守卫清理残留状态，
    // 正常完成时保留末阶段状态供 `export_stage_state` 等诊断查询。
    for stage in stages {
        stage.model.reset_state();
    }
    struct StagedFailureGuard<'a> {
        stages: &'a [StagedNonlinearStage<'a>],
        armed: bool,
    }
    impl Drop for StagedFailureGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                for stage in self.stages {
                    stage.model.reset_state();
                }
            }
        }
    }
    let mut failure_guard = StagedFailureGuard {
        stages,
        armed: true,
    };

    let n = stages[0].model.n_dofs();
    let mut u_prev = vec![0.0f64; n];
    // 累计**总**外荷载（真实外力 + 等效节点荷载），用于残差 `F_prev`。
    let mut f_ext_cum = vec![0.0f64; n];
    // 累计**真实外力**（集中荷载 + 自重），只用于反力口径。
    let mut f_applied_cum = vec![0.0f64; n];
    // 单元 id → 安装构形 `u_act`（单元局部自由度顺序）。缺省 = 全零（跳过平移）。
    let mut act: HashMap<u32, Vec<f64>> = HashMap::new();
    // 单元 id → 出生阶段的重力加速度（最终端力恢复时扣除自重一致荷载）。
    let mut birth_gravity: HashMap<u32, f64> = HashMap::new();
    // 上一阶段末按 id 导出的已提交内变量。
    let mut ext_state: HashMap<u32, Vec<f64>> = HashMap::new();
    let mut prev_ids: HashSet<u32> = HashSet::new();
    let mut prev_model: Option<&Model> = None;
    let mut results = Vec::with_capacity(stages.len());

    for (k, stage) in stages.iter().enumerate() {
        let model = stage.model;
        // 混合释放（Conflict）是线性静力的合法铰接节点；施工阶段的自由度
        // 分类只处理 Active/Released，显式拒绝而不是漏掉刚度（fail-closed）。
        model.reject_mixed_release(&format!("施工阶段 {}", k + 1))?;
        model.check_release_mechanisms()?;
        check_staged_spring_conflicts(model)?;
        let mpc = build_reduction(model)?;
        if let Some(ref red) = mpc {
            for row in &red.slaves {
                if k > 0 && row.rhs != 0.0 {
                    return Err(FemError::NotImplemented(
                        "施工阶段在后续阶段（k > 0）暂不支持带非零常数项 rhs 的 MPC；\
                         刚性楼板与主从刚接（rhs = 0）已完整支持",
                    ));
                }
                let sp = row.slave / model.ndf;
                let sc = row.slave % model.ndf;
                if model.constraint_value(sp, sc).is_some() {
                    return Err(FemError::Invalid(format!(
                        "施工阶段 {}: MPC 从自由度（节点 {} 分量 {sc}）同时被强约束",
                        k + 1,
                        model.node(sp).id
                    )));
                }
            }
        }
        let states = model.dof_states()?;

        // ---- 1. 本阶段活动集与新增单元 ----
        let cur_ids: Vec<u32> = model.elements.iter().map(|e| e.id()).collect();
        let new_ids: Vec<u32> = if k == 0 {
            cur_ids.clone()
        } else {
            cur_ids
                .iter()
                .copied()
                .filter(|id| !prev_ids.contains(id))
                .collect()
        };

        // ---- 2. 起点位移：上一阶段末 + 新激活结点的刚体延伸 ----
        let mut u = u_prev.clone();
        if k > 0 && !new_ids.is_empty() {
            let pm = prev_model.ok_or_else(|| {
                FemError::Invalid("施工阶段：缺少上一阶段模型（内部错误）".into())
            })?;
            assign_rigid_extension(model, pm, &u_prev, &new_ids, &states, &mut u)?;
        }

        // ---- 3. 新单元的安装构形 u_act（激活时固定；= 起点位移在该单元上的采样）----
        for id in &new_ids {
            let el = find_element(model, *id).ok_or(FemError::UnknownElement(*id))?;
            let dofs = model.element_dof_indices(el)?;
            let a: Vec<f64> = dofs.iter().map(|&d| u[d]).collect();
            // 直线 / 共旋类单元用 u−u_act 制造无应力出生；悬链线索直接看实际
            // 安装构形（原长重算由下面的 staged_prepare_birth 完成）。
            if el.staged_uses_u_act() && a.iter().any(|v| *v != 0.0) {
                act.insert(*id, a);
            }
            birth_gravity.insert(*id, stage.gravity);
            // 悬链线索在出生阶段按实际弦长重算无应力原长，并把阶段自重写入
            // 恒定分布荷载；其它单元默认空实现。
            let coords = model.element_coords(el)?;
            let dof_index = model.element_dof_indices(el)?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &u,
                dof_index: &dof_index,
            };
            el.staged_prepare_birth(&ctx, stage.gravity)?;
        }

        // ---- 4. 跨阶段内变量导入（同 id 单元）----
        for el in &model.elements {
            if let Some(st) = ext_state.get(&el.id()) {
                el.import_stage_state(st)?;
            }
        }

        // ---- 5. 本阶段增量荷载 ΔF_k ----
        let (df_applied, df_equiv) = stage_incremental_loads(
            model,
            stage.loads,
            stage.gravity,
            &new_ids,
            &states,
            mpc.as_ref(),
            k + 1,
        )?;
        let df_all: Vec<f64> = (0..n).map(|d| df_applied[d] + df_equiv[d]).collect();
        let f_applied_before = f_applied_cum.clone();
        // 阶段内步历史：线性阶段（全部活动单元都是线性单元）保持单步语义；
        // 含非线性单元的阶段逐成功增量步记录。
        let nonlinear_stage = model.elements.iter().any(|el| el.staged_is_nonlinear());
        let stage_start_state = capture_element_states(model);
        let step_recorder = StagedStepRecorder {
            birth_gravity: &birth_gravity,
            df_applied: &df_applied,
            f_applied_before: &f_applied_before,
        };

        // ---- 6. 阶段内 Newton（子步 + 自动折半）----
        let new_id_set: HashSet<u32> = new_ids.iter().copied().collect();
        let outcome = solve_stage(
            model,
            u,
            &df_all,
            &f_ext_cum,
            k == 0,
            &states,
            mpc.as_ref(),
            &act,
            &new_id_set,
            options,
            if nonlinear_stage {
                Some(&step_recorder)
            } else {
                None
            },
        )?;
        u_prev = outcome.u;

        // ---- 7. 导出本阶段末的已提交内变量（给下一阶段）----
        ext_state.clear();
        for el in &model.elements {
            if let Some(st) = el.export_stage_state() {
                ext_state.insert(el.id(), st);
            }
        }

        // ---- 8. 累计荷载 ----
        for d in 0..n {
            f_ext_cum[d] += df_all[d];
            f_applied_cum[d] += df_applied[d];
        }

        // ---- 9. 反力 + 逐单元端力（口径与 solve_static_nonlinear / mpc 一致）----
        // 结果恢复必须看到 λ = 1 的分布荷载（阶段末状态），与一次性分析口径一致。
        for el in &model.elements {
            el.set_load_factor(1.0);
        }
        let (f_int_all, element_forces) =
            recover_staged(model, &u_prev, &act, &birth_gravity, &new_id_set, 1.0)?;
        let reactions = staged_reactions(model, &f_int_all, &u_prev, &f_applied_cum, mpc.as_ref());
        let spring_forces = staged_spring_forces(model, &u_prev);

        // 阶段内步：非线性阶段用记录的成功步，最后一步强制对齐阶段末结果；
        // 线性阶段（或无自由度的合成阶段）只给一个阶段末步。
        let mut step_results = outcome.steps;
        let mut step_states = outcome.step_states;
        if nonlinear_stage && !step_results.is_empty() {
            if let Some(last) = step_results.last_mut() {
                last.load_factor = 1.0;
                last.displacements = u_prev.clone();
                last.reactions = reactions.clone();
                last.spring_forces = spring_forces.clone();
                last.element_forces = element_forces.clone();
            }
        } else {
            step_results = vec![StagedStepResult {
                load_factor: 1.0,
                displacements: u_prev.clone(),
                reactions: reactions.clone(),
                spring_forces: spring_forces.clone(),
                element_forces: element_forces.clone(),
                iterations: outcome.iterations,
            }];
            step_states = vec![stage_start_state];
        }
        let mut u_act_ctx: Vec<(u32, Vec<f64>)> = act
            .iter()
            .map(|(id, values)| (*id, values.clone()))
            .collect();
        u_act_ctx.sort_by_key(|(id, _)| *id);
        let mut birth_gravity_ctx: Vec<(u32, f64)> = birth_gravity
            .iter()
            .filter(|(_, gravity)| **gravity != 0.0)
            .map(|(id, gravity)| (*id, *gravity))
            .collect();
        birth_gravity_ctx.sort_by_key(|(id, _)| *id);
        let context = StagedStageContext {
            new_ids: new_ids.clone(),
            u_act: u_act_ctx,
            birth_gravity: birth_gravity_ctx,
            applied_before: f_applied_before,
            applied_increment: df_applied,
        };

        results.push(StagedNonlinearStageResult {
            displacements: u_prev.clone(),
            reactions,
            spring_forces,
            iterations: outcome.iterations,
            converged: outcome.converged,
            activated: new_ids,
            element_forces,
            steps: step_results,
            step_states,
            context,
        });
        prev_ids = cur_ids.into_iter().collect();
        prev_model = Some(model);
    }

    let converged = results.iter().all(|r| r.converged);
    failure_guard.armed = false;
    Ok(StagedNonlinearResult {
        stages: results,
        converged,
    })
}

/// 计算一个阶段的增量荷载：返回（真实外力 `df_applied`，等效节点荷载 `df_equiv`）。
///
/// 真实外力 = 本阶段集中荷载 + 本阶段新激活单元的自重；等效节点荷载 = 本阶段
/// 新激活单元的 [`Element::nonlinear_equivalent_nodal_loads`]。求解与恢复上下文
/// 共用同一实现，保证两步口径一致。
#[allow(clippy::too_many_arguments)]
fn stage_incremental_loads(
    model: &Model,
    loads: &Loads,
    gravity: f64,
    new_ids: &[u32],
    states: &[Vec<DofState>],
    mpc: Option<&MpcReduction>,
    stage_no: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = model.n_dofs();
    let mut df_applied = vec![0.0f64; n];
    let mut df_equiv = vec![0.0f64; n];
    for (&(node, comp), &value) in loads.iter() {
        let pos = model.node_pos(node)?;
        if comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "阶段 {stage_no}: 荷载分量 {comp} 超出 ndf {}（节点 {node}）",
                model.ndf
            )));
        }
        let d = model.dof_index(pos, comp);
        let dof_usable = states[pos][comp] == DofState::Active
            || model.has_spring(pos, comp)
            || mpc.is_some_and(|red| red.is_mpc_dof(d));
        if model.constraint_value(pos, comp).is_none() && !dof_usable {
            return Err(FemError::Invalid(format!(
                "阶段 {stage_no}: 荷载施加在无效自由度上（节点 {node} 分量 {comp}）：该自由度在本阶段\
                 活动集里没有被任何单元使用（或被端部释放）。请把该荷载放到它真正被激活的阶段"
            )));
        }
        df_applied[d] += value;
    }
    let zero_u = vec![0.0f64; n];
    for id in new_ids {
        let el = find_element(model, *id).ok_or(FemError::UnknownElement(*id))?;
        let coords = model.element_coords(el)?;
        let dof_index = model.element_dof_indices(el)?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &zero_u,
            dof_index: &dof_index,
        };
        let fe = el.nonlinear_equivalent_nodal_loads(&ctx)?;
        if fe.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "阶段 {stage_no}: 单元 {id} 返回 {} 个等效节点荷载，期望 {}",
                fe.len(),
                dof_index.len()
            )));
        }
        for (a, &d) in dof_index.iter().enumerate() {
            df_equiv[d] += fe[a];
        }
    }
    if gravity != 0.0 {
        for id in new_ids {
            let el = find_element(model, *id).ok_or(FemError::UnknownElement(*id))?;
            let coords = model.element_coords(el)?;
            let dof_index = model.element_dof_indices(el)?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &zero_u,
                dof_index: &dof_index,
            };
            let sw = el.self_weight(&ctx, gravity)?;
            if sw.len() != dof_index.len() {
                return Err(FemError::Dimension(format!(
                    "阶段 {stage_no}: 单元 {id} 返回 {} 个自重节点力，期望 {}",
                    sw.len(),
                    dof_index.len()
                )));
            }
            for (a, &d) in dof_index.iter().enumerate() {
                df_applied[d] += sw[a];
            }
        }
    }
    Ok((df_applied, df_equiv))
}

/// 施工阶段反力（被约束自由度、弹簧支座自由度与 MPC 传递；口径同阶段末结果）。
fn staged_reactions(
    model: &Model,
    f_int_all: &[f64],
    u: &[f64],
    f_applied: &[f64],
    mpc: Option<&MpcReduction>,
) -> Vec<f64> {
    let n = model.n_dofs();
    let mut reactions = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let d = model.dof_index(pos, c);
            if model.constraint_value(pos, c).is_some() {
                reactions[d] = f_int_all[d] - f_applied[d];
            } else {
                let ks = model.spring_stiffness(pos, c);
                if ks != 0.0 {
                    // 地面经弹簧作用在结构上的反力（与 LinearResult / NonlinearResult 同口径）
                    reactions[d] = -ks * u[d];
                }
            }
        }
    }
    // MPC 约束力向支座主自由度传递（与 mpc.rs §3.2 同口径，保证整体外力平衡 ΣR = -ΣF）。
    if let Some(red) = mpc {
        for row in &red.slaves {
            let s = row.slave;
            let sp = s / model.ndf;
            let sc = s % model.ndf;
            let ks = model.spring_stiffness(sp, sc);
            let q_s = f_int_all[s] + ks * u[s] - f_applied[s];
            for &(m_dof, coef) in &row.masters {
                let mp = m_dof / model.ndf;
                let mc = m_dof % model.ndf;
                if model.constraint_value(mp, mc).is_some() {
                    reactions[m_dof] += coef * q_s;
                }
            }
        }
    }
    reactions
}

/// 施工阶段弹簧力（与位移同号：结构作用在弹簧/地面上的力）。
fn staged_spring_forces(model: &Model, u: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; model.n_dofs()];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let ks = model.spring_stiffness(pos, c);
            if ks != 0.0 {
                let d = model.dof_index(pos, c);
                out[d] = ks * u[d];
            }
        }
    }
    out
}

// ======================================================================
// 输入校验
// ======================================================================

fn validate(stages: &[StagedNonlinearStage<'_>], options: &StagedNonlinearOptions) -> Result<()> {
    if stages.is_empty() {
        return Err(FemError::Invalid(
            "施工阶段非线性：阶段列表为空（至少需要 1 个阶段）".into(),
        ));
    }
    if options.substeps == 0 {
        return Err(FemError::Invalid(
            "施工阶段非线性：substeps 必须 ≥ 1（每个阶段至少一个荷载子步）".into(),
        ));
    }
    if options.max_iter == 0 {
        return Err(FemError::Invalid(
            "施工阶段非线性：max_iter 必须 ≥ 1".into(),
        ));
    }
    if !(options.tolerance.is_finite() && options.tolerance > 0.0) {
        return Err(FemError::Invalid(format!(
            "施工阶段非线性：tolerance 必须为有限正值，实际 {}",
            options.tolerance
        )));
    }
    let m0 = stages[0].model;
    if m0.n_dofs() == 0 {
        return Err(FemError::Invalid(
            "施工阶段非线性：第一个阶段模型没有任何结点/自由度".into(),
        ));
    }
    for (k, st) in stages.iter().enumerate() {
        let m = st.model;
        if m.ndf != m0.ndf || m.n_dofs() != m0.n_dofs() || m.n_nodes() != m0.n_nodes() {
            return Err(FemError::Dimension(format!(
                "施工阶段 {}: 全局布局不一致（ndf {} vs {}，n_dofs {} vs {}，结点数 {} vs {}）。\
                 所有阶段模型必须共享同一套全局结点编号与 ndf",
                k + 1,
                m.ndf,
                m0.ndf,
                m.n_dofs(),
                m0.n_dofs(),
                m.n_nodes(),
                m0.n_nodes()
            )));
        }
        for pos in 0..m.n_nodes() {
            if m.node(pos).id != m0.node(pos).id {
                return Err(FemError::Dimension(format!(
                    "施工阶段 {}: 第 {pos} 个结点的 id 为 {}，但阶段 1 是 {}。\
                     所有阶段模型必须使用相同的结点顺序（全局自由度布局一致）",
                    k + 1,
                    m.node(pos).id,
                    m0.node(pos).id
                )));
            }
        }
        if !st.gravity.is_finite() {
            return Err(FemError::Invalid(format!(
                "施工阶段 {}: gravity 必须为有限值，实际 {}",
                k + 1,
                st.gravity
            )));
        }
        check_stage_capabilities(m, k)?;
    }
    check_monotone_growth(stages)?;
    Ok(())
}

/// 校验同一自由度不同时带弹簧与强位移约束（与 `check_spring_constraint_conflicts` 同口径，
/// 但不拦 MPC——施工阶段已独立支持 MPC 凝聚）。
fn check_staged_spring_conflicts(model: &Model) -> Result<()> {
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if model.has_spring(pos, c) && model.is_fixed(pos, c) {
                return Err(FemError::Invalid(format!(
                    "节点 {} 的自由度 {c} 同时有弹簧支座（k = {:.6e}）与位移约束（{:.6e}）：\
                     约束自由度上加弹簧在物理上矛盾，请二选一",
                    model.node(pos).id,
                    model.spring_stiffness(pos, c),
                    model.constraint_value(pos, c).unwrap_or(0.0),
                )));
            }
        }
    }
    Ok(())
}

/// 阶段化能力校验：支持杆系 / Link / 线性 Shell4 / Shell3 / 节点弹簧 / MPC（刚性楼板）；
/// 仍对未支持单元（实体 / 共旋壳 / 纯板膜等）与非零指定位移显式拒绝。
fn check_stage_capabilities(m: &Model, k: usize) -> Result<()> {
    for el in &m.elements {
        if !el.staged_supported() {
            return Err(FemError::NotImplemented(
                "施工阶段当前支持杆系（Frame3D / Frame3DCorotational / Frame3DPlastic / \
                 Truss / TrussCorotational / Cable）、Link 与线性壳（Shell4 / Shell3）；\
                 共旋壳、实体（Hex8 / Tet4）、纯板/纯膜等暂不支持阶段化",
            ));
        }
    }
    for pos in 0..m.n_nodes() {
        for c in 0..m.ndf {
            if let Some(v) = m.constraint_value(pos, c) {
                if v != 0.0 {
                    return Err(FemError::NotImplemented(
                        "施工阶段暂不支持支座移动 / 体系转换（非零指定位移）：\
                         请把阶段化分析用零位移约束表达，或对每个阶段单独调用 \
                         solve_static_nonlinear_from",
                    ));
                }
            }
        }
    }
    let _ = k;
    Ok(())
}

/// 活动集**单调增长**校验：上一阶段的单元、支座约束、节点弹簧与 MPC 必须全部保留在本阶段
/// （v1 只允许"新增"，不支持拆除/钝化或篡改已有边界条件）。
fn check_monotone_growth(stages: &[StagedNonlinearStage<'_>]) -> Result<()> {
    let mut prev_elems: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut prev_model: Option<&Model> = None;
    for (k, st) in stages.iter().enumerate() {
        let m = st.model;
        let mut cur_elems: HashMap<u32, Vec<u32>> = HashMap::new();
        for el in &m.elements {
            let id = el.id();
            let mut ids = Vec::new();
            el.node_ids(&mut ids);
            if cur_elems.insert(id, ids).is_some() {
                return Err(FemError::Invalid(format!(
                    "施工阶段 {}: 单元 id {id} 在同一阶段模型里重复",
                    k + 1
                )));
            }
        }
        for (id, pids) in &prev_elems {
            match cur_elems.get(id) {
                None => {
                    return Err(FemError::Invalid(format!(
                        "施工阶段 {}: 上一阶段的单元 id {id} 在本阶段消失了。\
                         施工阶段 v1 只支持**新增单元**，不支持拆除/钝化（活动集必须单调增长）",
                        k + 1
                    )));
                }
                Some(ids) if ids != pids => {
                    return Err(FemError::Invalid(format!(
                        "施工阶段 {}: 单元 id {id} 的结点 {:?} 与上一阶段 {:?} 不一致。\
                         v1 只允许新增单元；同 id 单元必须按相同参数重建（求解器无法校验\
                         截面/材料，请调用方保证一致）",
                        k + 1,
                        ids,
                        pids
                    )));
                }
                Some(_) => {}
            }
        }
        if let Some(pm) = prev_model {
            let nn = m.n_nodes();
            let ndf = m.ndf;
            for pos in 0..nn {
                for comp in 0..ndf {
                    if let Some(vp) = pm.constraint_value(pos, comp) {
                        match m.constraint_value(pos, comp) {
                            None => {
                                return Err(FemError::Invalid(format!(
                                    "施工阶段 {}: 节点下标 {pos} 分量 {comp} 上一阶段的支座约束在本阶段消失了（不支持拆除支座）",
                                    k + 1
                                )));
                            }
                            Some(vc)
                                if !vc.is_finite()
                                    || !vp.is_finite()
                                    || (vc - vp).abs() > 1e-12 * (1.0 + vp.abs()) =>
                            {
                                return Err(FemError::Invalid(format!(
                                    "施工阶段 {}: 节点下标 {pos} 分量 {comp} 约束值从 {vp} 变为 {vc}（不支持变更已有支座约束）",
                                    k + 1
                                )));
                            }
                            Some(_) => {}
                        }
                    }
                    let kp = pm.spring_stiffness(pos, comp);
                    if kp > 0.0 {
                        let kc = m.spring_stiffness(pos, comp);
                        if !kc.is_finite() || kc < kp {
                            return Err(FemError::Invalid(format!(
                                "施工阶段 {}: 节点下标 {pos} 分量 {comp} 弹簧刚度从 {kp} 减小为 {kc}（不支持拆除或削弱弹簧）",
                                k + 1
                            )));
                        }
                    }
                }
            }
            for pm_mpc in &pm.mpcs {
                match m.mpcs.iter().find(|cm| cm.slave == pm_mpc.slave) {
                    None => {
                        return Err(FemError::Invalid(format!(
                            "施工阶段 {}: 从自由度 {} 上的 MPC 在本阶段消失了（不支持拆除 MPC）",
                            k + 1,
                            pm_mpc.slave
                        )));
                    }
                    Some(cm) if cm != pm_mpc => {
                        return Err(FemError::Invalid(format!(
                            "施工阶段 {}: 从自由度 {} 上的 MPC 定义与上一阶段不一致（不支持修改已有 MPC）",
                            k + 1,
                            pm_mpc.slave
                        )));
                    }
                    Some(_) => {}
                }
            }
        }
        prev_elems = cur_elems;
        prev_model = Some(m);
    }
    Ok(())
}

// ======================================================================
// 刚体延伸
// ======================================================================

/// 给本阶段**新激活结点**赋"上一阶段末构形的刚体延伸"位移。
///
/// 规则（见模块文档 §2.2）：
///
/// * 已激活结点（上一阶段有单元使用，或带约束）保留上一阶段末位移；
/// * 新结点由所属新单元的**已激活端点** `a` 定位：
///   `u_new = u_a + θ_a × (X_new − X_a)`，`θ_new = θ_a`；
/// * 约束自由度**不**赋值（支座位移由约束值决定，不能被刚体延伸覆盖）；
/// * 与已激活结构完全不连通的新单元（孤岛）保留零位移（无定位基准）。
///
/// `θ_a` 优先取结点转角自由度；没有转角自由度时退化为上一阶段相邻单元的
/// 弦转角；两者都没有则为 0（纯平动）。处理按"波"推进：先处理与已激活
/// 结构相连的新单元，再用它们定位出的新结点继续扩展。
fn assign_rigid_extension(
    cur: &Model,
    prev: &Model,
    u_prev: &[f64],
    new_ids: &[u32],
    states: &[Vec<DofState>],
    u: &mut [f64],
) -> Result<()> {
    let ndf = cur.ndf;
    let n_nodes = cur.n_nodes();
    let mut known = vec![false; n_nodes];
    for el in &prev.elements {
        let mut ids = Vec::new();
        el.node_ids(&mut ids);
        for id in ids {
            known[cur.node_pos(id)?] = true;
        }
    }
    for (pos, is_known) in known.iter_mut().enumerate().take(n_nodes) {
        for c in 0..ndf {
            if cur.constraint_value(pos, c).is_some() {
                *is_known = true;
            }
        }
    }

    let mut theta: Vec<Option<[f64; 3]>> = vec![None; n_nodes];
    let new_els: Vec<&dyn Element> = cur
        .elements
        .iter()
        .filter(|e| new_ids.contains(&e.id()))
        .map(|b| b.as_ref())
        .collect();

    loop {
        let mut progress = false;
        for el in &new_els {
            let mut ids = Vec::new();
            el.node_ids(&mut ids);
            let pos: Vec<usize> = ids
                .iter()
                .map(|id| cur.node_pos(*id))
                .collect::<Result<Vec<_>>>()?;
            let anchor = pos.iter().copied().find(|&p| known[p]);
            let unknown: Vec<usize> = pos.iter().copied().filter(|&p| !known[p]).collect();
            let Some(a) = anchor else { continue };
            if unknown.is_empty() {
                continue;
            }
            let t_a = node_rotation_vector(cur, prev, states, u_prev, a, &mut theta)?;
            let xa = cur.node(a).xyz;
            for &b in &unknown {
                let xb = cur.node(b).xyz;
                let r = [xb[0] - xa[0], xb[1] - xa[1], xb[2] - xa[2]];
                let rot = cross3(t_a, r);
                for c in 0..ndf {
                    if cur.constraint_value(b, c).is_some() {
                        continue;
                    }
                    u[b * ndf + c] = if c < 3 {
                        // ⚠️ 锚点位移取**正在构建的 `u`**，不是 `u_prev`：多波扩展时
                        // 锚点本身可能是本阶段刚由刚体延伸得到的新结点（`u_prev`
                        // 里它的位移还是 0）。第一波锚点来自上一阶段，`u == u_prev`。
                        u[a * ndf + c] + rot[c]
                    } else if c < 6 {
                        t_a[c - 3]
                    } else {
                        0.0
                    };
                }
                known[b] = true;
                theta[b] = Some(t_a);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    Ok(())
}

/// 结点转角向量 θ（一阶刚体转动）。
///
/// 优先用结点转角自由度（`ndf ≥ 6` 且三个转动分量都参与计算）；否则用上一
/// 阶段任一相邻单元的**弦转角**（小转角下与刚体转动同阶）；都没有则 0。
fn node_rotation_vector(
    cur: &Model,
    prev: &Model,
    states: &[Vec<DofState>],
    u_prev: &[f64],
    pos: usize,
    cache: &mut [Option<[f64; 3]>],
) -> Result<[f64; 3]> {
    if let Some(t) = cache[pos] {
        return Ok(t);
    }
    let ndf = cur.ndf;
    let mut t = [0.0f64; 3];
    let rotational_active = ndf >= 6
        && states[pos][3] == DofState::Active
        && states[pos][4] == DofState::Active
        && states[pos][5] == DofState::Active;
    if rotational_active {
        t = [
            u_prev[pos * ndf + 3],
            u_prev[pos * ndf + 4],
            u_prev[pos * ndf + 5],
        ];
    } else if let Some(chord) = incident_chord_rotation(prev, u_prev, pos)? {
        t = chord;
    }
    cache[pos] = Some(t);
    Ok(t)
}

/// 上一阶段某个相邻 2 结点单元的弦转角（原构形 → 上一阶段末构形）。
fn incident_chord_rotation(prev: &Model, u_prev: &[f64], pos: usize) -> Result<Option<[f64; 3]>> {
    let ndf = prev.ndf;
    for el in &prev.elements {
        let mut ids = Vec::new();
        el.node_ids(&mut ids);
        if ids.len() != 2 {
            continue;
        }
        let p0 = prev.node_pos(ids[0])?;
        let p1 = prev.node_pos(ids[1])?;
        if p0 != pos && p1 != pos {
            continue;
        }
        let x0 = prev.node(p0).xyz;
        let x1 = prev.node(p1).xyz;
        let mut d1 = [0.0f64; 3];
        let ncomp = ndf.min(3);
        for c in 0..ncomp {
            d1[c] = x1[c] + u_prev[p1 * ndf + c] - x0[c] - u_prev[p0 * ndf + c];
        }
        let d0 = [x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]];
        return Ok(Some(chord_rotation(d0, d1)));
    }
    Ok(None)
}

/// 把方向 `d0` 转到 `d1` 的**最小转角向量**（axis × angle）。
///
/// 退化情形：两者同向 → 零向量；反向（180°）→ 取任一垂直轴 × π。
fn chord_rotation(d0: [f64; 3], d1: [f64; 3]) -> [f64; 3] {
    let n0 = norm3(d0);
    let n1 = norm3(d1);
    if n0 <= 0.0 || n1 <= 0.0 {
        return [0.0; 3];
    }
    let a = [d0[0] / n0, d0[1] / n0, d0[2] / n0];
    let b = [d1[0] / n1, d1[1] / n1, d1[2] / n1];
    let c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
    let ax = cross3(a, b);
    let s = norm3(ax);
    if s < 1e-14 {
        if c >= 0.0 {
            return [0.0; 3];
        }
        let e = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let axis = normalize3(cross3(a, e));
        return [
            axis[0] * std::f64::consts::PI,
            axis[1] * std::f64::consts::PI,
            axis[2] * std::f64::consts::PI,
        ];
    }
    let angle = s.atan2(c);
    let k = angle / s;
    [ax[0] * k, ax[1] * k, ax[2] * k]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n <= 0.0 {
        [0.0; 3]
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

// ======================================================================
// 阶段内 Newton
// ======================================================================

struct StageOutcome {
    u: Vec<f64>,
    iterations: usize,
    converged: bool,
    /// 非线性阶段的成功增量步（线性阶段为空，由调用方合成单步）。
    steps: Vec<StagedStepResult>,
    /// 与 `steps` 对齐的“该步开始前”已提交内变量快照。
    step_states: Vec<Vec<ElementState>>,
}

/// 阶段内步记录所需的上下文（只在非线性阶段的求解循环里使用）。
struct StagedStepRecorder<'a> {
    birth_gravity: &'a HashMap<u32, f64>,
    df_applied: &'a [f64],
    f_applied_before: &'a [f64],
}

/// 阶段内的单元载荷因子。
///
/// - 本阶段**新激活**单元：比例分布荷载随阶段内载荷步 `λ: 0 → 1` 逐步施加；
/// - 前序阶段已经激活的单元：其比例荷载在上一阶段已经加满，本阶段保持 `1`。
///
/// 悬链线索的 `dead_load`（永久自重/死荷载）不受 `λ` 影响；内部自重的专门
/// 处理见 [`Element::staged_prepare_birth`]。对没有比例内荷载的单元
/// `set_load_factor` 是空操作。
fn set_staged_load_factors(model: &Model, new_ids: &HashSet<u32>, target: f64) {
    for el in &model.elements {
        el.set_load_factor(if new_ids.contains(&el.id()) {
            target
        } else {
            1.0
        });
    }
}

/// 阶段内 Newton–Raphson：`R = F_prev + λ·ΔF − Σ f_e(u)`，λ: 0 → 1。
///
/// `first_stage` 且无 MPC/弹簧时，`F_prev` 精确为零向量，走与
/// [`crate::nonlinear::solve_static_nonlinear`] **逐位相同**的运算顺序
/// （见模块文档 §7）。
#[allow(clippy::too_many_arguments)]
fn solve_stage(
    model: &Model,
    u_start: Vec<f64>,
    df_all: &[f64],
    f_prev_all: &[f64],
    first_stage: bool,
    states: &[Vec<DofState>],
    mpc: Option<&MpcReduction>,
    act: &HashMap<u32, Vec<f64>>,
    new_ids: &HashSet<u32>,
    opts: &StagedNonlinearOptions,
    record: Option<&StagedStepRecorder<'_>>,
) -> Result<StageOutcome> {
    let n = model.n_dofs();
    let mut free: Vec<usize> = Vec::new();
    let mut free_of = vec![usize::MAX; n];
    for (pos, row) in states.iter().enumerate() {
        for (c, st) in row.iter().enumerate() {
            let d = model.dof_index(pos, c);
            if model.constraint_value(pos, c).is_some() {
                continue;
            }
            if mpc.is_some_and(|red| red.is_slave(d)) {
                continue;
            }
            let active = *st == DofState::Active
                || model.has_spring(pos, c)
                || mpc.is_some_and(|red| red.is_master[d]);
            if active {
                free_of[d] = free.len();
                free.push(d);
            }
        }
    }
    let nf = free.len();
    let mut u = u_start;
    // 阶段 0 若有带非零 rhs 的 MPC，先按 rhs 展开初始从自由度。
    if first_stage {
        if let Some(red) = mpc {
            if red.slaves.iter().any(|row| row.rhs != 0.0) {
                red.expand(&mut u);
            }
        }
    }
    if nf == 0 {
        for el in &model.elements {
            el.set_load_factor(1.0);
        }
        if df_all.iter().any(|v| *v != 0.0) {
            return Err(FemError::Invalid(
                "施工阶段：该阶段没有任何可动自由度（全部被约束），但存在外荷载——\
                 外荷载无法被平衡。请检查约束是否把结构完全固定"
                    .into(),
            ));
        }
        return Ok(StageOutcome {
            u,
            iterations: 0,
            converged: true,
            steps: Vec::new(),
            step_states: Vec::new(),
        });
    }

    // 外荷载投影到自由/凝聚空间：无 MPC 时直接采样 `df_all[free[i]]`（零额外加法，逐位不变）。
    let df_red: Vec<f64> = match mpc {
        None => free.iter().map(|&g| df_all[g]).collect(),
        Some(red) => reduce_load_vec(df_all, red, &free_of, nf),
    };
    let f_prev_red: Vec<f64> = match mpc {
        None => free.iter().map(|&g| f_prev_all[g]).collect(),
        Some(red) => reduce_load_vec(f_prev_all, red, &free_of, nf),
    };

    let f_ext_norm = df_red.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let f_ref = df_red
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-30);

    let mut applied = 0.0f64;
    let dlam0 = 1.0 / opts.substeps as f64;
    let mut dlam = dlam0;
    let mut cutbacks = 0usize;
    let mut total_iters = 0usize;
    let mut steps: Vec<StagedStepResult> = Vec::new();
    let mut step_states: Vec<Vec<ElementState>> = Vec::new();
    // 复用本阶段的节点级 AMD 降填充置换与 LDLᵀ 超节点符号分析，与 `solve_static_nonlinear` 保持逐位同口径。
    let mut cached_ldlt: Option<crate::nonlinear::CachedLdlt> = None;

    while applied < 1.0 - 1e-12 {
        let target = (applied + dlam).min(1.0);
        let u_saved = u.clone();
        let pre_state = if record.is_some() {
            capture_element_states(model)
        } else {
            Vec::new()
        };
        let mut converged = false;
        let mut step_iters = 0usize;

        for _iter in 0..opts.max_iter {
            set_staged_load_factors(model, new_ids, target);
            let sys = assemble_staged(model, &u, act, mpc, &free_of, nf)?;
            let mut r = vec![0.0f64; nf];
            for i in 0..nf {
                // 第一阶段：`F_prev` 精确为零，跳过加法以与
                // `solve_static_nonlinear` 逐位一致。
                let load = if first_stage {
                    target * df_red[i]
                } else {
                    f_prev_red[i] + target * df_red[i]
                };
                r[i] = load - sys.fint[i];
            }
            let rnorm = r.iter().fold(0.0f64, |a, v| a + v * v).sqrt();
            let f_load = target * f_ext_norm;
            // 纯指定位移/无增量荷载时用内力范数作相对基准，否则判据无意义
            let fscale = if f_load > 0.0 {
                f_load
            } else {
                sys.fint.iter().fold(0.0f64, |a, v| a + v * v).sqrt()
            };
            // 收敛判据 = 相对判据 + 机器精度地板（与 solve_static_nonlinear 同口径）
            let tol_abs = opts.tolerance * fscale.max(f_ref * 1e-12);
            if rnorm <= tol_abs.max(sys.noise) {
                converged = true;
                break;
            }
            let (cp, ri, vals) = sys.k.into_csc();
            let solver = cached_ldlt.get_or_insert_with(|| {
                let perm = fem_linalg::ordering::order_dofs_by_node(&free, model.ndf, &cp, &ri);
                crate::nonlinear::CachedLdlt::new(perm)
            });
            let factors = solver.factorize(nf, &cp, &ri, &vals)?;
            let mut du = r.clone();
            solver.solve(&factors, &mut du)?;
            for i in 0..nf {
                u[free[i]] += du[i];
            }
            // 有 MPC 时按增量同步从自由度：Δu_slave = Σ coef_m · Δu_master。
            if let Some(red) = mpc {
                for row in &red.slaves {
                    let mut ds = 0.0;
                    for &(m_dof, coef) in &row.masters {
                        let fm = free_of[m_dof];
                        if fm != usize::MAX {
                            ds += coef * du[fm];
                        }
                    }
                    u[row.slave] += ds;
                }
            }
            step_iters += 1;
            // 能量判据（Δu 已施加）：|ΔuᵀR| ≤ tol_e·|Δuᵀ(λΔF)|
            let mut du_r = 0.0;
            let mut du_f = 0.0;
            for i in 0..nf {
                du_r += du[i] * r[i];
                du_f += du[i] * (target * df_red[i]);
            }
            let work_scale = du_f.abs();
            if work_scale > ENERGY_TOL * fscale && du_r.abs() <= ENERGY_TOL * work_scale {
                converged = true;
                break;
            }
        }
        total_iters += step_iters;

        if converged {
            // 重算试探状态，保证 commit 的内变量与最终 u 一致
            // （能量判据在施加 Δu 之后触发，最后一次装配需要跟上 u）。
            set_staged_load_factors(model, new_ids, target);
            let _ = assemble_staged(model, &u, act, mpc, &free_of, nf)?;
            for el in &model.elements {
                el.commit();
            }
            if let Some(rec) = record {
                // 该步的端力/反力：此时模型处于本步已提交状态、载荷因子为 target。
                let (f_int_all, element_forces) =
                    recover_staged(model, &u, act, rec.birth_gravity, new_ids, target)?;
                let mut f_applied_step = vec![0.0f64; n];
                for d in 0..n {
                    f_applied_step[d] = rec.f_applied_before[d] + target * rec.df_applied[d];
                }
                let reactions = staged_reactions(model, &f_int_all, &u, &f_applied_step, mpc);
                let spring_forces = staged_spring_forces(model, &u);
                steps.push(StagedStepResult {
                    load_factor: target,
                    displacements: u.clone(),
                    reactions,
                    spring_forces,
                    element_forces,
                    iterations: step_iters,
                });
                step_states.push(pre_state);
            }
            applied = target;
            cutbacks = 0;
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
            if dlam < 1e-14 {
                return Err(FemError::Invalid(format!(
                    "施工阶段不收敛：载荷因子 {applied:.6} 处子步长已下溢（{dlam:.2e}）。\
                     常见原因：本阶段新增单元造成机构、荷载过大或子步数不足"
                )));
            }
            if cutbacks > MAX_CUTBACKS {
                return Err(FemError::Invalid(format!(
                    "施工阶段不收敛：载荷因子 {applied:.4} 处连续折半 {} 次仍未收敛。\
                     可减小 substeps 的步长（增大 substeps）、检查新增单元的连接与约束，\
                     或先用线性/一次性分析定位失稳来源",
                    MAX_CUTBACKS
                )));
            }
        }
    }

    Ok(StageOutcome {
        u,
        iterations: total_iters,
        converged: applied >= 1.0 - 1e-12,
        steps,
        step_states,
    })
}

/// 将全自由度荷载向量按 `Tᵀ` 凝聚到自由保留自由度空间：`f_red = T_freeᵀ · f_full`。
fn reduce_load_vec(f_full: &[f64], mpc: &MpcReduction, free_of: &[usize], nf: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; nf];
    for (d, &val) in f_full.iter().enumerate() {
        if val == 0.0 {
            continue;
        }
        if let Some(row) = mpc.row(d) {
            for &(m_dof, coef) in &row.masters {
                let fm = free_of[m_dof];
                if fm != usize::MAX {
                    out[fm] += coef * val;
                }
            }
        } else {
            let fd = free_of[d];
            if fd != usize::MAX {
                out[fd] += val;
            }
        }
    }
    out
}

struct StagedTrial {
    k: CooAssembler,
    fint: Vec<f64>,
    /// 机器精度下可分辨的最小力估计（与 `nonlinear::assemble_trial` 同口径）。
    noise: f64,
}

/// 一次试探装配：`u_act` 平移后的位移交给单元，返回（自由自由度上的 K_t、K·(u−u_act)）。
///
/// 运算顺序与 [`crate::nonlinear::assemble_trial`] 逐步对应；`act` 为空且无 MPC 时
/// （阶段 0）与它逐位一致。有 MPC 时直接执行 `K_red = Tᵀ K T` 与 `fint_red = Tᵀ f_int`。
fn assemble_staged(
    model: &Model,
    u: &[f64],
    act: &HashMap<u32, Vec<f64>>,
    mpc: Option<&MpcReduction>,
    free_of: &[usize],
    nf: usize,
) -> Result<StagedTrial> {
    let mut k = CooAssembler::new(nf);
    let mut fint = vec![0.0f64; nf];
    let mut noise_scale = 0.0f64;
    let mut u_work = u.to_vec();
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let shift = act.get(&el.id());
        if let Some(a) = shift {
            if a.len() != dof_index.len() {
                return Err(FemError::Dimension(format!(
                    "单元 {}: 安装构形长度 {} ≠ 单元自由度数 {}",
                    el.id(),
                    a.len(),
                    dof_index.len()
                )));
            }
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] -= a[j];
            }
        }
        let mut kl = Vec::new();
        let mut fl = Vec::new();
        let mut f_equiv = Vec::new();
        let mut u_e = 0.0f64;
        let mut failure: Option<FemError> = None;
        {
            let ctx = ElemCtx {
                coords: &coords,
                u: &u_work,
                dof_index: &dof_index,
            };
            match el
                .set_trial(&ctx)
                .and_then(|()| el.tangent(&ctx))
                .and_then(|(kk, ff)| {
                    el.nonlinear_equivalent_nodal_loads(&ctx)
                        .map(|fe| (kk, ff, fe))
                }) {
                Ok((kk, ff, fe)) => {
                    kl = kk;
                    fl = ff;
                    f_equiv = fe;
                }
                Err(e) => failure = Some(e),
            }
            for &d in &dof_index {
                u_e = u_e.max(u_work[d].abs());
            }
        }
        if let Some(a) = shift {
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] += a[j];
            }
        }
        if let Some(e) = failure {
            return Err(e);
        }
        let m = dof_index.len();
        if kl.len() != m * m {
            return Err(FemError::Dimension(format!(
                "单元 {}: 切线矩阵长度 {} ≠ {}×{}",
                el.id(),
                kl.len(),
                m,
                m
            )));
        }
        if fl.len() != m || f_equiv.len() != m {
            return Err(FemError::Dimension(format!(
                "单元 {}: 内力/等效荷载长度与自由度数 {m} 不符",
                el.id()
            )));
        }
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
        let mut k_e = 0.0f64;
        for a in 0..m {
            for b in 0..m {
                k_e = k_e.max(kl[a * m + b].abs());
            }
        }
        noise_scale = noise_scale.max(k_e * (l_e + u_e));

        if let Some(red) = mpc {
            // 有 MPC：预计算该单元每个局部自由度到凝聚自由自由度的映射表，执行 Tᵀ K T 与 Tᵀ f。
            let mut maps: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
            for &d in &dof_index {
                if let Some(row) = red.row(d) {
                    let mut list = Vec::with_capacity(row.masters.len());
                    for &(m_dof, coef) in &row.masters {
                        let fm = free_of[m_dof];
                        if fm != usize::MAX && coef != 0.0 {
                            list.push((fm, coef));
                        }
                    }
                    maps.push(list);
                } else {
                    let fd = free_of[d];
                    if fd != usize::MAX {
                        maps.push(vec![(fd, 1.0)]);
                    } else {
                        maps.push(Vec::new());
                    }
                }
            }
            for a in 0..m {
                let fa_val = if f_equiv[a] != 0.0 {
                    fl[a] + f_equiv[a]
                } else {
                    fl[a]
                };
                for &(ia, ca) in &maps[a] {
                    fint[ia] += ca * fa_val;
                }
                if maps[a].is_empty() {
                    continue;
                }
                for b in 0..m {
                    if maps[b].is_empty() {
                        continue;
                    }
                    let kab = kl[a * m + b];
                    if kab == 0.0 {
                        continue;
                    }
                    for &(ia, ca) in &maps[a] {
                        for &(ib, cb) in &maps[b] {
                            if ia >= ib {
                                k.add(ia, ib, ca * kab * cb);
                            }
                        }
                    }
                }
            }
        } else {
            for a in 0..m {
                let fa = free_of[dof_index[a]];
                if fa != usize::MAX {
                    // 无等效荷载时跳过加法，保证 `f_equiv = 0` 的模型与旧实现逐位一致。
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
    }

    // 节点弹簧支座贡献（无弹簧时零开销；有 MPC 时从自由度上的弹簧同样按 Tᵀ K T 凝聚）。
    if let Some(red) = mpc {
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                let ks = model.spring_stiffness(pos, c);
                if ks == 0.0 {
                    continue;
                }
                let d = model.dof_index(pos, c);
                let fs = ks * u[d];
                if let Some(row) = red.row(d) {
                    let mut list = Vec::with_capacity(row.masters.len());
                    for &(m_dof, coef) in &row.masters {
                        let fm = free_of[m_dof];
                        if fm != usize::MAX && coef != 0.0 {
                            list.push((fm, coef));
                        }
                    }
                    for &(ia, ca) in &list {
                        fint[ia] += ca * fs;
                        for &(ib, cb) in &list {
                            k.add(ia, ib, ca * ks * cb);
                        }
                    }
                } else {
                    let fd = free_of[d];
                    if fd != usize::MAX {
                        fint[fd] += fs;
                        k.add(fd, fd, ks);
                    }
                }
            }
        }
    } else {
        add_spring_terms(model, u, free_of, &mut fint, &mut k);
    }

    Ok(StagedTrial {
        k,
        fint,
        noise: 64.0 * f64::EPSILON * noise_scale,
    })
}

/// 阶段末恢复：全局内力 `f_int = Σ tangent() 返回值`（= `K(u−u_act) − f_equiv`）
/// 与逐单元**局部端力**。
///
/// 与 [`crate::analysis::recover_element_forces`] 同口径，区别只有两点：
///
/// 1. 传给单元的位移是 `u − u_act`；
/// 2. 为了让 [`Element::local_end_forces`] 能扣掉"自重一致荷载"
///    （`Frame3D` 的 `f_phys = K·u − f_selfweight`），先按该单元**出生阶段**
///    的重力调用一次 [`Element::self_weight`]。
fn recover_staged(
    model: &Model,
    u: &[f64],
    act: &HashMap<u32, Vec<f64>>,
    birth_gravity: &HashMap<u32, f64>,
    new_ids: &HashSet<u32>,
    load_factor: f64,
) -> Result<(Vec<f64>, Vec<ElementForces>)> {
    let n = model.n_dofs();
    if u.len() != n {
        return Err(FemError::Dimension(format!(
            "施工阶段反力恢复：位移长度 {} ≠ 总自由度数 {n}",
            u.len()
        )));
    }
    let scale_equiv = 1.0 - load_factor;
    let partial_step = scale_equiv.abs() != 0.0;
    let mut f_int = vec![0.0f64; n];
    let mut out = Vec::with_capacity(model.elements.len());
    let mut u_work = u.to_vec();
    for el in &model.elements {
        let id = el.id();
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let shift = act.get(&id);
        if let Some(a) = shift {
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] -= a[j];
            }
        }
        let is_new = new_ids.contains(&id);
        let g_birth = birth_gravity.get(&id).copied().unwrap_or(0.0);
        let g_eff = if is_new {
            load_factor * g_birth
        } else {
            g_birth
        };
        let mut f_global = Vec::new();
        let mut local = Vec::new();
        let mut failure: Option<FemError> = None;
        {
            let ctx = ElemCtx {
                coords: &coords,
                u: &u_work,
                dof_index: &dof_index,
            };
            let r = (|| -> Result<(Vec<f64>, Vec<f64>)> {
                // 必须在 `self_weight` 之前取 `nonlinear_equivalent_nodal_loads`：
                // `Frame2D/3D::equivalent_nodal_loads` 会顺带清掉 `self_weight_applied`。
                let f_equiv = if is_new && partial_step {
                    Some(el.nonlinear_equivalent_nodal_loads(&ctx)?)
                } else {
                    None
                };
                if g_eff != 0.0 {
                    let _ = el.self_weight(&ctx, g_eff)?;
                } else if g_birth != 0.0 {
                    // 出生自重存在但当前子步 λ=0 时，显式清掉可能残留的 `self_weight_applied`。
                    let _ = el.self_weight(&ctx, 0.0)?;
                }
                let (_k, mut f) = el.tangent(&ctx)?;
                if let Some(feq) = f_equiv {
                    for a in 0..dof_index.len() {
                        if feq[a] != 0.0 {
                            f[a] += scale_equiv * feq[a];
                        }
                    }
                }
                let local = el.local_end_forces(&ctx, &f)?;
                Ok((f, local))
            })();
            match r {
                Ok((f, l)) => {
                    f_global = f;
                    local = l;
                }
                Err(e) => failure = Some(e),
            }
        }
        if let Some(a) = shift {
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] += a[j];
            }
        }
        if let Some(e) = failure {
            return Err(e);
        }
        if f_global.len() != dof_index.len() || local.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "单元 {id}: 端力维度与自由度数 {} 不符",
                dof_index.len()
            )));
        }
        for (a, &d) in dof_index.iter().enumerate() {
            f_int[d] += f_global[a];
        }
        out.push(ElementForces {
            element_id: id,
            local,
        });
    }
    Ok((f_int, out))
}

/// 从原始阶段输入重建**恢复上下文**（安装构形除外）。
///
/// 服务端/调用方在没有完整 [`StagedNonlinearResult`] 对象时，用它按阶段输入
/// 重新算出 `birth_gravity` / `applied_before` / `applied_increment` / `new_ids`；
/// `u_act` 从结果里的阶段安装构形传入（线性/共旋单元需要 `u − u_act`）。
///
/// `stages` 至少包含 `0..=stage_index`（可以给全部阶段）。`stage_index` 从 0 起。
pub fn staged_stage_context(
    stages: &[StagedNonlinearStage<'_>],
    stage_index: usize,
    u_act: Vec<(u32, Vec<f64>)>,
) -> Result<StagedStageContext> {
    validate(stages, &StagedNonlinearOptions::default())?;
    if stage_index >= stages.len() {
        return Err(FemError::Invalid(format!(
            "施工阶段上下文：阶段号 {stage_index} 越界（共 {} 个阶段，0 起）",
            stages.len()
        )));
    }
    let n = stages[0].model.n_dofs();
    // `stage_incremental_loads` 会调用 `Element::self_weight`（设置 `Frame3D::self_weight_applied`
    // 等内部 Cell）；用 RAII 守卫确保返回或出错时无副作用地恢复所有阶段模型状态。
    let _state_guards: Vec<_> = stages
        .iter()
        .take(stage_index + 1)
        .map(|stage| crate::state::ModelStateGuard::new(stage.model))
        .collect();
    let mut prev_ids: HashSet<u32> = HashSet::new();
    let mut birth_gravity: HashMap<u32, f64> = HashMap::new();
    let mut applied_before = vec![0.0f64; n];
    let mut applied_increment = vec![0.0f64; n];
    let mut target_new_ids: Vec<u32> = Vec::new();
    for (m, stage) in stages.iter().enumerate().take(stage_index + 1) {
        let model = stage.model;
        model.reject_mixed_release(&format!("施工阶段 {}", m + 1))?;
        model.check_release_mechanisms()?;
        check_staged_spring_conflicts(model)?;
        let mpc = build_reduction(model)?;
        let states = model.dof_states()?;
        let cur_ids: Vec<u32> = model.elements.iter().map(|e| e.id()).collect();
        let new_ids: Vec<u32> = if m == 0 {
            cur_ids.clone()
        } else {
            cur_ids
                .iter()
                .copied()
                .filter(|id| !prev_ids.contains(id))
                .collect()
        };
        for id in &new_ids {
            birth_gravity.insert(*id, stage.gravity);
        }
        let (df_applied, _df_equiv) = stage_incremental_loads(
            model,
            stage.loads,
            stage.gravity,
            &new_ids,
            &states,
            mpc.as_ref(),
            m + 1,
        )?;
        if m == stage_index {
            target_new_ids = new_ids;
            applied_increment = df_applied;
        } else {
            for d in 0..n {
                applied_before[d] += df_applied[d];
            }
        }
        prev_ids = cur_ids.into_iter().collect();
    }
    let mut birth_gravity_ctx: Vec<(u32, f64)> = birth_gravity
        .into_iter()
        .filter(|(_, gravity)| *gravity != 0.0)
        .collect();
    birth_gravity_ctx.sort_by_key(|(id, _)| *id);
    let mut u_act_ctx = u_act;
    u_act_ctx.sort_by_key(|(id, _)| *id);
    Ok(StagedStageContext {
        new_ids: target_new_ids,
        u_act: u_act_ctx,
        birth_gravity: birth_gravity_ctx,
        applied_before,
        applied_increment,
    })
}

/// 从阶段结果保存的最小状态恢复**阶段内某个成功步**的端力/反力/弹簧力。
///
/// `step` 是 **0 起的阶段内成功步下标**（与 [`StagedNonlinearStageResult::steps`]
/// 一致；线性阶段只有 `0` = 阶段末）。`stage_model` 必须是该阶段的活动子模型
/// （与求解时同一份阶段输入；内部会 `reset_state`）。
pub fn recover_staged_step(
    stage_model: &Model,
    stage_result: &StagedNonlinearStageResult,
    step: usize,
) -> Result<StagedStepRecovery> {
    if step >= stage_result.steps.len() {
        return Err(FemError::Invalid(format!(
            "施工阶段步恢复：阶段内步号 {} 越界（结果有 {} 个成功步）",
            step + 1,
            stage_result.steps.len()
        )));
    }
    if stage_result.step_states.len() != stage_result.steps.len() {
        return Err(FemError::Invalid(format!(
            "施工阶段步恢复：结果缺少与 {} 个成功步对应的最小状态快照（实际 {} 份）",
            stage_result.steps.len(),
            stage_result.step_states.len()
        )));
    }
    let target = &stage_result.steps[step];
    if target.displacements.len() != stage_model.n_dofs() {
        return Err(FemError::Dimension(format!(
            "施工阶段步恢复：第 {} 步位移长度 {} 与模型自由度数 {} 不符",
            step + 1,
            target.displacements.len(),
            stage_model.n_dofs()
        )));
    }
    recover_staged_step_from_state(
        stage_model,
        &stage_result.context,
        &stage_result.step_states[step],
        &target.displacements,
        target.load_factor,
    )
}

/// [`recover_staged_step`] 的底层形式：直接给阶段上下文、该步开始前的已提交
/// 状态、目标位移和阶段内载荷因子。
///
/// 不含“从结果里取第 k 步”的校验；调用方保证 `previous_state` 是该步开始前的
/// 已提交状态（`context` 可由 [`staged_stage_context`] + 阶段安装构形重建）。
pub fn recover_staged_step_from_state(
    stage_model: &Model,
    context: &StagedStageContext,
    previous_state: &[ElementState],
    displacements: &[f64],
    load_factor: f64,
) -> Result<StagedStepRecovery> {
    let n = stage_model.n_dofs();
    if displacements.len() != n {
        return Err(FemError::Dimension(format!(
            "施工阶段步恢复：位移长度 {} 与模型自由度数 {n} 不符",
            displacements.len()
        )));
    }
    if !load_factor.is_finite() {
        return Err(FemError::Invalid(format!(
            "施工阶段步恢复：阶段内载荷因子必须为有限值，实际 {load_factor}"
        )));
    }
    if !displacements.iter().all(|v| v.is_finite()) {
        return Err(FemError::Invalid("施工阶段步恢复：位移含非有限值".into()));
    }
    if context.applied_before.len() != n || context.applied_increment.len() != n {
        return Err(FemError::Dimension(format!(
            "施工阶段步恢复：上下文荷载长度（{} / {}）与模型自由度数 {n} 不符",
            context.applied_before.len(),
            context.applied_increment.len()
        )));
    }
    let _state_guard = crate::state::ModelStateGuard::new(stage_model);
    restore_element_states(stage_model, previous_state)?;
    let active_ids: HashSet<u32> = stage_model.elements.iter().map(|el| el.id()).collect();
    let mut act: HashMap<u32, Vec<f64>> = HashMap::new();
    for (id, values) in &context.u_act {
        if !active_ids.contains(id) {
            return Err(FemError::Invalid(format!(
                "施工阶段步恢复：安装构形 u_act 引用了本阶段不存在的单元 {id}"
            )));
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "施工阶段步恢复：单元 {id} 的安装构形 u_act 含非有限值"
            )));
        }
        act.insert(*id, values.clone());
    }
    let new_id_set: HashSet<u32> = context.new_ids.iter().copied().collect();
    set_staged_load_factors(stage_model, &new_id_set, load_factor);
    for el in &stage_model.elements {
        el.set_velocity(&vec![0.0; el.n_local()]);
    }
    // 与求解收敛时的最后一次 set_trial 同口径：从该步开始前的已提交状态，
    // 对目标步位移（扣掉安装构形）做一次试探。非线性单元把试探结果缓存在内部。
    let mut u_work = displacements.to_vec();
    for el in &stage_model.elements {
        let coords = stage_model.element_coords(el.as_ref())?;
        let dof_index = stage_model.element_dof_indices(el.as_ref())?;
        let shift = act.get(&el.id());
        if let Some(a) = shift {
            if a.len() != dof_index.len() {
                return Err(FemError::Dimension(format!(
                    "单元 {}: 安装构形长度 {} ≠ 单元自由度数 {}",
                    el.id(),
                    a.len(),
                    dof_index.len()
                )));
            }
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] -= a[j];
            }
        }
        let ctx = ElemCtx {
            coords: &coords,
            u: &u_work,
            dof_index: &dof_index,
        };
        el.set_trial(&ctx)?;
        // 清掉复用模型上可能残留的自重一致荷载（`recover_staged` 对有出生
        // 自重的单元会重新调用 `self_weight`）。
        let _ = el.self_weight(&ctx, 0.0)?;
        if let Some(a) = shift {
            for (j, &d) in dof_index.iter().enumerate() {
                u_work[d] += a[j];
            }
        }
    }
    let birth_gravity: HashMap<u32, f64> = context.birth_gravity.iter().copied().collect();
    let (f_int_all, element_forces) = recover_staged(
        stage_model,
        displacements,
        &act,
        &birth_gravity,
        &new_id_set,
        load_factor,
    )?;
    let mpc = build_reduction(stage_model)?;
    let mut f_applied = vec![0.0f64; n];
    for d in 0..n {
        f_applied[d] = context.applied_before[d] + load_factor * context.applied_increment[d];
    }
    let reactions = staged_reactions(
        stage_model,
        &f_int_all,
        displacements,
        &f_applied,
        mpc.as_ref(),
    );
    let spring_forces = staged_spring_forces(stage_model, displacements);
    Ok(StagedStepRecovery {
        displacements: displacements.to_vec(),
        reactions,
        spring_forces,
        element_forces,
    })
}

fn find_element(model: &Model, id: u32) -> Option<&dyn Element> {
    model
        .elements
        .iter()
        .find(|e| e.id() == id)
        .map(|b| b.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chord_rotation_is_zero_for_same_direction() {
        let t = chord_rotation([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
        assert_eq!(t, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn chord_rotation_matches_angle_and_axis() {
        // 绕 z 转 30°
        let a = 30f64.to_radians();
        let t = chord_rotation([1.0, 0.0, 0.0], [a.cos(), a.sin(), 0.0]);
        assert!((t[2] - a).abs() < 1e-14, "t = {t:?}");
        assert!(t[0].abs() < 1e-15 && t[1].abs() < 1e-15);
    }

    #[test]
    fn chord_rotation_handles_reverse_direction() {
        let t = chord_rotation([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        assert!((norm3(t) - std::f64::consts::PI).abs() < 1e-14);
    }
}
