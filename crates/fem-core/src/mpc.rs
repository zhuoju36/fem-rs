//! **线性多点约束（MPC, Multi-Point Constraint）——「从自由度消元」实现**。
//!
//! 内核原有的约束只有**逐自由度的值约束**（[`Model::fix`] / `Model::set_constraint`：
//! `u_d = v`）。本模块补上**自由度之间**的线性约束，这是刚性楼板（rigid diaphragm）、
//! 刚性连杆、周期边界、主从节点等建模手段的共同基础。
//!
//! ## 1. 语义
//!
//! 一条 MPC 把**一个**从自由度（slave）表达成若干主自由度（master）的线性组合：
//!
//! ```text
//!   u[slave] = Σ_k coef_k · u[master_k] + rhs          （单条约束）
//! ```
//!
//! * `slave` 只能被**一条** MPC 约束（同一从自由度出现两次 → `INVALID_MODEL`）；
//! * 同一个 `master` 在一条约束里重复出现 → **合并系数**（`add_mpc` 里直接合并，
//!   手工构造 `Model::mpcs` 时由 [`build_reduction`] 合并）；
//! * 主自由度本身可以是**另一条 MPC 的从自由度**（链式：`A→B→C`）：
//!   [`build_reduction`] 做**传递闭包**，把每条约束展开成"从自由度 = 自由自由度的
//!   组合"，因此链式约束可以直接使用；
//! * 链**成环**（`A→B→A`）→ `INVALID_MODEL`（`add_mpc` 插入时就查，装配时再查一次
//!   兜底 —— `Model::mpcs` 是 `pub` 的，绕过 API 直接 push 也能被拦住）。
//!
//! 与**指定位移**的关系：两者都是"位移被强制"的约束，但指定位移只涉及一个自由度，
//! 用 [`Model::set_constraint`]；MPC 是耦合约束。**同一自由度不能同时是
//! 从自由度和指定位移**（物理上矛盾：从自由度已被消元，再钉一个值就过约束），
//! 两个方向都显式报 `INVALID_MODEL`。
//!
//! 与**弹簧支座**的关系：允许同一自由度既是从自由度又挂弹簧。弹簧刚度在凝聚时
//! 自动进入主自由度块（`Tᵀ K T` 里本来就含弹簧的那一行/列），**弹簧力按从自由度的
//! 实际位移** `k·u_slave` 计算（见 [`crate::analysis::LinearResult::spring_forces`]）。
//!
//! ## 2. 消元（静力凝聚）实现
//!
//! 不引入拉格朗日乘子（那会改变矩阵尺寸、破坏对称正定与现有 LDLᵀ 路径），
//! 而是把约束写成"坐标变换"：
//!
//! ```text
//!   u = T·q + g
//! ```
//!
//! * `q` = 保留自由度（**所有非从自由度**）的位移；
//! * `g[s] = rhs_s`（仅从自由度非零，其余为 0）；
//! * `T[s][m] = coef_m`（从自由度行）、`T[j][j] = 1`（其它行）。
//!
//! 代入 `½uᵀKu − uᵀf` 的驻值条件 `Ku = f`：
//!
//! ```text
//!   K' = Tᵀ K T                      （凝聚刚度）
//!   f' = Tᵀ (f − K g)                （凝聚荷载；g ≠ 0 时出现"约束位移引起的等效荷载"）
//!   K' q = f'                        （维数 = 保留自由度数）
//! ```
//!
//! `T` 的列都是单位向量或从自由度的组合行、彼此线性无关 ⇒ 只要 `K` 在保留空间上
//! 正定，`K'` 也正定，稀疏直接法 / LDLᵀ / AMG 全部照旧可用。
//!
//! **实现位置**：[`crate::analysis`] 的装配函数在 COO 装配完成之后、施加约束之前，
//! 对 `K`、`f` 做上述三重积，并把 `sys_to_dof` 换成保留自由度的映射；因此
//! 「指定位移」的耦合项修正、单位行替换、回代与反力恢复全部**不需要改逻辑**。
//! 没有 MPC 的模型走**完全相同的旧代码路径**（`mpcs` 为空时不做任何变换），
//! 逐位结果与旧版一致。
//!
//! ## 3. 反力恢复（公式）
//!
//! 记 `f_int = Σ单元 (K·u − f_equiv)`（节点作用在单元上的力，
//! 口径同 [`crate::analysis::ElementForces`]）、`F = f_applied`（真实外力，
//! 不含分布荷载的等效节点力）、`k_d` = 该自由度的弹簧刚度。
//!
//! ### 3.1 从自由度的**约束力**（`mpc_forces`）
//!
//! 从自由度被消元，它的节点平衡由约束力 `Q_s` 维持。对从自由度 `s`：
//!
//! ```text
//!   F_s + Q_s − f_int[s] − k_s·u_s = 0      ⇒      Q_s = f_int[s] + k_s·u_s − F_s
//! ```
//!
//! 该值记入 [`crate::analysis::LinearResult::mpc_forces`]`[s]`
//! （**MPC 约束作用在从自由度节点上的力**；正号 = 沿该自由度正方向）。
//! 对纯弹簧支座的从自由度，`Q_s ≡ 0`（弹簧力自己平衡）。
//!
//! ### 3.2 支座反力（`reactions`）的传递修正
//!
//! 约束是**结构内部**的力：它不给结构提供外部支撑。若主自由度本身是支座
//! （固定或弹簧），从自由度上的不平衡力会**通过 MPC 传递**到该支座，因此
//!
//! ```text
//!   R_m = f_int[m] − F_m + Σ_{s: m∈masters(s)} coef_{s,m} · Q_s
//! ```
//!
//! 只有 `m` 是**支座**（`fixed` 或弹簧）时才需要这个修正；自由主自由度的平衡
//! 已经隐含在凝聚后的方程组里，不重复计入。手工验证：两杆并联 + 刚性连杆，
//! 一端固定、荷载加在从节点，固定端反力仍等于全部外荷载 —— 见测试
//! `mpc_reaction_transmits_to_fixed_master`。
//!
//! ⚠️ **`reactions` 只记支座反力**，`mpc_forces` 只记约束力，两者**不要相加**
//! 去核对整体平衡：对内约束求和会成对抵消，只有支座反力之和才等于 `−ΣF`
//! （测试 `mpc_global_equilibrium` 断言这一点）。
//!
//! ### 3.3 弹簧支座自由度
//!
//! 弹簧不是单元，不产生 `f_int`；弹簧支座反力恒为 `−k_d·u_d`
//! （地面作用在结构上的力），弹簧力 `spring_forces[d] = +k_d·u_d`。
//! 从自由度上的弹簧同样如此，只是 `u_d` 要按回代后的**实际位移**取。
//!
//! ## 4. 刚性楼板（[`Model::add_rigid_diaphragm`]）
//!
//! 同平面节点 `(x, y)` 的**面内平动 + 面外转动**由 3 个主自由度
//! `(Tx, Ty, Rz)` 表达：
//!
//! ```text
//!   u_x,i = Tx − θ_z·(y_i − y_c)
//!   u_y,i = Ty + θ_z·(x_i − x_c)
//!   θ_z,i = Rz
//! ```
//!
//! 平面法向平动 `u_z` 与两个面内转角 `θ_x, θ_y` **不受约束**（刚性楼板假定只管
//! 面内刚性，不管板的面外弯曲/扭转）。`XZ` / `YZ` 平面的公式按
//! `u = θ·n × r` 轮换（见 [`DiaphragmPlane`]）。
//!
//! ### 主自由度放在哪里：**自动新建一个形心节点**
//!
//! 3 个主自由度必须是**模型里真实存在的自由度**，否则 `sys_to_dof` /
//! 位移向量长度 / 反力向量长度的"= 总自由度数"这条全仓约定就全部失效
//! （内部自由度需要另一套编号，改动面远大于收益）。
//!
//! 因此 `center_node = None` 时本模块**在节点形心新建一个节点**（编号 =
//! 当前最大节点号 + 1）作为楼板控制节点，并返回它的编号。代价与约定：
//!
//! 1. `n_nodes` / `n_dofs` 各增加 1 / `ndf`，`displacements`、`reactions`、
//!    `spring_forces`、`mpc_forces`、`mass` 的长度也随之加 `ndf`；
//!    后处理按下标取节点位移的代码要按新的 `n_dofs` 读。
//! 2. 新节点没有单元，它的 3 个面内自由度靠**凝聚**获得刚度（`TᵀKT` 从从自由度
//!    转过来），另外 3 个自由度（法向平动 + 两个面内转角）保持 `Unused` 不进方程组。
//! 3. **楼板的水平支承就钉在这个控制节点上**：`fixNode(控制节点, [面内两个平动])`。
//!    不要再去 fix 楼板从节点的平动 —— 那会和"从自由度已被消元"冲突
//!    （`INVALID_MODEL`），这正是正确的建模约束。
//! 4. 新节点号是自动取的，后续 `addNode` 请避开它（或显式传 `center_node`
//!    用用户自己的控制节点）。
//!
//! 显式传 `center_node` 时：该节点**必须与楼板共面**，其坐标就是转动中心
//! `(x_c, y_c)`；若它也在 `nodes` 列表里，它自身不加约束（它就是主自由度），
//! 其余节点围绕它做刚体运动。这等价于经典有限元的"主节点"用法。
//!
//! ## 5. 支持范围（**哪些分析能用**）
//!
//! 消元是**纯线性**的（`T` 与位移无关），所以对一切"以线性刚度矩阵求解"的路径
//! 都成立。本仓库的实现位置决定了实际支持面：
//!
//! | 入口 | 支持 MPC | 说明 |
//! |------|----------|------|
//! | [`crate::analysis::solve_linear`] / `solve_linear_with`（`solveStatic`） | ✅ | 装配后凝聚 |
//! | [`crate::analysis::solve_linear_ldlt`] | ✅ | 凝聚后仍对称正定 |
//! | [`crate::analysis::solve_linear_iterative`]（RS/SA/聚合 AMG） | ✅ | 凝聚后的 `K'` 仍 SPD |
//! | `solve_linear_iterative` + `NodalBlock` 块 AMG | ❌ | 要求 `ns` 是 `ndf` 的整数倍，凝聚后不再成立；显式 `NOT_IMPLEMENTED` |
//! | 模态 `solveModal` / 瞬态 `solveTransient` / 屈曲 `solveBuckling` / P-Δ `solvePDelta` | ❌ | 走 [`crate::analysis::assemble_for_modal`]：集中**对角**质量矩阵无法承载 `TᵀMT` 的转动惯量耦合（`M'` 不再对角），显式 `NOT_IMPLEMENTED` |
//! | 非线性静力 `solveNonlinear` / 弧长法 `solveArcLength` | ❌ | 它们**自建**装配（不经过本模块的凝聚）；线性 MPC 与 Newton 装配本来可以交换（`K_T' = TᵀK_TT`），但当前非线性格式没有接入点，显式 `NOT_IMPLEMENTED`，**绝不静默忽略** |
//!
//! 也就是说：**静力线性全支持**，其余入口在入口处显式报错
//! （见 `ensure_no_mpc`，即各入口的显式拒绝）。要做含 MPC 的模态/非线性分析，
//! 后续需要把凝聚表接进对应装配（质量矩阵要改非对角存储），不在本阶段范围。
//!
//! ## 6. 不支持 / 已知限制
//!
//! * **非线性 MPC**（`u_s = f(u_m)`、接触、间隙）：只支持线性组合；
//! * **同一从自由度多条约束**：拒绝（要合并请人工写进一条）；
//! * **从自由度是"端部释放"自由度**：允许但**无意义**（该自由度没有任何刚度，
//!   约束它不产生力，`Q_s = 0`）；
//! * **MPC 与指定位移同自由度**：拒绝（见 §1）；
//! * 链式约束的传递闭包在 `add_mpc` 时不做（插入只查环），真实展开发生在
//!   [`build_reduction`]；因此 `model.mpcs` 里保留用户写的原式，便于诊断。

use std::collections::{HashMap, HashSet};

use crate::error::{FemError, Result};
use crate::model::{DofRef, Model};

/// 单条线性多点约束：`u[slave] = Σ_k coef_k · u[master_k] + rhs`。
///
/// 全局自由度编号口径：`dof = node_position * ndf + comp`
/// （见 [`Model::dof_index`]；**不是**节点号）。用
/// [`Model::add_mpc`] 传入 `(节点号, 分量)` 更安全，本结构由它生成。
///
/// 由 [`build_reduction`] 做传递闭包后，`masters` 里的自由度一定是**非从自由度**；
/// `Model::mpcs` 里保存的则是**用户原始输入**（主自由度可以还是另一条约束的从自由度）。
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPointConstraint {
    /// 被消去的自由度（全局自由度索引）
    pub slave: usize,
    /// 主自由度系数：`(global_dof, coefficient)`，按自由度升序、无重复项
    pub masters: Vec<(usize, f64)>,
    /// 约束右端常数项
    pub rhs: f64,
}

impl MultiPointConstraint {
    /// 该约束涉及的自由度（从 + 全部主），用于收集"因 MPC 必须进方程组的自由度"。
    pub fn dofs(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.slave).chain(self.masters.iter().map(|&(d, _)| d))
    }
}

/// 刚性楼板所在的**全局坐标平面**。
///
/// * `XY` —— 楼板水平，法向 `+Z`，面内转动 `θ_z`（`comp 5`）；
/// * `XZ` —— 楼板竖直，法向 `+Y`，面内转动 `θ_y`（`comp 4`）；
/// * `YZ` —— 楼板竖直，法向 `+X`，面内转动 `θ_x`（`comp 3`）。
///
/// 面内转角的正负号按 `u = θ·n × r`（`n` = 平面法向，右手定则），
/// 因此 `XY` / `YZ` 的两个平动分量同号、`XZ` 反号 —— 由 [`Self::layout`]
/// 的 4 个系数统一表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiaphragmPlane {
    /// 水平楼板（法向 +Z）
    XY,
    /// 竖直平面（法向 +Y）
    XZ,
    /// 竖直平面（法向 +X）
    YZ,
}

impl DiaphragmPlane {
    /// 由 `"XY"` / `"XZ"` / `"YZ"`（大小写不敏感）解析。
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "XY" => Ok(DiaphragmPlane::XY),
            "XZ" => Ok(DiaphragmPlane::XZ),
            "YZ" => Ok(DiaphragmPlane::YZ),
            other => Err(FemError::Invalid(format!(
                "刚性楼板 plane 只能是 \"XY\" / \"XZ\" / \"YZ\"，实际 \"{other}\""
            ))),
        }
    }

    /// 平面法向的自由度分量（`0/1/2` = `x/y/z` 平动）。
    pub fn normal_comp(self) -> usize {
        match self {
            DiaphragmPlane::XY => 2,
            DiaphragmPlane::XZ => 1,
            DiaphragmPlane::YZ => 0,
        }
    }

    /// 面内布局：`(分量 a, 分量 b, 面外转动分量, a 的转角系数, b 的转角系数)`。
    ///
    /// 语义（`r = (x_i−x_c, y_i−y_c, z_i−z_c)`，`θ` = 绕平面法向的转角）：
    ///
    /// ```text
    ///   u_a,i = T_a + coef_a · θ · (r_b)
    ///   u_b,i = T_b + coef_b · θ · (r_a)
    /// ```
    ///
    /// 由 `n × r` 逐平面算得，`XY` 即本模块文档里的 `u_x = Tx − θ_z·Δy`、
    /// `u_y = Ty + θ_z·Δx`。
    pub fn layout(self) -> (usize, usize, usize, f64, f64) {
        match self {
            // n = +z: n×r = (−Δy, +Δx, 0)
            DiaphragmPlane::XY => (0, 1, 5, -1.0, 1.0),
            // n = +y: n×r = (+Δz, 0, −Δx)
            DiaphragmPlane::XZ => (0, 2, 4, 1.0, -1.0),
            // n = +x: n×r = (0, −Δz, +Δy)
            DiaphragmPlane::YZ => (1, 2, 3, -1.0, 1.0),
        }
    }
}

/// 传递闭包后的单条从自由度关系（主自由度一定是非从自由度）。
#[derive(Debug, Clone, PartialEq)]
pub struct MpcSlaveRow {
    /// 从自由度（全局自由度索引）
    pub slave: usize,
    /// 展开后的主自由度：`(global_dof, coefficient)`，升序、无重复、无精确零
    pub masters: Vec<(usize, f64)>,
    /// 展开后的常数项（链式约束的 `rhs` 已按系数累加）
    pub rhs: f64,
}

/// 全模型的 MPC 消元表（[`build_reduction`] 的产物）。
///
/// 只读。`slaves` 的下标与 `slave_slot` 的取值对应，方便按全局自由度
/// `O(1)` 查"是不是从自由度"。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MpcReduction {
    /// 每条从自由度一行（顺序 = `Model::mpcs` 的插入顺序）
    pub slaves: Vec<MpcSlaveRow>,
    /// 全局自由度 → `slaves` 下标；`usize::MAX` = 不是从自由度
    pub slave_slot: Vec<usize>,
    /// 全局自由度 → 是否是某个从自由度的**主自由度**（含传递闭包后的）
    pub is_master: Vec<bool>,
}

impl MpcReduction {
    /// 该全局自由度是否被消元。
    pub fn is_slave(&self, dof: usize) -> bool {
        self.slave_slot[dof] != usize::MAX
    }

    /// 该全局自由度是否被 MPC 用到（从或主）。这些自由度**必须**进方程组，
    /// 即使没有单元使用它们（例如自动创建的楼板控制节点）。
    pub fn is_mpc_dof(&self, dof: usize) -> bool {
        self.is_slave(dof) || self.is_master[dof]
    }

    /// 从自由度的个数。
    pub fn n_slaves(&self) -> usize {
        self.slaves.len()
    }

    /// 由自由度行（`slave` 的展开主自由度与常数项）。
    pub fn row(&self, dof: usize) -> Option<&MpcSlaveRow> {
        let slot = self.slave_slot[dof];
        if slot == usize::MAX {
            None
        } else {
            Some(&self.slaves[slot])
        }
    }

    /// 回代从自由度位移：`u_s = rhs_s + Σ coef·u_master`。
    ///
    /// 主自由度一定是非从自由度（[`build_reduction`] 的传递闭包保证），
    /// 所以就地写 `u` 不会破坏后面还要读的值。
    pub fn expand(&self, u: &mut [f64]) {
        for row in &self.slaves {
            let mut v = row.rhs;
            for &(m, c) in &row.masters {
                v += c * u[m];
            }
            u[row.slave] = v;
        }
    }
}

/// 自由度 → 可读文本（错误信息用）。
fn fmt_dof(model: &Model, dof: usize) -> String {
    let ndf = model.ndf.max(1);
    let (pos, comp) = (dof / ndf, dof % ndf);
    if pos < model.n_nodes() {
        format!(
            "节点 {} 分量 {comp}（全局自由度 {dof}）",
            model.node(pos).id
        )
    } else {
        format!("全局自由度 {dof}")
    }
}

/// 把 `Model::mpcs` 做传递闭包，得到消元表；`mpcs` 为空时返回 `Ok(None)`。
///
/// 这是唯一"读约束"的入口：装配（[`crate::analysis`]）、回代、
/// 反力恢复都只依赖返回的 [`MpcReduction`]，不再碰 `model.mpcs`。
///
/// ## 校验（全部 `INVALID_MODEL`）
///
/// * 从 / 主自由度越界；
/// * 从自由度重复出现（两条约束消同一个自由度）；
/// * 主自由度为自身；
/// * 系数 / `rhs` 非有限；
/// * **成环**（`A→B→A`，含更长的环，含"传递闭包后系数全为零"的退化）；
/// * 展开后主自由度列表为空（`u_s = rhs` 这种退化请改用 `set_constraint`）。
pub fn build_reduction(model: &Model) -> Result<Option<MpcReduction>> {
    if model.mpcs.is_empty() {
        return Ok(None);
    }
    let n = model.n_dofs();
    let mut slave_index: HashMap<usize, usize> = HashMap::with_capacity(model.mpcs.len());
    for (i, c) in model.mpcs.iter().enumerate() {
        if c.slave >= n {
            return Err(FemError::Invalid(format!(
                "MPC 的从自由度 {} 越界（模型共 {n} 个自由度）",
                c.slave
            )));
        }
        if !c.rhs.is_finite() {
            return Err(FemError::Invalid(format!(
                "MPC 从自由度（{}）的常数项不是有限值：{}",
                fmt_dof(model, c.slave),
                c.rhs
            )));
        }
        if c.masters.is_empty() {
            return Err(FemError::Invalid(format!(
                "MPC 从自由度（{}）没有任何主自由度；\
                 若只是要把位移钉成常数，请用 set_constraint/fix",
                fmt_dof(model, c.slave)
            )));
        }
        if slave_index.insert(c.slave, i).is_some() {
            return Err(FemError::Invalid(format!(
                "自由度（{}）被多条 MPC 当作从自由度：每条约束只能消去一个自由度一次",
                fmt_dof(model, c.slave)
            )));
        }
        for &(m, coef) in &c.masters {
            if m >= n {
                return Err(FemError::Invalid(format!(
                    "MPC 主自由度 {} 越界（模型共 {n} 个自由度）",
                    m
                )));
            }
            if m == c.slave {
                return Err(FemError::Invalid(format!(
                    "MPC 主自由度为自身（{}）：从自由度不能出现在自己的主自由度里",
                    fmt_dof(model, m)
                )));
            }
            if !coef.is_finite() {
                return Err(FemError::Invalid(format!(
                    "MPC（{}）主自由度（{}）的系数不是有限值：{coef}",
                    fmt_dof(model, c.slave),
                    fmt_dof(model, m)
                )));
            }
        }
    }

    let mut state = vec![0u8; n]; // 0=未访问 1=在栈 2=已完成
    let mut memo: Vec<Option<MpcSlaveRow>> = (0..n).map(|_| None).collect();
    let mut stack: Vec<usize> = Vec::new();
    for c in &model.mpcs {
        resolve_dof(
            model,
            c.slave,
            &slave_index,
            &mut state,
            &mut memo,
            &mut stack,
        )?;
    }

    let mut slaves: Vec<MpcSlaveRow> = Vec::with_capacity(model.mpcs.len());
    let mut slave_slot = vec![usize::MAX; n];
    let mut is_master = vec![false; n];
    for c in &model.mpcs {
        let row = memo[c.slave]
            .take()
            .ok_or_else(|| FemError::Invalid("MPC 消元表内部错误：从自由度缺少展开行".into()))?;
        slave_slot[row.slave] = slaves.len();
        for &(m, _) in &row.masters {
            is_master[m] = true;
        }
        slaves.push(row);
    }
    Ok(Some(MpcReduction {
        slaves,
        slave_slot,
        is_master,
    }))
}

/// 递归展开一个自由度：非从自由度返回 `(自身, 1.0)`；从自由度返回闭包后的组合。
fn resolve_dof(
    model: &Model,
    dof: usize,
    slave_index: &HashMap<usize, usize>,
    state: &mut [u8],
    memo: &mut [Option<MpcSlaveRow>],
    stack: &mut Vec<usize>,
) -> Result<()> {
    match state[dof] {
        2 => return Ok(()),
        1 => {
            // 环：从 stack 里把环路径截出来
            let start = stack.iter().position(|&d| d == dof).unwrap_or(0);
            let mut path: Vec<String> = stack[start..].iter().map(|&d| fmt_dof(model, d)).collect();
            path.push(fmt_dof(model, dof));
            return Err(FemError::Invalid(format!(
                "MPC 约束成环（从自由度经由主自由度回到自身）：{} → 请去掉其中一条约束",
                path.join(" → ")
            )));
        }
        _ => {}
    }
    let Some(&ci) = slave_index.get(&dof) else {
        // 非从自由度：就是它自己
        memo[dof] = Some(MpcSlaveRow {
            slave: dof,
            masters: vec![(dof, 1.0)],
            rhs: 0.0,
        });
        state[dof] = 2;
        return Ok(());
    };
    state[dof] = 1;
    stack.push(dof);

    let row = &model.mpcs[ci];
    let mut acc: Vec<(usize, f64)> = Vec::new();
    let mut rhs = row.rhs;
    for &(m, coef) in &row.masters {
        resolve_dof(model, m, slave_index, state, memo, stack)?;
        let sub = memo[m]
            .as_ref()
            .ok_or_else(|| FemError::Invalid("MPC 消元表内部错误：主自由度缺少展开行".into()))?;
        rhs += coef * sub.rhs;
        for &(t, tc) in &sub.masters {
            accumulate(&mut acc, t, coef * tc);
        }
    }

    stack.pop();
    state[dof] = 2;
    acc.sort_unstable_by_key(|&(d, _)| d);
    let mut merged: Vec<(usize, f64)> = Vec::with_capacity(acc.len());
    for (d, c) in acc {
        if let Some(last) = merged.last_mut() {
            if last.0 == d {
                last.1 += c;
                continue;
            }
        }
        merged.push((d, c));
    }
    merged.retain(|&(_, c)| c != 0.0);
    if merged.is_empty() {
        return Err(FemError::Invalid(format!(
            "MPC 从自由度（{}）展开后主自由度系数全为零：该约束退化为常值位移，\
             请改用 set_constraint/fix",
            fmt_dof(model, dof)
        )));
    }
    memo[dof] = Some(MpcSlaveRow {
        slave: dof,
        masters: merged,
        rhs,
    });
    Ok(())
}

/// 线性累加（主自由度个数很小，线性查找足够）。
fn accumulate(acc: &mut Vec<(usize, f64)>, dof: usize, coef: f64) {
    for e in acc.iter_mut() {
        if e.0 == dof {
            e.1 += coef;
            return;
        }
    }
    acc.push((dof, coef));
}

/// 对**不支持 MPC** 的分析入口做显式拒绝（绝不静默忽略）。
///
/// 被 [`crate::analysis::assemble_for_modal`]（模态/瞬态/屈曲/P-Δ）与
/// [`crate::analysis::check_spring_constraint_conflicts`]（非线性静力/弧长法）
/// 调用。
///
/// 为什么这些入口不支持：见本模块文档 §5。核心原因是**质量矩阵的存储形态**
/// （集中对角）与**自建装配的接入点**，不是消元本身不成立。
pub(crate) fn ensure_no_mpc(model: &Model) -> Result<()> {
    if model.mpcs.is_empty() {
        return Ok(());
    }
    Err(FemError::NotImplemented(
        "MPC（多点约束 / 刚性楼板）只在静力线性装配（solveStatic / \
         solve_linear*）里做从自由度消元：模态/瞬态/屈曲/P-Δ 的质量矩阵是\
         集中对角阵（TᵀMT 不再对角），非线性静力/弧长法有独立装配路径。\
         请改用 solveStatic，或把约束显式建成 Link / 刚性梁单元。",
    ))
}

impl Model {
    /// 全局自由度索引：`(节点号, 分量)` → `dof`（校验节点存在、分量合法）。
    ///
    /// 这是 [`Model::add_mpc`] / `addRigidDiaphragm` 的统一入口，
    /// 错误码：未知节点 → `UNKNOWN_NODE`；分量越界 → `DIMENSION_MISMATCH`。
    pub fn dof_ref_index(&self, r: DofRef) -> Result<usize> {
        let pos = self.node_pos(r.node)?;
        if r.comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "节点 {} 的分量 {} 越界：模型每节点 ndf = {}",
                r.node, r.comp, self.ndf
            )));
        }
        Ok(self.dof_index(pos, r.comp))
    }

    /// 该全局自由度是否是某条 MPC 的从自由度。
    pub fn is_mpc_slave_dof(&self, dof: usize) -> bool {
        self.mpcs.iter().any(|c| c.slave == dof)
    }

    /// 添加一条**线性多点约束**：`u[slave] = Σ coef_k · u[master_k] + rhs`。
    ///
    /// ## 参数
    ///
    /// * `slave` —— 被消去的自由度（节点号 + 分量）；
    /// * `masters` —— 主自由度与系数（`(节点号 + 分量, 系数)`）；同一主自由度
    ///   重复出现会**合并系数**，合并后为 0 的项被丢弃；
    /// * `rhs` —— 常数项（同位移量纲；`u_slave = ... + rhs`）。
    ///
    /// ## 错误（全部 `INVALID_MODEL` / `UNKNOWN_NODE` / `DIMENSION_MISMATCH`）
    ///
    /// * 从自由度**已被** `fix` / `set_constraint` → 冲突（反过来也拒，见
    ///   [`Model::set_constraint`]）；
    /// * 从自由度**已被**另一条 MPC 消元；
    /// * 主自由度是自身 / 系数或 `rhs` 非有限 / 合并后没有主自由度；
    /// * 新约束使链**成环**（`A→B→A`）。
    ///
    /// ## 例
    ///
    /// ```no_run
    /// use fem_core::model::{DofRef, Model};
    /// let mut m = Model::new(3);
    /// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    /// m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    /// // u_x(2) = u_x(1)   （刚性水平连杆）
    /// m.add_mpc(DofRef { node: 2, comp: 0 }, &[(DofRef { node: 1, comp: 0 }, 1.0)], 0.0)
    ///     .unwrap();
    /// assert_eq!(m.mpcs.len(), 1);
    /// ```
    pub fn add_mpc(&mut self, slave: DofRef, masters: &[(DofRef, f64)], rhs: f64) -> Result<()> {
        let ndf = self.ndf;
        let sdof = self.dof_ref_index(slave)?;
        let (s_pos, s_comp) = (sdof / ndf, sdof % ndf);
        if let Some(v) = self.constraint_value(s_pos, s_comp) {
            return Err(FemError::Invalid(format!(
                "节点 {} 的分量 {} 已被约束为 {v:.6e}，不能同时作为 MPC 从自由度：\
                 从自由度要被消元，与位移约束矛盾（请改为约束主自由度或去掉约束）",
                slave.node, slave.comp
            )));
        }
        if !rhs.is_finite() {
            return Err(FemError::Invalid(format!(
                "MPC 从自由度（节点 {} 分量 {}）的常数项不是有限值：{rhs}",
                slave.node, slave.comp
            )));
        }
        if self.mpcs.iter().any(|c| c.slave == sdof) {
            return Err(FemError::Invalid(format!(
                "节点 {} 的分量 {} 已经是某条 MPC 的从自由度：同一自由度只能被消元一次",
                slave.node, slave.comp
            )));
        }
        let mut acc: HashMap<usize, f64> = HashMap::with_capacity(masters.len());
        for &(mr, coef) in masters {
            let mdof = self.dof_ref_index(mr)?;
            if mdof == sdof {
                return Err(FemError::Invalid(format!(
                    "MPC 的主自由度为自身（节点 {} 分量 {}）",
                    mr.node, mr.comp
                )));
            }
            if !coef.is_finite() {
                return Err(FemError::Invalid(format!(
                    "MPC 主自由度（节点 {} 分量 {}）的系数不是有限值：{coef}",
                    mr.node, mr.comp
                )));
            }
            *acc.entry(mdof).or_insert(0.0) += coef;
        }
        let mut list: Vec<(usize, f64)> = acc.into_iter().filter(|&(_, c)| c != 0.0).collect();
        list.sort_unstable_by_key(|&(d, _)| d);
        if list.is_empty() {
            return Err(FemError::Invalid(format!(
                "MPC 从自由度（节点 {} 分量 {}）没有任何非零主自由度系数；\
                 若只是要把位移钉成常数，请用 set_constraint/fix",
                slave.node, slave.comp
            )));
        }
        check_cycle(self, sdof, &list)?;
        self.mpcs.push(MultiPointConstraint {
            slave: sdof,
            masters: list,
            rhs,
        });
        Ok(())
    }

    /// **刚性楼板**便利接口：把 `nodes` 里同平面的节点的**面内平动 +
    /// 面外转动**绑到 3 个主自由度 `(T_a, T_b, θ)` 上。
    ///
    /// ```text
    ///   u_a,i = T_a + coef_a·θ·(r_b)
    ///   u_b,i = T_b + coef_b·θ·(r_a)
    ///   θ_i   = θ
    /// ```
    ///
    /// 平面法向平动与两个面内转角**不受约束**。`(T_a, T_b, θ)` 取
    /// **控制节点**（`center_node`）对应的三个自由度；`r` 相对该节点坐标。
    ///
    /// ## `center_node`
    ///
    /// * `Some(id)` —— 用模型里已有节点：**必须与楼板共面**，其坐标即转动中心；
    ///   若它也在 `nodes` 里，它自身不加约束（它就是主自由度）。返回值即 `id`。
    /// * `None` —— 在楼板节点**形心**新建一个节点（编号 = 当前最大节点号 + 1）
    ///   当控制节点并返回其编号。代价与约定见本模块文档 §4
    ///   （`n_dofs` 增加 `ndf`；楼板水平支承请 `fix` 这个控制节点）。
    ///
    /// ## 前提
    ///
    /// * 模型每节点至少 6 个自由度 `(u,v,w,θx,θy,θz)`；否则
    ///   `DIMENSION_MISMATCH`（2D / 纯平动模型没有面内转角自由度）；
    /// * `nodes` 非空、节点存在、与所选平面**共面**（容差 `1e-6 ×` 包围盒对角线）。
    ///
    /// 重复调用可以叠加（例如两层楼板各建一个）：每次都会新建自己的控制节点。
    pub fn add_rigid_diaphragm(
        &mut self,
        nodes: &[u32],
        plane: DiaphragmPlane,
        center_node: Option<u32>,
    ) -> Result<u32> {
        let (a, b, rot, ca, cb) = plane.layout();
        if rot >= self.ndf {
            return Err(FemError::Dimension(format!(
                "刚性楼板需要含转角自由度的 6 自由度模型 (u,v,w,θx,θy,θz)，\
                 当前每节点 ndf = {}（面外转动分量 {rot} 不存在）：2D/纯平动模型\
                 无法表达楼板的面内转动",
                self.ndf
            )));
        }
        if nodes.is_empty() {
            return Err(FemError::Invalid(
                "addRigidDiaphragm 的 nodes 不能为空（至少 1 个楼板节点）".into(),
            ));
        }
        // 去重（保持输入顺序）
        let mut ids: Vec<u32> = Vec::with_capacity(nodes.len());
        for &id in nodes {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let mut xyz: Vec<[f64; 3]> = Vec::with_capacity(ids.len());
        for &id in &ids {
            let p = self.node_pos(id)?;
            xyz.push(self.node(p).xyz);
        }
        let nc = plane.normal_comp();
        // 包围盒对角线（容差基准；也用于形心）
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for q in &xyz {
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
        let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
            .sqrt()
            .max(1.0);
        let tol = 1e-6 * diag;

        // 控制节点与转动中心
        let (cid, center) = match center_node {
            Some(id) => {
                let p = self.node_pos(id)?;
                (id, self.node(p).xyz)
            }
            None => {
                let cnt = xyz.len() as f64;
                let mut c = [0.0f64; 3];
                for q in &xyz {
                    for k in 0..3 {
                        c[k] += q[k];
                    }
                }
                for k in 0..3 {
                    c[k] /= cnt;
                }
                let max_id = (0..self.n_nodes())
                    .map(|p| self.node(p).id)
                    .max()
                    .unwrap_or(0);
                let new_id = max_id.checked_add(1).ok_or_else(|| {
                    FemError::Invalid("节点号已用尽（u32::MAX），无法自动创建楼板控制节点".into())
                })?;
                self.add_node(new_id, c)?;
                (new_id, c)
            }
        };
        // 共面检查（含控制节点）
        for (i, q) in xyz.iter().enumerate() {
            if (q[nc] - center[nc]).abs() > tol {
                return Err(FemError::Invalid(format!(
                    "节点 {} 与刚性楼板平面不共面：法向分量 {nc} 为 {:.6e}，\
                     控制节点为 {:.6e}（容差 {tol:.3e}）",
                    ids[i], q[nc], center[nc]
                )));
            }
        }

        for (i, &id) in ids.iter().enumerate() {
            if id == cid {
                // 控制节点自己就是主自由度，不加约束
                continue;
            }
            let r_b = xyz[i][b] - center[b];
            let r_a = xyz[i][a] - center[a];
            let dof_a = DofRef { node: id, comp: a };
            let dof_b = DofRef { node: id, comp: b };
            let dof_r = DofRef {
                node: id,
                comp: rot,
            };
            let ctr_a = DofRef { node: cid, comp: a };
            let ctr_b = DofRef { node: cid, comp: b };
            let ctr_r = DofRef {
                node: cid,
                comp: rot,
            };
            // u_a = T_a + ca·θ·r_b
            self.add_mpc(dof_a, &[(ctr_a, 1.0), (ctr_r, ca * r_b)], 0.0)?;
            // u_b = T_b + cb·θ·r_a
            self.add_mpc(dof_b, &[(ctr_b, 1.0), (ctr_r, cb * r_a)], 0.0)?;
            // θ_i = Rz
            self.add_mpc(dof_r, &[(ctr_r, 1.0)], 0.0)?;
        }
        Ok(cid)
    }

    /// **刚性连接**便利接口（P5.2）：把 `slave` 的 **6 个自由度**全部绑到
    /// `master` 的同名自由度上：`u_slave = u_master`（平动 3 + 转动 3）。
    ///
    /// 等价于对 `c = 0..5` 各调用一次
    /// [`Model::add_mpc`]`(slave.c ← 1.0·master.c)`；内核的成环 / 已约束 /
    /// 重复从自由度校验全部沿用，错误码一致（`INVALID_MODEL` /
    /// `UNKNOWN_NODE` / `DIMENSION_MISMATCH`）。
    ///
    /// ## 语义：零长度的**刚接**，不是铰接
    ///
    /// * 两个节点**坐标通常重合**（把两段构件在同一个物理点连成刚接）；
    ///   坐标不同时它仍只是"自由度相等"的约束（不是带刚臂的 rigid link，
    ///   因为本接口不引入 `θ × r` 项）。
    /// * 用于**框架-框架**：两段梁/柱在重合节点处由它连成**连续构件**
    ///   （弯矩可传），结果与"共用同一个节点"的整根梁一致。
    /// * 用于**实体-框架**：只能约束平动（约束式里包含的实体转动自由度本身
    ///   没有刚度），因此**不会**把框架弯矩传给实体 —— 见
    ///   [`crate::element::continuum`] 模块文档"实体-框架共结点 = 铰接"。
    ///   真正的实体-框架刚接需要把框架的转角写成两个实体结点平动的
    ///   `(u_a − u_b)/h` 组合（用 `add_mpc` 直接构造），或用刚性梁单元。
    ///
    /// ## 前提与错误（全部 fail-closed）
    ///
    /// * 模型 `ndf >= 6`（`u,v,w,θx,θy,θz`）；2D / 纯平动模型没有转角自由度
    ///   → `DIMENSION_MISMATCH`；
    /// * `master != slave`；两个节点必须存在；
    /// * 从自由度不能已被 `fix` / 另一条 MPC 占用（内核规则）；
    /// * **成环**（例如先 `3←2` 再 `2←3`）→ `INVALID_MODEL`，消息列出环路径；
    /// * 6 条 MPC 是**原子**的：任何一条失败都会回滚已加的 5 条，不留半条约束。
    pub fn add_rigid_link(&mut self, master: u32, slave: u32) -> Result<()> {
        if master == slave {
            return Err(FemError::Invalid(format!(
                "刚性连接的主、从节点不能是同一个节点（{master}）：\
                 请给出两个节点，或直接用共结点建模"
            )));
        }
        if self.ndf < 6 {
            return Err(FemError::Dimension(format!(
                "刚性连接 addRigidLink 需要 6 自由度模型 (u,v,w,θx,θy,θz)，当前每节点 \
                 ndf = {}：平动模型没有转角自由度，无法表达刚接（请用共结点 / 桁架建模）",
                self.ndf
            )));
        }
        // 节点存在性（错误码 UNKNOWN_NODE，与其他 MPC 入口一致）
        self.node_pos(master)?;
        self.node_pos(slave)?;
        // 原子性：任何一条失败都把已加的 MPC 回滚（用户原始输入只有这 6 条）
        let n_before = self.mpcs.len();
        for c in 0..6 {
            let res = self.add_mpc(
                DofRef::new(slave, c),
                &[(DofRef::new(master, c), 1.0)],
                0.0,
            );
            if let Err(e) = res {
                self.mpcs.truncate(n_before);
                return Err(e);
            }
        }
        Ok(())
    }
}

/// 检查新增约束是否让既有链**成环**。
///
/// 在插入 `slave → masters` 之前，从每个主自由度沿**既有** `Model::mpcs` 向下追；
/// 若追到 `slave` 本身，则插入后会形成 `slave → … → slave` 的环 → 拒绝。
fn check_cycle(model: &Model, slave: usize, masters: &[(usize, f64)]) -> Result<()> {
    let next: HashMap<usize, &[(usize, f64)]> = model
        .mpcs
        .iter()
        .map(|c| (c.slave, c.masters.as_slice()))
        .collect();
    for &(m, _) in masters {
        let mut stack = vec![m];
        let mut path: Vec<usize> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();
        while let Some(d) = stack.pop() {
            if d == slave {
                path.push(d);
                let names: Vec<String> = path.iter().map(|&x| fmt_dof(model, x)).collect();
                return Err(FemError::Invalid(format!(
                    "MPC 约束成环：新增从自由度（{}）的主自由度链回到自身 ({})；\
                     刚性连接不能成环，请去掉其中一条约束",
                    fmt_dof(model, slave),
                    names.join(" → ")
                )));
            }
            if !visited.insert(d) {
                continue;
            }
            path.push(d);
            if let Some(ms) = next.get(&d) {
                for &(mm, _) in ms.iter() {
                    stack.push(mm);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_node_model(ndf: usize) -> Model {
        let mut m = Model::new(ndf);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
        m
    }

    #[test]
    fn add_mpc_merges_duplicate_masters_and_drops_zero() {
        let mut m = two_node_model(2);
        let s = DofRef { node: 2, comp: 0 };
        let a = DofRef { node: 1, comp: 0 };
        let b = DofRef { node: 1, comp: 1 };
        m.add_mpc(s, &[(a, 1.0), (b, 0.5), (a, 2.0), (b, -0.5)], 0.0)
            .unwrap();
        assert_eq!(m.mpcs.len(), 1);
        let c = &m.mpcs[0];
        assert_eq!(c.slave, m.dof_index(1, 0));
        // b 的系数合并为 0 被丢弃；a 合并为 3.0
        assert_eq!(c.masters, vec![(m.dof_index(0, 0), 3.0)]);
    }

    #[test]
    fn build_reduction_is_transitive_and_reports_cycle() {
        // 链 u3 = u2, u2 = u1  ⇒  u3 = u1
        let mut m = Model::new(1);
        for (i, x) in [0.0, 1.0, 2.0].iter().enumerate() {
            m.add_node(i as u32 + 1, [*x, 0.0, 0.0]).unwrap();
        }
        let d = |n: u32| DofRef { node: n, comp: 0 };
        m.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap();
        m.add_mpc(d(3), &[(d(2), 1.0)], 0.0).unwrap();
        let red = build_reduction(&m).unwrap().unwrap();
        let row3 = red.row(m.dof_index(2, 0)).unwrap();
        assert_eq!(row3.masters, vec![(m.dof_index(0, 0), 1.0)]);
        assert_eq!(row3.rhs, 0.0);

        // 环：再加 u1 = u3 ⇒ 拒绝
        let err = m.add_mpc(d(1), &[(d(3), 1.0)], 0.0).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL");
        assert!(format!("{err}").contains("成环"), "{err}");

        // 绕过 API 直接 push 也能在 build_reduction 里被拦住
        m.mpcs.push(MultiPointConstraint {
            slave: m.dof_index(0, 0),
            masters: vec![(m.dof_index(2, 0), 1.0)],
            rhs: 0.0,
        });
        let err = build_reduction(&m).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL");
        assert!(format!("{err}").contains("成环"), "{err}");
    }

    #[test]
    fn add_mpc_rejects_self_duplicate_and_constraint_conflict() {
        let mut m = two_node_model(1);
        let d = |n: u32| DofRef { node: n, comp: 0 };
        // 主自由度为自身
        assert_eq!(
            m.add_mpc(d(2), &[(d(2), 1.0)], 0.0).unwrap_err().code(),
            "INVALID_MODEL"
        );
        // 从自由度重复
        m.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap();
        assert_eq!(
            m.add_mpc(d(2), &[(d(1), 2.0)], 0.0).unwrap_err().code(),
            "INVALID_MODEL"
        );
        // 先 fix 后 add_mpc
        let mut m2 = two_node_model(1);
        m2.fix(2, &[0]).unwrap();
        assert_eq!(
            m2.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap_err().code(),
            "INVALID_MODEL"
        );
        // 先 add_mpc 后 set_constraint（反方向）
        let mut m3 = two_node_model(1);
        m3.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap();
        assert_eq!(
            m3.set_constraint(2, 0, 0.0).unwrap_err().code(),
            "INVALID_MODEL"
        );
        // 主自由度被约束是允许的（楼板支承就是钉主自由度）
        let mut m4 = two_node_model(1);
        m4.fix(1, &[0]).unwrap();
        m4.add_mpc(d(2), &[(d(1), 1.0)], 0.0).unwrap();
        // 系数全为零
        let mut m5 = two_node_model(1);
        assert_eq!(
            m5.add_mpc(d(2), &[(d(1), 0.0)], 0.0).unwrap_err().code(),
            "INVALID_MODEL"
        );
        // 未知节点 / 分量越界
        assert_eq!(
            m5.add_mpc(DofRef { node: 9, comp: 0 }, &[(d(1), 1.0)], 0.0)
                .unwrap_err()
                .code(),
            "UNKNOWN_NODE"
        );
        assert_eq!(
            m5.add_mpc(DofRef { node: 2, comp: 1 }, &[(d(1), 1.0)], 0.0)
                .unwrap_err()
                .code(),
            "DIMENSION_MISMATCH"
        );
    }

    #[test]
    fn rigid_diaphragm_creates_centroid_node_and_three_constraints_per_node() {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 3.0]).unwrap();
        m.add_node(2, [4.0, 0.0, 3.0]).unwrap();
        m.add_node(3, [4.0, 3.0, 3.0]).unwrap();
        m.add_node(4, [0.0, 3.0, 3.0]).unwrap();
        let cid = m
            .add_rigid_diaphragm(&[1, 2, 3, 4], DiaphragmPlane::XY, None)
            .unwrap();
        // 新节点 = 形心 (2, 1.5, 3)
        assert_eq!(cid, 5);
        assert_eq!(m.node(m.node_pos(cid).unwrap()).xyz, [2.0, 1.5, 3.0]);
        // 4 个节点 × 3 条约束
        assert_eq!(m.mpcs.len(), 12);
        assert_eq!(m.n_dofs(), 5 * 6);
        // 节点 2 (4,0) 的 u_x = Tx − θz·(0−1.5) = Tx + 1.5θz
        let row = m
            .mpcs
            .iter()
            .find(|c| c.slave == m.dof_index(m.node_pos(2).unwrap(), 0))
            .unwrap();
        assert_eq!(row.rhs, 0.0);
        let mut got: Vec<(u32, f64)> = row
            .masters
            .iter()
            .map(|&(d, c)| (m.node(d / 6).id, c))
            .collect();
        got.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(got, vec![(5, 1.0), (5, 1.5)]);

        // 不共面 → 拒绝
        let mut m2 = Model::new(6);
        m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m2.add_node(2, [1.0, 0.0, 0.5]).unwrap();
        assert_eq!(
            m2.add_rigid_diaphragm(&[1, 2], DiaphragmPlane::XY, None)
                .unwrap_err()
                .code(),
            "INVALID_MODEL"
        );
        // 2D 模型（ndf=3）→ 维度错误
        let mut m3 = Model::new(3);
        m3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            m3.add_rigid_diaphragm(&[1], DiaphragmPlane::XY, None)
                .unwrap_err()
                .code(),
            "DIMENSION_MISMATCH"
        );
    }

    #[test]
    fn rigid_diaphragm_center_node_is_master() {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 3.0]).unwrap();
        m.add_node(2, [4.0, 0.0, 3.0]).unwrap();
        m.add_node(7, [2.0, 0.0, 3.0]).unwrap(); // 用户自己的控制节点
        let cid = m
            .add_rigid_diaphragm(&[1, 2, 7], DiaphragmPlane::XY, Some(7))
            .unwrap();
        assert_eq!(cid, 7);
        // 7 自己不加约束（它就是主自由度）；另外两个各 3 条
        assert_eq!(m.mpcs.len(), 6);
        assert!(!m.mpcs.iter().any(|c| c.slave / 6 == m.node_pos(7).unwrap()));
        assert_eq!(m.n_nodes(), 3);
    }
}
