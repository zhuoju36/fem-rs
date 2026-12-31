//! 模型：节点、自由度、单元、约束。
//!
//! ## 两类约束
//!
//! 1. **逐自由度值约束**（[`Model::fix`] / [`Model::set_constraint`]）：`u_d = v`，
//!    用于固定支座与指定位移（沉降/强制位移）；
//! 2. **自由度之间的线性约束**（MPC，[`Model::add_mpc`] / [`Model::add_rigid_diaphragm`]）：
//!    `u[slave] = Σ coef·u[master] + rhs`，用于刚性楼板、刚性连杆、主从节点。
//!    实现与公式见 [`crate::mpc`]。
//!
//! 两类约束**不能作用于同一个自由度**（从自由度要被消元，再钉一个值就过约束）：
//! 两个添加方向都会显式报 `INVALID_MODEL`。

use std::collections::HashMap;

use crate::element::Element;
use crate::error::{FemError, Result};
use crate::mpc::MultiPointConstraint;

/// 节点（全局坐标，3 分量；1D/2D 模型只用前若干分量）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub id: u32,
    pub xyz: [f64; 3],
}

/// 全局自由度引用：`节点号 + 分量号`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DofRef {
    pub node: u32,
    pub comp: usize,
}

impl DofRef {
    /// 构造一个自由度引用（`节点号 + 分量`）。
    pub fn new(node: u32, comp: usize) -> Self {
        Self { node, comp }
    }
}

/// 节点自由度的状态。
///
/// ## 语义（端部释放设计的核心）
///
/// 端部释放是**单元端部**的属性，因此同一个节点上"某梁端铰接、某柱刚接"是
/// 完全正常的铰接节点，**不是**建模错误。`dof_states()` 按相邻单元逐个统计：
///
/// | 状态 | 含义 | 线性静力处理 |
/// |---|---|---|
/// | [`DofState::Active`] | 至少有一个相邻单元**未释放**该分量 | 进入方程组（刚度来自这些单元） |
/// | [`DofState::Conflict`] | **部分**相邻单元释放、部分未释放 | **允许**：进入方程组，释放单元贡献 0、未释放单元贡献正常刚度 —— 这正是"梁端铰 + 柱刚接" |
/// | [`DofState::Released`] | **全部**相邻单元都释放该分量 | 该分量没有任何单元刚度来源；有支座/弹簧时按约束/弹簧处理，无支座时是**机构**（见 [`Model::check_release_mechanisms`]） |
/// | [`DofState::Unused`] | 没有任何相邻单元使用该分量（如纯桁架节点的转角） | 从方程组剔除（有弹簧时进入） |
///
/// ## `Released` 与"隐式约束为 0"
///
/// `Released` 自由度**不进入方程组**，`displacements` 上该分量恒为 0。这**不是**
/// 把铰接端"约束为 0"：单元内部已用静力凝聚消去该自由度，构件端部的真实
/// 转角/位移由 `LinearResult::element_end_displacements` 逐单元给出（见
/// [`crate::element::Element::end_displacements`]）。节点上的 0 只是"没有共享
/// 自由度"的记录。
///
/// * **有支座约束**（`fix` / `set_constraint(…, 0.0)`）或**弹簧**：允许，位移
///   按约束（0）/弹簧平衡，构件释放端的内力仍为 0；
/// * **无支座且无弹簧**：若该分量是**平动**且节点上有 ≥2 个相邻单元都释放了它，
///   节点沿该方向可自由漂移 ⇒ `INVALID_MODEL` 机构错误（见
///   [`Model::check_release_mechanisms`]）。单构件自由端的释放是 no-op（自由端
///   本来就不传力），不报错；**转动**分量的释放是铰接语义（两根构件各有独立
///   端部转角），也不报错。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofState {
    /// 正常参与计算
    Active,
    /// 被**全部**相邻单元端部释放（铰接）→ 该自由度的内力恒为零，
    /// 无支座/弹簧时**从方程组中剔除**（其位移值无物理意义，见类型文档）。
    ///
    /// 例外：若该自由度上还挂了**弹簧支座**（`Model::add_spring`），
    /// 弹簧给了它独立的刚度，该自由度仍会进入方程组（见 `analysis::assemble`）。
    Released,
    /// 无任何单元使用（例如 3-DOF 模型中的纯桁架节点的转角），
    /// 且**没有弹簧**。有弹簧时会进入方程组。
    Unused,
    /// 部分相邻单元释放、另一部分未释放 —— **正常的铰接节点**（梁端铰接 +
    /// 柱刚接）。仅作诊断，**不再报错**；该自由度按未释放单元提供的刚度进入
    /// 方程组。
    Conflict,
}

impl DofState {
    /// 该状态是否**由单元提供刚度**、应当进入方程组
    /// （`Active` 与 `Conflict`；`Released` / `Unused` 没有单元刚度来源）。
    ///
    /// 注意：`Released` / `Unused` 上挂了弹簧时仍会进入方程组，调用方需自行
    /// 叠加 `Model::has_spring` 条件（与 `analysis::assemble` 一致）。
    pub fn contributes_stiffness(self) -> bool {
        matches!(self, DofState::Active | DofState::Conflict)
    }
}

/// 有限元模型。
///
/// 自由度编号规则：`dof_index = node_position * ndf + comp`，
/// 全局唯一且连续，便于用 `Vec<f64>` 存放位移向量。
///
/// ## `ndf`（每节点自由度数）与 `dim`（几何空间维数）是**两个独立概念**
///
/// | | 含义 | 取值 | 用途 |
/// |---|---|---|---|
/// | `ndf` | 每个节点在全局自由度向量里占几个分量 | 1 / 2 / 3 / 6 … | `dof_index`、装配 |
/// | `dim` | 结构几何所在的空间维数 | 1 / 2 / 3 | 判断"分量 `i` 是哪个物理量" |
///
/// 二者只在 `ndf <= 3` 时恰好相等，`ndf > 3` 时完全不同：
///
/// ```text
///   dim = 2, ndf = 3   2D 框架 (u, v, θz)     ← 最常见的平面框架模型
///   dim = 2, ndf = 6   2D 几何 + 3D 自由度   (u, v, w, θx, θy, θz)，平面问题取 z 向为 0
///   dim = 3, ndf = 3   3D 桁架 (u, v, w)
///   dim = 3, ndf = 6   3D 框架 / 壳 (u, v, w, θx, θy, θz)
/// ```
///
/// **为什么必须区分**：`ndf = 3` 既可能是 **3D 桁架**（分量 `0/1/2` = `u/v/w`），
/// 也可能是 **2D 框架**（分量 `0/1/2` = `u/v/θz`）。桁架单元
/// （[`crate::element::truss::Truss`] 及其共旋 / 弹塑性变体）是**平动**单元，
/// 它只应该占用几何空间内的平动分量 `0..dim`：
///
/// * `dim = 2` → `comps = [0, 1]`，**不碰 `θz`**；
/// * `dim = 3` → `comps = [0, 1, 2]`。
///
/// 如果在 `ndf = 3` 的 2D 框架模型里把桁架按 3D 处理（`comps = [0,1,2]`），
/// 分量 2 实际是 `θz`，会静默错算：
///
/// 1. **自重落到转角上**：`Truss::self_weight` 沿 −z 把一半重量放在分量 2
///    → 支反力变成 `N·m` 量纲的力矩，竖向反力缺失（实测 1925.2125 落在 `θz`）；
/// 2. **集中质量被摊到 3 个分量**：总质量对，但含 `θz`，转动惯量语义错误；
/// 3. **`θz` 被标记为"已使用"**：纯桁架节点的 `θz` 不再 `Unused`、不会被剔除，
///    该自由度无任何刚度 → `SingularMatrix`。
///
/// 所以**2D 框架模型里加桁架支撑时必须显式声明 `dim = 2`**（
/// [`Model::new_with_dim`]，wasm 侧 `newWithDim(3, 2)`），否则桁架按 3D 处理会
/// 污染 `θz`。这是 `ndf` 一个数无法表达的信息，因此需要 `dim` 元数据。
///
/// ## 缺省推导规则
///
/// [`Model::new`]`(ndf)` 维持旧行为：`dim = min(ndf, 3)`。
///
/// * `ndf = 6` → `dim = 3`（3D 框架 / 壳 / 实体）；
/// * `ndf = 3` → `dim = 3`（**旧行为：3 自由度默认按 3D 桁架**，与 2D 框架
///   混用的歧义保持原样）；
/// * `ndf = 2` → `dim = 2`；`ndf = 1` → `dim = 1`。
///
/// 这样既有模型（全部用 [`Model::new`] 构造）在数值上**逐位不变**。要消除
/// `ndf = 3` 的歧义，调用方显式用 [`Model::new_with_dim`]`(3, 2)` 声明平面几何。
///
/// 由 [`Model::new`] 推导出的 `dim` 标记为"未声明"（[`Model::dim_is_declared`]），
/// 2D 框架单元的守卫据此兼容旧模型；显式声明后守卫才严格按 `dim` 判定。
#[derive(Debug)]
pub struct Model {
    /// 每节点自由度个数（3D 实体为 3，2D 框架为 3，2D 桁架为 2，1D 杆为 1）
    pub ndf: usize,
    /// 几何空间维数（1/2/3），与 [`Model::ndf`] 独立。见类型文档。
    dim: usize,
    /// `dim` 是否由 [`Model::new_with_dim`] **显式声明**（`false` = 由
    /// [`Model::new`] 按 `min(ndf, 3)` 推导，保留旧行为）。
    dim_declared: bool,
    nodes: Vec<Node>,
    index: HashMap<u32, usize>,
    pub elements: Vec<Box<dyn Element>>,
    /// 用户指定的节点集中质量：`nodal_mass[node_position][comp]`
    nodal_mass: Vec<Vec<f64>>,
    /// `constraint[node_position][comp]`：`Some(v)` 表示该自由度被约束为 `v`
    /// （`v = 0` 即普通固定；非零即**指定位移**，用于沉降/温度/patch test）
    constraint: Vec<Vec<Option<f64>>>,
    /// **结点局部坐标轴**：`node_axes[pos] = Some(A)` 时，`A` 的三行分别是
    /// 局部 `x / y / z` 轴在**全局**坐标系中的方向（单位、正交、右手）；
    /// `None` = 该结点用全局坐标轴（缺省，既有模型逐位不变）。
    ///
    /// 语义与能力边界见 [`Model::set_node_axes`]。
    node_axes: Vec<Option<[[f64; 3]; 3]>>,
    /// `spring[node_position][comp]`：该自由度到地面（支座）的弹簧刚度
    /// （平动 N/m，转动 N·m/rad）；`0` = 无弹簧。同一自由度多次添加按**并联**累加。
    spring: Vec<Vec<f64>>,
    /// **线性多点约束**（MPC）：`u[slave] = Σ coef·u[master] + rhs`。
    ///
    /// 保存的是**用户原始输入**（主自由度可以还是另一条约束的从自由度）；
    /// 传递闭包 / 环检测 / 装配消元由 [`crate::mpc::build_reduction`] 完成。
    /// 请用 [`Model::add_mpc`] 添加（它做冲突与成环校验），不要直接 push。
    pub mpcs: Vec<MultiPointConstraint>,
}

impl Model {
    /// 新建模型，`ndf` 为每节点自由度个数（**旧兼容入口**）。
    ///
    /// 几何空间维数按 `dim = min(ndf, 3)` **推导**（[`Model::dim`]）：
    /// `ndf = 1/2/3/6` → `dim = 1/2/3/3`。这是改造前的默认语义，保证既有
    /// 模型数值逐位不变；`ndf = 3` 的"3D 桁架 / 2D 框架"歧义保持原样。
    ///
    /// 在 **2D 框架模型里加桁架支撑**时请改用
    /// [`Model::new_with_dim`]`(3, 2)` 显式声明平面几何，否则桁架按 3D 处理、
    /// 把自重落到 `θz` 上（详见 [`Model`] 类型文档）。
    ///
    /// `ndf = 0`（非法模型）仍可构造以兼容旧调用（任何单元都会因分量越界被
    /// 拒绝）；此时推导出的 `dim` 也是 0。
    pub fn new(ndf: usize) -> Self {
        Self {
            ndf,
            dim: ndf.min(3),
            dim_declared: false,
            nodes: Vec::new(),
            index: HashMap::new(),
            elements: Vec::new(),
            nodal_mass: Vec::new(),
            constraint: Vec::new(),
            spring: Vec::new(),
            node_axes: Vec::new(),
            mpcs: Vec::new(),
        }
    }

    /// 新建模型，并**显式声明**几何空间维数 `dim`。
    ///
    /// `dim` 表示结构几何所在的空间（1D / 2D / 3D），与 `ndf`（每节点自由度
    /// 个数）独立。它决定平动类单元（如
    /// [`crate::element::truss::Truss`]）使用哪些全局分量：
    /// 桁架取 `min(ndf, dim)` 个平动分量，即 `comps = 0..min(ndf, dim)`。
    ///
    /// # 校验（失败返回 `INVALID_MODEL`）
    ///
    /// * `dim ∈ {1, 2, 3}`；
    /// * `dim <= ndf`（1D 模型至少要有 1 个自由度）。
    ///
    /// # 典型用法
    ///
    /// ```
    /// # use fem_core::model::Model;
    /// // 2D 框架 (u, v, θz)：ndf = 3 但几何是 2D → 桁架只用 comps = [0,1]
    /// let m = Model::new_with_dim(3, 2).unwrap();
    /// assert_eq!((m.ndf, m.dim()), (3, 2));
    ///
    /// // 3D 桁架：(u, v, w)
    /// let m = Model::new_with_dim(3, 3).unwrap();
    /// assert_eq!((m.ndf, m.dim()), (3, 3));
    /// ```
    ///
    /// 非法组合示例：
    ///
    /// ```
    /// # use fem_core::model::Model;
    /// for (ndf, dim) in [(3, 0), (3, 4), (2, 3), (1, 2), (0, 1)] {
    ///     let e = Model::new_with_dim(ndf, dim).unwrap_err();
    ///     assert_eq!(e.code(), "INVALID_MODEL", "ndf={ndf}, dim={dim}");
    /// }
    /// ```
    pub fn new_with_dim(ndf: usize, dim: usize) -> Result<Self> {
        if !(1..=3).contains(&dim) {
            return Err(FemError::Invalid(format!(
                "模型几何空间维数 dim 必须为 1/2/3，实际为 {dim}。\
                 dim 是**几何维数**（1D 杆 / 2D 平面 / 3D 空间），不是每节点自由度个数 ndf；\
                 ndf = {ndf} 的模型请传 dim ∈ [1, min(ndf, 3)]"
            )));
        }
        if dim > ndf {
            return Err(FemError::Invalid(format!(
                "模型几何空间维数 dim = {dim} 大于每节点自由度个数 ndf = {ndf}：\
                 {dim}D 几何至少需要 {dim} 个自由度。请增大 ndf 或减小 dim"
            )));
        }
        Ok(Self {
            ndf,
            dim,
            dim_declared: true,
            nodes: Vec::new(),
            index: HashMap::new(),
            elements: Vec::new(),
            nodal_mass: Vec::new(),
            constraint: Vec::new(),
            spring: Vec::new(),
            node_axes: Vec::new(),
            mpcs: Vec::new(),
        })
    }

    /// 几何空间维数（1/2/3）：结构所在的几何空间，不是每节点自由度个数。
    ///
    /// 由 [`Model::new_with_dim`] 显式声明，或由 [`Model::new`] 按
    /// `min(ndf, 3)` 推导。平动单元（桁架等）应按 `min(ndf, dim)` 取分量。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `dim` 是否由 [`Model::new_with_dim`] **显式声明**。
    ///
    /// `false` 表示模型来自旧构造器 [`Model::new`]，`dim` 是按 `min(ndf, 3)`
    /// 推导的：`ndf = 3` 时无法区分 3D 桁架与 2D 框架，2D 框架单元的模型守卫
    /// 对这类旧模型保持兼容（仍接受），但桁架会按 3D 处理。
    pub fn dim_is_declared(&self) -> bool {
        self.dim_declared
    }

    /// 添加节点。节点号必须唯一。
    pub fn add_node(&mut self, id: u32, xyz: [f64; 3]) -> Result<()> {
        if self.index.contains_key(&id) {
            return Err(FemError::DuplicateNode(id));
        }
        self.index.insert(id, self.nodes.len());
        self.nodes.push(Node { id, xyz });
        self.nodal_mass.push(vec![0.0; self.ndf]);
        self.constraint.push(vec![None; self.ndf]);
        self.spring.push(vec![0.0; self.ndf]);
        self.node_axes.push(None);
        Ok(())
    }

    /// 节点号 → 内部位置。
    pub fn node_pos(&self, id: u32) -> Result<usize> {
        self.index
            .get(&id)
            .copied()
            .ok_or(FemError::UnknownNode(id))
    }

    /// 按内部位置取节点。
    pub fn node(&self, pos: usize) -> &Node {
        &self.nodes[pos]
    }

    // ======================================================================
    // 结点局部坐标轴（斜向约束 / 斜向弹簧 / 斜向结点荷载）
    // ======================================================================

    /// 设置结点的**局部坐标轴**：`axes` 的三行分别是局部 `x / y / z` 轴在
    /// **全局**坐标系中的方向余弦。
    ///
    /// ```text
    ///   axes[i] = 局部第 i 轴在全局中的单位方向向量
    ///   u_local = axes · u_global       （投影：全局 → 局部）
    ///   u_global = axesᵀ · u_local      （合成：局部 → 全局）
    /// ```
    ///
    /// # 语义（只影响**线性静力**）
    ///
    /// 设置后该结点的以下量都按**局部系**解释：
    ///
    /// * [`Model::set_constraint`] / [`Model::fix`] 的 `comp` 与 `value`
    ///   （`comp = 0/1/2` 分别是沿局部 `x/y/z` 方向）；
    /// * [`Model::add_spring`] 的 `comp` 与 `k`（弹簧沿局部方向连到地面）；
    /// * 装配时单元刚度块旋到局部系：`K_ab' = R_a·K_ab·R_bᵀ`。
    ///
    /// **结点集中荷载**（[`crate::analysis::Loads`]）仍按**全局**分量给出
    /// （既有契约不变），装配时转成局部 `f_local = R·f_global`；**反力**仍按
    /// **全局**分量输出。
    ///
    /// # 旋转块 `R`（按 `ndf` 与几何维数 `dim`）
    ///
    /// | 模型 | `R` |
    /// |------|-----|
    /// | `ndf = 2`（平面平动） | `axes` 左上 2×2 |
    /// | `ndf = 3` 且 `dim = 2`（2D 框架 `(u,v,θz)`） | `diag(2×2, 1)`：转角不随平动转 |
    /// | `ndf = 3` 且 `dim = 3`（3D 平动 / 桁架） | `axes` 3×3 |
    /// | `ndf = 6`（3D 框架 / 壳） | `blockdiag(axes, axes)`：平动与转动一起转 |
    ///
    /// 其它 `ndf`（1、4、5、7…）没有确定的旋转语义，显式报 `INVALID_MODEL`。
    ///
    /// ⚠️ `Model::new(3)` 推得 `dim = 3`（旧行为），因此按 **3D 平动**处理
    /// （与桁架 `comps = [0,1,2]` 一致）：旋转块是完整 3×3。2D 框架
    /// `(u, v, θz)` 请用 [`Model::new_with_dim`]`(3, 2)` 显式声明 2D 几何，
    /// 此时旋转块取 `diag(2×2, 1)`，`θz` 不随平移旋转（见上表）。
    ///
    /// # 校验（失败返回 `INVALID_MODEL`，消息含结点号与原因）
    ///
    /// * 9 个分量全部有限；
    /// * 三行都是单位向量（`|‖r_i‖ − 1| ≤ 1e-9`）；
    /// * 两两正交（`|r_i·r_j| ≤ 1e-9`）；
    /// * 右手系（`det ≈ +1`，`|det − 1| ≤ 1e-9`）；左手系（`det ≈ −1`）被拒绝。
    ///
    /// # 能力边界（**fail-closed**）
    ///
    /// 局部轴只在**线性静力**（[`crate::analysis::solve_linear`] 及其 LDLᵀ /
    /// 迭代 / 复用分解变体）里实现。模态、屈曲、瞬态、非线性、弧长法、施工
    /// 阶段、P-Δ、影响线在检测到任一结点有局部轴时**显式报
    /// `NOT_IMPLEMENTED`**，不会静默按全局轴算出错误结果。模型同时含 MPC 时
    /// 线性静力也拒绝（MPC 方程写在全局自由度上，与局部系装配的自由度基不一致）。
    ///
    /// `axes` 恰为单位矩阵时在装配层等价于"全局轴"（跳过旋转，数值逐位不变），
    /// 但 [`Model::has_node_axes`] 仍为 `true`，非静力路径仍会拒绝 —— 要恢复
    /// 全部分析能力请用 [`Model::clear_node_axes`]。
    ///
    /// # 示例
    ///
    /// ```
    /// # use fem_core::model::Model;
    /// let mut m = Model::new(2);
    /// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    /// // 局部 x 轴转到 45°（斜面的法向），y 轴为其切向
    /// let s = std::f64::consts::FRAC_1_SQRT_2;
    /// m.set_node_axes(1, [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]])
    ///     .unwrap();
    /// assert!(m.has_node_axes());
    /// assert_eq!(m.node_axes(0).unwrap()[0], [s, s, 0.0]);
    /// m.clear_node_axes(1).unwrap();
    /// assert!(!m.has_node_axes());
    /// ```
    pub fn set_node_axes(&mut self, node: u32, axes: [[f64; 3]; 3]) -> Result<()> {
        let pos = self.node_pos(node)?;
        if !matches!(self.ndf, 2 | 3 | 6) {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的局部坐标轴目前只支持 ndf = 2（平面平动）/ 3（3D 平动或 \
                 2D 框架）/ 6（3D 框架），当前模型 ndf = {}：该自由度配置无法表达\
                 一个可旋转的结点坐标系",
                self.ndf
            )));
        }
        validate_node_axes(node, &axes)?;
        self.node_axes[pos] = Some(axes);
        Ok(())
    }

    /// 清除结点的局部坐标轴（恢复全局坐标轴）。
    ///
    /// 结点从未设置过局部轴时也返回 `Ok(())`（幂等）；结点不存在报
    /// `UNKNOWN_NODE`。
    pub fn clear_node_axes(&mut self, node: u32) -> Result<()> {
        let pos = self.node_pos(node)?;
        self.node_axes[pos] = None;
        Ok(())
    }

    /// 按内部位置读取结点局部坐标轴（`None` = 全局；行 = 局部轴在全局中的方向）。
    pub fn node_axes(&self, pos: usize) -> Option<[[f64; 3]; 3]> {
        self.node_axes[pos]
    }

    /// 是否有**任何**结点设置了局部坐标轴。
    ///
    /// 非静力分析入口用它做 **fail-closed** 能力判断（见 [`Model::set_node_axes`]）。
    pub fn has_node_axes(&self) -> bool {
        self.node_axes.iter().any(|a| a.is_some())
    }

    /// 添加单元。
    pub fn add_element(&mut self, element: Box<dyn Element>) -> Result<()> {
        // 单元引用的节点必须存在
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        for id in &ids {
            if !self.index.contains_key(id) {
                return Err(FemError::UnknownNode(*id));
            }
        }
        // 单元使用的自由度分量必须在模型 ndf 范围内
        for &c in element.comps() {
            if c >= self.ndf {
                return Err(FemError::Dimension(format!(
                    "element {} uses component {c} but model ndf is {}",
                    element.id(),
                    self.ndf
                )));
            }
        }
        // 单元对模型 `ndf` / `dim` 的语义要求（例如 2D 框架必须 ndf == 3 且几何为 2D）。
        //
        // 上面的分量检查只保证"不越界"；2D 框架的 comps = [0,1,2] 是 (u,v,θz)，
        // 放进 ndf = 6 的模型时分量 2 是平动 w 而不是转角，不会越界却会静默算错。
        // 由单元自己声明这类要求（`Element::validate_model`），在这里早失败。
        // 传入 `&Model` 而非单个 `ndf`，让单元也能看到几何维数 `dim`。
        element.validate_model(self)?;
        self.elements.push(element);
        Ok(())
    }

    /// 为 Link 的**局部**固定自由度添加等价的全局 MPC 约束：
    /// `e_d · (u2 - u1) = 0`（对平动 `U1..U3` 和转动 `R1..R3` 分别做 Gauss-Jordan RREF
    /// 选主元，使任意倾角 / 竖向 / `beta != 0` / 自定义 `axes` 的 Link 都在局部轴上精确锁死，
    /// 且轴对齐时退化为单一项 `u2[p] = u1[p]`）。失败时回滚刚加入的单元与已加 MPC。
    fn add_link_local_fixed_mpcs(
        &mut self,
        nodes: [u32; 2],
        fixed: &[usize],
        frame: [[f64; 3]; 3],
    ) -> Result<()> {
        if fixed.is_empty() {
            return Ok(());
        }
        let mut added_slaves = Vec::new();
        for (offset, group_rows) in [
            (
                0usize,
                fixed
                    .iter()
                    .copied()
                    .filter(|&d| d < 3)
                    .map(|d| frame[d])
                    .collect::<Vec<_>>(),
            ),
            (
                3usize,
                fixed
                    .iter()
                    .copied()
                    .filter(|&d| (3..6).contains(&d))
                    .map(|d| frame[d - 3])
                    .collect::<Vec<_>>(),
            ),
        ] {
            if group_rows.is_empty() {
                continue;
            }
            let m = group_rows.len();
            let mut mat = group_rows;
            let mut pivot_cols = Vec::with_capacity(m);
            let mut used_cols = [false; 3];
            for row in 0..m {
                // 全主元选取（对当前及后续行与未使用列找最大幅值）
                let mut best_r = row;
                let mut best_c = 0usize;
                let mut best_val = -1.0f64;
                for (r_idx, r_vec) in mat.iter().enumerate().skip(row) {
                    for (c_idx, &v) in r_vec.iter().enumerate() {
                        if !used_cols[c_idx] && v.abs() > best_val {
                            best_val = v.abs();
                            best_r = r_idx;
                            best_c = c_idx;
                        }
                    }
                }
                mat.swap(row, best_r);
                let piv = mat[row][best_c];
                for val in &mut mat[row] {
                    *val /= piv;
                }
                for r_idx in 0..m {
                    if r_idx == row {
                        continue;
                    }
                    let factor = mat[r_idx][best_c];
                    if factor != 0.0 {
                        let pivot_row = mat[row];
                        for c_idx in 0..3 {
                            mat[r_idx][c_idx] -= factor * pivot_row[c_idx];
                        }
                    }
                }
                used_cols[best_c] = true;
                pivot_cols.push(best_c);
            }
            for (row, &p) in pivot_cols.iter().enumerate() {
                let mut terms = vec![(
                    DofRef {
                        node: nodes[0],
                        comp: offset + p,
                    },
                    1.0,
                )];
                for (q, &cq) in mat[row].iter().enumerate() {
                    if q == p {
                        continue;
                    }
                    if cq.abs() > 1e-14 {
                        terms.push((
                            DofRef {
                                node: nodes[0],
                                comp: offset + q,
                            },
                            cq,
                        ));
                        terms.push((
                            DofRef {
                                node: nodes[1],
                                comp: offset + q,
                            },
                            -cq,
                        ));
                    }
                }
                let slave_dof = self.dof_index(self.node_pos(nodes[1])?, offset + p);
                let r = self.add_mpc(
                    DofRef {
                        node: nodes[1],
                        comp: offset + p,
                    },
                    &terms,
                    0.0,
                );
                if let Err(e) = r {
                    self.elements.pop();
                    self.mpcs.retain(|m| !added_slaves.contains(&m.slave));
                    return Err(e);
                }
                added_slaves.push(slave_dof);
            }
        }
        Ok(())
    }

    /// 添加**扩展线性 Link**（[`crate::element::link_extended::LinkEx`]）。
    ///
    /// 除 [`Model::add_element`] 的校验外，`fixed[d] = true` 的**局部**方向通过
    /// **模型 MPC** 约束 `e_d · (u[node2] − u[node1]) = 0`（不是大刚度），并同时把该
    /// 局部方向的相对刚度清零。MPC 只在线性静力 / 施工阶段等支持 MPC 的路径可用；
    /// 模态 / 瞬态 / 非线性路径会因模型含 MPC 而显式 `NOT_IMPLEMENTED`。
    /// 若添加 MPC 失败（例如从自由度已被约束），本方法回滚刚加入的单元。
    pub fn add_link_ex(&mut self, link: crate::element::link_extended::LinkEx) -> Result<()> {
        link.validate()?;
        let fixed: Vec<usize> = link.fixed_dofs();
        let nodes = link.nodes;
        let p1 = self.node(self.node_pos(nodes[0])?).xyz;
        let p2 = self.node(self.node_pos(nodes[1])?).xyz;
        let frame = link.local_frame(p1, p2);
        self.add_element(Box::new(link))?;
        self.add_link_local_fixed_mpcs(nodes, &fixed, frame)
    }

    /// 添加**非线性 Link**（[`crate::element::link_nonlinear::NonlinearLink`]）。
    ///
    /// 与 [`Model::add_link_ex`] 相同：`fixed` 局部方向用模型 MPC 实现，失败时回滚。
    /// 非线性时程等不支持 MPC 的路径会显式拒绝。
    pub fn add_nonlinear_link(
        &mut self,
        link: crate::element::link_nonlinear::NonlinearLink,
    ) -> Result<()> {
        link.validate()?;
        let fixed: Vec<usize> = link.fixed_dofs();
        let nodes = link.nodes;
        let p1 = self.node(self.node_pos(nodes[0])?).xyz;
        let p2 = self.node(self.node_pos(nodes[1])?).xyz;
        let frame = link.local_frame(p1, p2);
        self.add_element(Box::new(link))?;
        self.add_link_local_fixed_mpcs(nodes, &fixed, frame)
    }

    /// 添加 **J2 弹塑性六面体** `hex8_j2`（P5.2b，小应变材料非线性）。
    ///
    /// ## 材料参数（单位见 [`crate::element::hex8_j2`] 模块文档）
    ///
    /// * `e` / `nu` —— 弹性模量 `E`（Pa）与泊松比；
    /// * `fy` —— **初始屈服应力**（Pa，von Mises，必须 > 0）；
    /// * `h` —— **等向硬化模量** `H`（Pa，`0` = 理想塑性；硬化比 `H/E`）；
    /// * 屈服面：`q ≤ fy + H·εp`（`q` = von Mises，`εp` = 等效塑性应变）。
    ///
    /// `density` 为 0（无质量）；需要自重/集中质量时用
    /// [`Model::add_hex8_j2_with_density`]。
    ///
    /// ## 分析路径
    ///
    /// 只接入**非线性静力**（`solveNonlinear` / `solveNonlinearIncremental`）与
    /// **弧长法**（`solveArcLength`）；线性静力 / 模态 / 屈曲 / P-Δ / 时程 /
    /// 施工阶段显式 `NOT_IMPLEMENTED`（见 [`Model::ensure_no_material_solid`]），
    /// 且**不能**与几何非线性实体 `hex8_tl` 混用（见
    /// [`Model::ensure_no_mixed_solid_nonlinearity`]）。
    ///
    /// ## 错误
    ///
    /// 材料参数非法（非有限 / `E ≤ 0` / `ν ∉ (−1, 0.5)` / `fy ≤ 0` / `H < 0`）→
    /// `INVALID_MODEL`；模型 `ndf` 不是 3 / 6 → `INVALID_MODEL`；结点不存在 →
    /// `UNKNOWN_NODE`（与 [`Model::add_element`] 同一套早期校验）。
    pub fn add_hex8_j2(
        &mut self,
        id: u32,
        nodes: [u32; 8],
        e: f64,
        nu: f64,
        fy: f64,
        h: f64,
    ) -> Result<()> {
        self.add_hex8_j2_with_density(id, nodes, e, nu, fy, h, 0.0)
    }

    /// 同 [`Model::add_hex8_j2`]，另给**质量密度** `density`（kg/m³，`0` = 无质量）。
    ///
    /// 密度只影响自重与集中质量，不影响刚度；模态路径对 `hex8_j2` 被显式拒绝，
    /// 因此当前它只服务于未来的动力扩展与结果口径的一致性。
    #[allow(clippy::too_many_arguments)]
    pub fn add_hex8_j2_with_density(
        &mut self,
        id: u32,
        nodes: [u32; 8],
        e: f64,
        nu: f64,
        fy: f64,
        h: f64,
        density: f64,
    ) -> Result<()> {
        crate::element::hex8_j2::Hex8J2::validate_params(e, nu, fy, h, density)?;
        self.add_element(Box::new(
            crate::element::hex8_j2::Hex8J2::new(id, nodes, e, nu, fy, h).with_density(density),
        ))
    }

    /// **P4.1/P4.2/P4.2b 入口门禁**：模型含纯板/纯膜（线性 `plate4`/`membrane4` /
    /// `plate3`/`membrane3`，或共旋 `*_corotational`）时，在**两条都不支持**
    /// 的路径上显式拒绝，并点名单元与替代方案。
    ///
    /// 返回 `NOT_IMPLEMENTED`（不是静默降级成 `shell4`，也不是到求解器才崩）。
    pub(crate) fn ensure_no_plate_or_membrane(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_plate_or_membrane() {
                let what = if el.is_corotational_plate_or_membrane() {
                    "共旋板/膜（P4.2）只接入**非线性静力（solveNonlinear / \
                     solveNonlinearIncremental）与弧长法（solveArcLength）**"
                } else {
                    "P4.1 的线性纯板/纯膜只支持**线性静力与模态**（P4.2 的倾斜面\
                     方向约束已支持任意平面朝向）"
                };
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持纯板/纯膜（单元 {}，plate4/membrane4 或 \
                     plate3/membrane3）：{what}。请改用 shell4（完整壳四边形）或 \
                     shell3（完整壳三角形），或把分析降为线性静力 / 模态",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P4.2 入口门禁（放行共旋版本）**：只拒绝**线性**纯板/纯膜。
    ///
    /// 非线性静力 / 弧长法用本门禁：共旋板/膜（`is_corotational_plate_or_membrane`）
    /// 在这两条路径上已接入（P4.2），线性纯板/纯膜仍显式拒绝。
    pub(crate) fn ensure_no_linear_plate_or_membrane(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_plate_or_membrane() && !el.is_corotational_plate_or_membrane() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持 plate4/membrane4 或 plate3/membrane3 的**线性**\
                     版本（单元 {}）：线性纯板/纯膜只支持线性静力与模态。几何非线性请\
                     改用共旋版本（plate4_corotational / membrane4_corotational / \
                     plate3_corotational / membrane3_corotational，已接入非线性静力与\
                     弧长法），或改用 shell4 / shell4_corotational / shell3",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P4.2 入口门禁**：拒绝**共旋**板/膜（`plate4_corotational` /
    /// `membrane4_corotational`）。
    ///
    /// 共旋版本只接入非线性静力与弧长法；模态没有预应力/切线刚度语义（用线性
    /// `plate4`/`membrane4` 做小变形模态），屈曲/P-Δ/时程/施工阶段同理。
    pub(crate) fn ensure_no_corotational_plate_or_membrane(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_corotational_plate_or_membrane() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持**共旋**板/膜单元（单元 {}）：P4.2/P4.2b 的共旋板/膜\
                     只接入非线性静力（solveNonlinear / solveNonlinearIncremental）与弧长法\
                     （solveArcLength）。小变形模态/屈曲/P-Δ/时程/施工阶段请改用线性 \
                     plate4 / membrane4 / plate3 / membrane3（模态）或 shell4 / \
                     shell4_corotational / shell3",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// 模型是否包含至少一个弹性悬链线索单元（`CatenaryCable`）。
    pub(crate) fn has_catenary_cable(&self) -> bool {
        self.elements.iter().any(|el| el.is_catenary_cable())
    }

    /// **P4-B 入口门禁**：张拉膜（`tension_membrane4`）只接入**非线性静力**。
    ///
    /// 只拉判据 / 预张力释放都是**状态相关**的：线性静力把它按 `u = 0` 线性化、
    /// 模态 / 屈曲 / P-Δ / 时程 / 施工阶段没有"张紧 ⇄ 松弛"状态量、弧长法本适配
    /// 层尚未接通张拉膜建模入口。任何一条路径静默按线弹性 / 固定松弛状态算，
    /// 都会得到"看起来完整、实际不追踪松弛"的结果，所以逐条显式拒绝。
    ///
    /// 张拉膜**不**算纯板/纯膜（`is_plate_or_membrane() == false`），因此本门禁
    /// 必须由各分析入口**显式调用**（见 `analysis::assemble`、`modal`、`buckling`、
    /// `pdelta`、`transient`、`staged`、`arclength`）。
    pub(crate) fn ensure_no_tension_membrane(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_tension_membrane() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持张拉膜单元 tension_membrane4（单元 {}）：张拉膜的\
                     \"张紧 ⇄ 松弛\"切换与预张力释放只在**几何非线性静力**（\
                     solveNonlinear / solveNonlinearIncremental）的 Newton 路径上追踪；\
                     线性 / 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 / 弧长法要么把它当不追踪\
                     松弛的线弹膜，要么根本没有只拉状态量。请把分析改成 nonlinear-static；\
                     需要线性小变形膜请改用 membrane4 / membrane4_corotational",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P5.1/P5.2 入口门禁**：模型含**线性**实体单元（`Hex8` / `Tet4`）时拒绝
    /// 非线性路径，并点名单元与替代方案。
    ///
    /// 线性实体没有几何刚度、没有共旋、没有安装构形，因此非线性静力 / 弧长法
    /// 一律显式 `NOT_IMPLEMENTED`（不静默按线性算）。**几何非线性请用
    /// `hex8_tl`**（P5.2 已接入非线性静力 / 弧长，见
    /// [`Model::ensure_no_geometric_solid`]）。
    ///
    /// 注意与 [`Model::ensure_no_plate_or_membrane`] 分开：两者消息文本各自
    /// 固定、互不影响；模型同时含板与实体时先报板（调用顺序决定）。
    pub(crate) fn ensure_no_solid(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_solid() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持线性实体单元 hex8/tet4（单元 {}）：P5.1 的实体只\
                     交付**线性静力与模态**，没有几何刚度 / 共旋 / 安装构形，也没有塑性\
                     状态机。几何非线性请改用 hex8_tl（P5.2，走 solveNonlinear / \
                     solveArcLength），材料非线性请改用 hex8_j2（P5.2b，走 solveNonlinear / \
                     solveArcLength），或把分析降为线性静力 solveStatic / 模态 solveModal",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P5.2 入口门禁**：`hex8_tl`（总 Lagrangian 几何非线性实体）在不支持它的
    /// 路径上显式拒绝（不静默按线性算）。
    ///
    /// P5.2 的 `hex8_tl` **只**接入：
    ///
    /// * 非线性静力（`solve_static_nonlinear` / `solve_static_nonlinear_from`）；
    /// * 弧长法（`solve_arc_length`）；
    /// * 线性静力（`solve_linear`：在零构形取切线）。
    ///
    /// 模态 / 屈曲 / P-Δ / 时程 / 施工阶段仍显式 `NOT_IMPLEMENTED`：
    /// 集中质量没有与 TL 一致性质量、屈曲/P-Δ 没有几何刚度 `K_g` 出口、
    /// 时程没有实体动力基准、施工阶段没有实体的安装构形 `u_act` 语义。
    pub(crate) fn ensure_no_geometric_solid(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_geometric_solid() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持几何非线性实体单元 hex8_tl（单元 {}）：P5.2 的 \
                     hex8_tl 只接入**非线性静力**（solveNonlinear / \
                     solveNonlinearIncremental）、**弧长法**（solveArcLength）与线性静力\
                     （solveStatic，零构形切线）。模态没有 TL 一致质量、屈曲/P-Δ 没有\
                     几何刚度 K_g 出口、时程与施工阶段没有实体的动力/安装构形语义",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P5.2b 入口门禁**：`hex8_j2`（J2 弹塑性实体，小应变材料非线性）在不支持
    /// 它的路径上显式拒绝（不静默按线弹性算）。
    ///
    /// P5.2b 的 `hex8_j2` **只**接入：
    ///
    /// * 非线性静力（`solve_static_nonlinear` / `solve_static_nonlinear_from`）；
    /// * 弧长法（`solve_arc_length`）。
    ///
    /// **线性静力也拒绝**：`solve_linear` 不调用 `set_trial` / `commit`，没有返回
    /// 映射与每步 commit/rollback 的塑性状态机 —— 屈服后把材料当线弹性是静默错误。
    /// 模态 / 屈曲 / P-Δ / 时程 / 施工阶段同理（没有塑性/预应力语义、没有实体
    /// 安装构形）。响应谱：内核当前**没有**这条分析路径（无需门禁）。
    pub(crate) fn ensure_no_material_solid(&self, analysis: &str) -> Result<()> {
        for el in &self.elements {
            if el.is_material_solid() {
                return Err(crate::error::FemError::NotImplementedOwned(format!(
                    "{analysis} 不支持材料非线性实体单元 hex8_j2（单元 {}）：P5.2b 的 \
                     hex8_j2 只接入**非线性静力**（solveNonlinear / \
                     solveNonlinearIncremental）与**弧长法**（solveArcLength）—— 它需要 \
                     Newton 迭代与每步 commit / rollback 的塑性状态机，线性静力/模态/\
                     屈曲/P-Δ/时程/施工阶段没有这条状态机（屈服后按线弹性算会静默错误）。\
                     小变形线弹性请改用 hex8（P5.1），几何非线性请改用 hex8_tl（P5.2），\
                     或把分析降为 solveNonlinear / solveArcLength",
                    el.id()
                )));
            }
        }
        Ok(())
    }

    /// **P5.2b 混用门禁**：同一模型同时出现**几何**非线性实体 `hex8_tl` 与
    /// **材料**非线性实体 `hex8_j2` 时显式拒绝。
    ///
    /// 本期只交付材料非线性（小应变 J2）；几何+材料耦合（有限变形弹塑性、
    /// 客观应力率、`F` 的 push-forward）未实现，把两者放进同一个模型里会让
    /// Newton 的切线/内力来自两套不同的运动学假设，结果不可解释。
    pub(crate) fn ensure_no_mixed_solid_nonlinearity(&self, analysis: &str) -> Result<()> {
        let geo = self.elements.iter().find(|e| e.is_geometric_solid());
        let mat = self.elements.iter().find(|e| e.is_material_solid());
        if let (Some(g), Some(m)) = (geo, mat) {
            return Err(crate::error::FemError::NotImplementedOwned(format!(
                "{analysis} 不支持同一模型同时使用**几何**非线性实体 hex8_tl（单元 {}）\
                 与**材料**非线性实体 hex8_j2（单元 {}）：P5.2b 只交付小应变材料非线性，\
                 几何+材料耦合（大变形弹塑性：Green 应变 + 客观应力率 + push-forward）\
                 未实现，两套运动学假设混在一个 Newton 里结果不可解释。请拆成两个工况\
                 （几何非线性用 hex8_tl，材料非线性用 hex8_j2），或等耦合单元（见 \
                 docs/solid-elements.md §9）",
                g.id(),
                m.id()
            )));
        }
        Ok(())
    }

    /// `ensure_no_solid` + [`Model::ensure_no_geometric_solid`] +
    /// [`Model::ensure_no_material_solid`] 的组合门禁
    /// （屈曲 / P-Δ / 时程 / 施工阶段：任何实体都不支持）。
    pub(crate) fn ensure_no_any_solid(&self, analysis: &str) -> Result<()> {
        self.ensure_no_solid(analysis)?;
        self.ensure_no_geometric_solid(analysis)?;
        self.ensure_no_material_solid(analysis)
    }

    /// 设置指定单元的**局部线性分布荷载**（两端集度 `q1 → q2`）。
    ///
    /// 建模层用它实现"先添加单元、再设荷载"（如 wasm 的 `setFrameLoad`），
    /// 避免把梯形荷载堆进 `addFrame*` 的位置参数。语义见
    /// [`Element::set_local_distributed_load`]：`comp` 为局部平动方向
    /// （框架 `1 = y`、`2 = z`；2D 只有 `1`），`q1` 在节点 1（`s = 0`）、
    /// `q2` 在节点 2（`s = L`），沿该局部正向。
    ///
    /// 单元不存在 → `UNKNOWN_ELEMENT`；单元类型不支持 → `NOT_IMPLEMENTED`；
    /// 方向/集度非法 → `INVALID_MODEL`（不静默忽略）。
    pub fn set_element_local_distributed_load(
        &mut self,
        id: u32,
        comp: usize,
        q1: f64,
        q2: f64,
    ) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_local_distributed_load(comp, q1, q2)
    }

    /// 设置指定单元的**温度荷载状态**：均匀升温 `dt_uniform`、温度梯度
    /// `dt_gradient` 与线膨胀系数 `alpha`（P5.1/P5.2 的模型级入口）。
    ///
    /// 与 wasm 的 `setElementTemperature` 同一套语义：先设 `α` 再设温度，
    /// 单元按自身能力校验（`Frame2D`/`Frame3D`/`Shell4` 支持梯度；实体
    /// `Hex8`/`Tet4` 只支持均匀升温，非零梯度 → `INVALID_MODEL`；不支持的单元
    /// → `NOT_IMPLEMENTED`）。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`。
    pub fn set_element_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_thermal_expansion(alpha)?;
        el.set_temperature(dt_uniform, dt_gradient)
    }

    /// 设置指定单元的**面内（膜）初始应变** `(εx0, εy0, γxy0)`（单元局部坐标，
    /// 无量纲；`γxy0` 为工程剪应变）。
    ///
    /// 语义见 [`Element::set_initial_strain_2d`]：`ε0` 是无应力应变，等效节点
    /// 荷载为 `∫ Bmᵀ·Dm·ε0 dA`，与温度荷载同一套积分/局部→全局变换，两者
    /// **独立累加**；框架/桁架的标量初应变仍用对应 builder / wasm
    /// `setElementInitialStrain`。
    ///
    /// 支持 `Shell4` / `Shell3` / `Membrane4` / `Membrane3`；纯弯 `Plate4` /
    /// `Plate3` 没有膜自由度 → 带原因的 `INVALID_MODEL`；其它单元 →
    /// `NOT_IMPLEMENTED`。错误：单元不存在 → `UNKNOWN_ELEMENT`。
    pub fn set_element_initial_strain_2d(
        &mut self,
        id: u32,
        ex: f64,
        ey: f64,
        gxy: f64,
    ) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_initial_strain_2d(ex, ey, gxy)
    }

    /// 设置指定单元的**结点温度场**（面内非均匀温度，P4.2 能力边界入口）。
    ///
    /// 内核的温度荷载只有**单元级**两个标量（沿板厚均匀升温 `Δt` 与沿板厚梯度
    /// `ΔT_g`，面内常数）。面内非均匀温度需要结点温度场/热单元/热-力耦合，
    /// 当前未实现 —— 本方法**总是**返回 `NOT_IMPLEMENTED`（见
    /// [`crate::element::Element::set_nodal_temperature`]），**不静默忽略**：
    /// 建模层可据此把"面内非均匀温度"显式判为不支持，而不是悄悄退化成均匀升温。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；其余 → `NOT_IMPLEMENTED`。
    pub fn set_element_nodal_temperature(&mut self, id: u32, temps: &[f64]) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_nodal_temperature(temps)
    }

    /// 设置指定**实体单元**的面压力（`face` 从 1 开始，正沿该面外法向）。
    ///
    /// 语义见 [`Element::set_face_pressure`]；重复调用**覆盖**该面。
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；面号越界 / 非有限 `q` →
    /// `INVALID_MODEL`；单元不支持面压力 → `NOT_IMPLEMENTED`。
    pub fn set_element_face_pressure(&mut self, id: u32, face: usize, q: f64) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_face_pressure(face, q)
    }

    /// 设置指定**壳/板单元**的法向均布压力 `q`（力/面积，正沿单元局部 `+n`）。
    ///
    /// 语义见 [`Element::set_pressure`]：与构造时传 `pressure` 逐位一致，重复
    /// 调用**覆盖**。纯膜（`Membrane3`/`Membrane4` 等）、实体、框架等不支持的类型
    /// 显式返回错误；非有限值 → `INVALID_MODEL`。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；不支持 → `NOT_IMPLEMENTED` 或
    /// `INVALID_MODEL`（纯膜没有横向刚度）。
    pub fn set_element_pressure(&mut self, id: u32, pressure: f64) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.set_pressure(pressure)
    }

    /// 清除指定单元的**全部荷载状态**（见 [`Element::clear_loads`]）。
    ///
    /// 与批量清除同一协议：先 [`Element::precheck_clear_loads`] 预检，再调用
    /// [`Element::clear_loads`]；预检失败时**不修改**该单元（不留半状态）。
    ///
    /// 保留结构/材料属性；单元不存在 → `UNKNOWN_ELEMENT`。
    pub fn clear_element_loads(&mut self, id: u32) -> Result<()> {
        let el = self
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or(FemError::UnknownElement(id))?;
        el.precheck_clear_loads()?;
        el.clear_loads()
    }

    /// 清除**所有单元**的荷载状态（节点荷载由建模层/装配层另行清空）。
    ///
    /// **这不是 `reset_state`**：不清求解历史/内变量，也不清自重（
    /// [`crate::analysis::solve_linear_with`] 的 `gravity` 参数仍会按密度产生
    /// 自重）、不清 `last_displacements`、塑性/损伤状态、施工阶段状态或悬链线
    /// 的 `committed_a`/`trial_a`/`staged_born`/安装原长。需要重置这些请用
    /// [`Model::reset_state`] / 阶段入口。
    ///
    /// 先在**不修改任何单元**的前提下用 [`Element::precheck_clear_loads`] 预检
    /// 全部单元；只有全部通过才逐个调用 [`Element::clear_loads`]。因此任一单元
    /// 拒绝清除时，本方法返回错误且**没有任何单元被改动**（不留半状态）。
    ///
    /// 默认 `clear_loads` / `precheck_clear_loads` 都是 fail-closed（`NOT_IMPLEMENTED`），
    /// 因此漏实现预检的单元也会在修改任何状态前被拒绝；当前内置单元均显式
    /// 覆盖并声明为 total。
    pub fn clear_all_element_loads(&mut self) -> Result<()> {
        for el in &self.elements {
            el.precheck_clear_loads()?;
        }
        for el in &mut self.elements {
            el.clear_loads()?;
        }
        Ok(())
    }

    /// 施加位移约束（约束值为 0）。`comps` 为该节点要约束的自由度分量。
    ///
    /// 等价于对每个分量调用 [`Model::set_constraint`]`(node, c, 0.0)`。
    ///
    /// 结点设了局部坐标轴（[`Model::set_node_axes`]）时，`comps` 按该结点
    /// **局部系**解释：`comp = 0/1/2` 分别是沿局部 `x/y/z` 方向，斜向支座就用
    /// 这一条表达（例如 45° 斜面滚动支座 = 约束局部 `x'`）。
    pub fn fix(&mut self, node: u32, comps: &[usize]) -> Result<()> {
        for &c in comps {
            self.set_constraint(node, c, 0.0)?;
        }
        Ok(())
    }

    /// 施加**指定位移**（非零约束值），用于支座沉降、温度变形与 patch test。
    ///
    /// 语义：该自由度的位移被**强约束**为 `value`（沿该分量的**全局正方向**；
    /// 竖向沉降若定义"向下为正"，调用方需自行取负号 —— 例如全局 Z 向上时
    /// 沉降 `δ > 0`（向下）应传 `-δ`）。
    ///
    /// 结点设了局部坐标轴时（[`Model::set_node_axes`]），`comp` 与 `value` 都按
    /// 该结点**局部系**解释（`value` 是沿局部方向的分量）。求解结果
    /// `LinearResult::displacements` 仍按**全局**分量输出。
    ///
    /// `value = 0` 与 [`Model::fix`] 完全等价（`fix` 就是它的 `value = 0` 特例）。
    /// 同一自由度重复调用**覆盖**旧值（不是叠加）。
    ///
    /// 与弹簧的冲突：同一自由度上不允许同时有约束和弹簧（物理上矛盾），
    /// 这里会显式报 `INVALID_MODEL`。
    ///
    /// 与 MPC 的冲突：同一自由度不允许既是**指定位移**又是**MPC 从自由度**
    /// （从自由度已被消元，再钉一个值就过约束），同样报 `INVALID_MODEL`；
    /// 反方向（先约束后 `add_mpc`）由 [`Model::add_mpc`] 拦住。
    pub fn set_constraint(&mut self, node: u32, comp: usize, value: f64) -> Result<()> {
        let pos = self.node_pos(node)?;
        if comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "component {comp} exceeds ndf {}",
                self.ndf
            )));
        }
        if !value.is_finite() {
            return Err(FemError::Invalid(format!(
                "节点 {node} 分量 {comp} 的指定位移不是有限值：{value}"
            )));
        }
        let d = self.dof_index(pos, comp);
        if self.mpcs.iter().any(|c| c.slave == d) {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的分量 {comp} 是某条 MPC 的从自由度（已被消元），\
                 不能再指定位移：请改为约束主自由度或去掉该 MPC"
            )));
        }
        let k = self.spring[pos][comp];
        if k != 0.0 {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的自由度 {comp} 同时有弹簧支座（k = {k:.6e}）与位移约束 \
                 （{value:.6e}）：约束自由度上加弹簧在物理上矛盾，请二选一"
            )));
        }
        self.constraint[pos][comp] = Some(value);
        Ok(())
    }

    /// 旧名，等价于 [`Model::set_constraint`]（保留以兼容既有测试/调用）。
    pub fn prescribe(&mut self, node: u32, comp: usize, value: f64) -> Result<()> {
        self.set_constraint(node, comp, value)
    }

    /// 节点位置与分量的约束标记。
    pub fn is_fixed(&self, node_pos: usize, comp: usize) -> bool {
        self.constraint[node_pos][comp].is_some()
    }

    /// 约束值（`None` = 自由）。
    pub fn constraint_value(&self, node_pos: usize, comp: usize) -> Option<f64> {
        self.constraint[node_pos][comp]
    }

    /// 添加**弹簧支座**：把节点 `node` 的分量 `comp` 通过刚度为 `k` 的弹簧连到地面。
    ///
    /// ## 单位与语义
    ///
    /// * `comp = 0/1/2`（平动）：`k` 单位 **N/m**；
    /// * `comp = 3/4/5`（转动）：`k` 单位 **N·m/rad**；
    /// * `k = 0`：**不连接**（不是无穷大刚度），调用无副作用 —— 便于 bio 侧把
    ///   6 个分量的刚度向量原样循环传入；
    /// * 同一自由度多次调用按**并联**累加（`k_total = Σk`）。
    ///
    /// 弹簧只增加刚度（装配时加到该自由度的对角），**不影响质量**；
    /// 它也不是单元，不产生 `f_int` —— 见 `LinearResult::reactions` /
    /// `LinearResult::spring_forces` 的符号说明。
    ///
    /// 结点设了局部坐标轴时（[`Model::set_node_axes`]），`comp` 与 `k` 按该结点
    /// **局部系**解释：弹簧沿该局部方向连到地面（装配时加在局部系方程组的对角，
    /// 等价于全局刚度 `K_s = Rᵀ·diag(k)·R`）。
    ///
    /// 与 **MPC** 的关系：允许同一自由度既挂弹簧又是 MPC 从自由度。消元时
    /// 弹簧刚度随该自由度一起被凝聚到主自由度（`TᵀKT` 里本来就有这一项），
    /// 弹簧力仍按**从自由度的实际位移** `k·u_slave` 给出
    /// （见 [`crate::mpc`] 文档 §3.3）。
    ///
    /// ⚠️ **兼容范围**：弹簧参与 `analysis::assemble` 的全部路径（静力/自重/
    /// 模态/时程/屈曲）。`nonlinear::solve_static_nonlinear` 的 Newton 装配
    /// 只遍历单元，**不包含**节点弹簧（当前版本）；在含弹簧的模型上调用非线性
    /// 静力会**静默忽略**弹簧，请改用线性路径或把弹簧显式建模为 `Link` 单元。
    ///
    /// ## 冲突
    ///
    /// * `k < 0`、非有限值 → `INVALID_MODEL`；
    /// * 该自由度已被约束（`fix` / `set_constraint`）→ `INVALID_MODEL`
    ///   （约束了还加弹簧没有意义；反方向在 `set_constraint` 里同样拒绝）。
    pub fn add_spring(&mut self, node: u32, comp: usize, k: f64) -> Result<()> {
        let pos = self.node_pos(node)?;
        if comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "component {comp} exceeds ndf {}",
                self.ndf
            )));
        }
        if !k.is_finite() || k < 0.0 {
            return Err(FemError::Invalid(format!(
                "节点 {node} 分量 {comp} 的弹簧刚度必须为有限非负值（N/m 或 N·m/rad），实际 {k}"
            )));
        }
        if k == 0.0 {
            // 0 = 不连接：无操作（生物侧 6 分量向量里 0 很常见）
            return Ok(());
        }
        if let Some(v) = self.constraint[pos][comp] {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的自由度 {comp} 已被约束为 {v:.6e}，不能再加弹簧支座：\
                 约束了还加弹簧在物理上矛盾，请二选一"
            )));
        }
        self.spring[pos][comp] += k;
        Ok(())
    }

    /// 节点位置与分量的弹簧刚度（`0` = 无弹簧）。
    pub fn spring_stiffness(&self, node_pos: usize, comp: usize) -> f64 {
        self.spring[node_pos][comp]
    }

    /// 节点位置与分量是否有弹簧支座。
    pub fn has_spring(&self, node_pos: usize, comp: usize) -> bool {
        self.spring[node_pos][comp] != 0.0
    }

    /// 添加**节点集中质量**（与单元自重生成的质量叠加）。
    pub fn add_nodal_mass(&mut self, node: u32, comp: usize, mass: f64) -> Result<()> {
        let pos = self.node_pos(node)?;
        if comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "component {comp} exceeds ndf {}",
                self.ndf
            )));
        }
        self.nodal_mass[pos][comp] += mass;
        Ok(())
    }

    /// **重置所有单元的内变量**（塑性应变等）到初始状态。
    ///
    /// 有状态单元（弹塑性）会记忆内变量；在同一模型上连续求解多次时，
    /// 第二次会从上一次的状态继续。要独立分析请先调用本方法。
    pub fn reset_state(&self) {
        for el in &self.elements {
            el.reset();
        }
    }

    /// 是否使用 **v0.3.8 逐位兼容数值路径**（旧单元、无 0.4.0 Link 套件单元）。
    ///
    /// 0.3.9/0.3.10 的装配/排序/LDLT 性能重构改变了旧模型的末位浮点结果；
    /// 为满足旧模型逐位不变，旧模型在关键路径上继续使用 v0.3.8 算法。
    /// 含 `LinkEx` / `NonlinearLink` 的新模型走优化后的新路径。
    pub fn uses_legacy_numerics(&self) -> bool {
        !self.elements.iter().any(|el| el.is_link_suite_element())
    }

    /// 节点集中质量。
    pub fn nodal_mass(&self, node_pos: usize, comp: usize) -> f64 {
        self.nodal_mass[node_pos][comp]
    }

    /// 总自由度数。
    pub fn n_dofs(&self) -> usize {
        self.nodes.len() * self.ndf
    }

    /// 节点数。
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// 全局自由度索引（内部位置 + 分量 → 索引）。
    pub fn dof_index(&self, node_pos: usize, comp: usize) -> usize {
        node_pos * self.ndf + comp
    }

    /// 单元用到的全局自由度索引序列。
    pub fn element_dof_indices(&self, element: &dyn Element) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        let mut out = Vec::with_capacity(ids.len() * element.comps().len());
        for id in ids {
            let pos = self.node_pos(id)?;
            for &c in element.comps() {
                out.push(self.dof_index(pos, c));
            }
        }
        Ok(out)
    }

    /// 单元涉及的节点坐标（按单元节点顺序）。
    pub fn element_coords(&self, element: &dyn Element) -> Result<Vec<[f64; 3]>> {
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let pos = self.node_pos(id)?;
            out.push(self.nodes[pos].xyz);
        }
        Ok(out)
    }

    /// 统计每个节点自由度的**使用次数**与**被释放次数**（内部工具）。
    #[allow(clippy::type_complexity)]
    fn release_stats(&self) -> Result<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
        let mut users = vec![vec![0usize; self.ndf]; self.n_nodes()];
        let mut releasers = vec![vec![0usize; self.ndf]; self.n_nodes()];

        for element in &self.elements {
            let mut ids = Vec::new();
            element.node_ids(&mut ids);
            let coords = self.element_coords(element.as_ref())?;
            let released = element.released_global_dofs(&coords)?;
            let comps = element.comps();
            if released.len() != ids.len() * comps.len() {
                return Err(FemError::Dimension(format!(
                    "element {} returned {} release flags, expected {}",
                    element.id(),
                    released.len(),
                    ids.len() * comps.len()
                )));
            }
            let mut k = 0usize;
            for id in &ids {
                let pos = self.node_pos(*id)?;
                for (ci, &c) in comps.iter().enumerate() {
                    users[pos][c] += 1;
                    if released[k + ci] {
                        releasers[pos][c] += 1;
                    }
                }
                k += comps.len();
            }
        }
        Ok((users, releasers))
    }

    /// 分析每个节点自由度的状态（是否被端部释放、是否无人使用、是否混合释放）。
    ///
    /// 状态语义见 [`DofState`]：**`Conflict`（部分释放）是合法的铰接节点**，
    /// 不再报错；`Released`（全部释放）无支座时由
    /// [`Model::check_release_mechanisms`] 做机构判定。
    pub fn dof_states(&self) -> Result<Vec<Vec<DofState>>> {
        let (users, releasers) = self.release_stats()?;
        let mut states = vec![vec![DofState::Active; self.ndf]; self.n_nodes()];
        for pos in 0..self.n_nodes() {
            for c in 0..self.ndf {
                states[pos][c] = if users[pos][c] == 0 {
                    DofState::Unused
                } else if releasers[pos][c] == users[pos][c] {
                    DofState::Released
                } else if releasers[pos][c] > 0 {
                    DofState::Conflict
                } else {
                    DofState::Active
                };
            }
        }
        Ok(states)
    }

    /// 自由度分量的**可读名**（全局分量口径）：`ux/uy/uz/rx/ry/rz`。
    ///
    /// 映射按 [`Model::ndf`] 与 [`Model::dim`]：
    ///
    /// * `ndf >= 6` → `0..2` 平动、`3..5` 转动；
    /// * `ndf == 3 && dim == 2` → 2D 框架 `(ux, uy, rz)`；
    /// * `ndf == 3 && dim == 3` → 3D 桁架 `(ux, uy, uz)`；
    /// * `ndf == 2 / 1` → `(ux, uy) / u`。
    ///
    /// 未知分量返回 `"dof"`（错误消息里同时给出分量号，不会丢信息）。
    pub fn dof_name(&self, comp: usize) -> &'static str {
        if self.ndf >= 6 {
            return match comp {
                0 => "ux",
                1 => "uy",
                2 => "uz",
                3 => "rx",
                4 => "ry",
                5 => "rz",
                _ => "dof",
            };
        }
        match (self.ndf, self.dim, comp) {
            (1, _, 0) => "u",
            (2, _, 0) => "ux",
            (2, _, 1) => "uy",
            (3, _, 0) => "ux",
            (3, _, 1) => "uy",
            (3, 2, 2) => "rz",
            // `Model::new(3)` 的 dim 是推导值（未声明）：分量 2 可能是 θz 或 uz
            (3, 3, 2) if !self.dim_is_declared() => "rz/uz",
            (3, _, 2) => "uz",
            _ => "dof",
        }
    }

    /// 该自由度分量是否为**转动**（`rx/ry/rz`）。
    ///
    /// 转动/平动的区分用于机构判定：[`DofState::Released`] 的转动分量是铰接
    /// 语义（两根构件各有独立端部转角），平动分量则可能让节点自由漂移。
    pub fn comp_is_rotational(&self, comp: usize) -> bool {
        if self.ndf >= 6 {
            (3..6).contains(&comp)
        } else {
            // `ndf == 3` 的分量 2 在 2D 框架里是 θz（释放它 = 铰接），在 3D
            // 桁架里是 uz（桁架没有端部释放）。因此这里按"可能是转动"处理：
            // 否则 `Model::new(3)` 的 2D 框架在节点两侧都铰接时会被误判机构。
            self.ndf == 3 && comp == 2
        }
    }

    /// 某节点分量上所有相邻单元（按 `Model::elements` 顺序）的编号。
    ///
    /// `pub(crate)`：机构诊断（[`crate::analysis`] 的近奇异 / 零能模式检查）
    /// 需要在错误消息里列出"节点 / 自由度 / 相邻单元"，与本方法同一口径。
    pub(crate) fn adjacent_element_ids(&self, pos: usize, comp: usize) -> Vec<u32> {
        let node_id = self.nodes[pos].id;
        let mut out = Vec::new();
        for el in &self.elements {
            let mut ids = Vec::new();
            el.node_ids(&mut ids);
            if ids.contains(&node_id) && el.comps().contains(&comp) {
                out.push(el.id());
            }
        }
        out
    }

    /// **全局机构检查**：某节点自由度被**全部**相邻单元端部释放、且没有支座
    /// 约束/弹簧时，它在结构里没有任何刚度来源 —— 若它是平动分量且节点上有
    /// ≥2 个相邻单元都释放了它，节点沿该方向可自由漂移，**结构成为机构**。
    ///
    /// 返回 `INVALID_MODEL`，消息给出节点号、分量名、相邻单元编号与处理建议；
    /// 在装配/检查阶段就报错，**不会**留给线性求解器报"矩阵奇异"。
    ///
    /// ## 判定细节（为什么不是"所有 Released 都报错"）
    ///
    /// * **转动分量**（`rx/ry/rz`）：`Released` 就是**铰接**语义 —— 两根构件
    ///   在节点处各有独立的端部转角（单元内部已凝聚），节点转角不是物理自由度。
    ///   例如"两端铰接的简支梁、支座只约束平动"是合法模型，不能报机构。
    /// * **单构件自由端**：只连一根构件的节点上释放某平动分量，等于该端本来
    ///   就不传这个方向的力（自由端端力恒为 0 是自然的），释放是 no-op，不报错。
    /// * **有支座/弹簧**：位移按约束（0）/弹簧平衡，构件释放端内力仍为 0 —— 合法。
    ///
    /// 真正会导致求解器报奇异矩阵的其它情形（例如第 2 个平动分量也被释放、
    /// 整体刚体平移）仍由各求解入口的奇异性检查兜底。
    ///
    /// ⚠️ 本检查只覆盖"**单个自由度**没有任何刚度来源"。跨自由度的整体零能
    /// 机构（典型：内部铰两侧都释放弯曲 + 两端支座转角自由 ⇒ 三铰共线）不在
    /// 本检查范围内，由线性静力求解前的**对角缩放条件数探测**兜底并报
    /// `INVALID_MODEL`（见 `analysis::check_mechanism_probe`）。
    pub fn check_release_mechanisms(&self) -> Result<()> {
        let (users, releasers) = self.release_stats()?;
        for pos in 0..self.n_nodes() {
            for c in 0..self.ndf {
                if users[pos][c] == 0 || releasers[pos][c] != users[pos][c] {
                    continue; // 不是"全部相邻单元都释放"
                }
                if self.constraint[pos][c].is_some() || self.has_spring(pos, c) {
                    continue; // 有支座/弹簧：位移按约束/弹簧
                }
                // MPC 涉及的自由度由约束方程消元/回代（见 `mpc` 模块），不按
                // "没有单元刚度"判机构；MPC 落在 Released 自由度上"允许但无意义"。
                let d = self.dof_index(pos, c);
                if self.mpcs.iter().any(|m| m.dofs().any(|x| x == d)) {
                    continue;
                }
                if self.comp_is_rotational(c) {
                    continue; // 铰接语义：节点转角不是物理自由度
                }
                if users[pos][c] < 2 {
                    continue; // 单构件自由端：释放是 no-op
                }
                let adjacent = self.adjacent_element_ids(pos, c);
                let list = adjacent
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(FemError::Invalid(format!(
                    "节点 {} 的自由度 {c}（{}）被全部相邻单元（{}）端部释放，且该节点没有\
                     支座约束或弹簧：该自由度的结构刚度为零，节点沿该方向可自由漂移 ⇒ 机构。\
                     请为节点 {} 加支座/弹簧，或不要释放该分量（只释放一端），\
                     或改用桁架单元 / 把铰接处拆成两个节点",
                    self.nodes[pos].id,
                    self.dof_name(c),
                    list,
                    self.nodes[pos].id
                )));
            }
        }
        Ok(())
    }

    /// 兼容入口：**旧版**校验"同一节点被部分单元释放、部分未释放"并报错；
    /// 现在这种**混合释放是合法的铰接节点**，本方法改为执行
    /// [`Model::check_release_mechanisms`]（全局机构检查）。
    ///
    /// 保留旧名是为了不破坏外部调用；新代码请直接用
    /// [`Model::check_release_mechanisms`]。
    pub fn check_release_consistency(&self) -> Result<()> {
        self.check_release_mechanisms()
    }

    /// 供**尚不支持混合释放**的分析路径复用：存在 [`DofState::Conflict`]
    /// （同一节点部分单元释放、部分未释放）时显式拒绝，并给出路径名。
    ///
    /// 线性静力 / 屈曲支持混合释放（梁端铰接 + 柱刚接；屈曲的几何刚度已按
    /// 与弹性刚度一致的释放变换凝聚）；非线性静力 / 弧长法 / 施工阶段 /
    /// P-Δ 的自由度分类尚未放开混合释放，因此 fail-closed：不静默按错误刚度算。
    pub fn reject_mixed_release(&self, analysis: &str) -> Result<()> {
        let states = self.dof_states()?;
        for (pos, row) in states.iter().enumerate() {
            for (c, st) in row.iter().enumerate() {
                if *st == DofState::Conflict {
                    return Err(FemError::Invalid(format!(
                        "{analysis}：节点 {} 的自由度 {c}（{}）被部分相邻单元端部释放、\
                         部分未释放（混合释放）。线性静力支持这种铰接节点（梁端铰接 + \
                         柱刚接），但{analysis}的自由度分类/几何刚度尚未对混合释放做一致\
                         处理，会漏掉或错误分配该自由度的单元刚度。请把该节点拆分为两个\
                         节点（铰接处必须分节点），或改用线性静力分析",
                        self.nodes[pos].id,
                        self.dof_name(c)
                    )));
                }
            }
        }
        Ok(())
    }
}

/// 结点局部坐标轴的**数值校验**（[`Model::set_node_axes`] 的唯一入口）。
///
/// 容差统一取 `1e-9`（单位、正交、右手同口径）：
///
/// * 任一分量非有限 → `INVALID_MODEL`（先查，避免 NaN 传染到模长/行列式）；
/// * 某行模长偏离 1 超过 `1e-9` → `INVALID_MODEL`（缩放/未归一化方向）；
/// * 两行点积的绝对值超过 `1e-9` → `INVALID_MODEL`（非正交，会扭曲刚度）；
/// * 行列式（混合积 `r0·(r1×r2)`）偏离 `+1` 超过 `1e-9`：`≈ −1` 说明是
///   **左手系**（镜像），其余说明三行不构成右手单位正交基。
fn validate_node_axes(node: u32, axes: &[[f64; 3]; 3]) -> Result<()> {
    const TOL: f64 = 1e-9;
    const AXIS: [&str; 3] = ["x", "y", "z"];
    for (i, row) in axes.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(FemError::Invalid(format!(
                    "节点 {node} 的局部坐标轴第 {i} 行（局部 {}）第 {j} 个分量不是有限值：{v}",
                    AXIS[i]
                )));
            }
        }
    }
    for (i, row) in axes.iter().enumerate() {
        let n = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
        if (n - 1.0).abs() > TOL {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的局部坐标轴第 {i} 行（局部 {}）不是单位向量：\
                 模 = {n:.12e}，应为 1（容差 {TOL:.0e}）。请传方向余弦（单位向量）",
                AXIS[i]
            )));
        }
    }
    for (i, j) in [(0usize, 1usize), (0, 2), (1, 2)] {
        let d = axes[i][0] * axes[j][0] + axes[i][1] * axes[j][1] + axes[i][2] * axes[j][2];
        if d.abs() > TOL {
            return Err(FemError::Invalid(format!(
                "节点 {node} 的局部坐标轴第 {i} 行（局部 {}）与第 {j} 行（局部 {}）\
                 不正交：点积 = {d:.12e}，应为 0（容差 {TOL:.0e}）",
                AXIS[i], AXIS[j]
            )));
        }
    }
    let det = axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1])
        - axes[0][1] * (axes[1][0] * axes[2][2] - axes[1][2] * axes[2][0])
        + axes[0][2] * (axes[1][0] * axes[2][1] - axes[1][1] * axes[2][0]);
    if (det - 1.0).abs() > TOL {
        let hint = if (det + 1.0).abs() <= TOL {
            "这是**左手系**（镜像）。局部坐标轴必须是右手系：可把局部 y 或 z 轴反向"
        } else {
            "三行不构成右手单位正交基（行向量需两两正交且线性无关）"
        };
        return Err(FemError::Invalid(format!(
            "节点 {node} 的局部坐标轴不是右手系：行列式 = {det:.12e}，应为 +1\
             （容差 {TOL:.0e}）。{hint}"
        )));
    }
    Ok(())
}
