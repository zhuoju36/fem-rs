//! 单元接口。
//!
//! `Element` 是**对象安全**的（无泛型方法），可以用 `Box<dyn Element>` 存放；
//! 热路径装配阶段可进一步按类型分桶做静态分发（见 ROADMAP §5.1）。

pub mod cable;
pub mod catenary;
pub mod condense;
pub mod continuum;
pub mod frame2d;
pub mod frame2d_corotational;
pub mod frame3d;
pub mod frame3d_corotational;
pub mod frame3d_plastic;
pub mod hex8_j2;
pub mod hex8_tl;
pub mod link;
pub mod link_extended;
pub mod link_nonlinear;
pub mod link_params;
pub mod local_axes;
pub mod plate_membrane;
pub mod plate_membrane_corotational;
pub mod shell3;
pub mod shell3_corotational;
pub mod shell4;
pub mod shell4_corotational;
pub(crate) mod signature;
pub mod tension_membrane;
pub mod truss;
pub mod truss_corotational;
pub mod truss_plastic;

use crate::error::{FemError, Result};
use crate::model::DofRef;

/// 单元组装上下文。
pub struct ElemCtx<'a> {
    /// 该单元各节点坐标（按单元节点顺序）
    pub coords: &'a [[f64; 3]],
    /// 全局位移向量
    pub u: &'a [f64],
    /// 该单元用到的全局自由度索引（按节点顺序、分量升序）
    pub dof_index: &'a [usize],
}

impl<'a> ElemCtx<'a> {
    /// 取该单元的自由度位移（按局部顺序）。
    pub fn local_u(&self) -> Vec<f64> {
        self.dof_index.iter().map(|&i| self.u[i]).collect()
    }
}

/// 单元统一接口。
///
/// 要求 `Debug` 是为了让 `Model` 可以整体打印（`dyn Element` 不实现 `Debug` 时
/// `Model` 无法 `#[derive(Debug)]`）；`Debug` 是对象安全的，不影响 `Box<dyn Element>` 使用。
///
/// **约定**：`tangent` 返回的刚度矩阵与内力向量都是**全局分量**、
/// 且尺寸为该单元的完整自由度尺寸（被端部释放的自由度对应行/列或分量为 0）。
pub trait Element: std::fmt::Debug {
    /// 单元编号。
    fn id(&self) -> u32;

    /// 单元节点号（按顺序）。
    fn node_ids(&self, out: &mut Vec<u32>);

    /// 该单元**每个节点**使用的全局自由度分量。
    ///
    /// 例如：2D 框架 `[0, 1, 2]`（u, v, θz）；2D 斜杆 `[0, 1]`；3D 框架 `[0..5]`。
    /// 允许不同单元在同一模型里使用不同的自由度集合（模型级 `ndf` 取最大值）。
    fn comps(&self) -> &[usize];

    /// **影响刚度的单元参数**的确定性签名（用于多工况复用分解的结构校验）。
    ///
    /// 必须覆盖所有会改变 [`Element::tangent`] 返回刚度矩阵的参数：材料常数
    /// （`E` / `ν` / 正交各向异性常数等）、截面 `A` / `I` / `J`、厚度、剪切
    /// 开关与剪切面积、刚臂偏移、局部转角 / 材料主轴、**两端释放配置**、单元
    /// 类型、以及状态相关单元的当前内变量。**不要**把荷载状态（分布荷载 /
    /// 压力 / 温度 / 初应变 / 密度）混入：荷载状态正是逐工况允许变化、由
    /// `FactoredSystem::solve_case` 重算的部分（例外：刚度本身确实依赖该状态
    /// 的单元，例如 `Cable` 的 `eps0`，应如实纳入签名）。
    ///
    /// 这是**必需方法**（不是默认实现）：新增单元类型必须显式实现，不能靠
    /// 默认值漏检刚度变化。
    fn stiffness_signature(&self) -> u64;

    /// **被该单元声明为"无刚度"的全局自由度分量**（P4.1 纯板/纯膜 + P5.1 实体）。
    ///
    /// 用于装配层的零刚度自动约束：返回的每个全局分量在该单元的局部系里
    /// 精确没有刚度贡献。默认返回空（既有单元不触发自动约束，语义不变）。
    ///
    /// 只有轴对齐的纯板/纯膜返回非空；倾斜/翘曲面在单元构造/装配时显式报
    /// `INCLINED_SURFACE_NOT_SUPPORTED`，不会走到这里。
    ///
    /// ## `ndf` 参数（P5.1）
    ///
    /// 分量号只有在模型 `ndf` 已知时才能解释为物理方向：
    ///
    /// * `Hex8` / `Tet4`：`ndf == 6` 时返回 `[3, 4, 5]`（实体结点**没有转动
    ///   自由度**，6 自由度模型里这 3 个转动分量对本单元精确无刚度）；
    ///   `ndf == 3` 时返回空（纯实体模型只有平动）。
    /// * 纯板/纯膜**忽略**该参数（只支持 `ndf == 6`，数值行为逐位不变）。
    ///
    /// ## 实体-框架共结点 = **铰接**（P5.1）
    ///
    /// 实体结点本无转动自由度。若该结点同时连接框架/壳，后者提供转动刚度，
    /// 装配后 `diag(K)[3..6] != 0`，自动约束**不**触发 —— 实体与框架在结点处
    /// 是**铰接**（实体不传递弯矩），不是刚接。**刚接**需要刚性连接/MPC，
    /// 归 P5.2；不能用共结点近似。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, _ndf: usize) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }

    /// 是否为 **P4.1 的纯板/纯膜**（`plate4` / `membrane4`）。
    ///
    /// 这类单元只支持**线性静力 + 模态**；非线性/屈曲/P-Δ/时程/施工阶段入口
    /// 据此显式报 `NOT_IMPLEMENTED`（不静默降级为 shell4）。默认 `false`。
    fn is_plate_or_membrane(&self) -> bool {
        false
    }

    /// 是否为 **弹性悬链线索单元**（`CatenaryCable`，ADR-0001）。
    ///
    /// v1 仅接入非线性静力（`solve_static_nonlinear*`）；线性静力 / 模态 / 屈曲 /
    /// P-Δ / 时程 / 弧长法 / 施工阶段 / 影响线在入口显式 `NOT_IMPLEMENTED`。
    fn is_catenary_cable(&self) -> bool {
        false
    }

    /// 更新当前载荷步的载荷因子 `λ`（供内部整合分布荷载的非线性单元如 `CatenaryCable` 使用）。
    ///
    /// 默认为空操作；采用 `&self` + 内部可变性。
    fn set_load_factor(&self, _lambda: f64) {}

    /// **载荷因子导数** `∂f_int/∂λ`（全局分量，长度 = 单元自由度）。
    ///
    /// 仅对内力随载荷因子显式变化的单元（如悬链线：比例线荷载 / 集中荷载直接
    /// 进入悬链线平衡）非零。弧长法需要它作为增广切线的载荷方向
    /// `F_ref − ∂f_int/∂λ`；线性 / Newton 路径不需要（在 λ 固定处求切线即可）。
    /// 默认为零（内力与 λ 无关）。
    fn load_factor_derivative(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(vec![0.0; _ctx.dof_index.len()])
    }

    /// 是否为 **P4-B 的张拉膜**（`tension_membrane4`：只拉 + 预张力 + 几何非线性）。
    ///
    /// 与纯板/纯膜（[`Element::is_plate_or_membrane`]）分开，因为语义与允许的
    /// 分析路径都不一样：
    ///
    /// | | 纯板/纯膜 | 张拉膜 |
    /// |---|---|---|
    /// | 自由度 | 6 / 结点（含转动） | **3 平动 / 结点**（无转动） |
    /// | 横向刚度 | 纯膜**精确为零**（零刚度自动约束） | 由**预张力几何刚度**提供 |
    /// | 只允许的分析 | 线性/模态 或 非线性/弧长 | **只有非线性静力** |
    ///
    /// 默认 `false`。装配层的零刚度自动约束、各分析入口门禁都按本方法识别
    /// 张拉膜（见 `Model::ensure_no_tension_membrane`）。
    fn is_tension_membrane(&self) -> bool {
        false
    }

    /// **张拉膜结果恢复**（默认 `None` = 该单元不是张拉膜）。
    ///
    /// 由 [`crate::Model::tension_membrane_results`] 逐单元调用；只有
    /// [`crate::element::tension_membrane::TensionMembrane4`] 返回 `Some`。
    fn tension_membrane_result(
        &self,
        _ctx: &ElemCtx,
    ) -> Result<Option<crate::element::tension_membrane::TensionMembraneResult>> {
        Ok(None)
    }

    /// 是否为 **P4.2 的共旋板/膜**（`plate4_corotational` / `membrane4_corotational`）。
    ///
    /// 与线性纯板/纯膜的区别在**允许的分析路径**：
    ///
    /// | 路径 | 线性 `plate4`/`membrane4` | 共旋版本 |
    /// |---|---|---|
    /// | 线性静力 | ✅ | ✅（在零构形取切线） |
    /// | 非线性静力 / 弧长 | ❌ | ✅ |
    /// | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅，其余 ❌ | ❌ |
    ///
    /// 默认 `false`。共旋版本仍算 "纯板/纯膜"（`is_plate_or_membrane()` 为
    /// `true`，零刚度自动约束与倾斜面方向约束直接复用），门禁用本方法区分。
    fn is_corotational_plate_or_membrane(&self) -> bool {
        false
    }

    /// **P4.2 面局部基**（纯板/纯膜）：行 = 单元局部轴在全局中的方向。
    ///
    /// 装配层用它为**倾斜**纯板/纯膜的结点自动生成局部基，并在同一结点上
    /// 出现不同法向的面时显式报 `INVALID_MODEL`（局部基冲突）。轴对齐面也会
    /// 返回 `Some(frame)`（只用于冲突检测；零刚度分量本来就在全局轴上，不需要
    /// 自动基）。完整壳/其它单元返回 `None`（不参与）。
    ///
    /// 默认 `None`，既有单元行为不变。
    fn face_frame(&self, _ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        Ok(None)
    }

    /// 是否为 **P5.1 的三维线性实体单元**（`Hex8` / `Tet4`，线弹性）。
    ///
    /// 这类单元只支持**线性静力 + 模态**；非线性/弧长/屈曲/P-Δ/时程/施工阶段
    /// 入口据此显式报 `NOT_IMPLEMENTED`，消息点名单元与替代方案（几何非线性用
    /// [`Element::is_geometric_solid`] 的 `Hex8TL`，材料非线性用
    /// [`Element::is_material_solid`] 的 `Hex8J2`）。默认 `false`。
    ///
    /// `Hex8J2` / `Hex8TL` **不**算在这里（它们有各自的非线性入口）。
    fn is_solid(&self) -> bool {
        false
    }

    /// 是否为 **P5.2 的几何非线性实体单元**（`Hex8TL`，总 Lagrangian）。
    ///
    /// 与 [`Element::is_solid`] 分开是为了**分路径门禁**（P5.2 的判定表）：
    ///
    /// | 路径 | 线性 `hex8`/`tet4` | `hex8_tl` |
    /// |---|---|---|
    /// | 线性静力 `solve_linear` | ✅ | ✅（在零构形取切线） |
    /// | 非线性静力 / 弧长 | ❌ | ✅ |
    /// | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅（其余 ❌） | ❌ |
    ///
    /// 入口据此显示拒绝并点名单元与可用路径。默认 `false`。
    fn is_geometric_solid(&self) -> bool {
        false
    }

    /// 是否为 **P5.2b 的材料非线性实体单元**（`Hex8J2`，小应变 J2 弹塑性）。
    ///
    /// 与 [`Element::is_solid`]（线弹性）和 [`Element::is_geometric_solid`]
    /// （`Hex8TL`，几何非线性）分开，是为了**分路径门禁**（P5.2b 判定表）：
    ///
    /// | 路径 | 线性 `hex8`/`tet4` | `hex8_tl`（几何） | `hex8_j2`（材料） |
    /// |---|---|---|---|
    /// | 线性静力 `solve_linear` | ✅ | ✅（零构形切线） | ❌ |
    /// | 非线性静力 / 弧长 | ❌ | ✅ | ✅ |
    /// | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅（其余 ❌） | ❌ | ❌ |
    ///
    /// `hex8_j2` **不**进线性静力：`solve_linear` 不调用 `set_trial`/`commit`，
    /// 没有返回映射与每步 commit/rollback 的塑性状态机，把材料当线性弹性会给出
    /// 静默错误的结果。它也不与 `hex8_tl` 在同一模型里混用（几何+材料耦合未实现，
    /// 见 [`crate::model::Model::ensure_no_mixed_solid_nonlinearity`]）。
    ///
    /// 默认 `false`。
    fn is_material_solid(&self) -> bool {
        false
    }

    /// **实体单元应力恢复**（P5.1；默认 `None` = 该单元不是实体单元）。
    ///
    /// 由 [`crate::Model::solid_stresses`] 逐单元调用；只有 `Hex8` / `Tet4`
    /// 返回 `Some`。分量顺序 `[σxx,σyy,σzz,τxy,τyz,τzx]`（Pa，拉为正）、
    /// 积分点与 Jacobian 退化处理见 [`crate::solid_stress`]。
    fn recover_solid_stress(
        &self,
        _ctx: &ElemCtx,
    ) -> Result<Option<crate::solid_stress::SolidElementStress>> {
        Ok(None)
    }

    /// **壳/板/膜面内应力恢复**（默认 `None` = 该单元不属于普通壳/板/膜族）。
    ///
    /// 由 [`crate::Model::shell_stresses`] 逐单元调用；覆盖 `shell4`/`shell3`、
    /// 纯板/纯膜及其共旋版本。只有带对应刚度项的分量才给出数值（纯板的膜
    /// 应力为 `None`，纯膜的弯矩为 `None`），口径见 [`crate::shell_stress`]。
    fn recover_shell_stress(
        &self,
        _ctx: &ElemCtx,
    ) -> Result<Option<crate::shell_stress::ShellElementStress>> {
        Ok(None)
    }

    /// 实体单元**应力恢复未接通**时的显式类型标签（默认 `None`）。
    ///
    /// 由 [`crate::Model::solid_stresses_with_skips`] 收集进
    /// `solidStressesSkipped`：没有应力结果 ≠ 应力为零。只有 `hex8_tl` 返回
    /// `Some("hex8-tl")`；`hex8` / `tet4` / `hex8_j2` 都实现了
    /// [`Element::recover_solid_stress`]，不会走到这里。
    fn solid_stress_skip_kind(&self) -> Option<&'static str> {
        None
    }

    /// 该单元对**模型**的语义要求（默认：无要求）。
    ///
    /// 由 [`crate::model::Model::add_element`] 在添加单元时调用，实现**建模期早失败**。
    /// 参数是完整模型（而不只是 `ndf`），因此单元既能看 [`crate::model::Model::ndf`]
    /// 也能看几何空间维数 [`crate::model::Model::dim`]。
    ///
    /// ## 为什么需要它（`comps` 检查不够）
    ///
    /// `Model::add_element` 只能检查 `comps` 的每个分量 `< ndf`（不越界），但
    /// **分量号相同不代表物理含义相同**。最典型的是平面框架
    /// [`crate::element::frame2d::Frame2D`]：它的 `comps = [0, 1, 2]` 表示
    /// `(u, v, θz)`，只有当模型 `ndf == 3` 且几何是 2D 时分量 2 才是转角；
    /// 放进 `ndf = 6` 的 3D 模型时分量 2 是**平动 `w`**（`θz` 在分量 5），
    /// `add_element` 不会越界、求解也可能"成功"，但刚度被加到了错误的自由度上
    /// —— **静默算错**。这类单元应覆盖本方法显式拒绝。
    ///
    /// 默认实现返回 `Ok(())`，即"任意模型都可装配"，不影响既有单元。
    ///
    /// ⚠️ 本方法只在 [`crate::model::Model::add_element`] 调用；把单元直接
    /// `push` 进 `Model::elements`（公开字段）会绕过校验。
    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        Ok(())
    }

    /// 该单元的全局自由度引用（默认实现：节点顺序 × 分量顺序）。
    fn dofs(&self) -> Vec<DofRef> {
        let mut ids = Vec::new();
        self.node_ids(&mut ids);
        let mut out = Vec::with_capacity(ids.len() * self.comps().len());
        for id in ids {
            for &c in self.comps() {
                out.push(DofRef { node: id, comp: c });
            }
        }
        out
    }

    /// 局部自由度总数。
    fn n_local(&self) -> usize {
        self.dofs().len()
    }

    /// 返回 **一致切线刚度矩阵**（行主序，全局分量）与 **内力向量**（全局分量）。
    ///
    /// 线性单元返回常量刚度；非线性单元必须返回当前状态的一致切线
    /// （否则 Newton 收敛退化，见 ROADMAP §6.1）。
    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)>;

    /// **弹性 / 有效刚度矩阵**（全局分量，`n×n`），供线性化分析（稳态谐波、
    /// 非线性瞬态的 Rayleigh 刚度项、模态等）使用。
    ///
    /// 默认实现等价于当前 [`Element::tangent`] 的刚度部分（线性单元与线性化
    /// 路径逐位一致）。有状态的非线性单元应覆盖本方法，返回**不依赖当前
    /// 内变量**的弹性/有效切线刚度，避免把塑性切线混入线性化阻尼项。
    fn elastic_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(self.tangent(ctx)?.0)
    }

    /// **与速度无关的单元阻尼矩阵**（全局分量，`n×n`）。
    ///
    /// 线性瞬态使用 `C_eff = Σ C_elem + αM + βK`；默认全零（既有单元逐位不变）。
    /// 速度相关的非线性单元（如 Damper）在速度输入后通过
    /// [`Element::tangent_damping`] / [`Element::damping_force`] 提供切线阻尼。
    fn damping(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let n = ctx.dof_index.len();
        Ok(vec![0.0; n * n])
    }

    /// 是否有**非零**单元阻尼（避免无阻尼模型在模态/时程装配里额外遍历）。
    ///
    /// 默认 `false`；实现 [`Element::damping`] 的单元必须同时覆盖本方法。
    fn has_damping(&self) -> bool {
        false
    }

    /// **速度输入**（非线性瞬态用）：该单元自由度的局部速度，顺序与
    /// [`ElemCtx::local_u`] 一致。线性单元为空实现。
    fn set_velocity(&self, _v_local: &[f64]) {}

    /// 当前试探状态的**阻尼力**（全局分量；节点作用在单元上的力，与
    /// [`Element::tangent`] 的内力同号）。按 [`Element::set_velocity`] 输入的
    /// 速度计算。默认全零。
    fn damping_force(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    /// 当前试探状态的**切线阻尼矩阵** `∂F_damp/∂v`（全局分量，`n×n`）。
    /// 默认全零。
    fn tangent_damping(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let n = ctx.dof_index.len();
        Ok(vec![0.0; n * n])
    }

    /// **频变线性属性**（稳态谐波分析）：若本单元在频率 `freq_hz` 处有专用
    /// 的频变刚度/阻尼（如 Link 的 `frequencyDependent`），返回
    /// `Some((K_global, C_global))`；默认 `None`（使用
    /// [`Element::elastic_stiffness`] 与 [`Element::damping`]）。
    fn frequency_response(
        &self,
        _ctx: &ElemCtx,
        _freq_hz: f64,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
        Ok(None)
    }

    /// 是否为**非线性 Link**（`addNonlinearLink`）。
    ///
    /// 非线性瞬态据此区分：其速度相关阻尼通过 [`Element::tangent_damping`]
    /// 提供，线性 `effectiveDamping` 不重复计入。
    fn is_nonlinear_link(&self) -> bool {
        false
    }

    /// 是否为 **0.4.0 Link 能力套件新增单元**（`LinkEx` / `NonlinearLink`）。
    ///
    /// 用于数值兼容性分流：不含这些单元（且无单元阻尼）的旧模型继续走
    /// v0.3.8 的逐位兼容路径；新模型走优化后的新路径。
    fn is_link_suite_element(&self) -> bool {
        false
    }

    /// Link 类单元类型标签（用于非线性瞬态 `linkForces` 输出）；非 Link 返回 `None`。
    fn link_kind(&self) -> Option<&'static str> {
        None
    }

    /// 当前状态下的**局部相对变形**（6 分量，局部系）；非 Link 返回 `None`。
    fn link_local_deformation(&self, _ctx: &ElemCtx) -> Result<Option<Vec<f64>>> {
        Ok(None)
    }

    /// 单元上分布荷载的**等效节点荷载**（全局分量，长度 = 单元自由度）。
    ///
    /// 装配时直接叠加到全局右端项；单元内力则按 `f_int = K·u − f_equiv` 计算。
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    /// **非线性装配**使用的等效节点荷载（默认与
    /// [`Element::equivalent_nodal_loads`] 相同）。
    ///
    /// ## 为什么需要单独一个入口（只/拉索的主动集）
    ///
    /// 线性装配把"约束应变"（温度、初始应变）当作**常数等效节点荷载**放进
    /// RHS：`K·u = F + f_eq`。这对**始终存在**的约束应变是正确的（温度、线性
    /// 桁架的预应力）。
    ///
    /// 但**只受拉索**的预应力会随状态消失：索一旦松弛（`N = 0`），它就不再
    /// 对结构施加任何力，而常数 `f_eq` 会继续留在 RHS 里（净系数 λ），导致
    /// 松弛后仍"记住"预应力。索的初应变必须作为**内力**直接进入
    /// `tangent()` 返回的 `f_int`，非线性装配不能再把同一份 `f_eq` 加回来。
    ///
    /// 约定：
    ///
    /// * 普通单元不覆盖（默认委托给 `equivalent_nodal_loads`），非线性装配与
    ///   旧实现**逐位一致**；
    /// * [`crate::element::cable::Cable`] 覆盖为**零**，并把初应变放进
    ///   `tangent()` 的内力（见 `Cable` 模块文档"非线性与主动集"）；
    /// * `analysis.rs` 的**线性**路径**不**调用本方法（仍用
    ///   `equivalent_nodal_loads`），所以索在 `solve_linear` 里退化为"按
    ///   `u = 0` 状态线性化的预应力桁架"（不追踪松弛）。
    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.equivalent_nodal_loads(ctx)
    }

    /// 设置单元的**局部线性分布荷载**（两端集度 `q1 → q2`，`s = 0 → L`）。
    ///
    /// 供建模层（如 wasm 的 `setFrameLoad`）在单元添加**之后**覆盖/设置分布荷载，
    /// 避免把梯形荷载继续堆进 `addFrame*` 的位置参数。`comp` 是**局部平动方向**：
    /// 三维框架单元 `0 = x（轴向）`、`1 = y`、`2 = z`；二维框架单元只有 `1 = y`。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）：只有真正支持分布荷载的
    /// 单元（`Frame2D` / `Frame3D`）覆盖它。
    fn set_local_distributed_load(&mut self, _comp: usize, _q1: f64, _q2: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持直接设置局部线性分布荷载",
        ))
    }

    /// 设置单元的**线膨胀系数** `α`（1/K），供温度荷载使用。
    ///
    /// 温度荷载是**单元级输入**：内核不查材料表，`α` 由调用方按材料给出
    /// （各单元另有 builder `with_thermal_expansion`）。本方法供建模层
    /// （如 wasm 的 `setElementTemperature`）在单元添加**之后**设置。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）：只有真正支持温度荷载的
    /// 单元（`Frame2D` / `Frame3D` / `Shell4`）覆盖它。
    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持温度荷载（线膨胀系数 α）",
        ))
    }

    /// 设置单元的**温度荷载状态**：均匀升温 `dt_uniform` 与温度梯度 `dt_gradient`
    /// （单位 K，几何轴与符号约定见各单元模块文档"温度荷载"）。
    ///
    /// 温度产生**约束应变**而非外力：受约束时才有内力，自由时内力为零。
    /// 与 [`Element::set_local_distributed_load`] 一样，本方法供建模层在单元添加
    /// 之后设置；默认实现显式返回 `NOT_IMPLEMENTED`。
    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplemented("该单元不支持温度荷载"))
    }

    /// 设置单元的**结点温度场**（面内非均匀温度，P4.2 能力边界）。
    ///
    /// ## 为什么内核没有这个能力
    ///
    /// 本内核的温度荷载是**单元级**的两个标量：
    ///
    /// * `dt_uniform`：沿板厚均匀的升温 `Δt`（自由膜应变 `α·Δt`）；
    /// * `dt_gradient`：沿板厚的梯度 `ΔT_g`（自由曲率 `α·ΔT_g/t`）。
    ///
    /// 二者在**面内都是常数**。面内非均匀温度（例如日照温差、局部热源）需要
    /// 结点温度场 / 热单元 / 热-力耦合，当前未实现。默认实现显式返回
    /// `NOT_IMPLEMENTED`（**不静默忽略**）：把逐单元不同的 `Δt` 当作面内梯度
    /// 会丢掉面内热弯矩、且纯膜连弯曲自由度都没有，温度梯度对纯膜本来就没有
    /// 传力路径（`INVALID_MODEL`，见 [`crate::element::plate_membrane`]）。
    ///
    /// 该入口只用于**显式拒绝**：没有任何单元覆盖它。
    fn set_nodal_temperature(&mut self, _temps: &[f64]) -> Result<()> {
        Err(FemError::NotImplemented(
            "内核不支持结点温度场（面内非均匀温度）：温度荷载是**单元级**的两个标量             —— 沿板厚均匀升温 Δt 与沿板厚梯度 ΔT_g（面内均为常数）。面内非均匀             温度需要结点温度场/热单元/热-力耦合，当前未实现，内核不会静默把它当作             均匀升温。纯膜没有弯曲自由度，沿板厚的温度梯度对它本来就没有传力路径；             纯板同理不接受均匀升温。请只给单元级 Δt/ΔT_g，或等待温度场阶段",
        ))
    }

    /// 设置单元的**实体面压力**（P5.2）：`face` 从 **1** 开始，`q` 沿该面
    /// **外法向**为正（单位：力/面积，与压力同量纲）。
    ///
    /// 面编号与结点顺序由单元定义，`hex8` / `hex8_tl` 为 6 个面、`tet4` 为 4 个面，
    /// 具体约定见 [`crate::element::continuum`] 模块文档"面编号与面压力"。
    ///
    /// 语义与 [`Element::set_local_distributed_load`] / [`Element::set_temperature`]
    /// 相同：供建模层（wasm 的 `setHex8FacePressure` / `setTet4FacePressure`）在
    /// 单元添加**之后**设置；重复调用**覆盖**该面的压力（不是叠加）。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）：只有实体类单元有面压
    /// 入口；`face` 越界 / 面退化（零面积）由实现方显式报错。
    fn set_face_pressure(&mut self, _face: usize, _q: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持实体面压力：只有 hex8 / hex8_tl（6 个面）与 tet4（4 个面）\
             有面压入口；壳/板的面压力请用 addShell4 / addPlate4 的 pressure 参数",
        ))
    }

    /// 设置单元的**均匀初始（无应力）应变** `ε0`（无量纲），即**预应力**。
    ///
    /// 语义与各单元 builder（如
    /// [`crate::element::frame3d::Frame3D::with_initial_strain`]）完全相同：
    /// `ε0` 是无应力应变，与温度应变力学等价（`ε0 ↔ α·Δt`），但**不经过材料
    /// 线膨胀系数**，因此量纲正确（无量纲），且预应力工况与温度工况在模型上
    /// 可区分（`α` 可以保持 0）；两者可**共存**，等效节点荷载相加。
    ///
    /// 支持：`Frame2D` / `Frame3D` / `Truss` / `Cable`（均匀、沿杆长常数；
    /// 沿截面的梯度不是初始应变而是曲率，不提供）。默认实现显式返回
    /// `NOT_IMPLEMENTED`（不静默忽略）。
    ///
    /// **杆系专用**：膜/壳的面内初应变是**张量分量** `(εx0, εy0, γxy0)`，
    /// 不是单个标量；请用 [`Element::set_initial_strain_2d`]（wasm
    /// `setElementInitialStrain2D`）。本方法的默认错误消息会点名这一点。
    ///
    /// 建模层入口：wasm `setElementInitialStrain(id, eps0)`（按单元类型分派）。
    fn set_initial_strain(&mut self, _eps0: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持标量初始应变（均匀预应力）：标量 ε0 只用于 Frame2D / Frame3D / \
             Truss / Cable（沿杆长常数）。膜/壳的面内初应变（面应变荷载）请用 \
             setElementInitialStrain2D（内核 Element::set_initial_strain_2d）",
        ))
    }

    /// 设置单元的**面内（膜）初始（无应力）应变** `(εx0, εy0, γxy0)`。
    ///
    /// 三个分量都是**单元局部坐标**下的量（`e1`/`e2` 见各壳单元模块文档），
    /// 无量纲；`γxy0` 是**工程剪应变**（与 `Shell4::membrane_stress` 返回的
    /// `[σxx, σyy, σxy]` 及 `D_plane` 的剪切分量同一约定）。`ε0` 是**无应力
    /// 应变**：机械应变 = 总应变 − 温度自由应变 − ε0，因此等效节点荷载为
    /// `∫ Bmᵀ·Dm·ε0 dA`（与温度荷载同一套积分与局部→全局变换路径），初应变
    /// 与温度**独立累加**、互不覆盖。
    ///
    /// 支持：`Shell4` / `Shell3`（完整壳，含膜自由度）与 `Membrane4` /
    /// `Membrane3`（纯膜）。`Plate4` / `Plate3`（纯弯，没有膜自由度）显式返回
    /// 带原因的 `Err`。默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）。
    ///
    /// 建模层入口：wasm `setElementInitialStrain2D(id, ex, ey, gxy)`。
    fn set_initial_strain_2d(&mut self, _ex: f64, _ey: f64, _gxy: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持面内（膜）初始应变：只有 Shell4 / Shell3 / Membrane4 / \
             Membrane3 有膜自由度；纯弯 Plate4 / Plate3 没有膜自由度。杆系的标量初应变请用 \
             set_initial_strain（wasm setElementInitialStrain）",
        ))
    }

    /// 设置单元的**局部面内均布牵引** `(q1, q2)`（力/面积，沿局部 `e1`/`e2`
    /// 正向为正；符号与积分见 `Shell4` 模块文档"面内荷载（膜荷载）"）。
    ///
    /// 与 [`Element::set_local_distributed_load`] 平行：供建模层（wasm 的
    /// `setShellMembraneLoad`）在单元添加**之后**设置/覆盖。法向压力
    /// （`Shell4::pressure`）与膜荷载是两个独立字段，可同时存在、等效节点力相加。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）：只有 `Shell4` 有面内
    /// 牵引；重复调用**覆盖**（不是叠加）。
    fn set_membrane_load(&mut self, _q1: f64, _q2: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持面内（膜）分布荷载：只有 Shell4 有面内牵引入口",
        ))
    }

    /// 设置/覆盖单元的**法向均布压力** `q`（力/面积，正沿单元局部 `+n`）。
    ///
    /// 语义与各壳/板单元的 builder `with_pressure(q)` **完全相同**：结果是
    /// `pressure = Some(q)`，因此对同一有限 `q`，先构造再调用本方法与构造时
    /// 直接传 `pressure` 逐位一致（`q = 0` 也一样，`Some(0.0)` 仍等价于无荷载）。
    /// 重复调用**覆盖**（不是叠加）。压力必须**有限**；非有限值显式报
    /// `INVALID_MODEL`，且不修改现有状态。
    ///
    /// 支持：`Shell4` / `Shell3` / `Plate4` / `Plate3` 以及共旋版本的壳/板
    /// （`Shell4Corotational` / `Shell3Corotational` / `Plate4Corotational` /
    /// `Plate3Corotational`）。`TensionMembrane4` 也支持（只用于非线性张拉膜
    /// 路径）。**纯膜**（`Membrane3` / `Membrane4` 及共旋版）没有弯曲/横向刚度，
    /// 法向压力没有传力路径 → 显式 `INVALID_MODEL`，请改用
    /// [`Element::set_membrane_load`]。
    ///
    /// **实体**（`Hex8` / `Tet4` / `Hex8TL`）的面压力按面编号给出，请用
    /// [`Element::set_face_pressure`]（wasm `setHex8FacePressure` /
    /// `setTet4FacePressure`）。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）。
    fn set_pressure(&mut self, _pressure: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持法向均布压力：只有壳/板（shell3 / shell4 / plate3 / \
             plate4 及共旋版本）有法向压力入口。纯膜没有弯曲刚度，膜荷载请用 \
             set_membrane_load（wasm setShellMembraneLoad）；实体面压请用 \
             set_face_pressure（wasm setHex8FacePressure / setTet4FacePressure）",
        ))
    }

    /// 清除本单元的**全部荷载状态**（保留结构/材料属性）。
    ///
    /// ## 这不是 `reset_state`
    ///
    /// `clear_loads` 只清**荷载**，不重置求解历史/内变量：
    ///
    /// * **不清自重**：`solveStaticWithGravity(g)` 按密度产生的自重仍会在求解
    ///   时继续施加（`g` 是求解参数，不是单元荷载状态）；需要去掉自重请把
    ///   该参数传 `0`；
    /// * 不清模型层的 `last_displacements`、塑性/损伤内变量、施工阶段状态；
    ///   这些请用 `Model::reset_state()`（必要时 `clear_staged_state()`）；
    /// * 不清悬链线的 `committed_a` / `trial_a` / `staged_born` / `staged_l_s`
    ///   （安装原长是结构状态）；阶段入口会按阶段需要重置临时状态；
    /// * 不清节点荷载（`Loads`）与荷载模式；模型级入口
    ///   `FemModel::clearLoads` 会同时清 `loads`。
    ///
    /// 清除范围（各单元按自身支持的荷载状态实现）：
    ///
    /// * 框架：局部线性分布荷载（`udl_x/y/z` 或 `udl`）、温度（`dt_uniform` /
    ///   `dt_gradient`）、初始应变 `eps0`；
    /// * 壳/板/膜：法向压力 `pressure`、面内牵引 `membrane`、面内初始应变
    ///   `initial_strain`、温度（`dt_uniform` / `dt_gradient`）；
    /// * 杆/索：初始应变 `eps0`；
    /// * 张拉膜：预应变 `prestrain`、压力 `pressure`、面内牵引 `membrane_load`；
    /// * 实体：面压力 `face_pressure`、均匀温度 `dt_uniform`；
    /// * 悬链线索：比例/恒定分布荷载、梯形线荷载、索内集中荷载、温度变化、
    ///   独立初始应变荷载，以及施工阶段注入的恒定荷载覆盖；**保留**无应力原长、
    ///   截面积、弹性模量、密度、`thermal_expansion` 等结构与材料属性。
    ///
    /// **保留**的属性：截面面积/惯性矩、截面高度、线膨胀系数 `alpha`、释放、
    /// MPC、节点/局部坐标、密度、正交各向异性材料、施工阶段安装原长等。
    /// `alpha` 是材料属性，清温度只把温差/梯度置 0，不会把 `alpha` 抹掉。
    ///
    /// ## 默认实现与错误约定
    ///
    /// **默认 fail-closed**：默认实现返回 `NOT_IMPLEMENTED`，避免未来新增的
    /// 带荷载单元漏覆盖时静默保留旧荷载。
    ///
    /// 当前支持清除的内置单元：`Frame2D`、`Frame3D`、`Shell3`、`Shell4`、
    /// `Plate3`、`Plate4`、`Membrane3`、`Membrane4`、`Shell3Corotational`、
    /// `Shell4Corotational`、`Plate3Corotational`、`Plate4Corotational`、
    /// `Membrane3Corotational`、`Membrane4Corotational`、`TensionMembrane4`、
    /// `Truss`、`Cable`、`Hex8`、`Tet4`、`Hex8TL`、`CatenaryCable`。
    ///
    /// 显式无荷载（no-op，返回 `Ok(())`）的内置单元：`Link`、`Quad4`、`Tri3`、
    /// `Frame2DCorotational`、`Frame3DCorotational`、`Frame3DPlastic`、`Hex8J2`、
    /// `TrussCorotational`、`TrussPlastic`。
    ///
    /// 新增单元：无荷载状态也必须**显式**实现本方法返回 `Ok(())`；有荷载状态
    /// 必须正确清除（或返回明确错误），并同步覆盖
    /// [`Element::precheck_clear_loads`]。
    ///
    /// 实现约定：`clear_loads` 的失败必须是**全有或全无**——返回 `Err` 时不得
    /// 修改本单元的任何荷载状态。模型级批量清除会用
    /// [`Element::precheck_clear_loads`] 先对所有单元预检，再逐个清除。
    fn clear_loads(&mut self) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "单元 {} 未实现 clear_loads：该接口默认 fail-closed（防止带荷载单元漏覆盖时\
             静默保留旧荷载）。无荷载单元请显式实现 clear_loads 返回 Ok(())；带荷载单元\
             请正确清除全部荷载，无法清除时返回明确错误",
            self.id()
        )))
    }

    /// 清除荷载前的**只读预检**（**默认 fail-closed**：返回 `NOT_IMPLEMENTED`）。
    ///
    /// 供模型级批量清除在**不修改任何单元**的前提下先确认所有单元都能清除，
    /// 保证任一单元失败时不会留下"前面的单元已清、后面的没清"的半状态。
    ///
    /// 每个实现 [`Element::clear_loads`] 的单元都必须**同时**覆盖本方法：
    ///
    /// * 清除是 total 的（当前全部内置实现）→ 返回 `Ok(())`；
    /// * 清除可能失败（例如显式拒绝某类无法清除的注入荷载）→ 按与
    ///   `clear_loads` **相同的条件**返回错误，且不得产生任何副作用。
    ///
    /// 默认返回 `NOT_IMPLEMENTED`，因此“只覆盖 `clear_loads`、忘记覆盖预检”的
    /// 单元会在**任何修改之前**被模型级批量/单元素清除拒绝（拒绝半状态）。
    fn precheck_clear_loads(&self) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "单元 {} 未实现 precheck_clear_loads：clear_loads 默认 fail-closed。\
             实现 clear_loads 的单元必须同时覆盖本方法（清除为 total 时返回 Ok(())），\
             否则批量/单元素清除会在修改任何状态之前拒绝",
            self.id()
        )))
    }

    /// 设置单元温度梯度换算用的**截面高度** `h`（m，沿温度梯度方向）。
    ///
    /// 温度梯度 `ΔT_g` 要通过自由曲率 `κ0 = α·ΔT_g/h` 换成约束应变，所以需要
    /// 截面高度。本方法供建模层（wasm 的 `setFrameSectionDepth`）在单元添加
    /// **之后**给出**真实**高度（H 型钢/箱形等非矩形截面必须给）；不调用它时
    /// 框架单元按**矩形等效** `h = sqrt(12·I/A)` 反算（只对矩形精确）。
    ///
    /// 默认实现显式返回 `NOT_IMPLEMENTED`（不静默忽略）：只有 `Frame3D` 覆盖它。
    /// * **壳**（`Shell4`）不需要：温度梯度沿**板厚**，板厚已在 `addShell4` 里给出；
    /// * **桁架 / 2D 框架 / 其它**：没有本入口对应的"沿局部 z 的弯曲温度梯度"。
    fn set_section_depth(&mut self, _depth: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持设置截面高度：只有 Frame3D 的弯曲温度梯度需要 h。\
             壳的温度梯度沿板厚，板厚已在 addShell4 给出，无需此入口",
        ))
    }

    /// 设置 3D 框架单元的正交/解耦剪切模量 `(G_y, G_z, G_torsion)`（Pa）。
    fn set_frame_ortho_shear(&mut self, _g_y: f64, _g_z: f64, _g_t: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持 3D 框架正交解耦剪切模量（仅 Frame3D 支持）",
        ))
    }

    /// 显式覆盖单元的剪切模量（用于扭转/剪切解耦；支持 Frame3D / Frame3DCorotational）。
    fn set_shear_modulus(&mut self, _g: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持独立剪切模量覆盖（仅 Frame3D / Frame3DCorotational 支持）",
        ))
    }

    /// 为二维平面/壳/板/膜/张拉膜单元设置正交各向异性材料、材料主轴角 `mat_angle_rad` 与可选横向剪切 `(G13, G23)`。
    fn set_orthotropic_2d(
        &mut self,
        _ortho: crate::material::Orthotropic2D,
        _mat_angle_rad: f64,
        _transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持二维正交各向异性材料设定（仅 Quad4 / Tri3 / Shell4 / Shell3 / Plate / Membrane / TensionMembrane4 支持）",
        ))
    }

    /// 为三维实体单元（`Hex8` / `Tet4` / `Hex8TL`）设置正交各向异性材料与可选方向（`local_angles` 或 `mat_axes`）。
    fn set_orthotropic_3d(
        &mut self,
        _ortho: crate::material::Orthotropic3D,
        _local_angles: Option<[f64; 3]>,
        _mat_axes: Option<[[f64; 3]; 3]>,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持三维正交各向异性材料设定（仅 Hex8 / Tet4 / Hex8TL 支持）",
        ))
    }

    /// 设置弹性悬链线索单元的全局均布荷载 `[wx, wy, wz]`（N/m，沿无应力弧长；
    /// `proportional = true` 随 `λ` 缩放，`false` 为恒定死荷载）。
    fn set_catenary_distributed_load(&mut self, _w: [f64; 3], _proportional: bool) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线全局分布荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 设置悬链线索的梯形 / 三角形线荷载（全局或参考弦线局部系，沿无应力弧长）。
    fn set_catenary_line_loads(
        &mut self,
        _loads: Vec<crate::element::catenary::CatenaryLineLoad>,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线梯形 / 局部线荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 追加一条悬链线梯形 / 局部线荷载。
    fn add_catenary_line_load(
        &mut self,
        _load: crate::element::catenary::CatenaryLineLoad,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线梯形 / 局部线荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 清空悬链线梯形 / 局部线荷载。
    fn clear_catenary_line_loads(&mut self) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线梯形 / 局部线荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 设置悬链线索沿弧长内部位置的集中荷载。
    fn set_catenary_point_loads(
        &mut self,
        _loads: Vec<crate::element::catenary::CatenaryPointLoad>,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线索内集中荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 追加一条悬链线索内集中荷载。
    fn add_catenary_point_load(
        &mut self,
        _load: crate::element::catenary::CatenaryPointLoad,
    ) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线索内集中荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 清空悬链线索内集中荷载。
    fn clear_catenary_point_loads(&mut self) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线索内集中荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 设置悬链线索的均匀温度荷载（`ΔT`、`α`）。
    fn set_catenary_temperature(&mut self, _delta_t: f64, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线温度荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 设置悬链线索的独立均匀初始应变荷载（区别于构造 `prestrain`）。
    fn set_catenary_initial_strain_load(&mut self, _eps: f64) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持悬链线初始应变荷载（仅 CatenaryCable 支持）",
        ))
    }

    /// 悬链线索结果恢复（默认 `None` = 非悬链线单元）。
    fn catenary_response(
        &self,
        _ctx: &ElemCtx,
    ) -> Result<Option<crate::element::catenary::CatenaryResponse>> {
        Ok(None)
    }

    /// 悬链线索沿弧长坐标点采样（默认 `None` = 非悬链线单元）。
    fn catenary_sample_points(
        &self,
        _ctx: &ElemCtx,
        _n_points: usize,
    ) -> Result<Option<Vec<[f64; 3]>>> {
        Ok(None)
    }

    /// 本单元是否支持**施工阶段（单元出生 / 安装构形 `u_act`）**语义。
    ///
    /// 施工阶段分析（[`crate::staged::solve_staged_nonlinear`]）要求：
    ///
    /// 1. **2 结点**（安装构形由两端定位，见"刚体延伸"）；
    /// 2. 单元的内力只是"相对安装构形的变形"的函数：把传给它的位移换成
    ///    `u − u_act` 后，`tangent()` 返回的内力就是 `f = K·(u − u_act)`
    ///    （共旋 / 索按各自公式）。
    ///
    /// 满足这两条的本仓库单元有：`Frame3D`、`Frame3DCorotational`、
    /// `Frame3DPlastic`、`Truss`、`TrussCorotational`、`Cable` 与
    /// `CatenaryCable`（后者的安装构形与荷载见 [`Element::staged_uses_u_act`]
    /// 与 [`Element::staged_prepare_birth`]）。
    /// 默认 `false`（**显式拒绝**，不做静默降级）：壳（`u_act` 涉及翘曲法向）、
    /// 实体、`Link`、MPC / 弹簧等一律不支持阶段化。
    fn staged_supported(&self) -> bool {
        false
    }

    /// 施工阶段中该单元是否按**非线性增量**处理（逐成功增量步记录历史）。
    ///
    /// * 返回 `false` 的线性单元（`Frame3D` / `Truss` / 线性壳 / `Link`）在施工
    ///   阶段里每个阶段只有一个“阶段末”步：阶段内的 `substeps` 只是数值子步，
    ///   没有可区分的状态/路径，输出保持单步语义；
    /// * 返回 `true` 的单元（共旋 / 塑性铰 / 索 / 悬链线索等）每个阶段内按成功
    ///   收敛的增量步逐一输出。
    ///
    /// 缺省 `true`：未知单元按非线性处理，绝不静默丢弃阶段内历史。
    fn staged_is_nonlinear(&self) -> bool {
        true
    }

    /// 施工阶段是否通过 `u_work = u − u_act` 把安装位移从单元位移里扣掉。
    ///
    /// 默认 `true`：线性、共旋和直线索单元的内力只取决于"相对安装构形的
    /// 位移"，于是 `u_act` 是它们出生无应力的结构性保证。
    ///
    /// `CatenaryCable` 返回 `false`：悬链线是有内部分布荷载/垂度的几何非线性
    /// 单元，不能用端点位移平移来假装它的安装构形。它的无应力原长在出生时
    /// 按实际安装弦长重算（[`Element::staged_prepare_birth`]），之后直接用
    /// 全局位移求解。
    fn staged_uses_u_act(&self) -> bool {
        true
    }

    /// 施工阶段新激活单元**出生前**的一次性准备钩子。
    ///
    /// 在内核已经确定本阶段起点位移 `u`（含新结点刚体延伸）、但尚未进入
    /// 本阶段 Newton 之前，仅对本阶段**新激活**的单元调用一次。`ctx.u` 是
    /// **全局**位移（不是 `u − u_act`）。
    ///
    /// `CatenaryCable` 用它：
    ///
    /// 1. 按实际安装弦长（`coords + u`）重算无应力原长，保持原有初始应变
    ///    `ε0` 相对**安装构形**不变；
    /// 2. 把本阶段自重加速度换算成沿无应力弧长的恒定均布死荷载
    ///    `−ρ·A·g`（2D 沿 −y、3D 沿 −z），作为索内部分布荷载参与求解。
    ///
    /// 默认空实现。实现必须幂等（同一单元重复调用不得重复重算/重复加自重）。
    fn staged_prepare_birth(&self, _ctx: &ElemCtx, _gravity: f64) -> Result<()> {
        Ok(())
    }

    /// **跨阶段内变量状态**导出（只读；`None` = 该单元没有内变量）。
    ///
    /// 施工阶段的每个阶段模型是**独立的 `Model`**，同一 id 的单元在下一阶段
    /// 模型里是**新对象**（内变量为初始值）。求解器在每阶段收敛后按 id 导出
    /// 本阶段末的**已提交**状态，并在下一阶段模型里导入，从而让
    /// [`crate::staged::solve_staged_nonlinear`] 语义上的"同 id 单元"继续累积
    /// 内变量（而不是从零重来）。对
    /// [`crate::element::frame3d_plastic::Frame3DPlastic`] 就是 4 个铰的
    /// `θp / β / Wp / max|M|`。
    fn export_stage_state(&self) -> Option<Vec<f64>> {
        None
    }

    /// 导入上一阶段 [`Element::export_stage_state`] 导出的状态。
    ///
    /// 约定：导入后 **committed 与 trial 都等于该状态**（下一阶段的第一次
    /// `set_trial` 从这个已提交状态出发）。采用 `&self` + 内部可变性，与
    /// [`Element::set_trial`] 同一约定。默认实现显式返回 `NOT_IMPLEMENTED`。
    fn import_stage_state(&self, _state: &[f64]) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元不支持跨阶段状态导入（施工阶段分析）",
        ))
    }

    /// 把**全局端力** `f_global` 变换为单元**局部端力**（局部坐标/局部自由度顺序）。
    ///
    /// `f_global` 必须是同一个 `ctx`（同一状态）下 [`Element::tangent`] 返回的内力向量
    /// `f_int = K·u − f_equiv`（全局分量）；返回值长度 = [`Element::n_local`]()，
    /// 顺序与 [`ElemCtx::local_u`] 一致。
    ///
    /// ## 符号约定
    ///
    /// 局部端力与 `f_int` **同号**，即**节点作用在单元上的力/力矩**（与位移同向）。
    /// 由此：
    ///
    /// * 单元作用在节点上的力 = 局部端力变换回全局后**取负**；
    /// * 自由节点平衡：`Σ(相邻单元在该节点的 f_int) = 外荷载 F_ext`；
    /// * 支座反力：`R = Σ f_int − F_applied`。
    ///
    /// 2D/3D 框架单元的分量含义见 [`crate::analysis::ElementForces`]。
    ///
    /// 默认实现原样返回 `f_global`：**没有局部转角坐标**的单元（线性桁架、索、
    /// 壳、实体）端力本来就在全局节点分量下，长度也与 `local_u` 一致。
    /// 共旋梁柱 / 共旋桁架覆盖本方法，按**目标构形**（变形后）的局部轴输出；
    /// 变形后局部轴可由 [`Element::local_end_axes`] 取得。
    fn local_end_forces(&self, _ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        Ok(f_global.to_vec())
    }

    /// 端力所属的**目标构形局部轴**：返回行向量 `[u; v; w]`（每行是局部轴在
    /// 全局坐标中的方向余弦），`f_local = diag_block(T) · f_global` 中的
    /// `T` 即以这三个行向量为行。长度/自由度数仍与 [`Self::local_end_forces`]
    /// 一致。
    ///
    /// 返回 `None` 表示该单元的端力口径不是"变形后局部坐标系"（默认的全局节点
    /// 分量，或由单元类型固定的初始局部系；例如线性 `Frame3D` 的局部轴由初始
    /// 几何决定、不随构形变化）。
    ///
    /// 对返回 `Some(axes)` 的单元，反向还原全局节点分量：
    ///
    /// ```text
    /// f_global[blk*3 + k] = Σ_i axes[i][k] · f_local[blk*3 + i]
    ///                      = (Tᵀ · f_local)[blk*3 + k]
    /// ```
    ///
    /// （`blk` 为节点/转动分量块：3D 梁柱 4 块 × 3；2D 梁柱 2 块 × 3；
    /// 桁架只有 `2 × ndim` 个平动分量，仍只用 `axes` 的前 `ndim` 行/列）。
    fn local_end_axes(&self, _ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        Ok(None)
    }

    /// **线性化增量**端力（模态逐模恢复用）：把全局节点力增量 `f_global` 变换到
    /// 该单元的端力口径（局部坐标 / 全局节点分量），符号与 [`Self::local_end_forces`]
    /// 相同。
    ///
    /// 与 [`Self::local_end_forces`] 的区别：这里 `f_global` 是**线性化**内力增量
    /// `K_t(u_ref)·φ`（不是当前构形的非线性内力），因此实现**必须**忽略单元自身的
    /// 塑性/材料历史，只做几何变换（端部刚域、局部坐标旋转等）与自重扣除无关的
    /// 线性映射。默认实现直接调用 [`Self::local_end_forces`]；目前只有带材料状态、
    /// 且其 `local_end_forces` 会返回状态相关内力的单元（如 `Frame3DPlastic`）需要
    /// 覆盖此方法。
    fn linearized_local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        self.local_end_forces(ctx, f_global)
    }

    /// 单元自重在重力加速度 `g` 下分配到各节点的力（全局分量）。
    ///
    /// 同时用于生成集中质量（后续动力分析用）。
    fn self_weight(&self, ctx: &ElemCtx, _g: f64) -> Result<Vec<f64>> {
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    /// 集中质量（每节点的质量平均分配到其**平动**自由度上；分量号 0/1/2 为平动）。
    ///
    /// 用于后续的动力分析（`M u¨ + C u˙ + K u = F`）。
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    /// **设置试探状态**（非线性单元用；线性单元为空实现）。
    ///
    /// 非线性单元应在此处根据当前位移更新内部状态（应变、塑性内变量等），
    /// 后续 `tangent` 返回该试探状态的一致切线刚度与内力。
    ///
    /// 采用 `&self` + 内部可变性（`RefCell`）以保持现有装配路径不变。
    fn set_trial(&self, _ctx: &ElemCtx) -> Result<()> {
        Ok(())
    }

    /// **提交**试探状态（载荷步收敛后调用）。
    fn commit(&self) {}

    /// **回退**到上次提交的状态（该步不收敛时调用）。
    fn revert(&self) {}

    /// **清零**全部内变量（回到初始未受力状态）。
    ///
    /// 用途：同一个 `Model` 上要做多次独立分析时，先用 `Model::reset_state()`
    /// 清掉上一轮的塑性应变/损伤等状态，避免结果互相污染。
    fn reset(&self) {}

    /// 仅清除施工阶段注入的临时状态（如悬链线的阶段安装原长与阶段自重覆写），
    /// 让非阶段求解不会继承先前阶段求解留下的状态。
    fn clear_staged_state(&self) {}

    /// **几何（初应力）刚度** `K_g`：由当前位移算出的单元内力状态决定。
    ///
    /// 用于**线性特征值屈曲**：先在参考荷载工况下求出位移与内力，
    /// 再由 `K_g` 组装整体几何刚度，解 `(K + λ·K_g)φ = 0`。
    ///
    /// 默认实现返回"不支持"，不支持的单元在屈曲分析中会被明确报错，
    /// 避免静默地忽略其几何刚度。
    fn geometric_stiffness(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        let _ = self.id();
        Err(FemError::NotImplemented("该单元未实现几何刚度（屈曲分析）"))
    }

    /// 该单元**被释放**的局部自由度标记（长度 = 单元自由度，`true` = 释放）。
    ///
    /// 释放意味着该自由度的内力（力矩）恒为零。
    fn released_dofs(&self) -> Vec<bool> {
        vec![false; self.n_local()]
    }

    /// 结合节点坐标 `coords`，返回该单元在**全局坐标系**下被完全释放的自由度标记。
    ///
    /// 当局部轴与全局轴存在旋转（如 SAP2000 水平梁 `v=+Z, w=-Y` 或竖柱 `u=+Z`）时，
    /// 仅靠局部索引会错把全局 `ry`/`rz` 或 `ux`/`uz` 标成释放，进而引起约束失配与奇异。
    /// 全局轴 `g` 被释放当且仅当该轴在所有非零局部方向分量上均被释放。
    fn released_global_dofs(&self, _coords: &[[f64; 3]]) -> Result<Vec<bool>> {
        Ok(self.released_dofs())
    }

    /// 用**每端位掩码**设置端部释放（`release_i` / `release_j`）。
    ///
    /// 位定义由单元类型解释：`frame3d` 为
    /// [`Releases3D::bits`](crate::element::frame3d::Releases3D::bits)
    /// （bit 0..5 = `ux, uy, uz, rx, ry, rz`，每端 6 个独立开关）。
    ///
    /// 默认实现**显式报 `NOT_IMPLEMENTED`**（不是静默忽略）：避免 wasm 层
    /// `setFrame3DReleases` 对不支持释放的单元"看起来成功"。
    /// 实现方应在失败时保持原状态不变（不留下半改的释放集）。
    fn set_release_bits(&mut self, _release_i: u32, _release_j: u32) -> Result<()> {
        Err(FemError::NotImplemented(
            "该单元类型不支持端部释放位掩码（只有 frame3d 支持每端 6 个独立释放开关）",
        ))
    }

    /// **单元端部位移**（长度 = [`Element::n_local`]()，顺序与
    /// [`ElemCtx::local_u`] 一致）。
    ///
    /// 对**有独立局部坐标/端部释放**的单元（2D/3D 框架），这是局部坐标下的
    /// 构件端面位移/转角，并且**被释放自由度的分量是回代得到的实际值 `u_b`**
    /// （由 `K_bb·u_b = f_b − K_ba·u_a` 回代，与释放端力为零严格配套）。
    /// 结果出口见 [`crate::analysis::LinearResult::element_end_displacements`]。
    ///
    /// 对没有局部转角坐标的单元（桁架、共旋、壳、实体），默认实现返回
    /// [`ElemCtx::local_u`]（**全局节点分量**）—— 它们的端部位移就是节点位移。
    ///
    /// ⚠️ 被释放的**节点**自由度不进入方程组，`LinearResult::displacements`
    /// 上该分量恒为 0；画变形图/内力图必须用本方法（或模型层出口），
    /// 否则铰接端的转角会全部画成 0。
    fn end_displacements(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(ctx.local_u())
    }
}

pub(crate) fn validate_positive(label: &str, id: u32, field: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FemError::Invalid(format!(
            "{label} {id} 的参数 {field} 必须为正的有限值（实际 {value}）"
        )));
    }
    Ok(())
}

pub(crate) fn validate_poisson(label: &str, id: u32, nu: f64) -> Result<()> {
    if !nu.is_finite() || nu <= -1.0 || nu >= 0.5 {
        return Err(FemError::Invalid(format!(
            "{label} {id} 的泊松比 ν 必须在 (-1, 0.5) 内（实际 {nu}）"
        )));
    }
    Ok(())
}
