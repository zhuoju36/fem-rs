//! **P4.2 共旋纯板 / 纯膜**（`plate4_corotational` / `membrane4_corotational`）。
//!
//! ## 为什么是薄类型
//!
//! 几何非线性（大位移、大转动、小应变）的共旋框架已在
//! [`Shell4Corotational`](super::shell4_corotational::Shell4Corotational) 里实现：
//! 参考局部系 + 节点旋转四元数平均 + 矩阵对数度量 + `BᵀKB` 一致切线。纯板/纯膜
//! 只需要把局部刚度换成 [`ShellBehavior::Plate`] / [`ShellBehavior::Membrane`]
//! 的行为（完整壳去掉膜、或去掉弯曲/剪切/钻孔），**不复制**任何积分/共旋代码。
//!
//! 与线性 [`Plate4`](super::plate_membrane::Plate4) / [`Membrane4`] 的关系：
//!
//! | | 线性 `Plate4`/`Membrane4` | 本模块（共旋） |
//! |---|---|---|
//! | 线性静力 | ✅ | ✅（零构形切线 = 线性刚度） |
//! | 非线性静力 / 弧长 | ❌ `NOT_IMPLEMENTED` | ✅ |
//! | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | 模态 ✅，其余 ❌ | ❌（消息点名） |
//! | 倾斜面方向约束 | ✅（自动结点局部基，P4.2） | ✅（同一套自动基） |
//! | 温度 | 板梯度 / 膜均匀升温 | ❌ `NOT_IMPLEMENTED`（共旋下温度客观性未实现） |
//!
//! ## 零刚度方向与自动局部基
//!
//! 共旋纯板/纯膜在**局部**仍然精确没有膜刚度（板）或弯曲刚度（膜），因此
//! 全局切线在对应方向上是零刚度。非线性静力 / 弧长法用
//! [`crate::analysis::nonlinear_auto_constrained`] 把这些方向隐式固定 —— 与线性
//! 静力的"零刚度自动约束"同一口径。倾斜面的结点由内核按面法向自动生成局部基
//! （P4.2），因此 `plate4` 的局部 `u,v,θz` / `membrane4` 的 `w,θx,θy,θz`
//! 在任意平面朝向下都能被正确识别。
//!
//! ## 已知局限（继承共旋壳）
//!
//! 局部仍是小应变；应变 > 1% 量级不再可信；平均旋转接近 180° 时退化为节点 1
//! 的旋转；翘曲单元按投影平面理想化（纯板/纯膜**显式拒绝**翘曲面）；几何项用
//! 数值差分（相对 `1e-6`），只影响收敛路径不影响收敛终点。详见
//! [`Shell4Corotational`](super::shell4_corotational::Shell4Corotational) 模块文档。

use super::shell3::Shell3Behavior;
use super::shell3_corotational::Shell3Corotational;
use super::shell4::ShellBehavior;
use super::shell4_corotational::Shell4Corotational;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::Orthotropic2D;
use crate::shell_stress::ShellElementStress;

/// **共旋纯板（P4.2）**：4 节点，每节点 6 自由度；几何非线性下只有弯曲 + 横向剪切
/// （局部膜刚度为精确 0，由零刚度自动约束处理）。
#[derive(Debug, Clone)]
pub struct Plate4Corotational {
    inner: Shell4Corotational,
}

impl Plate4Corotational {
    /// 新建共旋纯板（`nodes` 按 1→2→3→4 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell4Corotational::new(id, nodes, e, nu, thickness)
                .with_behavior(ShellBehavior::Plate),
        }
    }

    /// 材料密度（自重 / 集中质量用；按参考构形投影面积分配）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 法向均布压力 `q3`（N/m²，正沿**初始**局部 `+n`；死荷载）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.inner = self.inner.with_pressure(q);
        self
    }

    /// 钻孔人工刚度因子（纯板不保留钻孔刚度；保留接口与共旋壳一致）。
    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.inner = self.inner.with_drilling_factor(f);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 设置正交各向异性横向剪切模量 `(G13, G23)`（Pa，沿材料主轴 1/2 方向）。
    pub fn with_transverse_shear(mut self, g13: f64, g23: f64) -> Self {
        self.inner = self.inner.with_transverse_shear(g13, g23);
        self
    }

    /// 内层共旋实现（诊断/测试用；`behavior` 固定为 `Plate`）。
    pub fn shell(&self) -> &Shell4Corotational {
        &self.inner
    }
}

impl Element for Plate4Corotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(<crate::element::shell4_corotational::Shell4Corotational as crate::element::Element>::stiffness_signature(&self.inner))
            .finish()
    }
    fn id(&self) -> u32 {
        self.inner.id()
    }
    fn node_ids(&self, out: &mut Vec<u32>) {
        self.inner.node_ids(out)
    }
    fn comps(&self) -> &[usize] {
        self.inner.comps()
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn is_corotational_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.check_pure_model(model)
    }
    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        self.inner.recover_shell_stress(ctx)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.inner.tangent(ctx)
    }
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.equivalent_nodal_loads(ctx)
    }
    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.nonlinear_equivalent_nodal_loads(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        self.inner.set_membrane_load(q1, q2)
    }
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        self.inner.set_pressure(q)
    }
    fn clear_loads(&mut self) -> Result<()> {
        self.inner.clear_loads()
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }
    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变的客观性（随刚体转动不变的\
             局部热应变）尚未实现，内核不静默忽略。请用线性 plate4 的温度梯度 / \
             shell4 的温度荷载做热分析，或等待后续阶段",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变未实现（不静默忽略）",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        self.inner
            .set_orthotropic_2d(ortho, mat_angle_rad, transverse_shear)
    }
}

/// **共旋纯膜（P4.2）**：4 节点，每节点 6 自由度；几何非线性下只有面内（膜）刚度
/// （局部弯曲/剪切/钻孔刚度为精确 0，由零刚度自动约束处理）。
#[derive(Debug, Clone)]
pub struct Membrane4Corotational {
    inner: Shell4Corotational,
}

impl Membrane4Corotational {
    /// 新建共旋纯膜（`nodes` 按 1→2→3→4 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell4Corotational::new(id, nodes, e, nu, thickness)
                .with_behavior(ShellBehavior::Membrane),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 局部面内均布牵引 `(q1, q2)`（N/m²，沿初始局部 `e1/e2`；死荷载）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.inner = self.inner.with_membrane_load(q1, q2);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层共旋实现（诊断/测试用；`behavior` 固定为 `Membrane`）。
    pub fn shell(&self) -> &Shell4Corotational {
        &self.inner
    }
}

impl Element for Membrane4Corotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(<crate::element::shell4_corotational::Shell4Corotational as crate::element::Element>::stiffness_signature(&self.inner))
            .finish()
    }
    fn id(&self) -> u32 {
        self.inner.id()
    }
    fn node_ids(&self, out: &mut Vec<u32>) {
        self.inner.node_ids(out)
    }
    fn comps(&self) -> &[usize] {
        self.inner.comps()
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn is_corotational_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.check_pure_model(model)
    }
    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        self.inner.recover_shell_stress(ctx)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.inner.tangent(ctx)
    }
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.equivalent_nodal_loads(ctx)
    }
    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.nonlinear_equivalent_nodal_loads(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        self.inner.set_membrane_load(q1, q2)
    }
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        self.inner.set_pressure(q)
    }
    fn clear_loads(&mut self) -> Result<()> {
        self.inner.clear_loads()
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }
    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变的客观性尚未实现，\
             内核不静默忽略。请用线性 membrane4 的均匀升温（唯一支持的纯膜温度分量）\
             做热分析，面内非均匀温度/温度梯度对纯膜本来就没有传力路径",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变未实现（不静默忽略）",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        self.inner
            .set_orthotropic_2d(ortho, mat_angle_rad, transverse_shear)
    }
}

// ==========================================================================
// P4.2b：共旋三角板 `Plate3Corotational` / 共旋三角膜 `Membrane3Corotational`
// ==========================================================================

/// **共旋三角板（P4.2b）**：3 节点，每节点 6 自由度；几何非线性下只有
/// **DKT 弯曲**（局部膜刚度为精确 0，由零刚度自动约束处理）。
///
/// 与 [`Plate4Corotational`] 的关系：同一套共旋框架
/// （[`Shell3Corotational`] 复用 `shell4_corotational` 的参考系 / 四元数平均 /
/// 矩阵对数 / `J_l⁻¹` 助手），只把局部刚度换成 **DKT 三角弯曲**；分析路径、
/// 荷载（死荷载）、质量与门禁与 [`Plate4Corotational`] 完全一致。
///
/// * 线性静力（零构形切线）≈ 线性 `plate3`；
/// * 非线性静力 / 弧长法 ✅；模态/屈曲/P-Δ/时程/施工阶段 ❌；
/// * 温度 ❌ `NOT_IMPLEMENTED`（共旋下温度自由应变的客观性未实现）；
/// * 倾斜面：自动结点局部基（局部 `u,v,θz` 零刚度分量隐式固定）。
#[derive(Debug, Clone)]
pub struct Plate3Corotational {
    inner: Shell3Corotational,
}

impl Plate3Corotational {
    /// 新建共旋三角板（`nodes` 按 1→2→3 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell3Corotational::new(id, nodes, e, nu, thickness)
                .with_behavior(Shell3Behavior::Plate),
        }
    }

    /// 材料密度（自重 / 集中质量用；按参考构形面积分配）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 法向均布压力 `q3`（N/m²，正沿**初始**局部 `+n`；死荷载）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.inner = self.inner.with_pressure(q);
        self
    }

    /// 钻孔人工刚度因子（纯板不保留钻孔刚度；保留接口与共旋壳一致）。
    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.inner = self.inner.with_drilling_factor(f);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层共旋实现（诊断/测试用；`behavior` 固定为 `Plate`）。
    pub fn shell(&self) -> &Shell3Corotational {
        &self.inner
    }
}

impl Element for Plate3Corotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(<crate::element::shell3_corotational::Shell3Corotational as crate::element::Element>::stiffness_signature(&self.inner))
            .finish()
    }
    fn id(&self) -> u32 {
        self.inner.id()
    }
    fn node_ids(&self, out: &mut Vec<u32>) {
        self.inner.node_ids(out)
    }
    fn comps(&self) -> &[usize] {
        self.inner.comps()
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn is_corotational_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.check_pure_model(model)
    }
    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        self.inner.recover_shell_stress(ctx)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.inner.tangent(ctx)
    }
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.equivalent_nodal_loads(ctx)
    }
    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.nonlinear_equivalent_nodal_loads(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        self.inner.set_membrane_load(q1, q2)
    }
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        self.inner.set_pressure(q)
    }
    fn clear_loads(&mut self) -> Result<()> {
        self.inner.clear_loads()
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }
    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变的客观性尚未实现，内核不静默\
             忽略。请用线性 plate3 的温度梯度做热分析，或等待后续阶段",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变未实现（不静默忽略）",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        self.inner
            .set_orthotropic_2d(ortho, mat_angle_rad, transverse_shear)
    }
}

/// **共旋三角膜（P4.2b）**：3 节点，每节点 6 自由度；几何非线性下只有
/// **CST 面内**刚度（局部弯曲/钻孔刚度为精确 0，由零刚度自动约束处理）。
#[derive(Debug, Clone)]
pub struct Membrane3Corotational {
    inner: Shell3Corotational,
}

impl Membrane3Corotational {
    /// 新建共旋三角膜（`nodes` 按 1→2→3 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell3Corotational::new(id, nodes, e, nu, thickness)
                .with_behavior(Shell3Behavior::Membrane),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 局部面内均布牵引 `(q1, q2)`（N/m²，沿初始局部 `e1/e2`；死荷载）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.inner = self.inner.with_membrane_load(q1, q2);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层共旋实现（诊断/测试用；`behavior` 固定为 `Membrane`）。
    pub fn shell(&self) -> &Shell3Corotational {
        &self.inner
    }
}

impl Element for Membrane3Corotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(<crate::element::shell3_corotational::Shell3Corotational as crate::element::Element>::stiffness_signature(&self.inner))
            .finish()
    }
    fn id(&self) -> u32 {
        self.inner.id()
    }
    fn node_ids(&self, out: &mut Vec<u32>) {
        self.inner.node_ids(out)
    }
    fn comps(&self) -> &[usize] {
        self.inner.comps()
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn is_corotational_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.check_pure_model(model)
    }
    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        self.inner.recover_shell_stress(ctx)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.inner.tangent(ctx)
    }
    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.equivalent_nodal_loads(ctx)
    }
    fn nonlinear_equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.nonlinear_equivalent_nodal_loads(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        self.inner.set_membrane_load(q1, q2)
    }
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        self.inner.set_pressure(q)
    }
    fn clear_loads(&mut self) -> Result<()> {
        self.inner.clear_loads()
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }
    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变的客观性尚未实现，内核不静默\
             忽略。请用线性 membrane3 的均匀升温做热分析",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变未实现（不静默忽略）",
            self.inner.behavior.label(),
            self.inner.id
        )))
    }
    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        self.inner
            .set_orthotropic_2d(ortho, mat_angle_rad, transverse_shear)
    }
}
