//! **P4.1 纯板 `Plate4` / 纯膜 `Membrane4`**：共享 [`Shell4`](super::shell4::Shell4)
//! 的局部系 / 积分 / 质量 / 荷载实现，只按 [`ShellBehavior`] 组装对应刚度项。
//!
//! ## 为什么是薄类型而不是复制单元
//!
//! 纯板 = 完整壳去掉膜 + 钻孔；纯膜 = 完整壳去掉弯曲/剪切 + 钻孔。被去掉的项
//! **完全不参与积分**（精确 0），不是乘一个小系数。膜/弯/剪的公式、局部系、
//! 质量、温度、荷载只维护一份（`shell4.rs`），这两个类型只负责：
//!
//! 1. 把行为固定为 `Plate` / `Membrane`（**不是**让用户在 `shell4` 上写开关）；
//! 2. 按类型拒绝非法荷载/温度分量；
//! 3. 在加入模型时校验 ndf 与轴对齐平面（P4.1 边界）。
//!
//! ## 能力边界（ADR-0029）
//!
//! | | `Plate4` | `Membrane4` |
//! |---|---|---|
//! | 刚度 | 弯曲 + 横向剪切 | 面内（膜） |
//! | 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` | ✅ |
//! | 法向压力 `q3` | ✅ | ❌ `INVALID_MODEL` |
//! | 均匀升温 `Δt` | ❌ `INVALID_MODEL` | ✅ |
//! | 温度梯度 `ΔT_g` | ✅ | ❌ `INVALID_MODEL` |
//! | 质量 | 同 shell4（平动集中质量） | 同 shell4 |
//! | 几何刚度 | ❌ `NOT_IMPLEMENTED` | ❌ `NOT_IMPLEMENTED` |
//! | 分析路径 | 线性静力 + 模态 | 线性静力 + 模态 |
//! | 面朝向 | **仅轴对齐平面** | **仅轴对齐平面** |
//!
//! 倾斜/翘曲面在 `Model::add_element`（`validate_model`）或装配时显式报
//! `INCLINED_SURFACE_NOT_SUPPORTED`，归 P4.2。
//!
//! 被抑制的局部自由度在轴对齐面上映射到确定的全局分量，由装配层
//! `analysis::assemble` 的**零刚度自动约束**处理（仅当该全局自由度没有其他
//! 刚度来源、无弹簧/MPC、且无外荷载/等效荷载时）。混合节点上其他单元提供
//! 刚度时**不**自动约束，板/膜对它贡献 0 —— 这是正确的"不参与另一方向受力"。

use super::shell3::{Shell3, Shell3Behavior};
use super::shell4::{Shell4, ShellBehavior};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::Orthotropic2D;
use crate::shell_stress::ShellElementStress;

/// **纯板单元（P4.1）**：4 节点，每节点 6 自由度；只有弯曲 + 横向剪切。
///
/// 纯板**没有**膜刚度、**没有**人工钻孔刚度：局部 `u, v, θz` 刚度为精确 0，
/// 由装配层零刚度自动约束处理（轴对齐面）。倾斜面显式拒绝（P4.2）。
#[derive(Debug, Clone)]
pub struct Plate4 {
    inner: Shell4,
}

impl Plate4 {
    /// 新建纯板单元（`nodes` 按 1→2→3→4 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell4::new(id, nodes, e, nu, thickness).with_behavior(ShellBehavior::Plate),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 法向均布压力 `q3`（N/m²，正值沿单元法向 +n）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.inner = self.inner.with_pressure(q);
        self
    }

    /// 线膨胀系数 `α`（1/K），供温度梯度使用。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.inner = self.inner.with_thermal_expansion(alpha);
        self
    }

    /// 温度状态：纯板**只接受**梯度 `dt_gradient`；非零均匀升温会在装配/校验时
    /// 显式报 `INVALID_MODEL`（裁决 5）。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.inner = self.inner.with_temperature(dt_uniform, dt_gradient);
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

    /// 内层完整壳实现（诊断/测试用；`behavior` 固定为 `Plate`）。
    pub fn shell(&self) -> &Shell4 {
        &self.inner
    }
}

impl Element for Plate4 {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(
                <crate::element::shell4::Shell4 as crate::element::Element>::stiffness_signature(
                    &self.inner,
                ),
            )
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
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.validate_model(model)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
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
    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.geometric_stiffness(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        self.inner.set_thermal_expansion(alpha)
    }
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        // 内层按 behavior=Plate 拒绝非零均匀升温；这里再给类型名。
        if dt_uniform != 0.0 {
            return Err(FemError::Invalid(format!(
                "plate4 {} 只接受温度梯度 ΔT_g，不接受均匀升温 Δt = {dt_uniform:.6e} K：\
                 纯板没有膜刚度，均匀升温不产生应力。纯板温度请只给 ΔT_g",
                self.inner.id()
            )));
        }
        self.inner.set_temperature(dt_uniform, dt_gradient)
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
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        // 内层按 behavior=Plate 拒绝；显式写在这里让错误消息点名 plate4。
        let _ = (q1, q2);
        Err(FemError::Invalid(format!(
            "plate4 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引没有传力路径。\
             纯板只接受法向压力 q3（pressure）",
            self.inner.id()
        )))
    }

    /// 纯板**没有膜自由度**（局部 `u/v` 刚度精确为 0），面内初应变没有传力
    /// 路径 —— 显式返回带原因的 `Err`，不静默接受。
    fn set_initial_strain_2d(&mut self, _ex: f64, _ey: f64, _gxy: f64) -> Result<()> {
        Err(FemError::Invalid(format!(
            "plate4 {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
             面内初应变没有传力路径。面内初应变请用 membrane4 / shell4 \
             （三角网格用 membrane3 / shell3）；纯板只接受温度梯度 ΔT_g",
            self.inner.id()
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

/// **纯膜单元（P4.1）**：4 节点，每节点 6 自由度；只有面内（膜）刚度。
///
/// 纯膜**没有**弯曲/横向剪切、**没有**人工钻孔刚度：局部 `w, θx, θy, θz`
/// 刚度为精确 0，由装配层零刚度自动约束处理（轴对齐面）。倾斜面显式拒绝。
#[derive(Debug, Clone)]
pub struct Membrane4 {
    inner: Shell4,
}

impl Membrane4 {
    /// 新建纯膜单元（`nodes` 按 1→2→3→4 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell4::new(id, nodes, e, nu, thickness).with_behavior(ShellBehavior::Membrane),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 局部面内均布牵引 `(q1, q2)`（N/m²，沿局部 `e1/e2`）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.inner = self.inner.with_membrane_load(q1, q2);
        self
    }

    /// 线膨胀系数 `α`（1/K），供均匀升温使用。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.inner = self.inner.with_thermal_expansion(alpha);
        self
    }

    /// 温度状态：纯膜**只接受**均匀升温 `dt_uniform`；非零温度梯度会在装配/校验时
    /// 显式报 `INVALID_MODEL`（裁决 5）。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.inner = self.inner.with_temperature(dt_uniform, dt_gradient);
        self
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（单元局部坐标，无量纲）。
    ///
    /// 非有限值在装配/求解时显式报 `INVALID_MODEL`；与温度**独立累加**。
    pub fn with_initial_strain_2d(mut self, ex: f64, ey: f64, gxy: f64) -> Self {
        self.inner = self.inner.with_initial_strain_2d(ex, ey, gxy);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层完整壳实现（诊断/测试用；`behavior` 固定为 `Membrane`）。
    pub fn shell(&self) -> &Shell4 {
        &self.inner
    }
}

impl Element for Membrane4 {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(
                <crate::element::shell4::Shell4 as crate::element::Element>::stiffness_signature(
                    &self.inner,
                ),
            )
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
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.validate_model(model)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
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
    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.geometric_stiffness(ctx)
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        self.inner.set_thermal_expansion(alpha)
    }
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if dt_gradient != 0.0 {
            return Err(FemError::Invalid(format!(
                "membrane4 {} 只接受均匀升温 Δt，不接受温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                 纯膜没有弯曲刚度，温度梯度不产生热弯矩。纯膜温度请只给 Δt",
                self.inner.id()
            )));
        }
        self.inner.set_temperature(dt_uniform, dt_gradient)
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
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        Element::set_membrane_load(&mut self.inner, q1, q2)
    }
    fn set_initial_strain_2d(&mut self, ex: f64, ey: f64, gxy: f64) -> Result<()> {
        Element::set_initial_strain_2d(&mut self.inner, ex, ey, gxy)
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
// P4.2b：三角板 `Plate3` / 三角膜 `Membrane3`
// ==========================================================================

/// **纯三角板单元（P4.2b）**：3 节点，每节点 6 自由度；只有 **DKT 弯曲**。
///
/// 与 [`Plate4`] 的关系：两者都是"完整壳去掉膜刚度 + 钻孔刚度"，局部刚度
/// 直接复用 [`Shell3`](super::shell3::Shell3) 的 DKT 块（3 点积分），
/// 行为由 [`Shell3Behavior::Plate`] 固定。纯三角板的局部 `u, v, θz` 刚度为
/// **精确 0**，由装配层的零刚度自动约束处理；倾斜平面（任意法向）由 P4.2
/// 的自动结点局部基处理，三角形恒为平面（无翘曲情形），零面积显式拒绝。
///
/// | 能力 | `Plate3` |
/// |---|---|
/// | 刚度 | DKT 弯曲（薄板；`κ = Db·M`，无横向剪切） |
/// | 面内牵引 `q1/q2` | ❌ `INVALID_MODEL` |
/// | 法向压力 `q3` | ✅（一致节点力 `q·A/3`） |
/// | 均匀升温 `Δt` | ❌ `INVALID_MODEL` |
/// | 温度梯度 `ΔT_g` | ✅（DKT 3 点积分的 `Bbᵀ·M0`） |
/// | 分析路径 | 线性静力 + 模态（几何非线性用 `plate3_corotational`） |
#[derive(Debug, Clone)]
pub struct Plate3 {
    inner: Shell3,
}

impl Plate3 {
    /// 新建纯三角板（`nodes` 按 1→2→3 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell3::new(id, nodes, e, nu, thickness).with_behavior(Shell3Behavior::Plate),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 法向均布压力 `q3`（N/m²，正值沿单元法向 +n）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.inner = self.inner.with_pressure(q);
        self
    }

    /// 线膨胀系数 `α`（1/K），供温度梯度使用。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.inner = self.inner.with_thermal_expansion(alpha);
        self
    }

    /// 温度状态：纯板**只接受**梯度 `dt_gradient`；非零均匀升温显式 `INVALID_MODEL`。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.inner = self.inner.with_temperature(dt_uniform, dt_gradient);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层三角壳实现（诊断/测试用；`behavior` 固定为 `Plate`）。
    pub fn shell(&self) -> &Shell3 {
        &self.inner
    }
}

impl Element for Plate3 {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(
                <crate::element::shell3::Shell3 as crate::element::Element>::stiffness_signature(
                    &self.inner,
                ),
            )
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
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.validate_model(model)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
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
    fn geometric_stiffness(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        Err(FemError::NotImplementedOwned(format!(
            "plate3 {} 没有几何刚度 K_g（纯板无膜内力，物理上为 0）：P4.2b 不支持\
             屈曲/P-Δ；几何非线性请用 plate3_corotational（增量加载），或改用 shell3/shell4",
            self.inner.id()
        )))
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        self.inner.set_thermal_expansion(alpha)
    }
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if dt_uniform != 0.0 {
            return Err(FemError::Invalid(format!(
                "plate3 {} 只接受温度梯度 ΔT_g，不接受均匀升温 Δt = {dt_uniform:.6e} K：\
                 纯板没有膜刚度，均匀升温不产生应力。纯板温度请只给 ΔT_g",
                self.inner.id()
            )));
        }
        self.inner.set_temperature(dt_uniform, dt_gradient)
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
    fn set_membrane_load(&mut self, _q1: f64, _q2: f64) -> Result<()> {
        Err(FemError::Invalid(format!(
            "plate3 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引没有传力路径。\
             纯板只接受法向压力 q3（pressure）",
            self.inner.id()
        )))
    }

    /// 纯板**没有膜自由度**（局部 `u/v` 刚度精确为 0），面内初应变没有传力
    /// 路径 —— 显式返回带原因的 `Err`，不静默接受。
    fn set_initial_strain_2d(&mut self, _ex: f64, _ey: f64, _gxy: f64) -> Result<()> {
        Err(FemError::Invalid(format!(
            "plate3 {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
             面内初应变没有传力路径。面内初应变请用 membrane3 / shell3 \
             （四边形网格用 membrane4 / shell4）；纯板只接受温度梯度 ΔT_g",
            self.inner.id()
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

/// **纯三角膜单元（P4.2b）**：3 节点，每节点 6 自由度；只有 **CST 面内刚度**。
///
/// 与 [`Membrane4`] 的关系：复用 [`Shell3`](super::shell3::Shell3) 的 CST 膜块
/// （1 点积分），行为固定为 [`Shell3Behavior::Membrane`]。纯三角膜的局部
/// `w, θx, θy, θz` 刚度为**精确 0**，由装配层零刚度自动约束处理；倾斜平面由
/// P4.2 自动结点局部基处理。
///
/// | 能力 | `Membrane3` |
/// |---|---|
/// | 刚度 | CST 常应变面内（薄/厚都适用，无弯曲） |
/// | 面内牵引 `q1/q2` | ✅（一致节点力 `(A/3)(q1 e1 + q2 e2)`） |
/// | 法向压力 `q3` | ❌ `INVALID_MODEL` |
/// | 均匀升温 `Δt` | ✅（全约束 `σ = −EαΔt/(1−ν)`） |
/// | 温度梯度 `ΔT_g` | ❌ `INVALID_MODEL` |
/// | 分析路径 | 线性静力 + 模态（面内几何非线性用 `membrane3_corotational`） |
#[derive(Debug, Clone)]
pub struct Membrane3 {
    inner: Shell3,
}

impl Membrane3 {
    /// 新建纯三角膜（`nodes` 按 1→2→3 右手定则给出法向）。
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            inner: Shell3::new(id, nodes, e, nu, thickness).with_behavior(Shell3Behavior::Membrane),
        }
    }

    /// 材料密度（自重 / 集中质量用）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.inner = self.inner.with_density(density);
        self
    }

    /// 局部面内均布牵引 `(q1, q2)`（N/m²，沿局部 `e1/e2`）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.inner = self.inner.with_membrane_load(q1, q2);
        self
    }

    /// 线膨胀系数 `α`（1/K），供均匀升温使用。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.inner = self.inner.with_thermal_expansion(alpha);
        self
    }

    /// 温度状态：纯膜**只接受**均匀升温 `dt_uniform`；非零梯度显式 `INVALID_MODEL`。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.inner = self.inner.with_temperature(dt_uniform, dt_gradient);
        self
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（单元局部坐标，无量纲）。
    ///
    /// 非有限值在装配/求解时显式报 `INVALID_MODEL`；与温度**独立累加**。
    pub fn with_initial_strain_2d(mut self, ex: f64, ey: f64, gxy: f64) -> Self {
        self.inner = self.inner.with_initial_strain_2d(ex, ey, gxy);
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.inner = self.inner.with_orthotropic(ortho, mat_angle_rad);
        self
    }

    /// 内层三角壳实现（诊断/测试用；`behavior` 固定为 `Membrane`）。
    pub fn shell(&self) -> &Shell3 {
        &self.inner
    }
}

impl Element for Membrane3 {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .u64(
                <crate::element::shell3::Shell3 as crate::element::Element>::stiffness_signature(
                    &self.inner,
                ),
            )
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
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.inner.validate_model(model)
    }
    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.inner.suppressed_global_comps(ctx, ndf)
    }
    fn is_plate_or_membrane(&self) -> bool {
        true
    }
    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.inner.face_frame(ctx)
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
    fn geometric_stiffness(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        Err(FemError::NotImplementedOwned(format!(
            "membrane3 {} 没有几何刚度 K_g（纯膜无横向位移，物理上为 0）：P4.2b 不支持\
             屈曲/P-Δ；几何非线性请用 membrane3_corotational（增量加载），或改用 shell3/shell4",
            self.inner.id()
        )))
    }
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.inner.self_weight(ctx, g)
    }
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.inner.lumped_mass(ctx)
    }
    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        self.inner.set_thermal_expansion(alpha)
    }
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if dt_gradient != 0.0 {
            return Err(FemError::Invalid(format!(
                "membrane3 {} 只接受均匀升温 Δt，不接受温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                 纯膜没有弯曲刚度，温度梯度不产生热弯矩。纯膜温度请只给 Δt",
                self.inner.id()
            )));
        }
        self.inner.set_temperature(dt_uniform, dt_gradient)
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
    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        Element::set_membrane_load(&mut self.inner, q1, q2)
    }
    fn set_initial_strain_2d(&mut self, ex: f64, ey: f64, gxy: f64) -> Result<()> {
        Element::set_initial_strain_2d(&mut self.inner, ex, ey, gxy)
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
