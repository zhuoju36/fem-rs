//! **普通壳 / 板 / 膜的面内应力恢复**。
//!
//! 本模块为 `Shell4` / `Shell3`、纯板 `Plate4` / `Plate3`、纯膜
//! `Membrane4` / `Membrane3` 及其共旋版本提供统一的**局部面内应力结果**。
//! 张拉膜 `TensionMembrane4` 有专门的 [`crate::element::tension_membrane`] 结果，
//! 不在本入口内；三维实体见 [`crate::solid_stress`]。
//!
//! ## 口径
//!
//! * **局部轴**：每个单元结果带 `local_axes = [e1, e2, e3]`（行 = 局部轴在全局
//!   中的方向）。线性单元用与刚度/膜应力相同的 SAP 面局部轴（含
//!   `local_angle`）；共旋单元用**当前共旋局部轴** `R_c = R₀·R_fitᵀ`。分量
//!   `[σ11, σ22, σ12]` 均在该局部系中，`e3` 为单元法向（节点顺序右手定则）。
//! * **符号与单位**：拉为正；应变/应力 Pa，膜力 `N = σ·t` 为 N/m，弯矩
//!   `M` 为 N·m/m（数值上等于 N）。`M` 的正号与单元曲率 `κ` 同号：`M = D_b·κ`。
//! * **厚度方向**：`z = +t/2` 为局部 `+e3` 一侧（“上表面”），
//!   `z = −t/2` 为“下表面”。面内应力沿厚度线性分布：
//!
//!   ```text
//!   σ(z) = σ_membrane + z·κ·D_plane
//!        = N/t + (12·z/t³)·M
//!   σ_top    = N/t + 6M/t²
//!   σ_bottom = N/t − 6M/t²
//!   ```
//!
//!   纯膜没有弯曲项、纯板没有膜项：此时相应字段是 `None`（**不是 0**）；
//!   上/下表面应力仍由存在的项给出。`has_membrane` / `has_bending` 显式标明
//!   单元的构成。
//! * **温度与初应变**：膜应力扣掉自由热应变 `α·Δt` 与面内初始应变 `ε0`；
//!   表面应力中的弯曲项扣掉自由热曲率 `κ0 = α·ΔT_g/t`（与单元刚度/温度
//!   荷载同一套符号，见 `shell4` / `shell3` 模块文档）。
//! * **积分点**：
//!   - 四边形：2×2 Gauss 点（`ξ,η = ±1/√3`），另给参数原点 `(0,0)` 的代表值；
//!   - 三角形完整壳/板：DKT 弯曲的 3 个积分点（面积坐标
//!     `(1/6,1/6)`, `(2/3,1/6)`, `(1/6,2/3)`，对应 `ξ=L1, η=L2`）；
//!     三角形纯膜只有 CST 常应变一个值（重心 `(1/3,1/3)`）；
//!   - `centroid`：四边形在 `(0,0)`；三角形在面积重心 `(1/3,1/3)`。
//! * **von Mises**：面内应力按平面应力计算
//!   `σ_vm = √(σ11² − σ11·σ22 + σ22² + 3·σ12²)`，分别给出上/下表面值。
//!
//! ## 错误（显式，不静默）
//!
//! * 位移长度 ≠ `Model::n_dofs()` → `DIMENSION_MISMATCH`；
//! * 模型里没有任何壳/板/膜单元 → `INVALID_MODEL`（不返回空表）；
//! * 单元退化 / 厚度非法 → 由各单元显式报错。
//!
//! 非该类单元（框架、实体、张拉膜、弹簧等）被跳过；返回顺序 =
//! `Model::elements` 顺序。

use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;

/// 壳/板/膜单元类型标签。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShellElementKind {
    /// 4 节点完整平壳。
    Shell4,
    /// 3 节点完整平壳。
    Shell3,
    /// 4 节点纯板。
    Plate4,
    /// 4 节点纯膜。
    Membrane4,
    /// 3 节点纯板。
    Plate3,
    /// 3 节点纯膜。
    Membrane3,
    /// 共旋 4 节点完整壳。
    Shell4Corotational,
    /// 共旋 3 节点完整壳。
    Shell3Corotational,
    /// 共旋 4 节点纯板。
    Plate4Corotational,
    /// 共旋 4 节点纯膜。
    Membrane4Corotational,
    /// 共旋 3 节点纯板。
    Plate3Corotational,
    /// 共旋 3 节点纯膜。
    Membrane3Corotational,
}

impl ShellElementKind {
    /// 稳定字符串标签（与 sidecar 的元素类型词表同口径，用连字符）。
    pub fn as_str(self) -> &'static str {
        match self {
            ShellElementKind::Shell4 => "shell4",
            ShellElementKind::Shell3 => "shell3",
            ShellElementKind::Plate4 => "plate4",
            ShellElementKind::Membrane4 => "membrane4",
            ShellElementKind::Plate3 => "plate3",
            ShellElementKind::Membrane3 => "membrane3",
            ShellElementKind::Shell4Corotational => "shell4-corotational",
            ShellElementKind::Shell3Corotational => "shell3-corotational",
            ShellElementKind::Plate4Corotational => "plate4-corotational",
            ShellElementKind::Membrane4Corotational => "membrane4-corotational",
            ShellElementKind::Plate3Corotational => "plate3-corotational",
            ShellElementKind::Membrane3Corotational => "membrane3-corotational",
        }
    }
}

impl std::fmt::Display for ShellElementKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 一个壳/板/膜面内应力点。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellStressPoint {
    /// 自然坐标 `ξ`（四边形：等参坐标 ∈ [-1,1]；三角形：面积坐标 `L1`）。
    pub xi: f64,
    /// 自然坐标 `η`（四边形：等参坐标 ∈ [-1,1]；三角形：面积坐标 `L2`）。
    pub eta: f64,
    /// 中面膜应力 `[σ11, σ22, σ12]`（Pa，拉为正）。
    ///
    /// 纯板没有膜刚度，此项为 `None`（不是 0）。
    pub membrane: Option<[f64; 3]>,
    /// 膜力 `[N11, N22, N12]`（N/m），`N = σ_membrane·t`。
    ///
    /// 纯板为 `None`。
    pub membrane_forces: Option<[f64; 3]>,
    /// 弯矩 `[M11, M22, M12]`（N·m/m）。
    ///
    /// 纯膜没有弯曲刚度，此项为 `None`（不是 0）。
    pub bending_moments: Option<[f64; 3]>,
    /// 上表面（局部 `+e3` 侧，`z=+t/2`）面内应力 `[σ11, σ22, σ12]`（Pa）。
    pub sigma_top: [f64; 3],
    /// 下表面（局部 `−e3` 侧，`z=−t/2`）面内应力 `[σ11, σ22, σ12]`（Pa）。
    pub sigma_bottom: [f64; 3],
    /// 上表面面内 von Mises 应力（Pa）。
    pub von_mises_top: f64,
    /// 下表面面内 von Mises 应力（Pa）。
    pub von_mises_bottom: f64,
}

/// 一个壳/板/膜单元的面内应力结果。
#[derive(Debug, Clone, PartialEq)]
pub struct ShellElementStress {
    /// 单元编号（`Element::id()`）。
    pub element: u32,
    /// 单元类型。
    pub kind: ShellElementKind,
    /// 板厚 `t`（m）。
    pub thickness: f64,
    /// 局部轴（行 = `e1, e2, e3` 在全局中的方向）。
    pub local_axes: [[f64; 3]; 3],
    /// 是否含膜（面内）刚度。
    pub has_membrane: bool,
    /// 是否含弯曲刚度。
    pub has_bending: bool,
    /// 积分点应力。
    pub points: Vec<ShellStressPoint>,
    /// 代表点（重心/参数原点）应力。
    pub centroid: ShellStressPoint,
}

/// 平面应力状态的 von Mises 等效应力（Pa）。
pub fn von_mises_plane(stress: &[f64; 3]) -> f64 {
    let (s11, s22, s12) = (stress[0], stress[1], stress[2]);
    (s11 * s11 - s11 * s22 + s22 * s22 + 3.0 * s12 * s12).sqrt()
}

/// 由膜应力（Pa）与弯矩（N·m/m）组装一个结果点。
///
/// `membrane`/`bending_moments` 的 `None` 表示该单元没有对应刚度，输出字段
/// 也保持 `None`，上/下表面只叠加存在的项。
pub(crate) fn assemble_shell_point(
    xi: f64,
    eta: f64,
    thickness: f64,
    membrane: Option<[f64; 3]>,
    bending_moments: Option<[f64; 3]>,
) -> ShellStressPoint {
    let t = thickness;
    let membrane_forces = membrane.map(|m| [m[0] * t, m[1] * t, m[2] * t]);
    let mut top = [0.0f64; 3];
    let mut bottom = [0.0f64; 3];
    if let Some(m) = membrane {
        for i in 0..3 {
            top[i] += m[i];
            bottom[i] += m[i];
        }
    }
    if let Some(m) = bending_moments {
        let f = 6.0 / (t * t);
        for i in 0..3 {
            top[i] += f * m[i];
            bottom[i] -= f * m[i];
        }
    }
    ShellStressPoint {
        xi,
        eta,
        membrane,
        membrane_forces,
        bending_moments,
        sigma_top: top,
        sigma_bottom: bottom,
        von_mises_top: von_mises_plane(&top),
        von_mises_bottom: von_mises_plane(&bottom),
    }
}

/// 校验厚度为正且有限（应力恢复需要除以 `t²`）。
pub(crate) fn validate_shell_thickness(id: u32, label: ShellElementKind, t: f64) -> Result<()> {
    if !t.is_finite() || t <= 0.0 {
        return Err(FemError::Invalid(format!(
            "{label} {id}: 厚度 t 必须为正的有限值，实际 {t}"
        )));
    }
    Ok(())
}

impl Model {
    /// 由**全局位移**恢复所有壳/板/膜单元的面内应力。
    ///
    /// 覆盖 `shell4` / `shell3` / `plate4` / `membrane4` / `plate3` / `membrane3`
    /// 及各自的共旋版本。返回顺序 = [`Model::elements`] 顺序，其它单元被跳过；
    /// **若模型里没有任何适用的壳/板/膜单元，返回 `INVALID_MODEL` 错误**
    /// （不产生空表）。位移长度必须等于 [`Model::n_dofs`]。
    ///
    /// 口径、局部轴、厚度方向与单位见本模块文档。该恢复是位移的单值函数
    /// （不含历史变量），因此同一位移向量用于线性/非线性/时程以及逐步输出
    /// 时结果一致。
    pub fn shell_stresses(&self, u: &[f64]) -> Result<Vec<ShellElementStress>> {
        let n = self.n_dofs();
        if u.len() != n {
            return Err(FemError::Dimension(format!(
                "壳/膜面内应力恢复：位移向量长度 {} 与模型自由度数 {n} 不符",
                u.len()
            )));
        }
        let mut out = Vec::new();
        for element in &self.elements {
            let coords = self.element_coords(element.as_ref())?;
            let dof_index = self.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u,
                dof_index: &dof_index,
            };
            if let Some(s) = element.recover_shell_stress(&ctx)? {
                out.push(s);
            }
        }
        if out.is_empty() {
            return Err(FemError::Invalid(
                "壳/膜面内应力恢复：模型中没有壳/板/膜单元（shell4/shell3/plate4/\
                 membrane4/plate3/membrane3 及其共旋版本）"
                    .into(),
            ));
        }
        Ok(out)
    }
}
