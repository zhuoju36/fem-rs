//! 三维实体单元的**应力恢复**（P5.1）。
//!
//! ## 接口
//!
//! ```rust
//! use fem_core::analysis::{solve_linear, Loads};
//! # use fem_core::element::continuum::Hex8;
//! # use fem_core::model::Model;
//! # let mut m = Model::new(3);
//! # for (i, p) in [[0.0,0.0,0.0],[1.0,0.0,0.0],[1.0,1.0,0.0],[0.0,1.0,0.0],
//! #                [0.0,0.0,1.0],[1.0,0.0,1.0],[1.0,1.0,1.0],[0.0,1.0,1.0]]
//! #     .iter().enumerate() { m.add_node(i as u32 + 1, *p).unwrap(); }
//! # m.add_element(Box::new(Hex8::new(1, [1,2,3,4,5,6,7,8], 200e9, 0.3))).unwrap();
//! # for n in 1..=4u32 { m.fix(n, &[0,1,2]).unwrap(); }
//! # let r = solve_linear(&m, &Loads::new()).unwrap();
//! let stresses = m.solid_stresses(&r.displacements).unwrap();
//! let s = &stresses[0];
//! // 分量为 [σxx, σyy, σzz, τxy, τyz, τzx]（Pa，拉为正）
//! let sigma_xx = s.centroid.sigma[0];
//! # let _ = sigma_xx;
//! ```
//!
//! ## 约定
//!
//! * **分量顺序**：`[σxx, σyy, σzz, τxy, τyz, τzx]`，与材料矩阵
//!   [`crate::material::d_solid`] 的工程应变顺序 `[εx, εy, εz, γxy, γyz, γzx]`
//!   一一对应；**拉为正**，单位 Pa（与 `e` 同单位）。
//! * **积分点**：
//!   - `Hex8` —— `2×2×2` Gauss（**与刚度积分同一套点与顺序**，
//!     即 `element::continuum` 的 `HEX_GAUSS8`），`xi/eta/zeta` 为参数坐标
//!     （∈ [-1,1]）；
//!   - `Tet4` —— 常应变单元只有 1 个值，`points` 长度为 1，参数坐标取体积
//!     重心 `(1/4, 1/4, 1/4)`。
//! * **`centroid`**：另在单元参数原点 `(0,0,0)` 处计算一次，供"每单元一个代表
//!   应力"的云图/表格使用。`Hex8` 在非均匀应力下 `centroid` 是中心插值；
//!   `Tet4` 因常应变与积分点值相同。
//! * **von Mises**：
//!   `σ_vm = √[½((σx−σy)²+(σy−σz)²+(σz−σx)²) + 3(τxy²+τyz²+τzx²)]`。
//!
//! ## 材料非线性实体（P5.2b）
//!
//! `hex8_j2`（J2 弹塑性，`Element::is_material_solid`）也走本入口，但它的应力
//! **不是** `D·ε` 的弹性预测，而是用**已提交塑性状态**做的返回映射
//! （见 [`crate::element::hex8_j2`] 模块文档"应力恢复"）：
//!
//! * 每个 [`SolidStressPoint`] 额外给出 `equivalent_plastic_strain`
//!   （等效塑性应变 `εp`；弹性点为 `Some(0.0)`，线弹性单元为 `None`）；
//! * 传入非线性求解的收敛位移时，应力与单元内力严格一致（逐位）；
//! * 弹塑性应力**路径相关**：传入任意位移不构成"位移 ⇒ 应力"的单值映射。
//!
//! ## 错误（显式，不静默）
//!
//! * 位移向量长度 ≠ `Model::n_dofs()` → `DIMENSION_MISMATCH`；
//! * 退化 Jacobian（零/负体积、结点顺序写反）→ `DEGENERATE_ELEMENT`，点名单元。
//!
//! 应力恢复**只**对 `Hex8` / `Tet4` / `Hex8J2` 生效；模型里其它单元被忽略
//! （不产生条目），返回顺序 = `Model::elements` 顺序。

use crate::element::continuum::{Hex8, Tet4, HEX_GAUSS8};
use crate::element::local_axes::euler_zyx_axes;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::material::sigma_solid;
use crate::model::Model;

/// 实体单元类型标签（与 `Model::elements` 中的具体单元对应）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolidElementKind {
    /// 8 节点六面体（2×2×2 Gauss）。
    Hex8,
    /// 4 节点常应变四面体（1 点）。
    Tet4,
    /// 8 节点六面体 **J2 弹塑性**（2×2×2 Gauss；状态相关，P5.2b）。
    Hex8J2,
}

impl SolidElementKind {
    /// 稳定字符串标签（wasm / 报表用）：`"hex8"` / `"tet4"`。
    pub fn as_str(self) -> &'static str {
        match self {
            SolidElementKind::Hex8 => "hex8",
            SolidElementKind::Tet4 => "tet4",
            SolidElementKind::Hex8J2 => "hex8_j2",
        }
    }
}

impl std::fmt::Display for SolidElementKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 一个应力点。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidStressPoint {
    /// 参数坐标 ξ（Hex8 ∈ [-1,1]；Tet4 体积坐标）。
    pub xi: f64,
    /// 参数坐标 η。
    pub eta: f64,
    /// 参数坐标 ζ。
    pub zeta: f64,
    /// `[σxx, σyy, σzz, τxy, τyz, τzx]`（Pa，拉为正）。
    pub sigma: [f64; 6],
    /// von Mises 等效应力（Pa）。
    pub von_mises: f64,
    /// **等效塑性应变** `εp`（无量纲）。
    ///
    /// * `None` —— 该单元类型没有塑性内变量（线弹性 `hex8` / `tet4`）；
    /// * `Some(0.0)` —— 弹塑性单元（`hex8_j2`）但该点仍处于弹性状态；
    /// * `Some(εp > 0)` —— 该点已屈服（`σ_vm = fy + H·εp`，等向硬化）。
    pub equivalent_plastic_strain: Option<f64>,
}

/// 一个实体单元的应力恢复结果。
#[derive(Debug, Clone, PartialEq)]
pub struct SolidElementStress {
    /// 单元编号（`Element::id()`）。
    pub element: u32,
    /// 单元类型。
    pub kind: SolidElementKind,
    /// 积分点应力（Hex8：8 个 Gauss 点；Tet4：1 个重心点）。
    pub points: Vec<SolidStressPoint>,
    /// 单元参数原点 `(0,0,0)` 处的代表应力。
    pub centroid: SolidStressPoint,
}

/// 一个**不能恢复应力**的实体单元（显式列出，不当作应力为零）。
///
/// 目前只有总 Lagrangian 的 `hex8_tl`：它的应力是第二 PK / 柯西应力，
/// 需要 push-forward 到当前构形，`solidStresses` 尚未接通；调用方必须把
/// 它列进 `solidStressesSkipped`，不能静默省略或补零。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolidStressSkip {
    /// 单元编号。
    pub element: u32,
    /// 单元类型标签（与侧车/协议一致：`"hex8-tl"`）。
    pub kind: &'static str,
}

impl SolidStressSkip {
    /// 人类可读的跳过原因说明（与 sidecar / WASM 统一口径）。
    pub fn reason(&self) -> &'static str {
        match self.kind {
            "hex8-tl" => {
                "hex8-tl 的应力恢复内核未接：总 Lagrangian 单元需要把第二 PK 应力 \
push-forward 到当前构形（σ = F·S·Fᵀ/J）并按单元输出，内核 solidStresses 暂只覆盖\
线性 hex8 / tet4 / hex8_j2。本单元没有应力结果，不是应力为零；需要大变形应力时请细化网格后用外部后处理。"
            }
            _ => "该实体单元暂未接通应力恢复内核；本单元没有应力结果，不是应力为零。",
        }
    }
}

/// von Mises 等效应力（Pa）。
pub fn von_mises(sigma: &[f64; 6]) -> f64 {
    let (sx, sy, sz) = (sigma[0], sigma[1], sigma[2]);
    let (txy, tyz, tzx) = (sigma[3], sigma[4], sigma[5]);
    (0.5 * ((sx - sy).powi(2) + (sy - sz).powi(2) + (sz - sx).powi(2))
        + 3.0 * (txy * txy + tyz * tyz + tzx * tzx))
        .sqrt()
}

/// `σ = D·(ε − ε0)` 由 `ε = B·u` 计算（`n` = 单元自由度数）。
///
/// `eps0` 是**无应力应变**（P5.2 的均匀温度 `α·Δt·[1,1,1,0,0,0]`）；机械应变
/// 要扣掉它，否则自由膨胀会报出虚假应力。无温度时 `eps0` 全零 ⇒ 结果与 P5.1
/// **逐位一致**。
fn stress_from_b(d: &[f64; 36], b: &[f64], n: usize, u_local: &[f64], eps0: &[f64; 6]) -> [f64; 6] {
    let mut strain = [0.0f64; 6];
    for (i, s) in strain.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (j, &uj) in u_local.iter().enumerate().take(n) {
            acc += b[i * n + j] * uj;
        }
        *s = acc - eps0[i];
    }
    sigma_solid(d, &strain)
}

fn rotate_stress_voigt(sigma: [f64; 6], angles: [f64; 3]) -> [f64; 6] {
    if angles == [0.0; 3] {
        return sigma;
    }
    let r = euler_zyx_axes(angles[0], angles[1], angles[2]);
    let t = [
        [sigma[0], sigma[3], sigma[5]],
        [sigma[3], sigma[1], sigma[4]],
        [sigma[5], sigma[4], sigma[2]],
    ];
    // σ_local = R · σ_global · Rᵀ
    let mut rt = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rt[i][j] = r[i][0] * t[0][j] + r[i][1] * t[1][j] + r[i][2] * t[2][j];
        }
    }
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = rt[i][0] * r[j][0] + rt[i][1] * r[j][1] + rt[i][2] * r[j][2];
        }
    }
    [
        out[0][0], out[1][1], out[2][2], out[0][1], out[1][2], out[2][0],
    ]
}

/// `Hex8` 的应力恢复：8 个 Gauss 点 + 参数原点代表点。
pub(crate) fn hex8_stress(hex: &Hex8, ctx: &ElemCtx) -> Result<SolidElementStress> {
    let d = hex.effective_d_solid()?;
    let ul = ctx.local_u();
    if ul.len() != 24 {
        return Err(FemError::Dimension(format!(
            "hex8 {} 的自由度数 {} 与 24 不符",
            hex.id,
            ul.len()
        )));
    }
    // 均匀温度的自由应变（无温度时全零，逐位兼容）
    let eps0 = hex.effective_thermal_strain()?;
    let mut points = Vec::with_capacity(HEX_GAUSS8.len());
    for &(xi, eta, zeta) in &HEX_GAUSS8 {
        let (b, _det) = hex.b_matrix(ctx, xi, eta, zeta)?;
        let sigma = rotate_stress_voigt(stress_from_b(&d, &b, 24, &ul, &eps0), hex.local_angles);
        points.push(SolidStressPoint {
            xi,
            eta,
            zeta,
            sigma,
            von_mises: von_mises(&sigma),
            equivalent_plastic_strain: None,
        });
    }
    let (b0, _det) = hex.b_matrix(ctx, 0.0, 0.0, 0.0)?;
    let sigma0 = rotate_stress_voigt(stress_from_b(&d, &b0, 24, &ul, &eps0), hex.local_angles);
    let centroid = SolidStressPoint {
        xi: 0.0,
        eta: 0.0,
        zeta: 0.0,
        sigma: sigma0,
        von_mises: von_mises(&sigma0),
        equivalent_plastic_strain: None,
    };
    Ok(SolidElementStress {
        element: hex.id,
        kind: SolidElementKind::Hex8,
        points,
        centroid,
    })
}

/// `Tet4` 的应力恢复：常应变 1 点（体积重心）+ 参数原点代表点。
pub(crate) fn tet4_stress(tet: &Tet4, ctx: &ElemCtx) -> Result<SolidElementStress> {
    let d = tet.effective_d_solid()?;
    let ul = ctx.local_u();
    if ul.len() != 12 {
        return Err(FemError::Dimension(format!(
            "tet4 {} 的自由度数 {} 与 12 不符",
            tet.id,
            ul.len()
        )));
    }
    let (b, _vol) = tet.b_matrix(ctx)?;
    let eps0 = tet.effective_thermal_strain()?;
    let sigma = rotate_stress_voigt(stress_from_b(&d, &b, 12, &ul, &eps0), tet.local_angles);
    let vm = von_mises(&sigma);
    Ok(SolidElementStress {
        element: tet.id,
        kind: SolidElementKind::Tet4,
        // 常应变：重心与参数原点相同；按约定 points 放体积重心 (1/4,1/4,1/4)。
        points: vec![SolidStressPoint {
            xi: 0.25,
            eta: 0.25,
            zeta: 0.25,
            sigma,
            von_mises: vm,
            equivalent_plastic_strain: None,
        }],
        centroid: SolidStressPoint {
            xi: 0.0,
            eta: 0.0,
            zeta: 0.0,
            sigma,
            von_mises: vm,
            equivalent_plastic_strain: None,
        },
    })
}

impl Model {
    /// 由**全局位移**恢复所有实体单元（`Hex8` / `Tet4` / `Hex8J2`）的应力。
    ///
    /// 返回顺序 = [`Model::elements`] 顺序，只包含实体单元（其它单元被跳过）。
    /// 位移长度必须等于 [`Model::n_dofs`]；长度不符 / 单元退化显式报错。
    ///
    /// 典型用法：
    ///
    /// ```text
    /// let r = solve_linear(&model, &loads)?;
    /// let stresses = model.solid_stresses(&r.displacements)?;
    /// for s in stresses {
    ///     println!("单元 {} 重心 σxx = {:.3e} Pa，σ_vm = {:.3e} Pa",
    ///              s.element, s.centroid.sigma[0], s.centroid.von_mises);
    /// }
    /// ```
    ///
    /// 分量顺序与单位见模块文档；拉为正。`Hex8J2` 用**已提交塑性状态**做返回
    /// 映射（不是弹性预测），并带出 `equivalent_plastic_strain`。
    pub fn solid_stresses(&self, u: &[f64]) -> Result<Vec<SolidElementStress>> {
        Ok(self.solid_stresses_with_skips(u)?.0)
    }

    /// 与 [`Model::solid_stresses`] 同一口径，同时给出**不能恢复应力**的实体单元
    /// 清单（目前是 `hex8_tl`）。
    ///
    /// 只返回实体单元：能恢复的进 `stresses`，明确未接通应力恢复的进
    /// `skipped`；其它单元（壳/杆/索/膜/……）两边都不出现。没有相关实体时
    /// 两个列表都为空。
    pub fn solid_stresses_with_skips(
        &self,
        u: &[f64],
    ) -> Result<(Vec<SolidElementStress>, Vec<SolidStressSkip>)> {
        let n = self.n_dofs();
        if u.len() != n {
            return Err(FemError::Dimension(format!(
                "实体应力恢复：位移向量长度 {} 与模型自由度数 {n} 不符",
                u.len()
            )));
        }
        let mut stresses = Vec::new();
        let mut skipped = Vec::new();
        for element in &self.elements {
            let coords = self.element_coords(element.as_ref())?;
            let dof_index = self.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u,
                dof_index: &dof_index,
            };
            if let Some(s) = element.recover_solid_stress(&ctx)? {
                stresses.push(s);
            } else if let Some(kind) = element.solid_stress_skip_kind() {
                skipped.push(SolidStressSkip {
                    element: element.id(),
                    kind,
                });
            }
        }
        Ok((stresses, skipped))
    }
}
