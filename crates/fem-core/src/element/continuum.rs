//! 连续体单元（P2）：`Quad4`、`Tri3`、`Hex8`、`Tet4`。
//!
//! 全部为**等参**线弹性单元，使用全局坐标下的切线刚度：
//!
//! ```text
//!   K = ∫ Bᵀ D B dV      f_int = K·u
//! ```
//!
//! * `Quad4` —— 4 节点双线性，2×2 Gauss，平面应力 / 平面应变（需厚度）
//! * `Tri3`  —— 3 节点常应变，1 点积分
//! * `Hex8`  —— 8 节点三线性，2×2×2 Gauss
//! * `Tet4`  —— 4 节点常应变，1 点积分
//!
//! 自由度分量：二维用 `[0,1]`（u,v），三维用 `[0,1,2]`（u,v,w）。
//!
//! ## 结点顺序约定（`Hex8` / `Tet4`）
//!
//! * `Hex8`：**底面**结点 `[n0,n1,n2,n3]` 自底面外法向看**逆时针**；**顶面**
//!   `[n4,n5,n6,n7]` 与底面同名结点沿厚度方向一一对应。顺序即本文件的
//!   `signs` 表：节点 `i` 的参数坐标 `(ξ,η,ζ)` 依次为
//!   `(-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)`。
//! * `Tet4`：**基面** `[n0,n1,n2]` 自顶点 `n3` 看**逆时针**（基面外法向背离
//!   顶点 4）；`n3` 与基面构成右手四面体。
//!
//! ## 能力边界（线弹性实体，P5.1 + P5.2）
//!
//! `Hex8` / `Tet4` 交付**线性静力 + 模态**（外加自重、集中质量、应力恢复、
//! **面压力**、**均匀温度**，P5.2）。**不**支持几何非线性（另有 `Hex8TL`，
//! 总 Lagrangian）与材料非线性（另有 `Hex8J2`）。非线性静力 / 弧长 / 屈曲 /
//! P-Δ / 时程 / 施工阶段入口对这两个单元显式报 `NOT_IMPLEMENTED`
//! （见 [`Element::is_solid`]）；几何非线性单元 `Hex8TL` 只接入非线性静力 /
//! 弧长（见 [`Element::is_geometric_solid`]）。
//!
//! ### 面编号与面压力（P5.2）
//!
//! 结点顺序见上文（`HEX_SIGNS`）。**面编号从 1 开始**，每个面的结点顺序都
//! 满足"右手定则指向**外法向**"，因此 `q > 0` 恒为**从单元内部压向外部**
//! （体受拉为正的反面：外法向方向推该面）：
//!
//! ```text
//!   hex8 面 1：ζ = −1，结点 [n0, n3, n2, n1]（外法向 −ζ）
//!   hex8 面 2：ζ = +1，结点 [n4, n5, n6, n7]（外法向 +ζ）
//!   hex8 面 3：η = −1，结点 [n0, n1, n5, n4]（外法向 −η）
//!   hex8 面 4：η = +1，结点 [n3, n7, n6, n2]（外法向 +η）
//!   hex8 面 5：ξ = −1，结点 [n0, n4, n7, n3]（外法向 −ξ）
//!   hex8 面 6：ξ = +1，结点 [n1, n2, n6, n5]（外法向 +ξ）
//!
//!   tet4 面 1：对顶点 n0，结点 [n1, n2, n3]（外法向背离 n0）
//!   tet4 面 2：对顶点 n1，结点 [n0, n3, n2]
//!   tet4 面 3：对顶点 n2，结点 [n0, n1, n3]
//!   tet4 面 4：对顶点 n3，结点 [n0, n2, n1]
//! ```
//!
//! `n0..n7` 是**单元结点数组的下标**（0 基），不是节点号。等效结点荷载为
//! `f_i = ∫_face N_i·q·(外法向面积向量)`，`hex8` 面用 2×2 Gauss（双线性面
//! 精确到几何精度，平面面上恰为 `q·A/4` 每结点），`tet4` 面为常法向（`q·A/3`）。
//! 退化面 / 零面积在**装配前**显式报 `DEGENERATE_ELEMENT`（不静默给零荷载）。
//!
//! ### 温度（P5.2）
//!
//! 只支持**均匀升温** `Δt`：自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`，等效结点
//! 荷载 `f = ∫ Bᵀ·D·ε0 dV`；应力恢复扣掉同一份 `ε0`（自由膨胀 ⇒ 零应力）。
//! 温度梯度对实体没有唯一截面高度定义，`set_temperature` 给非零梯度时显式报
//! `INVALID_MODEL`（与 `plate4` 拒绝非零均匀升温的约定一致）。
//!
//! ### 实体-框架共结点 = 铰接（不是刚接）
//!
//! 实体结点没有转动自由度（`comps = [0,1,2]`）。在 `ndf = 6` 的混合模型里：
//!
//! * 实体结点**没有**连接框架/壳时，转动分量 `[3,4,5]` 由
//!   [`Element::suppressed_global_comps`] 声明为无刚度，装配层按 P4.1 的
//!   "零对角 + 无荷载 → 隐式固定"规则处理，并列入 `autoConstrained`；
//! * 实体结点**连接**框架/壳时，后者提供转动刚度 ⇒ 不自动约束 ⇒ 实体与
//!   框架在该结点处**铰接**（实体不传递弯矩）。
//!
//! **刚接**需要刚性连接 / MPC，归 P5.2；用共结点近似刚接会少传弯矩。

use super::local_axes::euler_zyx_axes;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{d_plane, d_solid, sigma_solid, Orthotropic2D, Orthotropic3D, PlaneKind};

fn plane_d_mat(
    label: &str,
    id: u32,
    e: f64,
    nu: f64,
    plane: PlaneKind,
    ortho: Option<(Orthotropic2D, f64)>,
) -> Result<[f64; 9]> {
    match ortho {
        None => Ok(d_plane(e, nu, plane)),
        Some((o, angle)) => {
            if !angle.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{label} {id} 的材料方向角 mat_angle 必须是有限值，实际 {angle}"
                )));
            }
            o.d_plane_rotated(plane, angle)
        }
    }
}

fn validate_plane_element(
    label: &str,
    id: u32,
    e: f64,
    nu: f64,
    thickness: f64,
    plane: PlaneKind,
    ortho: Option<(Orthotropic2D, f64)>,
) -> Result<()> {
    match ortho {
        None => {
            super::validate_positive(label, id, "E", e)?;
            super::validate_poisson(label, id, nu)?;
        }
        Some((o, angle)) => {
            if !angle.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{label} {id} 的材料方向角 mat_angle 必须是有限值，实际 {angle}"
                )));
            }
            let _ = o.d_plane(plane)?;
        }
    }
    super::validate_positive(label, id, "t", thickness)
}

pub(crate) fn solid_effective_axes(
    label: &str,
    id: u32,
    local_angles: [f64; 3],
    mat_axes: Option<[[f64; 3]; 3]>,
) -> Result<[[f64; 3]; 3]> {
    if let Some(axes) = mat_axes {
        return Ok(axes);
    }
    if local_angles.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Invalid(format!(
            "{label} {id} 的局部坐标系欧拉角 local_angles 必须是有限值，实际 {local_angles:?}"
        )));
    }
    Ok(euler_zyx_axes(
        local_angles[0],
        local_angles[1],
        local_angles[2],
    ))
}

pub(crate) fn solid_d_mat(
    label: &str,
    id: u32,
    e: f64,
    nu: f64,
    local_angles: [f64; 3],
    ortho: Option<Orthotropic3D>,
    mat_axes: Option<[[f64; 3]; 3]>,
) -> Result<[f64; 36]> {
    match ortho {
        None => Ok(d_solid(e, nu)),
        Some(o) => {
            let axes = solid_effective_axes(label, id, local_angles, mat_axes)?;
            o.d_solid_rotated(&axes)
        }
    }
}

pub(crate) fn solid_thermal_active(
    alpha: f64,
    dt_uniform: f64,
    ortho: Option<Orthotropic3D>,
) -> bool {
    if dt_uniform == 0.0 {
        return false;
    }
    match ortho {
        Some(o) => o.alpha1 != 0.0 || o.alpha2 != 0.0 || o.alpha3 != 0.0 || alpha != 0.0,
        None => alpha != 0.0,
    }
}

pub(crate) fn solid_thermal_strain(
    label: &str,
    id: u32,
    alpha: f64,
    dt_uniform: f64,
    local_angles: [f64; 3],
    ortho: Option<Orthotropic3D>,
    mat_axes: Option<[[f64; 3]; 3]>,
) -> Result<[f64; 6]> {
    match ortho {
        None => Ok(thermal_strain(alpha, dt_uniform)),
        Some(o) => {
            let eff_o = if o.alpha1 != 0.0 || o.alpha2 != 0.0 || o.alpha3 != 0.0 {
                o
            } else {
                o.with_thermal(alpha, alpha, alpha)
            };
            let axes = solid_effective_axes(label, id, local_angles, mat_axes)?;
            eff_o.thermal_strain_3d(dt_uniform, &axes)
        }
    }
}

pub(crate) fn validate_solid_material(
    label: &str,
    id: u32,
    e: f64,
    nu: f64,
    local_angles: [f64; 3],
    ortho: Option<Orthotropic3D>,
    mat_axes: Option<[[f64; 3]; 3]>,
) -> Result<()> {
    match ortho {
        None => {
            super::validate_positive(label, id, "E", e)?;
            super::validate_poisson(label, id, nu)?;
            if let Some(axes) = mat_axes {
                let _ = Orthotropic3D::isotropic(1.0, 0.25).d_solid_rotated(&axes)?;
            }
        }
        Some(o) => {
            let axes = solid_effective_axes(label, id, local_angles, mat_axes)?;
            let _ = o.d_solid_rotated(&axes)?;
        }
    }
    Ok(())
}

fn assign_plane_ortho(
    label: &str,
    id: u32,
    plane: PlaneKind,
    target: &mut Option<(Orthotropic2D, f64)>,
    ortho: Orthotropic2D,
    mat_angle_rad: f64,
    transverse_shear: Option<(f64, f64)>,
) -> Result<()> {
    if transverse_shear.is_some() {
        return Err(FemError::Invalid(format!(
            "{label} {id} 是二维平面单元，不支持横向剪切模量 (G13, G23)"
        )));
    }
    if !mat_angle_rad.is_finite() {
        return Err(FemError::Invalid(format!(
            "{label} {id} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}"
        )));
    }
    let _ = ortho.d_plane(plane)?;
    *target = Some((ortho, mat_angle_rad));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assign_solid_ortho(
    label: &str,
    id: u32,
    dst_angles: &mut [f64; 3],
    dst_ortho: &mut Option<Orthotropic3D>,
    dst_axes: &mut Option<[[f64; 3]; 3]>,
    ortho: Orthotropic3D,
    local_angles: Option<[f64; 3]>,
    mat_axes: Option<[[f64; 3]; 3]>,
) -> Result<()> {
    let eff_angles = local_angles.unwrap_or(*dst_angles);
    let eff_axes = if mat_axes.is_some() {
        mat_axes
    } else if local_angles.is_some() {
        None
    } else {
        *dst_axes
    };
    let axes = solid_effective_axes(label, id, eff_angles, eff_axes)?;
    let _ = ortho.d_solid_rotated(&axes)?;
    *dst_angles = eff_angles;
    *dst_ortho = Some(ortho);
    *dst_axes = eff_axes;
    Ok(())
}

const GP2: f64 = 0.577_350_269_189_625_8; // 1/√3

/// 2×2 Gauss 点（权重均为 1）。
const GAUSS2: [(f64, f64, f64); 4] = [
    (-GP2, -GP2, 1.0),
    (GP2, -GP2, 1.0),
    (GP2, GP2, 1.0),
    (-GP2, GP2, 1.0),
];

/// hex8 的 8 个结点参数坐标 `(ξ,η,ζ)`（顺序 = `nodes` 顺序）。
const HEX_SIGNS: [(f64, f64, f64); 8] = [
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
];

/// 2×2×2 Gauss 点（权重均为 1；**顺序必须与刚度积分一致**，应力恢复复用）。
pub(crate) const HEX_GAUSS8: [(f64, f64, f64); 8] = [
    (-GP2, -GP2, -GP2),
    (-GP2, -GP2, GP2),
    (-GP2, GP2, -GP2),
    (-GP2, GP2, GP2),
    (GP2, -GP2, -GP2),
    (GP2, -GP2, GP2),
    (GP2, GP2, -GP2),
    (GP2, GP2, GP2),
];

/// `hex8` 的 6 个面（元素内结点**下标** 0..7）：每个面的结点顺序满足右手定则
/// ⇒ `r,u × r,v` 指向**外法向**。面编号 = 下标 + 1（见模块文档）。
pub(crate) const HEX_FACES: [[usize; 4]; 6] = [
    [0, 3, 2, 1], // 面 1：ζ = −1
    [4, 5, 6, 7], // 面 2：ζ = +1
    [0, 1, 5, 4], // 面 3：η = −1
    [3, 7, 6, 2], // 面 4：η = +1
    [0, 4, 7, 3], // 面 5：ξ = −1
    [1, 2, 6, 5], // 面 6：ξ = +1
];

/// `tet4` 的 4 个面（元素内结点**下标** 0..3）；面 `i` 的对顶点是结点 `i`，
/// 结点顺序的右手定则 `(b−a)×(c−a)` 指向**外法向**。
pub(crate) const TET_FACES: [[usize; 3]; 4] = [
    [1, 2, 3], // 面 1：对顶点 n0
    [0, 3, 2], // 面 2：对顶点 n1
    [0, 1, 3], // 面 3：对顶点 n2
    [0, 2, 1], // 面 4：对顶点 n3
];

/// `hex8` 的结点坐标**尺度²**（包围盒对角线平方；零面积判据的基准）。
fn hex_scale_sq(coords: &[[f64; 3]]) -> f64 {
    let mut s = 0.0f64;
    for a in 0..coords.len() {
        for b in (a + 1)..coords.len() {
            let d = [
                coords[b][0] - coords[a][0],
                coords[b][1] - coords[a][1],
                coords[b][2] - coords[a][2],
            ];
            s = s.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
    }
    s
}

/// 一个 4 结点双线性面（`hex8` 的一个面）在 `q` 下的**等效结点荷载**
/// （长度 = 24，按元素结点下标 × 3 分量累加）。
///
/// `f_i = ∫ N_i·q·(r,u × r,v) du dv`，2×2 Gauss；结点顺序必须使
/// `r,u × r,v` 为**外法向**（`HEX_FACES` 已满足）。平面矩形面上 `Σ_gp N_i = 1`、
/// 面积向量为常数 ⇒ `f_i = q·A/4`。退化面（零面积）显式报错。
pub(crate) fn hex_face_pressure(
    coords: &[[f64; 3]],
    element: u32,
    face: usize,
    q: f64,
) -> Result<[f64; 24]> {
    let nodes = &HEX_FACES[face];
    let mut f = [0.0f64; 24];
    let mut area = 0.0f64;
    for &gu in &[-GP2, GP2] {
        for &gv in &[-GP2, GP2] {
            let n = [
                0.25 * (1.0 - gu) * (1.0 - gv),
                0.25 * (1.0 + gu) * (1.0 - gv),
                0.25 * (1.0 + gu) * (1.0 + gv),
                0.25 * (1.0 - gu) * (1.0 + gv),
            ];
            let dnu = [
                -0.25 * (1.0 - gv),
                0.25 * (1.0 - gv),
                0.25 * (1.0 + gv),
                -0.25 * (1.0 + gv),
            ];
            let dnv = [
                -0.25 * (1.0 - gu),
                -0.25 * (1.0 + gu),
                0.25 * (1.0 + gu),
                0.25 * (1.0 - gu),
            ];
            let mut ru = [0.0f64; 3];
            let mut rv = [0.0f64; 3];
            for (k, &node) in nodes.iter().enumerate() {
                let p = coords[node];
                for c in 0..3 {
                    ru[c] += dnu[k] * p[c];
                    rv[c] += dnv[k] * p[c];
                }
            }
            // 外法向面积向量 a = r,u × r,v（大小 = 面积微元，方向 = 外法向）
            let a = [
                ru[1] * rv[2] - ru[2] * rv[1],
                ru[2] * rv[0] - ru[0] * rv[2],
                ru[0] * rv[1] - ru[1] * rv[0],
            ];
            area += (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            for (k, &node) in nodes.iter().enumerate() {
                let c = 3 * node;
                f[c] += q * n[k] * a[0];
                f[c + 1] += q * n[k] * a[1];
                f[c + 2] += q * n[k] * a[2];
            }
        }
    }
    if area <= 1e-14 * hex_scale_sq(coords).max(1e-300) {
        return Err(FemError::DegenerateElement(format!(
            "hex8 {} 的面 {} 退化（零面积，结点 {} 共线/重合）：面压力没有传力面积，\
             不能施加 q = {q:.6e}",
            element,
            face + 1,
            nodes
                .iter()
                .map(|&i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )));
    }
    Ok(f)
}

/// 一个 3 结点三角形面（`tet4` 的一个面）在 `q` 下的等效结点荷载。
///
/// 常应变四面体的面是平面三角形：`n = (b−a)×(c−a)`，`|n| = 2A`，故
/// `f_i = q·n/6`（每结点 `q·A/3`，沿外法向）。退化面显式报错。
pub(crate) fn tet_face_pressure(
    coords: &[[f64; 3]],
    element: u32,
    face: usize,
    q: f64,
) -> Result<[f64; 12]> {
    let nodes = &TET_FACES[face];
    let a = coords[nodes[0]];
    let b = coords[nodes[1]];
    let c = coords[nodes[2]];
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    // 外法向面积向量（右手定则；见 TET_FACES）
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let twice_area = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let mut scale2 = 0.0f64;
    for i in 0..coords.len() {
        for j in (i + 1)..coords.len() {
            let d = [
                coords[j][0] - coords[i][0],
                coords[j][1] - coords[i][1],
                coords[j][2] - coords[i][2],
            ];
            scale2 = scale2.max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
    }
    if twice_area <= 1e-14 * scale2.max(1e-300) {
        return Err(FemError::DegenerateElement(format!(
            "tet4 {} 的面 {} 退化（零面积，结点 {} 共线/重合）：面压力没有传力面积，\
             不能施加 q = {q:.6e}",
            element,
            face + 1,
            nodes
                .iter()
                .map(|&i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )));
    }
    // f_i = q·A/3·n̂ = q·(n/2)/3 = q·n/6
    let mut f = [0.0f64; 12];
    for &node in nodes.iter() {
        let c = 3 * node;
        f[c] = q * n[0] / 6.0;
        f[c + 1] = q * n[1] / 6.0;
        f[c + 2] = q * n[2] / 6.0;
    }
    Ok(f)
}

/// 实体温度应变 `ε0 = α·Δt·[1,1,1,0,0,0]`（分量为 `[εx,εy,εz,γxy,γyz,γzx]`）。
fn thermal_strain(alpha: f64, dt_uniform: f64) -> [f64; 6] {
    let e0 = alpha * dt_uniform;
    if e0 == 0.0 {
        [0.0; 6]
    } else {
        [e0, e0, e0, 0.0, 0.0, 0.0]
    }
}

/// 由行列式求逆（2×2）。
#[inline]
fn inv2(j11: f64, j12: f64, j21: f64, j22: f64) -> (f64, f64, f64, f64, f64) {
    let det = j11 * j22 - j12 * j21;
    let i = 1.0 / det;
    (j22 * i, -j12 * i, -j21 * i, j11 * i, det)
}

/// 由行列式求逆（3×3，行主序）。
#[inline]
fn inv3(j: &[f64; 9]) -> ([f64; 9], f64) {
    let a = j[0];
    let b = j[1];
    let c = j[2];
    let d = j[3];
    let e = j[4];
    let f = j[5];
    let g = j[6];
    let h = j[7];
    let k = j[8];
    let det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    let di = 1.0 / det;
    let mut out = [0.0; 9];
    out[0] = (e * k - f * h) * di;
    out[1] = (c * h - b * k) * di;
    out[2] = (b * f - c * e) * di;
    out[3] = (f * g - d * k) * di;
    out[4] = (a * k - c * g) * di;
    out[5] = (c * d - a * f) * di;
    out[6] = (d * h - e * g) * di;
    out[7] = (b * g - a * h) * di;
    out[8] = (a * e - b * d) * di;
    (out, det)
}

// ---------------------------------------------------------------------------
// Quad4：平面等参单元
// ---------------------------------------------------------------------------

/// 4 节点平面等参单元（平面应力 / 平面应变）。
#[derive(Debug, Clone)]
pub struct Quad4 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub thickness: f64,
    pub plane: PlaneKind,
    pub density: f64,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对全局 X 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
}

impl Quad4 {
    pub fn new(
        id: u32,
        nodes: [u32; 4],
        e: f64,
        nu: f64,
        thickness: f64,
        plane: PlaneKind,
    ) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            plane,
            density: 0.0,
            ortho: None,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对全局 +X 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }

    /// 单元面积（诊断用）。
    pub fn area(&self, ctx: &ElemCtx) -> f64 {
        let mut a = 0.0;
        for &(xi, eta, w) in &GAUSS2 {
            if let Ok(det) = self.jacobian_det(ctx, xi, eta) {
                a += det * w;
            }
        }
        a
    }

    fn jacobian_det(&self, ctx: &ElemCtx, xi: f64, eta: f64) -> Result<f64> {
        let (mut j11, mut j12, mut j21, mut j22) = (0.0, 0.0, 0.0, 0.0);
        for (i, sign) in [
            (0usize, (-1.0, -1.0)),
            (1, (1.0, -1.0)),
            (2, (1.0, 1.0)),
            (3, (-1.0, 1.0)),
        ] {
            let dxi = sign.0 * (1.0 + sign.1 * eta) / 4.0;
            let deta = sign.1 * (1.0 + sign.0 * xi) / 4.0;
            let p = ctx.coords[i];
            j11 += dxi * p[0];
            j12 += dxi * p[1];
            j21 += deta * p[0];
            j22 += deta * p[1];
        }
        let (_, _, _, _, det) = inv2(j11, j12, j21, j22);
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "quad4 {} has zero/negative Jacobian",
                self.id
            )));
        }
        Ok(det.abs())
    }
}

impl Element for Quad4 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .u64(match self.plane {
                crate::material::PlaneKind::Stress => 0,
                crate::material::PlaneKind::Strain => 1,
            });
        crate::element::signature::ortho2d(h, self.ortho).finish()
    }
    /// 本单元**无荷载状态**；显式实现为 no-op（`clear_loads` 默认 fail-closed）。
    fn clear_loads(&mut self) -> Result<()> {
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1]
    }

    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        validate_plane_element(
            "quad4",
            self.id,
            self.e,
            self.nu,
            self.thickness,
            self.plane,
            self.ortho,
        )
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = plane_d_mat("quad4", self.id, self.e, self.nu, self.plane, self.ortho)?;
        let n = 8;
        let mut k = vec![0.0; n * n];
        let ul = ctx.local_u();

        for &(xi, eta, w) in &GAUSS2 {
            // 形函数导数（参数坐标）
            let signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
            let mut j = [0.0f64; 4];
            for (i, s) in signs.iter().enumerate() {
                let dxi = s.0 * (1.0 + s.1 * eta) / 4.0;
                let deta = s.1 * (1.0 + s.0 * xi) / 4.0;
                let p = ctx.coords[i];
                j[0] += dxi * p[0];
                j[1] += dxi * p[1];
                j[2] += deta * p[0];
                j[3] += deta * p[1];
            }
            let (i11, i12, i21, i22, det) = inv2(j[0], j[1], j[2], j[3]);
            if det.abs() < 1e-300 {
                return Err(FemError::DegenerateElement(format!(
                    "quad4 {} has zero Jacobian",
                    self.id
                )));
            }
            // B（3×8）
            let mut b = [0.0f64; 24];
            for (i, s) in signs.iter().enumerate() {
                let dxi = s.0 * (1.0 + s.1 * eta) / 4.0;
                let deta = s.1 * (1.0 + s.0 * xi) / 4.0;
                let dnx = i11 * dxi + i12 * deta;
                let dny = i21 * dxi + i22 * deta;
                b[2 * i] = dnx;
                b[8 + 2 * i + 1] = dny;
                b[2 * 8 + 2 * i] = dny;
                b[2 * 8 + 2 * i + 1] = dnx;
            }
            let wgt = det.abs() * w * self.thickness;
            // K += Bᵀ D B wgt
            for a in 0..n {
                for c in 0..n {
                    let mut s = 0.0;
                    for p in 0..3 {
                        for q in 0..3 {
                            s += b[p * 8 + a] * d[p * 3 + q] * b[q * 8 + c];
                        }
                    }
                    k[a * n + c] += s * wgt;
                }
            }
        }

        // f_int = K·u
        let mut f = vec![0.0; n];
        for a in 0..n {
            let mut s = 0.0;
            for c in 0..n {
                s += k[a * n + c] * ul[c];
            }
            f[a] = s;
        }
        Ok((k, f))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; 8];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let mut area = 0.0;
        for &(xi, eta, w) in &GAUSS2 {
            area += self.jacobian_det(ctx, xi, eta)? * w;
        }
        let total = self.density * self.thickness * area * g;
        for i in 0..4 {
            f[2 * i + 1] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; 8];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let mut area = 0.0;
        for &(xi, eta, w) in &GAUSS2 {
            area += self.jacobian_det(ctx, xi, eta)? * w;
        }
        let total = self.density * self.thickness * area;
        for i in 0..4 {
            m[2 * i] += total / 4.0;
            m[2 * i + 1] += total / 4.0;
        }
        Ok(m)
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        assign_plane_ortho(
            "quad4",
            self.id,
            self.plane,
            &mut self.ortho,
            ortho,
            mat_angle_rad,
            transverse_shear,
        )
    }
}

// ---------------------------------------------------------------------------
// Tri3：常应变三角形
// ---------------------------------------------------------------------------

/// 3 节点常应变三角形。
#[derive(Debug, Clone)]
pub struct Tri3 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub thickness: f64,
    pub plane: PlaneKind,
    pub density: f64,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对全局 X 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
}

impl Tri3 {
    pub fn new(
        id: u32,
        nodes: [u32; 3],
        e: f64,
        nu: f64,
        thickness: f64,
        plane: PlaneKind,
    ) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            plane,
            density: 0.0,
            ortho: None,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对全局 +X 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }
}

impl Element for Tri3 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .u64(match self.plane {
                crate::material::PlaneKind::Stress => 0,
                crate::material::PlaneKind::Strain => 1,
            });
        crate::element::signature::ortho2d(h, self.ortho).finish()
    }
    /// 本单元**无荷载状态**；显式实现为 no-op（`clear_loads` 默认 fail-closed）。
    fn clear_loads(&mut self) -> Result<()> {
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1]
    }

    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        validate_plane_element(
            "tri3",
            self.id,
            self.e,
            self.nu,
            self.thickness,
            self.plane,
            self.ortho,
        )
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = plane_d_mat("tri3", self.id, self.e, self.nu, self.plane, self.ortho)?;
        let p = ctx.coords;
        // Jacobian（常值）：[x2-x1, y2-y1; x3-x1, y3-y1]
        let j11 = p[1][0] - p[0][0];
        let j12 = p[1][1] - p[0][1];
        let j21 = p[2][0] - p[0][0];
        let j22 = p[2][1] - p[0][1];
        let (i11, i12, i21, i22, det) = inv2(j11, j12, j21, j22);
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "tri3 {} has zero area",
                self.id
            )));
        }
        // dN/dξ = [-1,1,0], dN/dη = [-1,0,1]
        let mut b = [0.0f64; 18];
        let dxi = [-1.0, 1.0, 0.0];
        let deta = [-1.0, 0.0, 1.0];
        for i in 0..3 {
            let dnx = i11 * dxi[i] + i12 * deta[i];
            let dny = i21 * dxi[i] + i22 * deta[i];
            b[2 * i] = dnx;
            b[6 + 2 * i + 1] = dny;
            b[2 * 6 + 2 * i] = dny;
            b[2 * 6 + 2 * i + 1] = dnx;
        }
        let wgt = det.abs() * 0.5 * self.thickness; // 1 点积分，权重 1/2
        let n = 6;
        let mut k = vec![0.0; n * n];
        for a in 0..n {
            for c in 0..n {
                let mut s = 0.0;
                for pp in 0..3 {
                    for q in 0..3 {
                        s += b[pp * 6 + a] * d[pp * 3 + q] * b[q * 6 + c];
                    }
                }
                k[a * n + c] = s * wgt;
            }
        }
        let ul = ctx.local_u();
        let mut f = vec![0.0; n];
        for a in 0..n {
            let mut s = 0.0;
            for c in 0..n {
                s += k[a * n + c] * ul[c];
            }
            f[a] = s;
        }
        Ok((k, f))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; 6];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let p = ctx.coords;
        let area = ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
            - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]))
            .abs()
            * 0.5;
        let total = self.density * self.thickness * area * g;
        for i in 0..3 {
            f[2 * i + 1] -= total / 3.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; 6];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let p = ctx.coords;
        let area = ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
            - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]))
            .abs()
            * 0.5;
        let total = self.density * self.thickness * area;
        for i in 0..3 {
            m[2 * i] += total / 3.0;
            m[2 * i + 1] += total / 3.0;
        }
        Ok(m)
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        assign_plane_ortho(
            "tri3",
            self.id,
            self.plane,
            &mut self.ortho,
            ortho,
            mat_angle_rad,
            transverse_shear,
        )
    }
}

// ---------------------------------------------------------------------------
// Hex8：三维三线性等参单元
// ---------------------------------------------------------------------------

/// 8 节点六面体（三线性），2×2×2 Gauss。
///
/// P5.2 起支持**面压力**（`face_pressure`，6 个面，见模块文档）与**均匀温度**
/// （`alpha` / `dt_uniform`，只均匀升温）。两者都是**单元属性**：装配时进入
/// 等效结点荷载，`tangent()` 的内力扣掉同一份等效荷载（`f_int = K·u − f_eq`），
/// 与 `shell4` / `frame3d` 的口径一致。
#[derive(Debug, Clone)]
pub struct Hex8 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub density: f64,
    /// 6 个面的压力（`face_pressure[k]` = 面 `k+1`，正 = 沿该面**外法向**）。
    /// 面编号与结点顺序见模块文档"面编号与面压力"。
    pub face_pressure: [f64; 6],
    /// 线膨胀系数 `α`（1/K）；`0` = 不参与温度荷载。
    pub alpha: f64,
    /// 均匀升温 `Δt`（K）。
    pub dt_uniform: f64,
    /// SAP2000 实体局部坐标系欧拉角 `[A, B, C]`（弧度，绕 Z→Y′→X″；缺省 `[0,0,0]` = 全局 `(X,Y,Z)`）。
    pub local_angles: [f64; 3],
    /// 可选三维正交各向异性材料（主轴 `(1, 2, 3)` 缺省与 `local_angles` 对齐，或由 `mat_axes` 显式指定）。
    pub ortho: Option<Orthotropic3D>,
    /// 可选材料主轴单位正交基 `[e1, e2, e3]`（全局坐标行向量，右手系；缺省 `None` = 用 `local_angles` 导出）。
    pub mat_axes: Option<[[f64; 3]; 3]>,
}

impl Hex8 {
    pub fn new(id: u32, nodes: [u32; 8], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            density: 0.0,
            face_pressure: [0.0; 6],
            alpha: 0.0,
            dt_uniform: 0.0,
            local_angles: [0.0; 3],
            ortho: None,
            mat_axes: None,
        }
    }

    /// 设置三维正交各向异性材料（主轴 `(1,2,3)` 随 `local_angles` 定向，缺省为全局 `(X,Y,Z)`）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic3D) -> Self {
        self.ortho = Some(ortho);
        self
    }

    /// 设置三维正交各向异性材料与显式材料主轴右手单位正交基 `mat_axes = [e1, e2, e3]`。
    pub fn with_orthotropic_axes(mut self, ortho: Orthotropic3D, mat_axes: [[f64; 3]; 3]) -> Self {
        self.ortho = Some(ortho);
        self.mat_axes = Some(mat_axes);
        self
    }

    /// 设置实体局部应力输出坐标系欧拉角 `(A, B, C)`（弧度，对齐 SAP2000 Solid Local Axes）。
    pub fn with_local_angles(mut self, a: f64, b: f64, c: f64) -> Self {
        self.local_angles = [a, b, c];
        self
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置某面压力（builder；`face` 从 1 开始）。
    pub fn with_face_pressure(mut self, face: usize, q: f64) -> Self {
        if (1..=6).contains(&face) {
            self.face_pressure[face - 1] = q;
        }
        self
    }

    /// 设置**均匀温度**荷载（builder）：`α` + `Δt`。只支持均匀升温。
    pub fn with_temperature(mut self, dt_uniform: f64, alpha: f64) -> Self {
        self.alpha = alpha;
        self.dt_uniform = dt_uniform;
        self
    }

    /// 温度荷载是否**生效**（α 与 Δt 都非零）；`false` 时热分支完全跳过。
    pub fn thermal_active(&self) -> bool {
        solid_thermal_active(self.alpha, self.dt_uniform, self.ortho)
    }

    /// 温度自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`（应力恢复要扣掉它）。
    pub fn thermal_strain(&self) -> [f64; 6] {
        self.effective_thermal_strain()
            .unwrap_or_else(|_| thermal_strain(self.alpha, self.dt_uniform))
    }

    pub(crate) fn effective_d_solid(&self) -> Result<[f64; 36]> {
        solid_d_mat(
            "hex8",
            self.id,
            self.e,
            self.nu,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )
    }

    pub(crate) fn effective_thermal_strain(&self) -> Result<[f64; 6]> {
        solid_thermal_strain(
            "hex8",
            self.id,
            self.alpha,
            self.dt_uniform,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )
    }

    /// 校验温度参数（有限值）。
    fn check_thermal(&self) -> Result<()> {
        if !self.alpha.is_finite() || !self.dt_uniform.is_finite() {
            return Err(FemError::Invalid(format!(
                "hex8 {} 的温度参数必须是有限值：alpha = {}, dt_uniform = {}",
                self.id, self.alpha, self.dt_uniform
            )));
        }
        if let Some(o) = self.ortho {
            if !o.alpha1.is_finite() || !o.alpha2.is_finite() || !o.alpha3.is_finite() {
                return Err(FemError::Invalid(format!(
                    "hex8 {} 的正交热膨胀系数必须是有限值：({},{},{})",
                    self.id, o.alpha1, o.alpha2, o.alpha3
                )));
            }
        }
        Ok(())
    }

    /// 温度荷载的**一致等效结点荷载**：`f = ∫ Bᵀ·D·ε0 dV`（全局分量，长度 24）。
    ///
    /// 与刚度积分同一套 Gauss 点与 `B`（`Hex8::b_matrix`）。未生效时返回全零
    /// 且**不执行任何浮点运算**（逐位兼容无温度模型）。
    pub fn thermal_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        if !self.thermal_active() {
            return Ok(f);
        }
        self.check_thermal()?;
        let e0 = self.effective_thermal_strain()?;
        let d = self.effective_d_solid()?;
        let sig0 = sigma_solid(&d, &e0);
        for &(gx, gy, gz) in &HEX_GAUSS8 {
            let (b, wgt) = self.b_matrix(ctx, gx, gy, gz)?;
            for a in 0..24 {
                let mut acc = 0.0;
                for r in 0..6 {
                    acc += b[r * 24 + a] * sig0[r];
                }
                f[a] += acc * wgt;
            }
        }
        Ok(f)
    }

    /// **面压力**的等效结点荷载（6 个面之和，全局分量，长度 24）。
    ///
    /// 每个面按 `hex_face_pressure` 的 2×2 Gauss 积分；`q = 0` 的面完全跳过
    /// （退化面在 `q = 0` 时不报错 —— 没有荷载就没有传力路径问题）。
    pub fn face_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        for (k, &q) in self.face_pressure.iter().enumerate() {
            if q == 0.0 {
                continue;
            }
            let fl = hex_face_pressure(ctx.coords, self.id, k, q)?;
            for (a, b) in f.iter_mut().zip(fl.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }

    /// 面压力 + 温度的**总等效结点荷载**（两项独立相加，未生效项跳过）。
    pub fn equivalent_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = self.face_load(ctx)?;
        if self.thermal_active() {
            let th = self.thermal_load(ctx)?;
            for (a, b) in f.iter_mut().zip(th.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }

    /// 单元体积（诊断用）。
    pub fn volume(&self, ctx: &ElemCtx) -> f64 {
        let mut v = 0.0;
        for &sx in &[-GP2, GP2] {
            for &sy in &[-GP2, GP2] {
                for &sz in &[-GP2, GP2] {
                    if let Ok((_, det)) = self.jacobian(ctx, sx, sy, sz) {
                        v += det * 1.0;
                    }
                }
            }
        }
        v
    }

    fn jacobian(&self, ctx: &ElemCtx, xi: f64, eta: f64, zeta: f64) -> Result<([f64; 9], f64)> {
        let mut j = [0.0f64; 9];
        for (i, s) in HEX_SIGNS.iter().enumerate() {
            let dxi = s.0 * (1.0 + s.1 * eta) * (1.0 + s.2 * zeta) / 8.0;
            let deta = s.1 * (1.0 + s.0 * xi) * (1.0 + s.2 * zeta) / 8.0;
            let dzeta = s.2 * (1.0 + s.0 * xi) * (1.0 + s.1 * eta) / 8.0;
            let p = ctx.coords[i];
            j[0] += dxi * p[0];
            j[1] += dxi * p[1];
            j[2] += dxi * p[2];
            j[3] += deta * p[0];
            j[4] += deta * p[1];
            j[5] += deta * p[2];
            j[6] += dzeta * p[0];
            j[7] += dzeta * p[1];
            j[8] += dzeta * p[2];
        }
        let (inv, det) = inv3(&j);
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "hex8 {} has zero Jacobian",
                self.id
            )));
        }
        Ok((inv, det.abs()))
    }

    /// 参数点 `(xi, eta, zeta)` 处的应变-位移矩阵 `B`（6×24，行主序）与
    /// Jacobian 行列式 `|J|`（Gauss 权重因子）。
    ///
    /// **刚度装配与应力恢复共用本方法**：保证两者使用逐位相同的形函数导数，
    /// 不会出现"刚度用一套 B、应力用另一套"的静默不一致。
    pub(crate) fn b_matrix(
        &self,
        ctx: &ElemCtx,
        xi: f64,
        eta: f64,
        zeta: f64,
    ) -> Result<([f64; 144], f64)> {
        let (inv, det) = self.jacobian(ctx, xi, eta, zeta)?;
        let mut b = [0.0f64; 144];
        for (i, s) in HEX_SIGNS.iter().enumerate() {
            let dxi = s.0 * (1.0 + s.1 * eta) * (1.0 + s.2 * zeta) / 8.0;
            let deta = s.1 * (1.0 + s.0 * xi) * (1.0 + s.2 * zeta) / 8.0;
            let dzeta = s.2 * (1.0 + s.0 * xi) * (1.0 + s.1 * eta) / 8.0;
            let dnx = inv[0] * dxi + inv[1] * deta + inv[2] * dzeta;
            let dny = inv[3] * dxi + inv[4] * deta + inv[5] * dzeta;
            let dnz = inv[6] * dxi + inv[7] * deta + inv[8] * dzeta;
            let c = 3 * i;
            b[c] = dnx;
            b[24 + c + 1] = dny;
            b[2 * 24 + c + 2] = dnz;
            b[3 * 24 + c] = dny;
            b[3 * 24 + c + 1] = dnx;
            b[4 * 24 + c + 1] = dnz;
            b[4 * 24 + c + 2] = dny;
            b[5 * 24 + c] = dnz;
            b[5 * 24 + c + 2] = dnx;
        }
        Ok((b, det))
    }
}

impl Element for Hex8 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .array_f64(&self.local_angles);
        let h = crate::element::signature::ortho3d(h, self.ortho);
        crate::element::signature::opt_mat3(h, self.mat_axes).finish()
    }
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2]
    }

    /// `ndf == 6` 时实体结点没有转动自由度，转动分量 `[3,4,5]` 精确无刚度；
    /// `ndf == 3` 时没有转动分量，返回空。
    ///
    /// 6 自由度模型里这些分量沿用 P4.1 的零对角自动约束；与框架共结点时由框架
    /// 提供转动刚度 ⇒ 不自动约束 ⇒ **铰接**（不是刚接，刚接归 P5.2）。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        Ok(if ndf == 6 { vec![3, 4, 5] } else { Vec::new() })
    }

    fn is_solid(&self) -> bool {
        true
    }

    fn recover_solid_stress(
        &self,
        ctx: &ElemCtx,
    ) -> Result<Option<crate::solid_stress::SolidElementStress>> {
        Ok(Some(crate::solid_stress::hex8_stress(self, ctx)?))
    }

    /// 实体单元只接受 `ndf = 3`（纯实体）或 `ndf = 6`（与框架/壳混合）。
    ///
    /// `ndf = 4/5` 无法表达实体（3 平动）或实体-框架混合（6 分量）的自由度
    /// 语义，`comps = [0,1,2]` 不会越界却会静默算错，因此在建模期显式拒绝。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        validate_solid_material(
            "hex8",
            self.id,
            self.e,
            self.nu,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )?;
        if !matches!(model.ndf, 3 | 6) {
            return Err(FemError::Invalid(format!(
                "hex8 {} 需要模型 ndf = 3（纯实体，每结点 u,v,w）或 6（实体与框架/壳\
                 混合的 3D 模型），当前模型 ndf = {}：ndf = 4/5 无法表达实体的平动\
                 或与框架混合的转动分量，实体单元不能装配到该模型",
                self.id, model.ndf
            )));
        }
        Ok(())
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = self.effective_d_solid()?;
        let n = 24;
        let mut k = vec![0.0; n * n];
        for &(gx, gy, gz) in &HEX_GAUSS8 {
            let (b, wgt) = self.b_matrix(ctx, gx, gy, gz)?;
            for a in 0..n {
                for c in 0..n {
                    let mut s = 0.0;
                    for pp in 0..6 {
                        for q in 0..6 {
                            s += b[pp * 24 + a] * d[pp * 6 + q] * b[q * 24 + c];
                        }
                    }
                    k[a * n + c] += s * wgt;
                }
            }
        }
        let ul = ctx.local_u();
        let mut f = vec![0.0; n];
        for a in 0..n {
            let mut s = 0.0;
            for c in 0..n {
                s += k[a * n + c] * ul[c];
            }
            f[a] = s;
        }
        // f_int = K·u − f_eq（面压力 + 温度）。等效荷载进入 RHS，必须从内力扣掉，
        // 否则反力/端力会多算一份（与 shell4 / frame3d 同一口径）。
        let f_eq = self.equivalent_load_global(ctx)?;
        if f_eq.iter().any(|&v| v != 0.0) {
            for a in 0..n {
                f[a] -= f_eq[a];
            }
        }
        Ok((k, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.equivalent_load_global(ctx)
    }

    /// 设置某面的压力（`face` 从 **1** 开始；6 个面见模块文档）。
    ///
    /// 越界 / 非有限值显式报 `INVALID_MODEL`；重复调用**覆盖**。
    fn set_face_pressure(&mut self, face: usize, q: f64) -> Result<()> {
        if !(1..=6).contains(&face) {
            return Err(FemError::Invalid(format!(
                "hex8 {} 的面编号必须是 1..=6（面 1 = ζ−，面 2 = ζ+，面 3 = η−，\
                 面 4 = η+，面 5 = ξ−，面 6 = ξ+），实际 {face}",
                self.id
            )));
        }
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "hex8 {} 的面 {face} 压力必须是有限值，实际 {q}",
                self.id
            )));
        }
        self.face_pressure[face - 1] = q;
        Ok(())
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "hex8 {} 的线膨胀系数必须是有限值，实际 {alpha}",
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    /// 设置温度状态：**只支持均匀升温** `dt_uniform`。
    ///
    /// 实体没有唯一的"温度梯度方向/截面高度"，非零 `dt_gradient` 显式报
    /// `INVALID_MODEL`（与 `plate4` 拒绝非零均匀升温的约定一致 —— 不支持的分量
    /// 绝不静默忽略）。
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "hex8 {} 的温度必须是有限值：dt_uniform = {dt_uniform}, \
                 dt_gradient = {dt_gradient}",
                self.id
            )));
        }
        if dt_gradient != 0.0 {
            return Err(FemError::Invalid(format!(
                "hex8 {} 只支持**均匀升温** Δt，不支持温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                 实体没有唯一的梯度方向（沿厚度/高度需要截面高度定义），温度梯度请用 \
                 shell4 / frame3d，或把实体网格沿温度方向离散后按均匀升温分段施加",
                self.id
            )));
        }
        self.dt_uniform = dt_uniform;
        Ok(())
    }

    /// 清除实体的全部荷载状态：6 个面的压力与均匀升温（保留 `alpha`、密度、
    /// 正交各向异性材料等）。
    fn clear_loads(&mut self) -> Result<()> {
        self.face_pressure = [0.0; 6];
        self.dt_uniform = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; 24];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let vol = self.volume(ctx);
        let total = self.density * vol * g;
        for i in 0..8 {
            f[3 * i + 2] -= total / 8.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; 24];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let total = self.density * self.volume(ctx);
        for i in 0..8 {
            for c in 0..3 {
                m[3 * i + c] += total / 8.0;
            }
        }
        Ok(m)
    }

    fn set_orthotropic_3d(
        &mut self,
        ortho: Orthotropic3D,
        local_angles: Option<[f64; 3]>,
        mat_axes: Option<[[f64; 3]; 3]>,
    ) -> Result<()> {
        assign_solid_ortho(
            "hex8",
            self.id,
            &mut self.local_angles,
            &mut self.ortho,
            &mut self.mat_axes,
            ortho,
            local_angles,
            mat_axes,
        )
    }
}

// ---------------------------------------------------------------------------
// Tet4：常应变四面体
// ---------------------------------------------------------------------------

/// 4 节点常应变四面体。
///
/// P5.2 起支持**面压力**（4 个面，见模块文档）与**均匀温度**（只均匀升温）。
#[derive(Debug, Clone)]
pub struct Tet4 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub density: f64,
    /// 4 个面的压力（`face_pressure[k]` = 面 `k+1`，正 = 沿该面**外法向**）。
    pub face_pressure: [f64; 4],
    /// 线膨胀系数 `α`（1/K）；`0` = 不参与温度荷载。
    pub alpha: f64,
    /// 均匀升温 `Δt`（K）。
    pub dt_uniform: f64,
    /// SAP2000 实体局部坐标系欧拉角 `[A, B, C]`（弧度，绕 Z→Y′→X″；缺省 `[0,0,0]` = 全局 `(X,Y,Z)`）。
    pub local_angles: [f64; 3],
    /// 可选三维正交各向异性材料（主轴 `(1, 2, 3)` 缺省与 `local_angles` 对齐，或由 `mat_axes` 显式指定）。
    pub ortho: Option<Orthotropic3D>,
    /// 可选材料主轴单位正交基 `[e1, e2, e3]`（全局坐标行向量，右手系；缺省 `None` = 用 `local_angles` 导出）。
    pub mat_axes: Option<[[f64; 3]; 3]>,
}

impl Tet4 {
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            density: 0.0,
            face_pressure: [0.0; 4],
            alpha: 0.0,
            dt_uniform: 0.0,
            local_angles: [0.0; 3],
            ortho: None,
            mat_axes: None,
        }
    }

    /// 设置三维正交各向异性材料（主轴 `(1,2,3)` 随 `local_angles` 定向，缺省为全局 `(X,Y,Z)`）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic3D) -> Self {
        self.ortho = Some(ortho);
        self
    }

    /// 设置三维正交各向异性材料与显式材料主轴右手单位正交基 `mat_axes = [e1, e2, e3]`。
    pub fn with_orthotropic_axes(mut self, ortho: Orthotropic3D, mat_axes: [[f64; 3]; 3]) -> Self {
        self.ortho = Some(ortho);
        self.mat_axes = Some(mat_axes);
        self
    }

    /// 设置实体局部应力输出坐标系欧拉角 `(A, B, C)`（弧度，对齐 SAP2000 Solid Local Axes）。
    pub fn with_local_angles(mut self, a: f64, b: f64, c: f64) -> Self {
        self.local_angles = [a, b, c];
        self
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置某面压力（builder；`face` 从 1 开始）。
    pub fn with_face_pressure(mut self, face: usize, q: f64) -> Self {
        if (1..=4).contains(&face) {
            self.face_pressure[face - 1] = q;
        }
        self
    }

    /// 设置**均匀温度**荷载（builder）：`α` + `Δt`。只支持均匀升温。
    pub fn with_temperature(mut self, dt_uniform: f64, alpha: f64) -> Self {
        self.alpha = alpha;
        self.dt_uniform = dt_uniform;
        self
    }

    /// 温度荷载是否**生效**（α 与 Δt 都非零）；`false` 时热分支完全跳过。
    pub fn thermal_active(&self) -> bool {
        solid_thermal_active(self.alpha, self.dt_uniform, self.ortho)
    }

    /// 温度自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`（应力恢复要扣掉它）。
    pub fn thermal_strain(&self) -> [f64; 6] {
        self.effective_thermal_strain()
            .unwrap_or_else(|_| thermal_strain(self.alpha, self.dt_uniform))
    }

    pub(crate) fn effective_d_solid(&self) -> Result<[f64; 36]> {
        solid_d_mat(
            "tet4",
            self.id,
            self.e,
            self.nu,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )
    }

    pub(crate) fn effective_thermal_strain(&self) -> Result<[f64; 6]> {
        solid_thermal_strain(
            "tet4",
            self.id,
            self.alpha,
            self.dt_uniform,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )
    }

    /// 校验温度参数（有限值）。
    fn check_thermal(&self) -> Result<()> {
        if !self.alpha.is_finite() || !self.dt_uniform.is_finite() {
            return Err(FemError::Invalid(format!(
                "tet4 {} 的温度参数必须是有限值：alpha = {}, dt_uniform = {}",
                self.id, self.alpha, self.dt_uniform
            )));
        }
        if let Some(o) = self.ortho {
            if !o.alpha1.is_finite() || !o.alpha2.is_finite() || !o.alpha3.is_finite() {
                return Err(FemError::Invalid(format!(
                    "tet4 {} 的正交热膨胀系数必须是有限值：({},{},{})",
                    self.id, o.alpha1, o.alpha2, o.alpha3
                )));
            }
        }
        Ok(())
    }

    /// 温度荷载的**一致等效结点荷载**：`f = vol·Bᵀ·D·ε0`（全局分量，长度 12）。
    ///
    /// 常应变单元：`B` 与 `ε0` 都是常数，故一次乘法即精确。未生效时返回全零
    /// 且不执行浮点运算。
    pub fn thermal_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 12];
        if !self.thermal_active() {
            return Ok(f);
        }
        self.check_thermal()?;
        let (b, vol) = self.b_matrix(ctx)?;
        let d = self.effective_d_solid()?;
        let sig0 = sigma_solid(&d, &self.effective_thermal_strain()?);
        for a in 0..12 {
            let mut acc = 0.0;
            for r in 0..6 {
                acc += b[r * 12 + a] * sig0[r];
            }
            f[a] = acc * vol;
        }
        Ok(f)
    }

    /// **面压力**的等效结点荷载（4 个面之和，全局分量，长度 12）。
    pub fn face_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 12];
        for (k, &q) in self.face_pressure.iter().enumerate() {
            if q == 0.0 {
                continue;
            }
            let fl = tet_face_pressure(ctx.coords, self.id, k, q)?;
            for (a, b) in f.iter_mut().zip(fl.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }

    /// 面压力 + 温度的**总等效结点荷载**（两项独立相加，未生效项跳过）。
    pub fn equivalent_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = self.face_load(ctx)?;
        if self.thermal_active() {
            let th = self.thermal_load(ctx)?;
            for (a, b) in f.iter_mut().zip(th.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }
}

impl Tet4 {
    /// 常应变-位移矩阵 `B`（6×12，行主序）与单元体积。
    ///
    /// 常应变四面体只有一个积分点（重心），**刚度装配与应力恢复共用本方法**。
    pub(crate) fn b_matrix(&self, ctx: &ElemCtx) -> Result<([f64; 72], f64)> {
        let p = ctx.coords;
        // Jacobian（**与 Hex8 / Tri3 / Quad4 同一转置约定**）：
        // 行 = 参数方向 ξ / η / ζ，列 = 空间坐标 x / y / z，
        // 即 `j[row] = ∂x_vec/∂ξ_row`；`inv3` 返回该矩阵的逆，`inv` 的第 r 行
        // 就是 `∂ξ_r/∂x_vec`。下面 `dnx = inv[0]·dN/dξ + inv[1]·dN/dη +
        // inv[2]·dN/dζ` 因此等价于 `∇_x N = J^{-T}·∇_ξ N`。
        //
        // ⚠️ 曾经按“行 = 空间坐标、列 = 参数方向”（标准 J）存放，却仍按转置
        // 约定用 `inv` 的行：只有 Jacobian 为对角（轴对齐标准四面体）时两者才
        // 碰巧相同，任何旋转 / 畸变四面体会算错刚度与应力。回归测试见
        // `tests/solid.rs::tet4_skewed_patch_stress`。
        let j = [
            p[1][0] - p[0][0],
            p[1][1] - p[0][1],
            p[1][2] - p[0][2],
            p[2][0] - p[0][0],
            p[2][1] - p[0][1],
            p[2][2] - p[0][2],
            p[3][0] - p[0][0],
            p[3][1] - p[0][1],
            p[3][2] - p[0][2],
        ];
        let (inv, det) = inv3(&j);
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "tet4 {} has zero volume",
                self.id
            )));
        }
        let vol = det.abs() / 6.0;
        // dN/dξ = [-1,1,0,0], dN/dη = [-1,0,1,0], dN/dζ = [-1,0,0,1]
        let dxi = [-1.0, 1.0, 0.0, 0.0];
        let deta = [-1.0, 0.0, 1.0, 0.0];
        let dzeta = [-1.0, 0.0, 0.0, 1.0];
        let mut b = [0.0f64; 72];
        for i in 0..4 {
            let dnx = inv[0] * dxi[i] + inv[1] * deta[i] + inv[2] * dzeta[i];
            let dny = inv[3] * dxi[i] + inv[4] * deta[i] + inv[5] * dzeta[i];
            let dnz = inv[6] * dxi[i] + inv[7] * deta[i] + inv[8] * dzeta[i];
            let c = 3 * i;
            b[c] = dnx;
            b[12 + c + 1] = dny;
            b[2 * 12 + c + 2] = dnz;
            b[3 * 12 + c] = dny;
            b[3 * 12 + c + 1] = dnx;
            b[4 * 12 + c + 1] = dnz;
            b[4 * 12 + c + 2] = dny;
            b[5 * 12 + c] = dnz;
            b[5 * 12 + c + 2] = dnx;
        }
        Ok((b, vol))
    }
}

impl Element for Tet4 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .array_f64(&self.local_angles);
        let h = crate::element::signature::ortho3d(h, self.ortho);
        crate::element::signature::opt_mat3(h, self.mat_axes).finish()
    }
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2]
    }

    /// 同 [`Hex8`]：`ndf == 6` 返回 `[3,4,5]`（实体无转动自由度），`ndf == 3` 返回空。
    /// 与框架共结点时框架提供转动刚度 ⇒ 不自动约束 ⇒ **铰接**（刚接归 P5.2）。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        Ok(if ndf == 6 { vec![3, 4, 5] } else { Vec::new() })
    }

    fn is_solid(&self) -> bool {
        true
    }

    fn recover_solid_stress(
        &self,
        ctx: &ElemCtx,
    ) -> Result<Option<crate::solid_stress::SolidElementStress>> {
        Ok(Some(crate::solid_stress::tet4_stress(self, ctx)?))
    }

    /// 实体单元只接受 `ndf = 3` 或 `ndf = 6`，否则 `INVALID_MODEL` 点名单元与 ndf。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        validate_solid_material(
            "tet4",
            self.id,
            self.e,
            self.nu,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )?;
        if !matches!(model.ndf, 3 | 6) {
            return Err(FemError::Invalid(format!(
                "tet4 {} 需要模型 ndf = 3（纯实体，每结点 u,v,w）或 6（实体与框架/壳\
                 混合的 3D 模型），当前模型 ndf = {}：ndf = 4/5 无法表达实体的平动\
                 或与框架混合的转动分量，实体单元不能装配到该模型",
                self.id, model.ndf
            )));
        }
        Ok(())
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let (b, vol) = self.b_matrix(ctx)?;
        let d = self.effective_d_solid()?;
        let n = 12;
        let mut k = vec![0.0; n * n];
        for a in 0..n {
            for c in 0..n {
                let mut s = 0.0;
                for pp in 0..6 {
                    for q in 0..6 {
                        s += b[pp * 12 + a] * d[pp * 6 + q] * b[q * 12 + c];
                    }
                }
                k[a * n + c] = s * vol;
            }
        }
        let ul = ctx.local_u();
        let mut f = vec![0.0; n];
        for a in 0..n {
            let mut s = 0.0;
            for c in 0..n {
                s += k[a * n + c] * ul[c];
            }
            f[a] = s;
        }
        // f_int = K·u − f_eq（面压力 + 温度），口径同 Hex8 / shell4。
        let f_eq = self.equivalent_load_global(ctx)?;
        if f_eq.iter().any(|&v| v != 0.0) {
            for a in 0..n {
                f[a] -= f_eq[a];
            }
        }
        Ok((k, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.equivalent_load_global(ctx)
    }

    /// 设置某面的压力（`face` 从 **1** 开始；面 `i` 的对顶点是结点 `i`）。
    fn set_face_pressure(&mut self, face: usize, q: f64) -> Result<()> {
        if !(1..=4).contains(&face) {
            return Err(FemError::Invalid(format!(
                "tet4 {} 的面编号必须是 1..=4（面 i 的对顶点是结点 i，结点顺序见内核文档），\
                 实际 {face}",
                self.id
            )));
        }
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "tet4 {} 的面 {face} 压力必须是有限值，实际 {q}",
                self.id
            )));
        }
        self.face_pressure[face - 1] = q;
        Ok(())
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "tet4 {} 的线膨胀系数必须是有限值，实际 {alpha}",
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    /// 同 [`Hex8`]：**只支持均匀升温**，非零梯度显式报 `INVALID_MODEL`。
    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "tet4 {} 的温度必须是有限值：dt_uniform = {dt_uniform}, \
                 dt_gradient = {dt_gradient}",
                self.id
            )));
        }
        if dt_gradient != 0.0 {
            return Err(FemError::Invalid(format!(
                "tet4 {} 只支持**均匀升温** Δt，不支持温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                 实体没有唯一的梯度方向，温度梯度请用 shell4 / frame3d",
                self.id
            )));
        }
        self.dt_uniform = dt_uniform;
        Ok(())
    }

    /// 清除实体的全部荷载状态：4 个面的压力与均匀升温（保留 `alpha`、密度、
    /// 正交各向异性材料等）。
    fn clear_loads(&mut self) -> Result<()> {
        self.face_pressure = [0.0; 4];
        self.dt_uniform = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; 12];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let p = ctx.coords;
        let j = [
            p[1][0] - p[0][0],
            p[2][0] - p[0][0],
            p[3][0] - p[0][0],
            p[1][1] - p[0][1],
            p[2][1] - p[0][1],
            p[3][1] - p[0][1],
            p[1][2] - p[0][2],
            p[2][2] - p[0][2],
            p[3][2] - p[0][2],
        ];
        let (_, det) = inv3(&j);
        let vol = det.abs() / 6.0;
        let total = self.density * vol * g;
        for i in 0..4 {
            f[3 * i + 2] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; 12];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let p = ctx.coords;
        let j = [
            p[1][0] - p[0][0],
            p[2][0] - p[0][0],
            p[3][0] - p[0][0],
            p[1][1] - p[0][1],
            p[2][1] - p[0][1],
            p[3][1] - p[0][1],
            p[1][2] - p[0][2],
            p[2][2] - p[0][2],
            p[3][2] - p[0][2],
        ];
        let (_, det) = inv3(&j);
        let vol = det.abs() / 6.0;
        let total = self.density * vol;
        for i in 0..4 {
            for c in 0..3 {
                m[3 * i + c] += total / 4.0;
            }
        }
        Ok(m)
    }

    fn set_orthotropic_3d(
        &mut self,
        ortho: Orthotropic3D,
        local_angles: Option<[f64; 3]>,
        mat_axes: Option<[[f64; 3]; 3]>,
    ) -> Result<()> {
        assign_solid_ortho(
            "tet4",
            self.id,
            &mut self.local_angles,
            &mut self.ortho,
            &mut self.mat_axes,
            ortho,
            local_angles,
            mat_axes,
        )
    }
}
