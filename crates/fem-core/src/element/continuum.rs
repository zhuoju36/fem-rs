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
//! ## P5.1 能力边界（线弹性实体）
//!
//! `Hex8` / `Tet4` 只交付**线性静力 + 模态**（外加自重、集中质量、应力恢复）。
//! **不**支持面压力、温度、初始应变、几何非线性；材料非线性另有 `Hex8J2`，
//! 几何非线性另有 `Hex8TL`。非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段
//! 入口对这两个单元显式报 `NOT_IMPLEMENTED`（见 [`Element::is_solid`]）。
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

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{d_plane, d_solid, PlaneKind};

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
}

impl Quad4 {
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64, plane: PlaneKind) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            plane,
            density: 0.0,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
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
        for (i, sign) in [(0usize, (-1.0, -1.0)), (1, (1.0, -1.0)), (2, (1.0, 1.0)), (3, (-1.0, 1.0))] {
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
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = d_plane(self.e, self.nu, self.plane);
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
                b[0 * 8 + 2 * i] = dnx;
                b[1 * 8 + 2 * i + 1] = dny;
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
}

impl Tri3 {
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64, plane: PlaneKind) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            plane,
            density: 0.0,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }
}

impl Element for Tri3 {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let d = d_plane(self.e, self.nu, self.plane);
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
            b[0 * 6 + 2 * i] = dnx;
            b[1 * 6 + 2 * i + 1] = dny;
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
}

// ---------------------------------------------------------------------------
// Hex8：三维三线性等参单元
// ---------------------------------------------------------------------------

/// 8 节点六面体（三线性），2×2×2 Gauss。
#[derive(Debug, Clone)]
pub struct Hex8 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub density: f64,
}

impl Hex8 {
    pub fn new(id: u32, nodes: [u32; 8], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            density: 0.0,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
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
            b[0 * 24 + c] = dnx;
            b[1 * 24 + c + 1] = dny;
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
        let d = d_solid(self.e, self.nu);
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
        Ok((k, f))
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
}

// ---------------------------------------------------------------------------
// Tet4：常应变四面体
// ---------------------------------------------------------------------------

/// 4 节点常应变四面体。
#[derive(Debug, Clone)]
pub struct Tet4 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    pub density: f64,
}

impl Tet4 {
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            density: 0.0,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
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
            b[0 * 12 + c] = dnx;
            b[1 * 12 + c + 1] = dny;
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
        let d = d_solid(self.e, self.nu);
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
        Ok((k, f))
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
}
