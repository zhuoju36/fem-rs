//! **总 Lagrangian（TL）六面体单元**：有限变形（几何非线性），线性弹性材料。
//!
//! ## 公式
//!
//! 以**初始构形**为参考（Total Lagrangian），用 Green–Lagrange 应变：
//!
//! ```text
//!   F = I + ∂u/∂X                       （变形梯度）
//!   E = ½(FᵀF − I)                      （Green–Lagrange 应变，客观）
//!   S = D : E                           （第二 Piola–Kirchhoff 应力）
//!   f_int = ∫ B_Lᵀ S dV₀
//!   K    = ∫ B_Lᵀ D B_L dV₀ + ∫ Gᵀ S G dV₀    （材料刚度 + 几何刚度）
//! ```
//!
//! 与线性单元的关键区别：**应变是 Green 应变**，因此刚体转动下应变为零
//! （小应变张量做不到这一点，会虚假产生应变与应力）。
//! 这正是判断 TL 实现是否正确的最强判据。
//!
//! 几何刚度项 `∫GᵀSG` 与屈曲分析里的 `K_g` 同源，此处用的是**当前应力 S**。

use super::continuum::{
    assign_solid_ortho, hex_face_pressure, solid_d_mat, validate_solid_material, HEX_GAUSS8,
};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{sigma_solid, Orthotropic3D};

/// TL 六面体（8 节点，线性弹性有限变形）。
///
/// ## P5.2 接入范围
///
/// * ✅ **非线性静力**（`solve_static_nonlinear`）与**弧长法**（`solve_arc_length`）；
/// * ✅ **线性静力**（`solve_linear` 在零构形取切线，等价于线性 `hex8` 的小变形极限）；
/// * ✅ **面压力**（6 个面，按**初始构形**面积积分 ⇒ 死荷载；与 `Hex8` 同一套
///   面编号，见 [`crate::element::continuum`] 模块文档）；
/// * ✅ 自重 / 集中质量（按**初始**体积 `ρV₀`，与 `Hex8` 同口径）；
/// * ❌ 温度、材料非线性（用 `Hex8J2`）、模态/屈曲/时程/施工阶段（入口显式拒绝）。
#[derive(Debug, Clone)]
pub struct Hex8TL {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 质量密度（kg/m³）；`0` = 无质量（只影响自重/集中质量）。
    pub density: f64,
    /// 6 个面的压力（初始构形上的死荷载；面编号同 `Hex8`）。
    pub face_pressure: [f64; 6],
    /// SAP2000 实体局部坐标系欧拉角 `[A, B, C]`（弧度，绕 Z→Y′→X″；缺省 `[0,0,0]` = 全局 `(X,Y,Z)`）。
    pub local_angles: [f64; 3],
    /// 可选三维正交各向异性材料（圣维南–基尔希霍夫有限变形超弹性 `S = D:E`）。
    pub ortho: Option<Orthotropic3D>,
    /// 可选材料主轴单位正交基 `[e1, e2, e3]`（全局坐标行向量，右手系；缺省 `None` = 用 `local_angles` 导出）。
    pub mat_axes: Option<[[f64; 3]; 3]>,
}

impl Hex8TL {
    pub fn new(id: u32, nodes: [u32; 8], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            density: 0.0,
            face_pressure: [0.0; 6],
            local_angles: [0.0; 3],
            ortho: None,
            mat_axes: None,
        }
    }

    /// 设置实体局部坐标系欧拉角 `(A, B, C)`（弧度，对齐 SAP2000 Solid Local Axes）。
    pub fn with_local_angles(mut self, a: f64, b: f64, c: f64) -> Self {
        self.local_angles = [a, b, c];
        self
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

    fn effective_d_solid(&self) -> Result<[f64; 36]> {
        solid_d_mat(
            "hex8_tl",
            self.id,
            self.e,
            self.nu,
            self.local_angles,
            self.ortho,
            self.mat_axes,
        )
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

    /// **Green 应变能** `Π = ∫ ½E:D:E dV₀`（P5.2，诊断 / 基准用）。
    ///
    /// 与 [`Element::tangent`] 严格配套：`f_int = ∂Π/∂u`、
    /// `K = ∂²Π/∂u²`（几何刚度的 `S:δ²E` 项也来自它）。测试
    /// `geometric_tl.rs::tl_internal_force_is_energy_gradient` 用中心差分钉住
    /// 这条关系（旧实现缺 `B_NL` 项，相对差 1.8e-1）。
    pub fn strain_energy(&self, ctx: &ElemCtx) -> Result<f64> {
        let u = ctx.local_u();
        let d = self.effective_d_solid()?;
        let mut w = 0.0f64;
        for &(gx, gy, gz) in &HEX_GAUSS8 {
            let (dn, _b, det) = self.gauss_b(ctx, gx, gy, gz)?;
            let mut h = [0.0f64; 9];
            for i in 0..8 {
                let (ux, uy, uz) = (u[3 * i], u[3 * i + 1], u[3 * i + 2]);
                for r in 0..3 {
                    let dnr = dn[i][r];
                    h[r * 3] += ux * dnr;
                    h[r * 3 + 1] += uy * dnr;
                    h[r * 3 + 2] += uz * dnr;
                }
            }
            let mut strain = [0.0f64; 6];
            strain[0] = h[0];
            strain[1] = h[4];
            strain[2] = h[8];
            strain[3] = h[1] + h[3];
            strain[4] = h[5] + h[7];
            strain[5] = h[2] + h[6];
            let mut ht_h = [0.0f64; 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut acc = 0.0;
                    for m in 0..3 {
                        acc += h[m * 3 + i] * h[m * 3 + j];
                    }
                    ht_h[i * 3 + j] = acc;
                }
            }
            strain[0] += 0.5 * ht_h[0];
            strain[1] += 0.5 * ht_h[4];
            strain[2] += 0.5 * ht_h[8];
            strain[3] += ht_h[1];
            strain[4] += ht_h[5];
            strain[5] += ht_h[2];
            let s = sigma_solid(&d, &strain);
            let mut e2 = 0.0;
            for r in 0..6 {
                e2 += strain[r] * s[r];
            }
            w += 0.5 * e2 * det;
        }
        Ok(w)
    }

    /// **初始构形**体积（`∫ dV₀`，2×2×2 Gauss；自重/集中质量用）。
    ///
    /// 与 `tangent()` 的参考雅可比同一套 `HEX_GAUSS8` 点，退化参考构形返回
    /// `DEGENERATE_ELEMENT`（与 `tangent` 同口径）。
    pub fn reference_volume(&self, ctx: &ElemCtx) -> Result<f64> {
        let signs = [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ];
        let mut v = 0.0f64;
        for &(gx, gy, gz) in &HEX_GAUSS8 {
            let mut j = [0.0f64; 9];
            for (i, s) in signs.iter().enumerate() {
                let dxi = s.0 * (1.0 + s.1 * gy) * (1.0 + s.2 * gz) / 8.0;
                let deta = s.1 * (1.0 + s.0 * gx) * (1.0 + s.2 * gz) / 8.0;
                let dzeta = s.2 * (1.0 + s.0 * gx) * (1.0 + s.1 * gy) / 8.0;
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
            let det = det3(&j);
            if det.abs() < 1e-300 {
                return Err(FemError::DegenerateElement(format!(
                    "hex8_tl {} 参考雅可比为零",
                    self.id
                )));
            }
            v += det;
        }
        Ok(v)
    }

    /// **面压力**的等效结点荷载（6 个面之和，全局分量，长度 24）。
    ///
    /// 按**初始构形**的面面积向量积分（死荷载：方向与大小不随变形改变，
    /// 与 `Element::equivalent_nodal_loads` 的常数语义一致）。面编号与结点顺序
    /// 同 `Hex8`。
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

    /// 每个 Gauss 点：`dN/dX`（8×3）、B_L（6×24，行主序）与参考 `det J₀`。
    ///
    /// `B_L` 与线性 `Hex8` 的 `B` 逐位相同（作用在位移上得小应变），
    /// 刚度/内力/几何刚度都从这一份 `B_L` 与 `dn` 出发。
    fn gauss_b(
        &self,
        ctx: &ElemCtx,
        gx: f64,
        gy: f64,
        gz: f64,
    ) -> Result<([[f64; 3]; 8], [f64; 144], f64)> {
        const SIGNS: [(f64, f64, f64); 8] = [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ];
        // 参考构形雅可比（行 = 参数方向、列 = 空间坐标；与 Hex8 同一转置约定）
        let mut j = [0.0f64; 9];
        let mut dxi = [0.0f64; 8];
        let mut deta = [0.0f64; 8];
        let mut dzeta = [0.0f64; 8];
        for (i, s) in SIGNS.iter().enumerate() {
            dxi[i] = s.0 * (1.0 + s.1 * gy) * (1.0 + s.2 * gz) / 8.0;
            deta[i] = s.1 * (1.0 + s.0 * gx) * (1.0 + s.2 * gz) / 8.0;
            dzeta[i] = s.2 * (1.0 + s.0 * gx) * (1.0 + s.1 * gy) / 8.0;
            let p = ctx.coords[i];
            j[0] += dxi[i] * p[0];
            j[1] += dxi[i] * p[1];
            j[2] += dxi[i] * p[2];
            j[3] += deta[i] * p[0];
            j[4] += deta[i] * p[1];
            j[5] += deta[i] * p[2];
            j[6] += dzeta[i] * p[0];
            j[7] += dzeta[i] * p[1];
            j[8] += dzeta[i] * p[2];
        }
        let det = det3(&j).abs();
        if det < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "hex8_tl {} 参考雅可比为零",
                self.id
            )));
        }
        let inv = inv3(&j);
        // dN/dX（∇_x N = J^{-T}·∇_ξ N，与 Hex8::b_matrix 同一约定）
        let mut dn = [[0.0f64; 3]; 8];
        let mut b = [0.0f64; 144];
        for i in 0..8 {
            for r in 0..3 {
                dn[i][r] =
                    inv[r * 3] * dxi[i] + inv[r * 3 + 1] * deta[i] + inv[r * 3 + 2] * dzeta[i];
            }
            let c = 3 * i;
            let (dx, dy, dz) = (dn[i][0], dn[i][1], dn[i][2]);
            b[c] = dx;
            b[24 + c + 1] = dy;
            b[2 * 24 + c + 2] = dz;
            b[3 * 24 + c] = dy;
            b[3 * 24 + c + 1] = dx;
            b[4 * 24 + c + 1] = dz;
            b[4 * 24 + c + 2] = dy;
            b[5 * 24 + c] = dz;
            b[5 * 24 + c + 2] = dx;
        }
        Ok((dn, b, det))
    }
}

fn det3(j: &[f64; 9]) -> f64 {
    j[0] * (j[4] * j[8] - j[5] * j[7]) - j[1] * (j[3] * j[8] - j[5] * j[6])
        + j[2] * (j[3] * j[7] - j[4] * j[6])
}

fn inv3(j: &[f64; 9]) -> [f64; 9] {
    let det = det3(j);
    let di = 1.0 / det;
    let mut o = [0.0f64; 9];
    o[0] = (j[4] * j[8] - j[5] * j[7]) * di;
    o[1] = (j[2] * j[7] - j[1] * j[8]) * di;
    o[2] = (j[1] * j[5] - j[2] * j[4]) * di;
    o[3] = (j[5] * j[6] - j[3] * j[8]) * di;
    o[4] = (j[0] * j[8] - j[2] * j[6]) * di;
    o[5] = (j[2] * j[3] - j[0] * j[5]) * di;
    o[6] = (j[3] * j[7] - j[4] * j[6]) * di;
    o[7] = (j[1] * j[6] - j[0] * j[7]) * di;
    o[8] = (j[0] * j[4] - j[1] * j[3]) * di;
    o
}

impl Element for Hex8TL {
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

    /// 与线性 `Hex8` **同一语义**：`ndf == 6` 时实体结点没有转动自由度，
    /// 转动分量 `[3,4,5]` 精确无刚度（线性静力下由内核隐式固定并列入
    /// `autoConstrained`）；`ndf == 3` 返回空。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        Ok(if ndf == 6 { vec![3, 4, 5] } else { Vec::new() })
    }

    /// **P5.2 几何非线性实体**标记：非线性静力 / 弧长法**允许**（`ensure_no_solid`
    /// 只拒绝 [`Element::is_solid`] 的线性实体），模态/屈曲/P-Δ/时程/施工阶段
    /// 由 `ensure_no_geometric_solid` 显式拒绝。
    fn is_geometric_solid(&self) -> bool {
        true
    }

    /// 总 Lagrangian 实体的应力恢复未接通（第二 PK / 柯西应力需要 push-forward）；
    /// 结果中显式列为 `solidStressesSkipped`，不冒充应力零。
    fn solid_stress_skip_kind(&self) -> Option<&'static str> {
        Some("hex8-tl")
    }

    /// 与线性实体相同的 `ndf` 约束：只接受 3（纯实体）或 6（与框架/壳混合）。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        if self.ortho.is_some() || self.mat_axes.is_some() {
            validate_solid_material(
                "hex8_tl",
                self.id,
                self.e,
                self.nu,
                self.local_angles,
                self.ortho,
                self.mat_axes,
            )?;
        }
        if !matches!(model.ndf, 3 | 6) {
            return Err(FemError::Invalid(format!(
                "hex8_tl {} 需要模型 ndf = 3（纯实体，每结点 u,v,w）或 6（实体与框架/壳\
                 混合的 3D 模型），当前模型 ndf = {}：ndf = 4/5 无法表达实体的平动\
                 或与框架混合的转动分量，几何非线性实体不能装配到该模型",
                self.id, model.ndf
            )));
        }
        Ok(())
    }

    /// **一致切线**与**内力**（总 Lagrangian）。
    ///
    /// ## 公式（2026-11 修正：补全非线性应变-位移项）
    ///
    /// 弱形式 `∫ S : δE dV₀ = δuᵀ·f_int` 要求 `f_int = ∫ Bᵀ·S dV₀`，
    /// 其中 `B = B_L + B_NL(u)` 是**完整**的应变-位移矩阵（`δE = B·δu`）。
    ///
    /// * 线性部分 `B_L`：与线性 `Hex8` 的 `B` 逐位相同；
    /// * 非线性部分 `B_NL`（Green 应变二次项 `½HᵀH` 的导数），对结点 `j` 的
    ///   分量 `a`：`g_j = Hᵀ·(dN_j/dX)`，
    ///
    ///   ```text
    ///     B_NL[E_aa][(j,a)] = g_j[a]
    ///     B_NL[γ_ab][(j,b)] = g_j[a]，B_NL[γ_ab][(j,a)] = g_j[b]
    ///   ```
    ///
    /// 因此
    ///
    /// ```text
    ///   f_int = ∫ BᵀS dV₀
    ///   K     = ∫ Bᵀ·D·B dV₀ + K_geo
    ///   K_geo[(i,p)][(j,q)] = (∫ ∇N_i·∇N_j dV₀)·S_pq        （S 的 3×3 全块）
    /// ```
    ///
    /// ## ⚠️ 已修复的缺陷（P5.2 首版发现）
    ///
    /// 旧实现只算 `f_int = ∫B_LᵀS`、`K = ∫B_LᵀDB_L + K_geo^{diag}`，其中旧几何
    /// 刚度是 `δ_pq·(∇N_iᵀ S ∇N_j)`（分量对角）。这两处都**不是**弱形式的导数：
    ///
    /// * 内力缺 `B_NLᵀS` ⇒ 大应变下轴向力少 `(1+ε)` 因子、Newton 只剩拟牛顿
    ///   收敛（实测每增量步 15+ 次迭代，且网格越细越差）；
    /// * 几何刚度块结构错（应为 `S_pq` 全 3×3 块，不是分量对角）。
    ///
    /// 用**能量二阶差分**判定（`tests/geometric_tl.rs::tl_tangent_matches_energy_hessian`）：
    /// 修正后 `K` 与能量 Hessian 相对差 **< 1e-7**，旧实现 **> 6e-2**。
    /// 内力与能量梯度相对差：修正后 **< 1e-10**，旧实现 **1.8e-1**。
    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let u = ctx.local_u();
        let d = self.effective_d_solid()?;
        let mut k = vec![0.0f64; 24 * 24];
        let mut f = vec![0.0f64; 24];
        for &(gx, gy, gz) in &HEX_GAUSS8 {
            let (dn, mut b, det) = self.gauss_b(ctx, gx, gy, gz)?;
            // 位移梯度 H[r][c] = ∂u_c/∂X_r
            let mut h = [0.0f64; 9];
            for i in 0..8 {
                let (ux, uy, uz) = (u[3 * i], u[3 * i + 1], u[3 * i + 2]);
                for r in 0..3 {
                    let dnr = dn[i][r];
                    h[r * 3] += ux * dnr;
                    h[r * 3 + 1] += uy * dnr;
                    h[r * 3 + 2] += uz * dnr;
                }
            }
            // Green 应变（Voigt：E_aa 与工程剪应变 γ_ab = 2E_ab）
            let mut strain = [0.0f64; 6];
            strain[0] = h[0];
            strain[1] = h[4];
            strain[2] = h[8];
            strain[3] = h[1] + h[3];
            strain[4] = h[5] + h[7];
            strain[5] = h[2] + h[6];
            let mut ht_h = [0.0f64; 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut acc = 0.0;
                    for m in 0..3 {
                        acc += h[m * 3 + i] * h[m * 3 + j];
                    }
                    ht_h[i * 3 + j] = acc;
                }
            }
            strain[0] += 0.5 * ht_h[0];
            strain[1] += 0.5 * ht_h[4];
            strain[2] += 0.5 * ht_h[8];
            strain[3] += ht_h[1];
            strain[4] += ht_h[5];
            strain[5] += ht_h[2];

            // 补全 B = B_L + B_NL(u)（δE = B·δu）
            for (j, dnj) in dn.iter().enumerate() {
                let c = 3 * j;
                // g = Hᵀ·dN_j（g[c] = Σ_m H[m][c]·dN_j[m]）
                let g = [
                    h[0] * dnj[0] + h[3] * dnj[1] + h[6] * dnj[2],
                    h[1] * dnj[0] + h[4] * dnj[1] + h[7] * dnj[2],
                    h[2] * dnj[0] + h[5] * dnj[1] + h[8] * dnj[2],
                ];
                b[c] += g[0];
                b[24 + c + 1] += g[1];
                b[2 * 24 + c + 2] += g[2];
                // γ_xy = u_y + v_x + (g_x·u_y + g_y·u_x)
                b[3 * 24 + c + 1] += g[0];
                b[3 * 24 + c] += g[1];
                // γ_yz = v_z + w_y + (g_y·u_z + g_z·u_y)
                b[4 * 24 + c + 2] += g[1];
                b[4 * 24 + c + 1] += g[2];
                // γ_zx = w_x + u_z + (g_z·u_x + g_x·u_z)
                b[5 * 24 + c] += g[2];
                b[5 * 24 + c + 2] += g[0];
            }

            // 第二 Piola–Kirchhoff 应力 S = D:E
            let svec = sigma_solid(&d, &strain);
            // f_int = ∫ Bᵀ·S dV₀
            for a in 0..24 {
                let mut acc = 0.0;
                for r in 0..6 {
                    acc += b[r * 24 + a] * svec[r];
                }
                f[a] += acc * det;
            }
            // K_mat = ∫ Bᵀ·(D·B) dV₀
            let mut db = [0.0f64; 6 * 24];
            for r in 0..6 {
                for c in 0..24 {
                    let mut acc = 0.0;
                    for q in 0..6 {
                        acc += d[r * 6 + q] * b[q * 24 + c];
                    }
                    db[r * 24 + c] = acc;
                }
            }
            for a in 0..24 {
                for c in 0..24 {
                    let mut acc = 0.0;
                    for r in 0..6 {
                        acc += b[r * 24 + a] * db[r * 24 + c];
                    }
                    k[a * 24 + c] += acc * det;
                }
            }
            // K_geo = ∫ (∇N_i·∇N_j)·S_pq（3×3 全块；见上面公式）
            let tau = [
                svec[0], svec[3], svec[5], svec[3], svec[1], svec[4], svec[5], svec[4], svec[2],
            ];
            let mut w = [[0.0f64; 8]; 8];
            for i in 0..8 {
                for j in 0..8 {
                    let mut acc = 0.0;
                    for c in 0..3 {
                        acc += dn[i][c] * dn[j][c];
                    }
                    w[i][j] = acc * det;
                }
            }
            for i in 0..8 {
                for j in 0..8 {
                    let wij = w[i][j];
                    if wij == 0.0 {
                        continue;
                    }
                    for p in 0..3 {
                        for q in 0..3 {
                            k[(3 * i + p) * 24 + (3 * j + q)] += wij * tau[p * 3 + q];
                        }
                    }
                }
            }
        }
        // f_int = ∫BᵀS − f_eq：面压力是死荷载，装配时进入 RHS，必须从内力扣掉
        //（trait 约定 `f_int = K·u − f_eq`；无非零面压时不做任何浮点运算）。
        let f_eq = self.face_load(ctx)?;
        if f_eq.iter().any(|&v| v != 0.0) {
            for a in 0..24 {
                f[a] -= f_eq[a];
            }
        }
        Ok((k, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.face_load(ctx)
    }

    /// 面压力（`face` 从 **1** 开始，6 个面；正 = 沿该面**外法向**）。
    ///
    /// 按**初始构形**面积积分（总 Lagrangian 的死荷载），因此
    /// `equivalent_nodal_loads()` 是常数向量，不随变形更新。
    fn set_face_pressure(&mut self, face: usize, q: f64) -> Result<()> {
        if !(1..=6).contains(&face) {
            return Err(FemError::Invalid(format!(
                "hex8_tl {} 的面编号必须是 1..=6（面 1 = ζ−，面 2 = ζ+，面 3 = η−，\
                 面 4 = η+，面 5 = ξ−，面 6 = ξ+），实际 {face}",
                self.id
            )));
        }
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "hex8_tl {} 的面 {face} 压力必须是有限值，实际 {q}",
                self.id
            )));
        }
        self.face_pressure[face - 1] = q;
        Ok(())
    }

    /// 清除 `hex8_tl` 的全部荷载状态：6 个面的压力（保留密度、正交各向异性
    /// 材料、局部方向等结构属性）。
    fn clear_loads(&mut self) -> Result<()> {
        self.face_pressure = [0.0; 6];
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    /// 自重按**初始构形**体积 `ρV₀g` 均分到 8 个结点的 `−z` 分量
    /// （与线性 `Hex8` 同口径）。
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let total = self.density * self.reference_volume(ctx)? * g;
        for i in 0..8 {
            f[3 * i + 2] -= total / 8.0;
        }
        Ok(f)
    }

    /// 集中质量 `ρV₀/8`（每个平动分量；与线性 `Hex8` 同口径）。
    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 24];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let total = self.density * self.reference_volume(ctx)?;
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
            "hex8_tl",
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
