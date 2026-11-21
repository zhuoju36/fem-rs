//! **平壳单元（平壳 = 膜 + 板弯曲）**：4 节点，每节点 6 自由度 `(u,v,w,θx,θy,θz)`。
//!
//! ## 组成
//!
//! ```text
//!   局部坐标系 (e1, e2, e3)：e1 沿 1-2 边，e3 为法向，e2 = e3 × e1
//!   ├─ 膜     ：Q4 平面应力（局部 u,v），厚度 t          —— 2×2 Gauss
//!   ├─ 弯曲   ：MITC4 板（局部 w,θx,θy），弯曲刚度 t³/12 —— 2×2 Gauss
//!   └─ 钻孔   ：θz 加人工小刚度（避免奇异），量级 ~1e-4 × 膜刚度
//! ```
//!
//! ## 为什么用 MITC4 而不是普通 Q4 板
//!
//! 4 节点 Mindlin 板若直接用位移插值求横向剪应变，薄板时 **剪切锁死**（结果偏刚几个量级）。
//! MITC4（Bathe–Dvorkin）把**协变剪应变**在 4 条边的中点采样、再线性插值：
//!
//! ```text
//!   γ_ξz(ξ,η) = ½(1−η)·γ_ξz(ξ=0,η=−1) + ½(1+η)·γ_ξz(ξ=0,η=+1)
//!   γ_ηz(ξ,η) = ½(1−ξ)·γ_ηz(ξ=−1,η=0) + ½(1+ξ)·γ_ηz(ξ=+1,η=0)
//! ```
//!
//! 再经 `[γxz,γyz] = J⁻¹·[γξz,γηz]` 转回笛卡尔分量。这样薄板极限下不锁死，
//! 且厚板仍保有 Mindlin 的剪切变形能力。
//!
//! ## 面荷载（法向均布压力）
//!
//! `Shell4::pressure` 是**单元属性**（builder `with_pressure(q)`），与 `Frame2D::udl`
//! 同一套设计。选择单元属性而不是单独的 `set_shell_pressure(id, q)` 接口的理由：
//!
//! 1. `Element::tangent` 只能拿到 `ElemCtx`（坐标 + 位移），拿不到模型级 `Loads`；
//!    而 `f_int = K·u − f_equiv` 必须知道 `q` 才能扣掉面荷载。单元属性是唯一不
//!    改动装配/RHS 路径就能让内力自洽的做法；
//! 2. `Model::elements: Vec<Box<dyn Element>>` 没有 downcast，外部按 id 回写压力
//!    需要额外注册表；单元属性在创建时一次到位；
//! 3. 与框架 UDL 的行为一致，`assemble` 只是多调用一次 `equivalent_nodal_loads`，
//!    不需要 `analysis.rs` 任何改动。
//!
//! 压力方向：局部 z（单元法向 `e3`）由节点 **1→2→3→4 右手定则**决定；
//! **正 `q` 沿 +n**。要"向下压"（−全局 Z）就取 `q = −p_z`（单元水平时）。
//! 一般方向由调用方投影：`q = p_z · n_z`，内核只认沿单元法向的标量。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

const GP: f64 = 0.577_350_269_189_625_8;
const SHEAR_FACTOR: f64 = 5.0 / 6.0;

/// 节点局部参数坐标（与节点编号 1..4 对应）。
const NODE_XI: [f64; 4] = [-1.0, 1.0, 1.0, -1.0];
const NODE_ETA: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];

/// Q4 形函数及其参数导数。
#[inline]
fn shape_q4(xi: f64, eta: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let mut n = [0.0f64; 4];
    let mut dxi = [0.0f64; 4];
    let mut deta = [0.0f64; 4];
    for i in 0..4 {
        let (sx, sy) = (NODE_XI[i], NODE_ETA[i]);
        n[i] = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta);
        dxi[i] = 0.25 * sx * (1.0 + sy * eta);
        deta[i] = 0.25 * sy * (1.0 + sx * xi);
    }
    (n, dxi, deta)
}

/// 平壳单元。
#[derive(Debug, Clone)]
pub struct Shell4 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 厚度
    pub thickness: f64,
    pub density: f64,
    /// **法向均布压力**（力/面积）。
    ///
    /// 装配时由 [`Element::equivalent_nodal_loads`] 折算为 4 个角点的
    /// **一致等效节点荷载**（`∫ N_i·q·n dA`，2×2 Gauss）。
    ///
    /// * `None` —— 不受面荷载（与旧行为逐位一致）；
    /// * `Some(q)` —— 沿单元法向的单位面积压力，**正值沿 +n**。
    ///
    /// 法向约定：局部 z（`e3`）由节点 **1→2→3→4 右手定则**决定，也与
    /// `local_frame` 的对角线叉积同向。因此"向 −n 压"（楼面/墙面常见的
    /// 向下荷载）取 `q < 0`。
    ///
    /// ⚠️ 内核只认**沿单元法向的标量**；全局 Z 等方向的面荷载由调用方投影：
    /// `q = p_z · n_z`（`n_z` = 单元法向的全局 Z 分量），或等价地用全局压力
    /// 向量与 `n` 的点积。内核不做全局→局部投影，因为一个全局方向的面荷载
    /// 投影到翘曲单元后并不是常数分布（见 `pressure_load_global` 文档）。
    pub pressure: Option<f64>,
    /// 钻孔自由度的相对刚度（相对于膜刚度尺度）
    pub drilling_factor: f64,
}

impl Shell4 {
    pub fn new(id: u32, nodes: [u32; 4], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            pressure: None,
            drilling_factor: 1e-4,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置**法向均布压力** `q`（力/面积，正值沿单元法向 +n）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 局部坐标系：返回（原点, R 的 3 行 = 局部轴在全局中的方向）。
    fn local_frame(&self, ctx: &ElemCtx) -> Result<([f64; 3], [[f64; 3]; 3])> {
        let p = ctx.coords;
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let e1v = sub(p[1], p[0]);
        let l1 = norm(e1v);
        if l1 < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "shell4 {} 的 1-2 边长度为零",
                self.id
            )));
        }
        let e1 = [e1v[0] / l1, e1v[1] / l1, e1v[2] / l1];
        // 法向：用对角线叉积（对畸变四边形更稳）
        let d1 = sub(p[2], p[0]);
        let d2 = sub(p[3], p[1]);
        let mut e3 = cross(d1, d2);
        let l3 = norm(e3);
        if l3 < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "shell4 {} 共线（法向无法确定）",
                self.id
            )));
        }
        for v in e3.iter_mut() {
            *v /= l3;
        }
        let e2 = cross(e3, e1);
        let l2 = norm(e2);
        let e2 = [e2[0] / l2, e2[1] / l2, e2[2] / l2];
        Ok((p[0], [e1, e2, e3]))
    }

    /// 2D 平面应力 D（3×3）。
    fn d_plane(&self) -> [f64; 9] {
        let c = self.e / (1.0 - self.nu * self.nu);
        let g = (1.0 - self.nu) / 2.0;
        [c, c * self.nu, 0.0, c * self.nu, c, 0.0, 0.0, 0.0, c * g]
    }

    /// 局部 2D 坐标与面积。
    fn local_xy(&self, ctx: &ElemCtx) -> Result<([[f64; 2]; 4], [[f64; 3]; 3])> {
        let (_, r) = self.local_frame(ctx)?;
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        Ok((lxy, r))
    }

    /// 参数点处：雅可比元素与形函数导数的物理分量。
    fn jac_at(lxy: &[[f64; 2]; 4], xi: f64, eta: f64) -> Result<([f64; 4], [f64; 4], f64)> {
        let (_, dxi, deta) = shape_q4(xi, eta);
        let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..4 {
            xs += dxi[i] * lxy[i][0];
            ys += dxi[i] * lxy[i][1];
            xe += deta[i] * lxy[i][0];
            ye += deta[i] * lxy[i][1];
        }
        // J = [[xs, ys], [xe, ye]]（行 = ξ / η 方向）
        let det = xs * ye - ys * xe;
        if det.abs() < 1e-300 {
            return Err(FemError::DegenerateElement("shell4 雅可比为零".into()));
        }
        let i11 = ye / det;
        let i12 = -ys / det;
        let i21 = -xe / det;
        let i22 = xs / det;
        let mut dnx = [0.0f64; 4];
        let mut dny = [0.0f64; 4];
        for i in 0..4 {
            dnx[i] = i11 * dxi[i] + i12 * deta[i];
            dny[i] = i21 * dxi[i] + i22 * deta[i];
        }
        Ok((dnx, dny, det))
    }

    /// **法向均布压力的一致等效节点荷载**（全局分量，长度 24）。
    ///
    /// 4 节点等参壳的一致性节点力为
    ///
    /// ```text
    ///   f_i = ∫ N_i(ξ,η) · q · n dA
    ///       = Σ_gp  N_i(ξ_gp,η_gp) · q · (r,_ξ × r,_η)      （2×2 Gauss，权重 = 1）
    /// ```
    ///
    /// 其中 `r(ξ,η) = Σ N_j(ξ,η)·p_j` 是**三维**等参映射，`r,_ξ × r,_η` 是曲面
    /// 面积向量（大小 = `|J|`，方向 = 该点的曲面法向）。这样：
    ///
    /// * **平面矩形**：`r,_ξ × r,_η` 为常数 `A·n`，且 `Σ_gp N_i = 1`，
    ///   于是 `f_i = q·A/4 · n`；与测试侧手工加 `q·A/4` 逐位等价；
    /// * **平面梯形**：`|J|` 对 `ξ,η` 线性，`N_i·|J|` 的奇次项积分恰为零，
    ///   仍有 `f_i = q·A/4 · n`（A = 真实多边形面积）——2×2 Gauss 对
    ///   每个变量 3 次以内精确；
    /// * **翘曲（非共面）四边形**：用真实曲面面积向量，荷载跟随曲面法向，
    ///   比"投影到平均平面"更接近壳面的实际受压状态。
    ///
    /// 符号：正 `q` 沿 +n，`n` 由节点 1→2→3→4 的右手定则（`local_frame` 的 `e3`）
    /// 定出；每个 Gauss 点的面积向量都先与该参考法向点积定向，保证翘曲单元上
    /// 不会出现个别积分点反号。
    fn pressure_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        let q = match self.pressure {
            Some(q) if q != 0.0 => q,
            _ => return Ok(f),
        };
        let (_, r) = self.local_frame(ctx)?;
        let e3 = r[2];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (n, dxi, deta) = shape_q4(gx, gy);
                let mut r_xi = [0.0f64; 3];
                let mut r_eta = [0.0f64; 3];
                for i in 0..4 {
                    for c in 0..3 {
                        r_xi[c] += dxi[i] * ctx.coords[i][c];
                        r_eta[c] += deta[i] * ctx.coords[i][c];
                    }
                }
                // 面积向量 a = r,ξ × r,η（大小 = |J|，方向 = 曲面法向）
                let mut a = [
                    r_xi[1] * r_eta[2] - r_xi[2] * r_eta[1],
                    r_xi[2] * r_eta[0] - r_xi[0] * r_eta[2],
                    r_xi[0] * r_eta[1] - r_xi[1] * r_eta[0],
                ];
                // 用单元参考法向 e3 定向：+q 始终沿 +e3 一侧
                if a[0] * e3[0] + a[1] * e3[1] + a[2] * e3[2] < 0.0 {
                    for v in a.iter_mut() {
                        *v = -*v;
                    }
                }
                for i in 0..4 {
                    let c = 6 * i;
                    f[c] += q * n[i] * a[0];
                    f[c + 1] += q * n[i] * a[1];
                    f[c + 2] += q * n[i] * a[2];
                }
            }
        }
        Ok(f)
    }

    /// 某采样点的**协变剪应变** B 行（各 1×12，局部 dof 顺序 w,θx,θy）。
    fn covariant_shear(lxy: &[[f64; 2]; 4], xi: f64, eta: f64) -> ([f64; 12], [f64; 12]) {
        let (n, dxi, deta) = shape_q4(xi, eta);
        let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..4 {
            xs += dxi[i] * lxy[i][0];
            ys += dxi[i] * lxy[i][1];
            xe += deta[i] * lxy[i][0];
            ye += deta[i] * lxy[i][1];
        }
        let mut b_xi = [0.0f64; 12];
        let mut b_eta = [0.0f64; 12];
        for i in 0..4 {
            let c = 3 * i;
            // γ_ξz = w,ξ + x,ξ·θy − y,ξ·θx
            b_xi[c] = dxi[i];
            b_xi[c + 1] = -ys * n[i];
            b_xi[c + 2] = xs * n[i];
            // γ_ηz = w,η + x,η·θy − y,η·θx
            b_eta[c] = deta[i];
            b_eta[c + 1] = -ye * n[i];
            b_eta[c + 2] = xe * n[i];
        }
        (b_xi, b_eta)
    }

    /// 局部刚度（24×24）。
    fn local_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane();
        let f3 = t * t * t / 12.0;
        let db = [
            dp[0] * f3, dp[1] * f3, 0.0,
            dp[3] * f3, dp[4] * f3, 0.0,
            0.0, 0.0, dp[8] * f3,
        ];
        let g_shear = self.e / (2.0 * (1.0 + self.nu));
        let ds = SHEAR_FACTOR * g_shear * t;

        // MITC4 采样：A(0,−1) 下边、C(0,+1) 上边（ξ 向）；
        //             D(−1,0) 左边、B(+1,0) 右边（η 向）
        let (bxi_a, _) = Self::covariant_shear(&lxy, 0.0, -1.0);
        let (bxi_c, _) = Self::covariant_shear(&lxy, 0.0, 1.0);
        let (_, beta_d) = Self::covariant_shear(&lxy, -1.0, 0.0);
        let (_, beta_b) = Self::covariant_shear(&lxy, 1.0, 0.0);

        let n = 24usize;
        let mut k = vec![0.0f64; n * n];

        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                let (nn, _, _) = shape_q4(gx, gy);

                // ---- 膜 B（3×24）：局部 dof 6i, 6i+1 = u,v
                let mut bm = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[0 * n + c] = dnx[i];
                    bm[1 * n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                }
                // ---- 弯曲 B（3×24）：局部 dof 6i+2..6i+4 = w,θx,θy
                let mut bb = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    // κx = ∂θy/∂x
                    bb[0 * n + c + 4] = dnx[i];
                    // κy = −∂θx/∂y
                    bb[1 * n + c + 3] = -dny[i];
                    // κxy = ∂θy/∂y − ∂θx/∂x
                    bb[2 * n + c + 3] = -dnx[i];
                    bb[2 * n + c + 4] = dny[i];
                }
                // ---- MITC4 剪切 B（2×24）
                let (_, _, _) = (0.0, 0.0, 0.0);
                // 需要 J⁻¹：由 jac_at 的 det 与元素重建
                let (mut xs, mut ys, mut xe, mut ye) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                {
                    let (_, dxi, deta) = shape_q4(gx, gy);
                    for i in 0..4 {
                        xs += dxi[i] * lxy[i][0];
                        ys += dxi[i] * lxy[i][1];
                        xe += deta[i] * lxy[i][0];
                        ye += deta[i] * lxy[i][1];
                    }
                }
                let i11 = ye / det;
                let i12 = -ys / det;
                let i21 = -xe / det;
                let i22 = xs / det;
                let mut bs = vec![0.0f64; 2 * n];
                for i in 0..4 {
                    let c12 = 3 * i;
                    let c24 = 6 * i;
                    let gxi = 0.5 * (1.0 - gy) * bxi_a[c12]
                        + 0.5 * (1.0 + gy) * bxi_c[c12];
                    let gxi1 = 0.5 * (1.0 - gy) * bxi_a[c12 + 1]
                        + 0.5 * (1.0 + gy) * bxi_c[c12 + 1];
                    let gxi2 = 0.5 * (1.0 - gy) * bxi_a[c12 + 2]
                        + 0.5 * (1.0 + gy) * bxi_c[c12 + 2];
                    let geta = 0.5 * (1.0 - gx) * beta_d[c12]
                        + 0.5 * (1.0 + gx) * beta_b[c12];
                    let geta1 = 0.5 * (1.0 - gx) * beta_d[c12 + 1]
                        + 0.5 * (1.0 + gx) * beta_b[c12 + 1];
                    let geta2 = 0.5 * (1.0 - gx) * beta_d[c12 + 2]
                        + 0.5 * (1.0 + gx) * beta_b[c12 + 2];
                    // [γxz; γyz] = J⁻¹ [γξz; γηz]
                    bs[0 * n + c24 + 2] = i11 * gxi + i12 * geta;
                    bs[0 * n + c24 + 3] = i11 * gxi1 + i12 * geta1;
                    bs[0 * n + c24 + 4] = i11 * gxi2 + i12 * geta2;
                    bs[1 * n + c24 + 2] = i21 * gxi + i22 * geta;
                    bs[1 * n + c24 + 3] = i21 * gxi1 + i22 * geta1;
                    bs[1 * n + c24 + 4] = i21 * gxi2 + i22 * geta2;
                }
                let _ = nn;

                // ---- 累加 K = t·BmᵀDpBm + BbᵀDbBb + BsᵀDsBs
                let wgt = det.abs();
                let mut kloc = vec![0.0f64; n * n];
                let mut add_term = |b: &[f64], d: &[f64], rows: usize, cols: usize, scale: f64| {
                    for a in 0..cols {
                        for c in 0..cols {
                            let mut s = 0.0;
                            for p in 0..rows {
                                for q in 0..rows {
                                    s += b[p * cols + a] * d[p * rows + q] * b[q * cols + c];
                                }
                            }
                            kloc[a * cols + c] += s * scale;
                        }
                    }
                };
                add_term(&bm, &dp, 3, n, wgt * t);
                add_term(&bb, &db, 3, n, wgt);
                add_term(&bs, &[ds, 0.0, 0.0, ds], 2, n, wgt);
                for a in 0..n * n {
                    k[a] += kloc[a];
                }
            }
        }

        // ---- 钻孔刚度（θz 无物理刚度，人工小量避免奇异）
        let mut scale = 0.0f64;
        for i in 0..n {
            scale = scale.max(k[i * n + i].abs());
        }
        let kd = scale * self.drilling_factor;
        for i in 0..4 {
            k[(6 * i + 5) * n + 6 * i + 5] += kd;
        }
        // 对称化
        for a in 0..n {
            for b in (a + 1)..n {
                let v = 0.5 * (k[a * n + b] + k[b * n + a]);
                k[a * n + b] = v;
                k[b * n + a] = v;
            }
        }
        Ok(k)
    }
}

impl Element for Shell4 {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let kl = self.local_stiffness(ctx)?;
        let (_, r) = self.local_frame(ctx)?;
        // 构造 24×24 变换 T（块对角，每节点 3×3 的 R）
        let mut tmat = vec![0.0f64; 24 * 24];
        for i in 0..4 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * 24 + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * 24 + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        // K_global = Tᵀ K_local T
        let mut tmp = vec![0.0f64; 24 * 24];
        for a in 0..24 {
            for b in 0..24 {
                let mut s = 0.0;
                for c in 0..24 {
                    s += tmat[c * 24 + a] * kl[c * 24 + b];
                }
                tmp[a * 24 + b] = s;
            }
        }
        let mut kg = vec![0.0f64; 24 * 24];
        for a in 0..24 {
            for b in 0..24 {
                let mut s = 0.0;
                for c in 0..24 {
                    s += tmp[a * 24 + c] * tmat[c * 24 + b];
                }
                kg[a * 24 + b] = s;
            }
        }
        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // 面荷载 `q` 是**单元属性**，不是节点集中力：装配时它的等效节点荷载
        // 进入 RHS（`f_equiv`），因此单元内力必须扣掉同一份 `f_equiv`，
        // 否则反力会多算一份面荷载（端力/反力正确、位移也正确的假象）。
        let u = ctx.local_u();
        let f_equiv = self.pressure_load_global(ctx)?;
        let mut f = vec![0.0f64; 24];
        for a in 0..24 {
            let mut s = 0.0;
            for b in 0..24 {
                s += kg[a * 24 + b] * u[b];
            }
            f[a] = s - f_equiv[a];
        }
        Ok((kg, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.pressure_load_global(ctx)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 板壳几何刚度：由**膜内力**（Nx, Ny, Nxy，单位宽度）作用在横向位移 w 上
        //
        //   K_g = ∫ [∂w/∂x, ∂w/∂y]·[Nx Nxy; Nxy Ny]·[∂w/∂x; ∂w/∂y] dV
        //
        // 膜内力由当前位移的**面内应变**经 D_plane 求得（σ·t）。
        let (lxy, r) = self.local_xy(ctx)?;
        let dp = self.d_plane();
        let t = self.thickness;
        let u = ctx.local_u();
        let n = 24usize;
        let mut kg = vec![0.0f64; n * n];
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (dnx, dny, det) = Self::jac_at(&lxy, gx, gy)?;
                // 面内应变（局部 u,v → 6i, 6i+1）
                let mut bm = vec![0.0f64; 3 * n];
                for i in 0..4 {
                    let c = 6 * i;
                    bm[0 * n + c] = dnx[i];
                    bm[1 * n + c + 1] = dny[i];
                    bm[2 * n + c] = dny[i];
                    bm[2 * n + c + 1] = dnx[i];
                }
                let mut eps = [0.0f64; 3];
                for rr in 0..3 {
                    let mut acc = 0.0;
                    for c in 0..n {
                        acc += bm[rr * n + c] * u[c];
                    }
                    eps[rr] = acc;
                }
                // σ = D·ε（3 分量），膜内力 N = σ·t
                let mut sig = [0.0f64; 3];
                for rr in 0..3 {
                    let mut acc = 0.0;
                    for c in 0..3 {
                        acc += dp[rr * 3 + c] * eps[c];
                    }
                    sig[rr] = acc;
                }
                let nx = sig[0] * t;
                let ny = sig[1] * t;
                let nxy = sig[2] * t;
                // 横向位移梯度 B（2×24，只作用在 w = 6i+2）
                let mut bw = vec![0.0f64; 2 * n];
                for i in 0..4 {
                    let c = 6 * i + 2;
                    bw[0 * n + c] = dnx[i];
                    bw[1 * n + c] = dny[i];
                }
                for a in 0..n {
                    if bw[0 * n + a] == 0.0 && bw[1 * n + a] == 0.0 {
                        continue;
                    }
                    for c in 0..n {
                        let v = bw[0 * n + a] * nx * bw[0 * n + c]
                            + bw[0 * n + a] * nxy * bw[1 * n + c]
                            + bw[1 * n + a] * nxy * bw[0 * n + c]
                            + bw[1 * n + a] * ny * bw[1 * n + c];
                        kg[a * n + c] += v * det;
                    }
                }
            }
        }
        // 对称化
        for a in 0..n {
            for b in (a + 1)..n {
                let v = 0.5 * (kg[a * n + b] + kg[b * n + a]);
                kg[a * n + b] = v;
                kg[b * n + a] = v;
            }
        }
        // 全局化：Tᵀ K_g_local T
        let mut tmat = vec![0.0f64; n * n];
        for i in 0..4 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * n + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * n + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        let mut tmp = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmat[c * n + a] * kg[c * n + b];
                }
                tmp[a * n + b] = s;
            }
        }
        let mut out = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmp[a * n + c] * tmat[c * n + b];
                }
                out[a * n + b] = s;
            }
        }
        Ok(out)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 24];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let (_, r) = self.local_frame(ctx)?;
        // 面积（局部 2D 的 4 点 Gauss）
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        let mut area = 0.0;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (_, dxi, deta) = shape_q4(gx, gy);
                let (mut xs, mut ys, mut xe, mut ye) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..4 {
                    xs += dxi[i] * lxy[i][0];
                    ys += dxi[i] * lxy[i][1];
                    xe += deta[i] * lxy[i][0];
                    ye += deta[i] * lxy[i][1];
                }
                area += (xs * ye - ys * xe).abs();
            }
        }
        let total = self.density * self.thickness * area * g;
        // 自重沿全局 −z（重力方向固定为全局 z），投影到每个节点的全局 w
        for i in 0..4 {
            f[6 * i + 2] -= total / 4.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 24];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let (_, r) = self.local_frame(ctx)?;
        let mut lxy = [[0.0f64; 2]; 4];
        for i in 0..4 {
            let p = ctx.coords[i];
            lxy[i][0] = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2];
            lxy[i][1] = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2];
        }
        let mut area = 0.0;
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                let (_, dxi, deta) = shape_q4(gx, gy);
                let (mut xs, mut ys, mut xe, mut ye) = (0.0, 0.0, 0.0, 0.0);
                for i in 0..4 {
                    xs += dxi[i] * lxy[i][0];
                    ys += dxi[i] * lxy[i][1];
                    xe += deta[i] * lxy[i][0];
                    ye += deta[i] * lxy[i][1];
                }
                area += (xs * ye - ys * xe).abs();
            }
        }
        let total = self.density * self.thickness * area;
        for i in 0..4 {
            for c in 0..3 {
                m[6 * i + c] += total / 4.0;
            }
        }
        Ok(m)
    }
}
