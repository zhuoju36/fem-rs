//! **三角形平壳单元 Shell3**：3 节点，每节点 6 自由度 `(u,v,w,θx,θy,θz)`。
//!
//! ## 组成（与 [`super::shell4::Shell4`] 的结构对齐）
//!
//! ```text
//!   局部坐标系 (e1, e2, e3)：e1 沿 1-2 边，e3 为法向，e2 = e3 × e1
//!   ├─ 膜     ：CST 常应变三角（局部 u,v），厚度 t            —— 1 点积分
//!   ├─ 弯曲   ：DKT 离散 Kirchhoff 三角（局部 w,θx,θy）        —— 3 点积分（Batoz 1980）
//!   └─ 钻孔   ：θz 加人工小刚度（drilling_factor × 最大对角元），缺省 1e-4
//! ```
//!
//! 自由度布局与 `Shell4` **逐位相同**（每节点 `u,v,w,θx,θy,θz`），因此三角单元
//! 与四边形单元可以在同一模型里混用（过渡网格、洞边、DXF 三角面）。
//!
//! ## 局部系与符号
//!
//! * `e1 = normalize(p2 − p1)`；
//! * `e3 = normalize((p2 − p1) × (p3 − p1))`（节点 1→2→3 右手定则）；
//! * `e2 = e3 × e1`。平面三角形上 `(e1,e2,e3)` 是**右手正交**单位基。
//!
//! 板弯曲的曲率与 `Shell4` 同一约定：
//!
//! ```text
//!   κx = ∂θy/∂x ,  κy = −∂θx/∂y ,  κxy = ∂θy/∂y − ∂θx/∂x
//!   M  = Db·κ ,    Db = D_plane·t³/12
//! ```
//!
//! Kirchhoff 约束在 DKT 中是 `θx = ∂w/∂y`、`θy = −∂w/∂x`（与 Shell4 的
//! `γxz = w,x + θy = 0`、`γyz = w,y − θx = 0` 一致）。
//!
//! ## DKT（Batoz 1980）
//!
//! 采用 Batoz–Bathe–Ho 的 DKT 离散 Kirchhoff 三角：
//!
//! * 转角 `θx, θy` 用 6 节点二次形函数插值；三个边中点转角由 Kirchhoff 条件
//!   消去（`θx_k = w,y`、`θy_k = −w,x`，`w` 为 3 节点 9 参数不完全三次场）；
//! * 曲率由转角一阶导得到，是面积坐标的线性函数；3 点积分（面积坐标
//!   `(1/6,1/6,2/3)` 及其轮换，权重和 1）对二次被积函数精确；
//! * 无横向剪应变 ⇒ 薄板极限不剪切锁死；厚板（跨厚比 < 10）会偏刚（ADR-0025
//!   已记录，不是缺陷）。
//!
//! 形状函数逐项复现 Batoz 的 `Hx/Hy` 及其偏导（与 OpenSees `ShellDKGT` 的
//! `shapeBend` 同一组公式，只把节点/面积坐标顺序对齐到本仓库约定）。
//!
//! ## 钻孔自由度
//!
//! CST 膜不含 `θz`。与 `Shell4` 相同，在每个节点的 `θz` 对角加
//! `drilling_factor × max|K_local 对角|`（缺省 `1e-4`）：只消除整体矩阵奇异，
//! 对膜/弯物理结果的影响是 `1e-4` 量级。刚体运动测试用
//! [`Shell3::with_drilling_factor`] 置 0 验证**物理**刚体模态零能量。
//!
//! ## 退化与错误
//!
//! 零面积（三点共线 / 1-2 边长为零）显式报
//! `shell3 {id} has zero area`（与 `Tri3` 同文案）。
//!
//! ## 诊断接口
//!
//! [`Shell3::area`]、[`Shell3::volume`]、[`Shell3::membrane_stress`]、
//! [`Shell3::bending_moment`] 供结果恢复/测试使用。`membrane_stress` 为常应变
//! （1 个采样点），`bending_moment` 在 3 个积分点各取一个（弯矩沿单元线性）。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 三角形 3 点积分（面积坐标）。权重和为 1，对二次多项式精确。
const QP: [[f64; 3]; 3] = [
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
];
/// 3 点积分权重（`∫ f dA = A·Σ w·f`）。
const QW: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

/// DKT 弯曲形状函数在一点的值与一阶偏导。
///
/// 9 分量顺序为 `[w1, θx1, θy1, w2, θx2, θy2, w3, θx3, θy3]`；
/// `hx` 插值 `θy`，`hy` 插值 `−θx`（Batoz 的 `Hx/Hy`）。
#[derive(Clone, Copy, Default)]
#[allow(dead_code)] // hx/hy 保留给白盒/诊断（值插值），刚度只用偏导
struct BatozShapes {
    hx: [f64; 9],
    hy: [f64; 9],
    hx_x: [f64; 9],
    hx_y: [f64; 9],
    hy_x: [f64; 9],
    hy_y: [f64; 9],
}

/// **Batoz (1980) DKT 形状函数**。
///
/// `lxy` 是三角形三节点的局部二维坐标（`lxy[0]` = 节点 1），`l` 是面积坐标
/// `(L1,L2,L3)`，且要求三角形按 1→2→3 为**逆时针**（局部有向面积 > 0）。
fn batoz_shapes(lxy: &[[f64; 2]; 3], l: [f64; 3]) -> BatozShapes {
    let x = [lxy[0][0], lxy[1][0], lxy[2][0]];
    let y = [lxy[0][1], lxy[1][1], lxy[2][1]];

    // Batoz 记号 x_ij = x_i − x_j
    let x12 = x[0] - x[1];
    let x23 = x[1] - x[2];
    let x31 = x[2] - x[0];
    let y12 = y[0] - y[1];
    let y23 = y[1] - y[2];
    let y31 = y[2] - y[0];
    let l12 = x12 * x12 + y12 * y12;
    let l23 = x23 * x23 + y23 * y23;
    let l31 = x31 * x31 + y31 * y31;

    // 边中点系数：4 对应 2-3 边、5 对应 3-1 边、6 对应 1-2 边
    let a4 = -x23 / l23;
    let b4 = 0.75 * x23 * y23 / l23;
    let c4 = 0.25 * (x23 * x23 - 2.0 * y23 * y23) / l23;
    let d4 = -y23 / l23;
    let e4 = 0.25 * (y23 * y23 - 2.0 * x23 * x23) / l23;

    let a5 = -x31 / l31;
    let b5 = 0.75 * x31 * y31 / l31;
    let c5 = 0.25 * (x31 * x31 - 2.0 * y31 * y31) / l31;
    let d5 = -y31 / l31;
    let e5 = 0.25 * (y31 * y31 - 2.0 * x31 * x31) / l31;

    let a6 = -x12 / l12;
    let b6 = 0.75 * x12 * y12 / l12;
    let c6 = 0.25 * (x12 * x12 - 2.0 * y12 * y12) / l12;
    let d6 = -y12 / l12;
    let e6 = 0.25 * (y12 * y12 - 2.0 * x12 * x12) / l12;

    let p4 = 6.0 * a4;
    let p5 = 6.0 * a5;
    let p6 = 6.0 * a6;
    let t4 = 6.0 * d4;
    let t5 = 6.0 * d5;
    let t6 = 6.0 * d6;
    let q4 = 4.0 * b4;
    let q5 = 4.0 * b5;
    let q6 = 4.0 * b6;
    let r4 = 3.0 * y23 * y23 / l23;
    let r5 = 3.0 * y31 * y31 / l31;
    let r6 = 3.0 * y12 * y12 / l12;

    let (l1, l2, l3) = (l[0], l[1], l[2]);
    // 6 节点二次 Lagrange 形函数
    let n0 = l1 * (2.0 * l1 - 1.0);
    let n1 = l2 * (2.0 * l2 - 1.0);
    let n2 = l3 * (2.0 * l3 - 1.0);
    let n3 = 4.0 * l2 * l3;
    let n4 = 4.0 * l3 * l1;
    let n5 = 4.0 * l1 * l2;

    let mut hx = [0.0f64; 9];
    let mut hy = [0.0f64; 9];

    // Hx（= θy）
    hx[0] = (a6 * n5 - a5 * n4) * 1.5;
    hx[1] = b5 * n4 + b6 * n5;
    hx[2] = n0 - c5 * n4 - c6 * n5;
    hx[3] = (a4 * n3 - a6 * n5) * 1.5;
    hx[4] = b6 * n5 + b4 * n3;
    hx[5] = n1 - c6 * n5 - c4 * n3;
    hx[6] = (a5 * n4 - a4 * n3) * 1.5;
    hx[7] = b4 * n3 + b5 * n4;
    hx[8] = n2 - c4 * n3 - c5 * n4;

    // Hy（= −θx）
    hy[0] = (d6 * n5 - d5 * n4) * 1.5;
    hy[1] = -n0 + e5 * n4 + e6 * n5;
    hy[2] = -b5 * n4 - b6 * n5;
    hy[3] = (d4 * n3 - d6 * n5) * 1.5;
    hy[4] = -n1 + e6 * n5 + e4 * n3;
    hy[5] = -b6 * n5 - b4 * n3;
    hy[6] = (d5 * n4 - d4 * n3) * 1.5;
    hy[7] = -n2 + e4 * n3 + e5 * n4;
    hy[8] = -b4 * n3 - b5 * n4;

    // Hx,ξ / Hx,η / Hy,ξ / Hy,η（对面积坐标 L2=ξ、L3=η）
    let mut t0 = [0.0f64; 9]; // Hx,ξ
    t0[0] = p6 * (1.0 - 2.0 * l2) + (p5 - p6) * l3;
    t0[1] = q6 * (1.0 - 2.0 * l2) - (q5 + q6) * l3;
    t0[2] = -4.0 + 6.0 * (l2 + l3) + r6 * (1.0 - 2.0 * l2) - l3 * (r5 + r6);
    t0[3] = -p6 * (1.0 - 2.0 * l2) + l3 * (p4 + p6);
    t0[4] = q6 * (1.0 - 2.0 * l2) - l3 * (q6 - q4);
    t0[5] = -2.0 + 6.0 * l2 + r6 * (1.0 - 2.0 * l2) + l3 * (r4 - r6);
    t0[6] = -l3 * (p5 + p4);
    t0[7] = l3 * (q4 - q5);
    t0[8] = -l3 * (r5 - r4);

    let mut t1 = [0.0f64; 9]; // Hx,η
    t1[0] = -p5 * (1.0 - 2.0 * l3) - l2 * (p6 - p5);
    t1[1] = q5 * (1.0 - 2.0 * l3) - l2 * (q5 + q6);
    t1[2] = -4.0 + 6.0 * (l2 + l3) + r5 * (1.0 - 2.0 * l3) - l2 * (r5 + r6);
    t1[3] = l2 * (p4 + p6);
    t1[4] = l2 * (q4 - q6);
    t1[5] = -l2 * (r6 - r4);
    t1[6] = p5 * (1.0 - 2.0 * l3) - l2 * (p4 + p5);
    t1[7] = q5 * (1.0 - 2.0 * l3) + l2 * (q4 - q5);
    t1[8] = -2.0 + 6.0 * l3 + r5 * (1.0 - 2.0 * l3) + l2 * (r4 - r5);

    let mut t2 = [0.0f64; 9]; // Hy,ξ
    t2[0] = t6 * (1.0 - 2.0 * l2) + l3 * (t5 - t6);
    t2[1] = 1.0 + r6 * (1.0 - 2.0 * l2) - l3 * (r5 + r6);
    t2[2] = -q6 * (1.0 - 2.0 * l2) + l3 * (q5 + q6);
    t2[3] = -t6 * (1.0 - 2.0 * l2) + l3 * (t4 + t6);
    t2[4] = -1.0 + r6 * (1.0 - 2.0 * l2) + l3 * (r4 - r6);
    t2[5] = -q6 * (1.0 - 2.0 * l2) - l3 * (q4 - q6);
    t2[6] = -l3 * (t4 + t5);
    t2[7] = l3 * (r4 - r5);
    t2[8] = -l3 * (q4 - q5);

    let mut t3 = [0.0f64; 9]; // Hy,η
    t3[0] = -t5 * (1.0 - 2.0 * l3) - l2 * (t6 - t5);
    t3[1] = 1.0 + r5 * (1.0 - 2.0 * l3) - l2 * (r5 + r6);
    t3[2] = -q5 * (1.0 - 2.0 * l3) + l2 * (q5 + q6);
    t3[3] = l2 * (t4 + t6);
    t3[4] = l2 * (r4 - r6);
    t3[5] = -l2 * (q4 - q6);
    t3[6] = t5 * (1.0 - 2.0 * l3) - l2 * (t4 + t5);
    t3[7] = -1.0 + r5 * (1.0 - 2.0 * l3) + l2 * (r4 - r5);
    t3[8] = -q5 * (1.0 - 2.0 * l3) - l2 * (q4 - q5);

    // 2A = (p2−p1)×(p3−p1)
    let two_a = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    let inv = 1.0 / two_a;

    let mut s = BatozShapes { hx, hy, ..Default::default() };
    for i in 0..9 {
        // d/dx = (∂/∂ξ)·ξ,x + (∂/∂η)·η,x，ξ,x = y31/2A、η,x = y12/2A
        s.hx_x[i] = t0[i] * y31 * inv + t1[i] * y12 * inv;
        s.hx_y[i] = t0[i] * (-x31) * inv + t1[i] * (-x12) * inv;
        s.hy_x[i] = t2[i] * y31 * inv + t3[i] * y12 * inv;
        s.hy_y[i] = t2[i] * (-x31) * inv + t3[i] * (-x12) * inv;
    }
    s
}

/// 三角形平壳单元。
#[derive(Debug, Clone)]
pub struct Shell3 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 厚度
    pub thickness: f64,
    /// 材料密度（自重 / 集中质量用；0 = 不参与）
    pub density: f64,
    /// 钻孔自由度相对刚度（相对局部最大对角元）
    pub drilling_factor: f64,
}

impl Shell3 {
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            drilling_factor: 1e-4,
        }
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置钻孔自由度的相对刚度（用于刚体运动测试：置 0 关闭人工项）。
    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 局部坐标系：返回（原点, R 的 3 行 = 局部轴在全局中的方向）。
    ///
    /// `e1` 沿 1→2 边、`e3` 由 1→2→3 右手定则、`e2 = e3 × e1`。
    /// 退化（零面积）显式报 `shell3 {id} has zero area`。
    pub fn local_frame(&self, ctx: &ElemCtx) -> Result<([f64; 3], [[f64; 3]; 3])> {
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
        let d12 = sub(p[1], p[0]);
        let d13 = sub(p[2], p[0]);
        let l12 = norm(d12);
        let l13 = norm(d13);
        let mut n = cross(d12, d13);
        let two_a = norm(n);
        // 相对退化判据：2A（长度²）相对最长边平方（长度²）可忽略
        // ⇒ 三点共线 / 边长退化
        let scale2 = (l12 * l12).max(l13 * l13).max(1e-300);
        if l12 < 1e-300 || two_a <= 1e-14 * scale2 {
            return Err(FemError::DegenerateElement(format!(
                "shell3 {} has zero area",
                self.id
            )));
        }
        let e1 = [d12[0] / l12, d12[1] / l12, d12[2] / l12];
        for v in n.iter_mut() {
            *v /= two_a;
        }
        let e3 = n;
        let e2 = cross(e3, e1);
        Ok((p[0], [e1, e2, e3]))
    }

    /// 平面应力 D（3×3）。
    fn d_plane(&self) -> [f64; 9] {
        let c = self.e / (1.0 - self.nu * self.nu);
        let g = (1.0 - self.nu) / 2.0;
        [c, c * self.nu, 0.0, c * self.nu, c, 0.0, 0.0, 0.0, c * g]
    }

    /// 局部二维坐标（原点在节点 1）与旋转矩阵。
    fn local_xy(&self, ctx: &ElemCtx) -> Result<([[f64; 2]; 3], [[f64; 3]; 3])> {
        let (o, r) = self.local_frame(ctx)?;
        let mut lxy = [[0.0f64; 2]; 3];
        for i in 0..3 {
            let q = [
                ctx.coords[i][0] - o[0],
                ctx.coords[i][1] - o[1],
                ctx.coords[i][2] - o[2],
            ];
            lxy[i][0] = r[0][0] * q[0] + r[0][1] * q[1] + r[0][2] * q[2];
            lxy[i][1] = r[1][0] * q[0] + r[1][1] * q[1] + r[1][2] * q[2];
        }
        Ok((lxy, r))
    }

    /// 把全局位移向量变换到**局部分量**（诊断/结果恢复用）。
    ///
    /// `ElemCtx::u` 是全局位移；[`Self::membrane_stress`] / [`Self::bending_moment`]
    /// 的 B 矩阵按局部自由度定义，因此先做 `u_local = R·u_global`。
    fn local_u_vector(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let (_, r) = self.local_frame(ctx)?;
        let ug = ctx.local_u();
        let mut ul = vec![0.0f64; 18];
        for i in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    ul[6 * i + a] += r[a][b] * ug[6 * i + b];
                    ul[6 * i + 3 + a] += r[a][b] * ug[6 * i + 3 + b];
                }
            }
        }
        Ok(ul)
    }

    /// 单元面积（诊断用；退化返回 0）。
    pub fn area(&self, ctx: &ElemCtx) -> f64 {
        let p = ctx.coords;
        if p.len() < 3 {
            return 0.0;
        }
        let d12 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let d13 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let c = [
            d12[1] * d13[2] - d12[2] * d13[1],
            d12[2] * d13[0] - d12[0] * d13[2],
            d12[0] * d13[1] - d12[1] * d13[0],
        ];
        0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    }

    /// 单元体积（诊断用）= 面积 × 厚度。
    pub fn volume(&self, ctx: &ElemCtx) -> f64 {
        self.area(ctx) * self.thickness
    }

    /// 局部弯曲刚度 `Db = D_plane·t³/12`（3×3，行主序）。
    fn d_bend(&self) -> [f64; 9] {
        let dp = self.d_plane();
        let f3 = self.thickness * self.thickness * self.thickness / 12.0;
        [
            dp[0] * f3,
            dp[1] * f3,
            0.0,
            dp[3] * f3,
            dp[4] * f3,
            0.0,
            0.0,
            0.0,
            dp[8] * f3,
        ]
    }

    /// 局部刚度（18×18）。
    fn local_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane();
        let db = self.d_bend();
        let n = 18usize;
        let mut k = vec![0.0f64; n * n];

        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5
            * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));

        // ---- 膜：CST 常应变，1 点积分（K = t·A·BᵀDB）
        let b = [
            y[1] - y[2],
            y[2] - y[0],
            y[0] - y[1],
        ];
        let c = [
            -x[1] + x[2],
            -x[2] + x[0],
            -x[0] + x[1],
        ];
        let inv2a = 1.0 / (2.0 * area);
        let mut bm = vec![0.0f64; 3 * n];
        for i in 0..3 {
            let dnx = b[i] * inv2a;
            let dny = c[i] * inv2a;
            bm[0 * n + 6 * i] = dnx;
            bm[1 * n + 6 * i + 1] = dny;
            bm[2 * n + 6 * i] = dny;
            bm[2 * n + 6 * i + 1] = dnx;
        }
        for a in 0..n {
            for cc in 0..n {
                let mut s = 0.0f64;
                for rr in 0..3 {
                    for ss in 0..3 {
                        s += bm[rr * n + a] * dp[rr * 3 + ss] * bm[ss * n + cc];
                    }
                }
                k[a * n + cc] += s * t * area;
            }
        }

        // ---- 弯曲：DKT，3 点积分
        for (qp, wgt) in QP.iter().zip(QW.iter()) {
            let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
            // χx = Hx,x ；χy = Hy,y ；χxy = Hx,y + Hy,x
            let mut bb = vec![0.0f64; 3 * n];
            for i in 0..3 {
                let cc = 6 * i;
                for j in 0..3 {
                    let dof = cc + 2 + j; // 局部 w,θx,θy = 6i+2..6i+4
                    let idx = 3 * i + j;
                    bb[0 * n + dof] = sh.hx_x[idx];
                    bb[1 * n + dof] = sh.hy_y[idx];
                    bb[2 * n + dof] = sh.hx_y[idx] + sh.hy_x[idx];
                }
            }
            let w = wgt * area;
            for a in 0..n {
                for cc in 0..n {
                    let mut s = 0.0f64;
                    for rr in 0..3 {
                        for ss in 0..3 {
                            s += bb[rr * n + a] * db[rr * 3 + ss] * bb[ss * n + cc];
                        }
                    }
                    k[a * n + cc] += s * w;
                }
            }
        }

        // ---- 钻孔刚度（θz 无物理刚度，人工小量避免奇异）
        let mut scale = 0.0f64;
        for i in 0..n {
            scale = scale.max(k[i * n + i].abs());
        }
        let kd = scale * self.drilling_factor;
        for i in 0..3 {
            k[(6 * i + 5) * n + 6 * i + 5] += kd;
        }
        // 对称化
        for a in 0..n {
            for bb in (a + 1)..n {
                let v = 0.5 * (k[a * n + bb] + k[bb * n + a]);
                k[a * n + bb] = v;
                k[bb * n + a] = v;
            }
        }
        Ok(k)
    }

    /// **膜应力**（局部板坐标，`[σxx, σyy, σxy]`）。
    ///
    /// CST 是常应变单元，只有 1 个采样点。
    pub fn membrane_stress(&self, ctx: &ElemCtx) -> Result<Vec<[f64; 3]>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let dp = self.d_plane();
        let u = self.local_u_vector(ctx)?;
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5
            * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
        let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
        let inv2a = 1.0 / (2.0 * area);
        let mut eps = [0.0f64; 3];
        for i in 0..3 {
            let dnx = b[i] * inv2a;
            let dny = c[i] * inv2a;
            eps[0] += dnx * u[6 * i];
            eps[1] += dny * u[6 * i + 1];
            eps[2] += dny * u[6 * i] + dnx * u[6 * i + 1];
        }
        let mut sig = [0.0f64; 3];
        for rr in 0..3 {
            for cc in 0..3 {
                sig[rr] += dp[rr * 3 + cc] * eps[cc];
            }
        }
        Ok(vec![sig])
    }

    /// **弯矩** `M = Db·κ`（局部板坐标，`[Mxx, Myy, Mxy]`，3 个积分点）。
    ///
    /// 曲率与 `Shell4` 同号：`κ = [∂θy/∂x, −∂θx/∂y, ∂θy/∂y − ∂θx/∂x]`，
    /// `+Mxx` 对应 `+κx`（`−w,xx`）。
    pub fn bending_moment(&self, ctx: &ElemCtx) -> Result<Vec<[f64; 3]>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let db = self.d_bend();
        let u = self.local_u_vector(ctx)?;
        let mut out = Vec::with_capacity(3);
        for qp in QP.iter() {
            let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
            let mut kappa = [0.0f64; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let idx = 3 * i + j;
                    let du = u[6 * i + 2 + j];
                    kappa[0] += sh.hx_x[idx] * du;
                    kappa[1] += sh.hy_y[idx] * du;
                    kappa[2] += (sh.hx_y[idx] + sh.hy_x[idx]) * du;
                }
            }
            let mut m = [0.0f64; 3];
            for rr in 0..3 {
                for cc in 0..3 {
                    m[rr] += db[rr * 3 + cc] * kappa[cc];
                }
            }
            out.push(m);
        }
        Ok(out)
    }

}

impl Element for Shell3 {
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
        let n = 18usize;
        // T：局部 = T·全局（每节点两个 3×3 的 R 块）
        let mut tmat = vec![0.0f64; n * n];
        for i in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * n + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * n + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        // K_global = Tᵀ K_local T
        let mut tmp = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmat[c * n + a] * kl[c * n + b];
                }
                tmp[a * n + b] = s;
            }
        }
        let mut kg = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmp[a * n + c] * tmat[c * n + b];
                }
                kg[a * n + b] = s;
            }
        }
        let u = ctx.local_u();
        let mut f = vec![0.0f64; n];
        for a in 0..n {
            let mut s = 0.0;
            for b in 0..n {
                s += kg[a * n + b] * u[b];
            }
            f[a] = s;
        }
        Ok((kg, f))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let total = self.density * self.thickness * self.area(ctx) * g;
        // 自重沿全局 −z；与 Shell4 同口径，每节点均分
        for i in 0..3 {
            f[6 * i + 2] -= total / 3.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 18];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let total = self.density * self.thickness * self.area(ctx);
        for i in 0..3 {
            for c in 0..3 {
                m[6 * i + c] += total / 3.0;
            }
        }
        Ok(m)
    }
}
