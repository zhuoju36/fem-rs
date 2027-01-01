//! **共旋 3D 梁柱单元**：大位移、大转动、小应变。
//!
//! ## 为什么用"能量法"
//!
//! 3D 大转动的共旋公式里，全局内力与一致切线涉及旋转复合的导数，手推极易出错。
//! 本实现改为：**先写对单元应变能**（共旋局部变形 → 客观的标量），
//! 再由能量数值微分得到内力与切线：
//!
//! ```text
//!   Π(u) = ½·EA·ū²/L₀  +  ½·[θ̄₁;θ̄₂]ᵀ·C·[θ̄₁;θ̄₂]
//!   f_int = ∂Π/∂u ,   K = ∂²Π/∂u² ≈ ∂f/∂u
//! ```
//!
//! 只要能量是客观的（刚体转动下为零），力与切线就自动正确 ——
//! 这一点由测试 `corotational3d_rigid_rotation` 直接检验。
//!
//! ## 运动学
//!
//! 局部轴命名按 **ADR-0021**（bio 仓 `docs/adr/0021-sign-conventions.md`）统一为
//! `e1, e2, e3`。
//!
//! * 初始三轴 `T₀ = [e₁₀ e₂₀ e₃₀]`（由初始坐标定）
//! * 当前弦 `e₁ = (x₂−x₁)/l`，轴向伸长 `ū = l − L₀`
//! * 刚性三轴 `R_r`：把 `e₁₀` 转到 `e₁` 的**最短旋转**
//! * 端部相对转动（局部坐标）：`θ̄ᵢ = T₀ᵀ · axial(R_rᵀ · R(θᵢ))`
//! * 局部刚度 `C`：扭转 `GJ/l·[1 −1; −1 1]`、两向弯曲 `EI/l·[4 2; 2 4]`
//!   `G = E/(2(1+ν))` 由构造函数的 `nu` 决定（与 [`Frame3D`](super::frame3d::Frame3D) 同口径；
//!   早期版本把 `G` 写死成 `E/2.6`，等价于假定 ν=0.3）
//!
//! 节点转动用**旋转向量**（3 分量）表示。
//!
//! ## 端力口径（目标构形局部坐标系）
//!
//! [`Element::local_end_forces`] 返回**变形后局部坐标系**下的 12 元组
//! `[u1,v1,w1,rx1,ry1,rz1,u2,v2,w2,rx2,ry2,rz2]`，与线性
//! [`Frame3D`](super::frame3d::Frame3D) 的局部端力分量/符号完全同口径：
//!
//! * 目标构形局部三轴 `T = [e1, e2, e3]`（行向量 = 局部轴在全局中的方向）：
//!   由应变能里的**刚性三轴** `R_r`（把初始 `e1₀` 以最短旋转转到当前弦
//!   `e1 = (x₂ − x₁)/l`）作用在初始三轴 `T₀` 上得到，即 `e_i = R_r·e_i₀`；
//!   它不含端部相对扭转，扭转由 `θ̄x` 单独度量；
//! * 平动与转动分量都按 `f_local = T·f_global` 旋转（`f_global` 是
//!   [`Element::tangent`] 返回的全局节点内力）；
//! * 分量含义：`local[0]` / `local[6]` 为局部 x 轴力端力（**拉力**时
//!   `N = −local[0] = +local[6] > 0`），`local[1]/local[7]` 为局部 y 剪力，
//!   `local[2]/local[8]` 为局部 z 剪力，`local[3]/local[9]` 为绕局部 x 扭矩，
//!   `local[4]/local[10]` 为绕局部 y 弯矩，`local[5]/local[11]` 为绕局部 z
//!   弯矩；符号为"节点作用在单元上的力"，与线性 `Frame3D` 相同；
//! * 变形后局部轴可由 [`Frame3DCorotational::deformed_triad`] /
//!   [`Element::local_end_axes`] 取得，反向变换回全局分量为
//!   `f_global = Tᵀ·f_local`。

//! ## 不支持的输入（显式拒绝，绝不静默忽略）
//!
//! 共旋单元的局部弯曲刚度是**对角**的（`EIy` / `EIz` 两个独立平面），
//! 应变能里没有惯性积耦合项，也没有刚臂运动学。因此：
//!
//! * **惯性积 `Iyz`**：本单元**不支持**。斜交截面的耦合弯曲请用线性
//!   [`Frame3D`](super::frame3d::Frame3D)（`with_iyz`，小位移）；大位移的耦合弯曲
//!   需要把应变能写成 `½∫ψ'ᵀ·C·ψ'`（`C = E·[[Iy,Iyz],[Iyz,Iz]]`）并对共旋变形求导，
//!   当前未实现。`fem-wasm` 的 `addFrame3DCorotational` 对 `iyz ≠ 0`
//!   显式报 `NOT_IMPLEMENTED`。
//! * **端部刚域偏移**：本单元**不支持**。共旋应变能按两节点连线定义构件几何，
//!   刚臂会同时改变局部坐标系与变形度量。请改为在偏移点建节点 + 刚性 `Link`，
//!   或使用线性 [`Frame3D`](super::frame3d::Frame3D)（`with_offsets`）。
//!   `fem-wasm` 的 `addFrame3DCorotational` 对非零偏移显式报 `NOT_IMPLEMENTED`。

use super::local_axes::sap_frame_axes;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 共旋 3D 梁柱（每节点 6 自由度：u,v,w,θx,θy,θz）。
#[derive(Debug, Clone)]
pub struct Frame3DCorotational {
    pub id: u32,
    nodes: Vec<u32>,
    pub e: f64,
    /// 泊松比 `ν`：`G = E/(2(1+ν))`，只进入**扭转**刚度 `GJ`（局部弯曲为 Euler–Bernoulli）。
    pub nu: f64,
    pub a: f64,
    pub iy: f64,
    pub iz: f64,
    pub j: f64,
    /// 材料密度（kg/m³）。**共旋单元不支持自重/集中质量**：本字段只用于让
    /// [`Element::self_weight`] 在 `density > 0` 时**显式拒绝**（施工阶段
    /// `beginStage(g)` 若给共旋单元密度则报 `NOT_IMPLEMENTED`），而不是
    /// 静默返回零荷载、把整阶段自重丢掉。
    pub density: f64,
    /// 绕局部 `+u` 轴右手旋转角 `beta`（弧度，对齐 SAP2000 `Angle`；缺省 `0`）。
    pub beta: f64,
    /// 扭转剪切模量显式覆盖；`None` → `E/(2(1+ν))`
    pub g_override: Option<f64>,
}

// ---------- 旋转工具 ----------

/// 反对称矩阵作用：`k × v`
fn cross(k: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        k[1] * v[2] - k[2] * v[1],
        k[2] * v[0] - k[0] * v[2],
        k[0] * v[1] - k[1] * v[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 把单位向量 `from` 转到单位向量 `to` 的最短旋转矩阵（行主序 3×3）。
///
/// 共旋应变能的"刚性三轴"与端力恢复共用同一旋转，保证局部轴口径一致。
fn shortest_rotation(from: [f64; 3], to: [f64; 3]) -> [f64; 9] {
    let kk = cross(from, to);
    let s = norm3(kk);
    let c = dot3(from, to).clamp(-1.0, 1.0);
    if s < 1e-12 {
        if c > 0.0 {
            let mut m = [0.0f64; 9];
            m[0] = 1.0;
            m[4] = 1.0;
            m[8] = 1.0;
            m
        } else {
            // 180°：绕任一垂直轴转 π
            let mut axis = cross(from, [1.0, 0.0, 0.0]);
            if norm3(axis) < 1e-6 {
                axis = cross(from, [0.0, 1.0, 0.0]);
            }
            let n = norm3(axis);
            let v = [
                std::f64::consts::PI * axis[0] / n,
                std::f64::consts::PI * axis[1] / n,
                std::f64::consts::PI * axis[2] / n,
            ];
            rot_matrix(v)
        }
    } else {
        let ang = s.atan2(c);
        let n = s;
        rot_matrix([ang * kk[0] / n, ang * kk[1] / n, ang * kk[2] / n])
    }
}

/// 旋转向量（Rodrigues）→ 旋转矩阵（行主序 3×3）。
pub fn rot_matrix(v: [f64; 3]) -> [f64; 9] {
    let th = norm3(v);
    let mut r = [0.0f64; 9];
    if th < 1e-12 {
        // 小角度：I + [v]×
        r[0] = 1.0;
        r[4] = 1.0;
        r[8] = 1.0;
        r[1] = -v[2];
        r[2] = v[1];
        r[3] = v[2];
        r[5] = -v[0];
        r[6] = -v[1];
        r[7] = v[0];
        return r;
    }
    let k = [v[0] / th, v[1] / th, v[2] / th];
    let c = th.cos();
    let s = th.sin();
    let t = 1.0 - c;
    r[0] = c + t * k[0] * k[0];
    r[1] = t * k[0] * k[1] - s * k[2];
    r[2] = t * k[0] * k[2] + s * k[1];
    r[3] = t * k[0] * k[1] + s * k[2];
    r[4] = c + t * k[1] * k[1];
    r[5] = t * k[1] * k[2] - s * k[0];
    r[6] = t * k[0] * k[2] - s * k[1];
    r[7] = t * k[1] * k[2] + s * k[0];
    r[8] = c + t * k[2] * k[2];
    r
}

/// 旋转矩阵 → 旋转向量（log 映射，近 `π` 时走对称半正定轴提取避免 `0/0` 奇异）。
pub fn log_rot(r: &[f64; 9]) -> [f64; 3] {
    let tr = r[0] + r[4] + r[8];
    let c = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0);
    let th = c.acos();
    if th < 1e-8 {
        // 小角度：axial = ½(R − Rᵀ)
        return [
            0.5 * (r[7] - r[5]),
            0.5 * (r[2] - r[6]),
            0.5 * (r[3] - r[1]),
        ];
    }
    if th > std::f64::consts::PI - 1e-5 {
        // 近 180°：`sin(θ) → 0`，从对称阵 `B = ½(R + I)` 最大对角列提取单位转轴 `k`
        let b = [
            [0.5 * (r[0] + 1.0), 0.5 * (r[1] + r[3]), 0.5 * (r[2] + r[6])],
            [0.5 * (r[3] + r[1]), 0.5 * (r[4] + 1.0), 0.5 * (r[5] + r[7])],
            [0.5 * (r[6] + r[2]), 0.5 * (r[7] + r[5]), 0.5 * (r[8] + 1.0)],
        ];
        let mut idx = 0usize;
        if b[1][1] > b[idx][idx] {
            idx = 1;
        }
        if b[2][2] > b[idx][idx] {
            idx = 2;
        }
        let col = [b[0][idx], b[1][idx], b[2][idx]];
        let n = norm3(col);
        let mut k = if n > 1e-15 {
            [col[0] / n, col[1] / n, col[2] / n]
        } else {
            [1.0, 0.0, 0.0]
        };
        let skew = [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
        if dot3(k, skew) < 0.0 {
            k = [-k[0], -k[1], -k[2]];
        }
        return [th * k[0], th * k[1], th * k[2]];
    }
    let s = th.sin();
    let f = th / (2.0 * s);
    [f * (r[7] - r[5]), f * (r[2] - r[6]), f * (r[3] - r[1])]
}

fn mat_vec3(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// Crisfield 共旋梁三轴：用两端节点转动变换后的局部辅助向量 `p = ½(R_i·e2₀ + R_j·e2₀)`
/// 与当前弦 `e1` 正交化构造目标构形局部三轴 `E = [e1; e2; e3]` 及其刚性旋转 `R_r = Eᵀ·T₀`。
///
/// 相比仅靠 `shortest_rotation(e10, e1)`，能准确追踪绕杆轴自转（roll）与 180° 翻转，
/// 在平面弯曲（无自转）下与原最短旋转结果一致。
fn corotational_triad(
    t0: &[[f64; 3]; 3],
    e10: [f64; 3],
    e1: [f64; 3],
    ri: &[f64; 9],
    rj: &[f64; 9],
) -> ([[f64; 3]; 3], [f64; 9]) {
    let pi = mat_vec3(ri, t0[1]);
    let pj = mat_vec3(rj, t0[1]);
    let p = [
        0.5 * (pi[0] + pj[0]),
        0.5 * (pi[1] + pj[1]),
        0.5 * (pi[2] + pj[2]),
    ];
    let c3 = cross(e1, p);
    let n3 = norm3(c3);
    let cur = if n3 > 1e-10 {
        let e3 = [c3[0] / n3, c3[1] / n3, c3[2] / n3];
        let e2 = cross(e3, e1);
        [e1, e2, e3]
    } else {
        // 退化兜底（例如两端相对扭转恰好 180° 使 p ≈ 0 或 p ∥ e1）：改用 e3₀ 平均向量
        let qi = mat_vec3(ri, t0[2]);
        let qj = mat_vec3(rj, t0[2]);
        let q = [
            0.5 * (qi[0] + qj[0]),
            0.5 * (qi[1] + qj[1]),
            0.5 * (qi[2] + qj[2]),
        ];
        let c2 = cross(q, e1);
        let n2 = norm3(c2);
        if n2 > 1e-10 {
            let e2 = [c2[0] / n2, c2[1] / n2, c2[2] / n2];
            let e3 = cross(e1, e2);
            [e1, e2, e3]
        } else {
            let rr = shortest_rotation(e10, e1);
            let mut fallback = [[0.0f64; 3]; 3];
            for i in 0..3 {
                fallback[i] = mat_vec3(&rr, t0[i]);
            }
            fallback
        }
    };
    // R_r = Eᵀ · T₀，满足 R_r · t0[k] = cur[k]
    let mut rr = [0.0f64; 9];
    for a in 0..3 {
        for b in 0..3 {
            rr[a * 3 + b] = cur[0][a] * t0[0][b] + cur[1][a] * t0[1][b] + cur[2][a] * t0[2][b];
        }
    }
    (cur, rr)
}

impl Frame3DCorotational {
    /// 构造共旋 3D 梁柱单元。
    ///
    /// `nu` 决定扭转刚度：`G = E/(2(1+ν))`，与 [`Frame3D::new`](super::frame3d::Frame3D::new)
    /// 的参数顺序/口径一致（`e, nu, a, iy, iz, j`）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
    ) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            a,
            iy,
            iz,
            j,
            density: 0.0,
            beta: 0.0,
            g_override: None,
        }
    }

    /// 设置绕局部 `+u` 轴右手旋转角 `beta`（弧度，对齐 SAP2000 `Angle`）。
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// 设置材料密度（kg/m³）。
    ///
    /// ⚠️ 共旋 3D 梁柱的应变能是 `½·θ̄ᵀ·C·θ̄`，**没有自重一致荷载**这一项；
    /// 因此本单元不支持自重/集中质量。设置 `density > 0` 后调用
    /// [`Element::self_weight`]（施工阶段 `beginStage(g)` 会调用）或
    /// [`Element::lumped_mass`] 都会返回 `NOT_IMPLEMENTED`，**不会**静默给零。
    /// 需要自重的构件请用线性 [`Frame3D`](super::frame3d::Frame3D) 承担，或把
    /// 自重折算成节点力。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 剪切模量 `G = E/(2(1+ν))` 或显式覆盖值（与 `Frame3D::shear_modulus` 同口径）。
    pub fn shear_modulus(&self) -> f64 {
        match self.g_override {
            Some(g) => g,
            None => self.e / (2.0 * (1.0 + self.nu)),
        }
    }

    /// 显式覆盖扭转剪切模量 `G_t`（正交各向异性材料解耦 `E` 与 `G_t`）。
    pub fn with_shear_modulus(mut self, g: f64) -> Self {
        self.g_override = Some(g);
        self
    }

    /// 覆盖泊松比（未覆盖 `G` 时改变扭转刚度 `GJ` 与扭转角）。
    pub fn with_nu(mut self, nu: f64) -> Self {
        self.nu = nu;
        self
    }

    /// 初始三轴（行向量 = SAP2000 `(u, v, w)` 局部轴在全局中的方向），返回 `(u, [u, v, w])`。
    fn initial_triad(&self, ctx: &ElemCtx) -> Result<([f64; 3], [[f64; 3]; 3])> {
        let (_, r) = sap_frame_axes(ctx.coords[0], ctx.coords[1], self.beta).ok_or_else(|| {
            FemError::DegenerateElement(format!("frame3d_corot {} 初始长度为零", self.id))
        })?;
        Ok((r[0], r))
    }

    /// **目标构形（变形后）局部三轴**：行向量 `[u; v; w]` 为局部轴在全局坐标
    /// 中的方向余弦。
    ///
    /// 与应变能中的刚性三轴一致：`T = R_r·T₀`（逐轴 `e_i = R_r·e_i₀`），
    /// `R_r` 是把初始弦 `e1₀` 以最短旋转转到当前弦 `e1` 的旋转。它不含端部
    /// 相对扭转，因此同一单元在刚体转动下三轴随刚体旋转；`u` 轴恒沿当前弦
    /// `(x₂ − x₁)/l`。
    pub fn deformed_triad(&self, ctx: &ElemCtx) -> Result<[[f64; 3]; 3]> {
        let (e10, t0) = self.initial_triad(ctx)?;
        let u = ctx.local_u();
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let x1 = [p1[0] + u[0], p1[1] + u[1], p1[2] + u[2]];
        let x2 = [p2[0] + u[6], p2[1] + u[7], p2[2] + u[8]];
        let dv = [x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2]];
        let l = norm3(dv);
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame3d_corot {} 当前长度为零",
                self.id
            )));
        }
        let e1 = [dv[0] / l, dv[1] / l, dv[2] / l];
        let ri = rot_matrix([u[3], u[4], u[5]]);
        let rj = rot_matrix([u[9], u[10], u[11]]);
        let (cur, _rr) = corotational_triad(&t0, e10, e1, &ri, &rj);
        Ok(cur)
    }

    /// 单元应变能（客观标量）。
    fn strain_energy(&self, ctx: &ElemCtx, u: &[f64]) -> Result<f64> {
        let (e10, t0) = self.initial_triad(ctx)?;
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let d0 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        let l0 = norm3(d0);
        // 当前构形
        let x1 = [p1[0] + u[0], p1[1] + u[1], p1[2] + u[2]];
        let x2 = [p2[0] + u[6], p2[1] + u[7], p2[2] + u[8]];
        let dv = [x2[0] - x1[0], x2[1] - x1[1], x2[2] - x1[2]];
        let l = norm3(dv);
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame3d_corot {} 当前长度为零",
                self.id
            )));
        }
        let e1 = [dv[0] / l, dv[1] / l, dv[2] / l];
        // 轴向能量
        let ubar = l - l0;
        let mut energy = 0.5 * self.e * self.a / l0 * ubar * ubar;

        // 端部转动矩阵与 Crisfield 共旋刚性三轴（含绕轴自转 roll）
        let ri = rot_matrix([u[3], u[4], u[5]]);
        let rj = rot_matrix([u[9], u[10], u[11]]);
        let (_cur, rr) = corotational_triad(&t0, e10, e1, &ri, &rj);
        // R_rel = R_rᵀ·R_i
        let rel_i = mat_t_mul(&rr, &ri);
        let rel_j = mat_t_mul(&rr, &rj);
        let gi = log_rot(&rel_i);
        let gj = log_rot(&rel_j);
        // 投影到初始局部轴：θ̄ = T₀ᵀ·g
        let tbi = [dot3(t0[0], gi), dot3(t0[1], gi), dot3(t0[2], gi)];
        let tbj = [dot3(t0[0], gj), dot3(t0[1], gj), dot3(t0[2], gj)];

        // 局部转动刚度：扭转 + 两向弯曲。
        // `G = E/(2(1+ν))` 跟随构造参数 `nu`（与 Frame3D 同口径）；
        // 旧实现写死 `E/2.6`，等于对所有材料强制 ν=0.3。
        let g_shear = self.shear_modulus();
        let kt = g_shear * self.j / l;
        // 弯曲刚度必须与线性 `Frame3D` 的局部刚度块（`frame3d.rs::local_stiffness`）
        // 同一口径：
        //   `tbi[1]` = 绕局部 **y** 的端部相对转动 θy（对应线性 dofs 2/4/8/10：w, ry）
        //              ⇒ E·**Iy**
        //   `tbi[2]` = 绕局部 **z** 的端部相对转动 θz（对应线性 dofs 1/5/7/11：v, rz）
        //              ⇒ E·**Iz**
        // 早期版本把两者写反（绕 y 用 Iz、绕 z 用 Iy）；矩形/工字形截面
        // （`Iy ≠ Iz`）在几何非线性下强弱轴会静默互换，挠度差 `(h/b)²` 倍。
        // 回归测试：`tests/corotational_iyiz.rs`。
        let ky = self.e * self.iy / l;
        let kz = self.e * self.iz / l;
        // 扭转：½·(GJ/l)·(θx1 − θx2)²
        let dtx = tbi[0] - tbj[0];
        energy += 0.5 * kt * dtx * dtx;
        // 弯曲能量 ½·[θ1;θ2]ᵀ·(EI/l)[4 2; 2 4]·[θ1;θ2]
        //   = ½·k·(4θ1² + 4θ1θ2 + 4θ2²)
        energy +=
            0.5 * ky * (4.0 * tbi[1] * tbi[1] + 4.0 * tbi[1] * tbj[1] + 4.0 * tbj[1] * tbj[1]);
        energy +=
            0.5 * kz * (4.0 * tbi[2] * tbi[2] + 4.0 * tbi[2] * tbj[2] + 4.0 * tbj[2] * tbj[2]);
        Ok(energy)
    }
}

fn mat_t_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    // 计算 aᵀ·b
    let mut out = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[k * 3 + i] * b[k * 3 + j];
            }
            out[i * 3 + j] = s;
        }
    }
    out
}

impl Element for Frame3DCorotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.a)
            .f64(self.iy)
            .f64(self.iz)
            .f64(self.j)
            .f64(self.beta)
            .opt_f64(self.g_override)
            .finish()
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
        &[0, 1, 2, 3, 4, 5]
    }

    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        super::validate_positive("frame3d_corot", self.id, "E", self.e)?;
        super::validate_poisson("frame3d_corot", self.id, self.nu)?;
        super::validate_positive("frame3d_corot", self.id, "A", self.a)?;
        super::validate_positive("frame3d_corot", self.id, "Iy", self.iy)?;
        super::validate_positive("frame3d_corot", self.id, "Iz", self.iz)?;
        super::validate_positive("frame3d_corot", self.id, "J", self.j)?;
        if let Some(g) = self.g_override {
            super::validate_positive("frame3d_corot", self.id, "G", g)?;
        }
        Ok(())
    }

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let u0 = ctx.local_u();
        // 初始长度：差分步长按它取相对量（平动）/ 绝对量（转动，无量纲）
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l0 =
            ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
        // 内力 = ∂Π/∂u；切线 = ∂²Π/∂u²。
        //
        // ## 差分步长的取舍（踩过的坑）
        //
        // 中心差分的总误差 = 截断 O(h²)·Π''' + 舍入 ε·Π/h。老的实现取
        // `h_disp = L₀·1e-6 / h_rot = 1e-6`：**舍入**项占优，切线相对误差约 1e-4，
        // 且内力的舍入噪声 ε·Π/h 在「小应变 + 大位移」算例里足以把 Newton
        // 残差卡在 1e-6 N 量级（见 `tests/corotational_nonlinear_api.rs` 的残差地板说明）。
        //
        // 现在的取法：
        // * 内力用 **4 阶 5 点**格式（截断 (h/L)⁴≈1e-12），步长放大到 `L₀·1e-3 / 1e-3`，
        //   舍入噪声随之下降 1000 倍；
        // * 切线仍用二阶中心差分（Hessian 用 4 阶格式代价是 4 倍），步长 `L₀·1e-4 / 1e-4`，
        //   截断 ≈1e-8、舍入 ≈1e-10 —— Newton 实际收敛阶接近二次（见验收测试）。
        let h_disp = l0;
        let step_grad = |j: usize| {
            if (3..6).contains(&j) || j >= 9 {
                1e-3
            } else {
                h_disp * 1e-3
            }
        };
        let step_hess = |j: usize| {
            if (3..6).contains(&j) || j >= 9 {
                1e-4
            } else {
                h_disp * 1e-4
            }
        };

        /// 4 阶 5 点中心差分：f' ≈ [−f(x+2h) + 8f(x+h) − 8f(x−h) + f(x−2h)]/(12h)
        fn grad4(
            el: &Frame3DCorotational,
            ctx: &ElemCtx,
            u0: &[f64],
            step: &dyn Fn(usize) -> f64,
        ) -> Result<[f64; 12]> {
            let mut f = [0.0f64; 12];
            for j in 0..12 {
                let h = step(j);
                let mut e = [0.0f64; 4];
                for (k, s) in [-2.0f64, -1.0, 1.0, 2.0].iter().enumerate() {
                    let mut u = u0.to_vec();
                    u[j] += s * h;
                    e[k] = el.strain_energy(ctx, &u)?;
                }
                f[j] = (-e[3] + 8.0 * e[2] - 8.0 * e[1] + e[0]) / (12.0 * h);
            }
            Ok(f)
        }

        /// 2 阶中心差分（只给 Hessian 用；精度足够，代价是 4 阶格式的一半）
        fn grad2(
            el: &Frame3DCorotational,
            ctx: &ElemCtx,
            u0: &[f64],
            step: &dyn Fn(usize) -> f64,
        ) -> Result<[f64; 12]> {
            let mut f = [0.0f64; 12];
            for j in 0..12 {
                let h = step(j);
                let mut u = u0.to_vec();
                u[j] += h;
                let ep = el.strain_energy(ctx, &u)?;
                u[j] -= 2.0 * h;
                let em = el.strain_energy(ctx, &u)?;
                f[j] = (ep - em) / (2.0 * h);
            }
            Ok(f)
        }

        let f = grad4(self, ctx, &u0, &step_grad)?;
        // 切线 = ∂f/∂u：Hessian 对精度的要求比内力低（它只决定 Newton **路径**，
        // 不影响收敛终点的残差），因此这里用二阶中心差分，代价减半。
        let mut k = vec![0.0f64; 144];
        for j in 0..12 {
            let h = step_hess(j);
            let mut up = u0.clone();
            up[j] += h;
            let mut um = u0.clone();
            um[j] -= h;
            let gp = grad2(self, ctx, &up, &step_hess)?;
            let gm = grad2(self, ctx, &um, &step_hess)?;
            for a in 0..12 {
                k[a * 12 + j] = (gp[a] - gm[a]) / (2.0 * h);
            }
        }
        // 对称化（数值差分天然不对称；对称化后 LDL^T 才能用）
        for a in 0..12 {
            for b in (a + 1)..12 {
                let v = 0.5 * (k[a * 12 + b] + k[b * 12 + a]);
                k[a * 12 + b] = v;
                k[b * 12 + a] = v;
            }
        }
        Ok((k, f.to_vec()))
    }

    /// 共旋单元**没有自重一致荷载项**（应变能不含重力势），`density > 0` 时
    /// 显式拒绝：施工阶段 `beginStage(g)` 会按密度调用本方法，静默返回零会
    /// **悄悄丢掉整阶段自重**。`density = 0` 时保持历史行为（零向量）。
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        if g != 0.0 && self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "共旋 3D 梁柱单元不支持自重（density > 0）：共旋应变能里没有自重一致\
                 荷载项，无法给出正确的等效节点力。施工阶段里请改用线性 addFrame3D \
                 承担重力，或把自重折算成节点力用 addLoad 施加（不要用密度静默代替）",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "共旋 3D 梁柱单元不支持集中质量（density > 0）：请用线性 addFrame3D\
                 承担质量，或在地震/模态分析里另加节点质量",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    fn set_shear_modulus(&mut self, g: f64) -> Result<()> {
        super::validate_positive("frame3d_corotational", self.id, "G", g)?;
        self.g_override = Some(g);
        Ok(())
    }

    /// 共旋梁柱的端力在**目标构形局部坐标系**下：`f_local = T·f_global`
    /// （`T` 的每行是变形后局部轴，见 [`Self::deformed_triad`]），
    /// 12 元组顺序/符号与线性 `Frame3D` 相同。
    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        if f_global.len() != 12 {
            return Err(FemError::Dimension(format!(
                "frame3d_corot {} 端力长度 {}，期望 12",
                self.id,
                f_global.len()
            )));
        }
        let t = self.deformed_triad(ctx)?;
        let mut out = vec![0.0f64; 12];
        for blk in 0..4 {
            for i in 0..3 {
                let mut s = 0.0;
                for j in 0..3 {
                    s += t[i][j] * f_global[blk * 3 + j];
                }
                out[blk * 3 + i] = s;
            }
        }
        Ok(out)
    }

    fn local_end_axes(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        Ok(Some(self.deformed_triad(ctx)?))
    }
}

// ======================================================================
// ADR-0021 约定测试（白盒）
// ======================================================================

#[cfg(test)]
mod conventions {
    //! **ADR-0021 §三.1：共旋 3D 梁柱初始三角架是单位正交右手阵（det = +1）。**
    //!
    //! 为什么必须白盒：共旋单元的应变能是 `½·θ̄ᵀ·C·θ̄`，`C` 对角；把任一局部轴
    //! 反号，`θ̄` 的对应分量也反号，能量逐项不变。于是 `tangent` / `local_end_forces`
    //! 对 `det = +1` 与 `det = −1` 给出**完全相同**的数值（`SᵀCS = C`）——
    //! 符号错了算出来一模一样，**这正是它危险的地方**。只有直接检查
    //! [`Frame3DCorotational::initial_triad`] 才能钉住手性。
    //!
    //! 若这条约定被破坏（例如把 `e3 = e1 × up` 改成 `up × e1`，或
    //! `e2 = e3 × e1` 改成 `e1 × e3`），下面的 `det ≈ +1` / `e1×e2 = e3` /
    //! 两两正交断言会立刻变红；若把参考向量规则写错（例如总用全局 Y），
    //! 竖直杆用例的 `e1/e2/e3` 数值断言也会红。
    use super::*;

    fn triad(coords: [[f64; 3]; 2]) -> [[f64; 3]; 3] {
        let el = Frame3DCorotational::new(1, [1, 2], 2.0e11, 0.3, 0.01, 1.0e-4, 2.0e-4, 1.0e-4);
        let u = [0.0f64; 12];
        let dofs: Vec<usize> = (0..12).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };
        el.initial_triad(&ctx)
            .expect("非退化杆的 initial_triad 不应失败")
            .1
    }

    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn norm3(a: [f64; 3]) -> f64 {
        dot3(a, a).sqrt()
    }
    fn det3(r: &[[f64; 3]; 3]) -> f64 {
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    /// `R` 的三行 = `e1/e2/e3`：单位、两两正交、右手（`det = +1`、`e1×e2 = e3`）。
    fn assert_triad(r: &[[f64; 3]; 3], label: &str) {
        for (i, &row) in r.iter().enumerate() {
            let n = norm3(row);
            assert!(
                (n - 1.0).abs() < 1e-12,
                "{label}: |e{}| = {n:.16e}，期望 1",
                i + 1
            );
        }
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = dot3(r[i], r[j]);
                assert!(
                    d.abs() < 1e-12,
                    "{label}: e{}·e{} = {d:.3e}，期望 |·| < 1e-12",
                    i + 1,
                    j + 1
                );
            }
        }
        let det = det3(r);
        assert!(
            (det - 1.0).abs() < 1e-12,
            "{label}: det R = {det:.16e}，期望 +1 —— det = −1 是左手基；\
             应变能对轴符号翻转不敏感，这个错误只能靠本条白盒断言抓住"
        );
        let c = cross3(r[0], r[1]);
        for i in 0..3 {
            assert!(
                (c[i] - r[2][i]).abs() < 1e-12,
                "{label}: (e1×e2)[{i}] = {:.16e} ≠ e3[{i}] = {:.16e}",
                c[i],
                r[2][i]
            );
        }
    }

    /// 覆盖 ±X/±Y/±Z（含**向下竖直杆** `e1 = −Z`，历史上出过左手基）、3-4-5 斜杆、
    /// 任意斜向 (1,2,3)。
    #[test]
    fn initial_triad_is_unit_orthonormal_right_handed() {
        let cases: [([f64; 3], [f64; 3], &str); 9] = [
            ([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], "沿 +X"),
            ([0.0, 0.0, 0.0], [-4.0, 0.0, 0.0], "沿 −X"),
            ([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], "沿 +Y"),
            ([0.0, 0.0, 0.0], [0.0, -4.0, 0.0], "沿 −Y"),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], "沿 +Z"),
            (
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -4.0],
                "向下竖直杆（−Z，历史左手基）",
            ),
            ([0.0, 0.0, 0.0], [3.0, 0.0, 4.0], "3-4-5 斜杆"),
            ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], "任意斜向 (1,2,3)"),
            ([1.0, -2.0, 0.5], [1.0, 2.0, 3.5], "任意位置斜杆"),
        ];
        for (p1, p2, label) in cases {
            let r = triad([p1, p2]);
            assert_triad(&r, &format!("frame3d_corotational {label}"));
            // e1 必须沿 i→j。
            let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
            let n = norm3(d);
            for i in 0..3 {
                assert!(
                    (r[0][i] - d[i] / n).abs() < 1e-12,
                    "{label}: e1 = {:?}，期望 (i→j)/L = {:?}",
                    r[0],
                    [d[0] / n, d[1] / n, d[2] / n]
                );
            }
        }

        // 向下竖直杆单独再钉一遍：e1 = (0,0,−1)，且三角架仍是右手系
        // （历史缺陷正是"竖直向下杆的 e3 由 e2×e1 算出 ⇒ det = −1"）。
        let r = triad([[0.0, 0.0, 0.0], [0.0, 0.0, -4.0]]);
        assert!(
            (r[0][0]).abs() < 1e-12 && (r[0][1]).abs() < 1e-12 && (r[0][2] + 1.0).abs() < 1e-12,
            "向下竖直杆：e1 = {:?}，期望 (0,0,−1)",
            r[0]
        );
        assert_triad(&r, "frame3d_corotational 向下竖直杆（专项）");
    }
}
