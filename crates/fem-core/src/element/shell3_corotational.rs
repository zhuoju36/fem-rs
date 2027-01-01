//! **共旋 DKT/CST 三角壳 / 三角板 / 三角膜（P4.2b）**：大位移、大转动、小应变。
//!
//! ## 与 P4.2 共旋四边形壳的关系
//!
//! 几何非线性的共旋框架（参考局部系、节点旋转四元数平均、矩阵对数度量、
//! `BᵀKB` 一致切线、几何项数值差分）与
//! [`Shell4Corotational`](super::shell4_corotational::Shell4Corotational) **同一套**：
//! 本模块复用其 [`frame_from_slice`] / [`average_rotation`] / [`jl_inv`] 等
//! `pub(crate)` 助手与完全相同的 `d = 0` 一致性推导，只把
//! *结点数（3 vs 4）*与*局部刚度（DKT/CST vs MITC4）*换掉。因此：
//!
//! ```text
//!   全局位移 u ──► 扣除单元刚体运动（R₀ + 节点旋转四元数平均）
//!              ──► 局部变形 d ──► Shell3 行为变体（DKT/CST）──► 局部内力 BᵀKd
//!              ──► 变换回全局 ──► f_int = ∂Π/∂u − f_equiv
//! ```
//!
//! 局部三角形坐标由参考角点投影得到（`z = 0`、节点 1 置原点、节点 2 的 `y` 置 0），
//! 因此局部 [`Shell3`](super::shell3::Shell3) 的局部系是精确单位阵，局部刚度与
//! 全局几何只差一个刚体变换。
//!
//! ## 行为开关（与线性 `plate3` / `membrane3` 同口径）
//!
//! [`Shell3Behavior::Shell`]（缺省）= 完整三角壳（CST + DKT + 钻孔）；
//! `Plate` = 共旋三角板（只 DKT 弯曲）；`Membrane` = 共旋三角膜（只 CST 面内）。
//! 被抑制项在**局部**精确为 0，零刚度方向由非线性路径的"零刚度自动约束"
//! （P4.2 自动结点局部基）隐式固定 —— 与 P4.2 共旋四边形板/膜完全同一套机制。
//!
//! ## 荷载 / 温度 / 质量
//!
//! * `pressure` / `membrane`：与线性 [`Shell3`](super::shell3::Shell3) **同一入口、
//!   同一符号约定**，按**参考构形**一次算出（死荷载）；
//! * 温度：**不支持**（显式 `NOT_IMPLEMENTED`，不静默忽略）；
//! * 自重 / 集中质量：`density > 0` 时按参考面积分配，重力沿全局 −Z；
//! * 端部释放 / 分层 / 塑性 / MPC：不支持。
//!
//! ## 已知局限（继承共旋四边形壳）
//!
//! 局部仍是小应变（>1% 不再可信）；平均旋转接近 180° 时退化为节点 1；
//! 一致切线的几何项用前向差分（步长 `1e-7`，只影响收敛路径）；三角形恒平面，
//! 不存在四边形"翘曲理想化"；零面积（三点共线）显式 `DEGENERATE_ELEMENT`。

use super::frame3d_corotational::{log_rot, rot_matrix};
use super::shell3::{Shell3, Shell3Behavior};
use super::shell4::axis_aligned_normal;
use super::shell4_corotational::{
    add, average_rotation, cross, frame_from_slice, from_flat, jl_inv, mat_mul, mat_vec, norm,
    scale, sub, transpose, vee, Frame,
};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::Orthotropic2D;
use crate::shell_stress::{ShellElementKind, ShellElementStress};

/// 单元自由度数（3 节点 × 6）。
const NF: usize = 18;

/// 平均旋转对节点旋转求导的中心差分步长（弧度）。
const ROT_STEP: f64 = 1e-6;
/// 一致切线数值微分的步长（转动：弧度；平动列用解析材料项，不需要差分）。
const TANGENT_STEP_REL: f64 = 1e-7;

/// **共旋三角壳（P4.2b）**：3 节点，每节点 6 自由度 `(u,v,w,θx,θy,θz)`。
///
/// 缺省行为是完整三角壳；`Plate` / `Membrane` 是共旋三角板/膜（薄类型
/// [`Plate3Corotational`](super::plate_membrane_corotational::Plate3Corotational) /
/// [`Membrane3Corotational`](super::plate_membrane_corotational::Membrane3Corotational)
/// 固定行为后使用）。
#[derive(Debug, Clone)]
pub struct Shell3Corotational {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 板厚
    pub thickness: f64,
    /// 材料密度（自重/集中质量；0 = 不计）
    pub density: f64,
    /// **法向均布压力**（力/面积，正沿**初始**局部 `+e₃`；死荷载）。
    pub pressure: Option<f64>,
    /// **局部面内均布牵引** `(q1,q2)`（力/面积，沿初始 `e₁/e₂`；死荷载）。
    pub membrane: Option<[f64; 2]>,
    /// 钻孔自由度的相对人工刚度（同 `Shell3::drilling_factor`）。
    pub drilling_factor: f64,
    /// **刚度构成**：`Shell`（缺省）/ `Plate` / `Membrane`。
    pub behavior: Shell3Behavior,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对局部 `e1` 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
}

impl Shell3Corotational {
    /// 构造共旋三角壳。
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            pressure: None,
            membrane: None,
            drilling_factor: 1e-4,
            behavior: Shell3Behavior::Shell,
            ortho: None,
        }
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }

    fn validate_material(&self) -> Result<()> {
        if let Some((o, angle)) = self.ortho {
            if !angle.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{}_corotational {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                    self.behavior.label(),
                    self.id
                )));
            }
            o.validate()?;
            super::validate_positive(self.behavior.label(), self.id, "t", self.thickness)?;
        }
        Ok(())
    }

    /// 设置**刚度构成**（完整共旋三角壳 / 共旋三角板 / 共旋三角膜）。
    pub fn with_behavior(mut self, behavior: Shell3Behavior) -> Self {
        self.behavior = behavior;
        self
    }

    /// 是否属于纯三角板/纯三角膜行为（`Plate` / `Membrane`）。
    pub fn is_pure_behavior(&self) -> bool {
        self.behavior.is_pure()
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置法向均布压力（正沿初始局部 `+e₃`；死荷载）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    /// 设置局部面内均布牵引 `(q1,q2)`（沿初始 `e₁/e₂`；死荷载）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.membrane = Some([q1, q2]);
        self
    }

    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 膜荷载是否生效（与 `Shell3` 同口径）。
    pub fn membrane_active(&self) -> bool {
        matches!(self.membrane, Some([q1, q2]) if q1 != 0.0 || q2 != 0.0)
    }

    /// **P4.2 面局部基**（纯三角板/纯三角膜）：行 = 单元局部轴在全局中的方向。
    ///
    /// 三角形恒为平面（三点确定一个平面），因此没有四边形"翘曲面拒绝"的
    /// 对应检查；退化（零面积）显式 `DEGENERATE_ELEMENT`。完整共旋三角壳
    /// 返回 `None`（有完整刚度，不需要方向约束）。
    pub fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        if !self.behavior.is_pure() {
            return Ok(None);
        }
        let p = [ctx.coords[0], ctx.coords[1], ctx.coords[2]];
        let f0 = frame_from_slice(&p, self.id, "初始", self.behavior.label())?;
        Ok(Some(f0.r))
    }

    /// **纯三角板/纯三角膜在加入模型时的早失败**（P4.2b）：`ndf = 6`、几何非退化、
    /// 荷载分量合法。完整共旋三角壳不做检查。
    pub fn check_pure_model(&self, model: &crate::model::Model) -> Result<()> {
        self.validate_material()?;
        if !self.behavior.is_pure() {
            return Ok(());
        }
        if model.ndf != 6 {
            return Err(FemError::Invalid(format!(
                "{} {} 需要 ndf = 6（每节点 u,v,w,θx,θy,θz），当前模型 ndf = {}",
                self.behavior.label(),
                self.id,
                model.ndf
            )));
        }
        let mut coords = Vec::with_capacity(3);
        for id in &self.nodes {
            let pos = model.node_pos(*id)?;
            coords.push(model.node(pos).xyz);
        }
        let u = vec![0.0f64; NF];
        let dofs: Vec<usize> = (0..NF).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };
        // 几何（三角形恒平面，只查退化）与荷载分量（reference 走 Shell3 的
        // `check_load_support`）在这里早失败。
        let _ = self.reference(&ctx)?;
        Ok(())
    }

    /// **被抑制的自由度分量**（纯三角板/纯三角膜；完整共旋三角壳返回空）。
    ///
    /// 分量按**结点局部基**解释（与线性 `Shell3` 完全同一套规则，P4.2）：
    /// 轴对齐面返回全局分量号，倾斜面返回局部 `u,v,θz` / `w,θx,θy,θz`。
    pub fn suppressed_global_comps(&self, ctx: &ElemCtx, _ndf: usize) -> Result<Vec<usize>> {
        if !self.behavior.is_pure() {
            return Ok(Vec::new());
        }
        let Some(r) = self.face_frame(ctx)? else {
            return Ok(Vec::new());
        };
        match axis_aligned_normal(r[2]) {
            Some(axis) => {
                let mut out: Vec<usize> = match self.behavior {
                    Shell3Behavior::Shell => unreachable!("is_pure 已排除完整壳"),
                    Shell3Behavior::Plate => (0..3).filter(|&k| k != axis).collect(),
                    Shell3Behavior::Membrane => vec![axis],
                };
                if self.behavior == Shell3Behavior::Plate {
                    out.push(3 + axis);
                } else {
                    out.extend_from_slice(&[3, 4, 5]);
                }
                out.sort_unstable();
                Ok(out)
            }
            None => Ok(match self.behavior {
                Shell3Behavior::Shell => Vec::new(),
                Shell3Behavior::Plate => vec![0, 1, 5],
                Shell3Behavior::Membrane => vec![2, 3, 4, 5],
            }),
        }
    }

    /// 由参考构形构造局部参考系、局部刚度与等效荷载（一次 `tangent` 内复用）。
    fn reference(&self, ctx: &ElemCtx) -> Result<Reference> {
        let p = [ctx.coords[0], ctx.coords[1], ctx.coords[2]];
        let f0 = frame_from_slice(&p, self.id, "初始", self.behavior.label())?;
        let mut a = [[0.0f64; 3]; 3];
        for i in 0..3 {
            a[i] = f0.to_local(sub(p[i], f0.c));
        }
        let e1_ref = [a[1][0] - a[0][0], a[1][1] - a[0][1]];
        let e2_ref = [a[2][0] - a[0][0], a[2][1] - a[0][1]];
        let e0_inv = invert_2x2_t3(e1_ref, e2_ref, self.id)?;
        let mut char_len = 0.0f64;
        for i in 0..3 {
            let e = sub(p[(i + 1) % 3], p[i]);
            char_len = char_len.max(norm(e));
        }
        // 局部参考坐标：节点 1 置原点、z = 0（保留 f0 面内 (u, v) 方向，供 Shell3 使用）。
        let mut cl = [[0.0f64; 3]; 3];
        for i in 0..3 {
            cl[i] = [a[i][0] - a[0][0], a[i][1] - a[0][1], 0.0];
        }
        cl[0] = [0.0, 0.0, 0.0];

        let mut sh = Shell3::new(self.id, [1, 2, 3], self.e, self.nu, self.thickness)
            .with_drilling_factor(self.drilling_factor)
            .with_behavior(self.behavior);
        if let Some((ortho, angle)) = self.ortho {
            sh = sh.with_orthotropic(ortho, angle);
        }
        if let Some(q) = self.pressure {
            sh = sh.with_pressure(q);
        }
        if let Some(m) = self.membrane {
            sh = sh.with_membrane_load(m[0], m[1]);
        }
        let u0 = [0.0f64; NF];
        let dofs: Vec<usize> = (0..NF).collect();
        let cctx = ElemCtx {
            coords: &cl,
            u: &u0,
            dof_index: &dofs,
        };
        let (k, _) = sh.tangent(&cctx)?;
        let feq_loc = sh.equivalent_nodal_loads(&cctx)?;
        // 局部 → 全局：f_global = R₀ᵀ·f_local。
        let mut feq = vec![0.0f64; NF];
        for i in 0..3 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                let g = f0.to_global([feq_loc[off], feq_loc[off + 1], feq_loc[off + 2]]);
                feq[off] = g[0];
                feq[off + 1] = g[1];
                feq[off + 2] = g[2];
            }
        }
        Ok(Reference {
            f0,
            e0_inv,
            char_len,
            a,
            k,
            feq,
        })
    }

    /// 当前构形下的局部状态（`R_c`、形心、节点旋转矩阵、局部变形 `d`）。
    fn local_deformation(&self, ctx: &ElemCtx, r: &Reference, u: &[f64]) -> Result<Deformation> {
        let mut x = [[0.0f64; 3]; 3];
        let mut rot = [[[0.0f64; 3]; 3]; 3];
        for i in 0..3 {
            x[i] = [
                ctx.coords[i][0] + u[6 * i],
                ctx.coords[i][1] + u[6 * i + 1],
                ctx.coords[i][2] + u[6 * i + 2],
            ];
            rot[i] = from_flat(&rot_matrix([u[6 * i + 3], u[6 * i + 4], u[6 * i + 5]]));
        }
        // 纯三角膜无节点转动自由度（自动约束为 0），共旋架由变形梯度精确极分解构造（F3-M1）。
        let rc = if self.behavior == Shell3Behavior::Membrane {
            polar_membrane_frame_t3(&x, &r.e0_inv, self.id)?
        } else {
            let rfit = average_rotation(&rot);
            mat_mul(&r.f0.r, &transpose(&rfit))
        };
        let xc = scale(add(add(x[0], x[1]), x[2]), 1.0 / 3.0);

        let mut d = [0.0f64; NF];
        let mut theta = [[0.0f64; 3]; 3];
        for i in 0..3 {
            let dt = sub(mat_vec(&rc, sub(x[i], xc)), r.a[i]);
            d[6 * i] = dt[0];
            d[6 * i + 1] = dt[1];
            d[6 * i + 2] = dt[2];
            if self.behavior != Shell3Behavior::Membrane {
                // 节点相对当前框架的转动：log(R_c·R_i·R₀ᵀ)
                let m = mat_mul(&mat_mul(&rc, &rot[i]), &transpose(&r.f0.r));
                let g = log_rot(&[
                    m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
                ]);
                theta[i] = g;
                d[6 * i + 3] = g[0];
                d[6 * i + 4] = g[1];
                d[6 * i + 5] = g[2];
            }
        }
        Ok(Deformation {
            x,
            rc,
            xc,
            rot,
            theta,
            d,
        })
    }

    /// 局部变形对全局自由度的 Jacobian `B = ∂d/∂u`（18×18，行主序 `B[d*18+a]`）。
    fn deformation_jacobian(
        &self,
        r: &Reference,
        dfm: &Deformation,
        u: &[f64],
    ) -> Result<Vec<f64>> {
        let mut b = vec![0.0f64; NF * NF];
        let rc = &dfm.rc;

        // ---- 1) 平动自由度 ----
        for k in 0..3 {
            for (comp, &rcomp) in rc[0].iter().enumerate() {
                let col = 6 * k + comp;
                for j in 0..3 {
                    for a in 0..3 {
                        let f = if j == k { 1.0 } else { 0.0 };
                        // `rc[a][comp]` 全在同一个向量内；用 `rc[a][comp]` 的等价
                        // 分量（`a = 0` 行的枚举值只用于 comp 号）。
                        let _ = rcomp;
                        b[(6 * j + a) * NF + col] = (f - 1.0 / 3.0) * rc[a][comp];
                    }
                }
            }
        }

        if self.behavior == Shell3Behavior::Membrane {
            // 纯三角膜：R_c(x) 仅依赖 9 个平动自由度，使用极分解的精确解析导数（零内层差分）。
            let [e1, e2, g3] = *rc;
            let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let e01 = sub(dfm.x[1], dfm.x[0]);
            let e02 = sub(dfm.x[2], dfm.x[0]);
            let n_len = norm(cross(e01, e02));
            let f00 = dot3(e01, e1) * r.e0_inv[0][0] + dot3(e02, e1) * r.e0_inv[1][0];
            let f11 = dot3(e01, e2) * r.e0_inv[0][1] + dot3(e02, e2) * r.e0_inv[1][1];
            let tr_f = f00 + f11;
            const DE1: [f64; 3] = [-1.0, 1.0, 0.0];
            const DE2: [f64; 3] = [-1.0, 0.0, 1.0];
            for k in 0..3 {
                for comp in 0..3 {
                    let col = 6 * k + comp;
                    let mut ek = [0.0f64; 3];
                    ek[comp] = 1.0;
                    let dn = add(cross(scale(ek, DE1[k]), e02), cross(e01, scale(ek, DE2[k])));
                    let w1 = -dot3(dn, e2) / n_len;
                    let w2 = dot3(dn, e1) / n_len;
                    let ek_e1 = ek[0] * e1[0] + ek[1] * e1[1] + ek[2] * e1[2];
                    let ek_e2 = ek[0] * e2[0] + ek[1] * e2[1] + ek[2] * e2[2];
                    let df01 =
                        (DE1[k] * ek_e1) * r.e0_inv[0][1] + (DE2[k] * ek_e1) * r.e0_inv[1][1];
                    let df10 =
                        (DE1[k] * ek_e2) * r.e0_inv[0][0] + (DE2[k] * ek_e2) * r.e0_inv[1][0];
                    let w3 = (df10 - df01) / tr_f;
                    for i in 0..3 {
                        let dx = sub(dfm.x[i], dfm.xc);
                        let dx1 = dot3(e1, dx);
                        let dx2 = dot3(e2, dx);
                        let dx3 = dot3(g3, dx);
                        b[(6 * i) * NF + col] += w3 * dx2 - w2 * dx3;
                        b[(6 * i + 1) * NF + col] += -w3 * dx1 + w1 * dx3;
                        b[(6 * i + 2) * NF + col] += w2 * dx1 - w1 * dx2;
                    }
                }
            }
            return Ok(b);
        }

        // ---- 2) 转动自由度：先算 ∂R_c/∂u_rot（9 列，中心差分） ----
        let mut drc = [[[0.0f64; 3]; 3]; 9];
        let mut drot = [[[0.0f64; 3]; 3]; 9];
        for k in 0..3 {
            let ubase = [u[6 * k + 3], u[6 * k + 4], u[6 * k + 5]];
            for comp in 0..3 {
                let mut up = ubase;
                up[comp] += ROT_STEP;
                let mut um = ubase;
                um[comp] -= ROT_STEP;
                let rp = from_flat(&rot_matrix(up));
                let rm = from_flat(&rot_matrix(um));
                let mut dr = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for c in 0..3 {
                        dr[a][c] = (rp[a][c] - rm[a][c]) / (2.0 * ROT_STEP);
                    }
                }
                drot[3 * k + comp] = dr;
                let mut rotp = dfm.rot;
                let mut rotm = dfm.rot;
                rotp[k] = rp;
                rotm[k] = rm;
                let rfitp = average_rotation(&rotp);
                let rfitm = average_rotation(&rotm);
                let mut drfit = [[0.0f64; 3]; 3];
                for a in 0..3 {
                    for c in 0..3 {
                        drfit[a][c] = (rfitp[a][c] - rfitm[a][c]) / (2.0 * ROT_STEP);
                    }
                }
                drc[3 * k + comp] = mat_mul(&r.f0.r, &transpose(&drfit));
            }
        }
        // 框架角速度 spin = vee(∂R_c·R_cᵀ)，对所有节点相同
        let mut spin = [[0.0f64; 3]; 9];
        for kc in 0..9 {
            spin[kc] = vee(&mat_mul(&drc[kc], &transpose(rc)));
        }

        for k in 0..3 {
            for comp in 0..3 {
                let kc = 3 * k + comp;
                let col = 6 * k + 3 + comp;
                // d_t^i 对转动：∂R_c·(xᵢ − x̄_c)
                for i in 0..3 {
                    let dx = sub(dfm.x[i], dfm.xc);
                    let v = mat_vec(&drc[kc], dx);
                    for a in 0..3 {
                        b[(6 * i + a) * NF + col] = v[a];
                    }
                }
                // d_r^i 对转动：J_l⁻¹(θ_i)·[spin + (k==i ? R_c·g_i : 0)]
                for i in 0..3 {
                    let mut bspin = spin[kc];
                    if i == k {
                        let gm = mat_mul(&drot[kc], &transpose(&dfm.rot[i]));
                        let g = mat_vec(rc, vee(&gm));
                        for a in 0..3 {
                            bspin[a] += g[a];
                        }
                    }
                    let v = mat_vec(&jl_inv(dfm.theta[i]), bspin);
                    for a in 0..3 {
                        b[(6 * i + 3 + a) * NF + col] = v[a];
                    }
                }
            }
        }
        Ok(b)
    }

    fn local_force(&self, r: &Reference, d: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for c in 0..NF {
                s += r.k[a * NF + c] * d[c];
            }
            f[a] = s;
        }
        f
    }

    /// 应变能 `Π = ½·dᵀ·K·d`（客观标量；刚体运动下为零）。
    pub fn strain_energy(&self, ctx: &ElemCtx) -> Result<f64> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        let dfm = self.local_deformation(ctx, &r, &u)?;
        let floc = self.local_force(&r, &dfm.d);
        let mut e = 0.0;
        for a in 0..NF {
            e += 0.5 * dfm.d[a] * floc[a];
        }
        Ok(e)
    }

    /// 材料内力 `f_material = ∂Π/∂u = Bᵀ·K·d`（全局分量，未扣 `f_equiv`）。
    fn material_force(&self, ctx: &ElemCtx, r: &Reference, u: &[f64]) -> Result<Vec<f64>> {
        let dfm = self.local_deformation(ctx, r, u)?;
        let floc = self.local_force(r, &dfm.d);
        let b = self.deformation_jacobian(r, &dfm, u)?;
        let mut f = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for d in 0..NF {
                s += b[d * NF + a] * floc[d];
            }
            f[a] = s;
        }
        Ok(f)
    }

    /// 参考面积（三角形：`½·|(p2−p1) × (p3−p1)|`）。
    fn reference_area(&self, ctx: &ElemCtx) -> Result<f64> {
        let p = [ctx.coords[0], ctx.coords[1], ctx.coords[2]];
        let d1 = sub(p[1], p[0]);
        let d2 = sub(p[2], p[0]);
        let c = cross(d1, d2);
        let a = 0.5 * norm(c);
        if a.is_nan() || a <= 0.0 {
            return Err(FemError::DegenerateElement(format!(
                "{} {} has zero area",
                self.behavior.label(),
                self.id
            )));
        }
        Ok(a)
    }
}

/// 参考系与全局系之间的 18×18 相似变换：`out = T·k·Tᵀ`（`forward`）或
/// `Tᵀ·k·T`（`back`），其中 `T = blockdiag(R, R)`（每节点平动/转动两个块）。
fn transform18(k: &[f64], r: &[[f64; 3]; 3], forward: bool) -> Vec<f64> {
    let mut out = vec![0.0f64; NF * NF];
    // T 的块对角元素：p = (node, kind, comp) → T[p][a] = R[comp][acomp]（forward）
    // 或 R[acomp][comp]（back = Tᵀ）。
    let tin = |p: usize, a: usize| -> f64 {
        let (pn, pk, pc) = (p / 6, (p % 6) / 3, p % 3);
        let (an, ak, ac) = (a / 6, (a % 6) / 3, a % 3);
        if pn != an || pk != ak {
            return 0.0;
        }
        if forward {
            r[pc][ac]
        } else {
            r[ac][pc]
        }
    };
    for p in 0..NF {
        for q in 0..NF {
            let mut s = 0.0f64;
            for a in 0..NF {
                let tpa = tin(p, a);
                if tpa == 0.0 {
                    continue;
                }
                for b in 0..NF {
                    let tqb = tin(q, b);
                    if tqb == 0.0 {
                        continue;
                    }
                    s += tpa * k[a * NF + b] * tqb;
                }
            }
            out[p * NF + q] = s;
        }
    }
    out
}

impl Shell3Corotational {
    /// 本单元对应的结果类型标签（含 `-corotational`）。
    fn shell_kind(&self) -> ShellElementKind {
        match self.behavior {
            Shell3Behavior::Shell => ShellElementKind::Shell3Corotational,
            Shell3Behavior::Plate => ShellElementKind::Plate3Corotational,
            Shell3Behavior::Membrane => ShellElementKind::Membrane3Corotational,
        }
    }

    /// **共旋三角面内应力恢复**：口径与
    /// [`Shell4Corotational::shell_stress_result`](super::shell4_corotational::Shell4Corotational)
    /// 相同（局部变形 → 局部 `Shell3`，分量在**当前共旋局部轴** `R_c`）。
    pub(crate) fn shell_stress_result(&self, ctx: &ElemCtx) -> Result<ShellElementStress> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        let dfm = self.local_deformation(ctx, &r, &u)?;
        let mut cl = [[0.0f64; 3]; 3];
        for i in 0..3 {
            cl[i] = [r.a[i][0] - r.a[0][0], r.a[i][1] - r.a[0][1], 0.0];
        }
        cl[0] = [0.0, 0.0, 0.0];
        let mut sh = Shell3::new(self.id, [1, 2, 3], self.e, self.nu, self.thickness)
            .with_drilling_factor(self.drilling_factor)
            .with_behavior(self.behavior);
        if let Some((ortho, angle)) = self.ortho {
            sh = sh.with_orthotropic(ortho, angle);
        }
        let u0 = [0.0f64; 18];
        let dofs: Vec<usize> = (0..18).collect();
        let cctx = ElemCtx {
            coords: &cl,
            u: &u0,
            dof_index: &dofs,
        };
        sh.shell_stress_from_local_u(&cctx, &dfm.d, self.shell_kind(), dfm.rc)
    }
}

impl Element for Shell3Corotational {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .u64(match self.behavior {
                Shell3Behavior::Shell => 0,
                Shell3Behavior::Plate => 1,
                Shell3Behavior::Membrane => 2,
            })
            .f64(self.drilling_factor);
        crate::element::signature::ortho2d(h, self.ortho).finish()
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

    fn is_plate_or_membrane(&self) -> bool {
        self.behavior.is_pure()
    }

    fn is_corotational_plate_or_membrane(&self) -> bool {
        self.behavior.is_pure()
    }

    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.face_frame(ctx)
    }

    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.suppressed_global_comps(ctx, ndf)
    }

    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.check_pure_model(model)
    }

    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        Ok(Some(self.shell_stress_result(ctx)?))
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let r = self.reference(ctx)?;
        let u = ctx.local_u();
        let dfm = self.local_deformation(ctx, &r, &u)?;
        let floc = self.local_force(&r, &dfm.d);
        let b = self.deformation_jacobian(&r, &dfm, &u)?;
        let mut f_mat = vec![0.0f64; NF];
        for a in 0..NF {
            let mut s = 0.0;
            for d in 0..NF {
                s += b[d * NF + a] * floc[d];
            }
            f_mat[a] = s;
        }

        // ---- 材料项 M = Bᵀ·K·B（平动进入 d 是线性的 ⇒ 平动-平动块精确） ----
        let mut m = vec![0.0f64; NF * NF];
        for j in 0..NF {
            let mut kb = [0.0f64; NF];
            for a in 0..NF {
                let mut s = 0.0;
                for c in 0..NF {
                    s += r.k[a * NF + c] * b[c * NF + j];
                }
                kb[a] = s;
            }
            for a in 0..NF {
                let mut s = 0.0;
                for c in 0..NF {
                    s += b[c * NF + a] * kb[c];
                }
                m[a * NF + j] = s;
            }
        }
        let mut k = m.clone();

        let is_rot = |j: usize| (3..6).contains(&(j % 6));
        if self.behavior == Shell3Behavior::Membrane {
            // 纯三角膜：R_c(x) 仅依赖 9 个平动自由度；零内力态跳过差分。
            if floc.iter().any(|&v| v != 0.0) {
                let h = (TANGENT_STEP_REL * r.char_len).max(1e-8);
                for j in 0..NF {
                    if is_rot(j) {
                        continue;
                    }
                    let mut up = u.clone();
                    let mut um = u.clone();
                    up[j] += h;
                    um[j] -= h;
                    let fp = self.material_force(ctx, &r, &up)?;
                    let fm = self.material_force(ctx, &r, &um)?;
                    for a in 0..NF {
                        k[a * NF + j] = (fp[a] - fm[a]) / (2.0 * h);
                    }
                }
            }
            for a in 0..NF {
                for b in (a + 1)..NF {
                    let v = 0.5 * (k[a * NF + b] + k[b * NF + a]);
                    k[a * NF + b] = v;
                    k[b * NF + a] = v;
                }
            }
        } else {
            // ---- 含转动的列：前向差分 ∂f_material/∂u_rot（9 列） ----
            for j in 0..NF {
                if !is_rot(j) {
                    continue;
                }
                let h = TANGENT_STEP_REL;
                let mut up = u.clone();
                up[j] += h;
                let fp = self.material_force(ctx, &r, &up)?;
                for a in 0..NF {
                    k[a * NF + j] = (fp[a] - f_mat[a]) / h;
                }
            }
            // ---- 平动列：平动-平动取材料项，平动-转动按对称性取自转动列 ----
            for jt in 0..NF {
                if is_rot(jt) {
                    continue;
                }
                for a in 0..NF {
                    k[a * NF + jt] = if is_rot(a) {
                        k[jt * NF + a]
                    } else {
                        m[a * NF + jt]
                    };
                }
            }
            // 对称化
            for a in 0..NF {
                for b in (a + 1)..NF {
                    let v = 0.5 * (k[a * NF + b] + k[b * NF + a]);
                    k[a * NF + b] = v;
                    k[b * NF + a] = v;
                }
            }
        }
        // ---- 纯板/纯膜：参考系下把被抑制局部分量的行/列精确置零 ----
        //
        // 一致切线的转动列用**前向差分**（步长 `1e-7`），差分噪声被 `1/h` 放大：
        // 三角形 DKT 纯板的局部 `θz` 零行在全局系里留下约 `1e-9·‖K‖` 的伪刚度，
        // 高于零刚度自动约束的相对容差 `1e-12`（线性版是精确 0）。这里在单元
        // 参考系里把被抑制局部分量的行/列置零再变回全局：物理上纯板本来就没有
        // `u/v/θz` 刚度、纯膜没有 `w/θx/θy/θz` 刚度，置零只是去掉差分噪声，
        // 让自动约束与线性版同口径。完整共旋三角壳（无被抑制分量）完全跳过。
        //
        // 只改切线、不改内力：被抑制方向随后由自动约束固定，其内力不进方程。
        let k = if self.behavior.is_pure() {
            let mut kl = transform18(&k, &r.f0.r, true);
            for node in 0..3 {
                for &c in self.behavior.suppressed_local() {
                    let d = 6 * node + c;
                    for j in 0..NF {
                        kl[d * NF + j] = 0.0;
                        kl[j * NF + d] = 0.0;
                    }
                }
            }
            transform18(&kl, &r.f0.r, false)
        } else {
            k
        };
        // f_int = ∂Π/∂u − f_equiv（与线性 Shell3 完全一致的端力/反力口径）。
        for a in 0..NF {
            f_mat[a] -= r.feq[a];
        }
        Ok((k, f_mat))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        Ok(self.reference(ctx)?.feq)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; NF];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area * g;
        // 与 Shell3 同口径：重力方向固定为全局 −Z，3 节点均分。
        for i in 0..3 {
            f[6 * i + 2] -= total / 3.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; NF];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let area = self.reference_area(ctx)?;
        let total = self.density * self.thickness * area;
        for i in 0..3 {
            for c in 0..3 {
                m[6 * i + c] += total / 3.0;
            }
        }
        Ok(m)
    }

    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的面内牵引必须是有限值（N/m²）：q1 = {q1}, q2 = {q2}",
                self.behavior.label(),
                self.id
            )));
        }
        if matches!(
            self.behavior,
            Shell3Behavior::Shell | Shell3Behavior::Membrane
        ) {
            self.membrane = Some([q1, q2]);
            return Ok(());
        }
        Err(FemError::Invalid(format!(
            "{} {} 不支持面内牵引 q1/q2（与线性 plate3 同口径）：纯板没有膜刚度，\
             面内牵引没有传力路径；纯板只接受法向压力 q3。共旋三角膜请用 Membrane3Corotational",
            self.behavior.label(),
            self.id
        )))
    }

    /// 设置/覆盖法向均布压力 `q`（正沿初始局部 `+n`，死荷载）。
    ///
    /// 与构造 builder `with_pressure(q)` 逐位一致（都是 `Some(q)`）。纯膜
    /// 行为没有横向刚度，法向压力没有传力路径，显式拒绝。
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的法向压力必须是有限值（N/m²），实际 {q}",
                self.behavior.label(),
                self.id
            )));
        }
        if self.behavior == Shell3Behavior::Membrane {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持法向压力 q3：纯膜没有弯曲/横向刚度，法向压力没有\
                 传力路径。纯膜只接受面内牵引 q1/q2（setShellMembraneLoad）",
                self.behavior.label(),
                self.id
            )));
        }
        self.pressure = Some(q);
        Ok(())
    }

    /// 清除共旋三角壳/板的全部荷载状态（法向压力、膜荷载）。
    fn clear_loads(&mut self) -> Result<()> {
        self.pressure = None;
        self.membrane = None;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn set_thermal_expansion(&mut self, _alpha: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变的客观性（随刚体转动不变的\
             局部热应变）尚未实现，内核不静默忽略。请用线性 plate3 的温度梯度 / \
             membrane3 的均匀升温做热分析，或等待后续阶段",
            self.behavior.label(),
            self.id
        )))
    }

    fn set_temperature(&mut self, _dt_uniform: f64, _dt_gradient: f64) -> Result<()> {
        Err(FemError::NotImplementedOwned(format!(
            "{} {} 不支持温度荷载：共旋框架下温度自由应变未实现（不静默忽略）",
            self.behavior.label(),
            self.id
        )))
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        if transverse_shear.is_some() {
            return Err(FemError::Invalid(format!(
                "{}_corotational {} 是 DKT 薄壳/膜单元（无横向剪切变形），不支持设置横向剪切模量 (G13, G23)",
                self.behavior.label(),
                self.id
            )));
        }
        if !mat_angle_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "{}_corotational {} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}",
                self.behavior.label(),
                self.id
            )));
        }
        ortho.validate()?;
        self.ortho = Some((ortho, mat_angle_rad));
        Ok(())
    }
}

/// 参考（未变形）构形导出的常量。
struct Reference {
    f0: Frame,
    /// 参考构形边向量矩阵 `[a1 - a0, a2 - a0]⁻¹`（2×2），用于纯三角膜变形梯度的精确极分解。
    e0_inv: [[f64; 2]; 2],
    /// 单元特征边长（用于纯三角膜平动差分步长无量纲化）。
    char_len: f64,
    /// 参考局部坐标 `a_i = R₀·(X_i − X̄₀)`。
    a: [[f64; 3]; 3],
    /// 局部刚度（18×18，行主序）。
    k: Vec<f64>,
    /// 参考构形下的等效节点荷载（全局分量，死荷载）。
    feq: Vec<f64>,
}

fn invert_2x2_t3(c0: [f64; 2], c1: [f64; 2], id: u32) -> Result<[[f64; 2]; 2]> {
    let det = c0[0] * c1[1] - c1[0] * c0[1];
    if !det.is_finite() || det.abs() < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane3_corotational {id} 参考构形面积退化（det = {det:.3e}）"
        )));
    }
    Ok([[c1[1] / det, -c1[0] / det], [-c0[1] / det, c0[0] / det]])
}

/// 纯三角膜的精确极分解共旋架（常应变三角形变形梯度 `F = R·U`，与节点编号次序无关；
/// 任意 3D 刚体转动下严格客观，任意对称应变下零虚假框架旋转）。
fn polar_membrane_frame_t3(
    x: &[[f64; 3]; 3],
    e0_inv: &[[f64; 2]; 2],
    id: u32,
) -> Result<[[f64; 3]; 3]> {
    let e01 = sub(x[1], x[0]);
    let e02 = sub(x[2], x[0]);
    let n_vec = cross(e01, e02);
    let n_len = norm(n_vec);
    if !n_len.is_finite() || n_len < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane3_corotational {id} 变形后退化（面积为零）"
        )));
    }
    let g3 = scale(n_vec, 1.0 / n_len);
    let l01 = norm(e01);
    if !l01.is_finite() || l01 < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane3_corotational {id} 变形后 1-2 边退化"
        )));
    }
    let t1 = scale(e01, 1.0 / l01);
    let t2 = cross(g3, t1);

    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let c0 = [dot3(e01, t1), dot3(e01, t2)];
    let c1 = [dot3(e02, t1), dot3(e02, t2)];
    let f00 = c0[0] * e0_inv[0][0] + c1[0] * e0_inv[1][0];
    let f01 = c0[0] * e0_inv[0][1] + c1[0] * e0_inv[1][1];
    let f10 = c0[1] * e0_inv[0][0] + c1[1] * e0_inv[1][0];
    let f11 = c0[1] * e0_inv[0][1] + c1[1] * e0_inv[1][1];
    let cc = f00 + f11;
    let ss = f10 - f01;
    let r = cc.hypot(ss);
    if !r.is_finite() || r < 1e-300 {
        return Err(FemError::DegenerateElement(format!(
            "membrane3_corotational {id} 变形梯度退化"
        )));
    }
    let cos_p = cc / r;
    let sin_p = ss / r;
    let e1 = add(scale(t1, cos_p), scale(t2, sin_p));
    let e2 = add(scale(t1, -sin_p), scale(t2, cos_p));
    Ok([e1, e2, g3])
}

/// 当前构形的局部状态。
struct Deformation {
    x: [[f64; 3]; 3],
    /// 当前局部框架（行 = 局部轴在全局中的方向）。
    rc: [[f64; 3]; 3],
    /// 当前形心。
    xc: [f64; 3],
    /// 节点旋转矩阵 `R_i`。
    rot: [[[f64; 3]; 3]; 3],
    /// 节点相对框架的转动向量（`d_r`）。
    theta: [[f64; 3]; 3],
    /// 局部变形。
    d: [f64; NF],
}
