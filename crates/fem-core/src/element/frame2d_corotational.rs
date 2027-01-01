//! **共旋（corotational）2D 梁柱单元**：大位移、大转动、小应变。
//!
//! ## 公式
//!
//! 当前构形：
//!
//! ```text
//!   l = |x₂ − x₁|,   c = cos α, s = sin α      （α 为弦转角）
//!   ū   = l − L₀                                （轴向伸长）
//!   θ̄ᵢ  = θᵢ − (α − α₀)                         （相对弦的转角）
//! ```
//!
//! 局部内力（用**当前长度** l）：
//!
//! ```text
//!   N  = EA·ū/L₀
//!   M̄  = (EI/l)·[4 2; 2 4]·[θ̄₁; θ̄₂]
//! ```
//!
//! 全局内力 `f = B̄ᵀ·[N; M̄₁; M̄₂]`，其中
//!
//! ```text
//!   δū  = −c δu₁ − s δv₁ + c δu₂ + s δv₂
//!   δθ̄ᵢ = δθᵢ − δα,   δα = (−s δu₁ + c δv₁ + s δu₂ − c δv₂)/l
//! ```
//!
//! ## 切线
//!
//! 一致切线由 `B̄ᵀCB̄` 加几何项组成。为避免手推几何项出错，
//! 本实现采用**数值一致切线**（对共旋内力做中心差分），
//! 由测试 `corotational_frame_tangent_matches_numeric` 守住正确性。
//! 共旋几何项只涉及 6 个自由度，差分代价很小。
//!
//! ## 端力口径（目标构形局部坐标系）
//!
//! [`Element::local_end_forces`] 返回变形后局部坐标系 `(u, v, w)` 下的 6 元组
//! `[u1,v1,θz1,u2,v2,θz2]`，与线性 [`Frame2D`](super::frame2d::Frame2D) 同口径：
//! 局部 `u` 轴沿当前弦 `(x₂ − x₁)/l`，`v` 轴由 `u` 逆时针转 90°（`w = +Z`
//! 不变）；平动与转角分量都按 `T·f_global` 旋转，符号与 "节点作用在单元上
//! 的力" 一致；局部轴可用 [`Frame2DCorotational::deformed_triad`] /
//! [`Element::local_end_axes`] 取得。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::model::Model;

/// 共旋 2D 梁柱（每节点 3 自由度：u, v, θ）。
#[derive(Debug, Clone)]
pub struct Frame2DCorotational {
    pub id: u32,
    nodes: Vec<u32>,
    pub e: f64,
    pub a: f64,
    pub i: f64,
}

impl Frame2DCorotational {
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, i: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            i,
        }
    }

    /// 共旋内力（全局坐标，6 个分量）。
    fn corotational_force(&self, ctx: &ElemCtx) -> Result<[f64; 6]> {
        self.force_with_local(ctx, &ctx.local_u())
    }
}

impl Element for Frame2DCorotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.a)
            .f64(self.i)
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
        &[0, 1, 2]
    }

    /// 平面框架要求 `ndf == 3` 且模型几何为 2D（`dim = 2`）；与 [`Frame2D`] 同一守卫
    /// （[`super::frame2d::check_plane_frame_ndf`]，含 `Model::new(3)` 的兼容说明）。
    fn validate_model(&self, model: &Model) -> Result<()> {
        super::frame2d::check_plane_frame_ndf("frame2d_corot", self.id, model)
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let f0 = self.corotational_force(ctx)?;
        // 数值一致切线（中心差分）。
        //
        // ⚠️ 差分步长必须按**物理量类型**选取：位移用杆长的相对量、
        //    转角用弧度小量。若统一用 max|u|·1e-9，在 u=0（分析起点）时
        //    步长退化为 1e-15，被浮点噪声淹没，切线完全错误 ——
        //    表现为 Newton 从零状态根本走不动。
        let x1 = ctx.coords[0];
        let x2 = ctx.coords[1];
        let l0 = ((x2[0] - x1[0]).powi(2) + (x2[1] - x1[1]).powi(2)).sqrt();
        let h_disp = (l0 * 1e-8).max(1e-12);
        let h_rot = 1e-8;
        let mut k = vec![0.0f64; 36];
        for j in 0..6 {
            let h = if j == 2 || j == 5 { h_rot } else { h_disp };
            let mut up = ctx.local_u();
            up[j] += h;
            let fp = self.force_with_local(ctx, &up)?;
            let mut um = ctx.local_u();
            um[j] -= h;
            let fm = self.force_with_local(ctx, &um)?;
            for i in 0..6 {
                k[i * 6 + j] = (fp[i] - fm[i]) / (2.0 * h);
            }
        }
        // 对称化（差分噪声）
        for i in 0..6 {
            for j in (i + 1)..6 {
                let v = 0.5 * (k[i * 6 + j] + k[j * 6 + i]);
                k[i * 6 + j] = v;
                k[j * 6 + i] = v;
            }
        }
        Ok((k, f0.to_vec()))
    }

    /// 端力在**目标构形局部坐标系**下（`f_local = T·f_global`，`T` 的行是
    /// [`Self::deformed_triad`] 的三轴），6 元组顺序/符号与线性 `Frame2D` 相同。
    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        if f_global.len() != 6 {
            return Err(FemError::Dimension(format!(
                "frame2d_corot {} 端力长度 {}，期望 6",
                self.id,
                f_global.len()
            )));
        }
        let t = self.deformed_triad(ctx)?;
        let mut out = vec![0.0f64; 6];
        for blk in 0..2 {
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

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let _ = (ctx, g);
        Ok(vec![0.0; 6])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let _ = ctx;
        Ok(vec![0.0; 6])
    }
}

impl Frame2DCorotational {
    /// 用给定的**局部位移向量**计算共旋内力（用于数值切线）。
    fn force_with_local(&self, ctx: &ElemCtx, u: &[f64]) -> Result<[f64; 6]> {
        let x1 = ctx.coords[0];
        let x2 = ctx.coords[1];
        let dx0 = x2[0] - x1[0];
        let dy0 = x2[1] - x1[1];
        let l0 = (dx0 * dx0 + dy0 * dy0).sqrt();
        if l0 < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame2d_corot {} 初始长度为零",
                self.id
            )));
        }
        let alpha0 = dy0.atan2(dx0);
        let dx = dx0 + (u[3] - u[0]);
        let dy = dy0 + (u[4] - u[1]);
        let l = (dx * dx + dy * dy).sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement("当前长度为零".into()));
        }
        let alpha = dy.atan2(dx);
        let (c, s) = (dx / l, dy / l);
        let ubar = l - l0;
        let dalpha = alpha - alpha0;
        let tb1 = u[2] - dalpha;
        let tb2 = u[5] - dalpha;
        let n = self.e * self.a * ubar / l0;
        let kk = self.e * self.i / l;
        let m1 = kk * (4.0 * tb1 + 2.0 * tb2);
        let m2 = kk * (2.0 * tb1 + 4.0 * tb2);
        let b = [
            [-c, -s, 0.0, c, s, 0.0],
            [-s / l, c / l, 1.0, s / l, -c / l, 0.0],
            [-s / l, c / l, 0.0, s / l, -c / l, 1.0],
        ];
        let q = [n, m1, m2];
        let mut f = [0.0f64; 6];
        for i in 0..6 {
            f[i] = b[0][i] * q[0] + b[1][i] * q[1] + b[2][i] * q[2];
        }
        Ok(f)
    }

    /// **目标构形（变形后）局部三轴**：行向量 `[u; v; w]` 为局部轴在全局坐标
    /// 中的方向余弦；`u` 沿当前弦，`v = (-u_y, u_x, 0)`，`w = +Z`。
    pub fn deformed_triad(&self, ctx: &ElemCtx) -> Result<[[f64; 3]; 3]> {
        let u = ctx.local_u();
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = (p2[0] - p1[0]) + (u[3] - u[0]);
        let dy = (p2[1] - p1[1]) + (u[4] - u[1]);
        let l = (dx * dx + dy * dy).sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame2d_corot {} 当前长度为零",
                self.id
            )));
        }
        let (c, s) = (dx / l, dy / l);
        Ok([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    }
}
