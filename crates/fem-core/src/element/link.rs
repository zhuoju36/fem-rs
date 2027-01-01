//! **线性 Link 单元**：两节点、6 自由度、局部系对角刚度。
//!
//! ## 局部轴（与 SAP2000 一致）
//!
//! * **非零长**（两节点距离 > `SAP_VERTICAL_TOLERANCE`）：局部 `u` 轴 =
//!   `unit(p2 − p1)`，`v/w` 按 SAP Frame 规则确定；`beta`（Link Angle）绕
//!   局部 `+u` 轴旋转 `(v,w)`；
//! * **零长**（两节点坐标重合）：缺省局部系 = 全局 `(X,Y,Z)`；`beta ≠ 0`
//!   时绕全局 `+X`（即局部 1 轴）旋转。
//!
//! 旧版本模块文档曾声称"统一用全局轴"，与当前实现（SAP 局部轴）不符；
//! 现已更正。两节点重合且 `beta = 0` 的旧模型局部系就是全局系，数值与
//! 历史结果**逐位一致**。
//!
//! ## 刚度矩阵（12×12）
//!
//! 自由度顺序 `[u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2]`（局部系）：
//!
//! ```text
//!        |  D  −D |            D = diag(k1,k2,k3,k4,k5,k6)
//!   K =  | −D   D |
//! ```
//!
//! 再经块对角变换 `K_global = Tᵀ K_local T` 旋到全局。两个节点对应分量
//! **等值反号**耦合；刚体平移/转动不产生任何力。
//!
//! ## 端力
//!
//! [`Element::local_end_forces`] 返回**局部** `(u,v,w)` 系端力（12 元组，与
//! `f_int = K·u` 同号）；零长且 `beta = 0` 时等价于全局分量。
//!
//! ## 数值提示（重要）
//!
//! Link（以及节点弹簧）常被用来模拟"刚性连接"以外的弹性连接。**不要**
//! 用 `k = 1e15` 之类的大刚度去模拟刚接：它会让整体刚度矩阵的条件数恶化
//! 到 `1e8` 以上（与相邻单元刚度量级差太多），求解精度与迭代法收敛都会
//! 受损。经验上弹性连接刚度与相邻构件刚度的量级差**不建议超过 3 个数量级**；
//! 真正的刚接请直接共用节点（固结）。
//!
//! ## 质量 / 自重
//!
//! Link 是**弹簧**，不是有质量的构件：`lumped_mass` 与 `self_weight` 均为 0
//! （默认实现），即**质量不受 Link 影响**；它也不承受分布荷载。

use super::local_axes::{
    block_diag_transform_12, norm3, sap_link_axes, transform_stiffness_and_force_12,
    SAP_VERTICAL_TOLERANCE,
};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// Link 使用的全局自由度分量：`[0,1,2,3,4,5]`（u,v,w,θx,θy,θz）。
pub const LINK_COMPS: [usize; 6] = [0, 1, 2, 3, 4, 5];

/// 线性 Link 单元（零长度两节点，全局坐标 6 自由度对角刚度）。
#[derive(Debug, Clone)]
pub struct Link {
    /// 单元编号
    pub id: u32,
    /// 两个节点（顺序决定 Δ = u2 − u1 的符号）
    pub nodes: [u32; 2],
    /// 局部坐标（或零长全局旋转）对角刚度 `[k_u, k_v, k_w, k_ru, k_rv, k_rw]`
    /// （平动 N/m、转动 N·m/rad；`0` = 该分量不连接）
    pub k: [f64; 6],
    /// 绕局部 `+u` 轴右手旋转角 `beta`（弧度，对齐 SAP2000 Link Angle；缺省 `0`）。
    pub beta: f64,
    comps: Vec<usize>,
}

impl Link {
    /// 新建 Link。`k = [k1..k6]` 为局部 `(u, v, w)` 下的 6 个对角刚度；
    /// 两节点重合且 `beta = 0` 时局部轴等于全局 `(X, Y, Z)`，两节点不重合时按 SAP2000 Frame 规则定 `(u, v, w)`。
    pub fn new(id: u32, n1: u32, n2: u32, k: [f64; 6]) -> Self {
        Self {
            id,
            nodes: [n1, n2],
            k,
            beta: 0.0,
            comps: LINK_COMPS.to_vec(),
        }
    }

    /// 设置绕局部 `+u` 轴（或零长绕全局 +X）右手旋转角 `beta`（弧度）。
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// 校验 6 个刚度：必须为**有限非负**值；`0` 合法（表示不连接）。
    pub fn validate(&self) -> Result<()> {
        for (c, k) in self.k.iter().enumerate() {
            if !k.is_finite() || *k < 0.0 {
                return Err(FemError::Invalid(format!(
                    "link {} 的 k{} 必须为有限非负值（平动 N/m、转动 N·m/rad；\
                     0 表示该自由度不连接），实际 {k}",
                    self.id,
                    c + 1
                )));
            }
        }
        if !self.beta.is_finite() {
            return Err(FemError::Invalid(format!(
                "link {} 的 beta 必须有限，实际 {}",
                self.id, self.beta
            )));
        }
        Ok(())
    }
    fn is_identity_frame(&self, ctx: &ElemCtx) -> bool {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        self.beta == 0.0 && norm3(d) <= SAP_VERTICAL_TOLERANCE
    }
}

impl Element for Link {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .array_f64(&self.k)
            .f64(self.beta)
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
        &self.comps
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let nc = LINK_COMPS.len(); // 6
        let n = 2 * nc; // 12
        let u = ctx.local_u();
        if self.is_identity_frame(ctx) {
            let mut k = vec![0.0f64; n * n];
            let mut f = vec![0.0f64; n];
            for (c, &kc) in self.k.iter().enumerate() {
                if kc == 0.0 {
                    continue;
                }
                let i = c;
                let j = nc + c;
                k[i * n + i] += kc;
                k[j * n + j] += kc;
                k[i * n + j] -= kc;
                k[j * n + i] -= kc;
                let du = u[j] - u[i];
                f[i] = -kc * du;
                f[j] = kc * du;
            }
            return Ok((k, f));
        }

        let r = sap_link_axes(ctx.coords[0], ctx.coords[1], self.beta);
        let t = block_diag_transform_12(&r);
        let mut u_loc = [0.0f64; 12];
        for (i, ui) in u_loc.iter_mut().enumerate() {
            let mut s = 0.0;
            for j in 0..n {
                s += t[i][j] * u[j];
            }
            *ui = s;
        }
        let mut k_local = [0.0f64; 144];
        let mut f_local = [0.0f64; 12];
        for (c, &kc) in self.k.iter().enumerate() {
            if kc == 0.0 {
                continue;
            }
            let i = c;
            let j = nc + c;
            k_local[i * n + i] += kc;
            k_local[j * n + j] += kc;
            k_local[i * n + j] -= kc;
            k_local[j * n + i] -= kc;
            let du = u_loc[j] - u_loc[i];
            f_local[i] = -kc * du;
            f_local[j] = kc * du;
        }
        Ok(transform_stiffness_and_force_12(&k_local, &f_local, &t))
    }

    /// Link 局部端力（按 SAP2000 `(u, v, w)` 局部轴变换；零长且 `beta=0` 时等于全局分量）。
    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        if self.is_identity_frame(ctx) {
            return Ok(f_global.to_vec());
        }
        let r = sap_link_axes(ctx.coords[0], ctx.coords[1], self.beta);
        let t = block_diag_transform_12(&r);
        let mut out = vec![0.0f64; 12];
        for (i, val) in out.iter_mut().enumerate() {
            let mut s = 0.0;
            for (j, &fg) in f_global.iter().enumerate().take(12) {
                s += t[i][j] * fg;
            }
            *val = s;
        }
        Ok(out)
    }

    fn link_kind(&self) -> Option<&'static str> {
        Some("link")
    }

    /// 局部相对变形（6 分量）：`R·(u2 − u1)`（平移块 + 转动块），与局部端力同系。
    fn link_local_deformation(&self, ctx: &ElemCtx) -> Result<Option<Vec<f64>>> {
        let u = ctx.local_u();
        if u.len() < 12 {
            return Ok(None);
        }
        if self.is_identity_frame(ctx) {
            return Ok(Some((0..6).map(|i| u[6 + i] - u[i]).collect()));
        }
        let r = sap_link_axes(ctx.coords[0], ctx.coords[1], self.beta);
        let mut rel = vec![0.0; 6];
        for b in 0..2 {
            for i in 0..3 {
                let mut s = 0.0;
                for j in 0..3 {
                    s += r[i][j] * (u[6 + b * 3 + j] - u[b * 3 + j]);
                }
                rel[b * 3 + i] = s;
            }
        }
        Ok(Some(rel))
    }

    /// Link 是 2 结点线性连接单元，内力线性依赖相对位移 `u - u_act`，支持施工阶段出生无应力。
    fn staged_supported(&self) -> bool {
        true
    }

    fn staged_is_nonlinear(&self) -> bool {
        false
    }

    /// 零长度 Link 只传递弹簧力、不承受轴力，**没有几何刚度**：
    /// 返回零矩阵，使屈曲分析可以容纳 Link 而不是报"未实现"。
    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if ctx.dof_index.len() != 2 * LINK_COMPS.len() {
            return Err(FemError::Dimension(format!(
                "link {} 需要 {} 个自由度，实际 {}",
                self.id,
                2 * LINK_COMPS.len(),
                ctx.dof_index.len()
            )));
        }
        Ok(vec![0.0; 4 * LINK_COMPS.len() * LINK_COMPS.len()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_with<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dof_index: &'a [usize]) -> ElemCtx<'a> {
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 12×12 刚度矩阵形状：[D, −D; −D, D]，其余位置为 0。
    #[test]
    fn stiffness_is_global_diagonal_block() {
        let link = Link::new(1, 1, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = vec![0.0; 12];
        let dof_index: Vec<usize> = (0..12).collect();
        let ctx = ctx_with(&coords, &u, &dof_index);
        let (k, f) = link.tangent(&ctx).unwrap();
        assert_eq!(k.len(), 144);
        assert!(f.iter().all(|v| *v == 0.0));
        for c in 0..6 {
            let kc = (c + 1) as f64;
            assert_eq!(k[c * 12 + c], kc, "节点1 对角 k{}", c + 1);
            assert_eq!(k[(6 + c) * 12 + (6 + c)], kc, "节点2 对角 k{}", c + 1);
            assert_eq!(k[c * 12 + (6 + c)], -kc, "节点1-2 耦合 k{}", c + 1);
            assert_eq!(k[(6 + c) * 12 + c], -kc, "节点2-1 耦合 k{}", c + 1);
        }
        // 不同分量之间没有耦合
        assert_eq!(k[1], 0.0);
        assert_eq!(k[6 + 1], 0.0);
        // 矩阵对称
        for a in 0..12 {
            for b in 0..12 {
                assert_eq!(k[a * 12 + b], k[b * 12 + a]);
            }
        }
    }

    /// 刚体平移（两节点位移相同）不产生任何内力。
    #[test]
    fn rigid_translation_gives_no_internal_force() {
        let link = Link::new(1, 1, 2, [1e6, 2e6, 3e6, 4e6, 5e6, 6e6]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = vec![
            1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4, 1e-3, -2e-3, 3e-3, 1e-4, -2e-4, 3e-4,
        ];
        let dof_index: Vec<usize> = (0..12).collect();
        let ctx = ctx_with(&coords, &u, &dof_index);
        let (_, f) = link.tangent(&ctx).unwrap();
        assert!(
            f.iter().all(|v| v.abs() < 1e-9),
            "刚体平移内力应为 0: {f:?}"
        );
    }

    /// 只有 k3（全局 Z 平动）连接时，端力只在 Z 分量上、两端等值反号。
    #[test]
    fn single_axis_force_is_equal_and_opposite() {
        let k3: f64 = 1.0e7;
        let link = Link::new(1, 1, 2, [0.0, 0.0, k3, 0.0, 0.0, 0.0]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut u = vec![0.0; 12];
        u[6 + 2] = 1e-3; // 节点2 沿 +Z 位移 1 mm
        let dof_index: Vec<usize> = (0..12).collect();
        let ctx = ctx_with(&coords, &u, &dof_index);
        let (_, f) = link.tangent(&ctx).unwrap();
        assert_eq!(f[2], -k3 * 1e-3);
        assert_eq!(f[6 + 2], k3 * 1e-3);
        assert!(f
            .iter()
            .enumerate()
            .all(|(i, v)| i == 2 || i == 8 || *v == 0.0));
        // local_end_forces 默认即全局分量
        let local = link.local_end_forces(&ctx, &f).unwrap();
        assert_eq!(local.len(), 12);
        assert_eq!(local, f);
    }

    /// 负刚度 / NaN / Infinity 显式报错；k=0 合法。
    #[test]
    fn validate_rejects_illegal_stiffness() {
        assert!(Link::new(1, 1, 2, [0.0; 6]).validate().is_ok());
        assert_eq!(
            Link::new(1, 1, 2, [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .validate()
                .unwrap_err()
                .code(),
            "INVALID_MODEL"
        );
        assert_eq!(
            Link::new(1, 1, 2, [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0])
                .validate()
                .unwrap_err()
                .code(),
            "INVALID_MODEL"
        );
        assert_eq!(
            Link::new(1, 1, 2, [0.0, 0.0, 0.0, 0.0, f64::INFINITY, 0.0])
                .validate()
                .unwrap_err()
                .code(),
            "INVALID_MODEL"
        );
    }

    /// 几何刚度为零（Link 可参与屈曲分析而不报未实现）。
    #[test]
    fn geometric_stiffness_is_zero() {
        let link = Link::new(1, 1, 2, [1.0; 6]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = vec![0.0; 12];
        let dof_index: Vec<usize> = (0..12).collect();
        let ctx = ctx_with(&coords, &u, &dof_index);
        let kg = link.geometric_stiffness(&ctx).unwrap();
        assert_eq!(kg.len(), 144);
        assert!(kg.iter().all(|v| *v == 0.0));
    }
}
