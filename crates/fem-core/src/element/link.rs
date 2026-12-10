//! **线性 Link 单元**：零长度、两节点、6 自由度对角刚度。
//!
//! ## 它是什么
//!
//! Link 用 6 个弹簧把两个节点在**全局坐标轴**上逐分量连接起来：
//!
//! ```text
//!   F_x = k1·(u_x2 − u_x1)      M_x = k4·(θ_x2 − θ_x1)
//!   F_y = k2·(u_y2 − u_y1)      M_y = k5·(θ_y2 − θ_y1)
//!   F_z = k3·(u_z2 − u_z1)      M_z = k6·(θ_z2 − θ_z1)
//! ```
//!
//! `k1..k3` 单位 **N/m**，`k4..k6` 单位 **N·m/rad**；`k = 0` 表示该分量
//! **不连接**（不是无穷大刚度）。两个节点通常坐标重合（"零长度"），
//! 也允许坐标不同 —— 见下。
//!
//! ## 为什么用**全局坐标**而不是局部坐标
//!
//! 零长度单元没有唯一确定的局部轴：`e1` 由两节点连线定义，而两节点重合，
//! 方向余弦是 `0/0`。任何"取某个默认轴/坐标差归一化"的实现都会在两节点
//! 坐标略有差异（建模误差、单位换算、CAD 舍入）时**突然翻转局部轴**，
//! 让 `k2/k3` 或 `k5/k6` 对应的物理方向悄悄互换 —— 位移结果可能看起来
//! 正常，反力/端力却是错的，属于最难排查的一类 bug。
//!
//! 统一用**全局轴**后：刚度矩阵与两节点坐标**完全无关**（`tangent` 不读
//! `ctx.coords`），不存在局部轴、也不存在翻转。代价是 `k4..k6` 是绕全局
//! X/Y/Z 的转动刚度（不是绕杆轴/截面轴），调用方需按全局轴给值。
//!
//! ## 刚度矩阵（12×12）
//!
//! 自由度顺序 `[u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2]`：
//!
//! ```text
//!        |  D  −D |            D = diag(k1,k2,k3,k4,k5,k6)
//!   K =  | −D   D |
//! ```
//!
//! `D` 是 6×6 对角块；两个节点对应分量**等值反号**耦合，因此刚体平移/转动
//! （两节点位移相同）不产生任何力。单元应变能为 `½·ΔᵀDΔ`，`Δ = u2 − u1`。
//!
//! ## 端力
//!
//! 端力就是**全局节点分量**（12 元组，见 [`Element::local_end_forces`]），
//! 与 `f_int = K·u` 同号（节点作用在单元上的力）：
//!
//! * 节点1 一侧：`−k_c·Δ_c`；
//! * 节点2 一侧：`+k_c·Δ_c`。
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
    /// 全局坐标对角刚度 `[k1, k2, k3, k4, k5, k6]`
    /// （平动 N/m、转动 N·m/rad；`0` = 该分量不连接）
    pub k: [f64; 6],
    comps: Vec<usize>,
}

impl Link {
    /// 新建 Link。`k = [k1..k6]` 为**全局坐标**下的 6 个对角刚度。
    ///
    /// 本构造器**不校验**刚度（与其它单元构造器保持一致，便于在
    /// 批量建模时先建后校）；非法值（负/非有限）会在
    /// [`Link::validate`] / [`Element::tangent`] 处报 `INVALID_MODEL`。
    pub fn new(id: u32, n1: u32, n2: u32, k: [f64; 6]) -> Self {
        Self {
            id,
            nodes: [n1, n2],
            k,
            comps: LINK_COMPS.to_vec(),
        }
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
        Ok(())
    }
}

impl Element for Link {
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
        let mut k = vec![0.0f64; n * n];
        let mut f = vec![0.0f64; n];
        let u = ctx.local_u();
        for (c, &kc) in self.k.iter().enumerate() {
            if kc == 0.0 {
                // k = 0：该自由度不连接（不是无穷大刚度），整行整列为 0
                continue;
            }
            let i = c; // 节点1 的该分量
            let j = nc + c; // 节点2 的该分量
            k[i * n + i] += kc;
            k[j * n + j] += kc;
            k[i * n + j] -= kc;
            k[j * n + i] -= kc;
            // 内力 f_int = K·u（取自 ctx 的位移，非线性/端力恢复路径也用得到）
            let du = u[j] - u[i]; // u2 − u1
            f[i] = -kc * du;
            f[j] = kc * du;
        }
        Ok((k, f))
    }

    /// Link **没有局部坐标系**：局部端力就是全局节点分量下的 12 元组
    /// `[Fx1,Fy1,Fz1,Mx1,My1,Mz1, Fx2,Fy2,Fz2,Mx2,My2,Mz2]`，
    /// 与 `f_int = K·u` 同号（节点作用在单元上的力）。
    ///
    /// 符号：节点1 一侧为 `−k_c·Δ_c`，节点2 一侧为 `+k_c·Δ_c`（`Δ = u2 − u1`）。
    fn local_end_forces(&self, _ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        Ok(f_global.to_vec())
    }

    /// Link 是 2 结点线性连接单元，内力线性依赖相对位移 `u - u_act`，支持施工阶段出生无应力。
    fn staged_supported(&self) -> bool {
        true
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
