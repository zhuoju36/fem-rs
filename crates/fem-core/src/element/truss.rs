//! 轴向杆单元（1D / 2D / 3D 通用）。
//!
//! 线性弹性、仅承受轴力；2D/3D 情形按方向余弦投影到全局坐标系。
//! 后续 Phase 4 将在此基础上增加**共旋（co-rotational）几何非线性**分支。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 轴向杆单元。
#[derive(Debug, Clone)]
pub struct Truss {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 截面面积
    pub a: f64,
    /// 每节点使用的全局自由度分量（1D=[0]，2D=[0,1]，3D=[0,1,2]）
    pub comps: Vec<usize>,
    /// 材料密度（kg/m³），>0 时参与自重与质量计算
    pub density: f64,
}

impl Truss {
    /// `ndim` = 1 / 2 / 3，决定每节点自由度分量数。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, ndim: usize) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            comps: (0..ndim).collect(),
            density: 0.0,
        }
    }

    /// 设置材料密度。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }
}

impl Element for Truss {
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
        let nc = self.comps.len();
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];

        let mut dx = [0.0f64; 3];
        for i in 0..nc {
            dx[i] = p2[i] - p1[i];
        }
        let l2: f64 = (0..nc).map(|i| dx[i] * dx[i]).sum();
        let l = l2.sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "truss {} has zero length",
                self.id
            )));
        }
        let c: Vec<f64> = (0..nc).map(|i| dx[i] / l).collect();

        let k_ax = self.e * self.a / l;

        // 局部自由度顺序：节点1 的 nc 个分量，然后节点2 的 nc 个分量
        let ul = ctx.local_u();
        let elong: f64 = (0..nc).map(|i| c[i] * (ul[nc + i] - ul[i])).sum();
        let f_ax = k_ax * elong;

        // 局部刚度：k_ax * (c ⊗ c) 的 2×2 分块展开
        let n = 2 * nc;
        let mut k = vec![0.0; n * n];
        for i in 0..nc {
            for j in 0..nc {
                let v = k_ax * c[i] * c[j];
                k[i * n + j] += v;
                k[(nc + i) * n + (nc + j)] += v;
                k[i * n + (nc + j)] -= v;
                k[(nc + i) * n + j] -= v;
            }
        }

        // 局部内力：节点1 受 -N，节点2 受 +N
        let mut f = vec![0.0; n];
        for i in 0..nc {
            f[i] = -f_ax * c[i];
            f[nc + i] = f_ax * c[i];
        }

        Ok((k, f))
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 轴力 N = E·A·ε（拉正）；K_g = (N/L)·(I − n⊗n) 作用在两个节点上
        let nc = self.comps.len();
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let u = ctx.local_u();
        let mut d = vec![0.0f64; nc];
        for i in 0..nc {
            d[i] = (p1[i] - p0[i]) + (u[nc + i] - u[i]);
        }
        let l = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "truss {} 长度为零",
                self.id
            )));
        }
        let nvec: Vec<f64> = d.iter().map(|v| v / l).collect();
        // 轴向应变（工程）
        let mut d0 = vec![0.0f64; nc];
        for i in 0..nc {
            d0[i] = p1[i] - p0[i];
        }
        let l0 = d0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let eps = (l - l0) / l0.max(1e-300);
        let force = self.e * self.a * eps;
        let a = force / l; // N/L
        let n_dof = 2 * nc;
        let mut kg = vec![0.0f64; n_dof * n_dof];
        for i in 0..nc {
            for j in 0..nc {
                let ident = if i == j { 1.0 } else { 0.0 };
                let v = a * (ident - nvec[i] * nvec[j]);
                kg[i * n_dof + j] += v;
                kg[i * n_dof + nc + j] -= v;
                kg[(nc + i) * n_dof + j] -= v;
                kg[(nc + i) * n_dof + nc + j] += v;
            }
        }
        Ok(kg)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let nc = self.comps.len();
        let mut f = vec![0.0; ctx.dof_index.len()];
        if nc < 2 || self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let mut dx = [0.0f64; 3];
        for i in 0..nc {
            dx[i] = p2[i] - p1[i];
        }
        let l: f64 = (0..nc).map(|i| dx[i] * dx[i]).sum::<f64>().sqrt();
        let half = 0.5 * self.density * self.a * l * g;
        // 2D → 沿 -y；3D → 沿 -z
        let dir_comp = if nc == 2 { 1 } else { 2 };
        if let Some(p) = self.comps.iter().position(|&c| c == dir_comp) {
            f[p] -= half;
            f[nc + p] -= half;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let mut dx = [0.0f64; 3];
        for i in 0..self.comps.len() {
            dx[i] = p2[i] - p1[i];
        }
        let l: f64 = (0..self.comps.len())
            .map(|i| dx[i] * dx[i])
            .sum::<f64>()
            .sqrt();
        let half = 0.5 * self.density * self.a * l;
        let nc = self.comps.len();
        for i in 0..nc {
            if self.comps[i] < 3 {
                m[i] += half;
                m[nc + i] += half;
            }
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar() -> Truss {
        Truss::new(1, [1, 2], 200e9, 0.01, 1)
    }

    fn ctx_with_u(u: Vec<f64>) -> ElemCtx<'static> {
        // 借由 leak 得到 'static 生命周期仅用于测试
        let coords: &'static [[f64; 3]] = Box::leak(Box::new([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new([0usize, 1]));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 1D 杆：刚度矩阵应为 [[k, -k], [-k, k]]，k = EA/L
    #[test]
    fn axial_stiffness_is_correct() {
        let t = bar();
        let ctx = ctx_with_u(vec![0.0, 0.0]);
        let (k, _) = t.tangent(&ctx).unwrap();
        let k_ax = 200e9 * 0.01 / 5.0;
        assert!((k[0] - k_ax).abs() / k_ax < 1e-12);
        assert!((k[1] + k_ax).abs() / k_ax < 1e-12);
        assert!((k[2] + k_ax).abs() / k_ax < 1e-12);
        assert!((k[3] - k_ax).abs() / k_ax < 1e-12);
    }

    /// 刚体平移不产生内力（0 应变能）
    #[test]
    fn rigid_translation_gives_no_internal_force() {
        let t = bar();
        let ctx = ctx_with_u(vec![3.5, 3.5]);
        let (_, f) = t.tangent(&ctx).unwrap();
        assert!(f.iter().all(|v| v.abs() < 1e-12));
    }

    /// 拉伸：内力应为 E*A/L * ΔL
    #[test]
    fn axial_force_matches_analytic() {
        let t = bar();
        let delta = 1e-5;
        let ctx = ctx_with_u(vec![0.0, delta]);
        let (_, f) = t.tangent(&ctx).unwrap();
        let n_expected = 200e9 * 0.01 / 5.0 * delta;
        assert!((f[1] - n_expected).abs() / n_expected < 1e-12);
        assert!((f[0] + n_expected).abs() / n_expected < 1e-12);
    }

    /// 2D 杆：斜向杆的全局刚度应为 k_ax * c⊗c
    #[test]
    fn inclined_2d_truss_global_stiffness() {
        let t = Truss::new(1, [1, 2], 1.0, 1.0, 2);
        let coords: &'static [[f64; 3]] = Box::leak(Box::new([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]));
        let u: &'static [f64] = Box::leak(Box::new(vec![0.0; 4]));
        let dof_index: &'static [usize] = Box::leak(Box::new([0usize, 1, 2, 3]));
        let ctx = ElemCtx {
            coords,
            u,
            dof_index,
        };
        let (k, _) = t.tangent(&ctx).unwrap();
        // c = (0.6, 0.8), L = 5, k_ax = 1/5
        // 4×4 布局：节点1 占行列 0..1，节点2 占行列 2..3
        let ka = 0.2;
        assert!((k[0] - ka * 0.36).abs() < 1e-12, "节点1 xx");
        assert!((k[1] - ka * 0.48).abs() < 1e-12, "节点1 xy");
        assert!((k[10] - ka * 0.36).abs() < 1e-12, "节点2 xx");
        assert!((k[15] - ka * 0.64).abs() < 1e-12, "节点2 yy");
        // 交叉项为负
        assert!((k[2] + ka * 0.36).abs() < 1e-12, "节点1-2 xx");
    }

    /// 自重：2D 杆的重量平均分配到两端节点（沿 -y）
    #[test]
    fn self_weight_splits_at_nodes() {
        let t = Truss::new(1, [1, 2], 1.0, 0.01, 2).with_density(7850.0);
        let coords: &'static [[f64; 3]] = Box::leak(Box::new([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]]));
        let u: &'static [f64] = Box::leak(Box::new(vec![0.0; 4]));
        let dof_index: &'static [usize] = Box::leak(Box::new([0usize, 1, 2, 3]));
        let ctx = ElemCtx {
            coords,
            u,
            dof_index,
        };
        let g = 9.81;
        let f = t.self_weight(&ctx, g).unwrap();
        let half = 0.5 * 7850.0 * 0.01 * 5.0 * g;
        assert!((f[1] + half).abs() / half < 1e-12, "节点1 y");
        assert!((f[3] + half).abs() / half < 1e-12, "节点2 y");
        assert!(f[0].abs() < 1e-12 && f[2].abs() < 1e-12);
    }
}
