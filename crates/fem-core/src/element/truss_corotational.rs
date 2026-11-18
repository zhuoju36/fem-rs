//! **共旋（corotational）桁架单元**：几何非线性（大位移/大转动、小应变）。
//!
//! ## 公式
//!
//! 参考构形长度 `L₀`（由节点原始坐标给出），当前构形：
//!
//! ```text
//!   d = (x₂ + u₂) − (x₁ + u₁),   l = |d|,   n = d/l
//!   ε = (l − L₀)/L₀,             N = E·A·ε
//!   f_int = N·[−n; n]
//!   K = [[A, −A], [−A, A]],   A = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)
//! ```
//!
//! 第一项是**材料刚度**（沿杆轴），第二项是**几何刚度**（横向，拉力时为正 ⇒ 张力刚化）。
//! 拉力下杆件横向变刚（弦/索的"张力刚化"），压力下变软直至失稳 —— 这正是几何非线性的本质。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 共旋桁架（大位移小应变）。
#[derive(Debug, Clone)]
pub struct TrussCorotational {
    pub id: u32,
    nodes: Vec<u32>,
    pub e: f64,
    pub area: f64,
    ncomp: usize,
    comps: Vec<usize>,
}

impl TrussCorotational {
    pub fn new(id: u32, nodes: [u32; 2], e: f64, area: f64, ncomp: usize) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            area,
            ncomp,
            comps: (0..ncomp).collect(),
        }
    }

    /// 当前构形：参考长度、当前长度、方向余弦、轴向应变、轴力。
    fn kinematics(&self, ctx: &ElemCtx) -> Result<(f64, f64, Vec<f64>, f64, f64)> {
        let nc = self.ncomp;
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let u = ctx.local_u();
        let mut d0 = vec![0.0f64; nc];
        let mut d = vec![0.0f64; nc];
        for i in 0..nc {
            d0[i] = p1[i] - p0[i];
            d[i] = d0[i] + (u[nc + i] - u[i]);
        }
        let l0 = d0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let l = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        if l0 < 1e-300 || l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "truss_corot {} 长度为零",
                self.id
            )));
        }
        let n: Vec<f64> = d.iter().map(|v| v / l).collect();
        let eps = (l - l0) / l0;
        let force = self.e * self.area * eps;
        Ok((l0, l, n, eps, force))
    }

    /// 当前轴向应变（诊断用）。
    pub fn axial_strain(&self, ctx: &ElemCtx) -> Result<f64> {
        Ok(self.kinematics(ctx)?.3)
    }
}

impl Element for TrussCorotational {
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
        let (l0, l, n, _eps, force) = self.kinematics(ctx)?;
        let nc = self.ncomp;
        let n_dof = 2 * nc;
        // A = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)
        let ea = self.e * self.area / l0;
        let geo = force / l;
        let mut a = vec![0.0f64; nc * nc];
        for i in 0..nc {
            for j in 0..nc {
                let nn = n[i] * n[j];
                let ident = if i == j { 1.0 } else { 0.0 };
                a[i * nc + j] = ea * nn + geo * (ident - nn);
            }
        }
        // K = [[A, −A], [−A, A]]
        let mut k = vec![0.0f64; n_dof * n_dof];
        for i in 0..nc {
            for j in 0..nc {
                let v = a[i * nc + j];
                k[i * n_dof + j] = v;
                k[i * n_dof + nc + j] = -v;
                k[(nc + i) * n_dof + j] = -v;
                k[(nc + i) * n_dof + nc + j] = v;
            }
        }
        // 内力 f = N·[−n; n]
        let mut f = vec![0.0f64; n_dof];
        for i in 0..nc {
            f[i] = -force * n[i];
            f[nc + i] = force * n[i];
        }
        Ok((k, f))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let _ = (ctx, g);
        Ok(vec![0.0; 2 * self.ncomp])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let _ = ctx;
        Ok(vec![0.0; 2 * self.ncomp])
    }
}
