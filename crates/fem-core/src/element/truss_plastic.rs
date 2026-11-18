//! **弹塑性桁架单元**：轴向本构由一维材料（[`Material1D`]）给出。
//!
//! 与线性 [`Truss`] 的区别：
//! * `set_trial(ctx)` 由当前位移算出轴向应变，调用材料返回 `(σ, E_t)`；
//! * `tangent(ctx)` 返回**一致切线刚度** `E_t·A/L` 与内力 `σ·A`；
//! * `commit()/revert()` 委托给材料（载荷步收敛/失败时由 Newton 框架调用）。
//!
//! 状态放在 `RefCell` 里以保持 `Element::tangent(&self, …)` 的签名不变
//! （wasm 单线程，`RefCell` 无额外代价）。

use std::cell::RefCell;

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::Material1D;

/// 弹塑性桁架单元（2 节点，轴向材料可非线性）。
#[derive(Debug)]
pub struct TrussPlastic {
    pub id: u32,
    nodes: Vec<u32>,
    /// 截面积
    pub area: f64,
    /// 组件数（与模型 ndf 一致：1/2/3 维）
    ncomp: usize,
    /// 该单元使用的分量（`0..ncomp`）
    comps: Vec<usize>,
    material: RefCell<Box<dyn Material1D>>,
    /// 试探状态：`(应力, 切线模量)`
    state: RefCell<(f64, f64)>,
    /// 当前轴向应变（诊断用）
    strain: RefCell<f64>,
}

impl TrussPlastic {
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        area: f64,
        material: Box<dyn Material1D>,
        ncomp: usize,
    ) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            area,
            ncomp,
            comps: (0..ncomp).collect(),
            material: RefCell::new(material),
            state: RefCell::new((0.0, 0.0)),
            strain: RefCell::new(0.0),
        }
    }

    /// 当前轴向应力。
    pub fn stress(&self) -> f64 {
        self.state.borrow().0
    }

    /// 当前轴向应变。
    pub fn axial_strain(&self) -> f64 {
        *self.strain.borrow()
    }

    /// 长度与方向余弦。
    fn geometry(&self, ctx: &ElemCtx) -> Result<(f64, [f64; 3])> {
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "truss_plastic {} 长度为零",
                self.id
            )));
        }
        Ok((l, [d[0] / l, d[1] / l, d[2] / l]))
    }
}

impl Element for TrussPlastic {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &self.comps
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        let (l, c) = self.geometry(ctx)?;
        let u = ctx.local_u();
        let nc = self.ncomp;
        let mut elong = 0.0;
        for i in 0..nc {
            elong += (u[nc + i] - u[i]) * c[i];
        }
        let eps = elong / l;
        let (sigma, et) = self.material.borrow_mut().trial(eps);
        *self.state.borrow_mut() = (sigma, et);
        *self.strain.borrow_mut() = eps;
        Ok(())
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let (l, c) = self.geometry(ctx)?;
        let (sigma, et) = *self.state.borrow();
        let nc = self.ncomp;
        let n = 2 * nc;
        // 几何矩阵 B：ε = (u2 − u1)·c / L
        let mut b = vec![0.0f64; n];
        for i in 0..nc {
            b[i] = -c[i] / l;
            b[nc + i] = c[i] / l;
        }
        // K = E_t·A·L·bᵀb  （b 已含 1/L，故乘 L）
        let mut k = vec![0.0; n * n];
        let ea = et * self.area * l;
        for a in 0..n {
            for bb in 0..n {
                k[a * n + bb] = ea * b[a] * b[bb];
            }
        }
        // 内力 f_int = σ·A·L·b （即 ±σA·c）
        let mut f = vec![0.0; n];
        let fa = sigma * self.area * l;
        for a in 0..n {
            f[a] = fa * b[a];
        }
        Ok((k, f))
    }

    fn commit(&self) {
        self.material.borrow_mut().commit();
    }

    fn revert(&self) {
        self.material.borrow_mut().revert();
        *self.state.borrow_mut() = (0.0, 0.0);
    }

    fn reset(&self) {
        // 重建材料（清空已提交的塑性状态）
        self.material.borrow_mut().revert();
        *self.state.borrow_mut() = (0.0, 0.0);
        *self.strain.borrow_mut() = 0.0;
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        // 弹塑性桁架不参与自重（质量由其他单元/节点质量提供）
        let _ = (ctx, g);
        Ok(vec![0.0; 2 * self.ncomp])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let _ = ctx;
        Ok(vec![0.0; 2 * self.ncomp])
    }
}

/// 组件数被 `comps()` 固定为 3；若模型 ndf 较小由装配层裁剪。
impl TrussPlastic {
    pub fn ncomp(&self) -> usize {
        self.ncomp
    }
}
