//! **弹塑性桁架单元**：轴向本构由一维材料（[`Material1D`]）给出。
//!
//! 与线性 [`crate::element::truss::Truss`] 的区别：
//! * `set_trial(ctx)` 由当前位移算出轴向应变，调用材料返回 `(σ, E_t)`；
//! * `tangent(ctx)` 返回**一致切线刚度** `E_t·A/L` 与内力 `σ·A`；
//! * `commit()/revert()` 委托给材料（载荷步收敛/失败时由 Newton 框架调用）。
//!
//! 状态放在 `RefCell` 里以保持 `Element::tangent(&self, …)` 的签名不变
//! （wasm 单线程，`RefCell` 无额外代价）。
//!
//! ## 空间维数 ≠ 模型 `ndf`
//!
//! 与 `Truss` / `TrussCorotational` 同口径：构造参数 `ndim` 是**空间维数**
//! （`1` / `2` / `3`），**不是模型的 `ndf`**。本单元没有转角自由度，恒取每节点
//! 前 `ndim` 个**平动**分量 `comps = 0..ndim`：
//!
//! * 长度与方向余弦只由**前 `ndim` 个全局坐标分量**计算（1D 只取 `x`、2D 取
//!   `x,y`、3D 取 `x,y,z`），与 [`crate::element::truss::Truss`] 逐项一致。
//!   旧版无论 `ncomp` 是多少都按 3D 坐标算长度/方向：2D 模型里两根节点如果
//!   `z` 不同（例如从 3D 几何裁剪出来的平面模型），`ncomp = 2` 的杆会得到
//!   3D 长度与 3D 方向余弦的 x/y 分量，与该杆实际能变形的 2D 自由度不自洽，
//!   结果与同几何的 `Truss(ndim = 2)` **不一致**（静默偏差）。现已修正为按空间
//!   维数计算。
//! * 在 `ndf > 3` 的模型（如 6 自由度 frame3d 体系）里建支撑请传 `ndim = 3`
//!   （只取平动 `u/v/w`），不要把模型 `ndf` 传进来。
//!
//! ## 应该传哪个 `ndim`：`min(model.ndf, model.dim())`
//!
//! 与 [`crate::element::truss::Truss`] 同口径，建模层应从模型的几何空间维数
//! [`crate::model::Model::dim`] 派生，而不是只看 `ndf`：
//!
//! * `ndf = 3, dim = 3` → `ndim = 3`（3D 桁架 / 旧 `Model::new(3)` 的默认）；
//! * `ndf = 3, dim = 2` → **`ndim = 2`**（2D 框架 `(u,v,θz)` 里的支撑，不碰 `θz`）；
//! * `ndf = 6, dim = 3` → `ndim = 3`；`ndf = 6, dim = 2` → `ndim = 2`。
//!
//! 在 `ndf = 3` 的 2D 框架模型里误传 `ndim = 3` 会把 `θz`（分量 2）当成
//! 平动 `w` 使用：自重落到转角、`θz` 不再 `Unused` 而导致 `SingularMatrix`。
//! 2D 框架模型请用 [`crate::model::Model::new_with_dim`]`(3, 2)` 声明几何维数。
//!
//! ## 非法输入
//!
//! 构造器不校验（与其它单元一致，便于先建后校）。非法 `ndim`（`0` 或 `> 3`）
//! 在 [`TrussPlastic::validate`] 与所有使用坐标/位移的入口
//! （[`Element::set_trial`] / [`Element::tangent`] / [`Element::self_weight`] /
//! [`Element::lumped_mass`]）返回 `INVALID_MODEL`，不会 panic。注意本单元
//! **未实现** [`Element::geometric_stiffness`]，调用它返回 `NOT_IMPLEMENTED`。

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
    /// 空间维数 `1/2/3`（**不是**模型 `ndf`）。
    ndim: usize,
    /// 该单元使用的分量，恒为 `0..ndim`。
    comps: Vec<usize>,
    material: RefCell<Box<dyn Material1D>>,
    /// 试探状态：`(应力, 切线模量)`
    state: RefCell<(f64, f64)>,
    /// 当前轴向应变（诊断用）
    strain: RefCell<f64>,
}

impl TrussPlastic {
    /// 新建弹塑性桁架。
    ///
    /// * `ndim` —— **空间维数**，只能取 `1` / `2` / `3`；**不是模型的 `ndf`**。
    ///   它决定长度/方向用几个坐标分量，并决定 `comps = 0..ndim`。
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        area: f64,
        material: Box<dyn Material1D>,
        ndim: usize,
    ) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            area,
            ndim,
            comps: (0..ndim).collect(),
            material: RefCell::new(material),
            state: RefCell::new((0.0, 0.0)),
            strain: RefCell::new(0.0),
        }
    }

    /// 校验空间维数 `ndim`：必须在 `1..=3`，且 `comps == 0..len`。
    ///
    /// 返回 [`FemError::Invalid`]（错误码 `INVALID_MODEL`）。
    pub fn validate(&self) -> Result<()> {
        let ndim = self.comps.len();
        if !(1..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "truss_plastic {} 的空间维数 ndim 必须为 1/2/3，实际为 {ndim}。\
                 注意 ndim 是空间维数、不是模型 ndf：在 ndf>3 的模型里建弹塑性桁架请传 \
                 ndim=3（只取每节点前 3 个平动分量 0..2），不要把模型 ndf 传进来",
                self.id
            )));
        }
        for (i, &c) in self.comps.iter().enumerate() {
            if c != i {
                return Err(FemError::Invalid(format!(
                    "truss_plastic {} 的自由度分量必须为 0..{ndim}（平动 u/v/w）且升序，\
                     实际为 {:?}；请用 TrussPlastic::new 按空间维数构造",
                    self.id, self.comps
                )));
            }
        }
        Ok(())
    }

    /// 空间维数（`1/2/3`）。
    pub fn ndim(&self) -> usize {
        self.ndim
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
    ///
    /// 只使用**前 `ndim` 个全局坐标分量**（1D → `x`、2D → `x,y`、3D → `x,y,z`），
    /// 与 `Truss` 的空间维数语义一致；未使用的分量在方向向量里保持 `0`。
    fn geometry(&self, ctx: &ElemCtx) -> Result<(f64, [f64; 3])> {
        let ndim = self.ndim;
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let mut d = [0.0f64; 3];
        for i in 0..ndim {
            d[i] = p1[i] - p0[i];
        }
        let l = d.iter().take(ndim).map(|v| v * v).sum::<f64>().sqrt();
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
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.area)
            .usize(self.ndim)
            .str(&format!("{:?}", *self.material.borrow()))
            .str(&format!("{:?}", *self.state.borrow()))
            .str(&format!("{:?}", *self.strain.borrow()))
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

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        self.validate()?;
        let (l, c) = self.geometry(ctx)?;
        let u = ctx.local_u();
        let nc = self.ndim;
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
        self.validate()?;
        let (l, c) = self.geometry(ctx)?;
        let (sigma, et) = *self.state.borrow();
        let nc = self.ndim;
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

    fn elastic_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let (l, c) = self.geometry(ctx)?;
        let e0 = match self.material.borrow().initial_elastic_modulus() {
            Some(e) => e,
            None => self.material.borrow_mut().trial(0.0).1,
        };
        let nc = self.ndim;
        let n = 2 * nc;
        let mut b = vec![0.0f64; n];
        for i in 0..nc {
            b[i] = -c[i] / l;
            b[nc + i] = c[i] / l;
        }
        let mut k = vec![0.0; n * n];
        let ea = e0 * self.area * l;
        for a in 0..n {
            for bb in 0..n {
                k[a * n + bb] = ea * b[a] * b[bb];
            }
        }
        Ok(k)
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
        let mut material = self.material.borrow_mut();
        match material.export_state() {
            Some(state) => {
                // 有历史变量的材料：把已提交状态显式归零（`revert` 只回到上次
                // 提交值，并不清零，会让按步恢复/同一模型重复分析残留上一轮历史）。
                let zeros = vec![0.0; state.len()];
                let _ = material.import_state(&zeros);
            }
            None => material.revert(),
        }
        *self.state.borrow_mut() = (0.0, 0.0);
        *self.strain.borrow_mut() = 0.0;
    }

    /// 只搬运材料自身的已提交内变量；一维弹性材料返回 `None`。
    fn export_stage_state(&self) -> Option<Vec<f64>> {
        self.material.borrow().export_state()
    }

    fn import_stage_state(&self, state: &[f64]) -> Result<()> {
        self.material.borrow_mut().import_state(state)?;
        // 不要把上一轮的试探应力/应变带进下一阶段；下一次 set_trial 会按
        // 当前位移重新计算它们。
        *self.state.borrow_mut() = (0.0, 0.0);
        *self.strain.borrow_mut() = 0.0;
        Ok(())
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.validate()?;
        // 弹塑性桁架不参与自重（质量由其他单元/节点质量提供）
        let _ = (ctx, g);
        Ok(vec![0.0; 2 * self.ndim])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let _ = ctx;
        Ok(vec![0.0; 2 * self.ndim])
    }
}
