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
//!
//! ## 空间维数 ≠ 模型 `ndf`
//!
//! 与线性 [`crate::element::truss::Truss`] 同口径：构造参数 `ndim` 是
//! **空间维数**（`1` / `2` / `3`），不是模型的 `ndf`。本单元没有转角自由度，
//! 恒取每节点前 `ndim` 个**平动**分量 `comps = 0..ndim`：
//!
//! ```text
//!   Model::new(6) + TrussCorotational::new(…, ndim = 3)   // 6 自由度框架里加支撑
//!   → comps = [0,1,2]（u/v/w），转角分量 3..5 与本单元无关
//! ```
//!
//! 非法 `ndim`（`0` 或 `> 3`）在 [`TrussCorotational::validate`] 和所有使用
//! 坐标/位移的入口（[`Element::tangent`] / [`Element::self_weight`] /
//! [`Element::lumped_mass`] / [`TrussCorotational::axial_strain`]）显式返回
//! `INVALID_MODEL`，**不会 panic**（旧版 `ndim = 6` 时 `p1[i]` 在 `i = 3`
//! 处越界 panic）。
//!
//! 注意：本单元**未实现** [`Element::geometric_stiffness`]（线性特征值屈曲），
//! 调用它返回 `NOT_IMPLEMENTED`，与"非法 ndim"是两类不同错误。
//!
//! ## 应该传哪个 `ndim`：`min(model.ndf, model.dim())`
//!
//! 与线性桁架同口径，建模层应从模型的几何空间维数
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
//! ## 端力口径（目标构形局部坐标系）
//!
//! [`Element::local_end_forces`] 返回变形后局部坐标系下的 `2·ndim` 元组
//! `[F_u1,F_v1,F_w1, F_u2,F_v2,F_w2]`（按 `ndim` 截断）。局部 `u` 轴沿当前
//! 弦 `(x₂ − x₁)/l`；`ndim = 3` 时 `v/w` 用目标构形坐标按 SAP2000 框架规则
//! 构造（非竖直杆 `v` 在 `{u,+Z}` 面内朝上，竖直杆 `v=+X`）；`ndim = 2` 时
//! `v` 为 `u` 逆时针转 90°；`ndim = 1` 时只有 `u` 分量。轴向符号与线性
//! 桁架/`Frame3D` 一致：`N = −local[0] = +local[ndim]`（拉为正）。
//! 变形后局部轴可由 [`TrussCorotational::deformed_axes`] /
//! [`Element::local_end_axes`] 取得。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 共旋桁架（大位移小应变）。
#[derive(Debug, Clone)]
pub struct TrussCorotational {
    pub id: u32,
    nodes: Vec<u32>,
    pub e: f64,
    pub area: f64,
    /// 空间维数 `1/2/3`（**不是**模型 `ndf`）。
    ndim: usize,
    /// 每节点使用的全局自由度分量，恒为 `0..ndim`。
    comps: Vec<usize>,
    /// 材料密度（kg/m³）。**共旋桁架不支持自重/集中质量**：本字段只用于让
    /// [`Element::self_weight`] 在 `density > 0` 时**显式拒绝**（施工阶段
    /// `beginStage(g)` 若给共旋单元密度则报 `NOT_IMPLEMENTED`），而不是
    /// 静默返回零荷载、把整阶段自重丢掉。
    pub density: f64,
}

impl TrussCorotational {
    /// 新建共旋桁架。
    ///
    /// * `ndim` —— **空间维数**，只能取 `1` / `2` / `3`；**不是模型的 `ndf`**。
    ///   它决定几何计算用几个坐标分量（`x` / `x,y` / `x,y,z`），也决定本单元
    ///   使用每节点前 `ndim` 个**平动**全局自由度分量 `comps = 0..ndim`。
    ///
    /// 在 `ndf > 3` 的模型（如 6 自由度的 frame3d 体系）里建支撑请传
    /// `ndim = 3`（只取平动 `u/v/w`），不要把模型 `ndf` 传进来。
    ///
    /// 非法输入不在构造器报错（与其它单元一致，便于先建后校），由
    /// [`TrussCorotational::validate`] / 各装配入口返回 `INVALID_MODEL`。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, area: f64, ndim: usize) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            area,
            ndim,
            comps: (0..ndim).collect(),
            density: 0.0,
        }
    }

    /// 设置材料密度（kg/m³）。
    ///
    /// ⚠️ 共旋桁架的应变能只有轴向项，**没有自重一致荷载**；本单元不支持
    /// 自重/集中质量。设置 `density > 0` 后调用 [`Element::self_weight`]
    /// （施工阶段 `beginStage(g)` 会调用）或 [`Element::lumped_mass`] 会返回
    /// `NOT_IMPLEMENTED`，**不会**静默给零。需要自重的杆件请用线性
    /// [`Truss`](super::truss::Truss) 承担，或把自重折算成节点力。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 校验空间维数 `ndim`（由 `comps.len()` 体现）：必须在 `1..=3`，且
    /// `comps == 0..len`。
    ///
    /// 返回 [`FemError::Invalid`]（错误码 `INVALID_MODEL`），消息里说明
    /// "ndim 是空间维数、不是模型 ndf"。
    pub fn validate(&self) -> Result<()> {
        let ndim = self.comps.len();
        if !(1..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "truss_corot {} 的空间维数 ndim 必须为 1/2/3，实际为 {ndim}。\
                 注意 ndim 是空间维数、不是模型 ndf：在 ndf>3 的模型里建共旋桁架请传 \
                 ndim=3（只取每节点前 3 个平动分量 0..2），不要把模型 ndf 传进来",
                self.id
            )));
        }
        for (i, &c) in self.comps.iter().enumerate() {
            if c != i {
                return Err(FemError::Invalid(format!(
                    "truss_corot {} 的自由度分量必须为 0..{ndim}（平动 u/v/w）且升序，\
                     实际为 {:?}；请用 TrussCorotational::new 按空间维数构造",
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

    /// 当前构形：参考长度、当前长度、方向余弦、轴向应变、轴力。
    fn kinematics(&self, ctx: &ElemCtx) -> Result<(f64, f64, Vec<f64>, f64, f64)> {
        self.validate()?;
        let nc = self.ndim;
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

    /// 当前轴向应变（诊断用）。非法 `ndim` → `INVALID_MODEL`。
    pub fn axial_strain(&self, ctx: &ElemCtx) -> Result<f64> {
        Ok(self.kinematics(ctx)?.3)
    }

    /// **目标构形（变形后）局部三轴**：行向量 `[u; v; w]` 为局部轴在全局坐标
    /// 中的方向余弦。`ndim = 1/2` 时只使用前 `ndim` 行；`v/w` 仍按右手系补齐。
    pub fn deformed_axes(&self, ctx: &ElemCtx) -> Result<[[f64; 3]; 3]> {
        let (_, _, n, _, _) = self.kinematics(ctx)?;
        match self.ndim {
            3 => {
                let u = ctx.local_u();
                let p0 = ctx.coords[0];
                let p1 = ctx.coords[1];
                let x0 = [p0[0] + u[0], p0[1] + u[1], p0[2] + u[2]];
                let x1 = [p1[0] + u[3], p1[1] + u[4], p1[2] + u[5]];
                let (_, axes) =
                    super::local_axes::sap_frame_axes(x0, x1, 0.0).ok_or_else(|| {
                        FemError::DegenerateElement(format!("truss_corot {} 当前长度为零", self.id))
                    })?;
                Ok(axes)
            }
            2 => Ok([[n[0], n[1], 0.0], [-n[1], n[0], 0.0], [0.0, 0.0, 1.0]]),
            _ => {
                let u = [n[0], 0.0, 0.0];
                Ok([u, [0.0, 1.0, 0.0], [0.0, 0.0, n[0]]])
            }
        }
    }
}

impl Element for TrussCorotational {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.area)
            .usize(self.ndim)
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

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let (l0, l, n, _eps, force) = self.kinematics(ctx)?;
        let nc = self.ndim;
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

    /// 端力在**目标构形局部坐标系**下（`f_local = T·f_global`，`T` 的行是
    /// [`Self::deformed_axes`] 的前 `ndim` 行），`2·ndim` 元组顺序/符号与线性
    /// 桁架/`Frame3D` 一致。
    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        let nc = self.ndim;
        if f_global.len() != 2 * nc {
            return Err(FemError::Dimension(format!(
                "truss_corot {} 端力长度 {}，期望 {}",
                self.id,
                f_global.len(),
                2 * nc
            )));
        }
        let axes = self.deformed_axes(ctx)?;
        let mut out = vec![0.0f64; 2 * nc];
        for blk in 0..2 {
            for i in 0..nc {
                let mut s = 0.0;
                for j in 0..nc {
                    s += axes[i][j] * f_global[blk * nc + j];
                }
                out[blk * nc + i] = s;
            }
        }
        Ok(out)
    }

    fn local_end_axes(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        Ok(Some(self.deformed_axes(ctx)?))
    }

    /// 共旋桁架**没有自重一致荷载项**，`density > 0` 时显式拒绝：施工阶段
    /// `beginStage(g)` 会按密度调用本方法，静默返回零会悄悄丢掉整阶段自重。
    /// `density = 0` 时保持历史行为（零向量）。
    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        self.validate()?;
        if g != 0.0 && self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "共旋桁架单元不支持自重（density > 0）：共旋桁架的应变能只有轴向项，\
                 没有自重一致荷载。施工阶段里请改用线性 addTruss 承担重力，\
                 或把自重折算成节点力用 addLoad 施加（不要用密度静默代替）",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        if self.density > 0.0 {
            return Err(FemError::NotImplemented(
                "共旋桁架单元不支持集中质量（density > 0）：请用线性 addTruss 承担质量，\
                 或另加节点质量",
            ));
        }
        Ok(vec![0.0; ctx.dof_index.len()])
    }
}
