//! 轴向杆单元（1D / 2D / 3D 通用）。
//!
//! 线性弹性、仅承受轴力；2D/3D 情形按方向余弦投影到全局坐标系。
//! 后续 Phase 4 将在此基础上增加**共旋（co-rotational）几何非线性**分支。
//!
//! ## 空间维数 ≠ 模型 `ndf`
//!
//! 桁架每节点只有**平动**自由度，所以它使用的分量恒为 `comps = [0, 1, …, ndim−1]`
//! （`ndim ∈ {1,2,3}` 是**空间维数**），与模型的 `ndf`（每节点总自由度个数，如
//! 3D 框架为 6）是两个独立概念。内核装配层支持"不同单元使用不同自由度子集"：
//!
//! ```text
//!   Model::new(6) + Truss::new(…, ndim = 3)   // 6 自由度框架体系里加支撑
//!   → comps = [0,1,2]（平动 u/v/w），转角分量 3..5 与本单元无关
//! ```
//!
//! **不要**把模型 `ndf` 传给 `ndim`：`ndim = 6` 会让本单元把转角当成空间坐标
//! （旧版直接在 `tangent` 里越界 panic）。非法 `ndim`（0 或 >3）在
//! [`Truss::validate`] / `tangent` 处显式返回 `INVALID_MODEL`，不会 panic。
//!
//! ## 应该传哪个 `ndim`：`min(model.ndf, model.dim())`
//!
//! 建模层（wasm `addTruss` 等）应从**模型的几何空间维数**
//! [`crate::model::Model::dim`] 派生 `ndim`，而不是单独看 `ndf`：
//!
//! ```text
//!   ndim = min(model.ndf, model.dim())
//! ```
//!
//! * `ndf = 6, dim = 3` → `ndim = 3`（3D 框架里的支撑）；
//! * `ndf = 3, dim = 3` → `ndim = 3`（3D 桁架，旧 `Model::new(3)` 的默认）；
//! * `ndf = 3, dim = 2` → **`ndim = 2`**（2D 框架 `(u, v, θz)` 里的支撑：
//!   `comps = [0,1]`，**不碰 `θz`**）；
//! * `ndf = 6, dim = 2` → `ndim = 2`（2D 几何 + 3D 自由度体系）。
//!
//! ⚠️ **2D 框架 + 桁架支撑**是最常见的建模组合之一。若模型没有声明
//! `dim = 2`（例如旧的 `Model::new(3)`，`dim` 推导为 3），本单元会按 3D 取
//! `comps = [0,1,2]`，而分量 2 在 2D 框架模型里是 `θz`：
//!
//! * 自重会落到 `θz` 上（支反力变成力矩量纲）；
//! * 集中质量被摊到含 `θz` 的 3 个分量；
//! * `θz` 被标记为"已使用"而不再 `Unused`，纯桁架节点会 `SingularMatrix`。
//!
//! 因此 2D 框架模型请用 [`crate::model::Model::new_with_dim`]`(3, 2)`（wasm：
//! `newWithDim(3, 2)`）显式声明几何维数。详见 [`crate::model::Model`] 的维数文档。
//!
//! # 初始应变（预应力）
//!
//! [`Truss::with_initial_strain`] 给出**均匀初始（无应力）应变** `ε0`（无量纲）。
//! 它走"约束应变"机制（与温度同一数学形式，但**不经过线膨胀系数**）：
//!
//! ```text
//!   f_eq = ∫ Bᵀ·D·ε0 dV = EA·ε0·[−c; +c]      （c = 杆轴方向余弦）
//!   f_int = K·u − f_eq
//!   N = EA·(ε_mech − ε0),   ε_mech = (u₂−u₁)·c/L
//! ```
//!
//! 符号约定：`ε0 < 0` = **预张**（无应力长度 `L(1+ε0)` 比几何长度短，杆件受拉，
//! `N > 0`）；`ε0 > 0` = **预压**（`N < 0`）。两端固定、`u = 0` 时的轴力为
//! `N = −EA·ε0`（故 `ε0 = −0.001` ⇒ `N = +EA·0.001`，受拉）。
//!
//! 与温度**可共存**：`ε_eff = α·Δt + ε0`，等效节点荷载线性相加；两者物理来源
//! 与参数（`α` 及 1/K 量纲 vs 无量纲 `ε0`）不同，模型上可区分。
//! 只支持**沿杆长常数**的初始应变；沿截面的梯度属于曲率，由框架单元处理。
//! 已知局限：本单元**不**模拟锚固滑移、无粘结、索自重垂度；需要"只受拉"的
//! 索请用 [`crate::element::cable::Cable`]。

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
    /// 每节点使用的全局自由度分量：`[0]`（1D）、`[0,1]`（2D）、`[0,1,2]`（3D）。
    ///
    /// 由构造器按**空间维数**生成，恒为 `0..ndim`；请勿修改。
    pub comps: Vec<usize>,
    /// 材料密度（kg/m³），>0 时参与自重与质量计算
    pub density: f64,
    /// **均匀初始（无应力）应变** `ε0`（无量纲），即预应力；缺省 `0`。
    ///
    /// `ε0` 是**无应力应变**：若杆件不受约束，其长度会变成 `L·(1+ε0)`。
    /// 受约束时产生轴力 `N = EA·(ε_mech − ε0)`（拉正），其中
    /// `ε_mech = (u₂−u₁)·c/L` 是当前构形的机械（总）应变。于是
    ///
    /// * `ε0 < 0` ⇒ **预张**（无应力长度比几何长度短，杆件被拉紧）；
    /// * `ε0 > 0` ⇒ **预压**（无应力长度更长，杆件被顶紧）。
    ///
    /// 与温度应变的区别：温度应变是 `α·Δt`，要乘材料线膨胀系数（1/K）；
    /// 本字段直接就是应变（无量纲），**不经过 α**，因此可以单独做预应力工况，
    /// 也可以与温度共存（两者等效荷载相加，`ε_total = α·Δt + ε0`）。
    /// 只支持**沿杆长常数**的均匀初始应变（梯度是曲率，另属弯曲单元）。
    pub eps0: f64,
}

impl Truss {
    /// 新建轴向杆。
    ///
    /// # 参数
    ///
    /// * `id` / `nodes` —— 单元编号与两个节点号；
    /// * `e` —— 弹性模量（Pa）；
    /// * `a` —— 截面面积（m²）；
    /// * `ndim` —— **空间维数**，只能取 `1` / `2` / `3`；**不是模型的 `ndf`**。
    ///   它决定几何计算用几个坐标分量（`x` / `x,y` / `x,y,z`），也决定本单元使用
    ///   每节点前 `ndim` 个**平动**全局自由度分量 `comps = 0..ndim`。
    ///
    /// # 在 `ndf > 3` 的模型里怎么用
    ///
    /// 传 `ndim = 3` 即可。例如 6 自由度（frame3d 体系：`u,v,w,θx,θy,θz`）模型：
    ///
    /// ```
    /// # use fem_core::element::truss::Truss;
    /// # use fem_core::model::Model;
    /// let mut m = Model::new(6);
    /// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    /// m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    /// // 桁架只取平动分量 [0,1,2]；转角 3..5 留给相邻框架单元
    /// m.add_element(Box::new(Truss::new(1, [1, 2], 2.1e11, 1e-4, 3)))
    ///     .unwrap();
    /// ```
    ///
    /// # 在 2D 框架模型里怎么用（`ndf = 3, dim = 2`）
    ///
    /// 2D 框架 `(u, v, θz)` 的分量 2 是**转角**，桁架必须传 `ndim = 2`
    /// （`comps = [0,1]`），否则自重会落到 `θz`、`θz` 被标"已使用"导致
    /// `SingularMatrix`。模型几何维数由 [`crate::model::Model::dim`] 给出，
    /// 建模层应传 `ndim = min(model.ndf, model.dim())`：
    ///
    /// ```
    /// # use fem_core::element::truss::Truss;
    /// # use fem_core::model::Model;
    /// let mut m = Model::new_with_dim(3, 2).unwrap(); // 2D 几何 + 3 自由度/节点
    /// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    /// m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    /// let ndim = m.ndf.min(m.dim()); // = 2：不碰 θz（分量 2）
    /// m.add_element(Box::new(Truss::new(1, [1, 2], 2.1e11, 1e-4, ndim)))
    ///     .unwrap();
    /// ```
    ///
    /// 装配层按 [`Element::dofs`] 生成该单元的 `2·ndim` 个自由度，与模型 `ndf`
    /// 无关：`ndf = 6` 时每节点只用 3 个平动（其余分量在纯桁架节点上是 `Unused`，
    /// 自动从方程组剔除；若相邻框架单元使用它们则不剔除）。因此桁架不会给转角
    /// 自由度贡献刚度，也不会产生轴力以外的端弯矩。
    ///
    /// # 非法输入
    ///
    /// `ndim = 0` 或 `ndim > 3` 时构造器**不立即报错**（与其它单元构造器一致，
    /// 便于批量建模时先建后校），而是在 [`Truss::validate`] 以及
    /// [`Element::tangent`] / [`Element::geometric_stiffness`] /
    /// [`Element::self_weight`] / [`Element::lumped_mass`] 里返回
    /// `INVALID_MODEL`，**不会 panic**。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, ndim: usize) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            comps: (0..ndim).collect(),
            density: 0.0,
            eps0: 0.0,
        }
    }

    /// 校验 `ndim`（由 `comps.len()` 体现）：必须在 `1..=3`，且 `comps == 0..len`。
    ///
    /// 在 [`Element::tangent`] 等入口自动调用；建模层（如 wasm 的 `addTruss`）
    /// 也可以提前调用，获得"添加时就报错"的早失败。
    ///
    /// 返回 [`FemError::Invalid`]（错误码 `INVALID_MODEL`），消息里给出正确用法。
    pub fn validate(&self) -> Result<()> {
        super::validate_positive("truss", self.id, "E", self.e)?;
        super::validate_positive("truss", self.id, "A", self.a)?;
        let ndim = self.comps.len();
        if !(1..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "truss {} 的空间维数 ndim 必须为 1/2/3，实际为 {ndim}。\
                 注意 ndim 是空间维数、不是模型 ndf：在 ndf>3 的模型里建桁架请传 \
                 ndim=3（只取每节点前 3 个平动分量 0..2），不要把模型 ndf 传进来",
                self.id
            )));
        }
        for (i, &c) in self.comps.iter().enumerate() {
            if c != i {
                return Err(FemError::Invalid(format!(
                    "truss {} 的自由度分量必须为 0..{ndim}（平动 u/v/w）且升序，\
                     实际为 {:?}；请用 Truss::new 按空间维数构造",
                    self.id, self.comps
                )));
            }
        }
        Ok(())
    }

    /// 设置材料密度。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置**均匀初始（无应力）应变** `ε0`（无量纲），即预应力。
    ///
    /// `ε0 < 0` = **预张**（无应力长度 `L(1+ε0)` 比几何长度短，杆件受拉）；
    /// `ε0 > 0` = **预压**。完整语义、与温度的区别见字段 [`Truss::eps0`] 的文档。
    ///
    /// 数值上等价于"均匀升温 `Δt` 且 `α·Δt = ε0`"，但**不经过线膨胀系数**，
    /// 因此与温度工况可区分、可叠加。非法（非有限）值在 [`Element::tangent`] /
    /// [`Element::equivalent_nodal_loads`] 处返回 `INVALID_MODEL`，不静默忽略。
    ///
    /// ```
    /// # use fem_core::element::truss::Truss;
    /// # use fem_core::model::Model;
    /// let mut m = Model::new(2);
    /// m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    /// m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    /// // 预张：无应力长度比几何长度短 0.1%
    /// m.add_element(Box::new(Truss::new(1, [1, 2], 2.1e11, 1e-3, 2).with_initial_strain(-1e-3)))
    ///     .unwrap();
    /// ```
    pub fn with_initial_strain(mut self, eps0: f64) -> Self {
        self.eps0 = eps0;
        self
    }

    /// 初始应变是否**生效**（`ε0 != 0`）；`false` 时整条预应力分支被跳过，
    /// 保证与改造前**逐位一致**。
    pub fn initial_strain_active(&self) -> bool {
        self.eps0 != 0.0
    }

    /// 校验初始应变是有限值。
    fn check_initial_strain(&self) -> Result<()> {
        if !self.eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "truss {} 的初始应变 eps0 必须是有限值，实际 {}",
                self.id, self.eps0
            )));
        }
        Ok(())
    }

    /// 初始应变产生的**局部等效节点荷载**（全局分量，长度 `2·ndim`）。
    ///
    /// 由 `f_eq = ∫BᵀDε0 dV`：`B = [−1/L, +1/L]`（轴向），故
    /// `f_eq = EA·ε0·[−c; +c]`（沿杆轴方向余弦 `c`）。
    /// 未生效时返回全零，且**不执行任何浮点运算**。
    fn local_initial_strain_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let nc = self.comps.len();
        let mut f = vec![0.0; 2 * nc];
        if !self.initial_strain_active() {
            return Ok(f);
        }
        self.check_initial_strain()?;
        self.validate()?;
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let mut dx = [0.0f64; 3];
        for i in 0..nc {
            dx[i] = p2[i] - p1[i];
        }
        let l: f64 = (0..nc).map(|i| dx[i] * dx[i]).sum::<f64>().sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "truss {} has zero length",
                self.id
            )));
        }
        let n0 = self.e * self.a * self.eps0;
        for i in 0..nc {
            let c = dx[i] / l;
            f[i] = -n0 * c;
            f[nc + i] = n0 * c;
        }
        Ok(f)
    }
}

impl Element for Truss {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.a)
            .finish()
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

    fn validate_model(&self, _model: &crate::model::Model) -> Result<()> {
        super::validate_positive("truss", self.id, "E", self.e)?;
        super::validate_positive("truss", self.id, "A", self.a)
    }

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    fn staged_is_nonlinear(&self) -> bool {
        false
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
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
        // 轴力 N = EA·(ε_mech − ε0)，ε_mech = elong/L（本单元小应变线性）
        let mut f_ax = k_ax * elong;
        if self.initial_strain_active() {
            self.check_initial_strain()?;
            f_ax -= self.e * self.a * self.eps0;
        }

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

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 初始应变 = 约束应变：等效节点荷载进入 RHS，由 `f_int = K·u − f_eq`
        // 在受约束时产生预应力内力。未生效时**不执行任何浮点运算**。
        self.local_initial_strain_load(ctx)
    }

    fn set_initial_strain(&mut self, eps0: f64) -> Result<()> {
        if !eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "truss {} 的初始应变 eps0 必须是有限值，实际 {eps0}",
                self.id
            )));
        }
        self.eps0 = eps0;
        Ok(())
    }

    /// 清除桁架的全部荷载状态（均匀初始应变 `eps0`）。
    fn clear_loads(&mut self) -> Result<()> {
        self.eps0 = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        // 轴力 N = E·A·(ε − ε0)（拉正）；K_g = (N/L)·(I − n⊗n) 作用在两个节点上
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
        let mut force = self.e * self.a * eps;
        if self.initial_strain_active() {
            // 屈曲分析用的轴力必须含预应力（否则预张杆的几何刚度会少一项）
            self.check_initial_strain()?;
            force -= self.e * self.a * self.eps0;
        }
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
        self.validate()?;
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
        self.validate()?;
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
        // comps 恒为平动分量 0..2（validate 已保证），质量平均分到两节点各平动自由度
        for i in 0..nc {
            m[i] += half;
            m[nc + i] += half;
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

    /// 非法空间维数（0 / >3）→ 显式 INVALID_MODEL，而不是越界 panic。
    #[test]
    fn invalid_spatial_dim_is_an_explicit_error() {
        for ndim in [0usize, 4, 6] {
            let t = Truss::new(1, [1, 2], 200e9, 0.01, ndim);
            match t.validate() {
                Err(FemError::Invalid(msg)) => {
                    assert!(msg.contains("ndim"), "错误消息应说明 ndim 语义：{msg}");
                    assert_eq!(FemError::Invalid(msg).code(), "INVALID_MODEL");
                }
                other => panic!("ndim={ndim} 应返回 INVALID_MODEL，实际 {other:?}"),
            }

            // tangent 也必须先校验（旧版在这里 dx[3] 越界 panic）
            let coords: &'static [[f64; 3]] =
                Box::leak(Box::new([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]));
            let u: &'static [f64] = Box::leak(Box::new(vec![0.0; 2 * ndim.max(1)]));
            let dofs: &'static [usize] =
                Box::leak(Box::new((0..2 * ndim.max(1)).collect::<Vec<usize>>()));
            let ctx = ElemCtx {
                coords,
                u,
                dof_index: dofs,
            };
            assert!(matches!(t.tangent(&ctx), Err(FemError::Invalid(_))));
        }
    }

    /// 6 自由度模型的平动分量只有 0..2；ndim=3 的桁架不碰转角分量。
    #[test]
    fn ndim3_uses_only_translations_in_6dof_model() {
        let t = Truss::new(1, [1, 2], 200e9, 0.01, 3);
        assert_eq!(t.comps(), &[0, 1, 2]);
        assert!(t.validate().is_ok());
    }

    /// 初始应变（预应力）的等效节点荷载与内力的符号：
    /// `ε0 < 0`（预张）⇒ 节点1 受 +x（拉向节点2）、节点2 受 −x，轴力 N = −EA·ε0 > 0。
    #[test]
    fn initial_strain_load_and_force_signs() {
        let ea = 200e9 * 0.01;
        let eps0 = -1e-3;
        let t = Truss::new(1, [1, 2], 200e9, 0.01, 1).with_initial_strain(eps0);
        let ctx = ctx_with_u(vec![0.0, 0.0]);
        let f_eq = t.equivalent_nodal_loads(&ctx).unwrap();
        // f_eq = EA·ε0·[−1, +1]：ε0<0 ⇒ f_eq[0] > 0（节点1 被拉向 +x）
        assert!((f_eq[0] - (-ea * eps0)).abs() / (ea * -eps0) < 1e-15);
        assert!((f_eq[1] - (ea * eps0)).abs() / (ea * -eps0) < 1e-15);
        // 两端固定（u = 0）：f_int = −f_eq ⇒ N = +EA·0.001（拉）
        let (_, f_int) = t.tangent(&ctx).unwrap();
        let n = -f_int[0]; // f_int[0] = −N（节点1、c=+1）
        assert!((n - (-ea * eps0)).abs() / (ea * -eps0) < 1e-15);
        assert!((f_int[0] + f_int[1]).abs() < 1e-9 * ea);
    }

    /// 零初始应变逐位不变（`with_initial_strain(0.0)` 与不调用等价）。
    #[test]
    fn zero_initial_strain_is_bit_identical() {
        let a = Truss::new(1, [1, 2], 200e9, 0.01, 1);
        let b = Truss::new(1, [1, 2], 200e9, 0.01, 1).with_initial_strain(0.0);
        let ctx = ctx_with_u(vec![0.3, -0.7]);
        let (ka, fa) = a.tangent(&ctx).unwrap();
        let (kb, fb) = b.tangent(&ctx).unwrap();
        assert_eq!(
            ka.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            kb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            fa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let ea: Vec<u64> = a
            .equivalent_nodal_loads(&ctx)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let eb: Vec<u64> = b
            .equivalent_nodal_loads(&ctx)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(ea, eb);
    }

    /// 非有限初始应变显式报 INVALID_MODEL，不静默接受。
    #[test]
    fn non_finite_initial_strain_is_an_explicit_error() {
        let mut t = Truss::new(1, [1, 2], 200e9, 0.01, 1);
        assert!(matches!(
            t.set_initial_strain(f64::NAN),
            Err(FemError::Invalid(_))
        ));
        let bad = Truss::new(1, [1, 2], 200e9, 0.01, 1).with_initial_strain(f64::INFINITY);
        let ctx = ctx_with_u(vec![0.0, 0.0]);
        assert!(matches!(bad.tangent(&ctx), Err(FemError::Invalid(_))));
        assert!(matches!(
            bad.equivalent_nodal_loads(&ctx),
            Err(FemError::Invalid(_))
        ));
    }
}
