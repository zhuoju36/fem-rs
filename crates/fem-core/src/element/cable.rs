//! **只受拉索单元**（几何非线性 + 初始应变/预应力）。
//!
//! `Cable` 是"只能拉、不能压"的轴向构件：轴力 `N > 0` 时提供正常刚度，
//! `N ≤ 0` 时**松弛**——不产生任何轴力（也不会产生压力），只保留一个极小的
//! 正则刚度避免整体方程奇异。索单元同时带**均匀初始（无应力）应变** `ε0`
//! （预应力），因此可直接模拟张拉索/预应力索。
//!
//! 为什么**新建** `Cable` 而不是给 [`crate::element::truss::Truss`] 加
//! `tension_only` 标志（设计决策）：
//!
//! * `Truss` 是**线性**单元（常量 `K`、`f_int = K·u − f_eq`），而索的物理
//!   本质是**几何非线性**（大位移下索形改变、张力刚化）；把只拉语义塞进
//!   `Truss` 会让同一类型的 `tangent` 同时承担"线性/非线性 + 单/双向"四种
//!   语义，状态分支爆炸；
//! * `Truss` 的既有结果要求**逐位不变**（`tests/truss_*` 有 `to_bits` 与解析
//!   对拍）；新增字段/分支即使 `eps0 = 0` 也增加回归风险；
//! * 索需要**独立的状态查询**（`axial_state`、`axial_force`）与**非线性装配
//!   专用入口**（`nonlinear_equivalent_nodal_loads`，见下），这些都是索特有的；
//! * 用户显式选择 `Cable` 比给桁架传一个容易忘记的 `tension_only: true`
//!   更不容易静默算错（用错单元会得到明确的"索"语义，而不是一个隐藏开关）。
//!
//! # 1. 运动学与本构（共旋/工程应变）
//!
//! ```text
//!   L₀ = |x₂ − x₁|                        参考长度（初始坐标）
//!   d  = (x₂ + u₂) − (x₁ + u₁),  l = |d|,  n = d/l
//!   ε  = (l − L₀)/L₀                      工程应变（大位移、小应变）
//!   εm = ε − ε₀                           机械应变
//!   N  = EA·εm  若 εm > 0（张紧）;  N = 0 若 εm ≤ 0（松弛）
//!   f_int = N·[−n; n]
//! ```
//!
//! 初始应变 `ε0` 的符号与 `Truss` 一致：**`ε0 < 0` = 预张**（无应力长度
//! `L₀(1+ε0)` 比几何长度短，索被拉紧，`N > 0`）；`ε0 > 0` = 预压（对索通常
//! 没有意义，会立即松弛）。`ε0` 是**无应力应变**，与温度应变 `α·Δt` 力学
//! 等价但**不经过线膨胀系数**（无量纲、`α` 可为 0），因此预应力工况与温度
//! 工况可区分；本单元不提供温度入口。
//!
//! 张紧时的**一致切线**（`N = EA·(l−L₀(1+ε0))/L₀`）：
//!
//! ```text
//!   K = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)
//! ```
//!
//! 第一项是材料刚度（轴向），第二项是**几何刚度**：`N > 0` 时横向变刚
//! （索的张力刚化），这正是 `tests/cable_analytic.rs` 里大位移对拍的非线性来源。
//!
//! # 2. 松弛状态与"主动集"（收敛方案与理由）
//!
//! 索的受力是**分段线性**的凸本构（`N = EA⟨εm⟩₊`），应变能
//! `U = ½·EA·L₀·⟨εm⟩₊²` 是 `u` 的**凸函数**（`l(u)` 凸、平方保凸），
//! 因此总势能（凸 + 线性外荷载）有唯一极小点。Newton 每步按**当前位移**重算
//! 状态（张紧/松弛），等价于对凸问题做**主动集迭代**：
//!
//! * 张紧：`K = K_taut`（上式）、`f_int = N[−n; n]`；
//! * 松弛：`f_int = 0`（**绝不产生压力**），切线用
//!   `K = (EA/L₀)·n⊗n + k_reg·(I − n⊗n)`：
//!   - 轴向保留材料刚度 `EA/L₀` 作为**弹性预测器**——它只影响 Newton 的
//!     迭代方向、不影响残差/平衡（残差里松弛索的力恒为 0）；没有它时，
//!     一根从零应力开始张紧的索第一步会按 `k_reg` 走一个巨大位移，共旋几何
//!     刚度又把后续步长压到 `~L₀` 量级，迭代数会爆掉；
//!   - 横向用**小残差刚度** `k_reg = ratio·EA/L₀`（缺省 `ratio = 1e-6`）。
//!     横向几何刚度在 `N = 0` 时为零，若不加 `k_reg`，只靠一根松弛索连接的
//!     自由节点在横向是**浮空**的（`SingularMatrix`）。`k_reg` 只影响线性
//!     方程的可解性，**不进入残差**，所以松弛索的轴力仍精确为 0。
//!
//! 为什么不在求解器里做"把松弛索从系统剔除"的显式主动集：剔除会让只靠索
//! 支撑的自由度瞬间没有刚度，必须另做自由度筛选/重新编号，改动面大且会
//! 影响所有分析入口；而上面的正则化 + 每迭代重算状态在数学上就是主动集
//! 迭代的等价形式（残差精确、切线正定），且完全复用现有 Newton 框架。
//!
//! ## 非线性 vs 线性装配（为什么有 `nonlinear_equivalent_nodal_loads`）
//!
//! 索的初应变是**内力**而不是常数外荷载：索一旦松弛，预应力就消失。因此
//! 非线性装配不能把 `f_eq` 当常数放进 RHS（否则松弛后仍"记住"预应力）。
//! `Cable` 的实现是：
//!
//! * [`Element::tangent`] 直接返回**真实内力**（张紧含预应力、松弛为 0）；
//! * [`Element::nonlinear_equivalent_nodal_loads`] 返回**零**；
//! * [`Element::equivalent_nodal_loads`] 仍返回线性化的 `f_eq = EA·ε0·[−c; c]`，
//!   供 `solve_linear` 使用。
//!
//! 于是：
//!
//! * **非线性分析**（`solve_static_nonlinear*`）：初应变经内力进入残差，松弛
//!   时自然消失，正确；
//! * **线性分析**（`solve_linear`）：索按 `u = 0` 的状态**线性化**为预应力
//!   桁架（含 `N₀/L` 几何刚度），**不追踪松弛**。若线性解中索进入受压，
//!   结果无效——请改用非线性分析。这是**已知局限**，不是静默近似。
//!
//! # 3. 已知局限
//!
//! * **无索自重垂度**：本单元没有分布荷载（只有把重量集中到节点的
//!   [`Element::self_weight`]），单根索无法形成真正的悬链线；要近似垂度请
//!   把索离散成多个单元并做几何非线性分析（收敛证据见 `tests/cable_analytic.rs`）。
//! * **无锚固滑移、无粘结/无粘结差异、无摩擦损失、无锚具变形**：初应变是
//!   沿杆长常数、一次给定的；
//! * **只支持均匀初应变**（沿杆长常数）；分段常数请拆成多个索单元；
//! * **工程应变本构**（`ε = (l−L₀)/L₀`），适用于小应变、大位移；不适用于
//!   橡胶类超大应变；
//! * 线性屈曲的 `K_g` 只按当前轴力（拉为正、压取 0）给出，不做索的松弛
//!   重分布；
//! * 索的**线性**分析不追踪松弛（见上）。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 索的当前受力状态（诊断用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CableState {
    /// 张紧：`εm > 0`，`N = EA·εm > 0`。
    Taut,
    /// 松弛：`εm ≤ 0`，`N = 0`（绝不产生压力）。
    Slack,
}

/// 只受拉索单元（几何非线性，含均匀初始应变/预应力）。
#[derive(Debug, Clone)]
pub struct Cable {
    /// 单元编号。
    pub id: u32,
    nodes: Vec<u32>,
    /// 弹性模量（Pa）。
    pub e: f64,
    /// 截面面积（m²）。
    pub a: f64,
    /// **均匀初始（无应力）应变** `ε0`（无量纲）；缺省 `0`。
    ///
    /// `ε0 < 0` = **预张**（无应力长度更短，索被拉紧，`N > 0`）；
    /// `ε0 > 0` = 预压（索会立即松弛）。符号与
    /// [`crate::element::truss::Truss::eps0`] 一致。
    pub eps0: f64,
    /// 材料密度（kg/m³）；`>0` 时参与自重与集中质量。
    pub density: f64,
    /// 松弛时的**横向**正则刚度比 `k_reg/(EA/L₀)`，缺省 `1e-6`。
    ///
    /// 只用于避免"松弛索横向浮空"导致的奇异矩阵；不进入残差，因此不影响
    /// 松弛索的轴力（恒为 0）。取值必须 `0 ≤ ratio < 1`。
    residual_stiffness_ratio: f64,
    /// 每节点使用的全局自由度分量，恒为 `0..ndim`（平方维数 `1/2/3`）。
    comps: Vec<usize>,
}

impl Cable {
    /// 新建只受拉索单元。
    ///
    /// * `id` / `nodes` —— 单元编号与两个节点号；
    /// * `e` / `a` —— 弹性模量（Pa）与截面面积（m²）；
    /// * `ndim` —— **空间维数**（`1`/`2`/`3`），**不是**模型的 `ndf`；
    ///   它决定方向余弦用几个坐标分量，也决定每节点使用前 `ndim` 个平动
    ///   分量（`comps = 0..ndim`）。
    ///
    /// 缺省 `ε0 = 0`、`density = 0`、`residual_stiffness_ratio = 1e-6`。
    /// 与其它单元一致，构造器不校验参数；非法 `ndim` / 非有限参数在
    /// [`Cable::validate`] 与各装配入口返回 `INVALID_MODEL`（不 panic）。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, ndim: usize) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            eps0: 0.0,
            density: 0.0,
            residual_stiffness_ratio: 1e-6,
            comps: (0..ndim).collect(),
        }
    }

    /// 设置**均匀初始（无应力）应变** `ε0`（无量纲），即预应力。
    ///
    /// `ε0 < 0` = 预张（索受拉）；完整语义见 [`Cable::eps0`] 与模块文档。
    pub fn with_initial_strain(mut self, eps0: f64) -> Self {
        self.eps0 = eps0;
        self
    }

    /// 设置材料密度（kg/m³），参与自重与集中质量。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置松弛状态的横向正则刚度比 `k_reg/(EA/L₀)`（缺省 `1e-6`）。
    ///
    /// 只用于避免奇异矩阵；`0` 合法（完全无正则，只靠其它单元提供刚度）。
    /// 非有限或 `≥1` 在 [`Cable::validate`] / 装配入口显式报 `INVALID_MODEL`。
    pub fn with_residual_stiffness_ratio(mut self, ratio: f64) -> Self {
        self.residual_stiffness_ratio = ratio;
        self
    }

    /// 空间维数（`1/2/3`）。
    pub fn ndim(&self) -> usize {
        self.comps.len()
    }

    /// 正则刚度比。
    pub fn residual_stiffness_ratio(&self) -> f64 {
        self.residual_stiffness_ratio
    }

    /// 初始应变是否生效（`ε0 != 0`）。
    pub fn initial_strain_active(&self) -> bool {
        self.eps0 != 0.0
    }

    /// 校验空间维数与全部数值参数。
    ///
    /// * `ndim` 必须为 `1/2/3`，且 `comps == 0..ndim`；
    /// * `e`、`a` 必须为**正的有限值**；`eps0` 有限；`ratio ∈ [0, 1)`；
    /// * `density` 非负有限。
    ///
    /// 返回 [`FemError::Invalid`]（`INVALID_MODEL`），消息说明原因。
    pub fn validate(&self) -> Result<()> {
        let ndim = self.comps.len();
        if !(1..=3).contains(&ndim) {
            return Err(FemError::Invalid(format!(
                "cable {} 的空间维数 ndim 必须为 1/2/3，实际为 {ndim}。\
                 注意 ndim 是空间维数、不是模型 ndf：在 ndf>3 的模型里建索请传 \
                 ndim=3（只取每节点前 3 个平动分量 0..2），不要把模型 ndf 传进来",
                self.id
            )));
        }
        for (i, &c) in self.comps.iter().enumerate() {
            if c != i {
                return Err(FemError::Invalid(format!(
                    "cable {} 的自由度分量必须为 0..{ndim}（平动 u/v/w）且升序，\
                     实际为 {:?}；请用 Cable::new 按空间维数构造",
                    self.id, self.comps
                )));
            }
        }
        if !self.e.is_finite() || self.e <= 0.0 {
            return Err(FemError::Invalid(format!(
                "cable {} 的弹性模量 E 必须是正的有限值，实际 {}",
                self.id, self.e
            )));
        }
        if !self.a.is_finite() || self.a <= 0.0 {
            return Err(FemError::Invalid(format!(
                "cable {} 的截面面积 A 必须是正的有限值，实际 {}",
                self.id, self.a
            )));
        }
        if !self.eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "cable {} 的初始应变 eps0 必须是有限值，实际 {}",
                self.id, self.eps0
            )));
        }
        if !self.residual_stiffness_ratio.is_finite()
            || self.residual_stiffness_ratio < 0.0
            || self.residual_stiffness_ratio >= 1.0
        {
            return Err(FemError::Invalid(format!(
                "cable {} 的残差刚度比必须满足 0 ≤ ratio < 1，实际 {}",
                self.id, self.residual_stiffness_ratio
            )));
        }
        if !self.density.is_finite() || self.density < 0.0 {
            return Err(FemError::Invalid(format!(
                "cable {} 的密度必须是非负有限值，实际 {}",
                self.id, self.density
            )));
        }
        Ok(())
    }

    /// 当前构形的参考长度、当前长度与单位方向向量 `n`。
    fn geometry(&self, ctx: &ElemCtx) -> Result<(f64, f64, Vec<f64>)> {
        let nc = self.comps.len();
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
                "cable {} 长度为零（参考长度 {l0}，当前长度 {l}）",
                self.id
            )));
        }
        let n: Vec<f64> = d.iter().map(|v| v / l).collect();
        Ok((l0, l, n))
    }

    /// 当前状态的运动学量：
    /// `(L₀, l, n, εm, N, 状态)`。
    fn kinematics(&self, ctx: &ElemCtx) -> Result<(f64, f64, Vec<f64>, f64, f64, CableState)> {
        self.validate()?;
        let (l0, l, n) = self.geometry(ctx)?;
        let eps = (l - l0) / l0;
        let eps_m = eps - self.eps0;
        let (force, state) = if eps_m > 0.0 {
            (self.e * self.a * eps_m, CableState::Taut)
        } else {
            (0.0, CableState::Slack)
        };
        Ok((l0, l, n, eps_m, force, state))
    }

    /// 当前轴力 `N`（拉正；松弛时精确为 `0`）。
    pub fn axial_force(&self, ctx: &ElemCtx) -> Result<f64> {
        Ok(self.kinematics(ctx)?.4)
    }

    /// 当前状态（张紧/松弛）。
    pub fn axial_state(&self, ctx: &ElemCtx) -> Result<CableState> {
        Ok(self.kinematics(ctx)?.5)
    }

    /// 当前**应变能** `U = ½·EA·L₀·⟨εm⟩₊²`（松弛时为 0）。
    ///
    /// 供能量单调性检查与后处理使用。
    pub fn strain_energy(&self, ctx: &ElemCtx) -> Result<f64> {
        let (l0, _l, _n, eps_m, force, _state) = self.kinematics(ctx)?;
        if eps_m > 0.0 {
            Ok(0.5 * force * eps_m * l0)
        } else {
            Ok(0.0)
        }
    }

    /// 初始应变的**线性化等效节点荷载**（全局分量，长度 `2·ndim`）。
    ///
    /// `f_eq = EA·ε0·[−c; +c]`（`c` 为**参考构形**的方向余弦），与
    /// [`crate::element::truss::Truss`] 同口径，供 `solve_linear` 使用。
    /// 非线性装配**不**使用它（见 [`Element::nonlinear_equivalent_nodal_loads`]）。
    fn local_initial_strain_load(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let nc = self.comps.len();
        let mut f = vec![0.0; 2 * nc];
        if !self.initial_strain_active() {
            return Ok(f);
        }
        self.validate()?;
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let mut d0 = vec![0.0f64; nc];
        for i in 0..nc {
            d0[i] = p1[i] - p0[i];
        }
        let l0 = d0.iter().map(|v| v * v).sum::<f64>().sqrt();
        if l0 < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "cable {} 长度为零",
                self.id
            )));
        }
        let n0 = self.e * self.a * self.eps0;
        for i in 0..nc {
            let c = d0[i] / l0;
            f[i] = -n0 * c;
            f[nc + i] = n0 * c;
        }
        Ok(f)
    }
}

impl Element for Cable {
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.a)
            .f64(self.eps0)
            .f64(self.residual_stiffness_ratio)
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

    /// 支持施工阶段（单元出生 / 安装构形）语义，见
    /// [`Element::staged_supported`](crate::element::Element::staged_supported)。
    fn staged_supported(&self) -> bool {
        true
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let (l0, l, n, _eps_m, force, state) = self.kinematics(ctx)?;
        let nc = self.comps.len();
        let n_dof = 2 * nc;
        let k_ax = self.e * self.a / l0;
        let mut k = vec![0.0f64; n_dof * n_dof];
        let mut f = vec![0.0f64; n_dof];

        match state {
            CableState::Taut => {
                // K = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)
                let geo = force / l;
                for i in 0..nc {
                    for j in 0..nc {
                        let nn = n[i] * n[j];
                        let ident = if i == j { 1.0 } else { 0.0 };
                        let a = k_ax * nn + geo * (ident - nn);
                        k[i * n_dof + j] += a;
                        k[i * n_dof + nc + j] -= a;
                        k[(nc + i) * n_dof + j] -= a;
                        k[(nc + i) * n_dof + nc + j] += a;
                    }
                }
                // 真实内力 f = N·[−n; n]
                for i in 0..nc {
                    f[i] = -force * n[i];
                    f[nc + i] = force * n[i];
                }
            }
            CableState::Slack => {
                // 力恒为 0；切线 = 轴向弹性预测器 + 横向小残差刚度。
                let k_reg = self.residual_stiffness_ratio * k_ax;
                for i in 0..nc {
                    for j in 0..nc {
                        let nn = n[i] * n[j];
                        let ident = if i == j { 1.0 } else { 0.0 };
                        let a = k_ax * nn + k_reg * (ident - nn);
                        k[i * n_dof + j] += a;
                        k[i * n_dof + nc + j] -= a;
                        k[(nc + i) * n_dof + j] -= a;
                        k[(nc + i) * n_dof + nc + j] += a;
                    }
                }
            }
        }
        Ok((k, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 线性装配用：初应变作为常数等效节点荷载；非线性装配走
        // `nonlinear_equivalent_nodal_loads`（返回 0，初应变进内力）。
        self.local_initial_strain_load(ctx)
    }

    fn nonlinear_equivalent_nodal_loads(&self, _ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 索的初应变是**内力**：松弛时它必须消失，不能作为常数外荷载留在
        // RHS（否则 Newton 残差的 λ 路径会记住已经不存在的预应力）。
        Ok(vec![0.0; 2 * self.comps.len()])
    }

    fn set_initial_strain(&mut self, eps0: f64) -> Result<()> {
        if !eps0.is_finite() {
            return Err(FemError::Invalid(format!(
                "cable {} 的初始应变 eps0 必须是有限值，实际 {eps0}",
                self.id
            )));
        }
        self.eps0 = eps0;
        Ok(())
    }

    /// 清除索的全部荷载状态（均匀初始应变 `eps0`）。
    fn clear_loads(&mut self) -> Result<()> {
        self.eps0 = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 线性特征值屈曲用：几何刚度 (N/l)(I − n⊗n)。索只能受拉，
        // 受压（松弛）时 N 取 0 —— 不提供"压杆"的几何软化。
        self.validate()?;
        let (_l0, l, n, _eps_m, force, _state) = self.kinematics(ctx)?;
        let nc = self.comps.len();
        let n_dof = 2 * nc;
        let geo = force.max(0.0) / l;
        let mut kg = vec![0.0f64; n_dof * n_dof];
        for i in 0..nc {
            for j in 0..nc {
                let nn = n[i] * n[j];
                let ident = if i == j { 1.0 } else { 0.0 };
                let v = geo * (ident - nn);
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
        // 2D → 沿全局 −y；3D → 沿全局 −z（与 Truss 同口径）
        let dir_comp = if nc == 2 { 1 } else { 2 };
        if let Some(p) = self.comps.iter().position(|&c| c == dir_comp) {
            f[p] -= half;
            f[nc + p] -= half;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let nc = self.comps.len();
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let mut dx = [0.0f64; 3];
        for i in 0..nc {
            dx[i] = p2[i] - p1[i];
        }
        let l: f64 = (0..nc).map(|i| dx[i] * dx[i]).sum::<f64>().sqrt();
        let half = 0.5 * self.density * self.a * l;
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

    fn ctx<'a>(coords: &'a [[f64; 3]; 2], u: &'a [f64]) -> ElemCtx<'a> {
        ElemCtx {
            coords,
            u,
            dof_index: &[0, 1, 2, 3],
        }
    }

    /// 无初应变：受拉时与线性桁架（小位移）一致；受压时力为 0。
    #[test]
    fn tension_only_force_switch() {
        let coords = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let c = Cable::new(1, [1, 2], 200e9, 1e-4, 2);
        let (_, f_t) = c.tangent(&ctx(&coords, &[0.0, 0.0, 0.01, 0.0])).unwrap();
        let n_t = f_t[2];
        assert!(n_t > 0.0);
        // 方向余弦经 sqrt/除法，允许 1e-13 的相对舍入
        assert!((n_t - 200e9 * 1e-4 * 0.01 / 2.0).abs() / n_t < 1e-13);
        let (_, f_c) = c.tangent(&ctx(&coords, &[0.0, 0.0, -0.01, 0.0])).unwrap();
        assert!(f_c.iter().all(|v| v.abs() == 0.0), "松弛时力必须精确为 0");
        let (k_c, _) = c.tangent(&ctx(&coords, &[0.0, 0.0, -0.01, 0.0])).unwrap();
        // 横向正则刚度 = ratio·EA/L
        let k_reg = 1e-6 * 200e9 * 1e-4 / 2.0;
        assert!((k_c[4 + 1] - k_reg).abs() / k_reg < 1e-14);
    }

    /// 预张索在 `u = 0` 的轴力 N = −EA·ε0；状态为张紧。
    #[test]
    fn prestressed_cable_is_taut_at_zero_displacement() {
        let coords = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let c = Cable::new(1, [1, 2], 200e9, 1e-4, 1).with_initial_strain(-1e-3);
        let u = [0.0, 0.0];
        let cc = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &[0, 1],
        };
        assert_eq!(c.axial_state(&cc).unwrap(), CableState::Taut);
        let n = c.axial_force(&cc).unwrap();
        assert!((n - (-200e9 * 1e-4 * -1e-3)).abs() / n < 1e-15);
    }

    /// 非法参数显式报错（不 panic、不静默）。
    #[test]
    fn invalid_parameters_are_explicit_errors() {
        let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        for (ndim, ratio) in [
            (0usize, 1e-6),
            (4, 1e-6),
            (2, 1.0),
            (2, -1.0),
            (2, f64::NAN),
        ] {
            let c = Cable::new(1, [1, 2], 200e9, 1e-4, ndim).with_residual_stiffness_ratio(ratio);
            let u = vec![0.0; 2 * ndim.max(1)];
            let dofs: Vec<usize> = (0..2 * ndim.max(1)).collect();
            let cc = ElemCtx {
                coords: &coords,
                u: &u,
                dof_index: &dofs,
            };
            match c.validate() {
                Err(FemError::Invalid(_)) => {}
                other => panic!("ndim={ndim}, ratio={ratio} 应 INVALID_MODEL，实际 {other:?}"),
            }
            assert!(matches!(c.tangent(&cc), Err(FemError::Invalid(_))));
        }
    }
}
