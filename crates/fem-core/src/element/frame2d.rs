//! 平面框架单元（2 节点，每节点 3 自由度：`u`、`v`、`θz`）。
//!
//! 这是结构工程的主力单元：平面框架的梁与柱。
//!
//! **局部坐标**：x 轴由节点 1 指向节点 2，y 轴在模型平面内垂直于 x 轴。
//! **局部自由度顺序**：`[u1, v1, θ1, u2, v2, θ2]`。
//!
//! **公式**（局部坐标，行主序）：
//!
//! * 轴向：`EA/L`
//! * 弯曲（Euler–Bernstein）：`EI/L³ · [12, 6L, -12, 6L; 6L, 4L², -6L, 2L²; -12, -6L, 12, -6L; 6L, 2L², -6L, 4L²]`
//! * 弯曲（Timoshenko，含剪切变形）：`EI/(L³(1+φ))` 乘以
//!   `[12, 6L, -12, 6L; 6L, (4+φ)L², -6L, (2-φ)L²; -12, -6L, 12, -6L; 6L, (2-φ)L², -6L, (4+φ)L²]`，
//!   其中 `φ = 12EI/(G·A_s·L²)`。
//!
//! **变换**：`v_local = R·v_global`，`R = [c s 0; -s c 0; 0 0 1]`，`k_global = Tᵀ k_local T`。

use super::condense::condense;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, transpose};

/// 平面框架端部释放。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Releases2D {
    /// 释放轴向（销轴端：轴力不传递）
    pub axial: bool,
    /// 释放弯矩（铰接：弯矩不传递）
    pub bending: bool,
}

impl Releases2D {
    /// 固结端（不释放）。
    pub fn fixed() -> Self {
        Self::default()
    }
    /// 铰接端（释放弯矩）。
    pub fn hinge() -> Self {
        Self {
            axial: false,
            bending: true,
        }
    }
    /// 销轴端（释放轴向与弯矩）。
    pub fn pin() -> Self {
        Self {
            axial: true,
            bending: true,
        }
    }
}

/// 平面框架单元。
#[derive(Debug, Clone)]
pub struct Frame2D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 截面面积
    pub a: f64,
    /// 截面惯性矩（绕 z 轴）
    pub i: f64,
    /// 剪切变形参数 `(G, A_s)`；`None` → Euler–Bernoulli（忽略剪切变形）
    pub shear: Option<(f64, f64)>,
    /// 两端释放（节点 1、节点 2）
    pub releases: [Releases2D; 2],
    /// 局部 y 方向**分布荷载的两端集度** `(q1, q2)`（力/长度，沿局部 +y）。
    ///
    /// `q1` 在节点 1（`s = 0`）、`q2` 在节点 2（`s = L`），中间按
    /// `q(s) = q1 + (q2 − q1)·s/L` 线性变化。`q1 == q2` 即**均布**荷载
    /// （与改造前的 `udl` 逐位一致）。
    pub udl: Option<(f64, f64)>,
    /// 材料密度（kg/m³）
    pub density: f64,
    /// **最近一次自重装配**装入的一致节点荷载（全局分量，长度 6；空 = 无自重）。
    ///
    /// 装配层把 [`Element::self_weight`] 的返回值当作**真实外力**累加进 `f_applied`，
    /// 因此单元内力 `f_int = K·u` 里**不含**这份分布自重的贡献。端力恢复
    /// （[`Element::local_end_forces`]）必须把它扣掉才是物理端力 ——
    /// 否则固定端/跨中弯矩会按 `~1/n²`（`n` = 单元数）偏小，粗网格上偏不安全。
    ///
    /// 生命周期：`equivalent_nodal_loads()`（装配每个单元的第一步）清零，
    /// `self_weight()` 重新装入 —— 换工况（包括 `gravity = 0`）重新装配后不会残留。
    self_weight_applied: std::cell::RefCell<Vec<f64>>,
}

impl Frame2D {
    /// 固结端平面框架单元。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, i: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            i,
            shear: None,
            releases: [Releases2D::fixed(), Releases2D::fixed()],
            udl: None,
            density: 0.0,
            self_weight_applied: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// 设置端部释放。
    pub fn with_releases(mut self, r1: Releases2D, r2: Releases2D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 设置剪切变形（Timoshenko）。
    ///
    /// `g` 为剪切模量（各向同性材料取 `G = E/(2(1+ν))`），`as_` 为剪切面积。
    /// `φ = 12·E·I/(G·A_s·L²)`；把 `as_` 设为 `f64::INFINITY` 即 `φ = 0`，
    /// 退化为 Euler–Bernoulli（与 `Frame3D::with_euler_bernoulli` 同口径）。
    pub fn with_shear(mut self, g: f64, as_: f64) -> Self {
        self.shear = Some((g, as_));
        self
    }

    /// 设置局部 y 方向的**均布**荷载（力/长度）。
    ///
    /// 等价于 [`Self::with_trap`]`(w, w)`；需要三角形/梯形荷载时改用
    /// [`Self::with_trap`]。
    pub fn with_udl(mut self, w: f64) -> Self {
        self.udl = Some((w, w));
        self
    }

    /// 设置局部 y 方向**线性分布荷载**：两端集度 `q1`（节点 1）、`q2`（节点 2）。
    ///
    /// 集度沿局部 **+y**，中间按 `q(s) = q1 + (q2 − q1)·s/L` 线性变化；
    /// `q1 == q2` 退化为均布（与 [`Self::with_udl`] **逐位一致**）。
    /// 一致节点荷载闭式与符号约定见 `frame3d` 模块文档
    /// "分布荷载的形函数与符号约定"（2D 的 `θz` 与 3D 的 `rz` 同号）。
    pub fn with_trap(mut self, q1: f64, q2: f64) -> Self {
        self.udl = Some((q1, q2));
        self
    }

    /// 设置材料密度。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 单元长度。
    pub fn length(&self, ctx: &ElemCtx) -> Result<f64> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame2d {} has zero length",
                self.id
            )));
        }
        Ok(l)
    }

    /// 被释放的局部自由度索引。
    fn released_local_dofs(&self) -> Vec<usize> {
        let mut v = Vec::new();
        if self.releases[0].axial {
            v.push(0);
        }
        if self.releases[0].bending {
            v.push(2);
        }
        if self.releases[1].axial {
            v.push(3);
        }
        if self.releases[1].bending {
            v.push(5);
        }
        v
    }

    /// 局部刚度矩阵（6×6，含端部释放的凝聚结果，被释放行/列为 0）。
    fn local_stiffness(&self, l: f64) -> Vec<f64> {
        let n = 6;
        let mut k = vec![0.0; n * n];

        // 轴向：[EA/L, -EA/L; -EA/L, EA/L]
        let ea_l = self.e * self.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 3, -ea_l),
            (3, 0, -ea_l),
            (3, 3, ea_l),
        ] {
            k[i * n + j] += v;
        }

        // 弯曲：DOF [1, 2, 4, 5]
        //
        // ⚠️ Timoshenko 的 `1/(1+φ)` 因子**必须**乘在整体尺度上，不能只改
        // `(4+φ, 2−φ)` 两个对角元 —— 后者等价于把抗弯刚度放大 (1+φ) 倍。
        // 深梁实测：L=1.2、b=0.3、h=0.4、ν=0.2（φ=0.32）时悬臂挠度偏低 24.2%。
        // 正确形式见模块文档：`EI/(L³(1+φ)) · [12, 6L, …]`。
        // 与 `frame3d.rs` 的 `phi()` 同口径：`A_s = ∞` ⇒ φ = 0（Euler–Bernoulli 开关）。
        let ei = self.e * self.i;
        let (f0, f1, f2, f3, scale) = match self.shear {
            None => (12.0, 4.0, 2.0, 4.0, ei / (l * l * l)),
            Some((g, as_)) => {
                let phi = if as_.is_finite() {
                    12.0 * ei / (g * as_ * l * l)
                } else {
                    0.0
                };
                (
                    12.0,
                    4.0 + phi,
                    2.0 - phi,
                    4.0 + phi,
                    ei / (l * l * l * (1.0 + phi)),
                )
            }
        };
        let bb = [
            [f0, 6.0 * l, -f0, 6.0 * l],
            [6.0 * l, f1 * l * l, -6.0 * l, f2 * l * l],
            [-f0, -6.0 * l, f0, -6.0 * l],
            [6.0 * l, f2 * l * l, -6.0 * l, f3 * l * l],
        ];
        let idx = [1usize, 2, 4, 5];
        for (a, &ia) in idx.iter().enumerate() {
            for (b, &ib) in idx.iter().enumerate() {
                k[ia * n + ib] += scale * bb[a][b];
            }
        }
        k
    }

    /// 全局变换矩阵 T（6×6，块对角）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 6]; 6]> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let l = (dx * dx + dy * dy).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame2d {} has zero length",
                self.id
            )));
        }
        let (c, s) = (dx / l, dy / l);
        let r = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
        let mut t = [[0.0f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                t[i][j] = r[i][j];
                t[3 + i][3 + j] = r[i][j];
            }
        }
        Ok(t)
    }

    /// **局部一致节点荷载**（6 分量）：局部轴向均布 `qx` +
    /// 局部横向线性分布 `qy = (q1, q2)`。
    ///
    /// * 轴向均布：两端各 `qx·L/2`（无端弯矩）；
    /// * 横向分布：Hermite 一致荷载闭式（见 `frame3d::Frame3D::trapezoid_hermite`）
    ///
    ///   ```text
    ///     f_v1 = L(7q1 + 3q2)/20      f_θ1 = +L²(3q1 + 2q2)/60
    ///     f_v2 = L(3q1 + 7q2)/20      f_θ2 = −L²(2q1 + 3q2)/60
    ///   ```
    ///
    ///   `θ = dv/ds` 与本单元 `θz` 同号，故力矩分量**不取反**。
    ///   `q1 == q2` 时走均布分支，与改造前**逐位一致**。
    fn local_consistent_load(qx: f64, qy: (f64, f64), l: f64) -> [f64; 6] {
        let mut f = [0.0; 6];
        // 轴向
        f[0] = qx * l / 2.0;
        f[3] = qx * l / 2.0;
        // 横向（绕 z 弯曲）：θz = dv/ds
        if qy.0 == qy.1 {
            let q = qy.0;
            f[1] = q * l / 2.0;
            f[2] = q * l * l / 12.0;
            f[4] = q * l / 2.0;
            f[5] = -q * l * l / 12.0;
        } else {
            let (q1, q2) = qy;
            f[1] = l * (7.0 * q1 + 3.0 * q2) / 20.0;
            f[2] = l * l * (3.0 * q1 + 2.0 * q2) / 60.0;
            f[4] = l * (3.0 * q1 + 7.0 * q2) / 20.0;
            f[5] = -l * l * (2.0 * q1 + 3.0 * q2) / 60.0;
        }
        f
    }

    /// 局部横向分布荷载的等效节点荷载（6 个分量）。
    fn local_equivalent_load(&self, l: f64) -> Vec<f64> {
        // 局部 +y 方向的分布荷载：q1（节点 1）→ q2（节点 2）线性变化
        Self::local_consistent_load(0.0, self.udl.unwrap_or((0.0, 0.0)), l).to_vec()
    }

    /// 自重的一致节点荷载（局部坐标，6 分量）。
    ///
    /// 自重沿全局 −y（单位长度力 `w = ρ·A·g`）；投影到局部 x（轴向）与局部 y（横向）：
    /// `qx = −w·ex_y`、`qy = −w·ey_y`。竖直柱只有轴向分量，水平梁只有横向分量。
    fn local_self_weight(&self, t: &[[f64; 6]; 6], l: f64, g: f64) -> Vec<f64> {
        let w = self.density * self.a * g;
        let qx = -w * t[0][1];
        let qy = -w * t[1][1];
        Self::local_consistent_load(qx, (qy, qy), l).to_vec()
    }
}

impl Element for Frame2D {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let l = self.length(ctx)?;
        let k_local = self.local_stiffness(l);
        let f_local = self.local_equivalent_load(l);

        // 端部释放：静力凝聚（释放自由度的行/列与分量保持 0）
        let released = self.released_local_dofs();
        let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released)?;
        let mut k_full = vec![0.0; 36];
        let mut f_full = vec![0.0; 6];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 6 + kj] = k_cond[i * kept.len() + j];
            }
        }

        // 全局变换：k_global = Tᵀ k_local T
        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 6, 6);
        let tmp = mat_mul(&t_t, 6, 6, &k_full, 6);
        let k_global = mat_mul(&tmp, 6, 6, &t_flat, 6);

        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // ⚠️ 关键：`ctx.local_u()` 取回的是**全局分量**（元素自由度顺序），
        // 必须与**全局刚度矩阵** k_global 配对使用。
        // 若改用局部刚度 k_full 直接乘全局位移，非轴对齐构件（斜杆、竖柱）的内力会全错，
        // 而位移仍然正确 —— 这类 bug 只在反力上暴露，极难察觉。
        let f_equiv_global = mat_mul(&t_t, 6, 6, &f_full, 1);
        let u_global = ctx.local_u();
        let mut f_int = vec![0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += k_global[i * 6 + j] * u_global[j];
            }
            f_int[i] = s - f_equiv_global[i];
        }

        Ok((k_global, f_int))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 装配每单元的第一步：清掉上一个工况残留的自重一致荷载
        //（`gravity = 0` 时 `self_weight` 不会被调用，这里清不掉就会污染端力恢复）。
        self.self_weight_applied.borrow_mut().clear();
        let l = self.length(ctx)?;
        let f_local = self.local_equivalent_load(l);
        let released = self.released_local_dofs();
        let (_k_cond, f_cond, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_full = vec![0.0; 6];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
        }
        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 6, 6);
        let f_global = mat_mul(&t_t, 6, 6, &f_full, 1);
        Ok(f_global)
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        // 端力与位移用同一个 T 变换：f_local = T · f_global（T 正交）。
        // 被释放自由度的行/列在内力向量中已经为 0，变换后仍为 0。
        //
        // 自重是**分布荷载**：装配层把它的等效节点荷载当作外力加进了 `f_applied`，
        // 所以 `f_int = K·u` 里不含这份自重的弯曲贡献。恢复物理端力
        // `f_phys = K·u − f_selfweight` 必须扣掉它 —— 否则固定端/跨中弯矩会按
        // `~1/n²` 偏小（见字段 `self_weight_applied` 的文档）。
        let t = self.transform(ctx)?;
        let sw = self.self_weight_applied.borrow();
        let has_sw = sw.len() == 6;
        let mut out = vec![0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                let fj = f_global[j] - if has_sw { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 标准梁柱几何刚度（P-Δ）：轴力 N 引起横向刚度变化
        let t = self.transform(ctx)?;
        let u_global = ctx.local_u();
        let mut ul = [0.0f64; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += t[i][j] * u_global[j];
            }
            ul[i] = s;
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2)).sqrt();
        let force = self.e * self.a * (ul[3] - ul[0]) / l; // 拉正
        let f = force / (30.0 * l);
        let l2 = l * l;
        let idx = [1usize, 2, 4, 5];
        let pat = [
            [36.0, 3.0 * l, -36.0, 3.0 * l],
            [3.0 * l, 4.0 * l2, -3.0 * l, -l2],
            [-36.0, -3.0 * l, 36.0, -3.0 * l],
            [3.0 * l, -l2, -3.0 * l, 4.0 * l2],
        ];
        let mut kl = [[0.0f64; 6]; 6];
        for a in 0..4 {
            for b in 0..4 {
                kl[idx[a]][idx[b]] = f * pat[a][b];
            }
        }
        let mut kg = vec![0.0f64; 36];
        for a in 0..6 {
            for b in 0..6 {
                let mut s = 0.0;
                for c in 0..6 {
                    for d in 0..6 {
                        s += t[c][a] * kl[c][d] * t[d][b];
                    }
                }
                kg[a * 6 + b] = s;
            }
        }
        Ok(kg)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 || g == 0.0 {
            self.self_weight_applied.borrow_mut().clear();
            return Ok(f);
        }
        let l = self.length(ctx)?;
        let t = self.transform(ctx)?;
        let f_local = self.local_self_weight(&t, l, g);
        // 端部释放：与局部均布荷载同一口径（静力凝聚，释放端弯矩为 0）
        let released = self.released_local_dofs();
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_cond = vec![0.0; 6];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        // 局部 → 全局：f_global = Tᵀ · f_local（与 equivalent_nodal_loads 同口径）
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 6, 6);
        let f_global = mat_mul(&t_t, 6, 6, &f_cond, 1);
        // 记下这份一致荷载：端力恢复要从 `K·u` 里扣掉它（见字段文档）
        *self.self_weight_applied.borrow_mut() = f_global.clone();
        Ok(f_global)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let l = self.length(ctx)?;
        let half = 0.5 * self.density * self.a * l;
        // 平动自由度为分量 0/1 → 局部索引 0、1（节点1）与 3、4（节点2）
        m[0] += half;
        m[1] += half;
        m[3] += half;
        m[4] += half;
        Ok(m)
    }

    fn released_dofs(&self) -> Vec<bool> {
        let mut v = vec![false; 6];
        for &r in &self.released_local_dofs() {
            v[r] = true;
        }
        v
    }

    fn set_local_distributed_load(&mut self, comp: usize, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "frame2d {} 的分布荷载集度必须是有限值：q1 = {q1}, q2 = {q2}",
                self.id
            )));
        }
        match comp {
            1 => self.udl = Some((q1, q2)),
            other => {
                return Err(FemError::Invalid(format!(
                    "frame2d {} 的局部分布荷载方向只能是 1（局部 y），实际 {other}",
                    self.id
                )))
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>, dof_index: Vec<usize>) -> ElemCtx<'static> {
        let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new(dof_index));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 水平梁的局部刚度应与经典公式一致（Euler）
    #[test]
    fn local_stiffness_matches_theory() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3);
        let l = 5.0;
        let k = f.local_stiffness(l);
        let ea_l = 200e9 * 0.01 / 5.0;
        assert!((k[0] - ea_l).abs() / ea_l < 1e-12);
        let ei = 200e9 * 1.0e-3;
        let scale = ei / (l * l * l);
        // v1 行：k[1*6+1] = 12·scale
        assert!((k[7] - 12.0 * scale).abs() / (12.0 * scale) < 1e-12);
        // θ1 列：k[2*6+1] = 6L·scale
        assert!((k[13] - 6.0 * l * scale).abs() / (6.0 * l * scale) < 1e-12);
        // θ1-θ1：k[2*6+2] = 4L²·scale
        assert!((k[14] - 4.0 * l * l * scale).abs() / (4.0 * l * l * scale) < 1e-12);
    }

    /// Timoshenko 弯曲块必须带整体 `1/(1+φ)` 因子。
    ///
    /// 深梁算例（L=1.2、b=0.3、h=0.4、ν=0.2、φ=0.32）：漏乘该因子等价于把抗弯
    /// 刚度放大 1.32 倍，悬臂挠度偏低 24.2%（见 `tests/frame2d_timoshenko.rs`）。
    #[test]
    fn timoshenko_bending_block_has_shear_factor() {
        let (e, a, i, l) = (30e9, 0.12, 0.0016, 1.2);
        let (nu, as_) = (0.2, 5.0 / 6.0 * a);
        let g = e / (2.0 * (1.0 + nu));
        let phi: f64 = 12.0 * e * i / (g * as_ * l * l);
        assert!((phi - 0.32).abs() < 1e-12, "φ = {phi}");

        let f = Frame2D::new(1, [1, 2], e, a, i).with_shear(g, as_);
        let k = f.local_stiffness(l);
        // 弯曲 DOF [v1, θ1, v2, θ2] → 全局索引 [1, 2, 4, 5]
        let scale = e * i / (l * l * l * (1.0 + phi));
        assert!((k[7] - 12.0 * scale).abs() / (12.0 * scale) < 1e-12, "k(v1,v1)");
        assert!((k[8] - 6.0 * l * scale).abs() / (6.0 * l * scale) < 1e-12, "k(v1,θ1)");
        assert!(
            (k[14] - (4.0 + phi) * l * l * scale).abs() / ((4.0 + phi) * l * l * scale) < 1e-12,
            "k(θ1,θ1)"
        );
        assert!(
            (k[17] - (2.0 - phi) * l * l * scale).abs() / ((2.0 - phi) * l * l * scale) < 1e-12,
            "k(θ1,θ2)"
        );

        // A_s = ∞ ⇒ φ = 0 ⇒ 与 Euler–Bernoulli 完全一致（同一表达式，逐位相等）
        let euler = Frame2D::new(1, [1, 2], e, a, i).local_stiffness(l);
        let inf = f.with_shear(g, f64::INFINITY).local_stiffness(l);
        assert_eq!(inf, euler);
    }

    /// 刚体平移 + 刚体转动不产生内力
    #[test]
    fn rigid_body_motion_gives_no_internal_force() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3);
        let l = 5.0;
        let theta = 0.1;
        // 刚体转动：u = θ·(−y), v = θ·x
        let u = vec![
            0.0,
            0.0,
            theta,
            0.0,
            theta * l,
            theta,
        ];
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], u, vec![0, 1, 2, 3, 4, 5]);
        let (_, f_int) = f.tangent(&c).unwrap();
        let scale = f.e * f.i / (l * l * l);
        for (i, v) in f_int.iter().enumerate() {
            let tol = 1e-9 * scale * l * l.max(1.0);
            assert!(v.abs() < tol, "f[{i}] = {v} 超过容差 {tol}");
        }
    }

    /// 均布荷载的等效节点荷载（局部）：wL/2 与 ±wL²/12
    #[test]
    fn udl_equivalent_nodal_loads() {
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1.0e-3).with_udl(10.0);
        let l = 5.0;
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 6], vec![0, 1, 2, 3, 4, 5]);
        let f_eq = f.equivalent_nodal_loads(&c).unwrap();
        assert!((f_eq[1] - 10.0 * l / 2.0).abs() < 1e-12);
        assert!((f_eq[2] - 10.0 * l * l / 12.0).abs() < 1e-12);
        assert!((f_eq[4] - 10.0 * l / 2.0).abs() < 1e-12);
        assert!((f_eq[5] + 10.0 * l * l / 12.0).abs() < 1e-12);
    }

    /// 端部释放标记正确
    #[test]
    fn release_flags() {
        let f = Frame2D::new(1, [1, 2], 1.0, 1.0, 1.0).with_releases(Releases2D::pin(), Releases2D::hinge());
        let r = f.released_dofs();
        assert!(r[0] && r[2] && r[5]);
        assert!(!r[3] && !r[1] && !r[4]);
    }

    /// 自重一致节点荷载（水平构件）：局部 y 向剪力 `wL/2` + 端弯矩 `∓wL²/12`。
    #[test]
    fn self_weight_local_vector_horizontal_member() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 6], (0..6).collect());
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&t, l, g);
        let w = rho * 0.01 * g;
        assert!((fl[1] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[2] + w * l * l / 12.0).abs() < 1e-12);
        assert!((fl[4] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[5] - w * l * l / 12.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if ![1usize, 2, 4, 5].contains(&i) {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
        assert!((fl[1] + fl[4] + w * l).abs() < 1e-12);
    }

    /// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`。
    #[test]
    fn self_weight_local_vector_vertical_member_is_axial() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [0.0, l, 0.0]], vec![0.0; 6], (0..6).collect());
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&t, l, g);
        let w = rho * 0.01 * g;
        assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[3] + w * l / 2.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if i != 0 && i != 3 {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
    }
}
