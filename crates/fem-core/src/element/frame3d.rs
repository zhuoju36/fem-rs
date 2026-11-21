//! 空间框架单元（2 节点，每节点 6 自由度：`u, v, w, rx, ry, rz`）。
//!
//! 结构工程中最常用的空间梁柱单元（12 自由度、12×12 局部刚度矩阵）。
//!
//! **局部坐标**：x 轴由节点 1 指向节点 2；y 轴取全局 x–y 平面内与 x 垂直的方向；
//! z 轴由 `ez = ex × ey` 确定（右手系）。
//!
//! **局部自由度顺序**：`[u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]`。
//!
//! **默认行为：Timoshenko（含剪切变形）**。
//!
//! 剪切面积默认取 `A_s = κ·A`（矩形截面 `κ = 5/6`，见 [`SHEAR_FACTOR_RECT`]），
//! 剪切模量 `G = E/(2(1+ν))` 由构造函数的 `nu` 决定（内核**不再**假定 `ν = 0.3`）。
//! 把剪切面积显式设为 `f64::INFINITY`（[`Frame3D::with_euler_bernoulli`]）即退化为
//! Euler–Bernoulli，作为与经典解对拍的开关。
//!
//! **局部刚度矩阵组成**（Timoshenko，`φ = 12·E·I/(G·A_s·L²)`）：
//!
//! * 轴向（`u1, u2`）：`EA/L`
//! * 扭转（`rx1, rx2`）：`GJ/L`，`G = E/(2(1+ν))`
//! * 绕 z 弯曲（`v, rz`）：`EIz/(L³(1+φ_z)) · [12, 6L, -12, 6L; 6L, (4+φ_z)L², -6L, (2-φ_z)L²; …]`，
//!   `φ_z = 12·E·Iz/(G·A_sy·L²)`（横向剪力沿局部 y ⇒ 用 `A_sy`）
//! * 绕 y 弯曲（`w, ry`）：`EIy/(L³(1+φ_y)) · [12, -6L, -12, -6L; -6L, (4+φ_y)L², 6L, (2-φ_y)L²; …]`，
//!   `φ_y = 12·E·Iy/(G·A_sz·L²)`（横向剪力沿局部 z ⇒ 用 `A_sz`）
//!   （`ry` 与 `w` 的符号约定：绕 +y 的转动使梁向 −z 弯曲，故 `6L` 项符号与绕 z 弯曲相反）
//!
//! `φ = 0` 时 `(4+φ, 2-φ) → (4, 2)`、`1/(1+φ) → 1`，即 Euler–Bernoulli 刚度块。
//! 注意 Timoshenko 刚度块的 `1/(1+φ)` 因子不可省：缺了它悬臂端部挠度会算成
//! `PL³(4+φ)/(12EI(1+φ))`，而正确解是 `PL³(4+φ)/(12EI) = PL³/3EI + PL/(κGA)`。

use super::condense::condense;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::linalg::{mat_mul, transpose};

/// 空间框架端部释放。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Releases3D {
    /// 释放轴向
    pub axial: bool,
    /// 释放扭转
    pub torsion: bool,
    /// 释放绕 y 轴的弯矩（对应 `ry`）
    pub bend_y: bool,
    /// 释放绕 z 轴的弯矩（对应 `rz`）
    pub bend_z: bool,
}

impl Releases3D {
    /// 固结端。
    pub fn fixed() -> Self {
        Self::default()
    }
    /// 铰接端（释放绕 y、绕 z 的弯矩；轴力与扭矩仍传递 —— 即"球铰"）。
    pub fn hinge() -> Self {
        Self {
            axial: false,
            torsion: false,
            bend_y: true,
            bend_z: true,
        }
    }
    /// 销轴端（释放轴向、两向弯矩与扭转）。
    pub fn pin() -> Self {
        Self {
            axial: true,
            torsion: true,
            bend_y: true,
            bend_z: true,
        }
    }
}

/// 矩形截面的剪切修正系数 `κ = 5/6`。
///
/// 剪切面积默认取 `A_s = κ·A`。非矩形截面（工字钢、圆管等）由调用方用
/// [`Frame3D::with_shear_areas`] / [`Frame3D::with_shear`] 显式给出 `A_s`。
pub const SHEAR_FACTOR_RECT: f64 = 5.0 / 6.0;

/// 空间框架单元。
#[derive(Debug, Clone)]
pub struct Frame3D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 泊松比 `ν`：`G = E/(2(1+ν))`，同时用于**扭转**刚度 `GJ` 与**剪切**刚度 `G·A_s`
    pub nu: f64,
    /// 截面面积
    pub a: f64,
    /// 绕 y 轴的惯性矩（用于绕 y 弯曲）
    pub iy: f64,
    /// 绕 z 轴的惯性矩（用于绕 z 弯曲）
    pub iz: f64,
    /// 扭转常数
    pub j: f64,
    /// 局部 y 向剪切面积 `A_sy`：承担局部 y 向剪力，用于**绕 z** 弯曲；默认 `κ·A`
    pub as_y: f64,
    /// 局部 z 向剪切面积 `A_sz`：承担局部 z 向剪力，用于**绕 y** 弯曲；默认 `κ·A`
    pub as_z: f64,
    /// 剪切模量显式覆盖；`None` → `E/(2(1+ν))`
    pub g_override: Option<f64>,
    /// 两端释放
    pub releases: [Releases3D; 2],
    /// 局部 y 方向均布荷载（力/长度）
    pub udl_y: Option<f64>,
    /// 局部 z 方向均布荷载（力/长度）
    pub udl_z: Option<f64>,
    /// 材料密度（kg/m³）
    pub density: f64,
    /// **最近一次自重装配**装入的一致节点荷载（全局分量，长度 12；空 = 无自重）。
    ///
    /// 装配层把 [`Element::self_weight`] 的返回值当作**真实外力**累加进 `f_applied`，
    /// 因此单元内力 `f_int = K·u` 里**不含**这份分布自重的贡献。端力恢复
    /// （[`Element::local_end_forces`]）必须把它扣掉才是物理端力 ——
    /// 否则根部/跨中弯矩会按 `~1/n²`（`n` = 单元数）偏小，粗网格上偏不安全。
    ///
    /// 生命周期：`equivalent_nodal_loads()`（装配每个单元的第一步）清零，
    /// `self_weight()` 重新装入 —— 所以换工况（包括 `gravity = 0`）重新装配后
    /// 不会残留上一个工况的自重。
    self_weight_applied: std::cell::RefCell<Vec<f64>>,
}

impl Frame3D {
    /// 固结端空间框架单元，**默认 Timoshenko**。
    ///
    /// 默认 `A_s = κ·A`（矩形截面 `κ = 5/6`），`G = E/(2(1+ν))`。
    /// `nu` **必须由调用方给出** —— 内核不再把 `ν` 写死成 0.3；
    /// `G(ν)` 同时进入扭转刚度 `GJ` 与剪切刚度 `G·A_s`。
    ///
    /// 需要 Euler–Bernoulli 时链式调用 [`Self::with_euler_bernoulli`]；
    /// 需要非矩形截面的剪切面积时用 [`Self::with_shear_areas`]。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        nodes: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
    ) -> Self {
        let as_ = SHEAR_FACTOR_RECT * a;
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            a,
            iy,
            iz,
            j,
            as_y: as_,
            as_z: as_,
            g_override: None,
            releases: [Releases3D::fixed(), Releases3D::fixed()],
            udl_y: None,
            udl_z: None,
            density: 0.0,
            self_weight_applied: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// 设置端部释放。
    pub fn with_releases(mut self, r1: Releases3D, r2: Releases3D) -> Self {
        self.releases = [r1, r2];
        self
    }

    /// 显式给出剪切模量与两个方向的剪切面积（覆盖默认的 `G(ν)` 与 `κ·A`）。
    ///
    /// `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    /// 传 `f64::INFINITY` 即忽略该方向的剪切变形（Euler–Bernoulli）。
    pub fn with_shear(mut self, g: f64, as_y: f64, as_z: f64) -> Self {
        self.g_override = Some(g);
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖两个方向的剪切面积；`G` 仍由 `ν` 计算。
    ///
    /// `as_y` 用于**绕 z** 弯曲，`as_z` 用于**绕 y** 弯曲；
    /// `f64::INFINITY` → 该方向退化为 Euler–Bernoulli。
    pub fn with_shear_areas(mut self, as_y: f64, as_z: f64) -> Self {
        self.as_y = as_y;
        self.as_z = as_z;
        self
    }

    /// 只覆盖剪切模量 `G`；剪切面积保持当前值（默认 `κ·A`）。
    pub fn with_shear_modulus(mut self, g: f64) -> Self {
        self.g_override = Some(g);
        self
    }

    /// 覆盖泊松比 `ν`（同时改变 `G`、扭转刚度与剪切刚度）。
    pub fn with_nu(mut self, nu: f64) -> Self {
        self.nu = nu;
        self
    }

    /// 退化为 Euler–Bernoulli（两个方向都令 `A_s = ∞` ⇒ `φ = 0`）。
    ///
    /// 用于与经典梁理论对拍：此时刚度块与忽略剪切变形的旧实现完全一致。
    pub fn with_euler_bernoulli(mut self) -> Self {
        self.as_y = f64::INFINITY;
        self.as_z = f64::INFINITY;
        self
    }

    /// 剪切模量 `G = E/(2(1+ν))`（或显式覆盖值）。
    ///
    /// 扭转刚度 `GJ/L` 与剪切参数 `φ` 都用它。内核**不**提供缺省 `ν`：
    /// `ν` 由 [`Frame3D::new`] 的 `nu` 参数给出。
    pub fn shear_modulus(&self) -> f64 {
        match self.g_override {
            Some(g) => g,
            None => self.e / (2.0 * (1.0 + self.nu)),
        }
    }

    pub fn with_udl(mut self, wy: f64, wz: f64) -> Self {
        self.udl_y = Some(wy);
        self.udl_z = Some(wz);
        self
    }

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
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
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
        if self.releases[0].torsion {
            v.push(3);
        }
        if self.releases[0].bend_y {
            v.push(4);
        }
        if self.releases[0].bend_z {
            v.push(5);
        }
        if self.releases[1].axial {
            v.push(6);
        }
        if self.releases[1].torsion {
            v.push(9);
        }
        if self.releases[1].bend_y {
            v.push(10);
        }
        if self.releases[1].bend_z {
            v.push(11);
        }
        v
    }

    /// 局部刚度矩阵（12×12，含凝聚结果）。
    fn local_stiffness(&self, l: f64) -> Vec<f64> {
        let n = 12;
        let mut k = vec![0.0; n * n];
        // 轴向：[EA/L, -EA/L; -EA/L, EA/L]
        let ea_l = self.e * self.a / l;
        for (i, j, v) in [
            (0usize, 0usize, ea_l),
            (0, 6, -ea_l),
            (6, 0, -ea_l),
            (6, 6, ea_l),
        ] {
            k[i * n + j] += v;
        }
        // 扭转：[GJ/L, -GJ/L; -GJ/L, GJ/L]，G = E/(2(1+ν))
        let gj_l = self.j * self.shear_modulus() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }

        // Timoshenko 剪切参数。`A_s = ∞` → φ = 0 → Euler–Bernoulli。
        // 绕 z 弯曲的横向剪力沿局部 y，用 A_sy；绕 y 弯曲的横向剪力沿局部 z，用 A_sz。
        let g = self.shear_modulus();
        let phi_z = Self::phi(self.e, self.iz, g, self.as_y, l);
        let phi_y = Self::phi(self.e, self.iy, g, self.as_z, l);
        // 绕 z 弯曲：v(1,7) 与 rz(5,11)
        self.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], self.iz, phi_z, false);
        // 绕 y 弯曲：w(2,8) 与 ry(4,10)
        self.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], self.iy, phi_y, true);
        k
    }

    /// Timoshenko 剪切参数 `φ = 12·E·I/(G·A_s·L²)`。
    ///
    /// `A_s = f64::INFINITY`（对拍开关）→ `φ = 0`，弯曲块退化为 Euler–Bernoulli。
    fn phi(e: f64, i: f64, g: f64, as_: f64, l: f64) -> f64 {
        if as_.is_finite() {
            12.0 * e * i / (g * as_ * l * l)
        } else {
            0.0
        }
    }

    /// 追加一个 4×4 弯曲子块。
    ///
    /// `flipped = true`（绕 y 弯曲）时转角分量的符号取反（`ry` 与 `w` 的右手系约定）。
    fn add_bending_block(
        &self,
        k: &mut [f64],
        l: f64,
        idx: &[usize; 4],
        inertia: f64,
        phi: f64,
        flipped: bool,
    ) {
        let n = 12;
        let s = if flipped { -1.0 } else { 1.0 };
        // Timoshenko：EI/(L³(1+φ))；φ = 0 时即 Euler–Bernoulli 的 EI/L³。
        let scale = self.e * inertia / (l * l * l * (1.0 + phi));
        // 局部 4×4。**只有耦合"平动–转动"的 6L 项随绕 y / 绕 z 改变符号**；
        // 转动–转动的 (4+φ)L² / (2-φ)L² 项在两种弯曲中都是 **正号**（曾经误跟着翻符号，
        // 导致刚度矩阵非正定：最小特征值 -6.9e8，迭代法直接 breakdown）。
        // φ 只进入转动–转动项与 1/(1+φ) 因子，不进入 6L 项的符号。
        let bb = [
            [12.0, s * 6.0 * l, -12.0, s * 6.0 * l],
            [s * 6.0 * l, (4.0 + phi) * l * l, -s * 6.0 * l, (2.0 - phi) * l * l],
            [-12.0, -s * 6.0 * l, 12.0, -s * 6.0 * l],
            [s * 6.0 * l, (2.0 - phi) * l * l, -s * 6.0 * l, (4.0 + phi) * l * l],
        ];
        for (a, &ia) in idx.iter().enumerate() {
            for (b, &ib) in idx.iter().enumerate() {
                k[ia * n + ib] += scale * bb[a][b];
            }
        }
    }

    /// 全局变换矩阵 T（12×12，块对角 4 个 3×3）。
    fn transform(&self, ctx: &ElemCtx) -> Result<[[f64; 12]; 12]> {
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let dz = p2[2] - p1[2];
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l <= f64::EPSILON {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} has zero length",
                self.id
            )));
        }
        let ex = [dx / l, dy / l, dz / l];
        let h = (dx * dx + dy * dy).sqrt();
        let ey = if h > 1e-12 {
            [-dy / h, dx / h, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        // ez = ex × ey
        let ez = [
            ex[1] * ey[2] - ex[2] * ey[1],
            ex[2] * ey[0] - ex[0] * ey[2],
            ex[0] * ey[1] - ex[1] * ey[0],
        ];
        // R 的行 = ex, ey, ez（v_local = R·v_global）
        let r = [
            [ex[0], ex[1], ex[2]],
            [ey[0], ey[1], ey[2]],
            [ez[0], ez[1], ez[2]],
        ];
        let mut t = [[0.0f64; 12]; 12];
        for b in 0..4 {
            for i in 0..3 {
                for j in 0..3 {
                    t[b * 3 + i][b * 3 + j] = r[i][j];
                }
            }
        }
        Ok(t)
    }

    /// **局部一致节点荷载**（12 分量）：三个局部方向的均布线荷载 `qx / qy / qz`。
    ///
    /// 与经典梁单元的一致节点荷载同口径（Hermite 形函数积分）：
    ///
    /// * 轴向均布 `qx`：两端各 `qx·L/2`（无端弯矩）；
    /// * 局部 y 向均布 `qy`：剪力 `qy·L/2` + 端弯矩 `±qy·L²/12`；
    /// * 局部 z 向均布 `qz`：剪力 `qz·L/2` + 端弯矩 `∓qz·L²/12`
    ///   （`ry` 与 `w` 的右手系约定：`θ = −ry`，故 `f_ry = −f_θ`）。
    ///
    /// 一致荷载与"半半集中"的差别正在于端弯矩项：少了它，杆件根部/跨中的弯矩
    /// 会按 `~1/n²` 偏小（`n` = 单元数），重力工况的承载力验算偏不安全。
    fn local_consistent_load(qx: f64, qy: f64, qz: f64, l: f64) -> [f64; 12] {
        let mut f = [0.0; 12];
        // 轴向：均布轴力只产生两端 qx·L/2
        f[0] = qx * l / 2.0;
        f[6] = qx * l / 2.0;
        // 局部 y（绕 z 弯曲）
        f[1] = qy * l / 2.0;
        f[5] = qy * l * l / 12.0;
        f[7] = qy * l / 2.0;
        f[11] = -qy * l * l / 12.0;
        // 局部 z（绕 y 弯曲）
        f[2] = qz * l / 2.0;
        f[4] = -qz * l * l / 12.0;
        f[8] = qz * l / 2.0;
        f[10] = qz * l * l / 12.0;
        f
    }

    /// 局部均布荷载的等效节点荷载（12 个分量）。
    fn local_equivalent_load(&self, l: f64) -> Vec<f64> {
        // `udl_*` 为 `None` 时对应方向无荷载（取 0 与原先"不写该分量"等价）
        Self::local_consistent_load(
            0.0,
            self.udl_y.unwrap_or(0.0),
            self.udl_z.unwrap_or(0.0),
            l,
        )
        .to_vec()
    }

    /// 自重的一致节点荷载（局部坐标，12 分量）。
    ///
    /// 自重是**沿全局 −z 的体荷载**（单位长度力 `w = ρ·A·g`）。对斜杆/竖杆，它同时有
    /// 局部 x（轴向）与局部 y/z（横向）分量：把全局重力矢量投影到局部坐标轴即可。
    fn local_self_weight(&self, ctx: &ElemCtx, t: &[[f64; 12]; 12], g: f64) -> Result<Vec<f64>> {
        let l = self.length(ctx)?;
        // 单位长度自重（沿全局 −z）：w = ρ·A·g
        let w = self.density * self.a * g;
        // T 的每节点 3×3 块的行即局部坐标轴（ex, ey, ez）。
        // q_axis = w·(axis · (0,0,−1)) = −w·axis_z
        let qx = -w * t[0][2];
        let qy = -w * t[1][2];
        let qz = -w * t[2][2];
        Ok(Self::local_consistent_load(qx, qy, qz, l).to_vec())
    }
}

impl Element for Frame3D {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let l = self.length(ctx)?;
        let k_local = self.local_stiffness(l);
        let f_local = self.local_equivalent_load(l);

        let released = self.released_local_dofs();
        let (k_cond, f_cond, kept) = condense(&k_local, &f_local, &released)?;
        let m = kept.len();
        let mut k_full = vec![0.0; 144];
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = f_cond[i];
            for (j, &kj) in kept.iter().enumerate() {
                k_full[ki * 12 + kj] = k_cond[i * m + j];
            }
        }

        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let tmp = mat_mul(&t_t, 12, 12, &k_full, 12);
        let k_global = mat_mul(&tmp, 12, 12, &t_flat, 12);

        // 内力：f_int = K_global·u_global − f_equiv_global
        //
        // ⚠️ 关键：`ctx.local_u()` 取回的是**全局分量**（元素自由度顺序），
        // 必须与**全局刚度矩阵** k_global 配对使用；
        // 若改用局部刚度 k_full 直接乘全局位移，非轴对齐构件的内力会全错，
        // 而位移仍然正确 —— 这类 bug 只在反力上暴露，极难察觉。
        let f_equiv_global = mat_mul(&t_t, 12, 12, &f_full, 1);
        let u_global = ctx.local_u();
        let mut f_int = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += k_global[i * 12 + j] * u_global[j];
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
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_full = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_full[ki] = fc[i];
        }
        let t = self.transform(ctx)?;
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        Ok(mat_mul(&t_t, 12, 12, &f_full, 1))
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
        let n_sw = if sw.len() == 12 { 12 } else { 0 };
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                let fj = f_global[j] - if n_sw == 12 { sw[j] } else { 0.0 };
                s += t[i][j] * fj;
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        // 标准 3D 梁柱几何刚度（P-Δ）：轴力 N 在两个弯曲平面内改变横向刚度。
        // 局部自由度：u1,v1,w1,θx1,θy1,θz1, u2,v2,w2,θx2,θy2,θz2
        const K1: [[f64; 4]; 4] = [
            [36.0, 3.0, -36.0, 3.0],
            [3.0, 4.0, -3.0, -1.0],
            [-36.0, -3.0, 36.0, -3.0],
            [3.0, -1.0, -3.0, 4.0],
        ];
        const K2: [[f64; 4]; 4] = [
            [36.0, -3.0, -36.0, -3.0],
            [-3.0, 4.0, 3.0, -1.0],
            [-36.0, 3.0, 36.0, 3.0],
            [-3.0, -1.0, 3.0, 4.0],
        ];
        let t = self.transform(ctx)?;
        let u_global = ctx.local_u();
        let mut ul = [0.0f64; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u_global[j];
            }
            ul[i] = s;
        }
        let p1 = ctx.coords[0];
        let p2 = ctx.coords[1];
        let l = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2))
            .sqrt();
        if l < 1e-300 {
            return Err(FemError::DegenerateElement(format!(
                "frame3d {} 长度为零",
                self.id
            )));
        }
        let force = self.e * self.a * (ul[6] - ul[0]) / l;
        let f = force / (30.0 * l);
        let idx1 = [1usize, 5, 7, 11]; // xz 平面：v, θz
        let idx2 = [2usize, 4, 8, 10]; // xy 平面：w, θy
        let mut kl = [[0.0f64; 12]; 12];
        for a in 0..4 {
            for b in 0..4 {
                let pow_a = if a % 2 == 1 { 1 } else { 0 };
                let pow_b = if b % 2 == 1 { 1 } else { 0 };
                let mut lp = 1.0f64;
                for _ in 0..(pow_a + pow_b) {
                    lp *= l;
                }
                kl[idx1[a]][idx1[b]] = f * K1[a][b] * lp;
                kl[idx2[a]][idx2[b]] = f * K2[a][b] * lp;
            }
        }
        let mut kg = vec![0.0f64; 144];
        for a in 0..12 {
            for b in 0..12 {
                let mut s = 0.0;
                for c in 0..12 {
                    for d in 0..12 {
                        s += t[c][a] * kl[c][d] * t[d][b];
                    }
                }
                kg[a * 12 + b] = s;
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
        let f_local = self.local_self_weight(ctx, &t, g)?;
        // 端部释放：与局部均布荷载同一口径（静力凝聚，释放端弯矩为 0）
        let released = self.released_local_dofs();
        let (_kc, fc, kept) = condense(&self.local_stiffness(l), &f_local, &released)?;
        let mut f_cond = vec![0.0; 12];
        for (i, &ki) in kept.iter().enumerate() {
            f_cond[ki] = fc[i];
        }
        // 局部 → 全局：f_global = Tᵀ · f_local（与 equivalent_nodal_loads 同口径）
        let t_flat: Vec<f64> = t.iter().flatten().copied().collect();
        let t_t = transpose(&t_flat, 12, 12);
        let f_global = mat_mul(&t_t, 12, 12, &f_cond, 1);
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
        // 平动自由度为分量 0/1/2 → 局部索引 0..2（节点1）与 6..8（节点2）
        for i in [0usize, 1, 2, 6, 7, 8] {
            m[i] += half;
        }
        Ok(m)
    }

    fn released_dofs(&self) -> Vec<bool> {
        let mut v = vec![false; 12];
        for &r in &self.released_local_dofs() {
            v[r] = true;
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(coords: [[f64; 3]; 2], u: Vec<f64>) -> ElemCtx<'static> {
        let dof: Vec<usize> = (0..12).collect();
        let coords: &'static [[f64; 3]] = Box::leak(Box::new(coords));
        let u: &'static [f64] = Box::leak(Box::new(u));
        let dof_index: &'static [usize] = Box::leak(Box::new(dof));
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    /// 沿 x 轴的单元：局部坐标系应与全局一致（ey = (0,1,0), ez = (0,0,1)）
    #[test]
    fn axis_aligned_transform_is_identity() {
        let f = Frame3D::new(1, [1, 2], 1.0, 0.3, 1.0, 1.0, 1.0, 1.0);
        let c = ctx([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        for i in 0..12 {
            for j in 0..12 {
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((t[i][j] - expect).abs() < 1e-12, "T[{i}][{j}] = {}", t[i][j]);
            }
        }
    }

    /// 刚体平移不产生内力
    #[test]
    fn rigid_translation_gives_no_internal_force() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let c = ctx(
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        );
        let (_, f_int) = f.tangent(&c).unwrap();
        let tol = 1e-6;
        for (i, v) in f_int.iter().enumerate() {
            assert!(v.abs() < tol, "f[{i}] = {v}");
        }
    }

    /// 局部刚度矩阵对称
    #[test]
    fn local_stiffness_is_symmetric() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-3);
        let k = f.local_stiffness(5.0);
        for i in 0..12 {
            for j in 0..12 {
                assert!(
                    (k[i * 12 + j] - k[j * 12 + i]).abs()
                        <= 1e-9 * (1.0 + k[i * 12 + j].abs()),
                    "K[{i}][{j}] 不对称"
                );
            }
        }
    }

    /// 局部 12×12 矩阵的行主序索引。
    fn at(row: usize, col: usize) -> usize {
        row * 12 + col
    }

    /// 绕 z 弯曲子块：Euler 时 `k(v1, rz1) = 6EIz/L²`（正号）；
    /// Timoshenko 时为 `6EIz/(L²(1+φ_z))`，且绕 y 的 6L 项符号相反。
    #[test]
    fn bending_about_z_block() {
        let l = 5.0;
        let (e, a, iy, iz) = (200e9, 0.01, 1e-3, 2e-3);
        let eiz = e * iz;
        let eiy = e * iy;

        // ── Euler–Bernoulli 对拍开关：A_s = ∞ → φ = 0 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3).with_euler_bernoulli();
        let k = f.local_stiffness(l);
        // v1 = index 1, rz1 = index 5
        let expect = 6.0 * eiz / (l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        // w1 = index 2, ry1 = index 4 → 绕 y 弯曲，符号为负
        let expect = 6.0 * eiy / (l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);

        // ── 默认 Timoshenko：6L 项被 1/(1+φ) 折减 ──
        let f = Frame3D::new(1, [1, 2], e, 0.3, a, iy, iz, 1e-3);
        let g = f.shear_modulus();
        let as_ = SHEAR_FACTOR_RECT * a;
        let phi_z = 12.0 * e * iz / (g * as_ * l * l);
        let phi_y = 12.0 * e * iy / (g * as_ * l * l);
        let k = f.local_stiffness(l);
        let expect = 6.0 * eiz / ((1.0 + phi_z) * l * l);
        assert!((k[at(1, 5)] - expect).abs() / expect < 1e-12);
        let expect = 6.0 * eiy / ((1.0 + phi_y) * l * l);
        assert!((k[at(2, 4)] + expect).abs() / expect < 1e-12);
        // 转动–转动项 (4+φ)L²·EI/(L³(1+φ))：k(v1, v1) 只用 φ_z
        let k11 = eiz / (l * l * l * (1.0 + phi_z)) * 12.0;
        assert!((k[at(1, 1)] - k11).abs() / k11 < 1e-12);
        // 对称
        assert!((k[at(1, 5)] - k[at(5, 1)]).abs() < 1e-9 * k[at(1, 1)].abs().max(1.0));
    }

    /// 自重一致节点荷载（水平构件）：重量全在局部 z，剪力 `wL/2` + 端弯矩 `±wL²/12`。
    #[test]
    fn self_weight_local_vector_horizontal_member() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [l, 0.0, 0.0]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        // 局部 z 向（绕 y 弯曲）：剪力 −wL/2，端弯矩 ry1 = +wL²/12、ry2 = −wL²/12
        assert!((fl[2] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[4] - w * l * l / 12.0).abs() < 1e-12);
        assert!((fl[8] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[10] + w * l * l / 12.0).abs() < 1e-12);
        // 其余分量为 0（水平梁无轴向/局部 y 分量）
        for (i, v) in fl.iter().enumerate() {
            if ![2usize, 4, 8, 10].contains(&i) {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
        // 合力 = 总重（方向为全局 −z），端弯矩自平衡
        let total: f64 = [fl[2], fl[8]].iter().sum();
        assert!((total + w * l).abs() < 1e-12);
    }

    /// 自重一致节点荷载（竖直构件）：重量全在**局部 x**（轴向），两端各 `wL/2`，无端弯矩。
    #[test]
    fn self_weight_local_vector_vertical_member_is_axial() {
        let (rho, g, l) = (2500.0, 9.81, 5.0);
        let f = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-3, 2e-3, 1e-4)
            .with_density(rho);
        let c = ctx([[0.0, 0.0, 0.0], [0.0, 0.0, l]], vec![0.0; 12]);
        let t = f.transform(&c).unwrap();
        let fl = f.local_self_weight(&c, &t, g).unwrap();
        let w = rho * 0.01 * g;
        assert!((fl[0] + w * l / 2.0).abs() < 1e-12);
        assert!((fl[6] + w * l / 2.0).abs() < 1e-12);
        for (i, v) in fl.iter().enumerate() {
            if i != 0 && i != 6 {
                assert!(v.abs() < 1e-12, "f[{i}] = {v} 应为 0");
            }
        }
    }
}
