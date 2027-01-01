//! **扩展线性 Link 单元**（`addLinkEx`）：6 自由度局部刚度/阻尼、局部轴、
//! 集中质量/转动惯量、耦合 6×6 矩阵与频变属性。
//!
//! 旧 [`crate::element::link::Link`]（`addLink`）的 6 个对角刚度、零长全局轴
//! 与 SAP 局部轴行为**完全不变**；本单元是它的超集：
//!
//! * 局部系下的 6×6 刚度 `K_local` 与阻尼 `C_local`（对角 `k`/`c` 或完整
//!   耦合矩阵，作用于 `(u,v,w,θx,θy,θz)` 局部自由度）；
//! * 局部轴：非零长按 SAP frame 规则 + `beta` 绕局部 1 轴；零长缺省全局轴
//!   （`beta` 绕全局 X）；显式 `axes`（局部 x/y 方向，右手正交化）可指定任意
//!   方向，`beta` 再绕局部 1 轴旋转；
//! * `mass` / `rotInertia` 进入集中质量矩阵（每端各一半）；
//! * `weight` 为总自重（N），`self_weight` 在重力加速度非零时按 −Z 各半施加；
//! * `fixed[d]` 表示该局部自由度的**相对变形被固结**：本单元在局部阵中把该
//!   方向的行/列清零（相对变形恒为 0，贡献精确为零）；调用方必须同时用
//!   模型 MPC（`Model::add_link_ex` 自动完成）约束 `u2[d] = u1[d]`，**不是**
//!   用大刚度。MPC 只在线性静力/施工阶段等支持 MPC 的路径可用；模态/瞬态/
//!   非线性路径会因模型含 MPC 而显式拒绝（`NOT_IMPLEMENTED`），不会静默忽略；
//! * `pDelta`：本版本**未实现**几何刚度，给出非零 `pDelta` 时显式
//!   `NOT_IMPLEMENTED`（不静默忽略）；
//! * `frequencyDependent`：提供各频率的 6×6 复刚度/阻尼矩阵输入（整组
//!   覆盖线性 `k/c`），供稳态谐波求解器使用，频率间线性插值、区间外取端点。

use super::local_axes::{
    block_diag_transform_12, norm3, sap_link_axes, transform_stiffness_and_force_12,
    SAP_VERTICAL_TOLERANCE,
};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 稳态谐波的频变 Link 属性（局部 6×6 刚度/阻尼，按频率点给出）。
#[derive(Debug, Clone)]
pub struct FrequencyDependent {
    /// 频率点（Hz，严格升序）
    pub frequencies: Vec<f64>,
    /// 每个频率的局部 6×6 刚度（行主序 36 个数）
    pub stiffness: Vec<[f64; 36]>,
    /// 每个频率的局部 6×6 阻尼（行主序 36 个数）
    pub damping: Vec<[f64; 36]>,
}

/// 扩展线性 Link。
#[derive(Debug, Clone)]
pub struct LinkEx {
    /// 单元编号
    pub id: u32,
    /// 两个节点
    pub nodes: [u32; 2],
    /// 局部对角刚度（`k1..k6`）
    pub k: [f64; 6],
    /// 局部对角黏滞阻尼（`c1..c6`）
    pub c: [f64; 6],
    /// 局部 6×6 耦合刚度（行主序；`Some` 时覆盖对角 `k`）
    pub coupled_stiffness: Option<[f64; 36]>,
    /// 局部 6×6 耦合阻尼（行主序；`Some` 时覆盖对角 `c`）
    pub coupled_damping: Option<[f64; 36]>,
    /// 绕局部 1 轴（或零长缺省绕全局 X）的 Link Angle（弧度）
    pub beta: f64,
    /// 显式局部轴（行 = 局部 x/y/z，已正交化）；`Some` 时覆盖几何/SAP 规则
    pub axes: Option<[[f64; 3]; 3]>,
    /// 平动质量（kg，两端各一半）
    pub mass: f64,
    /// 转动惯量 `[rx, ry, rz]`（kg·m²，两端各一半）
    pub rot_inertia: [f64; 3],
    /// 总自重（N）；`self_weight(g != 0)` 时按 −Z 各半施加
    pub weight: f64,
    /// P-Delta 参数 `[PDM2I, PDM2J, PDM3I, PDM3J]`（本版本未实现；非零时
    /// validate 报 NOT_IMPLEMENTED）
    pub p_delta: Option<[f64; 4]>,
    /// 被固结的相对自由度（局部 6 分量）
    pub fixed: [bool; 6],
    /// 频变属性
    pub frequency_dependent: Option<FrequencyDependent>,
    comps: Vec<usize>,
}

impl LinkEx {
    /// 新建扩展 Link（默认只给对角刚度，其余属性缺省）。
    pub fn new(id: u32, n1: u32, n2: u32, k: [f64; 6]) -> Self {
        Self {
            id,
            nodes: [n1, n2],
            k,
            c: [0.0; 6],
            coupled_stiffness: None,
            coupled_damping: None,
            beta: 0.0,
            axes: None,
            mass: 0.0,
            rot_inertia: [0.0; 3],
            weight: 0.0,
            p_delta: None,
            fixed: [false; 6],
            frequency_dependent: None,
            comps: vec![0, 1, 2, 3, 4, 5],
        }
    }

    /// 设置 6 对角黏滞阻尼。
    pub fn with_damping(mut self, c: [f64; 6]) -> Self {
        self.c = c;
        self
    }

    /// 设置 Link Angle（弧度）。
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// 设置显式局部轴（局部 x、y 方向；会正交化并补 z = x×y）。
    pub fn with_axes(mut self, x: [f64; 3], y: [f64; 3]) -> Result<Self> {
        let ax = normalize(x, "局部 x 方向")?;
        let proj = dot(ax, y);
        let y_orth = [
            y[0] - proj * ax[0],
            y[1] - proj * ax[1],
            y[2] - proj * ax[2],
        ];
        let ay = normalize(y_orth, "局部 y 方向（需与 x 不平行）")?;
        let az = cross(ax, ay);
        let az = normalize(az, "局部 z 方向")?;
        self.axes = Some([ax, ay, az]);
        Ok(self)
    }

    /// 直接设置已正交化的局部轴（调用方保证右手正交归一）。
    pub fn with_axes_frame(mut self, axes: [[f64; 3]; 3]) -> Self {
        self.axes = Some(axes);
        self
    }

    /// 设置平动质量（kg）。
    pub fn with_mass(mut self, mass: f64) -> Self {
        self.mass = mass;
        self
    }

    /// 设置转动惯量。
    pub fn with_rot_inertia(mut self, r: [f64; 3]) -> Self {
        self.rot_inertia = r;
        self
    }

    /// 设置总自重（N）。
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// 设置耦合 6×6 局部刚度（行主序 36）。
    pub fn with_coupled_stiffness(mut self, k: [f64; 36]) -> Self {
        self.coupled_stiffness = Some(k);
        self
    }

    /// 设置耦合 6×6 局部阻尼（行主序 36）。
    pub fn with_coupled_damping(mut self, c: [f64; 36]) -> Self {
        self.coupled_damping = Some(c);
        self
    }

    /// 设置被固结的相对自由度（局部 6 分量）。
    pub fn with_fixed(mut self, fixed: [bool; 6]) -> Self {
        self.fixed = fixed;
        self
    }

    /// 设置 P-Delta 参数（四项，本版本只用于显式拒绝）。
    pub fn with_p_delta(mut self, p: [f64; 4]) -> Self {
        self.p_delta = Some(p);
        self
    }

    /// 设置频变属性。
    pub fn with_frequency_dependent(mut self, fd: FrequencyDependent) -> Self {
        self.frequency_dependent = Some(fd);
        self
    }

    /// 被固结的局部自由度索引。
    pub fn fixed_dofs(&self) -> Vec<usize> {
        (0..6).filter(|&i| self.fixed[i]).collect()
    }

    /// 校验全部参数（有限、非负、对称、频变频率严格升序）。
    pub fn validate(&self) -> Result<()> {
        if self.p_delta.is_some_and(|p| p.iter().any(|v| *v != 0.0)) {
            return Err(FemError::NotImplementedOwned(format!(
                "link {}：pDelta 几何刚度尚未实现（本版本不会静默忽略；请改用 P-Delta 分析支持的框架单元或去掉 pDelta）",
                self.id
            )));
        }
        for (i, &k) in self.k.iter().enumerate() {
            if !k.is_finite() || k < 0.0 {
                return Err(FemError::Invalid(format!(
                    "link {} 的 k{} 必须为有限非负值，实际 {k}",
                    self.id,
                    i + 1
                )));
            }
        }
        for (i, &c) in self.c.iter().enumerate() {
            if !c.is_finite() || c < 0.0 {
                return Err(FemError::Invalid(format!(
                    "link {} 的 c{} 必须为有限非负值，实际 {c}",
                    self.id,
                    i + 1
                )));
            }
        }
        if let Some(m) = &self.coupled_stiffness {
            validate_matrix(self.id, "coupledStiffness", m)?;
        }
        if let Some(m) = &self.coupled_damping {
            validate_matrix(self.id, "coupledDamping", m)?;
        }
        if !self.beta.is_finite() {
            return Err(FemError::Invalid(format!(
                "link {} 的 beta 必须有限，实际 {}",
                self.id, self.beta
            )));
        }
        if !self.mass.is_finite() || self.mass < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {} 的 mass 必须为有限非负值，实际 {}",
                self.id, self.mass
            )));
        }
        if self.rot_inertia.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(FemError::Invalid(format!(
                "link {} 的 rotInertia 必须为有限非负值，实际 {:?}",
                self.id, self.rot_inertia
            )));
        }
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {} 的 weight 必须为有限非负值，实际 {}",
                self.id, self.weight
            )));
        }
        if let Some(ax) = self.axes {
            validate_axes_frame(self.id, &ax)?;
        }
        if let Some(fd) = &self.frequency_dependent {
            if fd.frequencies.is_empty()
                || fd.frequencies.len() != fd.stiffness.len()
                || fd.frequencies.len() != fd.damping.len()
            {
                return Err(FemError::Invalid(format!(
                    "link {} 的 frequencyDependent：frequencies/stiffness/damping 长度必须相等且非空",
                    self.id
                )));
            }
            for (i, &f) in fd.frequencies.iter().enumerate() {
                if !f.is_finite() || f < 0.0 {
                    return Err(FemError::Invalid(format!(
                        "link {} 的 frequencyDependent.frequencies[{i}] 必须为有限非负数，实际 {f}",
                        self.id
                    )));
                }
                if i > 0 && f <= fd.frequencies[i - 1] {
                    return Err(FemError::Invalid(format!(
                        "link {} 的 frequencyDependent.frequencies 必须严格升序（第 {i} 点 {f}）",
                        self.id
                    )));
                }
                validate_matrix(self.id, "frequencyDependent.stiffness", &fd.stiffness[i])?;
                validate_matrix(self.id, "frequencyDependent.damping", &fd.damping[i])?;
            }
        }
        Ok(())
    }

    /// 返回当前 Link 的 3×3 局部坐标基 `[u, v, w]`（行向量，右手正交）。
    pub(crate) fn local_frame(&self, p1: [f64; 3], p2: [f64; 3]) -> [[f64; 3]; 3] {
        if let Some(ax) = self.axes {
            if self.beta == 0.0 {
                return ax;
            }
            let (s, c) = self.beta.sin_cos();
            let v = ax[1];
            let w = ax[2];
            let v2 = [
                c * v[0] + s * w[0],
                c * v[1] + s * w[1],
                c * v[2] + s * w[2],
            ];
            let w2 = [
                -s * v[0] + c * w[0],
                -s * v[1] + c * w[1],
                -s * v[2] + c * w[2],
            ];
            return [ax[0], v2, w2];
        }
        let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        if norm3(d) <= SAP_VERTICAL_TOLERANCE {
            // 零长：缺省全局轴，beta 绕全局 X（SAP Link Angle）
            if self.beta == 0.0 {
                return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            }
            let (s, c) = self.beta.sin_cos();
            return [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]];
        }
        sap_link_axes(p1, p2, self.beta)
    }

    fn frame(&self, ctx: &ElemCtx) -> [[f64; 3]; 3] {
        self.local_frame(ctx.coords[0], ctx.coords[1])
    }

    /// 6×6 局部刚度（固定自由度行/列清零）。
    fn local_k(&self) -> [f64; 36] {
        let mut m = if let Some(k) = &self.coupled_stiffness {
            *k
        } else {
            let mut m = [0.0; 36];
            for i in 0..6 {
                m[i * 6 + i] = self.k[i];
            }
            m
        };
        for i in 0..6 {
            if self.fixed[i] {
                for j in 0..6 {
                    m[i * 6 + j] = 0.0;
                    m[j * 6 + i] = 0.0;
                }
            }
        }
        m
    }

    /// 6×6 局部阻尼（固定自由度行/列清零）。
    fn local_c(&self) -> [f64; 36] {
        let mut m = if let Some(c) = &self.coupled_damping {
            *c
        } else {
            let mut m = [0.0; 36];
            for i in 0..6 {
                m[i * 6 + i] = self.c[i];
            }
            m
        };
        for i in 0..6 {
            if self.fixed[i] {
                for j in 0..6 {
                    m[i * 6 + j] = 0.0;
                    m[j * 6 + i] = 0.0;
                }
            }
        }
        m
    }

    fn local_12_from_6(m: &[f64; 36]) -> [f64; 144] {
        let mut k = [0.0; 144];
        for i in 0..6 {
            for j in 0..6 {
                let v = m[i * 6 + j];
                k[i * 12 + j] = v;
                k[(6 + i) * 12 + (6 + j)] = v;
                k[i * 12 + (6 + j)] = -v;
                k[(6 + i) * 12 + j] = -v;
            }
        }
        k
    }

    fn global_matrix(&self, ctx: &ElemCtx, local6: &[f64; 36]) -> Vec<f64> {
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let k_local = Self::local_12_from_6(local6);
        let f_local = [0.0; 12];
        transform_stiffness_and_force_12(&k_local, &f_local, &t).0
    }

    fn transform_force(&self, ctx: &ElemCtx, f_global: &[f64]) -> Vec<f64> {
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * f_global[j];
            }
            out[i] = s;
        }
        out
    }
}

fn normalize(v: [f64; 3], what: &str) -> Result<[f64; 3]> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1e-300 {
        return Err(FemError::Invalid(format!(
            "link 局部轴：{what} 必须为非零有限向量，实际 {:?}",
            v
        )));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn validate_axes_frame(id: u32, ax: &[[f64; 3]; 3]) -> Result<()> {
    for (i, row) in ax.iter().enumerate() {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "link {id} 的局部轴 axes[{i}] 包含非有限值"
            )));
        }
        let n = norm3(*row);
        if (n - 1.0).abs() > 1e-5 {
            return Err(FemError::Invalid(format!(
                "link {id} 的局部轴 axes[{i}] 必须为单位向量，实际范数 {n}"
            )));
        }
    }
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let d = dot(ax[a], ax[b]);
        if d.abs() > 1e-5 {
            return Err(FemError::Invalid(format!(
                "link {id} 的局部轴 axes[{a}] 与 axes[{b}] 不正交（点积 {d}）"
            )));
        }
    }
    let det = dot(cross(ax[0], ax[1]), ax[2]);
    if det <= 0.999 {
        return Err(FemError::Invalid(format!(
            "link {id} 的局部轴 axes 必须构成右手正交基（行列式 {det}）"
        )));
    }
    Ok(())
}

fn validate_matrix(id: u32, what: &str, m: &[f64; 36]) -> Result<()> {
    if let Some((i, v)) = m.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(FemError::Invalid(format!(
            "link {id} 的 {what} 第 {i} 个元素非有限（{v}）"
        )));
    }
    let mut a = [[0.0f64; 6]; 6];
    let mut max_diag = 0.0f64;
    for i in 0..6 {
        let diag = m[i * 6 + i];
        if diag < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {id} 的 {what} 对角元 [{i},{i}] 为负（{diag}）：要求对称半正定"
            )));
        }
        a[i][i] = diag;
        max_diag = max_diag.max(diag.abs());
        for j in (i + 1)..6 {
            let v1 = m[i * 6 + j];
            let v2 = m[j * 6 + i];
            let scale = v1.abs().max(v2.abs()).max(1.0);
            if (v1 - v2).abs() > 1e-10 * scale {
                return Err(FemError::Invalid(format!(
                    "link {id} 的 {what} 必须对称：[{i},{j}]={v1} ≠ [{j},{i}]={v2}"
                )));
            }
            let sym = 0.5 * (v1 + v2);
            a[i][j] = sym;
            a[j][i] = sym;
        }
    }
    // 全主元 LDLᵀ / 高斯消元检验 6×6 对称半正定（PSD）：拒绝 [[1,10],[10,1]] 等不定阵，
    // 允许半正定奇异阵（如秩 1 [[1,1],[1,1]] 或零矩阵）。
    let tol = 1e-9 * max_diag.max(1.0);
    for k in 0..6 {
        let mut p = k;
        let mut best = a[k][k];
        for (i, row) in a.iter().enumerate().skip(k) {
            if row[i] < -tol {
                return Err(FemError::Invalid(format!(
                    "link {id} 的 {what} 不是半正定矩阵（消元后主元为负：{:.6e}）",
                    row[i]
                )));
            }
            if row[i] > best {
                best = row[i];
                p = i;
            }
        }
        if p != k {
            a.swap(k, p);
            for row in &mut a {
                row.swap(k, p);
            }
        }
        let piv = a[k][k];
        if piv <= tol {
            for row in a.iter().skip(k + 1) {
                if row[k].abs() > tol {
                    return Err(FemError::Invalid(format!(
                        "link {id} 的 {what} 不是半正定矩阵（零主元行存在非零非对角项 {:.6e}）",
                        row[k]
                    )));
                }
            }
            continue;
        }
        for i in (k + 1)..6 {
            let factor = a[i][k] / piv;
            if factor == 0.0 {
                continue;
            }
            for j in i..6 {
                let updated = a[i][j] - factor * a[k][j];
                a[i][j] = updated;
                a[j][i] = updated;
            }
        }
    }
    Ok(())
}

impl Element for LinkEx {
    fn stiffness_signature(&self) -> u64 {
        let mut h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .array_f64(&self.k)
            .array_f64(&self.c)
            .f64(self.beta)
            .f64(self.mass)
            .array_f64(&self.rot_inertia)
            .f64(self.weight);
        for v in &self.fixed {
            h = h.bool(*v);
        }
        if let Some(m) = &self.coupled_stiffness {
            h = h.array_f64(m);
        }
        if let Some(m) = &self.coupled_damping {
            h = h.array_f64(m);
        }
        if let Some(ax) = &self.axes {
            for row in ax {
                h = h.array_f64(row);
            }
        }
        if let Some(fd) = &self.frequency_dependent {
            for f in &fd.frequencies {
                h = h.f64(*f);
            }
            for m in &fd.stiffness {
                h = h.array_f64(m);
            }
            for m in &fd.damping {
                h = h.array_f64(m);
            }
        }
        h.finish()
    }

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

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let u = ctx.local_u();
        let local_k = Self::local_12_from_6(&self.local_k());
        let mut u_loc = [0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * u[j];
            }
            u_loc[i] = s;
        }
        let mut f_local = [0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += local_k[i * 12 + j] * u_loc[j];
            }
            f_local[i] = s;
        }
        Ok(transform_stiffness_and_force_12(&local_k, &f_local, &t))
    }

    fn elastic_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let local6 = self.local_k();
        Ok(self.global_matrix(ctx, &local6))
    }

    fn damping(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let local6 = self.local_c();
        if local6.iter().all(|v| *v == 0.0) {
            return Ok(vec![0.0; 144]);
        }
        Ok(self.global_matrix(ctx, &local6))
    }

    fn has_damping(&self) -> bool {
        self.c.iter().any(|v| *v != 0.0)
            || self
                .coupled_damping
                .as_ref()
                .is_some_and(|m| m.iter().any(|v| *v != 0.0))
    }

    fn link_kind(&self) -> Option<&'static str> {
        Some("link-ex")
    }

    fn is_link_suite_element(&self) -> bool {
        true
    }

    fn link_local_deformation(&self, ctx: &ElemCtx) -> Result<Option<Vec<f64>>> {
        let u = ctx.local_u();
        if u.len() < 12 {
            return Ok(None);
        }
        let r = self.frame(ctx);
        let mut rel = vec![0.0; 6];
        for b in 0..2 {
            for i in 0..3 {
                let mut s = 0.0;
                for j in 0..3 {
                    s += r[i][j] * (u[6 + b * 3 + j] - u[b * 3 + j]);
                }
                rel[b * 3 + i] = s;
            }
        }
        Ok(Some(rel))
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if f_global.len() != 12 {
            return Err(FemError::Dimension(format!(
                "link_ex {}: local_end_forces 输入长度 {} ≠ 12",
                self.id,
                f_global.len()
            )));
        }
        Ok(self.transform_force(ctx, f_global))
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.mass != 0.0 {
            let half = 0.5 * self.mass;
            for i in [0usize, 1, 2, 6, 7, 8] {
                m[i] += half;
            }
        }
        if self.rot_inertia.iter().any(|&v| v != 0.0) {
            // rot_inertia 为绕局部轴 (1, 2, 3) 的转动惯量；转到全局坐标取 Rᵀ diag(I) R 对角项
            let r = self.frame(ctx);
            for g in 0..3 {
                let mut ig = 0.0;
                for a in 0..3 {
                    ig += r[a][g] * r[a][g] * self.rot_inertia[a];
                }
                let half = 0.5 * ig;
                m[3 + g] += half;
                m[9 + g] += half;
            }
        }
        Ok(m)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; ctx.dof_index.len()];
        if g != 0.0 && self.weight != 0.0 {
            // weight 为总自重（N）；按 g 符号沿竖向（g>0 为全局 −Z，g<0 为全局 +Z）各半施加到两端。
            let half = 0.5 * self.weight * g.signum();
            f[2] -= half;
            f[8] -= half;
        }
        Ok(f)
    }

    fn frequency_response(
        &self,
        ctx: &ElemCtx,
        freq_hz: f64,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
        let Some(fd) = &self.frequency_dependent else {
            return Ok(None);
        };
        self.validate()?;
        if !freq_hz.is_finite() || freq_hz < 0.0 {
            return Err(FemError::InvalidOptions(format!(
                "link {} 的稳态频率必须为有限非负数，实际 {freq_hz}",
                self.id
            )));
        }
        let n = fd.frequencies.len();
        let (i0, i1, w) = if freq_hz <= fd.frequencies[0] {
            (0, 0, 0.0)
        } else if freq_hz >= fd.frequencies[n - 1] {
            (n - 1, n - 1, 0.0)
        } else {
            let hi = fd.frequencies.partition_point(|&f| f <= freq_hz);
            let i0 = hi - 1;
            let i1 = hi;
            let w = (freq_hz - fd.frequencies[i0]) / (fd.frequencies[i1] - fd.frequencies[i0]);
            (i0, i1, w)
        };
        let mut kl = [0.0; 36];
        let mut cl = [0.0; 36];
        for i in 0..36 {
            kl[i] = (1.0 - w) * fd.stiffness[i0][i] + w * fd.stiffness[i1][i];
            cl[i] = (1.0 - w) * fd.damping[i0][i] + w * fd.damping[i1][i];
        }
        // 频变属性覆盖时同样把 fixed 自由度清零
        for i in 0..6 {
            if self.fixed[i] {
                for j in 0..6 {
                    kl[i * 6 + j] = 0.0;
                    kl[j * 6 + i] = 0.0;
                    cl[i * 6 + j] = 0.0;
                    cl[j * 6 + i] = 0.0;
                }
            }
        }
        let k = self.global_matrix(ctx, &kl);
        let c = if cl.iter().all(|v| *v == 0.0) {
            vec![0.0; 144]
        } else {
            self.global_matrix(ctx, &cl)
        };
        Ok(Some((k, c)))
    }

    fn staged_supported(&self) -> bool {
        true
    }

    fn staged_is_nonlinear(&self) -> bool {
        false
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if ctx.dof_index.len() != 12 {
            return Err(FemError::Dimension(format!(
                "link {} 需要 12 个自由度，实际 {}",
                self.id,
                ctx.dof_index.len()
            )));
        }
        Ok(vec![0.0; 144])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dof_index: &'a [usize]) -> ElemCtx<'a> {
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    #[test]
    fn diagonal_matches_old_link_for_zero_length() {
        let link = LinkEx::new(1, 1, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let old = crate::element::link::Link::new(1, 1, 2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = [
            0.1, -0.2, 0.3, 0.01, -0.02, 0.03, 0.4, 0.5, -0.6, 0.04, 0.05, -0.06,
        ];
        let dof_index: Vec<usize> = (0..12).collect();
        let c = ctx(&coords, &u, &dof_index);
        let (k1, f1) = link.tangent(&c).unwrap();
        let (k0, f0) = old.tangent(&c).unwrap();
        for (a, b) in k1.iter().zip(k0.iter()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
        for (a, b) in f1.iter().zip(f0.iter()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }
    }

    #[test]
    fn coupled_stiffness_rotates_with_axes() {
        // 局部 x = 全局 Y，y = 全局 -X，z = 全局 Z。局部 x 轴弹簧 k1=1000
        // 应表现为全局 Y 方向弹簧。
        let link = LinkEx::new(1, 1, 2, [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_axes([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
            .unwrap();
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let mut u = vec![0.0; 12];
        u[1] = 0.01; // 节点2 沿全局 Y
        let dof_index: Vec<usize> = (0..12).collect();
        let c = ctx(&coords, &u, &dof_index);
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[1] - 10.0).abs() < 1e-9, "f[1]={}", f[1]);
        assert!((f[7] + 10.0).abs() < 1e-9, "f[7]={}", f[7]);
        assert!(f[0].abs() < 1e-9 && f[2].abs() < 1e-9);
    }

    #[test]
    fn fixed_dof_is_zeroed() {
        let link =
            LinkEx::new(1, 1, 2, [1000.0; 6]).with_fixed([true, false, false, false, false, false]);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = vec![0.0; 12];
        let dof_index: Vec<usize> = (0..12).collect();
        let c = ctx(&coords, &u, &dof_index);
        let k = link.elastic_stiffness(&c).unwrap();
        for i in 0..12 {
            assert_eq!(k[i * 12], 0.0);
            assert_eq!(k[i], 0.0);
        }
    }

    #[test]
    fn coupled_matrix_symmetry_is_validated() {
        let mut m = [0.0; 36];
        m[0] = 1.0;
        m[1] = 2.0;
        m[6] = 3.0;
        let link = LinkEx::new(1, 1, 2, [0.0; 6]).with_coupled_stiffness(m);
        assert!(link.validate().is_err());
    }

    #[test]
    fn p_delta_is_rejected_explicitly() {
        let link = LinkEx::new(1, 1, 2, [1.0; 6]).with_p_delta([1.0, 0.0, 0.0, 0.0]);
        let e = link.validate().unwrap_err();
        assert_eq!(e.code(), "NOT_IMPLEMENTED");
    }

    #[test]
    fn coupled_matrix_psd_is_validated() {
        // 不定对称阵 [[1, 10], [10, 1]] 必须被拒绝
        let mut indef = [0.0; 36];
        indef[0] = 1.0;
        indef[7] = 1.0;
        indef[1] = 10.0;
        indef[6] = 10.0;
        let bad = LinkEx::new(1, 1, 2, [0.0; 6]).with_coupled_stiffness(indef);
        assert!(bad.validate().is_err());

        // 零对角带非零耦合 [[0, 1], [1, 0]] 也必须被拒绝
        let mut zero_diag = [0.0; 36];
        zero_diag[1] = 1.0;
        zero_diag[6] = 1.0;
        assert!(LinkEx::new(1, 1, 2, [0.0; 6])
            .with_coupled_stiffness(zero_diag)
            .validate()
            .is_err());

        // 半正定秩 1 矩阵 [[10, 10], [10, 10]] 应允许
        let mut psd = [0.0; 36];
        psd[0] = 10.0;
        psd[7] = 10.0;
        psd[1] = 10.0;
        psd[6] = 10.0;
        assert!(LinkEx::new(1, 1, 2, [0.0; 6])
            .with_coupled_stiffness(psd)
            .validate()
            .is_ok());
    }

    #[test]
    fn self_weight_respects_g_sign() {
        let link = LinkEx::new(1, 1, 2, [100.0; 6]).with_weight(200.0);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let u = vec![0.0; 12];
        let dof_index: Vec<usize> = (0..12).collect();
        let c = ctx(&coords, &u, &dof_index);
        let f_pos = link.self_weight(&c, 9.81).unwrap();
        assert!((f_pos[2] + 100.0).abs() < 1e-12 && (f_pos[8] + 100.0).abs() < 1e-12);
        let f_neg = link.self_weight(&c, -9.81).unwrap();
        assert!((f_neg[2] - 100.0).abs() < 1e-12 && (f_neg[8] - 100.0).abs() < 1e-12);
        let f_zero = link.self_weight(&c, 0.0).unwrap();
        assert_eq!(f_zero[2], 0.0);
    }
}
