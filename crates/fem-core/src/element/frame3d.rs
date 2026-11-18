//! 空间框架单元（2 节点，每节点 6 自由度：`u, v, w, rx, ry, rz`）。
//!
//! 结构工程中最常用的空间梁柱单元（12 自由度、12×12 局部刚度矩阵）。
//!
//! **局部坐标**：x 轴由节点 1 指向节点 2；y 轴取全局 x–y 平面内与 x 垂直的方向；
//! z 轴由 `ez = ex × ey` 确定（右手系）。
//!
//! **局部自由度顺序**：`[u1, v1, w1, rx1, ry1, rz1, u2, v2, w2, rx2, ry2, rz2]`。
//!
//! **局部刚度矩阵组成**：
//!
//! * 轴向（`u1, u2`）：`EA/L`
//! * 扭转（`rx1, rx2`）：`GJ/L`
//! * 绕 z 弯曲（`v, rz`）：`EIz/L³ · [12, 6L, -12, 6L; …]`
//! * 绕 y 弯曲（`w, ry`）：`EIy/L³ · [12, -6L, -12, -6L; -6L, 4L², 6L, 2L²; …]`
//!   （`ry` 与 `w` 的符号约定：绕 +y 的转动使梁向 −z 弯曲，故该项符号与绕 z 弯曲相反）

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

/// 空间框架单元。
#[derive(Debug, Clone)]
pub struct Frame3D {
    pub id: u32,
    pub nodes: Vec<u32>,
    /// 弹性模量
    pub e: f64,
    /// 截面面积
    pub a: f64,
    /// 绕 y 轴的惯性矩（用于绕 y 弯曲）
    pub iy: f64,
    /// 绕 z 轴的惯性矩（用于绕 z 弯曲）
    pub iz: f64,
    /// 扭转常数
    pub j: f64,
    /// 剪切变形参数 `(G, A_s_y, A_s_z)`；`None` → Euler–Bernoulli
    pub shear: Option<(f64, f64, f64)>,
    /// 两端释放
    pub releases: [Releases3D; 2],
    /// 局部 y 方向均布荷载（力/长度）
    pub udl_y: Option<f64>,
    /// 局部 z 方向均布荷载（力/长度）
    pub udl_z: Option<f64>,
    /// 材料密度（kg/m³）
    pub density: f64,
}

impl Frame3D {
    /// 固结端空间框架单元。
    pub fn new(id: u32, nodes: [u32; 2], e: f64, a: f64, iy: f64, iz: f64, j: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            a,
            iy,
            iz,
            j,
            shear: None,
            releases: [Releases3D::fixed(), Releases3D::fixed()],
            udl_y: None,
            udl_z: None,
            density: 0.0,
        }
    }

    pub fn with_releases(mut self, r1: Releases3D, r2: Releases3D) -> Self {
        self.releases = [r1, r2];
        self
    }

    pub fn with_shear(mut self, g: f64, as_y: f64, as_z: f64) -> Self {
        self.shear = Some((g, as_y, as_z));
        self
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
        // 扭转：[GJ/L, -GJ/L; -GJ/L, GJ/L]
        let gj_l = self.j * self.g() / l;
        for (i, j, v) in [
            (3usize, 3usize, gj_l),
            (3, 9, -gj_l),
            (9, 3, -gj_l),
            (9, 9, gj_l),
        ] {
            k[i * n + j] += v;
        }

        // 绕 z 弯曲：v(1,7) 与 rz(5,11)
        let (phi_z, phi_y) = match self.shear {
            None => (0.0, 0.0),
            Some((g, as_y, as_z)) => (
                12.0 * self.e * self.iz / (g * as_y * l * l),
                12.0 * self.e * self.iy / (g * as_z * l * l),
            ),
        };
        self.add_bending_block(&mut k, l, &[1usize, 5, 7, 11], self.iz, phi_z, false);
        // 绕 y 弯曲：w(2,8) 与 ry(4,10)
        self.add_bending_block(&mut k, l, &[2usize, 4, 8, 10], self.iy, phi_y, true);
        k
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
        let scale = self.e * inertia / (l * l * l);
        // 局部 4×4。**只有耦合"平动–转动"的 6L 项随绕 y / 绕 z 改变符号**；
        // 转动–转动的 2L² 项在两种弯曲中都是 **正号**（曾经误跟着翻符号，
        // 导致刚度矩阵非正定：最小特征值 -6.9e8，迭代法直接 breakdown）。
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

    /// 剪切模量（无剪切变形参数时按 ν=0.3 估算，仅用于扭转刚度）。
    fn g(&self) -> f64 {
        match self.shear {
            Some((g, _, _)) => g,
            None => self.e / (2.0 * (1.0 + 0.3)),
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

    /// 局部均布荷载的等效节点荷载（12 个分量）。
    fn local_equivalent_load(&self, l: f64) -> Vec<f64> {
        let mut f = vec![0.0; 12];
        if let Some(w) = self.udl_y {
            f[1] = w * l / 2.0;
            f[5] = w * l * l / 12.0;
            f[7] = w * l / 2.0;
            f[11] = -w * l * l / 12.0;
        }
        if let Some(w) = self.udl_z {
            // w 与 ry 的右手系约定：θ = −ry，故 f_ry = −f_θ
            f[2] = w * l / 2.0;
            f[4] = -w * l * l / 12.0;
            f[8] = w * l / 2.0;
            f[10] = w * l * l / 12.0;
        }
        f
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
            return Ok(f);
        }
        let l = self.length(ctx)?;
        let half = 0.5 * self.density * self.a * l * g;
        // 空间框架：重力沿全局 −z（局部自由度 2 与 8）
        f[2] -= half;
        f[8] -= half;
        Ok(f)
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
        let f = Frame3D::new(1, [1, 2], 1.0, 1.0, 1.0, 1.0, 1.0);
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
        let f = Frame3D::new(1, [1, 2], 200e9, 0.01, 1e-3, 2e-3, 1e-3);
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
        let f = Frame3D::new(1, [1, 2], 200e9, 0.01, 1e-3, 2e-3, 1e-3);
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

    /// 绕 z 弯曲子块：k(v1, rz1) = 6EIz/L²（正号）
    #[test]
    fn bending_about_z_block() {
        let f = Frame3D::new(1, [1, 2], 200e9, 0.01, 1e-3, 2e-3, 1e-3);
        let l = 5.0;
        let k = f.local_stiffness(l);
        let eiz = 200e9 * 2e-3;
        // v1 = index 1, rz1 = index 5
        assert!((k[1 * 12 + 5] - 6.0 * eiz / (l * l)).abs() / (6.0 * eiz / (l * l)) < 1e-12);
        // w1 = index 2, ry1 = index 4 → 绕 y 弯曲，符号为负
        let eiy = 200e9 * 1e-3;
        assert!((k[2 * 12 + 4] + 6.0 * eiy / (l * l)).abs() / (6.0 * eiy / (l * l)) < 1e-12);
    }
}
