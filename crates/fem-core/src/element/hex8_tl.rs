//! **总 Lagrangian（TL）六面体单元**：有限变形（几何非线性），线性弹性材料。
//!
//! ## 公式
//!
//! 以**初始构形**为参考（Total Lagrangian），用 Green–Lagrange 应变：
//!
//! ```text
//!   F = I + ∂u/∂X                       （变形梯度）
//!   E = ½(FᵀF − I)                      （Green–Lagrange 应变，客观）
//!   S = D : E                           （第二 Piola–Kirchhoff 应力）
//!   f_int = ∫ B_Lᵀ S dV₀
//!   K    = ∫ B_Lᵀ D B_L dV₀ + ∫ Gᵀ S G dV₀    （材料刚度 + 几何刚度）
//! ```
//!
//! 与线性单元的关键区别：**应变是 Green 应变**，因此刚体转动下应变为零
//! （小应变张量做不到这一点，会虚假产生应变与应力）。
//! 这正是判断 TL 实现是否正确的最强判据。
//!
//! 几何刚度项 `∫GᵀSG` 与屈曲分析里的 `K_g` 同源，此处用的是**当前应力 S**。

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{d_solid, sigma_solid};

const GP: f64 = 0.577_350_269_189_625_8;

/// TL 六面体（8 节点，线性弹性有限变形）。
#[derive(Debug, Clone)]
pub struct Hex8TL {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
}

impl Hex8TL {
    pub fn new(id: u32, nodes: [u32; 8], e: f64, nu: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
        }
    }

    /// 每个 Gauss 点：位移梯度 `du/dX`（3×3）、B_L（6×24）、G（9×24）、det J₀。
    fn gauss_data(&self, ctx: &ElemCtx, u: &[f64]) -> Result<Vec<([f64; 9], Vec<f64>, Vec<f64>, f64)>> {
        let signs = [
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ];
        let mut out = Vec::with_capacity(8);
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                for &gz in &[-GP, GP] {
                    // 参考构形雅可比
                    let mut j = [0.0f64; 9];
                    for (i, s) in signs.iter().enumerate() {
                        let dxi = s.0 * (1.0 + s.1 * gy) * (1.0 + s.2 * gz) / 8.0;
                        let deta = s.1 * (1.0 + s.0 * gx) * (1.0 + s.2 * gz) / 8.0;
                        let dzeta = s.2 * (1.0 + s.0 * gx) * (1.0 + s.1 * gy) / 8.0;
                        let p = ctx.coords[i];
                        j[0] += dxi * p[0];
                        j[1] += dxi * p[1];
                        j[2] += dxi * p[2];
                        j[3] += deta * p[0];
                        j[4] += deta * p[1];
                        j[5] += deta * p[2];
                        j[6] += dzeta * p[0];
                        j[7] += dzeta * p[1];
                        j[8] += dzeta * p[2];
                    }
                    let det = det3(&j).abs();
                    if det < 1e-300 {
                        return Err(FemError::DegenerateElement(format!(
                            "hex8_tl {} 参考雅可比为零",
                            self.id
                        )));
                    }
                    let inv = inv3(&j);
                    // dN/dX
                    let mut dn = [[0.0f64; 3]; 8];
                    for (i, s) in signs.iter().enumerate() {
                        let dxi = s.0 * (1.0 + s.1 * gy) * (1.0 + s.2 * gz) / 8.0;
                        let deta = s.1 * (1.0 + s.0 * gx) * (1.0 + s.2 * gz) / 8.0;
                        let dzeta = s.2 * (1.0 + s.0 * gx) * (1.0 + s.1 * gy) / 8.0;
                        for r in 0..3 {
                            dn[i][r] =
                                inv[r * 3] * dxi + inv[r * 3 + 1] * deta + inv[r * 3 + 2] * dzeta;
                        }
                    }
                    // 位移梯度 H = Σ u_i ⊗ dN_i
                    let mut h = [0.0f64; 9];
                    for i in 0..8 {
                        let ux = u[3 * i];
                        let uy = u[3 * i + 1];
                        let uz = u[3 * i + 2];
                        for r in 0..3 {
                            h[r * 3] += ux * dn[i][r];
                            h[r * 3 + 1] += uy * dn[i][r];
                            h[r * 3 + 2] += uz * dn[i][r];
                        }
                    }
                    // B_L（6×24，与线性单元相同，作用在位移上得小应变）
                    let mut b = vec![0.0f64; 6 * 24];
                    for i in 0..8 {
                        let c = 3 * i;
                        let (dx, dy, dz) = (dn[i][0], dn[i][1], dn[i][2]);
                        b[0 * 24 + c] = dx;
                        b[1 * 24 + c + 1] = dy;
                        b[2 * 24 + c + 2] = dz;
                        b[3 * 24 + c] = dy;
                        b[3 * 24 + c + 1] = dx;
                        b[4 * 24 + c + 1] = dz;
                        b[4 * 24 + c + 2] = dy;
                        b[5 * 24 + c] = dz;
                        b[5 * 24 + c + 2] = dx;
                    }
                    // G（9×24）：用于几何刚度 Gᵀ S G，S 为 3×3 应力
                    let mut g = vec![0.0f64; 9 * 24];
                    for i in 0..8 {
                        let c = 3 * i;
                        let (dx, dy, dz) = (dn[i][0], dn[i][1], dn[i][2]);
                        // 行顺序与 S 的 3×3 展开一致：[xx,xy,xz, yx,yy,yz, zx,zy,zz]
                        g[0 * 24 + c] = dx;
                        g[1 * 24 + c + 1] = dx;
                        g[2 * 24 + c + 2] = dx;
                        g[3 * 24 + c] = dy;
                        g[4 * 24 + c + 1] = dy;
                        g[5 * 24 + c + 2] = dy;
                        g[6 * 24 + c] = dz;
                        g[7 * 24 + c + 1] = dz;
                        g[8 * 24 + c + 2] = dz;
                    }
                    out.push((h, b, g, det));
                }
            }
        }
        Ok(out)
    }
}

fn det3(j: &[f64; 9]) -> f64 {
    j[0] * (j[4] * j[8] - j[5] * j[7]) - j[1] * (j[3] * j[8] - j[5] * j[6])
        + j[2] * (j[3] * j[7] - j[4] * j[6])
}

fn inv3(j: &[f64; 9]) -> [f64; 9] {
    let det = det3(j);
    let di = 1.0 / det;
    let mut o = [0.0f64; 9];
    o[0] = (j[4] * j[8] - j[5] * j[7]) * di;
    o[1] = (j[2] * j[7] - j[1] * j[8]) * di;
    o[2] = (j[1] * j[5] - j[2] * j[4]) * di;
    o[3] = (j[5] * j[6] - j[3] * j[8]) * di;
    o[4] = (j[0] * j[8] - j[2] * j[6]) * di;
    o[5] = (j[2] * j[3] - j[0] * j[5]) * di;
    o[6] = (j[3] * j[7] - j[4] * j[6]) * di;
    o[7] = (j[1] * j[6] - j[0] * j[7]) * di;
    o[8] = (j[0] * j[4] - j[1] * j[3]) * di;
    o
}

impl Element for Hex8TL {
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
        let u = ctx.local_u();
        let data = self.gauss_data(ctx, &u)?;
        let d = d_solid(self.e, self.nu);
        let mut k = vec![0.0f64; 24 * 24];
        let mut f = vec![0.0f64; 24];
        for (h, b, g, det) in data.iter() {
            // Green 应变 E = ½(H + Hᵀ + HᵀH)
            let mut strain = [0.0f64; 6];
            // 线性部分
            strain[0] = h[0];
            strain[1] = h[4];
            strain[2] = h[8];
            strain[3] = h[1] + h[3];
            strain[4] = h[5] + h[7];
            strain[5] = h[2] + h[6];
            // 二次部分 HᵀH
            let mut ht_h = [0.0f64; 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = 0.0;
                    for m in 0..3 {
                        s += h[m * 3 + i] * h[m * 3 + j];
                    }
                    ht_h[i * 3 + j] = s;
                }
            }
            strain[0] += 0.5 * ht_h[0];
            strain[1] += 0.5 * ht_h[4];
            strain[2] += 0.5 * ht_h[8];
            strain[3] += ht_h[1];
            strain[4] += ht_h[5];
            strain[5] += ht_h[2];

            // 第二 Piola–Kirchhoff 应力 S = D:E
            let svec = sigma_solid(&d, &strain);
            // 3×3 应力张量（行顺序与 G 一致）
            let s33 = [
                svec[0], svec[3], svec[5],
                svec[3], svec[1], svec[4],
                svec[5], svec[4], svec[2],
            ];
            // f_int = B_Lᵀ S
            for a in 0..24 {
                let mut acc = 0.0;
                for r in 0..6 {
                    acc += b[r * 24 + a] * svec[r];
                }
                f[a] += acc * det;
            }
            // 材料刚度 K_mat = B_Lᵀ D B_L
            for a in 0..24 {
                for c in 0..24 {
                    let mut acc = 0.0;
                    for r in 0..6 {
                        for q in 0..6 {
                            acc += b[r * 24 + a] * d[r * 6 + q] * b[q * 24 + c];
                        }
                    }
                    k[a * 24 + c] += acc * det;
                }
            }
            // 几何刚度 K_geo = ∫ Gᵀ·τ·G，其中 G 的行索引 = (方向 dir, 位移分量 comp)，
            // τ 的缩并只发生在**方向**上，且要求两个 G 行的 comp 相同：
            //   K_geo[a][c] = Σ_{dir1,dir2} Σ_comp G[dir1,comp][a]·τ[dir1][dir2]·G[dir2,comp][c]
            for a in 0..24 {
                for c in 0..24 {
                    let mut acc = 0.0;
                    for dir1 in 0..3 {
                        for dir2 in 0..3 {
                            let tau = s33[dir1 * 3 + dir2];
                            if tau == 0.0 {
                                continue;
                            }
                            for comp in 0..3 {
                                let g1 = g[(dir1 * 3 + comp) * 24 + a];
                                if g1 == 0.0 {
                                    continue;
                                }
                                let g2 = g[(dir2 * 3 + comp) * 24 + c];
                                acc += g1 * tau * g2;
                            }
                        }
                    }
                    k[a * 24 + c] += acc * det;
                }
            }
        }
        Ok((k, f))
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let _ = (ctx, g);
        Ok(vec![0.0; 24])
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let _ = ctx;
        Ok(vec![0.0; 24])
    }
}
