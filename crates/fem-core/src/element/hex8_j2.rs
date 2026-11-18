//! **J2 弹塑性六面体单元**：8 节点三线性 + 2×2×2 Gauss + 三维 von Mises 返回映射。
//!
//! 每个 Gauss 点独立保存等效塑性应变（`J2State`）。
//! `set_trial` 里完成返回映射并缓存 `(应力, 一致切线)`，`tangent` 直接组装：
//!
//! ```text
//!   f_int = ∫ Bᵀ σ dV ,   K = ∫ Bᵀ D_ep B dV
//! ```

use std::cell::RefCell;

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{d_solid, J2State, PlasticJ2, Stress6};

const GP: f64 = 0.577_350_269_189_625_8;

/// J2 弹塑性六面体。
#[derive(Debug)]
pub struct Hex8J2 {
    pub id: u32,
    pub nodes: Vec<u32>,
    material: PlasticJ2,
    /// 8 个 Gauss 点的**已提交**状态
    committed: RefCell<Vec<J2State>>,
    /// 8 个 Gauss 点的试探状态
    trial: RefCell<Vec<J2State>>,
    /// 试探应力
    stress: RefCell<Vec<Stress6>>,
    /// 试探一致切线
    tangent_cache: RefCell<Vec<[f64; 36]>>,
    /// 试探应变（诊断用）
    strain_cache: RefCell<Vec<[f64; 6]>>,
}

impl Hex8J2 {
    pub fn new(id: u32, nodes: [u32; 8], e: f64, nu: f64, fy: f64, h: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            material: PlasticJ2::new(e, nu, fy, h),
            committed: RefCell::new(vec![J2State::default(); 8]),
            trial: RefCell::new(vec![J2State::default(); 8]),
            stress: RefCell::new(vec![[0.0; 6]; 8]),
            tangent_cache: RefCell::new(vec![[0.0; 36]; 8]),
            strain_cache: RefCell::new(vec![[0.0; 6]; 8]),
        }
    }

    /// 当前各 Gauss 点的应变（诊断用）。
    pub fn gauss_strains(&self) -> Vec<[f64; 6]> {
        self.strain_cache.borrow().clone()
    }

    /// 当前各 Gauss 点的应力（诊断用）。
    pub fn gauss_stresses(&self) -> Vec<[f64; 6]> {
        self.stress.borrow().clone()
    }

    /// 当前各 Gauss 点的等效塑性应变（诊断用）。
    pub fn plastic_strain(&self) -> Vec<f64> {
        self.trial.borrow().iter().map(|s| s.eps_p).collect()
    }

    /// Bernoulli：8 个 Gauss 点的（雅可比逆, det, B 矩阵 6×24）。
    fn gauss_data(&self, ctx: &ElemCtx) -> Result<Vec<([f64; 9], f64, Vec<f64>)>> {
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
                    let inv = inv3(&j);
                    let det = det3(&j).abs();
                    if det < 1e-300 {
                        return Err(FemError::DegenerateElement(format!(
                            "hex8_j2 {} 雅可比为零",
                            self.id
                        )));
                    }
                    let mut b = vec![0.0f64; 6 * 24];
                    for (i, s) in signs.iter().enumerate() {
                        let dxi = s.0 * (1.0 + s.1 * gy) * (1.0 + s.2 * gz) / 8.0;
                        let deta = s.1 * (1.0 + s.0 * gx) * (1.0 + s.2 * gz) / 8.0;
                        let dzeta = s.2 * (1.0 + s.0 * gx) * (1.0 + s.1 * gy) / 8.0;
                        let dnx = inv[0] * dxi + inv[1] * deta + inv[2] * dzeta;
                        let dny = inv[3] * dxi + inv[4] * deta + inv[5] * dzeta;
                        let dnz = inv[6] * dxi + inv[7] * deta + inv[8] * dzeta;
                        let c = 3 * i;
                        b[0 * 24 + c] = dnx;
                        b[1 * 24 + c + 1] = dny;
                        b[2 * 24 + c + 2] = dnz;
                        b[3 * 24 + c] = dny;
                        b[3 * 24 + c + 1] = dnx;
                        b[4 * 24 + c + 1] = dnz;
                        b[4 * 24 + c + 2] = dny;
                        b[5 * 24 + c] = dnz;
                        b[5 * 24 + c + 2] = dnx;
                    }
                    out.push((inv, det, b));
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

impl Element for Hex8J2 {
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2]
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        let data = self.gauss_data(ctx)?;
        let u = ctx.local_u();
        let committed = self.committed.borrow().clone();
        let mut trial = vec![J2State::default(); 8];
        let mut stress = vec![[0.0f64; 6]; 8];
        let mut tangent = vec![[0.0f64; 36]; 8];
        let mut strains = vec![[0.0f64; 6]; 8];
        for (g, (_, _, b)) in data.iter().enumerate() {
            // 应变 = B·u
            let mut strain = [0.0f64; 6];
            for r in 0..6 {
                let mut s = 0.0;
                for c in 0..24 {
                    s += b[r * 24 + c] * u[c];
                }
                strain[r] = s;
            }
            let (sig, _d, eps_p) = self.material.return_map(&strain, &committed[g]);
            trial[g] = J2State { eps_p };
            stress[g] = sig;
            strains[g] = strain;
            tangent[g] = self.material.consistent_tangent(&strain, &committed[g]);
        }
        *self.trial.borrow_mut() = trial;
        *self.stress.borrow_mut() = stress;
        *self.tangent_cache.borrow_mut() = tangent;
        *self.strain_cache.borrow_mut() = strains;
        Ok(())
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let data = self.gauss_data(ctx)?;
        let stress = self.stress.borrow().clone();
        let dep = self.tangent_cache.borrow().clone();
        let mut k = vec![0.0f64; 24 * 24];
        let mut f = vec![0.0f64; 24];
        for (g, (_, det, b)) in data.iter().enumerate() {
            // f_int = Bᵀσ
            for a in 0..24 {
                let mut s = 0.0;
                for r in 0..6 {
                    s += b[r * 24 + a] * stress[g][r];
                }
                f[a] += s * det;
            }
            // K = Bᵀ D_ep B
            let d = &dep[g];
            for a in 0..24 {
                for c in 0..24 {
                    let mut s = 0.0;
                    for r in 0..6 {
                        for q in 0..6 {
                            s += b[r * 24 + a] * d[r * 6 + q] * b[q * 24 + c];
                        }
                    }
                    k[a * 24 + c] += s * det;
                }
            }
        }
        Ok((k, f))
    }

    fn commit(&self) {
        let trial = self.trial.borrow().clone();
        *self.committed.borrow_mut() = trial;
    }

    fn revert(&self) {
        *self.trial.borrow_mut() = self.committed.borrow().clone();
        *self.stress.borrow_mut() = vec![[0.0; 6]; 8];
    }

    fn reset(&self) {
        *self.committed.borrow_mut() = vec![J2State::default(); 8];
        *self.trial.borrow_mut() = vec![J2State::default(); 8];
        *self.stress.borrow_mut() = vec![[0.0; 6]; 8];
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

/// 未使用的弹性矩阵引用（保留给未来 mixed 形式）。
#[allow(dead_code)]
fn elastic_reference(e: f64, nu: f64) -> [f64; 36] {
    d_solid(e, nu)
}
