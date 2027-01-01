//! **J2 弹塑性六面体单元**：8 节点三线性 + 2×2×2 Gauss + 三维 von Mises 返回映射。
//!
//! 每个 Gauss 点独立保存等效塑性应变（`J2State`）。
//! `set_trial` 里完成返回映射并缓存 `(应力, 一致切线)`，`tangent` 直接组装：
//!
//! ```text
//!   f_int = ∫ Bᵀ σ dV ,   K = ∫ Bᵀ D_ep B dV
//! ```
//!
//! ## 状态协议（P5.2b 接线）
//!
//! * `set_trial(ctx)`：从**已提交**状态（`committed`）出发，对当前位移做返回映射；
//!   试探状态（`trial` / 应力 / 一致切线）只写试探缓存，**不改**已提交状态；
//! * `commit()`：试探状态 → 已提交状态（载荷步收敛后由求解器调用）；
//! * `revert()`：丢弃试探状态（该步不收敛 / 弧长步被拒绝）—— 已提交状态不变；
//! * `reset()`：全部内变量清零（同一模型做多次独立分析前调用）。
//!
//! 非线性静力（[`crate::nonlinear::solve_static_nonlinear`]）与弧长法
//! （[`crate::arclength::solve_arc_length`]）已接入本单元；线性静力 / 模态 /
//! 屈曲 / P-Δ / 时程 / 施工阶段在入口显式 `NOT_IMPLEMENTED`
//! （见 [`crate::model::Model::ensure_no_material_solid`]），不在单元层静默降级。
//!
//! ## 材料参数与单位
//!
//! | 参数 | 含义 | 单位 |
//! |---|---|---|
//! | `e` | 弹性模量 `E` | Pa |
//! | `nu` | 泊松比 `ν`（−1 < ν < 0.5） | — |
//! | `fy` | **初始屈服应力**（von Mises，> 0） | Pa |
//! | `h` | **等向硬化模量** `H`（≥ 0；`0` = 理想塑性，`H = ratio·E` 即硬化比） | Pa |
//! | `density` | 质量密度（只影响自重 / 集中质量，`0` = 无质量） | kg/m³ |
//!
//! 屈服函数：`q(σ) ≤ fy + H·εp`，`q` = von Mises 等效应力，`εp` = 等效塑性应变
//! （标量等向硬化；随动硬化 / 混合硬化未实现）。
//!
//! ## 应力恢复（`solidStresses`）
//!
//! [`Element::recover_solid_stress`] 用**已提交塑性状态**做返回映射
//! `σ = return_map(ε(u), committed)`，而不是弹性预测 `D·ε`。返回映射在
//! `εp_tensor` 上做弹性预测（`σ_tr = D:(ε − εp)`）且对同一总应变**幂等**，
//! 所以传入非线性求解的**收敛位移**时，结果与单元内力使用的应力一致
//! （差别仅来自不同求和顺序的舍入，~1e-16 相对）；每点同时输出
//! `equivalent_plastic_strain`（`εp`）。
//!
//! ⚠️ 塑性应力是**路径相关**的：`u` 必须是该次求解的最终收敛位移。传入别的
//! 位移时，恢复的是"从当前已提交状态出发对该位移做一次返回映射"的增量预测，
//! 不是任意位移下的平衡应力（弹塑性问题本来就没有"任意位移 ⇒ 应力"的单值关系）。

use std::cell::RefCell;

use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{d_solid, J2State, PlasticJ2, Stress6};
use crate::solid_stress::{von_mises, SolidElementKind, SolidElementStress, SolidStressPoint};

const GP: f64 = 0.577_350_269_189_625_8;

/// 一个 Gauss 点的几何数据（参数坐标、Jacobi 行列式、应变-位移矩阵）。
struct GaussData {
    xi: f64,
    eta: f64,
    zeta: f64,
    det: f64,
    /// `B` 矩阵（6×24，行主序）。
    b: Vec<f64>,
}

/// 由 `B` 与局部位移求工程应变 `[εx, εy, εz, γxy, γyz, γzx]`。
fn strain_from_b(b: &[f64], u: &[f64]) -> [f64; 6] {
    let mut strain = [0.0f64; 6];
    for (r, s) in strain.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (c, &uc) in u.iter().enumerate().take(24) {
            acc += b[r * 24 + c] * uc;
        }
        *s = acc;
    }
    strain
}

/// J2 弹塑性六面体。
#[derive(Debug)]
pub struct Hex8J2 {
    pub id: u32,
    pub nodes: Vec<u32>,
    material: PlasticJ2,
    /// 质量密度（kg/m³）；只影响自重与集中质量，不影响刚度。
    density: f64,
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
        // 未调用 `set_trial` 时切线缓存取**弹性** D（零应变处的返回映射 = 弹性）：
        // 这样 `tangent()` 在零构形就等价于线性 `hex8`（供装配层在 u = 0 处读
        // 对角线做零刚度判定），不会返回全零刚度矩阵。
        let elastic = d_solid(e, nu);
        Self {
            id,
            nodes: nodes.to_vec(),
            material: PlasticJ2::new(e, nu, fy, h),
            density: 0.0,
            committed: RefCell::new(vec![J2State::default(); 8]),
            trial: RefCell::new(vec![J2State::default(); 8]),
            stress: RefCell::new(vec![[0.0; 6]; 8]),
            tangent_cache: RefCell::new(vec![elastic; 8]),
            strain_cache: RefCell::new(vec![[0.0; 6]; 8]),
        }
    }

    /// 设置质量密度（kg/m³；builder，`0` = 无质量）。
    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 材料参数校验（建模入口用，**早失败**）：`E > 0`、`−1 < ν < 0.5`、
    /// `fy > 0`、`H ≥ 0`、`density ≥ 0` 且全部有限。
    pub fn validate_params(e: f64, nu: f64, fy: f64, h: f64, density: f64) -> Result<()> {
        if !(e.is_finite() && e > 0.0) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 的弹性模量 E 必须是有限正值，实际 {e}"
            )));
        }
        if !(nu.is_finite() && nu > -1.0 && nu < 0.5) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 的泊松比 ν 必须在 (−1, 0.5) 内，实际 {nu}"
            )));
        }
        if !(fy.is_finite() && fy > 0.0) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 的初始屈服应力 fy 必须是有限正值（Pa），实际 {fy}"
            )));
        }
        if !(h.is_finite() && h >= 0.0) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 的等向硬化模量 H 必须是有限非负值（Pa，0 = 理想塑性），实际 {h}"
            )));
        }
        if !(density.is_finite() && density >= 0.0) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 的质量密度必须是有限非负值（kg/m³），实际 {density}"
            )));
        }
        Ok(())
    }

    /// 材料参数（只读）。
    pub fn material(&self) -> &PlasticJ2 {
        &self.material
    }

    /// 质量密度（kg/m³）。
    pub fn density(&self) -> f64 {
        self.density
    }

    /// 当前各 Gauss 点的应变（诊断用，**试探**状态）。
    pub fn gauss_strains(&self) -> Vec<[f64; 6]> {
        self.strain_cache.borrow().clone()
    }

    /// 当前各 Gauss 点的应力（诊断用，**试探**状态）。
    pub fn gauss_stresses(&self) -> Vec<[f64; 6]> {
        self.stress.borrow().clone()
    }

    /// 当前各 Gauss 点的等效塑性应变（诊断用，**试探**状态）。
    pub fn plastic_strain(&self) -> Vec<f64> {
        self.trial.borrow().iter().map(|s| s.eps_p).collect()
    }

    /// 各 Gauss 点**已提交**的等效塑性应变（上一次 `commit` 之后的状态）。
    pub fn committed_plastic_strain(&self) -> Vec<f64> {
        self.committed.borrow().iter().map(|s| s.eps_p).collect()
    }

    /// 单元体积（2×2×2 Gauss 权重 1：`V = Σ det`）。
    pub fn volume(&self, ctx: &ElemCtx) -> Result<f64> {
        Ok(self.gauss_data(ctx)?.iter().map(|g| g.det).sum())
    }

    /// 8 个 Gauss 点的几何数据（参数坐标、det、B 矩阵）。
    ///
    /// 结点顺序与 `hex8` 完全相同（见 `docs/solid-elements.md` §2.1），
    /// Gauss 点顺序与 `Hex8` 的 `HEX_GAUSS8` 一致（ξ 外层、ζ 内层）。
    fn gauss_data(&self, ctx: &ElemCtx) -> Result<Vec<GaussData>> {
        let mut out = Vec::with_capacity(8);
        for &gx in &[-GP, GP] {
            for &gy in &[-GP, GP] {
                for &gz in &[-GP, GP] {
                    out.push(self.b_at(ctx, gx, gy, gz)?);
                }
            }
        }
        Ok(out)
    }

    /// 任意参数点 `(gx, gy, gz)` 的 Jacobian / `B` 矩阵。
    fn b_at(&self, ctx: &ElemCtx, gx: f64, gy: f64, gz: f64) -> Result<GaussData> {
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
            b[c] = dnx;
            b[24 + c + 1] = dny;
            b[48 + c + 2] = dnz;
            b[72 + c] = dny;
            b[72 + c + 1] = dnx;
            b[96 + c + 1] = dnz;
            b[96 + c + 2] = dny;
            b[120 + c] = dnz;
            b[120 + c + 2] = dnx;
        }
        Ok(GaussData {
            xi: gx,
            eta: gy,
            zeta: gz,
            det,
            b,
        })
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
    fn stiffness_signature(&self) -> u64 {
        crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.material.e)
            .f64(self.material.nu)
            .f64(self.material.fy)
            .f64(self.material.h)
            .str(&format!("{:?}", *self.committed.borrow()))
            .str(&format!("{:?}", *self.trial.borrow()))
            .str(&format!("{:?}", *self.stress.borrow()))
            .str(&format!("{:?}", *self.tangent_cache.borrow()))
            .str(&format!("{:?}", *self.strain_cache.borrow()))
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
        &[0, 1, 2]
    }

    /// `ndf == 6` 时实体结点没有转动自由度，转动分量 `[3,4,5]` 精确无刚度；
    /// `ndf == 3` 时没有转动分量，返回空（与 `hex8` 同口径）。
    fn suppressed_global_comps(&self, _ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        Ok(if ndf == 6 { vec![3, 4, 5] } else { Vec::new() })
    }

    /// 材料非线性实体：进非线性静力 / 弧长法，其余路径由模型门禁显式拒绝。
    fn is_material_solid(&self) -> bool {
        true
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        let data = self.gauss_data(ctx)?;
        let u = ctx.local_u();
        let committed = self.committed.borrow().clone();
        let mut trial = vec![J2State::default(); 8];
        let mut stress = vec![[0.0f64; 6]; 8];
        let mut tangent = vec![[0.0f64; 36]; 8];
        let mut strains = vec![[0.0f64; 6]; 8];
        for (g, gp) in data.iter().enumerate() {
            let strain = strain_from_b(&gp.b, &u);
            let (sig, _d, next) = self.material.return_map(&strain, &committed[g]);
            trial[g] = next;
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
        for (g, gp) in data.iter().enumerate() {
            let b = &gp.b;
            let d = &dep[g];
            // db = D_ep·B（6×24）：先算一次，K = Bᵀ·db —— 与 `hex8_tl` 的
            // `B_Lᵀ(D·B_L)` 同一优化，把内层 6×6 循环提到最外层（约 5× 快）。
            let mut db = [0.0f64; 6 * 24];
            for r in 0..6 {
                for c in 0..24 {
                    let mut s = 0.0;
                    for q in 0..6 {
                        s += d[r * 6 + q] * b[q * 24 + c];
                    }
                    db[r * 24 + c] = s;
                }
            }
            for a in 0..24 {
                // f_int = Bᵀσ
                let mut sf = 0.0;
                for r in 0..6 {
                    sf += b[r * 24 + a] * stress[g][r];
                }
                f[a] += sf * gp.det;
                // K = Bᵀ db
                for c in 0..24 {
                    let mut s = 0.0;
                    for r in 0..6 {
                        s += b[r * 24 + a] * db[r * 24 + c];
                    }
                    k[a * 24 + c] += s * gp.det;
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
        *self.strain_cache.borrow_mut() = vec![[0.0; 6]; 8];
        let elastic = d_solid(self.material.e, self.material.nu);
        *self.tangent_cache.borrow_mut() = vec![elastic; 8];
    }

    fn reset(&self) {
        *self.committed.borrow_mut() = vec![J2State::default(); 8];
        *self.trial.borrow_mut() = vec![J2State::default(); 8];
        *self.stress.borrow_mut() = vec![[0.0; 6]; 8];
        *self.strain_cache.borrow_mut() = vec![[0.0; 6]; 8];
        let elastic = d_solid(self.material.e, self.material.nu);
        *self.tangent_cache.borrow_mut() = vec![elastic; 8];
    }

    /// 8 个 Gauss 点的 `(εp, εp_tensor[6])`，共 56 个 f64。
    ///
    /// 应力与切线是由总应变和这些内变量算出来的，不属于需要保存的状态；
    /// 恢复时重新 `set_trial` 即可。
    fn export_stage_state(&self) -> Option<Vec<f64>> {
        let committed = self.committed.borrow();
        let mut values = Vec::with_capacity(8 * 7);
        for state in committed.iter() {
            values.push(state.eps_p);
            values.extend_from_slice(&state.eps_p_tensor);
        }
        Some(values)
    }

    fn import_stage_state(&self, state: &[f64]) -> Result<()> {
        if state.len() != 8 * 7 {
            return Err(FemError::Dimension(format!(
                "hex8_j2 {} 的内变量状态长度应为 56（8 个 Gauss 点 × 7），实际 {}",
                self.id,
                state.len()
            )));
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 {} 的内变量状态含非有限值",
                self.id
            )));
        }
        let mut imported = vec![J2State::default(); 8];
        for (g, point) in imported.iter_mut().enumerate() {
            let eps_p = state[g * 7];
            if eps_p < 0.0 {
                return Err(FemError::Invalid(format!(
                    "hex8_j2 {} 的第 {} 个 Gauss 点等效塑性应变 εp 必须非负，实际 {eps_p}",
                    self.id,
                    g + 1
                )));
            }
            point.eps_p = eps_p;
            point
                .eps_p_tensor
                .copy_from_slice(&state[g * 7 + 1..g * 7 + 7]);
        }
        *self.committed.borrow_mut() = imported.clone();
        *self.trial.borrow_mut() = imported;
        // 试探应力/切线缓存只对上一次 set_trial 的位移有效；导入后清空，
        // 等下一次 set_trial 用同一份已提交状态重算。切线缓存仍保留弹性 D，
        // 以维持"未 set_trial 时按弹性刚度做零刚度判定"的既有契约。
        *self.stress.borrow_mut() = vec![[0.0; 6]; 8];
        *self.strain_cache.borrow_mut() = vec![[0.0; 6]; 8];
        let elastic = d_solid(self.material.e, self.material.nu);
        *self.tangent_cache.borrow_mut() = vec![elastic; 8];
        Ok(())
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; 24];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let total = self.density * self.volume(ctx)? * g;
        for i in 0..8 {
            f[3 * i + 2] -= total / 8.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; 24];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let total = self.density * self.volume(ctx)?;
        for i in 0..8 {
            for c in 0..3 {
                m[3 * i + c] += total / 8.0;
            }
        }
        Ok(m)
    }

    /// 实体单元只接受 `ndf = 3`（纯实体）或 `ndf = 6`（与框架/壳混合），
    /// 与 `hex8` / `hex8_tl` 同一约定。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        if !matches!(model.ndf, 3 | 6) {
            return Err(FemError::Invalid(format!(
                "hex8_j2 {} 需要模型 ndf = 3（纯实体，每结点 u,v,w）或 6（实体与框架/壳\
                 混合的 3D 模型），当前模型 ndf = {}：ndf = 4/5 无法表达实体的平动\
                 或与框架混合的转动分量，实体单元不能装配到该模型",
                self.id, model.ndf
            )));
        }
        Ok(())
    }

    /// **应力恢复**：用**已提交塑性状态**重做返回映射（不是弹性预测 `D·ε`）。
    ///
    /// 对每个 Gauss 点取 `return_map(ε(u), last_base)`：
    ///
    /// * `last_base` = 最近一次 `set_trial` 的起点状态（该增量步开始时的已提交
    ///   状态）。传入非线性求解的**收敛位移**时，结果与单元内力使用的应力
    ///   **逐位相同**（同一函数、同一输入）；
    /// * 同时输出 `equivalent_plastic_strain = eps_p`（该点的等效塑性应变，
    ///   弹性点 = 0）。
    ///
    /// 退化 Jacobian 显式报 `DEGENERATE_ELEMENT`（点名单元）。
    fn recover_solid_stress(&self, ctx: &ElemCtx) -> Result<Option<SolidElementStress>> {
        let data = self.gauss_data(ctx)?;
        let u = ctx.local_u();
        if u.len() != 24 {
            return Err(FemError::Dimension(format!(
                "hex8_j2 {} 的自由度数 {} 与 24 不符",
                self.id,
                u.len()
            )));
        }
        // 用**已提交**塑性状态做 `σ = return_map(ε(u), committed)`：对收敛位移，
        // 返回映射是幂等的（`σ_tr = D:(ε − εp)`，且 `q = fy + H·εp`），因此结果
        // 与单元内力使用的应力一致（差别仅来自不同求和顺序的舍入，~1e-16 相对）。
        let committed = self.committed.borrow().clone();
        let mut points = Vec::with_capacity(data.len());
        for (g, gp) in data.iter().enumerate() {
            let strain = strain_from_b(&gp.b, &u);
            let (sigma, _, next) = self.material.return_map(&strain, &committed[g]);
            points.push(SolidStressPoint {
                xi: gp.xi,
                eta: gp.eta,
                zeta: gp.zeta,
                sigma,
                von_mises: von_mises(&sigma),
                equivalent_plastic_strain: Some(next.eps_p),
            });
        }
        // 参数原点 (0,0,0) 的代表点（与 `hex8` 的 centroid 同口径：在原点取 `B`）。
        // ⚠️ 中心点没有独立的内变量（塑性状态只在 8 个 Gauss 点上），代表状态取
        // 8 个 Gauss 点状态的**分量算术平均** —— 均匀应变下（如单轴 patch）与任意
        // Gauss 点完全相同，非均匀塑性区里它是**代表状态**，不是某个点的精确值。
        let gp0 = self.b_at(ctx, 0.0, 0.0, 0.0)?;
        let strain0 = strain_from_b(&gp0.b, &u);
        let (sigma0, _, eps0) = self.material.return_map(&strain0, &mean_state(&committed));
        Ok(Some(SolidElementStress {
            element: self.id,
            kind: SolidElementKind::Hex8J2,
            points,
            centroid: SolidStressPoint {
                xi: 0.0,
                eta: 0.0,
                zeta: 0.0,
                sigma: sigma0,
                von_mises: von_mises(&sigma0),
                equivalent_plastic_strain: Some(eps0.eps_p),
            },
        }))
    }
}

/// 8 个 Gauss 点状态的**分量算术平均**（centroid 的代表状态；见
/// [`Hex8J2::recover_solid_stress`]）。
fn mean_state(states: &[J2State]) -> J2State {
    let n = states.len().max(1) as f64;
    let mut out = J2State::default();
    for s in states {
        out.eps_p += s.eps_p / n;
        for (o, &v) in out.eps_p_tensor.iter_mut().zip(s.eps_p_tensor.iter()) {
            *o += v / n;
        }
    }
    out
}

/// 未使用的弹性矩阵引用（保留给未来 mixed 形式）。
#[allow(dead_code)]
fn elastic_reference(e: f64, nu: f64) -> [f64; 36] {
    d_solid(e, nu)
}
