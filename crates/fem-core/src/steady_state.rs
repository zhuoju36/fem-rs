//! **稳态谐波（频域）求解**：对给定频率点求
//! `(K(ω) − ω²M + iωC(ω)) U = F(ω)`。
//!
//! * 实/虚部约定：`u(t) = Re[U e^{iωt}]`，`ω = 2πf`；
//! * 复矩阵用**实数增广系统** `[[A, −B],[B, A]]` 求解（非对称，用通用稀疏 LU）；
//! * 单元属性：默认 `K = Element::elastic_stiffness`、`C = Element::damping`；
//!   若单元 `frequency_response(ctx, f)` 返回 `Some((K,C))`（Link 的
//!   `frequencyDependent`）则使用该频率的 6×6 矩阵；
//! * 可选 Rayleigh 阻尼：`C += α_M M + β_R K(ω)`；
//! * 荷载：`loads` 为同相位（实部）节点荷载幅值；`patterns` 中
//!   `Constant(v)` 在任意频率取实幅值 `v`，`Trig{amp,period,phase}`（与时程同口径
//!   `amp·sin(2πt/T + φ) = Re[amp·e^{i(φ−π/2)}·e^{iωt}]`）只在其自振频率 `1/period`
//!   处取复幅值 `(amp·sin φ, −amp·cos φ)`；其它波形不是简谐荷载，显式拒绝；
//! * 地面运动：同样解释为基底加速度复幅值 `A_g(ω)`，荷载 `−M r A_g`。

use web_time::Instant;

use crate::analysis::{assemble_for_modal_with_reference, Loads};
use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;
use crate::transient::{GroundMotion, LoadPattern, TimeSeries};

/// 稳态谐波选项。
#[derive(Debug, Clone, Default)]
pub struct SteadyStateOptions {
    /// Rayleigh 质量阻尼系数
    pub rayleigh_mass: f64,
    /// Rayleigh 刚度阻尼系数
    pub rayleigh_stiffness: f64,
}

/// 单个频率点的结果。
#[derive(Debug, Clone)]
pub struct SteadyStatePoint {
    /// 频率（Hz）
    pub frequency: f64,
    /// 位移复幅值实部（总自由度数）
    pub displacement_real: Vec<f64>,
    /// 位移复幅值虚部
    pub displacement_imag: Vec<f64>,
    /// 速度复幅值实部
    pub velocity_real: Vec<f64>,
    /// 速度复幅值虚部
    pub velocity_imag: Vec<f64>,
    /// 加速度复幅值实部
    pub acceleration_real: Vec<f64>,
    /// 加速度复幅值虚部
    pub acceleration_imag: Vec<f64>,
    /// 位移幅值
    pub displacement_amplitude: Vec<f64>,
    /// 位移相位（rad，`atan2(imag, real)`）
    pub displacement_phase: Vec<f64>,
}

/// 稳态谐波结果。
#[derive(Debug, Clone)]
pub struct SteadyStateResult {
    /// 各频率点结果（顺序与输入频率一致）
    pub points: Vec<SteadyStatePoint>,
    /// 分析耗时（ms）
    pub total_ms: f64,
}

/// 求解稳态谐波响应。
#[allow(clippy::too_many_lines)]
pub fn solve_steady_state(
    model: &Model,
    loads: &Loads,
    patterns: &[LoadPattern],
    ground_motion: Option<&GroundMotion>,
    frequencies: &[f64],
    opts: &SteadyStateOptions,
) -> Result<SteadyStateResult> {
    if frequencies.is_empty() {
        return Err(FemError::InvalidOptions(
            "稳态谐波：frequencies 不能为空".into(),
        ));
    }
    for &f in frequencies {
        if !f.is_finite() || f < 0.0 {
            return Err(FemError::InvalidOptions(format!(
                "稳态谐波：频率必须为有限非负数，实际 {f}"
            )));
        }
    }
    if !opts.rayleigh_mass.is_finite() || !opts.rayleigh_stiffness.is_finite() {
        return Err(FemError::InvalidOptions(
            "稳态谐波：Rayleigh 阻尼系数必须有限".into(),
        ));
    }
    let t0 = Instant::now();
    // 与时程/非线性时程口径一致：纯板/膜与实体单元暂未做频域动力基准，显式拒绝。
    model.ensure_no_plate_or_membrane("稳态谐波分析")?;
    model.ensure_no_tension_membrane("稳态谐波分析")?;
    model.ensure_no_any_solid("稳态谐波分析")?;
    // 复用模态装配的自由自由度/集中质量口径（同时拒绝 MPC / 节点局部轴）。
    let asm = assemble_for_modal_with_reference(model, None)?;
    if asm.rot.iter().any(|r| r.is_some()) {
        return Err(FemError::NotImplementedOwned(
            "稳态谐波暂不支持带自动局部基的倾斜节点".into(),
        ));
    }
    let n_full = model.n_dofs();
    let nf = asm.n_free;
    if nf == 0 {
        return Err(FemError::Invalid("稳态谐波：没有自由自由度".into()));
    }
    let mut free_of = vec![usize::MAX; n_full];
    for (i, &gi) in asm.free_global.iter().enumerate() {
        free_of[gi] = i;
    }
    // 节点弹簧刚度（自由自由度上）
    let mut springs = vec![0.0f64; nf];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let k = model.spring_stiffness(pos, c);
            if k == 0.0 {
                continue;
            }
            let gi = model.dof_index(pos, c);
            if free_of[gi] != usize::MAX {
                springs[free_of[gi]] += k;
            }
        }
    }

    // ---- 荷载模式 → 自由自由度
    let mut pat_dof: Vec<Option<usize>> = Vec::with_capacity(patterns.len());
    for p in patterns {
        let pos = model.node_pos(p.node)?;
        if p.comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "荷载分量 {} 超出 ndf {}",
                p.comp, model.ndf
            )));
        }
        let gi = model.dof_index(pos, p.comp);
        pat_dof.push(if free_of[gi] == usize::MAX {
            None
        } else {
            Some(free_of[gi])
        });
    }
    // ---- 地面运动
    let ground = match ground_motion {
        None => None,
        Some(gm) => {
            if gm.comp >= model.ndf {
                return Err(FemError::Dimension(format!(
                    "地面运动方向 comp={} 超出模型 ndf={}",
                    gm.comp, model.ndf
                )));
            }
            if gm.comp > GroundMotion::MAX_TRANSLATIONAL_COMP {
                return Err(FemError::InvalidOptions(format!(
                    "地面运动只支持平动方向 comp ∈ {{0,1,2}}，收到 {}",
                    gm.comp
                )));
            }
            if model.ndf == 3 && model.dim() == 2 && gm.comp == 2 {
                return Err(FemError::InvalidOptions(
                    "地面运动只支持平动方向：2D 模型 comp=2 是 θz 转角".into(),
                ));
            }
            let dofs: Vec<usize> = (0..nf)
                .filter(|&i| asm.free_global[i] % model.ndf == gm.comp && asm.mass[i] > 0.0)
                .collect();
            if dofs.is_empty() {
                return Err(FemError::Invalid(format!(
                    "地面运动 {} 方向没有质量",
                    gm.direction()
                )));
            }
            Some((dofs, &gm.series))
        }
    };

    let zero_u = vec![0.0; n_full];
    let mut points = Vec::with_capacity(frequencies.len());
    for &f in frequencies {
        let omega = 2.0 * std::f64::consts::PI * f;
        // K、C（自由自由度，完整对称）
        let mut kcoo = CooAssembler::new(nf);
        let mut ccoo = CooAssembler::new(nf);
        for el in &model.elements {
            let coords = model.element_coords(el.as_ref())?;
            let dof_index = model.element_dof_indices(el.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &zero_u,
                dof_index: &dof_index,
            };
            let (k, c) = if let Some((k, c)) = el.frequency_response(&ctx, f)? {
                (k, c)
            } else {
                let k = el.elastic_stiffness(&ctx)?;
                let c = if el.has_damping() {
                    el.damping(&ctx)?
                } else {
                    vec![0.0; dof_index.len() * dof_index.len()]
                };
                (k, c)
            };
            let nl = dof_index.len();
            if k.len() != nl * nl || c.len() != nl * nl {
                return Err(FemError::Dimension(format!(
                    "element {} returned inconsistent frequency matrices",
                    el.id()
                )));
            }
            for a in 0..nl {
                let ra = free_of[dof_index[a]];
                if ra == usize::MAX {
                    continue;
                }
                for b in 0..nl {
                    let rb = free_of[dof_index[b]];
                    if rb == usize::MAX {
                        continue;
                    }
                    let kv = k[a * nl + b];
                    if kv != 0.0 {
                        kcoo.add(ra, rb, kv);
                    }
                    let cv = c[a * nl + b];
                    if cv != 0.0 {
                        ccoo.add(ra, rb, cv);
                    }
                }
            }
        }
        // 节点弹簧
        for (i, &k) in springs.iter().enumerate().take(nf) {
            if k != 0.0 {
                kcoo.add(i, i, k);
            }
        }
        for (i, &m) in asm.mass.iter().enumerate() {
            if opts.rayleigh_mass != 0.0 && m != 0.0 {
                ccoo.add(i, i, opts.rayleigh_mass * m);
            }
        }
        // Rayleigh 刚度项 C += β_R K（K 含弹簧/频变刚度）
        if opts.rayleigh_stiffness != 0.0 {
            for &(r, c, v) in kcoo.entries.iter() {
                ccoo.add(r, c, opts.rayleigh_stiffness * v);
            }
        }

        // F(ω)（自由自由度复向量）
        let mut fr = vec![0.0; nf];
        let mut fi = vec![0.0; nf];
        for (&(node, comp), &v) in loads.iter() {
            let pos = model.node_pos(node)?;
            if comp >= model.ndf {
                return Err(FemError::Dimension(format!(
                    "荷载分量 {comp} 超出 ndf {}",
                    model.ndf
                )));
            }
            let gi = model.dof_index(pos, comp);
            if free_of[gi] != usize::MAX {
                fr[free_of[gi]] += v;
            }
        }
        for (p, dof) in patterns.iter().zip(pat_dof.iter()) {
            let (re, im) = series_complex(&p.series, f)?;
            if let Some(i) = dof {
                fr[*i] += re;
                fi[*i] += im;
            }
        }
        if let Some((dofs, series)) = &ground {
            let (re, im) = series_complex(series, f)?;
            for &i in dofs {
                fr[i] -= asm.mass[i] * re;
                fi[i] -= asm.mass[i] * im;
            }
        }

        // 组装增广系统 [[A,-B],[B,A]]（A=K-ω²M, B=ωC）
        // 注意：kcoo.entries 未去重，必须把 -ω²M 独立按每个自由度减一次，
        // 避免多单元共享节点被重复减去 deg(r) 次质量，或无刚度对角项节点漏减质量。
        let mut aug = CooAssembler::new(2 * nf);
        for &(r, c, v) in kcoo.entries.iter() {
            aug.add(r, c, v);
            aug.add(nf + r, nf + c, v);
        }
        if omega != 0.0 {
            let w2 = omega * omega;
            for (r, &m) in asm.mass.iter().enumerate() {
                if m != 0.0 {
                    let inertia = -w2 * m;
                    aug.add(r, r, inertia);
                    aug.add(nf + r, nf + r, inertia);
                }
            }
        }
        for &(r, c, v) in ccoo.entries.iter() {
            let b = omega * v;
            aug.add(r, nf + c, -b);
            aug.add(nf + r, c, b);
        }
        let (cp, ri, vals) = aug.into_csc();
        // 增广实矩阵非对称（C≠0 时），必须用通用稀疏 LU。
        let mut solver = fem_linalg::SparseSolver::analyze(2 * nf, &cp, &ri)?;
        solver.factorize(&cp, &ri, &vals)?;
        let mut rhs = vec![0.0; 2 * nf];
        rhs[..nf].copy_from_slice(&fr);
        rhs[nf..].copy_from_slice(&fi);
        solver.solve(&mut rhs, 1)?;

        let mut d_r = vec![0.0; n_full];
        let mut d_i = vec![0.0; n_full];
        for i in 0..nf {
            let g = asm.free_global[i];
            d_r[g] = rhs[i];
            d_i[g] = rhs[nf + i];
        }
        let mut v_r = vec![0.0; n_full];
        let mut v_i = vec![0.0; n_full];
        let mut a_r = vec![0.0; n_full];
        let mut a_i = vec![0.0; n_full];
        let mut amp = vec![0.0; n_full];
        let mut phase = vec![0.0; n_full];
        for i in 0..n_full {
            v_r[i] = -omega * d_i[i];
            v_i[i] = omega * d_r[i];
            a_r[i] = -omega * omega * d_r[i];
            a_i[i] = -omega * omega * d_i[i];
            amp[i] = d_r[i].hypot(d_i[i]);
            phase[i] = d_i[i].atan2(d_r[i]);
        }
        points.push(SteadyStatePoint {
            frequency: f,
            displacement_real: d_r,
            displacement_imag: d_i,
            velocity_real: v_r,
            velocity_imag: v_i,
            acceleration_real: a_r,
            acceleration_imag: a_i,
            displacement_amplitude: amp,
            displacement_phase: phase,
        });
    }
    Ok(SteadyStateResult {
        points,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// 时间序列在频率 `f` 处的复幅值（与 `u(t) = Re[U e^{iωt}]` 一致）。
///
/// `TimeSeries::Trig` 在时域定义为 `amp·sin(2πt/T + φ) = Re[amp·e^{i(φ−π/2)}·e^{iωt}]`，
/// 因此其复幅值为 `(amp·sin φ, −amp·cos φ)`。
fn series_complex(s: &TimeSeries, f: f64) -> Result<(f64, f64)> {
    match s {
        TimeSeries::Constant(v) => {
            if !v.is_finite() {
                return Err(FemError::InvalidOptions(
                    "稳态谐波：Constant 荷载幅值必须有限".into(),
                ));
            }
            Ok((*v, 0.0))
        }
        TimeSeries::Trig { amp, period, phase } => {
            if !amp.is_finite() || !period.is_finite() || *period <= 0.0 || !phase.is_finite() {
                return Err(FemError::InvalidOptions(format!(
                    "稳态谐波：Trig 参数无效（amp={amp}, period={period}, phase={phase}，要求全有限且 period > 0）"
                )));
            }
            let fs = 1.0 / period;
            if (f - fs).abs() <= 1e-9 * fs.max(1.0) {
                Ok((amp * phase.sin(), -amp * phase.cos()))
            } else {
                Ok((0.0, 0.0))
            }
        }
        TimeSeries::Linear { .. } | TimeSeries::Table { .. } => Err(FemError::InvalidOptions(
            "稳态谐波只支持简谐荷载：load patterns 请用 Constant（各频率同相位幅值）\
                 或 Trig（仅在其自振频率处生效）；Linear/Table 不是简谐荷载"
                .into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::solve_linear;
    use crate::element::link_extended::LinkEx;
    use crate::model::Model;

    /// 单自由度弹簧-质量-阻尼解析解：`U = F/(k − ω²m + iωc)`。
    #[test]
    fn sdof_matches_analytic() {
        let (k, m, c, force) = (1000.0, 2.0, 5.0, 10.0);
        let mut model = Model::new(6);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        // 节点 1 用 LinkEx 连到固定节点 2（只 U1 有刚度/阻尼/质量）
        model.add_node(2, [0.0, 0.0, 0.0]).unwrap();
        let link = LinkEx::new(1, 1, 2, [k, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_damping([c, 0.0, 0.0, 0.0, 0.0, 0.0])
            .with_mass(2.0 * m);
        model.add_element(Box::new(link)).unwrap();
        model.fix(1, &[1, 2, 3, 4, 5]).unwrap();
        model.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        let mut loads = Loads::new();
        loads.insert((1, 0), force);
        let f = 1.0;
        let r = solve_steady_state(
            &model,
            &loads,
            &[],
            None,
            &[f],
            &SteadyStateOptions::default(),
        )
        .unwrap();
        let omega = 2.0 * std::f64::consts::PI * f;
        let de = k - omega * omega * m;
        let im = omega * c;
        let denom = de * de + im * im;
        let expected_re = force * de / denom;
        let expected_im = -force * im / denom;
        let p = &r.points[0];
        assert!(
            (p.displacement_real[0] - expected_re).abs() < 1e-12,
            "real={} expected={}",
            p.displacement_real[0],
            expected_re
        );
        assert!(
            (p.displacement_imag[0] - expected_im).abs() < 1e-12,
            "imag={} expected={}",
            p.displacement_imag[0],
            expected_im
        );
    }

    #[test]
    fn static_limit_matches_linear_static() {
        // f = 0 的实部应与线性静力一致
        let mut model = Model::new(6);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [0.0, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(LinkEx::new(
                1,
                1,
                2,
                [0.0, 0.0, 1000.0, 0.0, 0.0, 0.0],
            )))
            .unwrap();
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model.fix(2, &[0, 1, 3, 4, 5]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 2), 100.0);
        let ls = solve_linear(&model, &loads).unwrap();
        let r = solve_steady_state(
            &model,
            &loads,
            &[],
            None,
            &[0.0],
            &SteadyStateOptions::default(),
        )
        .unwrap();
        assert!((r.points[0].displacement_real[8] - ls.displacements[8]).abs() < 1e-12);
        assert!(r.points[0].displacement_imag[8].abs() < 1e-12);
    }
}
