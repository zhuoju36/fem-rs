//! 时程分析的**支座反力恢复**。
//!
//! 静力支持反力的口径是“约束自由度上的内力 − 外力”。时程还多出阻尼/惯性
//! 项，但固定支座上的**相对**速度、加速度恒为零；因此只需要在约束自由度上
//! 取：
//!
//! ```text
//!   R_d = f_int,d + f_damp,d + αM·v_d + βK·v_d + M_d·a_g,d − F_applied,d
//! ```
//!
//! * `f_int` 来自恢复出的单元端力（含初应变/几何初力）；
//! * `f_damp` 由非线性单元的 `damping_force` 与常数阻尼矩阵 `C·v` 两部分组成
//!   （与求解器的 `fdamp + c0·v` 同口径）；
//! * `βK·v` 用弹性/有效刚度的约束行计算（与求解器 Rayleigh 刚度阻尼同口径）；
//! * `αM·v_d` 在固定自由度上 `v_d = 0`，但保留质量项给地基运动；
//! * `M_d a_g` 是地面运动在固定自由度上的惯性力；求解器只把它施加到自由
//!   自由度，但反力必须包含固定自由度上集中质量被地基带着加速的那一份；
//! * 弹簧支座的动态反力同时计入弹性项与 Rayleigh 刚度阻尼项：`R = −(k·u + β_R·k·v)`
//!   （在 HHT-α 下同样按 `(1+α)·(·)_n − α·(·)_{n−1}` 合成，与求解器一致）。
//!
//! 线性时程按每个时间帧的瞬时平衡恢复反力；非线性时程通过 [`compose_hht_reactions`]
//! 严格按 HHT-α 历史权重合成。

use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::Model;
use crate::transient::{GroundMotion, LoadPattern};

/// 弹簧支座在当前帧的动态支承力 `k_s·u + β_R·k_s·v`（结构作用在弹簧支座上的力）。
///
/// 求解器把节点弹簧刚度 `k_s` 计入弹性刚度矩阵 `K`，因此在 Rayleigh 刚度阻尼
/// `β_R·K·v` 存在时，弹簧支座同时传递弹性力 `k_s·u` 与阻尼力 `β_R·k_s·v`。
/// `rayleigh_stiffness == 0.0` 时与静力 `k_s·u` 逐位一致。
pub(crate) fn spring_dynamic_force_vector(
    model: &Model,
    u: &[f64],
    v: &[f64],
    rayleigh_stiffness: f64,
) -> Vec<f64> {
    let n = model.n_dofs();
    let mut out = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let ks = model.spring_stiffness(pos, c);
            if ks != 0.0 {
                let d = model.dof_index(pos, c);
                out[d] = if rayleigh_stiffness == 0.0 {
                    ks * u[d]
                } else {
                    ks * u[d] + rayleigh_stiffness * ks * v[d]
                };
            }
        }
    }
    out
}

/// 固定约束与弹簧支座的自由度掩码（长度 = 总自由度数）。
pub(crate) fn support_masks(model: &Model) -> (Vec<bool>, Vec<bool>) {
    let n = model.n_dofs();
    let mut fixed = vec![false; n];
    let mut spring = vec![false; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let d = model.dof_index(pos, c);
            if model.constraint_value(pos, c).is_some() {
                fixed[d] = true;
            }
            if model.has_spring(pos, c) {
                spring[d] = true;
            }
        }
    }
    (fixed, spring)
}

/// 计算目标自由度上的施加荷载 `F_applied`（不含地面运动等效惯性力）。
pub(crate) fn external_load_at(
    model: &Model,
    patterns: &[LoadPattern],
    time: f64,
    target: &[bool],
) -> Result<Vec<f64>> {
    if !time.is_finite() {
        return Err(FemError::Invalid(format!(
            "反力恢复：时间 {time} 不是有限数"
        )));
    }
    let mut force = vec![0.0; model.n_dofs()];
    for (k, pattern) in patterns.iter().enumerate() {
        let pos = model.node_pos(pattern.node).map_err(|error| {
            FemError::Invalid(format!(
                "反力恢复：第 {} 个荷载模式的节点 {} 不存在（{error}）",
                k + 1,
                pattern.node
            ))
        })?;
        if pattern.comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "反力恢复：第 {} 个荷载模式的分量 {} 超出 ndf {}",
                k + 1,
                pattern.comp,
                model.ndf
            )));
        }
        let d = model.dof_index(pos, pattern.comp);
        if target[d] {
            force[d] += pattern.series.at(time);
        }
    }
    Ok(force)
}

/// 常数单元阻尼矩阵在目标自由度上的 `C·v`。
///
/// `include_nonlinear_links`：非线性时程的 `c0` 明确排除非线性 Link（其阻尼由
/// `damping_force` 提供），线性时程的 `C` 则包含 Link 的有效线性阻尼。
pub(crate) fn element_damping_matrix_reactions(
    model: &Model,
    v: &[f64],
    target: &[bool],
    include_nonlinear_links: bool,
) -> Result<Vec<f64>> {
    let n = model.n_dofs();
    if v.len() != n {
        return Err(FemError::Dimension(format!(
            "反力恢复：速度长度 {} 与模型自由度数 {n} 不符",
            v.len()
        )));
    }
    let zero_u = vec![0.0; n];
    let mut out = vec![0.0; n];
    for el in &model.elements {
        if !el.has_damping() || (!include_nonlinear_links && el.is_nonlinear_link()) {
            continue;
        }
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &zero_u,
            dof_index: &dof_index,
        };
        let c = el.damping(&ctx)?;
        let nl = dof_index.len();
        if c.len() != nl * nl {
            return Err(FemError::Dimension(format!(
                "反力恢复：单元 {} 返回 {} 个阻尼矩阵元素，期望 {}",
                el.id(),
                c.len(),
                nl * nl
            )));
        }
        let vlocal: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        for a in 0..nl {
            let ga = dof_index[a];
            if !target[ga] {
                continue;
            }
            let mut s = 0.0;
            for b in 0..nl {
                s += c[a * nl + b] * vlocal[b];
            }
            out[ga] += s;
        }
    }
    Ok(out)
}

/// 弹性/有效刚度在目标自由度上的 `K·v`（Rayleigh 刚度阻尼项）。
///
/// 在零位移上下文上调用 `elastic_stiffness`，与会话装配时取的参考弹性刚度
/// 同口径；不使用当前构形下的切线（避免把几何/材料非线性混进阻尼项）。
pub(crate) fn elastic_velocity_reactions(
    model: &Model,
    v: &[f64],
    target: &[bool],
) -> Result<Vec<f64>> {
    elastic_velocity_reactions_with_reference(model, None, v, target)
}

/// 与 [`elastic_velocity_reactions`] 相同，但允许给出**悬链线预加载参考位移**。
///
/// 线性时程的切线刚度在 `u_ref` 处装配；恢复该路径的 Rayleigh 刚度阻尼反力
/// 时，弹性/有效刚度也必须取同一参考构形（含悬链线时与非零 `u_ref` 有关）。
/// 非线性时程的 `K_elastic` 在零位移处装配，传 `None` 即可保持原口径。
pub(crate) fn elastic_velocity_reactions_with_reference(
    model: &Model,
    reference_u: Option<&[f64]>,
    v: &[f64],
    target: &[bool],
) -> Result<Vec<f64>> {
    let n = model.n_dofs();
    if v.len() != n {
        return Err(FemError::Dimension(format!(
            "反力恢复：速度长度 {} 与模型自由度数 {n} 不符",
            v.len()
        )));
    }
    let zero_u;
    let u_ctx: &[f64] = match reference_u {
        Some(reference) => {
            if reference.len() != n {
                return Err(FemError::Dimension(format!(
                    "反力恢复：参考位移长度 {} 与模型自由度数 {n} 不符",
                    reference.len()
                )));
            }
            reference
        }
        None => {
            zero_u = vec![0.0; n];
            &zero_u
        }
    };
    let mut out = vec![0.0; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: u_ctx,
            dof_index: &dof_index,
        };
        let k = el.elastic_stiffness(&ctx)?;
        let nl = dof_index.len();
        if k.len() != nl * nl {
            return Err(FemError::Dimension(format!(
                "反力恢复：单元 {} 返回 {} 个刚度矩阵元素，期望 {}",
                el.id(),
                k.len(),
                nl * nl
            )));
        }
        let vlocal: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        for a in 0..nl {
            let ga = dof_index[a];
            if !target[ga] {
                continue;
            }
            let mut s = 0.0;
            for b in 0..nl {
                s += k[a * nl + b] * vlocal[b];
            }
            out[ga] += s;
        }
    }
    Ok(out)
}

/// 把当前帧/上一帧的固定支座算法残差项按 HHT-α 权重合成反力。
///
/// 记一帧在目标自由度上的动态残差项为
///
/// ```text
///   T_n = f_int,n + C0·v_n + f_damp,nl,n + β_R·K_el·v_n + M·a_g,n − F_applied,n
/// ```
///
/// 求解器 HHT-α 的离散平衡在约束自由度上是
/// `R_n = (1+α)·T_n − α·T_{n−1}`（`n ≥ 1`）；首帧没有上一帧，取 `R_0 = T_0`。
/// `α = 0` 时退化为 `R_n = T_n`（平均加速度 Newmark 在当前帧平衡）。
/// `previous = None` 只允许用于首帧（`R_0 = T_0`）；非首帧且 `α ≠ 0` 时调用方
/// 必须先准备好上一帧历史，否则无法给出严格反力（由恢复入口校验）。
///
/// 弹簧支座同样按求解器 HHT-α 口径合成动态反力：
/// `R_spring,n = −[(1+α)·S_n − α·S_{n−1}]`，其中 `S_n = k_s·u_n + β_R·k_s·v_n`。
pub(crate) fn compose_hht_reactions(
    fixed: &[bool],
    spring: &[bool],
    current: &[f64],
    previous: Option<&[f64]>,
    alpha: f64,
    current_spring_dynamic: &[f64],
    previous_spring_dynamic: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let n = fixed.len();
    for (name, len) in [
        ("spring", spring.len()),
        ("current", current.len()),
        ("spring_dynamic", current_spring_dynamic.len()),
    ] {
        if len != n {
            return Err(FemError::Dimension(format!(
                "反力恢复：{name} 长度 {len} 与总自由度数 {n} 不符"
            )));
        }
    }
    if !alpha.is_finite() || !(-1.0 / 3.0..=0.0).contains(&alpha) {
        return Err(FemError::InvalidOptions(format!(
            "反力恢复：HHT alpha 必须在 [-1/3, 0] 内，实际 {alpha}"
        )));
    }
    if let Some(prev) = previous {
        if prev.len() != n {
            return Err(FemError::Dimension(format!(
                "反力恢复：上一帧残差长度 {} 与总自由度数 {n} 不符",
                prev.len()
            )));
        }
    }
    if let Some(prev_s) = previous_spring_dynamic {
        if prev_s.len() != n {
            return Err(FemError::Dimension(format!(
                "反力恢复：上一帧弹簧动态力长度 {} 与总自由度数 {n} 不符",
                prev_s.len()
            )));
        }
    }
    let mut reactions = vec![0.0; n];
    for d in 0..n {
        if fixed[d] {
            reactions[d] = match previous {
                Some(prev) => (1.0 + alpha) * current[d] - alpha * prev[d],
                None => current[d],
            };
        } else if spring[d] {
            reactions[d] = -match previous_spring_dynamic {
                Some(prev_s) => (1.0 + alpha) * current_spring_dynamic[d] - alpha * prev_s[d],
                None => current_spring_dynamic[d],
            };
        }
    }
    Ok(reactions)
}

/// 非线性单元在当前状态/速度下的阻尼力在目标自由度上的贡献。
///
/// 调用前单元必须已处于目标状态（`set_trial` 后的试探/已提交状态）与目标速度；
/// 本函数按局部速度重新调用 `set_velocity`，再取 `damping_force`。
pub(crate) fn nonlinear_damping_force_reactions(
    model: &Model,
    u: &[f64],
    v: &[f64],
    target: &[bool],
) -> Result<Vec<f64>> {
    let n = model.n_dofs();
    if u.len() != n || v.len() != n {
        return Err(FemError::Dimension(format!(
            "反力恢复：位移/速度长度与模型自由度数 {n} 不符"
        )));
    }
    let mut out = vec![0.0; n];
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref())?;
        let dof_index = model.element_dof_indices(el.as_ref())?;
        let vlocal: Vec<f64> = dof_index.iter().map(|&d| v[d]).collect();
        el.set_velocity(&vlocal);
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let fd = el.damping_force(&ctx)?;
        if fd.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "反力恢复：单元 {} 返回 {} 个阻尼力，期望 {}",
                el.id(),
                fd.len(),
                dof_index.len()
            )));
        }
        for (a, &d) in dof_index.iter().enumerate() {
            if target[d] {
                out[d] += fd[a];
            }
        }
    }
    Ok(out)
}

/// 地面运动在目标自由度上由集中质量产生的惯性项 `M_d·a_g(t)`。
///
/// `mass_full` 是**全自由度**集中质量（含固定/弹簧自由度）；只有与地面运动
/// 同平动分量、且质量非零的目标自由度才加。
pub(crate) fn ground_motion_mass_reactions(
    model: &Model,
    ground_motion: Option<&GroundMotion>,
    time: f64,
    mass_full: &[f64],
    target: &[bool],
) -> Result<Vec<f64>> {
    let n = model.n_dofs();
    if mass_full.len() != n {
        return Err(FemError::Dimension(format!(
            "反力恢复：全质量长度 {} 与模型自由度数 {n} 不符",
            mass_full.len()
        )));
    }
    let mut out = vec![0.0; n];
    let Some(gm) = ground_motion else {
        return Ok(out);
    };
    if gm.comp >= model.ndf {
        return Err(FemError::Dimension(format!(
            "反力恢复：地面运动方向 comp={} 超出模型 ndf={}",
            gm.comp, model.ndf
        )));
    }
    if gm.comp > GroundMotion::MAX_TRANSLATIONAL_COMP {
        return Err(FemError::InvalidOptions(format!(
            "反力恢复：地面运动方向 comp={} 不是平动分量",
            gm.comp
        )));
    }
    if model.ndf == 3 && model.dim() == 2 && gm.comp == 2 {
        return Err(FemError::InvalidOptions(
            "反力恢复：2D 框架模型（ndf=3, dim=2）中 comp=2 是 θz 转角，不能作为地面运动方向"
                .into(),
        ));
    }
    gm.series.validate()?;
    if !time.is_finite() {
        return Err(FemError::Invalid(format!(
            "反力恢复：时间 {time} 不是有限数"
        )));
    }
    let ag = gm.series.at(time);
    for (d, &is_target) in target.iter().enumerate() {
        if is_target && d % model.ndf == gm.comp && mass_full[d] != 0.0 {
            out[d] += mass_full[d] * ag;
        }
    }
    Ok(out)
}

/// 合成一个时间帧的支座反力向量。
///
/// 固定自由度用动态平衡；弹簧自由度取 `−(k_s·u + β_R·k_s·v)`；其余为 0。
#[allow(clippy::too_many_arguments)]
pub(crate) fn compose_dynamic_reactions(
    fixed: &[bool],
    spring: &[bool],
    f_int: &[f64],
    damping_matrix: &[f64],
    nonlinear_damping: &[f64],
    rayleigh_stiffness_v: &[f64],
    ground_mass: &[f64],
    f_external: &[f64],
    spring_dynamic_forces: &[f64],
) -> Result<Vec<f64>> {
    let n = fixed.len();
    for (name, len) in [
        ("spring", spring.len()),
        ("f_int", f_int.len()),
        ("damping_matrix", damping_matrix.len()),
        ("nonlinear_damping", nonlinear_damping.len()),
        ("rayleigh_stiffness_v", rayleigh_stiffness_v.len()),
        ("ground_mass", ground_mass.len()),
        ("f_external", f_external.len()),
        ("spring_dynamic_forces", spring_dynamic_forces.len()),
    ] {
        if len != n {
            return Err(FemError::Dimension(format!(
                "反力恢复：{name} 长度 {len} 与总自由度数 {n} 不符"
            )));
        }
    }
    let mut reactions = vec![0.0; n];
    for d in 0..n {
        if fixed[d] {
            reactions[d] = f_int[d]
                + damping_matrix[d]
                + nonlinear_damping[d]
                + rayleigh_stiffness_v[d]
                + ground_mass[d]
                - f_external[d];
        } else if spring[d] {
            reactions[d] = -spring_dynamic_forces[d];
        }
    }
    Ok(reactions)
}
