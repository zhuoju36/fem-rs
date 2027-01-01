//! 分析类型。
//!
//! 本阶段实现：**静力线性**（含端部释放凝聚、自重、集中质量）。
//! 后续阶段在此基础上扩展：特征值（P3）、非线性静力（P4）、瞬态动力（P6）。

use std::collections::{HashMap, HashSet};

use web_time::Instant;

use crate::assembly::CooAssembler;
use crate::element::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};
use crate::mpc::MpcReduction;

/// 荷载集合：`(节点号, 自由度分量) -> 荷载值`。
///
/// **方向口径**：`(node, comp)` 与数值始终是**全局**分量 —— 即使结点设了局部
/// 坐标轴（[`crate::model::Model::set_node_axes`]），结点荷载也**不**按局部系
/// 解释；装配时内核把它转成局部右端项（`f_local = R·f_global`），
/// `LinearResult::displacements` / `reactions` 仍按全局分量输出。
///
/// ⚠️ 这是 `HashMap`：`insert` 是**覆盖**。要在同一自由度上表达多个来源的
/// 荷载之和（内核装配口径就是 `f_applied[d] += value`），必须用
/// `*loads.entry(key).or_insert(0.0) += v`，不要连续 `insert` 两次。
/// wasm 绑定层的 `addLoad` 就是累加、`setLoad` 才是覆盖，见
/// `crates/fem-wasm/src/lib.rs`。
pub type Loads = HashMap<(u32, usize), f64>;

/// 各阶段耗时（毫秒）。
///
/// 用于性能基线与瓶颈定位；wasm32 上使用 `web-time`（native 自动回退 std）。
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    /// 单元遍历与 COO 装配
    pub assembly_ms: f64,
    /// 约束处理 + COO→CSC
    pub csc_ms: f64,
    /// 稀疏 LU 符号分析（COLAMD 排序 + 结构指纹）
    pub symbolic_ms: f64,
    /// 稀疏 LU 数值分解
    pub numeric_ms: f64,
    /// 回代求解
    pub solve_ms: f64,
    /// 总耗时
    pub total_ms: f64,
    /// 系数矩阵非零元数（CSC）
    pub nnz: usize,
    /// 分解后的填充率（(nnz_L + nnz_U) / nnz_A）
    pub fill_ratio: f64,
    /// 迭代法：Krylov 迭代次数（直接法为 0）
    pub iterations: usize,
    /// 迭代法：达到的相对残差（直接法为 0）
    pub relative_residual: f64,
}

/// 单元**局部端力**（每个单元一条）。
///
/// ## 符号约定（与内核其余部分一致，务必先读）
///
/// `local` 与 [`crate::element::Element::tangent`] 返回的内力向量 `f_int` **同号**：
///
/// ```text
///   local = T · f_int,   f_int = K·u − f_equiv      （T = 单元全局→局部变换）
/// ```
///
/// 即局部端力是**节点作用在单元上的力/力矩**（与位移同向）。由此：
///
/// * **单元作用在节点上的力** = `−local`（再变换回全局）；
/// * **自由节点平衡**：`Σ(相邻单元的 f_int) = 外荷载 F_ext`；
/// * **支座反力**：`R = Σ f_int − F_applied`（见 [`LinearResult::reactions`]）。
///
/// `local` 的长度 = 该单元局部自由度数（`Element::n_local()`），顺序与
/// [`ElemCtx::local_u`] 完全一致（节点顺序 × `comps()` 升序）。
///
/// ## frame2d：6 元组，顺序 `[u1, v1, θ1, u2, v2, θ2]`
///
/// | 下标 | 端力 | 物理含义 | 与截面内力（图值）的关系 |
/// |------|------|----------|--------------------------|
/// | 0 | `N1` | 节点1 沿局部 x 的力 | 轴力 `N = −local[0]`（拉为正） |
/// | 1 | `V1` | 节点1 沿局部 y 的力 | 左端剪力 `V = +local[1]`（`V = dM/dx` 约定） |
/// | 2 | `M1` | 节点1 的力矩（逆时针为正） | 左端弯矩 `M₁ = −local[2]`（下缘受拉为正） |
/// | 3 | `N2` | 节点2 沿局部 x 的力 | `N = +local[3]` |
/// | 4 | `V2` | 节点2 沿局部 y 的力 | 右端剪力 `V = −local[4]` |
/// | 5 | `M2` | 节点2 的力矩（逆时针为正） | 右端弯矩 `M₂ = +local[5]` |
///
/// 例：水平悬臂梁（固定节点1）端部受向下集中力 `P`，则
/// `local[1] = +P`、`local[2] = +P·L`、`local[4] = −P`、其余为 0；
/// 对应轴力 0、左端剪力 `+P`、左端弯矩 `−P·L`（上缘受拉的负弯矩）。
///
/// ## frame3d：12 元组，顺序 `[u1,v1,w1,rx1,ry1,rz1,u2,v2,w2,rx2,ry2,rz2]`
///
/// | 下标 | 端力 | 物理含义 |
/// |------|------|----------|
/// | 0 / 6 | 轴力端力 | `N = −local[0] = +local[6]`（拉为正） |
/// | 1 / 7 | 局部 y 向端力 | 绕 z 弯曲的剪力 |
/// | 2 / 8 | 局部 z 向端力 | 绕 y 弯曲的剪力 |
/// | 3 / 9 | 绕局部 x 的端力矩 | `T = −local[3] = +local[9]`（扭矩） |
/// | 4 / 10 | 绕局部 y 的端力矩 | 绕 y 弯曲的端弯矩（右手定则，+y 为正） |
/// | 5 / 11 | 绕局部 z 的端力矩 | 绕 z 弯曲的端弯矩（右手定则，+z 为正） |
///
/// 3D 端弯矩的符号就按**局部坐标轴右手定则**理解（不同弯曲平面内"正负"的
/// 物理含义不同），承载力验算请取绝对值并配合轴力符号；2D 另有上表的
/// "下缘受拉为正"图值约定。
///
/// ## 共旋梁柱 / 共旋桁架：**目标构形（变形后）局部坐标系**
///
/// `Frame3DCorotational`（12 元组，分量顺序/符号同上表 frame3d）与
/// `Frame2DCorotational`（6 元组，同上表 frame2d）以及 `TrussCorotational`
/// （`2·ndim` 元组）按**目标构形局部轴**输出端力：
///
/// * 局部 `u` 轴沿当前弦 `(x₂ − x₁)/l`；3D 梁柱的 `v/w` 由初始三轴随
///   共旋刚性旋转 `R_r`（初始 `e1₀` → 当前弦的最短旋转）得到，不含端部相对
///   扭转（扭转由 `θ̄x` 度量）；3D 共旋桁架的 `v/w` 按目标构形坐标的 SAP2000
///   框架规则构造；2D 的 `v` 为 `u` 逆时针转 90°；
/// * `local = T·f_global`，`T` 的每行是变形后局部轴在全局坐标中的方向余弦
///   （可由 `Element::local_end_axes` / 各单元的 `deformed_triad` /
///   `deformed_axes` 取得）；反向 `f_global = Tᵀ·local`；
/// * 符号约定与线性框架相同（节点作用在单元上的力；`N = −local[0]`，拉为正）。
///   小变形极限下与线性 `Frame3D`（Euler–Bernoulli）/`Frame2D` 的局部端力一致；
/// * 共旋单元无分布荷载，因此两端轴力/剪力自平衡。
///
/// ## 线性桁架 / 索 / 壳 / 实体
///
/// 这些单元没有独立的局部转角坐标，`local` 就是**全局节点分量**下的端力
/// （长度仍等于该单元自由度数）。线性桁架轴力可由 `local` 与方向余弦得到：
/// `N = local[nc+c]·c`（`c` 为杆轴方向余弦）。
#[derive(Debug, Clone)]
pub struct ElementForces {
    /// 单元编号（`Element::id()`）
    pub element_id: u32,
    /// 局部端力（长度 = 该单元局部自由度数，顺序同 `ElemCtx::local_u`）
    pub local: Vec<f64>,
}

/// 恢复所有单元的**局部端力**，并顺带给出全局内力向量。
///
/// 返回 `(f_internal, element_forces)`：
///
/// * `f_internal` —— 按全局自由度累加的 `f_int = K·u − f_equiv`（用于反力/平衡校核）；
/// * `element_forces` —— 按模型中的单元顺序（`Model::elements`）逐单元给出局部端力。
///
/// 端力的符号约定见 [`ElementForces`]。
pub fn recover_element_forces(model: &Model, u: &[f64]) -> Result<(Vec<f64>, Vec<ElementForces>)> {
    let n = model.n_dofs();
    if u.len() != n {
        return Err(FemError::Dimension(format!(
            "位移向量长度 {} 与模型自由度数 {n} 不符",
            u.len()
        )));
    }
    let mut f_internal = vec![0.0f64; n];
    let mut element_forces = Vec::with_capacity(model.elements.len());
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let (_k, f_global) = element.tangent(&ctx)?;
        for (a, &d) in dof_index.iter().enumerate() {
            f_internal[d] += f_global[a];
        }
        let local = element.local_end_forces(&ctx, &f_global)?;
        if local.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "element {} returned {} local end forces, expected {}",
                element.id(),
                local.len(),
                dof_index.len()
            )));
        }
        element_forces.push(ElementForces {
            element_id: element.id(),
            local,
        });
    }
    Ok((f_internal, element_forces))
}

/// 按给定载荷因子 `load_factor` 恢复所有单元的局部端力与全局内力向量。
///
/// * `load_factor == 1.0` 时直接委托给 [`recover_element_forces`]，保证与既有末步逐位一致；
/// * `load_factor != 1.0` 时：对非悬链线单元，`Element::tangent` 返回的 `K·u − f_equiv`
///   扣除了满额等效荷载 `1.0 · f_equiv`，而该中间步实际施加的是 `λ · f_equiv`，
///   因此必须补回 `(1 − λ) · f_equiv`（采用 `nonlinear_equivalent_nodal_loads`，
///   不把 `CatenaryCable` / `Cable` 等已按 λ 或主动集处理的单元重复补偿）。
pub(crate) fn recover_element_forces_at_load_factor(
    model: &Model,
    u: &[f64],
    load_factor: f64,
) -> Result<(Vec<f64>, Vec<ElementForces>)> {
    if (load_factor - 1.0).abs() == 0.0 {
        return recover_element_forces(model, u);
    }
    let n = model.n_dofs();
    if u.len() != n {
        return Err(FemError::Dimension(format!(
            "位移向量长度 {} 与模型自由度数 {n} 不符",
            u.len()
        )));
    }
    let scale = 1.0 - load_factor;
    let mut f_internal = vec![0.0f64; n];
    let mut element_forces = Vec::with_capacity(model.elements.len());
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let f_equiv = element.nonlinear_equivalent_nodal_loads(&ctx)?;
        let (_k, mut f_global) = element.tangent(&ctx)?;
        for a in 0..dof_index.len() {
            if f_equiv[a] != 0.0 {
                f_global[a] += scale * f_equiv[a];
            }
            f_internal[dof_index[a]] += f_global[a];
        }
        let local = element.local_end_forces(&ctx, &f_global)?;
        if local.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "element {} returned {} local end forces, expected {}",
                element.id(),
                local.len(),
                dof_index.len()
            )));
        }
        element_forces.push(ElementForces {
            element_id: element.id(),
            local,
        });
    }
    Ok((f_internal, element_forces))
}

/// 单元**端部位移**（局部坐标；2D/3D 框架为构件端面位移/转角，含释放端的
/// 内部回代值 `u_b`）。
///
/// 与 [`ElementForces`] 一一对应（同一个单元、同一套自由度顺序），但语义是
/// **位移**而不是力：它回答"释放端的实际转角/位移是多少"。
///
/// * `Frame2D` / `Frame3D`：局部坐标下的 6/12 分量端部位移；被释放自由度的
///   分量是 `K_bb·u_b = f_b − K_ba·u_a` 的回代值（**不是**节点位移向量上的 0）。
///   画变形图/内力图必须用它（铰接节点的节点转角不是物理量）；
/// * 桁架 / 共旋 / 壳 / 实体：默认实现返回**全局节点分量**的节点位移
///   （这些单元没有独立的局部转角坐标）。
///
/// 结果出口：[`LinearResult::element_end_displacements`] /
/// wasm `StaticResult.elementEndDisplacements`。
#[derive(Debug, Clone)]
pub struct ElementEndDisplacements {
    /// 单元编号（`Element::id()`）
    pub element_id: u32,
    /// 局部端位移（长度 = 该单元局部自由度数，顺序同 `ElemCtx::local_u`）
    pub local: Vec<f64>,
}

/// 恢复所有单元的**端部位移**（顺序 = `Model::elements`）。
///
/// 与 [`recover_element_forces`] 同一套上下文（坐标 / 位移 / 自由度索引），
/// 逐单元调用 [`Element::end_displacements`]。
pub fn recover_element_end_displacements(
    model: &Model,
    u: &[f64],
) -> Result<Vec<ElementEndDisplacements>> {
    let n = model.n_dofs();
    if u.len() != n {
        return Err(FemError::Dimension(format!(
            "位移向量长度 {} 与模型自由度数 {n} 不符",
            u.len()
        )));
    }
    let mut out = Vec::with_capacity(model.elements.len());
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let local = element.end_displacements(&ctx)?;
        if local.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "element {} returned {} end displacements, expected {}",
                element.id(),
                local.len(),
                dof_index.len()
            )));
        }
        out.push(ElementEndDisplacements {
            element_id: element.id(),
            local,
        });
    }
    Ok(out)
}

/// 由位移恢复**反力、弹簧力、MPC 约束力与逐单元端力**（三条求解路径共用）。
///
/// * `reactions[d] = Σ f_int − F_applied`，对**约束**与**弹簧支座**自由度计算；
///   弹簧自由度上该值等于 `−k·u`（地面经弹簧作用在结构上的力）；
/// * `spring_forces[d] = k·u`（仅弹簧自由度非零，结构作用在地面上的力）；
/// * `mpc_forces[s]` = MPC 作用在**从自由度** `s` 上的约束力
///   `Q_s = f_int[s] + k_s·u_s − F_applied[s]`（见 [`crate::mpc`] §3.1）；
/// * 若某条 MPC 的主自由度是**支座**（固定或弹簧），从自由度的不平衡力会经
///   约束传递到该支座：`R_m += Σ coef_{s,m}·Q_s`（见 [`crate::mpc`] §3.2）。
///   **只对支座主自由度**加，自由主自由度的平衡已隐含在凝聚后的方程组里；
/// * `element_forces` 与 [`recover_element_forces`] 同口径；
/// * `element_end_displacements` 与 [`recover_element_end_displacements`] 同口径
///   （释放端的内部回代位移 `u_b`）。
///
/// `f_applied` 是**本次荷载工况**的真实外荷载（集中 + 自重），显式传入而不是
/// 从 `assembly` 读取：复用分解的多右端项求解（[`FactoredSystem`]）每个工况的
/// 外荷载不同，但共享同一套 `assembly`（刚度 / 约束 / 弹簧）。
/// 线性静力专用的单元内力恢复：对 [`Element::is_nonlinear_link`] 始终使用
/// [`Element::elastic_stiffness`]（有效刚度），防止先做过非线性求解后 `trial_active`
/// 残留导致后续 `solve_linear` 用带历史塑性状态的非线性本构算反力与端力。
/// 其它单元仍调用 `tangent`，与既有逐位结果完全一致。
pub(crate) fn recover_linear_element_forces(
    model: &Model,
    u: &[f64],
) -> Result<(Vec<f64>, Vec<ElementForces>)> {
    if !model.elements.iter().any(|el| el.is_nonlinear_link()) {
        return recover_element_forces(model, u);
    }
    let n = model.n_dofs();
    if u.len() != n {
        return Err(FemError::Dimension(format!(
            "位移向量长度 {} 与模型自由度数 {n} 不符",
            u.len()
        )));
    }
    let mut f_internal = vec![0.0f64; n];
    let mut element_forces = Vec::with_capacity(model.elements.len());
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u,
            dof_index: &dof_index,
        };
        let f_global = if element.is_nonlinear_link() {
            let k = element.elastic_stiffness(&ctx)?;
            let nl = dof_index.len();
            if k.len() != nl * nl {
                return Err(FemError::Dimension(format!(
                    "element {} returned {} elastic stiffness entries, expected {}",
                    element.id(),
                    k.len(),
                    nl * nl
                )));
            }
            let u_loc = ctx.local_u();
            let mut f = vec![0.0; nl];
            for i in 0..nl {
                let mut s = 0.0;
                for j in 0..nl {
                    s += k[i * nl + j] * u_loc[j];
                }
                f[i] = s;
            }
            f
        } else {
            element.tangent(&ctx)?.1
        };
        for (a, &d) in dof_index.iter().enumerate() {
            f_internal[d] += f_global[a];
        }
        let local = element.local_end_forces(&ctx, &f_global)?;
        if local.len() != dof_index.len() {
            return Err(FemError::Dimension(format!(
                "element {} returned {} local end forces, expected {}",
                element.id(),
                local.len(),
                dof_index.len()
            )));
        }
        element_forces.push(ElementForces {
            element_id: element.id(),
            local,
        });
    }
    Ok((f_internal, element_forces))
}

#[allow(clippy::type_complexity)]
fn recover_results(
    model: &Model,
    assembly: &Assembly,
    f_applied: &[f64],
    solution: &[f64],
) -> Result<(
    Vec<f64>,
    Vec<f64>,
    Vec<ElementForces>,
    Vec<f64>,
    Vec<ElementEndDisplacements>,
)> {
    let (f_internal, element_forces) = recover_linear_element_forces(model, solution)?;
    let element_end_displacements = recover_element_end_displacements(model, solution)?;
    let n = assembly.n;
    let ndf = model.ndf;
    let mut reactions = vec![0.0f64; n];
    let mut spring_forces = vec![0.0f64; n];
    let mut mpc_forces = vec![0.0f64; n];
    let mpc = assembly.mpc.as_ref();

    // ---- 结点局部坐标轴的反力 / 弹簧力口径（整结点处理）
    //
    // 约束沿**局部方向**时，支座反力在全局的多个分量上都可能非零（例如 45° 斜
    // 滚动支座的反力 (P, P, 0) 落在全局 x、y 两个自由度上），所以不能像无轴
    // 结点那样"只在被约束的那个分量上写 f_int − F_applied"。正确做法：该结点
    // 只要**有任何支座**（约束或弹簧），整个结点的全局分量都取节点平衡
    // `R = Σf_int − F_applied`（自由分量上该差值理论上为 0）。
    //
    // 弹簧力 `K_s·u`（`K_s = Rᵀ·diag(k)·R`）在全局也有结点内耦合，同样整结点
    // 计算后按全局分量输出（见 [`Assembly::spring_forces_global`]）。
    let has_axes = assembly.has_axes;
    let mut node_supported = vec![false; model.n_nodes()];
    let mut node_spring = vec![false; model.n_nodes()];
    if has_axes {
        for pos in 0..model.n_nodes() {
            for c in 0..ndf {
                let d = model.dof_index(pos, c);
                if assembly.fixed[d] {
                    node_supported[pos] = true;
                }
                if assembly.spring_k[d] != 0.0 {
                    node_supported[pos] = true;
                    node_spring[pos] = true;
                }
            }
        }
    }
    let spring_global = if has_axes {
        Some(assembly.spring_forces_global(solution))
    } else {
        None
    };
    for d in 0..n {
        let k = assembly.spring_k[d];
        if has_axes && assembly.rot[d / ndf].is_some() {
            // 有局部轴的结点：全局分量整结点输出
            if node_supported[d / ndf] {
                reactions[d] = f_internal[d] - f_applied[d];
            }
            if node_spring[d / ndf] {
                spring_forces[d] = spring_global.as_ref().unwrap()[d];
            }
            continue;
        }
        if assembly.fixed[d] {
            reactions[d] = f_internal[d] - f_applied[d];
        } else if k != 0.0 {
            // 弹簧自由度的节点平衡：F_applied − Σf_int + (−k·u) = 0
            // ⇒ 反力 R = Σf_int − F_applied = −k·u，弹簧力（结构→地面）= +k·u。
            spring_forces[d] = k * solution[d];
            reactions[d] = if mpc.map(|m| m.is_slave(d)).unwrap_or(false) {
                // 从自由度上还有 MPC 约束力参与平衡，`Σf_int − F` 不再等于 −k·u；
                // 弹簧支座反力恒为 `−k·u`，独立于约束。
                -k * solution[d]
            } else {
                f_internal[d] - f_applied[d]
            };
        }
    }
    if let Some(red) = mpc {
        for row in &red.slaves {
            let s = row.slave;
            let ks = assembly.spring_k[s];
            // 从自由度平衡：F + Q − Σf_int − k·u = 0
            let q = f_internal[s] + ks * solution[s] - f_applied[s];
            mpc_forces[s] = q;
            // 支座（固定 / 弹簧）主自由度承担经约束传来的力
            for &(m, c) in &row.masters {
                if assembly.fixed[m] || assembly.spring_k[m] != 0.0 {
                    reactions[m] += c * q;
                }
            }
        }
    }
    Ok((
        reactions,
        spring_forces,
        element_forces,
        mpc_forces,
        element_end_displacements,
    ))
}

/// 校验"弹簧支座"与"位移约束"不在同一自由度上（求解入口的**防御性断言**）。
///
/// `Model::add_spring` / `Model::set_constraint` 已双向拒绝这种组合，因此正常
/// 建模路径下本函数不会报错。它存在的原因是：**自行装配自由自由度**的入口
/// （非线性 [`crate::nonlinear::solve_static_nonlinear`] 与弧长
/// [`crate::arclength::solve_arc_length`]）不经过 `analysis::assemble`，
/// 若将来建模 API 变化或有人绕过 `Model` 的校验，弹簧会被静默地叠到约束
/// 自由度上（物理上矛盾，且弹簧力永远无法平衡）。这里显式报
/// `INVALID_MODEL` 而不是静默忽略。
///
/// **同时**承担 MPC 的能力边界断言：非线性静力 / 弧长法**自建装配**、不做
/// 从自由度消元（它们只调用本函数与 [`add_spring_terms`]）。模型含 MPC 时在
/// 入口处显式报 `NOT_IMPLEMENTED`（见 `crate::mpc::ensure_no_mpc`），
/// 绝不静默忽略约束 —— 那会给出"约束看起来存在、结果却是错的"的假象。
pub(crate) fn check_spring_constraint_conflicts(model: &Model) -> Result<()> {
    crate::mpc::ensure_no_mpc(model)?;
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if model.has_spring(pos, c) && model.is_fixed(pos, c) {
                return Err(FemError::Invalid(format!(
                    "节点 {} 的自由度 {c} 同时有弹簧支座（k = {:.6e}）与位移约束（{:.6e}）：\
                     约束自由度上加弹簧在物理上矛盾，请二选一",
                    model.node(pos).id,
                    model.spring_stiffness(pos, c),
                    model.constraint_value(pos, c).unwrap_or(0.0),
                )));
            }
        }
    }
    Ok(())
}

/// 把**弹簧支座**对自由自由度方程组的贡献叠加进一次试探装配。
///
/// 弹簧不是单元，不产生 `f_int`、不贡献质量；它对该自由度方程的作用是：
///
/// ```text
///   f_int[d] += k·u[d]      （弹簧内力，结构作用在地面上的力的相反数）
///   K[d][d]  += k           （切线刚度对角）
/// ```
///
/// 于是残差为 `R = λF − (Σ_单元 f_int + K_s·u)`，与线性路径 `K u = F` 中把
/// `k` 加到对角完全等价（线性单元 + Newton 时两者逐位一致）。
///
/// **仅叠自由自由度**：`free_of[d] == usize::MAX`（被约束/指定位移/被剔除）
/// 的自由度不叠加。约束 + 弹簧的组合已由 [`check_spring_constraint_conflicts`]
/// 拦成 `INVALID_MODEL`，这里的 `debug_assert` 守住"分类必须把弹簧自由度纳入
/// 自由集"这一不变量。
pub(crate) fn add_spring_terms(
    model: &Model,
    u: &[f64],
    free_of: &[usize],
    fint: &mut [f64],
    k: &mut CooAssembler,
) {
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let ks = model.spring_stiffness(pos, c);
            if ks == 0.0 {
                continue;
            }
            let d = model.dof_index(pos, c);
            let fd = free_of[d];
            debug_assert!(
                fd != usize::MAX,
                "弹簧自由度 d={d} 不在自由自由度集合里（被约束或剔除）：\
                 分类逻辑必须把 `has_spring` 的自由度纳入方程组"
            );
            if fd == usize::MAX {
                continue;
            }
            fint[fd] += ks * u[d];
            k.add(fd, fd, ks);
        }
    }
}

/// 弹簧力 `k·u`（长度 = 总自由度数；仅弹簧支座自由度非零）。
///
/// 符号：**与位移同号**（结构作用在弹簧/地面上的力），与
/// [`LinearResult::spring_forces`] 完全同口径；对应反力为 `−k·u`。
/// 弹簧不是单元，因此该向量**不**包含在 `element_forces` 里。
pub(crate) fn spring_forces(model: &Model, u: &[f64]) -> Vec<f64> {
    let n = model.n_dofs();
    let mut out = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let ks = model.spring_stiffness(pos, c);
            if ks != 0.0 {
                out[model.dof_index(pos, c)] = ks * u[model.dof_index(pos, c)];
            }
        }
    }
    out
}

/// 线性静力分析结果。
#[derive(Debug, Clone)]
pub struct LinearResult {
    /// 全局位移（长度 = 总自由度数；被剔除的自由度置 0，其值无物理意义；
    /// 指定位移（沉降）自由度上就是指定的约束值旋转到全局后的分量）。
    ///
    /// ⚠️ **铰接端**：被端部释放的节点自由度不进入方程组，这里恒为 0。
    /// 它**不是**构件端部的真实转角/位移 —— 请用
    /// [`LinearResult::element_end_displacements`]（释放端 `u_b` 回代值）。
    ///
    /// 结点局部坐标轴存在时，方程组建在结点局部系上；**这里已经旋回全局**
    /// （`u_global = Rᵀ·u_local`），调用方无需自己转换。
    pub displacements: Vec<f64>,
    /// **支座对结构的作用力**（长度 = 总自由度数）。
    ///
    /// * 被约束自由度：`R = Σ f_int − F_applied`（见下）；
    /// * **弹簧支座自由度**：同样为 `R = Σ f_int − F_applied`，由节点平衡可化简为
    ///   `R = −k·u`（地面通过弹簧作用在结构上的力）；
    /// * 其余自由度为 0。
    ///
    /// **结点局部坐标轴**：反力按**全局分量**输出。约束/弹簧沿局部方向时，支座
    /// 反力的全局分量会落在同一结点的**多个**自由度上（例如 45° 斜支座的反力
    /// `(P, P, 0)`）。此时该结点只要有任何支座，整个结点的每个全局分量都是
    /// `Σ f_int − F_applied`（自由分量上该差值理论上为 0）。
    ///
    /// ## `R = Σ f_int − F_applied` 的推导（含指定位移）
    ///
    /// 对任意自由度 `d`，节点平衡为
    /// `F_applied[d] + R[d] − Σ f_int[d] = 0`（`f_int` 是**节点作用在单元上**的力，
    /// 故单元作用在节点上的是 `−f_int`；`f_equiv` 已被单元内力吸收，不出现）。
    /// 于是 `R = Σ f_int − F_applied`。
    ///
    /// 该式**与 `d` 是否指定位移无关**：指定位移只是把该行换成 `u_d = v`
    /// （耦合项移到右端），求解后 `u_d ≡ v` 精确成立，节点平衡仍然成立；
    /// 因此指定位移支座的反力同样由 `Σ f_int − F_applied` 给出（轴向杆例：
    /// 一端固定、另一端强制位移 `δ` → 固定端反力 `= −EAδ/L`）。
    ///
    /// 弹簧支座的推导同理：弹簧不是单元、不进 `f_int`，但节点平衡多出
    /// `−k·u_d` 一项，故 `Σ f_int − F_applied = −k·u_d` —— 弹簧支座"反力"
    /// 自动由同一公式给出。**"弹簧力 `k·u`" 是它的相反数**（结构对地面），
    /// 见 [`LinearResult::spring_forces`]。
    ///
    /// ## MPC（多点约束）的传递修正
    ///
    /// MPC 是**结构内部**的约束，它不提供外部支撑。若一条 MPC 的**主自由度**
    /// 本身是支座（固定或弹簧），从自由度上的不平衡力会经约束传到该支座：
    ///
    /// ```text
    ///   R_m = Σf_int[m] − F_applied[m] + Σ_{s: m∈masters(s)} coef_{s,m}·Q_s
    /// ```
    ///
    /// 其中 `Q_s` 是从自由度的约束力（见 [`LinearResult::mpc_forces`]）。
    /// **自由**主自由度不加这项（它的平衡已隐含在凝聚后的方程组里）。
    /// 于是"所有**支座**反力之和 = `−ΣF_applied`"这条整体平衡在含 MPC 的
    /// 模型上仍然成立；`mpc_forces` 是内力，**不要**一起求和。
    pub reactions: Vec<f64>,
    /// **MPC 约束力**（长度 = 总自由度数；仅**从自由度**非零）。
    ///
    /// 从自由度被消元，它的节点平衡由约束力维持：
    ///
    /// ```text
    ///   F_applied[s] + Q_s − Σf_int[s] − k_s·u_s = 0
    ///   ⇒  Q_s = Σf_int[s] + k_s·u_s − F_applied[s]
    /// ```
    ///
    /// 符号：**约束作用在从自由度节点上的力**，沿该自由度正方向为正
    /// （与 [`LinearResult::spring_forces`] 同一套"作用在结构上"的口径）。
    /// 对纯弹簧支座的从自由度 `Q_s ≡ 0`（弹簧自己平衡）。
    ///
    /// 无 MPC 时全零。公式与推导见 [`crate::mpc`] §3。
    pub mpc_forces: Vec<f64>,
    /// **被零刚度自动约束的全局自由度**（升序；P4.1 纯板/纯膜）。
    ///
    /// 这些自由度**不是**用户显式加的支座：它们是某个相邻 `plate4`/`membrane4`
    /// 声明为"无刚度"、装配后 `diag(K) == 0`、无弹簧/MPC、且**没有外荷载/等效
    /// 荷载**的全局分量。内核按隐式固定为 0 处理，反力口径与显式支座相同。
    /// 用户可据此区分"我加的约束"与"内核补的约束"。
    pub auto_constrained: Vec<usize>,
    /// **P4.2 自动生成的结点局部基**（倾斜纯板/纯膜的结点；轴对齐/无板模型为空）。
    ///
    /// 与 [`LinearResult::auto_constrained`] 配套：`auto_constrained` 里的
    /// 分量号对**倾斜结点**是在这里的局部基下解释的（`d % ndf` 为局部分量，
    /// 局部 `0/1/2` = 面内 `e1/e2`/法向）。轴对齐结点不在列表里（局部基 = 全局轴）。
    pub auto_local_axes: Vec<AutoLocalAxis>,
    /// **弹簧力** `k·u`（长度 = 总自由度数；仅弹簧支座自由度非零）。
    ///
    /// 符号：**与位移同号**，即**结构作用在弹簧/地面上**的力
    /// （工程设计里"弹簧反力"的惯用口径：向下压弹簧为正）。
    /// 与 [`LinearResult::reactions`] 的关系：`spring_forces[d] = −reactions[d]`
    /// （弹簧自由度上恒成立），单位平动 N、转动 N·m。
    pub spring_forces: Vec<f64>,
    /// **逐单元局部端力**（顺序 = `Model::elements`；符号约定见 [`ElementForces`]）
    pub element_forces: Vec<ElementForces>,
    /// **逐单元局部端位移**（顺序 = `Model::elements`；顺序与长度同
    /// [`LinearResult::element_forces`]）。
    ///
    /// 对 `Frame2D` / `Frame3D` 是局部坐标下的构件端面位移/转角；**被端部释放的
    /// 自由度上是回代得到的真实端部位移 `u_b`**（`K_bb·u_b = f_b − K_ba·u_a`），
    /// 与"释放端力恒为 0"严格配套。
    ///
    /// 为什么需要它：`displacements` 里被释放的**节点**自由度恒为 0（单元已凝聚
    /// 掉该自由度），直接用它画变形图会把所有铰接端画成 0 转角。铰接节点两侧的
    /// 构件各有独立端部转角，必须逐单元从本字段取。
    ///
    /// 对没有局部转角坐标的单元（桁架/共旋/壳/实体）是**全局节点分量**的节点
    /// 位移（见 [`Element::end_displacements`]）。
    pub element_end_displacements: Vec<ElementEndDisplacements>,
    /// 集中质量（后续动力分析用）
    pub mass: Vec<f64>,
    /// 总自由度数（模型级）
    pub n_dofs: usize,
    /// 实际进入方程组的自由度个数（= 总自由度数 − 被端部释放/无人使用的自由度）
    pub n_system_dofs: usize,
    /// 分阶段计时与矩阵规模信息
    pub timing: Timing,
}

/// 静力线性分析（无自重）。
pub fn solve_linear(model: &Model, loads: &Loads) -> Result<LinearResult> {
    solve_linear_with(model, loads, 0.0)
}

/// 静力线性分析。
///
/// `gravity` > 0 时计入单元自重（按材料密度与截面面积）。
///
/// **结点局部坐标轴**是线性静力的唯一支持入口：约束/弹簧按局部系、结点荷载
/// 按全局输入（装配转局部）、位移与反力按全局输出。其它分析类型在检测到局部轴
/// 时显式 `NOT_IMPLEMENTED`（见 [`ensure_no_node_axes`]）。
///
/// 流程：自由度状态分析（端部释放 / 无人使用的自由度剔除）→ 装配 COO →
/// 施加约束 → 转 CSC → 稀疏 LU 符号分析 + 数值分解 → 回代 → 由单元内力计算反力。
///
/// 符号分解只做一次；后续 Newton 迭代 / 载荷步只需重新数值分解。
pub fn solve_linear_with(model: &Model, loads: &Loads, gravity: f64) -> Result<LinearResult> {
    let reference = catenary_reference(model)?;
    let asm = assemble_with_reference(
        model,
        loads,
        gravity,
        reference.as_deref(),
        AssemblyLoadMode::Full,
    )?;
    solve_with_assembly(model, &asm, SolverKind::Direct, None)
}

/// 悬链线模型的**预加载参考位移**（无悬链线时 `None`）。
///
/// 线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 影响线等"在预加载平衡构形上线性化"
/// 的路径共用：先由 [`crate::nonlinear::solve_preload_equilibrium`] 求悬链线
/// 单元在自身全部单元荷载下的非线性平衡，再取该构形的切线刚度。参考平衡不
/// 含结点荷载和其它单元的等效节点荷载（它们是后续增量荷载）。
pub(crate) fn catenary_reference(model: &Model) -> Result<Option<Vec<f64>>> {
    if !model.has_catenary_cable() {
        return Ok(None);
    }
    if !model.mpcs.is_empty() {
        return Err(FemError::NotImplementedOwned(
            "悬链线预加载参考构形暂不支持 MPC（刚性连接）：参考平衡在全局自由度上求解，\
             尚未做 MPC 消元。请先去刚性连接，或改用非线性静力（solve_static_nonlinear）\
             并在不依赖 MPC 的等效模型上求解"
                .into(),
        ));
    }
    Ok(Some(crate::nonlinear::solve_preload_equilibrium(model)?))
}

/// 求解器选择。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// 稀疏直接法（LU）：稳健、无收敛问题，但填充量随规模快速增长
    Direct,
    /// AMG 预条件共轭梯度：内存 O(nnz)、无填充，适合大模型
    Iterative,
    /// **对称稀疏 LDL^T**：利用刚度矩阵对称性，存储与运算量约为通用 LU 的一半
    Ldlt,
}

/// 迭代法参数。
#[derive(Debug, Clone, Copy)]
pub struct IterativeOptions {
    /// 相对残差目标
    pub tolerance: f64,
    /// 最大迭代次数
    pub max_iterations: usize,
    /// 每次预条件作用的 multigrid 循环数（1 = V-cycle）
    pub preconditioner_cycles: usize,
    /// AMG 粗化策略
    pub coarsening: CoarseningKind,
}

/// AMG 粗化策略。
///
/// 结构力学中"平动 + 转动"混合自由度系统，经典 RS-AMG 与光滑聚合的表现差别很大。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseningKind {
    /// 经典 Ruge–Stüben C/F 分裂
    RugeStuben,
    /// 光滑聚合（对含转动自由度的结构通常更稳）
    SmoothedAggregation,
    /// 聚合
    Aggregation,
    /// 无预条件（identity，仅用于诊断矩阵是否 SPD）
    None,
    /// **节点块聚合 AMG**（本仓库自研）：按节点聚合成块，保留每节点 ndf 个自由度的
    /// 耦合结构 —— 对含转动自由度的框架结构，迭代数不随规模增长
    NodalBlock,
}

impl Default for IterativeOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_iterations: 500,
            preconditioner_cycles: 1,
            coarsening: CoarseningKind::RugeStuben,
        }
    }
}

/// 静力线性分析（AMG 预条件共轭梯度）。
///
/// **与直接法的取舍**：直接法无收敛问题，但填充量随规模急剧增长
/// （实测 2D 框架网填充率达 26×，3 万自由度即需 20 s 以上）；
/// 迭代法内存 O(nnz)、无填充，大模型快 1–2 个数量级，
/// 代价是对病态模型可能不收敛。
/// 静力线性分析（对称稀疏 LDL^T + 节点最小度排序）。
pub fn solve_linear_ldlt(model: &Model, loads: &Loads) -> Result<LinearResult> {
    let reference = catenary_reference(model)?;
    let asm = assemble_with_reference(
        model,
        loads,
        0.0,
        reference.as_deref(),
        AssemblyLoadMode::Full,
    )?;
    solve_with_assembly(model, &asm, SolverKind::Ldlt, None)
}

pub fn solve_linear_iterative(
    model: &Model,
    loads: &Loads,
    opts: &IterativeOptions,
) -> Result<LinearResult> {
    let reference = catenary_reference(model)?;
    let asm = assemble_with_reference(
        model,
        loads,
        0.0,
        reference.as_deref(),
        AssemblyLoadMode::Full,
    )?;
    solve_with_assembly(model, &asm, SolverKind::Iterative, Some(opts))
}

/// 装配结果（直接法与迭代法共用）。
struct Assembly {
    /// 系统自由度下的 COO（约束自由度已在装配时剔除）
    asm: CooAssembler,
    /// 全局自由度上的约束值（`Some(v)` = 约束为 v）
    prescribed: Vec<Option<f64>>,
    /// 系统自由度 → 全局自由度
    sys_to_dof: Vec<usize>,
    /// 被约束的全局自由度
    fixed: Vec<bool>,
    /// **被零刚度自动约束**的全局自由度（P4.1 纯板/纯膜）。
    ///
    /// 只对"至少一个相邻纯板/纯膜声明该全局分量无刚度 + `diag(K) == 0` +
    /// 无弹簧/MPC + 无外荷载/等效荷载"的自由度为 `true`。结果里这些自由度
    /// 与显式支座同样输出反力，但会在 `LinearResult::auto_constrained` 中列出。
    auto_constrained: Vec<bool>,
    /// 全局自由度上的真实外荷载（集中 + 自重）
    f_applied: Vec<f64>,
    /// 全局自由度上的等效节点荷载（分布荷载的离散化，不参与反力平衡）
    f_equiv: Vec<f64>,
    /// 全局自由度上的弹簧刚度（N/m 或 N·m/rad；`0` = 无弹簧）
    spring_k: Vec<f64>,
    /// 集中质量
    mass: Vec<f64>,
    n: usize,
    ns: usize,
    /// 装配耗时
    assembly_ms: f64,
    /// **MPC 凝聚后的右端荷载**（全局自由度下标）。
    ///
    /// 有 MPC 时它就是 `f' = Tᵀ(f − K·g)`（**已包含**原荷载与"约束位移引起的
    /// 等效荷载"），因此求解时**不能**再加 `f_applied + f_equiv`；
    /// 无 MPC 时全零、不参与计算（见 [`Assembly::rhs_load`]）。
    f_mpc: Vec<f64>,
    /// MPC 消元表（`None` = 模型没有 MPC，走与旧版**逐位相同**的代码路径）
    mpc: Option<MpcReduction>,
    /// MPC 变换矩阵 `T` 的行（**全局自由度**坐标）：`(全局从/主自由度, [(全局主自由度, 系数)])`。
    ///
    /// 用于复用分解的多右端项求解（[`FactoredSystem`]）：新增的集中荷载要经
    /// `Tᵀ` 凝聚到保留自由度上，而 `f_mpc` 只对应**装配时**的那一份荷载
    /// （通常是自重基准）。无 MPC 时为空。
    mpc_rows: Vec<(usize, Vec<(usize, f64)>)>,
    /// 全局自由度是否**进入（MPC 消元前的）方程组**（长度 `n`）。
    ///
    /// 多右端项求解校验"荷载是否施加在有效自由度上"必须用**消元前**的集合：
    /// MPC 从自由度会被消元，但**允许**在其上施加荷载（随后经 `Tᵀ` 凝聚到
    /// 主自由度）。若用消元后的 `sys_to_dof` 反推，会把从自由度误判为无效。
    dof_in_system: Vec<bool>,
    /// 模型是否存在**端部释放**（[`DofState::Released`] 或 [`DofState::Conflict`]）。
    ///
    /// 端部释放是唯一会"消去 / 削弱节点自由度"的建模手段，也是本仓库里最容易把
    /// 结构变成机构（例如三铰共线、单侧铰 + 支座转角自由）的来源；近奇异/机构
    /// 探测（[`check_mechanism_probe`]）只在这种模型上启用，普通模型的开销与旧版
    /// **完全相同**。
    has_element_release: bool,
    /// 每结点自由度数：`rot` 里的旋转块按它分块（`ndf × ndf`）。
    ndf: usize,
    /// 逐结点旋转块（`ndf × ndf`，行主序，**全局 → 局部**）。
    ///
    /// `None` = 该结点用全局坐标轴（无轴，或轴恰为单位矩阵 —— 恒等轴在装配层
    /// 等价于全局，跳过旋转以保证数值逐位不变）。全部为 `None` 时整条旋转路径
    /// 跳过，与无轴旧版**逐位一致**。
    rot: Vec<Option<Vec<f64>>>,
    /// 是否存在**非恒等**结点局部轴（= `rot` 中有 `Some`）。
    has_axes: bool,
    /// **P4.2 自动生成的结点局部基**（只有倾斜纯板/纯膜的结点；轴对齐/无板模型为空）。
    ///
    /// 与 [`Assembly::auto_constrained`] 配套：倾斜结点的自动约束分量号按这里的
    /// 局部基解释（`auto_constrained` 仍是 `pos*ndf+comp`；局部 `0/1/2` = 面内
    /// `e1/e2`/法向）。轴对齐模型恒为空 ⇒ 结果与 P4.1 逐位一致。
    auto_local_axes: Vec<AutoLocalAxis>,
    /// 被纯板/纯膜或实体单元声明为"无刚度"的分量及声明它的单元号（`d` → owners）。
    /// 装配时用于零刚度自动约束，逐工况复现同口径错误消息（点名单元 / 类型 / hint）。
    suppressed: Option<Vec<Vec<u32>>>,
    /// **局部系**下的真实外荷载（`f_applied` 的逐结点旋转版）。
    ///
    /// 全局版仍在 `f_applied`（反力口径要全局分量）；本向量只用于**局部系方程组**
    /// 的右端项，仅 `has_axes` 时有效。
    f_applied_local: Vec<f64>,
    /// **局部系**下的等效节点荷载（仅 `has_axes` 时有效）。
    f_equiv_local: Vec<f64>,
    /// **悬链线预加载参考构形**的右端偏置 `K_t(u_ref)·u_ref`（全局自由度）。
    ///
    /// 只在线性化路径（线性静力 / 影响线 / 复用分解）存在悬链线单元时非零：
    /// 线性方程解的是**总位移** `u_total = u_ref + Δu`；把 `K u_ref` 加到右端
    /// 后，`K u_total = F_inc + K u_ref` 与增量方程 `K Δu = F_inc` 严格等价。
    /// 无悬链线时为全零，既有模型逐位不变。
    rhs_offset: Vec<f64>,
}

impl Assembly {
    /// 求解右端项里的"荷载"部分（不含指定位移）。
    ///
    /// * 无 MPC：`f_applied + f_equiv`（与旧版逐位一致，**不**加 `f_mpc`）；
    /// * 有 MPC：只用 `f_mpc`（它已经把 `Tᵀ(f − K·g)` 凝聚到保留自由度上，
    ///   再加原荷载会重复计数）。
    fn rhs_load(&self, gi: usize) -> f64 {
        if self.has_axes {
            // 方程组建在结点局部系上：右端项必须是**局部分量**。
            // （局部轴与 MPC 同时存在已在装配入口显式拒绝，故此处无 MPC。）
            return self.f_applied_local[gi] + self.f_equiv_local[gi] + self.rhs_offset[gi];
        }
        match &self.mpc {
            Some(_) => self.f_mpc[gi],
            None => self.f_applied[gi] + self.f_equiv[gi] + self.rhs_offset[gi],
        }
    }

    /// 复用装配结果的全局荷载右端项：在**装配时的基准荷载**（例如自重）之上，
    /// 叠加 `extra`（全局自由度上的追加集中荷载），并处理 MPC 凝聚。
    ///
    /// * 无局部轴、无 MPC：`f_applied + extra + f_equiv`；
    /// * 有局部轴：`R·(f_applied + extra + f_equiv)`（逐结点旋到局部系）；
    /// * 有 MPC：`f_mpc + Tᵀ·extra`（`f_mpc` 已含基准荷载的 `Tᵀ(f − K·g)`）。
    ///
    /// `extra` 始终按**全局**分量传入（既有契约）；旋转只发生在右端项组装处。
    fn load_rhs(&self, extra: &[f64]) -> Result<Vec<f64>> {
        if self.has_axes {
            let extra_local = rotate_dof_to_local(&self.rot, self.ndf, extra);
            // 防御：旋转后的追加荷载若落到"不进入方程组"的自由度上会被静默丢掉
            for (d, v) in extra_local.iter().enumerate() {
                if *v != 0.0 && !self.dof_in_system[d] {
                    return Err(FemError::Invalid(format!(
                        "追加荷载旋转到结点局部系后落在无效自由度 d={d} 上：\
                         该自由度被端部释放或无任何单元使用。请检查局部轴方向与单元覆盖的分量"
                    )));
                }
            }
            let mut out = vec![0.0f64; self.n];
            for gi in 0..self.n {
                out[gi] = self.f_applied_local[gi]
                    + extra_local[gi]
                    + self.f_equiv_local[gi]
                    + self.rhs_offset[gi];
            }
            return Ok(out);
        }
        Ok(match &self.mpc {
            None => {
                let mut out = vec![0.0f64; self.n];
                for gi in 0..self.n {
                    out[gi] =
                        self.f_applied[gi] + extra[gi] + self.f_equiv[gi] + self.rhs_offset[gi];
                }
                out
            }
            Some(_) => {
                let mut out = self.f_mpc.clone();
                for (gi, row) in &self.mpc_rows {
                    let e = extra[*gi];
                    if e == 0.0 {
                        continue;
                    }
                    for &(gm, c) in row {
                        out[gm] += c * e;
                    }
                }
                out
            }
        })
    }

    /// 把**局部系**解向量逐结点旋回**全局**（无轴时是空操作）。
    ///
    /// 线性静力的方程组建在结点局部系上（否则斜向约束无法表达），但
    /// `LinearResult::displacements` / `reactions` 与单元端力恢复一律按**全局**
    /// 分量输出（既有契约）。单元 `tangent` / `local_end_forces` 也只认全局位移，
    /// 所以必须在恢复结果**之前**调用本方法。
    fn expand_to_global(&self, u: &mut [f64]) {
        if !self.has_axes {
            return;
        }
        let g = rotate_dof_to_global(&self.rot, self.ndf, u);
        u.copy_from_slice(&g);
    }

    /// **全局**弹簧力向量 `K_s·u_global`（`K_s = Rᵀ·diag(k)·R`）。
    ///
    /// 弹簧在局部系里是"对角刚度 `k_c`"；旋回全局后同一结点的不同全局分量之间
    /// 会有耦合，因此必须按结点整体计算，不能逐自由度 `k_d·u_d`（仅无轴时两者相同）。
    /// 只在 `has_axes` 时调用（无轴路径仍走旧的逐自由度乘法，逐位不变）。
    fn spring_forces_global(&self, u_global: &[f64]) -> Vec<f64> {
        let u_local = rotate_dof_to_local(&self.rot, self.ndf, u_global);
        let mut f_local = vec![0.0f64; self.n];
        for d in 0..self.n {
            f_local[d] = self.spring_k[d] * u_local[d];
        }
        rotate_dof_to_global(&self.rot, self.ndf, &f_local)
    }
}

/// 把自动约束标记转成升序全局自由度列表（结果 / wasm 出口）。
fn auto_constrained_dofs(flags: &[bool]) -> Vec<usize> {
    flags
        .iter()
        .enumerate()
        .filter_map(|(d, &b)| b.then_some(d))
        .collect()
}

/// 结点旋转块（`ndf × ndf`，行主序，**全局 → 局部**）；`None` = 该 `ndf` 没有
/// 可定义的旋转语义（正常路径下 [`Model::set_node_axes`] 已拒绝）。
///
/// * `ndf = 2`：`axes` 左上 2×2；
/// * `ndf = 3` 且 `dim = 2`（2D 框架 `(u,v,θz)`）：`diag(2×2, 1)`，转角不随平移转；
/// * `ndf = 3` 且 `dim = 3`（3D 平动）：`axes` 3×3；
/// * `ndf = 6`：`blockdiag(axes, axes)`（平动与转动一起转，与商业软件一致）。
fn rot_block(axes: &[[f64; 3]; 3], ndf: usize, dim: usize) -> Option<Vec<f64>> {
    if !matches!(ndf, 2 | 3 | 6) {
        return None;
    }
    let mut m = vec![0.0f64; ndf * ndf];
    match ndf {
        2 => {
            for i in 0..2 {
                for j in 0..2 {
                    m[i * 2 + j] = axes[i][j];
                }
            }
        }
        3 if dim == 2 => {
            for i in 0..2 {
                for j in 0..2 {
                    m[i * 3 + j] = axes[i][j];
                }
            }
            // 2D 框架的第 3 个分量是 θz（绕全局 z 的转角），不参与旋转
            m[2 * 3 + 2] = 1.0;
        }
        3 => {
            for i in 0..3 {
                for j in 0..3 {
                    m[i * 3 + j] = axes[i][j];
                }
            }
        }
        _ => {
            // ndf = 6：blockdiag(axes, axes)
            for b in 0..2 {
                for i in 0..3 {
                    for j in 0..3 {
                        m[(b * 3 + i) * 6 + (b * 3 + j)] = axes[i][j];
                    }
                }
            }
        }
    }
    Some(m)
}

/// 旋转块是否**恰为**单位矩阵（逐位比较）。
///
/// 恒等轴在装配层等价于"全局坐标轴"：直接按 `None` 处理，整条旋转路径跳过，
/// 保证"给既有模型设单位轴"与"不设轴"的数值**逐位相同**。
fn is_identity_block(m: &[f64], ndf: usize) -> bool {
    (0..ndf * ndf).all(|k| {
        let (i, j) = (k / ndf, k % ndf);
        m[k] == if i == j { 1.0 } else { 0.0 }
    })
}

/// 模型逐结点的**有效**旋转块：无轴、或轴恰为单位矩阵的结点为 `None`。
fn node_rot_blocks(model: &Model) -> Result<Vec<Option<Vec<f64>>>> {
    let ndf = model.ndf;
    let mut out = Vec::with_capacity(model.n_nodes());
    for pos in 0..model.n_nodes() {
        match model.node_axes(pos) {
            None => out.push(None),
            Some(a) => {
                let m = rot_block(&a, ndf, model.dim()).ok_or_else(|| {
                    FemError::Invalid(format!(
                        "节点 {} 设了局部坐标轴，但模型 ndf = {ndf} 没有可定义的旋转语义：\
                         只支持 ndf = 2 / 3 / 6",
                        model.node(pos).id
                    ))
                })?;
                out.push(if is_identity_block(&m, ndf) {
                    None
                } else {
                    Some(m)
                });
            }
        }
    }
    Ok(out)
}

// ===========================================================================
// P4.2：倾斜纯板/纯膜的**自动结点局部基**
// ===========================================================================

/// **倾斜纯板/纯膜的零刚度判据容差**（自动局部基下的旋转舍入容限）。
///
/// 轴对齐结点仍用 `diag == 0.0` 精确判据（P4.1 逐位不变）；倾斜结点在局部
/// 基下装配，`K' = R(K_global)Rᵀ` 的浮点乘法让局部零行留下 `~ε·‖K‖` 的残量，
/// 因此以"该结点最大对角元的 1e-12"为零判据。真实刚度（壳/框架/弹簧）的贡献
/// 是 `O(‖K‖)`，远大于容差；不存在"小刚度被误钉"的合理场景。
const AUTO_BASIS_ZERO_TOL: f64 = 1e-12;

/// **P4.2 自动生成的结点局部基**（倾斜纯板/纯膜）。
///
/// 行 = 局部轴在全局中的方向，`v_local = R·v_global`；`e3` 是面法向。
/// 只对**倾斜**面生成（轴对齐面的局部基就是全局轴，`rot = None`，P4.1 逐位不变）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoLocalAxis {
    /// 模型结点号（`Model` 内部编号，不是 `pos`）
    pub node: u32,
    /// 局部轴（行 = `e1/e2/e3` 在全局中的方向）
    pub axes: [[f64; 3]; 3],
}

/// 逐结点自动基的中间结果。
struct AutoBases {
    /// 逐结点：自动基（`None` = 全局轴 / 不需要）
    axes: Vec<Option<[[f64; 3]; 3]>>,
    /// 是否有任一结点需要自动基（`false` 时装配路径与 P4.1 **逐位相同**）
    has_any: bool,
}

impl AutoBases {
    /// 转成结果出口用的结点列表（只含真正生成的结点，按 `pos` 升序）。
    fn as_axes_list(&self, model: &Model) -> Vec<AutoLocalAxis> {
        if !self.has_any {
            return Vec::new();
        }
        self.axes
            .iter()
            .enumerate()
            .filter_map(|(pos, a)| {
                a.map(|axes| AutoLocalAxis {
                    node: model.node(pos).id,
                    axes,
                })
            })
            .collect()
    }
}

/// 计算**自动结点局部基**（P4.2）。
///
/// 规则：
///
/// 1. 逐个纯板/纯膜单元取面局部基（[`Element::face_frame`]）；
/// 2. 同一结点上收集所有纯板/纯膜单元的面法向：
///    * 若**全部**轴对齐（`axis_aligned_normal` 有值）→ 该结点**不生成**自动基：
///      零刚度分量本来就在全局轴上，沿用 P4.1 的"全局分量并集"语义（折板节点
///      可能出现两个不同轴向的面，P4.1 已定义其行为，不能改变）；
///    * 若有**任一**倾斜面 → 该结点必须使用自动基：要求该结点上所有纯板/纯膜
///      面的法向**同向或反向**（`|n_a·n_b| ≥ 1−1e-9`），否则显式报
///      `INVALID_MODEL`（局部基冲突）—— 绝不能挑一个法向覆盖另一个。
/// 3. 自动基取**第一个**登记该结点的倾斜单元的面局部基（`e1` 沿其 1-2 边，
///    `e3` = 面法向）。纯板/纯膜被抑制的局部分量在面内 `e1/e2` 旋转下不变
///    （整个面内平动子空间 / 整个转动子空间），所以"取谁的 `e1`"不影响约束。
fn auto_node_bases(model: &Model, u_zero: &[f64]) -> Result<AutoBases> {
    let n = model.n_nodes();
    let mut axes: Vec<Option<[[f64; 3]; 3]>> = vec![None; n];
    let mut normals: Vec<Option<([f64; 3], u32)>> = vec![None; n];
    let mut inclined = vec![false; n];

    // 收集所有纯板/纯膜面：(单元号, 面基, 该单元的结点 pos)
    let mut faces: Vec<(u32, [[f64; 3]; 3], Vec<usize>)> = Vec::new();
    for element in &model.elements {
        if !element.is_plate_or_membrane() {
            continue;
        }
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: u_zero,
            dof_index: &dof_index,
        };
        // 单元级几何校验（非平面 → INCLINED_SURFACE_NOT_SUPPORTED）。
        let Some(frame) = element.face_frame(&ctx)? else {
            continue;
        };
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        let mut pos = Vec::with_capacity(ids.len());
        for id in ids {
            pos.push(model.node_pos(id)?);
        }
        faces.push((element.id(), frame, pos));
    }
    if faces.is_empty() {
        return Ok(AutoBases {
            axes,
            has_any: false,
        });
    }

    // 逐结点：法向一致性检查 + 是否需要自动基
    for (eid, frame, pos_list) in &faces {
        let normal = frame[2];
        let aligned = crate::element::shell4::axis_aligned_normal(normal).is_some();
        for &p in pos_list {
            match normals[p] {
                None => normals[p] = Some((normal, *eid)),
                Some((n0, e0)) => {
                    let dot = n0[0] * normal[0] + n0[1] * normal[1] + n0[2] * normal[2];
                    // 两个面**都轴对齐**时保留 P4.1 语义：零刚度分量仍在全局轴上
                    // （折板节点的两个轴向面各自声明并集），不因法向不同而拒绝。
                    let both_aligned =
                        aligned && crate::element::shell4::axis_aligned_normal(n0).is_some();
                    if !both_aligned && dot.abs() < 1.0 - 1e-9 {
                        return Err(FemError::Invalid(format!(
                            "节点 {} 被多个法向不同的纯板/纯膜共用：单元 {e0} 的法向 \
                             ({:.6e}, {:.6e}, {:.6e}) 与单元 {eid} 的法向 \
                             ({:.6e}, {:.6e}, {:.6e}) 不共线。P4.2 只为**同一平面**的\
                             板/膜生成统一的结点局部基；不同法向同结点会让方向约束\
                             互相冲突（一个结点的零刚度子空间不是两者并集）。请把不同\
                             法向的面拆到不同结点（加连接单元/壳），或改用 shell4",
                            model.node(p).id,
                            n0[0],
                            n0[1],
                            n0[2],
                            normal[0],
                            normal[1],
                            normal[2]
                        )));
                    }
                }
            }
            if !aligned {
                inclined[p] = true;
                if axes[p].is_none() {
                    axes[p] = Some(*frame);
                }
            }
        }
    }

    // 只有"至少一个倾斜面"的结点才需要自动基；混有轴对齐面（法向必然不同）
    // 会在上面的冲突检查里被拒绝，所以这里不会留下"倾斜 + 轴对齐"的结点。
    let mut has_any = false;
    for p in 0..n {
        if inclined[p] {
            has_any = true;
        } else {
            axes[p] = None;
        }
    }
    Ok(AutoBases { axes, has_any })
}

/// 全局自由度向量 → 局部自由度向量（`v_local = R·v_global`，逐结点）。
///
/// 非线性静力 / 弧长法（P4.2 自动局部基）共用。
pub(crate) fn rotate_dof_to_local(
    rot: &[Option<Vec<f64>>],
    ndf: usize,
    v_global: &[f64],
) -> Vec<f64> {
    let mut out = v_global.to_vec();
    for (pos, blk) in rot.iter().enumerate() {
        let Some(m) = blk else { continue };
        let base = pos * ndf;
        for i in 0..ndf {
            let mut s = 0.0;
            for j in 0..ndf {
                s += m[i * ndf + j] * v_global[base + j];
            }
            out[base + i] = s;
        }
    }
    out
}

/// 局部自由度向量 → 全局自由度向量（`v_global = Rᵀ·v_local`，逐结点）。
///
/// 模态振型（P4.2 倾斜纯板/纯膜）也用它把局部系振型旋回全局，见
/// [`crate::modal::solve_modal`]。
pub(crate) fn rotate_dof_to_global(
    rot: &[Option<Vec<f64>>],
    ndf: usize,
    v_local: &[f64],
) -> Vec<f64> {
    let mut out = v_local.to_vec();
    for (pos, blk) in rot.iter().enumerate() {
        let Some(m) = blk else { continue };
        let base = pos * ndf;
        for i in 0..ndf {
            let mut s = 0.0;
            for j in 0..ndf {
                s += m[j * ndf + i] * v_local[base + j];
            }
            out[base + i] = s;
        }
    }
    out
}

/// 把单元刚度旋到结点局部系：`K' = R·K·Rᵀ`，`R = blockdiag(R_1, …, R_n)`。
///
/// 返回 `Ok(None)` 表示该单元**没有任何结点**带非恒等局部轴 —— 调用方必须原样
/// 使用全局刚度（不复制、不乘单位矩阵），以保证既有模型装配值逐位不变。
///
/// 单元的自由度分量集合必须在该结点旋转下**封闭**（旋转不会把单元使用的分量与
/// 未参与该单元的全局分量耦合）；否则只转这个子块是不自洽的，显式报
/// `NOT_IMPLEMENTED`（fail-closed）。
pub(crate) fn rotate_element_stiffness(
    model: &Model,
    element: &dyn crate::element::Element,
    rot: &[Option<Vec<f64>>],
    k_global: &[f64],
    nl: usize,
) -> Result<Option<Vec<f64>>> {
    let mut ids = Vec::new();
    element.node_ids(&mut ids);
    let comps = element.comps();
    let nc = comps.len();
    if nc == 0 || nl != ids.len() * nc {
        return Err(FemError::Dimension(format!(
            "element {} 的自由度布局异常：nl = {nl}，comps = {nc}，节点数 = {}",
            element.id(),
            ids.len()
        )));
    }
    let ndf = model.ndf;
    let mut blocks: Vec<Option<Vec<f64>>> = Vec::with_capacity(ids.len());
    let mut any = false;
    for &id in &ids {
        let pos = model.node_pos(id)?;
        let Some(m) = &rot[pos] else {
            blocks.push(None);
            continue;
        };
        // 封闭性：单元分量 ci 不得与未参与该单元的全局分量 p 发生旋转耦合
        for &ci in comps {
            for p in 0..ndf {
                if comps.contains(&p) || m[ci * ndf + p] == 0.0 {
                    continue;
                }
                return Err(FemError::NotImplemented(
                    "结点局部坐标轴目前只支持线性静力，且要求单元自由度分量集合在结点\
                     旋转下封闭：该单元使用了分量，但结点旋转会把它与未参与该单元的全局\
                     分量耦合，只转子块会不自洽。请把局部轴改到与单元自由度一致的方向，\
                     或改用覆盖全部相关分量的单元/等价建模",
                ));
            }
        }
        // 单元分量上的子块 T_k（nc × nc）
        let mut t = vec![0.0f64; nc * nc];
        for (i, &ci) in comps.iter().enumerate() {
            for (j, &cj) in comps.iter().enumerate() {
                t[i * nc + j] = m[ci * ndf + cj];
            }
        }
        blocks.push(Some(t));
        any = true;
    }
    if !any {
        return Ok(None);
    }
    let nn = ids.len();
    let mut out = vec![0.0f64; nl * nl];
    let mut tmp = vec![0.0f64; nc * nc];
    for ka in 0..nn {
        for kb in 0..nn {
            let ta = blocks[ka].as_deref();
            let tb = blocks[kb].as_deref();
            // tmp = (T_a 或 I)·K_ab
            for i in 0..nc {
                for q in 0..nc {
                    tmp[i * nc + q] = match ta {
                        None => k_global[(ka * nc + i) * nl + kb * nc + q],
                        Some(t) => {
                            let mut s = 0.0;
                            for p in 0..nc {
                                s += t[i * nc + p] * k_global[(ka * nc + p) * nl + kb * nc + q];
                            }
                            s
                        }
                    };
                }
            }
            // out = tmp·(T_b 或 I)ᵀ
            for i in 0..nc {
                for j in 0..nc {
                    out[(ka * nc + i) * nl + kb * nc + j] = match tb {
                        None => tmp[i * nc + j],
                        Some(t) => {
                            let mut s = 0.0;
                            for q in 0..nc {
                                s += tmp[i * nc + q] * t[j * nc + q];
                            }
                            s
                        }
                    };
                }
            }
        }
    }
    Ok(Some(out))
}

/// 单元向量（内力 / 等效节点荷载，全局分量）→ **方程基**（结点局部基）。
///
/// `v_local[i] = T_a·v_global[i]`（逐结点块对角旋转，无结点间耦合）。
/// 无任何旋转时返回 `None`（调用方继续用原向量，数值逐位不变）。
pub(crate) fn rotate_element_vector(
    model: &Model,
    element: &dyn crate::element::Element,
    rot: &[Option<Vec<f64>>],
    v_global: &[f64],
    nl: usize,
) -> Result<Option<Vec<f64>>> {
    let mut ids = Vec::new();
    element.node_ids(&mut ids);
    let comps = element.comps();
    let nc = comps.len();
    if nc == 0 || nl != ids.len() * nc || v_global.len() != nl {
        return Err(FemError::Dimension(format!(
            "element {} 的自由度布局异常：nl = {nl}，comps = {nc}，节点数 = {}",
            element.id(),
            ids.len()
        )));
    }
    let ndf = model.ndf;
    let mut out = v_global.to_vec();
    let mut any = false;
    for (k, &id) in ids.iter().enumerate() {
        let pos = model.node_pos(id)?;
        let Some(m) = &rot[pos] else {
            continue;
        };
        any = true;
        for (i, &ci) in comps.iter().enumerate() {
            let mut s = 0.0f64;
            for (j, &cj) in comps.iter().enumerate() {
                s += m[ci * ndf + cj] * v_global[k * nc + j];
            }
            out[k * nc + i] = s;
        }
    }
    Ok(any.then_some(out))
}

/// **P4.2 非线性路径的自动结点局部基**（只含内核自动基；用户局部轴已被
/// [`ensure_no_node_axes`] 拒绝）。
pub(crate) struct NonlinearRotation {
    /// 逐结点旋转块（`ndf × ndf`，全局 → 局部）；全 `None` = 无需旋转
    pub rot: Vec<Option<Vec<f64>>>,
    /// 是否存在自动基（`false` 时非线性路径与 P4.1 **逐位相同**）
    pub has_any: bool,
}

/// 计算非线性静力 / 弧长法的自动局部基（与线性装配同一套 [`auto_node_bases`]）。
pub(crate) fn nonlinear_rotation(model: &Model) -> Result<NonlinearRotation> {
    let ndf = model.ndf;
    let u_zero = vec![0.0f64; model.n_dofs()];
    let auto = auto_node_bases(model, &u_zero)?;
    let mut rot = vec![None; model.n_nodes()];
    if auto.has_any {
        for pos in 0..model.n_nodes() {
            let Some(axes) = auto.axes[pos] else {
                continue;
            };
            let block = rot_block(&axes, ndf, model.dim()).ok_or_else(|| {
                FemError::Invalid(format!(
                    "节点 {} 的自动局部基无法装配：模型 ndf = {ndf} 没有可定义的旋转语义",
                    model.node(pos).id
                ))
            })?;
            rot[pos] = Some(block);
        }
    }
    Ok(NonlinearRotation {
        rot,
        has_any: auto.has_any,
    })
}

/// **P4.2 非线性/弧长路径的零刚度自动约束**：与线性路径同口径，但按当前
/// **方程基**（自动局部基）装配对角线后判定。
///
/// `loads_total` 是 λ=1 的总外荷载 `f_applied + f_equiv`（全局分量）。返回被
/// 隐式固定的全局自由度（升序）；被抑制方向上有非零荷载时显式 `INVALID_MODEL`
/// （与线性路径同一套错误文案）。
///
/// 该入口只对"含纯板/纯膜或实体单元"的模型调用一次；无声明时返回空。
pub(crate) fn nonlinear_auto_constrained(
    model: &Model,
    rotation: &NonlinearRotation,
    loads_total: &[f64],
) -> Result<Vec<usize>> {
    let n = model.n_dofs();
    let ndf = model.ndf;
    let u_zero = vec![0.0f64; n];

    // ---- 1) 收集声明（与线性装配同口径）
    let mut suppressed: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut any = false;
    for element in &model.elements {
        if !(element.is_plate_or_membrane()
            || element.is_tension_membrane()
            || element.is_solid()
            || element.is_geometric_solid()
            || element.is_material_solid())
        {
            continue;
        }
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &u_zero,
            dof_index: &dof_index,
        };
        let comps = element.suppressed_global_comps(&ctx, ndf)?;
        if comps.is_empty() {
            continue;
        }
        any = true;
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        for node_id in ids {
            let pos = model.node_pos(node_id)?;
            for &c in &comps {
                suppressed[model.dof_index(pos, c)].push(element.id());
            }
        }
    }
    if !any {
        return Ok(Vec::new());
    }

    // ---- 2) 方程基下的对角线（u = 0 的切线；含弹簧）
    let mut diag = vec![0.0f64; n];
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &u_zero,
            dof_index: &dof_index,
        };
        // 线性装配使用**弹性/有效刚度**：默认等价于 `tangent`（既有单元逐位
        // 不变）；非线性 Link 覆盖为 SAP 有效刚度（线性分析用 effectiveStiffness）。
        let k_global = element.elastic_stiffness(&ctx)?;
        let nl = dof_index.len();
        let rotated = if rotation.has_any {
            rotate_element_stiffness(model, element.as_ref(), &rotation.rot, &k_global, nl)?
        } else {
            None
        };
        let k = rotated.as_deref().unwrap_or(&k_global);
        for (a, &d) in dof_index.iter().enumerate() {
            diag[d] += k[a * nl + a];
        }
    }
    for pos in 0..model.n_nodes() {
        for c in 0..ndf {
            let d = model.dof_index(pos, c);
            diag[d] += model.spring_stiffness(pos, c);
        }
    }

    // ---- 3) 荷载转到方程基（倾斜结点）；判零用相对容差
    let loads_local = if rotation.has_any {
        rotate_dof_to_local(&rotation.rot, ndf, loads_total)
    } else {
        loads_total.to_vec()
    };
    // 逐结点最大 |diag| 与最大荷载（判零的相对基准）。
    //
    // ⚠️ 非线性路径**一律**用相对容差（不只是倾斜结点）：共旋纯板/纯膜的
    // 一致切线在 u = 0 处由 `BᵀKB` 与转动列的数值差分组成，被抑制方向（板
    // `u,v,θz`；膜 `w,θx,θy,θz`）的局部零行会留下 `~ε·‖K‖` 的残量
    // （实测膜转动对角 4.6e-7 vs 平动 9.9e9）。轴对齐线性 plate4 不走本函数
    // （非线性路径已显式拒绝线性纯板/纯膜），所以这里不影响 P4.1 的精确 0 语义。
    let n_nodes = model.n_nodes();
    let mut node_scale = vec![0.0f64; n_nodes];
    let mut node_load_scale = vec![0.0f64; n_nodes];
    for d in 0..n {
        let pos = d / ndf;
        node_scale[pos] = node_scale[pos].max(diag[d].abs());
        node_load_scale[pos] = node_load_scale[pos].max(loads_local[d].abs());
    }

    let mut out = Vec::new();
    for d in 0..n {
        if suppressed[d].is_empty() {
            continue;
        }
        let pos = d / ndf;
        let comp = d % ndf;
        if model.has_spring(pos, comp) {
            continue;
        }
        if diag[d].abs() > AUTO_BASIS_ZERO_TOL * node_scale[pos] {
            continue;
        }
        let load = loads_local[d];
        if load.abs() > AUTO_BASIS_ZERO_TOL * node_load_scale[pos] {
            let owners = suppressed[d]
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(FemError::Invalid(format!(
                "节点 {} 的 {}（分量 {comp}）被纯板/纯膜/实体单元 [{owners}] 声明为无刚度，                 但该自由度上有荷载 {load}：非线性分析的荷载没有传力路径。                 请移走该荷载、改用能传递该分量的单元（如 shell4 / shell4_corotational），                 或显式约束该自由度 —— 内核不会为它补伪刚度",
                model.node(pos).id,
                model.dof_name(comp)
            )));
        }
        out.push(d);
    }
    Ok(out)
}

/// **P4.2 非线性/弧长路径的反力**（含自动局部基的整结点口径）。
///
/// * 有自动局部基的结点：只要该结点有任何支座（显式约束 = `constraint_value`
///   非 `None`，或弹簧），**全局** `R = Σf_int − λ·F_applied`（与线性路径的
///   结点局部轴口径一致）；
/// * 其余结点沿用旧逐分量口径（`fixed → f_int − λF`，弹簧 → `−k·u`）；
/// * `spring_global` 是**全局**弹簧力向量（见 [`spring_forces_rotated`]）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn nonlinear_reactions(
    model: &Model,
    rot: &[Option<Vec<f64>>],
    has_any: bool,
    auto_fixed: &[bool],
    f_int_global: &[f64],
    f_applied_global: &[f64],
    lam: f64,
    spring_global: &[f64],
) -> Vec<f64> {
    let n = model.n_dofs();
    let ndf = model.ndf;
    let mut reactions = vec![0.0f64; n];
    if !has_any {
        for pos in 0..model.n_nodes() {
            for c in 0..ndf {
                let d = model.dof_index(pos, c);
                if model.constraint_value(pos, c).is_some() || auto_fixed[d] {
                    reactions[d] = f_int_global[d] - lam * f_applied_global[d];
                } else if model.has_spring(pos, c) {
                    reactions[d] = -spring_global[d];
                }
            }
        }
        return reactions;
    }
    let mut node_supported = vec![false; model.n_nodes()];
    for (pos, supported) in node_supported.iter_mut().enumerate() {
        for c in 0..ndf {
            let d = model.dof_index(pos, c);
            if model.constraint_value(pos, c).is_some() || model.has_spring(pos, c) || auto_fixed[d]
            {
                *supported = true;
            }
        }
    }
    for pos in 0..model.n_nodes() {
        for c in 0..ndf {
            let d = model.dof_index(pos, c);
            if rot[pos].is_some() {
                if node_supported[pos] {
                    reactions[d] = f_int_global[d] - lam * f_applied_global[d];
                }
            } else if model.constraint_value(pos, c).is_some() || auto_fixed[d] {
                reactions[d] = f_int_global[d] - lam * f_applied_global[d];
            } else if model.has_spring(pos, c) {
                reactions[d] = -spring_global[d];
            }
        }
    }
    reactions
}

/// 弹簧力 `k·u` 的**全局**版本（P4.2 自动局部基）：局部对角弹簧力旋回全局。
pub(crate) fn spring_forces_rotated(
    model: &Model,
    rot: &[Option<Vec<f64>>],
    has_any: bool,
    u: &[f64],
) -> Vec<f64> {
    let local = spring_forces(model, u);
    if has_any {
        rotate_dof_to_global(rot, model.ndf, &local)
    } else {
        local
    }
}

/// **能力边界**：结点局部坐标轴目前只在**线性静力**里实现（fail-closed）。
///
/// 模态 / 屈曲 / 瞬态 / 非线性静力 / 弧长法 / 施工阶段 / P-Δ 入口都调用本函数。
/// 局部轴会改变特征向量方向与几何刚度的一致性，半支持等于给错结果 —— 因此
/// 一旦发现任一结点有局部轴就显式报 `NOT_IMPLEMENTED`，并给出等价建模替代。
pub(crate) fn ensure_no_node_axes(model: &Model) -> Result<()> {
    if model.has_node_axes() {
        return Err(FemError::NotImplemented(
            "结点局部坐标轴目前只支持线性静力（solve_linear / solveStatic 及其 \
             LDLᵀ / 迭代 / 复用分解变体）：模态、屈曲、瞬态、非线性静力、弧长法、\
             施工阶段、P-Δ、影响线 / 移动荷载均未实现局部坐标轴。斜向约束请改为\
             等价建模：把斜向约束方向分解到全局分量（或用斜杆 / 刚性杆单元表达\
             约束方向），或把整根构件与支座一起转到目标方向后用全局坐标轴建模",
        ));
    }
    Ok(())
}

/// 荷载输入的基本校验（有限值）：装配与逐工况 RHS 重建共用同一口径。
fn validate_load_inputs(loads: &Loads, gravity: f64) -> Result<()> {
    if !gravity.is_finite() {
        return Err(FemError::Invalid(format!(
            "重力加速度 gravity 必须为有限值（实际 {gravity}）"
        )));
    }
    for (&(node, comp), &v) in loads.iter() {
        if !v.is_finite() {
            return Err(FemError::Invalid(format!(
                "节点 {node} 分量 {comp} 荷载值必须有限（实际 {v}）"
            )));
        }
    }
    Ok(())
}

/// 把结点集中荷载累加到**全局** `f_applied`。
///
/// 校验与装配层完全同口径（未知节点 / 分量越界 / 荷载落在不进入方程组的
/// 自由度上），错误消息保持与旧路径一致。`dof_in_system` 是 MPC 消元前的
/// 自由度集合（见 [`Assembly::dof_in_system`]）。
fn add_nodal_loads(
    model: &Model,
    loads: &Loads,
    dof_in_system: &[bool],
    f_applied: &mut [f64],
) -> Result<()> {
    for (&(node, comp), &value) in loads.iter() {
        let pos = model.node_pos(node)?;
        if comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "load component {comp} exceeds ndf {}",
                model.ndf
            )));
        }
        let d = model.dof_index(pos, comp);
        if !dof_in_system[d] {
            return Err(FemError::Invalid(format!(
                "荷载施加在无效自由度上（节点 {node} 分量 {comp}）：\
                 该自由度被端部释放或无任何单元使用"
            )));
        }
        f_applied[d] += value;
    }
    Ok(())
}

/// 累加一个单元的**荷载贡献**（只算荷载，不碰刚度）。
///
/// 调用顺序与装配层完全一致：先 [等效节点荷载](Element::equivalent_nodal_loads)
/// （它同时清掉上一个工况残留的自重状态），再在 `gravity != 0` 时算
/// [自重](Element::self_weight)，最后算 [集中质量](Element::lumped_mass)。
///
/// `include_weight_and_mass = false` 时只累加**等效节点荷载**（分布荷载 / 壳压 /
/// 温度 / 初应变等基本单元荷载），跳过自重与集中质量 —— 这是
/// `LinearCase::gravity_elements` 的过滤口径。
fn add_element_loads(
    element: &dyn Element,
    ctx: &ElemCtx<'_>,
    gravity: f64,
    include_weight_and_mass: bool,
    f_applied: &mut [f64],
    f_equiv: &mut [f64],
    mass: &mut [f64],
) -> Result<()> {
    let nl = ctx.dof_index.len();
    // 分布荷载 → 等效节点荷载（离散化手段，不参与反力平衡）
    let f_eq = element.equivalent_nodal_loads(ctx)?;
    for a in 0..nl {
        f_equiv[ctx.dof_index[a]] += f_eq[a];
    }
    if !include_weight_and_mass {
        return Ok(());
    }
    // 自重（真实外力）
    if gravity != 0.0 {
        let sw = element.self_weight(ctx, gravity)?;
        for a in 0..nl {
            f_applied[ctx.dof_index[a]] += sw[a];
        }
    }
    // 集中质量
    let m = element.lumped_mass(ctx)?;
    for a in 0..nl {
        mass[ctx.dof_index[a]] += m[a];
    }
    Ok(())
}

/// 累加用户指定的结点集中质量（不受 `gravity_elements` 过滤）。
fn add_nodal_masses(model: &Model, mass: &mut [f64]) {
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let m = model.nodal_mass(pos, c);
            if m != 0.0 {
                mass[model.dof_index(pos, c)] += m;
            }
        }
    }
}

/// 只依赖荷载/质量的全局向量：`f_applied`（真实外力）、`f_equiv`（等效节点
/// 荷载）、`mass`（集中质量）。逐工况求解（[`FactoredSystem::solve_case`]）用
/// 它重建右端项与结果，不重新装配刚度。
struct LoadVectors {
    f_applied: Vec<f64>,
    f_equiv: Vec<f64>,
    mass: Vec<f64>,
}

impl LoadVectors {
    fn zeros(n: usize) -> Self {
        Self {
            f_applied: vec![0.0; n],
            f_equiv: vec![0.0; n],
            mass: vec![0.0; n],
        }
    }
}

/// 按 `gravity` / `gravity_elements` 从**当前模型**重新计算单元的等效荷载、
/// 自重与集中质量。
///
/// * 基本单元荷载（分布荷载 / 壳压 / 温度 / 初应变）始终计入；
/// * `gravity_elements = Some(ids)` 只把列出的单元计入**自重与集中质量**
///   （两者的口径一致），未列出的单元仍贡献基本单元荷载；
/// * 结点集中质量不是单元属性，始终计入（不参与按单元过滤）；
/// * `None` 表示全部单元计入。
///
/// 单元顺序与 [`assemble_with_reference`] 的装配顺序一致，因此同一模型、同一
/// 荷载状态下的累加结果与旧路径**逐位相同**。
fn assemble_case_element_loads(
    model: &Model,
    gravity: f64,
    gravity_elements: Option<&[u32]>,
    out: &mut LoadVectors,
) -> Result<()> {
    let filter: Option<HashSet<u32>> = match gravity_elements {
        None => None,
        Some(ids) => {
            let known: HashSet<u32> = model.elements.iter().map(|e| e.id()).collect();
            let mut set = HashSet::with_capacity(ids.len());
            for &id in ids {
                if !known.contains(&id) {
                    return Err(FemError::Invalid(format!(
                        "gravity_elements 含未知单元号 {id}（模型中没有该单元）"
                    )));
                }
                set.insert(id);
            }
            Some(set)
        }
    };
    let n = model.n_dofs();
    let u_zero = vec![0.0f64; n];
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &u_zero,
            dof_index: &dof_index,
        };
        let include_weight_and_mass = filter
            .as_ref()
            .map(|set| set.contains(&element.id()))
            .unwrap_or(true);
        add_element_loads(
            element.as_ref(),
            &ctx,
            gravity,
            include_weight_and_mass,
            &mut out.f_applied,
            &mut out.f_equiv,
            &mut out.mass,
        )?;
    }
    add_nodal_masses(model, &mut out.mass);
    Ok(())
}

/// 装配时的荷载/质量装配模式。
#[derive(Clone, Copy, PartialEq, Eq)]
enum AssemblyLoadMode {
    /// 完整装配：外力 + 单元等效荷载 + 自重 + 集中质量（线性静力）。
    Full,
    /// 仅装配刚度与集中质量（模态 / 瞬态 / 屈曲 / P-Δ）：
    /// 跳过 `equivalent_nodal_loads` 与 `self_weight`，从而不清空前序静力分析
    /// 缓存在单元上的自重状态（如 `solve_linear_with_gravity` 接续
    /// `solve_buckling_with_displacements` 或 `solve_pdelta`）。
    MassOnly,
    /// 仅装配刚度与约束（`FactoredSystem` 批量逐工况入口）。
    None,
}

/// 装配：遍历单元，累加刚度、等效节点荷载、自重与集中质量。
///
/// # 结点局部坐标轴
///
/// 结点设了 [`crate::model::Model::set_node_axes`] 时，方程组建在**结点局部系**
/// 上（否则斜向约束无法表达）：
///
/// ```text
///   K_ab' = R_a · K_ab · R_bᵀ                  （单元刚度块旋到局部）
///   f_local = R · f_global                     （结点荷载：全局输入 → 局部方程组）
///   u_local = 局部解，求解后 u_global = Rᵀ·u_local 交给结果恢复
///   K_s    = diag(k) 直接加到局部对角            （弹簧沿局部方向）
/// ```
///
/// 无局部轴（或轴恰为单位矩阵）的结点 `R = I`：**跳过乘法而不是乘单位矩阵**，
/// 保证既有模型装配值**逐位不变**。恢复结果（反力/弹簧力/单元端力）一律按
/// **全局**分量输出。
/// 带**悬链线预加载参考位移**的装配（`reference_u = None` 时与 [`assemble`]
/// 逐位等价）。
///
/// * 单元刚度/内力在 `u_ref` 处取值（对悬链线即预加载平衡构形）；
/// * 右端偏置 `K_t(u_ref)·u_ref` 加入 `rhs_offset`，使线性求解得到**总位移**；
/// * 悬链线单元按 `λ = 1` 取参考荷载（与预平衡求解一致）。
///
/// `load_mode` 控制荷载/质量是否参与装配：
/// * `Full` —— 线性静力：完整装配外力、等效荷载、自重与质量；
/// * `MassOnly` —— 模态/瞬态/屈曲/P-Δ：只装刚度与质量，不触碰单元自重缓存；
/// * `None` —— 批量逐工况 `FactoredSystem`：只装刚度与约束。
fn assemble_with_reference(
    model: &Model,
    loads: &Loads,
    gravity: f64,
    reference_u: Option<&[f64]>,
    load_mode: AssemblyLoadMode,
) -> Result<Assembly> {
    validate_load_inputs(loads, gravity)?;
    // P5.2b：材料非线性实体 `hex8_j2` 不进线性装配 —— 线性静力不调用
    // `set_trial`/`commit`，没有返回映射与每步 commit/rollback 的塑性状态机，
    // 屈服后按线弹性算会静默错误（fail-closed）。非线性静力 / 弧长法自建装配，
    // 不经过本函数。
    model.ensure_no_material_solid("线性静力")?;
    // P4-B：张拉膜只接入非线性静力（只拉状态与预张力释放没有线性语义）。
    model.ensure_no_tension_membrane("线性静力")?;
    // ADR-0001：悬链线索在参考预加载平衡构形上线性化（见
    // `catenary_reference` / `assemble_with_reference`）。预加载平衡求解失败时
    // 会在进入装配前显式报错，不会退化成直线索。
    // 端部释放的**机构限制**：两端同名平动/扭转释放已在单元建模期拒绝；
    // 这里再查全局机构（某节点自由度被全部相邻单元释放且无支座/弹簧 ⇒ 该方向
    // 无任何刚度来源）。混合释放（Conflict）是正常铰接节点，**不**报错。
    model.check_release_mechanisms()?;
    let n = model.n_dofs();
    let states = model.dof_states()?;
    // 只要存在端部释放（`Released` 或 `Conflict`）就启用近奇异/机构探测
    // （见 `check_mechanism_probe`）；普通模型完全跳过，开销与旧版一致。
    // 注意不能用"只检查 Released"：单侧内部铰的铰节点是 `Conflict`（另一侧连续），
    // 但当另一侧支座转角也自由时整体仍是机构。
    let has_element_release = states.iter().any(|row| {
        row.iter()
            .any(|s| matches!(s, DofState::Released | DofState::Conflict))
    });

    // ---- 0. 系统自由度映射：被端部释放或无人使用的自由度不进入方程组
    //
    // `Active`（有未释放单元）与 `Conflict`（部分单元释放、部分未释放 —— 梁端
    // 铰接 + 柱刚接）都由单元提供刚度，**必须**进入方程组；`Released`（全部
    // 相邻单元释放）与 `Unused` 没有单元刚度来源，只在挂了弹簧 / 参与 MPC 时进入。
    //
    // 例外 1：**挂了弹簧支座**的自由度即使没有单元使用，也必须进入方程组 ——
    // 弹簧本身就是它的刚度来源（典型场景：只有弹簧支撑的节点、半刚性连接的
    // 铰接端转动自由度）。
    //
    // 例外 2：**MPC 涉及的自由度**（从 + 主）也必须进方程组 —— 主自由度可能
    // 没有任何单元（例如 `add_rigid_diaphragm` 自动创建的楼板控制节点，
    // 它的刚度完全由从自由度凝聚而来）；从自由度即使 Unused，也可能带荷载
    // （要经 Tᵀ 凝聚到主自由度上），或需要有"实际位移"来算弹簧力。
    // 没有 MPC 时这个条件恒假，装配路径与旧版**逐位相同**。
    let ndf = model.ndf;
    let u_zero = vec![0.0f64; n];

    // ---- 0a. P4.1/P5.1：先收集"被单元声明为无刚度"的全局分量
    //
    // 为什么必须在**自由度分类之前**做：实体单元 `Hex8`/`Tet4` 的 `comps` 只有
    // `[0,1,2]`，6 自由度模型里它们的转动分量在 `dof_states` 里是 `Unused`
    // （没有任何单元使用），本来不会进入方程组，也就无法沿用"零对角自动约束"。
    // 这里把声明过的分量先纳入系统自由度，再由步骤 3b 按同一规则处理：
    // 无荷载 → 隐式固定并列入 `auto_constrained`；有荷载 → `INVALID_MODEL`。
    //
    // 没有纯板/纯膜、也没有 P5.1 实体单元时 `suppressed == None`，该段完全跳过，
    // 既有模型（框架/壳/桁架…）的自由度映射与装配路径**逐位不变**。
    let mut suppressed: Option<Vec<Vec<u32>>> = None;
    if model.elements.iter().any(|e| {
        e.is_plate_or_membrane()
            || e.is_tension_membrane()
            || e.is_solid()
            || e.is_geometric_solid()
            || e.is_material_solid()
    }) {
        let sup = suppressed.get_or_insert_with(|| vec![Vec::new(); n]);
        for element in &model.elements {
            let coords = model.element_coords(element.as_ref())?;
            let dof_index = model.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &u_zero,
                dof_index: &dof_index,
            };
            let comps = element.suppressed_global_comps(&ctx, ndf)?;
            if comps.is_empty() {
                continue;
            }
            // 倾斜纯板/纯膜返回的是**结点自动局部基**下的分量（P4.2）：
            // 结点局部基由 `auto_node_bases` 保证与该单元的面局部基同向。
            let mut ids = Vec::new();
            element.node_ids(&mut ids);
            for node_id in ids {
                let pos = model.node_pos(node_id)?;
                for &c in &comps {
                    sup[model.dof_index(pos, c)].push(element.id());
                }
            }
        }
        // 若没有任何单元真正声明（例如 `ndf = 3` 的纯实体：没有转动分量），
        // 归一为 `None`：既跳过步骤 3b，也**不**触发"结点局部轴与自动约束
        // 互斥"的拒绝 —— 纯实体 ndf=3 + 局部轴的线性静力本来就支持。
        if suppressed
            .as_ref()
            .is_some_and(|s| s.iter().all(|v| v.is_empty()))
        {
            suppressed = None;
        }
    }

    // ---- 0b. 用户显式结点局部轴（`Model::set_node_axes`）
    let user_rot = node_rot_blocks(model)?;
    let has_user_axes = user_rot.iter().any(|r| r.is_some());
    // P4.1 的 fail-closed 语义保留：纯板/纯膜的零刚度自动约束在**结点局部基**
    // 下判定（轴对齐 = 全局轴；倾斜 = 内核自动基）。用户再显式设局部轴时，
    // 两套基的方向约定可能互相覆盖（P4.2 明确要求"不静默覆盖"）⇒ 显式拒绝。
    if has_user_axes && suppressed.is_some() {
        return Err(FemError::NotImplementedOwned(
            concat!(
                "纯板/纯膜（plate4 / membrane4）不支持与用户显式结点局部坐标轴同时使用：",
                "零刚度自动约束在**结点局部基**下判定（轴对齐面用全局轴，倾斜面由内核",
                "按面法向自动生成局部基，P4.2）。用户 setNodeAxes 会与自动基冲突，",
                "内核不静默覆盖。请去掉结点的显式局部轴 —— 倾斜面已不需要它；",
                "或改用 shell4（完整壳）并自行设置局部轴"
            )
            .into(),
        ));
    }

    // ---- 0c. P4.2 自动结点局部基（倾斜纯板/纯膜）
    //
    // 轴对齐面（局部基 = 全局轴）**不生成**任何旋转：`rot` 保持 `None`，
    // 装配路径与 P4.1 **逐位相同**。只有倾斜面才把该结点的平移/转动自由度
    // 旋到"法向 + 两个面内方向"上，零刚度自动约束随后在局部基下判定。
    let auto_bases = auto_node_bases(model, &u_zero)?;
    let mut rot = user_rot;
    if auto_bases.has_any {
        for (pos, slot) in rot.iter_mut().enumerate() {
            let Some(axes) = auto_bases.axes[pos] else {
                continue;
            };
            let block = rot_block(&axes, ndf, model.dim()).ok_or_else(|| {
                FemError::Invalid(format!(
                    "节点 {} 的自动局部基无法装配：模型 ndf = {ndf} 没有可定义的旋转语义",
                    model.node(pos).id
                ))
            })?;
            debug_assert!(!is_identity_block(&block, ndf));
            *slot = Some(block);
        }
    }
    let auto_local_axes = auto_bases.as_axes_list(model);
    let has_axes = rot.iter().any(|r| r.is_some());

    let mpc = crate::mpc::build_reduction(model)?;
    // 局部轴与 MPC 互斥（fail-closed）：MPC 方程写在**全局**自由度上，与按局部系
    // 装配的方程组不是同一个自由度基；半支持会给出静默错误的结果。
    if has_axes && mpc.is_some() {
        return Err(FemError::NotImplemented(concat!(
            "结点局部坐标轴（含 P4.2 为倾斜纯板/纯膜自动生成的局部基）暂不支持与 ",
            "MPC（多点约束）同时使用：MPC 方程写在全局自由度上，与按局部系装配的",
            "自由度基不一致。请把斜向约束改为等价建模（分解到全局分量），或把 MPC ",
            "与局部轴拆到两次分析里分别施加"
        )));
    }

    let mut sys_of_dof = vec![usize::MAX; n];
    let mut sys_to_dof: Vec<usize> = Vec::new();
    for (pos, node_states) in states.iter().enumerate().take(model.n_nodes()) {
        for (c, state) in node_states.iter().enumerate().take(model.ndf) {
            let d = model.dof_index(pos, c);
            let in_mpc = mpc.as_ref().map(|m| m.is_mpc_dof(d)).unwrap_or(false);
            // 被纯板/纯膜或实体单元声明为无刚度的分量也必须进入方程组：
            // 这样零对角自动约束才能固定它，或在其上有荷载时点名报错。
            let declared_zero = suppressed
                .as_ref()
                .map(|s| !s[d].is_empty())
                .unwrap_or(false);
            if state.contributes_stiffness() || model.has_spring(pos, c) || in_mpc || declared_zero
            {
                sys_of_dof[d] = sys_to_dof.len();
                sys_to_dof.push(d);
            }
        }
    }
    let ns = sys_to_dof.len();
    if ns == 0 {
        return Err(FemError::Invalid(
            "模型没有任何有效自由度（单元为空或全部自由度被释放）".into(),
        ));
    }
    // 消元前的"自由度是否进入方程组"：`FactoredSystem` 的荷载校验与装配层同口径
    // （MPC 从自由度允许施加荷载，随后经 Tᵀ 凝聚）。
    let dof_in_system: Vec<bool> = sys_of_dof.iter().map(|&s| s != usize::MAX).collect();

    // ---- 1. 外荷载向量（全局自由度坐标）
    //
    // ⚠️ 区分两类荷载：
    //   `f_applied` —— **真实外力**（集中荷载 + 自重）：参与反力平衡；
    //   `f_equiv`   —— 单元分布荷载的**等效节点荷载**：只是离散化手段，
    //                  不是作用在节点上的外力，**不能**参与反力平衡。
    // 早期版本把两者混在一起，导致简支梁的反力分配错误（68750/31250 而非 50000/50000）。
    let mut f_applied = vec![0.0f64; n];
    let mut f_equiv = vec![0.0f64; n];
    if load_mode == AssemblyLoadMode::Full {
        add_nodal_loads(model, loads, &dof_in_system, &mut f_applied)?;
    }

    // ---- 2. 装配全局刚度、等效节点荷载、自重与集中质量
    let t0 = Instant::now();
    // 预估下三角 COO 项数：2 节点单元下三角约 2*ndf*(2*ndf+1)/2；预分配减少重分配次数
    let est_per_elem = (ndf * (2 * ndf + 1)).max(4);
    let mut asm =
        CooAssembler::with_capacity(ns, model.elements.len().saturating_mul(est_per_elem));
    let mut mass = vec![0.0f64; n];

    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        if reference_u.is_some() && element.is_catenary_cable() {
            element.set_load_factor(1.0);
        }
        let ctx = ElemCtx {
            coords: &coords,
            u: reference_u.unwrap_or(&u_zero),
            dof_index: &dof_index,
        };
        let k_global = element.elastic_stiffness(&ctx)?;
        let nl = dof_index.len();
        if k_global.len() != nl * nl {
            return Err(FemError::Dimension(format!(
                "element {} returned {} stiffness entries, expected {}",
                element.id(),
                k_global.len(),
                nl * nl
            )));
        }
        // 结点局部坐标轴：`K_ab' = R_a·K_ab·R_bᵀ`。
        // 无轴（或该单元不涉及任何带轴结点）时返回 `None`，下面继续用**原始**
        // `k_global` —— 不复制、不乘单位矩阵，既有模型装配值逐位不变。
        let rotated = if has_axes {
            rotate_element_stiffness(model, element.as_ref(), &rot, &k_global, nl)?
        } else {
            None
        };
        let k_use: &[f64] = rotated.as_deref().unwrap_or(&k_global);
        for a in 0..nl {
            for b in 0..nl {
                let sa = sys_of_dof[dof_index[a]];
                let sb = sys_of_dof[dof_index[b]];
                if sa == usize::MAX || sb == usize::MAX {
                    continue;
                }
                // ⚠️ 只装配**下三角**：刚度矩阵严格对称（对称存储），
                // 既省一半内存与装配量，又能保证展开后的矩阵**逐位严格对称** ——
                // 否则 TᵀKT 的浮点不对称会让共轭梯度的正定性前提失效
                // （表现为 "CG preconditioned residual is not positive"）。
                if sa < sb {
                    continue;
                }
                asm.add(sa, sb, k_use[a * nl + b]);
            }
        }
        match load_mode {
            AssemblyLoadMode::Full => {
                // 分布荷载 → 等效节点荷载；自重；集中质量（顺序与旧路径一致）。
                add_element_loads(
                    element.as_ref(),
                    &ctx,
                    gravity,
                    true,
                    &mut f_applied,
                    &mut f_equiv,
                    &mut mass,
                )?;
            }
            AssemblyLoadMode::MassOnly => {
                // 仅装配集中质量：不调用 `equivalent_nodal_loads`，保留前序静力
                // 缓存在单元上的自重状态（接续屈曲/P-Δ 需要）。
                let m = element.lumped_mass(&ctx)?;
                for a in 0..nl {
                    mass[dof_index[a]] += m[a];
                }
            }
            AssemblyLoadMode::None => {}
        }
    }

    // ---- 2b. 弹簧支座：刚度直接加到该自由度的对角
    //
    // 弹簧**不是单元**：它不产生 `f_int`、不产生等效节点荷载、不贡献质量。
    // 它只在 K 的对角上加 `k`，因此静力/模态/时程/屈曲全部自动包含弹簧刚度；
    // 反力侧的 `k·u` 由 `recover_results` 单独给出。
    let mut spring_k = vec![0.0f64; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let k = model.spring_stiffness(pos, c);
            if k == 0.0 {
                continue;
            }
            let d = model.dof_index(pos, c);
            spring_k[d] = k;
            let si = sys_of_dof[d];
            // 有弹簧的自由度在步骤 0 已强制纳入系统
            debug_assert!(si != usize::MAX);
            asm.add(si, si, k);
        }
    }
    let n_springs = spring_k.iter().filter(|&&k| k > 0.0).count();

    // ---- 2c. 结点局部坐标轴：把**荷载**转到局部系（`f_local = R·f_global`）
    //
    // 荷载按**全局**分量给出（既有契约），但方程组建在局部系上，右端项必须是
    // 局部分量。`f_applied` / `f_equiv` 的**全局**版本仍保留 —— 反力口径
    // `R = Σf_int − F_applied` 是全局节点平衡，必须用全局分量。
    //
    // 无轴时两个局部向量为空，`rhs_load` / `load_rhs` 继续走旧分支（逐位不变）。
    let (f_applied_local, f_equiv_local) = if has_axes {
        let fa = rotate_dof_to_local(&rot, ndf, &f_applied);
        let fe = rotate_dof_to_local(&rot, ndf, &f_equiv);
        // 防御：旋转后的外荷载若落到"不进入方程组"的自由度上就会被静默丢掉，
        // 显式报错（正常单元/弹簧的封闭分量集合不会触发）。
        for (d, v) in fa.iter().enumerate() {
            if *v != 0.0 && sys_of_dof[d] == usize::MAX {
                let pos = d / ndf;
                return Err(FemError::Invalid(format!(
                    "荷载旋转到结点局部系后落在无效自由度上（节点 {} 局部分量 {}）：\
                     该自由度被端部释放或无任何单元使用。请检查局部轴方向与单元覆盖的分量",
                    model.node(pos).id,
                    d % ndf
                )));
            }
        }
        (fa, fe)
    } else {
        (Vec::new(), Vec::new())
    };

    let assembly_ms = t0.elapsed().as_secs_f64() * 1e3;

    // ---- 3. 约束自由度集合
    let mut fixed = vec![false; n];
    let mut n_fixed = 0usize;
    for (pos, node_states) in states.iter().enumerate().take(model.n_nodes()) {
        for (c, state) in node_states.iter().enumerate().take(model.ndf) {
            if model.is_fixed(pos, c) {
                let d = model.dof_index(pos, c);
                if sys_of_dof[d] == usize::MAX {
                    // **Released + 支座**是合法组合（铰接支座的约定）：该自由度
                    // 不进入方程组、位移恒为 0，与 `fix`（约束 0）完全一致；构件
                    // 释放端内力为 0。非零指定位移没有力学意义（端部自由度已被
                    // 凝聚掉），显式拒绝而不是静默丢弃。
                    let is_released = *state == DofState::Released;
                    if is_released {
                        if let Some(v) = model.constraint_value(pos, c) {
                            if v != 0.0 {
                                return Err(FemError::Invalid(format!(
                                    "节点 {} 的自由度 {c} 被**全部**相邻单元端部释放，\
                                     同时又指定了非零位移 {v:.6e}：该自由度已被静力凝聚\
                                     消去，指定位移不会传递到构件端部（构件端部转角由\
                                     `elementEndDisplacements` 回代给出）。请改为约束 0、\
                                     去掉约束，或把位移施加到未释放的自由度上",
                                    model.node(pos).id
                                )));
                            }
                        }
                        // 约束 0：与"自由度不在方程组里、位移恒为 0"一致，跳过
                        continue;
                    }
                    // `Unused`（无单元使用）与 Released 不同：约束一个没有单元的
                    // 自由度仍按旧行为显式报错（可能是建模错误）。
                    return Err(FemError::Invalid(format!(
                        "节点 {} 的自由度 {} 被约束，但该自由度已被端部释放或无人使用",
                        model.node(pos).id,
                        c
                    )));
                }
                fixed[d] = true;
                n_fixed += 1;
            }
        }
    }
    // ---- 3b. P4.1/P4.2/P5.1 零刚度自动约束
    //
    // 触发来源：纯板/纯膜（P4.1 轴对齐 / P4.2 倾斜面自动局部基）或实体单元
    // （P5.1 转动分量）。规则（ADR-0029 §2.3 + ADR-0029 修订 P4.2）：
    //
    //   若 diag(K)[d] 在该自由度的**方程基**下为零
    //   且至少一个相邻纯板/纯膜或实体单元声明该分量无刚度
    //   且该自由度没有弹簧 / 不参与 MPC
    //   则：有外荷载或等效荷载 → INVALID_MODEL（荷载无传力路径）
    //       否则               → 隐式固定（与显式支座同口径，结果里标注）
    //
    // **轴对齐面**（P4.1）：结点没有局部基，`d` 就是全局分量，判据是
    // `diag[d] == 0.0`（精确 0）—— 与 P4.1 逐位相同。
    //
    // **倾斜面**（P4.2）：结点有内核自动生成的局部基 `R`，方程组建在该基上
    // （`K' = R K Rᵀ`）。被抑制的是**局部分量**，判据同上；唯一差别是 `K'`
    // 由 `R(K_l)Rᵀ` 的浮点乘法得到，局部零行会留下 `~ε·‖K‖` 的舍入残量，
    // 因此这里用"相对该结点最大对角元的 `1e-12`"作为零判据。这不会掩盖真实
    // 刚度：同一结点上若有壳/框架提供刚度，其贡献是 `O(‖K‖)`（≫ 容差）；
    // 弹簧单独排除。轴对齐结点仍走精确 0，不受该容差影响。
    //
    // 没有纯板/纯膜、也没有实体单元时 `suppressed == None`，整段跳过，既有模型逐位不变。
    let mut auto_constrained = vec![false; n];
    if let Some(sup) = suppressed.as_ref() {
        // 装配后的对角线（已含弹簧；下三角装配的对角项完好）
        let mut diag = vec![0.0f64; n];
        for &(i, j, v) in asm.entries.iter() {
            if i == j {
                diag[sys_to_dof[i]] = v;
            }
        }
        // 逐结点最大 |diag| 与最大局部荷载（只在有自动局部基的结点上有意义）
        let mut node_scale = vec![0.0f64; model.n_nodes()];
        let mut node_load_scale = vec![0.0f64; model.n_nodes()];
        if auto_bases.has_any {
            for d in 0..n {
                let pos = d / model.ndf;
                node_scale[pos] = node_scale[pos].max(diag[d].abs());
                node_load_scale[pos] =
                    node_load_scale[pos].max((f_applied_local[d] + f_equiv_local[d]).abs());
            }
        }
        for d in 0..n {
            if sup[d].is_empty() || fixed[d] || sys_of_dof[d] == usize::MAX {
                continue;
            }
            if spring_k[d] != 0.0 {
                continue;
            }
            if mpc.as_ref().map(|m| m.is_mpc_dof(d)).unwrap_or(false) {
                continue;
            }
            let pos = d / model.ndf;
            let auto_local = rot[pos].is_some();
            if auto_local {
                // 倾斜结点：方程基是自动局部基，零判据带旋转舍入容差。
                if diag[d].abs() > AUTO_BASIS_ZERO_TOL * node_scale[pos] {
                    continue;
                }
            } else if diag[d] != 0.0 {
                // 轴对齐/实体结点：严格要求精确 0（与 P4.1 逐位相同）。
                continue;
            }
            // 荷载必须在**方程基**下判非零：倾斜结点的荷载已旋到局部基
            // （`f_*_local` 对无轴结点与全局向量逐位相同，见 2c）。
            // 倾斜结点的等效荷载由"全局力旋到局部基"得到，被抑制方向会留下
            // `~ε·‖F‖` 的舍入残量（面荷载/自重），因此与零刚度判据同口径用
            // 相对该结点最大局部荷载的 `1e-12` 容差；轴对齐结点仍精确 `!= 0`。
            let (load, fa, fe) = if has_axes {
                (
                    f_applied_local[d] + f_equiv_local[d],
                    f_applied_local[d],
                    f_equiv_local[d],
                )
            } else {
                (f_applied[d] + f_equiv[d], f_applied[d], f_equiv[d])
            };
            let load_is_zero = if auto_local {
                load.abs() <= AUTO_BASIS_ZERO_TOL * node_load_scale[pos]
            } else {
                load == 0.0
            };
            if !load_is_zero {
                let comp = d % model.ndf;
                let node = model.node(pos).id;
                let owners = sup[d]
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let kind = match (fa != 0.0, fe != 0.0) {
                    (true, true) => "外荷载 + 等效节点荷载",
                    (true, false) => "外荷载（集中荷载/自重）",
                    _ => "等效节点荷载（面荷载/温度）",
                };
                // 实体单元与纯板/纯膜的错误消息分开：实体在 6 自由度模型里被
                // 抑制的是**转动分量**（结点没有转角自由度），不是"无膜/弯曲刚度"。
                let solid_owner = sup[d].iter().any(|id| {
                    model.elements.iter().any(|e| {
                        e.id() == *id
                            && (e.is_solid() || e.is_geometric_solid() || e.is_material_solid())
                    })
                });
                let (owner_kind, why, hint) = if solid_owner {
                    (
                        "实体单元",
                        "实体单元没有转动自由度（ndf=6 中的 θx/θy/θz 对本单元精确无刚度）",
                        "请移走该转动荷载、改用能传递转动的单元（框架/壳），或显式约束该自由度",
                    )
                } else {
                    (
                        "纯板/纯膜单元",
                        "纯板无膜刚度 / 纯膜无弯曲刚度",
                        "请移走该荷载、改用能传递该分量的单元（如 shell4），或显式约束该自由度",
                    )
                };
                let basis_note = if auto_local {
                    "（分量为该结点**自动局部基**下的方向；局部 0/1/2 = 面内 e1/e2/法向）"
                } else {
                    ""
                };
                return Err(FemError::Invalid(format!(
                    "节点 {node} 的 {}（分量 {comp}{basis_note}）被{owner_kind} [{owners}] 声明为\
                     无刚度（{why}），但该自由度上有{kind} \
                     {load}：荷载没有传力路径。{hint} —— 内核不会为它补伪刚度",
                    model.dof_name(comp)
                )));
            }
            fixed[d] = true;
            auto_constrained[d] = true;
            n_fixed += 1;
        }
    }

    if n_fixed == 0 && n_springs == 0 {
        return Err(FemError::SingularMatrix(
            "model has no constraints: the stiffness matrix is singular".into(),
        ));
    }
    // 允许 ns == n_fixed（全部自由度都被约束/指定）：此时方程组是单位阵，
    // 解严格等于指定位移，反力仍有意义 —— 纯支座沉降问题就是这种形态。

    // 从自由度不能同时是指定位移（`Model::add_mpc` / `set_constraint` 已双向
    // 拒绝；这里兜底，防止绕过 API 直接改 `Model::mpcs`）。
    if let Some(red) = &mpc {
        for row in &red.slaves {
            if fixed[row.slave] {
                let ndf = model.ndf;
                return Err(FemError::Invalid(format!(
                    "节点 {} 的自由度 {} 既是 MPC 从自由度又是指定位移：\
                     从自由度已被消元，不能再钉一个值（过约束）",
                    model.node(row.slave / ndf).id,
                    row.slave % ndf
                )));
            }
        }
    }

    // 用户指定的节点集中质量
    if load_mode != AssemblyLoadMode::None {
        add_nodal_masses(model, &mut mass);
    }

    // 约束值
    let mut prescribed = vec![None; n];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if let Some(v) = model.constraint_value(pos, c) {
                prescribed[model.dof_index(pos, c)] = Some(v);
            }
        }
    }
    // 自动约束是"隐式固定为 0"：与显式 fix 同口径（prescribed = Some(0.0)），
    // 反力、指定位移耦合修正、复用分解路径全部沿用同一套逻辑。
    for (d, &is_auto) in auto_constrained.iter().enumerate() {
        if is_auto {
            prescribed[d] = Some(0.0);
        }
    }

    // ---- 4. MPC：从自由度消元（静力凝聚）
    //
    //   K' = Tᵀ K T ,  f' = Tᵀ (f − K·g) ,  u = T·q + g
    //
    // 放在"装配完 / 约束集合建好之后、各求解器施加指定位移之前"，这样
    // 「非零指定位移把耦合项移到右端」与「约束行换单位行」的既有逻辑原样
    // 作用在**凝聚后**的保留自由度系统上（推导见 `crate::mpc` 文档 §2）。
    // ---- 3c. 悬链线预加载参考构形的右端偏置 `K_t(u_ref)·u_ref`
    //
    // 参考平衡由 `solve_preload_equilibrium` 在"施加荷载 = 0、悬链线单元荷载
    // 按 λ=1"下求得：Σf_int(u_ref)=0（参考构形的内力平衡）。线性增量方程
    // K_t Δu = F_inc 若要直接解总位移 u_total = u_ref+Δu，则
    // K u_total = F_inc + K u_ref。这里把 K u_ref 算进右端；只对进入方程组的
    // 自由度计算（下三角 → 对称作用）。
    if reference_u.is_some() && (has_axes || mpc.is_some()) {
        return Err(FemError::NotImplementedOwned(
            "悬链线预加载参考构形暂不支持与结点局部坐标轴或 MPC 同时使用：\
             参考平衡求解在全局自由度上进行，局部基 / MPC 会改变方程基。请去掉\
             局部轴 / MPC，或改用非线性静力（solve_static_nonlinear）直接求平衡"
                .into(),
        ));
    }
    let mut rhs_offset = vec![0.0f64; n];
    if let Some(u_ref) = reference_u {
        if u_ref.len() != n {
            return Err(FemError::Dimension(format!(
                "装配参考位移长度 {} 与模型自由度数 {n} 不符",
                u_ref.len()
            )));
        }
        let mut k_u = vec![0.0f64; n];
        for &(i, j, v) in asm.entries.iter() {
            let gi = sys_to_dof[i];
            let gj = sys_to_dof[j];
            k_u[gi] += v * u_ref[gj];
            if i != j {
                k_u[gj] += v * u_ref[gi];
            }
        }
        for &gi in sys_to_dof.iter().take(ns) {
            rhs_offset[gi] = k_u[gi];
        }
    }

    let mut f_mpc = vec![0.0f64; n];
    let (asm, sys_to_dof, ns, mpc_rows) = match &mpc {
        None => (asm, sys_to_dof, ns, Vec::new()),
        Some(red) => {
            // 4a. 保留（非从）系统自由度：凝聚后方程组的未知量
            let mut red_of_sys = vec![usize::MAX; ns];
            let mut red_to_dof: Vec<usize> = Vec::with_capacity(ns);
            for (si, &gi) in sys_to_dof.iter().enumerate() {
                if !red.is_slave(gi) {
                    red_of_sys[si] = red_to_dof.len();
                    red_to_dof.push(gi);
                }
            }
            let nr = red_to_dof.len();
            if nr == 0 {
                return Err(FemError::Invalid(
                    "MPC 消元后没有剩余自由度：所有未知量都被消去".into(),
                ));
            }

            // 4b. 变换矩阵 T 的行：系统自由度 → [(保留自由度, 系数)]
            //
            // 非从自由度：`T[i][i] = 1`（单元素行）；
            // 从自由度：展开后的主自由度系数（传递闭包已保证主自由度是保留的）。
            let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(ns);
            for si in 0..ns {
                let gi = sys_to_dof[si];
                match red.row(gi) {
                    None => rows.push(vec![(red_of_sys[si], 1.0)]),
                    Some(r) => {
                        let mut row = Vec::with_capacity(r.masters.len());
                        for &(m, c) in &r.masters {
                            let msi = sys_of_dof[m];
                            if msi == usize::MAX || red_of_sys[msi] == usize::MAX {
                                return Err(FemError::Invalid(format!(
                                    "MPC 从自由度 {} 的主自由度 {m} 不在方程组里（内部错误）",
                                    gi
                                )));
                            }
                            row.push((red_of_sys[msi], c));
                        }
                        rows.push(row);
                    }
                }
            }

            // 4c. 对称展开（下三角 → 完整），用于 K·g 与 TᵀKT
            let full = expand_symmetric(&asm);

            // 4d. g：从自由度的常数项偏移（非从自由度恒 0）
            let g: Vec<f64> = sys_to_dof
                .iter()
                .map(|&gi| red.row(gi).map(|r| r.rhs).unwrap_or(0.0))
                .collect();
            let mut kg = vec![0.0f64; ns];
            for &(i, j, v) in &full.entries {
                kg[i] += v * g[j];
            }

            // 4e. f' = Tᵀ (f − K·g)
            for si in 0..ns {
                let gi = sys_to_dof[si];
                let f = f_applied[gi] + f_equiv[gi] - kg[si];
                for &(m, c) in &rows[si] {
                    f_mpc[red_to_dof[m]] += c * f;
                }
            }

            // 4f. K' = Tᵀ K T（只装下三角；T 的行就是 rows）
            //
            // 遍历**对称展开后**的 K：条目 (i,j) 对 (a,b) ∈ rows[i]×rows[j]
            // 贡献 `K_ij·ca·cb`；只保留 a ≥ b 即下三角。条目 (j,i) 会把
            // 转置位置的贡献补齐，所以不会漏也不会重。
            let mut reduced = CooAssembler::new(nr);
            for &(i, j, v) in &full.entries {
                for &(a, ca) in &rows[i] {
                    for &(b, cb) in &rows[j] {
                        if a < b {
                            continue;
                        }
                        reduced.add(a, b, v * ca * cb);
                    }
                }
            }

            // 4g. 记录 T 的行（全局自由度坐标），供复用分解的多右端项求解使用
            let rows_global: Vec<(usize, Vec<(usize, f64)>)> = sys_to_dof
                .iter()
                .enumerate()
                .map(|(si, &gi)| {
                    (
                        gi,
                        rows[si].iter().map(|&(m, c)| (red_to_dof[m], c)).collect(),
                    )
                })
                .collect();

            (reduced, red_to_dof, nr, rows_global)
        }
    };

    Ok(Assembly {
        asm,
        prescribed,
        sys_to_dof,
        fixed,
        auto_constrained,
        f_applied,
        f_equiv,
        spring_k,
        mass,
        n,
        ns,
        assembly_ms,
        f_mpc,
        mpc,
        mpc_rows,
        dof_in_system,
        has_element_release,
        ndf,
        rot,
        has_axes,
        auto_local_axes,
        suppressed,
        f_applied_local,
        f_equiv_local,
        rhs_offset,
    })
}

/// 把下三角对称扩展为完整矩阵（保证逐位严格对称）。
fn expand_symmetric(asm: &CooAssembler) -> CooAssembler {
    let mut out = CooAssembler::new(asm.n);
    for &(i, j, v) in asm.entries.iter() {
        out.add(i, j, v);
        if i != j {
            out.add(j, i, v);
        }
    }
    out
}

/// 约束后的刚度矩阵（COO，**完整对称**）：直接由下三角 `assembly.asm` 一次扫描
/// 对称展开并剔除含约束自由度的耦合，固定自由度换成单位行（免去 `expand_symmetric`
/// 的整表中间拷贝）。
fn constrained_coo(assembly: &Assembly) -> CooAssembler {
    let ns = assembly.ns;
    let mut constrained = CooAssembler::with_capacity(ns, assembly.asm.entries.len() * 2);
    for &(i, j, v) in assembly.asm.entries.iter() {
        let gi = assembly.sys_to_dof[i];
        let gj = assembly.sys_to_dof[j];
        if assembly.fixed[gi] || assembly.fixed[gj] {
            continue;
        }
        constrained.add(i, j, v);
        if i != j {
            constrained.add(j, i, v);
        }
    }
    for (si, &gi) in assembly.sys_to_dof.iter().enumerate() {
        if assembly.fixed[gi] {
            constrained.add(si, si, 1.0);
        }
    }
    constrained
}

/// 约束后的刚度矩阵（COO，**仅下三角** `i >= j`）：专供对称 `LDLᵀ` 路径使用。
///
/// 相比 [`constrained_coo`] 省去对称展开，项数、排序量与 CSC 内存均直接减半。
fn constrained_lower_coo(assembly: &Assembly) -> CooAssembler {
    let ns = assembly.ns;
    let mut constrained = CooAssembler::with_capacity(ns, assembly.asm.entries.len());
    for &(i, j, v) in assembly.asm.entries.iter() {
        let gi = assembly.sys_to_dof[i];
        let gj = assembly.sys_to_dof[j];
        if assembly.fixed[gi] || assembly.fixed[gj] {
            continue;
        }
        if i >= j {
            constrained.add(i, j, v);
        } else {
            constrained.add(j, i, v);
        }
    }
    for (si, &gi) in assembly.sys_to_dof.iter().enumerate() {
        if assembly.fixed[gi] {
            constrained.add(si, si, 1.0);
        }
    }
    constrained
}

/// **近奇异 / 零能机构**探测：对角缩放条件数阈值。
///
/// 为什么用"对角缩放后的条件数"而不是原始条件数：框架/壳体模型的平动刚度
/// （N/m）与转动刚度（N·m/rad）量纲不同，原始条件数天然可以达到 1e10；
/// 用 `D^{-1/2}·K·D^{-1/2}`（`D = diag(K)`）后条件数无量纲，健康的框架模型
/// 通常 < 1e3，而零能机构（三铰共线、未约束刚体模式）会给出 ≥ 1e14。
const MECHANISM_SCALED_COND_MAX: f64 = 1.0e12;

/// 某自由度的"节点 / 分量 / 相邻单元"诊断片段。
fn dof_diagnostic(model: &Model, assembly: &Assembly, si: usize, extra: &str) -> String {
    let ndf = assembly.ndf.max(1);
    let gd = assembly.sys_to_dof[si];
    let pos = gd / ndf;
    let comp = gd % ndf;
    let node = model.node(pos).id;
    let adj = model.adjacent_element_ids(pos, comp);
    let list = adj
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "节点 {node} 的 {}（分量 {comp}）{extra}，相邻单元 [{list}]",
        model.dof_name(comp)
    )
}

/// 构造**可操作**的机构 / 近奇异错误（`INVALID_MODEL`）。
///
/// * `mode` —— 零能模式的位移形状（系统自由度坐标，长度 `ns`）；`None` 时
///   退化为列出所有 `Released` 自由度；
/// * `cause` —— 数值诊断（条件数估计、零主元等）。
fn mechanism_error(
    model: &Model,
    assembly: &Assembly,
    mode: Option<&[f64]>,
    cause: &str,
) -> FemError {
    let mut msg = String::from(
        "结构刚度矩阵近奇异 / 存在零能机构：线性静力解不唯一，已拒绝返回数值解\
         （不会用 1e11 量级的伪解掩盖错误）。\n",
    );
    msg.push_str(&format!("数值诊断：{cause}\n"));

    if let Some(m) = mode {
        let mut idx: Vec<usize> = (0..m.len()).collect();
        idx.sort_by(|a, b| {
            m[*b]
                .abs()
                .partial_cmp(&m[*a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        msg.push_str("机构模式位移最大的自由度（相对幅值）：\n");
        for &si in idx.iter().take(3) {
            if m[si] == 0.0 {
                continue;
            }
            msg.push_str("  - ");
            msg.push_str(&dof_diagnostic(
                model,
                assembly,
                si,
                &format!("幅值 {:.3e}", m[si].abs()),
            ));
            msg.push('\n');
        }
    } else if let Ok(states) = model.dof_states() {
        // 没有零能模式形状（例如分解直接报零主元）：列出被全部相邻单元释放的
        // 自由度 —— 它们是端部释放类机构最直接的线索。
        let mut listed = 0usize;
        msg.push_str("被全部相邻单元端部释放（Released）的自由度：\n");
        'outer: for (pos, row) in states.iter().enumerate() {
            for (comp, s) in row.iter().enumerate() {
                if *s != DofState::Released {
                    continue;
                }
                let node = model.node(pos).id;
                let adj = model.adjacent_element_ids(pos, comp);
                let list = adj
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                msg.push_str(&format!(
                    "  - 节点 {node} 的 {}（分量 {comp}），相邻单元 [{list}]\n",
                    model.dof_name(comp)
                ));
                listed += 1;
                if listed >= 6 {
                    break 'outer;
                }
            }
        }
        if listed == 0 {
            msg.push_str("  - （无）\n");
        }
    }

    msg.push_str(
        "常见原因：同一节点两侧单元都释放弯曲（内部铰），而两端支座的转角又都自由/被释放 \
         ⇒ 三个铰共线，梁可像\"折尺\"一样整体折叠（三铰共线机构）；\
         也可能是其它未约束的刚体/零能模式。\n\
         建议：1) 约束至少一个支座转角，或把支座改为转动约束；\
         2) 在铰处加转动弹簧（半刚性连接）；\
         3) 若本意是简支梁，请只在支座端释放弯曲（中间节点保持连续），并每跨至少划分 2 个单元；\
         4) 若确实是机构，请按机构修改模型，而不是依赖求解器给出数值。",
    );
    FemError::Invalid(msg)
}

/// 分解直接失败时：含端部释放的模型统一包装成可操作的机构诊断；其它模型保持
/// 原有错误码（例如无约束桁架的 `MATRIX_SINGULAR`）。
fn mechanism_from_factor_failure(model: &Model, assembly: &Assembly, detail: &str) -> FemError {
    if assembly.has_element_release {
        mechanism_error(model, assembly, None, detail)
    } else {
        FemError::SingularMatrix(detail.to_string())
    }
}

/// **近奇异 / 零能机构探测**（只在模型含端部释放 `Released` / `Conflict` 时启用）。
///
/// 端部释放把节点自由度从方程组里消去后，即使**每个**节点自由度单独看都有
/// 刚度来源，组合起来仍可能让**整体**结构成为机构（典型：内部铰 + 两个支座
/// 转角自由 = 三铰共线）。
/// 这种矩阵在精确算术下奇异，但浮点消元的舍入可能让稀疏 LU / LDLᵀ **成功分解**
/// 并给出 `1e11` 量级的伪解（本仓库的 `fix-hinge-singular` 就是这种情形）。
///
/// 这里不看主元绝对值（量纲不可比），而是用**对角缩放后的条件数**：
///
/// ```text
///   B = D^{-1/2}·K·D^{-1/2},   D = diag(K)
///   cond(B) = λ_max(B) / λ_min(B)
/// ```
///
/// `λ_min` 用 2 步逆迭代 `K·x_{k+1} = D·x_k` 估计（复用已经做好的分解，
/// 代价是 2 次回代）；`λ_max` 用 Gershgorin 行和上界。健康框架模型的
/// `cond(B)` 通常 < 1e3，而三铰共线机构在本仓库实测 ≈ 1e16。
fn check_mechanism_probe(
    model: &Model,
    assembly: &Assembly,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    lower_only: bool,
    solve: &mut dyn FnMut(&mut [f64]) -> std::result::Result<(), fem_linalg::LinError>,
) -> Result<()> {
    if !assembly.has_element_release {
        return Ok(());
    }
    let ns = assembly.ns;
    if ns == 0 {
        return Ok(());
    }

    // ---- 1. 对角（用于缩放）与缩放后的行和上界（λ_max 的 Gershgorin 上界）
    let mut diag = vec![0.0f64; ns];
    for c in 0..ns {
        for p in col_ptr[c]..col_ptr[c + 1] {
            if row_idx[p] == c {
                diag[c] += values[p];
            }
        }
    }
    for (si, &d) in diag.iter().enumerate() {
        if d.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            // 用单位模式指向该自由度，让错误消息给出节点 / 分量 / 相邻单元。
            let mut mode = vec![0.0f64; ns];
            mode[si] = 1.0;
            return Err(mechanism_error(
                model,
                assembly,
                Some(&mode),
                &format!(
                    "第 {si} 个系统自由度的对角刚度为 {d:.3e}（≤ 0）——\
                     该自由度没有任何刚度来源"
                ),
            ));
        }
    }
    let inv_sqrt_diag: Vec<f64> = diag.iter().map(|&d| 1.0 / d.sqrt()).collect();
    let mut row_scaled = vec![0.0f64; ns];
    for c in 0..ns {
        let sc = inv_sqrt_diag[c];
        for p in col_ptr[c]..col_ptr[c + 1] {
            let r = row_idx[p];
            let contrib = values[p].abs() * inv_sqrt_diag[r] * sc;
            row_scaled[r] += contrib;
            if lower_only && r != c {
                row_scaled[c] += contrib;
            }
        }
    }
    let rho_max = row_scaled.iter().copied().fold(0.0f64, f64::max).max(1.0);

    // ---- 2. 逆迭代估计 λ_min(B)（等价于广义特征问题 K·v = μ·D·v）
    let mut x = vec![0.0f64; ns];
    // 确定性伪随机 ±1 种子：避免与某个特定机构模式恰好正交。
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for v in x.iter_mut() {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *v = if rng >> 63 == 0 { 1.0 } else { -1.0 };
    }
    let mut mu = f64::INFINITY;
    for _ in 0..2 {
        let mut y = vec![0.0f64; ns];
        for i in 0..ns {
            y[i] = diag[i] * x[i];
        }
        if let Err(e) = solve(&mut y) {
            return Err(mechanism_error(
                model,
                assembly,
                Some(&x),
                &format!("零能模式探测的求解失败（分解在奇异方向不可解）：{e}"),
            ));
        }
        let scale = y.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(mechanism_error(
                model,
                assembly,
                Some(&x),
                &format!("零能模式探测出现非有限放大（scale = {scale:e}）"),
            ));
        }
        for v in y.iter_mut() {
            *v /= scale;
        }
        // Rayleigh 商：A·y = D·x / scale ⇒ μ = yᵀA y / (yᵀD y)
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..ns {
            num += y[i] * diag[i] * x[i];
            den += y[i] * diag[i] * y[i];
        }
        mu = num / (den * scale);
        x = y;
    }

    let cond = if mu > 0.0 && mu.is_finite() {
        rho_max / mu
    } else {
        f64::INFINITY
    };
    if mu.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        || !cond.is_finite()
        || cond > MECHANISM_SCALED_COND_MAX
    {
        return Err(mechanism_error(
            model,
            assembly,
            Some(&x),
            &format!(
                "对角缩放条件数估计 ≈ {cond:.3e}（阈值 {MECHANISM_SCALED_COND_MAX:.0e}），\
                 最小特征值量级 μ ≈ {mu:.3e}"
            ),
        ));
    }
    Ok(())
}

/// LDL^T 的节点图最小度排序（`ns % ndf == 0` 时按节点重排，否则自然序）。
fn ldlt_perm(
    model: &Model,
    dof_to_global: &[usize],
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Vec<usize> {
    if model.uses_legacy_numerics() {
        legacy_ldlt_perm(dof_to_global.len(), model.ndf, col_ptr, row_idx)
    } else {
        fem_linalg::ordering::order_dofs_by_node(dof_to_global, model.ndf, col_ptr, row_idx)
    }
}

/// **v0.3.8 逐位兼容**的节点图最小度排序（旧模型专用）。
pub(crate) fn legacy_ldlt_perm(
    n: usize,
    ndf: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Vec<usize> {
    if ndf > 0 && n % ndf == 0 {
        let adj = fem_linalg::legacy_ordering::node_graph(n, ndf, col_ptr, row_idx);
        let node_order = fem_linalg::legacy_ordering::min_degree_order(n / ndf, &adj);
        fem_linalg::legacy_ordering::node_order_to_dof(&node_order, ndf)
    } else {
        (0..n).collect()
    }
}

/// 按 `Assembly` 的系统自由度映射构造约束后线性方程组右端项（含非零指定位移耦合修正）。
fn build_constrained_rhs<F>(assembly: &Assembly, free_rhs: F) -> Vec<f64>
where
    F: Fn(usize) -> f64,
{
    build_constrained_rhs_with_prescribed(assembly, &assembly.prescribed, free_rhs)
}

/// 同 [`build_constrained_rhs`]，但使用调用方给出的当下指定位移（复用分解路径：
/// 固定集合不变、约束值逐工况可变）。
fn build_constrained_rhs_with_prescribed<F>(
    assembly: &Assembly,
    prescribed: &[Option<f64>],
    free_rhs: F,
) -> Vec<f64>
where
    F: Fn(usize) -> f64,
{
    let mut rhs = vec![0.0f64; assembly.ns];
    for (si, &gi) in assembly.sys_to_dof.iter().enumerate() {
        // 约束自由度：RHS = 指定位移值（0 即普通固定）
        rhs[si] = match prescribed[gi] {
            Some(v) => v,
            None => free_rhs(gi),
        };
    }
    // ⚠️ 指定位移（非零约束）必须把耦合项移到右端项：
    // 对每个下三角项 (i,j)，若 j 被约束为 v 而 i 自由 → rhs_i -= K_ij·v；
    // 反之若 i 被约束而 j 自由 → rhs_j -= K_ij·v。
    // （仅删掉耦合而不做此修正，会使指定位移完全不传递到内部节点。）
    for &(i, j, v) in assembly.asm.entries.iter() {
        let gi = assembly.sys_to_dof[i];
        let gj = assembly.sys_to_dof[j];
        match (prescribed[gi], prescribed[gj]) {
            (None, Some(vj)) => rhs[i] -= v * vj,
            (Some(vi), None) => rhs[j] -= v * vi,
            _ => {}
        }
    }
    rhs
}

/// 将系统自由度解向量还原为全自由度解向量。
fn expand_system_solution(assembly: &Assembly, sys_sol: &[f64]) -> Vec<f64> {
    let mut solution = vec![0.0f64; assembly.n];
    for (si, &gi) in assembly.sys_to_dof.iter().enumerate() {
        solution[gi] = sys_sol[si];
    }
    solution
}

/// 统一执行 MPC 回代、局部基旋回全局，以及反力 / 弹簧力 / MPC 约束力 / 端力恢复。
fn finalize_linear_result(
    model: &Model,
    assembly: &Assembly,
    f_applied: &[f64],
    mass: &[f64],
    mut solution: Vec<f64>,
    timing: Timing,
) -> Result<LinearResult> {
    if let Some(red) = &assembly.mpc {
        red.expand(&mut solution);
    }
    // 结点局部坐标轴：解是局部系的，恢复结果前逐结点旋回**全局**
    assembly.expand_to_global(&mut solution);

    let (reactions, spring_forces, element_forces, mpc_forces, element_end_displacements) =
        recover_results(model, assembly, f_applied, &solution)?;

    Ok(LinearResult {
        displacements: solution,
        reactions,
        spring_forces,
        mpc_forces,
        element_forces,
        element_end_displacements,
        mass: mass.to_vec(),
        auto_constrained: auto_constrained_dofs(&assembly.auto_constrained),
        auto_local_axes: assembly.auto_local_axes.clone(),
        n_dofs: assembly.n,
        n_system_dofs: assembly.ns,
        timing,
    })
}

/// 对称稀疏 LDL^T 求解路径。
///
/// 与通用 LU 的差别：只处理下三角（对称存储），分解运算量约减半；
/// 排序用自研的节点图最小度（`algebra_linear` 的 COLAMD 是私有模块，无法复用）。
fn solve_with_ldlt(model: &Model, assembly: &Assembly) -> Result<LinearResult> {
    let ns = assembly.ns;
    let assembly_ms = assembly.assembly_ms;
    let t_total = Instant::now();

    // 约束：直接从下三角过滤约束（免对称展开与整表克隆，项数与 CSC 内存直接减半）
    let t1 = Instant::now();
    let legacy = model.uses_legacy_numerics();
    let (col_ptr, row_idx, values) = if legacy {
        constrained_coo(assembly).to_csc_legacy()
    } else {
        constrained_lower_coo(assembly).into_csc()
    };
    let csc_ms = t1.elapsed().as_secs_f64() * 1e3;

    let rhs = build_constrained_rhs(assembly, |gi| assembly.rhs_load(gi));

    // 排序：按节点归组最小度（含部分释放/混合单元时不再退化为自然序）
    let t2 = Instant::now();
    let perm = ldlt_perm(model, &assembly.sys_to_dof, &col_ptr, &row_idx);
    let symbolic_ms = t2.elapsed().as_secs_f64() * 1e3;

    // 分解 + 求解
    let t3 = Instant::now();
    let factors = if legacy {
        LdltFactors::Legacy(Box::new(
            fem_linalg::legacy_ldlt::Ldlt::factorize(ns, &col_ptr, &row_idx, &values, Some(&perm))
                .map_err(|e| {
                    mechanism_from_factor_failure(
                        model,
                        assembly,
                        &format!("稀疏 LDLᵀ 分解失败：{e}"),
                    )
                })?,
        ))
    } else {
        LdltFactors::Current(
            fem_linalg::ldlt::Ldlt::factorize(ns, &col_ptr, &row_idx, &values, Some(&perm))
                .map_err(|e| {
                    mechanism_from_factor_failure(
                        model,
                        assembly,
                        &format!("稀疏 LDLᵀ 分解失败：{e}"),
                    )
                })?,
        )
    };
    let numeric_ms = t3.elapsed().as_secs_f64() * 1e3;
    // 近奇异 / 零能机构探测（直接复用已去重的下三角 CSC，无需保留 COO 缓冲）。
    check_mechanism_probe(
        model,
        assembly,
        &col_ptr,
        &row_idx,
        &values,
        !legacy,
        &mut |b| factors.solve(b, 1),
    )?;
    let t4 = Instant::now();
    let mut sol = rhs;
    factors.solve(&mut sol, 1)?;
    let solve_ms = t4.elapsed().as_secs_f64() * 1e3;

    // 与旧口径一致：按完整对称非零数 `nnz_full` 计填充率（每条严格下三角项计 2，对角计 1）
    let nnz_full = values.len().saturating_mul(2).saturating_sub(ns).max(1);
    let solution = expand_system_solution(assembly, &sol);
    finalize_linear_result(
        model,
        assembly,
        &assembly.f_applied,
        &assembly.mass,
        solution,
        Timing {
            assembly_ms,
            csc_ms,
            symbolic_ms,
            numeric_ms,
            solve_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            nnz: factors.nnz_l() + ns,
            fill_ratio: (factors.nnz_l() + ns) as f64 / nnz_full as f64,
            iterations: 0,
            relative_residual: 0.0,
        },
    )
}

/// 因子分解求解器选择（[`assemble_and_factor_for_cases`]）。
///
/// 与 [`SolverKind`] 的区别：这里只覆盖可**复用分解**的直接法；迭代法每次求解
/// 本来就只需一次回代，但分解/预条件构造与回代不能像直接法那样拆分，故不支持。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorSolver {
    /// 稀疏直接法（LU + COLAMD）：与 [`solve_linear_with`] 的数值路径**逐位一致**。
    Direct,
    /// 对称稀疏 LDL^T + 节点最小度排序：与 [`solve_linear_ldlt`] 一致；
    /// 也是旧 [`assemble_and_factor`] 的默认路径。
    Ldlt,
}

/// 批量线性工况的输入（[`FactoredSystem::solve_case`]）。
///
/// 每次调用以 `model` 的**当前单元荷载状态与约束值**为准，重建右端项：
///
/// * `loads` —— 本工况的结点集中荷载；
/// * `gravity` —— 本工况的自重加速度（`0` = 无自重）；
/// * `gravity_elements` —— 可选单元号过滤：**只**把列出的单元计入自重与集中
///   质量（未列出的单元仍贡献分布荷载 / 壳压 / 温度 / 初应变等基本单元荷载；
///   结点集中质量不参与按单元过滤）。`None` = 全部单元。
#[derive(Debug, Clone, Copy)]
pub struct LinearCase<'a> {
    /// 本工况的结点集中荷载（全局分量口径，与 [`Loads`] 相同）
    pub loads: &'a Loads,
    /// 本工况的自重加速度（`0` = 无自重）
    pub gravity: f64,
    /// 可选的单元过滤（同时作用于自重与集中质量）
    pub gravity_elements: Option<&'a [u32]>,
}

/// 约束后刚度矩阵的已分解因子（两种可复用分解路径）。
enum Factors {
    Ldlt(fem_linalg::ldlt::Ldlt),
    /// v0.3.8 逐位兼容 LDLᵀ（旧模型路径）
    LdltLegacy(Box<fem_linalg::legacy_ldlt::Ldlt>),
    /// 稀疏 LU 的符号/数值因子较大（clippy::large_enum_variant）；装箱保持
    /// `Factors` 枚举紧凑，不影响逐工况求解路径。
    Direct(Box<fem_linalg::SparseSolver>),
}

impl Factors {
    fn solve(&self, b: &mut [f64], nrhs: usize) -> std::result::Result<(), fem_linalg::LinError> {
        match self {
            Factors::Ldlt(f) => f.solve(b, nrhs),
            Factors::LdltLegacy(f) => f.solve(b, nrhs),
            Factors::Direct(f) => f.solve(b, nrhs),
        }
    }
}

/// 线性求解器选择：旧模型用 v0.3.8 LDLᵀ，新模型用当前超节点 LDLᵀ。
enum LdltFactors {
    Current(fem_linalg::ldlt::Ldlt),
    Legacy(Box<fem_linalg::legacy_ldlt::Ldlt>),
}

impl LdltFactors {
    fn solve(&self, b: &mut [f64], nrhs: usize) -> std::result::Result<(), fem_linalg::LinError> {
        match self {
            LdltFactors::Current(f) => f.solve(b, nrhs),
            LdltFactors::Legacy(f) => f.solve(b, nrhs),
        }
    }

    fn nnz_l(&self) -> usize {
        match self {
            LdltFactors::Current(f) => f.nnz_l(),
            LdltFactors::Legacy(f) => f.nnz_l(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ElementSnapshot {
    id: u32,
    node_ids: Vec<u32>,
    comps: Vec<usize>,
    /// 单元大类掩码（板/膜、张拉膜、共旋、实体、几何/材料非线性、悬链线）。
    /// 同 id/节点/分量但换成另一类单元（例如 plate4 → shell4）也会被拒绝。
    kind: u32,
    /// **刚度参数签名**（材料常数 / 截面 / 厚度 / 剪切 / 刚臂 / 释放配置 /
    /// 单元类型 / 状态相关内变量）。由 [`Element::stiffness_signature`] 提供，
    /// 逐元素比较，任何改变 K 的参数变化都会被拒绝。
    stiffness: u64,
}

/// 与刚度/约束相关、但在分解后**不允许改变**的模型结构指纹。
///
/// 单元荷载状态（分布荷载 / 壳压 / 温度 / 初应变 / 密度）与约束**数值**不进入
/// 指纹：它们正是逐工况允许变化、由 [`FactoredSystem::solve_case`] 重算的部分。
/// 拓扑 / 几何 / 弹簧 / 结点局部轴 / 逐元素刚度签名（材料常数、截面、厚度、
/// 剪切、刚臂、释放配置、单元类型、状态相关内变量）进入指纹；固定自由度集合
/// 单独存于 `explicit_fixed`，以给出更明确的错误。
#[derive(Debug, Clone, PartialEq, Eq)]
struct StructureSnapshot {
    ndf: usize,
    dim: usize,
    n_nodes: usize,
    nodes: Vec<(u32, [u64; 3])>,
    elements: Vec<ElementSnapshot>,
    springs: Vec<u64>,
    axes: Vec<Option<[[u64; 3]; 3]>>,
}

impl StructureSnapshot {
    fn capture(model: &Model) -> Self {
        let nodes = (0..model.n_nodes())
            .map(|pos| {
                let node = model.node(pos);
                (node.id, node.xyz.map(f64::to_bits))
            })
            .collect();
        let elements = model
            .elements
            .iter()
            .map(|el| {
                let mut node_ids = Vec::new();
                el.node_ids(&mut node_ids);
                let mut kind = 0u32;
                if el.is_plate_or_membrane() {
                    kind |= 1;
                }
                if el.is_catenary_cable() {
                    kind |= 2;
                }
                if el.is_tension_membrane() {
                    kind |= 4;
                }
                if el.is_corotational_plate_or_membrane() {
                    kind |= 8;
                }
                if el.is_solid() {
                    kind |= 16;
                }
                if el.is_geometric_solid() {
                    kind |= 32;
                }
                if el.is_material_solid() {
                    kind |= 64;
                }
                ElementSnapshot {
                    id: el.id(),
                    node_ids,
                    comps: el.comps().to_vec(),
                    kind,
                    stiffness: el.stiffness_signature(),
                }
            })
            .collect();
        let mut springs = Vec::with_capacity(model.n_dofs());
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                springs.push(model.spring_stiffness(pos, c).to_bits());
            }
        }
        let axes = (0..model.n_nodes())
            .map(|pos| {
                model
                    .node_axes(pos)
                    .map(|a| a.map(|row| row.map(f64::to_bits)))
            })
            .collect();
        Self {
            ndf: model.ndf,
            dim: model.dim(),
            n_nodes: model.n_nodes(),
            nodes,
            elements,
            springs,
            axes,
        }
    }
}

/// 显式固定自由度集合（不包含零刚度自动约束）：`explicit_fixed[d]` 即
/// `model.is_fixed(pos, comp)`。逐工况只允许改指定位移的**数值**，不允许改集合。
fn explicit_fixed_snapshot(model: &Model) -> Vec<bool> {
    let mut out = vec![false; model.n_dofs()];
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            out[model.dof_index(pos, c)] = model.is_fixed(pos, c);
        }
    }
    out
}

/// 一次装配 + 一次分解、可对多个右端项复用的线性系统。
///
/// # 用途
///
/// 影响线 / 移动荷载包络的本质是**同一刚度矩阵、不同荷载位置**的一系列线性解；
/// BiO 的"同类线性静力工况一次求解完"是**同一刚度 / 约束、不同荷载状态**的
/// 一系列线性解。朴素求解每次都会重新装配、重新符号分析、重新数值分解；
/// 这里把"装配 + 约束 + 排序 + 分解"只做一次，之后每个工况只做**一次前代/回代**
/// （外加反力/端力恢复）。
///
/// # 两种构造方式
///
/// * [`assemble_and_factor`]（旧，影响线 / 移动荷载）：装配时固化 `gravity`
///   基准荷载，[`FactoredSystem::solve`] 在其上叠加集中荷载，默认 LDL^T；
/// * [`assemble_and_factor_for_cases`]（新，多工况）：只装配刚度 / 约束并分解，
///   不固化任何工况荷载；每个工况用 [`FactoredSystem::solve_case`] 以当前
///   `model` 的单元荷载状态 + [`LinearCase`] 重建 RHS。两种分解器均可选。
///
/// # 性能边界
///
/// 分解次数恒为 **1**，回代次数 = 本类型实际求解调用次数（`solve` / `solve_case`）。
/// 因此总代价是 `O(装配 + 分解) + O(工况数 × (荷载装配 + 回代 + 恢复))`，
/// **不是** `O(工况数 × 分解)`。
///
/// # 限制（solve_case）
///
/// * 只对**线性**问题成立：刚度矩阵在分解时冻结；
/// * 不支持 MPC 与悬链线索（构造与求解均显式 `NOT_IMPLEMENTED`，回退到逐工况
///   [`solve_linear_with`]）；
/// * 固定自由度集合（含显式约束）必须与分解时一致，只有指定位移的**数值**可以
///   变；新增/减少支座、弹簧、结点局部轴、节点/单元拓扑/几何、单元刚度参数
///   或释放配置改变都会显式报错；
/// * 单元荷载状态（分布荷载 / 壳压 / 温度 / 初应变 / 密度）与集中质量可以逐工况
///   变化：它们由 `solve_case` 从当前 `model` 重新计算。
pub struct FactoredSystem {
    /// 装配结果（刚度 / 约束 / 弹簧 / 基准荷载）
    assembly: Assembly,
    /// 约束后刚度矩阵的分解（整个生命周期只分解一次）
    factors: Factors,
    /// 总自由度数
    n: usize,
    /// 系统自由度数（约束后方程组的阶数）
    ns: usize,
    /// 分解后的非零元/填充诊断（与对应逐工况线性路径同口径）
    factor_nnz: usize,
    /// 分解后的填充率（诊断）
    fill_ratio: f64,
    /// 全局自由度是否进入（MPC 消元前的）方程组（荷载校验用，口径同装配层）
    dof_in_system: Vec<bool>,
    /// 分解时的显式固定自由度集合（`solve_case` 校验约束集合不变）
    explicit_fixed: Vec<bool>,
    /// 分解时的结构指纹（`solve_case` 校验拓扑/几何/弹簧/局部轴未变）
    structure: StructureSnapshot,
    /// 是否由 [`assemble_and_factor_for_cases`] 以"纯刚度基"构造
    case_mode: bool,
    /// 已完成的回代次数（性能 / 测试证据）
    solves: std::cell::Cell<usize>,
    /// 实际完成的数值分解次数（构造时由 `factorize_assembly` 在实际分解处记录；
    /// 多工况 `solve_case` 不会递增）
    factorizations: std::cell::Cell<usize>,
}

/// 单工况在**求解前**准备好的结果恢复数据与约束后右端项。
///
/// 多工况批处理时，每个工况先装配出 `rhs` 列；全部列一次回代之后，再用
/// 这里保存的 `f_applied` / `mass` 做逐工况结果恢复。
struct PreparedCase {
    f_applied: Vec<f64>,
    mass: Vec<f64>,
    rhs: Vec<f64>,
}

impl std::fmt::Debug for FactoredSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FactoredSystem")
            .field("n", &self.n)
            .field("ns", &self.ns)
            .field("case_mode", &self.case_mode)
            .field("n_solves", &self.solves.get())
            .field("n_factorizations", &self.factorizations.get())
            .finish()
    }
}

impl FactoredSystem {
    /// 总自由度数（模型级）。
    pub fn n_dofs(&self) -> usize {
        self.n
    }

    /// 进入方程组的自由度数（约束后阶数）。
    pub fn n_system_dofs(&self) -> usize {
        self.ns
    }

    /// 刚度矩阵的**数值分解次数**（真实计数；构造时实际分解一次后为 1，
    /// 后续 `solve` / `solve_case` 不重新分解）。
    pub fn n_factorizations(&self) -> usize {
        self.factorizations.get()
    }

    /// 已完成的**前代/回代次数**（每个荷载工况一次）。
    pub fn n_solves(&self) -> usize {
        self.solves.get()
    }

    /// 求解一个荷载工况（在装配时的基准荷载之上叠加 `loads`），返回完整结果。
    ///
    /// 只做一次前代/回代 + 反力/端力恢复；**不**重新装配、**不**重新分解。
    /// 荷载校验口径与 [`solve_linear`] 一致：未知节点 / 分量越界 / 荷载施加在
    /// 无效自由度上都会显式报错。
    ///
    /// 由 [`assemble_and_factor_for_cases`] 构造的系统（无基准荷载）请改用
    /// [`FactoredSystem::solve_case`]；本方法会显式 `NOT_IMPLEMENTED`，避免把
    /// 未装配的基准荷载静默当成零荷载。
    pub fn solve(&self, model: &Model, loads: &Loads) -> Result<LinearResult> {
        if self.case_mode {
            return Err(FemError::NotImplementedOwned(
                "本 FactoredSystem 由 assemble_and_factor_for_cases 构造：只装配了刚度/约束，\
                 未固化任何基准荷载，不能用 solve 叠加集中荷载。请改用 solve_case，\
                 并在 LinearCase 中传入本工况的完整荷载状态"
                    .into(),
            ));
        }
        let n = self.n;
        let t_total = Instant::now();

        // ---- 1. 追加集中荷载（全局自由度坐标，与装配层同一套校验）
        let mut extra = vec![0.0f64; n];
        for (&(node, comp), &value) in loads.iter() {
            let pos = model.node_pos(node)?;
            if comp >= model.ndf {
                return Err(FemError::Dimension(format!(
                    "load component {comp} exceeds ndf {}",
                    model.ndf
                )));
            }
            let d = model.dof_index(pos, comp);
            if !self.dof_in_system[d] {
                return Err(FemError::Invalid(format!(
                    "荷载施加在无效自由度上（节点 {node} 分量 {comp}）：\
                     该自由度被**全部**相邻单元端部释放或没有单元使用，没有刚度来源，\
                     荷载无法被平衡（若被全部释放且无支座 ⇒ 机构）。请把荷载移到\
                     未释放的自由度、加支座/弹簧，或改用可以传力的单元"
                )));
            }
            // P4.1：装配时的荷载检查已保证自动约束自由度上没有荷载；复用分解
            // 路径追加的集中荷载必须再查一次，否则会被隐式固定静默丢掉。
            if self.assembly.auto_constrained[d] && value != 0.0 {
                return Err(FemError::Invalid(format!(
                    "节点 {node} 的 {}（全局分量 {comp}）是零刚度自动约束自由度\
                     （相邻纯板/纯膜没有该分量的刚度）：追加荷载 {value:.6e} 没有传力\
                     路径，不能静默甩给隐式约束",
                    model.dof_name(comp)
                )));
            }
            extra[d] += value;
        }

        // ---- 2. 右端项（约束自由度换成指定位移值 + 指定位移耦合项修正）
        let mut f_applied = self.assembly.f_applied.clone();
        for (d, e) in extra.iter().enumerate() {
            f_applied[d] += *e;
        }
        let load_rhs = self.assembly.load_rhs(&extra)?;
        let rhs = build_constrained_rhs_with_prescribed(
            &self.assembly,
            &self.assembly.prescribed,
            |gi| load_rhs[gi],
        );
        let t_solve = Instant::now();
        let mut sol = rhs;
        self.factors.solve(&mut sol, 1)?;
        let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
        let solution = expand_system_solution(&self.assembly, &sol);
        self.solves.set(self.solves.get() + 1);
        finalize_linear_result(
            model,
            &self.assembly,
            &f_applied,
            &self.assembly.mass,
            solution,
            Timing {
                assembly_ms: 0.0,
                csc_ms: 0.0,
                symbolic_ms: 0.0,
                numeric_ms: 0.0,
                solve_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                nnz: self.factor_nnz,
                fill_ratio: self.fill_ratio,
                iterations: 0,
                relative_residual: 0.0,
            },
        )
    }

    /// 以**当前模型**的单元荷载状态 / 约束值与 `case` 重建 RHS，复用同一分解求解。
    ///
    /// 这是多工况批量求解的接口：每次只重新计算荷载（分布荷载 / 壳压 / 温度 /
    /// 初应变 / 自重 / 集中质量）与右端项，然后前代/回代 + 恢复完整结果；
    /// 不重新装配刚度、不重新分解。
    ///
    /// # 约定
    ///
    /// * `model` 必须与分解时是**同一结构**：固定自由度集合、拓扑、几何、弹簧、
    ///   结点局部轴、MPC / 悬链线状态不得改变（否则返回 `INVALID_MODEL` /
    ///   `NOT_IMPLEMENTED`，不会静默用旧刚度算新结构）；
    /// * 允许改变：单元荷载状态、指定位移的数值、集中质量、`gravity` /
    ///   `gravity_elements`、`case.loads`；
    /// * `gravity_elements` 同时过滤自重与单元集中质量；集中的结点质量始终计入；
    /// * 自动约束自由度（基 flags）上若本工况有荷载，会复现旧路径的
    ///   `INVALID_MODEL`（荷载没有传力路径）；
    /// * 只适用于 [`assemble_and_factor_for_cases`] 构造的纯刚度基系统；
    ///   旧 [`assemble_and_factor`] 可能固化了 `gravity` 基准荷载，调用本方法
    ///   会显式 `NOT_IMPLEMENTED`（避免静默丢掉基准荷载）。
    pub fn solve_case(&self, model: &Model, case: &LinearCase<'_>) -> Result<LinearResult> {
        self.ensure_case_mode()?;
        let t_total = Instant::now();
        let PreparedCase {
            f_applied,
            mass,
            rhs,
        } = self.prepare_case(model, case)?;
        let t_solve = Instant::now();
        let mut sol = rhs;
        self.factors.solve(&mut sol, 1)?;
        let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;

        let solution = expand_system_solution(&self.assembly, &sol);
        self.solves.set(self.solves.get() + 1);

        finalize_linear_result(
            model,
            &self.assembly,
            &f_applied,
            &mass,
            solution,
            Timing {
                // 本次调用没有装配/分解；只有回代 + 恢复
                assembly_ms: 0.0,
                csc_ms: 0.0,
                symbolic_ms: 0.0,
                numeric_ms: 0.0,
                solve_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                nnz: self.factor_nnz,
                fill_ratio: self.fill_ratio,
                iterations: 0,
                relative_residual: 0.0,
            },
        )
    }

    /// 在同一个已分解的线性系统上求解多个工况（RHS 列矩阵一次回代）。
    ///
    /// `cases` 按顺序对应 RHS 的列。每列的右端项由**当前模型**的单元荷载状态与
    /// `case.loads` / `case.gravity` / `case.gravity_elements` 共同决定；因子只在
    /// 构造 `FactoredSystem` 时分解一次。
    ///
    /// `apply_case_loads(i, &mut model)` 负责把模型设为第 `i` 个工况的**完整**
    /// 单元荷载状态（节点荷载/自重由 `LinearCase` 传入，不在回调里设置）：
    /// 第一遍用于装配各列 RHS，第二遍在矩阵回代之后用于恢复端力/端位移等
    /// 逐工况结果。因此回调必须可重复调用、且两遍施加同一状态。第二遍还会
    /// 重新执行荷载装配，以刷新单元内部由荷载派生的恢复缓存（例如 Frame2D
    /// 的自重端力缓存）。
    ///
    /// # 错误与状态
    ///
    /// * 任一工况预检或荷载装配失败时整批不求解，返回该错误；
    /// * 第二遍无法恢复某一工况时整批返回错误（已经完成回代，`n_solves` 已计数）；
    /// * 成功返回后模型停留在最后一个工况的荷载状态；
    /// * 与 [`solve_case`](Self::solve_case) 相同，只适用于纯刚度基系统，且结构 /
    ///   固定自由度集合不得改变；MPC / 悬链线索整批显式拒绝。
    /// * 结果中的 `timing.solve_ms` 是**整批**回代时间（每个结果重复同一个值，
    ///   不要跨工况求和）；`timing.total_ms` 是整批总时间。
    pub fn solve_cases<F>(
        &self,
        model: &mut Model,
        cases: &[LinearCase<'_>],
        mut apply_case_loads: F,
    ) -> Result<Vec<LinearResult>>
    where
        F: FnMut(usize, &mut Model) -> Result<()>,
    {
        let mut batch = self.linear_batch()?;
        for (index, case) in cases.iter().enumerate() {
            apply_case_loads(index, model)?;
            batch.push_case(model, case)?;
        }
        batch.solve()?;

        let mut results = Vec::with_capacity(cases.len());
        for (index, case) in cases.iter().enumerate() {
            // 端力/端位移恢复依赖本工况的单元荷载状态，以及单元在荷载装配时
            // 留下的内部缓存（如 Frame2D 的自重端力）：再施加一次荷载并重跑
            // prepare_case，顺便复核结构未被改动。
            apply_case_loads(index, model)?;
            results.push(batch.recover_case(index, model, case)?);
        }
        Ok(results)
    }

    /// 创建一个可增量加入工况的线性批量求解器。
    ///
    /// 这是多列 RHS 的底层构建入口：调用方先逐工况设置模型荷载并
    /// [`LinearCaseBatch::push_case`]，再 [`LinearCaseBatch::solve`] 一次回代，
    /// 最后按需重新设置各工况荷载并 [`LinearCaseBatch::recover_case`]。
    /// 它适合已经持有可变模型 / 荷载状态的宿主（sidecar、WASM）；只想要一次性
    /// 批量调用的 Rust 调用方可用 [`FactoredSystem::solve_cases`]。
    pub fn linear_batch(&self) -> Result<LinearCaseBatch<'_>> {
        self.ensure_case_mode()?;
        Ok(LinearCaseBatch {
            system: self,
            rhs: Vec::new(),
            rhs_hashes: Vec::new(),
            nrhs: 0,
            started: Instant::now(),
            solve_ms: 0.0,
            solved: false,
            poisoned: false,
        })
    }

    /// 检查 `model` 是否仍与本次分解的**结构**一致（不重新装配、不求解）。
    ///
    /// 判定口径与 [`FactoredSystem::solve_case`] 的结构校验相同：批量模式、
    /// 仍不支持 MPC / 悬链线、固定自由度集合、拓扑 / 坐标 / 刚度参数 / 弹簧 /
    /// 结点局部轴均未改变。荷载状态（分布荷载 / 压力 / 温度 / 初应变 / 密度等）
    /// 不在检查范围内。
    ///
    /// 这是给"持有分解、允许模型在两次求解之间被修改"的调用方（例如 sidecar
    /// 的 `model.update`）用的：检测到结构失配时丢弃缓存并重新准备，避免一次
    /// 合法的荷载 op（其副作用可能修改刚度，如 `Cable::eps0`）把缓存永久污染。
    ///
    /// 与 [`FactoredSystem::solve_case`] 的契约一致：结构失配返回 `INVALID_MODEL`，
    /// MPC / 悬链线返回 `NOT_IMPLEMENTED`，非批量模式（旧 `assemble_and_factor`）
    /// 返回 `NOT_IMPLEMENTED`。
    pub fn structure_matches(&self, model: &Model) -> Result<()> {
        if !self.case_mode {
            return Err(FemError::NotImplementedOwned(
                "本 FactoredSystem 由旧 assemble_and_factor 构造，不支持逐工况复用；\
                 请用 assemble_and_factor_for_cases 构造纯刚度基系统"
                    .into(),
            ));
        }
        self.ensure_case_supported(model)?;
        self.verify_case_structure(model)
    }

    /// 拒绝 MPC / 悬链线索等不支持一次性分解的模型状态。
    fn ensure_case_supported(&self, model: &Model) -> Result<()> {
        if self.assembly.mpc.is_some() || !model.mpcs.is_empty() {
            return Err(FemError::NotImplementedOwned(
                "线性多工况批量求解（一次分解、逐工况重算荷载）暂不支持 MPC（多点约束）：\
                 MPC 会在装配时消元并改变自由度/约束方程，逐工况荷载需重新做 Tᵀ(f−Kg) \
                 凝聚，当前接口未实现。回退到逐工况 solve_linear_with（或 solve_linear_ldlt）\
                 求解，或先去掉 MPC"
                    .into(),
            ));
        }
        if model.has_catenary_cable() || self.assembly.rhs_offset.iter().any(|v| *v != 0.0) {
            return Err(FemError::NotImplementedOwned(
                "线性多工况批量求解暂不支持悬链线索：悬链线刚度在随荷载变化的预加载 \
                 参考构形上取切线，逐工况荷载会改变参考态与 K，不能复用同一分解。\
                 回退到逐工况 solve_linear_with 求解，或改用非线性静力"
                    .into(),
            ));
        }
        Ok(())
    }

    /// 校验模型的结构状态 / 固定集合与分解时一致。
    fn verify_case_structure(&self, model: &Model) -> Result<()> {
        if model.n_dofs() != self.n || model.ndf != self.assembly.ndf {
            return Err(FemError::Invalid(format!(
                "模型自由度在分解后发生变化（分解时 n_dofs={}、ndf={}，当前 n_dofs={}、ndf={}）：\
                 FactoredSystem 的刚度矩阵已冻结，不能用于新结构；请重新调用 \
                 assemble_and_factor_for_cases 分解",
                self.n,
                self.assembly.ndf,
                model.n_dofs(),
                model.ndf
            )));
        }
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                let d = model.dof_index(pos, c);
                let now = model.is_fixed(pos, c);
                if now != self.explicit_fixed[d] {
                    let state = |v: bool| if v { "固定" } else { "自由" };
                    return Err(FemError::Invalid(format!(
                        "固定自由度集合在分解后发生变化（节点 {} 分量 {}：分解时{}，当前{}）：\
                         FactoredSystem 只允许在同一约束集合下改变指定位移的**数值**；\
                         新增/减少支座或约束必须重新调用 assemble_and_factor_for_cases 分解",
                        model.node(pos).id,
                        c,
                        state(self.explicit_fixed[d]),
                        state(now)
                    )));
                }
            }
        }
        let now = StructureSnapshot::capture(model);
        if now != self.structure {
            return Err(FemError::Invalid(
                "模型的结构状态（节点坐标 / 单元拓扑 / 单元刚度参数或释放配置 / 弹簧 / \
                 结点局部坐标轴）在分解后发生变化：FactoredSystem 的刚度矩阵已冻结，\
                 不能静默复用旧分解；请重新调用 assemble_and_factor_for_cases 分解"
                    .into(),
            ));
        }
        Ok(())
    }

    /// 逐工况约束值：从当前模型读取；自动约束自由度保持隐式 0。
    fn case_prescribed(&self, model: &Model) -> Result<Vec<Option<f64>>> {
        let mut prescribed = vec![None; self.n];
        for pos in 0..model.n_nodes() {
            for c in 0..model.ndf {
                if let Some(v) = model.constraint_value(pos, c) {
                    let d = model.dof_index(pos, c);
                    // 被全部相邻单元释放的自由度不在方程组里：非零指定位移在旧
                    // 装配路径中显式拒绝（零值合法，位移恒 0）。
                    if !self.dof_in_system[d] && v != 0.0 {
                        return Err(FemError::Invalid(format!(
                            "节点 {} 的自由度 {c} 被**全部**相邻单元端部释放，\
                             同时又指定了非零位移 {v:.6e}：该自由度已被静力凝聚消去，\
                             指定位移不会传递到构件端部。请改为约束 0、去掉约束，或把位移 \
                             施加到未释放的自由度上",
                            model.node(pos).id
                        )));
                    }
                    prescribed[d] = Some(v);
                }
            }
        }
        for (d, &is_auto) in self.assembly.auto_constrained.iter().enumerate() {
            if is_auto {
                prescribed[d] = Some(0.0);
            }
        }
        Ok(prescribed)
    }

    /// 自动约束自由度上若本工况有荷载（外力或等效荷载）→ 与旧装配路径同口径报错。
    fn check_case_auto_constrained_loads(
        &self,
        model: &Model,
        loads: &LoadVectors,
        f_applied_local: &[f64],
        f_equiv_local: &[f64],
    ) -> Result<()> {
        if !self.assembly.auto_constrained.iter().any(|&a| a) {
            return Ok(());
        }
        let ndf = self.assembly.ndf;
        let n = self.n;
        // 倾斜纯板/纯膜的自动局部基：荷载判零带相对容差（与装配层同口径）。
        let has_auto_local = self
            .assembly
            .auto_constrained
            .iter()
            .enumerate()
            .any(|(d, &a)| a && self.assembly.rot[d / ndf].is_some());
        let mut node_load_scale = vec![0.0f64; model.n_nodes()];
        if has_auto_local {
            for d in 0..n {
                let pos = d / ndf;
                let load = if self.assembly.has_axes {
                    f_applied_local[d] + f_equiv_local[d]
                } else {
                    loads.f_applied[d] + loads.f_equiv[d]
                };
                node_load_scale[pos] = node_load_scale[pos].max(load.abs());
            }
        }
        for d in 0..n {
            if !self.assembly.auto_constrained[d] {
                continue;
            }
            let pos = d / ndf;
            let (load, fa, fe) = if self.assembly.has_axes {
                (
                    f_applied_local[d] + f_equiv_local[d],
                    f_applied_local[d],
                    f_equiv_local[d],
                )
            } else {
                (
                    loads.f_applied[d] + loads.f_equiv[d],
                    loads.f_applied[d],
                    loads.f_equiv[d],
                )
            };
            let is_zero = if self.assembly.rot[pos].is_some() {
                load.abs() <= AUTO_BASIS_ZERO_TOL * node_load_scale[pos]
            } else {
                load == 0.0
            };
            if !is_zero {
                let comp = d % ndf;
                let node = model.node(pos).id;
                let auto_local = self.assembly.rot[pos].is_some();
                let basis_note = if auto_local {
                    "（分量为该结点**自动局部基**下的方向；局部 0/1/2 = 面内 e1/e2/法向）"
                } else {
                    ""
                };
                let kind = match (fa != 0.0, fe != 0.0) {
                    (true, true) => "外荷载 + 等效节点荷载",
                    (true, false) => "外荷载（集中荷载/自重）",
                    _ => "等效节点荷载（分布荷载/温度/初应变）",
                };
                // 与装配层 `assemble_with_reference` 的自动约束荷载报错同一口径：
                // 点名声明"无刚度"的单元、单元类型与处置 hint，不静默甩给隐式约束。
                let sup = self
                    .assembly
                    .suppressed
                    .as_ref()
                    .map(|s| s[d].as_slice())
                    .unwrap_or(&[]);
                let owners = if sup.is_empty() {
                    "（未知单元）".to_string()
                } else {
                    sup.iter()
                        .map(|id| id.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let solid_owner = sup.iter().any(|id| {
                    model.elements.iter().any(|e| {
                        e.id() == *id
                            && (e.is_solid() || e.is_geometric_solid() || e.is_material_solid())
                    })
                });
                let (owner_kind, why, hint) = if solid_owner {
                    (
                        "实体单元",
                        "实体单元没有转动自由度（ndf=6 中的 θx/θy/θz 对本单元精确无刚度）",
                        "请移走该转动荷载、改用能传递转动的单元（框架/壳），或显式约束该自由度",
                    )
                } else {
                    (
                        "纯板/纯膜单元",
                        "纯板无膜刚度 / 纯膜无弯曲刚度",
                        "请移走该荷载、改用能传递该分量的单元（如 shell4），或显式约束该自由度",
                    )
                };
                return Err(FemError::Invalid(format!(
                    "节点 {node} 的 {}（分量 {comp}{basis_note}）被{owner_kind} [{owners}] 声明为\
                     无刚度（{why}），但该自由度上有{kind} {load}：荷载没有传力路径。\
                     {hint} —— 内核不会为它补伪刚度",
                    model.dof_name(comp)
                )));
            }
        }
        Ok(())
    }

    /// 纯刚度基系统校验；旧 `assemble_and_factor` 会固化基准荷载，不能走逐工况接口。
    fn ensure_case_mode(&self) -> Result<()> {
        if self.case_mode {
            return Ok(());
        }
        Err(FemError::NotImplementedOwned(
            "本 FactoredSystem 由旧 assemble_and_factor 构造：它可能在装配时固化了\
             gravity 基准荷载，多工况逐列求解不会叠加该基准荷载，继续求解会静默算错。\
             请改用 assemble_and_factor_for_cases 重新构造纯刚度基系统，或继续使用旧 solve 接口"
                .into(),
        ))
    }

    /// 校验结构、重建本工况的荷载向量与约束后 RHS，但**不分解、不回代**。
    fn prepare_case(&self, model: &Model, case: &LinearCase<'_>) -> Result<PreparedCase> {
        // ---- 0. 不支持的结构状态：显式拒绝，调用方回退逐工况 solve_linear_with
        self.ensure_case_supported(model)?;
        // ---- 1. 结构 / 约束集合必须与分解时一致
        self.verify_case_structure(model)?;
        // ---- 2. 从当前模型重建荷载向量（不碰刚度）
        validate_load_inputs(case.loads, case.gravity)?;
        let mut loads = LoadVectors::zeros(self.n);
        add_nodal_loads(model, case.loads, &self.dof_in_system, &mut loads.f_applied)?;
        assemble_case_element_loads(model, case.gravity, case.gravity_elements, &mut loads)?;
        // ---- 3. 局部轴旋转（与装配层 2c 同口径）
        let (f_applied_local, f_equiv_local) = if self.assembly.has_axes {
            let fa = rotate_dof_to_local(&self.assembly.rot, self.assembly.ndf, &loads.f_applied);
            let fe = rotate_dof_to_local(&self.assembly.rot, self.assembly.ndf, &loads.f_equiv);
            for (d, v) in fa.iter().enumerate() {
                if *v != 0.0 && !self.dof_in_system[d] {
                    let pos = d / self.assembly.ndf;
                    return Err(FemError::Invalid(format!(
                        "荷载旋转到结点局部系后落在无效自由度上（节点 {} 局部分量 {}）：\
                         该自由度被端部释放或无任何单元使用。请检查局部轴方向与单元覆盖的分量",
                        model.node(pos).id,
                        d % self.assembly.ndf
                    )));
                }
            }
            (fa, fe)
        } else {
            (Vec::new(), Vec::new())
        };
        // ---- 4. 自动约束自由度上的荷载检查（复现旧路径错误）
        self.check_case_auto_constrained_loads(model, &loads, &f_applied_local, &f_equiv_local)?;
        // ---- 5. 当前约束值（固定集合已校验不变，值可以变）
        let prescribed = self.case_prescribed(model)?;
        // ---- 6. 荷载右端项（无 MPC / 无悬链线偏移：两者已显式拒绝）
        let load_rhs: Vec<f64> = if self.assembly.has_axes {
            (0..self.n)
                .map(|gi| f_applied_local[gi] + f_equiv_local[gi])
                .collect()
        } else {
            (0..self.n)
                .map(|gi| loads.f_applied[gi] + loads.f_equiv[gi])
                .collect()
        };
        let rhs =
            build_constrained_rhs_with_prescribed(&self.assembly, &prescribed, |gi| load_rhs[gi]);
        Ok(PreparedCase {
            f_applied: loads.f_applied,
            mass: loads.mass,
            rhs,
        })
    }
}

/// 多工况矩阵 RHS 的增量构建器（[`FactoredSystem::linear_batch`] 的返回值）。
///
/// 生命周期内复用 `FactoredSystem` 的同一份分解：每个工况只装配一列 RHS；
/// [`solve`](Self::solve) 一次回代全部列；结果恢复仍需逐工况提供当时的单元荷载
/// 状态（[`recover_case`](Self::recover_case) 会重跑荷载装配以刷新单元内部缓存）。
/// 构建器和 `solve_cases` 不需要同时使用；前者适合 sidecar / WASM 这类持有
/// 可变模型状态的宿主，后者适合一次性 Rust 调用。
pub struct LinearCaseBatch<'a> {
    system: &'a FactoredSystem,
    /// 列主序 RHS 矩阵；已加入的工况数为 `nrhs`。
    rhs: Vec<f64>,
    /// 每个工况在第一遍 `push_case` 时的 RHS 校验指纹，用于 `recover_case` 核对一致。
    rhs_hashes: Vec<u64>,
    nrhs: usize,
    started: Instant,
    solve_ms: f64,
    solved: bool,
    poisoned: bool,
}

impl<'a> LinearCaseBatch<'a> {
    fn rhs_fingerprint(rhs: &[f64]) -> u64 {
        let mut h = crate::element::signature::SigHasher::new().usize(rhs.len());
        for &v in rhs {
            h = h.f64(v);
        }
        h.finish()
    }

    /// 把当前 `model` 的单元荷载状态和 `case` 的节点荷载 / 自重加入为下一列。
    ///
    /// `model` 必须已经处于该工况的荷载状态；`case.loads` / `gravity` /
    /// `gravity_elements` 与 [`FactoredSystem::solve_case`] 同义。
    pub fn push_case(&mut self, model: &Model, case: &LinearCase<'_>) -> Result<()> {
        if self.poisoned {
            return Err(FemError::Invalid(
                "线性批量回代已失败失效，请重新创建 linear_batch".into(),
            ));
        }
        if self.solved {
            return Err(FemError::Invalid(
                "线性批量已经完成回代，不能再加入工况；请重新创建 linear_batch".into(),
            ));
        }
        let prepared = self.system.prepare_case(model, case)?;
        self.rhs_hashes.push(Self::rhs_fingerprint(&prepared.rhs));
        self.rhs.extend_from_slice(&prepared.rhs);
        self.nrhs += 1;
        Ok(())
    }

    /// 一次性回代所有已加入工况；只调用一次。
    pub fn solve(&mut self) -> Result<()> {
        if self.poisoned {
            return Err(FemError::Invalid(
                "线性批量回代已失败失效，不能重复求解".into(),
            ));
        }
        if self.solved {
            return Err(FemError::Invalid(
                "线性批量已经完成回代，不能重复求解".into(),
            ));
        }
        if self.nrhs == 0 {
            self.solved = true;
            return Ok(());
        }
        let t_solve = Instant::now();
        if let Err(e) = self.system.factors.solve(&mut self.rhs, self.nrhs) {
            self.poisoned = true;
            return Err(e.into());
        }
        self.solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
        self.system.solves.set(self.system.solves.get() + self.nrhs);
        self.solved = true;
        Ok(())
    }

    /// 恢复第 `index` 个工况的结果。
    ///
    /// 调用前必须把 `model` 重新置为该工况的完整单元荷载状态；这里会重跑
    /// `prepare_case`，既刷新单元内部缓存（如 Frame2D 的自重端力），也再次校验
    /// 结构与 RHS 没有被改变。`case` 必须与加入批次时相同。
    pub fn recover_case(
        &self,
        index: usize,
        model: &Model,
        case: &LinearCase<'_>,
    ) -> Result<LinearResult> {
        if !self.solved || self.poisoned {
            return Err(FemError::Invalid(
                "线性批量尚未完成回代，不能恢复结果".into(),
            ));
        }
        if index >= self.nrhs {
            return Err(FemError::Invalid(format!(
                "线性批量工况下标 {index} 越界（已加入 {} 个工况）",
                self.nrhs
            )));
        }
        let refreshed = self.system.prepare_case(model, case)?;
        if Self::rhs_fingerprint(&refreshed.rhs) != self.rhs_hashes[index] {
            return Err(FemError::Invalid(format!(
                "线性批量恢复第 {index} 个工况时荷载右端项与加入批次时不一致（请确保两次荷载准备幂等且工况匹配）"
            )));
        }
        let start = index * self.system.ns;
        let sol = &self.rhs[start..start + self.system.ns];
        let solution = expand_system_solution(&self.system.assembly, sol);
        finalize_linear_result(
            model,
            &self.system.assembly,
            &refreshed.f_applied,
            &refreshed.mass,
            solution,
            Timing {
                // 批量调用没有装配/分解；solve_ms 是整批共享回代时间。
                assembly_ms: 0.0,
                csc_ms: 0.0,
                symbolic_ms: 0.0,
                numeric_ms: 0.0,
                solve_ms: self.solve_ms,
                total_ms: self.started.elapsed().as_secs_f64() * 1e3,
                nnz: self.system.factor_nnz,
                fill_ratio: self.system.fill_ratio,
                iterations: 0,
                relative_residual: 0.0,
            },
        )
    }
}

/// 对已装配的 `Assembly` 做约束 + 求解器分解，并构造 `FactoredSystem`。
fn factorize_assembly(
    model: &Model,
    assembly: Assembly,
    solver: FactorSolver,
    case_mode: bool,
) -> Result<FactoredSystem> {
    let ns = assembly.ns;
    let legacy = model.uses_legacy_numerics();
    let lower_only = solver == FactorSolver::Ldlt && !legacy;
    let (col_ptr, row_idx, values) = if legacy {
        constrained_coo(&assembly).to_csc_legacy()
    } else if lower_only {
        constrained_lower_coo(&assembly).into_csc()
    } else {
        constrained_coo(&assembly).into_csc()
    };
    let nnz_a = if lower_only {
        values.len().saturating_mul(2).saturating_sub(ns).max(1)
    } else {
        values.len()
    };
    let (factors, factor_nnz, fill_ratio) = match solver {
        FactorSolver::Ldlt => {
            let perm = ldlt_perm(model, &assembly.sys_to_dof, &col_ptr, &row_idx);
            if legacy {
                let factors = fem_linalg::legacy_ldlt::Ldlt::factorize(
                    ns,
                    &col_ptr,
                    &row_idx,
                    &values,
                    Some(&perm),
                )
                .map_err(|e| {
                    mechanism_from_factor_failure(
                        model,
                        &assembly,
                        &format!("稀疏 LDLᵀ 分解失败：{e}"),
                    )
                })?;
                let factor_nnz = factors.nnz_l() + ns;
                let fill_ratio = factor_nnz as f64 / nnz_a.max(1) as f64;
                (
                    Factors::LdltLegacy(Box::new(factors)),
                    factor_nnz,
                    fill_ratio,
                )
            } else {
                let factors =
                    fem_linalg::ldlt::Ldlt::factorize(ns, &col_ptr, &row_idx, &values, Some(&perm))
                        .map_err(|e| {
                            mechanism_from_factor_failure(
                                model,
                                &assembly,
                                &format!("稀疏 LDLᵀ 分解失败：{e}"),
                            )
                        })?;
                let factor_nnz = factors.nnz_l() + ns;
                let fill_ratio = factor_nnz as f64 / nnz_a.max(1) as f64;
                (Factors::Ldlt(factors), factor_nnz, fill_ratio)
            }
        }
        FactorSolver::Direct => {
            // 与 `solve_linear_with` 的 Direct 路径逐位相同：同一 CSC、同一
            // `SparseSolver::analyze` / `factorize`（内部 COLAMD）。
            let mut solver = fem_linalg::SparseSolver::analyze(ns, &col_ptr, &row_idx)?;
            solver.factorize(&col_ptr, &row_idx, &values).map_err(|e| {
                mechanism_from_factor_failure(model, &assembly, &format!("稀疏 LU 分解失败：{e}"))
            })?;
            let fill_ratio = solver.fill_ratio().unwrap_or(0.0);
            (Factors::Direct(Box::new(solver)), nnz_a, fill_ratio)
        }
    };
    // 与逐工况直接法/LDLT 同一口径：分解成功不代表没有零能模式（舍入伪主元）。
    check_mechanism_probe(
        model,
        &assembly,
        &col_ptr,
        &row_idx,
        &values,
        lower_only,
        &mut |b| factors.solve(b, 1),
    )?;
    let n = assembly.n;
    let dof_in_system = assembly.dof_in_system.clone();
    let explicit_fixed = explicit_fixed_snapshot(model);
    let structure = StructureSnapshot::capture(model);
    Ok(FactoredSystem {
        assembly,
        factors,
        n,
        ns,
        factor_nnz,
        fill_ratio,
        dof_in_system,
        explicit_fixed,
        structure,
        case_mode,
        solves: std::cell::Cell::new(0),
        // 实际分解已经在上面的 match 中完成；这里记录真实次数。
        factorizations: std::cell::Cell::new(1),
    })
}

/// 装配并对**约束后的刚度矩阵**做一次 LDLᵀ 分解，供多右端项复用。
///
/// `gravity` 决定装配时的基准荷载（自重；`0` = 无）。之后每次
/// [`FactoredSystem::solve`] 只做一次前代/回代 —— 影响线 / 移动荷载包络的
/// 性能就建立在这上面（见 `crate::influence` 模块文档）。
///
/// 与 [`solve_linear_with`] 的数值路径**逐位一致**：约束处理（剔除耦合 +
/// 单位行）、排序、分解与回代共用同一套函数（[`constrained_coo`] +
/// [`ldlt_perm`] + `Ldlt`），区别只是"分解与回代被拆开"。
pub fn assemble_and_factor(model: &Model, gravity: f64) -> Result<FactoredSystem> {
    let reference = catenary_reference(model)?;
    let assembly = assemble_with_reference(
        model,
        &Loads::new(),
        gravity,
        reference.as_deref(),
        AssemblyLoadMode::Full,
    )?;
    factorize_assembly(model, assembly, FactorSolver::Ldlt, false)
}

/// 装配**纯刚度 / 约束**（`loads = 空`、`gravity = 0`、不固化单元荷载）并对
/// 约束后刚度矩阵做一次分解，供线性多工况批量求解复用。
///
/// 之后每次 [`FactoredSystem::solve_case`] 按当前模型的单元荷载状态与
/// [`LinearCase`] 重建 RHS，只做一次前代/回代。`solver` 可选
/// [`FactorSolver::Direct`]（与 [`solve_linear_with`] 同数值路径）或
/// [`FactorSolver::Ldlt`]（与 [`solve_linear_ldlt`] 同路径）。
///
/// # 明确拒绝
///
/// * 含 **MPC**：逐工况荷载需重新做 `Tᵀ(f−Kg)` 凝聚，未实现；
/// * 含**悬链线索**：参考构形与切线刚度随荷载变化，不能固定分解；
/// * 调用方随后若改变固定自由度集合 / 结构（拓扑、几何、弹簧、局部轴），
///   [`FactoredSystem::solve_case`] 会显式报错（不会静默复用旧分解）。
///
/// 不支持时调用方可回退到逐工况 [`solve_linear_with`] / [`solve_linear_ldlt`]。
pub fn assemble_and_factor_for_cases(
    model: &Model,
    solver: FactorSolver,
) -> Result<FactoredSystem> {
    if !model.mpcs.is_empty() {
        return Err(FemError::NotImplementedOwned(
            "线性多工况批量求解（assemble_and_factor_for_cases）暂不支持 MPC（多点约束）：\
             逐工况荷载需要重新做 Tᵀ(f−Kg) 凝聚，当前接口未实现。请回退到逐工况 \
             solve_linear_with / solve_linear_ldlt 求解"
                .into(),
        ));
    }
    if model.has_catenary_cable() {
        return Err(FemError::NotImplementedOwned(
            "线性多工况批量求解（assemble_and_factor_for_cases）暂不支持悬链线索：\
             悬链线参考构形与切线刚度随荷载变化，不能复用同一分解。请回退到逐工况 \
             solve_linear_with 求解"
                .into(),
        ));
    }
    let assembly =
        assemble_with_reference(model, &Loads::new(), 0.0, None, AssemblyLoadMode::None)?;
    factorize_assembly(model, assembly, solver, true)
}

/// 节点块聚合 AMG 求解路径。
///
/// 与点式迭代法的关键差别：**不剔除固定自由度**，而是把它们投影成
/// `λ·I`（`λ` = 自由对角元均值），从而完整保留"每节点 ndf 个自由度"的块结构。
/// 由于该行右端为 0，固定自由度的解严格为 0，不引入任何近似。
fn solve_with_block_amg(
    model: &Model,
    assembly: &Assembly,
    opts: IterativeOptions,
) -> Result<LinearResult> {
    let ndf = model.ndf;
    // 块 AMG 依赖"系统自由度 = 节点数 × ndf"的块结构（固定自由度用 λ·I 投影），
    // MPC 消元会打乱这个结构 ⇒ 显式拒绝，绝不静默忽略约束。
    if assembly.mpc.is_some() {
        return Err(FemError::NotImplemented(
            "块 AMG（NodalBlock）不支持 MPC：它依赖\"系统自由度 = 节点数 × ndf\"\
             的块结构，而 MPC 消元会改变自由度个数。请改用默认 AMG（RS/SA/聚合）\
             或直接法。",
        ));
    }
    let Assembly {
        asm,
        sys_to_dof,
        fixed,
        f_applied: _,
        f_equiv: _,
        mass: _,
        n: _,
        ns,
        assembly_ms,
        prescribed,
        // 弹簧刚度 / MPC 消元表统一由 `recover_results` 通过 `assembly` 读取
        // 结点局部坐标轴相关的字段只经 `assembly.xxx` 读取（不在各求解路径里解构）
        ..
    } = assembly;
    let ns = *ns;
    let t_total = Instant::now();

    // 固定自由度的替换刚度：取自由对角元均值量级
    let mut diag_sum = 0.0;
    let mut diag_cnt = 0usize;
    for &(i, j, v) in asm.entries.iter() {
        if i == j && !fixed[sys_to_dof[i]] {
            diag_sum += v.abs();
            diag_cnt += 1;
        }
    }
    let lam = if diag_cnt > 0 {
        diag_sum / diag_cnt as f64
    } else {
        1.0
    };

    let t1 = Instant::now();
    let full = expand_symmetric(asm);
    let mut constrained = CooAssembler::new(ns);
    for &(i, j, v) in full.entries.iter() {
        let gi = sys_to_dof[i];
        let gj = sys_to_dof[j];
        if fixed[gi] || fixed[gj] {
            continue;
        }
        constrained.add(i, j, v);
    }
    for (si, &gi) in sys_to_dof.iter().enumerate() {
        if fixed[gi] {
            constrained.add(si, si, lam);
        }
    }
    let (col_ptr, row_idx, values) = constrained.to_csc();
    let csc_ms = t1.elapsed().as_secs_f64() * 1e3;

    let mut rhs = vec![0.0f64; ns];
    for (si, &gi) in sys_to_dof.iter().enumerate() {
        rhs[si] = match prescribed[gi] {
            Some(v) => {
                if v != 0.0 {
                    return Err(FemError::Invalid(
                        "迭代法/块 AMG 暂不支持非零指定位移".into(),
                    ));
                }
                0.0
            }
            None => assembly.rhs_load(gi),
        };
    }

    // ndf 必须与节点自由度结构一致：ns 是模型自由度总数（node-major × ndf）
    if ns % ndf != 0 {
        return Err(FemError::Invalid(format!(
            "块 AMG 要求系统自由度数为 ndf={ndf} 的整数倍，实际 {ns}"
        )));
    }

    let t2 = Instant::now();
    let amg = fem_linalg::NodalBlockAmg::build(
        ns,
        &col_ptr,
        &row_idx,
        &values,
        ndf,
        fem_linalg::BlockAmgParams::default(),
    )?;
    let setup_ms = t2.elapsed().as_secs_f64() * 1e3;

    let t3 = Instant::now();
    let mut x = vec![0.0f64; ns];
    let (iters, resid) = amg.solve_pcg(&rhs, &mut x, 1, opts.tolerance, opts.max_iterations)?;
    let solve_ms = t3.elapsed().as_secs_f64() * 1e3;
    if !resid.is_finite() || resid > opts.tolerance {
        return Err(FemError::Invalid(format!(
            "块 AMG 未收敛：{iters} 次迭代后相对残差 {resid:.3e} > {:.1e}",
            opts.tolerance
        )));
    }

    let solution = expand_system_solution(assembly, &x);
    finalize_linear_result(
        model,
        assembly,
        &assembly.f_applied,
        &assembly.mass,
        solution,
        Timing {
            assembly_ms: *assembly_ms,
            csc_ms,
            symbolic_ms: setup_ms,
            numeric_ms: solve_ms,
            solve_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            nnz: amg.levels().first().map(|l| l.nnz).unwrap_or(0),
            fill_ratio: 0.0,
            iterations: iters,
            relative_residual: resid,
        },
    )
}

/// 模态分析用的装配（自由自由度上的 K、M 对角与排序）。
///
/// 模态 / 瞬态 / 屈曲 / P-Δ 全走这里。**不支持 MPC**：这些分析的质量矩阵是
/// **集中对角阵**，而 MPC 消元会给出 `M' = Tᵀ M T`（主自由度的转动惯量耦合项
/// 使 `M'` 不再对角），当前 `ModalAssembly` / Newmark 的存储形态接不住；
/// 消元后的 `K'` 还改变了自由度个数，模态振型回代也需要额外展开。
/// 因此模型含 MPC 时显式报 `NOT_IMPLEMENTED`，而不是静默忽略约束。
///
/// **P4.2 倾斜纯板/纯膜**：`assemble` 会为倾斜结点生成自动局部基（`rot`），
/// 方程组建在该基上；本函数把 `rot` 一并交给 `ModalAssembly`，模态求解后
/// 由 [`crate::modal::solve_modal`] 把振型旋回全局。集中质量必须是**各向同性**
/// 的（每个 3 分量块内相等）才能与旋转块交换，否则显式拒绝。
pub fn assemble_for_modal(model: &Model) -> Result<crate::modal::ModalAssembly> {
    assemble_for_modal_with_reference(model, None)
}

/// 带**悬链线预加载参考位移**的模态装配：K 在 `reference_u` 处取切线刚度
///（无悬链线或 `reference_u = None` 时与 [`assemble_for_modal`] 逐位等价）。
pub fn assemble_for_modal_with_reference(
    model: &Model,
    reference_u: Option<&[f64]>,
) -> Result<crate::modal::ModalAssembly> {
    // 结点局部坐标轴：模态 / 屈曲 / 瞬态 / P-Δ 的 K、M 都按**全局**振型建立，
    // 局部轴会改变特征向量方向与几何刚度的一致性 —— fail-closed，显式拒绝。
    // （P4.2 自动生成的局部基不算"用户局部轴"，不受此限，见下方处理。）
    ensure_no_node_axes(model)?;
    crate::mpc::ensure_no_mpc(model)?;
    let asm = assemble_with_reference(
        model,
        &Loads::new(),
        0.0,
        reference_u,
        AssemblyLoadMode::MassOnly,
    )?;
    let Assembly {
        asm: coo,
        sys_to_dof,
        fixed,
        mass,
        ns,
        rot,
        has_axes,
        auto_local_axes,
        ..
    } = &asm;
    let (coo, sys_to_dof, fixed, mass, ns) = (coo, sys_to_dof, fixed, mass, *ns);
    // 集中质量各向同性校验（自动局部基下 M' = R M Rᵀ 才能保持对角存储）。
    // 板/膜的单位面积质量只加到 3 个平动分量（等值），转动分量为 0 ⇒ 通过；
    // 用户按分量给了**不等**的节点集中质量 ⇒ 无法在旋转基下保持对角，显式拒绝。
    if *has_axes {
        let ndf = model.ndf;
        for (pos, rblk) in rot.iter().enumerate() {
            if rblk.is_none() {
                continue;
            }
            let b = pos * ndf;
            let trans = mass[b] == mass[b + 1] && mass[b + 1] == mass[b + 2];
            let rotm = mass[b + 3] == mass[b + 4] && mass[b + 4] == mass[b + 5];
            if !trans || !rotm {
                return Err(FemError::NotImplementedOwned(format!(
                    "节点 {} 有 P4.2 自动局部基（倾斜纯板/纯膜），但按分量给出的节点集中\
                     质量不是各向同性的（平动 {:.6e}/{:.6e}/{:.6e}，转动 {:.6e}/{:.6e}/{:.6e}）：\
                     旋转基下的质量矩阵不再是集中对角阵，模态求解器接不住。请对各分量\
                     给相同的质量（或只用单元质量），或把模型改成 shell4",
                    model.node(pos).id,
                    mass[b],
                    mass[b + 1],
                    mass[b + 2],
                    mass[b + 3],
                    mass[b + 4],
                    mass[b + 5],
                )));
            }
        }
    }

    // 自由自由度映射
    let mut free_global: Vec<usize> = Vec::new();
    let mut sys_of_free = vec![usize::MAX; ns];
    for si in 0..ns {
        let gi = sys_to_dof[si];
        if !fixed[gi] {
            sys_of_free[si] = free_global.len();
            free_global.push(gi);
        }
    }
    let nf = free_global.len();
    if nf == 0 {
        return Err(FemError::Invalid("模态分析：没有自由自由度".into()));
    }

    // 自由自由度刚度矩阵（对称完整）
    let mut kff = CooAssembler::with_capacity(nf, coo.entries.len() * 2);
    for &(i, j, v) in coo.entries.iter() {
        let (ri, rj) = (sys_of_free[i], sys_of_free[j]);
        if ri == usize::MAX || rj == usize::MAX {
            continue;
        }
        kff.add(ri, rj, v);
        if ri != rj {
            kff.add(rj, ri, v);
        }
    }
    let (col_ptr, row_idx, values) = if model.uses_legacy_numerics() {
        kff.to_csc_legacy()
    } else {
        kff.into_csc()
    };

    // 单元阻尼矩阵（仅当模型存在带阻尼单元时装配；无阻尼模型不进入额外循环，
    // 模态/时程数值与旧实现逐位一致）。
    let damping = if model.elements.iter().any(|e| e.has_damping()) {
        let mut free_of_global = vec![usize::MAX; model.n_dofs()];
        for (fi, &gi) in free_global.iter().enumerate() {
            free_of_global[gi] = fi;
        }
        let zero_u = vec![0.0f64; model.n_dofs()];
        let mut cff = CooAssembler::new(nf);
        for element in &model.elements {
            if !element.has_damping() {
                continue;
            }
            let coords = model.element_coords(element.as_ref())?;
            let dof_index = model.element_dof_indices(element.as_ref())?;
            let ctx = ElemCtx {
                coords: &coords,
                u: &zero_u,
                dof_index: &dof_index,
            };
            let c = element.damping(&ctx)?;
            let nl = dof_index.len();
            if c.len() != nl * nl {
                return Err(FemError::Dimension(format!(
                    "element {} returned {} damping entries, expected {}",
                    element.id(),
                    c.len(),
                    nl * nl
                )));
            }
            for a in 0..nl {
                let ra = free_of_global[dof_index[a]];
                if ra == usize::MAX {
                    continue;
                }
                for b in 0..nl {
                    let rb = free_of_global[dof_index[b]];
                    if rb == usize::MAX {
                        continue;
                    }
                    let v = c[a * nl + b];
                    if v != 0.0 {
                        cff.add(ra, rb, v);
                    }
                }
            }
        }
        if cff.entries.is_empty() {
            None
        } else {
            let (cp, ri, vals) = cff.into_csc();
            Some(crate::modal::ModalDamping {
                col_ptr: cp,
                row_idx: ri,
                values: vals,
            })
        }
    } else {
        None
    };

    // 排序：按自由自由度所属原节点做最小度排序（部分支座导致 nf % ndf != 0
    // 时也不再退化为自然序，避免模态/屈曲/P-Δ 的填充暴涨）
    let ndf = model.ndf;
    let perm = if model.uses_legacy_numerics() {
        legacy_ldlt_perm(nf, ndf, &col_ptr, &row_idx)
    } else {
        fem_linalg::ordering::order_dofs_by_node(&free_global, ndf, &col_ptr, &row_idx)
    };

    let mass_free: Vec<f64> = free_global.iter().map(|&gi| mass[gi]).collect();
    Ok(crate::modal::ModalAssembly {
        n_free: nf,
        col_ptr,
        row_idx,
        values,
        mass: mass_free,
        free_global,
        perm,
        auto_constrained: auto_constrained_dofs(&asm.auto_constrained),
        auto_local_axes: auto_local_axes.clone(),
        rot: rot.clone(),
        mass_full: mass.clone(),
        ndf,
        damping,
    })
}

/// 用已装配的结果求解（直接法或迭代法）。
fn solve_with_assembly(
    model: &Model,
    assembly: &Assembly,
    solver_kind: SolverKind,
    opts: Option<&IterativeOptions>,
) -> Result<LinearResult> {
    let Assembly {
        asm,
        sys_to_dof,
        fixed,
        f_applied: _,
        f_equiv: _,
        mass: _,
        n,
        ns,
        assembly_ms,
        prescribed,
        // 弹簧刚度 / MPC 消元表统一由 `recover_results` 通过 `assembly` 读取
        // 结点局部坐标轴相关的字段只经 `assembly.xxx` 读取（不在各求解路径里解构）
        ..
    } = assembly;
    let n = *n;
    let ns = *ns;
    let t1 = Instant::now();

    let mut rhs = build_constrained_rhs(assembly, |gi| assembly.rhs_load(gi));

    let t_total = Instant::now();
    let csc_total;
    let mut solution = vec![0.0f64; n];
    let symbolic_ms;
    let numeric_ms;
    let solve_ms;
    let mut fill_ratio = 0.0;
    let nnz;
    let mut iterations = 0usize;
    let mut relative_residual = 0.0;

    match solver_kind {
        SolverKind::Ldlt => {
            return solve_with_ldlt(model, assembly);
        }
        SolverKind::Direct => {
            // 施加约束：剔除含约束自由度的行/列，约束自由度改为单位行
            let constrained = constrained_coo(assembly);
            let (col_ptr, row_idx, values) = if model.uses_legacy_numerics() {
                constrained.to_csc_legacy()
            } else {
                constrained.into_csc()
            };
            csc_total = t1.elapsed().as_secs_f64() * 1e3;
            nnz = values.len();

            // ---- 符号分析 + 数值分解 + 回代
            let t2 = Instant::now();
            let mut solver = fem_linalg::SparseSolver::analyze(ns, &col_ptr, &row_idx)?;
            symbolic_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = Instant::now();
            solver.factorize(&col_ptr, &row_idx, &values).map_err(|e| {
                mechanism_from_factor_failure(model, assembly, &format!("稀疏 LU 分解失败：{e}"))
            })?;
            numeric_ms = t3.elapsed().as_secs_f64() * 1e3;
            fill_ratio = solver.fill_ratio().unwrap_or(0.0);

            // 近奇异 / 零能机构探测：稀疏 LU 对"精确奇异但舍入后主元非零"的
            // 矩阵会静默成功（内部铰三铰共线实测 1e12+ 位移），必须在回代前拦下。
            check_mechanism_probe(
                model,
                assembly,
                &col_ptr,
                &row_idx,
                &values,
                false,
                &mut |b| solver.solve(b, 1),
            )?;

            let t4 = Instant::now();
            solver.solve(&mut rhs, 1)?;
            solve_ms = t4.elapsed().as_secs_f64() * 1e3;

            for (si, &gi) in sys_to_dof.iter().enumerate() {
                solution[gi] = rhs[si];
            }
        }
        SolverKind::Iterative => {
            let opts = opts.copied().unwrap_or_default();
            if opts.coarsening == CoarseningKind::NodalBlock {
                return solve_with_block_amg(model, assembly, opts);
            }
            // 自由自由度子矩阵（约束自由度整体剔除，保留纯 SPD 结构）
            let mut red_of_sys = vec![usize::MAX; ns];
            let mut sys_of_red: Vec<usize> = Vec::new();
            for sys in 0..ns {
                if !fixed[sys_to_dof[sys]] {
                    red_of_sys[sys] = sys_of_red.len();
                    sys_of_red.push(sys);
                }
            }
            let n_free = sys_of_red.len();
            let full = expand_symmetric(asm);
            let mut reduced = CooAssembler::new(n_free);
            for &(i, j, v) in full.entries.iter() {
                let (ri, rj) = (red_of_sys[i], red_of_sys[j]);
                if ri == usize::MAX || rj == usize::MAX {
                    continue;
                }
                reduced.add(ri, rj, v);
            }
            // 对称矩阵：CSC 数组同时就是 CSR 数组（K = Kᵀ）
            let (col_ptr, row_idx, values) = reduced.to_csc();
            csc_total = t1.elapsed().as_secs_f64() * 1e3;
            nnz = values.len();

            let t2 = Instant::now();
            let mut amg = fem_linalg::AmgSolver::setup(
                n_free,
                &col_ptr,
                &row_idx,
                &values,
                opts.preconditioner_cycles,
                match opts.coarsening {
                    CoarseningKind::RugeStuben => fem_linalg::Coarsening::RugeStuben,
                    CoarseningKind::SmoothedAggregation => {
                        fem_linalg::Coarsening::SmoothedAggregation
                    }
                    CoarseningKind::Aggregation => fem_linalg::Coarsening::Aggregation,
                    CoarseningKind::None => fem_linalg::Coarsening::None,
                    // 块 AMG 走独立路径，不会到这里
                    CoarseningKind::NodalBlock => unreachable!("NodalBlock 已在上游分派"),
                },
            )?;
            symbolic_ms = t2.elapsed().as_secs_f64() * 1e3;

            let mut rhs_free = vec![0.0f64; n_free];
            for (r, &sys) in sys_of_red.iter().enumerate() {
                rhs_free[r] = rhs[sys];
            }
            let t3 = Instant::now();
            let mut x = vec![0.0f64; n_free];
            let (iters, resid) = amg.solve(
                fem_linalg::KrylovMethod::Cg,
                &rhs_free,
                &mut x,
                1,
                opts.tolerance,
                opts.max_iterations,
            )?;
            numeric_ms = t3.elapsed().as_secs_f64() * 1e3;
            solve_ms = numeric_ms;
            iterations = iters;
            relative_residual = resid;
            if !resid.is_finite() || resid > opts.tolerance {
                return Err(FemError::Invalid(format!(
                    "迭代法未收敛：{iters} 次迭代后相对残差 {resid:.3e} > {:.1e}",
                    opts.tolerance
                )));
            }
            for (r, &sys) in sys_of_red.iter().enumerate() {
                solution[sys_to_dof[sys]] = x[r];
            }
        }
    }

    // 指定位移自由度：直接法从解向量里已得到 v，但迭代法只回代了自由自由度，
    // 这里统一把解向量中的约束分量钉到指定位移值（0 即普通固定，不受影响）。
    for &gi in sys_to_dof.iter() {
        if let Some(v) = prescribed[gi] {
            solution[gi] = v;
        }
    }

    finalize_linear_result(
        model,
        assembly,
        &assembly.f_applied,
        &assembly.mass,
        solution,
        Timing {
            assembly_ms: *assembly_ms,
            csc_ms: csc_total,
            symbolic_ms,
            numeric_ms,
            solve_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            nnz,
            fill_ratio,
            iterations,
            relative_residual,
        },
    )
}

#[cfg(test)]
#[path = "analysis_tests.rs"]
mod tests;
