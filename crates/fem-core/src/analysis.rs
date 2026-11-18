//! 分析类型。
//!
//! 本阶段实现：**静力线性**（含端部释放凝聚、自重、集中质量）。
//! 后续阶段在此基础上扩展：特征值（P3）、非线性静力（P4）、瞬态动力（P6）。

use std::collections::HashMap;

use crate::assembly::CooAssembler;
use crate::element::ElemCtx;
use crate::error::{FemError, Result};
use crate::model::{DofState, Model};

/// 荷载集合：`(节点号, 自由度分量) -> 荷载值`。
pub type Loads = HashMap<(u32, usize), f64>;

/// 线性静力分析结果。
#[derive(Debug, Clone)]
pub struct LinearResult {
    /// 全局位移（长度 = 总自由度数；被剔除的自由度置 0，其值无物理意义）
    pub displacements: Vec<f64>,
    /// 约束反力（非约束自由度为 0）
    pub reactions: Vec<f64>,
    /// 集中质量（后续动力分析用）
    pub mass: Vec<f64>,
    /// 总自由度数（模型级）
    pub n_dofs: usize,
    /// 实际进入方程组的自由度个数（= 总自由度数 − 被端部释放/无人使用的自由度）
    pub n_system_dofs: usize,
}

/// 静力线性分析（无自重）。
pub fn solve_linear(model: &Model, loads: &Loads) -> Result<LinearResult> {
    solve_linear_with(model, loads, 0.0)
}

/// 静力线性分析。
///
/// `gravity` > 0 时计入单元自重（按材料密度与截面面积）。
///
/// 流程：自由度状态分析（端部释放 / 无人使用的自由度剔除）→ 装配 COO →
/// 施加约束 → 转 CSC → 稀疏 LU 符号分析 + 数值分解 → 回代 → 由单元内力计算反力。
///
/// 符号分解只做一次；后续 Newton 迭代 / 载荷步只需重新数值分解。
pub fn solve_linear_with(model: &Model, loads: &Loads, gravity: f64) -> Result<LinearResult> {
    model.check_release_consistency()?;
    let n = model.n_dofs();
    let states = model.dof_states()?;

    // ---- 0. 系统自由度映射：被端部释放或无人使用的自由度不进入方程组
    let mut sys_of_dof = vec![usize::MAX; n];
    let mut sys_to_dof: Vec<usize> = Vec::new();
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            let d = model.dof_index(pos, c);
            if states[pos][c] == DofState::Active {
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

    // ---- 1. 外荷载向量（全局自由度坐标）
    //
    // ⚠️ 区分两类荷载：
    //   `f_applied` —— **真实外力**（集中荷载 + 自重）：参与反力平衡；
    //   `f_equiv`   —— 单元分布荷载的**等效节点荷载**：只是离散化手段，
    //                  不是作用在节点上的外力，**不能**参与反力平衡。
    // 早期版本把两者混在一起，导致简支梁的反力分配错误（68750/31250 而非 50000/50000）。
    let mut f_applied = vec![0.0f64; n];
    let mut f_equiv = vec![0.0f64; n];
    for (&(node, comp), &value) in loads.iter() {
        let pos = model.node_pos(node)?;
        if comp >= model.ndf {
            return Err(FemError::Dimension(format!(
                "load component {comp} exceeds ndf {}",
                model.ndf
            )));
        }
        let d = model.dof_index(pos, comp);
        if sys_of_dof[d] == usize::MAX {
            return Err(FemError::Invalid(format!(
                "荷载施加在无效自由度上（节点 {node} 分量 {comp}）：\
                 该自由度被端部释放或无任何单元使用"
            )));
        }
        f_applied[d] += value;
    }

    // ---- 2. 装配全局刚度、等效节点荷载、自重与集中质量
    let mut asm = CooAssembler::new(ns);
    let u_zero = vec![0.0f64; n];
    let mut mass = vec![0.0f64; n];

    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &u_zero,
            dof_index: &dof_index,
        };
        let (k_global, _) = element.tangent(&ctx)?;
        let nl = dof_index.len();
        if k_global.len() != nl * nl {
            return Err(FemError::Dimension(format!(
                "element {} returned {} stiffness entries, expected {}",
                element.id(),
                k_global.len(),
                nl * nl
            )));
        }
        for a in 0..nl {
            for b in 0..nl {
                let sa = sys_of_dof[dof_index[a]];
                let sb = sys_of_dof[dof_index[b]];
                if sa == usize::MAX || sb == usize::MAX {
                    continue;
                }
                asm.add(sa, sb, k_global[a * nl + b]);
            }
        }
        // 分布荷载 → 等效节点荷载（离散化手段，不参与反力平衡）
        let f_eq = element.equivalent_nodal_loads(&ctx)?;
        for a in 0..nl {
            f_equiv[dof_index[a]] += f_eq[a];
        }
        // 自重（真实外力）
        if gravity != 0.0 {
            let sw = element.self_weight(&ctx, gravity)?;
            for a in 0..nl {
                f_applied[dof_index[a]] += sw[a];
            }
        }
        // 集中质量
        let m = element.lumped_mass(&ctx)?;
        for a in 0..nl {
            mass[dof_index[a]] += m[a];
        }
    }

    // ---- 3. 约束自由度集合
    let mut fixed = vec![false; n];
    let mut n_fixed = 0usize;
    for pos in 0..model.n_nodes() {
        for c in 0..model.ndf {
            if model.is_fixed(pos, c) {
                let d = model.dof_index(pos, c);
                if sys_of_dof[d] == usize::MAX {
                    return Err(FemError::Invalid(format!(
                        "节点 {} 的自由度 {} 被约束，但该自由度已被端部释放或无人使用",
                        model.node(pos).id, c
                    )));
                }
                fixed[d] = true;
                n_fixed += 1;
            }
        }
    }
    if n_fixed == 0 {
        return Err(FemError::SingularMatrix(
            "model has no constraints: the stiffness matrix is singular".into(),
        ));
    }
    if n_fixed == ns {
        return Err(FemError::SingularMatrix(
            "all degrees of freedom are constrained: no free dof to solve".into(),
        ));
    }

    // ---- 4. 施加约束：剔除含约束自由度的行/列，约束自由度改为单位行
    let mut constrained = CooAssembler::new(ns);
    for &(i, j, v) in asm.entries.iter() {
        let gi = sys_to_dof[i];
        let gj = sys_to_dof[j];
        if fixed[gi] || fixed[gj] {
            continue;
        }
        constrained.add(i, j, v);
    }
    for (si, &gi) in sys_to_dof.iter().enumerate() {
        if fixed[gi] {
            constrained.add(si, si, 1.0);
        }
    }

    // ---- 5. 求解
    let (col_ptr, row_idx, values) = constrained.to_csc();
    let mut solver = fem_linalg::SparseSolver::analyze(ns, &col_ptr, &row_idx)?;
    solver.factorize(&col_ptr, &row_idx, &values)?;
    let mut rhs = vec![0.0f64; ns];
    for (si, &gi) in sys_to_dof.iter().enumerate() {
        // ⚠️ 约束自由度的右端项必须清零：约束自由度在方程中已被替换为单位行，
        // 若保留原荷载，该自由度会得到 u = F（而不是 0）。
        // （自重或节点荷载直接落在固定节点上时会触发此错误。）
        rhs[si] = if fixed[gi] {
            0.0
        } else {
            f_applied[gi] + f_equiv[gi]
        };
    }
    solver.solve(&mut rhs)?;

    let mut solution = vec![0.0f64; n];
    for (si, &gi) in sys_to_dof.iter().enumerate() {
        solution[gi] = rhs[si];
    }

    // ---- 6. 反力：R = Σ f_int − F_applied（支座对结构的作用力）
    //
    // 节点平衡：F_applied + Σ(单元作用于节点的内力) + R = 0，
    // 而"单元作用于节点的内力" = −(K·u − f_equiv)，故 R = Σ f_int − F_applied。
    // 注意 f_equiv 不出现在此式中（它已被单元内力吸收）。
    let mut f_internal = vec![0.0f64; n];
    for element in &model.elements {
        let coords = model.element_coords(element.as_ref())?;
        let dof_index = model.element_dof_indices(element.as_ref())?;
        let ctx = ElemCtx {
            coords: &coords,
            u: &solution,
            dof_index: &dof_index,
        };
        let (_k, f_int) = element.tangent(&ctx)?;
        for (a, &d) in dof_index.iter().enumerate() {
            f_internal[d] += f_int[a];
        }
    }
    let mut reactions = vec![0.0f64; n];
    for d in 0..n {
        if fixed[d] {
            reactions[d] = f_internal[d] - f_applied[d];
        }
    }

    Ok(LinearResult {
        displacements: solution,
        reactions,
        mass,
        n_dofs: n,
        n_system_dofs: ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::frame2d::Frame2D;
    use crate::element::truss::Truss;

    /// 单杆受拉：解析解 u = F·L/(E·A)
    #[test]
    fn single_bar_axial_extension_matches_analytic() {
        let mut model = Model::new(1);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        model.fix(1, &[0]).unwrap();

        let mut loads = Loads::new();
        loads.insert((2, 0), 1000.0);

        let r = solve_linear(&model, &loads).unwrap();
        let expected = 1000.0 * 5.0 / (200e9 * 0.01);
        assert!(
            (r.displacements[1] - expected).abs() / expected < 1e-10,
            "u = {}, expected {expected}",
            r.displacements[1]
        );
        // 约束反力与外荷载平衡
        assert!((r.reactions[0] + 1000.0).abs() < 1e-6);
    }

    /// 两杆串联：总刚度为两根杆串联
    #[test]
    fn series_of_bars() {
        let mut model = Model::new(1);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        model.add_node(3, [10.0, 0.0, 0.0]).unwrap();
        let t = Truss::new(1, [1, 2], 200e9, 0.01, 1);
        let t2 = Truss::new(2, [2, 3], 200e9, 0.01, 1);
        model.add_element(Box::new(t)).unwrap();
        model.add_element(Box::new(t2)).unwrap();
        model.fix(1, &[0]).unwrap();

        let mut loads = Loads::new();
        loads.insert((3, 0), 1000.0);

        let r = solve_linear(&model, &loads).unwrap();
        let expected = 1000.0 * 10.0 / (200e9 * 0.01);
        assert!((r.displacements[2] - expected).abs() / expected < 1e-10);
        // 中间节点位移应为总位移的一半
        assert!((r.displacements[1] - expected / 2.0).abs() / expected < 1e-10);
    }

    /// 2D 静定桁架（三角形）：几何投影与整体平衡同时校验。
    #[test]
    fn determinate_2d_truss_triangle() {
        let (e, a) = (200e9, 0.01);
        let mut model = Model::new(2);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
        model.add_node(2, [4.0, 0.0, 0.0]).unwrap(); // B
        model.add_node(3, [0.0, 3.0, 0.0]).unwrap(); // C
        model
            .add_element(Box::new(Truss::new(1, [1, 2], e, a, 2)))
            .unwrap(); // AB
        model
            .add_element(Box::new(Truss::new(2, [2, 3], e, a, 2)))
            .unwrap(); // BC
        model
            .add_element(Box::new(Truss::new(3, [3, 1], e, a, 2)))
            .unwrap(); // CA
        model.fix(1, &[0, 1]).unwrap(); // A 铰支
        model.fix(2, &[1]).unwrap(); // B 竖向滚支

        let mut loads = Loads::new();
        loads.insert((3, 1), -1000.0); // C 点竖向荷载

        let r = solve_linear(&model, &loads).unwrap();

        let expected_cy = -1000.0 * 3.0 / (e * a);
        assert!((r.displacements[5] - expected_cy).abs() / expected_cy.abs() < 1e-10);
        // BC 杆轴力为 0 → C 点沿垂直于 BC 的方向运动：u_Cx = (0.6/0.8)·u_Cy
        let expected_cx = 0.75 * r.displacements[5];
        assert!(
            (r.displacements[4] - expected_cx).abs() / expected_cx.abs() < 1e-10,
            "u_Cx = {}, expected {expected_cx}",
            r.displacements[4]
        );
        // AB 杆轴力为 0 → B 点水平位移为 0
        assert!(r.displacements[2].abs() < 1e-14, "u_Bx = {}", r.displacements[2]);

        // 整体平衡：支座反力之和与外荷载平衡（反力 = 支座对结构的作用力）
        let sum_ry = r.reactions[1] + r.reactions[3];
        assert!((sum_ry - 1000.0).abs() < 1e-6, "ΣRy = {sum_ry}");
        let sum_rx = r.reactions[0] + r.reactions[2] + r.reactions[4];
        assert!(sum_rx.abs() < 1e-6, "ΣRx = {sum_rx}");
    }

    /// 无约束 → 明确报错而不是产生 NaN
    #[test]
    fn missing_constraint_is_reported() {
        let mut model = Model::new(1);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        let err = solve_linear(&model, &Loads::new()).unwrap_err();
        assert_eq!(err.code(), "MATRIX_SINGULAR");
    }

    /// 自重：总反力应等于总重量
    #[test]
    fn self_weight_balances_total_weight() {
        let (e, a, rho) = (200e9, 0.01, 7850.0);
        let mut model = Model::new(2);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [0.0, 5.0, 0.0]).unwrap();
        model
            .add_element(Box::new(
                Truss::new(1, [1, 2], e, a, 2).with_density(rho),
            ))
            .unwrap();
        model.fix(1, &[0, 1]).unwrap();
        // 竖向杆在水平方向无刚度 → 顶端也需约束水平位移
        model.fix(2, &[0]).unwrap();

        let g = 9.81;
        let r = solve_linear_with(&model, &Loads::new(), g).unwrap();
        let total_weight = rho * a * 5.0 * g;
        let sum_ry = r.reactions[1] + r.reactions[3];
        assert!(
            (sum_ry - total_weight).abs() / total_weight < 1e-10,
            "ΣRy = {sum_ry}, total weight = {total_weight}"
        );
        // 集中质量：总质量 = ρAL
        let total_mass = r.mass[0] + r.mass[2];
        assert!((total_mass - rho * a * 5.0).abs() / (rho * a * 5.0) < 1e-12);
    }

    /// 端部释放：铰接端节点的转角自由度应被标记为 Released（不进入方程组）
    #[test]
    fn released_dof_is_detected() {
        let mut model = Model::new(3);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        model
            .add_element(Box::new(
                Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3).with_releases(
                    crate::element::frame2d::Releases2D::hinge(),
                    crate::element::frame2d::Releases2D::hinge(),
                ),
            ))
            .unwrap();
        let states = model.dof_states().unwrap();
        // 两个节点的转角自由度（comp 2）都被释放
        assert_eq!(states[0][2], crate::model::DofState::Released);
        assert_eq!(states[1][2], crate::model::DofState::Released);
        // 平动自由度正常
        assert_eq!(states[0][0], crate::model::DofState::Active);
        assert_eq!(states[1][1], crate::model::DofState::Active);
    }

    /// 混合释放（同一节点一部分单元释放、一部分未释放）应报建模错误
    #[test]
    fn mixed_release_is_rejected() {
        let mut model = Model::new(3);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        model.add_node(3, [10.0, 0.0, 0.0]).unwrap();
        // 单元 1：节点 2 固结；单元 2：节点 2 铰接 → 冲突
        model
            .add_element(Box::new(Frame2D::new(
                1,
                [1, 2],
                200e9,
                0.01,
                1e-3,
            )))
            .unwrap();
        model
            .add_element(Box::new(
                Frame2D::new(2, [2, 3], 200e9, 0.01, 1e-3).with_releases(
                    crate::element::frame2d::Releases2D::hinge(),
                    crate::element::frame2d::Releases2D::fixed(),
                ),
            ))
            .unwrap();
        model.fix(1, &[0, 1, 2]).unwrap();

        let err = solve_linear(&model, &Loads::new()).unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL");
    }
}
