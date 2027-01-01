//! 弧长法**按路径点**恢复：`ArcLengthResult.step_states` 与
//! `recover_arc_length_point` 必须与 `path[k]` 逐字段一致（含初始点、极限点
//! 前后、带弹簧的路径与失败/未收敛路径）。

mod common;

use common::{arch_critical, build_arch};
use fem_core::analysis::Loads;
use fem_core::arclength::{
    recover_arc_length_point, solve_arc_length, ArcLengthOptions, ArcLengthResult,
};
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::material::Plastic1D;
use fem_core::model::Model;

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}（绝对差 {:.3e}）",
        (actual - expected).abs()
    );
}

/// 用初始模型恢复全部已收敛路径点，并与 `ArcLengthResult.path` 逐字段对拍。
fn assert_all_points_recoverable(model: &Model, loads: &Loads, r: &ArcLengthResult) {
    assert_eq!(
        r.step_states.len(),
        r.path.len(),
        "每个路径点（含初始点）都应有一份最小状态快照"
    );
    for (k, point) in r.path.iter().enumerate() {
        let recovered = recover_arc_length_point(model, loads, r, k)
            .unwrap_or_else(|e| panic!("恢复第 {k} 个路径点失败：{e}"));
        assert_close(
            recovered.load_factor,
            point.load_factor,
            1e-14,
            &format!("点 {k} 载荷因子"),
        );
        for (d, (a, b)) in recovered
            .displacements
            .iter()
            .zip(point.displacements.iter())
            .enumerate()
        {
            assert_close(*a, *b, 1e-12, &format!("点 {k} 位移[{d}]"));
        }
        for (d, (a, b)) in recovered
            .reactions
            .iter()
            .zip(point.reactions.iter())
            .enumerate()
        {
            assert_close(*a, *b, 1e-9, &format!("点 {k} 反力[{d}]"));
        }
        for (d, (a, b)) in recovered
            .spring_forces
            .iter()
            .zip(point.spring_forces.iter())
            .enumerate()
        {
            assert_close(*a, *b, 1e-9, &format!("点 {k} 弹簧力[{d}]"));
        }
        assert_eq!(
            recovered.element_forces.len(),
            point.element_forces.len(),
            "点 {k} 端力条目数"
        );
        for (ef, expected) in recovered
            .element_forces
            .iter()
            .zip(point.element_forces.iter())
        {
            assert_eq!(ef.element_id, expected.element_id, "点 {k} 单元编号");
            assert_eq!(ef.local.len(), expected.local.len(), "点 {k} 端力长度");
            for (i, (a, b)) in ef.local.iter().zip(expected.local.iter()).enumerate() {
                assert_close(
                    *a,
                    *b,
                    1e-8,
                    &format!("点 {k} 单元 {} 端力[{i}]", ef.element_id),
                );
            }
        }
    }
}

#[test]
fn arc_length_point_recovery_matches_all_path_points_with_spring_and_limit_point() {
    let (p_cr, _) = arch_critical();
    let k_spring = 1.0e5;
    let mut m = build_arch(false).model;
    let apex = 3u32;
    let apex_dof = {
        let pos = m.node_pos(apex).unwrap();
        m.dof_index(pos, 1)
    };
    m.add_spring(apex, 1, k_spring).unwrap();
    let mut loads = Loads::new();
    loads.insert((apex, 1), -p_cr);

    let r = solve_arc_length(
        &m,
        &loads,
        &ArcLengthOptions {
            max_steps: 60,
            max_iter: 50,
            psi: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "带弹簧弧长：steps={} points={} limit={:?} converged={} failure={:?}",
        r.steps,
        r.path.len(),
        r.limit_points,
        r.converged,
        r.failure
    );
    assert!(r.converged, "测试路径应走完：{:?}", r.failure);
    assert!(!r.limit_points.is_empty(), "应至少识别一个载荷极限点");
    let lp = r.limit_points[0];
    assert!(lp > 0, "极限点之前应有路径点");
    assert!(lp + 1 < r.path.len(), "极限点之后应有路径点");

    // 初始点（λ = 0）与带弹簧的极限点后路径都必须可恢复。
    assert_eq!(r.path[0].load_factor, 0.0);
    assert_close(
        r.path[lp + 1].spring_forces[apex_dof],
        k_spring * r.path[lp + 1].displacements[apex_dof],
        1e-12,
        "极限点后弹簧力 = k·u",
    );
    assert!(
        r.path.iter().any(|p| p.spring_forces[apex_dof].abs() > 0.0),
        "测试应覆盖非零弹簧力"
    );

    assert_all_points_recoverable(&m, &loads, &r);
    let last = r.path.last().unwrap();
    let recovered = recover_arc_length_point(&m, &loads, &r, r.path.len() - 1).unwrap();
    assert!(
        recovered.reactions.iter().any(|v| v.abs() > 0.0),
        "末态应覆盖非零反力"
    );
    assert!(
        recovered
            .element_forces
            .iter()
            .any(|ef| ef.local.iter().any(|v| v.abs() > 0.0)),
        "末态应覆盖非零单元端力"
    );
    assert_close(recovered.load_factor, last.load_factor, 0.0, "末态载荷因子");

    // 越界点号应显式报错，而不是返回未收敛/不存在的点。
    let err = recover_arc_length_point(&m, &loads, &r, r.path.len()).unwrap_err();
    assert!(format!("{err}").contains("越界"), "{err}");
}

#[test]
fn arc_length_failed_path_recovers_only_converged_points() {
    let (p_cr, _) = arch_critical();
    let m = build_arch(false).model;
    let mut loads = Loads::new();
    loads.insert((3, 1), -p_cr);

    // 每步只允许 1 次 Newton 迭代且首步很小：前几步预测足够准、残差一次
    // 修正即降到容差内；自适应放大弧长后残差不再一次归零，连续折半到最小
    // 半径仍不收敛 ⇒ 提前结束（converged = false），path 只保留已经收敛的点。
    let r = solve_arc_length(
        &m,
        &loads,
        &ArcLengthOptions {
            max_steps: 120,
            max_iter: 1,
            psi: 0.01,
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "失败路径：steps={} points={} converged={} failure={:?}",
        r.steps,
        r.path.len(),
        r.converged,
        r.failure
    );
    assert!(!r.converged, "max_iter=1 应在若干步后失败");
    assert!(r.failure.is_some(), "失败时应有可操作原因");
    assert!(r.steps > 0, "测试应覆盖部分成功的路径再失败");
    assert!(r.steps < 120, "失败应提前结束，而不是走满 max_steps");
    assert_eq!(r.path.len(), r.steps + 1, "path = 初始点 + 已收敛步");
    assert_eq!(
        r.step_states.len(),
        r.path.len(),
        "失败路径也只保存已收敛点的状态"
    );
    // 失败路径里的每个点都是已收敛点，全部可恢复；未收敛尝试不产生点。
    assert_all_points_recoverable(&m, &loads, &r);
    let err = recover_arc_length_point(&m, &loads, &r, r.steps + 1).unwrap_err();
    assert!(format!("{err}").contains("越界"), "{err}");
}

#[test]
fn arc_length_point_recovery_carries_stateful_element_history() {
    // 轴向塑性桁架：路径跨过屈服，`step_states` 必须逐点保存历史变量，
    // 恢复后的端力/反力与 `path` 一致（而不是把当前/最终状态套到每个点）。
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussPlastic::new(
        1,
        [1, 2],
        0.01,
        Box::new(Plastic1D::new(200e9, 235e6, 2e9)),
        1,
    )))
    .unwrap();
    m.fix(1, &[0]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), 5.0e6);
    let r = solve_arc_length(
        &m,
        &loads,
        &ArcLengthOptions {
            max_steps: 8,
            max_iter: 50,
            psi: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "塑性桁架弧长：steps={} converged={} failure={:?} λ={:.4}",
        r.steps,
        r.converged,
        r.failure,
        r.path.last().unwrap().load_factor
    );
    assert!(r.converged, "{:?}", r.failure);
    assert!(
        r.step_states.iter().skip(1).any(|s| !s.is_empty()),
        "屈服后的路径点应保存非空内变量快照"
    );
    assert!(
        r.path
            .iter()
            .any(|p| p.element_forces[0].local[0].abs() > 0.0),
        "路径应产生非零端力"
    );
    assert_all_points_recoverable(&m, &loads, &r);
}
