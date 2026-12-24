//! T4：`prepareStatic` / `solveStaticFactored`（一次分解、逐工况求解）验收。
//!
//! 原生测试走 `prepare_static` + 内核 `solve_case`（`Float64Array` 不能在
//! native 构造）；wasm32 测试另外验证 JS 方法 `solveStaticFactored` 的完整
//! 结果表与错误码。
//!
//! 覆盖：
//! * 旧 `solveLinear` 路径与批量路径结果**逐位一致**（位移/反力/质量/端力等）；
//! * 清荷载 / 换荷载 / 换自重后复用同一分解，因子数不增长；
//! * 准备后结构（固定集合等）变化 → `INVALID_MODEL`，重新准备后可用；
//! * MPC / 悬链线索 → `NOT_IMPLEMENTED`；
//! * 未准备 / 准备失败后调用 → `INVALID_MODEL`；
//! * 壳压 / `clearElementLoad` 等逐工况荷载变化。

use crate::*;
use fem_core::analysis::{
    assemble_and_factor_for_cases, solve_linear_with, FactorSolver, LinearCase, LinearResult,
};
use fem_core::FemError;

fn float_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 内核 `LinearResult` 全字段逐位对拍。
fn assert_same_linear(a: &LinearResult, b: &LinearResult, ctx: &str) {
    assert_eq!(
        float_bits(&a.displacements),
        float_bits(&b.displacements),
        "{ctx}: displacements"
    );
    assert_eq!(
        float_bits(&a.reactions),
        float_bits(&b.reactions),
        "{ctx}: reactions"
    );
    assert_eq!(
        float_bits(&a.spring_forces),
        float_bits(&b.spring_forces),
        "{ctx}: springForces"
    );
    assert_eq!(
        float_bits(&a.mpc_forces),
        float_bits(&b.mpc_forces),
        "{ctx}: mpcForces"
    );
    assert_eq!(float_bits(&a.mass), float_bits(&b.mass), "{ctx}: mass");
    assert_eq!(
        a.element_forces.len(),
        b.element_forces.len(),
        "{ctx}: elementForces len"
    );
    for (i, (x, y)) in a
        .element_forces
        .iter()
        .zip(b.element_forces.iter())
        .enumerate()
    {
        assert_eq!(x.element_id, y.element_id, "{ctx}: elementForces[{i}] id");
        assert_eq!(
            float_bits(&x.local),
            float_bits(&y.local),
            "{ctx}: elementForces[{i}] local"
        );
    }
    assert_eq!(
        a.element_end_displacements.len(),
        b.element_end_displacements.len(),
        "{ctx}: elementEndDisplacements len"
    );
    for (i, (x, y)) in a
        .element_end_displacements
        .iter()
        .zip(b.element_end_displacements.iter())
        .enumerate()
    {
        assert_eq!(
            float_bits(&x.local),
            float_bits(&y.local),
            "{ctx}: elementEndDisplacements[{i}]"
        );
    }
    assert_eq!(
        a.auto_constrained, b.auto_constrained,
        "{ctx}: autoConstrained"
    );
    assert_eq!(
        a.auto_local_axes.len(),
        b.auto_local_axes.len(),
        "{ctx}: autoLocalAxes len"
    );
    for (i, (x, y)) in a
        .auto_local_axes
        .iter()
        .zip(b.auto_local_axes.iter())
        .enumerate()
    {
        assert_eq!(x.node, y.node, "{ctx}: autoLocalAxes[{i}] node");
        for (r, (xr, yr)) in x.axes.iter().zip(y.axes.iter()).enumerate() {
            assert_eq!(
                float_bits(xr),
                float_bits(yr),
                "{ctx}: autoLocalAxes[{i}] row {r}"
            );
        }
    }
    assert_eq!(a.n_dofs, b.n_dofs, "{ctx}: nDofs");
    assert_eq!(a.n_system_dofs, b.n_system_dofs, "{ctx}: nSystemDofs");
}

fn legacy_solve(m: &FemModel, gravity: f64) -> LinearResult {
    solve_linear_with(&m.inner, &m.loads, gravity).unwrap()
}

fn factored_solve_raw(m: &FemModel, gravity: f64) -> fem_core::Result<LinearResult> {
    m.prepared_static
        .as_ref()
        .expect("应已完成 prepareStatic")
        .solve_case(
            &m.inner,
            &LinearCase {
                loads: &m.loads,
                gravity,
                gravity_elements: None,
            },
        )
}

fn factored_solve(m: &FemModel, gravity: f64) -> LinearResult {
    factored_solve_raw(m, gravity).unwrap()
}

/// 3D 悬臂梁：节点 1 固定，节点 2 自由；带密度供自重工况。
fn cantilever_frame() -> FemModel {
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 3.0, 0.0, 0.0).unwrap();
    m.add_frame3d(
        1,
        1,
        2,
        210e9,
        0.01,
        1e-4,
        2e-4,
        1e-4,
        false,
        false,
        None,
        None,
        Some(7850.0),
        Some(0.3),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

/// 含 MPC 的 3D 框架模型（节点 3 的 x 自由度从属于节点 2）。
fn mpc_frame() -> FemModel {
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 1.0, 0.0, 0.0).unwrap();
    m.add_node(3, 1.0, 0.0, 0.0).unwrap();
    m.add_frame3d(
        1,
        1,
        2,
        210e9,
        0.01,
        1e-4,
        2e-4,
        1e-4,
        false,
        false,
        None,
        None,
        None,
        Some(0.3),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_mpc(3, 0, &[2], &[0], &[1.0], 0.0).unwrap();
    m
}

/// 含悬链线索的 2D 模型。
fn catenary_model() -> FemModel {
    let mut c = FemModel::new(2);
    c.add_node(1, 0.0, 0.0, 0.0).unwrap();
    c.add_node(2, 10.0, 0.0, 0.0).unwrap();
    c.fix_node(1, &[0, 1]).unwrap();
    c.fix_node(2, &[0, 1]).unwrap();
    c.add_catenary_cable(1, 1, 2, 2.0e11, 1.0e-3, 10.0, None, None, None, None)
        .unwrap();
    c
}

#[test]
fn prepared_static_matches_legacy_and_reuses_factor_across_load_cases() {
    let mut m = cantilever_frame();
    m.add_load(2, 1, -1000.0).unwrap();
    m.add_load(2, 2, 500.0).unwrap();

    let legacy_a = legacy_solve(&m, 0.0);
    m.prepare_static().unwrap();
    {
        let fs = m
            .prepared_static
            .as_ref()
            .expect("prepareStatic stored factor");
        assert_eq!(fs.n_factorizations(), 1, "准备阶段应恰好分解一次");
        assert_eq!(fs.n_solves(), 0);
    }
    let prepared_a = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_a, &prepared_a, "工况 A 旧路径 vs 复用分解");
    {
        let fs = m.prepared_static.as_ref().unwrap();
        assert_eq!(fs.n_factorizations(), 1, "逐工况求解不得重新分解");
        assert_eq!(fs.n_solves(), 1);
    }

    // 逐工况清荷载 + 改节点荷载 + 改框架分布荷载；分解必须保留。
    m.clear_loads().unwrap();
    m.add_load(2, 1, -2500.0).unwrap();
    m.set_frame_load(1, "y", -100.0, -200.0).unwrap();
    let legacy_b = legacy_solve(&m, 0.0);
    let prepared_b = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_b, &prepared_b, "工况 B 旧路径 vs 复用分解");
    {
        let fs = m.prepared_static.as_ref().unwrap();
        assert_eq!(fs.n_factorizations(), 1, "换荷载后仍应复用同一分解");
        assert_eq!(fs.n_solves(), 2);
    }
    // 两个工况确实不同（防止"复用旧结果"假通过）。
    assert_ne!(
        float_bits(&prepared_a.displacements),
        float_bits(&prepared_b.displacements),
        "不同荷载工况的位移不应相同"
    );

    // 单单元清荷载后施加不同节点荷载，再对拍。
    m.clear_element_load(1).unwrap();
    m.set_load(2, 1, -750.0).unwrap();
    m.set_load(2, 2, 0.0).unwrap();
    let legacy_c = legacy_solve(&m, 0.0);
    let prepared_c = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_c, &prepared_c, "工况 C clearElementLoad 后");
    assert_eq!(m.prepared_static.as_ref().unwrap().n_factorizations(), 1);
}

#[test]
fn prepared_static_gravity_cases_match_legacy_and_reuse_factor() {
    let mut m = cantilever_frame();
    m.add_load(2, 1, -500.0).unwrap();
    m.prepare_static().unwrap();

    let mut displacements = Vec::new();
    for (i, gravity) in [0.0f64, 9.81, 3.71].into_iter().enumerate() {
        let legacy = legacy_solve(&m, gravity);
        let prepared = factored_solve(&m, gravity);
        assert_same_linear(&legacy, &prepared, &format!("自重工况 {i} g={gravity}"));
        displacements.push(prepared.displacements);
    }
    let fs = m.prepared_static.as_ref().unwrap();
    assert_eq!(fs.n_factorizations(), 1, "三个自重工况只分解一次");
    assert_eq!(fs.n_solves(), 3);
    assert_ne!(
        float_bits(&displacements[0]),
        float_bits(&displacements[1]),
        "自重应改变位移"
    );
    assert_ne!(
        float_bits(&displacements[1]),
        float_bits(&displacements[2]),
        "不同重力加速度应给出不同结果"
    );
}

#[test]
fn prepared_static_rejects_stale_structure_and_allows_re_prepare() {
    let mut m = cantilever_frame();
    m.add_load(2, 1, -1000.0).unwrap();
    m.prepare_static().unwrap();
    let before = factored_solve(&m, 0.0);

    // 新增支座（固定集合变化）：旧分解必须显式拒绝，不得静默复用旧 K。
    // 固定竖向自由度（原本自由且有荷载作用），结果必然变化。
    m.fix_node(2, &[1]).unwrap();
    let err = m
        .prepared_static
        .as_ref()
        .unwrap()
        .solve_case(
            &m.inner,
            &LinearCase {
                loads: &m.loads,
                gravity: 0.0,
                gravity_elements: None,
            },
        )
        .expect_err("结构变化后复用必须被拒绝");
    assert!(
        matches!(err, FemError::Invalid(_)),
        "结构变化应报 INVALID_MODEL（FemError::Invalid）：{err:?}"
    );
    // 旧路径仍然能算（它每次重新装配/分解），说明模型本身可解。
    let legacy = legacy_solve(&m, 0.0);
    assert_ne!(
        float_bits(&before.displacements),
        float_bits(&legacy.displacements),
        "新增支座后结果应变化"
    );

    // 重新准备后恢复复用，且与旧路径逐位一致。
    m.prepare_static().unwrap();
    assert_eq!(
        m.prepared_static.as_ref().unwrap().n_factorizations(),
        1,
        "重新准备产生新分解"
    );
    let after = factored_solve(&m, 0.0);
    assert_same_linear(&legacy, &after, "重新准备后");
    assert_eq!(m.prepared_static.as_ref().unwrap().n_factorizations(), 1);
}

#[test]
fn prepared_static_rejects_mpc_and_catenary() {
    let m = mpc_frame();
    let err = assemble_and_factor_for_cases(&m.inner, FactorSolver::Direct)
        .expect_err("MPC 不能被批量分解");
    assert!(
        matches!(
            err,
            FemError::NotImplemented(_) | FemError::NotImplementedOwned(_)
        ),
        "MPC 批量准备应报 NOT_IMPLEMENTED：{err:?}"
    );

    let c = catenary_model();
    let err = assemble_and_factor_for_cases(&c.inner, FactorSolver::Direct)
        .expect_err("悬链线索不能被批量分解");
    assert!(
        matches!(
            err,
            FemError::NotImplemented(_) | FemError::NotImplementedOwned(_)
        ),
        "悬链线索批量准备应报 NOT_IMPLEMENTED：{err:?}"
    );
}

#[test]
fn prepared_static_supports_shell_pressure_changes_and_clear_element_load() {
    // 4 节点壳：左边缘（1/4）固定，右边缘自由；面压逐工况换。
    let mut m = FemModel::new(6);
    for (i, (x, y)) in [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
        .into_iter()
        .enumerate()
    {
        m.add_node(i as u32 + 1, x, y, 0.0).unwrap();
    }
    m.add_shell4(1, &[1, 2, 3, 4], 30e9, 0.2, 0.2, 0.0, Some(-1000.0))
        .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();

    m.prepare_static().unwrap();
    let legacy_a = legacy_solve(&m, 0.0);
    let prepared_a = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_a, &prepared_a, "壳压工况 A");

    // clearLoads 清掉压力，再用 setElementPressure 换值。
    m.clear_loads().unwrap();
    m.set_element_pressure(1, -2500.0).unwrap();
    let legacy_b = legacy_solve(&m, 0.0);
    let prepared_b = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_b, &prepared_b, "壳压工况 B");
    assert_ne!(
        float_bits(&prepared_a.reactions),
        float_bits(&prepared_b.reactions),
        "壳压变化应改变反力"
    );

    // clearElementLoad 清掉壳压后加节点荷载。
    m.clear_element_load(1).unwrap();
    m.add_load(2, 2, -500.0).unwrap();
    m.add_load(3, 2, -500.0).unwrap();
    let legacy_c = legacy_solve(&m, 0.0);
    let prepared_c = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_c, &prepared_c, "壳压工况 C");
    assert_eq!(
        m.prepared_static.as_ref().unwrap().n_factorizations(),
        1,
        "壳压/节点荷载逐工况变化不重新分解"
    );
}

#[test]
fn prepared_static_cable_eps0_change_requires_re_prepare() {
    // Cable.eps0 参与刚度签名：clearLoads / setElementInitialStrain 会改刚度。
    // 旧分解必须显式失败，重新 prepareStatic 后恢复（WASM 不自动清缓存）。
    let mut m = FemModel::new(2);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 2.0, 0.0, 0.0).unwrap();
    m.add_cable(1, 1, 2, 200e9, 0.01, Some(-0.001), None)
        .unwrap();
    m.fix_node(1, &[0, 1]).unwrap();
    m.fix_node(2, &[1]).unwrap();
    m.add_load(2, 0, 1000.0).unwrap();

    m.prepare_static().unwrap();
    let legacy = legacy_solve(&m, 0.0);
    let prepared = factored_solve(&m, 0.0);
    assert_same_linear(&legacy, &prepared, "Cable eps0=-0.001 准备后");

    // clearLoads 把 eps0 清零（同时清节点荷载），恢复节点荷载。
    m.clear_loads().unwrap();
    m.add_load(2, 0, 1000.0).unwrap();
    let err = factored_solve_raw(&m, 0.0).expect_err("Cable.eps0 被清后旧分解必须失效");
    assert!(
        matches!(err, FemError::Invalid(_)),
        "应报 INVALID_MODEL：{err:?}"
    );
    // 重新 prepareStatic 后与旧路径逐位一致。
    m.prepare_static().unwrap();
    let legacy_after_clear = legacy_solve(&m, 0.0);
    let prepared_after_clear = factored_solve(&m, 0.0);
    assert_same_linear(
        &legacy_after_clear,
        &prepared_after_clear,
        "Cable clearLoads 后重新准备",
    );

    // setElementInitialStrain 改 Cable.eps0：同样需要重新准备。
    m.set_element_initial_strain(1, -0.002).unwrap();
    let err = factored_solve_raw(&m, 0.0).expect_err("Cable.eps0 被改后旧分解必须失效");
    assert!(
        matches!(err, FemError::Invalid(_)),
        "应报 INVALID_MODEL：{err:?}"
    );
    m.prepare_static().unwrap();
    let legacy_after_strain = legacy_solve(&m, 0.0);
    let prepared_after_strain = factored_solve(&m, 0.0);
    assert_same_linear(
        &legacy_after_strain,
        &prepared_after_strain,
        "Cable setElementInitialStrain 后重新准备",
    );
}

#[test]
fn prepared_static_allows_prescribed_value_changes_but_not_fixed_set_changes() {
    let mut m = cantilever_frame();
    m.add_load(2, 1, -1000.0).unwrap();
    m.set_constraint(2, 1, 0.01).unwrap();
    m.prepare_static().unwrap();

    let legacy_a = legacy_solve(&m, 0.0);
    let prepared_a = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_a, &prepared_a, "指定位移值 0.01");

    // 只改指定位移的数值（固定集合不变）→ 继续复用。
    m.set_constraint(2, 1, 0.02).unwrap();
    let legacy_b = legacy_solve(&m, 0.0);
    let prepared_b = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_b, &prepared_b, "指定位移值改为 0.02");
    assert_eq!(
        m.prepared_static.as_ref().unwrap().n_factorizations(),
        1,
        "只改指定位移数值不重新分解"
    );

    // 新增约束（固定集合变化）→ 旧分解失效，重新准备后恢复。
    m.set_constraint(2, 0, 0.0).unwrap();
    let err = factored_solve_raw(&m, 0.0).expect_err("新增约束后旧分解必须失效");
    assert!(
        matches!(err, FemError::Invalid(_)),
        "应报 INVALID_MODEL：{err:?}"
    );
    m.prepare_static().unwrap();
    let legacy_c = legacy_solve(&m, 0.0);
    let prepared_c = factored_solve(&m, 0.0);
    assert_same_linear(&legacy_c, &prepared_c, "新增约束后重新准备");
}

// ===========================================================================
// wasm32：JS 方法本身（`solveStaticFactored` 返回 `StaticResult` 的完整字段）
// ===========================================================================

#[cfg(target_arch = "wasm32")]
mod wasm_js {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    fn static_bits_compare(a: &StaticResult, b: &StaticResult, ctx: &str) {
        assert_eq!(
            float_bits(&a.displacements().to_vec()),
            float_bits(&b.displacements().to_vec()),
            "{ctx}: displacements"
        );
        assert_eq!(
            float_bits(&a.reactions().to_vec()),
            float_bits(&b.reactions().to_vec()),
            "{ctx}: reactions"
        );
        assert_eq!(
            float_bits(&a.spring_forces().to_vec()),
            float_bits(&b.spring_forces().to_vec()),
            "{ctx}: springForces"
        );
        assert_eq!(
            float_bits(&a.mpc_forces().to_vec()),
            float_bits(&b.mpc_forces().to_vec()),
            "{ctx}: mpcForces"
        );
        assert_eq!(
            float_bits(&a.mass().to_vec()),
            float_bits(&b.mass().to_vec()),
            "{ctx}: mass"
        );
        assert_eq!(
            float_bits(&a.element_forces().to_vec()),
            float_bits(&b.element_forces().to_vec()),
            "{ctx}: elementForces"
        );
        assert_eq!(
            a.element_force_offsets().to_vec(),
            b.element_force_offsets().to_vec(),
            "{ctx}: elementForceOffsets"
        );
        assert_eq!(
            float_bits(&a.element_end_displacements().to_vec()),
            float_bits(&b.element_end_displacements().to_vec()),
            "{ctx}: elementEndDisplacements"
        );
        assert_eq!(
            a.element_end_displacement_offsets().to_vec(),
            b.element_end_displacement_offsets().to_vec(),
            "{ctx}: elementEndDisplacementOffsets"
        );
        assert_eq!(
            a.element_ids().to_vec(),
            b.element_ids().to_vec(),
            "{ctx}: elementIds"
        );
        assert_eq!(
            a.auto_constrained().to_vec(),
            b.auto_constrained().to_vec(),
            "{ctx}: autoConstrained"
        );
        assert_eq!(
            a.auto_local_axis_nodes().to_vec(),
            b.auto_local_axis_nodes().to_vec(),
            "{ctx}: autoLocalAxisNodes"
        );
        assert_eq!(
            float_bits(&a.auto_local_axes().to_vec()),
            float_bits(&b.auto_local_axes().to_vec()),
            "{ctx}: autoLocalAxes"
        );
        assert_eq!(a.n_dofs(), b.n_dofs(), "{ctx}: nDofs");
        assert_eq!(a.n_system_dofs(), b.n_system_dofs(), "{ctx}: nSystemDofs");
    }

    /// JS 面：旧 `solveStatic` 与 `prepareStatic` + `solveStaticFactored` 全字段
    /// 逐位一致；换荷载复用同一分解；结构变化报 `INVALID_MODEL` 并可重新准备。
    #[wasm_bindgen_test]
    fn solve_static_factored_js_surface_matches_legacy() {
        let mut m = cantilever_frame();
        m.add_load(2, 1, -1000.0).unwrap();

        let legacy_a = m.solve_static().unwrap();
        m.prepare_static().unwrap();
        let prepared_a = m.solve_static_factored(0.0).unwrap();
        static_bits_compare(&legacy_a, &prepared_a, "工况 A");

        m.clear_loads().unwrap();
        m.add_load(2, 1, -2500.0).unwrap();
        m.set_frame_load(1, "y", -100.0, -200.0).unwrap();
        let legacy_b = m.solve_static().unwrap();
        let prepared_b = m.solve_static_factored(0.0).unwrap();
        static_bits_compare(&legacy_b, &prepared_b, "工况 B");
        assert_eq!(m.prepared_static.as_ref().unwrap().n_factorizations(), 1);

        // 自重也应与旧路径逐位一致。
        let legacy_g = m.solve_static_with_gravity(9.81).unwrap();
        let prepared_g = m.solve_static_factored(9.81).unwrap();
        static_bits_compare(&legacy_g, &prepared_g, "自重工况");

        // 结构变化：复用必须被拒绝，重新准备后恢复。
        m.fix_node(2, &[0]).unwrap();
        let err = m
            .solve_static_factored(0.0)
            .err()
            .expect("结构变化后必须拒绝复用");
        assert!(
            format!("{err:?}").contains("INVALID_MODEL"),
            "结构变化应报 INVALID_MODEL：{err:?}"
        );
        m.prepare_static().unwrap();
        let legacy_c = m.solve_static().unwrap();
        let prepared_c = m.solve_static_factored(0.0).unwrap();
        static_bits_compare(&legacy_c, &prepared_c, "重新准备后");
    }

    #[wasm_bindgen_test]
    fn solve_static_factored_js_errors_before_prepare() {
        let mut m = cantilever_frame();
        m.add_load(2, 1, -1000.0).unwrap();
        let err = m.solve_static_factored(0.0).err().expect("未准备必须失败");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL") && msg.contains("prepareStatic"),
            "未准备应报 INVALID_MODEL 并提示 prepareStatic：{msg}"
        );
    }
    #[wasm_bindgen_test]
    fn prepare_static_js_rejects_mpc_catenary_and_drops_stale_factor() {
        let mut m = mpc_frame();
        let err = m.prepare_static().unwrap_err();
        assert!(
            format!("{err:?}").contains("NOT_IMPLEMENTED"),
            "MPC 应报 NOT_IMPLEMENTED：{err:?}"
        );
        assert!(m.prepared_static.is_none());

        let mut c = catenary_model();
        let err = c.prepare_static().unwrap_err();
        assert!(
            format!("{err:?}").contains("NOT_IMPLEMENTED"),
            "悬链线索应报 NOT_IMPLEMENTED：{err:?}"
        );
        assert!(c.prepared_static.is_none());

        // 已有因子 → 改成含 MPC → 重新准备失败 → 不得保留旧因子。
        let mut f = cantilever_frame();
        f.add_load(2, 1, -1000.0).unwrap();
        f.prepare_static().unwrap();
        f.add_node(3, 1.0, 0.0, 0.0).unwrap();
        f.add_mpc(3, 0, &[2], &[0], &[1.0], 0.0).unwrap();
        let err = f.prepare_static().unwrap_err();
        assert!(
            format!("{err:?}").contains("NOT_IMPLEMENTED"),
            "重新准备应报 NOT_IMPLEMENTED：{err:?}"
        );
        assert!(
            f.prepared_static.is_none(),
            "准备失败后必须丢弃旧因子，避免误用"
        );
        let err = f
            .solve_static_factored(0.0)
            .err()
            .expect("准备失败后不得复用旧分解");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL") && msg.contains("prepareStatic"),
            "准备失败后应要求重新 prepareStatic：{msg}"
        );
    }
}
