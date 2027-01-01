//! 逐步状态列与逐步恢复的 WASM 覆盖。
//!
//! * native 测试只走 `fem_core` 与 `crate::step_recovery` 的纯 Rust 入口
//!   （`Float64Array` 只能在 wasm32 构造）；
//! * wasm32 测试调用真实 JS 导出（`solveNonlinear` / `stepRecovery` 等），
//!   验证状态列布局、恢复结果与求解结果一致。

use crate::*;
use serde_json::{json, Value};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::JsCast;

/// 从 `stepState*` 列切出某一帧的独立状态 DTO（与 sidecar / JS 侧切法一致）。
fn state_frame(
    frame_offsets: &[u32],
    ids: &[u32],
    value_offsets: &[u32],
    values: &[f64],
    frame: usize,
) -> Value {
    let start = frame_offsets[frame] as usize;
    let end = frame_offsets[frame + 1] as usize;
    let mut frame_ids = Vec::new();
    let mut frame_offsets_out = vec![0u32];
    let mut frame_values = Vec::new();
    for entry in start..end {
        frame_ids.push(ids[entry]);
        let a = value_offsets[entry] as usize;
        let b = value_offsets[entry + 1] as usize;
        frame_values.extend_from_slice(&values[a..b]);
        frame_offsets_out.push(frame_values.len() as u32);
    }
    json!({
        "elementIds": frame_ids,
        "valueOffsets": frame_offsets_out,
        "values": frame_values,
    })
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what} 长度不一致");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        let scale = 1.0 + a.abs().max(b.abs());
        assert!(
            (a - b).abs() <= tol * scale,
            "{what}[{i}]: {a:.15e} vs {b:.15e}"
        );
    }
}

/// native：状态列打包布局与 sidecar 同构，且恢复入口与求解结果一致。
#[test]
fn native_step_state_columns_and_recovery_match_solver() {
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
    let my = 1.0e5;
    let p = 1.5 * my / 4.0;
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 0.0, 0.0, 4.0).unwrap();
    m.add_frame3d_plastic(
        1, 1, 2, 200e9, 0.012, 1.2e-4, 1.2e-4, 2e-4, 0.3, 1e12, my, 1e12, 1e12, 0.02,
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_load(2, 0, p).unwrap();
    let opts = NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 0.0,
        load_steps: 10,
        max_cutbacks: 8,
    };
    let r = solve_static_nonlinear(&m.inner, &m.loads, &opts).unwrap();
    let packed = crate::results::pack_step_states(&r.step_states);
    assert_eq!(packed.frame_offsets.len(), r.step_history.len() + 1);
    assert_eq!(packed.frame_offsets[0], 0);
    assert_eq!(
        *packed.frame_offsets.last().unwrap() as usize,
        packed.element_ids.len()
    );
    assert_eq!(packed.value_offsets.len(), packed.element_ids.len() + 1);
    assert_eq!(
        *packed.value_offsets.last().unwrap() as usize,
        packed.values.len()
    );
    assert!(packed.element_ids.contains(&1), "塑性铰单元应有状态");

    let last = r.step_history.len() - 1;
    let initial = state_frame(
        &packed.frame_offsets,
        &packed.element_ids,
        &packed.value_offsets,
        &packed.values,
        0,
    );
    let previous = state_frame(
        &packed.frame_offsets,
        &packed.element_ids,
        &packed.value_offsets,
        &packed.values,
        last,
    );
    let json = json!({
        "kind": "nonlinear-static",
        "displacements": r.step_history[last].displacements.clone(),
        "loadFactor": r.step_history[last].load_factor,
        "initialState": initial,
        "previousState": previous,
    });
    let opts = crate::step_recovery::parse_step_recovery_options(&json.to_string()).unwrap();
    let outcome = crate::step_recovery::recover_step(&m.inner, &m.loads, &m.patterns, None, &opts)
        .unwrap()
        .with_element_meta(&m.element_records);
    assert_eq!(outcome.kind, "nonlinear-static");
    assert_eq!(outcome.element_types, vec!["frame3d-plastic"]);
    assert_eq!(outcome.element_bases, vec!["local"]);
    assert!(outcome.velocities.is_none());
    assert_close_slice(&outcome.reactions, &r.reactions, 1e-9, "reactions");
    assert_close_slice(
        &outcome.spring_forces,
        &r.spring_forces,
        1e-9,
        "springForces",
    );
    for (actual, expected) in outcome.element_forces.iter().zip(r.element_forces.iter()) {
        assert_close_slice(&actual.local, &expected.local, 1e-9, "elementForces");
    }
    let recovered_load_factor = outcome
        .load_factor
        .expect("nonlinear-static 应返回 loadFactor");
    assert!(
        (recovered_load_factor - r.step_history[last].load_factor).abs() < 1e-12,
        "loadFactor: {recovered_load_factor} vs {}",
        r.step_history[last].load_factor
    );
}

/// native：线性时程恢复（含速度/时间/Rayleigh）与解析反力一致。
#[test]
fn native_transient_recovery_matches_analytic_support_reaction() {
    use fem_core::transient::{solve_transient, TransientOptions};
    let mut m = FemModel::new(1);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 5.0, 0.0, 0.0).unwrap();
    m.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
    m.fix_node(1, &[0]).unwrap();
    m.add_nodal_mass(2, 0, 1000.0).unwrap();
    m.add_pattern(2, 0, "const", 1000.0, 0.0, 0.0).unwrap();
    let r = solve_transient(
        &m.inner,
        &m.patterns,
        &TransientOptions {
            dt: 0.01,
            steps: 10,
            ..Default::default()
        },
    )
    .unwrap();
    let frame = r.time.len() - 1;
    let json = json!({
        "kind": "transient",
        "displacements": r.displacements[frame].clone(),
        "velocities": r.velocities[frame].clone(),
        "time": r.time[frame],
        "rayleighMass": 0.0,
        "rayleighStiffness": 0.0,
    });
    let opts = crate::step_recovery::parse_step_recovery_options(&json.to_string()).unwrap();
    let outcome =
        crate::step_recovery::recover_step(&m.inner, &m.loads, &m.patterns, None, &opts).unwrap();
    let stiffness = 200e9 * 0.01 / 5.0;
    let u2 = r.displacements[frame][1];
    assert!(
        (outcome.reactions[0] - (-stiffness * u2)).abs() <= 1e-9 * (1.0 + stiffness * u2.abs()),
        "固定端反力 {} 应等于杆端内力 {}",
        outcome.reactions[0],
        -stiffness * u2
    );
    assert_eq!(outcome.velocities.as_ref().unwrap(), &r.velocities[frame]);
    assert_eq!(outcome.time, Some(r.time[frame]));
}

/// native：选项解析与 sidecar 同规则（未知字段 / 缺失字段 / 状态校验）。
#[test]
fn native_step_recovery_option_validation() {
    let model = FemModel::new(1);
    let loads = fem_core::analysis::Loads::new();
    for (bad, fragment) in [
        (json!({}), "missing field `kind`"),
        (json!({"kind": "bogus", "displacements": []}), "仅支持"),
        (
            json!({"kind": "nonlinear-static", "displacements": [], "unknown": 1}),
            "unknown field",
        ),
        (
            json!({
                "kind": "nonlinear-static",
                "displacements": [],
                "loadFactor": 1.0,
                "initialState": {"elementIds": [1], "valueOffsets": [0, 1], "values": []},
                "previousState": {"elementIds": [], "valueOffsets": [0], "values": []}
            }),
            "超出 values 长度",
        ),
        (
            json!({
                "kind": "nonlinear-static",
                "displacements": [],
                "loadFactor": 1.0,
                "initialState": {"elementIds": [], "valueOffsets": [0], "values": []},
                "previousState": {"elementIds": [], "valueOffsets": [0], "values": []},
                "alpha": -0.05
            }),
            "不接受无关选项字段",
        ),
        (
            json!({
                "kind": "transient",
                "displacements": [],
                "velocities": [],
                "time": 0.0,
                "loadFactor": 1.0
            }),
            "不接受无关选项字段",
        ),
        (
            json!({
                "kind": "nonlinear-transient",
                "displacements": [],
                "velocities": [],
                "time": 0.0,
                "previousState": {"elementIds": [], "valueOffsets": [0], "values": []},
                "initialState": {"elementIds": [], "valueOffsets": [0], "values": []},
                "alpha": 0.0
            }),
            "不接受无关选项字段",
        ),
    ] {
        let err = crate::step_recovery::parse_step_recovery_options(&bad.to_string())
            .and_then(|opts| {
                crate::step_recovery::recover_step(&model.inner, &loads, &[], None, &opts)
            })
            .unwrap_err();
        let text = format!("{err}");
        assert!(
            text.contains(fragment),
            "错误文案应包含 `{fragment}`，实际：{text}"
        );
    }
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

/// wasm32：非线性静力结果暴露 `stepState*`，且 `stepRecovery` 复现末步结果。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm32_nonlinear_step_state_and_recovery() {
    let my = 1.0e5;
    let p = 1.5 * my / 4.0;
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 0.0, 0.0, 4.0).unwrap();
    m.add_frame3d_plastic(
        1, 1, 2, 200e9, 0.012, 1.2e-4, 1.2e-4, 2e-4, 0.3, 1e12, my, 1e12, 1e12, 0.02,
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_load(2, 0, p).unwrap();
    let r = m.solve_nonlinear(10, 80, 1e-10).unwrap();
    let steps = r.steps() as usize;
    assert!(steps > 0);
    let frame_offsets = r.step_state_frame_offsets().to_vec();
    let ids = r.step_state_element_ids().to_vec();
    let value_offsets = r.step_state_value_offsets().to_vec();
    let values = r.step_state_values().to_vec();
    assert_eq!(r.step_state_frames() as usize, steps);
    assert_eq!(frame_offsets.len(), steps + 1);
    assert_eq!(frame_offsets[0], 0);
    assert_eq!(*frame_offsets.last().unwrap() as usize, ids.len());
    assert_eq!(r.step_state_element_count() as usize, ids.len());
    assert_eq!(r.step_state_value_count() as usize, values.len());
    assert_eq!(value_offsets.len(), ids.len() + 1);
    assert_eq!(*value_offsets.last().unwrap() as usize, values.len());
    assert!(ids.contains(&1));

    let dofs = 12usize;
    let last = steps - 1;
    let step_disp = r.step_displacements().to_vec();
    let load_factors = r.step_load_factors().to_vec();
    let target_disp = step_disp[last * dofs..(last + 1) * dofs].to_vec();
    let initial = state_frame(&frame_offsets, &ids, &value_offsets, &values, 0);
    let previous = state_frame(&frame_offsets, &ids, &value_offsets, &values, last);
    let opts = serde_json::to_string(&json!({
        "kind": "nonlinear-static",
        "displacements": target_disp,
        "loadFactor": load_factors[last],
        "initialState": initial,
        "previousState": previous,
    }))
    .unwrap();
    let recovered = m.step_recovery(&opts).unwrap();
    assert_eq!(recovered.kind(), "nonlinear-static");
    assert_eq!(recovered.ndf(), 6);
    let recovered_load_factor = recovered.load_factor().expect("应返回 loadFactor");
    assert!(
        (recovered_load_factor - load_factors[last]).abs() < 1e-12,
        "loadFactor: {recovered_load_factor} vs {}",
        load_factors[last]
    );
    assert!(recovered.time().is_none());
    assert!(recovered.velocities().to_vec().is_empty());
    assert_close_slice(
        &recovered.displacements().to_vec(),
        &target_disp,
        1e-12,
        "displacements",
    );
    assert_close_slice(
        &recovered.reactions().to_vec(),
        &r.reactions().to_vec(),
        1e-9,
        "reactions",
    );
    assert_close_slice(
        &recovered.spring_forces().to_vec(),
        &r.spring_forces().to_vec(),
        1e-9,
        "springForces",
    );
    assert_close_slice(
        &recovered.element_forces().to_vec(),
        &r.element_forces().to_vec(),
        1e-9,
        "elementForces",
    );
    assert_eq!(recovered.element_ids().to_vec(), r.element_ids().to_vec());
    assert_eq!(
        recovered.element_force_offsets().to_vec(),
        r.element_force_offsets().to_vec()
    );

    // 非法 kind 显式报 INVALID_OPTIONS
    let err = match m.step_recovery(r#"{"kind":"bogus","displacements":[]}"#) {
        Ok(_) => panic!("非法 kind 应报错"),
        Err(err) => err,
    };
    assert!(format!("{err:?}").contains("INVALID_OPTIONS"));
}

/// wasm32：线性时程无状态列；非线性时程暴露 `stepState*`；`stepRecovery`
/// 支持 transient / nonlinear-transient。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm32_transient_step_state_and_recovery() {
    // 线性时程：stateless，stepState 列存在但为空。
    let mut m = FemModel::new(1);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 5.0, 0.0, 0.0).unwrap();
    m.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
    m.fix_node(1, &[0]).unwrap();
    m.add_nodal_mass(2, 0, 1000.0).unwrap();
    m.add_pattern(2, 0, "const", 1000.0, 0.0, 0.0).unwrap();
    let r = m.solve_transient_js(0.01, 10, 0.0, 0.0).unwrap();
    assert_eq!(r.step_state_frames(), 0);
    assert_eq!(r.step_state_frame_offsets().to_vec(), vec![0]);
    assert!(r.step_state_element_ids().to_vec().is_empty());
    assert!(r.step_state_values().to_vec().is_empty());
    let frame = r.time().length() as usize - 1;
    let time = r.time().to_vec();
    let disp = r.displacements();
    let vel = r.velocities();
    let last_disp = disp
        .get(frame as u32)
        .dyn_into::<js_sys::Float64Array>()
        .unwrap()
        .to_vec();
    let last_vel = vel
        .get(frame as u32)
        .dyn_into::<js_sys::Float64Array>()
        .unwrap()
        .to_vec();
    let opts = serde_json::to_string(&json!({
        "kind": "transient",
        "displacements": last_disp.clone(),
        "velocities": last_vel.clone(),
        "time": time[frame],
        "rayleighMass": 0.0,
        "rayleighStiffness": 0.0,
    }))
    .unwrap();
    let recovered = m.step_recovery(&opts).unwrap();
    assert_eq!(recovered.kind(), "transient");
    assert_eq!(recovered.time(), Some(time[frame]));
    assert_eq!(recovered.rayleigh_mass(), Some(0.0));
    assert_eq!(recovered.velocities().to_vec(), last_vel);
    let stiffness = 200e9 * 0.01 / 5.0;
    let u2 = last_disp[1];
    assert!(
        (recovered.reactions().to_vec()[0] - (-stiffness * u2)).abs()
            <= 1e-9 * (1.0 + (stiffness * u2).abs()),
        "时程恢复固定端反力不一致"
    );

    // 非线性时程：非线性 Link 模型，末帧恢复端力应匹配 linkForces 历史。
    let mut nl = FemModel::new(6);
    nl.add_node(1, 0.0, 0.0, 0.0).unwrap();
    nl.add_node(2, 0.0, 0.0, 0.0).unwrap();
    nl.add_nonlinear_link(
        1,
        1,
        2,
        "multi-linear-elastic",
        r#"{"directions":{"U1":{"nonlinear":true,"stiffness":1000.0,"effectiveStiffness":1000.0,"curve":[{"displacement":0.0,"force":0.0},{"displacement":1.0,"force":1000.0}]}},"mass":4.0}"#,
    )
    .unwrap();
    nl.fix_node(1, &[1, 2, 3, 4, 5]).unwrap();
    nl.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    nl.add_pattern(1, 0, "const", 1000.0, 0.0, 0.0).unwrap();
    let tr = nl
        .solve_nonlinear_transient_js(0.01, 4, 0.0, 0.0, 0.0, 30, 1e-11)
        .unwrap();
    let time = tr.time().to_vec();
    let frames = time.len();
    let frame_offsets = tr.step_state_frame_offsets().to_vec();
    let ids = tr.step_state_element_ids().to_vec();
    let value_offsets = tr.step_state_value_offsets().to_vec();
    let values = tr.step_state_values().to_vec();
    assert_eq!(tr.step_state_frames() as usize, frames);
    assert_eq!(frame_offsets.len(), frames + 1);
    let last = frames - 1;
    let last_disp = tr
        .displacements()
        .get(last as u32)
        .dyn_into::<js_sys::Float64Array>()
        .unwrap()
        .to_vec();
    let last_vel = tr
        .velocities()
        .get(last as u32)
        .dyn_into::<js_sys::Float64Array>()
        .unwrap()
        .to_vec();
    let previous = state_frame(&frame_offsets, &ids, &value_offsets, &values, last);
    let opts = serde_json::to_string(&json!({
        "kind": "nonlinear-transient",
        "displacements": last_disp,
        "velocities": last_vel.clone(),
        "previousState": previous,
        "time": time[last],
        "rayleighMass": 0.0,
        "rayleighStiffness": 0.0,
        "alpha": 0.0,
    }))
    .unwrap();
    let recovered = nl.step_recovery(&opts).unwrap();
    assert_eq!(recovered.kind(), "nonlinear-transient");
    assert_eq!(recovered.velocities().to_vec(), last_vel);
    let link_forces = tr
        .link_forces()
        .get(last as u32)
        .dyn_into::<js_sys::Float64Array>()
        .unwrap()
        .to_vec();
    assert_close_slice(
        &recovered.element_forces().to_vec(),
        &link_forces[..12],
        1e-9,
        "非线性时程 Link 端力",
    );
}
