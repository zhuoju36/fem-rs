/// `clearLoads` / `setElementPressure` / `clearElementLoad` 的 **native 侧**
/// 绑定测试。
///
/// 这里验证绑定层把调用正确送到内核，并保持逐工况复用模型所需的口径：
/// 1. 节点荷载与单元荷载一起被清除，清后同一模型求解为零；
/// 2. `setElementPressure` 与 `addShell4(..., pressure)` 逐位一致；
/// 3. 单单元清除不影响节点荷载与其它单元；
/// 4. `clearLoads` 保留 `patterns` / 地面运动 / 材料属性（密度）；
/// 5. 单元清除失败时节点 `loads` 不变，批量清除不留半状态；
/// 6. 未知单元 / 非有限压力 / 不支持类型显式报错（错误优先级：未知单元优先）。
///
/// wasm-bindgen 的 `JsError::new` 在 native 目标上不可用，因此错误路径的
/// “异常消息”断言放在 `wasm32` 的 `#[wasm_bindgen_test]` 中；native 侧通过
/// 与包装方法同体的内核 helper 验证错误码与原子性。
#[cfg(test)]
mod load_clear_tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use crate::*;
    use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
    use fem_core::element::{ElemCtx, Element};
    use fem_core::error::{FemError, Result as FemResult};

    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    fn add_square_nodes(m: &mut FemModel) {
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.add_node(3, 1.0, 1.0, 0.0).unwrap();
        m.add_node(4, 0.0, 1.0, 0.0).unwrap();
        // 左边（节点 1、4）全固定，构成悬臂板。
        for n in [1u32, 4] {
            m.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
    }

    fn build_shell4(pressure: Option<f64>) -> FemModel {
        let mut m = FemModel::new(6);
        add_square_nodes(&mut m);
        m.add_shell4(1, &[1, 2, 3, 4], 200e9, 0.3, 0.01, 0.0, pressure)
            .unwrap();
        m
    }

    fn assert_bitwise_eq(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: 长度不同");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.to_bits() == y.to_bits(),
                "{what}[{i}]: 实际 {x:.17e}，期望 {y:.17e}"
            );
        }
    }

    #[test]
    fn clear_loads_clears_both_nodal_and_element_loads() {
        let mut m = build_shell4(Some(-5000.0));
        m.add_load(2, 2, -1200.0).unwrap();
        m.add_load(3, 2, -800.0).unwrap();

        let before = solve_linear(&m.inner, &m.loads).unwrap();
        assert!(
            before.displacements.iter().any(|v| v.abs() > 1e-12),
            "施加荷载后位移应非零"
        );

        m.clear_loads().unwrap();
        assert!(m.loads.is_empty(), "clearLoads 应清空节点荷载集合");
        let after = solve_linear(&m.inner, &m.loads).unwrap();
        assert!(
            after.displacements.iter().all(|v| v.abs() < 1e-18),
            "clearLoads 后同一模型求解必须回到零位移：{:?}",
            after.displacements
        );
        assert!(
            after.reactions.iter().all(|v| v.abs() < 1e-18),
            "clearLoads 后反力应为零"
        );
    }

    #[test]
    fn set_element_pressure_matches_add_shell4_pressure_bitwise() {
        let built = build_shell4(Some(-5000.0));
        let mut setter = build_shell4(None);
        setter.set_element_pressure(1, -5000.0).unwrap();

        let rb = solve_linear(&built.inner, &Loads::new()).unwrap();
        let rs = solve_linear(&setter.inner, &Loads::new()).unwrap();
        assert_bitwise_eq(
            &rb.displacements,
            &rs.displacements,
            "setElementPressure vs addShell4 pressure",
        );
    }

    #[test]
    fn clear_element_load_only_clears_that_element_and_keeps_nodal_load() {
        let mut cleared = build_shell4(Some(-5000.0));
        let mut nodal_only = build_shell4(None);
        let mut m = build_shell4(Some(-5000.0));
        for model in [&mut cleared, &mut nodal_only, &mut m] {
            model.add_load(2, 2, -1200.0).unwrap();
        }
        m.clear_element_load(1).unwrap();

        let r_cleared = solve_linear(&cleared.inner, &cleared.loads).unwrap();
        let r_nodal = solve_linear(&nodal_only.inner, &nodal_only.loads).unwrap();
        let r_m = solve_linear(&m.inner, &m.loads).unwrap();
        assert_bitwise_eq(
            &r_m.displacements,
            &r_nodal.displacements,
            "clearElementLoad 后应只剩节点荷载",
        );
        assert!(
            r_m.displacements.iter().any(|v| v.abs() > 1e-12),
            "节点荷载必须保留"
        );
        // 原始带压力模型结果应与清除后的不同（确认压力确实被移除了）。
        assert!(
            r_cleared
                .displacements
                .iter()
                .zip(r_m.displacements.iter())
                .any(|(a, b)| (a - b).abs() > 1e-12),
            "clearElementLoad 应去掉该单元的压力"
        );
    }

    /// 单元清除失败的探针：故意在失败前改状态；`precheck` 先报错。
    #[derive(Debug)]
    struct ClearProbe {
        id: u32,
        load: Rc<Cell<f64>>,
        fail: bool,
    }

    impl Element for ClearProbe {
        fn id(&self) -> u32 {
            self.id
        }
        fn node_ids(&self, _out: &mut Vec<u32>) {}
        fn comps(&self) -> &[usize] {
            &[]
        }
        /// 该探针没有刚度；签名固定即可（测试只关心荷载清除的原子性）。
        fn stiffness_signature(&self) -> u64 {
            0
        }
        fn tangent(&self, _ctx: &ElemCtx) -> FemResult<(Vec<f64>, Vec<f64>)> {
            Ok((Vec::new(), Vec::new()))
        }
        fn clear_loads(&mut self) -> FemResult<()> {
            self.load.set(0.0);
            if self.fail {
                return Err(FemError::NotImplemented("模拟单元清除失败"));
            }
            Ok(())
        }
        fn precheck_clear_loads(&self) -> FemResult<()> {
            if self.fail {
                Err(FemError::NotImplemented("模拟单元清除失败"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn clear_loads_keeps_nodal_loads_and_is_atomic_on_element_failure() {
        let good = Rc::new(Cell::new(5.0));
        let bad = Rc::new(Cell::new(7.0));
        let mut m = FemModel::new(1);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.inner.elements.push(Box::new(ClearProbe {
            id: 1,
            load: good.clone(),
            fail: false,
        }));
        m.inner.elements.push(Box::new(ClearProbe {
            id: 2,
            load: bad.clone(),
            fail: true,
        }));
        m.add_load(1, 0, 3.0).unwrap();

        let err = m.clear_loads_inner().unwrap_err();
        assert!(
            matches!(
                err,
                FemError::NotImplemented(_) | FemError::NotImplementedOwned(_)
            ),
            "应有明确的 NOT_IMPLEMENTED：{err:?}"
        );
        assert_eq!(good.get(), 5.0, "批量清除必须在修改任何单元前拒绝");
        assert_eq!(bad.get(), 7.0, "失败单元不得被部分修改");
        assert_eq!(
            m.loads.get(&(1, 0)),
            Some(&3.0),
            "单元清除失败时节点 loads 必须保持原值"
        );
    }

    #[test]
    fn clear_element_load_unknown_keeps_nodal_loads_and_uses_core_error_priority() {
        let mut m = build_shell4(None);
        m.add_load(2, 2, -1.0).unwrap();

        let err = m.clear_element_load_inner(99).unwrap_err();
        assert_eq!(err, FemError::UnknownElement(99));
        assert_eq!(m.loads.get(&(2, 2)), Some(&-1.0));

        // 已知单元清除只动单元荷载，不动节点 loads。
        m.clear_element_load_inner(1).unwrap();
        assert_eq!(m.loads.get(&(2, 2)), Some(&-1.0));

        // setElementPressure 的内核优先级：未知 id 优先于 NaN。
        let err = m.set_element_pressure_inner(99, f64::NAN).unwrap_err();
        assert_eq!(err, FemError::UnknownElement(99));
        let err = m.set_element_pressure_inner(1, f64::NAN).unwrap_err();
        assert!(matches!(err, FemError::Invalid(_)));
    }

    #[test]
    fn clear_loads_preserves_patterns_ground_motion_and_material_properties() {
        let mut m = FemModel::new(6);
        add_square_nodes(&mut m);
        m.add_shell4(1, &[1, 2, 3, 4], 200e9, 0.3, 0.01, 7850.0, Some(-5000.0))
            .unwrap();
        m.add_load(2, 2, -1200.0).unwrap();
        m.add_pattern(2, 2, "const", 1.0, 0.0, 0.0).unwrap();
        m.set_ground_motion(2, "const", 0.1, 0.0, 0.0).unwrap();

        m.clear_loads().unwrap();
        assert!(m.loads.is_empty(), "节点荷载应清空");
        assert_eq!(m.patterns.len(), 1, "clearLoads 不得清 patterns");
        assert!(m.ground_motion.is_some(), "clearLoads 不得清 ground motion");

        // 密度（材料属性）仍保留：重力参数仍按密度产生自重。
        // 走内核入口（`StaticResult` 的 `Float64Array` 在 native 不可构造）。
        let r = solve_linear_with(&m.inner, &m.loads, 9.81).unwrap();
        assert!(
            r.displacements.iter().any(|v| v.abs() > 1e-12),
            "clearLoads 后按密度施加自重仍应产生非零位移（材料属性未被清）"
        );
    }

    // 原生目标上 `JsError::new` 会调用 wasm-bindgen 导入函数（非 wasm 目标不可用），
    // 因此错误路径的绑定断言放到 wasm32 上跑（同样的内核错误路径已由
    // `crates/fem-core/tests/load_clear.rs` 在原生侧覆盖）。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn set_element_pressure_reports_unknown_non_finite_and_unsupported() {
        let mut m = build_shell4(None);
        let err = m.set_element_pressure(99, 1.0).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("UNKNOWN_ELEMENT"),
            "未知单元应报 UNKNOWN_ELEMENT：{shown}"
        );
        // 未知单元优先于非有限值（与内核 Model::set_element_pressure 一致）。
        let err = m.set_element_pressure(99, f64::NAN).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("UNKNOWN_ELEMENT"),
            "未知单元 + NaN 应报 UNKNOWN_ELEMENT：{shown}"
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = m.set_element_pressure(1, bad).unwrap_err();
            let shown = format!("{err:?}");
            assert!(
                shown.contains("INVALID_MODEL"),
                "非有限压力应报 INVALID_MODEL：{shown}"
            );
        }

        // 纯膜没有横向刚度 → INVALID_MODEL；框架 → NOT_IMPLEMENTED。
        let mut mm = FemModel::new(6);
        add_square_nodes(&mut mm);
        mm.add_membrane4(1, &[1, 2, 3, 4], 200e9, 0.3, 0.01, 0.0)
            .unwrap();
        let err = mm.set_element_pressure(1, 100.0).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("INVALID_MODEL"),
            "纯膜应显式拒绝压力：{shown}"
        );

        let mut mf = FemModel::new(6);
        mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mf.add_node(2, 1.0, 0.0, 0.0).unwrap();
        mf.add_frame3d(
            1, 1, 2, 200e9, 0.01, 1e-4, 1e-4, 2e-4, false, false, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None,
        )
        .unwrap();
        let err = mf.set_element_pressure(1, 100.0).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("NOT_IMPLEMENTED"),
            "框架应显式拒绝压力：{shown}"
        );
    }

    /// wasm32 上直接调用导出方法，验证 `clearLoads` 的失败原子性和
    /// `clearElementLoad` / `setElementPressure` 的未知单元错误码。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn clear_loads_and_clear_element_load_error_contracts_on_wasm() {
        let good = Rc::new(Cell::new(5.0));
        let bad = Rc::new(Cell::new(7.0));
        let mut m = FemModel::new(1);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.inner.elements.push(Box::new(ClearProbe {
            id: 1,
            load: good.clone(),
            fail: false,
        }));
        m.inner.elements.push(Box::new(ClearProbe {
            id: 2,
            load: bad.clone(),
            fail: true,
        }));
        m.add_load(1, 0, 3.0).unwrap();

        let err = m.clear_loads().unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("NOT_IMPLEMENTED"),
            "单元拒绝应报 NOT_IMPLEMENTED：{shown}"
        );
        assert_eq!(good.get(), 5.0);
        assert_eq!(bad.get(), 7.0);
        assert_eq!(
            m.loads.get(&(1, 0)),
            Some(&3.0),
            "clearLoads 失败时节点 loads 不变"
        );

        let err = m.clear_element_load(99).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("UNKNOWN_ELEMENT"),
            "clearElementLoad 未知单元应报 UNKNOWN_ELEMENT：{shown}"
        );
        let err = m.set_element_pressure(99, f64::NAN).unwrap_err();
        let shown = format!("{err:?}");
        assert!(
            shown.contains("UNKNOWN_ELEMENT"),
            "setElementPressure 未知单元优先：{shown}"
        );
    }
}
