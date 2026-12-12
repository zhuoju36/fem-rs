/// `setElementInitialStrain2D` 的 **native 侧**绑定冒烟（wasm32 端到端由
/// `scripts/smoke-shell-initial-strain.mjs` 覆盖）。
#[cfg(test)]
mod shell_initial_strain_tests {
    use crate::*;

    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    /// 绑定把三分量传进内核：自由纯膜的位移应为 `u = ε0·x`（一致应变模式）。
    #[test]
    fn set_element_initial_strain_2d_binding_drives_solver() {
        use fem_core::analysis::solve_linear;

        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.add_node(3, 1.0, 1.0, 0.0).unwrap();
        m.add_node(4, 0.0, 1.0, 0.0).unwrap();
        m.add_membrane4(1, &[1, 2, 3, 4], 200e9, 0.3, 0.1, 0.0)
            .unwrap();
        m.set_element_initial_strain_2d(1, 1e-3, -2e-4, 0.0)
            .unwrap();
        // 3 个面内刚体模态
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();

        let r = solve_linear(&m.inner, &m.loads).unwrap();
        // 节点 3 = (1,1)：u = 1e-3，v = -2e-4
        assert!(
            (r.displacements[12] - 1e-3).abs() < 1e-15,
            "节点3 ux = {:.6e}，期望 1e-3",
            r.displacements[12]
        );
        assert!(
            (r.displacements[13] + 2e-4).abs() < 1e-15,
            "节点3 uy = {:.6e}，期望 -2e-4",
            r.displacements[13]
        );
    }

    #[derive(Clone, Copy)]
    enum Shell2DKind {
        Shell4,
        Shell3,
        Membrane3,
    }

    fn build_rotated_initial_strain_model(
        kind: Shell2DKind,
        angle: f64,
        ex: f64,
        ey: f64,
        gxy: f64,
        clamped: bool,
    ) -> FemModel {
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let (c, s) = (angle.cos(), angle.sin());
        let rot = |x: f64, y: f64| [c * x - s * y, s * x + c * y, 0.0];
        let mut m = FemModel::new(6);
        let is_quad = matches!(kind, Shell2DKind::Shell4);
        let pts: &[[f64; 3]] = if is_quad {
            &[rot(0.0, 0.0), rot(1.0, 0.0), rot(1.0, 1.0), rot(0.0, 1.0)]
        } else {
            &[rot(0.0, 0.0), rot(1.0, 0.0), rot(0.0, 1.0)]
        };
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        match kind {
            Shell2DKind::Shell4 => m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap(),
            Shell2DKind::Shell3 => m.add_shell3(1, &[1, 2, 3], e, nu, t).unwrap(),
            Shell2DKind::Membrane3 => m.add_membrane3(1, &[1, 2, 3], e, nu, t, 0.0).unwrap(),
        }
        m.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        if clamped {
            for n in 1..=(pts.len() as u32) {
                m.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
            }
        } else {
            // 消除 3 个面内刚体模态（1 固定 ux,uy；2 固定 uy）+ 3 个面外刚体模态（w=0）
            m.fix_node(1, &[0, 1, 2]).unwrap();
            m.fix_node(2, &[1, 2]).unwrap();
            m.fix_node(if is_quad { 4 } else { 3 }, &[2]).unwrap();
        }
        m
    }

    /// `setElementInitialStrain2D` 在 `addShell4` / `addShell3` / `addMembrane3` 上：
    /// 局部坐标（30° 旋转）的自由膨胀与全约束应力验证。
    #[test]
    fn set_element_initial_strain_2d_shell4_shell3_membrane3_local_axes_and_stress() {
        use fem_core::analysis::solve_linear;
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let angle = std::f64::consts::FRAC_PI_6;
        let (c, s) = (angle.cos(), angle.sin());
        let (ex, ey, gxy) = (8.0e-4, -3.0e-4, 4.0e-4);
        let cm = e / (1.0 - nu * nu);
        let gm = e / (2.0 * (1.0 + nu));
        let sigxx_exp = -cm * (ex + nu * ey);
        let sigyy_exp = -cm * (ey + nu * ex);
        let tauxy_exp = -gm * gxy;

        for kind in [
            Shell2DKind::Shell4,
            Shell2DKind::Shell3,
            Shell2DKind::Membrane3,
        ] {
            let is_quad = matches!(kind, Shell2DKind::Shell4);
            let m_free = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, false);
            let r_free = solve_linear(&m_free.inner, &m_free.loads).unwrap();
            let u = &r_free.displacements;
            // 局部轴 e1=(c,s), e2=(-s,c)：刚体转动下，轴向伸长和工程剪应变是几何不变量
            let idx_y = if is_quad { 3 } else { 2 } * 6;
            let eps_e1 = c * u[6] + s * u[7];
            let eps_e2 = -s * u[idx_y] + c * u[idx_y + 1];
            let gam_12 = (-s * u[6] + c * u[7]) + (c * u[idx_y] + s * u[idx_y + 1]);
            assert!((eps_e1 - ex).abs() < 1e-11 * ex);
            assert!((eps_e2 - ey).abs() < 1e-11 * ey.abs());
            assert!((gam_12 - gxy).abs() < 1e-11 * gxy);

            let m_clamp = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, true);
            let r_clamp = solve_linear(&m_clamp.inner, &m_clamp.loads).unwrap();
            let f = &r_clamp.element_forces[0].local;
            if is_quad {
                let f2x = c * f[6] + s * f[7];
                let f3x = c * f[12] + s * f[13];
                let f3y = -s * f[12] + c * f[13];
                let f4y = -s * f[18] + c * f[19];
                assert!(((f2x + f3x) / t - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
                assert!(((f3y + f4y) / t - sigyy_exp).abs() / sigyy_exp.abs() < 1e-9);
            } else {
                let area = 0.5;
                let f2x = c * f[6] + s * f[7];
                let f2y = -s * f[6] + c * f[7];
                let f3y = -s * f[12] + c * f[13];
                assert!((f2x / (area * t) - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
                assert!((f2y / (area * t) - tauxy_exp).abs() / tauxy_exp.abs() < 1e-9);
                assert!((f3y / (area * t) - sigyy_exp).abs() / sigyy_exp.abs() < 1e-9);
            }
        }
    }

    /// `wasm32` 端验证 `setElementInitialStrain2D`（Shell4/Shell3/Membrane3）及参数/单元拒收路径。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn set_element_initial_strain_2d_wasm_and_rejections() {
        let angle = std::f64::consts::FRAC_PI_6;
        let (c, s) = (angle.cos(), angle.sin());
        let (ex, ey, gxy) = (6.0e-4, -2.0e-4, 3.0e-4);
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let cm = e / (1.0 - nu * nu);
        let sigxx_exp = -cm * (ex + nu * ey);

        for kind in [
            Shell2DKind::Shell4,
            Shell2DKind::Shell3,
            Shell2DKind::Membrane3,
        ] {
            let m_free = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, false);
            let u = m_free.solve_static().unwrap().displacements().to_vec();
            let eps_e1 = c * u[6] + s * u[7];
            assert!((eps_e1 - ex).abs() < 1e-11 * ex);

            let m_clamp = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, true);
            let f = m_clamp.solve_static().unwrap().element_forces().to_vec();
            if matches!(kind, Shell2DKind::Shell4) {
                let f2x = c * f[6] + s * f[7];
                let f3x = c * f[12] + s * f[13];
                assert!(((f2x + f3x) / t - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
            } else {
                let f2x = c * f[6] + s * f[7];
                assert!((f2x / (0.5 * t) - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
            }
        }

        // NaN / Inf / plate4 / plate3 / unknown element rejections
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.add_node(3, 1.0, 1.0, 0.0).unwrap();
        m.add_node(4, 0.0, 1.0, 0.0).unwrap();
        m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
        m.add_plate4(2, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
        m.add_plate3(3, &[1, 2, 3], e, nu, t, 0.0, None).unwrap();

        for bad in [
            (f64::NAN, 0.0, 0.0),
            (0.0, f64::INFINITY, 0.0),
            (0.0, 0.0, f64::NEG_INFINITY),
        ] {
            let err = m
                .set_element_initial_strain_2d(1, bad.0, bad.1, bad.2)
                .unwrap_err();
            assert!(format!("{err:?}").contains("INVALID_MODEL"));
        }
        let err = m
            .set_element_initial_strain_2d(2, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));
        let err = m
            .set_element_initial_strain_2d(3, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));
        let err = m
            .set_element_initial_strain_2d(999, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
    }
}
