/// 补全 `fem-wasm` 导出方法、结果结构与 JS 解析/错误路径的覆盖测试。
#[cfg(test)]
mod wasm_coverage_tests {
    #![allow(unused_imports)]
    use crate::*;

    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    #[test]
    fn tri3_and_cable_bindings() {
        use fem_core::analysis::solve_linear;
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        // ---- addTri3（平面应力 & 平面应变） ----
        let (e, nu, t, l, sig) = (200e9, 0.3, 0.1, 2.0, 1.0e6);
        let solve_tri3 = |plane_strain: bool| {
            let mut m = FemModel::new(2);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, l, 0.0).unwrap();
            m.add_node(4, 0.0, l, 0.0).unwrap();
            m.add_tri3(1, &[1, 2, 3], e, nu, t, plane_strain).unwrap();
            m.add_tri3(2, &[1, 3, 4], e, nu, t, plane_strain).unwrap();
            m.fix_node(1, &[0, 1]).unwrap();
            m.fix_node(4, &[0]).unwrap();
            let f = sig * l * t;
            m.add_load(2, 0, f * 0.5).unwrap();
            m.add_load(3, 0, f * 0.5).unwrap();
            solve_linear(&m.inner, &m.loads).unwrap()
        };
        let rs = solve_tri3(false);
        assert!((rs.displacements[2] - sig * l / e).abs() < 1e-12);
        assert!((rs.displacements[7] + nu * sig * l / e).abs() < 1e-12);
        let re = solve_tri3(true);
        let ex_strain = (1.0 - nu * nu) * sig / e;
        assert!((re.displacements[2] - ex_strain * l).abs() < 1e-12);

        // ---- addCable（预张力、只受拉、density） ----
        let (a, lc, eps0, rho) = (1e-4, 5.0, -1e-3, 7850.0);
        let mut mc = FemModel::new(2);
        mc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mc.add_node(2, lc, 0.0, 0.0).unwrap();
        mc.add_cable(1, 1, 2, e, a, Some(eps0), Some(rho)).unwrap();
        mc.fix_node(1, &[0, 1]).unwrap();
        mc.fix_node(2, &[0, 1]).unwrap();
        let rl = solve_linear(&mc.inner, &mc.loads).unwrap();
        let total_m: f64 = rl.mass.iter().step_by(2).sum();
        assert!((total_m - rho * a * lc).abs() < 1e-10);
        // 固定端预张力 R1 = EA*eps0（负号 = 支座拉住节点1向左）
        assert!((rl.reactions[0] - e * a * eps0).abs() / (e * a * eps0.abs()) < 1e-12);

        // 压缩松弛 vs 拉伸：无预应力索，压位移 R ≈ 0，拉位移 R = EA·Δ/L
        let cable_disp = |du: f64| {
            let mut m = FemModel::new(2);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, lc, 0.0, 0.0).unwrap();
            m.add_cable(1, 1, 2, e, a, None, None).unwrap();
            m.fix_node(1, &[0, 1]).unwrap();
            m.fix_node(2, &[1]).unwrap();
            m.prescribe_node(2, 0, du).unwrap();
            solve_static_nonlinear(&m.inner, &m.loads, &NonlinearOptions::default()).unwrap()
        };
        let rt = cable_disp(0.01);
        let rc = cable_disp(-0.01);
        let expected_t = e * a * (0.01 / lc);
        assert!((rt.reactions[2] - expected_t).abs() / expected_t < 1e-6);
        assert!(rc.reactions[2].abs() < 1e-3 * expected_t);
    }

    #[test]
    fn shell3_plate4_and_corotational_bindings() {
        use fem_core::analysis::solve_linear;
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        let (e, nu, t, l) = (200e9, 0.3, 0.05, 2.0);
        // addPlate4：均布面压反力 = -q*A，集中质量 = rho*t*A
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, l, 0.0, 0.0).unwrap();
        mp.add_node(3, l, l, 0.0).unwrap();
        mp.add_node(4, 0.0, l, 0.0).unwrap();
        mp.add_plate4(1, &[1, 2, 3, 4], e, nu, t, 7850.0, Some(-1000.0))
            .unwrap();
        for n in 1..=4u32 {
            mp.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rp = solve_linear(&mp.inner, &mp.loads).unwrap();
        let rz: f64 = rp.reactions.iter().skip(2).step_by(6).sum();
        assert!((rz - 1000.0 * l * l).abs() < 1e-6);
        let mass_z: f64 = rp.mass.iter().skip(2).step_by(6).sum();
        assert!((mass_z - 7850.0 * t * l * l).abs() < 1e-9);

        // addShell3：节点弯剪
        let mut ms3 = FemModel::new(6);
        ms3.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms3.add_node(2, l, 0.0, 0.0).unwrap();
        ms3.add_node(3, 0.0, l, 0.0).unwrap();
        ms3.add_shell3(1, &[1, 2, 3], e, nu, t, Some(0.0), None)
            .unwrap();
        ms3.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.fix_node(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.add_load(2, 2, -100.0).unwrap();
        let rs3 = solve_linear(&ms3.inner, &ms3.loads).unwrap();
        assert!(rs3.displacements[8] < 0.0);

        // addShell3Corotational：完整共旋三角壳 + 压力 + 膜荷载
        let mut ms3c = FemModel::new(6);
        ms3c.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms3c.add_node(2, l, 0.0, 0.0).unwrap();
        ms3c.add_node(3, 0.0, l, 0.0).unwrap();
        ms3c.add_shell3_corotational(1, &[1, 2, 3], e, nu, 0.1, 0.0, Some(-100.0))
            .unwrap();
        ms3c.set_shell_membrane_load(1, 100.0, 0.0).unwrap();
        ms3c.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3c.fix_node(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rs3c = solve_static_nonlinear(
            &ms3c.inner,
            &ms3c.loads,
            &NonlinearOptions {
                load_steps: 2,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rs3c.converged);
        assert!(rs3c.displacements[6 + 2] < 0.0);

        // addPlate4Corotational / addShell4Corotational：悬臂非线性
        let run_quad_corot = |is_shell: bool| {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, 1.0, 0.0).unwrap();
            m.add_node(4, 0.0, 1.0, 0.0).unwrap();
            if is_shell {
                m.add_shell4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                    .unwrap();
            } else {
                m.add_plate4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                    .unwrap();
            }
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
            solve_static_nonlinear(
                &m.inner,
                &m.loads,
                &NonlinearOptions {
                    load_steps: 2,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let rpc = run_quad_corot(false);
        let rsc = run_quad_corot(true);
        assert!(rpc.converged && rpc.displacements[8] < 0.0);
        assert!(rsc.converged && rsc.displacements[8] < 0.0);

        // addMembrane4Corotational + setShellMembraneLoad
        let mut mmc = FemModel::new(6);
        mmc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mmc.add_node(2, 1.0, 0.0, 0.0).unwrap();
        mmc.add_node(3, 1.0, 1.0, 0.0).unwrap();
        mmc.add_node(4, 0.0, 1.0, 0.0).unwrap();
        mmc.add_membrane4_corotational(1, &[1, 2, 3, 4], e, nu, 0.05, 0.0)
            .unwrap();
        mmc.set_shell_membrane_load(1, 1000.0, 0.0).unwrap();
        mmc.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mmc.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rmc = solve_static_nonlinear(
            &mmc.inner,
            &mmc.loads,
            &NonlinearOptions {
                load_steps: 2,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rmc.converged && rmc.displacements[6] > 0.0);
    }

    #[test]
    fn thermal_shell_frame_and_section_depth_bindings() {
        use fem_core::analysis::solve_linear;

        let (e, nu, alpha) = (200e9, 0.3, 1.2e-5);
        // setShellTemperature: 均匀升温自由膨胀 + 温度梯度全固支弯矩
        let mut ms = FemModel::new(6);
        ms.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms.add_node(2, 1.0, 0.0, 0.0).unwrap();
        ms.add_node(3, 1.0, 1.0, 0.0).unwrap();
        ms.add_node(4, 0.0, 1.0, 0.0).unwrap();
        ms.add_shell4(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, None)
            .unwrap();
        ms.set_shell_temperature(1, 40.0, 0.0, alpha).unwrap();
        ms.fix_node(1, &[0, 1, 2]).unwrap();
        ms.fix_node(2, &[1, 2]).unwrap();
        ms.fix_node(4, &[2]).unwrap();
        let rs = solve_linear(&ms.inner, &ms.loads).unwrap();
        assert!((rs.displacements[6] - alpha * 40.0).abs() < 1e-12);

        // setFrameTemperature + setFrameSectionDepth: 固支梁端弯矩 = E·Iz·α·ΔTg/h（SAP2000 沿 +v 梯度绕 w 弯曲）
        let (a, iy, iz, j, l, depth, dtg) = (0.01, 1.0e-4, 2.0e-4, 1e-4, 4.0, 0.5, 30.0);
        let mut mf = FemModel::new(6);
        mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mf.add_node(2, l, 0.0, 0.0).unwrap();
        mf.add_frame3d(
            1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )
        .unwrap();
        mf.set_frame_section_depth(1, depth).unwrap();
        mf.set_frame_temperature(1, 0.0, dtg, alpha).unwrap();
        mf.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mf.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rf = solve_linear(&mf.inner, &mf.loads).unwrap();
        let m_exp = e * iz * alpha * dtg / depth;
        assert!((rf.reactions[4].abs() - m_exp).abs() / m_exp < 1e-10);
    }

    #[test]
    fn pattern_table_and_ground_motion_bindings() {
        use fem_core::transient::{solve_transient, TransientOptions};

        let (k, mass, dt, steps) = (1000.0, 10.0, 0.005, 20);
        let mk = || {
            let mut m = FemModel::new(1);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_spring(1, 0, k).unwrap();
            m.add_nodal_mass(1, 0, mass).unwrap();
            m
        };
        let mut mt = mk();
        mt.add_pattern_table(1, 0, &[0.0, 1.0], &[100.0, 100.0])
            .unwrap();
        let rt = solve_transient(
            &mt.inner,
            &mt.patterns,
            &TransientOptions {
                dt,
                steps,
                ..Default::default()
            },
        )
        .unwrap();

        let mut mg = mk();
        mg.set_ground_motion(0, "const", -10.0, 0.0, 0.0).unwrap();
        let rg = solve_transient(
            &mg.inner,
            &mg.patterns,
            &TransientOptions {
                dt,
                steps,
                ground_motion: mg.ground_motion.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((rt.displacements[steps][0] - rg.displacements[steps][0]).abs() < 1e-12);

        let mut mgt = mk();
        mgt.set_ground_motion_table(0, &[0.0, 1.0], &[-10.0, -10.0])
            .unwrap();
        let rgt = solve_transient(
            &mgt.inner,
            &mgt.patterns,
            &TransientOptions {
                dt,
                steps,
                ground_motion: mgt.ground_motion.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((rgt.displacements[steps][0] - rg.displacements[steps][0]).abs() < 1e-12);

        mg.clear_ground_motion();
        assert!(mg.ground_motion.is_none());
    }

    #[test]
    fn staged_new_with_dim_and_stage_count_binding() {
        use fem_core::staged::{
            solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
        };

        let mut st = StagedFemModel::new_with_dim(3, 2).unwrap();
        assert_eq!(st.stage_count(), 0);
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 4.0, 0.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1, 2]).unwrap();
        st.fix_node(2, &[1, 2]).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 1);
        assert_eq!(st.stage_count(), 1);
        st.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
        st.add_load(2, 0, 1000.0).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 2);
        assert_eq!(st.stage_count(), 2);

        let models = [st.build_stage(0).unwrap(), st.build_stage(1).unwrap()];
        let stages = [
            StagedNonlinearStage {
                model: &models[0].0,
                loads: &models[0].1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &models[1].0,
                loads: &models[1].1,
                gravity: 0.0,
            },
        ];
        let r = solve_staged_nonlinear(&stages, &StagedNonlinearOptions::default()).unwrap();
        assert!(r.converged);
        let expect = 1000.0 * 4.0 / (200e9 * 0.01);
        assert!((r.stages[1].displacements[3] - expect).abs() / expect < 1e-10);
    }

    /// 施工阶段建模器把 CatenaryCable 的密度/初应变/线荷载接到内核；两阶段
    /// 自重合计严格等于两根索的重量，且旧索的状态在新阶段不会重复计重。
    #[test]
    fn staged_catenary_binding_self_weight_and_stage_state() {
        use fem_core::staged::{
            solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
        };

        let e = 2.0e11;
        let area = 0.01;
        let rho = 7_850.0;
        let grav = 9.81;
        let l_s = 10.0;
        let mut st = StagedFemModel::new_with_dim(2, 2).unwrap();
        for (id, x, y) in [
            (1u32, 0.0, 0.0),
            (2, 10.0, 0.0),
            (3, 0.0, 20.0),
            (4, 10.0, 20.0),
        ] {
            st.add_node(id, x, y, 0.0).unwrap();
        }
        for node in 1..=4 {
            st.fix_node(node, &[0, 1]).unwrap();
        }
        st.begin_stage(grav).unwrap();
        st.add_catenary_cable_from_strain(1, 1, 2, e, area, 0.0, Some(rho))
            .unwrap();
        st.begin_stage(grav).unwrap();
        st.add_catenary_cable_from_strain(2, 3, 4, e, area, 0.0, Some(rho))
            .unwrap();

        let models = [st.build_stage(0).unwrap(), st.build_stage(1).unwrap()];
        let stages = [
            StagedNonlinearStage {
                model: &models[0].0,
                loads: &models[0].1,
                gravity: grav,
            },
            StagedNonlinearStage {
                model: &models[1].0,
                loads: &models[1].1,
                gravity: grav,
            },
        ];
        let r = solve_staged_nonlinear(
            &stages,
            &StagedNonlinearOptions {
                max_iter: 50,
                tolerance: 1e-10,
                substeps: 4,
            },
        )
        .unwrap();
        assert!(r.converged);
        assert_eq!(r.stages.len(), 2);
        let sum_y = |reactions: &[f64]| -> f64 { (0..4).map(|i| reactions[i * 2 + 1]).sum() };
        let weight = rho * area * l_s * grav;
        assert!((sum_y(&r.stages[0].reactions) - weight).abs() / weight < 1e-9);
        assert!((sum_y(&r.stages[1].reactions) - 2.0 * weight).abs() / (2.0 * weight) < 1e-9);
        // 阶段 1 有 1 段端力、阶段 2 有 2 段端力（旧索 + 新索）。
        let ids0: Vec<u32> = r.stages[0]
            .element_forces
            .iter()
            .map(|ef| ef.element_id)
            .collect();
        let ids1: Vec<u32> = r.stages[1]
            .element_forces
            .iter()
            .map(|ef| ef.element_id)
            .collect();
        assert_eq!(ids0, vec![1]);
        assert_eq!(ids1, vec![1, 2]);
    }

    /// `setCatenaryDistributedLoad` 必须把全局线荷载写入每个阶段重放的悬链线索；
    /// 两端固定的单跨索，总竖向反力 = 线荷载 × 无应力原长。
    #[test]
    fn staged_catenary_binding_applies_global_distributed_load() {
        use fem_core::staged::{
            solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
        };

        let e = 2.0e11;
        let area = 1.0e-3;
        let l_s = 10.0;
        let q = 1_000.0;
        let mut st = StagedFemModel::new_with_dim(2, 2).unwrap();
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 10.0, 0.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1]).unwrap();
        st.fix_node(2, &[0, 1]).unwrap();
        st.begin_stage(0.0).unwrap();
        st.add_catenary_cable(1, 1, 2, e, area, l_s, None).unwrap();
        st.set_catenary_distributed_load(1, 0.0, -q, 0.0, None)
            .unwrap();
        let model = st.build_stage(0).unwrap();
        let r = solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &model.0,
                loads: &model.1,
                gravity: 0.0,
            }],
            &StagedNonlinearOptions {
                max_iter: 50,
                tolerance: 1e-10,
                substeps: 4,
            },
        )
        .unwrap();
        assert!(r.converged);
        let reactions = &r.stages[0].reactions;
        let sum_y = reactions[1] + reactions[3];
        assert!((sum_y - q * l_s).abs() / (q * l_s) < 1e-9);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn version_and_tri3_and_cable_in_wasm() {
        let v = version();
        assert_eq!(v, fem_core::KERNEL_VERSION);
        assert!(!v.is_empty());

        let (e, nu, t, l, sig) = (200e9, 0.3, 0.1, 2.0, 1.0e6);
        let mut m = FemModel::new(2);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_node(3, l, l, 0.0).unwrap();
        m.add_node(4, 0.0, l, 0.0).unwrap();
        m.add_tri3(1, &[1, 2, 3], e, nu, t, false).unwrap();
        m.add_tri3(2, &[1, 3, 4], e, nu, t, false).unwrap();
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(4, &[0]).unwrap();
        m.add_load(2, 0, sig * l * t * 0.5).unwrap();
        m.add_load(3, 0, sig * l * t * 0.5).unwrap();
        let u = m.solve_static().unwrap().displacements().to_vec();
        assert!((u[2] - sig * l / e).abs() < 1e-12);

        let mut mc = FemModel::new(2);
        mc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mc.add_node(2, 5.0, 0.0, 0.0).unwrap();
        mc.add_cable(1, 1, 2, e, 1e-4, Some(-1e-3), None).unwrap();
        mc.fix_node(1, &[0, 1]).unwrap();
        mc.fix_node(2, &[1]).unwrap();
        mc.add_spring(2, 0, 1e3).unwrap();
        // 预张力 = 20 kN；施加 30 kN 拉力 ⇒ 净正伸长、左端负反力
        mc.add_load(2, 0, 30_000.0).unwrap();
        let rn = mc.solve_nonlinear(2, 20, 1e-8).unwrap();
        assert!(rn.converged());
        assert!(rn.displacements().to_vec()[2] > 0.0);
        assert!(rn.reactions().to_vec()[0] < 0.0);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn shell3_plate4_corotational_and_thermal_in_wasm() {
        let (e, nu, t, l) = (200e9, 0.3, 0.05, 2.0);
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, l, 0.0, 0.0).unwrap();
        mp.add_node(3, l, l, 0.0).unwrap();
        mp.add_node(4, 0.0, l, 0.0).unwrap();
        mp.add_plate4(1, &[1, 2, 3, 4], e, nu, t, 0.0, Some(-1000.0))
            .unwrap();
        mp.fix_node(1, &[2, 3, 4]).unwrap();
        mp.fix_node(2, &[2, 3, 4]).unwrap();
        mp.fix_node(3, &[2, 3, 4]).unwrap();
        mp.fix_node(4, &[2, 3, 4]).unwrap();
        let rp = mp.solve_static().unwrap();
        assert!(!rp.auto_constrained().to_vec().is_empty());

        let mut ms3 = FemModel::new(6);
        ms3.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms3.add_node(2, l, 0.0, 0.0).unwrap();
        ms3.add_node(3, 0.0, l, 0.0).unwrap();
        ms3.add_shell3(1, &[1, 2, 3], e, nu, t, Some(0.0), None)
            .unwrap();
        ms3.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.fix_node(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.add_load(2, 2, -100.0).unwrap();
        assert!(ms3.solve_static().unwrap().displacements().to_vec()[8] < 0.0);

        for kind in 0..3 {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, 1.0, 0.0).unwrap();
            m.add_node(4, 0.0, 1.0, 0.0).unwrap();
            match kind {
                0 => {
                    m.add_plate4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                        .unwrap();
                }
                1 => {
                    m.add_shell4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                        .unwrap();
                }
                _ => {
                    m.add_membrane4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0)
                        .unwrap();
                    m.set_shell_membrane_load(1, 1000.0, 0.0).unwrap();
                }
            }
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
            assert!(m.solve_nonlinear(2, 30, 1e-8).unwrap().converged());
        }

        // setShellTemperature + setFrameTemperature + setFrameSectionDepth + rejections
        let alpha = 1.2e-5;
        let mut ms = FemModel::new(6);
        ms.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms.add_node(2, 1.0, 0.0, 0.0).unwrap();
        ms.add_node(3, 1.0, 1.0, 0.0).unwrap();
        ms.add_node(4, 0.0, 1.0, 0.0).unwrap();
        ms.add_shell4(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, None)
            .unwrap();
        ms.set_shell_temperature(1, 25.0, 0.0, alpha).unwrap();
        ms.fix_node(1, &[0, 1, 2]).unwrap();
        ms.fix_node(2, &[1, 2]).unwrap();
        ms.fix_node(4, &[2]).unwrap();
        assert!(
            (ms.solve_static().unwrap().displacements().to_vec()[6] - alpha * 25.0).abs() < 1e-12
        );
        let err = ms.set_frame_section_depth(1, 0.3).unwrap_err();
        assert!(format!("{err:?}").contains("NOT_IMPLEMENTED"));

        let mut mf = FemModel::new(6);
        mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mf.add_node(2, 4.0, 0.0, 0.0).unwrap();
        mf.add_frame3d(
            1, 1, 2, e, 0.01, 1e-4, 2e-4, 1e-4, false, false, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None,
        )
        .unwrap();
        mf.set_frame_section_depth(1, 0.5).unwrap();
        mf.set_frame_temperature(1, 0.0, 30.0, alpha).unwrap();
        mf.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mf.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        let m_exp = e * 2e-4 * alpha * 30.0 / 0.5;
        assert!(
            (mf.solve_static().unwrap().reactions().to_vec()[4].abs() - m_exp).abs() / m_exp
                < 1e-10
        );
        for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let err = mf.set_frame_section_depth(1, bad).unwrap_err();
            assert!(format!("{err:?}").contains("INVALID_MODEL"));
        }
        let err = mf.set_frame_section_depth(99, 0.5).unwrap_err();
        assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn staged_fem_model_and_result_getters_in_wasm() {
        let err = StagedFemModel::new_with_dim(2, 3)
            .err()
            .expect("非法 dim 应返回 Err");
        assert!(format!("{err:?}").contains("INVALID_MODEL"));

        let mut st = StagedFemModel::new_with_dim(3, 2).unwrap();
        assert_eq!(st.stage_count(), 0);
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 4.0, 0.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1, 2]).unwrap();
        st.fix_node(2, &[1, 2]).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 1);
        assert_eq!(st.stage_count(), 1);
        st.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
        st.add_load(2, 0, 1000.0).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 2);
        assert_eq!(st.stage_count(), 2);

        let r = st.solve(30, 1e-10, 2).unwrap();
        assert!(r.converged());
        assert_eq!(r.dofs(), 6);
        assert_eq!(r.stage_count(), 2);
        assert_eq!(r.displacements().to_vec().len(), 12);
        assert_eq!(r.reactions().to_vec().len(), 12);
        assert_eq!(r.iterations().to_vec().len(), 2);
        assert_eq!(r.activated().to_vec(), vec![1]);
        assert_eq!(r.activated_offsets().to_vec(), vec![0, 1, 1]);
        assert_eq!(r.element_ids().to_vec(), vec![1, 1]);
        assert_eq!(r.element_force_offsets().to_vec(), vec![0, 4, 8]);
        assert_eq!(r.element_force_stage_offsets().to_vec(), vec![0, 1, 2]);
        assert_eq!(r.element_forces().to_vec().len(), 8);
        assert_eq!(r.element_force_bases().length(), 2);
        assert_eq!(r.element_force_types().length(), 2);
        assert_eq!(r.final_displacements().to_vec().len(), 6);
        assert_eq!(r.final_reactions().to_vec().len(), 6);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn transient_pdelta_buckling_and_arclength_getters_in_wasm() {
        // ---- TransientResultJs + GroundMotion ----
        let (k, mass, dt, steps) = (1000.0, 10.0, 0.005, 20);
        let mut mt = FemModel::new(1);
        mt.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mt.add_spring(1, 0, k).unwrap();
        mt.add_nodal_mass(1, 0, mass).unwrap();
        mt.add_pattern_table(1, 0, &[0.0, 1.0], &[100.0, 100.0])
            .unwrap();
        let tr = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr.time().to_vec().len(), steps as usize + 1);
        assert_eq!(tr.displacements().length(), steps + 1);
        assert_eq!(tr.velocities().length(), steps + 1);
        assert_eq!(tr.accelerations().length(), steps + 1);
        assert_eq!(tr.spring_forces().length(), steps + 1);
        assert_eq!(tr.energy().to_vec().len(), steps as usize + 1);

        mt.set_ground_motion(0, "const", -10.0, 0.0, 0.0).unwrap();
        let tr_gm = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr_gm.time().to_vec().len(), steps as usize + 1);
        mt.set_ground_motion_table(0, &[0.0, 1.0], &[-10.0, -10.0])
            .unwrap();
        let tr_gmt = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr_gmt.energy().to_vec().len(), steps as usize + 1);
        mt.clear_ground_motion();
        let tr_clr = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        let u_tab = Float64Array::from(tr.displacements().get(steps)).to_vec()[0];
        let u_clr = Float64Array::from(tr_clr.displacements().get(steps)).to_vec()[0];
        assert!((u_tab - u_clr).abs() < 1e-12);
        let err = mt.set_ground_motion(3, "const", 1.0, 0.0, 0.0).unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_OPTIONS"));

        // ---- PDeltaResultJs.iterationHistory ----
        let (e, a, i, l) = (3.0e10, 0.16, 2.133e-3, 4.0);
        let pcr = std::f64::consts::PI * std::f64::consts::PI * e * i / (4.0 * l * l);
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, 0.0, 0.0, l).unwrap();
        mp.add_frame3d(
            1,
            1,
            2,
            e,
            a,
            i,
            i,
            2.0 * i,
            false,
            false,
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
            None,
            None,
            None,
            None,
        )
        .unwrap();
        mp.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mp.add_load(2, 0, 10000.0).unwrap();
        mp.add_load(2, 2, -0.5 * pcr).unwrap();
        let pd = mp.solve_p_delta(0, 1e-10).unwrap();
        assert!(pd.converged());
        assert_eq!(
            pd.iteration_history().to_vec().len(),
            pd.iterations() as usize
        );

        // ---- BucklingResultJs.modes ----
        let mut mb = FemModel::new(6);
        for k_i in 0..=6u32 {
            mb.add_node(k_i + 1, l * k_i as f64 / 6.0, 0.0, 0.0)
                .unwrap();
        }
        for k_i in 1..=6u32 {
            mb.add_frame3d(
                k_i,
                k_i,
                k_i + 1,
                e,
                a,
                i,
                i,
                2.0 * i,
                false,
                false,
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
                None,
                None,
                None,
                None,
            )
            .unwrap();
        }
        mb.fix_node(1, &[0, 1, 2, 3]).unwrap();
        mb.fix_node(7, &[1, 2]).unwrap();
        mb.add_load(7, 0, -1000.0).unwrap();
        let bk = mb.solve_buckling_js(2).unwrap();
        assert!(bk.converged());
        assert!(bk.iterations() > 0);
        assert!(!bk.factors().to_vec().is_empty());
        assert!(bk.modes().length() >= 1);
        assert_eq!(
            Float64Array::from(bk.modes().get(0)).to_vec().len(),
            mb.n_dofs() as usize
        );

        // ---- ArcLengthResultJs.{limitPoints, totalMs} ----
        let mut ma = FemModel::new(2);
        ma.add_node(1, -2.0, 0.0, 0.0).unwrap();
        ma.add_node(2, 0.0, 0.1, 0.0).unwrap();
        ma.add_node(3, 2.0, 0.0, 0.0).unwrap();
        ma.add_truss_corotational(1, 1, 2, 200e9, 1e-4, None)
            .unwrap();
        ma.add_truss_corotational(2, 2, 3, 200e9, 1e-4, None)
            .unwrap();
        ma.fix_node(1, &[0, 1]).unwrap();
        ma.fix_node(3, &[0, 1]).unwrap();
        ma.fix_node(2, &[0]).unwrap();
        ma.add_load(2, 1, -1.0e4).unwrap();
        let arc = ma.solve_arc_length(30, 40, 1e-8, 0.15).unwrap();
        assert!(!arc.limit_points().to_vec().is_empty());
        assert!(arc.total_ms().is_finite() && arc.total_ms() >= 0.0);
        assert!(arc.instability_detected());
        assert_eq!(arc.point_count(), arc.steps() + 1);
        assert_eq!(arc.dofs_per_point(), 6);
        assert_eq!(
            arc.load_factors().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.displacements().to_vec().len(),
            (arc.point_count() * 6) as usize
        );
        assert_eq!(
            arc.displacement_norms().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.point_iterations().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.negative_pivots().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(arc.arc_lengths().to_vec().len(), arc.steps() as usize);
        assert!(arc.arc_scale() > 0.0 && arc.initial_radius() > 0.0);
        assert_eq!(arc.final_displacements().to_vec().len(), 6);
        assert_eq!(arc.final_reactions().to_vec().len(), 6);
        assert_eq!(arc.final_spring_forces().to_vec().len(), 6);
        assert_eq!(arc.final_element_ids().to_vec(), vec![1, 2]);
        assert_eq!(arc.final_element_force_offsets().to_vec(), vec![0, 4, 8]);
        assert_eq!(arc.final_element_forces().to_vec().len(), 8);
        let _ = (
            arc.failed_attempts(),
            arc.retried_steps(),
            arc.iterations(),
            arc.failure(),
        );
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn parse_influence_responses_and_parse_convoy_rejections_in_wasm() {
        let obj_with = |entries: &[(&str, JsValue)]| -> JsValue {
            let o = js_sys::Object::new();
            for (k, v) in entries {
                let _ = js_sys::Reflect::set(&o, &JsValue::from_str(k), v);
            }
            o.into()
        };
        let arr_of = |items: Vec<JsValue>| -> JsValue {
            let a = js_sys::Array::new();
            for v in items {
                a.push(&v);
            }
            a.into()
        };

        // parse_influence_responses invalid cases
        assert!(parse_influence_responses(&JsValue::NULL).is_err());
        assert!(parse_influence_responses(&JsValue::UNDEFINED).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::NULL])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::UNDEFINED])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::from_f64(1.0)])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[(
            "kind",
            JsValue::from_f64(1.0)
        )])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[(
            "kind",
            JsValue::from_str("bad")
        )])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("displacement")),
            ("node", JsValue::NULL),
            ("comp", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("reaction")),
            ("node", JsValue::from_f64(-1.0)),
            ("comp", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("endForce")),
            ("element", JsValue::from_f64(1.5)),
            ("index", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("endForce")),
            ("element", JsValue::from_f64(1.0)),
            ("index", JsValue::from_f64(f64::NAN)),
        ])]))
        .is_err());

        // parse_convoy invalid cases
        assert!(parse_convoy(&JsValue::NULL).is_err());
        assert!(parse_convoy(&arr_of(vec![JsValue::from_str("bad")])).is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![JsValue::from_f64(0.0)])])).is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::UNDEFINED,
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(-1.0),
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.5),
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_str("1")
        ])]))
        .is_err());

        // solve_moving_envelope_js rejects NaN magnitude
        let mut m = FemModel::new(3);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 5.0, 0.0, 0.0).unwrap();
        m.add_frame2d(1, 1, 2, 200e9, 0.01, 1e-4, false, false, None, None)
            .unwrap();
        m.fix_node(1, &[0, 1, 2]).unwrap();
        let ok_resp = arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("displacement")),
            ("node", JsValue::from_f64(2.0)),
            ("comp", JsValue::from_f64(1.0)),
        ])]);
        let bad_convoy = arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_f64(f64::NAN),
        ])]);
        let err = m
            .solve_moving_envelope_js(&[1, 2], 1, -1.0, bad_convoy, ok_resp.clone(), None)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));

        // non-finite gravity rejections
        let err_sg = match m.solve_static_with_gravity(f64::NAN) {
            Err(e) => e,
            Ok(_) => panic!("solve_static_with_gravity(NaN) should return Err"),
        };
        assert!(format!("{err_sg:?}").contains("INVALID_MODEL"));
        let err_ig = m
            .solve_influence_lines_js(&[1, 2], 1, -1.0, ok_resp.clone(), Some(f64::NAN))
            .unwrap_err();
        assert!(format!("{err_ig:?}").contains("INVALID_MODEL"));
        let ok_convoy = arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_f64(1.0),
        ])]);
        let err_eg = m
            .solve_moving_envelope_js(&[1, 2], 1, -1.0, ok_convoy, ok_resp, Some(f64::INFINITY))
            .unwrap_err();
        assert!(format!("{err_eg:?}").contains("INVALID_MODEL"));
    }

    #[test]
    fn catenary_cable_wasm_api_solves_and_samples() {
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        let e: f64 = 2.0e11;
        let a: f64 = 1.0e-3;
        let q: f64 = 1_000.0;
        let l_s_total: f64 = 102.0;
        let h_true: f64 = 120_000.0;
        let v: f64 = 0.5 * q * l_s_total;
        let l_span = (2.0 * h_true / q) * (v / h_true).asinh() + h_true * l_s_total / (e * a);
        let sag_true = (h_true / q) * ((v / h_true).hypot(1.0) - 1.0)
            + q * l_s_total * l_s_total / (8.0 * e * a);

        let mut m = FemModel::new(2);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 0.5 * l_span, 0.0, 0.0).unwrap();
        m.add_node(3, l_span, 0.0, 0.0).unwrap();
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(3, &[0, 1]).unwrap();
        m.add_catenary_cable(
            1,
            1,
            2,
            e,
            a,
            0.5 * l_s_total,
            Some(7850.0),
            Some(0.0),
            Some(-q),
            None,
        )
        .unwrap();
        m.add_catenary_cable_from_strain(
            2,
            2,
            3,
            e,
            a,
            l_s_total / l_span - 1.0,
            Some(7850.0),
            None,
            None,
            None,
        )
        .unwrap();
        m.set_catenary_distributed_load(2, 0.0, -q, 0.0, Some(true))
            .unwrap();

        let opts = NonlinearOptions {
            load_steps: 10,
            max_iter: 50,
            tol: 1e-11,
            energy_tol: 1e-12,
            max_cutbacks: 8,
        };
        let res = solve_static_nonlinear(&m.inner, &m.loads, &opts).unwrap();
        assert!(res.converged);
        let mid_uy = res.displacements[3];
        assert!((-mid_uy - sag_true).abs() / sag_true < 1e-9);
        let cats = m.inner.catenary_results(&res.displacements).unwrap();
        assert_eq!(cats.len(), 2);
        let pts = m
            .inner
            .sample_catenary_points(1, &res.displacements, 5)
            .unwrap();
        assert_eq!(pts.len(), 5);
        assert!((pts[4][1] - mid_uy).abs() < 1e-12);
    }

    #[test]
    fn catenary_advanced_load_bindings_and_linear_solve() {
        let mut m = FemModel::new(3);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 10.0, 0.0, 0.0).unwrap();
        m.fix_node(1, &[0, 1, 2]).unwrap();
        m.fix_node(2, &[0, 1, 2]).unwrap();
        m.add_catenary_cable(1, 1, 2, 2.0e11, 1.0e-3, 10.0, None, None, None, None)
            .unwrap();
        m.clear_catenary_line_loads(1).unwrap();
        m.add_catenary_line_load(1, false, 0.0, 0.0, -1_000.0, 0.0, 0.0, -2_000.0, Some(true))
            .unwrap();
        m.clear_catenary_point_loads(1).unwrap();
        m.add_catenary_point_load(1, 0.5, false, 0.0, 0.0, -5_000.0, Some(true))
            .unwrap();
        m.set_catenary_temperature(1, -50.0, 1.2e-5).unwrap();
        m.set_catenary_initial_strain_load(1, -1.0e-4).unwrap();

        let result = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        // 两端全固定：竖向反力之和 = 梯形总荷载 + 索内集中力 = 20000。
        let total_z = (1_000.0 + 2_000.0) / 2.0 * 10.0 + 5_000.0;
        let sum_z = result.reactions[2] + result.reactions[5];
        assert!(
            (sum_z - total_z).abs() < 1e-6 * total_z,
            "reaction sum {sum_z} vs expected {total_z}"
        );

        // addShell3 可省略 density（None -> 0.0）
        let mut ms = FemModel::new(6);
        ms.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms.add_node(2, 1.0, 0.0, 0.0).unwrap();
        ms.add_node(3, 0.0, 1.0, 0.0).unwrap();
        ms.add_shell3(1, &[1, 2, 3], 30e9, 0.2, 0.1, None, None)
            .unwrap();
        ms.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms.add_load(3, 2, -10.0).unwrap();
        assert!(fem_core::analysis::solve_linear(&ms.inner, &ms.loads).is_ok());

        // catenary_results_at 按指定 λ 求端力并自动还原 load_factor = 1.0
        let lam_res = m
            .inner
            .catenary_results_at(&result.displacements, 0.5)
            .unwrap();
        let lam_sum_z = lam_res[0].response.end_force_1[2] + lam_res[0].response.end_force_2[2];
        assert!(
            (lam_sum_z - 0.5 * total_z).abs() < 1e-6 * total_z,
            "at lambda=0.5 sum_z={lam_sum_z} vs {}",
            0.5 * total_z
        );
        let restored = m.inner.catenary_results(&result.displacements).unwrap();
        let restored_sum_z =
            restored[0].response.end_force_1[2] + restored[0].response.end_force_2[2];
        assert!((restored_sum_z - total_z).abs() < 1e-6 * total_z);

        // StagedFemModel 支持悬链线与壳高级荷载/正交材料
        let mut st = crate::staged::StagedFemModel::new(6);
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 10.0, 0.0, 0.0).unwrap();
        st.add_node(3, 0.0, 2.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        st.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        st.begin_stage(0.0).unwrap();
        st.add_catenary_cable(1, 1, 3, 2.0e11, 1.0e-3, 1.99, None)
            .unwrap();
        st.add_catenary_line_load(1, false, 0.0, 0.0, -100.0, 0.0, 0.0, -200.0, Some(true))
            .unwrap();
        st.add_catenary_point_load(1, 0.5, false, 0.0, 0.0, -500.0, Some(true))
            .unwrap();
        st.set_catenary_temperature(1, -20.0, 1.2e-5).unwrap();
        st.set_catenary_initial_strain_load(1, -1.0e-4).unwrap();
        st.add_shell3(2, &[1, 2, 3], 30e9, 0.2, 0.2, 0.0, None)
            .unwrap();
        st.set_shell_temperature(2, 10.0, 0.0, 1.0e-5).unwrap();
        st.set_element_initial_strain_2d(2, -1.0e-4, 0.0, 0.0)
            .unwrap();
        st.set_element_orthotropic_2d(
            2, 30e9, 20e9, 0.2, 10e9, 0.0, None, None, None, None, None, None, None,
        )
        .unwrap();
        let (stage_model, stage_loads) = st.build_stage(0).unwrap();
        let sr = fem_core::staged::solve_staged_nonlinear(
            &[fem_core::staged::StagedNonlinearStage {
                model: &stage_model,
                loads: &stage_loads,
                gravity: 0.0,
            }],
            &fem_core::staged::StagedNonlinearOptions::default(),
        )
        .unwrap();
        assert!(sr.converged);
    }
}
