mod common;

use common::assert_rel;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::{ElemCtx, Element};
use fem_core::material::{J2State, PlasticJ2};

fn unit_cube_coords() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
}

fn mises(s: &[f64; 6]) -> f64 {
    let p = (s[0] + s[1] + s[2]) / 3.0;
    let (s0, s1, s2) = (s[0] - p, s[1] - p, s[2] - p);
    let s2_sum = s0 * s0 + s1 * s1 + s2 * s2 + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
    (1.5 * s2_sum).sqrt()
}

#[test]
fn uniform_strain_internal_force_elastic() {
    let coords = unit_cube_coords();
    let dof_index: Vec<usize> = (0..24).collect();
    let el = Hex8J2::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 200e9, 0.3, 235e6, 2e9);
    // 单轴应变状态（弹性段）：εz = 1e-4 < εy, εx=εy=0
    let mut u = vec![0.0f64; 24];
    for i in 0..8 {
        u[3 * i + 2] = 1e-4 * coords[i][2];
    }
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    el.set_trial(&ctx).unwrap();
    let (_, f) = el.tangent(&ctx).unwrap();
    let top: f64 = [14, 17, 20, 23].iter().map(|&i| f[i]).sum();
    let sz = 0.7 * 200e9 / (1.3 * 0.4) * 1e-4;
    assert_rel(top, sz, 1e-9, "弹性段顶面 z 内力");
    for gp_ep in el.plastic_strain() {
        assert_eq!(gp_ep, 0.0, "弹性段等效塑性应变必须为 0");
    }
}

/// 超过屈服应变后验证 J2 径向返回映射、硬化模量 H、应力软化（|σ| < E·ε）与屈服面残差。
#[test]
fn j2_plastic_yield_and_return_mapping_element_level() {
    let (e, nu, fy, h) = (200e9, 0.3, 235e6, 2e9);
    let eps_y = fy / e;
    let eps_z = 10.0 * eps_y; // 远超屈服应变
    assert!(eps_z > eps_y);

    // 1) 材料层径向返回映射：等向硬化 H > 0 与理想塑性 H = 0
    for &hard in &[h, 0.0] {
        let mat = PlasticJ2::new(e, nu, fy, hard);
        let sigma_analytic = e * (fy + hard * eps_z) / (e + hard);
        let eps_p_analytic = (sigma_analytic - fy) / hard.max(1e-30);
        let eps_el = sigma_analytic / e;
        let eps_p_expected = if hard == 0.0 {
            eps_z - fy / e
        } else {
            eps_p_analytic
        };
        let lateral = -nu * eps_el - 0.5 * eps_p_expected;
        let strain = [lateral, lateral, eps_z, 0.0, 0.0, 0.0];

        let (sig, _dep, next_state) = mat.return_map(&strain, &J2State::default());
        assert!(next_state.eps_p > 0.0, "H={hard}: 屈服后 eps_p 必须大于 0");
        assert_rel(
            next_state.eps_p,
            eps_p_expected,
            1e-9,
            &format!("H={hard} 等效塑性应变"),
        );
        assert!(
            sig[2].abs() < e * eps_z,
            "H={hard}: 塑性屈服后 |σz|={:.6e} 必须小于弹性试探 E·ε={:.6e}",
            sig[2].abs(),
            e * eps_z
        );
        assert_rel(
            sig[2],
            sigma_analytic,
            1e-9,
            &format!("H={hard} 单轴屈服应力"),
        );

        // 屈服面残差检查：|q(σ) - (fy + H·εp)| ≈ 0
        let q = mises(&sig);
        let yield_surface = fy + hard * next_state.eps_p;
        let residual = (q - yield_surface).abs();
        assert!(
            residual <= 1e-8 * fy,
            "H={hard}: 塑性屈服残差过大 {residual:.3e}"
        );

        // 2) 单元层 Hex8J2 一致性：内力 = σz·A，Gauss 应力/塑性应变与材料一致
        let coords = unit_cube_coords();
        let dof_index: Vec<usize> = (0..24).collect();
        let mut u = vec![0.0f64; 24];
        for (i, p) in coords.iter().enumerate() {
            u[3 * i] = lateral * p[0];
            u[3 * i + 1] = lateral * p[1];
            u[3 * i + 2] = eps_z * p[2];
        }
        let el = Hex8J2::new(1, [1, 2, 3, 4, 5, 6, 7, 8], e, nu, fy, hard);
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dof_index,
        };
        el.set_trial(&ctx).unwrap();
        let (_, f) = el.tangent(&ctx).unwrap();

        let top: f64 = [14, 17, 20, 23].iter().map(|&i| f[i]).sum();
        assert_rel(top, sig[2], 1e-9, &format!("H={hard} Hex8J2 顶面内力"));
        // 单元自平衡：Σf_x = Σf_y = Σf_z = 0
        for comp in 0..3 {
            let sum_f: f64 = (0..8).map(|n| f[3 * n + comp]).sum();
            assert!(
                sum_f.abs() <= 1e-8 * fy,
                "H={hard}: 单元分量 {comp} 内力不平衡 {sum_f:.3e}"
            );
        }
        for (gp, (&gs, &gep)) in el
            .gauss_stresses()
            .iter()
            .zip(el.plastic_strain().iter())
            .enumerate()
        {
            assert_rel(gs[2], sig[2], 1e-9, &format!("GP{gp} σz"));
            assert_rel(gep, next_state.eps_p, 1e-9, &format!("GP{gp} εp"));
            let g_res = (mises(&gs) - (fy + hard * gep)).abs();
            assert!(g_res <= 1e-8 * fy, "GP{gp} 屈服残差 {g_res:.3e}");
        }
    }
}
