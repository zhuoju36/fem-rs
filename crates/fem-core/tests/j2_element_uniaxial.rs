mod common;

use common::{assert_rel, nl_opts};
use fem_core::analysis::Loads;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::solve_static_nonlinear;

/// 把解析单轴应变场喂给单元，检查内力是否等于 σ·A。
#[test]
fn j2_element_uniaxial_strain_field() {
    let (e, nu, fy, h) = (200e9, 0.3, 235e6, 2e9);
    let sigma = 300e6;
    let eps_p = (sigma - fy) / h;
    let eps_el = sigma / e;
    let eps_z = eps_el + eps_p;
    let lateral = -nu * eps_el - 0.5 * eps_p;

    let coords: Vec<[f64; 3]> = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let dof_index: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        u[3 * i] = lateral * p[0];
        u[3 * i + 1] = lateral * p[1];
        u[3 * i + 2] = eps_z * p[2];
    }

    let el = Hex8J2::new(1, [1, 2, 3, 4, 5, 6, 7, 8], e, nu, fy, h);
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dof_index,
    };
    el.set_trial(&ctx).unwrap();
    let (_, f) = el.tangent(&ctx).unwrap();
    let stresses = el.gauss_stresses();
    let eps_ps = el.plastic_strain();
    for (gp, (&gs, &gep)) in stresses.iter().zip(eps_ps.iter()).enumerate() {
        assert_rel(gs[2], sigma, 1e-9, &format!("GP{gp} σz"));
        assert_rel(gep, eps_p, 1e-9, &format!("GP{gp} εp"));
    }
    assert!(sigma < e * eps_z);

    let top: f64 = [14usize, 17, 20, 23].iter().map(|&i| f[i]).sum();
    assert_rel(top, sigma, 1e-9, "top force vs analytic σ·A");
}

/// 真实 `solve_static_nonlinear` 下的 J2 单轴屈服与等向硬化（H > 0 与 H = 0）验证。
#[test]
fn j2_solve_static_nonlinear_uniaxial_yield_and_hardening() {
    let (e, nu, fy) = (200e9, 0.3, 235e6);
    let build = |h: f64, eps_target: f64| {
        let mut m = Model::new(3);
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        m.add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], e, nu, fy, h)
            .unwrap();
        for n in 1..=4u32 {
            m.fix(n, &[2]).unwrap();
        }
        m.fix(1, &[0, 1]).unwrap();
        m.fix(2, &[1]).unwrap();
        m.fix(5, &[0, 1]).unwrap();
        for n in 5..=8u32 {
            m.prescribe(n, 2, eps_target).unwrap();
        }
        m
    };

    // 1) 等向硬化 H = 2 GPa，分 10 步加载至 ε = 5e-3（跨过屈服应变 1.175e-3）
    let h = 2e9;
    let eps_target = 5.0e-3;
    let m_hard = build(h, eps_target);
    let r_hard = solve_static_nonlinear(&m_hard, &Loads::new(), &nl_opts(10, 40)).unwrap();
    assert!(r_hard.converged);
    assert_eq!(r_hard.step_history.len(), 10);

    // 检验第 1 步（ε = 5e-4 < εy）侧向收缩为纯弹性泊松比 -ν·ε，末步进入塑性硬化（ν_p = 0.5）
    let s1 = &r_hard.step_history[0];
    let eps_step1 = s1.load_factor * eps_target;
    assert_rel(
        s1.displacements[3],
        -nu * eps_step1,
        1e-8,
        "第1步弹性段侧向收缩 -ν·ε",
    );

    let sigma_hard = e * (fy + h * eps_target) / (e + h);
    let eps_p_hard = (sigma_hard - fy) / h;
    let top_rz: f64 = (5..=8u32)
        .map(|n| r_hard.reactions[(n as usize - 1) * 3 + 2])
        .sum();
    assert_rel(top_rz, sigma_hard, 1e-5, "末步等向硬化应力");
    let ss_hard = m_hard.solid_stresses(&r_hard.displacements).unwrap();
    assert_rel(
        ss_hard[0].centroid.equivalent_plastic_strain.unwrap(),
        eps_p_hard,
        1e-4,
        "等向硬化 εp",
    );

    // 2) 理想塑性 H = 0，加载至 ε = 5e-3，应力精确保持在屈服平台 σ = fy
    let m_ideal = build(0.0, eps_target);
    let r_ideal = solve_static_nonlinear(&m_ideal, &Loads::new(), &nl_opts(10, 40)).unwrap();
    assert!(r_ideal.converged);
    let top_rz_ideal: f64 = (5..=8u32)
        .map(|n| r_ideal.reactions[(n as usize - 1) * 3 + 2])
        .sum();
    assert_rel(top_rz_ideal, fy, 1e-5, "理想塑性平台 σ = fy");
    let ss_ideal = m_ideal.solid_stresses(&r_ideal.displacements).unwrap();
    assert_rel(
        ss_ideal[0].centroid.equivalent_plastic_strain.unwrap(),
        eps_target - fy / e,
        1e-4,
        "理想塑性 εp = ε - fy/E",
    );
}
