//! P5b 三维 J2 塑性（Hex8J2 + Newton）验证。
//!
//! 单轴拉伸块：超过屈服后，位移应满足
//!
//! ```text
//!   εp = (σ − σy)/H ,  ε = σ/E + εp ,  u = ε·L
//! ```
//!
//! 且各 Gauss 点的等效塑性应变应均匀、等于 εp。

mod common;

use common::{assert_rel, nl_opts};
use fem_core::analysis::Loads;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, solve_static_nonlinear_from};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const FY: f64 = 235e6;
const H: f64 = 2e9;

/// 构造 1×1×1 的单轴块（边界条件消除刚体平动/转动且不抑制侧向收缩）。
fn uniaxial_block(h: f64) -> Model {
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
    m.add_element(Box::new(Hex8J2::new(
        1,
        [1, 2, 3, 4, 5, 6, 7, 8],
        E,
        NU,
        FY,
        h,
    )))
    .unwrap();
    // 底面 z 固定；节点 1,2,5 消除刚体平动/转动，均匀单轴应力下反力为 0
    for n in 1..=4u32 {
        m.fix(n, &[2]).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m.fix(5, &[0, 1]).unwrap();
    m
}

/// 弹性段：小载荷应与解析线弹性一致。
#[test]
fn j2_block_elastic_range() {
    let m = uniaxial_block(H);
    let sigma = 100e6; // < 235 MPa
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), sigma / 4.0);
    }
    let r = solve_static_nonlinear(&m, &loads, &nl_opts(1, 30)).unwrap();
    assert!(r.converged);
    let u_expect = sigma / E * 1.0;
    let mut sum = 0.0;
    for n in 5..=8u32 {
        sum += r.displacements[(n as usize - 1) * 3 + 2];
    }
    assert_rel(sum / 4.0, u_expect, 1e-6, "弹性段位移");
    let stresses = m.solid_stresses(&r.displacements).unwrap();
    for p in &stresses[0].points {
        assert_eq!(p.equivalent_plastic_strain, Some(0.0));
    }
}

/// 塑性段（力控制 + 位移控制 + 弹性卸载）：验证硬化的单轴解与塑性不可压。
#[test]
fn j2_block_plastic_range_hardening_and_unloading() {
    // 1) 力控制：σ = 300 MPa > fy = 235 MPa
    let m_force = uniaxial_block(H);
    let sigma_target = 300e6;
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), sigma_target / 4.0);
    }
    let rf = solve_static_nonlinear(&m_force, &loads, &nl_opts(10, 40)).unwrap();
    assert!(rf.converged, "塑性力控制未收敛");

    let eps_p_expect = (sigma_target - FY) / H;
    let eps_z_expect = sigma_target / E + eps_p_expect;
    assert!(
        sigma_target < E * eps_z_expect,
        "屈服后应力必须低于弹性试探"
    );
    for n in 5..=8u32 {
        assert_rel(
            rf.displacements[(n as usize - 1) * 3 + 2],
            eps_z_expect,
            1e-5,
            &format!("力控制节点 {n} 轴向位移"),
        );
    }
    let stresses_f = m_force.solid_stresses(&rf.displacements).unwrap();
    for (gp, pt) in stresses_f[0].points.iter().enumerate() {
        assert_rel(
            pt.sigma[2],
            sigma_target,
            1e-6,
            &format!("力控制 GP{gp} σzz"),
        );
        assert_rel(
            pt.equivalent_plastic_strain.unwrap(),
            eps_p_expect,
            1e-5,
            &format!("力控制 GP{gp} εp"),
        );
    }

    // 2) 位移控制：εz = 0.02 >> fy/E，检验 σ = E(fy + H·ε)/(E + H)、侧向不可压与弹性卸载
    let mut m_disp = uniaxial_block(H);
    let eps_z = 0.02;
    for n in 5..=8u32 {
        m_disp.prescribe(n, 2, eps_z).unwrap();
    }
    let rd = solve_static_nonlinear(&m_disp, &Loads::new(), &nl_opts(5, 40)).unwrap();
    assert!(rd.converged, "塑性位移控制未收敛");

    let sigma_d = E * (FY + H * eps_z) / (E + H);
    let eps_p_d = (sigma_d - FY) / H;
    assert!(sigma_d < E * eps_z);

    // 顶面反力之和 = σ_d · A
    let top_rz: f64 = (5..=8u32)
        .map(|n| rd.reactions[(n as usize - 1) * 3 + 2])
        .sum();
    assert_rel(top_rz, sigma_d, 1e-5, "位移控制顶面总反力");

    // 塑性不可压（ν_p = 0.5）：侧向应变 = -ν·σ/E - 0.5·εp
    let lat_expect = -NU * (sigma_d / E) - 0.5 * eps_p_d;
    assert_rel(
        rd.displacements[3],
        lat_expect,
        1e-5,
        "侧向收缩（node 2 ux）",
    );

    let stresses_d = m_disp.solid_stresses(&rd.displacements).unwrap();
    for (gp, pt) in stresses_d[0].points.iter().enumerate() {
        assert_rel(pt.sigma[2], sigma_d, 1e-5, &format!("位移控制 GP{gp} σzz"));
        assert_rel(
            pt.von_mises,
            FY + H * eps_p_d,
            1e-5,
            &format!("GP{gp} 屈服面"),
        );
        assert_rel(
            pt.equivalent_plastic_strain.unwrap(),
            eps_p_d,
            1e-4,
            &format!("位移控制 GP{gp} εp"),
        );
    }

    // 弹性卸载：εz 回退 Δε = -1e-3，εp 保持不变、斜率回到 E
    let eps_unload = eps_z - 1.0e-3;
    for n in 5..=8u32 {
        m_disp.prescribe(n, 2, eps_unload).unwrap();
    }
    let ru =
        solve_static_nonlinear_from(&m_disp, &Loads::new(), &rd.displacements, &nl_opts(2, 40))
            .unwrap();
    assert!(ru.converged);
    let stresses_u = m_disp.solid_stresses(&ru.displacements).unwrap();
    assert_rel(
        stresses_u[0].centroid.sigma[2],
        sigma_d - E * 1.0e-3,
        1e-5,
        "弹性卸载应力",
    );
    assert_rel(
        stresses_u[0].centroid.equivalent_plastic_strain.unwrap(),
        eps_p_d,
        1e-12,
        "卸载不新增塑性应变",
    );
}
