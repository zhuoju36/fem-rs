//! Stage 2：一维单元正交剪切解耦与双模量拉压异性端到端测试。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::material::BimodularElastic1D;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

/// 正交各向异性 3D Timoshenko 悬臂梁：`G_y`、`G_z`、`G_torsion` 互不干扰，精确匹配各自方向解析解。
#[test]
fn frame3d_ortho_shear_decouples_y_z_and_torsion() {
    let l = 2.0_f64;
    let e = 12e9_f64;
    let nu = 0.3_f64;
    let (b, h) = (0.2_f64, 0.4_f64);
    let a = b * h;
    let iy = h * b.powi(3) / 12.0; // 绕 v(y) 弯曲（w 向挠度）
    let iz = b * h.powi(3) / 12.0; // 绕 w(z) 弯曲（v 向挠度）
    let j = 0.0005_f64;
    let (as_y, as_z) = ((5.0 / 6.0) * a, (5.0 / 6.0) * a);

    // 三个刻意差异悬殊的剪切模量，确保任何混用都会立刻暴露大误差
    let g_y = 0.4e9_f64;
    let g_z = 2.4e9_f64;
    let g_t = 0.8e9_f64;

    // 沿全局 +X 布置悬臂梁：按 SAP2000 (u, v, w) 规则，u = +X，v(局部 y) = +Z，w(局部 z) = -Y
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let elem = Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
        .with_shear_areas(as_y, as_z)
        .with_ortho_shear(g_y, g_z, g_t);
    m.add_element(Box::new(elem)).unwrap();

    // 1. 全局 +Z (= 局部 +v / y) 向集中力：只用 E·Iz 与 G_y·A_sy
    let pv = 10_000.0_f64;
    let mut lv = Loads::new();
    lv.insert((2, 2), pv);
    let rv = solve_linear(&m, &lv).unwrap();
    let dv_actual = rv.displacements[6 + 2];
    let dv_exact = pv * l.powi(3) / (3.0 * e * iz) + pv * l / (g_y * as_y);
    assert!(
        (dv_actual - dv_exact).abs() / dv_exact < 1e-12,
        "local v (+Z) deflection: got {dv_actual:.9e}, exact {dv_exact:.9e}"
    );

    // 2. 全局 +Y (= 局部 -w / -z) 向集中力：只用 E·Iy 与 G_z·A_sz
    let pw = 8_000.0_f64;
    let mut lw = Loads::new();
    lw.insert((2, 1), pw);
    let rw = solve_linear(&m, &lw).unwrap();
    let dw_actual = rw.displacements[6 + 1];
    let dw_exact = pw * l.powi(3) / (3.0 * e * iy) + pw * l / (g_z * as_z);
    assert!(
        (dw_actual - dw_exact).abs() / dw_exact < 1e-12,
        "local w (-Y) deflection: got {dw_actual:.9e}, exact {dw_exact:.9e}"
    );

    // 3. 绕 X (u) 扭矩：只用 G_t·J
    let mx = 500.0_f64;
    let mut lt = Loads::new();
    lt.insert((2, 3), mx);
    let rt = solve_linear(&m, &lt).unwrap();
    let rx_actual = rt.displacements[6 + 3];
    let rx_exact = mx * l / (g_t * j);
    assert!(
        (rx_actual - rx_exact).abs() / rx_exact < 1e-12,
        "torsion rx: got {rx_actual:.9e}, exact {rx_exact:.9e}"
    );
}

/// `Frame3D` 非对称截面 (`Iyz != 0`) 耦合弯曲路径下正交剪切同样保持对称与一致。
#[test]
fn frame3d_coupled_iyz_with_ortho_shear_validates_and_solves() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let e = 20e9;
    let elem = Frame3D::new(1, [1, 2], e, 0.25, 0.04, 2e-4, 4e-4, 1e-4)
        .with_iyz(1.0e-4)
        .with_ortho_shear(1.0e9, 3.0e9, 1.5e9);
    m.add_element(Box::new(elem)).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), 5_000.0);
    let res = solve_linear(&m, &loads).unwrap();
    // Iyz != 0 会诱发面外 w 耦合挠度
    assert!(res.displacements[6 + 1].abs() > 1e-4);
    assert!(res.displacements[6 + 2].abs() > 1e-5);
}

/// `Frame3DCorotational` 显式覆盖扭转剪切模量 `G_t`：不随 `nu` 锁死为 `E/(2(1+ν))`。
#[test]
fn frame3d_corotational_ortho_torsion_modulus_decouples_from_nu() {
    let l = 2.0;
    let e = 20e9;
    let g_t = 1.2e9; // 远低于 E/(2*1.3)=7.69e9

    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let elem =
        Frame3DCorotational::new(1, [1, 2], e, 0.3, 0.04, 1e-4, 1e-4, 1e-4).with_shear_modulus(g_t);
    m.add_element(Box::new(elem)).unwrap();

    let mx = 10_000.0;
    let mut loads = Loads::new();
    loads.insert((2, 3), mx);
    let res = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
    let rx_actual = res.displacements[6 + 3];
    let rx_exact = mx * l / (g_t * 1e-4);
    assert!(
        (rx_actual - rx_exact).abs() / rx_exact < 1e-5,
        "corotational torsion rx: got {rx_actual:.6e}, exact {rx_exact:.6e}"
    );
}

/// 一维双模量桁架：相同荷载大小下受拉按 `E_t`、受压按 `E_c` 给出不同刚度与位移。
#[test]
fn truss_bimodular_asymmetric_tension_compression() {
    let solve_axial = |force: f64| -> f64 {
        let mut m = Model::new(2);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1]).unwrap();
        m.fix(2, &[1]).unwrap();
        let mat = BimodularElastic1D::try_new(200e9, 50e9).unwrap();
        m.add_element(Box::new(TrussPlastic::new(
            1,
            [1, 2],
            1e-4,
            Box::new(mat),
            2,
        )))
        .unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 0), force);
        solve_static_nonlinear(&m, &loads, &NonlinearOptions::default())
            .unwrap()
            .displacements[2]
    };

    let p = 10_000.0;
    let u_tens = solve_axial(p);
    let u_comp = solve_axial(-p);
    let u_tens_exact = p * 2.0 / (200e9 * 1e-4);
    let u_comp_exact = -p * 2.0 / (50e9 * 1e-4);

    assert!((u_tens - u_tens_exact).abs() / u_tens_exact < 1e-10);
    assert!((u_comp - u_comp_exact).abs() / u_comp_exact.abs() < 1e-10);
    // 压缩刚度仅为拉伸的 1/4，故压缩短量应精确为拉伸长量的 4 倍
    assert!((u_comp.abs() / u_tens - 4.0).abs() < 1e-10);
}

/// 非法负值/非有限值正交剪切模量必须被 `validate_model` 显式拒绝。
#[test]
fn frame3d_rejects_invalid_ortho_shear_moduli() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [1.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let bad =
        Frame3D::new(1, [1, 2], 20e9, 0.3, 0.01, 1e-5, 1e-5, 1e-5).with_ortho_shear(-1e9, 1e9, 1e9);
    assert!(m.add_element(Box::new(bad)).is_err());
}
