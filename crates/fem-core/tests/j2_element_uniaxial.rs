use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::{ElemCtx, Element};

/// 把解析单轴应变场喂给单元，检查内力是否等于 σ·A。
///
/// **结论（已通过）**：同样的应变场
/// * 材料层 `PlasticJ2::return_map` → σ_z = 3.000000e8
/// * 单元层 `Hex8J2` → 顶面内力 = **3.000000e8**，与解析 σ·A 完全一致
///
/// （早期曾得到 3e8/√3，根因是**本测试手写的节点坐标顺序与六面体标准顺序不符**，
///  形成自交畸变单元；应变仍是线性的所以看不出来，内力却完全错误。
///  教训：单元测试的坐标必须与单元约定的节点顺序一致。）
#[test]
fn j2_element_uniaxial_strain_field() {
    let (e, nu, fy, h) = (200e9, 0.3, 235e6, 2e9);
    let sigma = 300e6;
    let eps_p = (sigma - fy) / h;
    let eps_el = sigma / e;
    let eps_z = eps_el + eps_p;
    let lateral = -nu * eps_el - 0.5 * eps_p;

    // ⚠️ 必须用六面体的标准节点顺序（底面逆时针 4 个 + 顶面 4 个），
    // 用 (i&1, i/2&1, i/4&1) 之类的位运算会得到自交的畸变单元，
    // 应变仍是线性的（看不出来），但内力会完全错误。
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
    // 先用材料直接算：同样的应变 → σ 应为 300 MPa
    {
        use fem_core::material::{J2State, PlasticJ2};
        let m = PlasticJ2::new(e, nu, fy, h);
        let strain = [lateral, lateral, eps_z, 0.0, 0.0, 0.0];
        let (sig, _, _) = m.return_map(&strain, &J2State::default());
        println!("material: sigma = {:?}", sig);
    }
    let el = Hex8J2::new(1, [1, 2, 3, 4, 5, 6, 7, 8], e, nu, fy, h);
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    el.set_trial(&ctx).unwrap();
    let (_, f) = el.tangent(&ctx).unwrap();
    let strains = el.gauss_strains();
    let stresses = el.gauss_stresses();
    println!("解析应变 = [{:.6}, {:.6}, {:.6}, 0, 0, 0]", lateral, lateral, eps_z);
    println!("Gauss0 应变 = {:?}", strains[0]);
    println!("Gauss0 应力 = {:?}", stresses[0]);
    let top: f64 = [14usize, 17, 20, 23].iter().map(|&i| f[i]).sum();
    println!("eps_z={eps_z:.5} lateral={lateral:.5} -> top force {top:.6e}, expected {sigma:.6e}");
    assert!(
        (top - sigma).abs() / sigma < 0.02,
        "top force {top:.6e} vs analytic {sigma:.6e}"
    );
}
