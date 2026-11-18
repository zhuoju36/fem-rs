use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::{ElemCtx, Element};

#[test]
fn uniform_strain_internal_force() {
    let coords = vec![
        [0.0,0.0,0.0],[1.0,0.0,0.0],[1.0,1.0,0.0],[0.0,1.0,0.0],
        [0.0,0.0,1.0],[1.0,0.0,1.0],[1.0,1.0,1.0],[0.0,1.0,1.0],
    ];
    let dof_index: Vec<usize> = (0..24).collect();
    let el = Hex8J2::new(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 235e6, 2e9);
    // 单轴应变状态（弹性段）：εz = 1e-4, εx=εy=0
    let mut u = vec![0.0f64; 24];
    for i in 0..8 {
        u[3*i+2] = 1e-4 * coords[i][2];
    }
    let ctx = ElemCtx { coords: &coords, u: &u, dof_index: &dof_index };
    el.set_trial(&ctx).unwrap();
    let (_, f) = el.tangent(&ctx).unwrap();
    // 顶面 z 向内力之和（节点 5..8 的 z 分量）
    let top: f64 = [14, 17, 20, 23].iter().map(|&i| f[i]).sum();
    // 弹性解析：σz = (1−ν)E/((1+ν)(1−2ν))·εz
    let sz = 0.7*200e9/(1.3*0.4)*1e-4;
    println!("顶面 z 内力 = {top:.6e}，解析 σz·A = {:.6e}", sz);
    assert!((top - sz).abs()/sz < 1e-6, "内力 {top:.6e} vs 解析 {sz:.6e}");
}
