//! **P4.2 温度边界验收**（纯板 / 纯膜 / 共旋板膜 / shell3 / shell4）
//!
//! 覆盖：
//!
//! 1. 纯膜：均匀升温 `Δt` ✅ —— 全约束面应力 `σ = −E·α·Δt/(1−ν)`（1e-9）；
//! 2. 纯膜：沿板厚梯度 `ΔT_g` → `INVALID_MODEL`（无弯曲自由度，点名单元）；
//! 3. 纯板：均匀升温 `Δt` → `INVALID_MODEL`；梯度 `ΔT_g` ✅（沿用 P4.1）；
//! 4. **面内非均匀温度**（结点温度场）→ `NOT_IMPLEMENTED`（纯板/纯膜/shell4 全部显式拒绝）；
//! 5. 共旋板/膜：温度一律 `NOT_IMPLEMENTED`（客观热应变未实现）；
//! 6. shell4 不受影响：均匀升温 + 梯度都接受，梯度产生热曲率等效荷载；
//! 7. shell3（完整三角壳）与 shell4 同口径：均匀升温与梯度都接受并产生荷载。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::plate_membrane_corotational::{Membrane4Corotational, Plate4Corotational};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::Element;
use fem_core::model::Model;

fn square(n: usize, l: f64) -> (Model, Box<dyn Fn(usize, usize) -> u32>) {
    let id = move |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut m = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            m.add_node(
                id(i, j),
                [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
            )
            .unwrap();
        }
    }
    (m, Box::new(id))
}

fn quad_elements(
    m: &mut Model,
    n: usize,
    e: f64,
    nu: f64,
    t: f64,
    id: &dyn Fn(usize, usize) -> u32,
    membrane: bool,
) {
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let el: Box<dyn Element> = if membrane {
                Box::new(Membrane4::new(eid, nodes, e, nu, t))
            } else {
                Box::new(Plate4::new(eid, nodes, e, nu, t))
            };
            m.add_element(el).unwrap();
        }
    }
}

/// **1** 纯膜均匀升温：全约束面内 → `σ = −E·α·Δt/(1−ν)`。
#[test]
fn membrane_uniform_temperature_restrained_stress() {
    let (n, l, t, e, nu, alpha, dt) = (2usize, 2.0, 0.1, 200e9, 0.3, 1.2e-5, 30.0);
    let (mut m, id) = square(n, l);
    quad_elements(&mut m, n, e, nu, t, id.as_ref(), true);
    for j in 0..=n {
        for i in 0..=n {
            // 全约束（6 分量）：纯膜的面内热应变被完全约束
            m.fix(id(i, j), &[0, 1, 2, 3, 4, 5]).unwrap();
        }
    }
    for eid in 1..=(n * n) as u32 {
        m.set_element_temperature(eid, dt, 0.0, alpha).unwrap();
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    // 右边界节点 x 向反力之和 = σxx·t·b（b = l）
    let mut fx = 0.0f64;
    for j in 0..=n {
        fx += r.reactions[(id(n, j) as usize - 1) * 6];
    }
    let sigma = fx / (t * l);
    let expect = -e * alpha * dt / (1.0 - nu);
    let rel = (sigma - expect).abs() / expect.abs();
    assert!(
        rel < 1e-9,
        "纯膜均匀升温全约束应力 σ = {sigma:.6e}，解析 {expect:.6e}，相对差 {rel:.3e}"
    );
    // 反力单位：每个结点都约束 ⇒ 右边界 n+1 个节点的 x 反力之和 = σ·t·b
    println!("membrane uniform Δt: σ = {sigma:.6e} Pa (analytic {expect:.6e}, rel {rel:.3e})");
}

/// **2/3** 温度分量规则：纯膜梯度、纯板均匀升温 → `INVALID_MODEL`。
#[test]
fn membrane_gradient_and_plate_uniform_are_rejected() {
    let mut mm = Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut mm, 10.0, -5.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    assert!(err.to_string().contains("membrane4"), "{err}");
    assert!(err.to_string().contains("梯度"), "{err}");
    println!("membrane4 ΔT_g -> {} ({err})", err.code());

    let mut pp = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut pp, 10.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    assert!(err.to_string().contains("plate4"), "{err}");
    assert!(err.to_string().contains("梯度"), "{err}");
    println!("plate4 Δt -> {} ({err})", err.code());

    // 合法分量
    Element::set_temperature(&mut mm, 10.0, 0.0).unwrap();
    Element::set_temperature(&mut pp, 0.0, 10.0).unwrap();
}

/// **4** 面内非均匀温度（结点温度场）→ `NOT_IMPLEMENTED`，消息点名"面内非均匀"。
#[test]
fn in_plane_nonuniform_temperature_is_rejected_for_every_element() {
    // 纯膜
    let (mut m, id) = square(1, 1.0);
    quad_elements(&mut m, 1, 200e9, 0.3, 0.1, id.as_ref(), true);
    let err = m
        .set_element_nodal_temperature(1, &[10.0, 20.0, 30.0, 40.0])
        .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("面内非均匀"), "{err}");
    println!("membrane4 nodal temperature field -> {}", err.code());

    // 纯板
    let (mut p, idp) = square(1, 1.0);
    quad_elements(&mut p, 1, 200e9, 0.3, 0.1, idp.as_ref(), false);
    let err = p
        .set_element_nodal_temperature(1, &[10.0, 20.0, 30.0, 40.0])
        .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    println!("plate4 nodal temperature field -> {}", err.code());

    // shell4（温度能力更强，但同样没有面内温度场）
    let mut s = Model::new(6);
    for (i, xyz) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        s.add_node(i as u32 + 1, *xyz).unwrap();
    }
    s.add_element(Box::new(Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap();
    let err = s
        .set_element_nodal_temperature(1, &[10.0, 20.0, 30.0, 40.0])
        .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    println!("shell4 nodal temperature field -> {}", err.code());

    // 未知单元
    let err = s.set_element_nodal_temperature(99, &[1.0]).unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_ELEMENT", "{err}");
}

/// **5** 共旋板/膜：温度一律 `NOT_IMPLEMENTED`（客观热应变未实现）。
#[test]
fn corotational_plate_membrane_temperature_is_rejected() {
    let mut p = Plate4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut p, 0.0, 10.0).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("共旋"), "{err}");
    println!("plate4_corotational ΔT_g -> {}", err.code());

    let mut m = Membrane4Corotational::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut m, 10.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(err.to_string().contains("共旋"), "{err}");
    println!("membrane4_corotational Δt -> {}", err.code());
}

/// **6/7** shell4 / shell3（完整三角壳）均接受均匀 + 梯度温度，并产生非零热荷载。
#[test]
fn shell4_and_shell3_temperature_accept_uniform_and_gradient() {
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    // 无温度：等效荷载全零（逐位）
    let bare = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    // 均匀升温：面内热荷载
    let mut uni = bare.clone().with_thermal_expansion(1.2e-5);
    Element::set_temperature(&mut uni, 30.0, 0.0).unwrap();
    // 梯度：面外热曲率
    let mut grad = bare.clone().with_thermal_expansion(1.2e-5);
    Element::set_temperature(&mut grad, 0.0, 40.0).unwrap();
    let dofs: Vec<usize> = (0..24).collect();
    let u = [0.0f64; 24];
    let ctx = fem_core::element::ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let f0 = bare.equivalent_nodal_loads(&ctx).unwrap();
    let fu = uni.equivalent_nodal_loads(&ctx).unwrap();
    let fg = grad.equivalent_nodal_loads(&ctx).unwrap();
    assert!(f0.iter().all(|v| *v == 0.0), "无温度时等效荷载应精确为 0");
    let maxu = fu.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let maxg = fg.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(maxu > 0.0, "shell4 均匀升温应产生面内等效荷载");
    assert!(maxg > 0.0, "shell4 温度梯度应产生弯曲等效荷载");
    // 面内荷载应落在平动 u/v（局部 0/1），弯曲荷载应落在 w/θ
    println!("shell4 thermal eq loads: Δt max = {maxu:.3e}, ΔT_g max = {maxg:.3e}");

    // shell3（完整三角壳）：均匀升温与梯度都与 shell4 同口径。
    let coords3 = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let dofs3: Vec<usize> = (0..18).collect();
    let u3 = [0.0f64; 18];
    let ctx3 = fem_core::element::ElemCtx {
        coords: &coords3,
        u: &u3,
        dof_index: &dofs3,
    };
    let mut s3 = Shell3::new(1, [1, 2, 3], 200e9, 0.3, 0.1);
    let f0 = s3.equivalent_nodal_loads(&ctx3).unwrap();
    assert!(
        f0.iter().all(|v| *v == 0.0),
        "无温度时 shell3 等效荷载应为 0"
    );
    Element::set_thermal_expansion(&mut s3, 1.2e-5).unwrap();
    Element::set_temperature(&mut s3, 30.0, 0.0).unwrap();
    let fu = s3.equivalent_nodal_loads(&ctx3).unwrap();
    assert!(
        fu.iter().any(|v| *v != 0.0),
        "shell3 均匀升温应产生面内等效荷载"
    );
    let stress = s3.membrane_stress(&ctx3).unwrap();
    assert!(
        stress[0].iter().any(|v| *v != 0.0),
        "shell3 全约束均匀升温应产生热应力"
    );
    Element::set_temperature(&mut s3, 0.0, 40.0).unwrap();
    let fg = s3.equivalent_nodal_loads(&ctx3).unwrap();
    assert!(
        fg.iter().any(|v| *v != 0.0),
        "shell3 温度梯度应产生弯曲等效荷载"
    );
    let moment = s3.bending_moment(&ctx3).unwrap();
    assert!(
        moment.iter().flatten().any(|v| *v != 0.0),
        "shell3 全约束温度梯度应产生热弯矩"
    );
    println!(
        "shell3 thermal eq loads: Δt max = {:.3e}, ΔT_g max = {:.3e}",
        fu.iter().fold(0.0f64, |a, v| a.max(v.abs())),
        fg.iter().fold(0.0f64, |a, v| a.max(v.abs()))
    );
}
