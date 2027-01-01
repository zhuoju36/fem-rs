#![allow(unused_imports)]

mod linear_batch;
mod load_clear;
mod shell_initial_strain;
mod step_recovery;
mod wasm_coverage;

use crate::*;

/// wasm 与 native 走同一套内核：单杆解析解在两端一致。
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

/// **native 侧 P4.2b 三角板/膜 wasm 绑定冒烟**（`cargo test -p fem-wasm`）：
///
/// * `addPlate3` 面压反力 = `−q·A`（一致节点力 `q·A/3`）；
/// * `addMembrane3` + `setShellMembraneLoad` 面内反力 = `−q·A`；
/// * `addPlate3Corotational` 进入 `solveNonlinear`（悬臂小挠度收敛到线性解）；
/// * `addMembrane3Corotational` 几何非线性路径可用、模态路径显式拒绝；
/// * `addPlate3` 的倾斜面自动局部基（`auto_concrete`）与水平参照一致。
///
/// 结果走 `fem_core` 直接入口（`Float64Array` 只能在 wasm32 构造）；JS 侧
/// 端到端由 `scripts/smoke-plate3-membrane3.mjs` 验证。
#[test]
fn tri_plate_membrane_bindings() {
    use fem_core::analysis::solve_linear;

    let (e, nu, t, l) = (200e9f64, 0.3f64, 0.1f64, 2.0f64);
    // 单个直角三角形，法向 +Z
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    m.add_node(3, 0.0, l, 0.0).unwrap();
    m.add_plate3(1, &[1, 2, 3], e, nu, t, 0.0, Some(-1000.0))
        .unwrap();
    m.add_membrane3(2, &[1, 2, 3], e, nu, t, 0.0).unwrap();
    m.set_shell_membrane_load(2, 500.0, 0.0).unwrap();
    // 三边固定（含转动），避免机构
    for n in 1..=3u32 {
        m.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let r = solve_linear(&m.inner, &m.loads).unwrap();
    let area = 0.5 * l * l;
    let rz: f64 = r.reactions.iter().skip(2).step_by(6).sum();
    let rx: f64 = r.reactions.iter().step_by(6).sum();
    assert!(
        (rz - 1000.0 * area).abs() < 1e-9 * (1000.0 * area),
        "addPlate3 面压反力合计 {rz:.6e} 应 = q·A = {:.6e}",
        1000.0 * area
    );
    assert!(
        (rx + 500.0 * area).abs() < 1e-9 * (500.0 * area),
        "addMembrane3 面内牵引反力合计 {rx:.6e} 应 = −q·A"
    );

    // 共旋三角板：悬臂末段集中力，几何非线性路径可跑通并与线性解接近
    let build = |corot: bool| {
        let mut cm = FemModel::new(6);
        for j in 0..=1u32 {
            for i in 0..=2u32 {
                cm.add_node(j * 3 + i + 1, i as f64 * 2.0, j as f64 * 1.0, 0.0)
                    .unwrap();
            }
        }
        let mut eid = 0u32;
        for i in 0..2u32 {
            let n1 = i + 1;
            let n2 = i + 2;
            let n3 = i + 5; // 下一行（j = 1）的 i + 1 列
            let n4 = i + 4; // 下一行的 i 列
            for nodes in [[n1, n2, n3], [n1, n3, n4]] {
                eid += 1;
                if corot {
                    cm.add_plate3_corotational(eid, &nodes, e, nu, 0.2, 0.0, None)
                        .unwrap();
                } else {
                    cm.add_plate3(eid, &nodes, e, nu, 0.2, 0.0, None).unwrap();
                }
            }
        }
        for j in 0..=1u32 {
            cm.fix_node(1 + j * 3, &[0, 1, 2, 3, 4, 5]).unwrap();
            cm.add_load(3 + j * 3, 2, -50.0).unwrap();
        }
        cm
    };
    let lin = build(false);
    let co = build(true);
    let r_lin = solve_linear(&lin.inner, &lin.loads).unwrap();
    let opts = fem_core::nonlinear::NonlinearOptions {
        load_steps: 2,
        max_iter: 30,
        ..Default::default()
    };
    let r_co = fem_core::nonlinear::solve_static_nonlinear(&co.inner, &co.loads, &opts).unwrap();
    assert!(r_co.converged);
    let scale = r_lin
        .displacements
        .iter()
        .fold(0.0f64, |a, v| a.max(v.abs()));
    // tip = 节点 6（j=1、i=2），pos = 5 → dof = 5*6 + 2
    let dof = 5 * 6 + 2;
    assert!(
        (r_co.displacements[dof] - r_lin.displacements[dof]).abs() <= 1e-2 * scale,
        "小挠度共旋三角板应接近线性解（非线性 vs 线性差 {:.3e}）",
        (r_co.displacements[dof] - r_lin.displacements[dof]).abs()
    );

    // 共旋三角膜：几何非线性路径可用；模态显式拒绝（消息点名共旋）
    let mut cm = FemModel::new(6);
    cm.add_node(1, 0.0, 0.0, 0.0).unwrap();
    cm.add_node(2, 1.0, 0.0, 0.0).unwrap();
    cm.add_node(3, 0.0, 1.0, 0.0).unwrap();
    cm.add_membrane3_corotational(1, &[1, 2, 3], e, nu, t, 0.0)
        .unwrap();
    let err = fem_core::modal::solve_modal(
        &cm.inner,
        &fem_core::modal::ModalOptions {
            num_modes: 2,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "应显式拒绝：{err}");
    assert!(err.to_string().contains("共旋"), "消息应点名共旋：{err}");
}

/// **native 侧 P5.1 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
///
/// * `addHex8` / `addTet4` 的结尾 `density` 参数确实落到集中质量
///   （Σm = ρV，density = 0 → 无质量）；
/// * 通过 wasm 绑定构造的实体单元，内核 `Model::solid_stresses` 给出
///   单轴拉伸的精确应力（σzz = F/A，横向 ≈ 0）。
///
/// 这里不碰 `js_sys::Array`（只能在 wasm32 里用）；JS 侧的数组/驼峰字段
/// 由 `scripts/smoke-solid.mjs` 端到端验证。
#[test]
fn solid_binding_density_and_stress() {
    let (e, nu, a) = (200e9f64, 0.3f64, 1.0f64);
    let rho = 7850.0f64;
    let pts = [
        [0.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [a, a, 0.0],
        [0.0, a, 0.0],
        [0.0, 0.0, a],
        [a, 0.0, a],
        [a, a, a],
        [0.0, a, a],
    ];
    let build = |density: f64| -> FemModel {
        let mut m = FemModel::new(3);
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, density)
            .unwrap();
        for n in 1..=4u32 {
            m.fix_node(n, &[2]).unwrap();
        }
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();
        let force = 1.0e6; // σzz = F/A = 1 MPa
        for n in 5..=8u32 {
            m.add_load(n, 2, force / 4.0).unwrap();
        }
        m
    };

    let m = build(rho);
    let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
    // 质量：每个平动方向的分量之和 = ρV = 7850×1（每个自由度分到 ρV/8）
    let total_mass: f64 = r.mass.iter().step_by(3).sum();
    let rel = (total_mass - rho * a * a * a).abs() / (rho * a * a * a);
    assert!(
        rel < 1e-12,
        "hex8 质量 {total_mass} vs ρV {}",
        rho * a * a * a
    );
    // 应力：σzz = 1 MPa，σxx/σyy ≈ 0
    let s = m.inner.solid_stresses(&r.displacements).unwrap();
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].kind.as_str(), "hex8");
    assert_eq!(s[0].points.len(), 8);
    assert!(
        (s[0].centroid.sigma[2] - 1.0e6).abs() / 1.0e6 < 1e-9,
        "σzz = {}",
        s[0].centroid.sigma[2]
    );
    assert!(
        s[0].centroid.sigma[0].abs() < 1e-3 && s[0].centroid.sigma[1].abs() < 1e-3,
        "横向应力应 ≈ 0：{:?}",
        s[0].centroid.sigma
    );

    // density = 0 → 无质量（刚度不变）
    let m0 = build(0.0);
    let r0 = fem_core::analysis::solve_linear(&m0.inner, &m0.loads).unwrap();
    assert!(r0.mass.iter().all(|&v| v == 0.0), "density=0 时质量应全 0");

    // tet4：density 参数落到 ρV（V = 1/6）
    let mut t = FemModel::new(3);
    for (i, p) in [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
        .iter()
        .enumerate()
    {
        t.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    t.add_tet4(1, &[1, 2, 3, 4], e, nu, 3000.0).unwrap();
    for n in 1..=4u32 {
        t.fix_node(n, &[0, 1, 2]).unwrap();
    }
    let rt = fem_core::analysis::solve_linear(&t.inner, &t.loads).unwrap();
    let total: f64 = rt.mass.iter().step_by(3).sum();
    let expect = 3000.0 * a * a * a / 6.0;
    assert!(
        (total - expect).abs() / expect < 1e-12,
        "tet4 质量 {total} vs ρV {expect}"
    );
    let st = t.inner.solid_stresses(&rt.displacements).unwrap();
    assert_eq!(st[0].kind.as_str(), "tet4");
    assert_eq!(st[0].points.len(), 1);
    assert_eq!(st[0].points[0].xi, 0.25);
}

/// **native 侧 P5.2 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
///
/// * `addHex8TL`：零构形线性静力与 `addHex8` 一致，非线性静力给出大挠度；
/// * `setHex8FacePressure` / `setTet4FacePressure`：合力 = `q·A` 沿外法向；
/// * `setSolidTemperature`：全约束 `σ = −E·α·Δt/(1−2ν)`；
/// * `addRigidLink`：两段框架刚接 = 连续梁；
/// * 错误码：未知单元 `UNKNOWN_ELEMENT`、梯度 `INVALID_MODEL`。
///
/// JS 侧的端到端由 `scripts/smoke-solid-p52.mjs` 验证（`solidStresses` 等
/// JS 数组/驼峰字段只能在 wasm32 里构造）。
#[test]
fn solid_p52_bindings() {
    let (e, nu) = (200e9f64, 0.3f64);
    let cube = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    // ---- 1) hex8_tl：线性静力与 hex8 一致 ----
    let build = |tl: bool| -> FemModel {
        let mut m = FemModel::new(3);
        for (i, p) in cube.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        if tl {
            m.add_hex8_tl(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
                .unwrap();
        } else {
            m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
                .unwrap();
        }
        m.fix_node(1, &[0, 1, 2]).unwrap();
        m.fix_node(2, &[1, 2]).unwrap();
        m.fix_node(5, &[1]).unwrap();
        m.fix_node(4, &[0]).unwrap();
        m.fix_node(8, &[0]).unwrap();
        for n in [2u32, 3, 6, 7] {
            m.add_load(n, 0, 2.5e5).unwrap();
        }
        m
    };
    // 结果走内核直接入口：`solveStatic()` 返回的 Float64Array 只能在 wasm32 构造
    let m_tl = build(true);
    let m_lin = build(false);
    let r_tl = fem_core::analysis::solve_linear(&m_tl.inner, &m_tl.loads).unwrap();
    let r_lin = fem_core::analysis::solve_linear(&m_lin.inner, &m_lin.loads).unwrap();
    let u_tl = &r_tl.displacements;
    let u_lin = &r_lin.displacements;
    let scale = u_lin.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for i in 0..u_lin.len() {
        assert!(
            (u_tl[i] - u_lin[i]).abs() <= 1e-12 * scale,
            "addHex8TL 线性静力应与 hex8 一致：分量 {i}"
        );
    }

    // ---- 2) 面压力：x=1 面 1 MPa → 反力 −q·A ----
    let mut m = FemModel::new(3);
    for (i, p) in cube.iter().enumerate() {
        m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
        .unwrap();
    m.set_hex8_face_pressure(1, 6, 1.0e6).unwrap();
    for n in [1u32, 4, 5, 8] {
        m.fix_node(n, &[0]).unwrap();
    }
    m.fix_node(1, &[1, 2]).unwrap();
    m.fix_node(2, &[2]).unwrap();
    let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
    let rx: f64 = r.reactions.iter().step_by(3).sum();
    assert!(
        (rx + 1.0e6).abs() < 1e-6,
        "setHex8FacePressure 面 6 反力合计 {rx:.6e} 应 = −q·A"
    );
    // tet4：面 1（斜面）合力 q·A 沿 (1,1,1)/√3
    let mut t = FemModel::new(3);
    for (i, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .iter()
    .enumerate()
    {
        t.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    t.add_tet4(1, &[1, 2, 3, 4], e, nu, 0.0).unwrap();
    t.set_tet4_face_pressure(1, 1, 3.0e6).unwrap();
    for n in 1..=4u32 {
        t.fix_node(n, &[0, 1, 2]).unwrap();
    }
    let rt = fem_core::analysis::solve_linear(&t.inner, &t.loads).unwrap();
    // 反力合力 = −q·A·n̂，A = √3/2，q·A = 3e6·√3/2
    let f = 3.0e6 * 3.0f64.sqrt() / 2.0;
    for c in 0..3 {
        let sum: f64 = rt.reactions.iter().skip(c).step_by(3).sum();
        let expect = -f / 3.0f64.sqrt();
        assert!(
            (sum - expect).abs() < 1e-6 * f,
            "setTet4FacePressure 分量 {c}：{sum:.6e} vs {expect:.6e}"
        );
    }

    // ---- 3) setSolidTemperature：全约束 σ = −E·α·Δt/(1−2ν) ----
    let mut mt = FemModel::new(3);
    for (i, p) in cube.iter().enumerate() {
        mt.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    mt.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
        .unwrap();
    mt.set_solid_temperature(1, 25.0, 1.2e-5).unwrap();
    for n in 1..=8u32 {
        mt.fix_node(n, &[0, 1, 2]).unwrap();
    }
    let rt = fem_core::analysis::solve_linear(&mt.inner, &mt.loads).unwrap();
    let sigma = -e * 1.2e-5 * 25.0 / (1.0 - 2.0 * 0.3);
    // x=1 面 4 个结点的 x 反力之和 = σ·A
    let reactions = &rt.reactions;
    let rx: f64 = [2u32, 3, 6, 7]
        .iter()
        .map(|&n| reactions[(n - 1) as usize * 3])
        .sum();
    assert!(
        (rx - sigma).abs() / sigma.abs() < 1e-9,
        "setSolidTemperature 全约束反力 {rx:.6e} vs {sigma:.6e}"
    );
    // 错误码（INVALID_MODEL / UNKNOWN_ELEMENT）在内核层
    // `tests/solid_p52.rs` 与 `scripts/smoke-solid-p52.mjs` 里验证：
    // native 下 `JsError::new` 是 wasm-bindgen 导入函数，不能调用。

    // ---- 4) addRigidLink：两段框架刚接 = 连续梁 ----
    let (a, iy, iz, j) = (0.01, 1.0e-4, 1.0e-4, 2.0e-4);
    let l = 10.0;
    let p = 1.0e5;
    let mut cont = FemModel::new(6);
    cont.add_node(1, 0.0, 0.0, 0.0).unwrap();
    cont.add_node(2, l * 0.5, 0.0, 0.0).unwrap();
    cont.add_node(3, l, 0.0, 0.0).unwrap();
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        cont.add_frame3d(
            id, n1, n2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None,
        )
        .unwrap();
    }
    cont.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    cont.add_load(3, 2, -p).unwrap();
    let r_cont = fem_core::analysis::solve_linear(&cont.inner, &cont.loads).unwrap();
    let mut split = FemModel::new(6);
    split.add_node(1, 0.0, 0.0, 0.0).unwrap();
    split.add_node(2, l * 0.5, 0.0, 0.0).unwrap();
    split.add_node(3, l * 0.5, 0.0, 0.0).unwrap();
    split.add_node(4, l, 0.0, 0.0).unwrap();
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 3, 4)] {
        split
            .add_frame3d(
                id, n1, n2, e, a, iy, iz, j, false, false, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None,
            )
            .unwrap();
    }
    split.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    split.add_rigid_link(2, 3).unwrap();
    split.add_load(4, 2, -p).unwrap();
    let r_split = fem_core::analysis::solve_linear(&split.inner, &split.loads).unwrap();
    // 端部竖向位移：连续梁 3 → 拆分梁 4
    let w_cont = -r_cont.displacements[(3 - 1) * 6 + 2];
    let w_split = -r_split.displacements[(4 - 1) * 6 + 2];
    assert!(
        (w_split - w_cont).abs() / w_cont < 1e-10,
        "addRigidLink 刚接悬臂：{w_split:.6e} vs 连续梁 {w_cont:.6e}"
    );

    // ---- 5) hex8_tl 非线性：粗网格悬臂大挠度（PL²/EI = 3，nx = 8）----
    // 截面 1（y）×1（z）分 1×2 个单元（8×1×2 = 16 个单元，与内核基准同网格）
    let mut nl = FemModel::new(3);
    let (nx, ny, nz) = (8usize, 1usize, 2usize);
    let nid = |i: usize, j: usize, k: usize| -> u32 {
        (1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k) as u32
    };
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=nz {
                nl.add_node(
                    nid(i, j, k),
                    l * i as f64 / nx as f64,
                    j as f64,
                    k as f64 / nz as f64,
                )
                .unwrap();
            }
        }
    }
    let mut eid = 1u32;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let n = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                nl.add_hex8_tl(eid, &n, e, nu, 0.0).unwrap();
                eid += 1;
            }
        }
    }
    let mut tip = Vec::new();
    for j in 0..=ny {
        for k in 0..=nz {
            tip.push(nid(nx, j, k));
            nl.fix_node(nid(0, j, k), &[0, 1, 2]).unwrap();
        }
    }
    let ei = e / 12.0;
    let force = 3.0 * ei / (l * l);
    for &n in &tip {
        nl.add_load(n, 2, -force / tip.len() as f64).unwrap();
    }
    // 非线性结果走内核直接入口：`NonlinearResultJs` 的 Float64Array 构造
    // 只在 wasm32 可用（native 测试不能调 js-sys 导入函数）
    let opts = fem_core::nonlinear::NonlinearOptions {
        max_iter: 20,
        load_steps: 5,
        ..Default::default()
    };
    let r = fem_core::nonlinear::solve_static_nonlinear(&nl.inner, &nl.loads, &opts).unwrap();
    assert!(r.converged, "hex8_tl 非线性应收敛");
    let disp = &r.displacements;
    let w = tip
        .iter()
        .map(|&n| -disp[(n - 1) as usize * 3 + 2])
        .sum::<f64>()
        / tip.len() as f64;
    // 内核基准（tests/solid_p52.rs，8×1×2 网格）= 4.6243 m
    assert!(
        (w - 4.6243).abs() / 4.6243 < 0.01,
        "addHex8TL 大挠度绑定：w = {w:.4e}（基准 4.6243 m）"
    );
}

/// **wasm32 侧 solidStresses 冒烟**：返回普通 JS 数组 + 驼峰字段，
/// 数值与内核一致（σzz = F/A = 1 MPa）。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn solid_stresses_js_array_via_wasm_api() {
    let (e, nu, a) = (200e9f64, 0.3f64, 1.0f64);
    let pts = [
        [0.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [a, a, 0.0],
        [0.0, a, 0.0],
        [0.0, 0.0, a],
        [a, 0.0, a],
        [a, a, a],
        [0.0, a, a],
    ];
    let mut m = FemModel::new(3);
    for (i, p) in pts.iter().enumerate() {
        m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
        .unwrap();
    for n in 1..=4u32 {
        m.fix_node(n, &[2]).unwrap();
    }
    m.fix_node(1, &[0, 1]).unwrap();
    m.fix_node(2, &[1]).unwrap();
    for n in 5..=8u32 {
        m.add_load(n, 2, 2.5e5).unwrap();
    }
    let r = m.solve_static().unwrap();
    let u = r.displacements().to_vec();
    let list = m.solid_stresses(&u).unwrap();
    assert_eq!(list.length(), 1);
    let obj: JsValue = list.get(0);
    let kind = js_sys::Reflect::get(&obj, &JsValue::from_str("kind")).unwrap();
    assert_eq!(kind.as_string().as_deref(), Some("hex8"));
    let points: js_sys::Array = js_sys::Reflect::get(&obj, &JsValue::from_str("points"))
        .unwrap()
        .into();
    assert_eq!(points.length(), 8);
    let p0: JsValue = points.get(0);
    let sigma: js_sys::Array = js_sys::Reflect::get(&p0, &JsValue::from_str("sigma"))
        .unwrap()
        .into();
    assert_eq!(sigma.length(), 6);
    let szz = sigma.get(2).as_f64().unwrap();
    assert!((szz - 1.0e6).abs() / 1.0e6 < 1e-9, "σzz = {szz}");
    let vm = js_sys::Reflect::get(&p0, &JsValue::from_str("vonMises"))
        .unwrap()
        .as_f64()
        .unwrap();
    assert!((vm - 1.0e6).abs() / 1.0e6 < 1e-9, "von Mises = {vm}");
    let centroid: JsValue = js_sys::Reflect::get(&obj, &JsValue::from_str("centroid")).unwrap();
    let cxi = js_sys::Reflect::get(&centroid, &JsValue::from_str("xi"))
        .unwrap()
        .as_f64()
        .unwrap();
    assert_eq!(cxi, 0.0);
}

/// **native 侧 P5.2b `addHex8J2` 绑定冒烟**（`cargo test -p fem-wasm`）：
///
/// * `addHex8J2` 的材料参数（E/ν/fy/H/density）正确映射到内核单元；
/// * 进入 `solveNonlinear` 收敛，`solidStresses` 给出 `equivalentPlasticStrain`；
/// * 线性静力 / 模态路径显式 `NOT_IMPLEMENTED` 并点名 `hex8_j2`；
/// * 与 `hex8_tl` 混用显式拒绝。
///
/// 结果走 `fem_core` 直接入口（JS 数组只能在 wasm32 构造）；JS 侧端到端由
/// `scripts/smoke-solid-p52b.mjs` 验证。
#[test]
fn solid_p52b_bindings() {
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

    let (e, nu, fy, h) = (200e9f64, 0.3f64, 235e6f64, 2e9f64);
    let mut m = FemModel::new(3);
    for (i, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    .iter()
    .enumerate()
    {
        m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
    }
    // h 与 density 是 Option，本用例显式给出；再建一个省略中间参数的用例。
    m.add_hex8_j2(
        1,
        &[1, 2, 3, 4, 5, 6, 7, 8],
        e,
        nu,
        fy,
        Some(h),
        Some(7850.0),
    )
    .unwrap();
    // 参数校验（fy ≤ 0 / 非 8 结点 → INVALID_MODEL）由核心入口覆盖
    // （`Model::add_hex8_j2` 的早校验 + tests/solid_p52b.rs）；wasm 的
    // `to_js_error` 在 native 上不能构造 JsError，所以这里不重复调用失败路径。

    // 单轴位移控制：底面 z 固定 + 消刚体转动，顶面指定位移
    for n in 1..=4u32 {
        m.fix_node(n, &[2]).unwrap();
    }
    m.fix_node(1, &[0, 1]).unwrap();
    m.fix_node(2, &[1]).unwrap();
    m.fix_node(5, &[0, 1]).unwrap();
    for n in 5..=8u32 {
        m.prescribe_node(n, 2, 5.0e-3).unwrap();
    }
    let r = solve_static_nonlinear(
        &m.inner,
        &m.loads,
        &NonlinearOptions {
            load_steps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    let s = m.inner.solid_stresses(&r.displacements).unwrap();
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].kind.as_str(), "hex8_j2");
    let ep = s[0].points[0]
        .equivalent_plastic_strain
        .expect("hex8_j2 必须给出 εp");
    let sigma = e * (fy + h * 5.0e-3) / (e + h);
    let ep_expect = (sigma - fy) / h;
    assert!(
        (ep - ep_expect).abs() / ep_expect < 1e-3,
        "εp = {ep:.6e}，期望 {ep_expect:.6e}"
    );
    assert!(
        (s[0].points[0].sigma[2] - sigma).abs() / sigma < 1e-4,
        "σzz = {:.6e}，期望 {sigma:.6e}",
        s[0].points[0].sigma[2]
    );

    // 线性静力 / 模态显式拒绝并点名 hex8_j2
    // （wasm 的 solveStatic 结果含 Float64Array，原生测试只能走内核入口）
    let err = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("hex8_j2"), "{err}");
    let err = fem_core::modal::solve_modal(&m.inner, &fem_core::modal::ModalOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("hex8_j2"), "{err}");

    // 与 hex8_tl 混用显式拒绝
    m.add_hex8_tl(2, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
        .unwrap();
    let err = solve_static_nonlinear(
        &m.inner,
        &m.loads,
        &NonlinearOptions {
            load_steps: 2,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("hex8_tl"), "{err}");
}

/// **native 侧 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
///
/// 1. `addFrame3DPlastic` 在未屈服时与 `addFrame3D` **逐位一致**（`solveStatic`）；
/// 2. `solveNonlinear` 的单柱塑性铰位移与双线性骨架手算一致（< 1e-6）。
///
/// 直接走 `fem_core` 的 `Model`/`Loads`（不碰 `Float64Array`，那个只能在 wasm32 里用），
/// 但单元是通过 **wasm 绑定方法** `add_frame3d_plastic` 构造的 —— 绑定的参数映射、
/// 单位、默认值都被覆盖。JS 侧的端到端由 `scripts/smoke-plastic.mjs` 验证。
#[test]
fn frame3d_plastic_binding_degenerates_and_yields() {
    use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
    let (e, nu, a, iy, iz, j) = (200e9, 0.3, 0.012, 1.2e-4, 1.2e-4, 2.0e-4);
    let h = 4.0;
    let my = 1.0e5;
    let alpha = 0.02;
    let p = 1.5 * my / h;

    // ---- 1) 弹性退化：Frame3D vs Frame3DPlastic（容量 1e12） ----
    let build = |plastic: bool| {
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 0.0, 0.0, h).unwrap();
        if plastic {
            m.add_frame3d_plastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, 1e12, 1e12, 1e12, alpha)
                .unwrap();
        } else {
            // 尾部可选参数全部省略 ⇒ 与 addFrame3D 的默认 Timoshenko 一致
            m.add_frame3d(
                1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None,
            )
            .unwrap();
        }
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_load(2, 0, p).unwrap();
        m
    };
    let m_lin = build(false);
    let m_pl = build(true);
    let r_lin = fem_core::analysis::solve_linear(&m_lin.inner, &m_lin.loads).unwrap();
    let r_pl = fem_core::analysis::solve_linear(&m_pl.inner, &m_pl.loads).unwrap();
    for (i, (x, y)) in r_lin
        .displacements
        .iter()
        .zip(r_pl.displacements.iter())
        .enumerate()
    {
        assert_eq!(x.to_bits(), y.to_bits(), "u[{i}] 不是逐位一致");
    }
    for (el, (x, y)) in r_lin
        .element_forces
        .iter()
        .zip(r_pl.element_forces.iter())
        .enumerate()
    {
        for (k, (fx, fy)) in x.local.iter().zip(y.local.iter()).enumerate() {
            assert_eq!(
                fx.to_bits(),
                fy.to_bits(),
                "单元 {el} 端力[{k}] 不是逐位一致"
            );
        }
    }

    // ---- 2) 塑性铰：solveNonlinear 与手算对拍 ----
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 0.0, 0.0, h).unwrap();
    // i 端 mz 屈服（柱底），其余给大值
    m.add_frame3d_plastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, my, 1e12, 1e12, alpha)
        .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_load(2, 0, p).unwrap();
    let opts = NonlinearOptions {
        max_iter: 60,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps: 10,
        max_cutbacks: 8,
    };
    let r = solve_static_nonlinear(&m.inner, &m.loads, &opts).unwrap();
    assert!(r.converged);

    // 手算（与 native 验收测试同一公式）
    let g = e / (2.0 * (1.0 + nu));
    let as_ = 5.0 / 6.0 * a;
    let phi = 12.0 * e * iz / (g * as_ * h * h);
    let ke = (4.0 + phi) * e * iz / (h * (1.0 + phi));
    let theta_p = (1.5 * my - my) / (alpha * ke);
    let u_elastic = p * h * h * h / (3.0 * e * iz) + p * h / (g * as_);
    let expected = u_elastic + theta_p * h;
    let got = r.displacements[6];
    let rel = (got - expected).abs() / expected.abs();
    assert!(
        rel < 1e-6,
        "wasm 绑定塑性铰位移 {got} vs 手算 {expected}，相对 {rel}"
    );
}

/// **wasm 侧 Iyz 耦合冒烟**：施加 My ⇒ 出现 κz（与 2×2 解析系统对拍）。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn frame3d_iyz_couples_bending_through_wasm_api() {
    let (e, _nu, by, hz, l) = (2.0e11, 0.3, 0.40, 0.20, 4.0);
    let a = by * hz;
    let i_y0 = by * hz * hz * hz / 12.0;
    let i_z0 = hz * by * by * by / 12.0;
    let beta = 30f64.to_radians();
    let (si, co) = beta.sin_cos();
    let iy = i_y0 * co * co + i_z0 * si * si;
    let iz = i_z0 * co * co + i_y0 * si * si;
    let iyz = si * co * (i_y0 - i_z0);

    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    // 尾部可选参数：…, as_z = None, iyz, 六个偏移全 None
    m.add_frame3d(
        1,
        1,
        2,
        e,
        a,
        iy,
        iz,
        1e-3,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(iyz),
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
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix_node(2, &[0, 3]).unwrap();
    m.add_load(2, 5, -2.0e4).unwrap(); // 全局 rz = 局部 +rv2 = −M_v，M_w = 0
    let r = m.solve_static().unwrap();
    let u = r.displacements().to_vec();
    // SAP2000 +X 悬臂：u=+X, v=+Z, w=-Y ⇒ κ_y(κ_v) = −rv2/L = −rz2/L，κ_z(κ_w) = rw2/L = −ry2/L；
    // 纯 M_v 下 κ_z = −Iyz·κ_y/Iz
    let ky = -u[11] / l;
    let kz = -u[10] / l;
    let expect = -iyz * ky / iz;
    assert!(
        (kz - expect).abs() / expect.abs() < 1e-10,
        "wasm Iyz 耦合：κ_z 实际 {kz:.12e}，解析 {expect:.12e}"
    );
    // κ_z/κ_y = 0.4 —— 耦合确实存在（不是小量）
    assert!(kz.abs() > 0.1 * ky.abs(), "wasm Iyz 耦合消失");
}

/// **wasm 侧偏移冒烟**：i 端轴向刚臂 e ⇒ 构件端面弯矩 P·L、节点弯矩 P(L+e)。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn frame3d_offset_end_force_via_wasm_api() {
    let (e, _nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
    let a = by * hz;
    let iy = hz * by * by * by / 12.0; // SAP2000：v = +Z(高 hz)，绕 v 弱轴 Iv = h·b³/12
    let iz = by * hz * hz * hz / 12.0; // SAP2000：w = -Y(宽 by)，绕 w 强轴 Iw = b·h³/12
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    m.add_frame3d(
        1,
        1,
        2,
        e,
        a,
        iy,
        iz,
        1e-3,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(ecc),
        Some(0.0),
        Some(0.0),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_load(2, 2, -p).unwrap();
    let r = m.solve_static().unwrap();
    let ef = r.element_forces().to_vec();
    let re = r.reactions().to_vec();
    // 构件端面（SAP2000: w = -Y ⇒ rw 弯矩 +P·L）：ef[5] = +P·L
    assert!(
        (ef[5] - p * l).abs() / (p * l) < 1e-12,
        "构件端面弯矩 M_w 应为 +P·L：{}",
        ef[5]
    );
    // 节点 i 弯矩 = −P(L+e)
    assert!(
        (re[4] + p * (l + ecc)).abs() / (p * (l + ecc)) < 1e-12,
        "节点弯矩应为 −P(L+e)：{}",
        re[4]
    );
}

/// 共旋单元对 `iyz` / 偏移显式报 `NOT_IMPLEMENTED`（绝不静默忽略）。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn corotational_rejects_iyz_and_offsets() {
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 4.0, 0.0, 0.0).unwrap();
    let err = m
        .add_frame3d_corotational(
            1,
            1,
            2,
            2e11,
            0.01,
            1e-3,
            2e-3,
            1e-4,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(3e-4),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
    let msg = format!("{err:?}");
    assert!(msg.contains("NOT_IMPLEMENTED"), "iyz 应被显式拒绝：{msg}");
    let err = m
        .add_frame3d_corotational(
            1,
            1,
            2,
            2e11,
            0.01,
            1e-3,
            2e-3,
            1e-4,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(0.2),
            Some(0.0),
            Some(0.0),
            None,
            None,
            None,
        )
        .unwrap_err();
    let msg = format!("{err:?}");
    assert!(msg.contains("NOT_IMPLEMENTED"), "偏移应被显式拒绝：{msg}");
    // 省略全部尾部参数仍然可用（向后兼容）
    m.add_frame3d_corotational(
        2, 1, 2, 2e11, 0.01, 1e-3, 2e-3, 1e-4, false, false, None, None, None, None, None, None,
        None, None, None, None, None, None, None,
    )
    .unwrap();
}

/// **wasm 侧膜荷载绑定冒烟**（native 也跑）：
///
/// 1. `setShellMembraneLoad` 与手工 `addLoad(f = A/4·q)` 的解一致
///    （位移 + 反力，1e-12）——证明绑定把两个分量传对了；
/// 2. 重复调用**覆盖**（先设一组、再设另一组，结果 == 直接设第二组）；
/// 3. `(0,0)` 与不调用逐位一致（零荷载退化）。
///
/// 错误码路径（非 `shell4` → `NOT_IMPLEMENTED`、非有限 → `INVALID_MODEL`、
/// 未知单元 → `UNKNOWN_ELEMENT`）会构造 `JsError`，而 wasm-bindgen 导入函数
/// 在 native 上不可调用；这些断言在 `scripts/smoke-membrane.mjs`（真实 wasm
/// 产物）里执行。
///
/// 注意：native 侧不能碰 `solve_static` 的 `Float64Array` getter
/// （wasm-bindgen 导入函数只能在 wasm32 调用），这里直接走内核
/// `fem_core::analysis::solve_linear`（与既有 native 绑定测试同一做法）。
#[test]
fn shell_membrane_load_binding() {
    use fem_core::analysis::solve_linear;

    let (e, nu, t, l) = (200e9, 0.3, 0.02, 1.0);
    let (q1, q2) = (1200.0, -800.0);

    let solve = |m: &FemModel| solve_linear(&m.inner, &m.loads).unwrap();

    let build = |attribute: Option<(f64, f64)>| {
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_node(3, l, l, 0.0).unwrap();
        m.add_node(4, 0.0, l, 0.0).unwrap();
        m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
        if let Some((a, b)) = attribute {
            m.set_shell_membrane_load(1, a, b).unwrap();
        } else {
            // 手工一致节点力：A/4 = 0.25
            for n in 1..=4u32 {
                m.add_load(n, 0, q1 * 0.25).unwrap();
                m.add_load(n, 1, q2 * 0.25).unwrap();
            }
        }
        // 左边缘（节点 1/4）全固定
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };

    let ma = build(Some((q1, q2)));
    let mb = build(None);
    let ra = solve(&ma);
    let rb = solve(&mb);
    let scale = ra
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for i in 0..ra.displacements.len() {
        assert!(
            (ra.displacements[i] - rb.displacements[i]).abs() <= 1e-12 * scale,
            "setShellMembraneLoad vs 手工节点力：自由度 {i} 位移 {:.12e} vs {:.12e}",
            ra.displacements[i],
            rb.displacements[i]
        );
    }
    let rscale = ra
        .reactions
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for i in 0..ra.reactions.len() {
        assert!(
            (ra.reactions[i] - rb.reactions[i]).abs() <= 1e-12 * rscale,
            "setShellMembraneLoad vs 手工节点力：反力 {i} {:.12e} vs {:.12e}",
            ra.reactions[i],
            rb.reactions[i]
        );
    }
    // 反力平衡：ΣR = −q·A（A = 1）
    let sum_rx: f64 = (0..4).map(|i| ra.reactions[6 * i]).sum();
    let sum_ry: f64 = (0..4).map(|i| ra.reactions[6 * i + 1]).sum();
    assert!(
        (sum_rx + q1).abs() <= 1e-9,
        "ΣRx 应为 −q1·A = {:.6e}，实际 {sum_rx:.12e}",
        -q1
    );
    assert!(
        (sum_ry + q2).abs() <= 1e-9,
        "ΣRy 应为 −q2·A = {:.6e}，实际 {sum_ry:.12e}",
        -q2
    );

    // 重复调用覆盖：先设 (999,999)，再设 (q1,q2) → 与直接设 (q1,q2) 逐位一致
    let mut cover = build(None);
    cover.set_shell_membrane_load(1, 999.0, 999.0).unwrap();
    cover.set_shell_membrane_load(1, q1, q2).unwrap();
    // 手工模型里的 addLoad 仍在；用一个纯属性模型对比
    let mut attr_only = FemModel::new(6);
    attr_only.add_node(1, 0.0, 0.0, 0.0).unwrap();
    attr_only.add_node(2, l, 0.0, 0.0).unwrap();
    attr_only.add_node(3, l, l, 0.0).unwrap();
    attr_only.add_node(4, 0.0, l, 0.0).unwrap();
    attr_only
        .add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None)
        .unwrap();
    attr_only.set_shell_membrane_load(1, 999.0, 999.0).unwrap();
    attr_only.set_shell_membrane_load(1, q1, q2).unwrap();
    attr_only.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    attr_only.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
    let rc = solve(&attr_only);
    for i in 0..ra.displacements.len() {
        assert_eq!(
            rc.displacements[i].to_bits(),
            ra.displacements[i].to_bits(),
            "重复调用应覆盖：自由度 {i}"
        );
    }

    // (0,0) 与不设膜荷载逐位一致（这里不能用 build(None)：那条路径会手工加荷载）
    let mut mn = FemModel::new(6);
    mn.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mn.add_node(2, l, 0.0, 0.0).unwrap();
    mn.add_node(3, l, l, 0.0).unwrap();
    mn.add_node(4, 0.0, l, 0.0).unwrap();
    mn.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None)
        .unwrap();
    mn.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    mn.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mz = build(Some((0.0, 0.0)));
    let rz = solve(&mz);
    let rn = solve(&mn);
    for i in 0..rn.displacements.len() {
        assert_eq!(
            rz.displacements[i].to_bits(),
            rn.displacements[i].to_bits(),
            "(0,0) 应与不设膜荷载逐位一致：自由度 {i}"
        );
    }

    // 错误码路径（非 shell4 / 非有限 / 未知单元）会构造 `JsError`，
    // 而 wasm-bindgen 导入函数在 native 上不可调用；这些断言放在
    // `scripts/smoke-membrane.mjs`（真实 wasm 产物）里执行。
}

/// wasm 侧验证**框架单元**：悬臂梁端部集中力（解析解 δ = PL³/3EI）
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn cantilever_frame_in_wasm() {
    let (e, a, i, l, p) = (200e9, 0.01, 1.0e-3, 5.0, 1000.0);
    let mut m = FemModel::new(3); // 2D 框架：u, v, θz
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    m.add_frame2d(1, 1, 2, e, a, i, false, false, None, None)
        .unwrap();
    m.fix_node(1, &[0, 1, 2]).unwrap();
    m.add_load(2, 1, -p).unwrap();

    let r = m.solve_static().unwrap();
    let u = r.displacements().to_vec();
    // 节点2 → 全局自由度 3,4,5（ux, uy, θz）
    let expected_v = -p * l * l * l / (3.0 * e * i);
    let expected_t = -p * l * l / (2.0 * e * i);
    assert!(
        (u[4] - expected_v).abs() / expected_v.abs() < 1e-10,
        "u_y = {}, expected {expected_v}",
        u[4]
    );
    assert!(
        (u[5] - expected_t).abs() / expected_t.abs() < 1e-10,
        "θz = {}, expected {expected_t}",
        u[5]
    );
}

// ========================================================================
// addLoad / setLoad 的插入语义（累加 vs 覆盖）
//
// 这些是 native 测试：成功路径不构造 `JsError`（wasm-bindgen 导入函数在
// native 上不可调用）；错误码路径由 `scripts/smoke-load-semantics.mjs`
// 在真实 wasm 产物上验证。
// ========================================================================

/// 2D 桁架（ndf = 2）：节点 1 全固定，节点 2 只放开轴向。
///
/// 轴向刚度 `EA/L` ⇒ 节点 2 轴向位移的解析解 `u = F·L/(E·A)`，便于逐位
/// 对拍；模型小、无转动自由度，荷载语义的差异不会被别的数值细节掩盖。
fn load_semantics_model() -> FemModel {
    let mut m = FemModel::new(2);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 2.0, 0.0, 0.0).unwrap();
    m.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
    m.fix_node(1, &[0, 1]).unwrap();
    m.fix_node(2, &[1]).unwrap();
    m
}

/// 节点 2 轴向自由度的全局索引（ndf = 2 ⇒ 位置 1 × 2 + 分量 0）。
const AXIAL_DOF: usize = 2;

/// 验收 1：同一 `(node, comp)` 两次 `addLoad(..., 100)` ⇒ 荷载 200。
#[test]
fn add_load_accumulates_on_same_dof() {
    let mut m = load_semantics_model();
    m.add_load(2, 0, 100.0).unwrap();
    m.add_load(2, 0, 100.0).unwrap();
    let f = *m
        .loads
        .get(&(2, 0))
        .expect("addLoad 后荷载集合里必须有 (2, 0)");
    assert!(
        (f - 200.0).abs() <= 1e-12,
        "两次 addLoad(100) 后该自由度荷载应为 200，实际 {f}"
    );

    // 位移 = F·L/(E·A) = 200 × 2 / (200e9 × 0.01) = 2e-7
    let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
    let expected = 200.0 * 2.0 / (200e9 * 0.01);
    let got = r.displacements[AXIAL_DOF];
    let rel = (got - expected).abs() / expected.abs();
    assert!(
        rel <= 1e-12,
        "累加后 u = {got:.12e}，期望 {expected:.12e}，相对误差 {rel:.2e}"
    );
}

/// 验收 2：`addLoad(100) + addLoad(100)` 与 `addLoad(200)` **逐位相同**。
#[test]
fn add_load_twice_is_bitwise_equal_to_single_sum() {
    let mut twice = load_semantics_model();
    twice.add_load(2, 0, 100.0).unwrap();
    twice.add_load(2, 0, 100.0).unwrap();

    let mut once = load_semantics_model();
    once.add_load(2, 0, 200.0).unwrap();

    let ra = fem_core::analysis::solve_linear(&twice.inner, &twice.loads).unwrap();
    let rb = fem_core::analysis::solve_linear(&once.inner, &once.loads).unwrap();
    for i in 0..ra.displacements.len() {
        assert_eq!(
            ra.displacements[i].to_bits(),
            rb.displacements[i].to_bits(),
            "位移自由度 {i} 不是逐位一致"
        );
    }
    for i in 0..ra.reactions.len() {
        assert_eq!(
            ra.reactions[i].to_bits(),
            rb.reactions[i].to_bits(),
            "反力自由度 {i} 不是逐位一致"
        );
    }
}

/// 验收 3：`addLoad(100)` 后 `setLoad(300)` ⇒ 300（显式覆盖，不累加）；
/// 覆盖之后 `addLoad` 继续从 300 累加。
#[test]
fn set_load_overwrites_existing_value() {
    let mut m = load_semantics_model();
    m.add_load(2, 0, 100.0).unwrap();
    m.set_load(2, 0, 300.0).unwrap();
    assert_eq!(
        m.loads.get(&(2, 0)).copied(),
        Some(300.0),
        "setLoad 必须覆盖而不是累加"
    );

    let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
    let expected = 300.0 * 2.0 / (200e9 * 0.01);
    let rel = (r.displacements[AXIAL_DOF] - expected).abs() / expected.abs();
    assert!(
        rel <= 1e-12,
        "setLoad(300) 后 u = {:.12e}，期望 {expected:.12e}，相对误差 {rel:.2e}",
        r.displacements[AXIAL_DOF]
    );

    // 覆盖后再累加：300 + 50 = 350（不是 100 + 50）
    m.add_load(2, 0, 50.0).unwrap();
    assert_eq!(
        m.loads.get(&(2, 0)).copied(),
        Some(350.0),
        "setLoad 之后 addLoad 应从新值继续累加"
    );
}

/// 验收 5（数值不变）：每个 `(node, comp)` 只调一次 `addLoad` 的既有调用
/// 与直接 `Loads::insert` 的旧路径**逐位一致**。
#[test]
fn single_add_load_matches_legacy_loads_map_bitwise() {
    let mut via_api = load_semantics_model();
    via_api.add_load(2, 0, 250.0).unwrap();

    let mut legacy_loads = Loads::new();
    legacy_loads.insert((2, 0), 250.0);
    let legacy = load_semantics_model();

    let ra = fem_core::analysis::solve_linear(&via_api.inner, &via_api.loads).unwrap();
    let rb = fem_core::analysis::solve_linear(&legacy.inner, &legacy_loads).unwrap();
    for i in 0..ra.displacements.len() {
        assert_eq!(
            ra.displacements[i].to_bits(),
            rb.displacements[i].to_bits(),
            "单次 addLoad 与旧 Loads::insert 路径在自由度 {i} 上不逐位一致"
        );
    }
    for i in 0..ra.reactions.len() {
        assert_eq!(
            ra.reactions[i].to_bits(),
            rb.reactions[i].to_bits(),
            "单次 addLoad 与旧 Loads::insert 路径的反力在自由度 {i} 上不逐位一致"
        );
    }
}

/// **`setNodeAxes` 绑定的成功路径**（native 也跑）：9 个数 → 内核结点局部轴，
/// 45° 斜支座的线性静力解与解析解一致；`clearNodeAxes` 恢复全局。
#[test]
fn set_node_axes_binding_roundtrip_and_solve() {
    let (e, a, l, p) = (200e9, 0.01, 4.0, 1000.0);
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let mut m = FemModel::new(3);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    m.add_truss(1, 1, 2, e, a, None).unwrap();
    m.fix_node(1, &[0, 1, 2]).unwrap();
    m.set_node_axes(2, &[c, c, 0.0, -c, c, 0.0, 0.0, 0.0, 1.0])
        .unwrap();
    m.fix_node(2, &[0, 2]).unwrap();
    m.add_load(2, 1, -p).unwrap();

    let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
    let k = e * a / l;
    assert!((r.displacements[3] - p / k).abs() / (p / k) < 1e-12);
    assert!((r.displacements[4] + p / k).abs() / (p / k) < 1e-12);
    assert!((r.reactions[3] - p).abs() / p < 1e-12);
    assert!((r.reactions[4] - p).abs() / p < 1e-12);

    m.clear_node_axes(2).unwrap();
    assert!(m.inner.node_axes(1).is_none());
    assert!(!m.inner.has_node_axes());
}

/// `setNodeAxes` 长度 ≠ 9 / 左手系 → `[INVALID_MODEL]`（wasm 侧错误映射）。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn set_node_axes_rejects_wrong_length_and_left_handed() {
    let mut m = FemModel::new(3);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    let err = m.set_node_axes(1, &[1.0, 0.0, 0.0]).unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("INVALID_MODEL"),
        "长度 ≠ 9 应报 INVALID_MODEL：{msg}"
    );
    let err = m
        .set_node_axes(1, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0])
        .unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("INVALID_MODEL"),
        "左手系应报 INVALID_MODEL：{msg}"
    );
}

/// **12 个独立释放开关的 wasm 绑定**（native 侧实跑成功路径）：
///
/// 1. `release_i/release_j` 位掩码与旧 `hinge` 语义一致（0x30 == 球铰）；
/// 2. 释放 bend_y 的悬臂挠度对 Timoshenko 解析解；
/// 3. 释放端力为 0、端位移出口给出真实转角（`u_b` 回代）；
/// 4. `setFrame3DReleases` 修改已添加单元后与"一开始就球铰"逐位一致。
///
/// 错误路径（非法位 / 机构 / 未知单元 / 非 frame3d）会构造 `JsError`，
/// 而 wasm-bindgen 导入函数在 native 上不可调用 —— 这些断言在
/// `frame3d_release_bits_wasm_runtime`（wasm32）里执行。
#[test]
fn frame3d_release_bits_binding() {
    use fem_core::analysis::solve_linear;
    let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3, 3.0);
    let g = e / (2.0 * (1.0 + nu));
    let as_z = 5.0 / 6.0 * a;
    let p = 5.0e3;

    // j 端释放 bend_z（bit 5 = 0x20，SAP2000 +X 悬臂下 -Z=-v 绕局部 w 弯曲）：
    // 自由端弯矩本来为 0，释放是 no-op
    let build = |release_j: Option<u32>, hinge2: bool| {
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_frame3d(
            1, 1, 2, e, a, iy, iz, j, false, hinge2, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, release_j,
        )
        .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_load(2, 2, -p).unwrap();
        m
    };

    let m_bit = build(Some(0x20), false);
    let r_bit = solve_linear(&m_bit.inner, &m_bit.loads).unwrap();
    // 端部位移 = 解析挠度（Timoshenko，绕 w 弯曲用 Iz）
    let expect = -(p * l * l * l / (3.0 * e * iz) + p * l / (g * as_z));
    let got = r_bit.displacements[8]; // 节点 2 的 uz
    assert!(
        (got - expect).abs() / expect.abs() < 1e-10,
        "位掩码释放 bend_z 的悬臂挠度 {got} vs 解析 {expect}"
    );
    // 释放端力恒为 0（rw2 = 局部索引 11）
    assert!(
        r_bit.element_forces[0].local[11].abs() < 1e-9 * p * l,
        "释放端弯矩应为 0：{}",
        r_bit.element_forces[0].local[11]
    );
    // 端位移出口：释放端 rw2 是回代得到的真实转角
    let ed = &r_bit.element_end_displacements[0].local;
    assert_eq!(ed.len(), 12);
    assert!(
        (ed[11].abs() - p * l * l / (2.0 * e * iz)).abs() < 1e-9 * p * l * l / (2.0 * e * iz),
        "端部转角应 = PL²/2EIz，实际 {}",
        ed[11]
    );

    // 位掩码 0x30（ry+rz）与旧 hinge2 逐位一致
    let m_hinge = build(None, true);
    let m_bits = build(Some(0x30), false);
    let r_hinge = solve_linear(&m_hinge.inner, &m_hinge.loads).unwrap();
    let r_bits = solve_linear(&m_bits.inner, &m_bits.loads).unwrap();
    for (x, y) in r_hinge
        .displacements
        .iter()
        .zip(r_bits.displacements.iter())
    {
        assert_eq!(x.to_bits(), y.to_bits(), "0x30 与 hinge 位移不一致");
    }
    for (x, y) in r_hinge.element_forces[0]
        .local
        .iter()
        .zip(r_bits.element_forces[0].local.iter())
    {
        assert_eq!(x.to_bits(), y.to_bits(), "0x30 与 hinge 端力不一致");
    }

    // setFrame3DReleases：把固接悬臂 j 端改为球铰，结果 == 一开始就球铰
    let m_set = build(None, false);
    let mut m_set = m_set;
    m_set.set_frame3d_releases(1, 0, 0x30).unwrap();
    let r_set = solve_linear(&m_set.inner, &m_set.loads).unwrap();
    for (x, y) in r_hinge.element_forces[0]
        .local
        .iter()
        .zip(r_set.element_forces[0].local.iter())
    {
        assert_eq!(x.to_bits(), y.to_bits(), "setFrame3DReleases 后端力不一致");
    }
}

/// **wasm32 实跑**：`addFrame3D` 的位掩码释放 + `elementEndDisplacements`
/// 跨边界（`Float64Array`）可用。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn frame3d_release_bits_wasm_runtime() {
    let (e, nu, a, iy, iz, j, l, p) = (200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3, 3.0, 5.0e3);
    let g = e / (2.0 * (1.0 + nu));
    let as_z = 5.0 / 6.0 * a;
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, l, 0.0, 0.0).unwrap();
    // j 端释放 bend_z（0x20，SAP2000 +X 悬臂下 -Z=-v 绕 w 弯曲）
    m.add_frame3d(
        1,
        1,
        2,
        e,
        a,
        iy,
        iz,
        j,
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
        Some(0x20),
    )
    .unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_load(2, 2, -p).unwrap();
    let r = m.solve_static().unwrap();
    let u = r.displacements().to_vec();
    let expect = -(p * l * l * l / (3.0 * e * iz) + p * l / (g * as_z));
    let got = u[8];
    assert!(
        (got - expect).abs() / expect.abs() < 1e-9,
        "wasm32 位掩码释放挠度 {got} vs 解析 {expect}"
    );
    let ed = r.element_end_displacements().to_vec();
    assert_eq!(ed.len(), 12);
    assert!(ed[11].abs() > 1e-9, "释放端 rw2 端位移应非零：{}", ed[11]);
    assert_eq!(
        r.element_end_displacement_offsets().to_vec(),
        vec![0u32, 12],
        "端位移 offsets 应为 [0, 12]"
    );

    // ---- 错误路径（只在 wasm32 可构造 JsError） ----
    // 1) 非法位 0x40
    let mut bad = FemModel::new(6);
    bad.add_node(1, 0.0, 0.0, 0.0).unwrap();
    bad.add_node(2, l, 0.0, 0.0).unwrap();
    let err = bad
        .add_frame3d(
            1,
            1,
            2,
            e,
            a,
            iy,
            iz,
            j,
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
            Some(0x40),
        )
        .unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("INVALID_MODEL") && msg.contains("0x40"),
        "非法位应报 INVALID_MODEL 并给出掩码：{msg}"
    );

    // 2) 两端同时释放 ux → 机构
    let mut mech = FemModel::new(6);
    mech.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mech.add_node(2, l, 0.0, 0.0).unwrap();
    let err = mech
        .add_frame3d(
            1,
            1,
            2,
            e,
            a,
            iy,
            iz,
            j,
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
            Some(0x01),
            Some(0x01),
        )
        .unwrap_err();
    let msg = format!("{err:?}");
    assert!(
        msg.contains("INVALID_MODEL") && msg.contains("机构"),
        "两端同释放 ux 应报机构：{msg}"
    );

    // 3) setFrame3DReleases：非法组合失败后原状态不变
    let mut mm = FemModel::new(6);
    mm.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mm.add_node(2, l, 0.0, 0.0).unwrap();
    mm.add_frame3d(
        1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None,
    )
    .unwrap();
    mm.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    mm.add_load(2, 2, -p).unwrap();
    // 初始固接解（仅用于确认非法调用前后可正常求解）
    mm.solve_static().unwrap();
    mm.set_frame3d_releases(1, 0, 0x30).unwrap();
    let err = mm.set_frame3d_releases(1, 0x01, 0x01).unwrap_err();
    assert!(format!("{err:?}").contains("INVALID_MODEL"));
    let err = mm.set_frame3d_releases(999, 0, 0).unwrap_err();
    assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
    // 失败后释放集不变：端力仍与固接时一致
    let r1 = mm.solve_static().unwrap();
    // 注意：第一次 set 成功把 j 端改为球铰，这里比较的是"非法调用未改动"，
    // 故与成功设置后的结果一致（重新算一次作为基准）
    let mut mm2 = FemModel::new(6);
    mm2.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mm2.add_node(2, l, 0.0, 0.0).unwrap();
    mm2.add_frame3d(
        1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
        None, None, None, None, None, None, None,
    )
    .unwrap();
    mm2.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    mm2.add_load(2, 2, -p).unwrap();
    mm2.set_frame3d_releases(1, 0, 0x30).unwrap();
    let r2 = mm2.solve_static().unwrap();
    for (x, y) in r1
        .element_forces()
        .to_vec()
        .iter()
        .zip(r2.element_forces().to_vec().iter())
    {
        assert_eq!(x.to_bits(), y.to_bits(), "非法调用不应改变释放状态");
    }

    // 4) 非 frame3d 单元 → NOT_IMPLEMENTED
    let mut mt = FemModel::new(3);
    mt.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mt.add_node(2, l, 0.0, 0.0).unwrap();
    mt.add_truss(1, 1, 2, e, a, None).unwrap();
    let err = mt.set_frame3d_releases(1, 0, 0).unwrap_err();
    assert!(
        format!("{err:?}").contains("NOT_IMPLEMENTED"),
        "非 frame3d 单元应报 NOT_IMPLEMENTED：{err:?}"
    );
}

/// Native 端冒烟测试：WASM 绑定的 Stage 5 正交各向异性与双模量接口正确落入内核单元并给出解析精度响应。
#[test]
fn wasm_orthotropic_builders_and_solves_smoke() {
    // 1. addTrussBimodular
    let solve_bar = |force: f64| -> f64 {
        let mut m = FemModel::new(2);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 2.0, 0.0, 0.0).unwrap();
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();
        m.add_truss_bimodular(1, 1, 2, 200e9, 50e9, 1e-4).unwrap();
        m.add_load(2, 0, force).unwrap();
        fem_core::nonlinear::solve_static_nonlinear(
            &m.inner,
            &m.loads,
            &fem_core::nonlinear::NonlinearOptions::default(),
        )
        .unwrap()
        .displacements[2]
    };
    let u_t = solve_bar(10_000.0);
    let u_c = solve_bar(-10_000.0);
    assert!((u_c.abs() / u_t - 4.0).abs() < 1e-10);

    // 2. setFrame3DOrthoShear
    let mut mf = FemModel::new(6);
    mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mf.add_node(2, 2.0, 0.0, 0.0).unwrap();
    mf.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    mf.add_frame3d(
        1,
        1,
        2,
        12e9,
        0.08,
        0.4 * 0.2_f64.powi(3) / 12.0,
        0.2 * 0.4_f64.powi(3) / 12.0,
        0.0005,
        false,
        false,
        None,
        None,
        None,
        Some(0.3),
        Some((5.0 / 6.0) * 0.08),
        Some((5.0 / 6.0) * 0.08),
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
    mf.set_frame3d_ortho_shear(1, 0.5e9, 3.0e9, 0.8e9).unwrap();
    mf.add_load(2, 2, 10_000.0).unwrap();
    let rf = fem_core::analysis::solve_linear(&mf.inner, &mf.loads).unwrap();
    let exact_vz = 10_000.0 * 8.0 / (3.0 * 12e9 * (0.2 * 0.4_f64.powi(3) / 12.0))
        + 10_000.0 * 2.0 / (0.5e9 * (5.0 / 6.0) * 0.08);
    assert!((rf.displacements[6 + 2] - exact_vz).abs() / exact_vz < 1e-12);

    // 3. setElementOrthotropic2D (Quad4 + Shell4 + Plate4 + Membrane4Corotational)
    let mut mq = FemModel::new(2);
    mq.add_node(1, 0.0, 0.0, 0.0).unwrap();
    mq.add_node(2, 1.0, 0.0, 0.0).unwrap();
    mq.add_node(3, 1.0, 1.0, 0.0).unwrap();
    mq.add_node(4, 0.0, 1.0, 0.0).unwrap();
    mq.fix_node(1, &[0, 1]).unwrap();
    mq.fix_node(2, &[1]).unwrap();
    mq.add_quad4(1, &[1, 2, 3, 4], 1.0, 0.0, 1.0, false)
        .unwrap();
    mq.set_element_orthotropic_2d(
        1,
        140e9,
        10e9,
        0.3,
        5e9,
        30.0_f64.to_radians(),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    mq.add_load(2, 0, 0.5e6).unwrap();
    mq.add_load(3, 0, 0.5e6).unwrap();
    mq.add_load(4, 0, -0.5e6).unwrap();
    let rq = fem_core::analysis::solve_linear(&mq.inner, &mq.loads).unwrap();
    // 偏轴拉伸引起节点 4 剪切畸变 u_x4 != 0
    assert!(rq.displacements[6].abs() > 1e-6);

    // 4. setElementOrthotropic3D on Hex8 (自由正交热膨胀 -> 零机械应力)
    let mut mh = FemModel::new(3);
    let cube = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    for (i, c) in cube.iter().enumerate() {
        mh.add_node((i + 1) as u32, c[0], c[1], c[2]).unwrap();
    }
    mh.fix_node(1, &[0, 1, 2]).unwrap();
    mh.fix_node(2, &[1, 2]).unwrap();
    mh.fix_node(4, &[2]).unwrap();
    mh.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0, 0.0)
        .unwrap();
    mh.set_element_orthotropic_3d(
        1,
        15e9,
        1.2e9,
        0.8e9,
        0.35,
        0.42,
        0.45,
        1.0e9,
        0.25e9,
        0.9e9,
        Some(vec![0.25, -0.1, 0.15]),
        None,
        Some(5e-6),
        Some(2.5e-5),
        Some(5e-5),
    )
    .unwrap();
    mh.set_solid_temperature(1, 0.0, 100.0).unwrap();
    let rh = fem_core::analysis::solve_linear(&mh.inner, &mh.loads).unwrap();
    let stresses = mh.inner.solid_stresses(&rh.displacements).unwrap();
    assert!(stresses[0].centroid.von_mises < 1e-2);
}

/// `wasm32` 端验证 Stage 5 正交各向异性 JS API 与错误门禁（`INVALID_MODEL` / `NOT_IMPLEMENTED` / `UNKNOWN_ELEMENT`）。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm_orthotropic_api_and_error_gates() {
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 1.0, 0.0, 0.0).unwrap();
    m.add_node(3, 1.0, 1.0, 0.0).unwrap();
    m.add_node(4, 0.0, 1.0, 0.0).unwrap();
    m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.add_shell4(1, &[1, 2, 3, 4], 1.0, 0.0, 0.1, 0.0, Some(-1000.0))
        .unwrap();
    m.set_element_orthotropic_2d(
        1,
        120e9,
        15e9,
        0.3,
        6e9,
        0.0,
        None,
        None,
        None,
        None,
        None,
        Some(1e8),
        Some(5e9),
    )
    .unwrap();
    let res = m.solve_static().unwrap();
    let disp = res.displacements().to_vec();
    assert!(disp[6 + 2] < 0.0);

    // 未知单元
    let err = m
        .set_element_orthotropic_2d(
            999, 100e9, 10e9, 0.3, 5e9, 0.0, None, None, None, None, None, None, None,
        )
        .unwrap_err();
    assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));

    // 非法双模量或部分参数缺失 -> INVALID_MODEL
    let err_tup = m
        .set_element_orthotropic_2d(
            1,
            100e9,
            10e9,
            0.3,
            5e9,
            0.0,
            Some(12e9),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(format!("{err_tup:?}").contains("INVALID_MODEL"));

    // 非法单元类型 -> NOT_IMPLEMENTED
    let err_ni = m.set_frame3d_ortho_shear(1, 1e9, 1e9, 1e9).unwrap_err();
    assert!(format!("{err_ni:?}").contains("NOT_IMPLEMENTED"));
}

/// **native 侧逐模端力打包语义**：`pack_modal_forces` 是 wasm getter 与 sidecar
/// 列的共同布局来源，这里验证 CSR 偏移、逐模偏移、反力表与显式缺省。
#[test]
fn pack_modal_forces_layout_and_omissions() {
    use fem_core::modal::{recover_modal_forces, solve_modal, ModalOptions};

    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = FemModel::new(1);
    model.add_node(1, 0.0, 0.0, 0.0).unwrap();
    model.add_node(2, l, 0.0, 0.0).unwrap();
    model.add_truss(1, 1, 2, e, a, None).unwrap();
    model.fix_node(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model.add_spring(2, 0, 2.0e5).unwrap();

    let modal = solve_modal(
        &model.inner,
        &ModalOptions {
            num_modes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let forces = recover_modal_forces(&model.inner, &modal).unwrap();
    let packed = crate::results::pack_modal_forces(&forces);
    assert!(packed.included);
    assert!(packed.element_forces_available);
    assert!(packed.reactions_available);
    assert_eq!(packed.element_ids, vec![1]);
    assert_eq!(packed.element_force_offsets, vec![0, 2]);
    assert_eq!(packed.mode_element_force_offsets, vec![0, 2]);
    assert_eq!(packed.mode_element_forces.len(), 2);
    assert_eq!(packed.reaction_dofs, vec![0]);
    assert_eq!(packed.omitted_reaction_dofs, vec![1]);
    assert_eq!(packed.mode_reactions.len(), 2);
    assert_eq!(packed.mode_reactions[1], 0.0);
    assert!(packed.omitted.iter().any(|(q, _)| q == "spring-reactions"));
    assert!(packed.omitted.iter().any(|(q, _)| q == "element-stresses"));
    let k = e * a / l;
    let phi = modal.modes[0][1];
    assert!((packed.mode_element_forces[0] - (-k * phi)).abs() < 1e-6 * k * phi.abs().max(1.0));
    assert!((packed.mode_reactions[0] - (-k * phi)).abs() < 1e-6 * k * phi.abs().max(1.0));
}

/// F-17：逐模端力整表省略时偏移数组必须为空（不是 `[0]`），且 `numModes`
/// 仍要如实给出本次模态阶数。
#[test]
fn pack_modal_forces_omitted_table_has_empty_offsets_and_num_modes() {
    use fem_core::modal::{ModalForceOmission, ModalForces};

    let forces = ModalForces {
        num_modes: 3,
        element_forces: None,
        reactions: Some(vec![vec![0.0; 2]; 3]),
        reaction_dofs: vec![0],
        omitted_reaction_dofs: Vec::new(),
        omitted: vec![ModalForceOmission {
            quantity: "mode-element-forces",
            reason: "over cap".into(),
        }],
    };
    let packed = crate::results::pack_modal_forces(&forces);
    assert_eq!(packed.num_modes, 3);
    assert!(!packed.element_forces_available);
    assert!(
        packed.element_force_offsets.is_empty(),
        "整表省略时 elementForceOffsets 必须为空，不能是 [0]"
    );
    assert!(
        packed.mode_element_force_offsets.is_empty(),
        "整表省略时 modeElementForceOffsets 必须为空，不能是 [0]"
    );
    assert!(packed.element_ids.is_empty());
    assert!(packed.mode_element_forces.is_empty());
    assert!(packed.reactions_available);
    assert_eq!(packed.mode_reactions.len(), 6);
}

/// B-06：可配置模态收敛参数的 wasm 入口（`solveModalWithOptions` /
/// `solveModalWithForcesWithOptions`）必须把参数真正交给内核，而不是只做签名。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn modal_options_bindings_forward_parameters_to_kernel() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = FemModel::new(1);
    model.add_node(1, 0.0, 0.0, 0.0).unwrap();
    model.add_node(2, l, 0.0, 0.0).unwrap();
    model.add_truss(1, 1, 2, e, a, None).unwrap();
    model.fix_node(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    // maxIter=1：内核至少需要两轮才判收敛，结果必须 converged=false。
    let one_iteration = model
        .solve_modal_with_options_js(1.0, 1e-10, 1.0, 8.0)
        .unwrap();
    assert!(
        !one_iteration.converged(),
        "maxIter=1 必须到达内核并阻止收敛"
    );

    // 放宽迭代上限 / 容差、改子空间额外维数后同一模型仍应正常收敛。
    // （频率等 Float64Array getter 只能在 wasm32 构造，这里只断言与 JS 无关的
    // 标量字段；数值对拍由 sidecar / 内核测试覆盖。）
    let configured = model
        .solve_modal_with_options_js(1.0, 1e-8, 200.0, 12.0)
        .unwrap();
    assert!(configured.converged());
    let default = model.solve_modal_js(1).unwrap();
    assert!(default.converged());

    // 带逐模力的版本同样接受并转发参数；maxIter=1 也必须真正阻止收敛。
    let forced_one = model
        .solve_modal_with_forces_with_options_js(1.0, 1e-10, 1.0, 8.0)
        .unwrap();
    assert!(
        !forced_one.converged(),
        "solveModalWithForcesWithOptions 的 maxIter=1 必须到达内核"
    );
    assert!(forced_one.mode_forces().included());
    let forced = model
        .solve_modal_with_forces_with_options_js(1.0, 1e-8, 200.0, 12.0)
        .unwrap();
    assert!(forced.converged());
    assert!(forced.mode_forces().included());
    assert_eq!(forced.mode_forces().num_modes(), 1);

    // 参数非法必须显式报错，不能静默退回默认值，也不能把负数卷成 u32 最大值。
    assert!(model
        .solve_modal_with_options_js(0.0, 1e-10, 100.0, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 0.0, 100.0, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, f64::NAN, 100.0, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 1e-10, 0.0, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 1e-10, -1.0, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 1e-10, 100.0, -1.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 1e-10, 1.5, 8.0)
        .is_err());
    assert!(model
        .solve_modal_with_options_js(1.0, 1e-10, 100.0, 1.5)
        .is_err());
}

/// **wasm32 侧逐模端力 / 反力 API 冒烟**：
/// `solveModalWithForces` 的 getter 布局、`solveModal` 默认不包含逐模力、
/// 以及 `omitted` 显式说明。
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn modal_with_forces_wasm_api_exposes_per_mode_tables() {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = FemModel::new(1);
    model.add_node(1, 0.0, 0.0, 0.0).unwrap();
    model.add_node(2, l, 0.0, 0.0).unwrap();
    model.add_truss(1, 1, 2, e, a, None).unwrap();
    model.fix_node(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();

    let r = model.solve_modal_with_forces_js(1).unwrap();
    let modes = r.modes();
    let phi = js_sys::Float64Array::from(modes.get(0)).to_vec();
    let mf = r.mode_forces();
    assert!(mf.included());
    assert_eq!(mf.num_modes(), 1, "numModes 必须等于本次模态阶数");
    assert!(mf.element_forces_available());
    assert!(mf.reactions_available());
    assert_eq!(mf.element_ids().to_vec(), vec![1]);
    assert_eq!(mf.element_force_offsets().to_vec(), vec![0, 2]);
    assert_eq!(mf.mode_element_force_offsets().to_vec(), vec![0, 2]);
    let fe = mf.mode_element_forces().to_vec();
    assert_eq!(fe.len(), 2);
    let k = e * a / l;
    assert!((fe[0] - (-k * phi[1])).abs() < 1e-6 * k * phi[1].abs().max(1.0));
    assert!((fe[1] - (k * phi[1])).abs() < 1e-6 * k * phi[1].abs().max(1.0));
    assert_eq!(mf.reaction_dofs().to_vec(), vec![0]);
    assert!(mf.omitted_reaction_dofs().to_vec().is_empty());
    let reactions = mf.mode_reactions().to_vec();
    assert_eq!(reactions.len(), 2);
    assert!((reactions[0] - (-k * phi[1])).abs() < 1e-6 * k * phi[1].abs().max(1.0));
    assert_eq!(reactions[1], 0.0);
    let omitted = mf.omitted();
    let mut keys = Vec::new();
    for i in 0..omitted.length() {
        let obj = omitted.get(i);
        let key = js_sys::Reflect::get(&obj, &JsValue::from_str("quantity"))
            .unwrap()
            .as_string()
            .unwrap();
        let reason = js_sys::Reflect::get(&obj, &JsValue::from_str("reason"))
            .unwrap()
            .as_string()
            .unwrap();
        assert!(!reason.is_empty());
        keys.push(key);
    }
    assert!(keys.iter().any(|s| s == "element-stresses"));
    assert!(keys.iter().any(|s| s == "von-mises"));

    // 既有 solveModal 不改变语义：默认不包含逐模力字段。
    let plain = model.solve_modal_js(1).unwrap();
    let pmf = plain.mode_forces();
    assert!(!pmf.included());
    assert_eq!(pmf.num_modes(), 0, "未请求逐模力时 numModes 为 0");
    assert!(!pmf.element_forces_available());
    assert!(pmf.mode_element_forces().to_vec().is_empty());
    assert_eq!(plain.frequencies().to_vec().len(), 1);
}

/// `addLinkEx` / `addNonlinearLink` 的 JSON 参数在 wasm 绑定层正确落到内核，
/// 并可通过稳态谐波与非线性瞬态内核入口求解（native 侧检查，不依赖 JS 数组）。
#[test]
fn link_ex_and_nonlinear_link_wasm_bindings() {
    let mut m = FemModel::new(6);
    m.add_node(1, 0.0, 0.0, 0.0).unwrap();
    m.add_node(2, 0.0, 0.0, 0.0).unwrap();
    m.add_link_ex(1, 1, 2, r#"{"k":[1000.0,0,0,0,0,0],"mass":4.0,"beta":0.0}"#)
        .unwrap();
    m.add_nonlinear_link(
        2,
        1,
        2,
        "damper",
        r#"{"directions":{"U1":{"nonlinear":true,"damping":5.0,"dampingExponent":1.0}}}"#,
    )
    .unwrap();
    m.fix_node(1, &[1, 2, 3, 4, 5]).unwrap();
    m.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.loads.insert((1, 0), 10.0);

    // 稳态谐波 f = 0：u = 10/1000 = 0.01
    let ss = fem_core::steady_state::solve_steady_state(
        &m.inner,
        &m.loads,
        &[],
        None,
        &[0.0],
        &Default::default(),
    )
    .unwrap();
    assert!((ss.points[0].displacement_real[0] - 0.01).abs() < 1e-12);

    // 非线性瞬态：2 个 Link × 18 值
    let opts = fem_core::nonlinear_transient::NonlinearTransientOptions {
        dt: 0.01,
        steps: 5,
        alpha: 0.0,
        ..Default::default()
    };
    let tr =
        fem_core::nonlinear_transient::solve_nonlinear_transient(&m.inner, &[], &opts).unwrap();
    assert_eq!(tr.time.len(), 6);
    assert_eq!(tr.link_forces[0].len(), 36);
    assert_eq!(tr.link_element_ids, vec![1, 2]);
}
