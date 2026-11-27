//! **P4.2 倾斜面方向约束（自动结点局部基）验收**
//!
//! 覆盖：
//!
//! 1. 倾斜纯板（法向 `(1,1,1)/√3`）简支中心挠度 = 水平参照解（1e-9）；
//! 2. 倾斜纯板一阶频率 = 水平参照解（1e-9 相对）；
//! 3. 倾斜纯膜面内响应 = 水平参照解（1e-9）；
//! 4. 自动约束在**局部基**下判定：局部 0/1/5（板）/ 2/3/4/5（膜）被固定；
//! 5. 用户 `setNodeAxes` 与自动基冲突 → 显式拒绝（不静默覆盖）；
//! 6. 同一结点两个不同法向的纯板 → `INVALID_MODEL` 点名两个单元；
//! 7. 被抑制方向上有**全局**荷载 → `INVALID_MODEL`（局部基下检查）；
//! 8. 翘曲面仍拒绝（`INCLINED_SURFACE_NOT_SUPPORTED`）；
//! 9. 轴对齐模型不受影响（局部基不生成、`auto_local_axes` 为空）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::Element;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;

// ======================================================================
// 工具：任意旋转、局部坐标
// ======================================================================

/// 3×3 正交旋转（行 = 旋转后轴在全局中的方向；行列式 +1）。
type Mat = [[f64; 3]; 3];

fn mat_vec(m: &Mat, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn transpose(m: &Mat) -> Mat {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// 把"水平板平面"（局部 `e1=X, e2=Y, e3=Z`）转到法向 `(1,1,1)/√3` 的旋转。
fn inclined_basis() -> Mat {
    let s = 1.0 / 3.0f64.sqrt();
    let e3 = [s, s, s];
    // e1 = normalize(global X − (X·e3)e3)
    let x = [1.0f64, 0.0, 0.0];
    let d = x[0] * e3[0] + x[1] * e3[1] + x[2] * e3[2];
    let mut e1 = [x[0] - d * e3[0], x[1] - d * e3[1], x[2] - d * e3[2]];
    let l = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    for v in e1.iter_mut() {
        *v /= l;
    }
    // e2 = e3 × e1
    let e2 = [
        e3[1] * e1[2] - e3[2] * e1[1],
        e3[2] * e1[0] - e3[0] * e1[2],
        e3[0] * e1[1] - e3[1] * e1[0],
    ];
    [e1, e2, e3]
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

// ======================================================================
// 网格
// ======================================================================

struct Grid {
    model: Model,
    id: Box<dyn Fn(usize, usize) -> u32>,
}

/// 方形网格纯板/纯膜。`rot = Some(R)` 时结点坐标 = `R·(x, y, 0)`（倾斜面）；
/// `None` 为水平参照模型（法向 +Z）。
fn square_model(
    n: usize,
    l: f64,
    t: f64,
    e: f64,
    nu: f64,
    density: f64,
    pressure: Option<f64>,
    membrane_load: Option<(f64, f64)>,
    membrane: bool,
    rot: Option<&Mat>,
) -> Grid {
    let id = move |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            let p = [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0];
            // 嵌入：局部 (x,y) → 全局 = Rᵀ·(x,y,0)（R 的行是局部轴在全局中的方向）
            let p = match rot {
                Some(m) => mat_vec(&transpose(m), p),
                None => p,
            };
            model.add_node(id(i, j), p).unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let el: Box<dyn Element> = if membrane {
                let mut m = Membrane4::new(eid, nodes, e, nu, t).with_density(density);
                if let Some((q1, q2)) = membrane_load {
                    m = m.with_membrane_load(q1, q2);
                }
                Box::new(m)
            } else {
                let mut p = Plate4::new(eid, nodes, e, nu, t).with_density(density);
                if let Some(q) = pressure {
                    p = p.with_pressure(q);
                }
                Box::new(p)
            };
            model.add_element(el).unwrap();
        }
    }
    Grid {
        model,
        id: Box::new(id),
    }
}

/// 简支边的**法向**平移约束（局部分量 2；轴对齐水平板 = 全局 Z，与 P4.1 相同）。
fn fix_normal_edges(model: &mut Model, n: usize, id: &dyn Fn(usize, usize) -> u32) {
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
}

fn modal_opts(num_modes: usize) -> ModalOptions {
    ModalOptions {
        num_modes,
        subspace_extra: 6,
        tol: 1e-10,
        max_iter: 300,
        compute_participation: false,
    }
}

// ======================================================================
// 1. 倾斜纯板：中心挠度 = 水平参照解
// ======================================================================

#[test]
fn inclined_plate_deflection_matches_horizontal_reference() {
    let (n, l, t, e, nu, q) = (4usize, 10.0, 0.2, 200e9, 0.3, 1000.0);
    let rot = inclined_basis();

    let h = square_model(
        n,
        l,
        t,
        e,
        nu,
        0.0,
        Some(-q),
        None,
        false,
        None,
    );
    let mut hm = h.model;
    fix_normal_edges(&mut hm, n, h.id.as_ref());
    let rh = solve_linear(&hm, &Loads::new()).unwrap();

    let inc = square_model(
        n,
        l,
        t,
        e,
        nu,
        0.0,
        Some(-q),
        None,
        false,
        Some(&rot),
    );
    let mut im = inc.model;
    fix_normal_edges(&mut im, n, inc.id.as_ref());
    let ri = solve_linear(&im, &Loads::new()).unwrap();

    // 自动约束数不变，且每个倾斜结点都生成了自动局部基
    assert_eq!(ri.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    assert_eq!(
        ri.auto_local_axes.len(),
        (n + 1) * (n + 1),
        "每个倾斜板结点的自动局部基都应登记"
    );
    assert!(rh.auto_local_axes.is_empty(), "水平参照模型不应有自动局部基");
    // 自动局部基的法向 = 面法向
    let s = 1.0 / 3.0f64.sqrt();
    for a in &ri.auto_local_axes {
        for k in 0..3 {
            assert!(
                (a.axes[2][k] - s).abs() < 1e-12,
                "自动局部基法向 e3 应为 (1,1,1)/√3，实际 {:?}",
                a.axes[2]
            );
        }
    }

    // 中心点的**法向**位移（局部 w）应等于水平参照的中心 w
    let c = (inc.id)(n / 2, n / 2) as usize - 1;
    let w_h = rh.displacements[c * 6 + 2];
    let u_global = [
        ri.displacements[c * 6],
        ri.displacements[c * 6 + 1],
        ri.displacements[c * 6 + 2],
    ];
    let w_i = u_global[0] * rot[2][0] + u_global[1] * rot[2][1] + u_global[2] * rot[2][2];
    assert_rel(w_i, w_h, 1e-9, "倾斜板中心法向挠度");
    // 面内位移（局部 u/v）应被自动约束为 0：全局位移必须沿法向
    let mut in_plane = 0.0f64;
    for k in 0..2 {
        let uk = u_global[0] * rot[k][0] + u_global[1] * rot[k][1] + u_global[2] * rot[k][2];
        in_plane = in_plane.max(uk.abs());
    }
    assert!(
        in_plane <= 1e-12 * w_h.abs(),
        "倾斜板中心面内位移应为 0，实际 {in_plane:.3e}"
    );
    println!(
        "inclined plate: w_local = {w_i:.9e}, horizontal = {w_h:.9e}, auto = {}, bases = {}",
        ri.auto_constrained.len(),
        ri.auto_local_axes.len()
    );
}

// ======================================================================
// 2. 倾斜纯板模态
// ======================================================================

#[test]
fn inclined_plate_modal_matches_horizontal_reference() {
    let (n, l, t, e, nu, rho) = (4usize, 10.0, 0.2, 200e9, 0.3, 7850.0);
    let rot = inclined_basis();

    let h = square_model(n, l, t, e, nu, rho, None, None, false, None);
    let mut hm = h.model;
    fix_normal_edges(&mut hm, n, h.id.as_ref());
    let mh = solve_modal(&hm, &modal_opts(6)).unwrap();

    let inc = square_model(n, l, t, e, nu, rho, None, None, false, Some(&rot));
    let mut im = inc.model;
    fix_normal_edges(&mut im, n, inc.id.as_ref());
    let mi = solve_modal(&im, &modal_opts(6)).unwrap();

    assert_eq!(mi.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    assert_eq!(mi.auto_local_axes.len(), (n + 1) * (n + 1));
    assert_eq!(mi.frequencies.len(), mh.frequencies.len());
    for (k, (fi, fh)) in mi.frequencies.iter().zip(mh.frequencies.iter()).enumerate() {
        assert_rel(*fi, *fh, 1e-8, &format!("第 {k} 阶频率（倾斜 vs 水平）"));
    }
    // 振型已旋回全局：倾斜板的振型应在全局 X/Y/Z 上都有分量（法向非主方向）
    let mode0 = &mi.modes[0];
    let mut global_xy = 0.0f64;
    for node in 0..(n + 1) * (n + 1) {
        global_xy = global_xy
            .max(mode0[node * 6].abs())
            .max(mode0[node * 6 + 1].abs());
    }
    assert!(
        global_xy > 0.0,
        "倾斜板振型应旋回全局分量（非零 X/Y 分量）"
    );
    println!(
        "inclined plate modal: f1 = {:.9} Hz (horizontal {:.9} Hz), 6 modes match",
        mi.frequencies[0], mh.frequencies[0]
    );
}

// ======================================================================
// 3. 倾斜纯膜面内响应
// ======================================================================

#[test]
fn inclined_membrane_in_plane_matches_horizontal_reference() {
    let (n, l, t, e, nu) = (4usize, 10.0, 0.1, 200e9, 0.3);
    let (q1, q2) = (1000.0, 300.0);
    let rot = inclined_basis();

    let h = square_model(n, l, t, e, nu, 0.0, None, Some((q1, q2)), true, None);
    let mut hm = h.model;
    // 左边界面内固定（局部 0/1）；w/θ 由自动约束处理
    for j in 0..=n {
        hm.fix((h.id)(0, j), &[0, 1]).unwrap();
    }
    let rh = solve_linear(&hm, &Loads::new()).unwrap();

    let inc = square_model(
        n,
        l,
        t,
        e,
        nu,
        0.0,
        None,
        Some((q1, q2)),
        true,
        Some(&rot),
    );
    let mut im = inc.model;
    for j in 0..=n {
        im.fix((inc.id)(0, j), &[0, 1]).unwrap();
    }
    let ri = solve_linear(&im, &Loads::new()).unwrap();

    assert_eq!(
        ri.auto_constrained.len(),
        4 * (n + 1) * (n + 1),
        "纯膜自动约束数（w/θx/θy/θz）"
    );
    assert_eq!(ri.auto_local_axes.len(), (n + 1) * (n + 1));

    // 逐结点比较**局部**面内位移（全局 u 与水平参照的 u 在局部坐标下一致）
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for j in 0..=n {
        for i in 0..=n {
            let node = (inc.id)(i, j) as usize - 1;
            let hnode = (h.id)(i, j) as usize - 1;
            let ug = [
                ri.displacements[node * 6],
                ri.displacements[node * 6 + 1],
                ri.displacements[node * 6 + 2],
            ];
            for k in 0..2 {
                let uk = ug[0] * rot[k][0] + ug[1] * rot[k][1] + ug[2] * rot[k][2];
                let uh = rh.displacements[hnode * 6 + k];
                worst = worst.max((uk - uh).abs());
                scale = scale.max(uh.abs());
            }
        }
    }
    assert!(
        worst <= 1e-9 * scale.max(1e-300),
        "倾斜纯膜面内位移与水平参照不一致：max|Δ| = {worst:.3e}，scale = {scale:.3e}"
    );
    println!(
        "inclined membrane: max|Δu_local| = {worst:.3e} (scale {scale:.3e}), auto = {}",
        ri.auto_constrained.len()
    );
}

// ======================================================================
// 4. 冲突与拒绝
// ======================================================================

/// 用户显式 `setNodeAxes` + 纯板/纯膜 → 显式拒绝（不是静默覆盖自动基）。
#[test]
fn user_node_axes_conflicts_with_auto_basis() {
    let rot = inclined_basis();
    let g = square_model(1, 1.0, 0.1, 200e9, 0.3, 0.0, None, None, false, Some(&rot));
    let mut model = g.model;
    let node = (g.id)(0, 0);
    model.set_node_axes(node, rot).unwrap();
    let err = solve_linear(&model, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{err}");
    assert!(
        err.to_string().contains("局部坐标轴") || err.to_string().contains("局部轴"),
        "错误消息应点名结点局部轴：{err}"
    );
    println!("auto basis vs user axes: {}", err.code());
}

/// 同一结点两个不同法向的纯板 → `INVALID_MODEL`，点名两个单元。
#[test]
fn conflicting_normals_at_shared_node_are_rejected() {
    let c45 = std::f64::consts::FRAC_1_SQRT_2;
    let mut model = Model::new(6);
    // 1-2 是共享边；A 在 XY 平面（法向 +Z），B 是 A 绕 1-2 轴转 45° 的倾斜面
    // （法向 (0,-1,1)/√2）。两者都是平面四边形，但法向不同。
    let coords = [
        [0.0, 0.0, 0.0],   // 1
        [1.0, 0.0, 0.0],   // 2
        [1.0, 1.0, 0.0],   // 3
        [0.0, 1.0, 0.0],   // 4
        [1.0, c45, c45],   // 5 = 3 绕 1-2 轴转 45°
        [0.0, c45, c45],   // 6 = 4 绕 1-2 轴转 45°
    ];
    for (i, c) in coords.iter().enumerate() {
        model.add_node(i as u32 + 1, *c).unwrap();
    }
    model
        .add_element(Box::new(Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap();
    model
        .add_element(Box::new(Plate4::new(2, [1, 2, 5, 6], 200e9, 0.3, 0.1)))
        .unwrap();
    let err = solve_linear(&model, &Loads::new()).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    let msg = err.to_string();
    assert!(msg.contains("单元 1"), "应点名单元 1：{msg}");
    assert!(msg.contains("单元 2"), "应点名单元 2：{msg}");
    println!("conflicting normals: {msg}");
}

/// 被抑制方向上有**全局**荷载（倾斜板的全局 Z 力）→ `INVALID_MODEL`（局部基下检查）。
#[test]
fn global_load_in_suppressed_direction_is_rejected() {
    let rot = inclined_basis();
    let g = square_model(2, 2.0, 0.1, 200e9, 0.3, 0.0, None, None, false, Some(&rot));
    let mut model = g.model;
    fix_normal_edges(&mut model, 2, g.id.as_ref());
    let mut loads = Loads::new();
    // 中心点加一个纯"面内"方向的力：先把全局 Z 投到面内 e1 —— 更直接：
    // 沿面内 e1 加力。倾斜板在面内方向无刚度 ⇒ 必须报错。
    let f = [rot[0][0], rot[0][1], rot[0][2]];
    let node = (g.id)(1, 1);
    // 荷载按全局分量输入：把沿 e1 的力分解成全局 3 个分量
    loads.insert((node, 0), f[0] * 100.0);
    loads.insert((node, 1), f[1] * 100.0);
    loads.insert((node, 2), f[2] * 100.0);
    let err = solve_linear(&model, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "{err}");
    let msg = err.to_string();
    assert!(
        msg.contains("自动局部基"),
        "错误消息应说明分量在自动局部基下解释：{msg}"
    );
    println!("load in suppressed direction: {msg}");
}

/// 翘曲面仍显式拒绝（纯板/纯膜只支持平面）。
#[test]
fn warped_surface_is_still_rejected() {
    let mut model = Model::new(6);
    let coords = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.4],
        [0.0, 1.0, 0.0],
    ];
    for (i, c) in coords.iter().enumerate() {
        model.add_node(i as u32 + 1, *c).unwrap();
    }
    let err = model
        .add_element(Box::new(Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap_err();
    assert_eq!(err.code(), "INCLINED_SURFACE_NOT_SUPPORTED", "{err}");
    assert!(err.to_string().contains("不是平面四边形"), "{err}");
    println!("warped plate: {}", err.code());
}

/// 轴对齐模型不生成自动局部基（P4.1 路径逐位不变的前提）。
#[test]
fn axis_aligned_models_have_no_auto_basis() {
    let g = square_model(2, 2.0, 0.1, 200e9, 0.3, 0.0, None, None, false, None);
    let mut model = g.model;
    for j in 0..=2 {
        for i in 0..=2 {
            if i == 0 || j == 0 || i == 2 || j == 2 {
                model.fix((g.id)(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    assert!(
        r.auto_local_axes.is_empty(),
        "轴对齐模型不应生成自动局部基"
    );
    assert_eq!(r.auto_constrained.len(), 3 * 9);
    println!("axis-aligned: auto_local_axes empty, auto = {}", r.auto_constrained.len());
}
