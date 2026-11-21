//! **壳单元面荷载（法向均布压力）**验证。
//!
//! 覆盖：
//! 1. 四边简支方板均压：内核 `equivalent_nodal_loads` 的解与旧测试里"测试侧手工
//!    加 `q·A/4` 节点力"的解逐位/1e-12 内一致（矩形单元两者恰好等价）；
//! 2. 梯形 / 翘曲四边形：与测试侧独立写的 **2×2 Gauss 三维等参参考实现**对拍；
//!    梯形合力 = q·A，平行四边形（仿射）才恰好每节点 q·A/4；
//! 3. 压力进入端力：悬臂板带 `Σ 单元端力 = Σ 反力 = −p·A`（`p` 为带符号压力）；
//! 4. 正负号：`q` 与 `−q` 的位移严格反向、模相同；
//! 5. 旧接口兼容：不传压力 (= `None`) 与 `with_pressure(0.0)` 的刚度逐位一致、
//!    等效荷载为零、叠加节点力的结果不变；
//! 6. 简支板反力平衡：`Σ R_z = −p·A`（相对误差 < 1e-10）；
//! 7. 方向约定：节点顺序反转（1→2→3→4 变 1→4→3→2）法向反号，荷载随之反号。
//!
//! 符号约定：局部 z（单元法向）由节点 1→2→3→4 右手定则决定，**正压力沿 +n**。
//! 所以"向下压"水平板（−全局 Z）取 `p < 0`，反力 `ΣR = −p·A` 为 +。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;

const GP: f64 = 0.577_350_269_189_625_8;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1e-300);
    let err = (actual - expected).abs() / scale;
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// Q4 形函数及其参数导数（与 `shell4.rs` 同一公式，但测试侧独立写一份）。
fn shape_q4(xi: f64, eta: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let node_xi = [-1.0, 1.0, 1.0, -1.0];
    let node_eta = [-1.0, -1.0, 1.0, 1.0];
    let mut n = [0.0f64; 4];
    let mut dxi = [0.0f64; 4];
    let mut deta = [0.0f64; 4];
    for i in 0..4 {
        let (sx, sy) = (node_xi[i], node_eta[i]);
        n[i] = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta);
        dxi[i] = 0.25 * sx * (1.0 + sy * eta);
        deta[i] = 0.25 * sy * (1.0 + sx * xi);
    }
    (n, dxi, deta)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// **测试侧参考实现**：对三维双线性等参面 `r(ξ,η)=ΣN_j p_j` 做 2×2 Gauss
/// 累加 `f_i = ∫ N_i q (r,ξ × r,η) dξ dη`（Gauss 权重均为 1）。
///
/// 只假定节点顺序给出正法向（与内核 `local_frame` 的 e3 同侧），不做任何
/// 与内核共享的代码复用 —— 内核实现写错时这里能独立发现。
fn reference_pressure_loads(coords: &[[f64; 3]; 4], q: f64) -> Vec<f64> {
    let mut f = vec![0.0f64; 24];
    for &gx in &[-GP, GP] {
        for &gy in &[-GP, GP] {
            let (n, dxi, deta) = shape_q4(gx, gy);
            let mut r_xi = [0.0f64; 3];
            let mut r_eta = [0.0f64; 3];
            for i in 0..4 {
                for c in 0..3 {
                    r_xi[c] += dxi[i] * coords[i][c];
                    r_eta[c] += deta[i] * coords[i][c];
                }
            }
            let a = cross(r_xi, r_eta);
            for i in 0..4 {
                for c in 0..3 {
                    f[6 * i + c] += q * n[i] * a[c];
                }
            }
        }
    }
    f
}

fn ctx_zero<'a>(coords: &'a [[f64; 3]], dofs: &'a [usize], u: &'a [f64]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dofs,
    }
}

/// 建四边简支方板（w=0，自由转动；角点 u,v 约束消除面内刚体位移）。
///
/// `pressure = Some(q)` 时把 q 写成单元属性；`None` 时保持旧接口行为。
fn simply_supported_plate(
    n: usize,
    l: f64,
    t: f64,
    e: f64,
    nu: f64,
    pressure: Option<f64>,
) -> (Model, impl Fn(usize, usize) -> u32) {
    let mut model = Model::new(6);
    let id = move |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let mut el = Shell4::new(
                eid,
                [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                e,
                nu,
                t,
            );
            if let Some(q) = pressure {
                el = el.with_pressure(q);
            }
            model.add_element(Box::new(el)).unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    (model, id)
}

/// 旧测试侧手工节点力：节点份额 = 相邻单元数 × (单元面积/4)。
fn manual_nodal_loads(
    n: usize,
    l: f64,
    q: f64,
    id: impl Fn(usize, usize) -> u32,
) -> Loads {
    let cell_a = (l / n as f64) * (l / n as f64);
    let mut loads = Loads::new();
    for j in 0..=n {
        for i in 0..=n {
            let share = |ii: usize, jj: usize| -> f64 {
                let mut cnt = 0;
                for dj in 0..2 {
                    for di in 0..2 {
                        let (a, b) = (ii as isize - di as isize, jj as isize - dj as isize);
                        if a >= 0 && b >= 0 && (a as usize) < n && (b as usize) < n {
                            cnt += 1;
                        }
                    }
                }
                cnt as f64 * cell_a / 4.0
            };
            loads.insert((id(i, j), 2), -q * share(i, j));
        }
    }
    loads
}

// ---------------------------------------------------------------------------
// 1. 简支方板：单元压力 vs 旧的手工等效节点力
// ---------------------------------------------------------------------------
#[test]
fn plate_pressure_matches_manual_nodal_equivalent() {
    let (n, l, t, q, e, nu) = (10usize, 10.0, 0.2, 1000.0, 200e9, 0.3);

    // A：新接口 —— 压力作为单元属性，荷载表为空
    let (model_a, _) = simply_supported_plate(n, l, t, e, nu, Some(-q));
    let ra = solve_linear(&model_a, &Loads::new()).unwrap();

    // B：旧接口 —— 测试侧手工 q·A/4 节点力
    let (model_b, id_b) = simply_supported_plate(n, l, t, e, nu, None);
    let loads_b = manual_nodal_loads(n, l, q, id_b);
    let rb = solve_linear(&model_b, &loads_b).unwrap();

    let center = (n / 2) * (n + 1) + n / 2;
    assert_rel(
        ra.displacements[center * 6 + 2],
        rb.displacements[center * 6 + 2],
        1e-12,
        "简支板中心挠度（压力 vs 手工节点力）",
    );
    assert!(ra.displacements[center * 6 + 2] < 0.0, "向下压力挠度应为负");

    // 全自由度比较（允许舍入顺序差异）
    let scale = rb
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));
    for (i, (a, b)) in ra
        .displacements
        .iter()
        .zip(rb.displacements.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-12 * scale.max(1e-300),
            "自由度 {i}: 压力解 {a:.12e} 与手工节点力解 {b:.12e} 差异过大"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. 梯形 / 翘曲四边形：与独立 2×2 Gauss 参考实现对拍
// ---------------------------------------------------------------------------
#[test]
fn warped_quad_pressure_matches_gauss_reference() {
    // 轻微翘曲（z = +0.1 / −0.1）的四边形
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.1],
        [0.0, 1.0, -0.1],
    ];
    let q = 1234.5;
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_pressure(q);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_zero(&coords, &dofs, &u);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    let reference = reference_pressure_loads(&coords, q);
    let scale = reference
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for i in 0..24 {
        assert!(
            (f[i] - reference[i]).abs() <= 1e-12 * scale,
            "翘曲四边形节点力[{i}]: 内核 {:.12e}, 参考 {:.12e}",
            f[i],
            reference[i]
        );
    }
    // 力只作用在平动分量上
    for i in 0..4 {
        for c in 3..6 {
            assert_eq!(f[6 * i + c], 0.0);
        }
    }
}

#[test]
fn planar_trapezoid_pressure_matches_reference() {
    // 梯形：(0,0),(2,0),(3,1),(0,1)，面积 = 2.5
    //
    // ⚠️ 只有**平行四边形/矩形**（仿射映射，det J 为常数）才恰好 q·A/4；
    // 梯形上 det J 随 ξ,η 线性变化，N_i·det J 的 ξ²/η² 项给出与形状有关的
    // 分布 —— 但 Σf_i 仍严格等于 q·A。这里与独立参考实现对拍，并单独用
    // 平行四边形验证 q·A/4。
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let area = 2.5;
    let q = -800.0;
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_pressure(q);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_zero(&coords, &dofs, &u);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    let reference = reference_pressure_loads(&coords, q);
    let scale = reference
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for i in 0..24 {
        assert!(
            (f[i] - reference[i]).abs() <= 1e-12 * scale,
            "梯形节点力[{i}]: 内核 {:.12e}, 参考 {:.12e}",
            f[i],
            reference[i]
        );
    }
    // 平面单元：所有节点力同向（+z），合力 = q·A
    let sum_z: f64 = (0..4).map(|i| f[6 * i + 2]).sum();
    assert_rel(sum_z, q * area, 1e-12, "梯形合力 = q·A");
    for i in 0..4 {
        assert_eq!(f[6 * i], 0.0);
        assert_eq!(f[6 * i + 1], 0.0);
        assert!(f[6 * i + 2] < 0.0, "q<0 时节点力沿 −z");
    }
}

#[test]
fn planar_parallelogram_pressure_gives_q_a_over_4() {
    // 平行四边形（仿射映射）：(0,0),(3,1),(4,2),(1,1)，面积 = 2
    let coords = [
        [0.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [4.0, 2.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let area = 2.0;
    let q = 600.0;
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_pressure(q);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_zero(&coords, &dofs, &u);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();
    for i in 0..4 {
        assert_rel(f[6 * i], 0.0, 1e-12, "平行四边形面内分量应为 0");
        assert_rel(f[6 * i + 1], 0.0, 1e-12, "平行四边形面内分量应为 0");
        assert_rel(f[6 * i + 2], q * area / 4.0, 1e-12, "平行四边形角点法向力");
    }
    let sum_z: f64 = (0..4).map(|i| f[6 * i + 2]).sum();
    assert_rel(sum_z, q * area, 1e-12, "平行四边形合力 = q·A");
}

// ---------------------------------------------------------------------------
// 3. 压力进入端力：悬臂板带 Σ 单元端力 = −q·A
// ---------------------------------------------------------------------------
#[test]
fn cantilever_strip_end_forces_include_pressure() {
    let (l, b, t, q, e, nu) = (10.0, 2.0, 0.3, 1000.0, 200e9, 0.3);
    let (nx, ny) = (10usize, 2usize);

    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (nx + 1) + i + 1) as u32;
    for j in 0..=ny {
        for i in 0..=nx {
            model
                .add_node(
                    id(i, j),
                    [
                        i as f64 * l / nx as f64,
                        j as f64 * b / ny as f64,
                        0.0,
                    ],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..ny {
        for i in 0..nx {
            eid += 1;
            model
                .add_element(Box::new(
                    Shell4::new(
                        eid,
                        [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
                        e,
                        nu,
                        t,
                    )
                    .with_pressure(-q),
                ))
                .unwrap();
        }
    }
    for j in 0..=ny {
        model.fix(id(0, j), &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&model, &Loads::new()).unwrap();

    // 单元局部端力（壳 = 全局节点分量，长度 24）
    // 平衡时自由节点 f_int 相互抵消，故 Σ_全部节点 f_int,z = Σ 固定端反力
    let mut sum_end_forces_z = 0.0;
    for ef in &r.element_forces {
        assert_eq!(ef.local.len(), 24, "壳单元端力长度");
        for i in 0..4 {
            sum_end_forces_z += ef.local[6 * i + 2];
        }
    }
    // 压力 = −q（向下）→ 总外荷载 −q·A；Σ f_int = +q·A
    assert_rel(sum_end_forces_z, q * l * b, 1e-10, "Σ 单元端力 = +q·A");

    // 端力中确实含压力：若忽略 f_equiv，Σ 端力会为 0（K·u 的列和为零）；
    // 与求解器给出的支座反力互校
    let mut sum_reaction_z = 0.0;
    for j in 0..=ny {
        sum_reaction_z += r.reactions[(id(0, j) as usize - 1) * 6 + 2];
    }
    assert_rel(sum_reaction_z, q * l * b, 1e-10, "Σ 反力 = +q·A");
    assert_rel(
        sum_end_forces_z,
        sum_reaction_z,
        1e-10,
        "端力合计与反力合计一致",
    );
}

// ---------------------------------------------------------------------------
// 4. 正负号：q 与 −q 位移严格反向、模相同
// ---------------------------------------------------------------------------
#[test]
fn pressure_sign_reverses_displacements() {
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let (q, e, nu, t) = (500.0, 200e9, 0.3, 0.1);

    let make = |q: f64| {
        let mut m = Model::new(6);
        for (k, p) in coords.iter().enumerate() {
            m.add_node(k as u32 + 1, *p).unwrap();
        }
        m.add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], e, nu, t).with_pressure(q),
        ))
        .unwrap();
        // x=0 边固支（节点 1、4）
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        solve_linear(&m, &Loads::new()).unwrap()
    };
    let rp = make(q);
    let rn = make(-q);

    let scale = rp
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for (i, (a, b)) in rp
        .displacements
        .iter()
        .zip(rn.displacements.iter())
        .enumerate()
    {
        assert!(
            (a + b).abs() <= 1e-15 * scale,
            "自由度 {i}: +q 位移 {a:.12e} 与 −q 位移 {b:.12e} 不严格反向"
        );
    }
    let max_p = rp
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));
    let max_n = rn
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));
    assert_rel(max_n, max_p, 1e-15, "|q| 与 |−q| 位移模");
}

// ---------------------------------------------------------------------------
// 5. 旧接口兼容：不传压力 = 旧行为
// ---------------------------------------------------------------------------
#[test]
fn missing_pressure_keeps_legacy_behaviour() {
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let dofs: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for i in 0..4 {
        // 给一点面内+横向位移，确保内力非零
        u[6 * i] = 0.01 * (i as f64);
        u[6 * i + 1] = -0.02;
        u[6 * i + 2] = 0.03 * (i as f64 + 1.0);
    }
    let ctx = ctx_zero(&coords, &dofs, &u);

    let el_none = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let el_zero = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_pressure(0.0);

    // 等效荷载为零
    for f in [
        el_none.equivalent_nodal_loads(&ctx).unwrap(),
        el_zero.equivalent_nodal_loads(&ctx).unwrap(),
    ] {
        assert!(f.iter().all(|&v| v == 0.0), "无压力时等效节点荷载必须为零");
    }

    // 刚度逐位一致；内力 = K·u（不扣任何 f_equiv）
    let (k_none, f_none) = el_none.tangent(&ctx).unwrap();
    let (k_zero, f_zero) = el_zero.tangent(&ctx).unwrap();
    assert_eq!(k_none, k_zero, "with_pressure(0.0) 不应改变刚度");
    assert_eq!(f_none, f_zero, "with_pressure(0.0) 不应改变内力");
    for a in 0..24 {
        let mut s = 0.0;
        for b in 0..24 {
            s += k_none[a * 24 + b] * u[b];
        }
        assert_eq!(f_none[a], s, "无压力时 f_int 必须严格等于 K·u");
    }

    // 无压力模型 + 旧的手工节点力：结果与旧路径一致（并且和 with_pressure(0.0) 相同）
    let (n, l, t, q, e, nu) = (6usize, 6.0, 0.2, 1000.0, 200e9, 0.3);
    let (model_none, id1) = simply_supported_plate(n, l, t, e, nu, None);
    let loads = manual_nodal_loads(n, l, q, id1);
    let r1 = solve_linear(&model_none, &loads).unwrap();

    let (model_zero, id2) = simply_supported_plate(n, l, t, e, nu, Some(0.0));
    let loads2 = manual_nodal_loads(n, l, q, id2);
    let r2 = solve_linear(&model_zero, &loads2).unwrap();
    assert_eq!(r1.displacements, r2.displacements, "旧调用路径位移应逐位一致");
}

// ---------------------------------------------------------------------------
// 6. 反力平衡：Σ R = −q·A（容差 1e-10）
// ---------------------------------------------------------------------------
#[test]
fn simply_supported_plate_reaction_balances_pressure() {
    let (n, l, t, q, e, nu) = (10usize, 10.0, 0.2, 1000.0, 200e9, 0.3);
    let (model, id) = simply_supported_plate(n, l, t, e, nu, Some(-q));
    let r = solve_linear(&model, &Loads::new()).unwrap();

    let mut sum_z = 0.0;
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                sum_z += r.reactions[(id(i, j) as usize - 1) * 6 + 2];
            }
        }
    }
    // 压力 = −q（向下）→ 反力 +q·A
    assert_rel(sum_z, q * l * l, 1e-10, "Σ 反力 = +q·A");
    // 反力只出现在被约束的竖向自由度上
    assert!(sum_z > 0.0);
}

// ---------------------------------------------------------------------------
// 7. 方向约定：节点顺序反转 → 法向反号 → 荷载反号
// ---------------------------------------------------------------------------
#[test]
fn pressure_direction_follows_node_order() {
    let coords = [
        [0.20, 0.10, 0.0],
        [2.30, 0.05, 0.0],
        [2.10, 1.40, 0.0],
        [0.05, 1.10, 0.0],
    ];
    let q = 750.0;
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_zero(&coords, &dofs, &u);

    // 原始顺序 1,2,3,4
    let f_fwd = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
        .with_pressure(q)
        .equivalent_nodal_loads(&ctx)
        .unwrap();

    // 反转顺序 1,4,3,2：法向由右手定则反号
    let coords_rev = [coords[0], coords[3], coords[2], coords[1]];
    let dofs_rev: Vec<usize> = (0..24).collect();
    let ctx_rev = ctx_zero(&coords_rev, &dofs_rev, &u);
    let f_rev = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
        .with_pressure(q)
        .equivalent_nodal_loads(&ctx_rev)
        .unwrap();

    // f_rev 的节点 i 对应原节点 [0,3,2,1]；与 f_fwd 对应节点比较 ≈ −
    let map = [0usize, 3, 2, 1];
    let scale = f_fwd
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()))
        .max(1e-300);
    for (i, &j) in map.iter().enumerate() {
        for c in 0..3 {
            assert!(
                (f_rev[6 * i + c] + f_fwd[6 * j + c]).abs() <= 1e-12 * scale,
                "反转节点顺序后节点 {i} 分量 {c} 应反号"
            );
        }
    }
}
