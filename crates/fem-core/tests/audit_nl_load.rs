//! **审计证据**：非线性 / 弧长路径中单元分布荷载（`pressure` / `udl` / 膜荷载）
//! 与自重是否被重复计数（或丢失）。
//!
//! 对应报告：`docs/audit-nonlinear-load-double-counting.md`
//!
//! ## 待确认的机制
//!
//! 两条路径对 `f_equiv`（分布荷载的等效节点荷载）的口径**符号相反**：
//!
//! * `analysis::assemble`（线性）：`rhs = f_applied + f_equiv`，
//!   单元 `tangent()` 返回 `f_int = K·u − f_equiv`；线性方程解出
//!   `K·u = f_applied + f_equiv` —— **一次**。
//! * `nonlinear::external_load`：`f_ext = f_applied + f_equiv`；
//!   `nonlinear::assemble_trial` 用的是 `tangent()` 的 `f_int = K·u − f_equiv`。
//!   残差 `R = λ·f_ext − f_int = λ·f_applied + (λ+1)·f_equiv − K·u`，
//!   `λ = 1` 时 `K·u = f_applied + **2**·f_equiv` —— **两次**。
//!
//! ⚠️ 本文件里 `*_documents_double_count` 系列测试**断言的是当前的（错误）行为**，
//! 用于把缺陷钉成可复现的数字。修复后这些断言应改为 `ratio == 1.0`
//! （或改为断言正确的物理结果）。
//!
//! 数值口径：
//! * **A** 线性壳：`pressure=p` vs 等效节点力 —— 期望 1.0（现在 1.0）。
//! * **B** 非线性壳：`pressure=p` vs 等效节点力 —— 期望 1.0（现在 2.0）。
//! * **C** 线性/非线性 frame3d `udl` —— 期望 1.0（线性 1.0，非线性 2.0）。
//! * **D** 自重：非线性入口**没有 gravity 参数** —— 不是"两次"，是"丢失"。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::shell4::Shell4;
use fem_core::element::ElemCtx;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const GRAV: f64 = 9.81;

fn nl_opts() -> NonlinearOptions {
    NonlinearOptions {
        max_iter: 30,
        tol: 1e-10,
        // 与 wasm 暴露的口径一致：只留残差判据
        energy_tol: 0.0,
        load_steps: 5,
        max_cutbacks: 8,
    }
}

/// 全局自由度下标 → `Loads` 的键（节点号, 分量）。
///
/// `Model::dof_index(pos, comp) = pos * ndf + comp`，因此可逆。
fn dof_to_key(model: &Model, d: usize) -> (u32, usize) {
    let pos = d / model.ndf;
    let comp = d % model.ndf;
    (model.node(pos).id, comp)
}

/// 把模型里所有单元的 `equivalent_nodal_loads`（参考构形、零位移）收集成
/// 节点集中荷载 —— 即"测试侧独立地"把分布荷载换算成等效节点力。
///
/// 分布荷载本身置零（`pressure=None` / `udl=None`），否则会重复。
fn equivalent_loads_of(model: &Model) -> Loads {
    let n = model.n_dofs();
    let u0 = vec![0.0f64; n];
    let mut loads = Loads::new();
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dofs = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u0,
            dof_index: &dofs,
        };
        let fe = el.equivalent_nodal_loads(&ctx).unwrap();
        for (a, &d) in dofs.iter().enumerate() {
            if fe[a] != 0.0 {
                *loads.entry(dof_to_key(model, d)).or_insert(0.0) += fe[a];
            }
        }
    }
    loads
}

/// 把模型里所有单元的 `self_weight`（参考构形、零位移）收集成节点集中荷载。
fn self_weight_loads_of(model: &Model, g: f64) -> Loads {
    let n = model.n_dofs();
    let u0 = vec![0.0f64; n];
    let mut loads = Loads::new();
    for el in &model.elements {
        let coords = model.element_coords(el.as_ref()).unwrap();
        let dofs = model.element_dof_indices(el.as_ref()).unwrap();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u0,
            dof_index: &dofs,
        };
        let f = el.self_weight(&ctx, g).unwrap();
        for (a, &d) in dofs.iter().enumerate() {
            if f[a] != 0.0 {
                *loads.entry(dof_to_key(model, d)).or_insert(0.0) += f[a];
            }
        }
    }
    loads
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) -> f64 {
    let scale = expected.abs().max(1e-300);
    let rel = (actual - expected).abs() / scale;
    assert!(
        rel < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {rel:.3e} > {tol:.1e}"
    );
    rel
}

/// 四边简支方板（w = 0，面内角点约束），可选单元法向压力 `p`。
fn ss_plate(n: usize, l: f64, t: f64, pressure: Option<f64>) -> Model {
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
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
                E,
                NU,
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
    model
}

/// 3D 悬臂梁（沿 +X，节点 1 全固支），可选局部 `udl`（`(qy, qz)`）与密度。
fn cantilever3d(n: usize, l: f64, udl: Option<(f64, f64)>, density: Option<f64>) -> Model {
    let (a, iy, iz, j) = (0.01, 1e-3, 2e-3, 1e-4);
    let mut model = Model::new(6);
    for k in 0..=n {
        model
            .add_node(k as u32 + 1, [k as f64 * l / n as f64, 0.0, 0.0])
            .unwrap();
    }
    for k in 0..n {
        let mut el = Frame3D::new(
            k as u32 + 1,
            [k as u32 + 1, k as u32 + 2],
            E,
            NU,
            a,
            iy,
            iz,
            j,
        );
        if let Some((wy, wz)) = udl {
            el = el.with_udl(wy, wz);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        model.add_element(Box::new(el)).unwrap();
    }
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model
}

/// 板中心节点的 `w` 自由度。
fn plate_center(model: &Model) -> usize {
    let n = ((model.n_nodes() as f64).sqrt() as usize) - 1;
    let center = (n / 2) * (n + 1) + n / 2;
    center * 6 + 2
}

/// 悬臂梁自由端节点的 `w` 自由度（最后一个节点，分量 2）。
fn cantilever_tip(model: &Model) -> usize {
    (model.n_nodes() - 1) * 6 + 2
}

// ===========================================================================
// A. 线性壳：pressure vs 等效节点力 —— 应当一致（现在一致）
// ===========================================================================
#[test]
fn a_linear_shell_pressure_equals_equivalent_nodal_loads() {
    let (n, l, t, p) = (4usize, 1.0f64, 0.01f64, -10.0f64);

    let model_p = ss_plate(n, l, t, Some(p));
    let r_p = solve_linear(&model_p, &Loads::new()).unwrap();

    // 从**带压力**的模型取等效节点力，再在**无压力**的模型上求解（pressure=0）。
    let loads = equivalent_loads_of(&model_p);
    let model_e = ss_plate(n, l, t, None);
    let r_e = solve_linear(&model_e, &loads).unwrap();

    let c = plate_center(&model_p);
    let w_p = r_p.displacements[c];
    let w_e = r_e.displacements[c];
    let rel = assert_rel(w_p, w_e, 1e-9, "[A] 线性壳 pressure vs 等效节点力");
    println!(
        "[A] 线性壳: w_pressure={w_p:.9e}  w_equiv={w_e:.9e}  ratio={:.12}  rel={rel:.3e}",
        w_p / w_e
    );

    // 全自由度比较（独立的第二种口径）
    let scale = w_e.abs();
    for i in 0..model_p.n_dofs() {
        assert!(
            (r_p.displacements[i] - r_e.displacements[i]).abs() <= 1e-9 * scale.max(1e-300),
            "[A] 自由度 {i}: pressure {:.6e} vs equiv {:.6e}",
            r_p.displacements[i],
            r_e.displacements[i]
        );
    }
}

// ===========================================================================
// B. 非线性壳：pressure vs 等效节点力 —— 期望一致；实测 2×
// ===========================================================================
#[test]
fn b1_nonlinear_nodal_loads_match_linear_nodal_loads() {
    // 纯节点荷载（无 pressure）：非线性只是线性壳的一次 Newton —— 应与线性完全一致。
    let (n, l, t) = (4usize, 1.0f64, 0.01f64);

    let model_p = ss_plate(n, l, t, Some(-10.0));
    let loads = equivalent_loads_of(&model_p);

    let model = ss_plate(n, l, t, None);
    let r_lin = solve_linear(&model, &loads).unwrap();
    let r_nl = solve_static_nonlinear(&model, &loads, &nl_opts()).unwrap();

    let c = plate_center(&model);
    let rel = assert_rel(r_nl.displacements[c], r_lin.displacements[c], 1e-9,
        "[B1] 非线性 vs 线性（纯节点荷载）");
    println!(
        "[B1] 纯节点荷载: linear={:.9e} nonlinear={:.9e} ratio={:.12} rel={rel:.3e}",
        r_lin.displacements[c],
        r_nl.displacements[c],
        r_nl.displacements[c] / r_lin.displacements[c]
    );
}

#[test]
fn b2_nonlinear_shell_pressure_documents_double_count() {
    let (n, l, t, p) = (4usize, 1.0f64, 0.01f64, -10.0f64);

    // 方式 1：pressure 作为单元属性
    let model_p = ss_plate(n, l, t, Some(p));
    let r1 = solve_static_nonlinear(&model_p, &Loads::new(), &nl_opts()).unwrap();

    // 方式 2：换等效节点力，pressure = 0
    let loads = equivalent_loads_of(&model_p);
    let model_e = ss_plate(n, l, t, None);
    let r2 = solve_static_nonlinear(&model_e, &loads, &nl_opts()).unwrap();

    let c = plate_center(&model_p);
    let w1 = r1.displacements[c];
    let w2 = r2.displacements[c];
    let ratio = w1 / w2;
    println!(
        "[B2] 非线性壳: w_pressure={w1:.9e}  w_equiv={w2:.9e}  ratio={ratio:.12}"
    );

    // ⚠️ 断言的是当前缺陷：pressure 进入残差两次 ⇒ 正好 2 倍。
    // 修复后应改为 `ratio == 1.0`。
    assert!(
        (ratio - 2.0).abs() < 1e-6,
        "[B2] 预期当前缺陷给出 ratio ≈ 2.0（重复计数），实际 {ratio:.12}\n\
         w_pressure={w1:.9e}, w_equiv={w2:.9e}\n\
         若已修复，请把本断言改为 ratio ≈ 1.0"
    );

    // 反力同样按 2 倍荷载给出（自洽的"假象"）：与线性解 ×2 比较。
    let r_lin = solve_linear(&model_p, &Loads::new()).unwrap();
    let scale = r_lin.reactions.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let max_err = r1
        .reactions
        .iter()
        .zip(r_lin.reactions.iter())
        .fold(0.0f64, |a, (x, y)| a.max((x - 2.0 * y).abs()));
    println!(
        "[B2] 反力: max|R_nl - 2·R_lin| = {max_err:.3e}（尺度 {scale:.3e}，rel {:.3e}）",
        max_err / scale.max(1e-300)
    );
}

// ===========================================================================
// C. frame3d udl：线性一致；非线性 2×
// ===========================================================================
#[test]
fn c1_linear_frame3d_udl_equals_equivalent_nodal_loads() {
    let (n, l, qz) = (4usize, 2.0f64, -1000.0f64);

    let model_u = cantilever3d(n, l, Some((0.0, qz)), None);
    let r_u = solve_linear(&model_u, &Loads::new()).unwrap();

    let loads = equivalent_loads_of(&model_u);
    let model_e = cantilever3d(n, l, None, None);
    let r_e = solve_linear(&model_e, &loads).unwrap();

    let tip = cantilever_tip(&model_u);
    let rel = assert_rel(r_u.displacements[tip], r_e.displacements[tip], 1e-9,
        "[C1] 线性 frame3d udl vs 等效节点力");
    println!(
        "[C1] 线性 frame3d: w_udl={:.9e}  w_equiv={:.9e}  ratio={:.12}  rel={rel:.3e}",
        r_u.displacements[tip],
        r_e.displacements[tip],
        r_u.displacements[tip] / r_e.displacements[tip]
    );
}

#[test]
fn c2_nonlinear_frame3d_udl_documents_double_count() {
    let (n, l, qz) = (4usize, 2.0f64, -1000.0f64);

    let model_u = cantilever3d(n, l, Some((0.0, qz)), None);
    let r1 = solve_static_nonlinear(&model_u, &Loads::new(), &nl_opts()).unwrap();

    let loads = equivalent_loads_of(&model_u);
    let model_e = cantilever3d(n, l, None, None);
    let r2 = solve_static_nonlinear(&model_e, &loads, &nl_opts()).unwrap();

    let tip = cantilever_tip(&model_u);
    let w1 = r1.displacements[tip];
    let w2 = r2.displacements[tip];
    let ratio = w1 / w2;
    println!(
        "[C2] 非线性 frame3d: w_udl={w1:.9e}  w_equiv={w2:.9e}  ratio={ratio:.12}"
    );

    // ⚠️ 当前缺陷：udl 也走 `equivalent_nodal_loads` ⇒ 同样 2 倍。
    assert!(
        (ratio - 2.0).abs() < 1e-6,
        "[C2] 预期当前缺陷给出 ratio ≈ 2.0，实际 {ratio:.12}"
    );
}

// ===========================================================================
// D. 自重：非线性入口没有 gravity ⇒ 不是重复，而是"丢失"
// ===========================================================================
#[test]
fn d_self_weight_is_lost_in_nonlinear_path() {
    let (n, l, rho) = (4usize, 2.0f64, 7850.0f64);

    // 物理参考：线性 + gravity（内核 `self_weight`，真实外力，参与反力平衡）。
    let model_g = cantilever3d(n, l, None, Some(rho));
    let r_lin_g = solve_linear_with(&model_g, &Loads::new(), GRAV).unwrap();

    // 方式 2：把自重**先折算成等效节点力**，再当集中荷载送进非线性。
    let loads = self_weight_loads_of(&model_g, GRAV);
    let r_nl = solve_static_nonlinear(&model_g, &loads, &nl_opts()).unwrap();

    let tip = cantilever_tip(&model_g);
    let w_ref = r_lin_g.displacements[tip];
    let w_nl = r_nl.displacements[tip];
    let rel = assert_rel(w_nl, w_ref, 1e-9,
        "[D] 非线性 + 折算节点力 vs 线性 + gravity");
    println!(
        "[D] 自重: w_linear_gravity={w_ref:.9e}  w_nonlinear_nodal={w_nl:.9e}  ratio={:.12}  rel={rel:.3e}",
        w_nl / w_ref
    );

    // 反例：非线性入口根本不接收 gravity —— 即使单元带 density，
    // `external_load` 也只累加 `equivalent_nodal_loads()`，不调用 `self_weight()`。
    // 因此"模型有密度 + 空荷载 + 非线性"得到的是零位移（自重被静默丢弃）。
    let r_empty = solve_static_nonlinear(&model_g, &Loads::new(), &nl_opts()).unwrap();
    let u_max = r_empty
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));
    println!(
        "[D] 非线性 + density + 空荷载: max|u|={u_max:.3e}（自重不存在于非线性残差 ⇒ 被丢弃）"
    );
    assert_eq!(
        u_max, 0.0,
        "[D] 非线性空荷载应给出零位移（证明 self_weight 完全不进入非线性残差）"
    );
}

// ===========================================================================
// E.（附带发现）温度荷载也走 `f_equiv`，因此同样被重复计数。
//
// `Shell4::equivalent_load_global` / `Frame3D::local_equivalent_load` 把
// 温度约束应变折成 `f_th` 并进 `f_equiv`，所以 pressure 的机制对温度同样成立。
// ===========================================================================
#[test]
fn e_nonlinear_frame3d_temperature_documents_double_count() {
    let (l, alpha, dt) = (2.0f64, 1.2e-5f64, 50.0f64);

    let build = |with_temperature: bool| {
        let (a, iy, iz, j) = (0.01, 1e-3, 2e-3, 1e-4);
        let mut model = Model::new(6);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        let mut el = Frame3D::new(1, [1, 2], E, NU, a, iy, iz, j).with_thermal_expansion(alpha);
        if with_temperature {
            el = el.with_temperature(dt, 0.0);
        }
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model
    };

    // 线性 + 温度 vs 线性 + 温度等效节点力（应一致）
    let model_t = build(true);
    let r_lin_t = solve_linear(&model_t, &Loads::new()).unwrap();
    let loads = equivalent_loads_of(&model_t);
    let model_e = build(false);
    let r_lin_e = solve_linear(&model_e, &loads).unwrap();
    let tip_u = 6usize; // 第 2 节点分量 0（轴向）
    assert_rel(
        r_lin_t.displacements[tip_u],
        r_lin_e.displacements[tip_u],
        1e-9,
        "[E] 线性温度 vs 温度等效节点力",
    );
    let u_exact = alpha * dt * l;
    assert_rel(
        r_lin_t.displacements[tip_u],
        u_exact,
        1e-9,
        "[E] 线性温度自由膨胀 α·ΔT·L",
    );

    // 非线性 + 温度（方式 1） vs 非线性 + 温度等效节点力（方式 2）
    let r_nl_t = solve_static_nonlinear(&model_t, &Loads::new(), &nl_opts()).unwrap();
    let r_nl_e = solve_static_nonlinear(&model_e, &loads, &nl_opts()).unwrap();
    let ratio = r_nl_t.displacements[tip_u] / r_nl_e.displacements[tip_u];
    println!(
        "[E] 非线性温度: u_temperature={:.9e}  u_equiv={:.9e}  ratio={ratio:.12}（解析 α·ΔT·L={u_exact:.9e}）",
        r_nl_t.displacements[tip_u],
        r_nl_e.displacements[tip_u],
    );

    // ⚠️ 当前缺陷：温度同样 2×（修复后应改为 ratio ≈ 1.0）。
    assert!(
        (ratio - 2.0).abs() < 1e-6,
        "[E] 预期当前缺陷给出 ratio ≈ 2.0，实际 {ratio:.12}"
    );
}
