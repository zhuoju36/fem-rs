//! **审计证据**：非线性 / 弧长路径中单元分布荷载（`pressure` / `udl` / 膜荷载）
//! 与自重是否被重复计数（或丢失）。
//!
//! 对应报告：`docs/audit-nonlinear-load-double-counting.md`
//! （§0 缺陷、§4 修复方案、§7 修复记录）。
//!
//! ## 修复后的口径（本文件断言的行为）
//!
//! `f_equiv`（分布荷载的等效节点荷载）**只在残差 RHS 出现一次**：
//!
//! * `external_load` 拆成 `f_applied`（集中荷载）与 `f_equiv` 两支；
//! * 非线性 / 弧长装配器把单元 `tangent()` 扣掉的 `f_equiv` **加回**内部力，
//!   使参与残差的装配内力为 `K·u`；残差 `R = λ·(f_applied + f_equiv) − K·u`；
//! * 反力只减 `λ·f_applied`（与线性路径 `analysis.rs:183` 同口径）。
//!
//! 因此 `λ = 1` 时 `K·u = f_applied + f_equiv`（**一次**）。修复前残差是
//! `R = λ·f_applied + (λ+1)·f_equiv − K·u`，纯分布荷载工况的位移正好是 2 倍；
//! 本文件的 B2/C2/E 三条曾经钉住 `ratio ≈ 2`，现在断言 `ratio ≈ 1`。
//!
//! ## 数值口径
//!
//! * **A** 线性壳：`pressure=p` vs 等效节点力 —— 期望 1.0；
//! * **B** 非线性壳：`pressure=p` vs 等效节点力 —— 期望 1.0（修复前 2.0）；
//! * **C** 线性/非线性 frame3d `udl` —— 期望 1.0（非线性修复前 2.0）；
//! * **D** 自重：非线性入口**没有 gravity 参数** —— 不是"两次"，是"丢失"
//!   （本仓库**不**在非线性路径静默补 gravity，见报告 §7.4）；
//! * **E** 非线性温度自由膨胀 —— 期望 `α·ΔT·L`（修复前 2 倍）。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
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
// B. 非线性壳：pressure vs 等效节点力 —— 修复后一致（ratio = 1.0）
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
    let rel = assert_rel(
        r_nl.displacements[c],
        r_lin.displacements[c],
        1e-9,
        "[B1] 非线性 vs 线性（纯节点荷载）",
    );
    println!(
        "[B1] 纯节点荷载: linear={:.9e} nonlinear={:.9e} ratio={:.12} rel={rel:.3e}",
        r_lin.displacements[c],
        r_nl.displacements[c],
        r_nl.displacements[c] / r_lin.displacements[c]
    );
}

#[test]
fn b2_nonlinear_shell_pressure_matches_equivalent_nodal_loads() {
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
    // ✅ 修复后：pressure 在残差里只出现一次 ⇒ 两种口径必须一致（1e-9）。
    let rel = assert_rel(w1, w2, 1e-9, "[B2] 非线性壳 pressure vs 等效节点力");
    println!(
        "[B2] 非线性壳: w_pressure={w1:.9e}  w_equiv={w2:.9e}  ratio={ratio:.12}  rel={rel:.3e}"
    );

    // ---- 反力自洽（§5）：R_nl 必须与线性路径同口径，且**不能**是 2× ----
    let r_lin = solve_linear(&model_p, &Loads::new()).unwrap();
    let scale = r_lin.reactions.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    let max_err = r1
        .reactions
        .iter()
        .zip(r_lin.reactions.iter())
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    let max_err_2x = r1
        .reactions
        .iter()
        .zip(r_lin.reactions.iter())
        .fold(0.0f64, |a, (x, y)| a.max((x - 2.0 * y).abs()));
    println!(
        "[B2] 反力: max|R_nl - R_lin| = {max_err:.3e}（尺度 {scale:.3e}）；\
         max|R_nl - 2·R_lin| = {max_err_2x:.3e}"
    );
    assert!(
        max_err <= 1e-9 * scale,
        "[B2] 非线性反力应与线性路径同口径（R_nl ≠ R_lin，max 误差 {max_err:.3e}）"
    );
    assert!(
        max_err_2x > 0.1 * scale,
        "[B2] 反力不应是线性解的 2 倍（max|R_nl − 2·R_lin| = {max_err_2x:.3e} 过小）"
    );

    // 竖向反力总和 = −(总压力 p·A)：压力向下 ⇒ 支座反力向上（+10 N）。
    // 修复前位移/反力都对应"2p 工况"，这里会是 −2·p·A。
    let sum_w: f64 = r1
        .reactions
        .iter()
        .enumerate()
        .filter(|(d, _)| d % model_p.ndf == 2)
        .map(|(_, &v)| v)
        .sum();
    let total_pressure = p * l * l;
    let rel_sum = assert_rel(sum_w, -total_pressure, 1e-9, "[B2] Σ竖向反力 vs −总压力");
    println!(
        "[B2] ΣR_w = {sum_w:.9e}，-p·A = {:.9e}（rel {rel_sum:.3e}）",
        -total_pressure
    );
}

// ===========================================================================
// C. frame3d udl：线性一致；非线性修复后也一致（ratio = 1.0）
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
    let rel = assert_rel(
        r_u.displacements[tip],
        r_e.displacements[tip],
        1e-9,
        "[C1] 线性 frame3d udl vs 等效节点力",
    );
    println!(
        "[C1] 线性 frame3d: w_udl={:.9e}  w_equiv={:.9e}  ratio={:.12}  rel={rel:.3e}",
        r_u.displacements[tip],
        r_e.displacements[tip],
        r_u.displacements[tip] / r_e.displacements[tip]
    );
}

#[test]
fn c2_nonlinear_frame3d_udl_matches_equivalent_nodal_loads() {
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
    // ✅ 修复后：udl 的等效节点荷载在残差里只出现一次 ⇒ ratio = 1.0。
    let rel = assert_rel(w1, w2, 1e-9, "[C2] 非线性 frame3d udl vs 等效节点力");
    println!(
        "[C2] 非线性 frame3d: w_udl={w1:.9e}  w_equiv={w2:.9e}  ratio={ratio:.12}  rel={rel:.3e}"
    );

    // 线性解交叉校核：udl 的等效节点力与 `with_udl` 线性口径一致（1e-9）。
    let r_lin_u = solve_linear(&model_u, &Loads::new()).unwrap();
    let r_lin_e = solve_linear(&model_e, &loads).unwrap();
    assert_rel(
        r_lin_u.displacements[tip],
        r_lin_e.displacements[tip],
        1e-9,
        "[C2] 线性 udl vs 等效节点力",
    );
    assert_rel(
        w1,
        r_lin_u.displacements[tip],
        1e-9,
        "[C2] 非线性 udl vs 线性 udl（本算例小挠度）",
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
    let rel = assert_rel(
        w_nl,
        w_ref,
        1e-9,
        "[D] 非线性 + 折算节点力 vs 线性 + gravity",
    );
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
// E.（附带发现）温度荷载也走 `f_equiv`；修复后同样只计一次。
//
// `Shell4::equivalent_load_global` / `Frame3D::local_equivalent_load` 把
// 温度约束应变折成 `f_th` 并进 `f_equiv`；修复前温度自由膨胀被算成
// 2·α·ΔT·L，修复后与解析解 α·ΔT·L 一致。
// ===========================================================================
#[test]
fn e_nonlinear_frame3d_temperature_matches_free_expansion() {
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
    let u_t = r_nl_t.displacements[tip_u];
    let u_e = r_nl_e.displacements[tip_u];
    let ratio = u_t / u_e;
    println!(
        "[E] 非线性温度: u_temperature={u_t:.9e}  u_equiv={u_e:.9e}  ratio={ratio:.12}（解析 α·ΔT·L={u_exact:.9e}）"
    );

    // ✅ 修复后：温度只计一次 ⇒ 与解析自由膨胀一致（1e-9），ratio = 1.0。
    let rel = assert_rel(u_t, u_exact, 1e-9, "[E] 非线性温度自由膨胀 α·ΔT·L");
    assert_rel(u_t, u_e, 1e-9, "[E] 非线性温度 vs 温度等效节点力");
    assert!(
        (ratio - 1.0).abs() < 1e-9,
        "[E] 修复后 ratio 应为 1.0，实际 {ratio:.12}"
    );
    println!("[E] rel = {rel:.3e}");
}

// ===========================================================================
// F. 弧长法 + 压力（修复回归，验收 §4）：
//
// 线性弹性壳在比例荷载下必须满足 `u(λ) = λ·u_lin`。修复前 `f_equiv` 在残差里
// 被算两次（净系数 λ+1），弧长路径上的每个点都会给出 `u ≈ 2λ·u_lin`。
// 修复后：
//   1. **整条路径**逐点 `u_k = λ_k·u_lin`（1e-9）—— 载荷因子不被 2× 扭曲；
//   2. 末态与"同 λ 下的非线性 + 压力"一致（1e-9）。
// ===========================================================================
fn arc_opts() -> ArcLengthOptions {
    ArcLengthOptions {
        max_steps: 12,
        max_iter: 30,
        tol: 1e-10,
        // 首步 Δλ = psi；12 步 ≈ λ = 1.2（自适应关闭 ⇒ 步长可预测）
        psi: 0.1,
        adaptive: false,
    }
}

#[test]
fn f_arc_length_pressure_path_is_not_doubled() {
    let (n, l, t, p) = (2usize, 1.0f64, 0.01f64, -10.0f64);

    // 参考：线性解（= 单位 λ 的正确解）。
    let model = ss_plate(n, l, t, Some(p));
    let r_lin = solve_linear(&model, &Loads::new()).unwrap();
    let u_scale = r_lin
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));

    let r = solve_arc_length(&model, &Loads::new(), &arc_opts()).unwrap();
    assert!(r.failure.is_none(), "弧长法失败：{:?}", r.failure);
    assert!(r.path.len() >= 5, "路径点过少：{}", r.path.len());

    let c = plate_center(&model);
    let w_lin = r_lin.displacements[c];

    // ---- 1. 整条路径：u_k = λ_k·u_lin（1e-9），即载荷因子未被 2× 扭曲 ----
    let mut worst = 0.0f64;
    for pt in &r.path[1..] {
        for i in 0..model.n_dofs() {
            let expect = pt.load_factor * r_lin.displacements[i];
            worst = worst.max((pt.displacements[i] - expect).abs());
        }
        // 显式排除"2 倍路径"（修复前每个点都会命中这条）
        let doubled = (pt.displacements[c] - 2.0 * pt.load_factor * w_lin).abs();
        assert!(
            doubled > 0.5 * pt.load_factor.abs() * w_lin.abs().max(1e-300),
            "[F] 弧长路径第 λ={:.6} 点位移像 2× 路径（w={:.6e}）",
            pt.load_factor,
            pt.displacements[c]
        );
    }
    let rel_path = worst / u_scale.max(1e-300);
    assert!(
        rel_path <= 1e-9,
        "[F] 弧长路径偏离 u = λ·u_lin：max|Δ| = {worst:.3e}（相对 {rel_path:.3e}）"
    );
    println!(
        "[F] 弧长 + 压力：{} 个路径点全部满足 u = λ·u_lin（max|Δ|/|u| = {rel_path:.3e}），\
         λ 末 = {:.9}",
        r.path.len() - 1,
        r.path.last().unwrap().load_factor
    );

    // ---- 2. 末态 vs "同 λ 下非线性 + 压力"（1e-9） ----
    let last = r.path.last().unwrap();
    let lam = last.load_factor;
    assert!(lam > 0.5, "末态 λ 太小（{lam:.6}），无法做同 λ 对拍");
    let model_lam = ss_plate(n, l, t, Some(p * lam));
    let r_nl = solve_static_nonlinear(&model_lam, &Loads::new(), &nl_opts()).unwrap();
    let nl_scale = r_nl
        .displacements
        .iter()
        .fold(0.0f64, |a, &v| a.max(v.abs()));
    let mut max_d = 0.0f64;
    for i in 0..model.n_dofs() {
        max_d = max_d.max((last.displacements[i] - r_nl.displacements[i]).abs());
    }
    let rel_lam = max_d / nl_scale.max(1e-300);
    assert!(
        rel_lam <= 1e-9,
        "[F] 弧长末态 vs 同 λ 非线性+压力：max|Δ| = {max_d:.3e}（相对 {rel_lam:.3e}）"
    );
    println!(
        "[F] 末态 vs 同 λ 非线性+压力（λ = {lam:.9}）：max|Δ| = {max_d:.3e}，相对 {rel_lam:.3e}"
    );

    // 注：**中间点反力**不做 ΣR = −λ·p·A 断言。f_equiv 是单元的"死荷载"、
    // 不随 λ 缩放，而单元 tangent 给出的是 `K·u − f_equiv`；按验收指定的
    // 口径（`R = f_int − λ·f_applied`，与线性路径一致）在 λ ≠ 1 时，
    // 约束自由度上会残留 `(λ−1)·f_equiv`。λ = 1 时该项为零（B2/D 已逐位验证），
    // 这是既有口径（不缩放 f_equiv）的已知限制，见报告 §7.5。
}
