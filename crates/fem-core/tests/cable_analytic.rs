//! **只受拉索单元（Cable）的解析对拍与收敛证据**。
//!
//! 索的本构与符号（见 `element::cable` 模块文档）：
//!
//! ```text
//!   εm = (l − L₀)/L₀ − ε0 ,   N = EA·εm（εm > 0），否则 N = 0
//!   f_int = N·[−n; n] ,        K_taut = (EA/L₀)·n⊗n + (N/l)·(I − n⊗n)
//! ```
//!
//! 覆盖：
//! 1. **单向性（位移控制）**：受拉工况 `R = EA(ε−ε0)`；受压工况 `R ≡ 0`
//!    （刚度为零、无轴力）；卸载回张紧后力恢复；
//! 2. **松弛-张紧切换（力控制 + 并联弹簧）**：切换点与 `N = 0` 一致（`1e-9`），
//!    松弛后由弹簧提供刚度（位移随荷载线性增大），循环加载收敛且回到初始状态；
//! 3. **大位移几何非线性**：`δ/L₀ = 5%` 时轴力/反力与闭式解对拍（`1e-12`），
//!    并用中心差分验证一致切线（含几何刚度）`< 1e-6`；
//! 4. **浅索横向加载**：单调收敛、应变能与总势能单调；平衡式 `P = 2N·sinθ`
//!    精确成立；
//! 5. **非线性装配的预应力**：初应变作为内力进入残差（与线性路径一致）；
//! 6. **线性化行为**：`solve_linear` 下索与同参数 `Truss`（纯轴向）一致。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::cable::{Cable, CableState};
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions};

// ---------------------------------------------------------------------------
// 断言 / 工具
// ---------------------------------------------------------------------------

#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

#[track_caller]
fn assert_zero(actual: f64, scale: f64, tol: f64, what: &str) {
    assert!(
        actual.abs() <= tol * scale.abs().max(f64::MIN_POSITIVE),
        "{what}: 实际 {actual:.9e}，应 ≈ 0（量级 {scale:.3e}，容差 {tol:.1e}）"
    );
}

fn dof(m: &Model, node: u32, comp: usize) -> usize {
    m.dof_index(m.node_pos(node).unwrap(), comp)
}

fn opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        ..Default::default()
    }
}

/// 在给定模型状态下构造某单元的 `ElemCtx` 并取其轴力。
fn force_of(m: &Model, cable: &Cable, u: &[f64]) -> f64 {
    let coords = m.element_coords(cable as &dyn Element).unwrap();
    let dofs = m.element_dof_indices(cable as &dyn Element).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dofs,
    };
    cable.axial_force(&ctx).unwrap()
}

fn state_of(m: &Model, cable: &Cable, u: &[f64]) -> CableState {
    let coords = m.element_coords(cable as &dyn Element).unwrap();
    let dofs = m.element_dof_indices(cable as &dyn Element).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dofs,
    };
    cable.axial_state(&ctx).unwrap()
}

// ---------------------------------------------------------------------------
// 1. 单向性（位移控制）：张紧有刚度，松弛刚度/轴力为 0，卸载恢复
// ---------------------------------------------------------------------------

#[test]
fn cable_one_way_under_prescribed_displacement() {
    let (e, a, l, eps0) = (200e9, 1e-4, 2.0, -1e-3);
    let ea = e * a;
    let cable = Cable::new(1, [1, 2], e, a, 1).with_initial_strain(eps0);

    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(cable.clone())).unwrap();
    m.fix(1, &[0]).unwrap();

    // 张紧：v/L > ε0 ⇒ v > ε0·L = −0.002
    let mut last_taut: Option<(f64, f64)> = None; // (v, R)
    for v in [0.01, 0.005, 1e-12, -0.001] {
        m.set_constraint(2, 0, v).unwrap();
        let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
        let reaction = r.reactions[dof(&m, 2, 0)];
        let n_expected = ea * (v / l - eps0);
        assert!(n_expected > 0.0);
        assert_rel(reaction, n_expected, 1e-12, &format!("张紧 v={v} 反力"));
        assert_eq!(state_of(&m, &cable, &r.displacements), CableState::Taut);
        if let Some((v_prev, r_prev)) = last_taut {
            let k = (reaction - r_prev) / (v - v_prev);
            assert_rel(k, ea / l, 1e-12, "张紧分支刚度 EA/L");
        }
        last_taut = Some((v, reaction));
    }

    // 松弛：v/L < ε0 ⇒ v < −0.002；轴力与反力**精确**为 0
    let mut slack_reactions = Vec::new();
    for v in [-0.0021, -0.005, -0.02] {
        m.set_constraint(2, 0, v).unwrap();
        let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
        let reaction = r.reactions[dof(&m, 2, 0)];
        assert_eq!(reaction, 0.0, "松弛状态反力必须精确为 0（v={v}）");
        assert_eq!(
            state_of(&m, &cable, &r.displacements),
            CableState::Slack,
            "v={v} 应为松弛"
        );
        assert_eq!(force_of(&m, &cable, &r.displacements), 0.0);
        slack_reactions.push((v, reaction));
    }
    // 松弛分支刚度 = 0
    let (v1, r1) = slack_reactions[0];
    let (v2, r2) = slack_reactions[1];
    assert_eq!((r2 - r1) / (v2 - v1), 0.0, "松弛分支刚度必须为 0");

    // 卸载回张紧：力恢复
    m.set_constraint(2, 0, 0.001).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
    let reaction = r.reactions[dof(&m, 2, 0)];
    assert_rel(reaction, ea * (0.001 / l - eps0), 1e-12, "卸载回张紧后反力");
    assert_eq!(state_of(&m, &cable, &r.displacements), CableState::Taut);
}

// ---------------------------------------------------------------------------
// 2. 松弛-张紧切换（力控制 + 并联弹簧）：切换点与 N = 0 一致
// ---------------------------------------------------------------------------

#[test]
fn cable_switch_point_matches_zero_force_with_parallel_spring() {
    let (e_c, a_c, e_s, a_s, l, eps0) = (2e11, 1e-4, 2e11, 2e-4, 2.0, -1e-3);
    let ea_c = e_c * a_c; // 2e7
    let ea_s = e_s * a_s; // 4e7
    let p_switch = ea_s * eps0; // = −4e4 N，索刚好松弛
    let cable = Cable::new(1, [1, 2], e_c, a_c, 1).with_initial_strain(eps0);

    let build = || {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(cable.clone())).unwrap();
        m.add_element(Box::new(Truss::new(2, [1, 2], e_s, a_s, 1)))
            .unwrap();
        m.fix(1, &[0]).unwrap();
        m
    };

    // 收紧 Newton 容差：分支位移要与解析 1e-9 对拍（默认 1e-8 残差判据
    // 在 ~4e4 N 的荷载尺度下只能给出 ~1e-9 的位移相对精度）。
    let tight = NonlinearOptions {
        load_steps: 20,
        tol: 1e-12,
        energy_tol: 1e-14,
        ..Default::default()
    };
    let solve_at = |p: f64| {
        let m = build();
        let mut loads = Loads::new();
        loads.insert((2, 0), p);
        let r = solve_static_nonlinear(&m, &loads, &tight).unwrap();
        assert!(r.converged);
        let u = r.displacements[dof(&m, 2, 0)];
        let n_c = force_of(&m, &cable, &r.displacements);
        (u, n_c, r)
    };

    // 张紧侧：解析 N_c = EA_c(P − P_switch)/(EA_c+EA_s)，
    //         u = (P + EA_c·ε0)·L/(EA_c+EA_s)
    for p in [-2e4, -3.5e4] {
        let (u, n_c, _r) = solve_at(p);
        let n_expected = ea_c * (p - p_switch) / (ea_c + ea_s);
        let u_expected = (p + ea_c * eps0) * l / (ea_c + ea_s);
        assert_rel(n_c, n_expected, 1e-9, &format!("P={p} 索力"));
        assert_rel(u, u_expected, 1e-9, &format!("P={p} 位移"));
        assert!(n_c > 0.0, "张紧侧索力应为正：{n_c}");
    }

    // 距切换点 1e-9（相对切换荷载）时：索力应为正的小量。此处力控制解的分辨率
    // 受 Newton 收敛容差限制（残差按总荷载 ~4e4 N 归一），因此用**相对切换
    // 荷载**的 1e-9 判据，而不是相对 1e-5 N 的小索力本身。
    let p_near = p_switch * (1.0 - 1e-9);
    let (u, n_c, _r) = solve_at(p_near);
    let n_expected = ea_c * (p_near - p_switch) / (ea_c + ea_s);
    let u_expected = (p_near + ea_c * eps0) * l / (ea_c + ea_s);
    assert!(
        n_c > 0.0 && n_c < 1.0,
        "接近切换点时索力应为正的小量：{n_c}"
    );
    assert!(
        (n_c - n_expected).abs() <= 1e-9 * p_switch.abs(),
        "切换点附近的索力应与解析相差 ≤ 1e-9·|P_switch|：{n_c} vs {n_expected}"
    );
    assert_rel(u, u_expected, 1e-9, "切换点附近的位移");

    // 松弛侧：N_c ≡ 0，u = P·L/EA_s（线性，弹簧单独承力）
    for p in [p_switch * (1.0 + 1e-9), -5e4, -8e4] {
        let (u, n_c, _r) = solve_at(p);
        assert_eq!(n_c, 0.0, "松弛侧索力必须精确为 0（P={p}）");
        assert_rel(u, p * l / ea_s, 1e-9, &format!("P={p} 松弛分支 u=P·L/EA_s"));
    }

    // 循环加载（暖启动）：张紧 → 松弛 → 卸载回零，状态与力恢复
    let m = build();
    let mut u = vec![0.0; m.n_dofs()];
    for (k, p) in [0.0, -8e4, -8e4, 0.0].iter().enumerate() {
        let mut loads = Loads::new();
        loads.insert((2, 0), *p);
        let r = solve_static_nonlinear_from(&m, &loads, &u, &opts(20)).unwrap();
        assert!(r.converged, "循环第 {k} 段（P={p}）应收敛");
        assert!(
            r.step_iterations.iter().all(|&n| n <= 20),
            "循环第 {k} 段每步迭代数应受控：{:?}",
            r.step_iterations
        );
        u = r.displacements;
    }
    // 回到 P = 0：张紧，N_c = EA_c(0 − P_switch)/(EA_c+EA_s)
    let u_final = u[dof(&m, 2, 0)];
    let n_expected0 = ea_c * (0.0 - p_switch) / (ea_c + ea_s);
    let u_expected0 = (0.0 + ea_c * eps0) * l / (ea_c + ea_s);
    assert_rel(u_final, u_expected0, 1e-9, "循环回零后的位移");
    assert_rel(
        force_of(&m, &cable, &u),
        n_expected0,
        1e-9,
        "循环回零后的索力",
    );
    assert_eq!(state_of(&m, &cable, &u), CableState::Taut);
}

// ---------------------------------------------------------------------------
// 2b. 刚度切换点 = N = 0（位移控制，无 Newton 收敛误差）
// ---------------------------------------------------------------------------

/// 位移控制下反力 `R(u) = N(u)` 是**精确的元素级结果**（全自由度被约束时
/// 求解器直接按指定构形算内力，不做 Newton 迭代），因此可以把切换点定位到
/// 机器精度：`εm = u/L − ε0 = 0 ⇔ u* = ε0·L`。
#[test]
fn cable_stiffness_switch_is_exactly_at_zero_force() {
    let (e, a, l, eps0) = (2e11, 1e-4, 2.0, -1e-3);
    let ea = e * a;
    let cable = Cable::new(1, [1, 2], e, a, 1).with_initial_strain(eps0);
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(cable.clone())).unwrap();
    m.fix(1, &[0]).unwrap();

    let u_star = eps0 * l; // N = 0 的位移（εm = 0）
                           // 切换点本身：R ≡ 0（松弛）
    m.set_constraint(2, 0, u_star).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(1)).unwrap();
    assert_eq!(r.reactions[dof(&m, 2, 0)], 0.0, "u* 处反力精确为 0");
    assert_eq!(state_of(&m, &cable, &r.displacements), CableState::Slack);

    // 两侧：δ = 1e-4·L 的位移增量（再小会被 ε=(l−L₀)/L₀ 的减法抵消吃掉）
    let dz = 1e-4 * l;
    m.set_constraint(2, 0, u_star - dz).unwrap();
    let r_lo = solve_static_nonlinear(&m, &Loads::new(), &opts(1)).unwrap();
    assert_eq!(r_lo.reactions[dof(&m, 2, 0)], 0.0, "u*−δ 仍松弛（R=0）");
    assert_eq!(state_of(&m, &cable, &r_lo.displacements), CableState::Slack);

    m.set_constraint(2, 0, u_star + dz).unwrap();
    let r_hi = solve_static_nonlinear(&m, &Loads::new(), &opts(1)).unwrap();
    let r_hi_val = r_hi.reactions[dof(&m, 2, 0)];
    assert_rel(r_hi_val, ea * dz / l, 1e-12, "u*+δ 的张紧反力 = EA·δ/L");
    assert_eq!(state_of(&m, &cable, &r_hi.displacements), CableState::Taut);

    // 由张紧分支的线性反演定位零力点：u_zero = (u*+δ) − R/K = u*（机器精度）
    let u_hi = u_star + dz;
    let k_taut = ea / l;
    let u_zero = u_hi - r_hi_val / k_taut;
    assert_rel(u_zero, u_star, 1e-12, "由张紧分支反演的零力点 = u*");
}

// ---------------------------------------------------------------------------
// 3. 大位移几何非线性：δ/L₀ = 5% 闭式对拍 + 一致切线差分校验
// ---------------------------------------------------------------------------

#[test]
fn cable_large_displacement_matches_closed_form() {
    let (e, a, l0): (f64, f64, f64) = (1.5e11, 1e-4, 10.0);
    let ea = e * a;
    let delta = 0.05 * l0;
    let l = (l0 * l0 + delta * delta).sqrt();
    let n_expected = ea * (l / l0 - 1.0);

    // 一端固定，另一端**两个平动都指定位移**（x=0, y=δ）
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Cable::new(1, [1, 2], e, a, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[0]).unwrap();
    m.set_constraint(2, 1, delta).unwrap();

    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
    let rx = r.reactions[dof(&m, 2, 0)];
    let ry = r.reactions[dof(&m, 2, 1)];
    let nx = l0 / l;
    let ny = delta / l;
    assert_rel(ry / rx, ny / nx, 1e-12, "反力方向 = 索轴方向");
    assert_rel(ry, n_expected * ny, 1e-12, "R_y = N·δ/l");
    assert_rel(rx, n_expected * nx, 1e-12, "R_x = N·L₀/l");
    let n_solver = (rx * rx + ry * ry).sqrt();
    assert_rel(
        n_solver,
        n_expected,
        1e-12,
        "|R| = N = EA(√(L₀²+δ²)/L₀ − 1)",
    );

    // 一致切线（含几何刚度）对中心差分
    let coords = [[0.0, 0.0, 0.0], [l0, 0.0, 0.0]];
    let u = [0.0, 0.0, 0.0, delta];
    let dofs = [0usize, 1, 2, 3];
    let cable = Cable::new(1, [1, 2], e, a, 2);
    let k = cable
        .tangent(&ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        })
        .unwrap()
        .0;
    let h = 1e-6 * l0;
    for j in 0..4 {
        let mut up = u;
        let mut um = u;
        up[j] += h;
        um[j] -= h;
        let fp = cable
            .tangent(&ElemCtx {
                coords: &coords,
                u: &up,
                dof_index: &dofs,
            })
            .unwrap()
            .1;
        let fm = cable
            .tangent(&ElemCtx {
                coords: &coords,
                u: &um,
                dof_index: &dofs,
            })
            .unwrap()
            .1;
        for i in 0..4 {
            let num = (fp[i] - fm[i]) / (2.0 * h);
            let ana = k[i * 4 + j];
            let scale = k[i * 4 + j].abs().max(n_expected / l0);
            assert!(
                (num - ana).abs() <= 1e-6 * scale,
                "K[{i}][{j}]：差分 {num:.6e}，解析 {ana:.6e}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 浅索横向加载：单调收敛 / 能量单调 / 平衡式精确
// ---------------------------------------------------------------------------

#[test]
fn shallow_cable_load_path_is_monotone_and_energy_consistent() {
    let (e, a, l, eps0) = (1.5e11, 1e-4, 10.0, -2e-3);
    let ea = e * a;
    let half = l / 2.0;
    let p0 = 3.0e4; // 最终竖向荷载（向下，−y）

    let cable_a = Cable::new(10, [1, 2], e, a, 2).with_initial_strain(eps0);
    let cable_b = Cable::new(11, [2, 3], e, a, 2).with_initial_strain(eps0);
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [half, 0.0, 0.0]).unwrap();
    m.add_node(3, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(cable_a.clone())).unwrap();
    m.add_element(Box::new(cable_b.clone())).unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(3, &[0, 1]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -p0);
    let r = solve_static_nonlinear(&m, &loads, &opts(20)).unwrap();
    assert!(r.converged, "浅索路径应收敛");
    assert_eq!(r.steps, 20, "20 个载荷步应全部成功（无折半）");
    assert!(
        r.step_iterations.iter().all(|&n| n <= 12),
        "每步迭代数应受控：{:?}",
        r.step_iterations
    );

    // 逐步应变能与总势能单调
    let energy_at = |u: &[f64]| {
        let mut total = 0.0;
        for (cable, el) in [
            (&cable_a, &cable_a as &dyn Element),
            (&cable_b, &cable_b as &dyn Element),
        ] {
            let coords = m.element_coords(el).unwrap();
            let dofs = m.element_dof_indices(el).unwrap();
            let ctx = ElemCtx {
                coords: &coords,
                u,
                dof_index: &dofs,
            };
            total += cable.strain_energy(&ctx).unwrap();
        }
        total
    };
    let mid = dof(&m, 2, 1);
    let mut prev_u_energy = -1.0f64;
    let mut prev_pi = f64::INFINITY;
    for snap in &r.step_history {
        let u_energy = energy_at(&snap.displacements);
        assert!(
            u_energy > prev_u_energy,
            "应变能应随载荷单调增大：λ={} 时 {u_energy:.6e} ≤ {prev_u_energy:.6e}",
            snap.load_factor
        );
        prev_u_energy = u_energy;
        let v = snap.displacements[mid];
        assert!(v < 0.0, "竖向位移应向下（−y）");
        let pi = u_energy - snap.load_factor * p0 * (-v);
        assert!(
            pi < prev_pi,
            "总势能 Π = U − λP·(−v) 应单调减小：λ={} 时 {pi:.6e} ≥ {prev_pi:.6e}",
            snap.load_factor
        );
        prev_pi = pi;
    }

    // 最终平衡式 P = 2N sinθ 精确成立
    let v = r.displacements[mid];
    let seg = (half * half + v * v).sqrt();
    let n = ea * (seg / half - 1.0 - eps0); // 两段等长
    let p_expected = 2.0 * n * (-v) / seg;
    assert_rel(p_expected, p0, 1e-10, "P = 2N·(−v)/l_seg");

    let max_iter = r.step_iterations.iter().copied().max().unwrap();
    eprintln!(
        "浅索收敛证据：steps={}, 每步迭代={:?}, 末步残差={:.3e}, 末步 v/L={:.4}",
        r.steps,
        r.step_iterations,
        r.residual_history
            .last()
            .and_then(|h| h.last().copied())
            .unwrap_or(f64::NAN),
        r.displacements[mid] / l
    );
    assert!(max_iter <= 12, "最大每步迭代数 {max_iter}");
    let last_res = r.residual_history.last().unwrap();
    assert!(
        last_res.last().copied().unwrap() < 1e-8,
        "末步末次相对残差应 < 1e-8：{:?}",
        last_res.last()
    );
}

// ---------------------------------------------------------------------------
// 5. 非线性装配把初应变当内力（固定-固定索）
// ---------------------------------------------------------------------------

#[test]
fn fixed_fixed_prestressed_cable_in_nonlinear_path() {
    let (e, a, l, eps0) = (2e11, 1e-4, 3.0, -1e-3);
    let n0 = -e * a * eps0;
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(
        Cable::new(1, [1, 2], e, a, 1).with_initial_strain(eps0),
    ))
    .unwrap();
    m.fix(1, &[0]).unwrap();
    m.fix(2, &[0]).unwrap();

    // 全部自由度被约束 + 指定位移向量为空 → 非线性入口要求至少一个指定位移；
    // 给 1e-12 的指定位移，足以验证非线性路径的预应力符号与大小。
    m.set_constraint(2, 0, 1e-12).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
    // 节点 2 的反力 = f_int[1] = +N（拉正；与线性路径同口径）
    let n_expected = e * a * (1e-12 / l - eps0);
    let rr = r.reactions[dof(&m, 1, 0)] + r.reactions[dof(&m, 2, 0)];
    assert_zero(rr, n0, 1e-12, "非线性路径 ΣR");
    assert_rel(
        r.reactions[dof(&m, 2, 0)],
        n_expected,
        1e-12,
        "非线性路径索力",
    );
}

// ---------------------------------------------------------------------------
// 6. 线性化行为：与同参数 Truss（纯轴向）一致
// ---------------------------------------------------------------------------

#[test]
fn linearized_cable_matches_truss_for_axial_case() {
    let (e, a, l, eps0) = (2e11, 1e-4, 3.0, -1e-3);
    let build = |is_cable: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        let el: Box<dyn Element> = if is_cable {
            Box::new(Cable::new(1, [1, 2], e, a, 1).with_initial_strain(eps0))
        } else {
            Box::new(Truss::new(1, [1, 2], e, a, 1).with_initial_strain(eps0))
        };
        m.add_element(el).unwrap();
        m.fix(1, &[0]).unwrap();
        let mut loads = Loads::new();
        loads.insert((2, 0), 1e3);
        solve_linear(&m, &loads).unwrap()
    };
    let rc = build(true);
    let rt = build(false);
    for (k, (x, y)) in rc
        .displacements
        .iter()
        .zip(rt.displacements.iter())
        .enumerate()
    {
        assert_rel(*x, *y, 1e-12, &format!("线性轴向位移 u[{k}]"));
    }
    assert_rel(
        rc.element_forces[0].local[1],
        rt.element_forces[0].local[1],
        1e-12,
        "线性轴向端力",
    );
}
