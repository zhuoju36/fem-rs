//! **P4.1 纯板 `plate4` / 纯膜 `membrane4` 验收基准**（ADR-0029 §4）。
//!
//! 覆盖：
//! 1. `K_shell(drilling=0) = K_plate + K_membrane` 逐项（≤1e-12）；
//! 2. 纯板无膜刚度 / 纯膜无弯曲刚度（精确 0）；
//! 3. 膜 patch 常应变（应变能对解析，≤1e-10）；
//! 4. 板 patch 常曲率（应变能对解析 + 膜内力为 0，≤1e-10）；
//! 5. 刚体运动零内力；
//! 6. 简支方板中心挠度 `0.00406 qL⁴/D`（6%）；
//! 7. 悬臂板条端部挠度 `qL⁴/(8EI)`（5%）；
//! 8. 简支方板一阶频率（3%）；
//! 9. 网格收敛 O(h²)（误差比 3–5）；
//! 10. 与 shell4 对比（1e-9）；
//! 11. 纯膜法向压力 / 纯板面内牵引 → INVALID_MODEL；
//! 12. 温度分量规则 → INVALID_MODEL；
//! 13. 自动约束：无荷载隐式固定、有荷载报错、混合节点不被过度约束；
//! 14. 倾斜面：P4.2 起**支持**（方向约束见 `plate_membrane_inclined.rs`），
//!     翘曲面仍拒绝；
//! 15. shell4 默认路径与显式 `Shell` 行为逐位一致（`to_bits`）。
//!
//! 所有模型都只依赖内核：纯板/纯膜**不再显式约束**被抑制的 u/v/θz 或
//! w/θx/θy/θz——那正是 P4.1 "零刚度自动约束"要交付的行为。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::shell4::{Shell4, ShellBehavior};
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{solve_transient, TransientOptions};

// ======================================================================
// 通用工具
// ======================================================================

fn square_coords() -> [[f64; 3]; 4] {
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

fn dof_index() -> Vec<usize> {
    (0..24).collect()
}

fn tangent_at(el: &dyn Element, coords: &[[f64; 3]; 4], u: &[f64; 24]) -> (Vec<f64>, Vec<f64>) {
    let dofs = dof_index();
    let ctx = ElemCtx {
        coords,
        u,
        dof_index: &dofs,
    };
    el.tangent(&ctx).unwrap()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 轴对齐方形纯板网格（法向 +Z），返回模型与节点编号函数。
#[allow(clippy::too_many_arguments)]
fn plate_square_model(
    n: usize,
    l: f64,
    t: f64,
    e: f64,
    nu: f64,
    density: f64,
    pressure: Option<f64>,
    membrane: bool,
) -> (Model, Box<dyn Fn(usize, usize) -> u32>) {
    let id = move |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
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
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            let el: Box<dyn Element> = if membrane {
                Box::new(Membrane4::new(eid, nodes, e, nu, t).with_density(density))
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
    (model, Box::new(id))
}

/// 简支边界：四边 `w = 0`；纯板的 u/v/θz 由自动约束处理（不手加支座）。
fn fix_simply_supported_edges(model: &mut Model, n: usize, id: &dyn Fn(usize, usize) -> u32) {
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
        force_max_scalars: None,
        compute_participation: false,
    }
}

// ======================================================================
// 1–5. 单元级：刚度构成、patch、刚体运动
// ======================================================================

fn shell_el(behavior: ShellBehavior, drilling: f64) -> Shell4 {
    Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
        .with_behavior(behavior)
        .with_drilling_factor(drilling)
}

/// **基准 1**：完整壳 = 纯板 + 纯膜（关闭钻孔刚度），逐项 ≤ 1e-12。
#[test]
fn shell_stiffness_equals_plate_plus_membrane() {
    let coords = square_coords();
    let u = [0.0f64; 24];
    let (ks, _) = tangent_at(&shell_el(ShellBehavior::Shell, 0.0), &coords, &u);
    let (kp, _) = tangent_at(&shell_el(ShellBehavior::Plate, 0.0), &coords, &u);
    let (km, _) = tangent_at(&shell_el(ShellBehavior::Membrane, 0.0), &coords, &u);
    let scale = max_abs(&ks).max(1e-300);
    let mut worst = 0.0f64;
    for i in 0..24 * 24 {
        let err = (ks[i] - (kp[i] + km[i])).abs() / scale;
        worst = worst.max(err);
        assert!(
            err <= 1e-12,
            "K_shell[{i}] = {:.12e}，K_plate + K_membrane = {:.12e}，相对误差 {err:.3e} > 1e-12",
            ks[i],
            kp[i] + km[i]
        );
    }
    println!("benchmark 1: max |K_shell-(K_plate+K_membrane)|/scale = {worst:.3e}");
}

/// **基准 2a**：纯板面内均匀应变 → 内力精确 0（无膜刚度）。
#[test]
fn plate_has_zero_membrane_stiffness() {
    let coords = square_coords();
    let mut u = [0.0f64; 24];
    let (ex, ey) = (1e-4, -3e-5);
    for i in 0..4 {
        u[6 * i] = ex * coords[i][0];
        u[6 * i + 1] = ey * coords[i][1];
    }
    let (_, f) = tangent_at(&shell_el(ShellBehavior::Plate, 0.0), &coords, &u);
    let scale = 200e9 * 0.1 * 1e-4;
    assert!(
        max_abs(&f) <= 1e-12 * scale,
        "纯板在面内应变下出现内力 {:.3e}（参考量级 {scale:.3e}）",
        max_abs(&f)
    );
    println!(
        "benchmark 2a: max|f| = {:.3e}, scale = {scale:.3e}",
        max_abs(&f)
    );
}

/// **基准 2b**：纯膜横向平动/转角 → 内力精确 0（无弯曲/剪切刚度）。
#[test]
fn membrane_has_zero_bending_stiffness() {
    let coords = square_coords();
    let mut u = [0.0f64; 24];
    for i in 0..4 {
        u[6 * i + 2] = 0.02;
        u[6 * i + 3] = 1e-3;
        u[6 * i + 4] = -2e-3;
        u[6 * i + 5] = 5e-3;
    }
    let (_, f) = tangent_at(&shell_el(ShellBehavior::Membrane, 0.0), &coords, &u);
    let scale = 200e9 * 0.1 * 0.02;
    assert!(
        max_abs(&f) <= 1e-12 * scale,
        "纯膜在横向/转角位移下出现内力 {:.3e}（参考量级 {scale:.3e}）",
        max_abs(&f)
    );
    println!(
        "benchmark 2b: max|f| = {:.3e}, scale = {scale:.3e}",
        max_abs(&f)
    );
}

/// **基准 3**：膜 patch（均匀应变场）应变能对解析解，≤1e-10。
#[test]
fn membrane_uniform_strain_patch_energy() {
    let coords = square_coords();
    let (e, nu, t) = (200e9, 0.3, 0.1);
    let (ex, ey, gam) = (1e-4, -3e-5, 4e-5);
    let mut u = [0.0f64; 24];
    for i in 0..4 {
        u[6 * i] = ex * coords[i][0] + 0.5 * gam * coords[i][1];
        u[6 * i + 1] = 0.5 * gam * coords[i][0] + ey * coords[i][1];
    }
    let el = shell_el(ShellBehavior::Membrane, 0.0);
    let (k, f) = tangent_at(&el, &coords, &u);
    let scale = e * t * 1e-4;
    let (sx, sy): (f64, f64) = (
        (0..4).map(|i| f[6 * i]).sum(),
        (0..4).map(|i| f[6 * i + 1]).sum(),
    );
    assert!(sx.abs() <= 1e-9 * scale, "Σfx = {sx:.3e}");
    assert!(sy.abs() <= 1e-9 * scale, "Σfy = {sy:.3e}");

    let c = e / (1.0 - nu * nu);
    let g = (1.0 - nu) / 2.0;
    let (sig_x, sig_y, tau) = (c * (ex + nu * ey), c * (ey + nu * ex), c * g * gam);
    let volume = 2.0 * 1.0 * t;
    let expect = 0.5 * volume * (sig_x * ex + sig_y * ey + 2.0 * tau * (0.5 * gam));
    let mut energy = 0.0;
    for a in 0..24 {
        for b in 0..24 {
            energy += 0.5 * u[a] * k[a * 24 + b] * u[b];
        }
    }
    println!(
        "benchmark 3: membrane patch energy = {energy:.9e} J, analytic = {expect:.9e} J, rel = {:.3e}",
        (energy - expect).abs() / expect
    );
    assert_rel(energy, expect, 1e-10, "膜均匀应变场应变能");
}

/// **基准 4**：板 patch（常曲率）。
///
/// 取 `w = −½κx·x² − ½κy·y²`（节点值），`θy = κx·x`、`θx = −κy·y`：
/// 边界中点（MITC4 采样点）的斜度量与精确二次场一致 ⇒ 剪应变为 0，
/// 弯曲能量对 `U = ½·A·(Mx·κx + My·κy)`，膜内力为 0。
#[test]
fn plate_constant_curvature_patch() {
    let coords = square_coords();
    let (e, nu, t) = (200e9, 0.3, 0.1);
    let (kx, ky) = (2e-3, -1.5e-3);
    let mut u = [0.0f64; 24];
    for i in 0..4 {
        let (x, y) = (coords[i][0], coords[i][1]);
        u[6 * i + 2] = -0.5 * kx * x * x - 0.5 * ky * y * y;
        u[6 * i + 3] = -ky * y; // θx
        u[6 * i + 4] = kx * x; // θy
    }
    let el = shell_el(ShellBehavior::Plate, 0.0);
    let (k, f) = tangent_at(&el, &coords, &u);

    // 纯板：面内自由度的内力必须精确为 0。
    let membrane_force = max_abs(&[f[0], f[1], f[6], f[7], f[12], f[13], f[18], f[19]]);
    let scale = e * t; // 量级参考
    assert!(
        membrane_force <= 1e-10 * scale,
        "纯板常曲率场的膜内力 = {membrane_force:.3e}，应 ≤ {:.3e}",
        1e-10 * scale
    );

    // 解析弯曲应变能（D_plane·t³/12）
    let c = e / (1.0 - nu * nu);
    let f3 = t * t * t / 12.0;
    let (mx, my) = (c * (kx + nu * ky) * f3, c * (ky + nu * kx) * f3);
    let area = 2.0 * 1.0;
    let expect = 0.5 * area * (mx * kx + my * ky);
    let mut energy = 0.0;
    for a in 0..24 {
        for b in 0..24 {
            energy += 0.5 * u[a] * k[a * 24 + b] * u[b];
        }
    }
    println!(
        "benchmark 4: plate patch energy = {energy:.9e} J, analytic = {expect:.9e} J, rel = {:.3e}, |f_mem| = {membrane_force:.3e}",
        (energy - expect).abs() / expect
    );
    assert_rel(energy, expect, 1e-10, "板常曲率场应变能");
}

/// **基准 5**：刚体运动零内力（纯板平移/绕 x/y；纯膜面内平移/绕 z）。
#[test]
fn rigid_body_motion_has_zero_force() {
    let coords = square_coords();
    let (e, t) = (200e9, 0.1);
    // 纯板：平移
    let mut u = [0.0f64; 24];
    for i in 0..4 {
        u[6 * i] = 0.01;
        u[6 * i + 1] = -0.02;
        u[6 * i + 2] = 0.03;
    }
    let (_, f) = tangent_at(&shell_el(ShellBehavior::Plate, 0.0), &coords, &u);
    assert!(max_abs(&f) <= 1e-10 * e * t * 0.03, "纯板刚体平移");
    // 纯板：绕 x / y
    let phi = 1e-4;
    let mut ux = [0.0f64; 24];
    let mut uy = [0.0f64; 24];
    for i in 0..4 {
        ux[6 * i + 2] = phi * coords[i][1];
        ux[6 * i + 3] = phi;
        uy[6 * i + 2] = -phi * coords[i][0];
        uy[6 * i + 4] = phi;
    }
    let (_, fx) = tangent_at(&shell_el(ShellBehavior::Plate, 0.0), &coords, &ux);
    let (_, fy) = tangent_at(&shell_el(ShellBehavior::Plate, 0.0), &coords, &uy);
    assert!(max_abs(&fx) <= 1e-8 * e * t * phi, "纯板绕 x 转动");
    assert!(max_abs(&fy) <= 1e-8 * e * t * phi, "纯板绕 y 转动");

    // 纯膜：面内平移 + 绕 z
    let mut um = [0.0f64; 24];
    for i in 0..4 {
        um[6 * i] = 0.01 - phi * coords[i][1];
        um[6 * i + 1] = -0.02 + phi * coords[i][0];
        um[6 * i + 5] = phi;
    }
    let (_, fm) = tangent_at(&shell_el(ShellBehavior::Membrane, 0.0), &coords, &um);
    assert!(max_abs(&fm) <= 1e-10 * e * t * 0.03, "纯膜面内刚体运动");
    println!(
        "benchmark 5: plate rigid |f| = {:.3e}, membrane |f| = {:.3e}",
        max_abs(&fx).max(max_abs(&fy)),
        max_abs(&fm)
    );
}

// ======================================================================
// 6–10. 模型级基准（自动约束生效，不手加 u/v/θz 等被抑制自由度）
// ======================================================================

/// 简支方板中心挠度（10×10）。返回（数值，解析，相对误差）。
fn simply_supported_center_deflection(n: usize, t: f64) -> (f64, f64, f64) {
    let (l, q, e, nu) = (10.0, 1000.0, 200e9, 0.3);
    let (mut model, id) = plate_square_model(n, l, t, e, nu, 0.0, Some(-q), false);
    fix_simply_supported_edges(&mut model, n, id.as_ref());
    let r = solve_linear(&model, &Loads::new()).unwrap();
    // 自动约束：所有节点的 u/v/θz
    assert_eq!(
        r.auto_constrained.len(),
        3 * (n + 1) * (n + 1),
        "简支纯板的自动约束数应为 3×(n+1)²（u/v/θz）"
    );
    let center = id(n / 2, n / 2) as usize - 1;
    let w = r.displacements[center * 6 + 2];
    let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let expect = -0.00406 * q * l.powi(4) / d;
    (w, expect, (w - expect).abs() / expect.abs())
}

/// **基准 6**：简支方板中心挠度 `0.00406·qL⁴/D`（6%）。
#[test]
fn plate_simply_supported_square_center_deflection() {
    let (w, expect, rel) = simply_supported_center_deflection(10, 0.2);
    println!("benchmark 6: w_center = {w:.9e} m, analytic = {expect:.9e} m, rel = {rel:.3e}");
    assert_rel(w, expect, 0.06, "纯板简支方板中心挠度");
    assert!(w < 0.0, "挠度方向应为负（压力向下）");
}

/// **基准 7**：悬臂板条端部挠度 `qL⁴/(8EI)`（5%）。
///
/// 宽度 1 m、长度 10 m、厚 0.2 m；固定端只约束 `w,θx,θy`，u/v/θz 由自动约束处理。
#[test]
fn plate_cantilever_strip_tip_deflection() {
    let (l, b, t, q, e, nu) = (10.0, 1.0, 0.2, 1000.0, 200e9, 0.3);
    let n = 10usize;
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=1 {
        for i in 0..=n {
            model
                .add_node(id(i, j), [i as f64 * l / n as f64, j as f64 * b, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..1 {
        for i in 0..n {
            eid += 1;
            model
                .add_element(Box::new(
                    Plate4::new(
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
    for j in 0..=1 {
        model.fix(id(0, j), &[2, 3, 4]).unwrap();
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let tip = id(n, 0) as usize - 1;
    let w = r.displacements[tip * 6 + 2];
    let i_beam = b * t.powi(3) / 12.0;
    let expect = -(q * b) * l.powi(4) / (8.0 * e * i_beam);
    let rel = (w - expect).abs() / expect.abs();
    println!(
        "benchmark 7: cantilever tip w = {w:.9e} m, analytic = {expect:.9e} m, rel = {rel:.3e}"
    );
    assert_rel(w, expect, 0.05, "纯板悬臂板条端部挠度");
}

/// **基准 8**：简支方板一阶频率（3%）。
#[test]
fn plate_simply_supported_fundamental_frequency() {
    let (l, t, e, nu, rho) = (10.0, 0.2, 200e9, 0.3, 7850.0);
    let n = 10usize;
    let (mut model, id) = plate_square_model(n, l, t, e, nu, rho, None, false);
    fix_simply_supported_edges(&mut model, n, id.as_ref());
    let r = solve_modal(&model, &modal_opts(1)).unwrap();
    assert!(r.converged, "纯板模态未收敛（迭代 {} 次）", r.iterations);
    assert_eq!(r.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let omega =
        std::f64::consts::PI.powi(2) * (1.0 / l.powi(2) + 1.0 / l.powi(2)) * (d / (rho * t)).sqrt();
    let expect = omega / (2.0 * std::f64::consts::PI);
    let rel = (r.frequencies[0] - expect).abs() / expect;
    println!(
        "benchmark 8: f1 = {:.6} Hz, analytic = {expect:.6} Hz, rel = {rel:.3e}, modes = {}",
        r.frequencies[0],
        r.modes.len()
    );
    assert_rel(r.frequencies[0], expect, 0.03, "纯板一阶频率");
}

/// **基准 9**：网格收敛 O(h²)。加密一次误差比应 ≈ 4（3–5）。
#[test]
fn plate_mesh_convergence_is_second_order() {
    // 用很薄的板（L/t = 500）让 Mindlin 剪切挠度可忽略，比较的是同一条
    // Kirchhoff 极限下的离散解；用**相邻两次加密的差值比**判 O(h²)，
    // 避免把"网格离散误差"和"Mindlin 与 Kirchhoff 的物理差"混在一起。
    let (w4, _, _) = simply_supported_center_deflection(4, 0.02);
    let (w8, _, _) = simply_supported_center_deflection(8, 0.02);
    let (w16, _, _) = simply_supported_center_deflection(16, 0.02);
    let d1 = (w8 - w4).abs();
    let d2 = (w16 - w8).abs();
    let ratio = d1 / d2;
    let order = (ratio.log2()).abs();
    println!(
        "benchmark 9: w = {w4:.9e} (4×4), {w8:.9e} (8×8), {w16:.9e} (16×16); |Δ(4→8)|/|Δ(8→16)| = {ratio:.3}, observed order = {order:.2}"
    );
    assert!(
        (3.0..=5.0).contains(&ratio),
        "相邻加密差值比 {ratio:.3} 不在 3–5（O(h²)），实测阶 {order:.2}"
    );
}

/// **基准 10**：同一方板、同网格，纯板挠度 vs 完整壳挠度（1e-9）。
///
/// 壳侧把纯板自动约束的 u/v/θz 显式固定（相同边界），其余相同。
#[test]
fn plate_matches_shell_for_bending() {
    let (l, t, q, e, nu) = (10.0, 0.02, 1000.0, 200e9, 0.3);
    let n = 4usize;
    let (mut mp, id) = plate_square_model(n, l, t, e, nu, 0.0, Some(-q), false);
    fix_simply_supported_edges(&mut mp, n, id.as_ref());
    let rp = solve_linear(&mp, &Loads::new()).unwrap();

    // 同几何、同荷载、同网格，单元换成完整 shell4
    let mut ms = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            ms.add_node(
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
            ms.add_element(Box::new(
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
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                ms.fix(id(i, j), &[0, 1, 2, 5]).unwrap();
            } else {
                // 壳的膜自由度显式固定 = 纯板的自动约束
                ms.fix(id(i, j), &[0, 1, 5]).unwrap();
            }
        }
    }
    let rs = solve_linear(&ms, &Loads::new()).unwrap();
    assert!(rs.auto_constrained.is_empty(), "完整壳不应有自动约束");
    let mut diff = 0.0f64;
    let mut scale = 0.0f64;
    for (a, b) in rp.displacements.iter().zip(rs.displacements.iter()) {
        diff = diff.max((a - b).abs());
        scale = scale.max(a.abs());
    }
    println!(
        "benchmark 10: plate vs shell max|Δu| = {diff:.3e}, scale = {scale:.3e}, rel = {:.3e}",
        diff / scale
    );
    assert!(
        diff <= 1e-9 * scale,
        "纯板与完整壳（固定膜自由度）位移不一致：max|Δu| = {diff:.3e}, scale = {scale:.3e}"
    );
    assert!(
        rp.auto_constrained.len() == 3 * (n + 1) * (n + 1),
        "纯板自动约束数 {} ≠ {}",
        rp.auto_constrained.len(),
        3 * (n + 1) * (n + 1)
    );
}

/// **基准 12**：纯膜面内响应 vs 完整壳（固定 w/θx/θy/θz），1e-9。
#[test]
fn membrane_matches_shell_for_in_plane() {
    let (l, t, e, nu) = (10.0, 0.2, 200e9, 0.3);
    let q1 = 1000.0;
    let n = 4usize;
    let (mut mm, id) = plate_square_model(n, l, t, e, nu, 0.0, None, true);
    // 膜荷载 q1 沿局部 e1 = 全局 X（轴对齐）
    for el in mm.elements.iter_mut() {
        el.as_mut().set_membrane_load(q1, 0.0).unwrap();
    }
    // 左边界面内固定，其余 u/v 自由；w/θ 由自动约束处理
    for j in 0..=n {
        mm.fix(id(0, j), &[0, 1]).unwrap();
    }
    let rm = solve_linear(&mm, &Loads::new()).unwrap();
    assert_eq!(
        rm.auto_constrained.len(),
        4 * (n + 1) * (n + 1),
        "纯膜的自动约束数应为 4×(n+1)²（w/θx/θy/θz）"
    );

    let mut ms = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            ms.add_node(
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
            Element::set_membrane_load(&mut el, q1, 0.0).unwrap();
            ms.add_element(Box::new(el)).unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            // 纯膜自动约束 w/θx/θy/θz；左边界 u/v 固定
            ms.fix(id(i, j), &[2, 3, 4, 5]).unwrap();
        }
        ms.fix(id(0, j), &[0, 1]).unwrap();
    }
    let rs = solve_linear(&ms, &Loads::new()).unwrap();
    let mut diff = 0.0f64;
    let mut scale = 0.0f64;
    for (a, b) in rm.displacements.iter().zip(rs.displacements.iter()) {
        diff = diff.max((a - b).abs());
        scale = scale.max(a.abs());
    }
    println!(
        "benchmark 12: membrane vs shell max|Δu| = {diff:.3e}, scale = {scale:.3e}, rel = {:.3e}",
        diff / scale
    );
    assert!(diff <= 1e-9 * scale, "纯膜与完整壳面内位移不一致");
}

// ======================================================================
// 11–15. 语义 / 自动约束 / 倾斜面 / 回归
// ======================================================================

/// **基准 11**：纯膜法向压力、纯板面内牵引 → INVALID_MODEL（装配前拒绝）。
#[test]
fn illegal_load_components_are_rejected() {
    // 纯板 + 面内牵引
    let mut p = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_membrane_load(&mut p, 100.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    println!("benchmark 11: plate4 set_membrane_load -> {}", err.code());

    // 纯膜 + 法向压力（通过 Shell4 行为变体构造非法状态，再在装配/校验时拒绝）
    let mut model = Model::new(6);
    for (i, xyz) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        model.add_node(i as u32 + 1, *xyz).unwrap();
    }
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
        .with_behavior(ShellBehavior::Membrane)
        .with_pressure(1000.0);
    let err = model.add_element(Box::new(el)).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    println!("benchmark 11: membrane4 + pressure -> {}", err.code());
    assert!(
        err.to_string().contains("法向压力"),
        "错误消息应点名法向压力：{err}"
    );
}

/// **基准 13a**：无荷载 → 被抑制自由度隐式固定，结果可查询，反力为 0。
#[test]
fn auto_constraint_fixes_zero_stiffness_dofs_without_load() {
    let n = 2usize;
    let (mut model, id) = plate_square_model(n, 10.0, 0.2, 200e9, 0.3, 0.0, None, false);
    fix_simply_supported_edges(&mut model, n, id.as_ref());
    let r = solve_linear(&model, &Loads::new()).unwrap();
    assert_eq!(r.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    // 自动约束的 u/v/θz 位移严格为 0，反力为 0（纯板在这些方向没有刚度）
    for &d in &r.auto_constrained {
        assert_eq!(r.displacements[d], 0.0, "自动约束自由度 {d} 的位移应为 0");
        assert!(
            r.reactions[d].abs() <= 1e-12,
            "自动约束自由度 {d} 的反力应为 0，实际 {}",
            r.reactions[d]
        );
    }
    println!(
        "benchmark 13a: auto-constrained {} dofs, all u=0, R=0",
        r.auto_constrained.len()
    );
}

/// **基准 13b**：被抑制自由度上有外荷载 → INVALID_MODEL，点名节点/分量/单元。
#[test]
fn auto_constraint_reports_load_without_load_path() {
    let n = 2usize;
    let (mut model, id) = plate_square_model(n, 10.0, 0.2, 200e9, 0.3, 0.0, None, false);
    fix_simply_supported_edges(&mut model, n, id.as_ref());
    let mut loads = Loads::new();
    // 面内荷载落在纯板无刚度的 u 上
    loads.insert((id(1, 1), 0), 123.0);
    let err = solve_linear(&model, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = err.to_string();
    println!("benchmark 13b: {msg}");
    assert!(
        msg.contains(&format!("节点 {}", id(1, 1))),
        "应点名节点：{msg}"
    );
    assert!(msg.contains("分量 0"), "应点名全局分量：{msg}");
    assert!(msg.contains("123"), "应给出荷载值：{msg}");
}

/// **基准 13c**：混合节点不被过度约束（板 + 桁架共享边）。
///
/// 桁架沿 X 提供轴向刚度 ⇒ 节点 1/2 的全局 `u` 不就自动约束；`v/θz` 与节点
/// 3/4 的 `u` 仍自动约束（没有任何其他刚度来源）。
#[test]
fn auto_constraint_does_not_overconstrain_mixed_nodes() {
    let n = 1usize;
    let (mut model, id) = plate_square_model(n, 2.0, 0.2, 200e9, 0.3, 0.0, None, false);
    model
        .add_element(Box::new(Truss::new(
            2,
            [id(0, 0), id(1, 0)],
            200e9,
            0.01,
            3,
        )))
        .unwrap();
    // 非奇异边界：w=0 于 3 个非共线点消除板的面外刚体模态；节点1 u 固定
    model.fix(id(0, 0), &[0, 2]).unwrap();
    model.fix(id(1, 0), &[2]).unwrap();
    model.fix(id(0, 1), &[2]).unwrap();
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let d = |i: usize, j: usize, c: usize| (id(i, j) as usize - 1) * 6 + c;
    // 桁架提供 u 刚度的两个节点：不自动约束
    assert!(
        !r.auto_constrained.contains(&d(0, 0, 0)),
        "节点1 u 有桁架刚度，不应自动约束"
    );
    assert!(
        !r.auto_constrained.contains(&d(1, 0, 0)),
        "节点2 u 有桁架刚度，不应自动约束"
    );
    // v / θz 在共享节点仍无刚度 → 自动约束
    assert!(r.auto_constrained.contains(&d(0, 0, 1)));
    assert!(r.auto_constrained.contains(&d(1, 0, 1)));
    assert!(r.auto_constrained.contains(&d(1, 0, 5)));
    // 无桁架的节点 3/4：u/v/θz 都自动约束
    assert!(r.auto_constrained.contains(&d(0, 1, 0)));
    assert!(r.auto_constrained.contains(&d(1, 1, 0)));
    println!(
        "benchmark 13c: auto-constrained {} dofs; mixed-node u kept free",
        r.auto_constrained.len()
    );
}

/// **基准 11/12 补充**：温度分量规则 → INVALID_MODEL。
#[test]
fn illegal_temperature_components_are_rejected() {
    // 纯板：非零均匀升温
    let mut p = Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut p, 10.0, 0.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("梯度"), "{err}");
    println!("temperature: plate4 uniform Δt -> {}", err.code());

    // 纯膜：非零梯度
    let mut m = Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let err = Element::set_temperature(&mut m, 0.0, 10.0).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("均匀"), "{err}");
    println!("temperature: membrane4 gradient -> {}", err.code());

    // 合法分量不报错
    Element::set_temperature(&mut p, 0.0, 10.0).unwrap();
    Element::set_temperature(&mut m, 10.0, 0.0).unwrap();
}

/// **基准 14（P4.2 修订）**：倾斜平面**已支持**；翘曲面仍显式拒绝。
///
/// P4.1 曾拒绝倾斜面（零对角判据不成立）。P4.2 为倾斜纯板/纯膜的结点自动生成
/// 局部基，把零刚度判定移到局部基下，于是法向 `(1,1,1)/√3` 的平面四边形可以
/// 装配、求解。倾斜面的完整验收（挠度/频率/膜面内/冲突/拒绝）在
/// `tests/plate_membrane_inclined.rs`。
#[test]
fn inclined_surface_is_supported_but_warped_is_rejected() {
    let s = 1.0 / 3.0f64.sqrt();
    let n = [s, s, s];
    let e1 = {
        let v = [1.0f64, -1.0, 0.0];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let e2 = [
        n[1] * e1[2] - n[2] * e1[1],
        n[2] * e1[0] - n[0] * e1[2],
        n[0] * e1[1] - n[1] * e1[0],
    ];
    let p = |x: f64, y: f64| {
        [
            e1[0] * x + e2[0] * y,
            e1[1] * x + e2[1] * y,
            e1[2] * x + e2[2] * y,
        ]
    };
    let coords = [p(0.0, 0.0), p(2.0, 0.0), p(2.0, 1.0), p(0.0, 1.0)];

    for membrane in [false, true] {
        let mut model = Model::new(6);
        for (i, xyz) in coords.iter().enumerate() {
            model.add_node(i as u32 + 1, *xyz).unwrap();
        }
        let el: Box<dyn Element> = if membrane {
            Box::new(Membrane4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1))
        } else {
            Box::new(Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1))
        };
        model.add_element(el).expect("P4.2：倾斜平面四边形应可装配");
        println!(
            "benchmark 14: {} inclined plane accepted (P4.2)",
            if membrane { "membrane4" } else { "plate4" }
        );
    }

    // 翘曲面仍拒绝（纯板/纯膜的方向约束只对平面有定义）
    let mut w = Model::new(6);
    let warped = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.4],
        [0.0, 1.0, 0.0],
    ];
    for (i, xyz) in warped.iter().enumerate() {
        w.add_node(i as u32 + 1, *xyz).unwrap();
    }
    let err = w
        .add_element(Box::new(Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)))
        .unwrap_err();
    assert_eq!(err.code(), "INCLINED_SURFACE_NOT_SUPPORTED", "{err}");
    assert!(err.to_string().contains("不是平面四边形"), "{err}");
    println!("benchmark 14: warped plate rejected -> {}", err.code());
}

/// **基准 15**：`shell4` 默认路径与显式 `Shell` 行为逐位一致（`to_bits`）。
///
/// 完整壳的三项刚度与钻孔刚度仍走原来的求和顺序；引入行为开关不能改变任何
/// 一位。倾斜/翘曲四边形也覆盖（壳继续支持）。
#[test]
fn shell_default_path_is_bitwise_unchanged() {
    let cases: [[[f64; 3]; 4]; 2] = [
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        // 倾斜 + 轻微翘曲：完整壳仍然支持
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.2, 0.1],
            [1.8, 1.2, 0.9],
            [-0.1, 0.9, 0.3],
        ],
    ];
    for coords in cases {
        let u = [0.0f64; 24];
        let a = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
        let b = a.clone().with_behavior(ShellBehavior::Shell);
        let (ka, fa) = tangent_at(&a, &coords, &u);
        let (kb, fb) = tangent_at(&b, &coords, &u);
        for i in 0..24 * 24 {
            assert_eq!(
                ka[i].to_bits(),
                kb[i].to_bits(),
                "shell4 默认 K[{i}] 与显式 Shell 行为不逐位一致"
            );
        }
        for i in 0..24 {
            assert_eq!(fa[i].to_bits(), fb[i].to_bits());
        }
    }
    println!("benchmark 15: shell4 default == with_behavior(Shell) bitwise (2 geometries)");
}

/// **分析路径门禁**：非线性/屈曲对 plate4 显式 `NOT_IMPLEMENTED`。
#[test]
fn plate_is_rejected_on_non_linear_paths() {
    let n = 2usize;
    let (mut model, id) = plate_square_model(n, 10.0, 0.2, 200e9, 0.3, 0.0, None, false);
    fix_simply_supported_edges(&mut model, n, id.as_ref());
    let loads = Loads::new();
    let opts = fem_core::nonlinear::NonlinearOptions::default();
    let err = fem_core::nonlinear::solve_static_nonlinear(&model, &loads, &opts).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    assert!(err.to_string().contains("plate4/membrane4"), "{err}");
    println!("nonlinear: plate4 -> {}", err.code());

    let err = solve_buckling(&model, &loads, &BucklingOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("buckling: plate4 -> {}", err.code());

    let err = solve_p_delta(&model, &loads, &PDeltaOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("p-delta: plate4 -> {}", err.code());

    let err = solve_transient(&model, &[], &TransientOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("transient: plate4 -> {}", err.code());

    let err = solve_arc_length(&model, &loads, &ArcLengthOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("arc-length: plate4 -> {}", err.code());

    let stage = fem_core::StagedNonlinearStage {
        model: &model,
        loads: &loads,
        gravity: 0.0,
    };
    let opts = fem_core::StagedNonlinearOptions {
        max_iter: 10,
        tolerance: 1e-6,
        substeps: 1,
    };
    let err = fem_core::solve_staged_nonlinear(&[stage], &opts).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED");
    println!("staged: plate4 -> {}", err.code());
}

/// **自重落到抑制自由度**：竖直纯板（法向 X）承受全局 Z 自重 → 荷载检查报错。
#[test]
fn plate_self_weight_on_suppressed_dof_is_reported() {
    let (model, _id) = {
        // 竖直板：法向 +X，位于 y-z 平面 ⇒ 抑制全局 Y,Z,θx；自重 Z 没有传力路径
        let mut model = Model::new(6);
        let coords = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        for (i, xyz) in coords.iter().enumerate() {
            model.add_node(i as u32 + 1, *xyz).unwrap();
        }
        model
            .add_element(Box::new(
                Plate4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_density(7850.0),
            ))
            .unwrap();
        // 至少一个支座，避免 "no constraints"
        model.fix(1, &[2]).unwrap();
        (model, ())
    };
    let err = solve_linear_with(&model, &Loads::new(), 9.81).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = err.to_string();
    println!("self-weight on suppressed dof: {msg}");
    assert!(msg.contains("自重"), "应点名自重：{msg}");
}

/// **面内 e1/e2 任意 + 法向沿 ±X/±Y/±Z**：自动约束的全局分量映射必须与面内
/// 方向无关。
///
/// 1) 水平板绕 Z 面内旋转 30°：中心挠度与未旋转模型一致，自动约束数不变；
/// 2) 竖直板（法向 +X，位于 Y-Z 平面）：被抑制的是全局 Y/Z/θx，自动约束生效，
///    法向（X）位移非零。
#[test]
fn auto_constraint_mapping_is_frame_and_axis_independent() {
    // ---- 1) 面内旋转 30° 的水平板 ----
    let (l, t, e, nu, q) = (10.0, 0.2, 200e9, 0.3, 1000.0);
    let n = 2usize;
    let (a, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    let mut model = Model::new(6);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f64 * l / n as f64, j as f64 * l / n as f64);
            model
                .add_node(id(i, j), [a * x - s * y, s * x + a * y, 0.0])
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            model
                .add_element(Box::new(
                    Plate4::new(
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
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    assert_eq!(r.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    let center = id(n / 2, n / 2) as usize - 1;
    let w = r.displacements[center * 6 + 2];

    // 同网格、未旋转的参照解（离散问题在面内旋转下应严格不变）
    let (mut m0, id0) = plate_square_model(n, l, t, e, nu, 0.0, Some(-q), false);
    fix_simply_supported_edges(&mut m0, n, id0.as_ref());
    let r0 = solve_linear(&m0, &Loads::new()).unwrap();
    let c0 = id0(n / 2, n / 2) as usize - 1;
    let w_ref = r0.displacements[c0 * 6 + 2];
    assert_rel(w, w_ref, 1e-9, "面内旋转 30° 与未旋转模型的中心挠度");
    println!(
        "rotated plate (30°): w = {w:.9e}, reference = {w_ref:.9e}, auto = {}",
        r.auto_constrained.len()
    );

    // ---- 2) 竖直板，法向 +X，位于 Y-Z 平面 ----
    let mut mv = Model::new(6);
    let idv = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    for j in 0..=n {
        for i in 0..=n {
            mv.add_node(
                idv(i, j),
                [0.0, i as f64 * l / n as f64, j as f64 * l / n as f64],
            )
            .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            // 节点 1→2→3→4 的右手法向 = +X
            mv.add_element(Box::new(
                Plate4::new(
                    eid,
                    [idv(i, j), idv(i + 1, j), idv(i + 1, j + 1), idv(i, j + 1)],
                    e,
                    nu,
                    t,
                )
                .with_pressure(-q),
            ))
            .unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                mv.fix(idv(i, j), &[0]).unwrap(); // 法向 X 平移
            }
        }
    }
    let rv = solve_linear(&mv, &Loads::new()).unwrap();
    assert_eq!(rv.auto_constrained.len(), 3 * (n + 1) * (n + 1));
    for &d in &rv.auto_constrained {
        assert_eq!(
            rv.displacements[d], 0.0,
            "竖直板自动约束 dof {d} 位移应为 0"
        );
    }
    let cv = idv(n / 2, n / 2) as usize - 1;
    let ux = rv.displacements[cv * 6];
    assert!(ux < 0.0, "竖直板法向位移应为负（压力 −X），实际 {ux:.3e}");
    assert_rel(
        ux,
        w_ref,
        1e-9,
        "竖直板法向中心挠度（与水平板同几何/同网格）",
    );
    println!(
        "vertical plate (n=+X): ux = {ux:.9e}, auto = {}",
        rv.auto_constrained.len()
    );
}
