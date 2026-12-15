//! **集中塑性铰空间框架单元 `frame3d_plastic` 的验收测试**。
//!
//! 对应的 7 条验收：
//!
//! 1. `elastic_degenerates_to_frame3d_bitwise` —— 弹性退化，与 `Frame3D` **逐位**一致；
//! 2. `cantilever_plastic_hinge_matches_bilinear_skeleton` —— 单柱塑性铰，手算双线性骨架；
//! 3. `portal_frame_hinges_form_at_beam_ends_and_column_bases` —— 门式刚架塑性铰位置；
//! 4. `unloading_residual_equals_plastic_rotation_times_lever` —— 卸载残余位移；
//! 5. `pushover_curve_has_yield_knee_and_alpha_hardening` —— Pushover 曲线/硬化比；
//! 6. `newton_residual_history_is_superlinear` —— Newton 收敛阶（一致切线另见单元测试
//!    `consistent_tangent_matches_numerical_differentiation`）；
//! 7. 既有 230 项测试全绿 —— 由 `cargo test -p fem-core` 覆盖。
//!
//! 所有数值均在测试输出里打印（`--nocapture` 可见），便于写报告。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

// ----------------------------------------------------------------------
// 公共参数：单层单跨门式刚架（平面内为 x–z 平面，ndf = 6）
// ----------------------------------------------------------------------
const E: f64 = 200e9;
const NU: f64 = 0.3;
const A: f64 = 0.012;
const IY: f64 = 1.2e-4;
const IZ: f64 = 1.2e-4;
/// 扭转常数（只影响面外，平面内算例不敏感）。
const JJ: f64 = 2.0e-4;
const G: f64 = E / (2.0 * (1.0 + NU));
/// 矩形截面剪切面积 `κ·A`，`κ = 5/6`。
const AS: f64 = 5.0 / 6.0 * A;
const H_COL: f64 = 4.0;
const B_BAY: f64 = 6.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-30);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_bit_eq(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}[{i}]: 实际 {a:.17e} vs 期望 {b:.17e} —— 不是逐位一致"
        );
    }
}

fn default_opts() -> NonlinearOptions {
    NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps: 10,
        max_cutbacks: 8,
    }
}

/// 悬臂柱：沿全局 z，柱底节点 1 全固结、柱顶节点 2 自由。
///
/// 柱顶水平力沿全局 x（= 局部 y）⇒ 平面内弯曲是局部 **z**（`rz`），
/// 因此 i 端 `mz_i = my_cap`，j 端给一个大值（不出铰）。
fn cantilever_model(h: f64, my_cap: f64, alpha: f64) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, h]).unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, my_cap, 1e12, 1e12)
            .with_hardening(alpha),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

/// 弹性门式刚架（两柱一梁；基座全固结，柱顶约束面外自由度）。
fn portal_elastic() -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    m.add_element(Box::new(Frame3D::new(1, [1, 3], E, NU, A, IY, IZ, JJ)))
        .unwrap();
    m.add_element(Box::new(Frame3D::new(2, [2, 4], E, NU, A, IY, IZ, JJ)))
        .unwrap();
    m.add_element(Box::new(Frame3D::new(3, [3, 4], E, NU, A, IY, IZ, JJ)))
        .unwrap();
    fix_portal(&mut m);
    m
}

/// 塑性门式刚架：柱基/梁端给容量，柱顶给大值（不出铰）。
fn portal_plastic(my_beam: f64, my_col_base: f64) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    // 柱：1->3、2->4；平面内弯曲 = 局部 z（mz）。
    for (id, n) in [(1u32, [1u32, 3u32]), (2, [2, 4])] {
        m.add_element(Box::new(
            Frame3DPlastic::new(id, n, E, NU, A, IY, IZ, JJ)
                .with_hinges(1e12, my_col_base, 1e12, 1e12)
                .with_hardening(0.02),
        ))
        .unwrap();
    }
    // 梁：3->4；SAP2000 水平梁 w = -Y，X-Z 平面内弯曲 = 局部 w（mz）。
    m.add_element(Box::new(
        Frame3DPlastic::new(3, [3, 4], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, my_beam, 1e12, my_beam)
            .with_hardening(0.02),
    ))
    .unwrap();
    fix_portal(&mut m);
    m
}

fn fix_portal(m: &mut Model) {
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    // 平面内只保留 ux / uz / ry：约束 uy、rx、rz
    for n in [3u32, 4u32] {
        m.fix(n, &[1, 3, 5]).unwrap();
    }
}

/// 柱脚固定、柱顶自由时，i 端绕 z 的**有效弹性转动刚度**
/// `K_e = (4+φ)EIz/(L(1+φ))`，`φ = 12EIz/(G·A_sy·L²)`。
fn cantilever_hinge_stiffness(l: f64) -> f64 {
    let phi = 12.0 * E * IZ / (G * AS * l * l);
    (4.0 + phi) * E * IZ / (l * (1.0 + phi))
}

/// 柱脚固定悬臂柱在柱顶水平力 `P` 下的弹性（Timoshenko）柱顶位移。
fn cantilever_elastic_tip(p: f64, l: f64) -> f64 {
    p * l * l * l / (3.0 * E * IZ) + p * l / (G * AS)
}

/// 弹性门式刚架在柱顶同步水平位移 `delta` 下的平面内端弯矩。
///
/// 返回 `(柱底, 柱顶, 梁端)` 的绝对值（左右对称）。
fn portal_elastic_moments(delta: f64) -> (f64, f64, f64) {
    let mut m = portal_elastic();
    m.prescribe(3, 0, delta).unwrap();
    m.prescribe(4, 0, delta).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let col = &r.element_forces[0].local;
    let beam = &r.element_forces[2].local;
    // 柱：平面内 = 局部 rw（i=5, j=11）；梁：SAP2000 w = -Y ⇒ 局部 rw（i=5, j=11）
    (col[5].abs(), col[11].abs(), beam[5].abs())
}

/// 平面内塑性铰的 `|M|/My`（按单元 id 取对应分量与容量）。
fn hinge_ratios(
    r: &fem_core::nonlinear::NonlinearResult,
    my_beam: f64,
    my_col_base: f64,
) -> Vec<(u32, &'static str, f64, f64)> {
    // (单元, 端, |M|, |M|/My)
    let mut out = Vec::new();
    for ef in &r.element_forces {
        match ef.element_id {
            1 | 2 => {
                out.push((
                    ef.element_id,
                    "柱底(i)",
                    ef.local[5].abs(),
                    ef.local[5].abs() / my_col_base,
                ));
                out.push((
                    ef.element_id,
                    "柱顶(j)",
                    ef.local[11].abs(),
                    ef.local[11].abs() / 1e12,
                ));
            }
            3 => {
                out.push((
                    ef.element_id,
                    "梁端(i)",
                    ef.local[5].abs(),
                    ef.local[5].abs() / my_beam,
                ));
                out.push((
                    ef.element_id,
                    "梁端(j)",
                    ef.local[11].abs(),
                    ef.local[11].abs() / my_beam,
                ));
            }
            _ => {}
        }
    }
    out
}

// ======================================================================
// 验收 1：弹性退化 —— 与 Frame3D 逐位一致
// ======================================================================

#[test]
fn elastic_degenerates_to_frame3d_bitwise() {
    // 同一个门式刚架：线性 Frame3D vs 塑性单元（容量 1e12 ⇒ 永不屈服）
    let mut lin = portal_elastic();
    let mut plas = Model::new(6);
    plas.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    plas.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    plas.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    plas.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    for (id, n) in [(1u32, [1u32, 3u32]), (2, [2, 4]), (3, [3, 4])] {
        // 梁的平面内是局部 y，柱的是局部 z；两向都给大容量
        plas.add_element(Box::new(
            Frame3DPlastic::new(id, n, E, NU, A, IY, IZ, JJ).with_hinges(1e12, 1e12, 1e12, 1e12),
        ))
        .unwrap();
    }
    fix_portal(&mut plas);
    let _ = &mut lin;

    let mut loads = Loads::new();
    loads.insert((3, 0), 5.0e4); // 柱顶水平力
    loads.insert((4, 2), -2.0e5); // 柱顶竖向力
    let r_lin = solve_linear(&lin, &loads).unwrap();
    let r_pl = solve_linear(&plas, &loads).unwrap();

    // 位移逐位一致
    assert_bit_eq(&r_pl.displacements, &r_lin.displacements, "弹性退化：位移");
    assert_bit_eq(&r_pl.reactions, &r_lin.reactions, "弹性退化：反力");
    assert_eq!(
        r_pl.element_forces.len(),
        r_lin.element_forces.len(),
        "单元数不同"
    );
    for (a, b) in r_pl.element_forces.iter().zip(r_lin.element_forces.iter()) {
        assert_eq!(a.element_id, b.element_id);
        assert_bit_eq(
            &a.local,
            &b.local,
            &format!("弹性退化：单元 {} 端力", a.element_id),
        );
    }
    println!(
        "弹性退化逐位一致：{} 个单元、u_x(3) = {:.12e}、反力 ΣRx = {:.12e}",
        r_pl.element_forces.len(),
        r_pl.displacements[12],
        r_pl.reactions[0] + r_pl.reactions[6]
    );
}

// ======================================================================
// 验收 2：单柱塑性铰 —— 双线性骨架手算对拍
// ======================================================================

#[test]
fn cantilever_plastic_hinge_matches_bilinear_skeleton() {
    let my = 1.0e5; // 截面塑性弯矩 N·m
    let alpha = 0.02;
    let p = 1.5 * my / H_COL; // 使柱底 M = 1.5 My
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let m = cantilever_model(H_COL, my, alpha);
    let r = solve_static_nonlinear(&m, &loads, &default_opts()).unwrap();

    // 手算：弹性柱顶位移（Timoshenko）+ 塑性转角 × 力臂
    let ke = cantilever_hinge_stiffness(H_COL);
    let theta_p = (1.5 * my - my) / (alpha * ke);
    let u_elastic = cantilever_elastic_tip(p, H_COL);
    let u_expected = u_elastic + theta_p * H_COL;

    assert_rel(
        r.displacements[6],
        u_expected,
        1e-6,
        "柱顶位移 = 弹性 + θ_p·H",
    );

    // 柱底弯矩 = 1.5 My
    let m_base = r.element_forces[0].local[5].abs();
    assert_rel(m_base, 1.5 * my, 1e-8, "柱底弯矩 = 1.5 My");

    println!(
        "悬臂柱塑性铰：K_e = {ke:.6e} N·m/rad，θ_p = {theta_p:.9e} rad，\n\
         弹性位移 = {u_elastic:.9e} m，塑性贡献 = {:.9e} m，\n\
         数值柱顶位移 = {:.9e} m，手算 = {:.9e} m，相对误差 = {:.3e}",
        theta_p * H_COL,
        r.displacements[6],
        u_expected,
        (r.displacements[6] - u_expected).abs() / u_expected
    );
}

// ======================================================================
// 验收 3：门式刚架塑性铰位置（梁端 + 柱底）
// ======================================================================

#[test]
fn portal_frame_hinges_form_at_beam_ends_and_column_bases() {
    // 用弹性弯矩标定容量：梁端、柱底各取 70% 弹性弯矩；柱顶给大值。
    let delta = 0.08; // 2% 层间位移角（H = 4 m）
    let (m_col_base_el, _m_col_top_el, m_beam_el) = portal_elastic_moments(0.06);
    let my_col = 0.7 * m_col_base_el;
    let my_beam = 0.7 * m_beam_el;

    let mut m = portal_plastic(my_beam, my_col);
    m.prescribe(3, 0, delta).unwrap();
    m.prescribe(4, 0, delta).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &default_opts()).unwrap();

    let ratios = hinge_ratios(&r, my_beam, my_col);
    println!(
        "=== 门式刚架 δ = {delta} m（{:.1}% 层间位移角）塑性铰分布 ===",
        100.0 * delta / H_COL
    );
    for (id, end, m, ratio) in &ratios {
        println!("单元 {id} {end}: |M| = {m:.6e} N·m, |M|/My = {ratio:.4}");
    }

    // 梁端两处、柱底两处必须进入塑性（|M|/My ≥ 1）
    for (id, end, _m, ratio) in &ratios {
        if *end == "梁端(i)" || *end == "梁端(j)" || *end == "柱底(i)" {
            assert!(
                *ratio >= 1.0 - 1e-9,
                "单元 {id} {end} 未屈服：|M|/My = {ratio}"
            );
        }
        // 柱顶给的是 1e12 容量，必须远未屈服
        if *end == "柱顶(j)" {
            assert!(*ratio < 1e-3, "柱顶不应出铰：|M|/My = {ratio}");
        }
    }
    // 对称性：左/右柱底、左/右梁端分别相等
    let get = |id: u32, end: &str| -> f64 {
        ratios
            .iter()
            .find(|(i, e, _, _)| *i == id && *e == end)
            .unwrap()
            .3
    };
    assert_rel(get(1, "柱底(i)"), get(2, "柱底(i)"), 1e-9, "左右柱底对称");
    assert_rel(get(3, "梁端(i)"), get(3, "梁端(j)"), 1e-9, "梁两端对称");
    println!(
        "结论：进入塑性的位置 = 梁两端（|M|/My = {:.4}/{:.4}）+ 两柱底（{:.4}/{:.4}）；\
         柱顶 |M|/My = {:.2e}/{:.2e}（未出铰）",
        get(3, "梁端(i)"),
        get(3, "梁端(j)"),
        get(1, "柱底(i)"),
        get(2, "柱底(i)"),
        get(1, "柱顶(j)"),
        get(2, "柱顶(j)"),
    );
}

// ======================================================================
// 验收 4：卸载 —— 残余位移 = 塑性转角 × 力臂
// ======================================================================

/// 手动增量 Newton（单元级）：悬臂柱顶力从 0→P_max→0。
///
/// `solve_static_nonlinear` 的载荷路径总是从 **u = 0** 单调加载到 λ=1，
/// 不能直接表达"卸载"（第二次调用会从零位移重新开始，等于强制把柱顶推回原位，
/// 会触发反向塑性）。这里用一个 20+20 步的小型增量 Newton 驱动单元的状态协议。
fn manual_load_unload(h: f64, my: f64, alpha: f64) -> (f64, f64, f64) {
    let p_max = 1.5 * my / h;
    let coords = vec![[0.0, 0.0, 0.0], [0.0, 0.0, h]];
    let dof: Vec<usize> = (0..12).collect();
    let el = Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
        .with_hinges(1e12, my, 1e12, 1e12)
        .with_hardening(alpha);
    let mut u = vec![0.0f64; 12];
    // 柱顶 6 个自由度（节点 2 = 全局 dof 6..11）
    let free = [6usize, 7, 8, 9, 10, 11];

    // 加载 20 步 → 卸载 20 步（包含 0）
    let mut path: Vec<f64> = (1..=20).map(|k| p_max * k as f64 / 20.0).collect();
    path.extend((0..20).rev().map(|k| p_max * k as f64 / 20.0));

    let mut theta_peak = 0.0;
    for &p in &path {
        let mut converged = false;
        for _ in 0..30 {
            let ctx = ElemCtx {
                coords: &coords,
                u: &u,
                dof_index: &dof,
            };
            el.set_trial(&ctx).unwrap();
            let (k, f) = el.tangent(&ctx).unwrap();
            let mut r = [0.0f64; 6];
            for (a, &i) in free.iter().enumerate() {
                r[a] = if i == 6 { p } else { 0.0 } - f[i];
            }
            let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if rn < 1e-8 {
                el.commit();
                converged = true;
                break;
            }
            let mut kff = vec![0.0f64; 36];
            for (a, &i) in free.iter().enumerate() {
                for (b, &j) in free.iter().enumerate() {
                    kff[a * 6 + b] = k[i * 12 + j];
                }
            }
            let mut du = r.to_vec();
            fem_core::linalg::solve_dense(&kff, 6, &mut du).unwrap();
            for (a, &i) in free.iter().enumerate() {
                u[i] += du[a];
            }
        }
        assert!(converged, "手动 Newton 在 P = {p} 处不收敛");
        if (p - p_max).abs() < 1e-12 {
            theta_peak = el.plastic_rotations()[0];
        }
    }
    let theta_res = el.plastic_rotations()[0];
    (u[6], theta_res, theta_peak)
}

#[test]
fn unloading_residual_equals_plastic_rotation_times_lever() {
    let my = 1.0e5;
    let alpha = 0.02;
    let (u_res, theta_res, theta_peak) = manual_load_unload(H_COL, my, alpha);

    // 手算峰值塑性转角
    let ke = cantilever_hinge_stiffness(H_COL);
    let theta_expected = (1.5 * my - my) / (alpha * ke);

    assert_rel(
        theta_peak,
        theta_expected,
        1e-6,
        "峰值塑性转角 = (1.5My−My)/(αK_e)",
    );
    assert_rel(theta_res, theta_peak, 1e-9, "卸载（M=0）应保持塑性转角不变");
    assert_rel(u_res, theta_res * H_COL, 1e-6, "残余位移 = θ_p × 力臂");

    let p_max = 1.5 * my / H_COL;
    println!(
        "卸载：P_max = {p_max:.6e} N，峰值 θ_p = {theta_peak:.9e} rad（手算 {theta_expected:.9e}），\n\
         卸载到 P=0 后 θ_p = {theta_res:.9e} rad，柱顶残余位移 = {u_res:.9e} m，\n\
         θ_p·H = {:.9e} m，相对误差 = {:.3e}",
        theta_res * H_COL,
        (u_res - theta_res * H_COL).abs() / (theta_res * H_COL)
    );
}

// ======================================================================
// 验收 5：Pushover 曲线 —— 屈服拐点 + 屈服后刚度 ≈ α·K_elastic
// ======================================================================

#[test]
fn pushover_curve_has_yield_knee_and_alpha_hardening() {
    let alpha = 0.02;
    // 用弹性弯矩标定容量（与验收 3 同一套）；保证 1% 左右出现完整机构
    let (m_col_base_el, _m_col_top_el, m_beam_el) = portal_elastic_moments(0.06);
    let my_col = 0.7 * m_col_base_el;
    let my_beam = 0.7 * m_beam_el;

    // 位移控制：两个柱顶同步推向 2% 层间位移角
    let drift_target = 0.02;
    let n_pts = 24usize;
    let mut pts: Vec<(f64, f64)> = Vec::new(); // (d, V)
    for k in 1..=n_pts {
        let d = drift_target * H_COL * k as f64 / n_pts as f64;
        let mut m = portal_plastic(my_beam, my_col);
        m.prescribe(3, 0, d).unwrap();
        m.prescribe(4, 0, d).unwrap();
        let r = solve_static_nonlinear(&m, &Loads::new(), &default_opts()).unwrap();
        // 基底剪力 = 地面经两个柱底作用在结构上的水平力之和的相反数
        let v = -(r.reactions[0] + r.reactions[6]);
        pts.push((d, v));
    }

    let k0 = pts[0].1 / pts[0].0;
    let n = pts.len();
    let k_post = (pts[n - 1].1 - pts[n - 2].1) / (pts[n - 1].0 - pts[n - 2].0);
    let ratio = k_post / k0;

    // 找到切线刚度首次跌破 10% K0 的位置（屈服拐点）
    let mut knee = None;
    for i in 1..n {
        let kt = (pts[i].1 - pts[i - 1].1) / (pts[i].0 - pts[i - 1].0);
        if kt < 0.1 * k0 {
            knee = Some((pts[i].0, kt));
            break;
        }
    }
    let (knee_d, knee_k) = knee.expect("Pushover 曲线没有出现明显的屈服拐点");

    println!("=== Pushover（单层单跨，位移控制到 2% 层间位移角）===");
    println!("  K0（初始弹性） = {k0:.6e} N/m");
    for (d, v) in pts.iter().step_by(4) {
        println!(
            "  δ = {:.4} m（{:.2}%），V = {:.6e} N",
            d,
            100.0 * d / H_COL,
            v
        );
    }
    println!(
        "  屈服拐点：δ ≈ {knee_d:.6e} m（{:.2}%），切线 = {knee_k:.6e} N/m（{:.1}% K0）",
        100.0 * knee_d / H_COL,
        100.0 * knee_k / k0
    );
    println!(
        "  屈服后切线 Kpost = {k_post:.6e} N/m，Kpost/K0 = {ratio:.6e} = {:.3}α（α = {alpha}）",
        ratio / alpha
    );

    // 拐点判据：切线刚度至少下降 10 倍
    assert!(
        knee_k < 0.1 * k0,
        "屈服拐点不明显：切线 {knee_k:.3e} vs K0 {k0:.3e}"
    );
    // 屈服后刚度应为正，且与 α 同量级（±50%）。任务书的 "≈ α 倍弹性刚度"
    // 在单元级由串联柔度给出 α/(1+α)；框架机构的加权结果实测 ≈ 0.88α。
    assert!(k_post > 0.0, "屈服后切线必须为正（有硬化）");
    assert!(
        ratio > 0.5 * alpha && ratio < 1.5 * alpha,
        "屈服后刚度比 {ratio:.4e} 不在 α 的 ±50% 范围内（α = {alpha}）"
    );
}

// ======================================================================
// 验收 6：Newton 收敛阶（残差 log-log 斜率 / 超线性）
// ======================================================================

#[test]
fn newton_residual_history_is_superlinear() {
    // 让 4 个铰的容量错开（梁左 0.5、梁右 0.6、柱左 0.7、柱右 0.8 × 弹性弯矩），
    // 一次较大的力载荷步会依次激活多个铰 ⇒ 多步 Newton 残差历史。
    let (m_col_base_el, _m_col_top_el, m_beam_el) = portal_elastic_moments(0.06);

    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(1, [1, 3], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, 0.7 * m_col_base_el, 1e12, 1e12)
            .with_hardening(0.02),
    ))
    .unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(2, [2, 4], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, 0.8 * m_col_base_el, 1e12, 1e12)
            .with_hardening(0.02),
    ))
    .unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(3, [3, 4], E, NU, A, IY, IZ, JJ)
            .with_hinges(0.5 * m_beam_el, 1e12, 0.6 * m_beam_el, 1e12)
            .with_hardening(0.02),
    ))
    .unwrap();
    fix_portal(&mut m);

    let mut loads = Loads::new();
    loads.insert((3, 0), 3.0e5);
    let mut opts = default_opts();
    opts.load_steps = 3;
    let r = solve_static_nonlinear(&m, &loads, &opts).unwrap();

    // 找迭代次数最多的那个载荷步
    let hist = r
        .residual_history
        .iter()
        .max_by_key(|h| h.len())
        .expect("没有残差历史");
    println!("Newton 残差历史（迭代最多的载荷步）：{hist:?}");
    assert!(hist.len() >= 3, "需要一个至少 3 次迭代的步才能估计阶数");

    // 用前 3 个残差估计阶数 p：r_{k+1} ≈ r_k^p ⇒ p = ln(r2/r1)/ln(r1/r0)
    let (r0, r1, r2) = (hist[0], hist[1], hist[2]);
    assert!(r0 > 0.0 && r1 > 0.0 && r2 > 0.0);
    let p = (r2 / r1).ln() / (r1 / r0).ln();
    println!("  r0 = {r0:.6e}, r1 = {r1:.6e}, r2 = {r2:.6e}；估计阶数 p = {p:.3}（≈2 为二次收敛）");
    assert!(
        p > 1.5,
        "Newton 收敛阶 p = {p:.3} 未达到超线性（>1.5）；\
         一致切线可能不对（与数值差分的核对见单元测试）"
    );
    assert!(
        *hist.last().unwrap() < 1e-8,
        "最终相对残差应低于 1e-8：{:?}",
        hist.last()
    );
}
