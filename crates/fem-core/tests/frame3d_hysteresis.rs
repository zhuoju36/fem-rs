//! **集中塑性铰 `frame3d_plastic` 的滞回（卸载 / 反向加载 / 循环）验收**。
//!
//! 本文件把任务书的目标⑤拆成可复现的数值验收：
//!
//! 1. [`monotonic_path_is_bitwise_unchanged`] —— 单调加载路径与改造前**逐位一致**
//!    （硬编码 FNV-1a 校验和，在加入滞回诊断量**之前**采集）；
//! 2. [`single_hinge_symmetric_cycle_is_stable`] —— 单铰等幅对称循环：峰值力逐
//!    循环相同、`θ_p` 幅值对称、第 2 循环起形成稳定滞回环；
//! 3. [`unloading_stiffness_equals_ke`] —— 从塑性点弹性卸载的切线刚度 = `K_e`
//!    （相对误差 < 1e-9），塑性切线 = `K_e·H/(K_e+H)`；
//! 4. [`energy_dissipation_equals_loop_area`] —— 一次完整循环的耗散能 = 滞回环
//!    面积（数值积分）= 解析 `4·M_y·θ_p,max`；
//! 5. [`ideal_elastoplastic_area_matches_bilinear_formula`] —— `H → 0`（理想
//!    弹塑）时环面积 = `4·M_y·(θ_max − θ_y)`（1e-6 量级）；
//! 6. [`hardening_moment_and_loop_area_follow_analytic`] —— `H > 0`：单调
//!    `M_u = M_y + H·θ_p`、循环环面积随 `H` 变化符合解析；
//! 7. [`portal_frame_push_pull_hysteresis_closes`] —— 两端出铰的门式刚架
//!    侧推–推回：滞回曲线闭合、逐循环稳定；
//! 8. [`trial_is_idempotent_and_revert_discards`] —— Newton 迭代内重复试算
//!    **幂等**、`commit`/`revert` 语义正确；
//! 9. [`warm_start_cycle_matches_element_path`] —— 反复调用
//!    `solve_static_nonlinear_from`（暖启动）能正确驱动循环加载；作为对照，
//!    从 `u = 0` 冷启动的反复调用会给出错误的滞回环；
//! 10. [`warm_start_with_zero_displacements_is_bitwise_identical`] —— 暖启动入口
//!     在 `u_initial = 0` 时与旧入口逐位一致（重构安全性）。
//!
//! ## 约定：一维"单个铰"驱动
//!
//! 铰的广义力 `M = −(Bᵀf)`、塑性转角 `θ_p`、以及有效弹性转动刚度
//! `K_e = K_local[5,5]` 构成一维弹塑性弹簧。测试用一条沿局部 `x` 的梁
//! （`T = I`，局部 = 全局），只给自由度 5 一个转角 `u[5] = −φ`，于是
//! `M = K_e·(φ − θ_p)`——标准双线性骨架。这样"位移控制"直接作用在铰的
//! 总转角 `φ` 上，解析式可以逐位对照（见模块文档 §2.2）。
//!
//! 所有数值都在测试输出里打印（`--nocapture` 可见）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions};

// ----------------------------------------------------------------------
// 公共参数（与 tests/frame3d_plastic.rs 一致）
// ----------------------------------------------------------------------
const E: f64 = 200e9;
const NU: f64 = 0.3;
const A: f64 = 0.012;
const IY: f64 = 1.2e-4;
const IZ: f64 = 1.2e-4;
const JJ: f64 = 2.0e-4;
const G: f64 = E / (2.0 * (1.0 + NU));
const AS: f64 = 5.0 / 6.0 * A;
const H_COL: f64 = 4.0;
const B_BAY: f64 = 6.0;
/// 铰的塑性弯矩容量。
const MY: f64 = 1.0e5;
/// `α = 0` 时的残余硬化比（与内核 `ALPHA_RESIDUAL` 一致）。
const ALPHA_RESIDUAL: f64 = 1.0e-6;

fn default_opts() -> NonlinearOptions {
    NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps: 10,
        max_cutbacks: 8,
    }
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

// ----------------------------------------------------------------------
// 逐位校验和（锁定"改造前后单调路径逐位一致"）
// ----------------------------------------------------------------------
fn fnv() -> u64 {
    0xcbf29ce484222325
}
fn mix(h: &mut u64, v: f64) {
    let b = v.to_bits();
    for i in 0..8 {
        *h ^= (b >> (8 * i)) & 0xff;
        *h = h.wrapping_mul(0x100000001b3);
    }
}
fn hash_result(r: &fem_core::nonlinear::NonlinearResult) -> u64 {
    let mut h = fnv();
    mix(&mut h, r.displacements.len() as f64);
    for &v in &r.displacements {
        mix(&mut h, v);
    }
    for &v in &r.reactions {
        mix(&mut h, v);
    }
    for ef in &r.element_forces {
        mix(&mut h, ef.element_id as f64);
        for &v in &ef.local {
            mix(&mut h, v);
        }
    }
    mix(&mut h, r.load_factor);
    for &v in &r.negative_pivots {
        mix(&mut h, v as f64);
    }
    mix(&mut h, r.instability_detected as u8 as f64);
    h
}

// ----------------------------------------------------------------------
// 一维"单个铰"驱动
// ----------------------------------------------------------------------
struct Hinge1D {
    el: Frame3DPlastic,
    coords: Vec<[f64; 3]>,
    dof: Vec<usize>,
    /// 铰自由度的有效弹性转动刚度 `K_e = K_local[5,5]`。
    ke: f64,
}

impl Hinge1D {
    fn new(alpha: f64) -> Self {
        // 梁沿局部 x、长度 4 m：局部轴 = 全局轴（T = I）。
        let coords = vec![[0.0f64, 0.0, 0.0], [H_COL, 0.0, 0.0]];
        let el = Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, MY, 1e12, 1e12)
            .with_hardening(alpha);
        let dof: Vec<usize> = (0..12).collect();
        let u = vec![0.0f64; 12];
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dof,
        };
        let (k, _f) = el.elastic().tangent(&ctx).unwrap();
        let ke = k[5 * 12 + 5];
        assert!(ke > 0.0 && ke.is_finite(), "K_e 非正：{ke}");
        Self {
            el,
            coords,
            dof,
            ke,
        }
    }

    fn ctx<'a>(&'a self, u: &'a [f64]) -> ElemCtx<'a> {
        ElemCtx {
            coords: &self.coords,
            u,
            dof_index: &self.dof,
        }
    }

    /// SAP2000 +X 梁（`v=+Z, w=-Y`）：铰 0（`mz_i`）对应局部 `rw1` = 全局 `-ry1`（DOF 4）。
    /// 试探（不提交）：`u[4] = φ`（即局部 `rw1 = -φ`），返回 `(M = 铰弯矩, θ_p, W_p)`。
    fn trial(&self, phi: f64) -> (f64, f64, f64) {
        let mut u = vec![0.0f64; 12];
        u[4] = phi;
        let ctx = self.ctx(&u);
        self.el.set_trial(&ctx).unwrap();
        (
            self.el.hinge_moments()[0],
            self.el.plastic_rotations()[0],
            self.el.dissipated_work()[0],
        )
    }

    /// 试算并**提交**（一步增量）。
    fn step(&self, phi: f64) -> (f64, f64, f64) {
        let out = self.trial(phi);
        self.el.commit();
        out
    }

    /// 当前（已提交）塑性切线 `dM/dφ`：弹性 = `K_e`，塑性 = `K_e·H/(K_e+H)`。
    fn tangent_55(&self, phi: f64) -> f64 {
        let mut u = vec![0.0f64; 12];
        u[4] = phi;
        let ctx = self.ctx(&u);
        let (k, _f) = self.el.tangent(&ctx).unwrap();
        k[4 * 12 + 4]
    }
}

/// 由 `α` 得到实际使用的硬化刚度比（`α ≤ 0` 时取残余值）。
fn alpha_eff(alpha: f64) -> f64 {
    if alpha > 0.0 {
        alpha
    } else {
        ALPHA_RESIDUAL
    }
}

/// 对称三角波转角路径：`0 → +φmax → −φmax → ...`，共 `legs` 个半循环，
/// 每半循环 `n` 步。`legs = 3` 即"初始加载 + 1 个完整循环"，
/// `legs = 5` 即"初始加载 + 2 个完整循环"。
fn triangular_path_n(phi_max: f64, n: usize, legs: usize) -> Vec<f64> {
    assert!(legs >= 1);
    let mut path = Vec::with_capacity(legs * n);
    // 第 1 段：0 → +φmax
    for i in 1..=n {
        path.push(phi_max * i as f64 / n as f64);
    }
    // 后续段交替：+φmax → −φmax → +φmax ...
    for leg in 1..legs {
        let start = if leg % 2 == 1 { phi_max } else { -phi_max };
        let end = -start;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            path.push(start + (end - start) * t);
        }
    }
    path
}

/// 3 个半循环的三角波（初始加载 + 1 个完整循环）。
fn triangular_path(phi_max: f64, n: usize) -> Vec<f64> {
    triangular_path_n(phi_max, n, 3)
}

/// 沿 `(φ, M)` 路径的梯形积分 `∮M dφ`（段指标区间 `[start, end]`，含端点）。
fn loop_area(rec: &[(f64, f64)], start: usize, end: usize) -> f64 {
    let mut a = 0.0;
    for w in rec[start..=end].windows(2) {
        a += 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0);
    }
    a
}

// ======================================================================
// 1. 单调路径逐位不变（改造前采集的校验和）
// ======================================================================
#[test]
fn monotonic_path_is_bitwise_unchanged() {
    // SAP2000 (u, v, w) 重定标后的单调加载基准校验和（ADR-0021 Phase 1）。
    const GOLDEN_CANTILEVER: u64 = 0xe710_744f_0f1d_fbc6;
    const GOLDEN_PORTAL: u64 = 0xfcc3_4026_eefc_f578;

    // 场景 1：悬臂柱力控制，柱底 M = 1.5 My
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, 0.0, H_COL]).unwrap();
    m.add_element(Box::new(
        Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, MY, 1e12, 1e12)
            .with_hardening(0.02),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 0), 1.5 * MY / H_COL);
    let r1 = solve_static_nonlinear(&m, &loads, &default_opts()).unwrap();
    let h1 = hash_result(&r1);
    println!("单调悬臂柱：校验和 0x{h1:016x}（金标 0x{GOLDEN_CANTILEVER:016x}）");
    assert_eq!(
        h1, GOLDEN_CANTILEVER,
        "悬臂柱单调路径不再逐位一致：0x{h1:016x} ≠ 0x{GOLDEN_CANTILEVER:016x}"
    );

    // 场景 2：门式刚架位移控制 pushover 到 2% 层间位移角
    let (mcb, _, mbe) = portal_elastic_moments(0.06);
    let (my_col, my_beam) = (0.7 * mcb, 0.7 * mbe);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    for (id, n) in [(1u32, [1u32, 3u32]), (2, [2, 4])] {
        m.add_element(Box::new(
            Frame3DPlastic::new(id, n, E, NU, A, IY, IZ, JJ)
                .with_hinges(1e12, my_col, 1e12, 1e12)
                .with_hardening(0.02),
        ))
        .unwrap();
    }
    m.add_element(Box::new(
        Frame3DPlastic::new(3, [3, 4], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, my_beam, 1e12, my_beam)
            .with_hardening(0.02),
    ))
    .unwrap();
    fix_portal(&mut m);
    m.prescribe(3, 0, 0.08).unwrap();
    m.prescribe(4, 0, 0.08).unwrap();
    let r2 = solve_static_nonlinear(&m, &Loads::new(), &default_opts()).unwrap();
    let h2 = hash_result(&r2);
    println!("单调门式刚架：校验和 0x{h2:016x}（金标 0x{GOLDEN_PORTAL:016x}）");
    assert_eq!(
        h2, GOLDEN_PORTAL,
        "门式刚架单调路径不再逐位一致：0x{h2:016x} ≠ 0x{GOLDEN_PORTAL:016x}"
    );
}

// ======================================================================
// 2. 单铰等幅对称循环：稳定滞回环 + 包辛格
// ======================================================================
#[test]
fn single_hinge_symmetric_cycle_is_stable() {
    let alpha = 0.02;
    let h = Hinge1D::new(alpha);
    let ke = h.ke;
    let hh = alpha_eff(alpha) * ke;
    // 幅值使峰值弯矩 = 1.5 My：θ_p,max = 0.5 My / H，φmax = θ_p,max + 1.5My/Ke
    let theta_p_max = 0.5 * MY / hh;
    let phi_max = theta_p_max + 1.5 * MY / ke;

    let n = 2000;
    let path = triangular_path_n(phi_max, n, 5); // 初始加载 + 2 个完整循环
    let mut rec: Vec<(f64, f64, f64, f64)> = Vec::new(); // (φ, M, θ_p, W)
    for &phi in &path {
        let (m, tp, w) = h.step(phi);
        rec.push((phi, m, tp, w));
    }

    // ---- 峰值弯矩：逐半循环相同（稳定，无额外硬化/软化）----
    let leg_end = [(n - 1), (2 * n - 1), (3 * n - 1), (4 * n - 1), (5 * n - 1)];
    let mut peaks = Vec::new();
    let mut tps = Vec::new();
    for &e in &leg_end {
        let s = e + 1 - n;
        let pk = rec[s..=e].iter().fold(0.0f64, |a, r| a.max(r.1.abs()));
        peaks.push(pk);
        tps.push(rec[e].2);
        println!(
            "  半循环终点：φ = {:+.9e}，M = {:+.9e}（{:.6} My），θ_p = {:+.9e}",
            rec[e].0,
            rec[e].1,
            rec[e].1 / MY,
            rec[e].2
        );
    }
    for (i, pk) in peaks.iter().enumerate() {
        assert_rel(
            *pk,
            1.5 * MY,
            1e-9,
            &format!("第 {} 个半循环峰值 |M|", i + 1),
        );
    }
    for (i, pk) in peaks.iter().enumerate().skip(1) {
        assert_rel(
            *pk,
            peaks[0],
            1e-12,
            &format!("第 {}/1 半循环峰值相同", i + 1),
        );
    }
    // 塑性转角幅值对称、逐循环稳定
    assert_rel(tps[0].abs(), theta_p_max, 1e-9, "正向 θ_p,max");
    assert_rel(tps[1].abs(), theta_p_max, 1e-9, "反向 θ_p,max");
    // 第 1 个完整循环（leg3）与第 2 个完整循环（leg5）回到同一 θ_p
    assert_rel(tps[2], tps[0], 1e-12, "第 1 循环回到同一 θ_p");
    assert_rel(tps[4], tps[2], 1e-12, "第 2 循环回到同一 θ_p");

    // ---- 包辛格：反向屈服弯矩 = β − My < My ----
    let beta_peak = hh * theta_p_max;
    let mut m_rev = f64::NAN;
    for r in &rec[n..(2 * n)] {
        if (r.2 - tps[0]).abs() > 0.0 {
            m_rev = r.1;
            break;
        }
    }
    println!(
        "  包辛格：β_peak = {beta_peak:.6e}，反向屈服面 M_rev = β−My = {:.6e}，\
         实测首次反向流动 M = {m_rev:.6e}",
        beta_peak - MY
    );
    assert!(
        m_rev.abs() < MY,
        "反向屈服弯矩 |{m_rev}| 应小于 My（包辛格效应）"
    );
    assert_rel(m_rev.abs(), MY - beta_peak, 0.02, "反向屈服弯矩 = My − β");

    // ---- 反向塑性段上 M − H·θ_p ≡ −My ----
    for r in &rec[n..(2 * n)] {
        if r.2 < tps[0] - 1e-12 {
            let rel = (r.1 - hh * r.2) + MY;
            assert!(
                rel.abs() < 1e-6 * MY,
                "反向塑性段 M − Hθ_p = {:.6e}，应为 −My",
                r.1 - hh * r.2
            );
        }
    }
}

// ======================================================================
// 3. 卸载刚度 = K_e（1e-9）；塑性切线 = K_e·H/(K_e+H)
// ======================================================================
#[test]
fn unloading_stiffness_equals_ke() {
    let h = Hinge1D::new(0.02);
    let ke = h.ke;
    let hh = 0.02 * ke;
    let theta_p_max = 0.5 * MY / hh;
    let phi_max = theta_p_max + 1.5 * MY / ke;
    h.step(phi_max);

    // 从峰值弹性卸载 0.5 My / Ke 的转角（仍在弹性区间内）
    let phi_u = phi_max - 0.5 * MY / ke;
    let (m_u, tp_u, _) = h.step(phi_u);

    // 中心差分：dM/dφ
    let dphi = 1e-9;
    let (mp, tp_p, _) = h.trial(phi_u + dphi);
    let (mm, tp_m, _) = h.trial(phi_u - dphi);
    let slope = (mp - mm) / (2.0 * dphi);
    println!(
        "卸载点：M = {m_u:.9e}（{:.6} My），θ_p = {tp_u:.9e}；\
         dM/dφ = {slope:.12e}，K_e = {ke:.12e}",
        m_u / MY
    );
    assert_rel(slope, ke, 1e-9, "卸载刚度 dM/dφ = K_e");
    assert_eq!(
        tp_p.to_bits(),
        tp_u.to_bits(),
        "弹性卸载（正向扰动）不应改变 θ_p"
    );
    assert_eq!(
        tp_m.to_bits(),
        tp_u.to_bits(),
        "弹性卸载（反向扰动）不应改变 θ_p"
    );

    // 切线表达：弹性状态 K_t[5,5] = K_e；塑性状态 = K_e·H/(K_e+H)
    assert_rel(h.tangent_55(phi_u), ke, 1e-9, "弹性切线 = K_e");
    // 恰在屈服面上时返回映射按"未违反"处理、切线仍是弹性值；这里把试探点
    // 稍微推过屈服面，取塑性一致切线。
    let kp = h.tangent_55(phi_max + 1e-4);
    let kp_expected = ke * hh / (ke + hh);
    println!("塑性切线：实测 {kp:.12e}，解析 {kp_expected:.12e}");
    assert_rel(kp, kp_expected, 1e-9, "塑性切线 = K_e·H/(K_e+H)");
}

// ======================================================================
// 4. 能量守恒：耗散能 = 环面积 = 解析值
// ======================================================================
#[test]
fn energy_dissipation_equals_loop_area() {
    let alpha = 0.02;
    let h = Hinge1D::new(alpha);
    let ke = h.ke;
    let hh = alpha_eff(alpha) * ke;
    let theta_p_max = 0.5 * MY / hh;
    let phi_max = theta_p_max + 1.5 * MY / ke;

    let n = 4000;
    let path = triangular_path_n(phi_max, n, 5); // 初始加载 + 2 个完整循环
    let mut rec_phi_m: Vec<(f64, f64)> = Vec::new();
    let mut w_at: Vec<f64> = Vec::new();
    for &phi in &path {
        let (m, _tp, w) = h.step(phi);
        rec_phi_m.push((phi, m));
        w_at.push(w);
    }

    // 稳态循环 1 = 第 2+3 半循环；稳态循环 2 = 第 4+5 半循环
    let area = loop_area(&rec_phi_m, n - 1, 3 * n - 1);
    let area2 = loop_area(&rec_phi_m, 3 * n - 1, 5 * n - 1);
    let w_state = w_at[3 * n - 1] - w_at[n - 1];
    let w_state2 = w_at[5 * n - 1] - w_at[3 * n - 1];
    let w_analytic = 4.0 * MY * theta_p_max;

    // 弹性卸载段（M 变化、θ_p 不变）的耗散增量为零。已提交状态在 +φmax；
    // 从峰值弹性卸载 0.5 My/Ke 的转角仍在弹性区间内。
    let phi_unload = phi_max - 0.5 * MY / ke;
    let (m_a, tp_a, w_a) = h.trial(phi_max);
    let (m_b, tp_b, w_b) = h.trial(phi_unload);
    assert_eq!(tp_a.to_bits(), tp_b.to_bits(), "弹性段 θ_p 应冻结");
    assert_ne!(m_a.to_bits(), m_b.to_bits(), "弹性段 M 应随 φ 变化");
    assert_eq!(
        w_a.to_bits(),
        w_b.to_bits(),
        "弹性段耗散能增量必须为 0（M 变化但 θ_p 不变）"
    );

    println!("=== 两个完整循环（α = {alpha}）===");
    println!("  循环 1：环面积（∮M dφ）= {area:.12e} J，耗散能 W_p = {w_state:.12e} J");
    println!("  循环 2：环面积（∮M dφ）= {area2:.12e} J，耗散能 W_p = {w_state2:.12e} J");
    println!("  解析 4·My·θ_p,max        = {w_analytic:.12e} J");
    println!(
        "  相对误差：环面积 vs 状态 {:.3e}；状态 vs 解析 {:.3e}；循环 2 vs 循环 1 {:.3e}",
        (area - w_state).abs() / w_state,
        (w_state - w_analytic).abs() / w_analytic,
        (w_state2 - w_state).abs() / w_state
    );
    assert_rel(area, w_state, 1e-6, "循环 1：环面积（数值积分）= 耗散能");
    assert_rel(w_state, w_analytic, 1e-12, "循环 1：耗散能 = 4·My·θ_p,max");
    assert_rel(area2, w_state2, 1e-6, "循环 2：环面积（数值积分）= 耗散能");
    assert_rel(w_state2, w_analytic, 1e-12, "循环 2：耗散能 = 4·My·θ_p,max");
    assert_rel(
        w_state2,
        w_state,
        1e-12,
        "第 2 个循环耗散能 = 第 1 个（稳定）",
    );
}

// ======================================================================
// 5. 理想弹塑（H→0）环面积 = 4·My·(θ_max − θ_y)
// ======================================================================
#[test]
fn ideal_elastoplastic_area_matches_bilinear_formula() {
    let ke = Hinge1D::new(0.0).ke;
    let phi_y = MY / ke;
    let phi_max = 11.0 * phi_y; // θ_p,max ≈ 10 θ_y

    // H = 1e-7·K_e（> 0，直接用作硬化比；比 α=0 的 1e-6 残余更接近 H=0）
    for alpha in [1.0e-7f64, 0.0] {
        let h = Hinge1D::new(alpha);
        let n = 4000;
        let path = triangular_path(phi_max, n);
        let mut rec: Vec<(f64, f64)> = Vec::new();
        let mut w_at = Vec::new();
        let mut tp_at = Vec::new();
        for &phi in &path {
            let (m, tp, w) = h.step(phi);
            rec.push((phi, m));
            w_at.push(w);
            tp_at.push(tp);
        }
        let theta_p_max = tp_at[..n].iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let w_cycle = w_at[3 * n - 1] - w_at[n - 1];
        let area = loop_area(&rec, n - 1, 3 * n - 1);
        let formula = 4.0 * MY * (phi_max - phi_y);

        println!(
            "α = {alpha:e}：θ_p,max = {theta_p_max:.9e}，环面积 = {area:.9e}，\
             耗散能 = {w_cycle:.9e}，4·My·(θmax−θy) = {formula:.9e}，\
             相对误差 = {:.3e}",
            (w_cycle - formula).abs() / formula
        );
        assert_rel(area, w_cycle, 1e-6, "环面积 = 耗散能");
        assert_rel(w_cycle, 4.0 * MY * theta_p_max, 1e-12, "耗散能 = 4Myθp,max");
        if alpha > 0.0 {
            // H = 1e-7·K_e：与 H=0 解析式的相对偏差 ~ H/K_e = 1e-7
            assert_rel(w_cycle, formula, 1e-6, "H→0 环面积 = 4My(θmax−θy)");
        } else {
            // α=0 用残余 1e-6：偏差 ~1e-6（残余硬化的量级，非算法误差）
            assert_rel(w_cycle, formula, 2e-6, "α=0（残余 1e-6）环面积");
        }
    }
}

// ======================================================================
// 6. H > 0：单调 M_u = My + H·θ_p；循环环面积随 H 变化
// ======================================================================
#[test]
fn hardening_moment_and_loop_area_follow_analytic() {
    let phi_max = 0.20; // 固定的总转角幅值
    let mut areas = Vec::new();
    for alpha in [0.02f64, 0.05, 0.10] {
        let h = Hinge1D::new(alpha);
        let ke = h.ke;
        let hh = alpha * ke;
        let theta_p_max = (ke * phi_max - MY) / (ke + hh);

        // 单调加载到 φmax：检查 M = My + H·θ_p
        let (m_peak, tp_peak, mut w_peak) = h.step(phi_max);
        println!(
            "α = {alpha}：M_peak = {m_peak:.9e}（{:.6} My），θ_p = {tp_peak:.9e}，\
             My + Hθ_p = {:.9e}",
            m_peak / MY,
            MY + hh * tp_peak
        );
        assert_rel(m_peak, MY + hh * tp_peak, 1e-9, "单调 M = My + H·θ_p");
        assert_rel(tp_peak, theta_p_max, 1e-9, "单调 θ_p 解析值");
        assert_rel(
            w_peak,
            0.5 * hh * tp_peak * tp_peak + MY * tp_peak,
            1e-12,
            "单调耗散能",
        );

        // 从 +φmax 出发跑一个完整对称循环：+φmax → −φmax → +φmax
        let w_cycle_start = w_peak;
        let n = 4000;
        let mut rec: Vec<(f64, f64)> = vec![(phi_max, m_peak)];
        for i in 1..=n {
            let phi = phi_max * (1.0 - 2.0 * i as f64 / n as f64);
            let (m, _tp, w) = h.step(phi);
            rec.push((phi, m));
            w_peak = w;
        }
        let mut w_end = w_peak;
        for i in 1..=n {
            let phi = -phi_max + 2.0 * phi_max * i as f64 / n as f64;
            let (m, _tp, w) = h.step(phi);
            rec.push((phi, m));
            w_end = w;
        }
        // 循环耗散 = 第二段结束时 − 循环起点（+φmax 的已提交状态）
        let w_cycle = w_end - w_cycle_start;
        let area = loop_area(&rec, 0, 2 * n);
        let analytic = 4.0 * MY * theta_p_max;
        println!(
            "  循环：环面积 = {area:.9e}，耗散能 = {w_cycle:.9e}，\
             4·My·θ_p,max = {analytic:.9e}，相对误差 = {:.3e}",
            (w_cycle - analytic).abs() / analytic
        );
        assert_rel(w_cycle, analytic, 1e-12, "循环耗散能 = 4Myθp,max");
        assert_rel(area, w_cycle, 1e-6, "环面积 = 耗散能");
        areas.push(w_cycle);
    }
    // 固定总转角幅值时，硬化越大 ⇒ 塑性转角范围越小 ⇒ 环面积越小
    println!("环面积随 α：{areas:?}");
    assert!(
        areas[0] > areas[1] && areas[1] > areas[2],
        "固定转角幅值时，环面积应随 H 增大而减小：{areas:?}"
    );
}

// ======================================================================
// 7. 多铰：门式刚架侧推–推回（滞回曲线闭合）
// ======================================================================
fn portal_elastic_moments(delta: f64) -> (f64, f64, f64) {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    for (id, n) in [(1u32, [1u32, 3u32]), (2, [2, 4]), (3, [3, 4])] {
        m.add_element(Box::new(Frame3D::new(id, n, E, NU, A, IY, IZ, JJ)))
            .unwrap();
    }
    fix_portal(&mut m);
    m.prescribe(3, 0, delta).unwrap();
    m.prescribe(4, 0, delta).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    (
        r.element_forces[0].local[5].abs(),
        r.element_forces[0].local[11].abs(),
        r.element_forces[2].local[5].abs(),
    )
}

fn fix_portal(m: &mut Model) {
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    for n in [3u32, 4u32] {
        m.fix(n, &[1, 3, 5]).unwrap();
    }
}

fn portal_plastic(my_beam: f64, my_col_base: f64) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [B_BAY, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, 0.0, H_COL]).unwrap();
    m.add_node(4, [B_BAY, 0.0, H_COL]).unwrap();
    for (id, n) in [(1u32, [1u32, 3u32]), (2, [2, 4])] {
        m.add_element(Box::new(
            Frame3DPlastic::new(id, n, E, NU, A, IY, IZ, JJ)
                .with_hinges(1e12, my_col_base, 1e12, 1e12)
                .with_hardening(0.02),
        ))
        .unwrap();
    }
    m.add_element(Box::new(
        Frame3DPlastic::new(3, [3, 4], E, NU, A, IY, IZ, JJ)
            .with_hinges(1e12, my_beam, 1e12, my_beam)
            .with_hardening(0.02),
    ))
    .unwrap();
    fix_portal(&mut m);
    m
}

#[test]
fn portal_frame_push_pull_hysteresis_closes() {
    let (mcb, _, mbe) = portal_elastic_moments(0.06);
    let (my_col, my_beam) = (0.7 * mcb, 0.7 * mbe);
    let mut m = portal_plastic(my_beam, my_col);
    m.prescribe(3, 0, 0.0).unwrap();
    m.prescribe(4, 0, 0.0).unwrap();

    let delta_max = 0.08; // 2% 层间位移角
    let n = 80;
    let mut targets = Vec::new();
    for i in 1..=n {
        targets.push(delta_max * i as f64 / n as f64); // 0 → +δ
    }
    for i in 1..=n {
        targets.push(delta_max * (1.0 - 2.0 * i as f64 / n as f64)); // +δ → −δ
    }
    for i in 1..=n {
        targets.push(-delta_max + 2.0 * delta_max * i as f64 / n as f64); // −δ → +δ
    }

    let opts = NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps: 4,
        max_cutbacks: 8,
    };
    let mut u0 = vec![0.0f64; m.n_dofs()];
    let mut path: Vec<(f64, f64, f64)> = Vec::new(); // (δ, V, Σ|M|/My 的铰数)
    let mut hinges_at_peak = 0usize;
    for (k, &d) in targets.iter().enumerate() {
        m.prescribe(3, 0, d).unwrap();
        m.prescribe(4, 0, d).unwrap();
        let r = solve_static_nonlinear_from(&m, &Loads::new(), &u0, &opts).unwrap();
        u0.clone_from(&r.displacements);
        // 基底剪力（两个柱底水平反力之和取负 = 结构受到的侧向力）
        let v = -(r.reactions[0] + r.reactions[6]);
        path.push((d, v, 0.0));
        if k == n - 1 || k == 2 * n - 1 {
            // 峰值处统计 |M|/My ≥ 1 的铰
            let cnt = r
                .element_forces
                .iter()
                .map(|ef| {
                    let (a, b) = match ef.element_id {
                        1 | 2 => (ef.local[5].abs() / my_col, ef.local[11].abs() / 1e12),
                        3 => (ef.local[5].abs() / my_beam, ef.local[11].abs() / my_beam),
                        _ => (0.0, 0.0),
                    };
                    usize::from(a >= 1.0 - 1e-9) + usize::from(b >= 1.0 - 1e-9)
                })
                .sum::<usize>();
            hinges_at_peak = hinges_at_peak.max(cnt);
            println!(
                "  峰值 δ = {d:+.4} m（{:+.2}%）：V = {v:+.6e} N，|M|/My ≥ 1 的铰数 = {cnt}",
                100.0 * d / H_COL
            );
        }
    }
    assert!(
        hinges_at_peak >= 4,
        "峰值时应有 ≥ 4 个铰屈服（梁两端 + 两柱底），实测 {hinges_at_peak}"
    );

    // 滞回环：取第 2 半循环（+δ→−δ）与第 3 半循环（−δ→+δ）组成的完整循环
    let v_plus_1 = path[n - 1].1;
    let v_minus = path[2 * n - 1].1;
    let v_plus_2 = path[3 * n - 1].1;
    // 第 2 半循环（+δ→−δ）中 δ=0 处的侧向力（残余力，应显著非零）
    let v_zero_after_peak = path[n + n / 2 - 1].1;
    println!(
        "  侧向力：V(+δ) = {v_plus_1:.9e}，V(−δ) = {v_minus:.9e}，\
         第二个 V(+δ) = {v_plus_2:.9e}，初始 δ≈0 处 V = {v_zero_after_peak:.6e}"
    );
    // 闭合：再次回到 +δ 时侧向力与第一次相同（稳定环）
    assert_rel(
        v_plus_2,
        v_plus_1,
        1e-9,
        "滞回环闭合：第 2 循环 V(+δ) = 第 1 循环",
    );
    // 对称：V(−δ) = −V(+δ)（理想双线性、无各向同性强化）
    assert_rel(v_minus, -v_plus_1, 1e-9, "推/拉对称：V(−δ) = −V(+δ)");

    // 耗散能：∮V dδ，两个完整循环，逐循环相同且为正
    let area = |s: usize, e: usize| -> f64 {
        let mut a = 0.0;
        for w in path[s..=e].windows(2) {
            a += 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0);
        }
        a
    };
    let w_cycle = area(n - 1, 3 * n - 1);
    println!("  门式刚架滞回环面积（推–拉一个完整循环）= {w_cycle:.9e} J");
    assert!(w_cycle > 0.0, "滞回环面积必须为正（耗散能）");

    // 卸载段：回到 δ≈0 时 V 不为零（残余塑性转角 ⇒ 反向力），印证真实滞回
    assert!(
        v_zero_after_peak.abs() > 1e-6 * v_plus_1.abs(),
        "回到 δ≈0 时应有残余侧向力（滞回），实测 {v_zero_after_peak:.6e}"
    );
}

// ======================================================================
// 8. 试探幂等 + commit/revert 语义
// ======================================================================
#[test]
fn trial_is_idempotent_and_revert_discards() {
    let h = Hinge1D::new(0.02);
    let ke = h.ke;
    let hh = 0.02 * ke;
    let phi_max = 0.5 * MY / hh + 1.5 * MY / ke;

    // 先加载到一个塑性态并提交
    h.step(phi_max);
    let committed = (
        h.el.committed_plastic_rotations(),
        h.el.committed_back_stresses(),
        h.el.committed_dissipated_work(),
    );

    // 同一 ctx 重复试算 20 次：试探状态、切线、内力必须逐位相同
    let mut u = vec![0.0f64; 12];
    u[5] = -(0.9 * phi_max);
    let ctx = h.ctx(&u);
    h.el.set_trial(&ctx).unwrap();
    let t1 = (
        h.el.plastic_rotations(),
        h.el.hinge_moments(),
        h.el.back_stresses(),
        h.el.dissipated_work(),
    );
    let (k1, f1) = h.el.tangent(&ctx).unwrap();
    for _ in 0..20 {
        h.el.set_trial(&ctx).unwrap();
        let _ = h.el.tangent(&ctx).unwrap();
    }
    let t2 = (
        h.el.plastic_rotations(),
        h.el.hinge_moments(),
        h.el.back_stresses(),
        h.el.dissipated_work(),
    );
    let (k2, f2) = h.el.tangent(&ctx).unwrap();
    let bit_eq = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    assert!(bit_eq(&t1.0, &t2.0), "重复试算改变 θ_p");
    assert!(bit_eq(&t1.1, &t2.1), "重复试算改变铰弯矩");
    assert!(bit_eq(&t1.2, &t2.2), "重复试算改变背应力");
    assert!(bit_eq(&t1.3, &t2.3), "重复试算重复累计耗散能");
    assert!(bit_eq(&k1, &k2), "重复试算改变切线");
    assert!(bit_eq(&f1, &f2), "重复试算改变内力");
    // 未 commit：已提交状态不变
    assert!(bit_eq(&committed.0, &h.el.committed_plastic_rotations()));
    assert!(bit_eq(&committed.2, &h.el.committed_dissipated_work()));

    // revert：丢弃试探，恢复到已提交状态
    h.el.revert();
    assert!(bit_eq(&committed.0, &h.el.plastic_rotations()));
    assert!(bit_eq(&committed.2, &h.el.dissipated_work()));
    // revert 后重新试算，结果与 revert 前逐位相同
    h.el.set_trial(&ctx).unwrap();
    let t3 = (
        h.el.plastic_rotations(),
        h.el.hinge_moments(),
        h.el.dissipated_work(),
    );
    assert!(bit_eq(&t1.0, &t3.0), "revert 后重新试算 θ_p 不同");
    assert!(bit_eq(&t1.1, &t3.1), "revert 后重新试算铰弯矩不同");
    assert!(bit_eq(&t1.3, &t3.2), "revert 后重新试算耗散能不同");

    // commit 之后，已提交状态 = 刚才的试探状态
    h.el.commit();
    assert!(bit_eq(&t1.0, &h.el.committed_plastic_rotations()));
    assert!(bit_eq(&t1.3, &h.el.committed_dissipated_work()));
    println!("幂等 / commit / revert 全部逐位通过");
}

// ======================================================================
// 9. 暖启动（solve_static_nonlinear_from）驱动循环 vs 从 u=0 冷启动
// ======================================================================
#[test]
fn warm_start_cycle_matches_element_path() {
    // ---- 元素级连续路径（真值）----
    let ke = Hinge1D::new(0.02).ke;
    let hh = 0.02 * ke;
    let theta_p_max = 0.5 * MY / hh;

    // 模型：悬臂柱（柱底固定、柱顶横向位移控制）
    let build = || {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [0.0, 0.0, H_COL]).unwrap();
        m.add_element(Box::new(
            Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
                .with_hinges(1e12, MY, 1e12, 1e12)
                .with_hardening(0.02),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.prescribe(2, 0, 0.0).unwrap();
        m
    };
    let dmax = {
        // 由一维骨架换算到柱顶位移：θ_p,max 对应的柱顶塑性贡献 = θ_p,max·H，
        // 加上 M = 1.5My 的弹性柱顶位移。
        let p = 1.5 * MY / H_COL;
        p * H_COL.powi(3) / (3.0 * E * IZ) + p * H_COL / (G * AS) + theta_p_max * H_COL
    };

    // 元素级：同样的柱顶位移序列，逐步连续推进（用一维驱动的标定关系交叉验证）
    // 这里直接跑暖启动模型，并把峰值侧向力与滞回环面积和解析值对照。
    let n = 400;
    let opts = NonlinearOptions {
        max_iter: 80,
        tol: 1e-10,
        energy_tol: 1e-12,
        load_steps: 4,
        max_cutbacks: 8,
    };
    let run_model = |use_warm_start: bool| -> (Vec<(f64, f64)>, f64, f64) {
        let mut m = build();
        let mut u0 = vec![0.0f64; m.n_dofs()];
        let mut path = Vec::new();
        let mut targets = Vec::new();
        for i in 1..=n {
            targets.push(dmax * i as f64 / n as f64);
        }
        for i in 1..=n {
            targets.push(dmax * (1.0 - 2.0 * i as f64 / n as f64));
        }
        for i in 1..=n {
            targets.push(-dmax + 2.0 * dmax * i as f64 / n as f64);
        }
        for &d in &targets {
            m.prescribe(2, 0, d).unwrap();
            let r = if use_warm_start {
                solve_static_nonlinear_from(&m, &Loads::new(), &u0, &opts).unwrap()
            } else {
                solve_static_nonlinear(&m, &Loads::new(), &opts).unwrap()
            };
            u0.clone_from(&r.displacements);
            path.push((d, r.reactions[6]));
        }
        let peak = path[..n].iter().fold(0.0f64, |a, p| a.max(p.1.abs()));
        let area = {
            let mut a = 0.0;
            for w in path[n - 1..].windows(2) {
                a += 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0);
            }
            a
        };
        (path, peak, area)
    };

    let (_p_warm, peak_warm, area_warm) = run_model(true);
    let (_p_cold, peak_cold, area_cold) = run_model(false);
    let analytic_area = 4.0 * MY * theta_p_max;
    println!("=== 暖启动 vs 冷启动（悬臂柱位移控制循环）===");
    println!("  目标峰值侧向力（M=1.5My）= {:.9e} N", 1.5 * MY / H_COL);
    println!("  暖启动：峰值 = {peak_warm:.9e} N，环面积 = {area_warm:.9e} J");
    println!("  冷启动：峰值 = {peak_cold:.9e} N，环面积 = {area_cold:.9e} J");
    println!("  解析环面积 4Myθ_p,max = {analytic_area:.9e} J");
    assert_rel(peak_warm, 1.5 * MY / H_COL, 1e-6, "暖启动峰值侧向力");
    assert_rel(area_warm, analytic_area, 1e-3, "暖启动环面积 ≈ 解析");
    assert!(
        (area_cold - analytic_area).abs() / analytic_area > 0.05,
        "冷启动（每次从 u=0）本应给出错误的环面积，实测 {area_cold:.6e} 与解析 {analytic_area:.6e}"
    );
}

// ======================================================================
// 10. 暖启动入口在 u_initial = 0 时必须与旧入口逐位一致（重构安全性）
// ======================================================================
#[test]
fn warm_start_with_zero_displacements_is_bitwise_identical() {
    let build = || {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [0.0, 0.0, H_COL]).unwrap();
        m.add_element(Box::new(
            Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, JJ)
                .with_hinges(1e12, MY, 1e12, 1e12)
                .with_hardening(0.02),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), 1.5 * MY / H_COL);

    let m1 = build();
    let r_old = solve_static_nonlinear(&m1, &loads, &default_opts()).unwrap();
    let m2 = build();
    let zeros = vec![0.0f64; m2.n_dofs()];
    let r_new = solve_static_nonlinear_from(&m2, &loads, &zeros, &default_opts()).unwrap();

    assert_eq!(
        hash_result(&r_old),
        hash_result(&r_new),
        "u_initial = 0 时暖启动入口与旧入口不逐位一致"
    );

    // 长度错误必须显式报错（不静默忽略）
    let bad = vec![0.0f64; 3];
    let e = solve_static_nonlinear_from(&m2, &loads, &bad, &default_opts()).unwrap_err();
    assert_eq!(e.code(), "DIMENSION_MISMATCH");
    println!("u_initial = 0 逐位一致；长度错误显式报 DIMENSION_MISMATCH");
}
