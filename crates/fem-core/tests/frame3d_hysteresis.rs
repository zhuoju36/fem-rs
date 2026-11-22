//! **集中塑性铰 `frame3d_plastic` 的卸载 / 反向加载（滞回）验收 —— 第一阶段**。
//!
//! 第一阶段锁定两件事：
//!
//! 1. [`monotonic_path_is_bitwise_unchanged`] —— 单调加载路径与改造前**逐位一致**
//!    （硬编码 FNV-1a 校验和，在加入滞回诊断量**之前**采集）；
//! 2. 卸载 / 反向加载：
//!    * [`single_hinge_symmetric_cycle_is_stable`] —— 单铰等幅对称循环：峰值力
//!      逐循环相同、`θ_p` 幅值对称、存在**包辛格效应**（反向屈服弯矩 < My）；
//!    * [`unloading_stiffness_equals_ke`] —— 弹性卸载切线刚度 = `K_e`（< 1e-9），
//!      塑性切线 = `K_e·H/(K_e+H)`；
//! 3. 状态语义：
//!    * [`trial_is_idempotent_and_revert_discards`] —— Newton 迭代内重复试算
//!      **幂等**、`commit`/`revert` 正确；
//!    * [`warm_start_with_zero_displacements_is_bitwise_identical`] —— 新增的
//!      暖启动入口在 `u_initial = 0` 时与旧入口逐位一致。
//!
//! 第二阶段的滞回环能量对拍、`H>0` 硬化、多铰门式刚架推拉在
//! `frame3d_hysteresis_energy.rs`。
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
// 门式刚架弹性标定（只用于单调校验和场景）
// ----------------------------------------------------------------------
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
        r.element_forces[2].local[4].abs(),
    )
}

fn fix_portal(m: &mut Model) {
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
    for n in [3u32, 4u32] {
        m.fix(n, &[1, 3, 5]).unwrap();
    }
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

    /// 试探（不提交）：`u[5] = −φ`，返回 `(M = 铰弯矩, θ_p, W_p)`。
    fn trial(&self, phi: f64) -> (f64, f64, f64) {
        let mut u = vec![0.0f64; 12];
        u[5] = -phi;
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
        u[5] = -phi;
        let ctx = self.ctx(&u);
        let (k, _f) = self.el.tangent(&ctx).unwrap();
        k[5 * 12 + 5]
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

/// 对称三角波转角路径：`0 → +φmax → −φmax → +φmax`，每半循环 `n` 步。
fn triangular_path(phi_max: f64, n: usize) -> Vec<f64> {
    let mut path = Vec::with_capacity(3 * n);
    for i in 1..=n {
        path.push(phi_max * i as f64 / n as f64);
    }
    for i in 1..=n {
        path.push(phi_max * (1.0 - 2.0 * i as f64 / n as f64));
    }
    for i in 1..=n {
        path.push(-phi_max + 2.0 * phi_max * i as f64 / n as f64);
    }
    path
}

// ======================================================================
// 1. 单调路径逐位不变（改造前采集的校验和）
// ======================================================================
#[test]
fn monotonic_path_is_bitwise_unchanged() {
    // 采集时间：加入滞回诊断量（背应力 / 耗散能缓存）**之前**。
    // 若此测试失败，说明单调加载的数值路径被改动了 —— 首要约束被破坏。
    const GOLDEN_CANTILEVER: u64 = 0xe710_744f_0f1d_fbc6;
    const GOLDEN_PORTAL: u64 = 0xee1e_e4ca_09e6_ab58;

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
            .with_hinges(my_beam, 1e12, my_beam, 1e12)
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
    let path = triangular_path(phi_max, n);
    let mut rec: Vec<(f64, f64, f64, f64)> = Vec::new(); // (φ, M, θ_p, W)
    for &phi in &path {
        let (m, tp, w) = h.step(phi);
        rec.push((phi, m, tp, w));
    }

    // ---- 峰值弯矩：逐半循环相同（稳定，无额外硬化/软化）----
    let leg_end = [(n - 1), (2 * n - 1), (3 * n - 1)];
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
        assert_rel(*pk, 1.5 * MY, 1e-9, &format!("第 {} 个半循环峰值 |M|", i + 1));
    }
    assert_rel(peaks[0], peaks[1], 1e-12, "第 1/2 半循环峰值相同");
    assert_rel(peaks[2], peaks[0], 1e-12, "第 3/1 半循环峰值相同");
    // 塑性转角幅值对称、逐循环稳定
    assert_rel(tps[0].abs(), theta_p_max, 1e-9, "正向 θ_p,max");
    assert_rel(tps[1].abs(), theta_p_max, 1e-9, "反向 θ_p,max");
    assert_rel(tps[2], tps[0], 1e-12, "第 2 循环回到同一 θ_p");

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
