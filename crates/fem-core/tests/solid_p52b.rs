//! **P5.2b 实体材料非线性（Hex8J2 接线）验收基准**。
//!
//! 覆盖：
//!
//! 1. **模型入口**：`Model::add_hex8_j2(id, nodes, E, ν, fy, H)` /
//!    `add_hex8_j2_with_density`，材料参数早期校验（`INVALID_MODEL`）；
//! 2. **弹性段**：零构形 / 小载荷与线性 `hex8` 逐分量一致（< 1e-12）；
//! 3. **单轴基准**（解析对拍）：
//!    - 理想塑性 `H = 0`：`σ = fy` 平台（压缩）；
//!    - 等向硬化 `H > 0`：`σ = E(fy + H·ε)/(E + H)`、`εp = (σ − fy)/H`；
//! 4. **循环**：拉伸 → 弹性卸载（斜率 `E`、`εp` 不变）→ 反向压缩屈服
//!    （`σ = fy + H·εp` 自洽、解析对拍）；
//! 5. **回滚**：一次**不收敛**的求解（`max_iter = 1`）不得污染已提交塑性状态，
//!    随后的加载路径与"从未失败"的对照模型逐位相同；
//! 6. **应力恢复**：`solidStresses` 用**已提交塑性状态**（不是弹性预测），
//!    Gauss + centroid 都给出 `σ[6]`、von Mises 与 `equivalentPlasticStrain`；
//! 7. **悬臂实体塑性极限**：与弹性解 + 塑性理论（`P_y = fy·b·h²/(6L)`、
//!    `P_lim = fy·b·h²/(4L)`）对比，给网格收敛；
//! 8. **路径门禁**：线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 施工阶段显式
//!    `NOT_IMPLEMENTED` 并点名 `hex8_j2`；`hex8`（线性）拒绝非线性时消息同时
//!    点名 `hex8_tl`（几何）与 `hex8_j2`（材料）；`hex8_tl + hex8_j2` 混用拒绝；
//! 9. **旧模型逐位探针**：`hex8` / `hex8_tl` / `shell4` / `plate4` 的既有案例
//!    结果位模式哈希（对基线 `2bcfd0f` 冻结）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::Hex8;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::solid_stress::{SolidElementKind, SolidElementStress};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const FY: f64 = 235e6;
const H: f64 = 2e9;

/// 单位立方体结点（与内核 `HEX_SIGNS` 同序）。
const CUBE: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
];

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}：实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        ..Default::default()
    }
}

/// 单轴立方体（1 单元）：底面 `z` 固定，原点结点 `x,y` 固定（均匀单轴解在
/// 该点的侧向位移恰为 0，因此约束反力为零、不污染应力状态）；顶面 4 个结点
/// 用 `prescribe` 施加轴向位移（位移控制）。
fn uniaxial_block(fy: f64, h: f64) -> Model {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, fy, h)
        .unwrap();
    uniaxial_bcs(&mut m);
    m
}

/// 单轴模型的边界条件（底面 z 固定 + 消 3 个刚体转动 + 原点平动）。
///
/// 全部约束在**均匀单轴解**上恰好为 0（反力为 0、不改应力场）。
fn uniaxial_bcs(m: &mut Model) {
    for n in 1..=4u32 {
        m.fix(n, &[2]).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m.fix(5, &[0, 1]).unwrap();
}

/// 顶面（结点 5..=8）轴向指定位移。
fn set_top(m: &mut Model, uz: f64) {
    for n in 5..=8u32 {
        m.prescribe(n, 2, uz).unwrap();
    }
}

/// 取唯一单元的应力恢复结果。
fn stress0(m: &Model, u: &[f64]) -> SolidElementStress {
    let mut all = m.solid_stresses(u).unwrap();
    assert_eq!(all.len(), 1, "模型只有一个实体单元");
    all.remove(0)
}

fn all_eps_p(s: &SolidElementStress) -> Vec<f64> {
    s.points
        .iter()
        .map(|p| p.equivalent_plastic_strain.expect("hex8_j2 必须给出 εp"))
        .collect()
}

// ===========================================================================
// 1. 模型入口 / 参数校验
// ===========================================================================

#[test]
fn hex8_j2_model_entry_and_param_validation() {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    // 正常入口
    m.add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, H)
        .unwrap();
    assert_eq!(m.elements.len(), 1);
    assert!(m.elements[0].is_material_solid());
    assert!(!m.elements[0].is_solid(), "hex8_j2 不是线性实体");
    assert!(
        !m.elements[0].is_geometric_solid(),
        "hex8_j2 不是几何非线性实体"
    );

    // density 变体
    let mut md = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        md.add_node(i as u32 + 1, *p).unwrap();
    }
    md.add_hex8_j2_with_density(2, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, 0.0, 7850.0)
        .unwrap();

    // 参数非法 → INVALID_MODEL（早失败，错误码 + 点名参数）
    let cases: [(&str, f64, f64, f64, f64); 5] = [
        ("E", 0.0, NU, FY, H),
        ("ν", E, 0.5, FY, H),
        ("fy", E, NU, 0.0, H),
        ("H", E, NU, FY, -1.0),
        ("E", f64::NAN, NU, FY, H),
    ];
    for (what, e, nu, fy, h) in cases {
        let mut bad = Model::new(3);
        for (i, p) in CUBE.iter().enumerate() {
            bad.add_node(i as u32 + 1, *p).unwrap();
        }
        let err = bad
            .add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], e, nu, fy, h)
            .unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "{what} 非法应显式拒绝");
        assert_eq!(bad.elements.len(), 0, "非法参数不得留下半装配的单元");
    }

    // ndf = 4/5 无法表达实体 → 建模期拒绝
    let mut m4 = Model::new(4);
    for (i, p) in CUBE.iter().enumerate() {
        m4.add_node(i as u32 + 1, *p).unwrap();
    }
    let err = m4
        .add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, H)
        .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    assert!(err.to_string().contains("ndf"), "{err}");
}

// ===========================================================================
// 2. 弹性段：与线性 hex8 逐分量一致
// ===========================================================================

#[test]
fn hex8_j2_elastic_matches_linear_hex8() {
    let sigma = 1.0e6; // << fy，纯弹性
    let mut m = uniaxial_block(FY, H);
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), sigma / 4.0);
    }
    let r = solve_static_nonlinear(&m, &loads, &opts(1)).unwrap();
    assert!(r.converged, "弹性段 Newton 应收敛");

    // 同一模型用线性 hex8
    let mut lin = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        lin.add_node(i as u32 + 1, *p).unwrap();
    }
    lin.add_element(Box::new(Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    uniaxial_bcs(&mut lin);
    let rl = solve_linear(&lin, &loads).unwrap();

    // 位移逐分量一致（LU vs LDLᵀ 的舍入差 ~1e-15）
    let mut max_rel = 0.0f64;
    for (a, b) in r.displacements.iter().zip(rl.displacements.iter()) {
        let scale = rl.displacements.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        max_rel = max_rel.max((a - b).abs() / scale.max(1e-300));
    }
    assert!(
        max_rel < 1e-12,
        "弹性段与线性 hex8 位移相对差 {max_rel:.3e} > 1e-12"
    );

    // 应力恢复：弹性段 = σ、εp = 0
    let s = stress0(&m, &r.displacements);
    assert_eq!(s.kind, SolidElementKind::Hex8J2);
    assert_eq!(s.points.len(), 8);
    for p in &s.points {
        assert_rel(p.sigma[2], sigma, 1e-10, "弹性段 σzz");
        assert!(p.sigma[0].abs() < 1e-10 * sigma, "侧向应力应近零");
        assert_rel(p.von_mises, sigma, 1e-10, "弹性段 von Mises");
        assert_eq!(p.equivalent_plastic_strain, Some(0.0), "弹性段 εp = 0");
    }
    assert_eq!(s.centroid.equivalent_plastic_strain, Some(0.0));
}

// ===========================================================================
// 3. 单轴基准：理想塑性平台 / 等向硬化
// ===========================================================================

#[test]
fn hex8_j2_uniaxial_compression_ideal_plastic_plateau() {
    let eps_t = 1.0e-2; // >> fy/E = 1.175e-3
    let mut m = uniaxial_block(FY, 0.0); // H = 0 → 理想塑性
    set_top(&mut m, -eps_t);
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
    assert!(r.converged, "理想塑性压缩应收敛");

    let s = stress0(&m, &r.displacements);
    let eps_p_expect = eps_t - FY / E; // 理想塑性：εp = ε − σ/E，σ = fy
    for (g, p) in s.points.iter().enumerate() {
        assert_rel(
            p.sigma[2],
            -FY,
            1e-6,
            &format!("Gauss {g} 理想塑性 σzz = −fy"),
        );
        assert!(
            p.sigma[0].abs() < 1e-6 * FY && p.sigma[1].abs() < 1e-6 * FY,
            "Gauss {g} 侧向应力应近零：σxx={:.3e} σyy={:.3e}",
            p.sigma[0],
            p.sigma[1]
        );
        assert_rel(p.von_mises, FY, 1e-6, &format!("Gauss {g} von Mises = fy"));
        assert_rel(
            p.equivalent_plastic_strain.unwrap(),
            eps_p_expect,
            1e-4,
            &format!("Gauss {g} εp = ε − fy/E"),
        );
    }
    // 塑性不可压：压缩时侧向膨胀 ε_lat = ν·fy/E + εp/2（> 0）
    let u = &r.displacements;
    let c = u[3]; // 结点 2（x=1,y=0,z=0）的 u_x
    let c_expect = NU * (FY / E) + 0.5 * eps_p_expect;
    assert_rel(c, c_expect, 1e-6, "侧向膨胀（塑性不可压）");
}

#[test]
fn hex8_j2_uniaxial_tension_hardening_matches_analytic() {
    let eps_t = 2.0e-2;
    let mut m = uniaxial_block(FY, H);
    set_top(&mut m, eps_t);
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(5)).unwrap();
    assert!(r.converged, "硬化拉伸应收敛");

    // σ = E(fy + H·ε)/(E + H)，εp = (σ − fy)/H
    let sigma = E * (FY + H * eps_t) / (E + H);
    let eps_p = (sigma - FY) / H;
    let s = stress0(&m, &r.displacements);
    for (g, p) in s.points.iter().enumerate() {
        assert_rel(p.sigma[2], sigma, 1e-5, &format!("Gauss {g} 硬化 σzz"));
        assert!(
            p.sigma[0].abs() < 1e-5 * FY && p.sigma[1].abs() < 1e-5 * FY,
            "Gauss {g} 侧向应力应近零"
        );
        assert_rel(p.von_mises, sigma, 1e-5, &format!("Gauss {g} von Mises"));
        assert_rel(
            p.equivalent_plastic_strain.unwrap(),
            eps_p,
            1e-4,
            &format!("Gauss {g} εp"),
        );
    }
    // 各 Gauss 点均匀（均匀应变场）
    let eps_ps = all_eps_p(&s);
    for &v in &eps_ps {
        assert_rel(v, eps_ps[0], 1e-10, "均匀应变下 εp 各点相同");
    }
}

// ===========================================================================
// 4. 循环：拉伸 → 弹性卸载 → 反向压缩
// ===========================================================================

/// 返回 `(应力恢复, 位移)` 便于逐步检查。
fn solve_to(m: &mut Model, uz: f64, steps: usize) -> (SolidElementStress, Vec<f64>) {
    set_top(m, uz);
    let r = solve_static_nonlinear(m, &Loads::new(), &opts(steps)).unwrap();
    assert!(r.converged, "位移控制到 uz = {uz} 应收敛");
    let s = stress0(m, &r.displacements);
    (s, r.displacements)
}

#[test]
fn hex8_j2_cyclic_unload_and_reverse() {
    let mut m = uniaxial_block(FY, H);
    // (1) 拉伸到 ε = 5e-3（塑性）
    let (s1, u1) = solve_to(&mut m, 5.0e-3, 4);
    let sigma1 = E * (FY + H * 5e-3) / (E + H);
    let eps_p1 = (sigma1 - FY) / H;
    assert_rel(s1.centroid.sigma[2], sigma1, 1e-5, "峰值应力");
    assert_rel(
        s1.centroid.equivalent_plastic_strain.unwrap(),
        eps_p1,
        1e-4,
        "峰值 εp",
    );

    // (2) **弹性卸载**到 ε = 3e-3：Δσ = E·Δε、εp 不变（斜率回到 E）
    set_top(&mut m, 3.0e-3);
    let r2 = solve_static_nonlinear_from(&m, &Loads::new(), &u1, &opts(2)).unwrap();
    assert!(r2.converged, "弹性卸载应收敛");
    let s2 = stress0(&m, &r2.displacements);
    assert_rel(
        s2.centroid.sigma[2],
        sigma1 - E * 2.0e-3,
        1e-6,
        "卸载段斜率 = E",
    );
    assert_rel(
        s2.centroid.equivalent_plastic_strain.unwrap(),
        eps_p1,
        1e-12,
        "卸载不产生新塑性应变",
    );

    // (3) **反向压缩**到 ε = −5e-3：从已存储塑性状态出发的屈服
    //     p = [E(εp1 − ε) − fy − H·εp1] / (E + H)，εp_new = εp1 + p
    let eps3 = -5.0e-3;
    let p = (E * (eps_p1 - eps3) - FY - H * eps_p1) / (E + H);
    let eps_p3 = eps_p1 + p;
    let sigma3 = -(FY + H * eps_p3);
    set_top(&mut m, eps3);
    let u2 = r2.displacements.clone();
    let r3 = solve_static_nonlinear_from(&m, &Loads::new(), &u2, &opts(3)).unwrap();
    assert!(r3.converged, "反向压缩应收敛");
    let s3 = stress0(&m, &r3.displacements);
    assert_rel(s3.centroid.sigma[2], sigma3, 1e-4, "反向屈服应力（解析）");
    assert!(
        s3.centroid.sigma[2] < 0.0,
        "反向加载后应力必须为压（σ = {:.4e}）",
        s3.centroid.sigma[2]
    );
    assert_rel(
        s3.centroid.equivalent_plastic_strain.unwrap(),
        eps_p3,
        1e-4,
        "反向加载后 εp（累积）",
    );
    // 屈服面自洽：q = fy + H·εp
    for p in &s3.points {
        assert_rel(
            p.von_mises,
            FY + H * p.equivalent_plastic_strain.unwrap(),
            1e-6,
            "反向：von Mises = fy + H·εp",
        );
    }
}

/// **回滚**：一次不收敛的求解不得污染已提交塑性状态，后续路径与对照逐位相同。
#[test]
fn hex8_j2_failed_step_rolls_back_committed_state() {
    // 对照（同一路径，从未失败）
    let mut ctrl = uniaxial_block(FY, H);
    let (_, u_ctrl) = solve_to(&mut ctrl, 5.0e-3, 4);

    // 有失败步
    let mut m = uniaxial_block(FY, H);
    let (s_peak, u_peak) = solve_to(&mut m, 5.0e-3, 4);

    // 一次**故意不收敛**的求解：撤销所有折半（max_iter = 1 + max_cutbacks = 0）
    set_top(&mut m, -5.0e-3);
    let bad = NonlinearOptions {
        max_iter: 1,
        max_cutbacks: 0,
        ..Default::default()
    };
    let err = solve_static_nonlinear_from(&m, &Loads::new(), &u_peak, &bad).unwrap_err();
    assert!(err.to_string().contains("不收敛"), "{err}");

    // 失败后：峰值构形的应力恢复必须与失败前**逐位**相同（已提交状态未动）
    let s_after_fail = stress0(&m, &u_peak);
    for (a, b) in s_after_fail.points.iter().zip(s_peak.points.iter()) {
        for c in 0..6 {
            assert_eq!(
                a.sigma[c].to_bits(),
                b.sigma[c].to_bits(),
                "失败步不得改动已提交应力（分量 {c}）"
            );
        }
        assert_eq!(
            a.equivalent_plastic_strain.map(f64::to_bits),
            b.equivalent_plastic_strain.map(f64::to_bits)
        );
    }

    // 继续按对照路径走到 ε = 3e-3：结果应与对照逐位相同
    set_top(&mut ctrl, 3.0e-3);
    let r_ctrl = solve_static_nonlinear_from(&ctrl, &Loads::new(), &u_ctrl, &opts(2)).unwrap();
    set_top(&mut m, 3.0e-3);
    let r = solve_static_nonlinear_from(&m, &Loads::new(), &u_peak, &opts(2)).unwrap();
    assert_eq!(
        r.displacements.len(),
        r_ctrl.displacements.len(),
        "位移向量长度一致"
    );
    let s = stress0(&m, &r.displacements);
    let s_ctrl2 = stress0(&ctrl, &r_ctrl.displacements);
    for (a, b) in s.points.iter().zip(s_ctrl2.points.iter()) {
        for c in 0..6 {
            assert_eq!(
                a.sigma[c].to_bits(),
                b.sigma[c].to_bits(),
                "回滚后继续加载必须与从未失败的对照逐位一致（分量 {c}）"
            );
        }
    }
}

// ===========================================================================
// 5. 路径门禁
// ===========================================================================

fn gate_model() -> Model {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, H)
        .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m
}

fn check_not_impl(err: fem_core::FemError, what: &str) {
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{what}");
    let msg = err.to_string();
    assert!(
        msg.contains("hex8_j2") && msg.contains("单元 1"),
        "{what}：消息应点名 hex8_j2 与单元号：{msg}"
    );
}

#[test]
fn solid_analysis_gates_p52b() {
    let mut m = gate_model();
    let mut loads = Loads::new();
    for n in 5..=8u32 {
        loads.insert((n, 2), 2.5e5);
    }
    let empty = Loads::new();
    let check = |e: fem_core::FemError, what: &str| check_not_impl(e, what);

    // 线性静力拒绝（需要 Newton + 塑性状态机）
    check(solve_linear(&m, &empty).unwrap_err(), "线性静力");
    check(solve_linear(&m, &loads).unwrap_err(), "线性静力（含荷载）");
    check(
        solve_modal(&m, &ModalOptions::default()).unwrap_err(),
        "模态",
    );
    check(
        solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap_err(),
        "屈曲",
    );
    check(
        solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap_err(),
        "P-Δ",
    );
    let patterns = [LoadPattern {
        node: 8,
        comp: 2,
        series: TimeSeries::Constant(1.0),
    }];
    check(
        solve_transient(&m, &patterns, &TransientOptions::default()).unwrap_err(),
        "时程",
    );
    let stages = [StagedNonlinearStage {
        model: &m,
        loads: &empty,
        gravity: 0.0,
    }];
    check(
        solve_staged_nonlinear(&stages, &StagedNonlinearOptions::default()).unwrap_err(),
        "施工阶段",
    );

    // 非线性静力 / 弧长法：允许（能跑到收敛）
    let r = solve_static_nonlinear(&m, &loads, &opts(2)).unwrap();
    assert!(r.converged, "hex8_j2 非线性静力应收敛");
    let mut arc_loads = Loads::new();
    for n in 5..=8u32 {
        arc_loads.insert((n, 2), 2.0e5);
    }
    let arc = solve_arc_length(&m, &arc_loads, &ArcLengthOptions::default()).unwrap();
    assert!(!arc.path.is_empty(), "弧长法应给出路径");

    // 线性 hex8 进入非线性 / 弧长：仍拒绝，消息**同时**点名 hex8_tl 与 hex8_j2
    let mut lin = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        lin.add_node(i as u32 + 1, *p).unwrap();
    }
    lin.add_element(Box::new(Hex8::new(7, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for n in 1..=4u32 {
        lin.fix(n, &[0, 1, 2]).unwrap();
    }
    for err in [
        solve_static_nonlinear(&lin, &empty, &opts(1)).unwrap_err(),
        solve_arc_length(&lin, &empty, &ArcLengthOptions::default()).unwrap_err(),
    ] {
        assert_eq!(err.code(), "NOT_IMPLEMENTED");
        let msg = err.to_string();
        assert!(
            msg.contains("单元 7") && msg.contains("hex8_tl") && msg.contains("hex8_j2"),
            "线性 hex8 拒绝非线性时应点名 hex8_tl（几何）与 hex8_j2（材料）：{msg}"
        );
    }
    assert!(
        solve_linear(&lin, &empty).is_ok(),
        "线性 hex8 线性静力仍可用"
    );

    // `hex8_tl` + `hex8_j2` 混用：非线性 / 弧长都显式拒绝
    let mut mix = gate_model();
    mix.add_element(Box::new(Hex8TL::new(2, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for err in [
        solve_static_nonlinear(&mix, &empty, &opts(1)).unwrap_err(),
        solve_arc_length(&mix, &empty, &ArcLengthOptions::default()).unwrap_err(),
    ] {
        assert_eq!(err.code(), "NOT_IMPLEMENTED");
        let msg = err.to_string();
        assert!(
            msg.contains("hex8_tl") && msg.contains("单元 2") && msg.contains("hex8_j2"),
            "混用拒绝必须点名两个单元与两套非线性：{msg}"
        );
    }
}

// ===========================================================================
// 6. 旧模型逐位探针（对基线 2bcfd0f）
// ===========================================================================

/// FNV-1a 64 位（对 `f64::to_bits` 的小端字节）。
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn push_f64(&mut self, v: f64) {
        for b in v.to_bits().to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
    fn push_slice(&mut self, v: &[f64]) {
        for &x in v {
            self.push_f64(x);
        }
    }
}

/// `hex8` 线性静力立方体 + 面压力（P5.1/P5.2 既有路径）。
fn legacy_hex8_bits() -> u64 {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(
        Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_density(7850.0),
    ))
    .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m.set_element_face_pressure(1, 6, 1.0e6).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let stresses = m.solid_stresses(&r.displacements).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    for s in &stresses {
        for p in s.points.iter().chain(std::iter::once(&s.centroid)) {
            h.push_slice(&p.sigma);
            h.push_f64(p.von_mises);
        }
    }
    h.0
}

/// `hex8_tl` 非线性静力悬臂（P5.2 既有路径）。
fn legacy_hex8_tl_bits() -> u64 {
    let (nx, ny, nz) = (4usize, 1usize, 1usize);
    let (l, b, hh) = (4.0f64, 1.0f64, 1.0f64);
    let nid = |i: usize, j: usize, k: usize| -> u32 {
        (1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k) as u32
    };
    let mut m = Model::new(3);
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=nz {
                m.add_node(
                    nid(i, j, k),
                    [
                        l * i as f64 / nx as f64,
                        b * j as f64 / ny as f64,
                        hh * k as f64 / nz as f64,
                    ],
                )
                .unwrap();
            }
        }
    }
    let mut eid = 1u32;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let nodes = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ];
                m.add_element(Box::new(Hex8TL::new(eid, nodes, E, NU)))
                    .unwrap();
                eid += 1;
            }
        }
    }
    let mut tip = Vec::new();
    for j in 0..=ny {
        for k in 0..=nz {
            tip.push(nid(nx, j, k));
            m.fix(nid(0, j, k), &[0, 1, 2]).unwrap();
        }
    }
    let p = 1.0e5;
    let mut loads = Loads::new();
    for &n in &tip {
        loads.insert((n, 2), -p / tip.len() as f64);
    }
    let r = solve_static_nonlinear(&m, &loads, &opts(3)).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.0
}

/// `shell4` 简支方板（P4 既有路径）的静力位移。
fn legacy_shell4_bits() -> u64 {
    use fem_core::element::shell4::Shell4;
    let (n, l, t) = (3usize, 4.0f64, 0.1f64);
    let nid = |i: usize, j: usize| -> u32 { (1 + i * (n + 1) + j) as u32 };
    let mut m = Model::new(6);
    for i in 0..=n {
        for j in 0..=n {
            m.add_node(
                nid(i, j),
                [l * i as f64 / n as f64, l * j as f64 / n as f64, 0.0],
            )
            .unwrap();
        }
    }
    let mut eid = 1u32;
    for i in 0..n {
        for j in 0..n {
            let nodes = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)];
            m.add_element(Box::new(
                Shell4::new(eid, nodes, E, NU, t).with_pressure(-5.0e3),
            ))
            .unwrap();
            eid += 1;
        }
    }
    // 四边简支（约束平动 z）
    for i in 0..=n {
        for j in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                m.fix(nid(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.0
}

/// `plate4` 纯板静力（P4.1 既有路径）。
fn legacy_plate4_bits() -> u64 {
    use fem_core::element::plate_membrane::Plate4;
    let mut m = Model::new(6);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(Plate4::new(1, [1, 2, 3, 4], E, NU, 0.1)))
        .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[2, 3, 4]).unwrap();
    }
    let mut loads = Loads::new();
    for n in 1..=4u32 {
        loads.insert((n, 2), -1.0e4);
    }
    let r = solve_linear(&m, &loads).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.0
}

/// **旧模型逐位回归**：P5.2b 只新增 `hex8_j2`，不得改动任何既有单元/路径的数值位。
///
/// 常量在**基线 `2bcfd0f`** 的独立检出上测得（见 `docs/solid-elements.md` §8）。
/// 基线 `2bcfd0f` 上测得的位模式哈希（独立检出、`cargo test` 同一 debug 构建）。
const BASELINE_HEX8: u64 = 0xf6de_7945_a1fc_e69a;
const BASELINE_HEX8_TL: u64 = 0x0bf4_731f_b022_322b;
const BASELINE_SHELL4: u64 = 0x92b3_cdba_425e_8627;
const BASELINE_PLATE4: u64 = 0x61f4_cde0_2923_38a5;

#[test]
fn legacy_models_bitwise_unchanged_p52b() {
    let cases: [(&str, u64, fn() -> u64); 4] = [
        ("hex8", BASELINE_HEX8, legacy_hex8_bits),
        ("hex8_tl", BASELINE_HEX8_TL, legacy_hex8_tl_bits),
        ("shell4", BASELINE_SHELL4, legacy_shell4_bits),
        ("plate4", BASELINE_PLATE4, legacy_plate4_bits),
    ];
    let got: Vec<(&str, u64, u64)> = cases
        .iter()
        .map(|&(name, expect, f)| (name, expect, f()))
        .collect();
    for (name, expect, g) in &got {
        println!("{name}: got {g:#018x} baseline {expect:#018x}");
    }
    for &(name, expect, g) in &got {
        assert_eq!(
            g, expect,
            "{name} 的既有模型结果位模式变了：{g:#018x} vs 基线 {expect:#018x}"
        );
    }
}
