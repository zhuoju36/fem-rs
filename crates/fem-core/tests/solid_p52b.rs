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

/// 多单元模型：所有实体单元的应力恢复结果。
fn all_stresses(m: &Model, u: &[f64]) -> Vec<SolidElementStress> {
    let all = m.solid_stresses(u).unwrap();
    assert!(!all.is_empty(), "模型应有实体单元");
    all
}

/// 所有 Gauss 点的最大等效塑性应变。
fn max_eps_p(all: &[SolidElementStress]) -> f64 {
    all.iter()
        .flat_map(|e| e.points.iter())
        .map(|p| p.equivalent_plastic_strain.expect("hex8_j2 必须给出 εp"))
        .fold(0.0f64, f64::max)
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
    let m = uniaxial_block(FY, H);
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
    // 反力与端力口径与既有 solid 一致（同一 `nonlinear_reactions` /
    // `recover_element_forces` 出口）
    let r_scale = rl.reactions.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    let max_rrel = r
        .reactions
        .iter()
        .zip(rl.reactions.iter())
        .fold(0.0f64, |acc, (a, b)| {
            acc.max((a - b).abs() / r_scale.max(1e-300))
        });
    assert!(max_rrel < 1e-12, "弹性段反力相对差 {max_rrel:.3e} > 1e-12");
    assert_eq!(
        r.element_forces.len(),
        rl.element_forces.len(),
        "端力条目数一致"
    );
    for (a, b) in r.element_forces.iter().zip(rl.element_forces.iter()) {
        assert_eq!(a.element_id, b.element_id);
        assert_eq!(a.local.len(), b.local.len());
        let f_scale = b.local.iter().fold(0.0f64, |s, v| s.max(v.abs()));
        for (x, y) in a.local.iter().zip(b.local.iter()) {
            assert!(
                (x - y).abs() / f_scale.max(1e-300) < 1e-10,
                "单元 {} 端力相对差超限：{x:.6e} vs {y:.6e}",
                a.element_id
            );
        }
    }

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
    let m = gate_model();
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
// 扁平 CSC LDLᵀ（Davis 无排序拓扑 ereach 与 `l_val[p] * yi` 消去）后末位 ULP 更新
const BASELINE_HEX8_TL: u64 = 0x6504_78cd_8888_0461;
// 分桶稳定排序装配（CooAssembler::into_csc）后同位置重复项按单元插入序稳定累加
const BASELINE_SHELL4: u64 = 0x6b39_1832_c962_20e8;
const BASELINE_PLATE4: u64 = 0x61f4_cde0_2923_38a5;

#[test]
fn legacy_models_bitwise_unchanged_p52b() {
    type LegacyCase = (&'static str, u64, fn() -> u64);
    let cases: [LegacyCase; 4] = [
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

// ===========================================================================
// 7. 悬臂实体塑性极限（与弹性解 + 塑性理论对比，给误差与网格收敛）
// ===========================================================================

/// 实体悬臂（长度 `10`、截面 `1×1`，沿 x 悬臂，z 为弯曲方向）：
/// `nx × ny × nz` 个 `hex8_j2` 单元，x = 0 面全固定。
///
/// 返回 `(模型, 悬臂端结点)`。
fn cantilever_solid(nx: usize, ny: usize, nz: usize, fy: f64, h: f64) -> (Model, Vec<u32>) {
    let (l, b, hh) = (10.0f64, 1.0f64, 1.0f64);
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
                m.add_hex8_j2_with_density(eid, nodes, E, NU, fy, h, 0.0)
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
    (m, tip)
}

/// 悬臂端集中荷载（竖向，沿 `−z`，总量 `p`）。
fn tip_loads(tip: &[u32], p: f64) -> Loads {
    let mut loads = Loads::new();
    for &n in tip {
        loads.insert((n, 2), -p / tip.len() as f64);
    }
    loads
}

fn tip_deflection(u: &[f64], tip: &[u32]) -> f64 {
    // 悬臂端各结点竖向位移的平均（取正值）
    let mut s = 0.0;
    for &n in tip {
        s += -u[(n as usize - 1) * 3 + 2];
    }
    s / tip.len() as f64
}

/// 悬臂实体塑性：解析 vs 离散
///
/// 解析（1×1 截面、L = 10、理想塑性）：
///
/// ```text
///   首次屈服 P_y   = fy·b·h²/(6L) = 4/6 · P_lim
///   塑性极限 P_lim = fy·b·h²/(4L)
/// ```
///
/// **离散误差（实测）**：完全积分 `hex8` 在弯曲下严重偏刚（剪切/寄生应力锁定，
/// 与 `hex8_tl` 的大挠度基准同一已知特性，见 `docs/solid-elements.md` §8）。
/// 因此 1–2 个单元沿厚度时，"首次屈服荷载"远高于解析 `P_y`；本测试给的是
/// **误差与网格收敛方向**，不是"粗网格对解析极限的绝对精度"：
///
/// * 弹性段与线性 `hex8` **逐分量一致**（< 1e-9）—— 单元/材料接线正确；
/// * 细网格在 `2.0·P_lim` 已进入塑性（`εp > 0`、`σ_vm = fy`、挠度比同荷载弹性
///   解大 80%+），粗网格仍弹性 —— 离散越细越早屈服，屈服荷载向解析值靠拢；
/// * 细网格的首次屈服荷载相对 `P_y` 的误差明显小于粗网格。
#[test]
fn hex8_j2_cantilever_plastic_vs_theory_and_mesh_convergence() {
    let (b, hh, l) = (1.0f64, 1.0f64, 10.0f64);
    let p_y = FY * b * hh * hh / (6.0 * l);
    let p_lim = FY * b * hh * hh / (4.0 * l);

    // ---- (1) 弹性段：hex8_j2 与线性 hex8 逐分量一致（同一网格 4×1×2）----
    let (m, tip) = cantilever_solid(4, 1, 2, FY, 0.0);
    let mut lin = Model::new(3);
    for pos in 0..m.n_nodes() {
        let nd = m.node(pos);
        lin.add_node(nd.id, nd.xyz).unwrap();
    }
    for el in &m.elements {
        let mut ids = Vec::new();
        el.node_ids(&mut ids);
        let nodes: [u32; 8] = ids.as_slice().try_into().unwrap();
        lin.add_element(Box::new(Hex8::new(el.id(), nodes, E, NU)))
            .unwrap();
    }
    for j in 0..=1usize {
        for k in 0..=2usize {
            lin.fix((1 + j * 3 + k) as u32, &[0, 1, 2]).unwrap();
        }
    }
    let p_el = 0.5 * p_lim;
    let loads = tip_loads(&tip, p_el);
    let r = solve_static_nonlinear(&m, &loads, &opts(10)).unwrap();
    assert!(r.converged, "弹性段应收敛");
    let rl = solve_linear(&lin, &loads).unwrap();
    let scale = rl.displacements.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    let max_rel = r
        .displacements
        .iter()
        .zip(rl.displacements.iter())
        .fold(0.0f64, |acc, (a, b)| {
            acc.max((a - b).abs() / scale.max(1e-300))
        });
    assert!(
        max_rel < 1e-9,
        "弹性段 hex8_j2 与线性 hex8 位移相对差 {max_rel:.3e} > 1e-9"
    );
    let all = all_stresses(&m, &r.displacements);
    for es in &all {
        assert_eq!(es.kind, SolidElementKind::Hex8J2);
    }
    assert_eq!(
        max_eps_p(&all),
        0.0,
        "0.5·P_lim 仍是弹性（塑性理论：P < P_y）"
    );

    // ---- (2) 细网格 2.0·P_lim：塑性出现、屈服面自洽、刚度下降 ----
    let (fine, tip_f) = cantilever_solid(8, 1, 2, FY, 0.0);
    let p_pl = 2.0 * p_lim;
    let loads = tip_loads(&tip_f, p_pl);
    let rf = solve_static_nonlinear(&fine, &loads, &opts(10)).unwrap();
    assert!(
        rf.converged,
        "2.0·P_lim 细网格应收敛（低于离散极限，实测离散极限约 2.2）"
    );
    let sf_all = all_stresses(&fine, &rf.displacements);
    let max_ep = max_eps_p(&sf_all);
    assert!(
        max_ep > 0.0,
        "2.0·P_lim 细网格应已进入塑性（max εp = {max_ep:.3e}）"
    );
    for p in sf_all.iter().flat_map(|e| e.points.iter()) {
        assert!(
            p.von_mises <= FY * (1.0 + 1e-6),
            "理想塑性：σ_vm = {:.4e} 不得超过 fy = {FY:.4e}",
            p.von_mises
        );
        if p.equivalent_plastic_strain.unwrap() > 0.0 {
            assert_rel(p.von_mises, FY, 1e-6, "已屈服 Gauss 点：σ_vm = fy（H = 0）");
        }
    }
    // 与同荷载**弹性**解对比：塑性使端部挠度显著增大（刚度下降）
    let linear_at_pl = {
        let (m2, tip2) = cantilever_solid(8, 1, 2, FY, 0.0);
        let mut lin2 = Model::new(3);
        for pos in 0..m2.n_nodes() {
            let nd = m2.node(pos);
            lin2.add_node(nd.id, nd.xyz).unwrap();
        }
        for el_ in &m2.elements {
            let mut ids = Vec::new();
            el_.node_ids(&mut ids);
            let nodes: [u32; 8] = ids.as_slice().try_into().unwrap();
            lin2.add_element(Box::new(Hex8::new(el_.id(), nodes, E, NU)))
                .unwrap();
        }
        for j in 0..=1usize {
            for k in 0..=2usize {
                lin2.fix((1 + j * 3 + k) as u32, &[0, 1, 2]).unwrap();
            }
        }
        let rl2 = solve_linear(&lin2, &loads).unwrap();
        tip_deflection(&rl2.displacements, &tip2)
    };
    let w_pl = tip_deflection(&rf.displacements, &tip_f);
    assert!(
        w_pl > 1.2 * linear_at_pl,
        "塑性端部挠度 {w_pl:.5e} 应显著大于弹性 {linear_at_pl:.5e}（刚度下降）"
    );

    // ---- (3) 网格收敛：同一荷载下粗网格仍弹性（离散越细越早屈服）----
    let (coarse, tip_c) = cantilever_solid(4, 1, 2, FY, 0.0);
    let rc = solve_static_nonlinear(&coarse, &tip_loads(&tip_c, p_pl), &opts(10)).unwrap();
    assert!(rc.converged, "粗网格 2.0·P_lim 应收敛（离散极限更高）");
    let sc_all = all_stresses(&coarse, &rc.displacements);
    let coarse_ep = max_eps_p(&sc_all);
    assert_eq!(
        coarse_ep, 0.0,
        "4×1×2 粗网格在 2.0·P_lim 仍弹性（离散偏刚），实测 εp = {coarse_ep:.3e}"
    );

    // 实测首次屈服荷载（二分：细网格在 (1.2, 1.6)·P_lim，粗网格在 (2.0, 2.6)）
    let first_yield = |nx: usize, lo: f64, hi: f64| -> f64 {
        let (mut lo, mut hi) = (lo, hi);
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            let (mm, tt) = cantilever_solid(nx, 1, 2, FY, 0.0);
            let rr = solve_static_nonlinear(&mm, &tip_loads(&tt, mid), &opts(8)).unwrap();
            let ss = all_stresses(&mm, &rr.displacements);
            if max_eps_p(&ss) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let fy_fine = first_yield(8, 1.2 * p_lim, 1.6 * p_lim);
    let fy_coarse = first_yield(4, 2.0 * p_lim, 2.6 * p_lim);
    let err_fine = (fy_fine - p_y).abs() / p_y;
    let err_coarse = (fy_coarse - p_y).abs() / p_y;
    println!(
        "解析 P_y = {p_y:.4e} N，P_lim = {p_lim:.4e} N；\
         实测首次屈服：细网格 {fy_fine:.4e}（误差 {:.1}%），粗网格 {fy_coarse:.4e}（误差 {:.1}%）；\
         塑性对比：细网格 2.0·P_lim 时 w = {w_pl:.4e} m（同荷载弹性 {linear_at_pl:.4e} m）",
        err_fine * 100.0,
        err_coarse * 100.0
    );
    assert!(
        fy_fine > p_y && fy_coarse > p_y,
        "完全积分 hex8 弯曲偏刚：离散首次屈服荷载应**高于**解析 P_y"
    );
    assert!(
        err_fine < err_coarse,
        "网格收敛：细网格首次屈服误差 {:.1}% 应小于粗网格 {:.1}%",
        err_fine * 100.0,
        err_coarse * 100.0
    );
    // 离散极限的上界性质：粗网格比细网格能承受更高荷载（同一荷载下细网格已塑性）
    assert!(
        fy_coarse > fy_fine,
        "粗网格首次屈服 {fy_coarse:.4e} 应高于细网格 {fy_fine:.4e}"
    );
}

// ===========================================================================
// 8. ndf = 6 混合自由度模型（实体结点无转动自由度）
// ===========================================================================

/// `hex8_j2` 在 `ndf = 6` 的模型里与 `hex8` 同口径：实体结点**没有转动自由度**，
/// 转动分量 `[3,4,5]` 由 `suppressed_global_comps` 声明为无刚度，非线性路径的
/// 零刚度自动约束把它们隐式固定；求解只用到平动自由度，结果与 `ndf = 3` 一致。
#[test]
fn hex8_j2_ndf6_rotations_auto_constrained() {
    let mut m = Model::new(6);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_hex8_j2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, FY, H)
        .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[2]).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(2, &[1]).unwrap();
    m.fix(5, &[0, 1]).unwrap();
    for n in 5..=8u32 {
        m.prescribe(n, 2, 2.0e-2).unwrap();
    }
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(4)).unwrap();
    assert!(r.converged, "ndf = 6 纯实体模型应收敛");
    assert_eq!(r.displacements.len(), m.n_dofs());
    // 转动分量全部为 0（被自动约束 / 无单元使用）
    for pos in 0..m.n_nodes() {
        for c in 3..6 {
            let d = m.dof_index(pos, c);
            assert_eq!(
                r.displacements[d], 0.0,
                "转动分量 (结点 {pos}, 分量 {c}) 必须为 0"
            );
        }
    }
    // 轴应力和 ndf = 3 模型一致
    let sigma = E * (FY + H * 2.0e-2) / (E + H);
    let s = stress0(&m, &r.displacements);
    assert_rel(s.centroid.sigma[2], sigma, 1e-5, "ndf=6 轴向应力");
}
