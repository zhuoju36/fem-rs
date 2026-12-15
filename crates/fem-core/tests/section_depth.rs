//! **截面高度入口** `Element::set_section_depth` 的核验（wasm `setFrameSectionDepth` 的内核侧）。
//!
//! 温度梯度 `ΔT_g` 通过自由曲率 `κ0 = α·ΔT_g/h` 进入等效节点荷载，所以 `h` 是
//! **物理输入**。本文件证明三件事：
//!
//! 1. **矩形截面**：显式 `h` 与"矩形等效 `sqrt(12·Iy/A)`"给出**逐位一致**的结果
//!    （矩形等效本来就精确；新入口不能改变旧结果）；
//! 2. **非矩形截面（H 型钢）**：显式真实 `h` 与"无 `h` + 按 `ΔT_g·h_eq/h_real`
//!    缩放补偿"两条路径一致（`1e-12`）——即新 API 让缩放的补偿补丁不再需要；
//!    同时也证明"不调用新 API"确实会按 `h_real/h_eq` 的比例错；
//! 3. **边界**：`depth ≤ 0` / `NaN` / `±Infinity` → `INVALID_MODEL`；
//!    壳 / 桁架 / 2D 框架（无此入口的单元）→ `NOT_IMPLEMENTED`。
//!
//! 另外覆盖：`dt_gradient = 0` 时新入口**逐位无影响**（只写温度状态，不动刚度），
//! 以及重复调用覆盖旧值。

use fem_core::analysis::{solve_linear, LinearResult, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::element::Element;
use fem_core::error::FemError;
use fem_core::model::Model;

// ---------------------------------------------------------------------------
// 断言辅助
// ---------------------------------------------------------------------------

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn assert_bits_eq(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: 长度不同 {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}: 第 {i} 项不是逐位一致：{x:.17e} vs {y:.17e}"
        );
    }
}

fn assert_rel_all(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{what}: 长度不同 {} vs {}",
        a.len(),
        b.len()
    );
    let scale = a
        .iter()
        .chain(b.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let err = (x - y).abs() / scale;
        assert!(
            err <= tol,
            "{what}: 第 {i} 项差 {err:.3e} > {tol:.1e}（{x:.17e} vs {y:.17e}）"
        );
    }
}

fn local_forces(r: &LinearResult) -> &[f64] {
    assert_eq!(r.element_forces.len(), 1, "本算例应只有 1 个单元");
    &r.element_forces[0].local
}

// ---------------------------------------------------------------------------
// 模型
// ---------------------------------------------------------------------------

const E: f64 = 200e9;
const NU: f64 = 0.3;
const ALPHA: f64 = 1.2e-5;
const L: f64 = 4.0;
const DT_G: f64 = 30.0; // K，沿局部 +z（截面高度方向）

/// 矩形 `b × h` 的截面特性（与几何完全自洽 ⇒ `sqrt(12·Iy/A) == h`）。
fn rect_props(b: f64, h: f64) -> (f64, f64) {
    let a = b * h;
    let iy = b * h * h * h / 12.0;
    (a, iy)
}

/// H 型钢（翼缘 `b × tf`，腹板 `tw`，总高 `h`）的 `(A, Iy, h_eq)`。
///
/// `Iy = [b·h³ − (b − tw)·(h − 2·tf)³] / 12`（绕强轴 y）。
fn h_props(b: f64, tf: f64, tw: f64, h: f64) -> (f64, f64, f64) {
    let a = 2.0 * b * tf + (h - 2.0 * tf) * tw;
    let iy = (b * h * h * h - (b - tw) * (h - 2.0 * tf).powi(3)) / 12.0;
    let h_eq = (12.0 * iy / a).sqrt();
    (a, iy, h_eq)
}

/// 单杆模型骨架：节点 1 全固结，节点 2 由 `fix_j` 决定自由度；可选端部横向力。
///
/// 杆沿全局 +x，局部 y = 全局 y、局部 z = 全局 z（温度梯度沿局部 +z）。
/// `depth` 为 None 时走内核的矩形等效；`Some(h)` 走 `Element::set_section_depth`
/// （与 wasm `setFrameSectionDepth` 同一 trait 方法）。
struct BeamSection {
    a: f64,
    iy: f64,
    iz: f64,
    j: f64,
    depth: Option<f64>,
    iyz: f64,
}

fn beam_model(
    sec: BeamSection,
    dt_gradient: f64,
    fix_j: &[usize],
    tip_fz: Option<f64>,
) -> LinearResult {
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [L, 0.0, 0.0]).unwrap();
    // SAP2000 约定：温度梯度沿局部 +v，高度 h 对应的弯曲主惯性矩为 Iz(Iw)，弱轴为 Iy(Iv)。
    let mut el = Frame3D::new(1, [1, 2], E, NU, sec.a, sec.iz, sec.iy, sec.j)
        .with_thermal_expansion(ALPHA)
        .with_temperature(0.0, dt_gradient);
    if sec.iyz != 0.0 {
        el = el.with_iyz(sec.iyz);
    }
    if let Some(h) = sec.depth {
        el.set_section_depth(h).unwrap();
    }
    model.add_element(Box::new(el)).unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    if !fix_j.is_empty() {
        model.fix(2, fix_j).unwrap();
    }
    let mut loads = Loads::new();
    if let Some(f) = tip_fz {
        loads.insert((2, 2), f);
    }
    solve_linear(&model, &loads).unwrap()
}

/// **超静定**单杆（节点 2 平动固结、转动自由）：温度梯度产生非零端弯矩/转角。
fn propped(
    a: f64,
    iy: f64,
    iz: f64,
    j: f64,
    depth: Option<f64>,
    iyz: f64,
    dtg: f64,
) -> LinearResult {
    beam_model(
        BeamSection {
            a,
            iy,
            iz,
            j,
            depth,
            iyz,
        },
        dtg,
        &[0, 1, 2],
        None,
    )
}

/// 悬臂（节点 2 自由）：端部横向力 + 温度梯度（位移非零、静定杆热内力为零）。
fn cantilever(a: f64, iy: f64, iz: f64, j: f64, depth: Option<f64>, dtg: f64) -> LinearResult {
    beam_model(
        BeamSection {
            a,
            iy,
            iz,
            j,
            depth,
            iyz: 0.0,
        },
        dtg,
        &[],
        Some(-1000.0),
    )
}

// ---------------------------------------------------------------------------
// 1. 矩形截面：显式 h 与矩形等效逐位一致
// ---------------------------------------------------------------------------

#[test]
fn rect_explicit_depth_is_bit_identical_to_equivalent_depth() {
    let (b, h) = (0.2, 0.4);
    let (a, iy) = rect_props(b, h);
    // 前置条件：矩形等效高度在浮点上与几何高度完全相同
    assert_eq!(
        ((12.0 * iy / a).sqrt()).to_bits(),
        h.to_bits(),
        "矩形等效高度应逐位等于几何高度（测试前提）"
    );
    let iz = iy;
    let j = 2.0e-4;

    let with_h = propped(a, iy, iz, j, Some(h), 0.0, DT_G);
    let equiv = propped(a, iy, iz, j, None, 0.0, DT_G);

    // 热弯矩非零（超静定），所以下面的逐位比较不是"零 vs 零"
    assert!(
        local_forces(&equiv).iter().any(|v| v.abs() > 1.0),
        "超静定杆的温度端力应非零：{:?}",
        local_forces(&equiv)
    );
    assert_bits_eq(
        &with_h.displacements,
        &equiv.displacements,
        "矩形：显式 h vs 矩形等效 — 位移",
    );
    assert_bits_eq(
        local_forces(&with_h),
        local_forces(&equiv),
        "矩形：显式 h vs 矩形等效 — 端力",
    );
    assert_bits_eq(
        &with_h.reactions,
        &equiv.reactions,
        "矩形：显式 h vs 矩形等效 — 反力",
    );
}

// ---------------------------------------------------------------------------
// 2. H 型钢：显式 h 与"ΔTg 缩放补偿"两条路径一致（1e-12）
// ---------------------------------------------------------------------------

#[test]
fn i_section_explicit_depth_matches_gradient_scaling() {
    let (b, tf, tw, h) = (0.2, 0.012, 0.008, 0.4);
    let (a, iy, h_eq) = h_props(b, tf, tw, h);
    assert!(
        (h_eq - h).abs() > 0.01,
        "H 型钢的矩形等效高度应与真实高度明显不同（否则算例无意义）：\
         h_eq = {h_eq:.6}, h = {h:.6}"
    );
    let iz = 1.5e-5;
    let j = 2.0e-4;

    // 路径 A（新 API）：真实 h + 真实 ΔTg
    let new_api = propped(a, iy, iz, j, Some(h), 0.0, DT_G);
    // 路径 B（旧补偿）：无 h（内核用 h_eq）+ 缩放后的 ΔTg' = ΔTg·h_eq/h_real
    let dt_scaled = DT_G * h_eq / h;
    let compensated = propped(a, iy, iz, j, None, 0.0, dt_scaled);

    // 两条路径都产生非零结果
    assert!(
        local_forces(&new_api).iter().any(|v| v.abs() > 1.0),
        "新 API 路径的温度端力应非零：{:?}",
        local_forces(&new_api)
    );
    assert_rel_all(
        &new_api.displacements,
        &compensated.displacements,
        1e-12,
        "H 型钢：新 API vs ΔTg 缩放补偿 — 位移",
    );
    assert_rel_all(
        local_forces(&new_api),
        local_forces(&compensated),
        1e-12,
        "H 型钢：新 API vs ΔTg 缩放补偿 — 端力",
    );
    assert_rel_all(
        &new_api.reactions,
        &compensated.reactions,
        1e-12,
        "H 型钢：新 API vs ΔTg 缩放补偿 — 反力",
    );
}

// ---------------------------------------------------------------------------
// 3. H 型钢：不调用新 API 会按 h_real/h_eq 比例错（证明入口不是空操作）
// ---------------------------------------------------------------------------

#[test]
fn i_section_without_explicit_depth_is_off_by_height_ratio() {
    let (b, tf, tw, h) = (0.2, 0.012, 0.008, 0.4);
    let (a, iy, h_eq) = h_props(b, tf, tw, h);
    let iz = 1.5e-5;
    let j = 2.0e-4;

    let with_h = propped(a, iy, iz, j, Some(h), 0.0, DT_G);
    let equiv = propped(a, iy, iz, j, None, 0.0, DT_G);

    // 温度端力 ∝ 1/h（线性分析）：local[5] 是节点 1 绕局部 w 的端弯矩 M_w
    //（节点 2 转角自由、无外力矩 ⇒ 该端弯矩为零，不能用来取比例）。
    let ratio = local_forces(&with_h)[5] / local_forces(&equiv)[5];
    assert_rel(ratio, h_eq / h, 1e-12, "热端力比例应等于 h_eq/h_real");
    assert!(
        (ratio - 1.0).abs() > 1e-3,
        "不调用新 API 时 H 型钢应按高度比例错，实际比例 {ratio}"
    );
}

// ---------------------------------------------------------------------------
// 4. 无温度梯度：新入口只写温度状态，刚度/位移逐位不变
// ---------------------------------------------------------------------------

#[test]
fn explicit_depth_without_gradient_is_bit_identical() {
    let (b, h) = (0.2, 0.4);
    let (a, iy) = rect_props(b, h);
    let iz = iy;
    let j = 2.0e-4;

    let with_h = cantilever(a, iy, iz, j, Some(h), 0.0);
    let without = cantilever(a, iy, iz, j, None, 0.0);

    // 端部横向力使位移/端力非零（不是"零 vs 零"）
    assert!(
        with_h.displacements.iter().any(|v| v.abs() > 1e-9),
        "悬臂端部力应产生非零位移"
    );
    assert_bits_eq(
        &with_h.displacements,
        &without.displacements,
        "零梯度：设置 h 不应改变位移",
    );
    assert_bits_eq(
        local_forces(&with_h),
        local_forces(&without),
        "零梯度：设置 h 不应改变端力",
    );
}

// ---------------------------------------------------------------------------
// 5. 非法高度：≤0 / NaN / ±Infinity → INVALID_MODEL
// ---------------------------------------------------------------------------

#[test]
fn invalid_depths_are_rejected() {
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut el = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 1e-4, 1e-4);
        match el.set_section_depth(bad) {
            Err(FemError::Invalid(msg)) => {
                assert!(msg.contains("截面高度"), "错误消息应说清是截面高度：{msg}");
            }
            other => panic!("depth = {bad} 应显式拒绝，实际 {other:?}"),
        }
    }
    // 合法值不被拒绝
    let mut el = Frame3D::new(1, [1, 2], E, NU, 0.01, 1e-4, 1e-4, 1e-4);
    el.set_section_depth(0.4).unwrap();
    assert_eq!(el.section_depth, Some(0.4));
}

// ---------------------------------------------------------------------------
// 6. 壳 / 桁架 / 2D 框架：显式 NOT_IMPLEMENTED（不静默忽略）
// ---------------------------------------------------------------------------

#[test]
fn elements_without_section_depth_reject_it() {
    let mut shell = Shell4::new(1, [1, 2, 3, 4], E, NU, 0.1);
    match shell.set_section_depth(0.2) {
        Err(FemError::NotImplemented(msg)) => {
            // 消息应说明壳不需要（板厚已由构造给出）
            assert!(
                msg.contains("板厚") && msg.contains("addShell4"),
                "壳的拒绝消息应说明板厚已在 addShell4 给出：{msg}"
            );
        }
        other => panic!("Shell4 应显式拒绝截面高度，实际 {other:?}"),
    }

    let mut truss = Truss::new(1, [1, 2], E, 0.01, 3);
    match truss.set_section_depth(0.2) {
        Err(FemError::NotImplemented(_)) => {}
        other => panic!("Truss 应显式拒绝截面高度，实际 {other:?}"),
    }

    let mut f2 = Frame2D::new(1, [1, 2], E, 0.01, 1e-4);
    match f2.set_section_depth(0.2) {
        Err(FemError::NotImplemented(_)) => {}
        other => panic!("Frame2D 应显式拒绝本入口，实际 {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 7. 重复调用覆盖旧值（与 builder 逐位一致）
// ---------------------------------------------------------------------------

#[test]
fn set_section_depth_overwrites_previous_value() {
    let (b, h) = (0.2, 0.4);
    let (a, iy) = rect_props(b, h);
    let iz = iy;
    let j = 2.0e-4;

    // 先给错误高度，再覆盖为真实高度 ⇒ 结果应与直接给真实高度一致
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [L, 0.0, 0.0]).unwrap();
    let mut el = Frame3D::new(1, [1, 2], E, NU, a, iz, iy, j)
        .with_thermal_expansion(ALPHA)
        .with_temperature(0.0, DT_G);
    el.set_section_depth(0.8).unwrap();
    el.set_section_depth(h).unwrap();
    model.add_element(Box::new(el)).unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[0, 1, 2]).unwrap();
    let overwritten = solve_linear(&model, &Loads::new()).unwrap();

    let direct = propped(a, iy, iz, j, Some(h), 0.0, DT_G);
    assert_bits_eq(
        &overwritten.displacements,
        &direct.displacements,
        "覆盖后：位移应与直接设置一致",
    );
    assert_bits_eq(
        local_forces(&overwritten),
        local_forces(&direct),
        "覆盖后：端力应与直接设置一致",
    );
}

// ---------------------------------------------------------------------------
// 8. H 型钢 + Iyz 耦合：新 API 与缩放补偿仍一致（1e-12）
// ---------------------------------------------------------------------------

#[test]
fn i_section_with_iyz_matches_gradient_scaling() {
    let (b, tf, tw, h) = (0.2, 0.012, 0.008, 0.4);
    let (a, iy, h_eq) = h_props(b, tf, tw, h);
    let iz = 1.5e-5;
    let iyz = 0.2e-5; // 耦合弯曲；需满足 Iy·Iz > Iyz²
    let j = 2.0e-4;

    let new_api = propped(a, iy, iz, j, Some(h), iyz, DT_G);
    let dt_scaled = DT_G * h_eq / h;
    let compensated = propped(a, iy, iz, j, None, iyz, dt_scaled);

    assert_rel_all(
        &new_api.displacements,
        &compensated.displacements,
        1e-12,
        "H 型钢 + Iyz：新 API vs 缩放补偿 — 位移",
    );
    assert_rel_all(
        local_forces(&new_api),
        local_forces(&compensated),
        1e-12,
        "H 型钢 + Iyz：新 API vs 缩放补偿 — 端力",
    );
}
