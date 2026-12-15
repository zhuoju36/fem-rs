//! **温度荷载的解析对拍**（frame2d / frame3d / shell4）。
//!
//! 温度产生的是**约束应变（初应变）**，不是外力：
//!
//! ```text
//!   均匀升温 Δt：自由应变 ε0 = α·Δt   ⇒ 受约束时 N = −EA·α·Δt（压）
//!   温度梯度 ΔT：自由曲率 κ0 = ∓α·ΔT/h ⇒ 受约束时 M = ∓EI·α·ΔT/h
//! ```
//!
//! 每个算例都与解析解比较（相对误差，除注明外 `< 1e-12`）。符号约定见各单元
//! 模块文档"温度荷载"一节；本文件同时覆盖：
//!
//! 1. 两端固定杆均匀升温 → 轴力 `N = −EA·α·Δt`；
//! 2. 一端固定一端自由 → `u = α·Δt·L`，内力 ≡ 0（**没约束就没有力**）；
//! 3. 两端固定梁温度梯度 → 端弯矩（2D `local[2]`、3D `M_y = −local[4]`）；
//! 4. 简支梁温度梯度 → 跨中挠度（`κ0` 的二阶积分）；
//! 5. shell4 四边固定均匀升温 → 膜应力 `σ = −E·α·Δt/(1−ν)`；
//! 6. 温度 + 外力叠加（线性）；
//! 7. 零温度与无温度实现**逐位一致**（`to_bits`）；
//! 8. 不支持温度的单元（桁架）显式报 `NOT_IMPLEMENTED`。

use fem_core::analysis::{solve_linear, ElementForces, LinearResult, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::model::Model;

// ---------------------------------------------------------------------------
// 断言辅助
// ---------------------------------------------------------------------------

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.9e}，期望 {expected:.9e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// `|actual| <= tol·scale`（用于期望为 0 的量，显式给出量级参考 `scale`）。
fn assert_zero(actual: f64, scale: f64, tol: f64, what: &str) {
    assert!(
        actual.abs() <= tol * scale.abs(),
        "{what}: 实际 {actual:.9e}，应 ≈ 0（量级 {scale:.3e}，容差 {tol:.1e}）"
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

fn one_element_forces(r: &LinearResult) -> &ElementForces {
    assert_eq!(r.element_forces.len(), 1, "本算例应只有 1 个单元");
    &r.element_forces[0]
}

fn ctx2d<'a>(coords: &'a [[f64; 3]; 2], u: &'a [f64]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: &[0, 1, 2, 3, 4, 5],
    }
}

fn ctx3d<'a>(coords: &'a [[f64; 3]; 2], u: &'a [f64]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    }
}

// ---------------------------------------------------------------------------
// 1. 两端固定杆均匀升温：N = −EA·α·Δt（压力），反力精确
// ---------------------------------------------------------------------------

#[test]
fn frame2d_fixed_bar_uniform_temperature() {
    let (e, a, alpha, dt, l) = (200e9, 0.01, 1.2e-5, 50.0, 4.0);
    let n0 = e * a * alpha * dt;

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, 1.0e-4)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[0, 1, 2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;

    // local[0] 是节点 1 作用在单元上的轴力端力（+x），故 N = −local[0]。
    assert_rel(-local[0], -n0, 1e-12, "两端固定杆轴力 N");
    assert_rel(local[0], n0, 1e-12, "local[0] = +EAαΔt");
    assert_rel(local[3], -n0, 1e-12, "local[3] = −EAαΔt");
    // 位移全为 0（两端固定）
    assert_zero(r.displacements[0], n0, 1e-15, "固定端位移1");
    assert_zero(r.displacements[3], n0, 1e-15, "固定端位移2");

    // 反力：左支座 +x、右支座 −x（约束热膨胀），合力为零
    assert_rel(r.reactions[0], n0, 1e-12, "左支座反力");
    assert_rel(r.reactions[3], -n0, 1e-12, "右支座反力");
    assert_zero(r.reactions[0] + r.reactions[3], n0, 1e-15, "反力合力");
}

#[test]
fn frame3d_fixed_bar_uniform_temperature() {
    let (e, nu, a, iy, iz, j, alpha, dt, l) =
        (200e9, 0.3, 0.01, 1e-4, 1e-4, 2e-4, 1.2e-5, 35.0, 3.0);
    let n0 = e * a * alpha * dt;

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    assert_rel(-local[0], -n0, 1e-12, "3D 固定杆轴力 N");
    assert_rel(local[6], -n0, 1e-12, "3D local[6]");
    assert_rel(r.reactions[0], n0, 1e-12, "3D 左支座反力");
    assert_rel(r.reactions[6], -n0, 1e-12, "3D 右支座反力");
}

// ---------------------------------------------------------------------------
// 2. 一端固定一端自由：u = α·Δt·L，内力 ≡ 0（没约束就没有力）
// ---------------------------------------------------------------------------

#[test]
fn frame2d_free_bar_uniform_temperature() {
    let (e, a, alpha, dt, l) = (200e9, 0.01, 1.2e-5, 50.0, 4.0);
    let n0 = e * a * alpha * dt;

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, 1.0e-4)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap(); // 只固定节点 1

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;

    // 自由端轴向位移 = α·Δt·L
    assert_rel(r.displacements[3], alpha * dt * l, 1e-12, "自由端伸长");
    // 内力为零（相对 EAαΔt 的 1e-12 量级）
    assert_zero(local[0], n0, 1e-12, "自由杆 local[0]");
    assert_zero(local[3], n0, 1e-12, "自由杆 local[3]");
    // 固定端反力也为零
    assert_zero(r.reactions[0], n0, 1e-12, "自由杆固定端反力");
}

#[test]
fn frame3d_free_bar_uniform_temperature() {
    let (e, nu, a, iy, iz, j, alpha, dt, l) =
        (200e9, 0.3, 0.01, 1e-4, 1e-4, 2e-4, 1.2e-5, 35.0, 3.0);
    let n0 = e * a * alpha * dt;

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    assert_rel(r.displacements[6], alpha * dt * l, 1e-12, "3D 自由端伸长");
    assert_zero(local[0], n0, 1e-12, "3D 自由杆 local[0]");
    assert_zero(local[6], n0, 1e-12, "3D 自由杆 local[6]");
}

// ---------------------------------------------------------------------------
// 3. 两端固定梁温度梯度：端弯矩
//    2D：local[2] = −EI·α·ΔT/h（M₁ = −local[2] = +EI·α·ΔT/h，下缘受拉）
//    3D：M_y = −local[4] = −EIy·α·ΔT/h（右手定则 +y）
// ---------------------------------------------------------------------------

#[test]
fn frame2d_fixed_fixed_gradient_end_moment() {
    let (e, b, h, l) = (200e9, 0.3, 0.5, 6.0);
    let a = b * h;
    let i = b * h * h * h / 12.0;
    let (alpha, dt) = (1.2e-5, 20.0);
    let m0 = e * i * alpha * dt / h;

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, i)
                .with_thermal_expansion(alpha)
                .with_temperature(0.0, dt)
                .with_section_depth(h),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[0, 1, 2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // 闭式：f_th(θ1) = +EI·α·ΔT/h ⇒ f_int(θ1) = −EI·α·ΔT/h
    assert_rel(local[2], -m0, 1e-12, "2D local[2]（端力矩）");
    assert_rel(local[5], m0, 1e-12, "2D local[5]（端力矩）");
    // 物理端弯矩（下缘受拉为正）：M₁ = −local[2] = +EIαΔT/h
    assert_rel(-local[2], m0, 1e-12, "2D 左端物理弯矩 M₁");
    // 无轴力、无横力
    assert_zero(local[0], m0, 1e-15, "2D 梯度无轴力");
    assert_zero(local[1], m0 / l, 1e-14, "2D 左端剪力");
    assert_zero(local[4], m0 / l, 1e-14, "2D 右端剪力");
}

#[test]
fn frame2d_gradient_derives_rectangular_depth() {
    // 不给 with_section_depth：内核按 h = sqrt(12·I/A) 反算（矩形精确）
    let (e, b, h, l) = (200e9, 0.3, 0.5, 6.0);
    let a = b * h;
    let i = b * h * h * h / 12.0;
    let (alpha, dt) = (1.2e-5, 20.0);
    let m0 = e * i * alpha * dt / h;

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame2D::new(1, [1, 2], e, a, i)
                .with_thermal_expansion(alpha)
                .with_temperature(0.0, dt),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2]).unwrap();
    model.fix(2, &[0, 1, 2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    assert_rel(
        one_element_forces(&r).local[2],
        -m0,
        1e-12,
        "反算 h 后的端力矩",
    );
}

#[test]
fn frame3d_fixed_fixed_gradient_end_moment() {
    let (e, nu, b, h, l) = (200e9, 0.3, 0.3, 0.5, 6.0);
    let a = b * h;
    let iy = h * b * b * b / 12.0; // SAP2000：弱轴 2 (v)
    let iz = b * h * h * h / 12.0; // SAP2000：强轴 3 (w)，高度 h 沿 v(+Z)
    let j = 2.0e-4;
    let (alpha, dt) = (1.2e-5, 20.0);
    let m0 = e * iz * alpha * dt / h;

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
                .with_thermal_expansion(alpha)
                .with_temperature(0.0, dt)
                .with_section_depth(h),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // 温度梯度沿 +v：k_w0 = -αΔT/h，f_th(rw1) = +EIzαΔT/h ⇒ f_int(rw1) = -EIzαΔT/h
    assert_rel(local[5], -m0, 1e-12, "3D local[5] (Mw1)");
    assert_rel(local[11], m0, 1e-12, "3D local[11] (Mw2)");
    // 全局节点 1 绕 +Y 弯矩（w = -Y）：M_Y = -local[5] = +EIzαΔT/h
    assert_rel(-local[5], m0, 1e-12, "3D M_Y = -local[5]");
    // Iyz = 0 ⇒ 无绕 v 的端弯矩
    assert_zero(local[4], m0, 1e-15, "3D local[4]（Iyz=0）");
}

/// `Iyz ≠ 0`：热曲率（沿 +v）通过耦合产生 `M_v = ±E·Iyz·α·ΔT/h`。
#[test]
fn frame3d_gradient_with_iyz_produces_coupled_moment() {
    let (e, nu, b, h, l): (f64, f64, f64, f64, f64) = (200e9, 0.3, 0.3, 0.5, 6.0);
    let a = b * h;
    let iy = h * b * b * b / 12.0;
    let iz = b * h * h * h / 12.0;
    let iyz = 0.1 * iy.min(iz); // 小耦合，保证 Iy·Iz > Iyz²
    let j = 2.0e-4;
    let (alpha, dt) = (1.2e-5, 20.0);
    let k_w0 = -alpha * dt / h;
    let m_w = e * iz * k_w0;
    let m_v = e * iyz * k_w0;

    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)
                .with_iyz(iyz)
                .with_thermal_expansion(alpha)
                .with_temperature(0.0, dt)
                .with_section_depth(h),
        ))
        .unwrap();
    model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    model.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let local = &one_element_forces(&r).local;
    // f_th(rw1) = -m_w ⇒ f_int(rw1) = +m_w；f_th(rv1) = +m_v ⇒ f_int(rv1) = -m_v
    assert_rel(local[5], m_w, 1e-12, "耦合 local[5] (Mw1)");
    assert_rel(local[4], -m_v, 1e-12, "耦合 local[4] (Mv1)");
    assert_rel(local[11], -m_w, 1e-12, "耦合 local[11] (Mw2)");
    assert_rel(local[10], m_v, 1e-12, "耦合 local[10] (Mv2)");
}

// ---------------------------------------------------------------------------
// 4. 简支梁温度梯度：跨中挠度（自由曲率的二阶积分）
//    v(x) = (κ0/2)(x² − Lx)，κ0 = −α·ΔT/h ⇒ v_mid = +α·ΔT·L²/(8h)
// ---------------------------------------------------------------------------

#[test]
fn frame2d_simply_supported_gradient_midspan() {
    let (e, b, h, l) = (200e9, 0.3, 0.5, 6.0);
    let a = b * h;
    let i = b * h * h * h / 12.0;
    let (alpha, dt) = (1.2e-5, 20.0);
    // κ0 = −α·ΔT/h；v_mid = −κ0·L²/8 = +α·ΔT·L²/(8h)（上热下冷 ⇒ 向上拱）
    let v_mid = alpha * dt * l * l / (8.0 * h);

    let mut model = Model::new(3);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l / 2.0, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, 0.0, 0.0]).unwrap();
    let el = |id: u32, ns: [u32; 2]| {
        Frame2D::new(id, ns, e, a, i)
            .with_thermal_expansion(alpha)
            .with_temperature(0.0, dt)
            .with_section_depth(h)
    };
    model.add_element(Box::new(el(1, [1, 2]))).unwrap();
    model.add_element(Box::new(el(2, [2, 3]))).unwrap();
    // 简支：左端铰（u,v），右端滚轴（v）；转动自由
    model.fix(1, &[0, 1]).unwrap();
    model.fix(3, &[1]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    // 节点 2（跨中，位置 1）竖向分量 = 1*3+1 = 4
    assert_rel(r.displacements[4], v_mid, 1e-12, "简支梁跨中挠度");
    // 简支 ⇒ 无竖向反力（纯弯曲、无外载）
    let m0 = e * i * alpha * dt / h;
    assert_zero(r.reactions[1], m0 / l, 1e-12, "左端竖向反力");
    assert_zero(r.reactions[7], m0 / l, 1e-12, "右端竖向反力");
    // 曲率 = 自由曲率：单元端力弯矩 ≈ 0
    for ef in &r.element_forces {
        assert_zero(ef.local[2], e * i * alpha * dt / h, 1e-12, "单元左端弯矩");
        assert_zero(ef.local[5], e * i * alpha * dt / h, 1e-12, "单元右端弯矩");
    }
}

// ---------------------------------------------------------------------------
// 5. shell4 四边固定均匀升温：膜应力 σ = −E·α·Δt/(1−ν)
// ---------------------------------------------------------------------------

#[test]
fn shell4_fixed_plate_uniform_temperature_membrane_stress() {
    let (e, nu, t, alpha, dt) = (200e9, 0.3, 0.2, 1.2e-5, 30.0);
    let (aa, bb) = (2.0, 1.5);
    let coords = [
        [0.0, 0.0, 0.0],
        [aa, 0.0, 0.0],
        [aa, bb, 0.0],
        [0.0, bb, 0.0],
    ];
    let el = Shell4::new(1, [1, 2, 3, 4], e, nu, t)
        .with_thermal_expansion(alpha)
        .with_temperature(dt, 0.0);

    let mut model = Model::new(6);
    for (i, c) in coords.iter().enumerate() {
        model.add_node(i as u32 + 1, *c).unwrap();
    }
    model.add_element(Box::new(el.clone())).unwrap();
    // 四边固定 = 单单元的全部节点全约束
    for i in 1..=4u32 {
        model.fix(i, &[0, 1, 2, 3, 4, 5]).unwrap();
    }

    let r = solve_linear(&model, &Loads::new()).unwrap();
    for (i, &u) in r.displacements.iter().enumerate() {
        assert_zero(u, alpha * dt * aa, 1e-15, &format!("全固定位移[{i}]"));
    }

    let dof_index: Vec<usize> = (0..24).collect();
    let ctx = ElemCtx {
        coords: &coords,
        u: &r.displacements,
        dof_index: &dof_index,
    };
    let sig = el.membrane_stress(&ctx).unwrap();
    assert_eq!(sig.len(), 4);
    let expect = -e * alpha * dt / (1.0 - nu);
    for (k, s) in sig.iter().enumerate() {
        assert_rel(s[0], expect, 1e-9, &format!("Gauss{k} σxx"));
        assert_rel(s[1], expect, 1e-9, &format!("Gauss{k} σyy"));
        assert_zero(s[2], expect.abs(), 1e-9, &format!("Gauss{k} σxy"));
    }
}

/// shell4 温度梯度：全固定矩形板的热弯矩反力（闭式对拍）。
///
/// 自由曲率 `κ0 = α·ΔT/t·[1,1,0]` ⇒ 热弯矩 `M0 = Db·κ0`
/// （`M0x = M0y = E·α·ΔT·t²/(12(1−ν))`）。全固定时 `f_int = −f_th`，
/// 而 `f_th = ∫Bbᵀ·M0 dA`。对矩形单元，`∫∂N_i/∂x dA = ξ_i·H/2`、
/// `∫∂N_i/∂y dA = η_i·W/2`，故反力（节点力矩）闭式为
///
/// ```text
///   R(θx_i) = +M0·η_i·W/2 ,    R(θy_i) = −M0·ξ_i·H/2
/// ```
///
/// （`W/H` 为矩形两向边长，`ξ_i/η_i` 为节点局部参数符号）。这直接检验
/// `Bb`、`Db`、Gauss 积分与符号约定，误差可到机器精度。
#[test]
fn shell4_fixed_plate_gradient_thermal_moment() {
    let (e, nu, t, alpha, dt) = (200e9, 0.3, 0.1, 1.2e-5, 40.0);
    let (w, hgt) = (2.0, 1.0); // 局部 x / y 向边长
    let m0 = e * alpha * dt * t * t / (12.0 * (1.0 - nu));

    let coords = [
        [0.0, 0.0, 0.0],
        [w, 0.0, 0.0],
        [w, hgt, 0.0],
        [0.0, hgt, 0.0],
    ];
    let mut model = Model::new(6);
    for (i, c) in coords.iter().enumerate() {
        model.add_node(i as u32 + 1, *c).unwrap();
    }
    model
        .add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], e, nu, t)
                .with_thermal_expansion(alpha)
                .with_temperature(0.0, dt),
        ))
        .unwrap();
    for i in 1..=4u32 {
        model.fix(i, &[0, 1, 2, 3, 4, 5]).unwrap();
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();

    // 局部 x 沿 1→2（全局 +x）、局部 y 沿 2→3（全局 +y），故局部/全局转动分量一致
    const XI: [f64; 4] = [-1.0, 1.0, 1.0, -1.0];
    const ETA: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];
    for i in 0..4 {
        let pos = i * 6;
        // 平移反力为 0（纯热弯曲，无膜力）
        for c in 0..3 {
            assert_zero(
                r.reactions[pos + c],
                m0,
                1e-14,
                &format!("节点{i} 平移反力[{c}]"),
            );
        }
        assert_rel(
            r.reactions[pos + 3],
            m0 * ETA[i] * w / 2.0,
            1e-12,
            &format!("节点{i} θx 反力"),
        );
        assert_rel(
            r.reactions[pos + 4],
            -m0 * XI[i] * hgt / 2.0,
            1e-12,
            &format!("节点{i} θy 反力"),
        );
        // M0xy = 0 ⇒ θz 反力为 0（钻孔自由度无热荷载）
        assert_zero(r.reactions[pos + 5], m0, 1e-14, &format!("节点{i} θz 反力"));
    }
}

// ---------------------------------------------------------------------------
// 6. 温度 + 外力叠加：线性
// ---------------------------------------------------------------------------

#[test]
fn thermal_plus_external_load_superposition() {
    let (e, a, i, alpha, dt, l) = (200e9, 0.01, 1.0e-4, 1.2e-5, 40.0, 5.0);
    let p = 1234.5; // 自由端向下集中力

    let build = |temp: bool, load: bool| -> LinearResult {
        let mut model = Model::new(3);
        model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        model.add_node(2, [l, 0.0, 0.0]).unwrap();
        let mut el = Frame2D::new(1, [1, 2], e, a, i);
        if temp {
            el = el.with_thermal_expansion(alpha).with_temperature(dt, 0.0);
        }
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2]).unwrap();
        let mut loads = Loads::new();
        if load {
            loads.insert((2, 1), -p);
        }
        solve_linear(&model, &loads).unwrap()
    };

    let both = build(true, true);
    let temp = build(true, false);
    let load = build(false, true);

    let scale_u = both
        .displacements
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    for k in 0..both.displacements.len() {
        let sum = temp.displacements[k] + load.displacements[k];
        assert!(
            (both.displacements[k] - sum).abs() <= 1e-12 * scale_u,
            "位移叠加[{k}]：{} vs {} + {} = {}",
            both.displacements[k],
            temp.displacements[k],
            load.displacements[k],
            sum
        );
    }
    let scale_f = both.element_forces[0]
        .local
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-30);
    for k in 0..both.element_forces[0].local.len() {
        let sum = temp.element_forces[0].local[k] + load.element_forces[0].local[k];
        assert!(
            (both.element_forces[0].local[k] - sum).abs() <= 1e-12 * scale_f,
            "端力叠加[{k}]：{} vs {}",
            both.element_forces[0].local[k],
            sum
        );
    }
}

// ---------------------------------------------------------------------------
// 7. 零温度退化：与不带温度的实现逐位一致（to_bits）
// ---------------------------------------------------------------------------

#[test]
fn zero_temperature_is_bit_identical_to_no_temperature() {
    let alpha = 1.2e-5;
    let l = 3.0;

    // ---- Frame2D ----
    {
        let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
        let u = [1e-4, -2e-4, 3e-5, 4e-4, 5e-5, -6e-5];
        let c = ctx2d(&coords, &u);
        let base = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4).with_udl(7.0);
        let zero = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4)
            .with_udl(7.0)
            .with_thermal_expansion(alpha)
            .with_temperature(0.0, 0.0);
        let (k0, f0) = base.tangent(&c).unwrap();
        let (k1, f1) = zero.tangent(&c).unwrap();
        assert_bits_eq(&k0, &k1, "frame2d 零温度刚度");
        assert_bits_eq(&f0, &f1, "frame2d 零温度内力");
        assert_bits_eq(
            &base.equivalent_nodal_loads(&c).unwrap(),
            &zero.equivalent_nodal_loads(&c).unwrap(),
            "frame2d 零温度等效荷载",
        );
    }

    // ---- Frame3D ----
    {
        let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0]];
        let u: Vec<f64> = (0..12).map(|i| (i as f64 + 1.0) * 1e-5).collect();
        let c = ctx3d(&coords, &u);
        let base = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-4, 1e-4, 2e-4).with_udl(5.0, -3.0);
        let zero = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-4, 1e-4, 2e-4)
            .with_udl(5.0, -3.0)
            .with_thermal_expansion(alpha)
            .with_temperature(0.0, 0.0);
        let (k0, f0) = base.tangent(&c).unwrap();
        let (k1, f1) = zero.tangent(&c).unwrap();
        assert_bits_eq(&k0, &k1, "frame3d 零温度刚度");
        assert_bits_eq(&f0, &f1, "frame3d 零温度内力");
        assert_bits_eq(
            &base.equivalent_nodal_loads(&c).unwrap(),
            &zero.equivalent_nodal_loads(&c).unwrap(),
            "frame3d 零温度等效荷载",
        );
    }

    // ---- Shell4 ----
    {
        let coords = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let u: Vec<f64> = (0..24).map(|i| (i as f64 + 1.0) * 1e-6).collect();
        let dof: Vec<usize> = (0..24).collect();
        let c = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dof,
        };
        let base = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_pressure(-123.0);
        let zero = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1)
            .with_pressure(-123.0)
            .with_thermal_expansion(alpha)
            .with_temperature(0.0, 0.0);
        let (k0, f0) = base.tangent(&c).unwrap();
        let (k1, f1) = zero.tangent(&c).unwrap();
        assert_bits_eq(&k0, &k1, "shell4 零温度刚度");
        assert_bits_eq(&f0, &f1, "shell4 零温度内力");
        assert_bits_eq(
            &base.equivalent_nodal_loads(&c).unwrap(),
            &zero.equivalent_nodal_loads(&c).unwrap(),
            "shell4 零温度等效荷载",
        );
    }
}

/// 只设 α、不设温度时同样逐位一致。
#[test]
fn alpha_only_is_bit_identical() {
    let coords = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let u = [1e-4, 2e-4, 3e-5, 4e-4, 5e-5, 6e-5];
    let c = ctx2d(&coords, &u);
    let base = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4);
    let with_alpha = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4).with_thermal_expansion(1.2e-5);
    let (k0, f0) = base.tangent(&c).unwrap();
    let (k1, f1) = with_alpha.tangent(&c).unwrap();
    assert_bits_eq(&k0, &k1, "仅设 α 的刚度");
    assert_bits_eq(&f0, &f1, "仅设 α 的内力");
}

// ---------------------------------------------------------------------------
// 8. 不支持温度的单元显式报错 / 非法参数
// ---------------------------------------------------------------------------

#[test]
fn unsupported_elements_reject_temperature() {
    let mut truss = Truss::new(1, [1, 2], 200e9, 0.01, 2);
    match truss.set_thermal_expansion(1.2e-5) {
        Err(FemError::NotImplemented(_)) => {}
        other => panic!("Truss 应显式拒绝温度荷载，实际 {other:?}"),
    }
    match truss.set_temperature(10.0, 0.0) {
        Err(FemError::NotImplemented(_)) => {}
        other => panic!("Truss 应显式拒绝温度荷载，实际 {other:?}"),
    }
}

#[test]
fn invalid_temperature_parameters_are_rejected() {
    let mut f = Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-4);
    assert!(f.set_thermal_expansion(f64::NAN).is_err());
    assert!(f.set_temperature(f64::INFINITY, 0.0).is_err());
    let mut s = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    assert!(s.set_temperature(0.0, f64::NAN).is_err());

    // 有梯度但无法反算截面高度（I = 0）⇒ 显式报错，不静默假设
    let bad = Frame2D::new(1, [1, 2], 200e9, 0.01, 0.0)
        .with_thermal_expansion(1.2e-5)
        .with_temperature(0.0, 10.0);
    let coords = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    let u = [0.0; 6];
    let c = ctx2d(&coords, &u);
    assert!(bad.tangent(&c).is_err(), "I=0 + 梯度应显式报错");
}
