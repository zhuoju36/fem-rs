//! **节点弹簧（弹性支座）在各分析入口的验收测试**。
//!
//! 背景缺陷：`nonlinear::solve_static_nonlinear` 的 Newton 装配只遍历单元
//! （`Σ f_int`），而 `Model::add_spring` 的刚度只在 `analysis::solve_linear` 里
//! 加对角 —— 非线性分析里弹簧被静默忽略（模型变成"没有那个支座"）。
//! 本文件逐入口验收弹簧是否真正进入方程：
//!
//! 1. 非线性 + 端部弹簧：`u = P/(k + 3EI/L³)`，且与线性路径一致；
//! 2. 非线性 + 弹簧 + 大位移：弹簧力 `k·u`，且与"弹簧换成 Link 单元"一致
//!    （两条独立建模路径必须给同一答案 —— 最强判据）；
//! 3. 弹簧 + 指定位移同一自由度 ⇒ 仍 `INVALID_MODEL`（不因非线性路径放松）；
//! 4. 屈曲 + 弹簧：临界荷载因弹簧提高，与"弹簧换成侧向 Link"一致；
//! 5. 模态 + 弹簧：`ω = sqrt((k_beam + k_spring)/m)` 与手算一致；
//! 6. 时程 + 弹簧：强阻尼静力极限趋近"线性 + 弹簧"静力解；
//! 7. P-Δ / 弧长法：弹簧刚度与弹簧力均纳入（零轴力 P-Δ = 线性）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::link::Link;
use fem_core::element::truss::Truss;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

fn rel_err(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-300)
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = rel_err(actual, expected);
    assert!(
        e <= tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {e:.3e} > {tol:.1e}"
    );
}

fn nl_opts(load_steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        max_iter: 50,
        ..Default::default()
    }
}

/// 2D 悬臂梁（线性 Frame2D）：节点 1 固定，节点 2 自由，末端竖向（分量 1）弹簧。
fn cantilever_2d_with_tip_spring(k: f64) -> (Model, f64, f64) {
    let (e, a, i, l) = (200e9, 0.01, 1e-3, 5.0);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], e, a, i)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_spring(2, 1, k).unwrap();
    (m, 3.0 * e * i / (l * l * l), l)
}

// ---------------------------------------------------------------------------
// 1. 非线性 + 端部弹簧：解析解 + 与线性路径一致
// ---------------------------------------------------------------------------
#[test]
fn nonlinear_tip_spring_matches_series_stiffness_and_linear_path() {
    let k = 1.0e7;
    let p = 1.0e3;
    let (m, kb, _) = cantilever_2d_with_tip_spring(k);
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    // 解析：弹簧与悬臂串联 ⇒ u = P/(k + 3EI/L³)
    let expected = -p / (k + kb);

    let linear = solve_linear(&m, &loads).unwrap();
    assert_rel(linear.displacements[4], expected, 1e-12, "线性位移");
    assert_rel(
        linear.spring_forces[4],
        k * expected,
        1e-12,
        "线性弹簧力 k·u",
    );

    let nl = solve_static_nonlinear(&m, &loads, &nl_opts(4)).unwrap();
    assert!(nl.converged);
    assert_rel(
        nl.displacements[4],
        expected,
        1e-9,
        "非线性位移 = P/(k+3EI/L³)",
    );
    // 与线性路径同模型结果一致
    for d in 0..m.n_dofs() {
        assert_rel(
            nl.displacements[d],
            linear.displacements[d],
            1e-12,
            &format!("位移自由度 {d} 与线性一致"),
        );
    }
    // 弹簧力 = k·u（结构→地面），反力 = −k·u（地面→结构）
    assert_rel(
        nl.spring_forces[4],
        k * nl.displacements[4],
        1e-12,
        "spring_forces = k·u",
    );
    assert_rel(
        nl.reactions[4],
        -nl.spring_forces[4],
        1e-9,
        "reactions = −spring_forces",
    );
    // 结构整体平衡：固定端竖向反力 + 弹簧反力 = P
    assert_rel(nl.reactions[1] + nl.reactions[4], p, 1e-9, "Σ反力 = P");
    // 线性路径的系数 −EA 不该出现：这里确认数值确实比无弹簧大
    let u_no_spring = -p / kb;
    assert!(nl.displacements[4].abs() < u_no_spring.abs());
}

// ---------------------------------------------------------------------------
// 2. 非线性 + 弹簧 + 大位移；与"弹簧换成 Link"逐位对拍（最强判据）
// ---------------------------------------------------------------------------
fn beam_3d_corot(ndf6: bool) -> Model {
    // ndf6 只用于可读性；3D 共旋梁必须是 6 自由度
    assert!(ndf6);
    let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.01, 1e-3, 1e-3, 2e-3, 5.0);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame3DCorotational::new(
        1,
        [1, 2],
        e,
        nu,
        a,
        iy,
        iz,
        j,
    )))
    .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m
}

#[test]
fn nonlinear_large_displacement_spring_matches_link() {
    let (e, iz, l) = (200e9, 1e-3, 5.0);
    let kb = 3.0 * e * iz / (l * l * l);
    let k = kb; // 弹簧与梁刚度同量级：弹簧承担约一半
                // 目标挠度约 10% 跨长：线性估计 P ≈ 0.1·L·(k + kb)
    let p = 0.1 * l * (k + kb);

    let mut loads = Loads::new();
    loads.insert((2, 1), -p); // 全局 Y 方向

    // ---- 模型 A：节点弹簧 ----
    let mut a = beam_3d_corot(true);
    a.add_spring(2, 1, k).unwrap();
    let ra = solve_static_nonlinear(&a, &loads, &nl_opts(20)).unwrap();
    assert!(ra.converged, "模型 A 未收敛");
    let u_a = ra.displacements[7];
    let spring_force = ra.spring_forces[7];
    // 挠度确实达到约 10%
    assert!(
        (u_a / l).abs() > 0.08,
        "大位移验收要求挠度约 10% 跨长，实际 {:.3}%",
        100.0 * (u_a / l).abs()
    );
    // 弹簧力 = k·u
    assert_rel(spring_force, k * u_a, 1e-9, "非线性弹簧力 = k·u");
    assert_rel(spring_force, ra.spring_forces[7], 1e-15, "self");

    // ---- 模型 B：把弹簧换成零长度 Link（全局 Y 向 k，另一端固结） ----
    let mut b = beam_3d_corot(true);
    b.add_node(3, [l, 0.0, 0.0]).unwrap();
    b.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
    b.add_element(Box::new(Link::new(1, 2, 3, [0.0, k, 0.0, 0.0, 0.0, 0.0])))
        .unwrap();
    let rb = solve_static_nonlinear(&b, &loads, &nl_opts(20)).unwrap();
    assert!(rb.converged, "模型 B（Link）未收敛");

    // 位移逐自由度一致（两条独立建模路径）
    for d in 0..12 {
        assert_rel(
            ra.displacements[d],
            rb.displacements[d],
            1e-9,
            &format!("弹簧 vs Link 位移自由度 {d}"),
        );
    }
    // Link 在结构节点（节点 2，即 Link 的节点 1）的横向端力 = +k·u = 节点弹簧力
    let link_index = 1; // 第二个单元
    assert_rel(
        rb.element_forces[link_index].local[1],
        spring_force,
        1e-9,
        "Link 端力 = 节点弹簧力 k·u",
    );
    assert_rel(
        rb.element_forces[link_index].local[1],
        rb.displacements[7] * k,
        1e-9,
        "Link 端力 = k·u（Link 自身）",
    );
    // 顺带确认几何非线性确实起作用：与线性解不同
    let lin = solve_linear(&a, &loads).unwrap();
    assert!(
        (ra.displacements[7] - lin.displacements[7]).abs() > 1e-3 * ra.displacements[7].abs(),
        "大位移结果应与线性解有可见差异（证明走的是几何非线性路径）"
    );
}

// ---------------------------------------------------------------------------
// 3. 弹簧 + 指定位移同一自由度 ⇒ INVALID_MODEL（两种顺序都拒绝）
// ---------------------------------------------------------------------------
#[test]
fn spring_and_prescribed_displacement_still_rejected() {
    let build = || {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [5.0, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(Frame2D::new(1, [1, 2], 200e9, 0.01, 1e-3)))
            .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m
    };
    // 先弹簧、后约束
    let mut m1 = build();
    m1.add_spring(2, 1, 1.0e7).unwrap();
    let e1 = m1.set_constraint(2, 1, 1e-3).unwrap_err();
    assert_eq!(e1.code(), "INVALID_MODEL");
    // 先约束、后弹簧
    let mut m2 = build();
    m2.set_constraint(2, 1, 1e-3).unwrap();
    let e2 = m2.add_spring(2, 1, 1.0e7).unwrap_err();
    assert_eq!(e2.code(), "INVALID_MODEL");
    // 非线性入口不会放松：合法的弹簧模型正常求解，冲突在建模层就被拦下
    let mut m3 = build();
    m3.add_spring(2, 1, 1.0e7).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -1e3);
    assert!(solve_static_nonlinear(&m3, &loads, &nl_opts(2)).is_ok());
}

// ---------------------------------------------------------------------------
// 4. 屈曲 + 弹簧：临界荷载提高，且与"侧向 Link"一致
// ---------------------------------------------------------------------------
fn column_3d(lateral_spring: Option<f64>, as_link: bool) -> Model {
    let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.01, 1e-3, 1e-3, 2e-3, 5.0);
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    // 悬臂柱：局部 x 沿全局 X，轴向荷载沿全局 X（分量 0），侧向弹簧沿全局 Y（分量 1）
    m.add_element(Box::new(Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)))
        .unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    if let Some(k) = lateral_spring {
        // 两个侧向平动分量都加弹簧：否则未加弹簧的等刚度平面会决定屈曲因子，
        // 整体临界荷载不会提高（这是"只约束一个平面"的物理必然，不是求解器问题）。
        if as_link {
            m.add_node(3, [l, 0.0, 0.0]).unwrap();
            m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.add_element(Box::new(Link::new(1, 2, 3, [0.0, k, k, 0.0, 0.0, 0.0])))
                .unwrap();
        } else {
            m.add_spring(2, 1, k).unwrap();
            m.add_spring(2, 2, k).unwrap();
        }
    }
    m
}

#[test]
fn buckling_with_lateral_spring_matches_link_and_increases_capacity() {
    let p_ref = 1.0e6;
    let mut loads = Loads::new();
    loads.insert((2, 0), -p_ref); // 轴向压力
    let opts = BucklingOptions {
        num_modes: 1,
        subspace_extra: 0,
        ..Default::default()
    };

    let no_spring = solve_buckling(&column_3d(None, false), &loads, &opts).unwrap();
    let k = 1.5e7; // 与柱弯曲刚度同量级
    let node = solve_buckling(&column_3d(Some(k), false), &loads, &opts).unwrap();
    let link = solve_buckling(&column_3d(Some(k), true), &loads, &opts).unwrap();

    assert!(no_spring.converged && node.converged && link.converged);
    // 侧向弹簧提高临界荷载
    assert!(
        node.factors[0] > 1.05 * no_spring.factors[0],
        "弹簧应显著提高临界荷载：无弹簧 λ={:.6e}，有弹簧 λ={:.6e}",
        no_spring.factors[0],
        node.factors[0]
    );
    // 与"弹簧换成侧向 Link"一致
    assert_rel(
        node.factors[0],
        link.factors[0],
        1e-9,
        "节点弹簧 vs 侧向 Link 的屈曲因子",
    );
    // 临界荷载 = λ·P_ref
    assert_rel(
        node.factors[0] * p_ref,
        link.factors[0] * p_ref,
        1e-9,
        "临界荷载",
    );
}

// ---------------------------------------------------------------------------
// 5. 模态 + 弹簧：ω = sqrt((k_beam + k_spring)/m)
// ---------------------------------------------------------------------------
#[test]
fn modal_with_spring_matches_sdof_hand_calculation() {
    let (e, a, l, m_mass, k_spring) = (200e9, 0.01, 5.0, 1000.0, 1.0e8);
    let k_beam = e * a / l; // 轴向杆：k = EA/L
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m_mass).unwrap();
    model.add_spring(2, 0, k_spring).unwrap();

    let opts = ModalOptions {
        num_modes: 1,
        subspace_extra: 2,
        ..Default::default()
    };
    let r = solve_modal(&model, &opts).unwrap();
    assert!(r.converged, "模态分析未收敛");

    let omega2 = (k_beam + k_spring) / m_mass;
    assert_rel(r.eigenvalues[0], omega2, 1e-9, "ω² = (k_beam + k_spring)/m");
    assert_rel(
        r.frequencies[0],
        omega2.sqrt() / (2.0 * std::f64::consts::PI),
        1e-9,
        "f = ω/(2π)",
    );

    // 去掉弹簧后频率必须变小 —— 证明弹簧真的改变了模态
    let mut no_spring = Model::new(1);
    no_spring.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    no_spring.add_node(2, [l, 0.0, 0.0]).unwrap();
    no_spring
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    no_spring.fix(1, &[0]).unwrap();
    no_spring.add_nodal_mass(2, 0, m_mass).unwrap();
    let r0 = solve_modal(&no_spring, &opts).unwrap();
    assert_rel(
        r0.eigenvalues[0],
        k_beam / m_mass,
        1e-9,
        "无弹簧 ω² = k_beam/m",
    );
    assert!(r.eigenvalues[0] > r0.eigenvalues[0]);
}

// ---------------------------------------------------------------------------
// 6. 时程 + 弹簧：强阻尼静力极限趋近"线性 + 弹簧"静力解
// ---------------------------------------------------------------------------
/// 单自由度轴向杆 + 端部弹簧 + 集中质量：`K = EA/L + k_spring`，`M = m`。
fn sdof_bar_with_spring(k_spring: f64) -> Model {
    let (e, a, l, m) = (200e9, 0.01, 5.0, 1000.0);
    let mut model = Model::new(1);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model
        .add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    model.fix(1, &[0]).unwrap();
    model.add_nodal_mass(2, 0, m).unwrap();
    model.add_spring(2, 0, k_spring).unwrap();
    model
}

#[test]
fn transient_with_spring_static_limit_matches_static_solution() {
    let k_spring = 1.0e8;
    let p = 1.0e3;
    let model = sdof_bar_with_spring(k_spring);
    let mut loads = Loads::new();
    loads.insert((2, 0), p);
    let stat = solve_linear(&model, &loads).unwrap();
    let u_stat = stat.displacements[1];
    let f_stat = stat.spring_forces[1];

    // SDOF：ω = sqrt((EA/L + k_spring)/m)；弹簧改变频率，模态路径必须包含它
    let modal = solve_modal(
        &model,
        &ModalOptions {
            num_modes: 1,
            subspace_extra: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let omega = modal.eigenvalues[0].max(0.0).sqrt();
    assert!(omega > 0.0 && omega.is_finite());
    let k_beam = 200e9 * 0.01 / 5.0;
    assert_rel(
        modal.eigenvalues[0],
        (k_beam + k_spring) / 1000.0,
        1e-9,
        "SDOF 模态 ω² = (k_beam + k_spring)/m",
    );

    let dt = 2.0 * std::f64::consts::PI / omega / 50.0;
    let steps = 600; // ≈ 12 个基本周期，临界阻尼下残余 < e^{−75}
    let patterns = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(p),
    }];
    let r = solve_transient(
        &model,
        &patterns,
        &TransientOptions {
            dt,
            steps,
            rayleigh_mass: 2.0 * omega, // ζ₁ = α/(2ω) = 1（临界阻尼）
            rayleigh_stiffness: 0.0,
            ..Default::default()
        },
    )
    .unwrap();

    let u_end = r.displacements.last().unwrap()[1];
    assert_rel(
        u_end,
        u_stat,
        1e-6,
        "时程强阻尼静力极限 = 线性静力位移（含弹簧）",
    );
    // 弹簧力历程：末态 = k·u，且 = 静力弹簧力
    let sf_end = r.spring_forces.last().unwrap()[1];
    assert_rel(sf_end, f_stat, 1e-6, "时程末态弹簧力 = 静力弹簧力");
    assert_rel(sf_end, k_spring * u_end, 1e-12, "时程弹簧力 = k·u(t)");
    // 时程结果形状自洽
    assert_eq!(r.spring_forces.len(), steps + 1);
    assert_eq!(r.time.len(), steps + 1);
}

// ---------------------------------------------------------------------------
// 7a. P-Δ + 弹簧：零轴力时退化为线性（含弹簧刚度与弹簧力）
// ---------------------------------------------------------------------------
#[test]
fn pdelta_with_spring_reduces_to_linear_and_reports_spring_force() {
    let k = 1.0e7;
    let p = 1.0e3;
    let (m, _, _) = cantilever_2d_with_tip_spring(k);
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let lin = solve_linear(&m, &loads).unwrap();
    let pd = solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap();
    assert!(pd.converged);
    for d in 0..m.n_dofs() {
        assert_rel(
            pd.displacements[d],
            lin.displacements[d],
            1e-12,
            &format!("零轴力 P-Δ 位移自由度 {d} = 线性"),
        );
    }
    assert_rel(
        pd.spring_forces[4],
        lin.spring_forces[4],
        1e-12,
        "P-Δ 弹簧力",
    );

    // 有轴压时弹簧力仍严格 = k·u（finalize 的直接口径）
    let mut loads2 = Loads::new();
    loads2.insert((2, 1), -p);
    loads2.insert((2, 0), -1.0e6);
    let pd2 = solve_p_delta(&m, &loads2, &PDeltaOptions::default()).unwrap();
    assert_rel(
        pd2.spring_forces[4],
        k * pd2.displacements[4],
        1e-12,
        "P-Δ 弹簧力 = k·u",
    );
    assert_rel(
        pd2.reactions[4],
        -pd2.spring_forces[4],
        1e-9,
        "P-Δ 反力 = −k·u",
    );
}

// ---------------------------------------------------------------------------
// 7b. 弧长法 + 弹簧：弹簧进入切线/残差，逐点给出 spring_forces
// ---------------------------------------------------------------------------
#[test]
fn arc_length_with_spring_reports_spring_forces_and_matches_linear() {
    let (e, a, i, l) = (200e9, 0.01, 1e-3, 5.0);
    let k = 1.0e7;
    let p = 1.0e3;
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    // 线性共旋（小荷载下等价于线性梁），保证路径严格线性、便于解析对拍
    m.add_element(Box::new(Frame2DCorotational::new(1, [1, 2], e, a, i)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.add_spring(2, 1, k).unwrap();
    let mut loads = Loads::new();
    loads.insert((2, 1), -p);

    let lin = solve_linear(&m, &loads).unwrap();
    let r = solve_arc_length(
        &m,
        &loads,
        &ArcLengthOptions {
            max_steps: 3,
            max_iter: 40,
            psi: 0.1,
            adaptive: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.path.len(), 4);
    // 线性路径：λ 与位移严格成比例；首步 λ = psi = 0.1
    for (idx, point) in r.path.iter().enumerate().skip(1) {
        let lam = point.load_factor;
        assert_rel(
            point.displacements[4],
            lam * lin.displacements[4],
            1e-8,
            &format!("弧长点 {idx} 位移 = λ·线性位移"),
        );
        assert_rel(
            point.spring_forces[4],
            k * point.displacements[4],
            1e-12,
            &format!("弧长点 {idx} 弹簧力 = k·u"),
        );
        assert_rel(
            point.reactions[4],
            -point.spring_forces[4],
            1e-8,
            &format!("弧长点 {idx} 反力 = −k·u"),
        );
    }
    assert_rel(
        r.final_spring_forces[4],
        r.path.last().unwrap().spring_forces[4],
        1e-15,
        "final_spring_forces = path.last().spring_forces",
    );
    assert_rel(
        r.final_spring_forces[4],
        k * r.path.last().unwrap().displacements[4],
        1e-12,
        "末态弹簧力 = k·u",
    );
    // 初始点：λ=0 ⇒ 弹簧力为 0
    assert_eq!(r.path[0].spring_forces[4], 0.0);
}

// ---------------------------------------------------------------------------
// 8. 弹簧挂在"无单元使用"的自由度上：仍必须进入非线性方程组
// ---------------------------------------------------------------------------
#[test]
fn nonlinear_spring_on_unused_dof_still_enters_system() {
    // ndf = 3 的轴向杆（Truss 只使用分量 0）：节点 2 的转动分量 2
    // 没有任何单元使用，但挂了转动弹簧 ⇒ 该自由度必须进入方程组。
    let (e, a, l, k_theta, moment) = (200e9, 0.01, 5.0, 5.0e6, 1.0e3);
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [l, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], e, a, 1)))
        .unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_spring(2, 2, k_theta).unwrap(); // 转动弹簧，挂在 Unused 自由度
    let mut loads = Loads::new();
    loads.insert((2, 2), moment);

    let theta = moment / k_theta;
    let lin = solve_linear(&m, &loads).unwrap();
    assert_rel(lin.displacements[5], theta, 1e-12, "线性：θ = M/k");
    let nl = solve_static_nonlinear(&m, &loads, &nl_opts(2)).unwrap();
    assert!(nl.converged);
    assert_rel(nl.displacements[5], theta, 1e-12, "非线性：θ = M/k");
    assert_rel(
        nl.spring_forces[5],
        k_theta * theta,
        1e-12,
        "弹簧力矩 = k·θ",
    );
    assert_rel(
        nl.reactions[5],
        -nl.spring_forces[5],
        1e-12,
        "反力矩 = −k·θ",
    );
}
