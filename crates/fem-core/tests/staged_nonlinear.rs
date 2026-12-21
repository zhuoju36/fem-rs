//! 施工阶段非线性入口 [`fem_core::staged::solve_staged_nonlinear`] 的验收测试。
//!
//! 覆盖任务书七组验收：
//!
//! 1. 单阶段 = 一次性（与 `solve_static_nonlinear` 逐位相同）；
//! 2. 线性三段悬臂：解析对拍（固定端弯矩 / 端点挠度）；
//! 3. 几何非线性 + 阶段：与一次性、逐阶段线性有可解释差异（二阶放大）；
//! 4. 出生无应力：并联两柱的 `150 / 50`（不是 `100 / 100`），新柱内力恰好 0；
//! 5. 塑性铰状态跨阶段：`θp` 连续累积（不是从 0 重来）；
//! 6. 刚体延伸：新结点的安装位移 = 平动 + 刚体转动，而不是 0；
//! 7. 显式拒绝：壳/弹簧/MPC/拆除/支座移动/非法选项。
//!
//! 另外验证索 / 共旋桁架的阶段化与"出生无应力"。

mod common;

use common::{assert_close, dof, staged_opts as opts};
use fem_core::analysis::Loads;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::staged::{
    solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
    StagedNonlinearStageResult,
};

// ======================================================================
// 工具（通用 helper 已移至 common）
// ======================================================================

/// 与 `solve_staged_nonlinear` 单阶段逐位等价的 `NonlinearOptions`（模块文档 §7）。
fn equivalent_nonlinear_options(o: &StagedNonlinearOptions) -> NonlinearOptions {
    NonlinearOptions {
        max_iter: o.max_iter,
        tol: o.tolerance,
        energy_tol: 1e-10,
        load_steps: o.substeps,
        max_cutbacks: 8,
    }
}

/// 该单元在位移 `u` 下的**全局分量**内力（`tangent` 的返回值，用于取杆端弯矩；
/// 对 `u_act = 0` 的阶段 0 单元，直接用总位移即可）。
fn element_global_force(model: &Model, u: &[f64], id: u32) -> Vec<f64> {
    let el = model
        .elements
        .iter()
        .find(|e| e.id() == id)
        .unwrap_or_else(|| panic!("没有单元 {id}"));
    let coords = model.element_coords(el.as_ref()).unwrap();
    let dof_index = model.element_dof_indices(el.as_ref()).unwrap();
    let ctx = ElemCtx {
        coords: &coords,
        u,
        dof_index: &dof_index,
    };
    let (_k, f) = el.tangent(&ctx).unwrap();
    f
}

/// 单元已提交的跨阶段状态（`export_stage_state`）。
fn element_stage_state(model: &Model, id: u32) -> Vec<f64> {
    let el = model
        .elements
        .iter()
        .find(|e| e.id() == id)
        .unwrap_or_else(|| panic!("没有单元 {id}"));
    el.export_stage_state()
        .unwrap_or_else(|| panic!("单元 {id} 没有跨阶段状态"))
}

fn assert_bits(actual: &[f64], expected: &[f64], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}[{i}]: {a:.17e} vs {b:.17e} 不是逐位一致"
        );
    }
}

// ======================================================================
// 验收 1：单阶段 = 一次性（逐位相同）
// ======================================================================

fn cantilever_model() -> Model {
    let mut m = Model::new(6);
    for (id, x) in [(1u32, 0.0), (2, 2.0), (3, 4.0)] {
        m.add_node(id, [x, 0.0, 0.0]).unwrap();
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        m.add_element(Box::new(Frame3D::new(
            id,
            [n1, n2],
            200e9,
            0.3,
            0.01,
            1e-4,
            1.8e-4,
            1e-4,
        )))
        .unwrap();
    }
    m
}

#[test]
fn single_stage_matches_one_shot_bitwise() {
    let model = cantilever_model();
    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0); // 端部横向力
    loads.insert((3, 4), 500.0); // 端部扭矩
    loads.insert((2, 0), 200.0); // 跨中轴力

    let o = opts(40, 1e-10, 5);
    let staged = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &model,
            loads: &loads,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap();
    let one = solve_static_nonlinear(&model, &loads, &equivalent_nonlinear_options(&o)).unwrap();

    assert_eq!(staged.stages.len(), 1);
    let st = &staged.stages[0];
    assert!(st.converged);
    assert_eq!(st.activated, vec![1, 2]);
    assert_bits(&st.displacements, &one.displacements, "位移");
    assert_bits(&st.reactions, &one.reactions, "反力");
    assert_eq!(st.element_forces.len(), one.element_forces.len());
    for (a, b) in st.element_forces.iter().zip(one.element_forces.iter()) {
        assert_eq!(a.element_id, b.element_id);
        assert_bits(&a.local, &b.local, &format!("单元 {} 端力", a.element_id));
    }
    assert_eq!(st.iterations, one.total_iterations);
}

// ======================================================================
// 验收 2：线性三段悬臂（解析对拍）
// ======================================================================

/// 三段悬臂：每段 3 m、2 个 Euler–Bernoulli `Frame3D` 单元，`EI = 1e7`、
/// `w = 10 kN/m`（局部 y 向）。第 k 阶段把本段的新单元与 UDL 加进来。
fn staged_cantilever_udl() -> (Vec<Model>, Vec<Loads>) {
    // 结点 1..7，x = 0, 1.5, 3, ..., 9
    let xs: Vec<f64> = (0..7).map(|i| 1.5 * i as f64).collect();
    let e = 200e9;
    let iy = 5e-5; // E·I = 1e7
    let iz = 5e-5;
    let mut models = Vec::new();
    for stage in 0..3 {
        let mut m = Model::new(6);
        for (i, x) in xs.iter().enumerate() {
            m.add_node(i as u32 + 1, [*x, 0.0, 0.0]).unwrap();
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        // 本阶段之前（含本阶段）的单元全部存在；只给**本阶段新增**的单元加 UDL。
        let n_el = 2 * (stage + 1);
        for j in 0..n_el {
            let id = j as u32 + 1;
            let n1 = j as u32 + 1;
            let n2 = n1 + 1;
            m.add_element(Box::new(
                Frame3D::new(id, [n1, n2], e, 0.3, 0.01, iy, iz, 1e-4).with_euler_bernoulli(),
            ))
            .unwrap();
            // ⚠️ 每个阶段模型里的**所有活动单元**都要按同一参数重建（含分布荷载）：
            // 求解器只用新增单元的 f_equiv 生成本阶段增量，但反力恢复依赖每个
            // 单元自己的 f_equiv（见模块文档 §4）。
            m.set_element_local_distributed_load(id, 1, -1.0e4, -1.0e4)
                .unwrap();
        }
        models.push(m);
    }
    let loads = vec![Loads::new(), Loads::new(), Loads::new()];
    (models, loads)
}

#[test]
fn three_stage_cantilever_matches_linear_superposition() {
    let (models, loads) = staged_cantilever_udl();
    let stages: Vec<StagedNonlinearStage<'_>> = models
        .iter()
        .zip(loads.iter())
        .map(|(m, l)| StagedNonlinearStage {
            model: m,
            loads: l,
            gravity: 0.0,
        })
        .collect();
    let r = solve_staged_nonlinear(&stages, &opts(30, 1e-10, 2)).unwrap();
    assert!(r.converged);
    assert_eq!(r.stages[0].activated, vec![1, 2]);
    assert_eq!(r.stages[1].activated, vec![3, 4]);
    assert_eq!(r.stages[2].activated, vec![5, 6]);

    // 每阶段末：固定端弯矩 wL²/2、端点挠度 wL⁴/(8EI)
    let cases = [
        (3.0f64, 45_000.0, 0.010_125),
        (6.0, 180_000.0, 0.162),
        (9.0, 405_000.0, 0.820_125),
    ];
    let w = 10_000.0f64;
    let ei = 1.0e7f64;
    for (k, (len, moment, tip)) in cases.iter().enumerate() {
        let st = &r.stages[k];
        let node = [3u32, 5, 7][k];
        let m_expected = w * len * len / 2.0;
        let tip_expected = w * len.powi(4) / (8.0 * ei);
        let m_actual = st.reactions[dof(&models[k], 1, 4)].abs();
        let tip_actual = st.displacements[dof(&models[k], node, 2)].abs();
        println!("阶段 {k}: M = {m_actual:.12e}, tip = {tip_actual:.12e}");
        assert_close(m_actual, *moment, 1e-9, &format!("阶段 {k} 固定端弯矩"));
        assert_close(
            m_actual,
            m_expected,
            1e-9,
            &format!("阶段 {k} 固定端弯矩解析值"),
        );
        assert_close(tip_actual, *tip, 1e-9, &format!("阶段 {k} 端点挠度"));
        assert_close(
            tip_actual,
            tip_expected,
            1e-9,
            &format!("阶段 {k} 端点挠度解析值"),
        );
    }

    // 线性下"逐阶段"必须与"一次成型"一致（叠加原理）：用一次性线性模型对拍。
    // 第 3 阶段的活动模型即"全梁 + 全 UDL"，独立做一次 Newton（单阶段）即可。
    let mut one_model = Model::new(6);
    for i in 0..7 {
        one_model
            .add_node(i as u32 + 1, [1.5 * i as f64, 0.0, 0.0])
            .unwrap();
    }
    one_model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    for j in 0..6u32 {
        let id = j + 1;
        let n1 = j + 1;
        one_model
            .add_element(Box::new(
                Frame3D::new(id, [n1, n1 + 1], 200e9, 0.3, 0.01, 5e-5, 5e-5, 1e-4)
                    .with_euler_bernoulli(),
            ))
            .unwrap();
        one_model
            .set_element_local_distributed_load(id, 1, -1.0e4, -1.0e4)
            .unwrap();
    }
    let one_loads = Loads::new();
    let one = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &one_model,
            loads: &one_loads,
            gravity: 0.0,
        }],
        &opts(30, 1e-10, 1),
    )
    .unwrap();
    // 线性下"逐阶段"与"一次成型"只差浮点舍入（不是逐位相同：荷载按阶段累加、
    // Newton 路径不同；验收要求 1e-9，这里用 1e-12 更严）。
    for (i, (a, b)) in r.stages[2]
        .displacements
        .iter()
        .zip(one.stages[0].displacements.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "逐阶段 vs 一次成型位移[{i}]: {a:.17e} vs {b:.17e}"
        );
    }
    for (i, (a, b)) in r.stages[2]
        .reactions
        .iter()
        .zip(one.stages[0].reactions.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "逐阶段 vs 一次成型反力[{i}]: {a:.17e} vs {b:.17e}"
        );
    }
}

// ======================================================================
// 验收 3：几何非线性 + 阶段
// ======================================================================

/// 两层柱：A(0,0,0) 固定 — B(0,0,3) — C(0,0,6)。
/// 阶段 1：下柱 + B 处水平力 H；阶段 2：上柱 + C 处水平力 H 与轴力 P。
fn two_story(corotational: bool, staged: bool) -> (Vec<Model>, Vec<Loads>) {
    let e = 200e9;
    let (a, iy, iz, j, nu) = (0.02, 2e-4, 2e-4, 1e-4, 0.3);
    let mk = |id: u32, n1: u32, n2: u32| -> Box<dyn Element> {
        if corotational {
            Box::new(Frame3DCorotational::new(id, [n1, n2], e, nu, a, iy, iz, j))
        } else {
            Box::new(Frame3D::new(id, [n1, n2], e, nu, a, iy, iz, j).with_euler_bernoulli())
        }
    };
    let mut models: Vec<Model> = Vec::new();
    let mut loads: Vec<Loads> = Vec::new();
    let n_stages = if staged { 2 } else { 1 };
    for s in 0..n_stages {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [0.0, 0.0, 3.0]).unwrap();
        m.add_node(3, [0.0, 0.0, 6.0]).unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(mk(1, 1, 2)).unwrap();
        let mut l = Loads::new();
        if staged {
            if s == 0 {
                l.insert((2, 0), 5_000.0);
            } else {
                m.add_element(mk(2, 2, 3)).unwrap();
                l.insert((3, 0), 5_000.0);
                l.insert((3, 2), -200_000.0);
            }
        } else {
            m.add_element(mk(2, 2, 3)).unwrap();
            l.insert((2, 0), 5_000.0);
            l.insert((3, 0), 5_000.0);
            l.insert((3, 2), -200_000.0);
        }
        models.push(m);
        loads.push(l);
    }
    (models, loads)
}

#[test]
fn geometric_nonlinear_staged_differs_from_one_shot_and_from_linear() {
    let run = |corotational: bool, staged: bool| {
        let (models, loads) = two_story(corotational, staged);
        let stages: Vec<StagedNonlinearStage<'_>> = models
            .iter()
            .zip(loads.iter())
            .map(|(m, l)| StagedNonlinearStage {
                model: m,
                loads: l,
                gravity: 0.0,
            })
            .collect();
        let r = solve_staged_nonlinear(&stages, &opts(60, 1e-10, 4)).unwrap();
        assert!(r.converged);
        let last = r.stages.last().unwrap();
        let model = models.last().unwrap();
        // 下柱顶（节点 B）绕全局 y 的杆端弯矩（下柱 id = 1 的第 2 个节点）
        let f = element_global_force(model, &last.displacements, 1);
        let m_b = f[6 + 4].abs();
        let tip_x = last.displacements[dof(model, 3, 0)];
        (m_b, tip_x)
    };

    let (m_gn_staged, tip_gn_staged) = run(true, true);
    let (m_gn_oneshot, tip_gn_oneshot) = run(true, false);
    let (m_lin_staged, tip_lin_staged) = run(false, true);

    // 1) 施工完成态 ≠ 一次性加载（几何非线性下路径相关）
    let d_one = (m_gn_staged - m_gn_oneshot).abs() / m_gn_oneshot;
    assert!(
        d_one > 1e-4,
        "几何非线性下施工完成态与一次性加载应有可观测差异：staged = {m_gn_staged:.6e}, \
         one-shot = {m_gn_oneshot:.6e}（相对差 {d_one:.3e}）"
    );
    // 2) 几何非线性放大二阶效应：下柱顶弯矩 / 柱顶侧移都比逐阶段线性大
    assert!(
        m_gn_staged > m_lin_staged,
        "共旋应放大下柱顶弯矩：gn = {m_gn_staged:.6e}, linear = {m_lin_staged:.6e}"
    );
    assert!(
        tip_gn_staged.abs() > tip_lin_staged.abs(),
        "共旋应放大柱顶侧移：gn = {tip_gn_staged:.6e}, linear = {tip_lin_staged:.6e}"
    );
    // 3) 一次性几何非线性 vs 逐阶段线性（二阶效应 + 路径差异）
    assert!(m_gn_oneshot > m_lin_staged);

    println!(
        "验收 3：下柱顶弯矩 GN-逐阶段 = {m_gn_staged:.10e} N·m，\
         GN-一次性 = {m_gn_oneshot:.10e} N·m（相对差 {d_one:.3e}），\
         线性-逐阶段 = {m_lin_staged:.10e} N·m（GN/线性 = {:.6}）；\
         柱顶侧移 GN-逐阶段 = {tip_gn_staged:.10e} m（GN-一次性 = {tip_gn_oneshot:.10e} m），         线性-逐阶段 = {tip_lin_staged:.10e} m",
        m_gn_staged / m_lin_staged
    );
}

// ======================================================================
// 验收 4：出生无应力（并联两柱 150/50）
// ======================================================================

/// 一维并联两柱：结点 1、3 固定，结点 2 自由；单元 10 = (1,2)、11 = (2,3)。
fn parallel_columns() -> (Model, Model) {
    let e = 200e9;
    let a = 0.01;
    let build = |extra_column: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [0.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0]).unwrap();
        m.fix(3, &[0]).unwrap();
        m.add_element(Box::new(Truss::new(10, [1, 2], e, a, 1)))
            .unwrap();
        if extra_column {
            m.add_element(Box::new(Truss::new(11, [2, 3], e, a, 1)))
                .unwrap();
        }
        m
    };
    (build(false), build(true))
}

#[test]
fn birth_is_stress_free_parallel_columns_150_50() {
    let (m1, m2) = parallel_columns();
    let k = 200e9 * 0.01 / 3.0;
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100.0);
    let mut l2 = Loads::new();
    l2.insert((2, 0), 100.0); // 第 2 阶段再施加 100（增量）

    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(30, 1e-10, 1),
    )
    .unwrap();

    // 阶段 1：u = F/k，反力 −100（支座对结构的力，沿全局 −x）
    let u1 = r.stages[0].displacements[dof(&m1, 2, 0)];
    assert_close(u1, 100.0 / k, 1e-12, "阶段 1 柱顶位移");
    assert_close(
        r.stages[0].reactions[dof(&m1, 1, 0)],
        -100.0,
        1e-12,
        "阶段 1 反力",
    );

    // 阶段 2：新柱出生无应力 ⇒ 反力 150/50（不是 100/100）
    let u2 = r.stages[1].displacements[dof(&m2, 2, 0)];
    assert_close(u2, 150.0 / k, 1e-12, "阶段 2 柱顶位移");
    let r_base1 = r.stages[1].reactions[dof(&m2, 1, 0)].abs();
    let r_base2 = r.stages[1].reactions[dof(&m2, 3, 0)].abs();
    assert_close(r_base1, 150.0, 1e-12, "阶段 2 反力 1");
    assert_close(r_base2, 50.0, 1e-12, "阶段 2 反力 2");
    // 新柱（id 11）端力：轴向 50
    let f11 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 11)
        .unwrap()
        .local;
    assert_close(f11[0].abs(), 50.0, 1e-12, "新柱轴力");

    // 反向对照：若把新柱的安装构形当成 u_act = 0（"出生即受力"），会得到
    // 100/100 —— 这里证明本实现确实是 150/50。
    assert!(
        (r_base1 - 100.0).abs() > 1.0,
        "若新柱出生时已带安装前的全部变形，反力会是 100/100"
    );
}

#[test]
fn newly_activated_member_has_exactly_zero_force_at_birth() {
    // 第 2 阶段只加柱、不加载：结构停在上一阶段末构形，新柱内力**恰好 0**。
    let (m1, m2) = parallel_columns();
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100.0);
    let l2 = Loads::new();
    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(30, 1e-10, 1),
    )
    .unwrap();
    // 位移不变（新柱零应力、结构本来就平衡）
    assert_bits(
        &r.stages[1].displacements,
        &r.stages[0].displacements,
        "加柱不加载时位移不变",
    );
    assert_eq!(r.stages[1].iterations, 0, "残差为零 ⇒ 不应有 Newton 迭代");
    let f11 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 11)
        .unwrap()
        .local;
    for (i, v) in f11.iter().enumerate() {
        assert!(
            v.abs() <= 1e-12,
            "新柱出生瞬间内力必须为 0：f[{i}] = {v:.3e}"
        );
    }
    assert_close(
        r.stages[1].reactions[dof(&m2, 1, 0)].abs(),
        100.0,
        1e-12,
        "原有柱仍承担全部荷载",
    );
    assert_close(
        r.stages[1].reactions[dof(&m2, 3, 0)].abs(),
        0.0,
        1e-12,
        "新柱反力为 0",
    );
}

// ======================================================================
// 验收 5：塑性状态跨阶段
// ======================================================================

fn plastic_column(load: f64, stages: bool) -> (Vec<Model>, Vec<Loads>, f64) {
    let e = 200e9;
    let (a, iy, iz, j, nu) = (0.02, 1e-4, 1e-4, 1e-4, 0.3);
    let my = 1.2e5; // 塑性弯矩容量（绕局部 z）
    let build = |ids: &[u32]| {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        for &id in ids {
            m.add_element(Box::new(
                Frame3DPlastic::new(id, [1, 2], e, nu, a, iy, iz, j)
                    .with_hinges(0.0, my, 0.0, my)
                    .with_hardening(0.02),
            ))
            .unwrap();
        }
        m
    };
    let _ = load;
    if stages {
        // 两个阶段用同一组单元（只加载，不新增构件）；局部 −v 为全局 −Z（分量 2）
        let m1 = build(&[1]);
        let m2 = build(&[1]);
        let mut l1 = Loads::new();
        l1.insert((2, 2), -50_000.0);
        let mut l2 = Loads::new();
        l2.insert((2, 2), -25_000.0);
        let base_moment = 3.0 * 75_000.0;
        (vec![m1, m2], vec![l1, l2], base_moment)
    } else {
        let m = build(&[1]);
        let mut l = Loads::new();
        l.insert((2, 2), -load);
        (vec![m], vec![l], 3.0 * load)
    }
}

#[test]
fn plastic_hinge_state_continues_across_stages() {
    let (models, loads, _mb) = plastic_column(75_000.0, true);
    let stages: Vec<StagedNonlinearStage<'_>> = models
        .iter()
        .zip(loads.iter())
        .map(|(m, l)| StagedNonlinearStage {
            model: m,
            loads: l,
            gravity: 0.0,
        })
        .collect();
    let r = solve_staged_nonlinear(&stages, &opts(60, 1e-10, 4)).unwrap();
    assert!(r.converged);
    let tp1 = element_stage_state(&models[0], 1);
    let tp2 = element_stage_state(&models[1], 1);
    // 状态布局：4 铰 × (θp, β, Wp, max|M|)；铰 0 = rz_i（柱脚，弯矩平面内）
    let theta1 = tp1[0];
    let theta2 = tp2[0];
    assert!(theta1.abs() > 0.0, "第 1 阶段应出铰：θp = {theta1:e}");
    assert!(
        theta2.abs() > theta1.abs(),
        "第 2 阶段 θp 应从上一阶段继续累积：θp1 = {theta1:e}, θp2 = {theta2:e}"
    );
    // Wp 也跨阶段累积
    assert!(tp2[2].abs() > tp1[2].abs());

    // 与"一次性加载到同一总荷载"对比：单调比例加载下最终 θp 应一致
    let (om, ol, _) = plastic_column(75_000.0, false);
    let one = solve_static_nonlinear(
        &om[0],
        &ol[0],
        &NonlinearOptions {
            max_iter: 60,
            tol: 1e-10,
            energy_tol: 1e-10,
            load_steps: 8,
            max_cutbacks: 8,
        },
    )
    .unwrap();
    assert!(one.converged);
    let tp_one = element_stage_state(&om[0], 1);
    assert_close(theta2, tp_one[0], 1e-8, "跨阶段 θp vs 一次性 θp");
    println!(
        "验收 5：θp 阶段 1 = {theta1:.12e} rad，阶段 2 = {theta2:.12e} rad，\
         一次性 = {:.12e} rad（Wp: {:.6e} → {:.6e} J）",
        tp_one[0], tp1[2], tp2[2]
    );
}

// ======================================================================
// 验收 6：刚体延伸
// ======================================================================

#[test]
fn new_node_gets_rigid_body_extension_not_zero() {
    let e = 200e9;
    let (a, iy, iz, j, nu) = (0.01, 2e-4, 2e-4, 1e-4, 0.3);
    // 阶段 1：斜杆 A(0,0,0)—B(2,0,1)，端部横向力（产生位移与转角）
    let mut m1 = Model::new(6);
    m1.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m1.add_node(2, [2.0, 0.0, 1.0]).unwrap();
    // 全局结点表必须在所有阶段一致：阶段 2 才用到的 C 也先在阶段 1 建好（未使用）
    m1.add_node(3, [2.0, 0.0, 4.0]).unwrap();
    m1.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m1.add_element(Box::new(Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)))
        .unwrap();
    let mut l1 = Loads::new();
    l1.insert((2, 1), -2_000.0);
    l1.insert((2, 2), 500.0);

    // 阶段 2：在 B 上再接一根竖直柱，新结点 C(2,0,4)（无新荷载）
    let mut m2 = Model::new(6);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [2.0, 0.0, 1.0]).unwrap();
    m2.add_node(3, [2.0, 0.0, 4.0]).unwrap();
    m2.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m2.add_element(Box::new(Frame3D::new(1, [1, 2], e, nu, a, iy, iz, j)))
        .unwrap();
    m2.add_element(Box::new(Frame3D::new(2, [2, 3], e, nu, a, iy, iz, j)))
        .unwrap();
    let l2 = Loads::new();

    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(40, 1e-8, 1),
    )
    .unwrap();

    let u1 = &r.stages[0].displacements;
    let u2 = &r.stages[1].displacements;
    let b = |c: usize| u1[dof(&m1, 2, c)];
    let c_new = |c: usize| u2[dof(&m2, 3, c)];
    // 刚体延伸：u_C = u_B + θ_B × (X_C − X_B)，θ_C = θ_B
    let theta = [b(3), b(4), b(5)];
    let r_vec = [0.0, 0.0, 3.0]; // X_C − X_B
    let rot = [
        theta[1] * r_vec[2] - theta[2] * r_vec[1],
        theta[2] * r_vec[0] - theta[0] * r_vec[2],
        theta[0] * r_vec[1] - theta[1] * r_vec[0],
    ];
    for (c, &rot_c) in rot.iter().enumerate() {
        let expected = b(c) + rot_c;
        let actual = c_new(c);
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "新结点平动分量 {c}: 实际 {actual:.17e}，刚体延伸期望 {expected:.17e}，\
             纯平动（错）{:.17e}",
            b(c)
        );
    }
    for c in 3..6 {
        assert_close(c_new(c), b(c), 1e-12, &format!("新结点转角分量 {c}"));
    }
    // 刚体延伸确实**不是** 0，也不是"纯平动"（转动项不可忽略）
    let mag: f64 = (0..3).map(|c| c_new(c) * c_new(c)).sum::<f64>().sqrt();
    assert!(mag > 1e-6, "新结点安装位移不应为 0：|u_C| = {mag:e}");
    let rot_mag: f64 = (0..3).map(|c| rot[c] * rot[c]).sum::<f64>().sqrt();
    assert!(
        rot_mag > 1e-9,
        "刚体转动项不应可忽略：|θ×r| = {rot_mag:e}（否则测不到转动）"
    );
    // 新柱在激活瞬间内力恰好为 0
    let f2 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 2)
        .unwrap()
        .local;
    for (i, v) in f2.iter().enumerate() {
        assert!(
            v.abs() <= 1e-12 * 2_000.0,
            "新柱出生内力必须为 0：f[{i}] = {v:.3e}"
        );
    }
    println!(
        "验收 6：u_B = [{:.6e}, {:.6e}, {:.6e}]，θ_B = [{:.6e}, {:.6e}, {:.6e}]，\
         刚体转动贡献 |θ×r| = {rot_mag:.6e} m，u_C = [{:.6e}, {:.6e}, {:.6e}]",
        b(0),
        b(1),
        b(2),
        b(3),
        b(4),
        b(5),
        c_new(0),
        c_new(1),
        c_new(2)
    );
}

// ======================================================================
// 验收 7：显式拒绝
// ======================================================================

fn one_truss_model() -> Model {
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    m
}

#[test]
fn unsupported_objects_are_explicit_errors() {
    use fem_core::error::FemError;

    let loads = Loads::new();
    let o = opts(10, 1e-8, 1);

    // 纯板（plate4）：显式 NOT_IMPLEMENTED
    let mut plate = Model::new(6);
    for (i, xyz) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    .iter()
    .enumerate()
    {
        plate.add_node(i as u32 + 1, *xyz).unwrap();
    }
    plate.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    plate
        .add_element(Box::new(
            fem_core::element::shell4::Shell4::new(1, [1, 2, 3, 4], 30e9, 0.2, 0.2)
                .with_behavior(fem_core::element::shell4::ShellBehavior::Plate),
        ))
        .unwrap();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &plate,
            loads: &loads,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED", "{e}");

    // 实体（Hex8）：显式 NOT_IMPLEMENTED
    let mut solid = Model::new(3);
    for (i, xyz) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
    .iter()
    .enumerate()
    {
        solid.add_node(i as u32 + 1, *xyz).unwrap();
    }
    solid.fix(1, &[0, 1, 2]).unwrap();
    solid
        .add_element(Box::new(fem_core::element::continuum::Hex8::new(
            1,
            [1, 2, 3, 4, 5, 6, 7, 8],
            30e9,
            0.2,
        )))
        .unwrap();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &solid,
            loads: &loads,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED", "{e}");

    // 非零指定位移（支座移动）
    let mut pres = one_truss_model();
    pres.set_constraint(1, 0, 1e-3).unwrap();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &pres,
            loads: &loads,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "NOT_IMPLEMENTED", "{e}");

    // 非法选项
    let m = one_truss_model();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(10, 1e-8, 0),
    )
    .unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL", "{e}");

    // 空阶段列表
    let e = solve_staged_nonlinear(&[], &o).unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL", "{e}");

    // 全局布局不一致（ndf 不同）
    let mut m3 = Model::new(3);
    m3.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m3.add_node(2, [3.0, 0.0, 0.0]).unwrap();
    let e = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m,
                loads: &loads,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m3,
                loads: &loads,
                gravity: 0.0,
            },
        ],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "DIMENSION_MISMATCH", "{e}");

    // 拆除 / 钝化：活动集收缩
    let full = {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        m.add_element(Box::new(Truss::new(2, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        m
    };
    let e = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &full,
                loads: &loads,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m,
                loads: &loads,
                gravity: 0.0,
            },
        ],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL", "{e}");
    assert!(
        format!("{e}").contains("拆除") || format!("{e}").contains("钝化"),
        "{e}"
    );

    // 荷载施加在该阶段尚未激活的自由度上
    let mut early = Loads::new();
    early.insert((2, 0), 100.0);
    let empty = {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0]).unwrap();
        m
    };
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &empty,
            loads: &early,
            gravity: 0.0,
        }],
        &o,
    )
    .unwrap_err();
    assert_eq!(e.code(), "INVALID_MODEL", "{e}");

    // 显式类型标注，便于阅读（错误类型是 FemError）
    let _: &FemError = &e;
}

// ======================================================================
// 索 / 共旋桁架阶段化 + 出生无应力
// ======================================================================

#[test]
fn cable_born_stress_free_in_later_stage() {
    use fem_core::element::cable::Cable;
    use fem_core::element::truss_corotational::TrussCorotational;

    let e = 200e9;
    let a = 1e-3;
    // 阶段 1：斜索 (1,2) 承担荷载
    let mut m1 = Model::new(3);
    m1.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m1.add_node(2, [2.0, 0.0, 2.0]).unwrap();
    m1.fix(1, &[0, 1, 2]).unwrap();
    m1.fix(2, &[2]).unwrap(); // 只放开水平向（索只受拉，需约束刚体平动）
    m1.add_element(Box::new(Cable::new(1, [1, 2], e, a, 3)))
        .unwrap();
    let mut l1 = Loads::new();
    l1.insert((2, 0), 1_000.0);
    l1.insert((2, 1), -500.0);
    // 阶段 2：再并联一根共旋桁架
    let mut m2 = Model::new(3);
    m2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m2.add_node(2, [2.0, 0.0, 2.0]).unwrap();
    m2.fix(1, &[0, 1, 2]).unwrap();
    m2.fix(2, &[2]).unwrap();
    m2.add_element(Box::new(Cable::new(1, [1, 2], e, a, 3)))
        .unwrap();
    m2.add_element(Box::new(TrussCorotational::new(2, [1, 2], e, a, 3)))
        .unwrap();
    let l2 = Loads::new();

    let r = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(60, 1e-10, 2),
    )
    .unwrap();
    let f2 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 2)
        .unwrap()
        .local;
    for (i, v) in f2.iter().enumerate() {
        assert!(v.abs() <= 1e-12, "新桁架出生内力必须为 0：f[{i}] = {v:.3e}");
    }
}

// 供编译器检查 `StagedNonlinearStageResult` 的字段形状
#[allow(dead_code)]
fn _stage_result_shape(r: &StagedNonlinearStageResult) -> (usize, usize, usize, bool, usize) {
    (
        r.displacements.len(),
        r.reactions.len(),
        r.iterations,
        r.converged,
        r.activated.len(),
    )
}

// ======================================================================
// 施工阶段扩展验证：节点弹簧、Link、线性 Shell4、MPC / 刚性楼板
// ======================================================================

#[test]
fn staged_spring_matches_analytic_and_equilibrium() {
    let ea_l = 200e9 * 0.01 / 3.0;
    let k_spring = 5e8;
    let build = || {
        let mut m = one_truss_model();
        m.add_spring(2, 0, k_spring).unwrap();
        m
    };
    let m1 = build();
    let m2 = build();
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100e3);
    let mut l2 = Loads::new();
    l2.insert((2, 0), 50e3);

    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 2),
    )
    .unwrap();

    let u1_expected = 100e3 / (ea_l + k_spring);
    let u2_expected = 150e3 / (ea_l + k_spring);
    assert_close(
        res.stages[0].displacements[dof(&m1, 2, 0)],
        u1_expected,
        1e-12,
        "stage1 u",
    );
    assert_close(
        res.stages[1].displacements[dof(&m2, 2, 0)],
        u2_expected,
        1e-12,
        "stage2 u",
    );

    // 整体平衡：固定支座反力 + 弹簧反力 = -(P1 + P2)
    let r_sum: f64 = res.stages[1].reactions.iter().sum();
    assert_close(r_sum, -150e3, 1e-10, "spring equilibrium");
    assert_close(
        res.stages[1].reactions[dof(&m2, 2, 0)],
        -k_spring * u2_expected,
        1e-10,
        "spring reaction",
    );
}

#[test]
fn staged_link_born_stress_free_in_stage2() {
    use fem_core::element::link::Link;

    let ea_l = 200e9 * 0.01 / 2.0; // 1e9 N/m
    let k_link = 1e9;
    let base = || {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(2, &[1, 2, 3, 4, 5]).unwrap();
        m.fix(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
            .unwrap();
        m
    };

    let m1 = base();
    let mut m2 = base();
    m2.add_element(Box::new(Link::new(
        2,
        2,
        3,
        [k_link, 0.0, 0.0, 0.0, 0.0, 0.0],
    )))
    .unwrap();
    let mut m3 = base();
    m3.add_element(Box::new(Link::new(
        2,
        2,
        3,
        [k_link, 0.0, 0.0, 0.0, 0.0, 0.0],
    )))
    .unwrap();

    let mut l1 = Loads::new();
    l1.insert((2, 0), 100e3);
    let l2 = Loads::new();
    let mut l3 = Loads::new();
    l3.insert((2, 0), 200e3);

    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m3,
                loads: &l3,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 1),
    )
    .unwrap();

    // 阶段 2 激活 Link 且不加荷载：位移不变，Link 端力精确为 0
    let u1 = 100e3 / ea_l;
    assert_close(
        res.stages[1].displacements[dof(&m2, 2, 0)],
        u1,
        1e-12,
        "stage2 u unchanged",
    );
    let link_f2 = &res.stages[1].element_forces[1].local;
    assert!(
        link_f2.iter().all(|v| v.abs() < 1e-11),
        "Link 出生瞬间必须无应力：{link_f2:?}"
    );

    // 阶段 3 施加 200 kN：增量位移由桁架与 Link 并联承担，Δu = 200e3 / (ea_l + k_link)
    let du = 200e3 / (ea_l + k_link);
    assert_close(
        res.stages[2].displacements[dof(&m3, 2, 0)],
        u1 + du,
        1e-12,
        "stage3 u",
    );
    let link_fx = res.stages[2].element_forces[1].local[0];
    assert_close(link_fx, k_link * du, 1e-10, "stage3 link force");
}

#[test]
fn staged_shell4_slab_born_stress_free_on_deformed_columns() {
    use fem_core::element::frame3d::Frame3D;
    use fem_core::element::shell4::Shell4;

    let build = |with_slab: bool| {
        let mut m = Model::new(6);
        let pts = [
            (1, [0.0, 0.0, 0.0]),
            (2, [4.0, 0.0, 0.0]),
            (3, [4.0, 4.0, 0.0]),
            (4, [0.0, 4.0, 0.0]),
            (5, [0.0, 0.0, 3.0]),
            (6, [4.0, 0.0, 3.0]),
            (7, [4.0, 4.0, 3.0]),
            (8, [0.0, 4.0, 3.0]),
        ];
        for (id, xyz) in pts {
            m.add_node(id, xyz).unwrap();
        }
        for id in 1..=4 {
            m.fix(id, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        for i in 0..4u32 {
            m.add_element(Box::new(Frame3D::new(
                i + 1,
                [i + 1, i + 5],
                30e9,
                0.2,
                0.25,
                5.2e-3,
                5.2e-3,
                8.8e-3,
            )))
            .unwrap();
        }
        if with_slab {
            m.add_element(Box::new(Shell4::new(5, [5, 6, 7, 8], 30e9, 0.2, 0.15)))
                .unwrap();
        }
        m
    };

    let m1 = build(false);
    let m2 = build(true);
    let m3 = build(true);

    let mut l1 = Loads::new();
    l1.insert((5, 2), -100e3);
    l1.insert((6, 2), -200e3);
    l1.insert((7, 2), -150e3);
    l1.insert((8, 2), -100e3);
    let l2 = Loads::new();
    let mut l3 = Loads::new();
    l3.insert((5, 0), 80e3);
    l3.insert((6, 2), -100e3);

    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m3,
                loads: &l3,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-9, 1),
    )
    .unwrap();

    // 阶段 2 激活 Shell4 楼板（无新荷载）：出生无应力，壳单元全部 24 个端力为 0
    let slab_f2 = &res.stages[1].element_forces[4].local;
    let max_f2 = slab_f2.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(max_f2 < 1e-8, "Shell4 出生瞬间应无应力，max|f| = {max_f2}");

    // 阶段 3 施加水平与竖向增量荷载：整体平衡精确成立
    let rx_sum: f64 = (1..=4)
        .map(|id| res.stages[2].reactions[dof(&m3, id, 0)])
        .sum();
    let rz_sum: f64 = (1..=4)
        .map(|id| res.stages[2].reactions[dof(&m3, id, 2)])
        .sum();
    assert_close(rx_sum, -80e3, 1e-8, "stage3 sum Rx");
    assert_close(rz_sum, 650e3, 1e-8, "stage3 sum Rz");
}

#[test]
fn staged_mpc_rigid_diaphragm_two_story_frame() {
    use fem_core::analysis::solve_linear;
    use fem_core::element::frame3d::Frame3D;
    use fem_core::model::DofRef;

    let build = |two_story: bool| {
        let mut m = Model::new(6);
        let coords = [
            (1, [0.0, 0.0, 0.0]),
            (2, [4.0, 0.0, 0.0]),
            (3, [4.0, 4.0, 0.0]),
            (4, [0.0, 4.0, 0.0]),
            (5, [0.0, 0.0, 3.0]),
            (6, [4.0, 0.0, 3.0]),
            (7, [4.0, 4.0, 3.0]),
            (8, [0.0, 4.0, 3.0]),
            (9, [0.0, 0.0, 6.0]),
            (10, [4.0, 0.0, 6.0]),
            (11, [4.0, 4.0, 6.0]),
            (12, [0.0, 4.0, 6.0]),
        ];
        for (id, xyz) in coords {
            m.add_node(id, xyz).unwrap();
        }
        m.add_node(101, [2.0, 2.0, 3.0]).unwrap();
        m.add_node(102, [2.0, 2.0, 6.0]).unwrap();
        for id in 1..=4 {
            m.fix(id, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        for i in 0..4u32 {
            m.add_element(Box::new(Frame3D::new(
                i + 1,
                [i + 1, i + 5],
                30e9,
                0.2,
                0.25,
                5.2e-3,
                5.2e-3,
                8.8e-3,
            )))
            .unwrap();
        }
        for id in 5..=8u32 {
            let p = m.node(m.node_pos(id).unwrap()).xyz;
            let dx = p[0] - 2.0;
            let dy = p[1] - 2.0;
            m.add_mpc(
                DofRef::new(id, 0),
                &[(DofRef::new(101, 0), 1.0), (DofRef::new(101, 5), -dy)],
                0.0,
            )
            .unwrap();
            m.add_mpc(
                DofRef::new(id, 1),
                &[(DofRef::new(101, 1), 1.0), (DofRef::new(101, 5), dx)],
                0.0,
            )
            .unwrap();
            m.add_mpc(DofRef::new(id, 5), &[(DofRef::new(101, 5), 1.0)], 0.0)
                .unwrap();
        }
        if two_story {
            for i in 0..4u32 {
                m.add_element(Box::new(Frame3D::new(
                    i + 5,
                    [i + 5, i + 9],
                    30e9,
                    0.2,
                    0.25,
                    5.2e-3,
                    5.2e-3,
                    8.8e-3,
                )))
                .unwrap();
            }
            for id in 9..=12u32 {
                let p = m.node(m.node_pos(id).unwrap()).xyz;
                let dx = p[0] - 2.0;
                let dy = p[1] - 2.0;
                m.add_mpc(
                    DofRef::new(id, 0),
                    &[(DofRef::new(102, 0), 1.0), (DofRef::new(102, 5), -dy)],
                    0.0,
                )
                .unwrap();
                m.add_mpc(
                    DofRef::new(id, 1),
                    &[(DofRef::new(102, 1), 1.0), (DofRef::new(102, 5), dx)],
                    0.0,
                )
                .unwrap();
                m.add_mpc(DofRef::new(id, 5), &[(DofRef::new(102, 5), 1.0)], 0.0)
                    .unwrap();
            }
        }
        m
    };

    let m1 = build(false);
    let m2 = build(true);
    let mut l1 = Loads::new();
    l1.insert((5, 0), 100e3);
    let mut l2 = Loads::new();
    l2.insert((9, 0), 60e3);

    let lin1 = solve_linear(&m1, &l1).unwrap();
    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 1),
    )
    .unwrap();

    for id in 5..=8u32 {
        for c in [0usize, 1, 5] {
            assert_close(
                res.stages[0].displacements[dof(&m1, id, c)],
                lin1.displacements[dof(&m1, id, c)],
                1e-10,
                &format!("stage1 diaphragm node {id} comp {c}"),
            );
        }
    }

    let rx_sum: f64 = (1..=4)
        .map(|id| res.stages[1].reactions[dof(&m2, id, 0)])
        .sum();
    assert_close(rx_sum, -160e3, 1e-8, "two-story diaphragm sum Rx");
}

#[test]
fn staged_mpc_reaction_transmits_to_fixed_master() {
    use fem_core::model::DofRef;
    let mut m = Model::new(1);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [2.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
        .unwrap();
    m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(1, 0), 1.0)], 0.0)
        .unwrap();

    let mut loads = Loads::new();
    loads.insert((3, 0), 50e3);

    let res = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(10, 1e-10, 1),
    )
    .unwrap();

    assert_close(
        res.stages[0].reactions[dof(&m, 1, 0)],
        -50e3,
        1e-10,
        "MPC transmitted reaction",
    );
}

// ======================================================================
// 扩展覆盖：Shell4 新激活节点 / 面荷载 / 膜荷载 / 温度 / 重力 / 错误路径 / 跨阶段约束变更探针
// ======================================================================

#[test]
fn staged_shell4_with_newly_activated_nodes_born_stress_free() {
    use fem_core::element::shell4::Shell4;

    let build = |with_cantilever_slab: bool| {
        let mut m = Model::new(6);
        let pts = [
            (1, [0.0, 0.0, 0.0]),
            (2, [0.0, 2.0, 0.0]),
            (3, [0.0, 0.0, 3.0]),
            (4, [0.0, 2.0, 3.0]),
            (5, [2.0, 2.0, 3.0]),
            (6, [2.0, 0.0, 3.0]),
        ];
        for (id, xyz) in pts {
            m.add_node(id, xyz).unwrap();
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(Box::new(Frame3D::new(
            1,
            [1, 3],
            30e9,
            0.2,
            0.25,
            5.2e-3,
            5.2e-3,
            8.8e-3,
        )))
        .unwrap();
        m.add_element(Box::new(Frame3D::new(
            2,
            [2, 4],
            30e9,
            0.2,
            0.25,
            5.2e-3,
            5.2e-3,
            8.8e-3,
        )))
        .unwrap();
        if with_cantilever_slab {
            m.add_element(Box::new(Shell4::new(3, [3, 4, 5, 6], 30e9, 0.2, 0.15)))
                .unwrap();
        }
        m
    };

    let m1 = build(false);
    let m2 = build(true);
    let m3 = build(true);

    let mut l1 = Loads::new();
    l1.insert((3, 0), 40e3);
    l1.insert((4, 0), 40e3);
    let l2 = Loads::new();
    let mut l3 = Loads::new();
    l3.insert((5, 2), -25e3);
    l3.insert((6, 2), -25e3);

    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m3,
                loads: &l3,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-9, 1),
    )
    .unwrap();

    // 阶段 1：悬挑节点 5, 6 尚未激活，位移为 0；柱顶 3, 4 已产生 x 向平移与绕 y 转角
    let u3x = res.stages[0].displacements[dof(&m1, 3, 0)];
    let th3y = res.stages[0].displacements[dof(&m1, 3, 4)];
    assert!(u3x > 0.0 && th3y > 0.0);

    // 阶段 2：Shell4 连同新节点 5, 6 激活且无荷载：新节点通过刚体延伸定位，壳端力精确为 0
    let u5z_2 = res.stages[1].displacements[dof(&m2, 5, 2)];
    let expected_u5z = -th3y * 2.0; // θ_y × (2, 0, 0) 的 z 分量 = -θ_y * Δx
    assert_close(u5z_2, expected_u5z, 1e-9, "新节点 5 刚体延伸竖向位移");
    let slab_f2 = &res.stages[1].element_forces[2].local;
    let max_f2 = slab_f2.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(
        max_f2 < 1e-7,
        "新节点激活 Shell4 出生应无应力，max|f| = {max_f2}"
    );

    // 阶段 3：端载 50 kN 后整体平衡成立
    let rx_sum: f64 = [1, 2]
        .iter()
        .map(|&id| res.stages[2].reactions[dof(&m3, id, 0)])
        .sum();
    let rz_sum: f64 = [1, 2]
        .iter()
        .map(|&id| res.stages[2].reactions[dof(&m3, id, 2)])
        .sum();
    assert_close(rx_sum, -80e3, 1e-8, "stage3 sum Rx");
    assert_close(rz_sum, 50e3, 1e-8, "stage3 sum Rz");
}

#[test]
fn staged_shell4_pressure_membrane_load_temperature_and_gravity() {
    use fem_core::element::shell4::Shell4;

    let (lx, ly, t, e, nu, rho, g) = (2.0, 2.0, 0.2, 30e9, 0.2, 2500.0, 9.81);
    let area = lx * ly;
    let q_press = -5000.0; // 沿局部 +z（全局 +z）的面压力（取负号即向下）
    let (qx, qy) = (1200.0, -800.0);
    let (alpha, dt) = (1.0e-5, 20.0);

    let build = |with_slab: bool| {
        let mut m = Model::new(6);
        let pts = [
            (1, [0.0, 0.0, 0.0]),
            (2, [lx, 0.0, 0.0]),
            (3, [lx, ly, 0.0]),
            (4, [0.0, ly, 0.0]),
        ];
        for (id, xyz) in pts {
            m.add_node(id, xyz).unwrap();
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(2, &[1, 2, 3, 4, 5]).unwrap();
        m.fix(3, &[2, 3, 4, 5]).unwrap();
        m.fix(4, &[0, 2, 3, 4, 5]).unwrap();
        if with_slab {
            let sh = Shell4::new(1, [1, 2, 3, 4], e, nu, t)
                .with_density(rho)
                .with_pressure(q_press)
                .with_membrane_load(qx, qy)
                .with_thermal_expansion(alpha)
                .with_temperature(dt, 0.0);
            m.add_element(Box::new(sh)).unwrap();
        }
        m
    };

    let m1 = build(true);
    let res = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m1,
            loads: &Loads::new(),
            gravity: g,
        }],
        &opts(20, 1e-10, 2),
    )
    .unwrap();
    assert!(res.converged);

    // 全局平衡：支座反力之和 = -(压力 + 膜荷载 + 自重)（温度荷载为自平衡等效内荷载，不进入外力平衡）
    let rx_sum: f64 = (1..=4)
        .map(|id| res.stages[0].reactions[dof(&m1, id, 0)])
        .sum();
    let ry_sum: f64 = (1..=4)
        .map(|id| res.stages[0].reactions[dof(&m1, id, 1)])
        .sum();
    let rz_sum: f64 = (1..=4)
        .map(|id| res.stages[0].reactions[dof(&m1, id, 2)])
        .sum();
    let sw_total = rho * t * area * g;
    assert_close(rx_sum, -(qx * area), 1e-6, "Shell4 膜荷载 Rx 平衡");
    assert_close(ry_sum, -(qy * area), 1e-6, "Shell4 膜荷载 Ry 平衡");
    assert_close(
        rz_sum,
        -(q_press * area - sw_total),
        1e-6,
        "Shell4 压力+自重 Rz 平衡",
    );
}

#[test]
fn staged_shell3_pressure_membrane_load_and_gravity() {
    use fem_core::element::shell3::Shell3;

    let (lx, ly, t, e, nu, rho, g) = (2.0, 2.0, 0.2, 30e9, 0.2, 2500.0, 9.81);
    let area = 0.5 * lx * ly;
    let q_press = -5000.0;
    let (qx, qy) = (1200.0, -800.0);

    let mut m = Model::new(6);
    for (id, xyz) in [
        (1u32, [0.0, 0.0, 0.0]),
        (2u32, [lx, 0.0, 0.0]),
        (3u32, [0.0, ly, 0.0]),
    ] {
        m.add_node(id, xyz).unwrap();
    }
    // 消除 6 个刚体模态但保留变形自由度（全固定会触发"无自由度 + 外荷载"拒绝）。
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(2, &[1, 2, 3, 4, 5]).unwrap();
    m.fix(3, &[2, 3, 4, 5]).unwrap();
    let sh = Shell3::new(1, [1, 2, 3], e, nu, t)
        .with_density(rho)
        .with_pressure(q_press)
        .with_membrane_load(qx, qy);
    m.add_element(Box::new(sh)).unwrap();

    let res = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &Loads::new(),
            gravity: g,
        }],
        &opts(20, 1e-10, 2),
    )
    .unwrap();
    assert!(res.converged);

    let rx_sum: f64 = (1..=3)
        .map(|id| res.stages[0].reactions[dof(&m, id, 0)])
        .sum();
    let ry_sum: f64 = (1..=3)
        .map(|id| res.stages[0].reactions[dof(&m, id, 1)])
        .sum();
    let rz_sum: f64 = (1..=3)
        .map(|id| res.stages[0].reactions[dof(&m, id, 2)])
        .sum();
    let sw_total = rho * t * area * g;
    assert_close(rx_sum, -(qx * area), 1e-8, "Shell3 膜荷载 Rx 平衡");
    assert_close(ry_sum, -(qy * area), 1e-8, "Shell3 膜荷载 Ry 平衡");
    assert_close(
        rz_sum,
        -(q_press * area - sw_total),
        1e-8,
        "Shell3 压力+自重 Rz 平衡",
    );
    // 出生阶段（阶段 0，u_act = 0）的单元端力不应为零（荷载确实装配了）。
    let f = &res.stages[0].element_forces[0].local;
    assert!(f.iter().any(|v| v.abs() > 1e-3), "Shell3 阶段端力应非零");
}

#[test]
fn staged_shell3_later_stage_born_stress_free_with_u_act() {
    use fem_core::element::shell3::Shell3;

    let build = |with_second: bool| {
        let mut m = Model::new(6);
        for (id, xyz) in [
            (1u32, [0.0, 0.0, 0.0]),
            (2u32, [4.0, 0.0, 0.0]),
            (3u32, [0.0, 3.0, 0.0]),
            (4u32, [4.0, 3.0, 0.0]),
        ] {
            m.add_node(id, xyz).unwrap();
        }
        m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_element(Box::new(Shell3::new(1, [1, 2, 3], 30e9, 0.2, 0.2)))
            .unwrap();
        if with_second {
            m.add_element(Box::new(Shell3::new(2, [2, 4, 3], 30e9, 0.2, 0.2)))
                .unwrap();
        }
        m
    };

    let m1 = build(false);
    let m2 = build(true);
    let mut l1 = Loads::new();
    l1.insert((3, 2), -1000.0);
    let l2 = Loads::new();
    let res = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &l2,
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-9, 1),
    )
    .unwrap();
    assert!(res.converged);

    // 阶段 2 只新生三角壳 2（无新增荷载）：旧结点位移不变，新单元按安装构形
    // u_act 出生，端力为零。
    for d in 0..18 {
        assert_close(
            res.stages[1].displacements[d],
            res.stages[0].displacements[d],
            1e-9,
            "阶段 2 旧结点位移保持不变",
        );
    }
    let f2 = &res.stages[1].element_forces[1].local;
    let max_f2 = f2.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(max_f2 < 1e-7, "新生 Shell3 应无应力，max|f| = {max_f2}");
    for &u in &res.stages[1].displacements[18..24] {
        assert!(u.is_finite());
    }
}

#[test]
fn staged_error_paths_validation_and_cutbacks() {
    use fem_core::error::FemError;
    use fem_core::model::DofRef;

    let base_model = || {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
            .unwrap();
        m
    };
    let m = base_model();
    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);

    // 1) max_iter == 0
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(0, 1e-8, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::Invalid(_)), "max_iter=0: {e}");

    // 2) 非有限 / 非正 tolerance
    for bad_tol in [0.0, -1e-8, f64::NAN, f64::INFINITY] {
        let e = solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &m,
                loads: &loads,
                gravity: 0.0,
            }],
            &opts(20, bad_tol, 1),
        )
        .unwrap_err();
        assert!(matches!(e, FemError::Invalid(_)), "tol={bad_tol}: {e}");
    }

    // 3) 非有限 gravity
    for bad_g in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let e = solve_staged_nonlinear(
            &[StagedNonlinearStage {
                model: &m,
                loads: &loads,
                gravity: bad_g,
            }],
            &opts(20, 1e-8, 1),
        )
        .unwrap_err();
        assert!(matches!(e, FemError::Invalid(_)), "gravity={bad_g}: {e}");
    }

    // 4) 同一阶段内重复单元 id
    let mut m_dup = base_model();
    m_dup
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m_dup,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(20, 1e-8, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::Invalid(_)), "dup eid: {e}");
    assert!(e.to_string().contains("重复"), "{e}");

    // 5) 跨阶段同 id 单元结点不匹配
    let mut m_diff = Model::new(3);
    m_diff.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_diff.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    m_diff.add_node(3, [4.0, 0.0, 0.0]).unwrap();
    m_diff.fix(1, &[0, 1, 2]).unwrap();
    m_diff
        .add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
        .unwrap();
    let mut m_diff2 = Model::new(3);
    m_diff2.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m_diff2.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    m_diff2.add_node(3, [4.0, 0.0, 0.0]).unwrap();
    m_diff2.fix(1, &[0, 1, 2]).unwrap();
    m_diff2
        .add_element(Box::new(Truss::new(1, [1, 3], 200e9, 0.01, 3)))
        .unwrap();
    let e = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m_diff,
                loads: &Loads::new(),
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m_diff2,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-8, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::Invalid(_)), "node mismatch: {e}");

    // 6) k > 0 阶段的 MPC 带非零 rhs → NotImplemented
    let mpc_base = || {
        let mut mm = Model::new(1);
        mm.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        mm.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        mm.add_node(3, [2.0, 0.0, 0.0]).unwrap();
        mm.fix(1, &[0]).unwrap();
        mm.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        mm
    };
    let s1_mpc = mpc_base();
    let mut s2_mpc = mpc_base();
    s2_mpc
        .add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.01)
        .unwrap();
    let e = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &s1_mpc,
                loads: &Loads::new(),
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &s2_mpc,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-8, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::NotImplemented(_)), "k>0 rhs!=0: {e}");

    // 7) MPC 从自由度同时被强约束（注意 Model::add_mpc / fix 已在建模期拦截，构造与检验）
    let mut m_slave_fix = mpc_base();
    m_slave_fix
        .add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
        .unwrap();
    let e_model = m_slave_fix.fix(3, &[0]).unwrap_err();
    assert!(
        matches!(e_model, FemError::Invalid(_)),
        "MPC slave fix: {e_model}"
    );

    // 8) 全自由度被固定但有非零外荷载 → Invalid
    let mut m_all_fixed = base_model();
    m_all_fixed.fix(2, &[0, 1, 2]).unwrap();
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m_all_fixed,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(20, 1e-8, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::Invalid(_)), "all fixed + load: {e}");

    // 9) 折半耗尽 / 不收敛（强几何非线性模型 + max_iter = 1）
    let mut arch = common::build_arch(false);
    arch.model.fix(3, &[0, 2]).unwrap();
    let (p_cr, _) = common::arch_critical();
    let mut arch_loads = Loads::new();
    arch_loads.insert((arch.apex, 1), -0.9 * p_cr);
    let e = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &arch.model,
            loads: &arch_loads,
            gravity: 0.0,
        }],
        &opts(1, 1e-12, 1),
    )
    .unwrap_err();
    assert!(matches!(e, FemError::Invalid(_)), "cutback exhaustion: {e}");
    assert!(
        e.to_string().contains("不收敛") || e.to_string().contains("折半"),
        "{e}"
    );
}

/// 跨阶段删除弹簧 / MPC / 支座约束均应被 `check_monotone_growth` 显式拒绝。
#[test]
fn staged_probe_cross_stage_removal_of_spring_mpc_support() {
    use fem_core::error::FemError;
    use fem_core::model::DofRef;

    // A) 跨阶段移除弹簧 → 拒绝
    let make_spring = |with_spring: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        if with_spring {
            m.add_spring(2, 0, 1e9).unwrap();
        }
        m
    };
    let s1 = make_spring(true);
    let s2 = make_spring(false);
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100e3);
    let err_spring = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &s1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &s2,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 1),
    )
    .unwrap_err();
    assert!(
        matches!(err_spring, FemError::Invalid(_)),
        "spring removal: {err_spring}"
    );
    assert!(err_spring.to_string().contains("弹簧"), "{err_spring}");

    // B) 跨阶段移除 MPC → 拒绝
    let make_mpc = |with_mpc: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [2.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 1)))
            .unwrap();
        if with_mpc {
            m.add_mpc(DofRef::new(3, 0), &[(DofRef::new(2, 0), 1.0)], 0.0)
                .unwrap();
        } else {
            m.fix(3, &[0]).unwrap();
        }
        m
    };
    let m1 = make_mpc(true);
    let m2 = make_mpc(false);
    let err_mpc = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &m1,
                loads: &l1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &m2,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 1),
    )
    .unwrap_err();
    assert!(
        matches!(err_mpc, FemError::Invalid(_)),
        "MPC removal: {err_mpc}"
    );
    assert!(err_mpc.to_string().contains("MPC"), "{err_mpc}");

    // C) 跨阶段移除支座约束（fix）→ 拒绝
    let make_sup = |extra_fix: bool| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
        m.add_node(3, [4.0, 0.0, 0.0]).unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        if extra_fix {
            m.fix(2, &[0, 1, 2]).unwrap();
        } else {
            m.fix(2, &[1, 2]).unwrap();
        }
        m.fix(3, &[1, 2]).unwrap();
        m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 3)))
            .unwrap();
        m.add_element(Box::new(Truss::new(2, [2, 3], 200e9, 0.01, 3)))
            .unwrap();
        m
    };
    let sup1 = make_sup(true);
    let sup2 = make_sup(false);
    let err_sup = solve_staged_nonlinear(
        &[
            StagedNonlinearStage {
                model: &sup1,
                loads: &Loads::new(),
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &sup2,
                loads: &Loads::new(),
                gravity: 0.0,
            },
        ],
        &opts(20, 1e-10, 1),
    )
    .unwrap_err();
    assert!(
        matches!(err_sup, FemError::Invalid(_)),
        "support removal: {err_sup}"
    );
    assert!(err_sup.to_string().contains("支座约束"), "{err_sup}");
}
