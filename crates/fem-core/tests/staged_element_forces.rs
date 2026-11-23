//! **施工阶段端力导出**（`StagedNonlinearStageResult::element_forces`）的验收测试。
//!
//! 背景缺陷：wasm 的 `StagedNonlinearResultJs` 只导出位移/反力/迭代/激活/收敛，
//! **没有逐阶段端力** → 施工阶段的弯矩结果无法呈现（而弯矩是施工验算的核心量）。
//! 内核结果里 `element_forces` 已存在，本文件钉住 wasm 导出所依赖的语义：
//!
//! 1. **单阶段 = 一次性**：逐单元端力与 `solve_static_nonlinear` 的
//!    `element_forces` **逐位相同**（`to_bits`），且顺序 = `Model::elements`；
//! 2. **多阶段出生**：第 2 阶段新激活单元在激活瞬间端力**恰好 0**（不是 1e-9），
//!    旧单元端力与上一阶段 **1e-12** 内一致（无新荷载时位移逐位不变）；
//! 3. 每阶段段数 = 该阶段活动单元数（活动集单调增长）——wasm 端
//!    `elementForceOffsets` / `elementForceStageOffsets` 的长度与末项断言依赖于它。

use fem_core::analysis::Loads;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::truss::Truss;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};

fn opts() -> StagedNonlinearOptions {
    StagedNonlinearOptions {
        max_iter: 40,
        tolerance: 1e-10,
        substeps: 5,
    }
}

fn equivalent_nonlinear_options(o: &StagedNonlinearOptions) -> NonlinearOptions {
    NonlinearOptions {
        max_iter: o.max_iter,
        tol: o.tolerance,
        energy_tol: 1e-10,
        load_steps: o.substeps,
        max_cutbacks: 8,
    }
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

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}（相对误差 {:.3e} > {tol:.1e}）",
        (actual - expected).abs() / scale
    );
}

// ======================================================================
// 1. 单阶段端力与一次性分析逐位相同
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
fn single_stage_element_forces_are_bitwise_equal_to_one_shot() {
    let model = cantilever_model();
    let mut loads = Loads::new();
    loads.insert((3, 1), -1000.0);
    loads.insert((3, 4), 500.0);
    loads.insert((2, 0), 200.0);

    let o = opts();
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

    let st = &staged.stages[0];
    assert_eq!(
        st.element_forces.len(),
        model.elements.len(),
        "每阶段端力段数 = 该阶段活动单元数"
    );
    // 顺序 = Model::elements（wasm 的 elementIds 按此顺序扁平拼接）
    let model_ids: Vec<u32> = model.elements.iter().map(|e| e.id()).collect();
    let staged_ids: Vec<u32> = st.element_forces.iter().map(|f| f.element_id).collect();
    assert_eq!(staged_ids, model_ids, "端力顺序必须等于 Model::elements");
    assert_eq!(staged_ids, vec![1, 2]);

    for (a, b) in st.element_forces.iter().zip(one.element_forces.iter()) {
        assert_eq!(a.element_id, b.element_id);
        assert_bits(&a.local, &b.local, &format!("单元 {} 端力", a.element_id));
    }
}

// ======================================================================
// 2. 多阶段：新单元出生端力恰好 0、旧单元端力不变
// ======================================================================

/// 一维并联两柱：结点 10 = (1,2)、11 = (2,3)。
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
fn newly_activated_element_forces_are_exactly_zero_and_old_unchanged() {
    let (m1, m2) = parallel_columns();
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100.0);
    let l2 = Loads::new(); // 阶段 2 只加柱、不加载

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
        &opts(),
    )
    .unwrap();

    // 段数：阶段 1 = 1，阶段 2 = 2（活动集单调增长）
    assert_eq!(r.stages[0].element_forces.len(), 1);
    assert_eq!(r.stages[1].element_forces.len(), 2);

    // 位移逐位不变（不做任何加载，结构本来平衡）
    assert_bits(
        &r.stages[1].displacements,
        &r.stages[0].displacements,
        "加柱不加载：位移",
    );

    // 新柱（id 11）端力**恰好为零**（u == u_act ⇒ f = K·0 = 0；数值上 ±0.0）
    let f11 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 11)
        .unwrap()
        .local;
    for (i, v) in f11.iter().enumerate() {
        // ±0.0 都算"恰好为零"（K·0 可能给 −0.0）；不是 1e-9 量级的"近似 0"。
        assert!(
            *v == 0.0,
            "新柱出生瞬间端力必须恰好为 0：f[{i}] = {v:.3e}"
        );
    }

    // 旧柱（id 10）端力与上一阶段一致（1e-12；无新荷载时应逐位相同）
    let f10_1 = &r.stages[0]
        .element_forces
        .iter()
        .find(|f| f.element_id == 10)
        .unwrap()
        .local;
    let f10_2 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 10)
        .unwrap()
        .local;
    assert_bits(f10_2, f10_1, "旧柱端力（1e-12 内；实测逐位）");
}

// ======================================================================
// 3. 多阶段端力的"上一阶段累计"语义（有新增荷载）
// ======================================================================

#[test]
fn old_element_force_equals_previous_stage_within_tolerance() {
    let (m1, m2) = parallel_columns();
    let mut l1 = Loads::new();
    l1.insert((2, 0), 100.0);
    let mut l2 = Loads::new();
    l2.insert((2, 0), 100.0);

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
        &opts(),
    )
    .unwrap();

    // 旧柱在阶段 2 承担 150（阶段 1 是 100）；新柱 50。
    let f10_1 = &r.stages[0].element_forces[0].local;
    let f10_2 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 10)
        .unwrap()
        .local;
    let f11_2 = &r.stages[1]
        .element_forces
        .iter()
        .find(|f| f.element_id == 11)
        .unwrap()
        .local;
    assert_close(f10_1[0].abs(), 100.0, 1e-12, "阶段 1 旧柱轴力");
    assert_close(f10_2[0].abs(), 150.0, 1e-12, "阶段 2 旧柱轴力");
    assert_close(f11_2[0].abs(), 50.0, 1e-12, "阶段 2 新柱轴力");
}

// ======================================================================
// 4. 端力可用于弯矩呈现：固定端弯矩非零且与解析一致
// ======================================================================

#[test]
fn staged_element_forces_expose_fixed_end_moment() {
    // 水平悬臂梁（Frame3D，2 单元），端部竖向力 P：固定端弯矩 = P·L。
    let mut m = Model::new(6);
    let (e, a, iy, iz, j) = (200e9, 0.01, 1e-4, 1e-4, 1e-4);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [2.0, 0.0, 0.0]).unwrap();
    m.add_node(3, [4.0, 0.0, 0.0]).unwrap();
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        m.add_element(Box::new(Frame3D::new(id, [n1, n2], e, 0.3, a, iy, iz, j)))
            .unwrap();
    }
    let mut loads = Loads::new();
    let p = 1000.0;
    loads.insert((3, 2), -p);

    let r = solve_staged_nonlinear(
        &[StagedNonlinearStage {
            model: &m,
            loads: &loads,
            gravity: 0.0,
        }],
        &opts(),
    )
    .unwrap();
    let f1 = &r.stages[0]
        .element_forces
        .iter()
        .find(|f| f.element_id == 1)
        .unwrap()
        .local;
    // 线性 Frame3D 端力是**局部** 12 元组：[N,Vy,Vz,T,My,Mz]×2；
    // 竖向荷载（全局 −z）在局部 y 弯曲平面，端弯矩在 ry（索引 4）。
    assert_close(f1[4].abs(), p * 4.0, 1e-9, "固定端弯矩 M = P·L");
    // 与一次性分析逐位一致
    let one = solve_static_nonlinear(
        &m,
        &loads,
        &equivalent_nonlinear_options(&opts()),
    )
    .unwrap();
    let fo = &one
        .element_forces
        .iter()
        .find(|f| f.element_id == 1)
        .unwrap()
        .local;
    assert_bits(f1, fo, "固定端端力与一次性分析逐位一致");
}

// 防止未使用告警（保留 ElemCtx/Element 导入的语义：端力口径来自它们）
#[allow(dead_code)]
fn _ctx_shape() {
    let el = Frame3D::new(1, [1, 2], 200e9, 0.3, 0.01, 1e-4, 1e-4, 1e-4);
    let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let u = [0.0f64; 12];
    let dofs: Vec<usize> = (0..12).collect();
    let _ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let _ = el.id();
}
