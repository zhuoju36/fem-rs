//! `TrussCorotational` / `TrussPlastic` 的空间维数语义（与 `Truss` 同口径）验收。
//!
//! ## 背景
//!
//! 上一任务修好了 [`fem_core::element::truss::Truss`]：`ndim` 明确为**空间维数**
//! 1/2/3（不是模型 `ndf`），非法维数显式 `INVALID_MODEL`、不再越界 panic。
//! 同类的另外两个桁架变体当时未同步：
//!
//! * `TrussCorotational`：`ncomp = 6`（旧 wasm 直接传模型 ndf）时
//!   `kinematics` 里 `p1[i]` 在 `i = 3` 处越界 panic；
//! * `TrussPlastic`：`ncomp = 6` 时 `geometry` 取 `p1[2] - p0[2]` 之后
//!   `tangent`/`set_trial` 的 `u[nc + i]` 越界 panic；且 `ncomp < 3` 时仍按
//!   3D 坐标算长度/方向（静默语义偏差）。
//!
//! 本文件的验收编号：
//!
//! 1. `corot_*` / `plastic_*`：维数 ∉ {1,2,3} → 每个用到坐标/位移的入口都
//!    `INVALID_MODEL`（`validate` / `tangent` / `set_trial` / `self_weight` /
//!    `lumped_mass` / `axial_strain`），6 自由度模型里的 `ncomp=6` 也不 panic；
//! 2. `*_ndim3_in_6dof_*`：`ndim = 3` 在 6 自由度模型里正常工作，且与线性
//!    `Truss` 的小变形极限一致（1e-9）；
//! 3. `*_2d_*` / `*_1d_*`：`ndim < 3` 只使用前 `ndim` 个坐标分量（与 `Truss`
//!    一致），并显式记录该语义；
//! 4. `*_3d_*`：`ndim = 3` 的既有行为不变（与 `Truss` 1e-12 一致）。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::material::Plastic1D;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 200e9;
const A: f64 = 0.01;
const L: f64 = 5.0;
const P: f64 = 1000.0;

fn rel(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-300)
}

fn plastic_material() -> Box<Plastic1D> {
    // σ_y 远高于本文件的应力水平（≤ 0.1 MPa）→ 始终弹性
    Box::new(Plastic1D::new(E, 235e6, 2e9))
}

/// 6 自由度模型里的单根直杆：节点 1 固定平动，节点 2 只放开 x。
fn six_dof_bar_model(ndim: usize, plastic: bool) -> Model {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    if plastic {
        m.add_element(Box::new(TrussPlastic::new(
            1,
            [1, 2],
            A,
            plastic_material(),
            ndim,
        )))
        .unwrap();
    } else {
        m.add_element(Box::new(Truss::new(1, [1, 2], E, A, ndim)))
            .unwrap();
    }
    // 转角分量 3..5 在本模型里无人使用（纯桁架），只能约束平动
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();
    m
}

// ---------------------------------------------------------------------------
// 1. 非法空间维数：显式错误，绝不 panic
// ---------------------------------------------------------------------------

/// `TrussCorotational`：`ndim = 0/4/6` 在**所有**用到坐标/位移的入口报
/// `INVALID_MODEL`，而不是越界 panic。
#[test]
fn corot_invalid_ndim_is_explicit_error_everywhere() {
    for ndim in [0usize, 4, 6] {
        let el = TrussCorotational::new(1, [1, 2], E, A, ndim);

        let err = el.validate().unwrap_err();
        assert!(
            matches!(&err, FemError::Invalid(msg) if msg.contains("ndim")),
            "ndim={ndim} 应返回说明 ndim 语义的 INVALID_MODEL，实际 {err:?}"
        );
        assert_eq!(err.code(), "INVALID_MODEL");

        let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let u = vec![0.0f64; 2 * ndim.max(1)];
        let dofs: Vec<usize> = (0..2 * ndim.max(1)).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };

        // 旧缺陷的复现路径：ndim=6 时 tangent 里 p1[3]/u[3] 越界 panic
        assert!(matches!(el.tangent(&ctx), Err(FemError::Invalid(_))));
        assert!(matches!(el.axial_strain(&ctx), Err(FemError::Invalid(_))));
        assert!(matches!(
            el.self_weight(&ctx, 9.81),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(el.lumped_mass(&ctx), Err(FemError::Invalid(_))));
        assert_eq!(el.ndim(), ndim);
    }
}

/// `TrussCorotational` 放进 `ndf = 6` 的模型、`ndim = 6`（旧 wasm 的
/// `min(ndf,3)` 之前的行为）：装配不越界，但求解必须返回 `INVALID_MODEL`，
/// **不能 panic**。
#[test]
fn corot_six_components_in_6dof_model_is_explicit_error_not_panic() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussCorotational::new(1, [1, 2], E, A, 6)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();

    let err = solve_static_nonlinear(&m, &Loads::new(), &NonlinearOptions::default()).unwrap_err();
    assert!(
        matches!(&err, FemError::Invalid(msg) if msg.contains("ndim")),
        "期望说明 ndim 语义的 INVALID_MODEL，实际 {err:?}"
    );
    assert_eq!(err.code(), "INVALID_MODEL");
}

/// `TrussPlastic`：同样的非法维数走 `set_trial` / `tangent` / 质量/自重入口，
/// 全部 `INVALID_MODEL`，不 panic。
#[test]
fn plastic_invalid_ndim_is_explicit_error_everywhere() {
    for ndim in [0usize, 4, 6] {
        let el = TrussPlastic::new(1, [1, 2], A, plastic_material(), ndim);

        let err = el.validate().unwrap_err();
        assert!(
            matches!(&err, FemError::Invalid(msg) if msg.contains("ndim")),
            "ndim={ndim} 应返回说明 ndim 语义的 INVALID_MODEL，实际 {err:?}"
        );
        assert_eq!(err.code(), "INVALID_MODEL");

        let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let u = vec![0.0f64; 2 * ndim.max(1)];
        let dofs: Vec<usize> = (0..2 * ndim.max(1)).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };

        assert!(matches!(el.set_trial(&ctx), Err(FemError::Invalid(_))));
        assert!(matches!(el.tangent(&ctx), Err(FemError::Invalid(_))));
        assert!(matches!(
            el.self_weight(&ctx, 9.81),
            Err(FemError::Invalid(_))
        ));
        assert!(matches!(el.lumped_mass(&ctx), Err(FemError::Invalid(_))));
        assert_eq!(el.ndim(), ndim);
    }
}

/// `TrussPlastic` 在 `ndf = 6` 模型里 `ndim = 6`（旧 wasm 口径）：求解显式失败。
#[test]
fn plastic_six_components_in_6dof_model_is_explicit_error_not_panic() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [L, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(TrussPlastic::new(
        1,
        [1, 2],
        A,
        plastic_material(),
        6,
    )))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();

    let err = solve_static_nonlinear(&m, &Loads::new(), &NonlinearOptions::default()).unwrap_err();
    assert!(
        matches!(&err, FemError::Invalid(msg) if msg.contains("ndim")),
        "期望说明 ndim 语义的 INVALID_MODEL，实际 {err:?}"
    );
    assert_eq!(err.code(), "INVALID_MODEL");
}

// ---------------------------------------------------------------------------
// 2. ndim = 3 正常工作，且与 Truss 小变形极限一致（1e-9）
// ---------------------------------------------------------------------------

/// 6 自由度模型 + `TrussCorotational(ndim = 3)`：小荷载下与线性 `Truss` 一致。
#[test]
fn corot_ndim3_in_6dof_matches_linear_truss_small_displacement() {
    let mut loads = Loads::new();
    loads.insert((2, 0), P);

    let linear = solve_linear(&six_dof_bar_model(3, false), &loads).unwrap();
    let u_linear = linear.displacements[6];
    let expected = P * L / (E * A); // 2.5e-6 m
    assert!(rel(u_linear, expected) < 1e-12, "线性桁架解析解");

    let m = {
        let mut m = Model::new(6);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [L, 0.0, 0.0]).unwrap();
        m.add_element(Box::new(TrussCorotational::new(1, [1, 2], E, A, 3)))
            .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m
    };
    let nl = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged, "共旋桁架应收敛");
    // 转角自由度剔除后仍在 6 自由度方程组里
    assert_eq!(nl.displacements.len(), 12);
    assert!(
        rel(nl.displacements[6], u_linear) < 1e-9,
        "共旋桁架小变形极限：{} vs 线性 {}",
        nl.displacements[6],
        u_linear
    );
    assert!(nl.displacements[7].abs() < 1e-15 && nl.displacements[8].abs() < 1e-15);
}

/// 6 自由度模型 + `TrussPlastic(ndim = 3)`：弹性段与线性 `Truss` 一致。
#[test]
fn plastic_ndim3_in_6dof_matches_linear_truss_small_displacement() {
    let mut loads = Loads::new();
    loads.insert((2, 0), P);

    let linear = solve_linear(&six_dof_bar_model(3, false), &loads).unwrap();
    let u_linear = linear.displacements[6];

    let nl = solve_static_nonlinear(
        &six_dof_bar_model(3, true),
        &loads,
        &NonlinearOptions::default(),
    )
    .unwrap();
    assert!(nl.converged);
    assert!(
        rel(nl.displacements[6], u_linear) < 1e-9,
        "弹塑性桁架弹性段：{} vs 线性 {}",
        nl.displacements[6],
        u_linear
    );
}

/// `ndim = 3` 的 `TrussPlastic` 在 3D 模型里与线性 `Truss` 一致（既有行为）。
#[test]
fn plastic_ndim3_in_3dof_unchanged() {
    let build = |plastic: bool| {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 4.0, 12.0]).unwrap();
        if plastic {
            m.add_element(Box::new(TrussPlastic::new(
                1,
                [1, 2],
                A,
                plastic_material(),
                3,
            )))
            .unwrap();
        } else {
            m.add_element(Box::new(Truss::new(1, [1, 2], E, A, 3)))
                .unwrap();
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), P);
    let linear = solve_linear(&build(false), &loads).unwrap();
    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged);
    for d in 0..nl.displacements.len() {
        assert!(
            rel(nl.displacements[d], linear.displacements[d]) < 1e-12,
            "自由度 {d}：{} vs {}",
            nl.displacements[d],
            linear.displacements[d]
        );
    }
}

// ---------------------------------------------------------------------------
// 3. ndim < 3：只使用前 ndim 个坐标分量（与 Truss 一致）
// ---------------------------------------------------------------------------

/// `TrussPlastic(ndim = 2)`：**忽略 z 偏移**（旧版按 3D 长度/方向算，静默偏差）。
///
/// 节点 2 的 `z = 12`，但 `ndf = 2` 的模型里没有 z 自由度。与 `Truss(ndim = 2)`
/// 同几何同荷载的结果必须一致；解析解 `u_x = P·L₂/(E·A·c_x²)`，其中
/// `L₂ = 5`（x,y 平面内）、`c_x = 3/5`。旧版会取 `L = 13`、`c_x = 3/13`，
/// 位移差约 17 倍。
#[test]
fn plastic_ndim2_ignores_out_of_plane_coordinate() {
    let build = |plastic: bool| {
        let mut m = Model::new(2);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 4.0, 12.0]).unwrap();
        if plastic {
            m.add_element(Box::new(TrussPlastic::new(
                1,
                [1, 2],
                A,
                plastic_material(),
                2,
            )))
            .unwrap();
        } else {
            m.add_element(Box::new(Truss::new(1, [1, 2], E, A, 2)))
                .unwrap();
        }
        m.fix(1, &[0, 1]).unwrap();
        m.fix(2, &[1]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), P);

    let linear = solve_linear(&build(false), &loads).unwrap();
    let u_linear = linear.displacements[2];
    let l2 = 5.0f64;
    let cx = 0.6f64;
    let expected = P * l2 / (E * A * cx * cx);
    assert!(rel(u_linear, expected) < 1e-12, "Truss(ndim=2) 解析解");

    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged);
    assert!(
        rel(nl.displacements[2], u_linear) < 1e-9,
        "TrussPlastic(ndim=2) 应忽略 z：{} vs Truss {}",
        nl.displacements[2],
        u_linear
    );
    // 旧（缺陷）行为：3D 长度 13、c_x = 3/13 ⇒ 位移大 16.9 倍，必须显著不同
    let old_wrong = P * 13.0 / (E * A * (3.0 / 13.0) * (3.0 / 13.0));
    assert!(
        old_wrong / nl.displacements[2] > 10.0,
        "测试必须能区分旧缺陷：正确 {} vs 旧行为 {}（比值应 >10）",
        nl.displacements[2],
        old_wrong
    );
}

/// `TrussCorotational(ndim = 2)`：同样只使用 x,y（z 偏移不参与）。
///
/// 荷载取很小（P = 1 N）以保证共旋几何非线性的二阶项远小于 1e-9 —— 本测试
/// 比较的是"坐标维度语义"，不是几何非线性精度。
#[test]
fn corot_ndim2_ignores_out_of_plane_coordinate() {
    let build = |corot: bool| {
        let mut m = Model::new(2);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [3.0, 4.0, 12.0]).unwrap();
        if corot {
            m.add_element(Box::new(TrussCorotational::new(1, [1, 2], E, A, 2)))
                .unwrap();
        } else {
            m.add_element(Box::new(Truss::new(1, [1, 2], E, A, 2)))
                .unwrap();
        }
        m.fix(1, &[0, 1]).unwrap();
        m.fix(2, &[1]).unwrap();
        m
    };
    let p = 1.0; // 小荷载：把共旋二阶项压到 1e-12 量级以下
    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let linear = solve_linear(&build(false), &loads).unwrap();
    let u_linear = linear.displacements[2];
    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged);
    // Newton 的相对收敛容差默认 1e-8，所以这里用 1e-6：它仍能区分"用 3D 长度"
    // 的旧缺陷（位移差约 17 倍），同时不受求解器迭代精度影响。
    assert!(
        rel(nl.displacements[2], u_linear) < 1e-6,
        "TrussCorotational(ndim=2) 应忽略 z：{} vs Truss {}",
        nl.displacements[2],
        u_linear
    );
}

/// `TrussPlastic(ndim = 1)`：只使用 x 分量（与 `Truss(ndim = 1)` 一致）。
#[test]
fn plastic_ndim1_uses_only_x_coordinate() {
    let build = |plastic: bool| {
        let mut m = Model::new(1);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [5.0, 7.0, 0.0]).unwrap();
        if plastic {
            m.add_element(Box::new(TrussPlastic::new(
                1,
                [1, 2],
                A,
                plastic_material(),
                1,
            )))
            .unwrap();
        } else {
            m.add_element(Box::new(Truss::new(1, [1, 2], E, A, 1)))
                .unwrap();
        }
        m.fix(1, &[0]).unwrap();
        m
    };
    let mut loads = Loads::new();
    loads.insert((2, 0), P);

    let linear = solve_linear(&build(false), &loads).unwrap();
    let u_linear = linear.displacements[1];
    let expected = P * 5.0 / (E * A);
    assert!(rel(u_linear, expected) < 1e-12, "Truss(ndim=1) 解析解");

    let nl = solve_static_nonlinear(&build(true), &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged);
    assert!(
        rel(nl.displacements[1], u_linear) < 1e-9,
        "TrussPlastic(ndim=1) 应只用 x：{} vs Truss {}",
        nl.displacements[1],
        u_linear
    );
}

// ---------------------------------------------------------------------------
// 4. ndim = 3 的既有行为（构造器 / comps / 3D 长度）
// ---------------------------------------------------------------------------

/// 构造器按空间维数生成 `comps = 0..ndim`，`ndim()` 可读回。
#[test]
fn variants_build_translation_comps_from_spatial_dimension() {
    for ndim in 1..=3usize {
        let corot = TrussCorotational::new(1, [1, 2], E, A, ndim);
        assert_eq!(corot.comps(), &(0..ndim).collect::<Vec<usize>>()[..]);
        assert_eq!(corot.ndim(), ndim);
        assert!(corot.validate().is_ok());

        let plastic = TrussPlastic::new(2, [1, 2], A, plastic_material(), ndim);
        assert_eq!(plastic.comps(), &(0..ndim).collect::<Vec<usize>>()[..]);
        assert_eq!(plastic.ndim(), ndim);
        assert!(plastic.validate().is_ok());
    }
}
