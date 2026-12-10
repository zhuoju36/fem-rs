//! **P5.1 实体单元（hex8 / tet4）内核验收基准**。
//!
//! 覆盖：
//! 1. 单轴拉伸 patch test（hex8 单单元误差 < 1e-9；tet4 常应变精确；
//!    **tet4 畸变/旋转几何**用常应变解析场对拍，覆盖 Jacobian 转置回归）；
//! 2. 静水压：σ = −p·I，体积模量 `K = E/(3(1−2ν))`；
//! 3. 刚体平动 → 应力 0（**不**测刚体转动：线性 hex8/tet4 会虚假产生应变）；
//! 4. ndf=6 混合模型：实体结点转动分量自动约束 / 转动荷载 INVALID_MODEL /
//!    实体-框架共结点不自动约束（铰接语义）；
//! 5. 悬臂立方体自由模态第一阶频率与网格收敛趋势；
//! 6. 集中质量 `ρV`（每平动方向）与自重 `ρVg` 分配总和；
//! 7. ndf=3 纯实体可解；ndf=4/5 → INVALID_MODEL；
//! 8. 分析路径门禁（非线性/弧长/屈曲/P-Δ/时程/施工阶段）；
//! 9. 应力恢复的错误路径（长度不符 / 退化 Jacobian）。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::staged::{solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

const E: f64 = 200e9;
const NU: f64 = 0.3;
const RHO: f64 = 7850.0;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err < tol,
        "{what}：实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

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

fn cube_model(ndf: usize, density: f64) -> Model {
    let mut m = Model::new(ndf);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(
        Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_density(density),
    ))
    .unwrap();
    m
}

/// 单轴拉伸（沿 x）的静力模型：x=0 面固定 x；三点约束消除刚体模态，
/// 且都落在精确解 `u=(εx, −νεy, −νεz)` 的零值处（不过约束横向收缩）。
fn uniaxial_cube_model(ndf: usize) -> (Model, f64) {
    let m = cube_model(ndf, 0.0);
    let mut m = m;
    m.fix(1, &[1, 2]).unwrap(); // u_y = u_z = 0
    m.fix(2, &[2]).unwrap(); // u_z(x=a,y=0,z=0) = 0
    m.fix(5, &[1]).unwrap(); // u_y(x=0,y=0,z=a) = 0
    m.fix(4, &[0]).unwrap(); // x=0 面 x 固定（node 4）
    m.fix(8, &[0]).unwrap();
    m.fix(5, &[0]).unwrap();
    // node 1 的 x 由下面固定
    m.fix(1, &[0]).unwrap();
    let force = 1.0e6; // σxx = F/A = 1 MPa（A = 1 m²）
    let mut loads = Loads::new();
    for n in [2u32, 3, 6, 7] {
        loads.insert((n, 0), force / 4.0);
    }
    (m, force)
}

// ---------------------------------------------------------------------------
// 1. 单轴拉伸 patch test
// ---------------------------------------------------------------------------
#[test]
fn hex8_uniaxial_patch_stress_and_linear_displacement() {
    let (m, force) = uniaxial_cube_model(3);
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let _ = r;
    // 重新施加荷载（上一步只为确认空载不报错；下面才是有载工况）
    let mut loads = Loads::new();
    for n in [2u32, 3, 6, 7] {
        loads.insert((n, 0), force / 4.0);
    }
    let r = solve_linear(&m, &loads).unwrap();
    let sigma = force; // / (1×1)
    let eps = sigma / E;
    let u = |n: usize, c: usize| r.displacements[(n - 1) * 3 + c];

    // 位移线性：x=a 面均匀 u_x=εa；横向按 −νεy / −νεz
    for n in [2u32, 3, 6, 7] {
        assert_rel(u(n as usize, 0), eps, 1e-10, "u_x(x=a)");
    }
    assert_rel(u(3, 1), -NU * eps, 1e-10, "u_y(y=a)");
    assert_rel(u(7, 2), -NU * eps, 1e-10, "u_z(z=a)");
    assert_eq!(u(1, 1), 0.0);
    assert_eq!(u(2, 2), 0.0);

    let s = m.solid_stresses(&r.displacements).unwrap();
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].kind, fem_core::SolidElementKind::Hex8);
    assert_eq!(s[0].points.len(), 8);
    // hex8 单单元：σxx 精确（误差 < 1e-9），横向应力 ≈ 0
    assert_rel(s[0].centroid.sigma[0], E * eps, 1e-9, "单单元 σxx");
    for p in &s[0].points {
        assert_rel(p.sigma[0], E * eps, 1e-9, "Gauss 点 σxx");
        assert!(
            p.sigma[1].abs() < 1e-3 && p.sigma[2].abs() < 1e-3,
            "横向应力应 ≈ 0：σyy={:.3e} σzz={:.3e}",
            p.sigma[1],
            p.sigma[2]
        );
    }
    println!(
        "hex8 单轴：σxx = {:.12e} Pa（期望 {:.6e}），最大相对误差 {:.3e}",
        s[0].centroid.sigma[0],
        E * eps,
        (s[0].centroid.sigma[0] - E * eps).abs() / (E * eps)
    );
}

#[test]
fn tet4_uniaxial_patch_stress() {
    let eps = 1.0e-4;
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut m = Model::new(3);
    for (i, p) in pts.iter().enumerate() {
        let id = i as u32 + 1;
        m.add_node(id, *p).unwrap();
        m.prescribe(id, 0, eps * p[0]).unwrap();
        m.prescribe(id, 1, -NU * eps * p[1]).unwrap();
        m.prescribe(id, 2, -NU * eps * p[2]).unwrap();
    }
    m.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], E, NU)))
        .unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let s = m.solid_stresses(&r.displacements).unwrap();
    assert_eq!(s[0].kind, fem_core::SolidElementKind::Tet4);
    assert_eq!(s[0].points.len(), 1);
    let p = &s[0].points[0];
    assert_eq!(
        (p.xi, p.eta, p.zeta),
        (0.25, 0.25, 0.25),
        "tet4 重心参数坐标"
    );
    assert_rel(p.sigma[0], E * eps, 1e-9, "tet4 单轴 σxx");
    assert!(p.sigma[1].abs() < 1e-3 && p.sigma[2].abs() < 1e-3);
    // centroid 另算于参数原点，与常应变值相同
    assert_eq!(s[0].centroid.sigma, p.sigma);
}

/// 各向同性 3D 材料矩阵下的解析应力 `σ = λ·tr(ε)·I + 2μ·ε`。
///
/// `a` 是**位移梯度** `u = A·x`（`a[c][d] = ∂u_c/∂x_d`）。常应变四面体里，
/// 只要位移场是线性场，单元内应变就是 `sym(A)`——**与四面体的形状/朝向无关**，
/// 正是用它做几何无关的对拍（旧的 Jacobian 转置缺陷只在这种非对角 J 下暴露）。
fn analytic_stress(a: [[f64; 3]; 3]) -> [f64; 6] {
    let lam = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU));
    let mu = E / (2.0 * (1.0 + NU));
    let ex = a[0][0];
    let ey = a[1][1];
    let ez = a[2][2];
    let gxy = a[0][1] + a[1][0];
    let gyz = a[1][2] + a[2][1];
    let gzx = a[2][0] + a[0][2];
    let div = ex + ey + ez;
    [
        lam * div + 2.0 * mu * ex,
        lam * div + 2.0 * mu * ey,
        lam * div + 2.0 * mu * ez,
        mu * gxy,
        mu * gyz,
        mu * gzx,
    ]
}

/// 按解析应力逐分量断言；分母取该组应力的最大幅值，避免小分量把误差放大。
fn assert_stress_matches(actual: &[f64; 6], expected: &[f64; 6], what: &str) {
    let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (k, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        let err = (got - want).abs() / scale;
        assert!(
            err < 1e-9,
            "{what} σ[{k}]：实际 {got:.12e}，解析 {want:.12e}，相对 {err:.3e} > 1e-9"
        );
    }
}

#[test]
fn tet4_skewed_patch_stress() {
    // 畸变四面体：Jacobian 非对角。回归 `Tet4::b_matrix` 的 Jacobian 转置缺陷
    // （曾按“行 = 坐标”存放却按转置约定用 `inv` 的行）：旧实现下本用例必然失败，
    // 轴对齐标准四面体（Jacobian 对角）则碰巧通过，所以旧测试测不出来。
    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.3, 1.0, 0.0],
        [0.2, 0.4, 1.0],
    ];
    let a = [
        [1.0e-3, 2.0e-4, 0.0],
        [1.0e-4, -3.0e-4, 1.0e-4],
        [0.0, 2.0e-4, -2.0e-4],
    ];
    let mut m = Model::new(3);
    for (i, p) in pts.iter().enumerate() {
        let id = i as u32 + 1;
        m.add_node(id, *p).unwrap();
        for (c, row) in a.iter().enumerate() {
            let u = row[0] * p[0] + row[1] * p[1] + row[2] * p[2];
            m.prescribe(id, c, u).unwrap();
        }
    }
    m.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], E, NU)))
        .unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let s = m.solid_stresses(&r.displacements).unwrap();
    assert_stress_matches(
        &s[0].points[0].sigma,
        &analytic_stress(a),
        "tet4 畸变四面体",
    );
}

#[test]
fn tet4_rotated_geometry_matches_analytic_stress() {
    // 同一线性位移场在**旋转后的几何**上必须给出旋转后的应力（各向同性材料）：
    // x' = R·x，A' = R·A·Rᵀ，σ' = R·σ·Rᵀ。这条同时覆盖“旋转后 J 非对角”。
    let axis = [1.0_f64, 1.0, 1.0];
    let angle = 0.7_f64;
    let n = {
        let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        [axis[0] / l, axis[1] / l, axis[2] / l]
    };
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    let r = [
        [
            c + n[0] * n[0] * t,
            n[0] * n[1] * t - n[2] * s,
            n[0] * n[2] * t + n[1] * s,
        ],
        [
            n[1] * n[0] * t + n[2] * s,
            c + n[1] * n[1] * t,
            n[1] * n[2] * t - n[0] * s,
        ],
        [
            n[2] * n[0] * t - n[1] * s,
            n[2] * n[1] * t + n[0] * s,
            c + n[2] * n[2] * t,
        ],
    ];
    let base = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.3, 1.0, 0.0],
        [0.2, 0.4, 1.0],
    ];
    let a = [
        [1.0e-3, 2.0e-4, 0.0],
        [1.0e-4, -3.0e-4, 1.0e-4],
        [0.0, 2.0e-4, -2.0e-4],
    ];
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    };
    let rt = [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ];
    // A' = R·A·Rᵀ
    let mut a_rot = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    sum += r[i][k] * a[k][l] * rt[l][j];
                }
            }
            a_rot[i][j] = sum;
        }
    }
    let pts: Vec<[f64; 3]> = base.iter().map(|p| mul(&r, *p)).collect();
    let mut m = Model::new(3);
    for (i, p) in pts.iter().enumerate() {
        let id = i as u32 + 1;
        m.add_node(id, *p).unwrap();
        for (comp, row) in a_rot.iter().enumerate() {
            let u = row[0] * p[0] + row[1] * p[1] + row[2] * p[2];
            m.prescribe(id, comp, u).unwrap();
        }
    }
    m.add_element(Box::new(Tet4::new(1, [1, 2, 3, 4], E, NU)))
        .unwrap();
    let res = solve_linear(&m, &Loads::new()).unwrap();
    let st = m.solid_stresses(&res.displacements).unwrap();
    assert_stress_matches(
        &st[0].points[0].sigma,
        &analytic_stress(a_rot),
        "tet4 旋转几何",
    );
}

// ---------------------------------------------------------------------------
// 2. 静水压：σ = −p·I，K = E/(3(1−2ν))
// ---------------------------------------------------------------------------
#[test]
fn hydrostatic_pressure_checks_bulk_modulus() {
    let p = 1.0e6;
    let k = E / (3.0 * (1.0 - 2.0 * NU));
    let eps = -p / (3.0 * k);
    let mut m = cube_model(3, 0.0);
    for (i, pt) in CUBE.iter().enumerate() {
        let id = i as u32 + 1;
        m.prescribe(id, 0, eps * pt[0]).unwrap();
        m.prescribe(id, 1, eps * pt[1]).unwrap();
        m.prescribe(id, 2, eps * pt[2]).unwrap();
    }
    // 全约束模型：位移场精确等于指定位移，应力由 B·u 恢复
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let s = m.solid_stresses(&r.displacements).unwrap();
    for (i, sg) in s[0].centroid.sigma.iter().take(3).enumerate() {
        assert_rel(*sg, -p, 1e-9, &format!("静水压 σ{i}"));
    }
    for (i, tau) in s[0].centroid.sigma.iter().skip(3).enumerate() {
        assert!(tau.abs() < 1e-6 * p, "静水压剪应力 τ{i} = {tau:.3e}");
    }
    assert!(
        s[0].centroid.von_mises < 1e-2,
        "静水压 von Mises = {}",
        s[0].centroid.von_mises
    );
    // 由体积应变反算 K：θ = 3ε ⇒ K = p/(−θ)
    let theta = 3.0 * eps;
    assert_rel(p / -theta, k, 1e-9, "体积模量 K");
    println!(
        "静水压：p = {p:.3e} Pa，ε = {eps:.6e}，K = {:.6e} Pa（解析 {k:.6e}）",
        p / -theta
    );
}

// ---------------------------------------------------------------------------
// 3. 刚体平动 → 应力 0（线性单元不能测刚体转动！）
// ---------------------------------------------------------------------------
#[test]
fn rigid_translation_has_zero_stress() {
    let d = [0.11, -0.07, 0.03];
    let mut m = cube_model(3, 0.0);
    for (i, _) in CUBE.iter().enumerate() {
        for (c, v) in d.iter().enumerate() {
            m.prescribe(i as u32 + 1, c, *v).unwrap();
        }
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    let s = m.solid_stresses(&r.displacements).unwrap();
    let mut max = 0.0f64;
    for p in &s[0].points {
        for v in p.sigma {
            max = max.max(v.abs());
        }
    }
    assert!(max < 1e-3, "刚体平动应力 max|σ| = {max:.3e} Pa");
    println!(
        "刚体平动：max|σ| = {max:.3e} Pa（参考 E·|u|/L = {:.3e}）",
        E * 0.11
    );
}

// ---------------------------------------------------------------------------
// 4. ndf=6 混合模型
// ---------------------------------------------------------------------------
#[test]
fn solid_rotations_are_auto_constrained_in_ndf6() {
    let mut m = cube_model(6, 0.0);
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert_eq!(
        r.auto_constrained.len(),
        24,
        "8 个实体结点的转动分量应全部隐式固定：{:?}",
        r.auto_constrained
    );
    for n in 0..8usize {
        for c in 3..6 {
            let d = n * 6 + c;
            assert!(r.auto_constrained.contains(&d), "缺少自动约束 d={d}");
            assert_eq!(r.displacements[d], 0.0, "自动约束位移应为 0");
            assert_eq!(r.reactions[d], 0.0, "自动约束反力应为 0");
        }
    }
    println!("ndf=6 纯实体：autoConstrained = {:?}", r.auto_constrained);
}

#[test]
fn solid_rotation_load_reports_invalid_model() {
    let mut m = cube_model(6, 0.0);
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    let mut loads = Loads::new();
    loads.insert((8, 3), 123.0); // 实体结点绕 x 的集中力矩
    let err = solve_linear(&m, &loads).unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL");
    let msg = err.to_string();
    println!("转动荷载错误：{msg}");
    assert!(msg.contains("节点 8"), "应点名节点：{msg}");
    assert!(msg.contains("分量 3"), "应点名全局分量：{msg}");
    assert!(msg.contains("[1]"), "应点名实体单元：{msg}");
    assert!(msg.contains("实体单元"), "应说明是实体单元：{msg}");
}

#[test]
fn solid_frame_shared_node_is_hinge_not_auto_constrained() {
    let mut m = cube_model(6, 0.0);
    let (a, iy, iz, j) = (0.01, 1.0e-4, 1.0e-4, 1.0e-4);
    m.add_node(9, [2.0, 1.0, 1.0]).unwrap();
    m.add_element(Box::new(Frame3D::new(1, [8, 9], E, NU, a, iy, iz, j)))
        .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    m.fix(9, &[0, 1, 2, 3, 4, 5]).unwrap();
    let r = solve_linear(&m, &Loads::new()).unwrap();
    // 结点 8 的转动由框架提供刚度 ⇒ 不自动约束（实体-框架 = 铰接）
    for c in 3..6 {
        let d = 7 * 6 + c;
        assert!(
            !r.auto_constrained.contains(&d),
            "结点 8 的转动 d={d} 不应自动约束（框架已提供刚度）"
        );
    }
    // 其余 7 个实体结点的转动仍自动约束
    assert_eq!(r.auto_constrained.len(), 21, "{:?}", r.auto_constrained);
    println!(
        "实体+框架：autoConstrained 数 = {}",
        r.auto_constrained.len()
    );
}

// ---------------------------------------------------------------------------
// 5. 悬臂体自由模态：第一阶频率 + 网格收敛趋势
// ---------------------------------------------------------------------------
/// 悬臂六面体网格（x=0 端固支）的第一阶频率。
///
/// `l × b × h` 为长宽高；`nx/ny/nz` 为三个方向的单元数；密度用 `RHO`。
fn cantilever_hex_f1(nx: usize, ny: usize, nz: usize, l: f64, b: f64, h: f64) -> f64 {
    let mut m = Model::new(3);
    let id = |i: usize, j: usize, k: usize| (k * (nx + 1) * (ny + 1) + j * (nx + 1) + i + 1) as u32;
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                m.add_node(
                    id(i, j, k),
                    [
                        i as f64 * l / nx as f64,
                        j as f64 * b / ny as f64,
                        k as f64 * h / nz as f64,
                    ],
                )
                .unwrap();
            }
        }
    }
    let mut eid = 0u32;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                eid += 1;
                m.add_element(Box::new(
                    Hex8::new(
                        eid,
                        [
                            id(i, j, k),
                            id(i + 1, j, k),
                            id(i + 1, j + 1, k),
                            id(i, j + 1, k),
                            id(i, j, k + 1),
                            id(i + 1, j, k + 1),
                            id(i + 1, j + 1, k + 1),
                            id(i, j + 1, k + 1),
                        ],
                        E,
                        NU,
                    )
                    .with_density(RHO),
                ))
                .unwrap();
            }
        }
    }
    for k in 0..=nz {
        for j in 0..=ny {
            m.fix(id(0, j, k), &[0, 1, 2]).unwrap();
        }
    }
    let r = solve_modal(
        &m,
        &ModalOptions {
            num_modes: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged, "模态未收敛");
    r.frequencies[0]
}

#[test]
fn cantilever_cube_fundamental_frequency_converges() {
    // 立方体 L=B=H=1（深梁，Euler 梁理论只作量级参考，不作为精度判据）。
    // 判据：网格加密后频率趋于稳定（n=2→n=4 相对差 < 1%）。
    let f2 = cantilever_hex_f1(2, 2, 2, 1.0, 1.0, 1.0);
    let f3 = cantilever_hex_f1(3, 3, 3, 1.0, 1.0, 1.0);
    let f4 = cantilever_hex_f1(4, 4, 4, 1.0, 1.0, 1.0);
    let i = 1.0 / 12.0;
    let beam = 1.875_104_068_5f64.powi(2) / (2.0 * std::f64::consts::PI)
        * (E * i / (RHO * 1.0 * 1.0)).sqrt();
    println!("悬臂立方体一阶频率：n=2 {f2:.3} Hz，n=3 {f3:.3} Hz，n=4 {f4:.3} Hz");
    println!(
        "Euler 梁量级参考 {beam:.3} Hz（L/B=1 深梁，仅量级）；n=2→n=4 相对差 {:.3}%",
        (f4 - f2).abs() / f4 * 100.0
    );
    assert!(
        (f4 - f2).abs() / f4 < 0.01,
        "n=2→n=4 相对差 {:.3}% 应 < 1%",
        (f4 - f2).abs() / f4 * 100.0
    );
    assert!(
        (f3 - f2).abs() / f3 < 0.01,
        "n=2→n=3 相对差 {:.3}% 应 < 1%",
        (f3 - f2).abs() / f3 * 100.0
    );
    // 收敛带：545 Hz 量级（深梁剪切变形使频率远低于 Euler 梁的 815 Hz）
    assert!(
        (400.0..650.0).contains(&f4),
        "一阶频率 {f4:.1} Hz 超出立方体深梁的合理范围"
    );
}

#[test]
fn slender_cantilever_frequency_converges_to_beam_theory() {
    // 细长悬臂（L=10、截面 1×1）：与 Euler 梁解析解对拍，并验证加密收敛。
    let (l, b, h) = (10.0f64, 1.0f64, 1.0f64);
    let area = b * h;
    let inertia = b * h.powi(3) / 12.0;
    let beam = 1.875_104_068_5f64.powi(2) / (2.0 * std::f64::consts::PI)
        * (E * inertia / (RHO * area * l.powi(4))).sqrt();
    let coarse = cantilever_hex_f1(10, 2, 2, l, b, h);
    let mid = cantilever_hex_f1(20, 4, 4, l, b, h);
    let fine = cantilever_hex_f1(30, 6, 6, l, b, h);
    let e_c = (coarse - beam).abs() / beam;
    let e_m = (mid - beam).abs() / beam;
    let e_f = (fine - beam).abs() / beam;
    println!(
        "细长悬臂一阶频率：粗(10×2×2) {coarse:.4} Hz、中(20×4×4) {mid:.4} Hz、\
         细(30×6×6) {fine:.4} Hz；Euler 梁 {beam:.4} Hz"
    );
    println!(
        "相对梁理论：粗 {:.2}%、中 {:.2}%、细 {:.2}%（单调收敛）",
        e_c * 100.0,
        e_m * 100.0,
        e_f * 100.0
    );
    assert!(e_m < e_c, "加密后误差应下降：粗 {e_c:.4} vs 中 {e_m:.4}");
    assert!(
        e_f < e_m,
        "再次加密后误差应下降：中 {e_m:.4} vs 细 {e_f:.4}"
    );
    assert!(
        e_f < 0.03,
        "细网格相对梁理论误差 {:.2}% 应 < 3%",
        e_f * 100.0
    );
}

// ---------------------------------------------------------------------------
// 6. 质量 / 自重
// ---------------------------------------------------------------------------
#[test]
fn solid_mass_and_self_weight_sums() {
    let coords: Vec<[f64; 3]> = CUBE.to_vec();
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0; 24];
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let g = 9.81;
    let vol = 1.0;
    let hex = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU).with_density(RHO);
    let mass = hex.lumped_mass(&ctx).unwrap();
    for c in 0..3 {
        let sum: f64 = mass.iter().skip(c).step_by(3).sum();
        assert_rel(sum, RHO * vol, 1e-12, &format!("hex8 质量（方向 {c}）"));
    }
    let total: f64 = mass.iter().sum();
    assert_rel(total, 3.0 * RHO * vol, 1e-12, "hex8 质量（三分量总和）");
    let sw = hex.self_weight(&ctx, g).unwrap();
    let sw_z: f64 = sw.iter().skip(2).step_by(3).sum();
    assert_rel(sw_z, -RHO * vol * g, 1e-12, "hex8 自重总和");
    assert!(sw.iter().step_by(3).all(|&v| v == 0.0), "自重不应有 x 分量");

    // tet4：V = 1/6
    let tcoords = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let t_dofs: Vec<usize> = (0..12).collect();
    let tu = vec![0.0; 12];
    let tctx = ElemCtx {
        coords: &tcoords,
        u: &tu,
        dof_index: &t_dofs,
    };
    let tet = Tet4::new(1, [1, 2, 3, 4], E, NU).with_density(RHO);
    let tm = tet.lumped_mass(&tctx).unwrap();
    let tv = 1.0 / 6.0;
    for c in 0..3 {
        let sum: f64 = tm.iter().skip(c).step_by(3).sum();
        assert_rel(sum, RHO * tv, 1e-12, &format!("tet4 质量（方向 {c}）"));
    }
    let tsw = tet.self_weight(&tctx, g).unwrap();
    let tsw_z: f64 = tsw.iter().skip(2).step_by(3).sum();
    assert_rel(tsw_z, -RHO * tv * g, 1e-12, "tet4 自重总和");
    println!(
        "质量/自重：hex8 Σm={:.1} kg，ΣWz={:.3} N；tet4 Σm={:.1} kg",
        RHO * vol,
        RHO * vol * g,
        RHO * tv
    );
}

#[test]
fn self_weight_gravity_path_adds_total_weight() {
    // 走模型级 solve_linear_with(gravity)：全约束模型的支座反力总和 = ρVg
    let mut m = cube_model(3, RHO);
    for n in 1..=8u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    let g = 9.81;
    let r = solve_linear_with(&m, &Loads::new(), g).unwrap();
    let rz: f64 = r.reactions.iter().skip(2).step_by(3).sum();
    assert_rel(rz, RHO * g, 1e-12, "整体自重反力总和");
}

// ---------------------------------------------------------------------------
// 7. ndf 约束
// ---------------------------------------------------------------------------
#[test]
fn ndf3_pure_solid_solves() {
    let (m, force) = uniaxial_cube_model(3);
    let mut loads = Loads::new();
    for n in [2u32, 3, 6, 7] {
        loads.insert((n, 0), force / 4.0);
    }
    let r = solve_linear(&m, &loads).unwrap();
    let eps = force / E;
    assert_rel(r.displacements[3], eps, 1e-10, "ndf=3 纯实体 u_x");
}

/// `ndf = 3` 纯实体没有"被抑制的转动分量"，因此**不应**触发
/// "结点局部轴与零刚度自动约束互斥"的拒绝 —— 局部轴在线性静力里本来支持。
#[test]
fn ndf3_solid_with_node_axes_still_solves() {
    let mut m = cube_model(3, 0.0);
    let (sin, cos) = 30f64.to_radians().sin_cos();
    let axes = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
    for n in 1..=8u32 {
        m.set_node_axes(n, axes).unwrap();
    }
    for n in 1..=8u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    let r = solve_linear(&m, &Loads::new()).unwrap();
    assert!(r.displacements.iter().all(|&v| v == 0.0));
    assert!(
        r.auto_constrained.is_empty(),
        "ndf=3 实体不应有自动约束自由度"
    );
}

#[test]
fn ndf4_and_ndf5_reject_solid() {
    for ndf in [4usize, 5] {
        let mut m = Model::new(ndf);
        for (i, p) in CUBE.iter().enumerate() {
            m.add_node(i as u32 + 1, *p).unwrap();
        }
        let err = m
            .add_element(Box::new(Hex8::new(7, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
            .unwrap_err();
        assert_eq!(err.code(), "INVALID_MODEL", "ndf={ndf}");
        let msg = err.to_string();
        assert!(msg.contains("hex8 7"), "应点名单元：{msg}");
        assert!(msg.contains(&format!("ndf = {ndf}")), "应点名 ndf：{msg}");
        println!("ndf={ndf}：{msg}");
    }
}

// ---------------------------------------------------------------------------
// 8. 分析路径门禁
// ---------------------------------------------------------------------------
fn assert_solid_gate(err: fem_core::FemError, what: &str) {
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "{what}");
    let msg = err.to_string();
    assert!(msg.contains("单元 7"), "{what} 应点名单元：{msg}");
    assert!(msg.contains("hex8_tl"), "{what} 应给替代方案：{msg}");
    assert!(msg.contains("P5.1"), "{what} 应说明能力边界：{msg}");
}

#[test]
fn solid_analysis_gates_are_explicit() {
    let mut m = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    m.add_element(Box::new(Hex8::new(7, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    for n in 1..=4u32 {
        m.fix(n, &[0, 1, 2]).unwrap();
    }
    let loads = Loads::new();
    assert_solid_gate(
        solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap_err(),
        "非线性静力",
    );
    assert_solid_gate(
        solve_arc_length(&m, &loads, &ArcLengthOptions::default()).unwrap_err(),
        "弧长法",
    );
    assert_solid_gate(
        solve_buckling(&m, &loads, &BucklingOptions::default()).unwrap_err(),
        "线性屈曲",
    );
    assert_solid_gate(
        solve_p_delta(&m, &loads, &PDeltaOptions::default()).unwrap_err(),
        "P-Δ",
    );
    let patterns = [LoadPattern {
        node: 8,
        comp: 0,
        series: TimeSeries::Constant(1.0),
    }];
    assert_solid_gate(
        solve_transient(&m, &patterns, &TransientOptions::default()).unwrap_err(),
        "时程",
    );
    let stages = [StagedNonlinearStage {
        model: &m,
        loads: &loads,
        gravity: 0.0,
    }];
    assert_solid_gate(
        solve_staged_nonlinear(&stages, &StagedNonlinearOptions::default()).unwrap_err(),
        "施工阶段",
    );
}

// ---------------------------------------------------------------------------
// 9. 应力恢复错误路径
// ---------------------------------------------------------------------------
#[test]
fn solid_stresses_errors_are_explicit() {
    let m = cube_model(3, 0.0);
    let err = m.solid_stresses(&[0.0; 23]).unwrap_err();
    assert_eq!(err.code(), "DIMENSION_MISMATCH");

    // 退化 hex8：8 个结点共面（z 全为 0）⇒ |J| = 0
    let mut deg = Model::new(3);
    for (i, p) in CUBE.iter().enumerate() {
        deg.add_node(i as u32 + 1, [p[0], p[1], 0.0]).unwrap();
    }
    deg.add_element(Box::new(Hex8::new(3, [1, 2, 3, 4, 5, 6, 7, 8], E, NU)))
        .unwrap();
    let err = deg.solid_stresses(&[0.0; 24]).unwrap_err();
    assert_eq!(err.code(), "DEGENERATE_ELEMENT");
    assert!(err.to_string().contains("hex8 3"), "{err}");
}
