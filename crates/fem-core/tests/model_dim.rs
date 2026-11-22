//! 模型**几何空间维数 `dim`** 的验收测试。
//!
//! ## 缺陷（`dim` 元数据之前）
//!
//! `ndf = 3` 既可能是 **3D 桁架**（分量 `0/1/2` = `u/v/w`），也可能是
//! **2D 框架**（分量 `0/1/2` = `u/v/θz`）。只看 `ndf` 无法区分，桁架若按 3D 取
//! `comps = [0,1,2]`，在 2D 框架模型里就会占用 `θz`：
//!
//! | 后果 | 表现 |
//! |---|---|
//! | 自重落到 `θz` | 支反力变成力矩量纲（实测 1925.2125 落在分量 2），竖向位移 0 |
//! | 集中质量 | 同时分到含 `θz` 的 3 个分量 |
//! | 零刚度自由度 | `θz` 被标"已使用"，纯桁架节点未约束时 `SingularMatrix` |
//!
//! 修法：`Model::dim`（几何维数，1/2/3）与 `ndf` 独立；建模层按
//! `min(ndf, dim)` 决定桁架的 `ndim`。`Model::new(ndf)` 保持 `dim = min(ndf, 3)`
//! （旧行为逐位不变），`Model::new_with_dim(ndf, dim)` 显式声明。
//!
//! ## 验收编号
//!
//! 1. [`frame_with_hangers_self_weight_stays_off_theta_z`]：2D 框架 + 桁架（`3/2`）
//!    自重不落到 `θz`（分量 2 反力 = 0，1e-15），并给出与旧 3D 行为（`Model::new(3)`）
//!    的实测对比；
//! 2. [`vertical_displacements_match_analytic`]：竖向位移解析对拍（1e-9）；
//! 3. [`pure_truss_in_dim2_has_no_singular_matrix`]：纯桁架节点 `θz` 为 `Unused`，
//!    不再 `SingularMatrix`（旧 3D 行为下同一几何确实奇异）；
//! 4. [`nodal_mass_only_on_planar_components`]：集中质量只落在 `[0,1]`；
//! 5. [`dim3_truss_bitwise_unchanged`]：`3/3` 与 `Model::new(3)` **逐位一致**；
//! 6. [`six_dof_dim3_truss_bitwise_unchanged`]：`6/3` 与旧 `Model::new(6)` 逐位一致，
//!    转角自由度剔除（`n_system_dofs`）；
//! 7. [`frame2d_guard`]：`Frame2D` 在**显式** `dim = 3` 下被拒绝（消息指引
//!    `dim=2` / `Frame3D`）、`dim = 2` 可用、旧 `Model::new(3)` 兼容；
//! 8. [`invalid_dim_is_invalid_model`]：非法 `dim`（0/4/>ndf）→ `INVALID_MODEL`、
//!    合法组合与旧构造器的 `dim()` 推导。

use fem_core::analysis::{solve_linear, solve_linear_with, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::truss::Truss;
use fem_core::error::FemError;
use fem_core::model::{DofState, Model};

const E: f64 = 200e9;
const A_FRAME: f64 = 0.01;
const I_FRAME: f64 = 1e-4;
const A_BRACE: f64 = 1e-3;
const RHO: f64 = 7850.0;
const G: f64 = 9.81;
const H: f64 = 3.0;
const L: f64 = 4.0;
/// 吊杆长度（节点 B → E）。
const HANG: f64 = 1.5;

fn rel_err(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-300)
}

fn expect_invalid_model(err: &FemError, what: &str) {
    assert!(
        matches!(err, FemError::Invalid(_)),
        "{what} 应返回 INVALID_MODEL，实际 {err:?}"
    );
    assert_eq!(err.code(), "INVALID_MODEL", "{what} 的错误码");
}

/// 门式刚架 + 两根**竖向吊杆桁架**（自重的水平分量为 0，框架不产生弯矩）。
///
/// 节点：A(0,0)、B(0,H)、C(L,H)、D(L,0) 构成框架；E(0,H−HANG) 吊在 B 下、
/// F(L,H−HANG) 吊在 C 下。吊杆只有竖向自重，因此框架只受竖向节点力：
/// 对称、无侧移、无弯矩 —— 柱脚 `θz` 反力在 2D 语义下应为 0。
///
/// * `dim2 = true` → `Model::new_with_dim(3, 2)`：吊杆按 `comps = [0,1]`
///   （不碰 `θz`）；吊点 E/F 的 `θz` 是 `Unused`，只约束水平（roller）。
/// * `dim2 = false` → 旧的 `Model::new(3)`：`dim` 推导为 3，吊杆按
///   `comps = [0,1,2]` 使用 `θz`；吊点 `θz` 被标"已使用"，需一并约束
///   （否则零刚度奇异）。
fn frame_with_hangers(dim2: bool) -> Model {
    let mut m = if dim2 {
        Model::new_with_dim(3, 2).unwrap()
    } else {
        Model::new(3)
    };
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap(); // A
    m.add_node(2, [0.0, H, 0.0]).unwrap(); // B
    m.add_node(3, [L, H, 0.0]).unwrap(); // C
    m.add_node(4, [L, 0.0, 0.0]).unwrap(); // D
    m.add_node(5, [0.0, H - HANG, 0.0]).unwrap(); // E（B 下吊点）
    m.add_node(6, [L, H - HANG, 0.0]).unwrap(); // F（C 下吊点）
    m.add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap();
    m.add_element(Box::new(Frame2D::new(2, [2, 3], E, A_FRAME, I_FRAME)))
        .unwrap();
    m.add_element(Box::new(Frame2D::new(3, [4, 3], E, A_FRAME, I_FRAME)))
        .unwrap();
    // 吊杆：空间维数按模型 dim 派生（与 wasm addTruss 同一规则）
    let ndim = m.ndf.min(m.dim());
    m.add_element(Box::new(
        Truss::new(4, [2, 5], E, A_BRACE, ndim).with_density(RHO),
    ))
    .unwrap();
    m.add_element(Box::new(
        Truss::new(5, [3, 6], E, A_BRACE, ndim).with_density(RHO),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap(); // 柱脚固结
    m.fix(4, &[0, 1, 2]).unwrap();
    // 吊点：只约束水平（roller），竖向自由
    if dim2 {
        m.fix(5, &[0]).unwrap();
        m.fix(6, &[0]).unwrap();
    } else {
        // 旧 3D 语义下 θz 被桁架"使用"、但无刚度：必须约束，否则奇异
        m.fix(5, &[0, 2]).unwrap();
        m.fix(6, &[0, 2]).unwrap();
    }
    m
}

/// 单根竖向吊杆桁架（纯桁架模型，`ndf = 3`，`dim = 2` 或旧 `dim = 3`）。
fn hanging_truss(dim2: bool) -> Model {
    let mut m = if dim2 {
        Model::new_with_dim(3, 2).unwrap()
    } else {
        Model::new(3)
    };
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [0.0, -L, 0.0]).unwrap();
    let ndim = m.ndf.min(m.dim());
    m.add_element(Box::new(
        Truss::new(1, [1, 2], E, A_BRACE, ndim).with_density(RHO),
    ))
    .unwrap();
    m.fix(1, &[0, 1]).unwrap(); // 顶端固定平动
    m.fix(2, &[0]).unwrap(); // 底端 roller（约束水平，竖向自由）
    m
}

/// 验收 1：**2D 框架 + 桁架自重不再落到 `θz`**，并给出与旧 3D 行为的对比。
#[test]
fn frame_with_hangers_self_weight_stays_off_theta_z() {
    let hanger_weight = RHO * A_BRACE * HANG * G; // 单根吊杆总重
    let total_weight = 2.0 * hanger_weight;

    // ---- 修复后：dim = 2 ----
    let m = frame_with_hangers(true);
    assert_eq!(m.dim(), 2);
    let r = solve_linear_with(&m, &Loads::new(), G).unwrap();

    // 1a. 全部自重都进入竖向分量：两柱脚竖向反力之和 = 桁架总重
    let sum_ry = r.reactions[1] + r.reactions[10];
    assert!(
        rel_err(sum_ry, total_weight) < 1e-12,
        "ΣRy = {sum_ry:e}，应等于吊杆总重 {total_weight:e}"
    );

    // 1b. θz（分量 2）反力 = 0：自重**没有**落到转角上
    let scale = total_weight * (L + H); // N·m 量纲的合理尺度
    for (pos, what) in [(0usize, "A"), (3usize, "D")] {
        let v = r.reactions[pos * 3 + 2];
        assert!(
            v.abs() <= 1e-15 * scale,
            "柱脚 {what} 的 θz 反力 = {v:e}，应≈0（自重不得落到 θz；尺度 {scale:e}）"
        );
    }
    // 无水平荷载 → 水平反力也为 0
    for d in [0usize, 9] {
        assert!(
            r.reactions[d].abs() <= 1e-15 * total_weight,
            "水平反力 reactions[{d}] = {:e}，应≈0",
            r.reactions[d]
        );
    }
    // 6 节点 × 3 − 2 个未使用的 θz（E/F）= 16 个系统自由度
    assert_eq!(r.n_system_dofs, 16, "2D 框架模型系统自由度数");

    // ---- 旧行为：dim = 3（Model::new(3)）—— 自重落到 θz ----
    let m_legacy = frame_with_hangers(false);
    assert_eq!(m_legacy.dim(), 3);
    let r_legacy = solve_linear_with(&m_legacy, &Loads::new(), G).unwrap();

    // 竖向反力 ≈ 0：自重全部变成力矩（缺陷的标志）
    let sum_ry_legacy = r_legacy.reactions[1] + r_legacy.reactions[10];
    assert!(
        sum_ry_legacy.abs() <= 1e-12 * total_weight,
        "旧 3D 行为下竖向反力应为 0（自重落到 θz），实际 {sum_ry_legacy:e}"
    );
    // θz 反力非零，且量级就是吊杆自重（N·m）
    let mz_a = r_legacy.reactions[2];
    assert!(
        mz_a.abs() > 1.0,
        "旧 3D 行为下柱脚 θz 反力应非零（自重落到 θz），实际 {mz_a:e} N·m"
    );

    println!(
        "2D 框架+桁架自重对比：dim=2 → θz 反力 = {:e} N·m，ΣRy = {sum_ry:e} N；\
         旧 dim=3 → θz 反力 = {mz_a:e} N·m，ΣRy = {sum_ry_legacy:e} N",
        r.reactions[2]
    );
}

/// 验收 2：竖向位移解析对拍（`1e-9`），同一框架 + 吊杆模型。
///
/// 以 [`frame_with_hangers`] 为对象：吊杆自重 `w = ρ·A·HANG·g` 以两端各一半
/// 的等效节点力施加。
///
/// ```text
///   N_hanger = w/2                         （吊杆轴力，两端半重）
///   柱 B 竖向轴压 = w/2（吊杆端力）+ w/2（外荷载）= w
///   u_y(B) = −w·H/(E·A_FRAME)
///   u_y(E) = u_y(B) − (w/2)·HANG/(E·A_BRACE)
/// ```
///
/// 另含「悬臂梁 + 竖向吊杆」的解析组合：
///
/// ```text
///   u_y(节点2，悬臂端) = −w·L³/(3EI)     （外荷载 w/2 + 吊杆端力 w/2 = w）
///   u_y(节点3，吊点底) = u_y(节点2) − (w/2)·HANG/(E·A_BRACE)
/// ```
#[test]
fn vertical_displacements_match_analytic() {
    let w = RHO * A_BRACE * HANG * G;
    let m = frame_with_hangers(true);
    let r = solve_linear_with(&m, &Loads::new(), G).unwrap();

    // B 位置 1，竖向分量 1 → 自由度 4；E 位置 4，竖向分量 1 → 自由度 13
    let uy_b = r.displacements[4];
    let expected_b = -w * H / (E * A_FRAME);
    assert!(
        rel_err(uy_b, expected_b) < 1e-9,
        "u_y(B) = {uy_b:e}，解析 {expected_b:e}"
    );
    let uy_e = r.displacements[13];
    let expected_e = expected_b - (w / 2.0) * HANG / (E * A_BRACE);
    assert!(
        rel_err(uy_e, expected_e) < 1e-9,
        "u_y(E) = {uy_e:e}，解析 {expected_e:e}（柱轴向 {expected_b:e} + 吊杆伸长）"
    );

    // ---- 悬臂梁 + 竖向吊杆：另一种荷载路径的解析对拍 ----
    let a_hanger = 4.0e-4;
    let mut mc = Model::new_with_dim(3, 2).unwrap();
    mc.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    mc.add_node(2, [L, 0.0, 0.0]).unwrap();
    mc.add_node(3, [L, -HANG, 0.0]).unwrap();
    mc.add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap();
    let ndim = mc.ndf.min(mc.dim()); // = 2：不碰 θz
    assert_eq!(ndim, 2);
    mc.add_element(Box::new(
        Truss::new(2, [2, 3], E, a_hanger, ndim).with_density(RHO),
    ))
    .unwrap();
    mc.fix(1, &[0, 1, 2]).unwrap();
    mc.fix(3, &[0]).unwrap(); // 吊点底 roller（约束水平）

    // 节点 3 只有桁架相连：θz 必须是 Unused（不进入方程组）
    let states = mc.dof_states().unwrap();
    assert_eq!(
        states[2][2],
        DofState::Unused,
        "纯桁架节点的 θz 应为 Unused"
    );
    assert_eq!(states[1][2], DofState::Active, "框架节点的 θz 应被使用");

    let rc = solve_linear_with(&mc, &Loads::new(), G).unwrap();
    let wc = RHO * a_hanger * HANG * G;
    // 悬臂端竖向荷载 = 自重等效节点力 wc/2 + 吊杆端力 wc/2 = wc
    let delta_frame = -wc * L.powi(3) / (3.0 * E * I_FRAME);
    let delta_hanger = -(wc / 2.0) * HANG / (E * a_hanger);
    // 节点 3 位置 2，竖向分量 1 → 自由度 7
    let expected = delta_frame + delta_hanger;
    assert!(
        rel_err(rc.displacements[7], expected) < 1e-9,
        "悬臂+吊杆 u_y(节点3) = {:e}，解析 {expected:e}（frame {delta_frame:e} + hanger {delta_hanger:e}）",
        rc.displacements[7]
    );
    assert!(
        rel_err(rc.displacements[4], delta_frame) < 1e-9,
        "悬臂端 u_y = {:e}，解析 {delta_frame:e}",
        rc.displacements[4]
    );
}

/// 验收 1（第三点）：纯桁架节点在 `dim = 2` 下 `θz` 为 `Unused`，不再奇异；
/// 旧 3D 行为（`ndim = 3`）下同一几何**确实** `SingularMatrix`。
#[test]
fn pure_truss_in_dim2_has_no_singular_matrix() {
    // ---- dim = 2 ----
    let m = hanging_truss(true);
    let states = m.dof_states().unwrap();
    for pos in 0..2 {
        assert_eq!(
            states[pos][2],
            DofState::Unused,
            "节点位置 {pos} 的 θz 应为 Unused"
        );
    }
    assert_eq!(states[0][0], DofState::Active);

    let r = solve_linear_with(&m, &Loads::new(), G).unwrap();
    // 2 节点 × 3 − 2 个未使用的 θz = 4 个系统自由度
    assert_eq!(r.n_system_dofs, 4, "纯桁架模型系统自由度数");
    // 悬挂杆自重伸长：u_y = −ρ·g·L²/(2E)
    let expected = -RHO * G * L * L / (2.0 * E);
    assert!(
        rel_err(r.displacements[4], expected) < 1e-12,
        "u_y = {:e}，解析 {expected:e}",
        r.displacements[4]
    );
    // 支反力：竖向 = 总重，θz = 0（未使用 → 不进入方程组）
    let weight = RHO * A_BRACE * L * G;
    assert!(
        rel_err(r.reactions[1], weight) < 1e-12,
        "R_y = {:e}，应为 {weight:e}",
        r.reactions[1]
    );
    assert_eq!(r.reactions[2], 0.0, "θz 反力必须为 0");

    // ---- 旧行为：ndim = 3（dim 未声明 → min(ndf,3)）→ θz 被标"已使用"但零刚度 ----
    let mut legacy = Model::new(3);
    legacy.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    legacy.add_node(2, [0.0, -L, 0.0]).unwrap();
    legacy
        .add_element(Box::new(
            Truss::new(1, [1, 2], E, A_BRACE, 3).with_density(RHO),
        ))
        .unwrap();
    legacy.fix(1, &[0, 1, 2]).unwrap();
    legacy.fix(2, &[0]).unwrap();
    let states = legacy.dof_states().unwrap();
    assert_eq!(states[0][2], DofState::Active, "旧行为把 θz 当已使用");
    match solve_linear_with(&legacy, &Loads::new(), G) {
        Err(FemError::SingularMatrix(_)) => {}
        other => panic!("旧 3D 行为应 SingularMatrix，实际 {other:?}"),
    }
}

/// 验收 4：集中质量只落在 `[0,1]` 两个平动分量（不含 `θz`）。
#[test]
fn nodal_mass_only_on_planar_components() {
    let m = hanging_truss(true);
    let r = solve_linear(&m, &Loads::new()).unwrap();
    // Truss::lumped_mass 的既有口径：两端各 half = ρ·A·L/2，**每个平动分量**
    // 各得 half（不是再按分量均分）。dim = 2 时只有 comp0/comp1 两个分量
    // → 质量向量总和 = 2 节点 × 2 分量 × half = 2·ρ·A·L。
    let half = 0.5 * RHO * A_BRACE * L;
    let sum: f64 = r.mass.iter().sum();
    assert!(
        rel_err(sum, 4.0 * half) < 1e-15,
        "质量向量总和 {sum:e}，应为 4·half = {:e}",
        4.0 * half
    );
    for pos in 0..2 {
        assert!(
            rel_err(r.mass[pos * 3], half) < 1e-15,
            "节点位置 {pos} 的 comp0 质量 = {:e}，应为 half = {:e}",
            r.mass[pos * 3],
            half
        );
        assert!(rel_err(r.mass[pos * 3 + 1], half) < 1e-15);
        assert_eq!(r.mass[pos * 3 + 2], 0.0, "节点位置 {pos} 的 θz 不得有质量");
    }

    // 旧 3D 行为：质量被摊到含 θz 的 3 个分量（缺陷）
    let legacy = {
        let mut m = Model::new(3);
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [0.0, -L, 0.0]).unwrap();
        m.add_element(Box::new(
            Truss::new(1, [1, 2], E, A_BRACE, 3).with_density(RHO),
        ))
        .unwrap();
        // 旧 3D 语义下 θz 被桁架"使用"但零刚度：约束它才可解（只为读质量）
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[0, 2]).unwrap();
        m
    };
    let rl = solve_linear(&legacy, &Loads::new()).unwrap();
    assert!(
        rl.mass[2] > 0.0,
        "旧 3D 行为下 θz 应分到质量，实际 {}",
        rl.mass[2]
    );
}

/// 构造 3D 桁架（与 `tests/truss_ndf.rs::legacy_3d_truss_unchanged` 同模型）。
fn truss3d_model(mut m: Model) -> Model {
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 4.0, 12.0]).unwrap();
    m.add_element(Box::new(
        Truss::new(1, [1, 2], E, A_FRAME, 3).with_density(RHO),
    ))
    .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[1, 2]).unwrap();
    m
}

/// 验收 5：`ndf = 3, dim = 3` 与旧 `Model::new(3)` **逐位一致**。
#[test]
fn dim3_truss_bitwise_unchanged() {
    let mut loads = Loads::new();
    loads.insert((2, 0), 1000.0);

    let legacy = truss3d_model(Model::new(3));
    let explicit = truss3d_model(Model::new_with_dim(3, 3).unwrap());
    assert_eq!(legacy.dim(), 3);
    assert_eq!(explicit.dim(), 3);
    assert!(!legacy.dim_is_declared());
    assert!(explicit.dim_is_declared());

    let a = solve_linear(&legacy, &loads).unwrap();
    let b = solve_linear(&explicit, &loads).unwrap();
    for i in 0..a.displacements.len() {
        assert_eq!(
            a.displacements[i].to_bits(),
            b.displacements[i].to_bits(),
            "位移自由度 {i} 应逐位一致"
        );
        assert_eq!(
            a.reactions[i].to_bits(),
            b.reactions[i].to_bits(),
            "反力自由度 {i}"
        );
        assert_eq!(a.mass[i].to_bits(), b.mass[i].to_bits(), "质量 {i}");
    }
    assert_eq!(a.n_system_dofs, b.n_system_dofs);

    // 与改造前（git HEAD）采集的位模式一致：u_x = P·L/(E·A·c_x²)
    assert_eq!(a.displacements[3].to_bits(), 0x3f1fff027a459fec);
    assert_eq!(a.displacements[4], 0.0);
    assert_eq!(a.displacements[5], 0.0);
}

/// 验收 6：`ndf = 6, dim = 3` 与旧 `Model::new(6)` 逐位一致；转角自由度被剔除。
#[test]
fn six_dof_dim3_truss_bitwise_unchanged() {
    let (l, p) = (5.0, 1000.0);
    let build = |m: &mut Model| {
        m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
        m.add_node(2, [l, 0.0, 0.0]).unwrap();
        let ndim = m.ndf.min(m.dim());
        assert_eq!(ndim, 3);
        m.add_element(Box::new(
            Truss::new(1, [1, 2], E, A_BRACE, ndim).with_density(RHO),
        ))
        .unwrap();
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(2, &[1, 2]).unwrap();
    };
    let mut legacy = Model::new(6);
    build(&mut legacy);
    let mut explicit = Model::new_with_dim(6, 3).unwrap();
    build(&mut explicit);

    let mut loads = Loads::new();
    loads.insert((2, 0), p);

    let a = solve_linear_with(&legacy, &loads, G).unwrap();
    let b = solve_linear_with(&explicit, &loads, G).unwrap();
    for i in 0..a.displacements.len() {
        assert_eq!(
            a.displacements[i].to_bits(),
            b.displacements[i].to_bits(),
            "u {i}"
        );
        assert_eq!(a.reactions[i].to_bits(), b.reactions[i].to_bits(), "R {i}");
        assert_eq!(a.mass[i].to_bits(), b.mass[i].to_bits(), "m {i}");
    }
    // 每节点只有前 3 个平动进入方程组
    assert_eq!(a.n_system_dofs, 6, "转角自由度应被剔除");
    for d in [3usize, 4, 5, 9, 10, 11] {
        assert_eq!(a.mass[d], 0.0, "转角自由度 {d} 不得有集中质量");
        assert_eq!(a.displacements[d], 0.0, "转角自由度 {d} 位移为 0");
    }
}

/// 验收 7：`Frame2D` / `Frame2DCorotational` 的 `dim` 守卫。
#[test]
fn frame2d_guard() {
    // 显式 dim = 3：拒绝，消息指引 dim=2 或 Frame3D
    let mut m = Model::new_with_dim(3, 3).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    let err = m
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2D + 显式 dim=3");
    let FemError::Invalid(msg) = &err else {
        unreachable!()
    };
    assert!(msg.contains("dim = 3"), "消息应给出当前 dim：{msg}");
    assert!(
        msg.contains("new_with_dim(3, 2)") && msg.contains("newWithDim(3, 2)"),
        "消息应指引声明 dim=2（内核 + wasm）：{msg}"
    );
    assert!(msg.contains("Frame3D"), "消息应指引 3D 单元：{msg}");
    assert!(m.elements.is_empty(), "非法单元不得进入模型");

    // Frame2DCorotational 同样被拒绝
    let mut m = Model::new_with_dim(3, 3).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    let err = m
        .add_element(Box::new(Frame2DCorotational::new(
            1,
            [1, 2],
            E,
            A_FRAME,
            I_FRAME,
        )))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2DCorotational + 显式 dim=3");

    // 显式 dim = 2：正常
    let mut m = Model::new_with_dim(3, 2).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap();
    assert_eq!(m.elements.len(), 1);

    // 显式 dim = 1：几何不是平面 → 拒绝
    let mut m = Model::new_with_dim(3, 1).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    let err = m
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2D + 显式 dim=1");

    // 旧 Model::new(3)：dim 未声明 → 向后兼容（接受）
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap();
    assert_eq!(m.elements.len(), 1, "旧 Model::new(3) 保持可用（兼容）");

    // ndf = 6：沿用既有拒绝（θz 在分量 5）
    let mut m = Model::new_with_dim(6, 3).unwrap();
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    let err = m
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A_FRAME, I_FRAME)))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2D + ndf=6");
}

/// 验收 8：非法 `dim` → `INVALID_MODEL`；合法组合与旧构造器的 `dim()` 推导。
#[test]
fn invalid_dim_is_invalid_model() {
    for (ndf, dim) in [
        (3usize, 0usize),
        (3, 4),
        (3, 5),
        (2, 3),
        (1, 2),
        (0, 1),
        (6, 9),
    ] {
        let err = Model::new_with_dim(ndf, dim).unwrap_err();
        expect_invalid_model(&err, &format!("new_with_dim({ndf}, {dim})"));
        let FemError::Invalid(msg) = &err else {
            unreachable!()
        };
        assert!(
            msg.contains("dim") || msg.contains("维数"),
            "消息应说明 dim 语义：{msg}"
        );
    }

    for (ndf, dim) in [
        (1usize, 1usize),
        (2, 1),
        (2, 2),
        (3, 1),
        (3, 2),
        (3, 3),
        (6, 2),
        (6, 3),
    ] {
        let m = Model::new_with_dim(ndf, dim).unwrap();
        assert_eq!(m.ndf, ndf);
        assert_eq!(m.dim(), dim);
        assert!(m.dim_is_declared(), "new_with_dim 应标记为显式声明");
    }

    // 旧构造器：dim = min(ndf, 3)，标记为"推导"（未声明）
    for (ndf, dim) in [(1usize, 1usize), (2, 2), (3, 3), (6, 3)] {
        let m = Model::new(ndf);
        assert_eq!(m.dim(), dim, "Model::new({ndf}) 的 dim");
        assert!(!m.dim_is_declared());
    }
}
