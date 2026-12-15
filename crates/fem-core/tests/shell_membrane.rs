//! **壳单元面内（膜）分布荷载**验证。
//!
//! `Shell4::membrane`（`with_membrane_load(q1, q2)` / wasm `setShellMembraneLoad`）
//! 是局部面内均布牵引 `(q1, q2)`（N/m²，沿 `e1` / `e2` 正向为正），与法向
//! `pressure` 相互独立、可同时存在。
//!
//! ## 覆盖
//!
//! 1. **一致节点力闭式**：平面矩形/平行四边形上 `f_i = (A/4)(q1 e1 + q2 e2)`，
//!    旋转后随局部轴走；一般平面梯形与**独立 2×2 Gauss 参考实现**对拍 1e-12；
//! 2. **翘曲四边形**：按局部**投影面积**与独立 Gauss 参考实现对拍 1e-12；
//! 3. **膜刚度（解析）**：单元素在面荷载下的**离散精确解**——四角位移是
//!    `q·L²/(E·t)` 的有理倍数（下面 `C` 表，由符号积分独立导出），1e-9 对拍；
//!    另有均匀应变 patch test：`ε11 = N/(E·t)` ⇒ `σ11 = N/t`（`N` 为每单位
//!    宽度的膜力，N/m）；
//! 4. **面内 + 法向同时**：等效节点力逐位相加、位移 = 两次独立求解之和（1e-12）；
//! 5. **方向约定**：四边固定板受面内牵引时荷载方向 = `arctan(q2/q1)`（1e-6）；
//!    均匀应力状态的主方向同样由 `membrane_stress` 恢复（1e-6）；
//! 6. **零荷载退化**：`membrane = None` 与 `(0,0)` 的 `tangent` /
//!    `equivalent_nodal_loads` / `self_weight` 全部 `to_bits` 逐位一致；
//! 7. **端力一致性**：`f_int = K·u − f_equiv` 扣掉膜荷载（与手工等效节点力
//!    模型对比 + 反力平衡 `ΣR = −q·A`）。
//!
//! ## 关于"均匀应变 ε11 = q/(E·t)"的量纲
//!
//! 面内均布牵引 `q`（N/m²）的一致节点力是 `∫N_i q dA`，在单元上相当于**面内
//! 体力**。连续体的体力平衡是 `dσ₁₁/dx = −q/t`，所以**面荷载**的精确解是应力
//! 沿加载方向线性变化，不是均匀应力。"四边自由方板 → 均匀 ε11 = q/(E·t)"只
//! 对应**沿边界的线牵引** `q`（N/m，每单位宽度膜力）。本文件把两者都验证：
//!
//! * 面荷载：`membrane_area_load_single_element_closed_form`（离散精确解 1e-9）；
//! * 线牵引：`uniform_uniaxial_tension_patch_matches_analytic`（连续解析 1e-12）。
//!
//! 二者都依赖同一条膜刚度路径，合起来证明"膜荷载真的进了膜刚度"。
//!
//! 符号：`+q1` 沿 `e1`（节点 1→2 边），`+q2` 沿 `e2 = e3 × e1`（`e3` 由节点
//! 1→2→3→4 右手定则）；与压力不同，膜荷载不随法向翻转。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::model::Model;

const GP: f64 = 0.577_350_269_189_625_8;

// ---------------------------------------------------------------------------
// 通用断言
// ---------------------------------------------------------------------------

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1e-300);
    let err = (actual - expected).abs() / scale;
    assert!(
        err < tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, &x| a.max(x.abs()))
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: 长度不同");
    let scale = max_abs(expected).max(1e-300);
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let err = (a - e).abs() / scale;
        assert!(
            err <= tol,
            "{what}[{i}]: 实际 {a:.12e}，期望 {e:.12e}，相对误差 {err:.3e} > {tol:.1e}"
        );
    }
}

fn assert_vec_bits(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: 长度不同");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what}[{i}]: {x:.17e} 与 {y:.17e} 不是逐位一致"
        );
    }
}

// ---------------------------------------------------------------------------
// 测试侧独立参考实现（不复用内核任何几何/形函数代码）
// ---------------------------------------------------------------------------

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Q4 形函数及其参数导数（独立写一份）。
fn shape_q4(xi: f64, eta: f64) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let node_xi = [-1.0, 1.0, 1.0, -1.0];
    let node_eta = [-1.0, -1.0, 1.0, 1.0];
    let mut n = [0.0f64; 4];
    let mut dxi = [0.0f64; 4];
    let mut deta = [0.0f64; 4];
    for i in 0..4 {
        let (sx, sy) = (node_xi[i], node_eta[i]);
        n[i] = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta);
        dxi[i] = 0.25 * sx * (1.0 + sy * eta);
        deta[i] = 0.25 * sy * (1.0 + sx * xi);
    }
    (n, dxi, deta)
}

/// 与内核 `local_frame` 同一 SAP2000 `(u, v, w)` 约定（独立实现）：
/// `w = normalize((p3−p1)×(p4−p2))`，`v = normalize(Z − (Z·w)w)`（竖向退化取 `+Y`），`u = v × w`。
fn local_frame_ref(coords: &[[f64; 3]; 4]) -> [[f64; 3]; 3] {
    let e3 = unit3(cross3(
        sub3(coords[2], coords[0]),
        sub3(coords[3], coords[1]),
    ));
    let z = [0.0, 0.0, 1.0];
    let d = dot3(z, e3);
    let vp = [z[0] - d * e3[0], z[1] - d * e3[1], z[2] - d * e3[2]];
    let e2 = if norm3(vp) > 1e-12 {
        unit3(vp)
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = unit3(cross3(e2, e3));
    [e1, e2, e3]
}

fn local_xy_ref(coords: &[[f64; 3]; 4], r: &[[f64; 3]; 3]) -> [[f64; 2]; 4] {
    let mut lxy = [[0.0f64; 2]; 4];
    for i in 0..4 {
        lxy[i][0] = dot3(r[0], coords[i]);
        lxy[i][1] = dot3(r[1], coords[i]);
    }
    lxy
}

/// 局部投影 2D 雅可比行列式（与内核 `jac_at` 的 `det` 同一量）。
fn jac_det_ref(lxy: &[[f64; 2]; 4], xi: f64, eta: f64) -> f64 {
    let (_, dxi, deta) = shape_q4(xi, eta);
    let mut xs = 0.0;
    let mut ys = 0.0;
    let mut xe = 0.0;
    let mut ye = 0.0;
    for i in 0..4 {
        xs += dxi[i] * lxy[i][0];
        ys += dxi[i] * lxy[i][1];
        xe += deta[i] * lxy[i][0];
        ye += deta[i] * lxy[i][1];
    }
    xs * ye - ys * xe
}

/// **独立参考实现**：膜荷载一致节点力
/// `f_i = ∫ N_i (q1 e1 + q2 e2) dA`，2×2 Gauss、局部投影面积、局部→全局 `Rᵀ`。
fn reference_membrane_loads(coords: &[[f64; 3]; 4], q1: f64, q2: f64) -> Vec<f64> {
    let r = local_frame_ref(coords);
    let lxy = local_xy_ref(coords, &r);
    let mut fl = [0.0f64; 24];
    for &gx in &[-GP, GP] {
        for &gy in &[-GP, GP] {
            let (n, _, _) = shape_q4(gx, gy);
            let det = jac_det_ref(&lxy, gx, gy).abs();
            for i in 0..4 {
                fl[6 * i] += n[i] * q1 * det;
                fl[6 * i + 1] += n[i] * q2 * det;
            }
        }
    }
    let mut f = vec![0.0f64; 24];
    for i in 0..4 {
        for a in 0..3 {
            let mut s = 0.0;
            for b in 0..3 {
                s += r[b][a] * fl[6 * i + b];
            }
            f[6 * i + a] = s;
        }
    }
    f
}

/// 局部投影像的 2D 面积 `A_proj = ∫|det J_2D| dξdη`（2×2 Gauss）。
fn projected_area_ref(coords: &[[f64; 3]; 4]) -> f64 {
    let r = local_frame_ref(coords);
    let lxy = local_xy_ref(coords, &r);
    let mut a = 0.0;
    for &gx in &[-GP, GP] {
        for &gy in &[-GP, GP] {
            a += jac_det_ref(&lxy, gx, gy).abs();
        }
    }
    a
}

fn ctx_of<'a>(coords: &'a [[f64; 3]; 4], u: &'a [f64], dofs: &'a [usize]) -> ElemCtx<'a> {
    ElemCtx {
        coords,
        u,
        dof_index: dofs,
    }
}

fn parallelogram_coords() -> [[f64; 3]; 4] {
    // (0,0),(2,0),(2,1),(0,1)：矩形，A = 2
    [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

// ---------------------------------------------------------------------------
// 1. 一致节点力：矩形 / 旋转 / 一般四边形
// ---------------------------------------------------------------------------

/// 平面矩形：`f_i = (A/4)(q1 e1 + q2 e2)`（闭式，1e-12）。
#[test]
fn rectangle_membrane_load_is_area_over_four() {
    let coords = parallelogram_coords();
    let (q1, q2, area) = (300.0, -200.0, 2.0);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(q1, q2);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    // 局部 e1=+x, e2=+y，故每节点 [A/4·q1, A/4·q2, 0]
    let want = [area / 4.0 * q1, area / 4.0 * q2, 0.0];
    for i in 0..4 {
        for c in 0..3 {
            assert_rel(f[6 * i + c], want[c], 1e-12, &format!("矩形节点{i}分量{c}"));
        }
        // 转动分量为 0（膜荷载只作用在平动）
        for c in 3..6 {
            assert_eq!(f[6 * i + c], 0.0, "矩形节点{i}转动分量{c}应为 0");
        }
    }
    // 合力 = q1·A e1 + q2·A e2
    let sx: f64 = (0..4).map(|i| f[6 * i]).sum();
    let sy: f64 = (0..4).map(|i| f[6 * i + 1]).sum();
    assert_rel(sx, q1 * area, 1e-12, "矩形合力 x");
    assert_rel(sy, q2 * area, 1e-12, "矩形合力 y");
}

/// 旋转后的平面矩形：节点力随局部轴 `(e1,e2)` 一起转（块对角正交变换）。
#[test]
fn rotated_plate_membrane_load_follows_local_axes() {
    // 先绕 z 转 30°，再整体平移到 (5,-2,3)
    let rad = 30.0f64.to_radians();
    let (s, c) = rad.sin_cos();
    let base = parallelogram_coords();
    let mut coords = [[0.0f64; 3]; 4];
    for i in 0..4 {
        let (x, y, z) = (base[i][0], base[i][1], base[i][2]);
        coords[i] = [c * x - s * y + 5.0, s * x + c * y - 2.0, z + 3.0];
    }
    let (q1, q2) = (300.0, -200.0);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(q1, q2);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    let r = local_frame_ref(&coords);
    let area = projected_area_ref(&coords);
    let mut want = vec![0.0f64; 24];
    for i in 0..4 {
        for a in 0..3 {
            want[6 * i + a] = area / 4.0 * (q1 * r[0][a] + q2 * r[1][a]);
        }
    }
    assert_vec_close(&f, &want, 1e-12, "旋转矩形节点力");
}

/// 一般平面四边形（梯形）：与独立 2×2 Gauss 参考实现对拍；`Σf = q·A`。
///
/// 注意节点力**不再**是 `q·A/4`：`det J` 非常数。这里同时给出反例断言，
/// 防止将来把矩形闭式硬编码到一般四边形。
#[test]
fn general_quad_membrane_load_matches_gauss_reference() {
    // 梯形：(0,0),(2,0),(3,1),(0,1)，面积 = 2.5
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let (q1, q2) = (1234.5, -678.9);
    let area = 2.5;
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(q1, q2);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    let want = reference_membrane_loads(&coords, q1, q2);
    assert_vec_close(&f, &want, 1e-12, "梯形节点力");

    let sx: f64 = (0..4).map(|i| f[6 * i]).sum();
    let sy: f64 = (0..4).map(|i| f[6 * i + 1]).sum();
    assert_rel(sx, q1 * area, 1e-12, "梯形合力 x = q1·A");
    assert_rel(sy, q2 * area, 1e-12, "梯形合力 y = q2·A");

    // 反例：一般四边形上 f_i ≠ (A/4)(q1,q2)。若这里相等，说明 detJ 恰为常数，
    // 那才是平行四边形特例。
    let uniform_share = [area / 4.0 * q1, area / 4.0 * q2, 0.0];
    let mut any_diff = false;
    for i in 0..4 {
        for c in 0..3 {
            if (f[6 * i + c] - uniform_share[c]).abs() > 1e-9 * uniform_share[c].abs().max(1.0) {
                any_diff = true;
            }
        }
    }
    assert!(
        any_diff,
        "梯形上节点力不应等于 q·A/4（det J 非常数）；一般四边形必须走 Gauss"
    );
}

// ---------------------------------------------------------------------------
// 2. 翘曲四边形：投影面积 + 独立 Gauss 参考
// ---------------------------------------------------------------------------

#[test]
fn warped_quad_membrane_load_matches_gauss_reference() {
    // 对角两点分别抬起 ±0.1（非共面）
    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.1],
        [0.0, 1.0, -0.1],
    ];
    let (q1, q2) = (800.0, 1200.0);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(q1, q2);
    let f = el.equivalent_nodal_loads(&ctx).unwrap();

    // 独立参考：局部投影坐标 + 2×2 Gauss + Rᵀ
    let want = reference_membrane_loads(&coords, q1, q2);
    assert_vec_close(&f, &want, 1e-12, "翘曲四边形节点力");

    // 转动分量为 0
    for i in 0..4 {
        for c in 3..6 {
            assert_eq!(f[6 * i + c], 0.0, "翘曲四边形节点{i}转动分量{c}应为 0");
        }
    }

    // 合力 = q1·A_proj·e1 + q2·A_proj·e2（投影面积，不是真实曲面面积）
    let r = local_frame_ref(&coords);
    let a_proj = projected_area_ref(&coords);
    let mut sum = [0.0f64; 3];
    for i in 0..4 {
        for a in 0..3 {
            sum[a] += f[6 * i + a];
        }
    }
    for a in 0..3 {
        assert_rel(
            sum[a],
            a_proj * (q1 * r[0][a] + q2 * r[1][a]),
            1e-12,
            &format!("翘曲四边形合力分量{a}"),
        );
    }
    // 真实曲面面积明显大于投影面积（翘曲确实被"投影"掉了）
    let warped_area = {
        // 4 个三角形拼成的双线性曲面面积（独立几何量，仅用于确认翘曲量级）
        let mut area = 0.0;
        for &(i, j, k) in &[(0usize, 1usize, 2usize), (0, 2, 3)] {
            let e1v = sub3(coords[j], coords[i]);
            let e2v = sub3(coords[k], coords[i]);
            area += 0.5 * norm3(cross3(e1v, e2v));
        }
        area
    };
    assert!(
        warped_area > a_proj * (1.0 + 1e-4),
        "测试几何翘曲量级太小：真实面积 {warped_area} 与投影面积 {a_proj} 几乎相同"
    );
}

// ---------------------------------------------------------------------------
// 3. 膜刚度：面荷载的离散精确解 + 均匀应变 patch test
// ---------------------------------------------------------------------------

/// **单元素、面内均布牵引 `q1 = q` 的离散精确解**（四角位移 vs 解析，1e-9）。
///
/// 对边长为 `L` 的平面正方形单元，`E, ν, t` 固定、约束 `u₁=v₁=0`、`v₂=0`、
/// 以及三点 `w=0`（消掉面外刚体模态），线性方程组的精确解是
///
/// ```text
///   u = C[i][a] · q·L²/(E·t)
/// ```
///
/// 其中有理系数 `C` 由对 Q4 单元矩阵做**符号积分**后解 5×5 线性系统独立导出
/// （ν = 3/10）：
///
/// ```text
///   节点1 (68/45, 0)   节点2 (253/90, −209/180)   节点3 (299/90, 31/36)
/// ```
///
/// 这不是连续体解析解：面荷载是面内体力，连续解是线性应力；这里的"解析"
/// 是 **有限元离散方程的闭式解**。它同时证明了膜荷载确实进入了膜刚度
/// `K`（否则四角位移不会按上面的有理系数分布）。
#[test]
fn membrane_area_load_single_element_closed_form() {
    let (e, nu, t, l, q) = (200e9, 0.3, 0.02, 1.0, 1000.0);
    let mut model = Model::new(6);
    model.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    model.add_node(2, [l, 0.0, 0.0]).unwrap();
    model.add_node(3, [l, l, 0.0]).unwrap();
    model.add_node(4, [0.0, l, 0.0]).unwrap();
    model
        .add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], e, nu, t).with_membrane_load(q, 0.0),
        ))
        .unwrap();
    // 面内 3 个刚体模态
    model.fix(1, &[0, 1]).unwrap();
    model.fix(2, &[1]).unwrap();
    // 面外 3 个刚体模态（三点非共线 w=0；与膜块解耦，不影响面内解）
    model.fix(1, &[2]).unwrap();
    model.fix(2, &[2]).unwrap();
    model.fix(4, &[2]).unwrap();

    let r = solve_linear(&model, &Loads::new()).unwrap();
    let u = &r.displacements;
    let s = q * l * l / (e * t);
    let c = [
        [0.0, 0.0],
        [68.0 / 45.0, 0.0],
        [253.0 / 90.0, -209.0 / 180.0],
        [299.0 / 90.0, 31.0 / 36.0],
    ];
    for i in 0..4 {
        let ux = c[i][0] * s;
        let uy = c[i][1] * s;
        if i == 0 {
            assert_rel(u[0], 0.0, 1e-12, "节点1 ux（约束）");
            assert_rel(u[1], 0.0, 1e-12, "节点1 uy（约束）");
        } else {
            assert_rel(
                u[6 * i],
                ux,
                1e-9,
                &format!("节点{} ux（面荷载离散闭式）", i + 1),
            );
            if i == 1 {
                assert_rel(u[6 * i + 1], 0.0, 1e-12, "节点2 uy（约束）");
            } else {
                assert_rel(
                    u[6 * i + 1],
                    uy,
                    1e-9,
                    &format!("节点{} uy（面荷载离散闭式）", i + 1),
                );
            }
        }
        // 面外/转动分量在本荷载下应为 0（膜-弯解耦）
        assert!(
            u[6 * i + 2].abs() <= 1e-12 * s.max(1e-300) + 1e-30,
            "节点{} w 应为 0，实际 {:.3e}",
            i + 1,
            u[6 * i + 2]
        );
        for c2 in 3..6 {
            assert!(
                u[6 * i + c2].abs() <= 1e-12 * s.max(1e-300) + 1e-30,
                "节点{} 转动分量{c2} 应为 0，实际 {:.3e}",
                i + 1,
                u[6 * i + c2]
            );
        }
    }
}

/// **均匀单轴拉伸 patch test**：`ε11 = N/(E·t)` ⇒ `σ11 = N/t`（连续解析，1e-12）。
///
/// 这里 `N` 是**每单位宽度的膜力**（N/m）；它对应的是沿两条对边的**线牵引**
/// `N`，不是面荷载 `q`（N/m²）。两者量纲不同：面荷载 `q` 的一致节点力是 `q·A/4`。
/// 本用例用**给定位移场**直接检验膜刚度与应力恢复：
///
/// * 位移 `u_x = ε11 x`、`u_y = −ν ε11 y` 下，`σ11 = E ε11`、`σ22 = σ12 = 0`；
/// * 对应的节点力 `K·u` 恰好是两边线牵引的一致节点力 `±N·L/2`（x 向）。
#[test]
fn uniform_uniaxial_tension_patch_matches_analytic() {
    let (e, nu, t, l, n_force) = (200e9, 0.3, 0.02, 2.0, 5000.0f64);
    let coords = [[0.0, 0.0, 0.0], [l, 0.0, 0.0], [l, l, 0.0], [0.0, l, 0.0]];
    let eps = n_force / (e * t);
    // 均匀应变场（plane stress 单轴：ε22 = −ν ε11）
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        u[6 * i] = eps * p[0];
        u[6 * i + 1] = -nu * eps * p[1];
    }
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], e, nu, t);
    let (_, f) = el.tangent(&ctx).unwrap();

    // σ11 = E·ε11 = N/t，σ22 = σ12 = 0（零项用绝对容差，避免 0/0 相对误差）
    let sigma = n_force / t;
    for s in el.membrane_stress(&ctx).unwrap() {
        assert_rel(s[0], sigma, 1e-12, "patch test σ11");
        assert!(
            s[1].abs() <= 1e-12 * sigma,
            "patch test σ22 应为 0，实际 {:.3e}",
            s[1]
        );
        assert!(
            s[2].abs() <= 1e-12 * sigma,
            "patch test σ12 应为 0，实际 {:.3e}",
            s[2]
        );
    }

    // K·u 的一致节点力：x = ±N·L/2（左节点 −、右节点 +），y = 0
    let half = n_force * l / 2.0;
    let want_x = [-half, half, half, -half];
    for i in 0..4 {
        assert_rel(
            f[6 * i],
            want_x[i],
            1e-12,
            &format!("patch test 节点{i} fx"),
        );
        assert!(
            f[6 * i + 1].abs() <= 1e-12 * half,
            "patch test 节点{i} fy 应为 0，实际 {:.3e}",
            f[6 * i + 1]
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 方向：四边固定板的面内牵引 + 均匀应力的主方向
// ---------------------------------------------------------------------------

/// 四边固定（全 6 自由度）方板受面内牵引 `(q1,q2)`：
/// 各节点反力 = `−(A/4)(q1,q2)`，方向 = `arctan(q2/q1)`（1e-6）。
///
/// 固定板没有位移，荷载全部由支座承担；这正是"方向约定"最干净的探针。
#[test]
fn clamped_plate_shear_load_direction() {
    let coords = parallelogram_coords(); // A = 2
    let area = 2.0;
    let (q1, q2) = (3000.0f64, 4000.0f64);
    let theta = q2.atan2(q1);
    let mut model = Model::new(6);
    for (i, p) in coords.iter().enumerate() {
        model.add_node((i + 1) as u32, *p).unwrap();
    }
    model
        .add_element(Box::new(
            Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1).with_membrane_load(q1, q2),
        ))
        .unwrap();
    let all: Vec<usize> = (0..6).collect();
    for i in 1..=4u32 {
        model.fix(i, &all).unwrap();
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    for i in 0..4 {
        let rx = r.reactions[6 * i];
        let ry = r.reactions[6 * i + 1];
        // 反力 = −f_equiv，故荷载方向 = atan2(−ry, −rx)
        let got = (-ry).atan2(-rx);
        let err = (got - theta).abs();
        assert!(
            err < 1e-6,
            "节点{}: 面内牵引方向 {got:.9} rad，期望 arctan(q2/q1) = {theta:.9} rad",
            i + 1
        );
        assert_rel(-rx, area / 4.0 * q1, 1e-12, "固定板反力分量 x");
        assert_rel(-ry, area / 4.0 * q2, 1e-12, "固定板反力分量 y");
    }
}

/// 均匀应力状态的主方向：用给定位移场构造沿 `θ = arctan(q2/q1)` 的单轴应力，
/// `membrane_stress` 恢复的主方向 = `θ`（1e-6）。
///
/// 这是对面内剪/双轴荷载"主应力方向"的物理验收；`(q1,q2)` 只用于定义方向。
#[test]
fn uniform_stress_principal_direction_matches_atan_q2_q1() {
    let (e, nu) = (200e9, 0.3);
    let (q1, q2) = (3.0f64, 4.0f64); // θ = atan2(4,3)
    let theta = q2.atan2(q1);
    let sigma0 = 10e6;
    // n = (cosθ, sinθ)，σ = σ0 n⊗n；平面应力 ε = (σ − ν·tr(σ)·I)/E
    let (s, c) = theta.sin_cos();
    let eps11 = sigma0 * (c * c - nu * s * s) / e;
    let eps22 = sigma0 * (s * s - nu * c * c) / e;
    let gamma12 = 2.0 * (1.0 + nu) * sigma0 * s * c / e;

    let coords = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let mut u = vec![0.0f64; 24];
    for (i, p) in coords.iter().enumerate() {
        // u_x = ε11 x + γ12/2 y，u_y = ε22 y + γ12/2 x
        u[6 * i] = eps11 * p[0] + 0.5 * gamma12 * p[1];
        u[6 * i + 1] = eps22 * p[1] + 0.5 * gamma12 * p[0];
    }
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = ctx_of(&coords, &u, &dofs);
    let el = Shell4::new(1, [1, 2, 3, 4], e, nu, 0.1);
    for sig in el.membrane_stress(&ctx).unwrap() {
        // 主方向 = ½·atan2(2σ12, σ11−σ22)
        let got = 0.5 * (2.0 * sig[2]).atan2(sig[0] - sig[1]);
        let err = (got - theta).abs();
        assert!(
            err < 1e-6,
            "主应力方向 {got:.9} rad，期望 arctan(q2/q1) = {theta:.9} rad（σ = {sig:?}）"
        );
        assert_rel(sig[0], sigma0 * c * c, 1e-12, "主方向 σ11");
        assert_rel(sig[1], sigma0 * s * s, 1e-12, "主方向 σ22");
        assert_rel(sig[2], sigma0 * s * c, 1e-12, "主方向 σ12");
    }
}

// ---------------------------------------------------------------------------
// 5. 面内 + 法向同时在：等效节点力/位移线性叠加
// ---------------------------------------------------------------------------

#[test]
fn pressure_and_membrane_superpose() {
    let coords = parallelogram_coords(); // 2×1 矩形
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ctx_of(&coords, &u, &dofs);
    let base = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let with_p = base.clone().with_pressure(-1200.0);
    let with_m = base.clone().with_membrane_load(900.0, -450.0);
    let with_both = base
        .clone()
        .with_pressure(-1200.0)
        .with_membrane_load(900.0, -450.0);

    let fp = with_p.equivalent_nodal_loads(&ctx).unwrap();
    let fm = with_m.equivalent_nodal_loads(&ctx).unwrap();
    let fb = with_both.equivalent_nodal_loads(&ctx).unwrap();
    // 内核实现是「先压力、再 += 膜荷载」，与测试侧逐分量 p+m 的加法顺序相同
    let mut want = fp.clone();
    for (a, b) in want.iter_mut().zip(fm.iter()) {
        *a += b;
    }
    assert_vec_bits(&fb, &want, "压力+膜等效节点力逐位相加");

    // 位移也线性叠加：同一单元、夹住两边（节点 1/4 全固定）
    let build = |el: Shell4| {
        let mut model = Model::new(6);
        for (i, p) in coords.iter().enumerate() {
            model.add_node((i + 1) as u32, *p).unwrap();
        }
        model.add_element(Box::new(el)).unwrap();
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        solve_linear(&model, &Loads::new()).unwrap().displacements
    };
    let up = build(base.clone().with_pressure(-1200.0));
    let um = build(base.clone().with_membrane_load(900.0, -450.0));
    let ub = build(with_both);
    let scale = max_abs(&ub).max(max_abs(&up)).max(max_abs(&um)).max(1e-300);
    for i in 0..up.len() {
        let want = up[i] + um[i];
        assert!(
            (ub[i] - want).abs() <= 1e-12 * scale,
            "叠加自由度 {i}: both {:.12e} vs p+m {:.12e}",
            ub[i],
            want
        );
    }
}

// ---------------------------------------------------------------------------
// 6. 零荷载退化：to_bits 逐位一致
// ---------------------------------------------------------------------------

#[test]
fn zero_membrane_is_bit_identical_to_no_membrane() {
    let coords = parallelogram_coords();
    let dofs: Vec<usize> = (0..24).collect();
    // 给一个非零位移，让 tangent 的 K·u 项也参与比较
    let mut u = vec![0.0f64; 24];
    for (i, &v) in [
        1.0e-5, -2.0e-5, 3.0e-6, 1.0e-7, -2.0e-7, 3.0e-7, 4.0e-5, 5.0e-6, -6.0e-6, 2.0e-8, -3.0e-8,
        4.0e-8,
    ]
    .iter()
    .enumerate()
    {
        u[i] = v;
    }
    let ctx = ctx_of(&coords, &u, &dofs);

    let a = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let b = a.clone().with_membrane_load(0.0, 0.0);
    let fa = a.equivalent_nodal_loads(&ctx).unwrap();
    let fb = b.equivalent_nodal_loads(&ctx).unwrap();
    assert_vec_bits(&fb, &fa, "membrane=(0,0) vs None：等效节点力");
    assert_vec_bits(&fa, &[0.0; 24], "membrane=None：等效节点力全零");
    let (ka, fia) = a.tangent(&ctx).unwrap();
    let (kb, fib) = b.tangent(&ctx).unwrap();
    assert_vec_bits(&kb, &ka, "membrane=(0,0) vs None：切线刚度");
    assert_vec_bits(&fib, &fia, "membrane=(0,0) vs None：内力");

    // 压力-only vs 压力+(0,0) 也要逐位一致
    let p = a.clone().with_pressure(-700.0);
    let pm = a.clone().with_pressure(-700.0).with_membrane_load(0.0, 0.0);
    assert_vec_bits(
        &pm.equivalent_nodal_loads(&ctx).unwrap(),
        &p.equivalent_nodal_loads(&ctx).unwrap(),
        "压力 + membrane=(0,0) vs 压力",
    );
    let (kp, fip) = p.tangent(&ctx).unwrap();
    let (kpm, fipm) = pm.tangent(&ctx).unwrap();
    assert_vec_bits(&kpm, &kp, "压力 + membrane=(0,0) vs 压力：切线刚度");
    assert_vec_bits(&fipm, &fip, "压力 + membrane=(0,0) vs 压力：内力");

    // 先设非零再清零，(0,0) 与 None 逐位一致
    let mut c = a.clone();
    c.set_membrane_load(123.0, -456.0);
    c.set_membrane_load(0.0, 0.0);
    assert_vec_bits(
        &c.equivalent_nodal_loads(&ctx).unwrap(),
        &fa,
        "set(0,0) 覆盖非零膜荷载后 vs None",
    );

    // 自重不受影响
    let d = a.clone().with_density(7850.0);
    let dm = a.clone().with_density(7850.0).with_membrane_load(0.0, 0.0);
    assert_vec_bits(
        &dm.self_weight(&ctx, 9.81).unwrap(),
        &d.self_weight(&ctx, 9.81).unwrap(),
        "自重不受膜荷载影响",
    );
    assert_vec_bits(
        &dm.lumped_mass(&ctx).unwrap(),
        &d.lumped_mass(&ctx).unwrap(),
        "集中质量不受膜荷载影响",
    );
}

// ---------------------------------------------------------------------------
// 7. 端力一致性：f_int = K·u − f_equiv 扣掉膜荷载
// ---------------------------------------------------------------------------

/// 膜荷载模型 vs **手工等效节点力**模型：位移、端力一致（1e-12）。
///
/// 手工模型用 `Loads` 施加 `f_i = (A/4)(q1 e1 + q2 e2)`，内核模型用单元属性；
/// 两者若不一致，说明 `f_int` 没有扣掉膜荷载（或荷载装配路径不一致）。
#[test]
fn membrane_end_forces_match_manual_nodal_load_model() {
    let (e, nu, t) = (200e9, 0.3, 0.1);
    let coords = parallelogram_coords(); // A=2
    let (q1, q2) = (2500.0, -1800.0);
    let area = 2.0;

    let build = |use_attribute: bool| {
        let mut model = Model::new(6);
        for (i, p) in coords.iter().enumerate() {
            model.add_node((i + 1) as u32, *p).unwrap();
        }
        let el = if use_attribute {
            Shell4::new(1, [1, 2, 3, 4], e, nu, t).with_membrane_load(q1, q2)
        } else {
            Shell4::new(1, [1, 2, 3, 4], e, nu, t)
        };
        model.add_element(Box::new(el)).unwrap();
        // 左边缘（节点 1/4）全固定，右边缘自由
        model.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        model.fix(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        let mut loads = Loads::new();
        if !use_attribute {
            // 局部 e1=+x, e2=+y：每节点 f = (A/4)(q1,q2)
            for i in 0..4u32 {
                loads.insert((i + 1, 0), area / 4.0 * q1);
                loads.insert((i + 1, 1), area / 4.0 * q2);
            }
        }
        (model, loads)
    };

    let (m_attr, loads_attr) = build(true);
    let (m_manual, loads_manual) = build(false);
    let r_attr = solve_linear(&m_attr, &loads_attr).unwrap();
    let r_manual = solve_linear(&m_manual, &loads_manual).unwrap();

    let scale = max_abs(&r_manual.displacements).max(1e-300);
    for (i, (a, b)) in r_attr
        .displacements
        .iter()
        .zip(r_manual.displacements.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() <= 1e-12 * scale,
            "自由度 {i}: 膜荷载模型 {a:.12e} vs 手工节点力 {b:.12e}"
        );
    }
    // 端力语义：单元属性模型 f_int = K·u − f_equiv；手工模型 f_int = K·u。
    // 因此两者应满足 `attr + f_equiv == manual`（这正是"扣掉膜荷载"的恒等式）。
    assert_eq!(r_attr.element_forces.len(), 1);
    let el = Shell4::new(1, [1, 2, 3, 4], e, nu, t).with_membrane_load(q1, q2);
    let coords_el = coords;
    let u_attr = r_attr.displacements.clone();
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = ElemCtx {
        coords: &coords_el,
        u: &u_attr,
        dof_index: &dofs,
    };
    let f_equiv = el.equivalent_nodal_loads(&ctx).unwrap();
    let mut manual_from_attr = r_attr.element_forces[0].local.clone();
    for (a, b) in manual_from_attr.iter_mut().zip(f_equiv.iter()) {
        *a += b;
    }
    assert_vec_close(
        &manual_from_attr,
        &r_manual.element_forces[0].local,
        1e-12,
        "attr 端力 + f_equiv == 手工节点力模型端力",
    );

    // 反力平衡：ΣR = −q·A（左边缘两节点）
    let sum_rx: f64 = (0..4).map(|i| r_attr.reactions[6 * i]).sum();
    let sum_ry: f64 = (0..4).map(|i| r_attr.reactions[6 * i + 1]).sum();
    assert_rel(sum_rx, -q1 * area, 1e-12, "反力平衡 ΣRx = −q1·A");
    assert_rel(sum_ry, -q2 * area, 1e-12, "反力平衡 ΣRy = −q2·A");

    // 自由节点（2/3）处膜内力应为零（节点平衡）
    for i in [1usize, 2usize] {
        for a in 0..3 {
            let v = r_attr.element_forces[0].local[6 * i + a];
            assert!(
                v.abs() <= 1e-10 * (q1.abs() * area).max(1.0),
                "自由节点{} 端力分量{a} 应为零，实际 {v:.3e}",
                i + 1
            );
        }
    }
}

/// 同一几何、同一给定位移：加了膜荷载后的内力 = 无膜内力 − 膜等效荷载（1e-12）。
#[test]
fn membrane_is_deducted_from_internal_forces() {
    let coords = parallelogram_coords();
    let dofs: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for (i, &v) in [
        1.2e-5, -3.4e-5, 2.0e-6, 1.0e-7, -2.0e-7, 3.0e-7, 5.0e-5, 6.0e-6, -7.0e-6, 2.0e-8, -3.0e-8,
        4.0e-8,
    ]
    .iter()
    .enumerate()
    {
        u[i] = v;
    }
    let ctx = ctx_of(&coords, &u, &dofs);
    let (q1, q2) = (1500.0, -900.0);
    let base = Shell4::new(1, [1, 2, 3, 4], 200e9, 0.3, 0.1);
    let with_m = base.clone().with_membrane_load(q1, q2);
    let (_, f0) = base.tangent(&ctx).unwrap();
    let (_, f1) = with_m.tangent(&ctx).unwrap();
    let fm = with_m.equivalent_nodal_loads(&ctx).unwrap();
    // f0 − f1 = f_equiv（膜）
    let mut want = f0.clone();
    for (a, b) in want.iter_mut().zip(f1.iter()) {
        *a -= b;
    }
    // 注意：f0 是 K·u，f1 = K·u − f_m，故 f0 − f1 = f_m
    assert_vec_close(&want, &fm, 1e-12, "f_int 扣掉膜荷载");
}
