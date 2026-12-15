//! **ADR-0021 符号约定验收（内核侧）**：每条约定配一个「被破坏时一定变红」的测试。
//!
//! 本文件只放**公开 API 能观测**的部分：
//!
//! * `frame2d` / `frame3d` / `frame3d_plastic` 的 3×3 局部轴块 `R`；
//! * 壳 `shell4` 的平面法向 / 节点绕序 / 退化输入；
//! * 两端固定梁的固端弯矩；
//! * `frame3d` 12 元组端力/位移的自由度位置语义。
//!
//! 两个**公开 API 不可观测**的不变量（共旋三角架的 `det R = +1`、翘曲壳 `e3` 的
//! 单位性与方向）放在各自源文件的 `#[cfg(test)] mod conventions` 里：
//!
//! * `element/frame3d_corotational.rs`：应变能 ½·θ̄ᵀ·C·θ̄ 对任一局部轴符号翻转
//!   不变（`C` 对角），所以 `tangent` / `local_end_forces` 无法分辨 `det = +1` 与
//!   `det = −1`——**这正是它危险的地方**，只能白盒钉住；
//! * `element/shell4.rs`：压力荷载只能观测到 `e3` 的**符号**（每个 Gauss 点的
//!   面积向量按 `e3` 定向），观测不到 `e3` 的单位性/方向；翘曲时 `e3` 与 `e1`
//!   本来就**不正交**（`R` 非正交），公开 API 更取不到 `e3` 的方向。
//!
//! ## 若约定被破坏，本文件会怎样失败
//!
//! 1. `local_axes_are_unit_orthonormal_right_handed`
//!    —— 若 `e3 = e2 × e1`（左手基），从 `local_end_forces` 取出的 `R` 行列式
//!    变成 `−1`，断言 `|det − 1| < 1e-12` 立刻红；若某根轴未归一化，`|e_i| = 1`
//!    红；若两轴不垂直，点积断言红。若 `T` 不再是「4 个相同的 3×3 `R` 块」，
//!    块结构断言红。
//!    壳的公开部分：压力等效节点力给出 `e3 = F/(qA)`；若法向反号（叉积顺序
//!    写反），`e3` 将等于 `−e3_ref`，平面内剪切探针恢复的 `σ_xy` 也反号，红。
//! 2. `shell_normal_follows_corner_order`
//!    —— 平面方形的 `e3` 必须恰为 `(0,0,1)`；把节点顺序改成 1→4→3→2 后 `e3`
//!    必须反号、压力等效节点力整体反号。若叉积顺序写成 `(p4−p2)×(p3−p1)`，
//!    第一段就红；翘曲四边形用独立几何积分 `∫ r,ξ×r,η = 4·(r,ξ(0,0)×r,η(0,0))`
//!    对拍总压力，法向定向错了红；退化四边形必须返回 `DEGENERATE_ELEMENT`
//!    而不是 `NaN`。
//! 3. `fixed_end_moments_are_equal_and_same_sign`
//!    —— 满跨均布、两端固接时 `local[10] ≈ −local[4]`、`local[11] ≈ −local[5]`
//!    （frame2d：`local[5] ≈ −local[2]`），换算成截面内力后两端**等值同号**。
//!    若 j 端端力符号约定被改（把 `local[10]` 写成 `+local[4]` 同号），断言红。
//! 4. `twelve_tuple_dof_positions_have_fixed_meaning`
//!    —— 逐一指定位移 12 元组的每个局部自由度，断言它只激起表格里列出的
//!    局部端力分量；例如 i 端 `+u`（下标 0）只应产生 `local[0]`/`local[6]`
//!    轴力。若把 `u` 与 `v` 的位置交换，`+u` 探针会激起 `local[1]/[5]/[7]/[11]`
//!    而不是 `local[0]/[6]`，第一条断言就红。
//!
//! **取 `R` 的方法**（公开 API）：`Element::local_end_forces(ctx, f_global)` 在零
//! 刚臂、零自重时就是 `T·f_global`（`frame3d` 的 `T` 是 4 个 3×3 `R` 块对角）。
//! 对 12 个单位基向量各调一次，得到的 12×12 矩阵就是 `T`，其对角 3×3 块即 `R`。
//! 这比在测试里重写轴构造公式更强：它直接检验内核**实际使用**的变换矩阵。

#![allow(dead_code)] // 分条提交时早期版本只含部分测试，共用 helper 暂未全部使用

use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::shell4::Shell4;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;

// 与内核单元测试同量级的截面参数（量级不影响正交/手性断言）。
const E: f64 = 2.0e11;
const NU: f64 = 0.3;
const A: f64 = 0.01;
const IY: f64 = 1.0e-4;
const IZ: f64 = 2.0e-4;
const J: f64 = 1.0e-4;

// ---------------------------------------------------------------------------
// 通用小工具
// ---------------------------------------------------------------------------

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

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

fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

fn det3(r: &[[f64; 3]; 3]) -> f64 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

/// 断言 `R` 的三行（= 三个局部轴在全局中的方向）是单位、两两正交、右手系。
///
/// 容差 `1e-12` 是 ADR-0021 §三.1 的要求。**`det = −1` 是左手基，必须判错**。
fn assert_right_handed_orthonormal(r: &[[f64; 3]; 3], label: &str) {
    for (i, row) in r.iter().enumerate() {
        let n = norm3(*row);
        assert!(
            (n - 1.0).abs() < 1e-12,
            "{label}: |e{}| = {n:.16e}，期望 1（轴未归一化）",
            i + 1
        );
    }
    for i in 0..3 {
        for j in (i + 1)..3 {
            let d = dot3(r[i], r[j]);
            assert!(
                d.abs() < 1e-12,
                "{label}: e{}·e{} = {d:.3e}，期望 |·| < 1e-12（轴不垂直）",
                i + 1,
                j + 1
            );
        }
    }
    let det = det3(r);
    assert!(
        (det - 1.0).abs() < 1e-12,
        "{label}: det R = {det:.16e}，期望 +1 —— det = −1 是左手基（把 e3 = e1×e2 写成 e2×e1 就会这样失败）"
    );
    // 右手系交叉关系，与 det = +1 等价（再独立写一遍，报错信息更直白）。
    let c = cross3(r[0], r[1]);
    let err = norm3(sub3(c, r[2]));
    assert!(
        err < 1e-12,
        "{label}: e1×e2 与 e3 相差 {err:.3e}，右手系要求二者相等"
    );
}

/// 用 `local_end_forces` 探 12（或 6）个单位基向量，得到完整变换矩阵 `T`。
///
/// `local_end_forces(ctx, e_j)` 返回 `T·e_j`，即 `T` 的第 `j` 列；逐列拼起来
/// 就是内核**实际使用**的 `T`（前提：零刚臂、零自重——测试恰好如此）。
fn transform_from_end_forces(el: &dyn Element, coords: &[[f64; 3]], n: usize) -> Vec<f64> {
    let u = vec![0.0f64; n];
    let dofs: Vec<usize> = (0..n).collect();
    let ctx = ElemCtx {
        coords,
        u: &u,
        dof_index: &dofs,
    };
    let mut t = vec![0.0f64; n * n];
    for j in 0..n {
        let mut f = vec![0.0f64; n];
        f[j] = 1.0;
        let col = el
            .local_end_forces(&ctx, &f)
            .unwrap_or_else(|e| panic!("local_end_forces 对基向量 e{j} 失败: {e}"));
        for i in 0..n {
            t[i * n + j] = col[i];
        }
    }
    t
}

/// 校验 `T` 是 `n_blocks` 个相同的 3×3 `R` 块对角阵，返回 `R`。
///
/// frame2d：`n = 6`，2 块；frame3d / frame3d_plastic：`n = 12`，4 块。
fn assert_block_diag_rotation(t: &[f64], n_blocks: usize, label: &str) -> [[f64; 3]; 3] {
    let n = n_blocks * 3;
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = t[i * n + j];
        }
    }
    for bi in 0..n_blocks {
        for bj in 0..n_blocks {
            for i in 0..3 {
                for j in 0..3 {
                    let got = t[(bi * 3 + i) * n + (bj * 3 + j)];
                    if bi == bj {
                        assert!(
                            (got - r[i][j]).abs() < 1e-12,
                            "{label}: 第 {bi}/{bj} 个对角块不是同一个 R：T[{}][{}] = {got:.16e} vs R[{i}][{j}] = {:.16e}",
                            bi * 3 + i,
                            bj * 3 + j,
                            r[i][j]
                        );
                    } else {
                        assert!(
                            got.abs() < 1e-12,
                            "{label}: T[{}][{}] = {got:.3e}，块对角阵的非对角块应为 0",
                            bi * 3 + i,
                            bj * 3 + j
                        );
                    }
                }
            }
        }
    }
    r
}

/// 单位正方形（XY 平面，角点 1→2→3→4 逆时针 ⇒ 法向 +Z）。
fn square_coords() -> [[f64; 3]; 4] {
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
}

fn shell_elem() -> Shell4 {
    Shell4::new(1, [1, 2, 3, 4], E, NU, 0.02)
}

/// 压力等效节点荷载的**总平移力** `Σ_i f_i`（全局分量）。
fn shell_pressure_total(q: f64, coords: &[[f64; 3]; 4]) -> [f64; 3] {
    let el = shell_elem().with_pressure(q);
    let dofs: Vec<usize> = (0..24).collect();
    let u = vec![0.0f64; 24];
    let ctx = ElemCtx {
        coords,
        u: &u,
        dof_index: &dofs,
    };
    let f = el
        .equivalent_nodal_loads(&ctx)
        .expect("平面四边形的压力荷载不应失败");
    let mut total = [0.0f64; 3];
    for node in 0..4 {
        for c in 0..3 {
            total[c] += f[6 * node + c];
        }
    }
    total
}

/// 独立几何量：`∫_{[-1,1]²} r,ξ × r,η dξdη`（2×2 Gauss 恰好精确）。
///
/// 对双线性四边形，被积函数 `r,ξ×r,η` 是 `(ξ,η)` 的双线性函数，交叉项在
/// 对称区间上积分为零，所以积分恰为 `4·(r,ξ(0,0) × r,η(0,0))`。这是**纯几何**
/// 参考值，与内核如何取向 `e3` 无关——内核把每个 Gauss 点的面积向量按 `e3`
/// 定向（同号），因此 `Σ f_i = q·(±1)·该积分`，符号即 `e3` 的方向。
fn quad_area_vector(coords: &[[f64; 3]; 4]) -> [f64; 3] {
    let p1 = coords[0];
    let p2 = coords[1];
    let p3 = coords[2];
    let p4 = coords[3];
    let mut p0 = [0.0f64; 3];
    let mut q0 = [0.0f64; 3];
    for c in 0..3 {
        p0[c] = 0.25 * (-p1[c] + p2[c] + p3[c] - p4[c]); // r,ξ(0,0)
        q0[c] = 0.25 * (-p1[c] - p2[c] + p3[c] + p4[c]); // r,η(0,0)
    }
    let a = cross3(p0, q0);
    [4.0 * a[0], 4.0 * a[1], 4.0 * a[2]]
}

/// 位移场 `u` 下第一个 Gauss 点的局部膜应力 `σ_xy`。
fn shell_sigma_xy(coords: &[[f64; 3]; 4], u: &[f64]) -> f64 {
    let dofs: Vec<usize> = (0..24).collect();
    let ctx = ElemCtx {
        coords,
        u,
        dof_index: &dofs,
    };
    shell_elem()
        .membrane_stress(&ctx)
        .expect("膜应力恢复不应失败")[0][2]
}

// ---------------------------------------------------------------------------
// 约定 1：所有单元类型的局部变换矩阵都是单位正交右手阵（det = +1）
// ---------------------------------------------------------------------------

/// **约定 1**：`frame2d` / `frame3d` / `frame3d_plastic` 的 3×3 局部轴块 `R`
/// 单位、两两正交、`det = +1`，且 `T` 是相同的 `R` 块对角阵。
///
/// 覆盖退化与特殊方向：沿 ±X/±Y/±Z、3-4-5 斜杆、任意斜向 (1,2,3)，以及
/// **向下竖直杆**（`e1 = −Z`；历史上出过左手基）。
///
/// **破坏方式 → 变红**：把 `e3 = e1 × e2` 改成 `e2 × e1`，`R` 的第三行反号，
/// `det = −1`，`assert_right_handed_orthonormal` 的 det 断言红。
#[test]
fn local_axes_are_unit_orthonormal_right_handed() {
    let cases_3d: [([f64; 3], [f64; 3], &str); 9] = [
        ([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], "沿 +X"),
        ([0.0, 0.0, 0.0], [-4.0, 0.0, 0.0], "沿 −X"),
        ([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], "沿 +Y"),
        ([0.0, 0.0, 0.0], [0.0, -4.0, 0.0], "沿 −Y"),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], "沿 +Z"),
        (
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -4.0],
            "向下竖直杆（−Z，历史左手基）",
        ),
        ([0.0, 0.0, 0.0], [3.0, 0.0, 4.0], "3-4-5 斜杆"),
        ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], "任意斜向 (1,2,3)"),
        ([1.0, -2.0, 0.5], [1.0, 2.0, 3.5], "任意位置斜杆"),
    ];
    for (p1, p2, label) in cases_3d {
        let coords = [p1, p2];
        let frame = Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J);
        let t = transform_from_end_forces(&frame, &coords, 12);
        let r = assert_block_diag_rotation(&t, 4, &format!("frame3d {label}"));
        assert_right_handed_orthonormal(&r, &format!("frame3d {label}"));

        let plastic = Frame3DPlastic::new(1, [1, 2], E, NU, A, IY, IZ, J);
        let t = transform_from_end_forces(&plastic, &coords, 12);
        let r = assert_block_diag_rotation(&t, 4, &format!("frame3d_plastic {label}"));
        assert_right_handed_orthonormal(&r, &format!("frame3d_plastic {label}"));
    }

    let cases_2d: [([f64; 3], [f64; 3], &str); 6] = [
        ([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], "沿 +X"),
        ([0.0, 0.0, 0.0], [-4.0, 0.0, 0.0], "沿 −X"),
        ([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], "沿 +Y"),
        ([0.0, 0.0, 0.0], [0.0, -4.0, 0.0], "向下竖直杆（−Y）"),
        ([0.0, 0.0, 0.0], [3.0, 4.0, 0.0], "3-4-5 斜杆"),
        ([0.0, 0.0, 0.0], [1.0, 2.0, 0.0], "任意斜向 (1,2)"),
    ];
    for (p1, p2, label) in cases_2d {
        let coords = [p1, p2];
        let frame = Frame2D::new(1, [1, 2], E, A, IZ);
        let t = transform_from_end_forces(&frame, &coords, 6);
        let r = assert_block_diag_rotation(&t, 2, &format!("frame2d {label}"));
        assert_right_handed_orthonormal(&r, &format!("frame2d {label}"));
    }

    // ---- 壳（平面）：公开 API 可观测的部分 ----
    let coords = square_coords();
    let q = 2.5;
    let total = shell_pressure_total(q, &coords);
    let area = 1.0; // 单位正方形
    let e3 = [
        total[0] / (q * area),
        total[1] / (q * area),
        total[2] / (q * area),
    ];
    assert!(
        (norm3(e3) - 1.0).abs() < 1e-12,
        "shell4: 由压力荷载反算的 e3 = {e3:?} 不是单位向量（|e3| = {:.16e}）",
        norm3(e3)
    );
    assert!(
        (e3[0]).abs() < 1e-12 && (e3[1]).abs() < 1e-12 && (e3[2] - 1.0).abs() < 1e-12,
        "shell4（平面正方形，角点 1→2→3→4）：e3 = {e3:?}，期望 (0,0,1)"
    );
    let e1 = normalize3(sub3(coords[1], coords[0]));
    assert!(
        dot3(e1, e3).abs() < 1e-12,
        "shell4: 平面情形 e3 必须垂直于 e1（e1·e3 = {:.3e}）",
        dot3(e1, e3)
    );
    // 面内 (e1, e2) 相对 e3 的手性：参考右手系取 e2_ref = e3 × e1，构造一个
    // 参考系下 γ_xy > 0 的全局剪切位移，恢复的局部 σ_xy 必须 > 0。
    // 若实现把 e2 写成 e1 × e3（det R = −1），局部 γ_xy 反号 ⇒ σ_xy 反号 ⇒ 红。
    let mut u = vec![0.0f64; 24];
    u[12] = 1.0e-6; // 节点 3（y = 1）沿全局 +X
    u[18] = 1.0e-6; // 节点 4（y = 1）沿全局 +X
    let sigma_xy = shell_sigma_xy(&coords, &u);
    assert!(
        sigma_xy > 0.0,
        "shell4: 参考右手系下 γ_xy > 0 的剪切位移恢复出 σ_xy = {sigma_xy:.6e} ≤ 0；\
         说明实现的面内 (e1,e2) 相对 e3 是左手系（det R = −1）"
    );
}

// ---------------------------------------------------------------------------
// 约定 2：壳的法向与角点顺序
// ---------------------------------------------------------------------------

/// **约定 2**：`shell4` 的法向 `e3 = normalize((p3−p1) × (p4−p2))` 与节点绕序一致。
///
/// * 平面正方形：`e3 = (0,0,1)`、与 `e1/e2` 垂直、右手 `det R = +1`
///   （`det` 与面内手性由公开 API 的压力/剪切探针钉住）；
/// * 反转角点顺序 1→4→3→2：`e3` 反号、面荷载等效节点力整体反号；
/// * 翘曲四边形（一个角点抬起 0.1）：`e3` 仍是单位向量、与对角线叉积一致
///   （白盒断言在 `shell4.rs` 的 `mod conventions`，这里用纯几何积分对拍压力
///   总力，钉住法向**符号**）；
/// * 退化四边形：显式报错，不是 `NaN`。
///
/// **破坏方式 → 变红**：把叉积顺序 `(p3−p1)×(p4−p2)` 换成 `(p4−p2)×(p3−p1)`，
/// 平面方形的 `e3` 变成 `(0,0,−1)`，第一个断言红；翘曲总压力也反号，第二个断言红。
#[test]
fn shell_normal_follows_corner_order() {
    let q = 2.5;
    let coords = square_coords();
    let total = shell_pressure_total(q, &coords);
    // 平面正方形：A = 1，e3 = F/(q·A)
    let e3 = [total[0] / q, total[1] / q, total[2] / q];
    assert!(
        (e3[0]).abs() < 1e-12 && (e3[1]).abs() < 1e-12 && (e3[2] - 1.0).abs() < 1e-12,
        "平面正方形（1→2→3→4）：e3 = {e3:?}，期望 (0,0,1)"
    );
    let e1 = normalize3(sub3(coords[1], coords[0]));
    let e2_ref = cross3(e3, e1); // 右手系：e3 = e1 × e2 ⇒ e2 = e3 × e1
    assert!(
        dot3(e3, e1).abs() < 1e-12,
        "平面正方形：e3·e1 = {:.3e}，期望 0",
        dot3(e3, e1)
    );
    assert!(
        dot3(e3, e2_ref).abs() < 1e-12,
        "平面正方形：e3 与右手参考 e2 不正交（{:.3e}）",
        dot3(e3, e2_ref)
    );

    // ---- 反转角点顺序 1→4→3→2 ----
    let reversed = [coords[0], coords[3], coords[2], coords[1]];
    let total_rev = shell_pressure_total(q, &reversed);
    for c in 0..3 {
        assert!(
            (total_rev[c] + total[c]).abs() < 1e-12,
            "反转角点顺序后压力等效节点力未反号：total_rev[{c}] = {:.16e}，total[{c}] = {:.16e}",
            total_rev[c],
            total[c]
        );
    }
    let e3_rev = [total_rev[0] / q, total_rev[1] / q, total_rev[2] / q];
    for c in 0..3 {
        assert!(
            (e3_rev[c] + e3[c]).abs() < 1e-12,
            "反转角点顺序后 e3 未反号：e3_rev = {e3_rev:?}，e3 = {e3:?}"
        );
    }

    // ---- 翘曲四边形：一个角点抬起 0.1（相对边长 1）----
    let warped = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.1],
    ];
    let total_w = shell_pressure_total(q, &warped);
    let expected_w = quad_area_vector(&warped);
    for c in 0..3 {
        let want = q * expected_w[c];
        assert!(
            (total_w[c] - want).abs() < 1e-12,
            "翘曲四边形：压力总力[{c}] = {:.16e}，独立几何积分 q·∫r,ξ×r,η = {:.16e}；\
             法向定向（e3 符号）错了就会整体反号",
            total_w[c],
            want
        );
    }

    // ---- 退化四边形：显式报错，不是 NaN ----
    // 含：四点共线、1-2 边长度为零、以及三点共线（local_xy）。
    let degenerate_cases: [([[f64; 3]; 4], &str); 3] = [
        (
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
            "四点共线（对角线叉积为零）",
        ),
        (
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            "1-2 边长度为零",
        ),
        (
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            "三点共线（1-2-3 共线）",
        ),
    ];
    for (bad, label) in degenerate_cases {
        // 带非零压力：否则 `pressure_load_global` 在压力为 0 时会在调用
        // `local_frame` 之前就提前返回零荷载，测不到退化拒绝。
        let el = shell_elem().with_pressure(1.0);
        let dofs: Vec<usize> = (0..24).collect();
        let u = vec![0.0f64; 24];
        let ctx = ElemCtx {
            coords: &bad,
            u: &u,
            dof_index: &dofs,
        };
        match el.tangent(&ctx) {
            Err(FemError::DegenerateElement(msg)) => {
                assert!(
                    !msg.is_empty(),
                    "{label}: 退化错误信息为空（应说明退化原因）"
                );
            }
            Err(other) => panic!("{label}: 期望 DegenerateElement，得到 {other:?}"),
            Ok((k, _)) => panic!(
                "{label}: 退化四边形应显式报错，实际返回了有限刚度\
                 （max|k| = {:.6e}）——若变成 NaN，这里同样会红",
                k.iter().fold(0.0f64, |m, v| m.max(v.abs()))
            ),
        }
        // 压力荷载路径也必须拒绝，而不是给出 NaN 节点力。
        assert!(
            el.equivalent_nodal_loads(&ctx).is_err(),
            "{label}: 退化四边形在压力荷载路径也应显式报错，不能静默给出 NaN/0"
        );
    }
}

// ---------------------------------------------------------------------------
// 约定 3：两端固定梁的固端弯矩「等值同号」
// ---------------------------------------------------------------------------

fn local_end_forces_zero_displacement(el: &dyn Element, coords: &[[f64; 3]], n: usize) -> Vec<f64> {
    let u = vec![0.0f64; n];
    let dofs: Vec<usize> = (0..n).collect();
    let ctx = ElemCtx {
        coords,
        u: &u,
        dof_index: &dofs,
    };
    let (_, f_int) = el.tangent(&ctx).expect("tangent 不应失败");
    el.local_end_forces(&ctx, &f_int)
        .expect("local_end_forces 不应失败")
}

/// **约定 3**：满跨均布 `w`、两端固接时，i 端与 j 端的固端弯矩等值同号。
///
/// 端力与截面内力的换算（ADR-0021 §二.3）：
/// `M_y(i) = −local[4]`、`M_y(j) = +local[10]`；`M_z(i) = −local[5]`、
/// `M_z(j) = +local[11]`；frame2d 为 `M_z(i) = −local[2]`、`M_z(j) = +local[5]`。
///
/// 实测（`w > 0` 表示沿局部 `−e3` / 二维 `−y` 的均布荷载，`L = 6`）：
/// * `local[4] = −wL²/12`、`local[10] = +wL²/12` ⇒ `M_y(i) = M_y(j) = +wL²/12`；
/// * `local[5] = +wL²/12`、`local[11] = −wL²/12` ⇒ `M_z(i) = M_z(j) = −wL²/12`。
///   两者相差的整体符号来自 `ry = −dw/ds` 与 `rz = dv/ds` 的转角约定不同
///   （见 `frame3d::local_consistent_load` 的文档）；**「等值同号」这一定性
///   结论两者都成立**，具体整体符号由本测试钉住。
///
/// ⚠️ ADR-0021 §三.2 的正文写「内核给 `local[4] = +wL²/12`、`local[10] = −wL²/12`，
/// 两端都等于 `−wL²/12`」，与内核实测**整体反号**；ADR 自己也注明「到底取哪个
/// 符号必须由测试钉住，以测试为准」。本测试以内核实测为准，不改实现。
///
/// **破坏方式 → 变红**：把 j 端端力的符号约定改掉（例如 `local[10]` 与
/// `local[4]` 同号），第一段 `local[10] ≈ −local[4]` 立即红；只改 `w` 的方向则
/// 数值断言红。
#[test]
fn fixed_end_moments_are_equal_and_same_sign() {
    let l = 6.0;
    let w = 20.0; // 沿局部 −z（向下）的均布荷载大小
    let expected = w * l * l / 12.0;
    let coords = [[0.0f64, 0.0, 0.0], [l, 0.0, 0.0]];

    // ---- frame3d：Euler–Bernoulli 与 Timoshenko 两种 ----
    for euler in [false, true] {
        let kind = if euler {
            "Timoshenko（默认）"
        } else {
            "Euler–Bernoulli"
        };

        // 局部 z 向均布（绕 y 弯曲）：My
        let mut el = Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_udl(0.0, -w);
        if !euler {
            el = el.with_euler_bernoulli();
        }
        let local = local_end_forces_zero_displacement(&el, &coords, 12);
        let tol = 1e-12 * expected;
        assert!(
            (local[4] + expected).abs() < tol,
            "frame3d {kind} My：local[4] = {:.16e}，实测应为 −wL²/12 = {:.16e}",
            local[4],
            -expected
        );
        assert!(
            (local[10] - expected).abs() < tol,
            "frame3d {kind} My：local[10] = {:.16e}，实测应为 +wL²/12 = {:.16e}",
            local[10],
            expected
        );
        assert!(
            (local[10] + local[4]).abs() < tol,
            "frame3d {kind} My：local[10] = {:.16e} 与 local[4] = {:.16e} 不是等值反号\
             （端力约定被改，两端截面内力会异号）",
            local[10],
            local[4]
        );
        let my_i = -local[4];
        let my_j = local[10];
        assert!(
            (my_i - my_j).abs() < tol && (my_i - expected).abs() < tol,
            "frame3d {kind} My：截面内力 i 端 M = −local[4] = {my_i:.16e}，\
             j 端 M = +local[10] = {my_j:.16e}，应等值同号且 = +wL²/12 = {expected:.16e}"
        );

        // 局部 y 向均布（绕 z 弯曲）：Mz
        let mut el = Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J).with_udl(-w, 0.0);
        if !euler {
            el = el.with_euler_bernoulli();
        }
        let local = local_end_forces_zero_displacement(&el, &coords, 12);
        assert!(
            (local[5] - expected).abs() < tol,
            "frame3d {kind} Mz：local[5] = {:.16e}，实测应为 +wL²/12 = {:.16e}",
            local[5],
            expected
        );
        assert!(
            (local[11] + expected).abs() < tol,
            "frame3d {kind} Mz：local[11] = {:.16e}，实测应为 −wL²/12 = {:.16e}",
            local[11],
            -expected
        );
        assert!(
            (local[11] + local[5]).abs() < tol,
            "frame3d {kind} Mz：local[11] = {:.16e} 与 local[5] = {:.16e} 不是等值反号",
            local[11],
            local[5]
        );
        let mz_i = -local[5];
        let mz_j = local[11];
        assert!(
            (mz_i - mz_j).abs() < tol && (mz_i + expected).abs() < tol,
            "frame3d {kind} Mz：i 端 M = −local[5] = {mz_i:.16e}，\
             j 端 M = +local[11] = {mz_j:.16e}，应等值同号且 = −wL²/12 = {:.16e}",
            -expected
        );
    }

    // ---- frame2d ----
    let el = Frame2D::new(1, [1, 2], E, A, IZ).with_udl(-w);
    let local = local_end_forces_zero_displacement(&el, &coords, 6);
    let tol = 1e-12 * expected;
    assert!(
        (local[2] - expected).abs() < tol,
        "frame2d Mz：local[2] = {:.16e}，实测应为 +wL²/12 = {expected:.16e}",
        local[2]
    );
    assert!(
        (local[5] + expected).abs() < tol,
        "frame2d Mz：local[5] = {:.16e}，实测应为 −wL²/12 = {:.16e}",
        local[5],
        -expected
    );
    assert!(
        (local[5] + local[2]).abs() < tol,
        "frame2d Mz：local[5] = {:.16e} 与 local[2] = {:.16e} 不是等值反号",
        local[5],
        local[2]
    );
    let mz_i = -local[2];
    let mz_j = local[5];
    assert!(
        (mz_i - mz_j).abs() < tol && (mz_i + expected).abs() < tol,
        "frame2d Mz：i 端 M = −local[2] = {mz_i:.16e}，j 端 M = +local[5] = {mz_j:.16e}，\
         应等值同号且 = −wL²/12 = {:.16e}",
        -expected
    );
}

// ---------------------------------------------------------------------------
// 约定 4：12 元组自由度位置语义
// ---------------------------------------------------------------------------

/// `frame3d` 局部端力 12 元组的**支撑集**：给局部自由度 `k` 一个单位位移/转角时，
/// 局部端力哪些下标可以非零（= 局部刚度矩阵第 `k` 列的非零行，按对称性）。
///
/// 顺序 `[u,v,w,rx,ry,rz] × 2`：
/// * 轴力 `u`：`{0, 6}`；
/// * y 向弯曲（`v`, `rz`）：`{1, 5, 7, 11}`；
/// * z 向弯曲（`w`, `ry`）：`{2, 4, 8, 10}`；
/// * 扭转 `rx`：`{3, 9}`。
const LOCAL_DOF_SUPPORT: [&[usize]; 12] = [
    &[0, 6],
    &[1, 5, 7, 11],
    &[2, 4, 8, 10],
    &[3, 9],
    &[2, 4, 8, 10],
    &[1, 5, 7, 11],
    &[0, 6],
    &[1, 5, 7, 11],
    &[2, 4, 8, 10],
    &[3, 9],
    &[2, 4, 8, 10],
    &[1, 5, 7, 11],
];

/// 在轴对齐的 `frame3d`（沿 +X，SAP2000 下 `u=+X, v=+Z, w=-Y`）上给局部自由度 `k` 一个单位位移/转角，返回局部端力。
///
/// 通过 `Tᵀ · e_local` 构造全局位移（精确对应唯一局部自由度 `k`），再检验未被激起的端力分量严格 `< 1e-12`。
fn probe_local_dof(local_dof: usize) -> Vec<f64> {
    let coords = [[0.0f64, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let el = Frame3D::new(1, [1, 2], E, NU, A, IY, IZ, J);
    let n = 12;
    // SAP2000 +X 单元局部轴：u=(1,0,0), v=(0,0,1), w=(0,-1,0)
    let t = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
    let mut u_local = vec![0.0f64; n];
    u_local[local_dof] = 1.0;
    let mut u = vec![0.0f64; n];
    for blk in 0..4 {
        let off = blk * 3;
        for c in 0..3 {
            u[off + c] =
                t[0][c] * u_local[off] + t[1][c] * u_local[off + 1] + t[2][c] * u_local[off + 2];
        }
    }
    let dofs: Vec<usize> = (0..n).collect();
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let (_, f_int) = el.tangent(&ctx).expect("tangent 不应失败");
    el.local_end_forces(&ctx, &f_int)
        .expect("local_end_forces 不应失败")
}

/// **约定 4**：`frame3d` 端力/位移 12 元组是 `[u,v,w,rx,ry,rz] × 2`
/// （i 端下标 0–5，j 端 6–11），逐位验证「一个分量只影响哪些位置」。
///
/// 关键个案（ADR-0021 §二.3 的例子）：
/// * 只在 i 端 `+u` 指定位移 → 只出现 `local[0]`/`local[6]` 轴力，其余 `< 1e-12`；
/// * 只在 j 端 `+ry`（下标 10）→ 只耦合到 `local[2]/[8]`（`w` 向剪力）与
///   `local[4]/[10]`（弯矩），`local[0]/[1]/[3]/[5]` 为 0。
///
/// **破坏方式 → 变红**：交换 12 元组里 `u` 与 `v` 的位置后，`+u` 探针（下标 0）
/// 会按 `v` 的刚度列产生 `local[1]/[5]/[7]/[11]`，而 `local[0]/[6]` 变成 0，
/// 第一条断言立即红。对调任何两个分量都会让对应行与支撑集表不匹配。
#[test]
fn twelve_tuple_dof_positions_have_fixed_meaning() {
    let n = 12;
    let scale = E * A / 2.0; // EA/L 的量级，用于「非零」判断
    for (k, &support) in LOCAL_DOF_SUPPORT.iter().enumerate().take(n) {
        let local = probe_local_dof(k);
        for (i, &val) in local.iter().enumerate().take(n) {
            if support.contains(&i) {
                assert!(
                    val.abs() > 1e-6 * scale,
                    "局部自由度 {k}（{}）本应激起 local[{i}]，实测 {:.6e} 近似为 0；\
                     若交换了分量位置，这里会变红",
                    dof_name(k),
                    val
                );
            } else {
                assert!(
                    val.abs() < 1e-12,
                    "局部自由度 {k}（{}）不应激起 local[{i}]，实测 {:.6e} ≥ 1e-12",
                    dof_name(k),
                    val
                );
            }
        }
    }

    // ---- 个案 1：i 端 +u（下标 0）----
    let local = probe_local_dof(0);
    let ea_l = E * A / 2.0;
    assert!(
        (local[0] - ea_l).abs() < 1e-12 * ea_l,
        "i 端 +u：local[0] = {:.16e}，期望 +EA/L = {ea_l:.16e}",
        local[0]
    );
    assert!(
        (local[6] + ea_l).abs() < 1e-12 * ea_l,
        "i 端 +u：local[6] = {:.16e}，期望 −EA/L = {:.16e}",
        local[6],
        -ea_l
    );
    for (i, v) in local.iter().enumerate() {
        if i != 0 && i != 6 {
            assert!(
                v.abs() < 1e-12,
                "i 端 +u：local[{i}] = {v:.6e} 应精确为 0（只允许 0/6 两个下标非零）"
            );
        }
    }

    // ---- 个案 2：j 端 +ry（下标 10）----
    let local = probe_local_dof(10);
    for i in [2usize, 4, 8, 10] {
        assert!(
            local[i].abs() > 1e-6 * scale,
            "j 端 +ry：local[{i}] = {:.6e}，应被 z 向弯曲激起",
            local[i]
        );
    }
    for i in [0usize, 1, 3, 5, 6, 7, 9, 11] {
        assert!(
            local[i].abs() < 1e-12,
            "j 端 +ry：local[{i}] = {:.6e} 应精确为 0（ry 只耦合 w 与弯矩）",
            local[i]
        );
    }
}

fn dof_name(k: usize) -> String {
    let names = ["u", "v", "w", "rx", "ry", "rz"];
    let node = if k < 6 { "i" } else { "j" };
    format!("{node} 端 {}", names[k % 6])
}
