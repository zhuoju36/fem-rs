//! **SAP2000 对齐的全局唯一局部坐标系构造模块（ADR-0021）**。
//!
//! 所有单元与节点局部坐标系一律使用右手正交系 **`(u, v, w)`**（对应 SAP2000 `1, 2, 3`，
//! 恒满足 $u \times v = w$ 且 $\det[u; v; w] = +1$）。
//!
//! 全局坐标系为右手系 `(X, Y, Z)`，**`+Z` 竖直向上**。
//!
//! ## 构造规则汇总
//!
//! * **1D 框架 / 桁架 / 索 (`sap_frame_axes`)**：
//!   - `u = normalize(p2 − p1)`；
//!   - 非竖直杆（水平投影 `hypot(dx, dy) > SAP_VERTICAL_TOLERANCE`）：
//!     `v0 = normalize(Z − (Z·u)u)`（在 `{u, +Z}` 竖直面内指向上，即截面高度 `h` / 弱轴方向）；
//!   - 竖直杆（`u ∥ ±Z`）：`v0 = +X`；
//!   - `w0 = u × v0`（沿截面宽度 `b` / 强轴方向）；
//!   - 旋转角 `β`：绕 `+u` 右手旋转 `(v0, w0)`。
//! * **2D 面：壳 / 板 / 膜 (`sap_area_axes_with_normal`)**：
//!   - `w`：按顶点绕序 `1→2→3(→4)` 右手法则定出单位法向；
//!   - 非水平面（`hypot(wx, wy) > SAP_VERTICAL_TOLERANCE`）：
//!     `v0 = normalize(Z − (Z·w)w)`（所有竖直墙/斜墙 `v` 尽量朝上）；
//!   - 水平面（`w ∥ ±Z`）：`v0 = +Y`；
//!   - `u0 = v0 × w`（水平楼板时自然得 `u=+X, v=+Y, w=+Z`）；
//!   - 面内旋转角 `α`：绕 `+w` 右手旋转 `(u0, v0)`。
//! * **3D 实体 / 节点 (`euler_zyx_axes`)**：
//!   - 缺省 `(0, 0, 0)` 为全局单位基 `[+X, +Y, +Z]`；
//!   - 欧拉角 `(A, B, C)` 依次绕 `Z → Y′ → X″` 右手旋转。
//! * **连接 (`sap_link_axes`)**：
//!   - 非零长（`|p2 − p1| > SAP_VERTICAL_TOLERANCE`）：同框架 `sap_frame_axes`；
//!   - 零长：取全局单位基绕 `X` 旋转或 `(A, B, C)`（`beta == 0` 时为单位阵）。

/// 判断"是否接近全局 Z 轴"的统一阈值常量（米，ADR-0021 §一.2）。
///
/// 全栈所有构造（Frame / Area / Link）共享本常量，避免跨层阈值漂移导致轴系跳变。
pub const SAP_VERTICAL_TOLERANCE: f64 = 1e-12;

/// 向量点积。
#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 向量欧几里得范数。
#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// 向量叉积 `a × b`。
#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(a);
    if !n.is_finite() || n <= 1e-300 {
        return None;
    }
    Some([a[0] / n, a[1] / n, a[2] / n])
}

/// **1D 框架 / 非零长连接单元**的 SAP2000 局部坐标系 `(length, [u, v, w])`。
///
/// 返回 `None` 当且仅当两节点重合（长度 `<= 1e-300`）或坐标含非有限数。
pub fn sap_frame_axes(p1: [f64; 3], p2: [f64; 3], beta: f64) -> Option<(f64, [[f64; 3]; 3])> {
    let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let l = norm3(d);
    if !l.is_finite() || l <= 1e-300 {
        return None;
    }
    let u = [d[0] / l, d[1] / l, d[2] / l];
    let h = d[0].hypot(d[1]);
    let v0 = if h > SAP_VERTICAL_TOLERANCE {
        // 用 u_x^2 + u_y^2 代替 1 - u_z^2 避免接近竖直时浮点消去损失。
        let xy2 = u[0] * u[0] + u[1] * u[1];
        let s = xy2.sqrt();
        if s > 0.0 {
            [-u[0] * u[2] / s, -u[1] * u[2] / s, s]
        } else {
            [1.0, 0.0, 0.0]
        }
    } else {
        [1.0, 0.0, 0.0]
    };
    let w0 = normalize3(cross3(u, v0))?;
    let v0 = cross3(w0, u);
    let (v, w) = if beta != 0.0 {
        let (s, c) = beta.sin_cos();
        (
            [
                c * v0[0] + s * w0[0],
                c * v0[1] + s * w0[1],
                c * v0[2] + s * w0[2],
            ],
            [
                -s * v0[0] + c * w0[0],
                -s * v0[1] + c * w0[1],
                -s * v0[2] + c * w0[2],
            ],
        )
    } else {
        (v0, w0)
    };
    Some((l, [u, v, w]))
}

/// **2D 面单元（壳/板/膜）**的 SAP2000 局部坐标系 `[u, v, w]`。
///
/// `normal` 为面外法向 `w`（可未归一化，但不可为零向量）。
/// 非水平面 `v` 指向 `+Z` 方向，水平面 `v = +Y`，`u = v × w`。
pub fn sap_area_axes_with_normal(normal: [f64; 3], alpha: f64) -> Option<[[f64; 3]; 3]> {
    let w = normalize3(normal)?;
    let hw = w[0].hypot(w[1]);
    let v0 = if hw > SAP_VERTICAL_TOLERANCE {
        let xy2 = w[0] * w[0] + w[1] * w[1];
        let s = xy2.sqrt();
        if s > 0.0 {
            [-w[0] * w[2] / s, -w[1] * w[2] / s, s]
        } else {
            [0.0, 1.0, 0.0]
        }
    } else {
        [0.0, 1.0, 0.0]
    };
    let u0 = normalize3(cross3(v0, w))?;
    let v0 = cross3(w, u0);
    let (u, v) = if alpha != 0.0 {
        let (s, c) = alpha.sin_cos();
        (
            [
                c * u0[0] + s * v0[0],
                c * u0[1] + s * v0[1],
                c * u0[2] + s * v0[2],
            ],
            [
                -s * u0[0] + c * v0[0],
                -s * u0[1] + c * v0[1],
                -s * u0[2] + c * v0[2],
            ],
        )
    } else {
        (u0, v0)
    };
    Some([u, v, w])
}

/// **SAP2000 欧拉角（`Z → Y′ → X″`）**：依次绕全局 Z 转 `angle_a`、新 v 轴转 `angle_b`、新 u 轴转 `angle_c`（弧度）。
///
/// 返回行向量矩阵 `R = [u; v; w]`（`v_local = R · v_global`）。`(0,0,0)` 返回精确单位阵。
pub fn euler_zyx_axes(angle_a: f64, angle_b: f64, angle_c: f64) -> [[f64; 3]; 3] {
    if angle_a == 0.0 && angle_b == 0.0 && angle_c == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (sa, ca) = angle_a.sin_cos();
    let (sb, cb) = angle_b.sin_cos();
    let (sc, cc) = angle_c.sin_cos();
    // Q = R_z(A) · R_y(B) · R_x(C) 的列为局部基 u, v, w 在全局坐标中的方向，
    // 故 R = Qᵀ 的行即 u, v, w。
    let u = [ca * cb, sa * cb, -sb];
    let v = [ca * sb * sc - sa * cc, sa * sb * sc + ca * cc, cb * sc];
    let w = [ca * sb * cc + sa * sc, sa * sb * cc - ca * sc, cb * cc];
    [u, v, w]
}

/// **连接单元（Link）**局部坐标系 `[u, v, w]`。
///
/// * 两节点距离 `> SAP_VERTICAL_TOLERANCE`：按框架 `sap_frame_axes(p1, p2, beta)`；
/// * 零长 / 重合节点：按全局坐标系（`beta` 为绕全局 `X` / `Z` 旋转，缺省 `0.0` 为单位阵）。
pub fn sap_link_axes(p1: [f64; 3], p2: [f64; 3], beta: f64) -> [[f64; 3]; 3] {
    let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    if norm3(d) > SAP_VERTICAL_TOLERANCE {
        if let Some((_, r)) = sap_frame_axes(p1, p2, beta) {
            return r;
        }
    }
    if beta == 0.0 {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        euler_zyx_axes(0.0, 0.0, beta)
    }
}

/// 由 3×3 局部基矩阵 `R = [u; v; w]` 构造 12×12 块对角变换矩阵 `T`（4 块全等）。
pub fn block_diag_transform_12(r: &[[f64; 3]; 3]) -> [[f64; 12]; 12] {
    let mut t = [[0.0f64; 12]; 12];
    for b in 0..4 {
        for i in 0..3 {
            for j in 0..3 {
                t[b * 3 + i][b * 3 + j] = r[i][j];
            }
        }
    }
    t
}

/// 把 12×12 局部刚度阵与内力向量变换至全局：`K_g = Tᵀ K_l T`、`f_g = Tᵀ f_l`。
pub fn transform_stiffness_and_force_12(
    k_local: &[f64; 144],
    f_local: &[f64; 12],
    t: &[[f64; 12]; 12],
) -> (Vec<f64>, Vec<f64>) {
    let n = 12;
    let mut kt = [0.0f64; 144];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for m in 0..n {
                s += k_local[i * n + m] * t[m][j];
            }
            kt[i * n + j] = s;
        }
    }
    let mut k_global = vec![0.0f64; 144];
    let mut f_global = vec![0.0f64; n];
    for i in 0..n {
        let mut fi = 0.0;
        for m in 0..n {
            fi += t[m][i] * f_local[m];
            let tm = t[m][i];
            if tm == 0.0 {
                continue;
            }
            for j in 0..n {
                k_global[i * n + j] += tm * kt[m * n + j];
            }
        }
        f_global[i] = fi;
    }
    (k_global, f_global)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    fn close_vec(actual: [f64; 3], expected: [f64; 3]) {
        for i in 0..3 {
            assert!(
                (actual[i] - expected[i]).abs() < 1e-12,
                "actual={actual:?} expected={expected:?}"
            );
        }
    }

    fn check_orthonormal_rh(r: [[f64; 3]; 3]) {
        for row in &r {
            assert!((norm3(*row) - 1.0).abs() < 1e-12);
        }
        assert!(dot3(r[0], r[1]).abs() < 1e-12);
        assert!(dot3(r[1], r[2]).abs() < 1e-12);
        assert!(dot3(r[2], r[0]).abs() < 1e-12);
        close_vec(cross3(r[0], r[1]), r[2]);
    }

    #[test]
    fn frame_matches_sap2000_horizontal_vertical_and_beta() {
        // 水平梁 +X：v = +Z（高），w = u × v = -Y（宽）
        let (_, r_hx) = sap_frame_axes([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], 0.0).unwrap();
        check_orthonormal_rh(r_hx);
        close_vec(r_hx[0], [1.0, 0.0, 0.0]);
        close_vec(r_hx[1], [0.0, 0.0, 1.0]);
        close_vec(r_hx[2], [0.0, -1.0, 0.0]);

        // 水平梁 +Y：v = +Z，w = +X
        let (_, r_hy) = sap_frame_axes([0.0, 0.0, 0.0], [0.0, 5.0, 0.0], 0.0).unwrap();
        check_orthonormal_rh(r_hy);
        close_vec(r_hy[0], [0.0, 1.0, 0.0]);
        close_vec(r_hy[1], [0.0, 0.0, 1.0]);
        close_vec(r_hy[2], [1.0, 0.0, 0.0]);

        // 竖直柱 +Z：v = +X，w = +Y
        let (_, r_vz) = sap_frame_axes([0.0, 0.0, 0.0], [0.0, 0.0, 4.0], 0.0).unwrap();
        check_orthonormal_rh(r_vz);
        close_vec(r_vz[0], [0.0, 0.0, 1.0]);
        close_vec(r_vz[1], [1.0, 0.0, 0.0]);
        close_vec(r_vz[2], [0.0, 1.0, 0.0]);

        // 向下竖柱 -Z：v = +X，w = -Y
        let (_, r_dn) = sap_frame_axes([0.0, 0.0, 4.0], [0.0, 0.0, 0.0], 0.0).unwrap();
        check_orthonormal_rh(r_dn);
        close_vec(r_dn[0], [0.0, 0.0, -1.0]);
        close_vec(r_dn[1], [1.0, 0.0, 0.0]);
        close_vec(r_dn[2], [0.0, -1.0, 0.0]);

        // beta = +90°：+X 梁的 v 从 +Z 绕 +X 右手转向 w0(-Y)，新 w = -Z
        let (_, r_b90) = sap_frame_axes([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], FRAC_PI_2).unwrap();
        check_orthonormal_rh(r_b90);
        close_vec(r_b90[0], [1.0, 0.0, 0.0]);
        close_vec(r_b90[1], [0.0, -1.0, 0.0]);
        close_vec(r_b90[2], [0.0, 0.0, -1.0]);
    }

    #[test]
    fn area_matches_sap2000_slab_and_walls() {
        // 水平楼板 (w = +Z): u = +X, v = +Y
        let r_slab = sap_area_axes_with_normal([0.0, 0.0, 1.0], 0.0).unwrap();
        check_orthonormal_rh(r_slab);
        close_vec(r_slab[0], [1.0, 0.0, 0.0]);
        close_vec(r_slab[1], [0.0, 1.0, 0.0]);
        close_vec(r_slab[2], [0.0, 0.0, 1.0]);

        // 竖直墙 (w = +Y): v = +Z, u = v × w = +Z × +Y = -X
        let r_wall_y = sap_area_axes_with_normal([0.0, 1.0, 0.0], 0.0).unwrap();
        check_orthonormal_rh(r_wall_y);
        close_vec(r_wall_y[0], [-1.0, 0.0, 0.0]);
        close_vec(r_wall_y[1], [0.0, 0.0, 1.0]);
        close_vec(r_wall_y[2], [0.0, 1.0, 0.0]);

        // 竖直墙 (w = -Y): v = +Z, u = +X
        let r_wall_ny = sap_area_axes_with_normal([0.0, -1.0, 0.0], 0.0).unwrap();
        check_orthonormal_rh(r_wall_ny);
        close_vec(r_wall_ny[0], [1.0, 0.0, 0.0]);
        close_vec(r_wall_ny[1], [0.0, 0.0, 1.0]);
        close_vec(r_wall_ny[2], [0.0, -1.0, 0.0]);
    }

    #[test]
    fn euler_zyx_matches_right_handed_rotations() {
        let r_a = euler_zyx_axes(FRAC_PI_2, 0.0, 0.0);
        check_orthonormal_rh(r_a);
        close_vec(r_a[0], [0.0, 1.0, 0.0]);
        close_vec(r_a[1], [-1.0, 0.0, 0.0]);
        close_vec(r_a[2], [0.0, 0.0, 1.0]);

        let r_b = euler_zyx_axes(0.0, FRAC_PI_2, 0.0);
        check_orthonormal_rh(r_b);
        close_vec(r_b[0], [0.0, 0.0, -1.0]);
        close_vec(r_b[1], [0.0, 1.0, 0.0]);
        close_vec(r_b[2], [1.0, 0.0, 0.0]);
    }
}
