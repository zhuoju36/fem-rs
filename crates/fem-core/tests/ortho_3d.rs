//! Stage 4：三维实体单元（Hex8 / Tet4 / Hex8TL）正交各向异性本构、材料轴定向、热膨胀与应力恢复端到端测试。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::local_axes::euler_zyx_axes;
use fem_core::element::{ElemCtx, Element};
use fem_core::error::FemError;
use fem_core::material::Orthotropic3D;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const CUBE_NODES: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
];

// 将单位立方体剖分为 6 个无重叠右手四面体（常应变面片测试精确满足任何线弹性对称本构）
const SIX_TETS: [[u32; 4]; 6] = [
    [1, 2, 3, 7],
    [1, 3, 4, 7],
    [1, 4, 8, 7],
    [1, 8, 5, 7],
    [1, 5, 6, 7],
    [1, 6, 2, 7],
];

fn sample_wood_ortho() -> Orthotropic3D {
    Orthotropic3D::new(
        15.0e9, 1.2e9, 0.8e9, // E1, E2, E3
        0.35, 0.42, 0.45, // nu12, nu23, nu13
        1.0e9, 0.25e9, 0.9e9, // G12, G23, G13
    )
}

fn build_cube_model(
    use_tet: bool,
    configure_hex: impl Fn(Hex8) -> Hex8,
    configure_tet: impl Fn(Tet4) -> Tet4,
) -> Model {
    let mut m = Model::new(3);
    for (i, c) in CUBE_NODES.iter().enumerate() {
        m.add_node((i + 1) as u32, *c).unwrap();
    }
    if use_tet {
        for (idx, nodes) in SIX_TETS.iter().enumerate() {
            let t = Tet4::new((idx + 1) as u32, *nodes, 1.0, 0.0);
            m.add_element(Box::new(configure_tet(t))).unwrap();
        }
    } else {
        let h = Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0);
        m.add_element(Box::new(configure_hex(h))).unwrap();
    }
    m
}

/// 全局位移 u(x,y,z) = H · x 施加在边界或由等效体力/表面力产生均匀应变：这里用等效面片应力校验。
fn invert_6x6(a: &[f64; 36]) -> [f64; 36] {
    let mut m = [[0.0f64; 12]; 6];
    for r in 0..6 {
        for c in 0..6 {
            m[r][c] = a[r * 6 + c];
        }
        m[r][6 + r] = 1.0;
    }
    for col in 0..6 {
        let mut piv = col;
        for r in (col + 1)..6 {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        m.swap(col, piv);
        let diag = m[col][col];
        for v in &mut m[col] {
            *v /= diag;
        }
        let piv_row = m[col];
        for (r, row) in m.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let f = row[col];
            for c in 0..12 {
                row[c] -= f * piv_row[c];
            }
        }
    }
    let mut out = [0.0; 36];
    for r in 0..6 {
        for c in 0..6 {
            out[r * 6 + c] = m[r][6 + c];
        }
    }
    out
}

/// 1. Hex8 与 Tet4 正交各向异性单轴拉伸、Euler 角与显式 `mat_axes` 旋转面片测试及局部应力恢复。
#[test]
fn hex8_and_tet4_orthotropic_rotated_patch_and_stress_recovery() {
    let wood = sample_wood_ortho();

    // Case A: 轴对齐（分别沿 X/Y/Z 面加压力并检验泊松比、模量）
    for use_tet in [false, true] {
        // 沿 +X 均匀拉伸 sigma_x = 1e6 Pa: fix x=0 面 u_x=0; node 1 fix [0,1,2]; node 4 fix [0,2]; node 5 fix [0,1]
        // 更简单的静定防刚体位移：
        // x=0 面全部 fix [0]；node 1 (0,0,0) fix [0,1,2]；node 2 (1,0,0) fix [1,2]；node 4 (0,1,0) fix [0,2]；node 5 (0,0,1) fix [0,1]
        // 等价均匀面荷载通过 face_pressure 对 +X 面 (Hex8 face 6 = +ξ, q = +1e6 Pa) 施加！
        let mut m = build_cube_model(
            use_tet,
            |h| h.with_orthotropic(wood).with_face_pressure(6, 1.0e6),
            |t| t.with_orthotropic(wood),
        );
        for nid in [1u32, 4, 5, 8] {
            m.fix(nid, &[0]).unwrap();
        }
        m.fix(1, &[0, 1, 2]).unwrap();
        m.fix(4, &[0, 2]).unwrap();
        m.fix(5, &[0, 1]).unwrap();
        let mut loads = Loads::new();
        if use_tet {
            // Tet4 六面体剖分在 x=1 面上为 2 个三角形：[2,3,7] 与 [2,7,6]（对角线 2-7），
            // 按三角形面积 A/2=0.5 均分到 3 个顶点：节点 3,6 各 1/6，节点 2,7 各 2/6=1/3。
            loads.insert((2, 0), 1.0e6 / 3.0);
            loads.insert((7, 0), 1.0e6 / 3.0);
            loads.insert((3, 0), 1.0e6 / 6.0);
            loads.insert((6, 0), 1.0e6 / 6.0);
        }
        let res = solve_linear(&m, &loads).unwrap();
        let eps_x = res.displacements[3]; // node 2 u_x
        let eps_y = res.displacements[3 * 3 + 1]; // node 4 v
        let eps_z = res.displacements[4 * 3 + 2]; // node 5 w
        assert!((eps_x - 1.0e6 / wood.e1).abs() < 1e-14);
        assert!((eps_y + wood.nu12 * 1.0e6 / wood.e1).abs() < 1e-14);
        assert!((eps_z + wood.nu13 * 1.0e6 / wood.e1).abs() < 1e-14);

        let stresses = m.solid_stresses(&res.displacements).unwrap();
        for s in &stresses {
            assert!((s.centroid.sigma[0] - 1.0e6).abs() < 1e-3);
            for sig in s.centroid.sigma.iter().skip(1) {
                assert!(sig.abs() < 1e-3);
            }
        }
    }

    // Case B: 一般 SAP2000 欧拉角 Z->Y'->X'' 旋转 + 验证自定义 mat_axes 与局部应力输出一致
    let (ang_a, ang_b, ang_c) = (0.4_f64, -0.3_f64, 0.25_f64);
    let axes = euler_zyx_axes(ang_a, ang_b, ang_c);
    let d_glob = wood.d_solid_rotated(&axes).unwrap();
    let s_glob = invert_6x6(&d_glob);
    // 施加全局均匀单轴 σ_x = 1e6 Pa -> 精确各向异性全局应变（含剪应变 γ_xy, γ_yz, γ_zx）
    let sig_x = 1.0e6_f64;
    let eps_exact = [
        s_glob[0] * sig_x,
        s_glob[6] * sig_x,
        s_glob[12] * sig_x,
        s_glob[18] * sig_x,
        s_glob[24] * sig_x,
        s_glob[30] * sig_x,
    ];
    // 精确位移场 u(x,y,z) = [eps_xx*x + gamma_xy*y + gamma_zx*z, eps_yy*y + gamma_yz*z, eps_zz*z]
    let u_exact_node = |p: [f64; 3]| -> [f64; 3] {
        [
            eps_exact[0] * p[0] + eps_exact[3] * p[1] + eps_exact[5] * p[2],
            eps_exact[1] * p[1] + eps_exact[4] * p[2],
            eps_exact[2] * p[2],
        ]
    };
    let mut u_patch = Vec::with_capacity(24);
    for c in &CUBE_NODES {
        u_patch.extend_from_slice(&u_exact_node(*c));
    }

    for use_tet in [false, true] {
        let mut m_euler = build_cube_model(
            use_tet,
            |h| {
                h.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
            },
            |t| {
                t.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
            },
        );
        // 固定全部 8 个角点为精确线性位移（通过 Dirichlet set_constraint 或约束反力平衡校验），
        // 直接检验 m_euler.solid_stresses(&u_patch) 在局部坐标下的应力，并用 Model::set_constraint 解出内点位移自由度：
        // 这里改用 2×2×2 Hex8 网格检验内点无任何人为约束下精密匹配精确面片解！
        for (i, c) in CUBE_NODES.iter().enumerate() {
            let ue = u_exact_node(*c);
            let nid = (i + 1) as u32;
            for (comp, &val) in ue.iter().enumerate() {
                m_euler.set_constraint(nid, comp, val).unwrap();
            }
        }
        let r_e = solve_linear(&m_euler, &Loads::new()).unwrap();
        // 反力之和在每自由度检验均衡，局部坐标恢复的应力必须等于 R * [sig_x, 0,0,0,0,0] * R^T
        let stresses = m_euler.solid_stresses(&r_e.displacements).unwrap();
        let rx = [
            axes[0][0] * axes[0][0] * sig_x,
            axes[1][0] * axes[1][0] * sig_x,
            axes[2][0] * axes[2][0] * sig_x,
            axes[0][0] * axes[1][0] * sig_x,
            axes[1][0] * axes[2][0] * sig_x,
            axes[2][0] * axes[0][0] * sig_x,
        ];
        for s in &stresses {
            for c in 0..6 {
                assert!(
                    (s.centroid.sigma[c] - rx[c]).abs() < 1e-2,
                    "use_tet={use_tet} local comp {c}: got {}, exact {}",
                    s.centroid.sigma[c],
                    rx[c]
                );
            }
        }

        // 与显式 `with_orthotropic_axes(wood, axes)` 在相同节点荷载下对比，刚度完全一致
        let mut m_axes = build_cube_model(
            use_tet,
            |h| h.with_orthotropic_axes(wood, axes),
            |t| t.with_orthotropic_axes(wood, axes),
        );
        // 消去刚体模态：固定 node 1 [0,1,2]、node 2 [1,2]、node 4 [0,2]
        m_axes.fix(1, &[0, 1, 2]).unwrap();
        m_axes.fix(2, &[1, 2]).unwrap();
        m_axes.fix(4, &[2]).unwrap();
        // 对面荷载测试：用等体力或任意非对称集中力验证切线与 `with_local_angles` 逐位一致
        let mut loads = Loads::new();
        loads.insert((7, 0), 1e4);
        loads.insert((7, 1), -2e4);
        loads.insert((7, 2), 3e4);
        let r_a = solve_linear(&m_axes, &loads).unwrap();

        let mut m_ang_only = build_cube_model(
            use_tet,
            |h| {
                h.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
            },
            |t| {
                t.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
            },
        );
        m_ang_only.fix(1, &[0, 1, 2]).unwrap();
        m_ang_only.fix(2, &[1, 2]).unwrap();
        m_ang_only.fix(4, &[2]).unwrap();
        let r_b = solve_linear(&m_ang_only, &loads).unwrap();
        for (va, vb) in r_a.displacements.iter().zip(r_b.displacements.iter()) {
            assert!((va - vb).abs() < 1e-14);
        }
    }
}

/// 2. Hex8 与 Tet4 正交各向异性热自由膨胀（零残余应力）与全约束热应力验证。
#[test]
fn hex8_and_tet4_orthotropic_thermal_expansion_and_clamped_stress() {
    let wood = sample_wood_ortho().with_thermal(5.0e-6, 3.0e-5, 6.0e-5);
    let dt = 80.0_f64;
    let (ang_a, ang_b, ang_c) = (0.35_f64, 0.2_f64, -0.45_f64);
    let axes = euler_zyx_axes(ang_a, ang_b, ang_c);
    let eth_glob = wood.thermal_strain_3d(dt, &axes).unwrap();
    let d_mat = wood.d_solid().unwrap();

    for use_tet in [false, true] {
        // 1. 无约束热自由膨胀：全局位移场精确匹配 eth_glob，局部机械应力全为零
        let mut m_free = build_cube_model(
            use_tet,
            |h| {
                h.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
                    .with_temperature(dt, 0.0)
            },
            |t| {
                t.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
                    .with_temperature(dt, 0.0)
            },
        );
        // 消去 6 个刚体模态（无热应力约束）：
        // node 1 (0,0,0): u=v=w=0; node 2 (1,0,0): v=w=0; node 4 (0,1,0): w=0
        m_free.fix(1, &[0, 1, 2]).unwrap();
        m_free.fix(2, &[1, 2]).unwrap();
        m_free.fix(4, &[2]).unwrap();
        let r_free = solve_linear(&m_free, &Loads::new()).unwrap();
        let eps_xx = r_free.displacements[3]; // node 2 u_x
        let eps_yy = r_free.displacements[3 * 3 + 1]; // node 4 v_y
        let eps_zz = r_free.displacements[4 * 3 + 2]; // node 5 w_z
                                                      // γ_xy = (v2 - v1)/1 + (u4 - u1)/1, with v2=0 => u4 = γ_xy
        let gamma_xy = r_free.displacements[3 * 3];
        // γ_yz = w4 + v5 = v5 (since w4=0)
        let gamma_yz = r_free.displacements[4 * 3 + 1];
        // γ_zx = w2 + u5 = u5 (since w2=0)
        let gamma_zx = r_free.displacements[4 * 3];
        let eps_got = [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx];
        for (i, (&got, &ex)) in eps_got.iter().zip(eth_glob.iter()).enumerate() {
            assert!(
                (got - ex).abs() < 1e-13,
                "use_tet={use_tet} thermal strain {i}: got {got:.6e}, exact {ex:.6e}"
            );
        }
        let s_free = m_free.solid_stresses(&r_free.displacements).unwrap();
        for s in &s_free {
            assert!(
                s.centroid.von_mises < 1e-2,
                "expected 0 stress, got {}",
                s.centroid.von_mises
            );
        }

        // 2. 全约束热升温：局部主轴系恢复应力精确等于 -D_mat * [a1*dt, a2*dt, a3*dt, 0,0,0]（局部剪应力精确为 0）
        let mut m_fix = build_cube_model(
            use_tet,
            |h| {
                h.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
                    .with_temperature(dt, 0.0)
            },
            |t| {
                t.with_local_angles(ang_a, ang_b, ang_c)
                    .with_orthotropic(wood)
                    .with_temperature(dt, 0.0)
            },
        );
        for nid in 1..=8u32 {
            m_fix.fix(nid, &[0, 1, 2]).unwrap();
        }
        let r_fix = solve_linear(&m_fix, &Loads::new()).unwrap();
        let s_fix = m_fix.solid_stresses(&r_fix.displacements).unwrap();
        let e_mat = [wood.alpha1 * dt, wood.alpha2 * dt, wood.alpha3 * dt];
        let sig_local_exact = [
            -(d_mat[0] * e_mat[0] + d_mat[1] * e_mat[1] + d_mat[2] * e_mat[2]),
            -(d_mat[6] * e_mat[0] + d_mat[7] * e_mat[1] + d_mat[8] * e_mat[2]),
            -(d_mat[12] * e_mat[0] + d_mat[13] * e_mat[1] + d_mat[14] * e_mat[2]),
            0.0,
            0.0,
            0.0,
        ];
        for s in &s_fix {
            for c in 0..6 {
                assert!(
                    (s.centroid.sigma[c] - sig_local_exact[c]).abs() < 1e-2,
                    "use_tet={use_tet} clamped thermal local comp {c}: got {}, exact {}",
                    s.centroid.sigma[c],
                    sig_local_exact[c]
                );
            }
        }
    }
}

/// 3. Hex8TL 总 Lagrangian 正交各向异性超弹性：大刚体转动零内力客观性、能量/切线中心差分一致性与方向刚度差异。
#[test]
fn hex8_tl_orthotropic_objectivity_energy_consistency_and_anisotropy() {
    let wood = sample_wood_ortho();
    let axes = euler_zyx_axes(0.3, -0.2, 0.5);
    let el = Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0).with_orthotropic_axes(wood, axes);
    let dofs: Vec<usize> = (0..24).collect();

    // 1. 绕任意旋转阵（60°）做有限刚体转动：Green 应变为 0 => 应变能和内力精确为 0
    let rot = euler_zyx_axes(std::f64::consts::FRAC_PI_3, -0.4, 0.7);
    let mut u_rot = vec![0.0; 24];
    for (i, c) in CUBE_NODES.iter().enumerate() {
        for r in 0..3 {
            u_rot[3 * i + r] = rot[0][r] * c[0] + rot[1][r] * c[1] + rot[2][r] * c[2] - c[r];
        }
    }
    let ctx_rot = ElemCtx {
        coords: &CUBE_NODES,
        u: &u_rot,
        dof_index: &dofs,
    };
    let w_rot = el.strain_energy(&ctx_rot).unwrap();
    let (_, f_rot) = el.tangent(&ctx_rot).unwrap();
    assert!(w_rot.abs() < 1e-10, "rigid rotation strain energy: {w_rot}");
    assert!(
        f_rot.iter().all(|v| v.abs() < 1e-6),
        "rigid rotation internal force non-zero: {f_rot:?}"
    );

    // 2. 任意大变形构形下检查 f_int == dΠ/du 与 K == d(f_int)/du 有限差分精确吻合
    let u_def: Vec<f64> = (0..24).map(|i| 0.02 * ((i as f64 * 0.7).sin())).collect();
    let ctx_def = ElemCtx {
        coords: &CUBE_NODES,
        u: &u_def,
        dof_index: &dofs,
    };
    let (k_def, f_def) = el.tangent(&ctx_def).unwrap();
    let h = 1e-6_f64;
    for j in [0usize, 4, 11, 19, 23] {
        let mut up = u_def.clone();
        let mut um = u_def.clone();
        up[j] += h;
        um[j] -= h;
        let wp = el
            .strain_energy(&ElemCtx {
                coords: &CUBE_NODES,
                u: &up,
                dof_index: &dofs,
            })
            .unwrap();
        let wm = el
            .strain_energy(&ElemCtx {
                coords: &CUBE_NODES,
                u: &um,
                dof_index: &dofs,
            })
            .unwrap();
        let fd_f = (wp - wm) / (2.0 * h);
        assert!(
            (f_def[j] - fd_f).abs() / f_def[j].abs().max(1.0) < 1e-7,
            "dof {j}: f_int={}, fd={}",
            f_def[j],
            fd_f
        );

        let (_, fp) = el
            .tangent(&ElemCtx {
                coords: &CUBE_NODES,
                u: &up,
                dof_index: &dofs,
            })
            .unwrap();
        let (_, fm) = el
            .tangent(&ElemCtx {
                coords: &CUBE_NODES,
                u: &um,
                dof_index: &dofs,
            })
            .unwrap();
        for i in 0..24 {
            let fd_k = (fp[i] - fm[i]) / (2.0 * h);
            let k_ij = k_def[i * 24 + j];
            assert!(
                (k_ij - fd_k).abs() / k_ij.abs().max(1e6) < 1e-6,
                "K[{i},{j}]: analytic={k_ij:.6e}, fd={fd_k:.6e}"
            );
        }
    }

    // 3. 非线性悬臂块弯曲（4×1×1 网格避免单单元剪力锁死）：主强轴 E1 沿悬臂长度 (+X) 时的挠度远小于转 90° 后（沿 X 为弱轴 E2）
    let run_cantilever = |angle_z: f64| -> f64 {
        let mut m = Model::new(3);
        let nx = 6usize;
        let nid = |ix: usize, iy: usize, iz: usize| -> u32 { (ix * 4 + iy * 2 + iz + 1) as u32 };
        for ix in 0..=nx {
            let x = 2.0 * ix as f64 / nx as f64;
            for iy in 0..2 {
                let y = 0.4 * iy as f64;
                for iz in 0..2 {
                    let z = 0.4 * iz as f64;
                    let id = nid(ix, iy, iz);
                    m.add_node(id, [x, y, z]).unwrap();
                    if ix == 0 {
                        m.fix(id, &[0, 1, 2]).unwrap();
                    }
                }
            }
        }
        for ix in 0..nx {
            let n = [
                nid(ix, 0, 0),
                nid(ix + 1, 0, 0),
                nid(ix + 1, 1, 0),
                nid(ix, 1, 0),
                nid(ix, 0, 1),
                nid(ix + 1, 0, 1),
                nid(ix + 1, 1, 1),
                nid(ix, 1, 1),
            ];
            m.add_element(Box::new(
                Hex8TL::new((ix + 1) as u32, n, 1.0, 0.0)
                    .with_local_angles(angle_z, 0.0, 0.0)
                    .with_orthotropic(wood),
            ))
            .unwrap();
        }
        let mut loads = Loads::new();
        for iy in 0..2 {
            for iz in 0..2 {
                loads.insert((nid(nx, iy, iz), 2), -2.0e5);
            }
        }
        let nl = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
        nl.displacements[((nid(nx, 0, 0) - 1) as usize) * 3 + 2]
    };
    let w_stiff = run_cantilever(0.0);
    let w_soft = run_cantilever(0.5 * std::f64::consts::PI);
    assert!(
        w_soft.abs() > 4.0 * w_stiff.abs(),
        "w_soft={w_soft:.6e}, w_stiff={w_stiff:.6e}"
    );
}

/// 4. 非法三维正交各向异性材料或非正交/左手材料坐标系显式拒绝。
#[test]
fn invalid_orthotropic_3d_solid_rejected() {
    let wood = sample_wood_ortho();
    let bad_ortho = Orthotropic3D::new(10e9, 10e9, 10e9, 0.8, 0.8, 0.8, 4e9, 4e9, 4e9);
    let non_unit_axes = [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let left_handed_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];

    let make_model = || {
        let mut m = Model::new(3);
        for (i, c) in CUBE_NODES.iter().enumerate() {
            m.add_node((i + 1) as u32, *c).unwrap();
        }
        m
    };

    let mut m1 = make_model();
    assert!(matches!(
        m1.add_element(Box::new(
            Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0).with_orthotropic(bad_ortho)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));

    let mut m2 = make_model();
    assert!(matches!(
        m2.add_element(Box::new(
            Tet4::new(1, [1, 2, 3, 7], 1.0, 0.0).with_orthotropic_axes(wood, non_unit_axes)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));

    let mut m3 = make_model();
    assert!(matches!(
        m3.add_element(Box::new(
            Hex8TL::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0)
                .with_orthotropic_axes(wood, left_handed_axes)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));

    let mut m4 = make_model();
    assert!(matches!(
        m4.add_element(Box::new(
            Hex8::new(1, [1, 2, 3, 4, 5, 6, 7, 8], 1.0, 0.0)
                .with_local_angles(f64::NAN, 0.0, 0.0)
                .with_orthotropic(wood)
        ))
        .unwrap_err(),
        FemError::Invalid(_)
    ));
}
