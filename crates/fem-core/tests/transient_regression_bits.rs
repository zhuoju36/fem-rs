//! ADR-0026 验证矩阵第 5 条：**无地面运动时既有瞬态结果逐位不变**。
//!
//! 黄金值来自 ADR-0026 之前的基线提交 `4592858`：把同一算例在基线 worktree
//! 与当前树上分别求值，得到的 64 位指纹（FNV-1a over `f64::to_bits`）完全相同。
//! 本测试把该指纹冻结下来，确保以后任何人都不能在 `ground_motion = None`
//! 的路径上悄悄改动浮点运算（加减顺序、质量矩阵、荷载叠加时机等）。
//!
//! 算例只用 `Constant` / `Linear` 时间序列（不调用 libm 的 `sin`），
//! 因此指纹跨平台逐位确定；若将来**有意**改变积分器/荷载口径，请连同
//! 本文件一起说明理由后更新黄金值。
//!
//! 覆盖：时程长度、位移/速度/加速度/弹簧力/总能量全历程、末端位移与能量中点。

use fem_core::element::truss::Truss;
use fem_core::model::Model;
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};

/// FNV-1a 64：对一串 `f64` 的位模式做顺序敏感哈希。
fn fnv(vals: impl IntoIterator<Item = f64>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn baseline_model() -> (Model, Vec<f64>) {
    // 2D 桁架（ndf=2）：节点 1、3 固定，节点 2 自由（UX/UY）+ 弹簧支座
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [3.0, 4.0, 0.0]).unwrap();
    m.add_node(3, [6.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Truss::new(1, [1, 2], 200e9, 0.01, 2)))
        .unwrap();
    m.add_element(Box::new(Truss::new(2, [2, 3], 200e9, 0.01, 2)))
        .unwrap();
    m.add_element(Box::new(Truss::new(3, [1, 3], 200e9, 0.01, 2)))
        .unwrap();
    m.fix(1, &[0, 1]).unwrap();
    m.fix(3, &[0, 1]).unwrap();
    m.add_nodal_mass(2, 0, 500.0).unwrap();
    m.add_nodal_mass(2, 1, 800.0).unwrap();
    m.add_spring(2, 1, 1.0e5).unwrap();
    let mut iv = vec![0.0f64; m.n_dofs()];
    iv[2] = 0.01;
    iv[3] = -0.02;
    (m, iv)
}

#[test]
fn no_ground_motion_is_bitwise_identical_to_baseline_4592858() {
    let (m, iv) = baseline_model();
    let patterns = [
        LoadPattern {
            node: 2,
            comp: 0,
            series: TimeSeries::Constant(1000.0),
        },
        LoadPattern {
            node: 2,
            comp: 1,
            series: TimeSeries::Linear {
                f0: 10.0,
                slope: -200.0,
            },
        },
    ];
    let r = solve_transient(
        &m,
        &patterns,
        &TransientOptions {
            dt: 1e-4,
            steps: 500,
            rayleigh_mass: 2.0,
            rayleigh_stiffness: 1e-4,
            initial_velocity: Some(iv),
            // ground_motion 保持默认 None —— 与 ADR-0026 之前的调用完全一致
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(r.time.len(), 501);
    assert_eq!(
        fnv(r.time.iter().copied()),
        0xa26f_ff1c_c9eb_5675,
        "time 指纹变化"
    );
    assert_eq!(
        fnv(r.displacements.iter().flatten().copied()),
        0x9d5d_b1ca_adbf_34cd,
        "位移历程位模式变化"
    );
    assert_eq!(
        fnv(r.velocities.iter().flatten().copied()),
        0x44df_42ad_416a_2834,
        "速度历程位模式变化"
    );
    assert_eq!(
        fnv(r.accelerations.iter().flatten().copied()),
        0xac8d_b5ab_a44c_2d48,
        "加速度历程位模式变化"
    );
    assert_eq!(
        fnv(r.spring_forces.iter().flatten().copied()),
        0x2219_33f1_28ba_7585,
        "弹簧力历程位模式变化"
    );
    assert_eq!(
        fnv(r.energy.iter().copied()),
        0xeea5_4ec5_ba0c_d799,
        "总能量历程位模式变化"
    );

    let last_u = r.displacements.last().unwrap();
    assert_eq!(last_u[2].to_bits(), 0x3ecb_9d41_db49_6be8);
    assert_eq!(last_u[3].to_bits(), 0xbecf_6cbc_6d38_578d);
    let last_v = r.velocities.last().unwrap();
    assert_eq!(last_v[2].to_bits(), 0x3f62_f562_cbf6_2d65);
    assert_eq!(
        r.energy[r.energy.len() / 2].to_bits(),
        0x3fa2_b7f5_1445_88c6
    );
}

/// 既有瞬态测试（`tests/transient_analytic.rs`）在 ADR-0026 后**未做任何修改**，
/// 仍全部通过——作为"旧路径不变"的行为级证据（见 `cargo test -p fem-core`）。
#[test]
fn explicit_none_equals_default_options() {
    let (m, iv) = baseline_model();
    let patterns = [LoadPattern {
        node: 2,
        comp: 0,
        series: TimeSeries::Constant(1000.0),
    }];
    let a = solve_transient(
        &m,
        &patterns,
        &TransientOptions {
            dt: 1e-4,
            steps: 50,
            initial_velocity: Some(iv.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let b = solve_transient(
        &m,
        &patterns,
        &TransientOptions {
            dt: 1e-4,
            steps: 50,
            initial_velocity: Some(iv),
            ground_motion: None,
            ..Default::default()
        },
    )
    .unwrap();
    for (ha, hb) in a.displacements.iter().zip(b.displacements.iter()) {
        assert_eq!(
            ha.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            hb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        a.energy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.energy.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
