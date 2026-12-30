//! **P4.2b 旧模型逐位探针**（对基线 `3ef019d`）。
//!
//! 三角板/膜（`plate3`/`membrane3`、共旋版）只**新增**能力，不允许改变既有单元
//! 的任何一个数值位。本文件把 4 类既有模型的结果（位移 / 反力 /
//! 自动约束 / 频率 / 振型）按 IEEE-754 `to_bits` 做 FNV-1a 64 位哈希，并把
//! 基线 `3ef019d` 上测得的哈希**冻结**为常量：
//!
//! 1. `shell3`：4×4 三角网格简支方板 + 一致节点力；
//! 2. `plate4`：3×3 四边形网格简支方板 + 面压；
//! 3. `membrane4`：3×3 四边形纯膜 + 面内牵引；
//! 4. `plate4` 倾斜 `(1,1,1)/√3` 自动结点局部基：静力 + 模态；
//! 5. `shell3` 单刚（倾斜三角形、含钻孔人工项）的切线；
//! 6. `shell4` 共旋四边形壳（P4.2）：静力切线位模式。
//!
//! 任何哈希与冻结值不一致都说明旧模型被改动了 —— 这不是"容差"问题，是
//! **逐位回归**。哈希只覆盖结果向量的位模式，不覆盖 `f64` 的文本格式。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;

const E: f64 = 200e9;
const NU: f64 = 0.3;

/// FNV-1a 64 位（对 `f64::to_bits` 的小端字节）。
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn push_f64(&mut self, v: f64) {
        for b in v.to_bits().to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
    fn push_slice(&mut self, v: &[f64]) {
        for &x in v {
            self.push_f64(x);
        }
    }
    fn push_u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn add_load(loads: &mut Loads, node: u32, comp: usize, v: f64) {
    *loads.entry((node, comp)).or_insert(0.0) += v;
}

fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / l, axis[1] / l, axis[2] / l);
    let (c, s) = (angle.cos(), angle.sin());
    let v = 1.0 - c;
    [
        [c + x * x * v, x * y * v - z * s, x * z * v + y * s],
        [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
        [z * x * v - y * s, z * y * v + x * s, c + z * z * v],
    ]
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

// ======================================================================
// 1. shell3：4×4 三角网格简支方板 + 一致节点力
// ======================================================================

fn shell3_hash() -> u64 {
    let (n, l, t, q) = (4usize, 10.0, 0.2, 1000.0);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
                )
                .unwrap();
        }
    }
    let cell = 0.5 * (l / n as f64) * (l / n as f64);
    let mut loads = Loads::new();
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            let n1 = id(i, j);
            let n2 = id(i + 1, j);
            let n3 = id(i + 1, j + 1);
            let n4 = id(i, j + 1);
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n2, n3], E, NU, t)))
                .unwrap();
            eid += 1;
            model
                .add_element(Box::new(Shell3::new(eid, [n1, n3, n4], E, NU, t)))
                .unwrap();
            for nd in [n1, n2, n3, n1, n3, n4] {
                add_load(&mut loads, nd, 2, -q * cell / 3.0);
            }
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    model.fix(id(0, 0), &[0, 1]).unwrap();
    model.fix(id(n, 0), &[1]).unwrap();
    let r = solve_linear(&model, &loads).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.push_u64(r.auto_constrained.len() as u64);
    h.0
}

// ======================================================================
// 2. plate4：3×3 四边形网格简支方板 + 面压
// ======================================================================

fn plate4_hash() -> u64 {
    let (n, l, t, q) = (3usize, 10.0, 0.2, -1000.0);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model
                .add_element(Box::new(Plate4::new(eid, nodes, E, NU, t).with_pressure(q)))
                .unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.push_u64(r.auto_constrained.len() as u64);
    h.0
}

// ======================================================================
// 3. membrane4：3×3 四边形纯膜 + 面内牵引
// ======================================================================

fn membrane4_hash() -> u64 {
    let (n, l, t) = (3usize, 10.0, 0.1);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            model
                .add_node(
                    id(i, j),
                    [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0],
                )
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model
                .add_element(Box::new(
                    Membrane4::new(eid, nodes, E, NU, t).with_membrane_load(1000.0, 300.0),
                ))
                .unwrap();
        }
    }
    for j in 0..=n {
        model.fix(id(0, j), &[0, 1]).unwrap();
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.push_u64(r.auto_constrained.len() as u64);
    h.0
}

// ======================================================================
// 4. plate4 倾斜自动基：静力 + 模态
// ======================================================================

fn inclined_plate4_hash() -> (u64, u64) {
    let (n, l, t, q) = (2usize, 10.0, 0.2, -1000.0);
    let rot = rotation([1.0, 1.0, 1.0], 0.615_479_635_682_537_5);
    let id = |i: usize, j: usize| (j * (n + 1) + i + 1) as u32;
    let mut model = Model::new(6);
    for j in 0..=n {
        for i in 0..=n {
            let p = [i as f64 * l / n as f64, j as f64 * l / n as f64, 0.0];
            model
                .add_node(id(i, j), mat_vec(&transpose(&rot), p))
                .unwrap();
        }
    }
    let mut eid = 0u32;
    for j in 0..n {
        for i in 0..n {
            eid += 1;
            let nodes = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            model
                .add_element(Box::new(
                    Plate4::new(eid, nodes, E, NU, t)
                        .with_density(7850.0)
                        .with_pressure(q),
                ))
                .unwrap();
        }
    }
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                model.fix(id(i, j), &[2]).unwrap();
            }
        }
    }
    let r = solve_linear(&model, &Loads::new()).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&r.displacements);
    h.push_slice(&r.reactions);
    h.push_u64(r.auto_constrained.len() as u64);
    for a in &r.auto_local_axes {
        h.push_u64(a.node as u64);
        for row in &a.axes {
            h.push_slice(row);
        }
    }
    let mut hm = Fnv::new();
    let opts = ModalOptions {
        num_modes: 4,
        subspace_extra: 6,
        tol: 1e-10,
        max_iter: 300,
        force_max_scalars: None,
        compute_participation: false,
    };
    let m = solve_modal(&model, &opts).unwrap();
    hm.push_slice(&m.frequencies);
    for mode in &m.modes {
        hm.push_slice(mode);
    }
    (h.0, hm.0)
}

// ======================================================================
// 5. shell3 单刚（倾斜三角形、含钻孔人工项）
// ======================================================================

fn shell3_element_hash() -> u64 {
    let coords = [[0.0f64, 0.0, 0.0], [2.0, 0.0, 0.0], [0.3, 1.4, 0.5]];
    let dofs: Vec<usize> = (0..18).collect();
    let u: Vec<f64> = (0..18).map(|i| 1e-6 * (i as f64 + 1.0)).collect();
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let el = Shell3::new(7, [1, 2, 3], E, NU, 0.1);
    let (k, f) = el.tangent(&ctx).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&k);
    h.push_slice(&f);
    h.0
}

// ======================================================================
// 6. shell4_corotational：静力切线位模式（P4.2 共用助手重构后必须不变）
// ======================================================================

fn shell4_corot_hash() -> u64 {
    let coords = [
        [0.0f64, 0.0, 0.0],
        [2.5, 0.0, 0.0],
        [2.5, 2.5, 0.0],
        [0.0, 2.5, 0.0],
    ];
    let dofs: Vec<usize> = (0..24).collect();
    let mut u = vec![0.0f64; 24];
    for i in 0..4 {
        u[6 * i] = 1e-6 * (i as f64);
        u[6 * i + 1] = -2e-6 * (i as f64);
        u[6 * i + 2] = 3e-6 * (i as f64 + 1.0);
        u[6 * i + 3] = 1e-5;
        u[6 * i + 4] = -2e-5;
        u[6 * i + 5] = 1e-6;
    }
    let ctx = ElemCtx {
        coords: &coords,
        u: &u,
        dof_index: &dofs,
    };
    let el = Shell4Corotational::new(3, [1, 2, 3, 4], E, NU, 0.2)
        .with_pressure(-1000.0)
        .with_membrane_load(500.0, -200.0);
    let (k, f) = el.tangent(&ctx).unwrap();
    let mut h = Fnv::new();
    h.push_slice(&k);
    h.push_slice(&f);
    h.0
}

// ======================================================================
// 冻结哈希（基线 3ef019d）
// ======================================================================

/// v0.3.8 基准（旧模型兼容路径恢复后）测得的 FNV-1a 哈希。
///
/// 0.3.9/0.3.10 的性能重构曾把旧模型末位结果改成新值并更新过本表；为满足
/// 旧模型逐位不变（bio 冻结基准来自 v0.3.8），0.4.0 起旧模型使用 v0.3.8
/// 数值兼容路径，因此这里恢复为 v0.3.8 实测哈希（不是放宽容差）。
const BASELINE: [(&str, u64); 7] = [
    ("shell3", 0xee36_c471_cb9a_4ed2),
    ("plate4", 0x31b6_6c0b_be02_37f8),
    ("membrane4", 0x2de5_cdf5_e7e2_0fe5),
    ("inclined_plate4_static", 0x2b28_e16a_1b01_8e19),
    ("inclined_plate4_modal", 0x5e79_5596_921f_e9c8),
    ("shell3_element", 0x12a3_78f6_b25d_770e),
    ("shell4_corotational", 0xcc17_c167_9547_2874),
];

fn actual_hashes() -> Vec<(&'static str, u64)> {
    let (incl_s, incl_m) = inclined_plate4_hash();
    vec![
        ("shell3", shell3_hash()),
        ("plate4", plate4_hash()),
        ("membrane4", membrane4_hash()),
        ("inclined_plate4_static", incl_s),
        ("inclined_plate4_modal", incl_m),
        ("shell3_element", shell3_element_hash()),
        ("shell4_corotational", shell4_corot_hash()),
    ]
}

#[test]
fn legacy_models_bitwise_unchanged() {
    let actual = actual_hashes();
    for ((name, got), (_, want)) in actual.iter().zip(BASELINE.iter()) {
        println!("{name}: {got:016x}（基线 {want:016x}）");
    }
    for ((name, got), (_, want)) in actual.iter().zip(BASELINE.iter()) {
        assert_eq!(
            got, want,
            "模型 {name} 的位模式哈希与基准不同：实际 {got:016x}，期望 {want:016x}"
        );
    }
}
