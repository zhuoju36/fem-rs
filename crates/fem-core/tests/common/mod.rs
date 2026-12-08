//! Shared test helpers for `fem-core` integration tests.

#![allow(dead_code)]

use fem_core::analysis::recover_element_forces;
use fem_core::arclength::ArcLengthOptions;
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::model::Model;
use fem_core::nonlinear::{NonlinearOptions, NonlinearResult, StepSnapshot};
use fem_core::staged::StagedNonlinearOptions;

pub fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

pub fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = rel_err(actual, expected);
    assert!(
        e <= tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {e:.3e} > {tol:.1e}"
    );
}

pub fn assert_abs(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = (actual - expected).abs();
    assert!(
        e <= tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，绝对误差 {e:.3e} > {tol:.1e}"
    );
}

pub fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "{what}: 实际 {actual:.17e}，期望 {expected:.17e}（相对误差 {:.3e} > {tol:.1e}）",
        (actual - expected).abs() / scale
    );
}

pub fn assert_all_zero(u: &[f64], what: &str) {
    for (i, v) in u.iter().enumerate() {
        assert!(v.abs() < 1e-18, "{what}[{i}] = {v:.3e}，应为 0");
    }
}

pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

pub fn dof(model: &Model, node: u32, comp: usize) -> usize {
    let pos = model.node_pos(node).unwrap();
    model.dof_index(pos, comp)
}

pub fn nl_opts(load_steps: usize, max_iter: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps,
        max_iter,
        ..Default::default()
    }
}

pub fn arc_opts(max_steps: usize, max_iter: usize, psi: f64) -> ArcLengthOptions {
    ArcLengthOptions {
        max_steps,
        max_iter,
        psi,
        ..Default::default()
    }
}

pub fn staged_opts(max_iter: usize, tolerance: f64, substeps: usize) -> StagedNonlinearOptions {
    StagedNonlinearOptions {
        max_iter,
        tolerance,
        substeps,
    }
}

// ===========================================================================
// Shared path-following / benchmark builders
// ===========================================================================

pub fn required_load(model: &Model, u: &[f64], node: u32, comp: usize, sign: f64) -> f64 {
    let (f_int, _) = recover_element_forces(model, u).expect("recover element forces");
    let pos = model.node_pos(node).expect("node");
    sign * f_int[model.dof_index(pos, comp)]
}

#[derive(Debug, Clone, Copy)]
pub struct PathPoint {
    pub lambda: f64,
    pub disp: f64,
    pub load: f64,
    pub iters: usize,
}

pub fn displacement_path(
    model: &Model,
    r: &NonlinearResult,
    node: u32,
    comp: usize,
    sign: f64,
) -> Vec<PathPoint> {
    let pos = model.node_pos(node).unwrap();
    let dof_idx = model.dof_index(pos, comp);
    r.step_history
        .iter()
        .map(|s: &StepSnapshot| PathPoint {
            lambda: s.load_factor,
            disp: sign * s.displacements[dof_idx],
            load: required_load(model, &s.displacements, node, comp, sign),
            iters: s.iterations,
        })
        .collect()
}

pub fn first_limit_point(path: &[PathPoint]) -> (f64, f64) {
    let mut best = path[0];
    for w in path.windows(2) {
        if w[0].load > best.load {
            best = w[0];
        }
        if w[1].load < w[0].load {
            return (
                w[0].load.max(best.load),
                if w[0].load >= best.load {
                    w[0].disp
                } else {
                    best.disp
                },
            );
        }
        best = w[0];
    }
    (best.load, best.disp)
}

// ---------------------------------------------------------------------------
// 1. Williams toggle frame
// ---------------------------------------------------------------------------

pub const WIL_HALF_SPAN: f64 = 1.5;
pub const WIL_RISE: f64 = 0.15;
pub const WIL_E: f64 = 200e9;
pub const WIL_B: f64 = 0.08;
pub const WIL_D: f64 = 0.03;
pub const WIL_AREA: f64 = WIL_B * WIL_D;
pub const WIL_I: f64 = WIL_B * WIL_D * WIL_D * WIL_D / 12.0;

pub struct Toggle {
    pub model: Model,
    pub apex: u32,
    pub apex_dof: usize,
}

pub fn toggle_nodes(m: &mut Model, n: usize) -> (Vec<u32>, u32, u32) {
    let mut nodes = Vec::new();
    let mut id = 1u32;
    for k in 0..=n {
        let f = k as f64 / n as f64;
        m.add_node(id, [-WIL_HALF_SPAN * (1.0 - f), WIL_RISE * f, 0.0])
            .unwrap();
        nodes.push(id);
        id += 1;
    }
    let apex = *nodes.last().unwrap();
    for k in 1..=n {
        let f = k as f64 / n as f64;
        m.add_node(id, [WIL_HALF_SPAN * f, WIL_RISE * (1.0 - f), 0.0])
            .unwrap();
        nodes.push(id);
        id += 1;
    }
    let right = *nodes.last().unwrap();
    (nodes, apex, right)
}

pub fn build_toggle_2d(n: usize) -> Toggle {
    let mut m = Model::new(3);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid,
            [w[0], w[1]],
            WIL_E,
            WIL_AREA,
            WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(right, &[0, 1, 2]).unwrap();
    m.fix(apex, &[0]).unwrap();
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

pub fn build_toggle_2d_linear(n: usize) -> Toggle {
    let mut m = Model::new(3);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame2D::new(
            eid,
            [w[0], w[1]],
            WIL_E,
            WIL_AREA,
            WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(right, &[0, 1, 2]).unwrap();
    m.fix(apex, &[0]).unwrap();
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

pub fn build_toggle_3d(n: usize) -> Toggle {
    let mut m = Model::new(6);
    let (nodes, apex, right) = toggle_nodes(&mut m, n);
    let mut eid = 1u32;
    for w in nodes.windows(2) {
        m.add_element(Box::new(Frame3DCorotational::new(
            eid,
            [w[0], w[1]],
            WIL_E,
            0.0,
            WIL_AREA,
            WIL_I,
            WIL_I,
            WIL_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(right, &[0, 1, 2, 3, 4, 5]).unwrap();
    m.fix(apex, &[0, 2, 3, 4]).unwrap();
    for id in 2..=right - 1 {
        if id == apex {
            continue;
        }
        m.fix(id, &[2, 3, 4]).unwrap();
    }
    let pos = m.node_pos(apex).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Toggle {
        model: m,
        apex,
        apex_dof,
    }
}

// ---------------------------------------------------------------------------
// 2. Two-bar shallow arch
// ---------------------------------------------------------------------------

pub const ARCH_A: f64 = 10.0;
pub const ARCH_H: f64 = 1.0;
pub const ARCH_E: f64 = 200e9;
pub const ARCH_AREA: f64 = 0.01;

pub fn arch_l0() -> f64 {
    (ARCH_A * ARCH_A + ARCH_H * ARCH_H).sqrt()
}

pub fn arch_p(w: f64) -> f64 {
    let l0 = arch_l0();
    let l = (ARCH_A * ARCH_A + (ARCH_H - w) * (ARCH_H - w)).sqrt();
    -2.0 * ARCH_E * ARCH_AREA * (l - l0) * (ARCH_H - w) / (l0 * l)
}

pub fn arch_critical() -> (f64, f64) {
    let l0 = arch_l0();
    let l_cr = (l0 * ARCH_A * ARCH_A).cbrt();
    let x_cr = (l_cr * l_cr - ARCH_A * ARCH_A).sqrt();
    let p_cr = 2.0 * ARCH_E * ARCH_AREA / l0 * x_cr * (l0 / l_cr - 1.0);
    (p_cr, ARCH_H - x_cr)
}

pub struct Arch {
    pub model: Model,
    pub apex: u32,
    pub apex_dof: usize,
}

pub fn build_arch(linear: bool) -> Arch {
    let mut m = Model::new(3);
    m.add_node(1, [-ARCH_A, 0.0, 0.0]).unwrap();
    m.add_node(2, [ARCH_A, 0.0, 0.0]).unwrap();
    m.add_node(3, [0.0, ARCH_H, 0.0]).unwrap();
    for (id, nodes) in [(1u32, [1u32, 3u32]), (2, [2, 3])] {
        if linear {
            m.add_element(Box::new(Truss::new(id, nodes, ARCH_E, ARCH_AREA, 3)))
                .unwrap();
        } else {
            m.add_element(Box::new(TrussCorotational::new(
                id, nodes, ARCH_E, ARCH_AREA, 3,
            )))
            .unwrap();
        }
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m.fix(2, &[0, 1, 2]).unwrap();
    m.fix(3, &[0, 2]).unwrap();
    let pos = m.node_pos(3).unwrap();
    let apex_dof = m.dof_index(pos, 1);
    Arch {
        model: m,
        apex: 3,
        apex_dof,
    }
}

// ---------------------------------------------------------------------------
// 3. Lee frame (NAFEMS NL7)
// ---------------------------------------------------------------------------

pub const LEE_L: f64 = 1.2;
pub const LEE_E: f64 = 71.74e9;
pub const LEE_AREA: f64 = 6.0e-4;
pub const LEE_I: f64 = 2.0e-8;
pub const LEE_P_REF: f64 = LEE_E * LEE_I / (LEE_L * LEE_L);
pub const LEE_REF_LIMIT_LOAD: f64 = 18.552;
pub const LEE_REF_LIMIT_DISP: f64 = 0.407;

pub struct LeeFrame {
    pub model: Model,
    pub load_node: u32,
    pub load_dof: usize,
}

pub fn build_lee_2d(n: usize) -> LeeFrame {
    assert!(n % 5 == 0);
    let mut m = Model::new(3);
    for k in 0..=n {
        m.add_node(k as u32 + 1, [0.0, LEE_L * k as f64 / n as f64, 0.0])
            .unwrap();
    }
    let corner = n as u32 + 1;
    for k in 1..=n {
        m.add_node(
            n as u32 + 1 + k as u32,
            [LEE_L * k as f64 / n as f64, LEE_L, 0.0],
        )
        .unwrap();
    }
    let right = 2 * n as u32 + 1;
    let load_node = n as u32 + 1 + (n / 5) as u32;
    let mut eid = 1u32;
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid,
            [k + 1, k + 2],
            LEE_E,
            LEE_AREA,
            LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    for k in 0..n as u32 {
        m.add_element(Box::new(Frame2DCorotational::new(
            eid,
            [corner + k, corner + k + 1],
            LEE_E,
            LEE_AREA,
            LEE_I,
        )))
        .unwrap();
        eid += 1;
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix(right, &[0, 1]).unwrap();
    let pos = m.node_pos(load_node).unwrap();
    let load_dof = m.dof_index(pos, 1);
    LeeFrame {
        model: m,
        load_node,
        load_dof,
    }
}
