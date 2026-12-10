//! **张拉膜 `tension_membrane4` 的解析对拍与只拉行为证据**。
//!
//! 单元格式见 [`fem_core::element::tension_membrane`] 模块文档（TL 膜 + 只拉
//! 元素级主动集 + 预张力）。覆盖：
//!
//! 1. **单轴拉伸**：`N = E·t·ε`（`ν = 0`，1×1 单元素，位移控制）；
//! 2. **预张平衡**：`ε₀ < 0`（预张）、四边固定、无外载 ⇒ `N = E·t·|ε₀|`；
//! 3. **纯压松弛**：预张力被压到零后继续压 ⇒ 元素松弛、`N = 0`、反力 ≈ 0、
//!    方程不奇异；
//! 4. **预张方膜 + 横向压力**：中心挠度与 Poisson 方程 `∇²w = −q/N₀` 的级数解
//!    对拍（小变形）；
//! 5. **拉压混合**（元素级近似）：`σx > 0`、`σy < 0` 时元素判张紧、压应力**不会**
//!    被单独卸掉——这就是"元素级松弛、不是褶皱模型"的明确证据；
//! 6. **一致切线**：与内力中心差分对拍（材料 + 几何刚度）；
//! 7. **分析路径门禁**：线性 / 模态 / 屈曲显式拒绝。

use fem_core::analysis::Loads;
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::tension_membrane::TensionMembrane4;
use fem_core::element::{ElemCtx, Element};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

// ---------------------------------------------------------------------------
// 断言 / 工具
// ---------------------------------------------------------------------------

#[track_caller]
fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs() / expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        err < tol,
        "{what}: 实际 {actual:.15e}，期望 {expected:.15e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{what}: 实际 {actual:.9e}，期望 {expected:.9e}，绝对误差 {err:.3e} > {tol:.1e}"
    );
}

fn opts(steps: usize) -> NonlinearOptions {
    NonlinearOptions {
        load_steps: steps,
        ..Default::default()
    }
}

/// TL 格式的 Green–Lagrange 应变 `E = ε + ½ε²`（单轴，工程应变 `ε`）。
///
/// 内核用 Green 应变，因此单轴拉伸的**精确**解析是 `N = E·t·(ε + ½ε²)`；
/// `ε → 0` 时退化到教科书小应变 `N = E·t·ε`（见 `..._small_strain_limit`）。
fn green(eps: f64) -> f64 {
    eps + 0.5 * eps * eps
}

fn dof(m: &Model, node: u32, comp: usize) -> usize {
    m.dof_index(m.node_pos(node).unwrap(), comp)
}

/// 1×1 方形膜（xy 平面，1→2→3→4 逆时针）的 4 个节点。
fn add_square(m: &mut Model, size: f64) -> [u32; 4] {
    let xy = [
        [0.0, 0.0, 0.0],
        [size, 0.0, 0.0],
        [size, size, 0.0],
        [0.0, size, 0.0],
    ];
    for (i, p) in xy.iter().enumerate() {
        m.add_node(i as u32 + 1, *p).unwrap();
    }
    [1, 2, 3, 4]
}

/// 把整个单元做成"只受面内位移控制、无面外自由度"的静定测试模型：
/// 4 个节点都固定 `w`，1/4 固定 `u`，1/2 固定 `v`（消除刚体平动，不约束变形）。
fn clamp_in_plane(m: &mut Model) {
    for node in 1..=4u32 {
        m.fix(node, &[2]).unwrap();
    }
    m.fix(1, &[0]).unwrap();
    m.fix(4, &[0]).unwrap();
    m.fix(1, &[1]).unwrap();
    m.fix(2, &[1]).unwrap();
}

/// 用模型里第 `idx` 个单元的真实几何构造 `ElemCtx`，供探针单元使用。
struct Probe<'a> {
    coords: Vec<[f64; 3]>,
    dofs: Vec<usize>,
    _m: &'a Model,
}

impl<'a> Probe<'a> {
    fn new(m: &'a Model, idx: usize) -> Self {
        let el = m.elements[idx].as_ref();
        Self {
            coords: m.element_coords(el).unwrap(),
            dofs: m.element_dof_indices(el).unwrap(),
            _m: m,
        }
    }
    fn ctx<'b>(&'b self, u: &'b [f64]) -> ElemCtx<'b> {
        ElemCtx {
            coords: &self.coords,
            u,
            dof_index: &self.dofs,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. 单轴拉伸：N = E·t·ε（ν = 0）
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_uniaxial_tension_analytic() {
    let (e, nu, t) = (200e9, 0.0, 0.01);
    let eps = 1.0e-3;
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(TensionMembrane4::new(1, nodes, e, nu, t)))
        .unwrap();
    clamp_in_plane(&mut m);
    // 右侧两个节点给拉伸位移 δ = ε·L
    m.prescribe(2, 0, eps).unwrap();
    m.prescribe(3, 0, eps).unwrap();

    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(4)).unwrap();
    assert!(r.converged, "单轴拉伸应单调收敛");
    let out = m.tension_membrane_results(&r.displacements).unwrap();
    assert_eq!(out.len(), 1);
    let n = &out[0];
    // ν = 0 无横向应力：TL 的精确解析 N = E·t·(ε + ½ε²)
    assert_rel(n.nx, e * t * green(eps), 1e-10, "Nx = E·t·(ε + ½ε²)");
    assert_close(n.ny, 0.0, 1e-6 * e * t * eps, "Ny ≈ 0（ν = 0）");
    assert_close(n.nxy, 0.0, 1e-6 * e * t * eps, "Nxy ≈ 0");
    assert!(!n.slack, "拉伸时元素应张紧");
}

/// **小应变极限**：`ε → 0` 时 Green 应变的二次项可忽略，`N → E·t·ε`。
#[test]
fn tension_membrane_uniaxial_small_strain_limit() {
    let (e, nu, t) = (200e9, 0.0, 0.01);
    let eps = 1.0e-6; // 二次项 ½ε² 相对 ε 只有 5e-7
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(TensionMembrane4::new(1, nodes, e, nu, t)))
        .unwrap();
    clamp_in_plane(&mut m);
    m.prescribe(2, 0, eps).unwrap();
    m.prescribe(3, 0, eps).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(3)).unwrap();
    assert!(r.converged);
    let out = m.tension_membrane_results(&r.displacements).unwrap();
    // 与教科书 N = E·t·ε 的相对差 ≤ 1e-6（就是 ½ε²/ε = 5e-7）
    assert_rel(out[0].nx, e * t * eps, 1e-6, "小应变极限 N → E·t·ε");
}

// ---------------------------------------------------------------------------
// 2. 预张平衡：ε₀ < 0 ⇒ N = E·t·|ε₀|
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_pretension_analytic() {
    let (e, nu, t) = (120e9, 0.0, 0.001);
    let eps0 = -2.0e-3; // 负 = 预张
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(
        TensionMembrane4::new(1, nodes, e, nu, t).with_prestrain(eps0, 0.0, 0.0),
    ))
    .unwrap();
    // 锁住全部 u 与 w；v 只锁 1/2（留下 3/4 的 v 作为自由自由度：非线性入口
    // 不允许"零自由自由度"的模型）。ν = 0 时 y 向无应力，v 应保持 0。
    clamp_in_plane(&mut m);
    m.fix(2, &[0]).unwrap();
    m.fix(3, &[0]).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(2)).unwrap();
    assert!(r.converged);
    let out = m.tension_membrane_results(&r.displacements).unwrap();
    let n = &out[0];
    assert_rel(n.nx, e * t * (-eps0), 1e-12, "预张 Nx = E·t·|ε₀|");
    assert_close(n.ny, 0.0, 1e-6 * e * t * (-eps0), "Ny ≈ 0");
    assert!(!n.slack, "预张时元素应张紧");
    // 整体反力自平衡
    let sum: f64 = r.reactions.iter().sum();
    assert_close(sum, 0.0, 1e-6 * e * t * (-eps0), "整体反力自平衡");
    // 固定边节点 1 的 x 向反力 = −N·(1/2)（节点 1、4 各承担一半宽度）
    let rx1 = r.reactions[dof(&m, 1, 0)];
    assert_rel(
        rx1.abs(),
        e * t * (-eps0) * 0.5,
        1e-9,
        "固定边节点反力 = N/2",
    );
}

// ---------------------------------------------------------------------------
// 3. 纯压松弛：N = 0、反力 ≈ 0、方程不奇异
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_pure_compression_slack() {
    let (e, nu, t) = (120e9, 0.0, 0.001);
    let eps0 = -1.0e-3; // 预张 1e-3
                        // 压缩位移取 3 倍预张应变：机械应变 = −2e-3（受压）→ 松弛
    let eps_mech = -2.0e-3;
    let ux = (eps0 + eps_mech) * 1.0;
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(
        TensionMembrane4::new(1, nodes, e, nu, t).with_prestrain(eps0, 0.0, 0.0),
    ))
    .unwrap();
    clamp_in_plane(&mut m);
    m.prescribe(2, 0, ux).unwrap();
    m.prescribe(3, 0, ux).unwrap();

    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(4)).unwrap();
    assert!(r.converged, "纯压/松弛工况应可解（正则刚度避免奇异）");
    let out = m.tension_membrane_results(&r.displacements).unwrap();
    assert!(out[0].slack, "机械应变 < 0 时元素应判松弛");
    assert_close(out[0].nx, 0.0, 1e-12, "松弛时 Nx 精确为 0");
    assert_close(out[0].ny, 0.0, 1e-12, "松弛时 Ny 精确为 0");
    // 反力：右侧驱动点的 x 反力应 ≈ 0（不产生压力）
    let rx2 = r.reactions[dof(&m, 2, 0)];
    assert_close(rx2, 0.0, 1e-6 * e * t * 1e-3, "松弛时驱动反力 ≈ 0");

    // 回归：把压缩量减半（机械应变仍为正 0.5e-3 拉）→ 张紧、N = E·t·5e-4
    let mut m2 = Model::new(3);
    let nodes = add_square(&mut m2, 1.0);
    m2.add_element(Box::new(
        TensionMembrane4::new(1, nodes, e, nu, t).with_prestrain(eps0, 0.0, 0.0),
    ))
    .unwrap();
    clamp_in_plane(&mut m2);
    let ux2 = (eps0 + 0.5e-3) * 1.0;
    m2.prescribe(2, 0, ux2).unwrap();
    m2.prescribe(3, 0, ux2).unwrap();
    let r2 = solve_static_nonlinear(&m2, &Loads::new(), &opts(4)).unwrap();
    assert!(r2.converged);
    let out2 = m2.tension_membrane_results(&r2.displacements).unwrap();
    assert!(!out2[0].slack, "机械应变 > 0 时应张紧");
    assert_rel(
        out2[0].nx,
        e * t * (green(-5.0e-4) + 1.0e-3),
        1e-10,
        "机械应变 ≈ 5e-4（Green）⇒ N ≈ E·t·5e-4",
    );
}

// ---------------------------------------------------------------------------
// 4. 预张方膜 + 横向压力：与 Poisson 方程级数解对拍（小变形）
// ---------------------------------------------------------------------------

/// Poisson 方程 `∇²w = −q/N₀`、四边 `w = 0` 的方形域中心挠度级数解。
///
/// ```text
///   w(x,y) = Σ_{m,n odd} 16·q·a²/(π⁴·N₀) · sin(mπx/a)·sin(nπy/a) / (m·n·(m²+n²))
/// ```
fn square_membrane_center_deflection(q: f64, n0: f64, a: f64) -> f64 {
    let mut sum = 0.0;
    for mi in 0..40usize {
        let mm = (2 * mi + 1) as f64;
        for ni in 0..40usize {
            let nn = (2 * ni + 1) as f64;
            // sin(mπ/2)·sin(nπ/2) = (−1)^{(m−1)/2 + (n−1)/2}
            let sign = if (mi + ni) % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign / (mm * nn * (mm * mm + nn * nn));
        }
    }
    16.0 * q * a * a / (std::f64::consts::PI.powi(4) * n0) * sum
}

/// 网格化方形膜：`n×n` 个单元，返回 `(节点表, 单元表)`。
#[allow(clippy::type_complexity)]
fn mesh_square(n: usize, size: f64) -> (Vec<(u32, [f64; 3])>, Vec<[u32; 4]>) {
    let id = |i: usize, j: usize| -> u32 { (j * (n + 1) + i) as u32 + 1 };
    let mut nodes = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let x = size * i as f64 / n as f64;
            let y = size * j as f64 / n as f64;
            nodes.push((id(i, j), [x, y, 0.0]));
        }
    }
    let mut elems = Vec::new();
    for j in 0..n {
        for i in 0..n {
            elems.push([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    (nodes, elems)
}

#[test]
fn tension_membrane_pretensioned_square_transverse_pressure() {
    let (e, nu, t) = (1.0e9, 0.3, 1.0e-3);
    let a = 1.0;
    let eps0 = -0.01; // 等双轴预张应变 1%
                      // 等双轴预张（受约束）⇒ N₀ = E·t·|ε₀|/(1−ν)
    let n0 = e * t * (-eps0) / (1.0 - nu);
    let q = 2.0e2; // Pa（小变形）
    let n = 12;
    let mut m = Model::new(3);
    let (nodes, elems) = mesh_square(n, a);
    for (id, xyz) in &nodes {
        m.add_node(*id, *xyz).unwrap();
    }
    for (k, nodes4) in elems.iter().enumerate() {
        m.add_element(Box::new(
            TensionMembrane4::new(k as u32 + 1, *nodes4, e, nu, t)
                .with_prestrain(eps0, eps0, 0.0)
                .with_pressure(q),
        ))
        .unwrap();
    }
    // 四条边全固定（面内 + 面外）
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || j == 0 || i == n || j == n {
                m.fix((j * (n + 1) + i) as u32 + 1, &[0, 1, 2]).unwrap();
            }
        }
    }
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(6)).unwrap();
    assert!(r.converged, "预张膜 + 横向压力应单调收敛");
    let ci = n / 2;
    let center = (ci * (n + 1) + ci) as u32 + 1;
    let wz = r.displacements[dof(&m, center, 2)];
    let analytic = square_membrane_center_deflection(q, n0, a);
    assert!(wz > 0.0, "压力沿 +n 时中心应沿 +z 变形，实际 w = {wz:.6e}");
    // 双线性 Q4 网格：12×12 下误差应在 2% 内（小变形）。
    assert_rel(wz, analytic, 0.02, "中心挠度 vs Poisson 级数解");
    // 膜力应基本等于预张力（小变形）
    let center_el = ci * n + ci;
    let probe = Probe::new(&m, center_el);
    let ctx = probe.ctx(&r.displacements);
    let nf = m.elements[center_el]
        .tension_membrane_result(&ctx)
        .unwrap()
        .unwrap();
    assert_rel(nf.nx, n0, 0.03, "中心单元 Nx ≈ N₀");
    assert_rel(nf.ny, n0, 0.03, "中心单元 Ny ≈ N₀");
    assert!(!nf.slack, "预张 + 小压力下不应松弛");
}

// ---------------------------------------------------------------------------
// 5. 拉压混合（元素级近似）：σx > 0、σy < 0 时压应力不会被单独卸掉
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_mixed_biaxial_is_element_level() {
    let (e, nu, t) = (120e9, 0.0, 0.001);
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(TensionMembrane4::new(1, nodes, e, nu, t)))
        .unwrap();
    clamp_in_plane(&mut m);
    // x 向拉伸 1e-3、y 向压缩 2e-3
    m.prescribe(2, 0, 1.0e-3).unwrap();
    m.prescribe(3, 0, 1.0e-3).unwrap();
    m.prescribe(3, 1, -2.0e-3).unwrap();
    m.prescribe(4, 1, -2.0e-3).unwrap();
    let r = solve_static_nonlinear(&m, &Loads::new(), &opts(4)).unwrap();
    assert!(r.converged);
    let out = m.tension_membrane_results(&r.displacements).unwrap();
    let n = &out[0];
    // 元素级判据：最大主应力 = σx > 0 ⇒ 张紧，Ny 仍保留压应力（< 0）
    assert!(!n.slack, "最大主应力 > 0 时元素判张紧");
    assert_rel(
        n.nx,
        e * t * green(1.0e-3),
        1e-10,
        "σx 方向 N = E·t·(ε+½ε²)（ν=0）",
    );
    assert_rel(
        n.ny,
        e * t * green(-2.0e-3),
        1e-10,
        "σy 方向仍按线弹性给出压应力",
    );
    assert!(
        n.ny < 0.0,
        "元素级近似：受压方向不会被单独松弛（不是褶皱模型）"
    );
}

// ---------------------------------------------------------------------------
// 6. 一致切线：与内力中心差分对拍
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_tangent_matches_finite_difference() {
    let (e, nu, t) = (120e9, 0.3, 0.002);
    let prestrain = [-2.0e-3, -1.0e-3, 0.0];
    let mut m = Model::new(3);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(
        TensionMembrane4::new(1, nodes, e, nu, t)
            .with_prestrain(prestrain[0], prestrain[1], prestrain[2])
            .with_pressure(500.0),
    ))
    .unwrap();
    let probe = Probe::new(&m, 0);
    // 探针单元：与模型里参数相同（独立实例，用于在任意试探位移上求值）
    let probe_el = TensionMembrane4::new(1, nodes, e, nu, t)
        .with_prestrain(prestrain[0], prestrain[1], prestrain[2])
        .with_pressure(500.0);
    // 含面内 + 面外的试探位移（张紧态）
    let mut u = vec![0.0f64; m.n_dofs()];
    let trial = [
        0.0, 0.0, 0.0, // node1
        0.002, 0.0, 0.01, // node2
        0.002, 0.001, 0.02, // node3
        0.0, 0.001, 0.01, // node4
    ];
    u[..12].copy_from_slice(&trial);
    let ctx = probe.ctx(&u);
    let (k, _f) = probe_el.tangent(&ctx).unwrap();
    let h = 1.0e-7;
    let mut worst = 0.0f64;
    for j in 0..12 {
        let mut up = u.clone();
        let mut um = u.clone();
        up[j] += h;
        um[j] -= h;
        let cp = ElemCtx {
            coords: &probe.coords,
            u: &up,
            dof_index: &probe.dofs,
        };
        let cm = ElemCtx {
            coords: &probe.coords,
            u: &um,
            dof_index: &probe.dofs,
        };
        let (_, fp) = probe_el.tangent(&cp).unwrap();
        let (_, fm) = probe_el.tangent(&cm).unwrap();
        for i in 0..12 {
            let num = (fp[i] - fm[i]) / (2.0 * h);
            let err = (k[i * 12 + j] - num).abs() / (1.0 + k[i * 12 + j].abs());
            worst = worst.max(err);
        }
    }
    assert!(
        worst < 5e-4,
        "切线 vs 中心差分最大相对误差 {worst:.3e} > 5e-4"
    );
}

// ---------------------------------------------------------------------------
// 7. 分析路径门禁：只允许非线性静力
// ---------------------------------------------------------------------------

#[test]
fn tension_membrane_rejects_linear_and_eigen_paths() {
    let mut m = Model::new(6);
    let nodes = add_square(&mut m, 1.0);
    m.add_element(Box::new(
        TensionMembrane4::new(1, nodes, 1e9, 0.3, 1e-3).with_prestrain(-1e-3, -1e-3, 0.0),
    ))
    .unwrap();
    for node in 1..=4u32 {
        m.fix(node, &[0, 1, 2]).unwrap();
    }
    // 线性静力
    let err = fem_core::analysis::solve_linear(&m, &Loads::new()).unwrap_err();
    assert_eq!(
        err.code(),
        "NOT_IMPLEMENTED",
        "线性静力必须拒绝张拉膜：{err}"
    );
    // 模态
    let err = solve_modal(
        &m,
        &ModalOptions {
            num_modes: 3,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "模态必须拒绝张拉膜：{err}");
    // 屈曲
    let err = solve_buckling(&m, &Loads::new(), &BucklingOptions::default()).unwrap_err();
    assert_eq!(err.code(), "NOT_IMPLEMENTED", "屈曲必须拒绝张拉膜：{err}");
}
