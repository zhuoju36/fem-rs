//! 影响线 / 移动荷载包络的**解析解对拍**。
//!
//! 全部算例都是简支梁（Frame2D，Euler–Bernoulli），用结构力学教材公式对拍：
//!
//! | 响应 | 解析式（单位竖向向下荷载 P = 1 在位置 x） |
//! |------|--------------------------------------------|
//! | 左支座反力 `R_A(x)` | `1 − x/L` |
//! | 右支座反力 `R_B(x)` | `x/L` |
//! | 跨中弯矩 `M_mid(x)` | `x/2`（`x ≤ L/2`）；`(L−x)/2`（`x ≥ L/2`） |
//! | 跨中挠度 `v_mid(x)` | `−x(3L²−4x²)/(48EI)`（`x ≤ L/2`，向下为负） |
//!
//! ## 跨中弯矩影响线的推导（易错点）
//!
//! 单位荷载在 `x` 时，左支座反力 `R_A = (L−x)/L`。对**固定截面** `a = L/2`
//! 取矩：
//!
//! * `x ≤ L/2`（荷载在截面左侧）：`M = R_A·x − 0 = x(L−x)/L`？不对 ——
//!   `R_A·x` 是**荷载作用点**的弯矩；固定截面的弯矩要看截面左侧的全部外力：
//!   `M(a) = R_A·a = (L−x)/L · L/2 = (L−x)/2`。
//! * `x ≥ L/2`（荷载在截面右侧）：`M(a) = R_B·(L−a) = (x/L)·(L/2) = x/2`。
//!
//! 即 **`M_mid(x) = min(x, L−x)/2`**（三角形，峰值在 `x = L/2`）：
//!
//! ```text
//!   M_mid(x) = x/2            (x ≤ L/2)
//!            = (L−x)/2        (x ≥ L/2)
//! ```
//!
//! 注意 `x(L−x)/L` 是**荷载作用点处**的弯矩（也就是该荷载下的最大弯矩），
//! 它**不是**固定截面的影响线；两者只在 `x = L/2` 重合（都等于 `L/4`）。
//! 本文件按 `min(x, L−x)/2` 对拍。
//!
//! ## 移动荷载包络的解析值（由影响线叠加）
//!
//! 两辆车各 `P = 1`、沿路径相距 2 个结点时，跨中弯矩
//! `M(k) = M_mid(x_k) + M_mid(x_{k+2})`（影响线叠加）。等间距 `s`、跨中为结点
//! （`L = 10s`）时峰值出现在 `k = 3,4,5`：
//!
//! ```text
//!   M(3) = M_mid(3s) + M_mid(5s) = 1.5s + 2.5s = 4s = 0.4L = 2L/5
//! ```
//!
//! 三个位置并列取**第一个**（`k = 3`，即第一辆车在结点 4）。

use fem_core::analysis::{solve_linear_with, LinearResult, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::influence::{
    solve_influence_lines, solve_influence_lines_with_stats, solve_moving_envelope,
    solve_moving_envelope_with_stats, InfluenceRequest, InfluenceResponse, MovingLoadRequest,
};
use fem_core::model::Model;

const E: f64 = 200e9;
const A: f64 = 0.01;
const I: f64 = 1.0e-3;

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let scale = expected.abs().max(actual.abs()).max(1e-300);
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= tol,
        "{what}: 实际 {actual:.12e}，期望 {expected:.12e}，相对误差 {err:.3e} > {tol:.1e}"
    );
}

/// 等间距简支梁：结点 1..=n_elems+1，结点 1 铰支（u、v 固定），
/// 最右端竖向滚支（仅 v 固定，转角自由）。
fn build_beam(n_elems: usize, l: f64, rho: f64) -> Model {
    let mut m = Model::new(3);
    let s = l / n_elems as f64;
    for i in 0..=n_elems {
        m.add_node((i + 1) as u32, [i as f64 * s, 0.0, 0.0])
            .unwrap();
    }
    for e in 0..n_elems {
        let mut f = Frame2D::new((e + 1) as u32, [e as u32 + 1, e as u32 + 2], E, A, I);
        if rho > 0.0 {
            f = f.with_density(rho);
        }
        m.add_element(Box::new(f)).unwrap();
    }
    m.fix(1, &[0, 1]).unwrap();
    m.fix((n_elems + 1) as u32, &[1]).unwrap();
    m
}

/// 单位荷载在 `x` 时，固定截面 `a` 的弯矩影响线（下缘受拉为正，P = 1）。
fn moment_influence(x: f64, a: f64, l: f64) -> f64 {
    if x <= a {
        x * (l - a) / l
    } else {
        a * (l - x) / l
    }
}

/// 单位荷载在 `x` 时，跨中挠度影响线（向下为负，P = 1）。
fn midspan_deflection_influence(x: f64, l: f64) -> f64 {
    let b = x.min(l - x); // 荷载到较近支座的距离（公式对 a ≤ L/2 给出）
    -b * (3.0 * l * l - 4.0 * b * b) / (48.0 * E * I)
}

/// 从一次线性解里按响应描述取值（测试侧独立实现，不复用内核代码）。
fn extract(model: &Model, r: &LinearResult, resp: &[InfluenceResponse]) -> Vec<f64> {
    resp.iter()
        .map(|x| match *x {
            InfluenceResponse::Displacement { node, comp } => {
                let pos = model.node_pos(node).unwrap();
                r.displacements[model.dof_index(pos, comp)]
            }
            InfluenceResponse::Reaction { node, comp } => {
                let pos = model.node_pos(node).unwrap();
                r.reactions[model.dof_index(pos, comp)]
            }
            InfluenceResponse::EndForce { element, index } => {
                let pos = model
                    .elements
                    .iter()
                    .position(|e| e.id() == element)
                    .unwrap();
                r.element_forces[pos].local[index]
            }
        })
        .collect()
}

// ===========================================================================
// 1. 跨中弯矩影响线
// ===========================================================================
#[test]
fn midspan_moment_influence_line_matches_analytic() {
    let (l, n_elems) = (12.0, 4);
    let model = build_beam(n_elems, l, 0.0);
    // 左半跨第 2 个单元（结点 2 → 结点 3=跨中）的右端弯矩 = +local[5]。
    let moment_resp = InfluenceResponse::EndForce {
        element: 2,
        index: 5,
    };
    let request = InfluenceRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0, // 竖向向下
        responses: vec![moment_resp],
    };
    let lines = solve_influence_lines(&model, 0.0, &request).unwrap();
    assert_eq!(lines.len(), 1, "一条路径应返回单条 InfluenceLine");
    let line = &lines[0];
    assert_eq!(line.stations, request.path);
    assert_eq!(line.values.len(), request.path.len());

    let s = l / n_elems as f64;
    let mut max_m = f64::NEG_INFINITY;
    let mut max_x = 0.0;
    for (k, &station) in line.stations.iter().enumerate() {
        let x = (station - 1) as f64 * s;
        let expected = moment_influence(x, l / 2.0, l);
        assert_rel(line.values[k][0], expected, 1e-12, &format!("M_mid(x={x})"));
        if line.values[k][0] > max_m {
            max_m = line.values[k][0];
            max_x = x;
        }
    }
    // 峰值 = PL/4（P = 1）、出现在跨中。
    assert_rel(max_m, l / 4.0, 1e-12, "跨中弯矩影响线峰值 = PL/4");
    assert_rel(max_x, l / 2.0, 1e-15, "峰值位置 = 跨中");
    // 明确区分：x(L−x)/L（荷载点弯矩）不是固定截面影响线（x=L/4 处差 50%）。
    let x = l / 4.0;
    assert_rel(moment_influence(x, l / 2.0, l), l / 8.0, 1e-15, "三角形值");
    assert!(
        (x * (l - x) / l - l / 8.0).abs() / (l / 8.0) > 0.4,
        "抛物线 x(L−x)/L 只在跨中与固定截面影响线重合"
    );
}

// ===========================================================================
// 2. 支座反力影响线
// ===========================================================================
#[test]
fn support_reaction_influence_lines_match_analytic() {
    let (l, n_elems) = (10.0, 5);
    let model = build_beam(n_elems, l, 0.0);
    let request = InfluenceRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        responses: vec![
            InfluenceResponse::Reaction { node: 1, comp: 1 },
            InfluenceResponse::Reaction {
                node: n_elems as u32 + 1,
                comp: 1,
            },
        ],
    };
    let lines = solve_influence_lines(&model, 0.0, &request).unwrap();
    let line = &lines[0];
    let s = l / n_elems as f64;
    for (k, &station) in line.stations.iter().enumerate() {
        let x = (station - 1) as f64 * s;
        let ra = line.values[k][0];
        let rb = line.values[k][1];
        assert_rel(ra, 1.0 - x / l, 1e-12, &format!("R_A(x={x})"));
        assert_rel(rb, x / l, 1e-12, &format!("R_B(x={x})"));
        assert_rel(ra + rb, 1.0, 1e-12, &format!("ΣR(x={x}) = 1"));
    }
}

// ===========================================================================
// 2b. 跨中挠度影响线（Displacement 响应的符号与数值）
// ===========================================================================
#[test]
fn midspan_deflection_influence_line_matches_analytic() {
    let (l, n_elems) = (12.0, 4);
    let model = build_beam(n_elems, l, 0.0);
    let request = InfluenceRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        responses: vec![InfluenceResponse::Displacement {
            node: (n_elems / 2 + 1) as u32, // 跨中结点
            comp: 1,
        }],
    };
    let lines = solve_influence_lines(&model, 0.0, &request).unwrap();
    let line = &lines[0];
    let s = l / n_elems as f64;
    for (k, &station) in line.stations.iter().enumerate() {
        let x = (station - 1) as f64 * s;
        assert_rel(
            line.values[k][0],
            midspan_deflection_influence(x, l),
            1e-10,
            &format!("v_mid(x={x})"),
        );
    }
}

// ===========================================================================
// 3. 移动荷载包络（跨中为结点：10 单元 / 11 结点）
// ===========================================================================
#[test]
fn moving_load_envelope_midspan_moment_matches_analytic() {
    let (l, n_elems) = (10.0, 10);
    let model = build_beam(n_elems, l, 0.0);
    // 跨中 = 结点 6（x = L/2）；单元 5 连接结点 5→6，其右端弯矩 M = +local[5]。
    let moment_resp = InfluenceResponse::EndForce {
        element: 5,
        index: 5,
    };
    // 一列车：2 辆车、各 1 N、沿路径相距 2 个结点。
    let request = MovingLoadRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0), (2, 1.0)],
        responses: vec![moment_resp],
    };
    let env = solve_moving_envelope(&model, 0.0, &request).unwrap();

    let s = l / n_elems as f64;
    let x = |station: u32| (station - 1) as f64 * s;

    // 解析：M(k) = IL(x_k) + IL(x_{k+2})，峰值 = 4s = 2L/5，在 k = 3,4,5 并列。
    let mut expected_max = f64::NEG_INFINITY;
    let mut expected_min = f64::INFINITY;
    for k in 0..request.path.len() {
        let mut m = 0.0;
        for &(offset, mag) in &request.convoy {
            if k + offset < request.path.len() {
                m += moment_influence(x(request.path[k + offset]), l / 2.0, l) * mag;
            }
        }
        expected_max = expected_max.max(m);
        expected_min = expected_min.min(m);
    }
    assert_rel(
        env.max[0],
        expected_max,
        1e-12,
        "包络最大跨中弯矩（解析叠加）",
    );
    assert_rel(env.max[0], 2.0 * l / 5.0, 1e-12, "跨中弯矩包络峰值 = 2L/5");
    assert_rel(env.min[0], expected_min, 1e-12, "包络最小跨中弯矩");
    assert_rel(env.min[0], 0.0, 1e-15, "最小跨中弯矩 = 0（车到支座）");

    // max_at 与手算一致：解析上 k=3,4,5 三个位置**并列**达到峰值 2L/5
    // （第一辆车分别在结点 4、5、6）；实现用严格比较取第一个严格更大者，
    // 浮点并列时可能落在任一并列位置。这里校验它确实取到极值位置。
    assert!(
        (4..=6).contains(&env.max_at[0]),
        "max_at 应为并列峰值位置之一（结点 4/5/6），实际 {}",
        env.max_at[0]
    );
    let max_row = env
        .stations
        .iter()
        .position(|&s| s == env.max_at[0])
        .expect("max_at 必须出现在参与包络的位置里");
    assert_rel(
        env.values[max_row][0],
        env.max[0],
        1e-15,
        "max_at 位置确实取到最大值",
    );
    assert_rel(env.max[0], 2.0 * l / 5.0, 1e-12, "并列峰值 = 2L/5");
    assert_eq!(env.min_at[0], 11, "min_at 应为结点 11（车在右支座）");

    // 越界车辆：k=9,10 时第二辆车越界 → 2 个位置被截断。
    assert_eq!(env.truncated_positions, 2, "截断位置数");
    assert_eq!(env.stations.len(), request.path.len());
    assert_eq!(env.values.len(), request.path.len());

    // 由影响线叠加求包络（另一条代码路径）→ 与包络一致。
    let il = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: request.path.clone(),
            comp: request.comp,
            sign: request.sign,
            responses: request.responses.clone(),
        },
    )
    .unwrap();
    let il = &il[0];
    let mut via_il_max = f64::NEG_INFINITY;
    for k in 0..request.path.len() {
        let mut m = 0.0;
        for &(offset, mag) in &request.convoy {
            if k + offset < request.path.len() {
                m += il.values[k + offset][0] * mag;
            }
        }
        via_il_max = via_il_max.max(m);
    }
    assert_rel(env.max[0], via_il_max, 1e-12, "包络 = 影响线叠加");
}

// ===========================================================================
// 3b. 严格 10 结点（跨中没有结点）时跨中弯矩的单元内插值
// ===========================================================================
#[test]
fn moving_load_envelope_ten_nodes_interpolated_midspan() {
    let (l, n_elems) = (10.0, 9); // 10 结点，跨中落在单元 5 内
    let model = build_beam(n_elems, l, 0.0);
    // M(结点 5) = 单元 4 右端；M(结点 6) = 单元 5 右端。
    let responses = vec![
        InfluenceResponse::EndForce {
            element: 4,
            index: 5,
        },
        InfluenceResponse::EndForce {
            element: 5,
            index: 5,
        },
    ];
    let request = MovingLoadRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0), (2, 1.0)],
        responses: responses.clone(),
    };
    let env = solve_moving_envelope(&model, 0.0, &request).unwrap();

    let s = l / n_elems as f64; // L/9
    let x = |station: u32| (station - 1) as f64 * s;

    // 每个行进位置的端部截面弯矩与解析一致；跨中沿单元线性内插。
    let mut midspan_max = f64::NEG_INFINITY;
    let mut midspan_max_k = usize::MAX;
    for (row, &start) in env.stations.iter().enumerate() {
        let k = (start - 1) as usize;
        let mut m_node5 = 0.0;
        let mut m_node6 = 0.0;
        for &(offset, mag) in &request.convoy {
            if k + offset < request.path.len() {
                let xk = x(request.path[k + offset]);
                m_node5 += moment_influence(xk, 4.0 * s, l) * mag;
                m_node6 += moment_influence(xk, 5.0 * s, l) * mag;
            }
        }
        assert_rel(env.values[row][0], m_node5, 1e-12, "结点 5 弯矩");
        assert_rel(env.values[row][1], m_node6, 1e-12, "结点 6 弯矩");
        let m_mid = 0.5 * (env.values[row][0] + env.values[row][1]);
        assert_rel(
            m_mid,
            0.5 * (m_node5 + m_node6),
            1e-12,
            "跨中弯矩 = 两端线性内插",
        );
        if m_mid > midspan_max {
            midspan_max = m_mid;
            midspan_max_k = k;
        }
    }
    // 解析峰值 = 3.5s = 3.5L/9 = 7L/18，在 k = 3,4 并列（严格比较可能取任一）。
    assert_rel(midspan_max, 3.5 * s, 1e-12, "跨中弯矩包络峰值 = 7L/18");
    assert_rel(midspan_max, 7.0 * l / 18.0, 1e-12, "7L/18");
    assert!(
        midspan_max_k == 3 || midspan_max_k == 4,
        "峰值应出现在并列位置 k = 3 或 4，实际 {midspan_max_k}"
    );
    assert_eq!(env.max_at[0], 5, "结点 5 弯矩的 max_at = 结点 5（k = 4）");
    assert_eq!(env.max_at[1], 4, "结点 6 弯矩的 max_at = 结点 4（k = 3）");

    // 逐响应极值也与解析一致（各截面自己的影响线）。
    let analytic_max = |a: f64| {
        let mut best = f64::NEG_INFINITY;
        for k in 0..request.path.len() {
            let mut m = 0.0;
            for &(offset, mag) in &request.convoy {
                if k + offset < request.path.len() {
                    m += moment_influence(x(request.path[k + offset]), a, l) * mag;
                }
            }
            best = best.max(m);
        }
        best
    };
    assert_rel(env.max[0], analytic_max(4.0 * s), 1e-12, "M(结点 5) 包络");
    assert_rel(env.max[1], analytic_max(5.0 * s), 1e-12, "M(结点 6) 包络");
}

// ===========================================================================
// 4. 分解复用：分解 1 次、回代 = 路径点数
// ===========================================================================
#[test]
fn influence_lines_factorize_once_per_path_point() {
    let (l, n_elems) = (10.0, 8);
    let model = build_beam(n_elems, l, 0.0);
    let request = InfluenceRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        responses: vec![
            InfluenceResponse::Reaction { node: 1, comp: 1 },
            InfluenceResponse::EndForce {
                element: (n_elems / 2) as u32,
                index: 5,
            },
        ],
    };
    let (lines, stats) = solve_influence_lines_with_stats(&model, 0.0, &request).unwrap();
    assert_eq!(stats.factorizations, 1, "刚度矩阵只允许分解一次");
    assert_eq!(
        stats.substitutions,
        request.path.len(),
        "回代次数必须等于路径点数"
    );
    assert_eq!(lines[0].values.len(), request.path.len());

    // 复用分解的结果与独立 solve_linear 逐位/逐值一致（同一约束处理路径）。
    for (k, &station) in lines[0].stations.iter().enumerate() {
        let mut loads = Loads::new();
        loads.insert((station, request.comp), request.sign * 1.0);
        let direct = solve_linear_with(&model, &loads, 0.0).unwrap();
        let expected = extract(&model, &direct, &request.responses);
        for (i, e) in expected.iter().enumerate() {
            assert_rel(
                lines[0].values[k][i],
                *e,
                1e-13,
                &format!("复用分解 vs solve_linear，位置 {k}，响应 {i}"),
            );
        }
    }
}

#[test]
fn moving_envelope_factorize_once_per_position() {
    let (l, n_elems) = (10.0, 8);
    let model = build_beam(n_elems, l, 0.0);
    let request = MovingLoadRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0), (1, 0.5)],
        responses: vec![InfluenceResponse::Reaction { node: 1, comp: 1 }],
    };
    let (env, stats) = solve_moving_envelope_with_stats(&model, 0.0, &request).unwrap();
    assert_eq!(stats.factorizations, 1, "包络也复用同一次分解");
    assert_eq!(
        stats.substitutions,
        env.stations.len(),
        "回代次数 = 参与包络的行进位置数"
    );
}

// ===========================================================================
// 5. 错误路径
// ===========================================================================
#[test]
fn invalid_inputs_are_rejected() {
    let (l, n_elems) = (10.0, 4);
    let model = build_beam(n_elems, l, 0.0);

    // 空路径 → INVALID_MODEL
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![],
            comp: 1,
            sign: -1.0,
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "空路径");

    // 请求分量越界 → DIMENSION_MISMATCH
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 3,
            sign: -1.0,
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "DIMENSION_MISMATCH", "分量越界");

    // 未知路径结点 → UNKNOWN_NODE
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![999],
            comp: 1,
            sign: -1.0,
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_NODE", "未知路径结点");

    // 响应：未知结点
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 1,
            sign: -1.0,
            responses: vec![InfluenceResponse::Displacement { node: 999, comp: 0 }],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_NODE", "响应未知结点");

    // 响应：分量越界
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 1,
            sign: -1.0,
            responses: vec![InfluenceResponse::Reaction { node: 1, comp: 7 }],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "DIMENSION_MISMATCH", "响应分量越界");

    // 响应：未知单元
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 1,
            sign: -1.0,
            responses: vec![InfluenceResponse::EndForce {
                element: 999,
                index: 0,
            }],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "UNKNOWN_ELEMENT", "响应未知单元");

    // 响应：端力下标越界（frame2d 只有 6 个分量）
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 1,
            sign: -1.0,
            responses: vec![InfluenceResponse::EndForce {
                element: 1,
                index: 6,
            }],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "DIMENSION_MISMATCH", "端力下标越界");

    // sign 非有限
    let err = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: vec![1],
            comp: 1,
            sign: f64::NAN,
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "sign = NaN");

    // convoy 为空 → INVALID_MODEL
    let err = solve_moving_envelope(
        &model,
        0.0,
        &MovingLoadRequest {
            path: vec![1],
            comp: 1,
            sign: -1.0,
            convoy: vec![],
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "convoy 为空");

    // 所有车辆偏移都 >= 路径长度 → INVALID_MODEL（列车从不出现）
    let err = solve_moving_envelope(
        &model,
        0.0,
        &MovingLoadRequest {
            path: vec![1, 2],
            comp: 1,
            sign: -1.0,
            convoy: vec![(2, 1.0)],
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "车辆全部越界");

    // 车辆幅值非有限
    let err = solve_moving_envelope(
        &model,
        0.0,
        &MovingLoadRequest {
            path: vec![1, 2],
            comp: 1,
            sign: -1.0,
            convoy: vec![(0, f64::INFINITY)],
            responses: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "INVALID_MODEL", "车辆幅值 = ∞");
}

// ===========================================================================
// 6. 重力语义：包络 = 自重态 + 移动荷载响应
// ===========================================================================
#[test]
fn gravity_shifts_envelope_by_gravity_state() {
    let (l, n_elems, rho, g) = (10.0, 10, 7850.0, 9.81);
    let model = build_beam(n_elems, l, rho);
    // 跨中（结点 6）竖向位移 + 左支座反力：都是对自重敏感的响应。
    let responses = vec![
        InfluenceResponse::Displacement { node: 6, comp: 1 },
        InfluenceResponse::Reaction { node: 1, comp: 1 },
    ];
    let request = MovingLoadRequest {
        path: (1..=n_elems as u32 + 1).collect(),
        comp: 1,
        sign: -1.0,
        convoy: vec![(0, 1.0), (2, 1.0)],
        responses: responses.clone(),
    };

    let base = solve_linear_with(&model, &Loads::new(), g).unwrap();
    let base_resp = extract(&model, &base, &responses);
    let env_g = solve_moving_envelope(&model, g, &request).unwrap();
    let env_0 = solve_moving_envelope(&model, 0.0, &request).unwrap();

    for i in 0..responses.len() {
        // 线性：max = 自重态 + max(移动荷载)，min 同理；极值位置不变（常数平移）。
        assert_rel(
            env_g.max[i],
            base_resp[i] + env_0.max[i],
            1e-10,
            &format!("max[{i}] = 重力态 + 移动荷载响应"),
        );
        assert_rel(
            env_g.min[i],
            base_resp[i] + env_0.min[i],
            1e-10,
            &format!("min[{i}] = 重力态 + 移动荷载响应"),
        );
        assert_eq!(env_g.max_at[i], env_0.max_at[i], "max_at 不受常数自重影响");
        assert_eq!(env_g.min_at[i], env_0.min_at[i], "min_at 不受常数自重影响");
        // 每个位置的完整响应同样按自重态平移
        assert_eq!(env_g.stations, env_0.stations);
        for (row, _) in env_g.values.iter().enumerate() {
            assert_rel(
                env_g.values[row][i],
                base_resp[i] + env_0.values[row][i],
                1e-10,
                "逐位置 = 重力态 + 移动荷载响应",
            );
        }
    }

    // 影响线同样按自重态整体平移（模块文档的 gravity 语义）。
    let il_g = solve_influence_lines(
        &model,
        g,
        &InfluenceRequest {
            path: request.path.clone(),
            comp: request.comp,
            sign: request.sign,
            responses: responses.clone(),
        },
    )
    .unwrap();
    let il_0 = solve_influence_lines(
        &model,
        0.0,
        &InfluenceRequest {
            path: request.path.clone(),
            comp: request.comp,
            sign: request.sign,
            responses: responses.clone(),
        },
    )
    .unwrap();
    for (k, _) in il_g[0].values.iter().enumerate() {
        for i in 0..responses.len() {
            assert_rel(
                il_g[0].values[k][i],
                base_resp[i] + il_0[0].values[k][i],
                1e-10,
                &format!("影响线 gravity 语义 k={k}, 响应 {i}"),
            );
        }
    }
}
