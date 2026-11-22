//! `Frame2D` / `Frame2DCorotational` 的模型 `ndf` 守卫验收。
//!
//! ## 缺陷
//!
//! 2D 框架的 `comps = [0, 1, 2]` 表示 `(u, v, θz)`，**只在模型 `ndf == 3` 时**
//! 语义正确。误加进 `ndf = 6` 的 3D 模型时：
//!
//! * `Model::add_element` 的分量检查（`comps.max() < ndf`）通过 —— 不越界；
//! * 分量 2 在 6 自由度模型里是**平动 `w`**（`θz` 在分量 5），于是 2D 框架的
//!   转角刚度被加到平动上、`w` 的位移被当成转角 —— **静默算错**，不 panic。
//!
//! 修法：`Element::validate_model(ndf)`（默认无要求），由 `Model::add_element`
//! 调用；`Frame2D` / `Frame2DCorotational` 覆盖为"必须 `ndf == 3`"。
//!
//! ## 验收编号
//!
//! 1. `frame2d_*_in_6dof_*`：误用时**添加单元**即显式 `INVALID_MODEL`，
//!    消息说明"分量 2 是 w 不是 θz、θz 在分量 5"；
//! 2. `frame2d_in_2dof_*`：`ndf = 2` 时由既有的分量检查报 `DIMENSION_MISMATCH`；
//! 3. `frame2d_ndf3_bits_*`：`ndf = 3` 的正常行为与改造前**逐位一致**
//!    （`to_bits` 对照，基线在改动前的 `git HEAD` 上采集）；
//! 4. `frame2d_corot_ndf3_*`：共旋 2D 框架在 `ndf = 3` 下仍可正常装配。

use fem_core::analysis::{solve_linear, Loads};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame2d_corotational::Frame2DCorotational;
use fem_core::error::FemError;
use fem_core::model::Model;
use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

const E: f64 = 200e9;
const A: f64 = 0.01;
const I: f64 = 1.0e-4;

fn expect_invalid_model(err: &FemError, what: &str) {
    assert!(
        matches!(err, FemError::Invalid(_)),
        "{what} 应返回 INVALID_MODEL，实际 {err:?}"
    );
    assert_eq!(err.code(), "INVALID_MODEL", "{what} 的错误码");
}

/// `Frame2D` 误加进 `ndf = 6` 的模型：添加时显式失败，消息说清 `θz` 的错位。
#[test]
fn frame2d_in_6dof_model_is_rejected_at_add_time() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();

    let err = m
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I)))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2D + ndf=6");
    let FemError::Invalid(msg) = &err else {
        unreachable!()
    };
    // 必须解释清楚 2D 单元的 θz 在 6 自由度模型里对应什么
    assert!(msg.contains("ndf = 6"), "消息应给出当前 ndf：{msg}");
    assert!(msg.contains("θz"), "消息应提到 θz：{msg}");
    assert!(
        msg.contains("平动 w") && msg.contains("分量 5"),
        "消息应说明分量 2 是平动 w、θz 在分量 5：{msg}"
    );
    assert!(
        msg.contains("Frame3D"),
        "消息应给出替代方案（3D 模型用 Frame3D）：{msg}"
    );
    // 被拒绝的单元不能进入模型
    assert!(m.elements.is_empty(), "非法单元不得进入模型");
}

/// `Frame2DCorotational` 同样被拒绝。
#[test]
fn frame2d_corot_in_6dof_model_is_rejected_at_add_time() {
    let mut m = Model::new(6);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();

    let err = m
        .add_element(Box::new(Frame2DCorotational::new(1, [1, 2], E, A, I)))
        .unwrap_err();
    expect_invalid_model(&err, "Frame2DCorotational + ndf=6");
    let FemError::Invalid(msg) = &err else {
        unreachable!()
    };
    assert!(msg.contains("frame2d_corot"), "消息应指明单元类型：{msg}");
    assert!(msg.contains("θz") && msg.contains("平动 w"), "{msg}");
    assert!(m.elements.is_empty());
}

/// `ndf = 2`（2D 桁架模型）里加 2D 框架：仍是显式失败，走既有的分量检查
/// `DIMENSION_MISMATCH`（分量 2 越界），不会静默通过。
#[test]
fn frame2d_in_2dof_model_reports_dimension_mismatch() {
    let mut m = Model::new(2);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    let err = m
        .add_element(Box::new(Frame2D::new(1, [1, 2], E, A, I)))
        .unwrap_err();
    assert!(
        matches!(err, FemError::Dimension(_)),
        "ndf=2 时应先由分量越界报 DIMENSION_MISMATCH，实际 {err:?}"
    );
    assert_eq!(err.code(), "DIMENSION_MISMATCH");
}

// ---------------------------------------------------------------------------
// ndf = 3 逐位不变（基线在改动前采集，见各 to_bits 值）
// ---------------------------------------------------------------------------

/// 2 跨连续梁（4 个 `Frame2D`，第 2 个单元带梯形分布荷载）+ 端部集中力/弯矩。
fn frame2d_ndf3_model() -> Model {
    let mut m = Model::new(3);
    for k in 0..=4u32 {
        m.add_node(k + 1, [k as f64 * 2.5, 0.0, 0.0]).unwrap();
    }
    for k in 0..4u32 {
        let mut el = Frame2D::new(k + 1, [k + 1, k + 2], E, A, I);
        if k == 1 {
            el = el.with_trap(-2000.0, -4000.0);
        }
        m.add_element(Box::new(el)).unwrap();
    }
    m.fix(1, &[0, 1, 2]).unwrap();
    m
}

fn assert_bits(actual: f64, bits: u64, what: &str) {
    assert_eq!(
        actual.to_bits(),
        bits,
        "{what}: 实际 {actual:.17e}（0x{:016x}），期望 0x{bits:016x}",
        actual.to_bits()
    );
}

/// `Frame2D` 在 `ndf = 3` 模型里行为**逐位不变**。
///
/// 位模式在改造前（`git HEAD = 36b019c`）用同一模型采集；本次改动只在
/// `Model::add_element` 增加 `validate_model` 校验（`ndf == 3` 时直接
/// `return Ok(())`，不产生任何浮点运算），因此数值路径不受影响。
#[test]
fn frame2d_ndf3_results_are_bitwise_unchanged() {
    let mut loads = Loads::new();
    loads.insert((5, 1), -1000.0);
    loads.insert((5, 2), 250.0);
    let r = solve_linear(&frame2d_ndf3_model(), &loads).unwrap();

    assert_bits(r.displacements[4], 0xbf745f92c5f92c5b, "u 节点2 v");
    assert_bits(r.displacements[5], 0xbf6cf87d9c54a68b, "u 节点2 θz");
    assert_bits(r.displacements[7], 0xbf900a3d70a3d706, "u 节点3 v");
    assert_bits(r.displacements[8], 0xbf736c8b43958100, "u 节点3 θz");
    assert_bits(r.displacements[10], 0xbf9cce81b4e81b46, "u 节点4 v");
    assert_bits(r.displacements[11], 0xbf75374bc6a7ef98, "u 节点4 θz");
    assert_bits(r.displacements[13], 0xbfa5258bf258bf1f, "u 节点5 v");
    assert_bits(r.displacements[14], 0xbf75ba5e353f7ce7, "u 节点5 θz");
    // 反力也逐位对照（覆盖轴向/弯曲两条刚度路径）
    assert_bits(r.reactions[1], 0x40c09a0000000000, "R y 节点1");
    assert_bits(r.reactions[2], 0x40e3009555555552, "M z 节点1");
}

/// `Frame2DCorotational` 在 `ndf = 3` 下仍能装配并求解（守卫不误伤共旋单元）。
#[test]
fn frame2d_corot_still_works_in_ndf3_model() {
    let mut m = Model::new(3);
    m.add_node(1, [0.0, 0.0, 0.0]).unwrap();
    m.add_node(2, [4.0, 0.0, 0.0]).unwrap();
    m.add_element(Box::new(Frame2DCorotational::new(1, [1, 2], E, A, I)))
        .unwrap();
    m.fix(1, &[0, 1, 2]).unwrap();

    let mut loads = Loads::new();
    loads.insert((2, 1), -1000.0);
    let nl = solve_static_nonlinear(&m, &loads, &NonlinearOptions::default()).unwrap();
    assert!(nl.converged, "共旋 2D 框架应收敛");
    // 悬臂端挠度 PL³/(3EI)（小变形）
    let expected = -1000.0 * 4.0f64.powi(3) / (3.0 * E * I);
    let err = (nl.displacements[4] - expected).abs() / expected.abs();
    assert!(
        err < 1e-6,
        "v = {:e}，解析 {:e}，相对误差 {err:e}",
        nl.displacements[4],
        expected
    );
}
