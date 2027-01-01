//! **三角形平壳单元 Shell3**：3 节点，每节点 6 自由度 `(u,v,w,θx,θy,θz)`。
//!
//! ## 组成（与 [`super::shell4::Shell4`] 的结构对齐）
//!
//! ```text
//!   局部坐标系 (e1, e2, e3)：e1 沿 1-2 边，e3 为法向，e2 = e3 × e1
//!   ├─ 膜     ：CST 常应变三角（局部 u,v），厚度 t            —— 1 点积分
//!   ├─ 弯曲   ：DKT 离散 Kirchhoff 三角（局部 w,θx,θy）        —— 3 点积分（Batoz 1980）
//!   └─ 钻孔   ：θz 加人工小刚度（drilling_factor × 最大对角元），缺省 1e-4
//! ```
//!
//! 自由度布局与 `Shell4` **逐位相同**（每节点 `u,v,w,θx,θy,θz`），因此三角单元
//! 与四边形单元可以在同一模型里混用（过渡网格、洞边、DXF 三角面）。
//!
//! ## 行为开关（P4.2b 三角板 / 三角膜）
//!
//! [`Shell3Behavior::{Shell, Plate, Membrane}`] 控制**哪些项参与积分**（缺省
//! `Shell` = 三项全做，与引入开关前逐位一致）：
//!
//! | 行为 | 膜（CST） | 弯曲（DKT） | 钻孔 | 使用方 |
//! |---|---|---|---|---|
//! | `Shell` | ✅ | ✅ | ✅ | `shell3` / `Shell3Corotational`（完整） |
//! | `Plate` | ❌ 精确 0 | ✅ | ❌ 精确 0 | `Plate3` / `Plate3Corotational` |
//! | `Membrane` | ✅ | ❌ 精确 0 | ❌ 精确 0 | `Membrane3` / `Membrane3Corotational` |
//!
//! 纯三角板/纯三角膜的被抑制局部自由度由装配层**零刚度自动约束**处理
//! （倾斜面用 P4.2 的自动结点局部基）：纯板 `u,v,θz`（3/结点）、纯膜
//! `w,θx,θy,θz`（4/结点）。面荷载/温度按行为显式拒绝非法分量
//! （见 [`Shell3::check_load_support`] 等内部入口）；完整三角壳 `Shell`
//! 支持法向压力、面内膜牵引、均匀升温 / 温度梯度、面内初始应变、自重
//! （由 `density` 装配）与几何刚度 `K_g`。
//!
//! ## 局部系与符号
//!
//! * `e1 = normalize(p2 − p1)`；
//! * `e3 = normalize((p2 − p1) × (p3 − p1))`（节点 1→2→3 右手定则）；
//! * `e2 = e3 × e1`。平面三角形上 `(e1,e2,e3)` 是**右手正交**单位基。
//!
//! 板弯曲的曲率与 `Shell4` 同一约定：
//!
//! ```text
//!   κx = ∂θy/∂x ,  κy = −∂θx/∂y ,  κxy = ∂θy/∂y − ∂θx/∂x
//!   M  = Db·κ ,    Db = D_plane·t³/12
//! ```
//!
//! Kirchhoff 约束在 DKT 中是 `θx = ∂w/∂y`、`θy = −∂w/∂x`（与 Shell4 的
//! `γxz = w,x + θy = 0`、`γyz = w,y − θx = 0` 一致）。
//!
//! ## DKT（Batoz 1980）
//!
//! 采用 Batoz–Bathe–Ho 的 DKT 离散 Kirchhoff 三角：
//!
//! * 转角 `θx, θy` 用 6 节点二次形函数插值；三个边中点转角由 Kirchhoff 条件
//!   消去（`θx_k = w,y`、`θy_k = −w,x`，`w` 为 3 节点 9 参数不完全三次场）；
//! * 曲率由转角一阶导得到，是面积坐标的线性函数；3 点积分（面积坐标
//!   `(1/6,1/6,2/3)` 及其轮换，权重和 1）对二次被积函数精确；
//! * 无横向剪应变 ⇒ 薄板极限不剪切锁死；厚板（跨厚比 < 10）会偏刚（ADR-0025
//!   已记录，不是缺陷）。
//!
//! 形状函数逐项复现 Batoz 的 `Hx/Hy` 及其偏导（与 OpenSees `ShellDKGT` 的
//! `shapeBend` 同一组公式，只把节点/面积坐标顺序对齐到本仓库约定）。
//!
//! ## 钻孔自由度
//!
//! CST 膜不含 `θz`。与 `Shell4` 相同，在每个节点的 `θz` 对角加
//! `drilling_factor × max|K_local 对角|`（缺省 `1e-4`）：只消除整体矩阵奇异，
//! 对膜/弯物理结果的影响是 `1e-4` 量级。刚体运动测试用
//! [`Shell3::with_drilling_factor`] 置 0 验证**物理**刚体模态零能量。
//!
//! ## 退化与错误
//!
//! 零面积（三点共线 / 1-2 边长为零）显式报
//! `shell3 {id} has zero area`（与 `Tri3` 同文案）。
//!
//! ## 诊断接口
//!
//! [`Shell3::area`]、[`Shell3::volume`]、[`Shell3::membrane_stress`]、
//! [`Shell3::bending_moment`] 供结果恢复/测试使用。`membrane_stress` 为常应变
//! （1 个采样点），`bending_moment` 在 3 个积分点各取一个（弯矩沿单元线性）。

use super::local_axes::sap_area_axes_with_normal;
use super::shell4::axis_aligned_normal;
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};
use crate::material::{rotate_strain_plane, Orthotropic2D, PlaneKind};
use crate::shell_stress::{
    assemble_shell_point, validate_shell_thickness, ShellElementKind, ShellElementStress,
    ShellStressPoint,
};

/// 局部 2D 节点坐标与 3×3 旋转矩阵 `(local_xy, R)`。
type LocalXyFrame = ([[f64; 2]; 3], [[f64; 3]; 3]);

/// **刚度构成**（P4.2b 三角板/膜）：完整三角壳 / 纯三角板（只弯曲）/ 纯三角膜（只面内）。
///
/// 三者共用**同一套**局部系、CST 膜块与 DKT 弯曲块，被抑制的项**完全不参与
/// 积分**（精确 0，不是乘小系数）：纯板的 CST 膜刚度精确为 0，纯膜的 DKT 弯曲
/// 刚度精确为 0，纯板/纯膜不保留人工钻孔刚度。
///
/// 缺省 [`Shell3Behavior::Shell`] = 完整三角平壳，与引入本开关前**逐位一致**。
/// 自由度布局不随行为变化（每节点 6 个 `(u,v,w,θx,θy,θz)`）；被抑制的局部
/// 自由度由装配层的零刚度自动约束处理（倾斜面按 P4.2 自动结点局部基）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shell3Behavior {
    /// 完整三角壳：CST 膜 + DKT 弯曲 + 人工钻孔。
    Shell,
    /// 纯三角板：只有 DKT 弯曲，**没有**膜刚度与钻孔刚度。
    Plate,
    /// 纯三角膜：只有 CST 面内刚度，**没有**弯曲与钻孔刚度。
    Membrane,
}

impl Shell3Behavior {
    /// 是否含膜刚度项（完整壳 / 纯膜）。
    pub fn has_membrane(self) -> bool {
        matches!(self, Shell3Behavior::Shell | Shell3Behavior::Membrane)
    }

    /// 是否含 DKT 弯曲项（完整壳 / 纯板）。
    pub fn has_bending(self) -> bool {
        matches!(self, Shell3Behavior::Shell | Shell3Behavior::Plate)
    }

    /// 是否含人工钻孔刚度。只有完整壳；纯板/纯膜的 θz 物理刚度为 0。
    pub fn has_drilling(self) -> bool {
        matches!(self, Shell3Behavior::Shell)
    }

    /// 是否为纯板/纯膜（非完整壳）。
    pub fn is_pure(self) -> bool {
        !matches!(self, Shell3Behavior::Shell)
    }

    /// 可读名字（错误消息 / 诊断）。
    pub fn label(self) -> &'static str {
        match self {
            Shell3Behavior::Shell => "shell3",
            Shell3Behavior::Plate => "plate3",
            Shell3Behavior::Membrane => "membrane3",
        }
    }

    /// 倾斜面上被抑制的**局部**自由度编号（`0..5`）。
    ///
    /// * 纯板：局部 `u, v, θz`（`0, 1, 5`）；
    /// * 纯膜：局部 `w, θx, θy, θz`（`2, 3, 4, 5`）；
    /// * 完整壳：无。
    pub(crate) fn suppressed_local(self) -> &'static [usize] {
        match self {
            Shell3Behavior::Shell => &[],
            Shell3Behavior::Plate => &[0, 1, 5],
            Shell3Behavior::Membrane => &[2, 3, 4, 5],
        }
    }
}

/// 三角形 3 点积分（面积坐标）。权重和为 1，对二次多项式精确。
const QP: [[f64; 3]; 3] = [
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
];
/// 3 点积分权重（`∫ f dA = A·Σ w·f`）。
const QW: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

/// DKT 弯曲形状函数在一点的值与一阶偏导。
///
/// 9 分量顺序为 `[w1, θx1, θy1, w2, θx2, θy2, w3, θx3, θy3]`；
/// `hx` 插值 `θy`，`hy` 插值 `−θx`（Batoz 的 `Hx/Hy`）。
#[derive(Clone, Copy, Default)]
#[allow(dead_code)] // hx/hy 保留给白盒/诊断（值插值），刚度只用偏导
struct BatozShapes {
    hx: [f64; 9],
    hy: [f64; 9],
    hx_x: [f64; 9],
    hx_y: [f64; 9],
    hy_x: [f64; 9],
    hy_y: [f64; 9],
}

/// **Batoz (1980) DKT 形状函数**。
///
/// `lxy` 是三角形三节点的局部二维坐标（`lxy[0]` = 节点 1），`l` 是面积坐标
/// `(L1,L2,L3)`，且要求三角形按 1→2→3 为**逆时针**（局部有向面积 > 0）。
fn batoz_shapes(lxy: &[[f64; 2]; 3], l: [f64; 3]) -> BatozShapes {
    let x = [lxy[0][0], lxy[1][0], lxy[2][0]];
    let y = [lxy[0][1], lxy[1][1], lxy[2][1]];

    // Batoz 记号 x_ij = x_i − x_j
    let x12 = x[0] - x[1];
    let x23 = x[1] - x[2];
    let x31 = x[2] - x[0];
    let y12 = y[0] - y[1];
    let y23 = y[1] - y[2];
    let y31 = y[2] - y[0];
    let l12 = x12 * x12 + y12 * y12;
    let l23 = x23 * x23 + y23 * y23;
    let l31 = x31 * x31 + y31 * y31;

    // 边中点系数：4 对应 2-3 边、5 对应 3-1 边、6 对应 1-2 边
    let a4 = -x23 / l23;
    let b4 = 0.75 * x23 * y23 / l23;
    let c4 = 0.25 * (x23 * x23 - 2.0 * y23 * y23) / l23;
    let d4 = -y23 / l23;
    let e4 = 0.25 * (y23 * y23 - 2.0 * x23 * x23) / l23;

    let a5 = -x31 / l31;
    let b5 = 0.75 * x31 * y31 / l31;
    let c5 = 0.25 * (x31 * x31 - 2.0 * y31 * y31) / l31;
    let d5 = -y31 / l31;
    let e5 = 0.25 * (y31 * y31 - 2.0 * x31 * x31) / l31;

    let a6 = -x12 / l12;
    let b6 = 0.75 * x12 * y12 / l12;
    let c6 = 0.25 * (x12 * x12 - 2.0 * y12 * y12) / l12;
    let d6 = -y12 / l12;
    let e6 = 0.25 * (y12 * y12 - 2.0 * x12 * x12) / l12;

    let p4 = 6.0 * a4;
    let p5 = 6.0 * a5;
    let p6 = 6.0 * a6;
    let t4 = 6.0 * d4;
    let t5 = 6.0 * d5;
    let t6 = 6.0 * d6;
    let q4 = 4.0 * b4;
    let q5 = 4.0 * b5;
    let q6 = 4.0 * b6;
    let r4 = 3.0 * y23 * y23 / l23;
    let r5 = 3.0 * y31 * y31 / l31;
    let r6 = 3.0 * y12 * y12 / l12;

    let (l1, l2, l3) = (l[0], l[1], l[2]);
    // 6 节点二次 Lagrange 形函数
    let n0 = l1 * (2.0 * l1 - 1.0);
    let n1 = l2 * (2.0 * l2 - 1.0);
    let n2 = l3 * (2.0 * l3 - 1.0);
    let n3 = 4.0 * l2 * l3;
    let n4 = 4.0 * l3 * l1;
    let n5 = 4.0 * l1 * l2;

    let mut hx = [0.0f64; 9];
    let mut hy = [0.0f64; 9];

    // Hx（= θy）
    hx[0] = (a6 * n5 - a5 * n4) * 1.5;
    hx[1] = b5 * n4 + b6 * n5;
    hx[2] = n0 - c5 * n4 - c6 * n5;
    hx[3] = (a4 * n3 - a6 * n5) * 1.5;
    hx[4] = b6 * n5 + b4 * n3;
    hx[5] = n1 - c6 * n5 - c4 * n3;
    hx[6] = (a5 * n4 - a4 * n3) * 1.5;
    hx[7] = b4 * n3 + b5 * n4;
    hx[8] = n2 - c4 * n3 - c5 * n4;

    // Hy（= −θx）
    hy[0] = (d6 * n5 - d5 * n4) * 1.5;
    hy[1] = -n0 + e5 * n4 + e6 * n5;
    hy[2] = -b5 * n4 - b6 * n5;
    hy[3] = (d4 * n3 - d6 * n5) * 1.5;
    hy[4] = -n1 + e6 * n5 + e4 * n3;
    hy[5] = -b6 * n5 - b4 * n3;
    hy[6] = (d5 * n4 - d4 * n3) * 1.5;
    hy[7] = -n2 + e4 * n3 + e5 * n4;
    hy[8] = -b4 * n3 - b5 * n4;

    // Hx,ξ / Hx,η / Hy,ξ / Hy,η（对面积坐标 L2=ξ、L3=η）
    let mut t0 = [0.0f64; 9]; // Hx,ξ
    t0[0] = p6 * (1.0 - 2.0 * l2) + (p5 - p6) * l3;
    t0[1] = q6 * (1.0 - 2.0 * l2) - (q5 + q6) * l3;
    t0[2] = -4.0 + 6.0 * (l2 + l3) + r6 * (1.0 - 2.0 * l2) - l3 * (r5 + r6);
    t0[3] = -p6 * (1.0 - 2.0 * l2) + l3 * (p4 + p6);
    t0[4] = q6 * (1.0 - 2.0 * l2) - l3 * (q6 - q4);
    t0[5] = -2.0 + 6.0 * l2 + r6 * (1.0 - 2.0 * l2) + l3 * (r4 - r6);
    t0[6] = -l3 * (p5 + p4);
    t0[7] = l3 * (q4 - q5);
    t0[8] = -l3 * (r5 - r4);

    let mut t1 = [0.0f64; 9]; // Hx,η
    t1[0] = -p5 * (1.0 - 2.0 * l3) - l2 * (p6 - p5);
    t1[1] = q5 * (1.0 - 2.0 * l3) - l2 * (q5 + q6);
    t1[2] = -4.0 + 6.0 * (l2 + l3) + r5 * (1.0 - 2.0 * l3) - l2 * (r5 + r6);
    t1[3] = l2 * (p4 + p6);
    t1[4] = l2 * (q4 - q6);
    t1[5] = -l2 * (r6 - r4);
    t1[6] = p5 * (1.0 - 2.0 * l3) - l2 * (p4 + p5);
    t1[7] = q5 * (1.0 - 2.0 * l3) + l2 * (q4 - q5);
    t1[8] = -2.0 + 6.0 * l3 + r5 * (1.0 - 2.0 * l3) + l2 * (r4 - r5);

    let mut t2 = [0.0f64; 9]; // Hy,ξ
    t2[0] = t6 * (1.0 - 2.0 * l2) + l3 * (t5 - t6);
    t2[1] = 1.0 + r6 * (1.0 - 2.0 * l2) - l3 * (r5 + r6);
    t2[2] = -q6 * (1.0 - 2.0 * l2) + l3 * (q5 + q6);
    t2[3] = -t6 * (1.0 - 2.0 * l2) + l3 * (t4 + t6);
    t2[4] = -1.0 + r6 * (1.0 - 2.0 * l2) + l3 * (r4 - r6);
    t2[5] = -q6 * (1.0 - 2.0 * l2) - l3 * (q4 - q6);
    t2[6] = -l3 * (t4 + t5);
    t2[7] = l3 * (r4 - r5);
    t2[8] = -l3 * (q4 - q5);

    let mut t3 = [0.0f64; 9]; // Hy,η
    t3[0] = -t5 * (1.0 - 2.0 * l3) - l2 * (t6 - t5);
    t3[1] = 1.0 + r5 * (1.0 - 2.0 * l3) - l2 * (r5 + r6);
    t3[2] = -q5 * (1.0 - 2.0 * l3) + l2 * (q5 + q6);
    t3[3] = l2 * (t4 + t6);
    t3[4] = l2 * (r4 - r6);
    t3[5] = -l2 * (q4 - q6);
    t3[6] = t5 * (1.0 - 2.0 * l3) - l2 * (t4 + t5);
    t3[7] = -1.0 + r5 * (1.0 - 2.0 * l3) + l2 * (r4 - r5);
    t3[8] = -q5 * (1.0 - 2.0 * l3) - l2 * (q4 - q5);

    // 2A = (p2−p1)×(p3−p1)
    let two_a = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
    let inv = 1.0 / two_a;

    let mut s = BatozShapes {
        hx,
        hy,
        ..Default::default()
    };
    for i in 0..9 {
        // d/dx = (∂/∂ξ)·ξ,x + (∂/∂η)·η,x，ξ,x = y31/2A、η,x = y12/2A
        s.hx_x[i] = t0[i] * y31 * inv + t1[i] * y12 * inv;
        s.hx_y[i] = t0[i] * (-x31) * inv + t1[i] * (-x12) * inv;
        s.hy_x[i] = t2[i] * y31 * inv + t3[i] * y12 * inv;
        s.hy_y[i] = t2[i] * (-x31) * inv + t3[i] * (-x12) * inv;
    }
    s
}

/// 三角形平壳单元。
#[derive(Debug, Clone)]
pub struct Shell3 {
    pub id: u32,
    pub nodes: Vec<u32>,
    pub e: f64,
    pub nu: f64,
    /// 厚度
    pub thickness: f64,
    /// 材料密度（自重 / 集中质量用；0 = 不参与）
    pub density: f64,
    /// 钻孔自由度相对刚度（相对局部最大对角元）
    pub drilling_factor: f64,
    /// **刚度构成**（P4.2b 三角板/膜；缺省 [`Shell3Behavior::Shell`]）。
    ///
    /// 纯板/纯膜是 `Plate3` / `Membrane3` 的内层实现；完整三角壳不受影响。
    pub behavior: Shell3Behavior,
    /// **法向均布压力** `q3`（力/面积，正沿局部 `e3`）。仅纯板/完整壳有意义；
    /// 纯膜没有横向刚度，非零压力在装配前显式拒绝。
    pub pressure: Option<f64>,
    /// **局部面内均布牵引** `(q1, q2)`（力/面积，沿局部 `e1/e2`）。仅纯膜/完整壳
    /// 有意义；纯板没有膜刚度，非零牵引在装配前显式拒绝。
    pub membrane: Option<[f64; 2]>,
    /// **面内（膜）初始应变** `[εx0, εy0, γxy0]`（单元局部坐标，无量纲；
    /// `γxy0` 为工程剪应变）。
    ///
    /// `None`（缺省）或全零 —— 无初始应变，与引入本状态前**逐位一致**；
    /// `Some(ε0)` —— 等效节点荷载 `∫ Bmᵀ·Dm·ε0 dA`（CST 1 点积分，与温度/膜
    /// 荷载同一套局部→全局变换），膜应力恢复扣掉 `ε0`。与温度独立累加。
    ///
    /// 纯三角板（[`Shell3Behavior::Plate`]）没有膜自由度，不允许设置。
    pub initial_strain: Option<[f64; 3]>,
    /// **线膨胀系数** `α`（1/K）；`0`（缺省）= 不参与温度荷载。
    pub alpha: f64,
    /// 面内绕法向 `w` 右手旋转角 `local_angle`（弧度，对齐 SAP2000 `AREA LOCAL AXES`；缺省 `0`）。
    pub local_angle: f64,
    /// **均匀升温** `Δt`（沿板厚常数，K）；缺省 `0`。
    pub dt_uniform: f64,
    /// **温度梯度** `ΔT_g = T(+t/2) − T(−t/2)`（K）；缺省 `0`。
    pub dt_gradient: f64,
    /// 可选正交各向异性材料 `(Orthotropic2D, mat_angle_rad)`（主轴 1 相对局部 `e1` 逆时针转角，弧度）。
    pub ortho: Option<(Orthotropic2D, f64)>,
}

impl Shell3 {
    pub fn new(id: u32, nodes: [u32; 3], e: f64, nu: f64, thickness: f64) -> Self {
        Self {
            id,
            nodes: nodes.to_vec(),
            e,
            nu,
            thickness,
            density: 0.0,
            drilling_factor: 1e-4,
            behavior: Shell3Behavior::Shell,
            pressure: None,
            membrane: None,
            initial_strain: None,
            alpha: 0.0,
            local_angle: 0.0,
            dt_uniform: 0.0,
            dt_gradient: 0.0,
            ortho: None,
        }
    }

    /// 设置正交各向异性材料及主轴方向角 `mat_angle_rad`（主轴 1 相对单元局部 `e1` 逆时针转角，弧度）。
    pub fn with_orthotropic(mut self, ortho: Orthotropic2D, mat_angle_rad: f64) -> Self {
        self.ortho = Some((ortho, mat_angle_rad));
        self
    }

    /// 设置面内绕法向 `+w` 右手旋转角（弧度，对齐 SAP2000 `AREA LOCAL AXES`）。
    pub fn with_local_angle(mut self, angle: f64) -> Self {
        self.local_angle = angle;
        self
    }

    /// 设置**刚度构成**（完整三角壳 / 纯三角板 / 纯三角膜）。
    ///
    /// 缺省 [`Shell3Behavior::Shell`] 时 `local_stiffness` 的三项全部执行，与引入
    /// 本开关前**逐位一致**；`Plate` / `Membrane` 只把对应项跳过（精确 0）。
    pub fn with_behavior(mut self, behavior: Shell3Behavior) -> Self {
        self.behavior = behavior;
        self
    }

    /// 设置**法向均布压力** `q`（力/面积，正沿局部 `e3` = 节点 1→2→3 右手法向）。
    pub fn with_pressure(mut self, q: f64) -> Self {
        self.pressure = Some(q);
        self
    }

    /// 设置**局部面内均布牵引** `(q1, q2)`（N/m²，沿局部 `e1/e2` 正向为正）。
    pub fn with_membrane_load(mut self, q1: f64, q2: f64) -> Self {
        self.membrane = Some([q1, q2]);
        self
    }

    /// 设置/覆盖膜荷载（单元添加之后；wasm `setShellMembraneLoad`）。
    pub fn set_membrane_load(&mut self, q1: f64, q2: f64) {
        self.membrane = Some([q1, q2]);
    }

    /// 膜荷载是否生效（两个分量至少一个非零）。
    pub fn membrane_active(&self) -> bool {
        matches!(self.membrane, Some([q1, q2]) if q1 != 0.0 || q2 != 0.0)
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（单元局部坐标，无量纲）。
    ///
    /// 构造期写法；与 [`Element::set_initial_strain_2d`] 语义相同。非有限值在
    /// 装配/求解时显式报 `INVALID_MODEL`；纯板行为没有膜自由度，不允许设置。
    pub fn with_initial_strain_2d(mut self, ex: f64, ey: f64, gxy: f64) -> Self {
        self.initial_strain = Some([ex, ey, gxy]);
        self
    }

    /// 面内初始应变是否**生效**（三分量至少一个非零）；`false` 时分支被跳过。
    pub fn initial_strain_active(&self) -> bool {
        matches!(self.initial_strain, Some([ex, ey, gxy]) if ex != 0.0 || ey != 0.0 || gxy != 0.0)
    }

    /// 校验面内初始应变参数（有限值）。
    fn check_initial_strain(&self) -> Result<()> {
        if let Some([ex, ey, gxy]) = self.initial_strain {
            if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{} {} 的面内初始应变必须是有限值（无量纲）：ex = {ex}, ey = {ey}, gxy = {gxy}",
                    self.behavior.label(),
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// 设置**线膨胀系数** `α`（1/K）。
    pub fn with_thermal_expansion(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// 设置**温度荷载状态**：均匀升温 `dt_uniform` 与沿板厚梯度 `dt_gradient`。
    pub fn with_temperature(mut self, dt_uniform: f64, dt_gradient: f64) -> Self {
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        self
    }

    /// 有效热膨胀系数 `[alpha1, alpha2]`（正交各向异性优先用 `ortho.alpha1/2`，全 0 时回落到 `self.alpha`）。
    fn effective_alphas(&self) -> [f64; 2] {
        match self.ortho {
            Some((o, _)) if o.alpha1 != 0.0 || o.alpha2 != 0.0 => [o.alpha1, o.alpha2],
            _ => [self.alpha, self.alpha],
        }
    }

    /// 温度荷载是否**生效**（α 与温度都非零）；`false` 时热分支完全跳过。
    pub fn thermal_active(&self) -> bool {
        let [a1, a2] = self.effective_alphas();
        (a1 != 0.0 || a2 != 0.0) && (self.dt_uniform != 0.0 || self.dt_gradient != 0.0)
    }

    fn ortho_thermal_membrane_strain(&self) -> [f64; 3] {
        let [a1, a2] = self.effective_alphas();
        if (a1 == 0.0 && a2 == 0.0) || self.dt_uniform == 0.0 {
            return [0.0; 3];
        }
        match self.ortho {
            Some((_, angle)) => {
                rotate_strain_plane(&[a1 * self.dt_uniform, a2 * self.dt_uniform, 0.0], angle)
            }
            None => [a1 * self.dt_uniform, a2 * self.dt_uniform, 0.0],
        }
    }

    fn ortho_thermal_curvature(&self, t: f64) -> [f64; 3] {
        let [a1, a2] = self.effective_alphas();
        if (a1 == 0.0 && a2 == 0.0) || self.dt_gradient == 0.0 {
            return [0.0; 3];
        }
        match self.ortho {
            Some((_, angle)) => rotate_strain_plane(
                &[a1 * self.dt_gradient / t, a2 * self.dt_gradient / t, 0.0],
                angle,
            ),
            None => [a1 * self.dt_gradient / t, a2 * self.dt_gradient / t, 0.0],
        }
    }

    fn validate_material(&self) -> Result<()> {
        match self.ortho {
            None => {
                super::validate_positive(self.behavior.label(), self.id, "E", self.e)?;
                super::validate_poisson(self.behavior.label(), self.id, self.nu)?;
            }
            Some((o, angle)) => {
                if !angle.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.behavior.label(),
                        self.id
                    )));
                }
                o.validate()?;
            }
        }
        if !self.density.is_finite() || self.density < 0.0 {
            return Err(FemError::Invalid(format!(
                "{} {} 的密度 density 必须是有限非负数，实际 {}",
                self.behavior.label(),
                self.id,
                self.density
            )));
        }
        super::validate_positive(self.behavior.label(), self.id, "t", self.thickness)
    }

    pub fn with_density(mut self, density: f64) -> Self {
        self.density = density;
        self
    }

    /// 设置钻孔自由度的相对刚度（用于刚体运动测试：置 0 关闭人工项）。
    pub fn with_drilling_factor(mut self, f: f64) -> Self {
        self.drilling_factor = f;
        self
    }

    /// 局部坐标系：返回（原点, R 的 3 行 = 局部轴在全局中的方向）。
    ///
    /// `e1` 沿 1→2 边、`e3` 由 1→2→3 右手定则、`e2 = e3 × e1`。
    /// 退化（零面积）显式报 `shell3 {id} has zero area`。
    pub fn local_frame(&self, ctx: &ElemCtx) -> Result<([f64; 3], [[f64; 3]; 3])> {
        let p = ctx.coords;
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let d12 = sub(p[1], p[0]);
        let d13 = sub(p[2], p[0]);
        let l12 = norm(d12);
        let l13 = norm(d13);
        let n = cross(d12, d13);
        let two_a = norm(n);
        // 相对退化判据：2A（长度²）相对最长边平方（长度²）可忽略
        // ⇒ 三点共线 / 边长退化
        let scale2 = (l12 * l12).max(l13 * l13).max(1e-300);
        if l12 < 1e-300 || two_a <= 1e-14 * scale2 {
            return Err(FemError::DegenerateElement(format!(
                "{} {} has zero area",
                self.behavior.label(),
                self.id
            )));
        }
        let [e1, e2, e3] = sap_area_axes_with_normal(n, self.local_angle).ok_or_else(|| {
            FemError::DegenerateElement(format!(
                "{} {} has zero area",
                self.behavior.label(),
                self.id
            ))
        })?;
        Ok((p[0], [e1, e2, e3]))
    }

    /// 平面应力 D（3×3）。
    fn d_plane(&self) -> Result<[f64; 9]> {
        match self.ortho {
            None => {
                let c = self.e / (1.0 - self.nu * self.nu);
                let g = (1.0 - self.nu) / 2.0;
                Ok([c, c * self.nu, 0.0, c * self.nu, c, 0.0, 0.0, 0.0, c * g])
            }
            Some((o, angle)) => {
                if !angle.is_finite() {
                    return Err(FemError::Invalid(format!(
                        "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {angle}",
                        self.behavior.label(),
                        self.id
                    )));
                }
                o.d_plane_rotated(PlaneKind::Stress, angle)
            }
        }
    }

    /// 局部二维坐标（原点在节点 1）与旋转矩阵。
    fn local_xy(&self, ctx: &ElemCtx) -> Result<LocalXyFrame> {
        let (o, r) = self.local_frame(ctx)?;
        let mut lxy = [[0.0f64; 2]; 3];
        for i in 0..3 {
            let q = [
                ctx.coords[i][0] - o[0],
                ctx.coords[i][1] - o[1],
                ctx.coords[i][2] - o[2],
            ];
            lxy[i][0] = r[0][0] * q[0] + r[0][1] * q[1] + r[0][2] * q[2];
            lxy[i][1] = r[1][0] * q[0] + r[1][1] * q[1] + r[1][2] * q[2];
        }
        Ok((lxy, r))
    }

    /// 把全局位移向量变换到**局部分量**（诊断/结果恢复用）。
    ///
    /// `ElemCtx::u` 是全局位移；[`Self::membrane_stress`] / [`Self::bending_moment`]
    /// 的 B 矩阵按局部自由度定义，因此先做 `u_local = R·u_global`。
    fn local_u_vector(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let (_, r) = self.local_frame(ctx)?;
        let ug = ctx.local_u();
        let mut ul = vec![0.0f64; 18];
        for i in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    ul[6 * i + a] += r[a][b] * ug[6 * i + b];
                    ul[6 * i + 3 + a] += r[a][b] * ug[6 * i + 3 + b];
                }
            }
        }
        Ok(ul)
    }

    /// 单元面积（诊断用；退化返回 0）。
    pub fn area(&self, ctx: &ElemCtx) -> f64 {
        let p = ctx.coords;
        if p.len() < 3 {
            return 0.0;
        }
        let d12 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let d13 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let c = [
            d12[1] * d13[2] - d12[2] * d13[1],
            d12[2] * d13[0] - d12[0] * d13[2],
            d12[0] * d13[1] - d12[1] * d13[0],
        ];
        0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    }

    /// 单元体积（诊断用）= 面积 × 厚度。
    pub fn volume(&self, ctx: &ElemCtx) -> f64 {
        self.area(ctx) * self.thickness
    }

    /// **P4.2 面局部基**（纯三角板/纯三角膜）：行 = 单元局部轴在全局中的方向。
    ///
    /// 装配层用它为倾斜纯板/纯膜的结点**自动生成局部基**（并检测同一结点上
    /// 多个不同法向的面之间的冲突）。完整三角壳返回 `None`：壳有完整刚度，
    /// 不需要方向约束。
    ///
    /// **三角形恒为平面**（三点确定一个平面），因此没有四边形"翘曲面拒绝"的
    /// 对应情形；退化（三点共线）由 [`Self::local_frame`] 显式报
    /// `DEGENERATE_ELEMENT`（消息用行为名 `shell3/plate3/membrane3`）。
    pub fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        if !self.behavior.is_pure() {
            return Ok(None);
        }
        let (_, r) = self.local_frame(ctx)?;
        Ok(Some(r))
    }

    /// 是否为纯三角板/纯三角膜（非完整三角壳）。
    pub fn is_pure_behavior(&self) -> bool {
        self.behavior.is_pure()
    }

    /// **被抑制的自由度分量**（长度 0 = 完整三角壳）。
    ///
    /// 返回的分量按**结点局部基**解释（与 `shell4` 完全同一套规则，P4.2）：
    ///
    /// * 轴对齐平面：结点没有自动局部基（局部基 = 全局轴），返回**全局**分量号
    ///   —— 纯板取面内两个平动 `(0..3)\{axis}` + 绕法向转动 `3+axis`；纯膜取
    ///   法向平动 `axis` + 三个转动 `3,4,5`；
    /// * 倾斜平面：装配层为该结点自动生成局部基（法向 = 面法向），被抑制的是
    ///   **局部**分量 —— 纯板 `u,v,θz`（`0,1,5`）、纯膜 `w,θx,θy,θz`
    ///   （`2,3,4,5`）。面内 `e1/e2` 任意旋转不改变这两个集合。
    ///
    /// 供装配层的零刚度自动约束使用；完整三角壳返回空（不改变既有语义）。
    pub fn suppressed_global_comps(&self, ctx: &ElemCtx, _ndf: usize) -> Result<Vec<usize>> {
        if !self.behavior.is_pure() {
            return Ok(Vec::new());
        }
        let Some(r) = self.face_frame(ctx)? else {
            return Ok(Vec::new());
        };
        match axis_aligned_normal(r[2]) {
            // 轴对齐面：结点无自动局部基，返回全局分量号。
            Some(axis) => {
                let mut out: Vec<usize> = match self.behavior {
                    Shell3Behavior::Shell => unreachable!("is_pure 已排除完整壳"),
                    Shell3Behavior::Plate => (0..3).filter(|&k| k != axis).collect(),
                    Shell3Behavior::Membrane => vec![axis],
                };
                if self.behavior == Shell3Behavior::Plate {
                    out.push(3 + axis);
                } else {
                    out.extend_from_slice(&[3, 4, 5]);
                }
                out.sort_unstable();
                debug_assert_eq!(out.len(), self.behavior.suppressed_local().len());
                Ok(out)
            }
            // 倾斜面：分量号在**结点自动局部基**下解释。
            None => Ok(self.behavior.suppressed_local().to_vec()),
        }
    }

    /// 检核当前行为的**荷载能力**（在装配/求解前显式拒绝非法分量）。
    ///
    /// * 纯板只接受法向压力 `pressure`（局部 `q3`）；面内牵引无膜刚度 →
    ///   `INVALID_MODEL`；
    /// * 纯膜只接受面内牵引 `q1/q2`；法向压力无横向刚度 → `INVALID_MODEL`；
    /// * 完整三角壳接受法向压力 `q3` 与面内牵引 `q1/q2`（与 `shell4` 同口径）。
    fn check_load_support(&self) -> Result<()> {
        match self.behavior {
            Shell3Behavior::Shell => Ok(()),
            Shell3Behavior::Plate => {
                if self.membrane_active() {
                    Err(FemError::Invalid(format!(
                        "plate3 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引\
                         没有传力路径。纯板只接受法向压力 q3（pressure）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
            Shell3Behavior::Membrane => {
                if matches!(self.pressure, Some(q) if q != 0.0) {
                    Err(FemError::Invalid(format!(
                        "membrane3 {} 不支持法向压力 q3：纯膜没有弯曲/横向刚度，\
                         法向压力没有传力路径。纯膜只接受面内牵引 q1/q2",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// 检核**温度分量**能力（与 P4.1/P4.2 裁决 5 同口径）：
    ///
    /// * 纯板只接受沿板厚的梯度 `ΔT_g`；非零均匀升温显式拒绝；
    /// * 纯膜只接受均匀升温 `Δt`；非零梯度显式拒绝；
    /// * 完整三角壳接受均匀升温与温度梯度（与 `shell4` 同口径）。
    ///
    /// 按**分量是否非零**判断，与 `α` 是否为零无关。
    fn check_temperature_components(&self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的温度参数必须是有限值，实际 Δt = {dt_uniform}, ΔT_g = {dt_gradient}",
                self.behavior.label(),
                self.id
            )));
        }
        match self.behavior {
            Shell3Behavior::Shell => Ok(()),
            Shell3Behavior::Plate => {
                if dt_uniform != 0.0 {
                    Err(FemError::Invalid(format!(
                        "plate3 {} 只接受温度梯度 ΔT_g，不接受均匀升温 Δt = {dt_uniform:.6e} K：\
                         纯板没有膜刚度，均匀升温不产生应力（接受但无效果会误导）。\
                         纯板温度请只给 ΔT_g（沿板厚梯度）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
            Shell3Behavior::Membrane => {
                if dt_gradient != 0.0 {
                    Err(FemError::Invalid(format!(
                        "membrane3 {} 只接受均匀升温 Δt，不接受温度梯度 ΔT_g = {dt_gradient:.6e} K：\
                         纯膜没有弯曲刚度，温度梯度不产生热弯矩。\
                         纯膜温度请只给 Δt（沿板厚均匀）",
                        self.id
                    )))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// 校验膜荷载参数（有限值）。
    fn check_membrane(&self) -> Result<()> {
        if let Some([q1, q2]) = self.membrane {
            if !q1.is_finite() || !q2.is_finite() {
                return Err(FemError::Invalid(format!(
                    "{} {} 的面内牵引必须是有限值（N/m²）：q1 = {}, q2 = {}",
                    self.behavior.label(),
                    self.id,
                    q1,
                    q2
                )));
            }
        }
        Ok(())
    }

    /// 校验温度参数（有限值）。
    fn check_thermal(&self) -> Result<()> {
        let [a1, a2] = self.effective_alphas();
        if !a1.is_finite()
            || !a2.is_finite()
            || !self.alpha.is_finite()
            || !self.dt_uniform.is_finite()
            || !self.dt_gradient.is_finite()
        {
            return Err(FemError::Invalid(format!(
                "{} {} 的温度参数必须是有限值：alpha = {}, alpha1 = {}, alpha2 = {}, dt_uniform = {}, dt_gradient = {}",
                self.behavior.label(),
                self.id,
                self.alpha,
                a1,
                a2,
                self.dt_uniform,
                self.dt_gradient
            )));
        }
        Ok(())
    }

    /// **法向均布压力的一致等效节点荷载**（全局分量，长度 18）。
    ///
    /// 平面三角形上法向压力 `q` 沿常法向 `e3`、面积 `A`：
    ///
    /// ```text
    ///   f_i = ∫ N_i·q·e3 dA = (A/3)·q·e3        （Σ_i N_i = 1，∫N_i dA = A/3）
    /// ```
    ///
    /// 只作用在局部横向平动 `w`（`6i+2`），转动分量为 0。`pressure == None`
    /// 或 `0` 时**直接返回全零、不执行任何浮点运算**。
    fn pressure_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        let q = match self.pressure {
            Some(q) if q != 0.0 => q,
            _ => return Ok(f),
        };
        let (_, r) = self.local_frame(ctx)?;
        let area = self.area(ctx);
        let fw = q * area / 3.0;
        let mut fl = [0.0f64; 18];
        for i in 0..3 {
            fl[6 * i + 2] = fw;
        }
        for i in 0..3 {
            for a in 0..3 {
                let mut s = 0.0f64;
                for b in 0..3 {
                    s += r[b][a] * fl[6 * i + b];
                }
                f[6 * i + a] = s;
            }
        }
        Ok(f)
    }

    /// **面内（膜）均布牵引的一致等效节点荷载**（全局分量，长度 18）。
    ///
    /// 平面三角形上新 `f_i = ∫ N_i·(q1 e1 + q2 e2) dA = (A/3)(q1 e1 + q2 e2)`；
    /// 只作用在局部面内平动 `u,v`（`6i`、`6i+1`）。`membrane == None` 或
    /// `(0,0)` 时**直接返回全零、不执行任何浮点运算**。
    fn membrane_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        let (q1, q2) = match self.membrane {
            Some([q1, q2]) if q1 != 0.0 || q2 != 0.0 => (q1, q2),
            _ => return Ok(f),
        };
        self.check_membrane()?;
        let (_, r) = self.local_frame(ctx)?;
        let area = self.area(ctx);
        let mut fl = [0.0f64; 18];
        for i in 0..3 {
            fl[6 * i] = q1 * area / 3.0;
            fl[6 * i + 1] = q2 * area / 3.0;
        }
        for i in 0..3 {
            for a in 0..3 {
                let mut s = 0.0f64;
                for b in 0..3 {
                    s += r[b][a] * fl[6 * i + b];
                }
                f[6 * i + a] = s;
            }
        }
        Ok(f)
    }

    /// **温度荷载的一致等效节点荷载**（全局分量，长度 18）。
    ///
    /// * 纯膜（均匀升温）：`f += t·A·Bmᵀ·σ0`，`σ0 = D_plane·(α·Δt·[1,1,0])`；
    /// * 纯板（板厚梯度）：3 点积分的 DKT 弯曲块，`f += Σ_qp Bbᵀ·M0·(A/3)`，
    ///   `M0 = Db·(α·ΔT_g/t·[1,1,0])`。
    ///
    /// 与 [`Self::local_stiffness`] 用同一套 `Bm/Bb` 定义。未生效时返回全零，
    /// 且**不执行任何浮点运算**。
    fn thermal_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        if !self.thermal_active() {
            return Ok(f);
        }
        self.check_thermal()?;
        let (lxy, r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        let mut sig0 = [0.0f64; 3];
        let mut m0 = [0.0f64; 3];
        let (has_e0, has_k0) = if self.ortho.is_some() {
            let e0 = self.ortho_thermal_membrane_strain();
            let k0 = self.ortho_thermal_curvature(t);
            for rr in 0..3 {
                sig0[rr] = dp[rr * 3] * e0[0] + dp[rr * 3 + 1] * e0[1] + dp[rr * 3 + 2] * e0[2];
                m0[rr] = db[rr * 3] * k0[0] + db[rr * 3 + 1] * k0[1] + db[rr * 3 + 2] * k0[2];
            }
            (
                e0[0] != 0.0 || e0[1] != 0.0 || e0[2] != 0.0,
                k0[0] != 0.0 || k0[1] != 0.0 || k0[2] != 0.0,
            )
        } else {
            let e0 = self.alpha * self.dt_uniform;
            let k0 = self.alpha * self.dt_gradient / t;
            // σ0 = D_plane·[e0,e0,0]、M0 = Db·[k0,k0,0]
            for rr in 0..3 {
                sig0[rr] = dp[rr * 3] * e0 + dp[rr * 3 + 1] * e0;
                m0[rr] = db[rr * 3] * k0 + db[rr * 3 + 1] * k0;
            }
            (e0 != 0.0, k0 != 0.0)
        };
        let n = 18usize;
        let mut fl = vec![0.0f64; n];
        // 膜（纯膜均匀升温）：CST 常应变 B
        if self.behavior.has_membrane() && has_e0 {
            let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
            let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
            let inv2a = 1.0 / (2.0 * area);
            let mut bm = vec![0.0f64; 3 * n];
            for i in 0..3 {
                let dnx = b[i] * inv2a;
                let dny = c[i] * inv2a;
                bm[6 * i] = dnx;
                bm[n + 6 * i + 1] = dny;
                bm[2 * n + 6 * i] = dny;
                bm[2 * n + 6 * i + 1] = dnx;
            }
            for a in 0..n {
                let mut sm = 0.0f64;
                for rr in 0..3 {
                    sm += bm[rr * n + a] * sig0[rr];
                }
                fl[a] += t * sm * area;
            }
        }
        // 弯曲（纯板温度梯度）：DKT 3 点积分
        if self.behavior.has_bending() && has_k0 {
            for (qp, wgt) in QP.iter().zip(QW.iter()) {
                let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
                let w = wgt * area;
                for i in 0..3 {
                    let cc = 6 * i;
                    for j in 0..3 {
                        let dof = cc + 2 + j;
                        let idx = 3 * i + j;
                        let sb = sh.hx_x[idx] * m0[0]
                            + sh.hy_y[idx] * m0[1]
                            + (sh.hx_y[idx] + sh.hy_x[idx]) * m0[2];
                        fl[dof] += sb * w;
                    }
                }
            }
        }
        // 局部 → 全局：f_global = Tᵀ·f_local
        for i in 0..3 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                for a in 0..3 {
                    let mut s = 0.0f64;
                    for b in 0..3 {
                        s += r[b][a] * fl[off + b];
                    }
                    f[off + a] = s;
                }
            }
        }
        Ok(f)
    }

    /// **面内（膜）初始应变的一致等效节点荷载**（全局分量，长度 18）。
    ///
    /// CST 常应变，1 点积分：`f = t·A·Bmᵀ·σ0`，`σ0 = D_plane·ε0`。与
    /// [`Self::thermal_load_global`] 的膜分支用同一套 `Bm / 面积 / 局部→全局`
    /// 变换。未生效（或无膜刚度）时返回全零且**不执行任何浮点运算**。
    fn initial_strain_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        let eps0 = match self.initial_strain {
            Some(e)
                if self.behavior.has_membrane() && (e[0] != 0.0 || e[1] != 0.0 || e[2] != 0.0) =>
            {
                e
            }
            _ => return Ok(f),
        };
        self.check_initial_strain()?;
        let (lxy, r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        // σ0 = D_plane·ε0
        let mut sig0 = [0.0f64; 3];
        for rr in 0..3 {
            sig0[rr] = dp[rr * 3] * eps0[0] + dp[rr * 3 + 1] * eps0[1] + dp[rr * 3 + 2] * eps0[2];
        }
        let n = 18usize;
        let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
        let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
        let inv2a = 1.0 / (2.0 * area);
        let mut bm = vec![0.0f64; 3 * n];
        for i in 0..3 {
            let dnx = b[i] * inv2a;
            let dny = c[i] * inv2a;
            bm[6 * i] = dnx;
            bm[n + 6 * i + 1] = dny;
            bm[2 * n + 6 * i] = dny;
            bm[2 * n + 6 * i + 1] = dnx;
        }
        let mut fl = vec![0.0f64; n];
        for a in 0..n {
            let mut sm = 0.0f64;
            for rr in 0..3 {
                sm += bm[rr * n + a] * sig0[rr];
            }
            fl[a] += t * sm * area;
        }
        // 局部 → 全局：f_global = Tᵀ·f_local（与温度荷载同一套变换）
        for i in 0..3 {
            for blk in 0..2 {
                let off = 6 * i + 3 * blk;
                for a in 0..3 {
                    let mut s = 0.0f64;
                    for b in 0..3 {
                        s += r[b][a] * fl[off + b];
                    }
                    f[off + a] = s;
                }
            }
        }
        Ok(f)
    }

    /// **面荷载 + 膜荷载 + 温度 + 面内初始应变**的总等效节点荷载（全局分量，长度 18）。
    ///
    /// 四项相互独立、线性相加；未生效的项**逐项跳过**（不执行额外浮点运算）。
    /// 温度与初始应变**独立累加**，不互相覆盖（`ε0` 不经材料线膨胀系数）。
    fn equivalent_load_global(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.check_load_support()?;
        self.check_temperature_components(self.dt_uniform, self.dt_gradient)?;
        self.check_initial_strain_support()?;
        let mut f = self.pressure_load_global(ctx)?;
        if self.membrane_active() {
            let m = self.membrane_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(m.iter()) {
                *a += b;
            }
        }
        if self.initial_strain_active() && self.behavior.has_membrane() {
            let s = self.initial_strain_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(s.iter()) {
                *a += b;
            }
        }
        if self.thermal_active() {
            let th = self.thermal_load_global(ctx)?;
            for (a, b) in f.iter_mut().zip(th.iter()) {
                *a += b;
            }
        }
        Ok(f)
    }

    /// 检核**面内初始应变**能力：纯板没有膜自由度，显式拒绝（不静默忽略）。
    ///
    /// 正常路径下 `Element::set_initial_strain_2d` 已在入口拒绝纯板；这里是
    /// 防御性检查，覆盖"用 builder 直接构造出非法组合"的路径。
    fn check_initial_strain_support(&self) -> Result<()> {
        if self.initial_strain_active() && !self.behavior.has_membrane() {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
                 面内初应变没有传力路径。面内初应变请用 shell3 / membrane3 / \
                 shell4 / membrane4；纯板只接受温度梯度 ΔT_g",
                self.behavior.label(),
                self.id
            )));
        }
        Ok(())
    }

    /// 是否有任何面荷载/温度/初应变荷载**生效**（`false` 时 `tangent` 不做任何
    /// 荷载扣减）。
    fn loads_active(&self) -> bool {
        matches!(self.pressure, Some(q) if q != 0.0)
            || self.membrane_active()
            || self.thermal_active()
            || self.initial_strain_active()
    }

    /// 局部弯曲刚度 `Db = D_plane·t³/12`（3×3，行主序；正交各向异性保留全 `D16/D26` 耦合项）。
    fn d_bend(&self) -> Result<[f64; 9]> {
        let dp = self.d_plane()?;
        let f3 = self.thickness * self.thickness * self.thickness / 12.0;
        if self.ortho.is_some() {
            Ok([
                dp[0] * f3,
                dp[1] * f3,
                dp[2] * f3,
                dp[3] * f3,
                dp[4] * f3,
                dp[5] * f3,
                dp[6] * f3,
                dp[7] * f3,
                dp[8] * f3,
            ])
        } else {
            Ok([
                dp[0] * f3,
                dp[1] * f3,
                0.0,
                dp[3] * f3,
                dp[4] * f3,
                0.0,
                0.0,
                0.0,
                dp[8] * f3,
            ])
        }
    }

    /// 局部刚度（18×18）。
    fn local_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate_material()?;
        let (lxy, _) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let n = 18usize;
        let mut k = vec![0.0f64; n * n];

        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));

        // ---- 膜：CST 常应变，1 点积分（K = t·A·BᵀDB）
        //
        // P4.2b：被抑制项**不参与积分**（精确 0，不是乘小系数）。`Shell` 行为
        // 三项都执行，顺序与引入行为开关前逐位一致。
        if self.behavior.has_membrane() {
            let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
            let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
            let inv2a = 1.0 / (2.0 * area);
            let mut bm = vec![0.0f64; 3 * n];
            for i in 0..3 {
                let dnx = b[i] * inv2a;
                let dny = c[i] * inv2a;
                bm[6 * i] = dnx; // row 0
                bm[n + 6 * i + 1] = dny;
                bm[2 * n + 6 * i] = dny;
                bm[2 * n + 6 * i + 1] = dnx;
            }
            for a in 0..n {
                for cc in 0..n {
                    let mut s = 0.0f64;
                    for rr in 0..3 {
                        for ss in 0..3 {
                            s += bm[rr * n + a] * dp[rr * 3 + ss] * bm[ss * n + cc];
                        }
                    }
                    k[a * n + cc] += s * t * area;
                }
            }
        }

        // ---- 弯曲：DKT，3 点积分
        if self.behavior.has_bending() {
            for (qp, wgt) in QP.iter().zip(QW.iter()) {
                let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
                // χx = Hx,x ；χy = Hy,y ；χxy = Hx,y + Hy,x
                let mut bb = vec![0.0f64; 3 * n];
                for i in 0..3 {
                    let cc = 6 * i;
                    for j in 0..3 {
                        let dof = cc + 2 + j; // 局部 w,θx,θy = 6i+2..6i+4
                        let idx = 3 * i + j;
                        bb[dof] = sh.hx_x[idx]; // row 0
                        bb[n + dof] = sh.hy_y[idx];
                        bb[2 * n + dof] = sh.hx_y[idx] + sh.hy_x[idx];
                    }
                }
                let w = wgt * area;
                for a in 0..n {
                    for cc in 0..n {
                        let mut s = 0.0f64;
                        for rr in 0..3 {
                            for ss in 0..3 {
                                s += bb[rr * n + a] * db[rr * 3 + ss] * bb[ss * n + cc];
                            }
                        }
                        k[a * n + cc] += s * w;
                    }
                }
            }
        }

        // ---- 钻孔刚度（θz 无物理刚度，人工小量避免奇异）
        //
        // 只对完整壳加：纯板/纯膜里 θz 的物理刚度**精确为 0**，由装配层的
        // 零刚度自动约束处理；加人工小量会把零刚度自由度伪装成有刚度。
        if self.behavior.has_drilling() {
            let mut scale = 0.0f64;
            for i in 0..n {
                scale = scale.max(k[i * n + i].abs());
            }
            let kd = scale * self.drilling_factor;
            for i in 0..3 {
                k[(6 * i + 5) * n + 6 * i + 5] += kd;
            }
        }
        // 对称化
        for a in 0..n {
            for bb in (a + 1)..n {
                let v = 0.5 * (k[a * n + bb] + k[bb * n + a]);
                k[a * n + bb] = v;
                k[bb * n + a] = v;
            }
        }
        Ok(k)
    }

    /// **膜应力**（局部板坐标，`[σxx, σyy, σxy]`）。
    ///
    /// CST 是常应变单元，只有 1 个采样点。
    /// 由中面总应变扣除自由热应变与面内初始应变，得到机械膜应变。
    fn mechanical_membrane_strain(&self, eps: [f64; 3]) -> [f64; 3] {
        // 纯膜均匀升温：机械应变 = 总应变 − 自由热应变 − 面内初始应变
        // （梯度不影响中面膜应力）。`α == 0` 且无初应变时完全走原路径（逐位不变）。
        let e0_vec = if self.ortho.is_some() {
            self.ortho_thermal_membrane_strain()
        } else if self.alpha != 0.0 {
            let e = self.alpha * self.dt_uniform;
            [e, e, 0.0]
        } else {
            [0.0; 3]
        };
        let eps0 = match self.initial_strain {
            Some(e) if self.behavior.has_membrane() => e,
            _ => [0.0f64; 3],
        };
        if eps0[0] != 0.0 || eps0[1] != 0.0 || eps0[2] != 0.0 {
            [
                eps[0] - e0_vec[0] - eps0[0],
                eps[1] - e0_vec[1] - eps0[1],
                eps[2] - e0_vec[2] - eps0[2],
            ]
        } else if e0_vec[0] != 0.0 || e0_vec[1] != 0.0 || e0_vec[2] != 0.0 {
            [eps[0] - e0_vec[0], eps[1] - e0_vec[1], eps[2] - e0_vec[2]]
        } else {
            eps
        }
    }

    pub fn membrane_stress(&self, ctx: &ElemCtx) -> Result<Vec<[f64; 3]>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let dp = self.d_plane()?;
        let u = self.local_u_vector(ctx)?;
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
        let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
        let inv2a = 1.0 / (2.0 * area);
        let mut eps = [0.0f64; 3];
        for i in 0..3 {
            let dnx = b[i] * inv2a;
            let dny = c[i] * inv2a;
            eps[0] += dnx * u[6 * i];
            eps[1] += dny * u[6 * i + 1];
            eps[2] += dny * u[6 * i] + dnx * u[6 * i + 1];
        }
        let mut sig = [0.0f64; 3];
        let em = self.mechanical_membrane_strain(eps);
        for rr in 0..3 {
            for cc in 0..3 {
                sig[rr] += dp[rr * 3 + cc] * em[cc];
            }
        }
        Ok(vec![sig])
    }

    /// **弯矩** `M = Db·κ`（局部板坐标，`[Mxx, Myy, Mxy]`，3 个积分点）。
    ///
    /// 曲率与 `Shell4` 同号：`κ = [∂θy/∂x, −∂θx/∂y, ∂θy/∂y − ∂θx/∂x]`，
    /// `+Mxx` 对应 `+κx`（`−w,xx`）。
    pub fn bending_moment(&self, ctx: &ElemCtx) -> Result<Vec<[f64; 3]>> {
        let (lxy, _) = self.local_xy(ctx)?;
        let db = self.d_bend()?;
        let u = self.local_u_vector(ctx)?;
        let k0_vec = if self.ortho.is_some() {
            self.ortho_thermal_curvature(self.thickness)
        } else if self.alpha != 0.0 {
            let k0 = self.alpha * self.dt_gradient / self.thickness;
            [k0, k0, 0.0]
        } else {
            [0.0; 3]
        };
        let has_k0 = k0_vec[0] != 0.0 || k0_vec[1] != 0.0 || k0_vec[2] != 0.0;
        let mut out = Vec::with_capacity(3);
        for qp in QP.iter() {
            let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
            let mut kappa = [0.0f64; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let idx = 3 * i + j;
                    let du = u[6 * i + 2 + j];
                    kappa[0] += sh.hx_x[idx] * du;
                    kappa[1] += sh.hy_y[idx] * du;
                    kappa[2] += (sh.hx_y[idx] + sh.hy_x[idx]) * du;
                }
            }
            // 纯板温度梯度：机械曲率 = 总曲率 − 自由热曲率
            // （`α == 0` 时完全走原路径，逐位不变）。
            let km = if has_k0 {
                [
                    kappa[0] - k0_vec[0],
                    kappa[1] - k0_vec[1],
                    kappa[2] - k0_vec[2],
                ]
            } else {
                kappa
            };
            let mut m = [0.0f64; 3];
            for rr in 0..3 {
                for cc in 0..3 {
                    m[rr] += db[rr * 3 + cc] * km[cc];
                }
            }
            out.push(m);
        }
        Ok(out)
    }

    /// 本单元对应的结果类型标签（行为决定完整壳 / 纯板 / 纯膜）。
    fn shell_kind(&self) -> ShellElementKind {
        match self.behavior {
            Shell3Behavior::Shell => ShellElementKind::Shell3,
            Shell3Behavior::Plate => ShellElementKind::Plate3,
            Shell3Behavior::Membrane => ShellElementKind::Membrane3,
        }
    }

    /// **由局部自由度位移恢复面内应力**（供线性三角壳与共旋三角壳共用）。
    ///
    /// `ul` 是局部系下的位移（`[u,v,w,θx,θy,θz]` × 3 节点）；`local_axes` 是
    /// 结果应报告的局部轴。`ctx` 只需给出局部参考几何。
    pub(crate) fn shell_stress_from_local_u(
        &self,
        ctx: &ElemCtx,
        ul: &[f64],
        kind: ShellElementKind,
        local_axes: [[f64; 3]; 3],
    ) -> Result<ShellElementStress> {
        self.validate_material()?;
        validate_shell_thickness(self.id, kind, self.thickness)?;
        if ul.len() != 18 {
            return Err(FemError::Dimension(format!(
                "shell3 {} 的局部自由度数 {} 与 18 不符",
                self.id,
                ul.len()
            )));
        }
        let (lxy, _r) = self.local_xy(ctx)?;
        let t = self.thickness;
        let dp = self.d_plane()?;
        let db = self.d_bend()?;
        let has_membrane = self.behavior.has_membrane();
        let has_bending = self.behavior.has_bending();

        // CST 膜应变（与 membrane_stress 完全同一套公式）。
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        if !area.is_finite() || area == 0.0 {
            return Err(FemError::DegenerateElement(format!(
                "shell3 {} has zero area",
                self.id
            )));
        }
        let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
        let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
        let inv2a = 1.0 / (2.0 * area);
        let membrane = if has_membrane {
            let mut eps = [0.0f64; 3];
            for i in 0..3 {
                let dnx = b[i] * inv2a;
                let dny = c[i] * inv2a;
                eps[0] += dnx * ul[6 * i];
                eps[1] += dny * ul[6 * i + 1];
                eps[2] += dny * ul[6 * i] + dnx * ul[6 * i + 1];
            }
            let em = self.mechanical_membrane_strain(eps);
            let mut sig = [0.0f64; 3];
            for rr in 0..3 {
                for cc in 0..3 {
                    sig[rr] += dp[rr * 3 + cc] * em[cc];
                }
            }
            Some(sig)
        } else {
            None
        };

        let k0_vec = if self.ortho.is_some() {
            self.ortho_thermal_curvature(t)
        } else if self.alpha != 0.0 {
            let k0 = self.alpha * self.dt_gradient / t;
            [k0, k0, 0.0]
        } else {
            [0.0; 3]
        };
        let has_k0 = k0_vec[0] != 0.0 || k0_vec[1] != 0.0 || k0_vec[2] != 0.0;

        let moments_at = |l: [f64; 3]| -> Option<[f64; 3]> {
            if !has_bending {
                return None;
            }
            let sh = batoz_shapes(&lxy, l);
            let mut kappa = [0.0f64; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let idx = 3 * i + j;
                    let du = ul[6 * i + 2 + j];
                    kappa[0] += sh.hx_x[idx] * du;
                    kappa[1] += sh.hy_y[idx] * du;
                    kappa[2] += (sh.hx_y[idx] + sh.hy_x[idx]) * du;
                }
            }
            let km = if has_k0 {
                [
                    kappa[0] - k0_vec[0],
                    kappa[1] - k0_vec[1],
                    kappa[2] - k0_vec[2],
                ]
            } else {
                kappa
            };
            let mut m = [0.0f64; 3];
            for rr in 0..3 {
                for cc in 0..3 {
                    m[rr] += db[rr * 3 + cc] * km[cc];
                }
            }
            Some(m)
        };

        let point_at = |l: [f64; 3]| -> Result<ShellStressPoint> {
            Ok(assemble_shell_point(l[0], l[1], t, membrane, moments_at(l)))
        };

        let mut points = Vec::new();
        if has_bending {
            for qp in QP.iter() {
                points.push(point_at(*qp)?);
            }
        } else {
            // CST 常应变：只有重心 1 个采样点。
            points.push(point_at([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])?);
        }
        let centroid = point_at([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])?;
        Ok(ShellElementStress {
            element: self.id,
            kind,
            thickness: t,
            local_axes,
            has_membrane,
            has_bending,
            points,
            centroid,
        })
    }
}

impl Element for Shell3 {
    fn stiffness_signature(&self) -> u64 {
        let h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .f64(self.e)
            .f64(self.nu)
            .f64(self.thickness)
            .u64(match self.behavior {
                Shell3Behavior::Shell => 0,
                Shell3Behavior::Plate => 1,
                Shell3Behavior::Membrane => 2,
            })
            .f64(self.drilling_factor)
            .f64(self.local_angle);
        crate::element::signature::ortho2d(h, self.ortho).finish()
    }
    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5]
    }

    /// 纯三角板/纯三角膜参与 P4.2 的自动结点局部基与零刚度自动约束；
    /// 完整三角壳返回 `false`（既有行为逐位不变）。
    fn is_plate_or_membrane(&self) -> bool {
        self.behavior.is_pure()
    }

    fn face_frame(&self, ctx: &ElemCtx) -> Result<Option<[[f64; 3]; 3]>> {
        self.face_frame(ctx)
    }

    fn suppressed_global_comps(&self, ctx: &ElemCtx, ndf: usize) -> Result<Vec<usize>> {
        self.suppressed_global_comps(ctx, ndf)
    }

    /// 纯三角板/纯三角膜在**加入模型时**早失败：`ndf` 必须是 6。
    ///
    /// 三角形恒为平面，因此没有四边形"翘曲面拒绝"的对应检查；退化几何
    /// （零面积）由 `local_frame` 显式拒绝。完整三角壳不做任何检查。
    fn validate_model(&self, model: &crate::model::Model) -> Result<()> {
        self.validate_material()?;
        if !self.behavior.is_pure() {
            return Ok(());
        }
        if model.ndf != 6 {
            return Err(FemError::Invalid(format!(
                "{} {} 需要 ndf = 6（每节点 u,v,w,θx,θy,θz），当前模型 ndf = {}",
                self.behavior.label(),
                self.id,
                model.ndf
            )));
        }
        let mut coords = Vec::with_capacity(3);
        for id in &self.nodes {
            let pos = model.node_pos(*id)?;
            coords.push(model.node(pos).xyz);
        }
        let u = vec![0.0f64; 18];
        let dofs: Vec<usize> = (0..18).collect();
        let ctx = ElemCtx {
            coords: &coords,
            u: &u,
            dof_index: &dofs,
        };
        self.face_frame(&ctx)?;
        self.check_load_support()?;
        self.check_temperature_components(self.dt_uniform, self.dt_gradient)?;
        self.check_initial_strain_support()?;
        Ok(())
    }

    fn recover_shell_stress(&self, ctx: &ElemCtx) -> Result<Option<ShellElementStress>> {
        let (_, r) = self.local_xy(ctx)?;
        let ul = self.local_u_vector(ctx)?;
        Ok(Some(self.shell_stress_from_local_u(
            ctx,
            &ul,
            self.shell_kind(),
            r,
        )?))
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        let kl = self.local_stiffness(ctx)?;
        let (_, r) = self.local_frame(ctx)?;
        let n = 18usize;
        // T：局部 = T·全局（每节点两个 3×3 的 R 块）
        let mut tmat = vec![0.0f64; n * n];
        for i in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * n + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * n + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        // K_global = Tᵀ K_local T
        let mut tmp = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmat[c * n + a] * kl[c * n + b];
                }
                tmp[a * n + b] = s;
            }
        }
        let mut kg = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for c in 0..n {
                    s += tmp[a * n + c] * tmat[c * n + b];
                }
                kg[a * n + b] = s;
            }
        }
        let u = ctx.local_u();
        // 面荷载/膜荷载/温度是**单元属性**（不是节点集中力）：装配时它们的等效
        // 节点荷载进入 RHS，因此内力必须扣掉同一份 `f_equiv`（与 shell4 同口径）。
        // 无荷载时保持原路径 `f = K·u`，与引入荷载前逐位一致。
        let loads = if self.loads_active() {
            Some(self.equivalent_load_global(ctx)?)
        } else {
            None
        };
        let mut f = vec![0.0f64; n];
        for a in 0..n {
            let mut s = 0.0;
            for b in 0..n {
                s += kg[a * n + b] * u[b];
            }
            f[a] = match &loads {
                Some(fe) => s - fe[a],
                None => s,
            };
        }
        Ok((kg, f))
    }

    fn equivalent_nodal_loads(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.equivalent_load_global(ctx)
    }

    fn set_membrane_load(&mut self, q1: f64, q2: f64) -> Result<()> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的面内牵引必须是有限值（N/m²）：q1 = {q1}, q2 = {q2}",
                self.behavior.label(),
                self.id
            )));
        }
        // 按行为拒绝非法分量（纯板无膜刚度）。
        match self.behavior {
            Shell3Behavior::Shell | Shell3Behavior::Membrane => {
                self.membrane = Some([q1, q2]);
                Ok(())
            }
            Shell3Behavior::Plate => Err(FemError::Invalid(format!(
                "plate3 {} 不支持面内牵引 q1/q2：纯板没有膜刚度，面内牵引没有传力路径。\
                 纯板只接受法向压力 q3（pressure）",
                self.id
            ))),
        }
    }

    fn set_thermal_expansion(&mut self, alpha: f64) -> Result<()> {
        if !alpha.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的线膨胀系数 α 必须是有限值：{alpha}",
                self.behavior.label(),
                self.id
            )));
        }
        self.alpha = alpha;
        Ok(())
    }

    fn set_temperature(&mut self, dt_uniform: f64, dt_gradient: f64) -> Result<()> {
        self.check_temperature_components(dt_uniform, dt_gradient)?;
        self.dt_uniform = dt_uniform;
        self.dt_gradient = dt_gradient;
        Ok(())
    }

    /// 设置/覆盖**法向均布压力** `q`（力/面积，正沿局部 `e3`）。
    ///
    /// 与构造 builder [`Shell3::with_pressure`] 逐位一致（都是 `Some(q)`）；
    /// `q` 必须有限，否则 `INVALID_MODEL` 且不改状态。纯膜行为
    /// （[`Shell3Behavior::Membrane`]）没有横向刚度，法向压力没有传力路径，
    /// 显式拒绝。
    fn set_pressure(&mut self, q: f64) -> Result<()> {
        if !q.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的法向压力必须是有限值（N/m²），实际 {q}",
                self.behavior.label(),
                self.id
            )));
        }
        if self.behavior == Shell3Behavior::Membrane {
            return Err(FemError::Invalid(format!(
                "{} {} 不支持法向压力 q3：纯膜没有弯曲/横向刚度，法向压力没有\
                 传力路径。纯膜只接受面内牵引 q1/q2（setShellMembraneLoad）",
                self.behavior.label(),
                self.id
            )));
        }
        self.pressure = Some(q);
        Ok(())
    }

    /// 清除三角壳/板/膜的全部荷载状态（压力、膜荷载、面内初应变、温度）。
    fn clear_loads(&mut self) -> Result<()> {
        self.pressure = None;
        self.membrane = None;
        self.initial_strain = None;
        self.dt_uniform = 0.0;
        self.dt_gradient = 0.0;
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    /// 设置**面内（膜）初始应变** `(εx0, εy0, γxy0)`（局部坐标，无量纲）。
    ///
    /// 非有限值 → `INVALID_MODEL`；纯板行为（`Plate`）没有膜自由度 → 显式
    /// `INVALID_MODEL`（消息点名 plate3）。完整三角壳 / 纯三角膜接受；
    /// 重复调用**覆盖**。
    fn set_initial_strain_2d(&mut self, ex: f64, ey: f64, gxy: f64) -> Result<()> {
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的面内初始应变必须是有限值（无量纲）：ex = {ex}, ey = {ey}, gxy = {gxy}",
                self.behavior.label(),
                self.id
            )));
        }
        if self.behavior == Shell3Behavior::Plate {
            return Err(FemError::Invalid(format!(
                "plate3 {} 不支持面内初始应变 ε0：纯板没有膜自由度（u/v 刚度精确为 0），\
                 面内初应变没有传力路径。面内初应变请用 shell3 / membrane3 / \
                 shell4 / membrane4；纯板只接受温度梯度 ΔT_g",
                self.id
            )));
        }
        self.initial_strain = Some([ex, ey, gxy]);
        Ok(())
    }

    /// 线性完整三角壳支持施工阶段：按出生构形 `u_act` 扣除安装位移，出生瞬间
    /// 精确零内力；纯板 / 纯膜仍不支持阶段化。
    fn staged_supported(&self) -> bool {
        self.behavior == Shell3Behavior::Shell
    }

    fn staged_is_nonlinear(&self) -> bool {
        false
    }

    /// **几何（初应力）刚度** `K_g`（18×18，全局分量），完整三角壳支持。
    ///
    /// 与 `Shell4::geometric_stiffness` 同一口径：由当前位移的面内 CST 应变经
    /// `D_plane` 得到膜内力 `N = σ·t`，作用在横向位移梯度上：
    ///
    /// ```text
    ///   K_g = ∫ [w,x, w,y] · [Nx Nxy; Nxy Ny] · [w,x; w,y] dA
    /// ```
    ///
    /// DKT 的横向量只通过转角参加刚度（`θx = w,y`、`θy = −w,x`），因此
    /// `w,x = −Hx·u`、`w,y = −Hy·u`，其中 `Hx` / `Hy` 就是 Batoz 的旋转形状
    /// 函数（与 `batoz_shapes` 的导数同一套）。用 3 点积分（`QP/QW`）求和后
    /// 做 `Tᵀ K_g_local T`。纯板 / 纯膜显式拒绝，不返回零矩阵。
    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if self.behavior.is_pure() {
            return Err(FemError::NotImplementedOwned(format!(
                "{} {} 没有几何刚度 K_g（纯板无膜内力、纯膜无横向位移）：\
                 不支持屈曲/P-Δ；请改用 shell3",
                self.behavior.label(),
                self.id
            )));
        }
        let (lxy, r) = self.local_xy(ctx)?;
        let dp = self.d_plane()?;
        let t = self.thickness;
        let u = self.local_u_vector(ctx)?;
        let n = 18usize;
        let (x, y) = (
            [lxy[0][0], lxy[1][0], lxy[2][0]],
            [lxy[0][1], lxy[1][1], lxy[2][1]],
        );
        let area = 0.5 * ((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]));
        // CST 常应变 → 膜内力 N = σ·t（与 local_stiffness / membrane_stress 同一 B）。
        let b = [y[1] - y[2], y[2] - y[0], y[0] - y[1]];
        let c = [-x[1] + x[2], -x[2] + x[0], -x[0] + x[1]];
        let inv2a = 1.0 / (2.0 * area);
        let mut bm = vec![0.0f64; 3 * n];
        for i in 0..3 {
            let dnx = b[i] * inv2a;
            let dny = c[i] * inv2a;
            bm[6 * i] = dnx;
            bm[n + 6 * i + 1] = dny;
            bm[2 * n + 6 * i] = dny;
            bm[2 * n + 6 * i + 1] = dnx;
        }
        let mut eps = [0.0f64; 3];
        for rr in 0..3 {
            let mut acc = 0.0;
            for col in 0..n {
                acc += bm[rr * n + col] * u[col];
            }
            eps[rr] = acc;
        }
        let em = self.mechanical_membrane_strain(eps);
        let mut sig = [0.0f64; 3];
        for rr in 0..3 {
            sig[rr] = dp[rr * 3] * em[0] + dp[rr * 3 + 1] * em[1] + dp[rr * 3 + 2] * em[2];
        }
        let (nx, ny, nxy) = (sig[0] * t, sig[1] * t, sig[2] * t);

        let mut kg = vec![0.0f64; n * n];
        for (qp, wgt) in QP.iter().zip(QW.iter()) {
            let sh = batoz_shapes(&lxy, [qp[0], qp[1], qp[2]]);
            // w,x = −θy = −Hx·u；w,y = θx = −Hy·u。
            let mut bw = vec![0.0f64; 2 * n];
            for i in 0..3 {
                for j in 0..3 {
                    let idx = 3 * i + j;
                    let col = 6 * i + 2 + j;
                    bw[col] = -sh.hx[idx];
                    bw[n + col] = -sh.hy[idx];
                }
            }
            let w = wgt * area;
            for a in 0..n {
                let bwx = bw[a];
                let bwy = bw[n + a];
                if bwx == 0.0 && bwy == 0.0 {
                    continue;
                }
                for cc in 0..n {
                    let bcx = bw[cc];
                    let bcy = bw[n + cc];
                    let v = bwx * nx * bcx + bwx * nxy * bcy + bwy * nxy * bcx + bwy * ny * bcy;
                    kg[a * n + cc] += v * w;
                }
            }
        }
        // 对称化（N 对称时理论上已对称）。
        for a in 0..n {
            for bb in (a + 1)..n {
                let v = 0.5 * (kg[a * n + bb] + kg[bb * n + a]);
                kg[a * n + bb] = v;
                kg[bb * n + a] = v;
            }
        }
        // 全局化：Tᵀ K_g_local T。
        let mut tmat = vec![0.0f64; n * n];
        for i in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    tmat[(6 * i + a) * n + 6 * i + b] = r[a][b];
                    tmat[(6 * i + 3 + a) * n + 6 * i + 3 + b] = r[a][b];
                }
            }
        }
        let mut tmp = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for cc in 0..n {
                    s += tmat[cc * n + a] * kg[cc * n + b];
                }
                tmp[a * n + b] = s;
            }
        }
        let mut out = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for cc in 0..n {
                    s += tmp[a * n + cc] * tmat[cc * n + b];
                }
                out[a * n + b] = s;
            }
        }
        Ok(out)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0f64; 18];
        if self.density <= 0.0 || g == 0.0 {
            return Ok(f);
        }
        let total = self.density * self.thickness * self.area(ctx) * g;
        // 自重沿全局 −z；与 Shell4 同口径，每节点均分
        for i in 0..3 {
            f[6 * i + 2] -= total / 3.0;
        }
        Ok(f)
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0f64; 18];
        if self.density <= 0.0 {
            return Ok(m);
        }
        let total = self.density * self.thickness * self.area(ctx);
        for i in 0..3 {
            for c in 0..3 {
                m[6 * i + c] += total / 3.0;
            }
        }
        Ok(m)
    }

    fn set_orthotropic_2d(
        &mut self,
        ortho: Orthotropic2D,
        mat_angle_rad: f64,
        transverse_shear: Option<(f64, f64)>,
    ) -> Result<()> {
        if transverse_shear.is_some() {
            return Err(FemError::Invalid(format!(
                "{} {} 是 DKT 薄壳/膜单元（无横向剪切变形），不支持设置横向剪切模量 (G13, G23)",
                self.behavior.label(),
                self.id
            )));
        }
        if !mat_angle_rad.is_finite() {
            return Err(FemError::Invalid(format!(
                "{} {} 的材料方向角 mat_angle 必须是有限值，实际 {mat_angle_rad}",
                self.behavior.label(),
                self.id
            )));
        }
        ortho.validate()?;
        self.ortho = Some((ortho, mat_angle_rad));
        Ok(())
    }
}
