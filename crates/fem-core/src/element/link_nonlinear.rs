//! **非线性 Link 单元**（`addNonlinearLink`）：逐自由度本构 + 状态管理
//! （`set_trial` / `commit` / `revert`）。
//!
//! ## 支持的本构类型（与共享契约 `LinkPropertyType` 同名）
//!
//! * `multi-linear-elastic` —— 折线弹性（严格升序、非降斜率，分段线性插值）；
//! * `multi-linear-plastic` —— 双线性随动硬化（`hysteresis = "kinematic"`）；
//!   `takeda` / `pivot` 显式 `NOT_IMPLEMENTED`；多于两点的曲线也显式拒绝
//!   （避免把多线近似冒充多线塑性）；
//! * `gap` / `hook` —— 初始开口、单压 / 单拉，可用 `k` 或折线；
//! * `damper` —— `F = C·sign(v)|v|^α`（零速附近平滑正则化），静力下为 0；
//!   切线阻尼用于非线性瞬态；
//! * `plastic-wen` —— Bouc–Wen / Wen（β=γ=0.5 的标准参数化，隐式更新滞回量
//!   `z`、屈服指数 `n`、屈服后刚度比 `α`）；
//! * `rubber-isolator` —— U2/U3 **双轴耦合随动硬化塑性**（径向回映，一致
//!   切线）；U1 及其它方向按方向属性逐自由度；
//! * `high-damping-rubber-isolator` —— 以**等效双轴随动硬化滞回**实现
//!   （CSI S-TN-LNK-001 的变形历史 DHI 模型尚未实现；`stiffnessDegradation`
//!   / `strengthDegradation` 非零时显式 `NOT_IMPLEMENTED`，不冒充退化）；
//! * `friction-isolator` / `tc-friction-isolator` —— 摩擦摆：水平向
//!   `K_post = N/R` 的随动硬化 + 屈服力 `μ(v)·N`，竖向 U1 弹性（tc 在受拉侧
//!   使用 `tensionStiffness` / `tensionYieldStrength`），竖向压力 `N` 与
//!   抗拔 `uplift` 耦合；速度相关摩擦系数为
//!   `μ(v)=μ_slow+(μ_fast−μ_slow)|v|/(|v|+rate)`。
//!
//! ## 状态协议
//!
//! `set_trial` 从**已提交**内变量 + 当前位移/速度计算试探力与一致切线；
//! `commit` 接受试探内变量并累计耗能；`revert` 丢弃试探量。公共常量：
//! 线性分析（线性静力/模态/线性时程）使用 [`DirectionSpec::effective_stiffness`]
//! 与 `effective_damping`；非线性分析使用本构切线。
//!
//! ## 局限（显式报错，不静默）
//!
//! * `fixed` 方向按线性约束处理（模型 MPC）；非线性分析路径不支持 MPC，
//!   会因模型含 MPC 而显式拒绝；
//! * `pDelta` 未实现（非零时 `NOT_IMPLEMENTED`）；
//! * `takeda` / `pivot`、多点 `multi-linear-plastic` 曲线、强度/刚度退化未实现。

use std::cell::{Cell, RefCell};

use super::local_axes::{
    block_diag_transform_12, norm3, sap_link_axes, transform_stiffness_and_force_12,
    SAP_VERTICAL_TOLERANCE,
};
use super::{ElemCtx, Element};
use crate::error::{FemError, Result};

/// 非线性 Link 类型（与共享契约字符串一一对应）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkLawType {
    MultiLinearElastic,
    MultiLinearPlastic,
    Gap,
    Hook,
    Damper,
    PlasticWen,
    RubberIsolator,
    HighDampingRubberIsolator,
    FrictionIsolator,
    TcFrictionIsolator,
}

impl LinkLawType {
    /// 从契约字符串解析。
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "multi-linear-elastic" => Self::MultiLinearElastic,
            "multi-linear-plastic" => Self::MultiLinearPlastic,
            "gap" => Self::Gap,
            "hook" => Self::Hook,
            "damper" => Self::Damper,
            "plastic-wen" => Self::PlasticWen,
            "rubber-isolator" => Self::RubberIsolator,
            "high-damping-rubber-isolator" => Self::HighDampingRubberIsolator,
            "friction-isolator" => Self::FrictionIsolator,
            "tc-friction-isolator" => Self::TcFrictionIsolator,
            other => {
                return Err(FemError::Invalid(format!(
                    "未知非线性 Link 类型 '{other}'；支持 multi-linear-elastic / \
                     multi-linear-plastic / gap / hook / damper / plastic-wen / \
                     rubber-isolator / high-damping-rubber-isolator / friction-isolator / \
                     tc-friction-isolator"
                )))
            }
        })
    }

    /// 契约类型名。
    pub fn name(self) -> &'static str {
        match self {
            Self::MultiLinearElastic => "multi-linear-elastic",
            Self::MultiLinearPlastic => "multi-linear-plastic",
            Self::Gap => "gap",
            Self::Hook => "hook",
            Self::Damper => "damper",
            Self::PlasticWen => "plastic-wen",
            Self::RubberIsolator => "rubber-isolator",
            Self::HighDampingRubberIsolator => "high-damping-rubber-isolator",
            Self::FrictionIsolator => "friction-isolator",
            Self::TcFrictionIsolator => "tc-friction-isolator",
        }
    }

    fn is_friction(self) -> bool {
        matches!(self, Self::FrictionIsolator | Self::TcFrictionIsolator)
    }

    fn is_plane_capable(self) -> bool {
        matches!(
            self,
            Self::RubberIsolator
                | Self::HighDampingRubberIsolator
                | Self::FrictionIsolator
                | Self::TcFrictionIsolator
        )
    }
}

/// 折线点。
#[derive(Debug, Clone, Copy)]
pub struct CurvePoint {
    /// 位移
    pub displacement: f64,
    /// 力
    pub force: f64,
}

/// 滞回模型（`multi-linear-plastic`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HysteresisKind {
    Kinematic,
    Takeda,
    Pivot,
}

impl HysteresisKind {
    /// 解析 `kinematic` / `takeda` / `pivot`。
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "kinematic" => Ok(Self::Kinematic),
            "takeda" => Ok(Self::Takeda),
            "pivot" => Ok(Self::Pivot),
            other => Err(FemError::Invalid(format!(
                "未知滞后模型 '{other}'；支持 kinematic / takeda / pivot"
            ))),
        }
    }
}

/// 单个局部自由度上的方向属性（由 JSON 解析层转换得到）。
#[derive(Debug, Clone)]
pub struct DirectionSpec {
    /// 相对自由度被固结（模型 MPC 实现）
    pub fixed: bool,
    /// 线性有效刚度（线性分析/模态/线性时程使用）
    pub effective_stiffness: f64,
    /// 线性有效阻尼
    pub effective_damping: f64,
    /// 非线性分析使用非线性本构
    pub nonlinear: bool,
    /// 非线性初始/弹性刚度（缺省取 effective_stiffness）
    pub stiffness: Option<f64>,
    /// Damper 黏滞系数
    pub damping: Option<f64>,
    /// Damper 速度指数
    pub damping_exponent: Option<f64>,
    /// 折线点列
    pub curve: Vec<CurvePoint>,
    /// 多线塑性滞后模型
    pub hysteresis: HysteresisKind,
    /// Gap/Hook 初始开口
    pub opening: f64,
    /// 屈服强度（N 或 N·m）
    pub yield_strength: Option<f64>,
    /// 屈服后刚度比
    pub post_yield_ratio: Option<f64>,
    /// Wen 屈服指数
    pub yield_exponent: Option<f64>,
    /// 刚度退化（未实现）
    pub stiffness_degradation: f64,
    /// 强度退化（未实现）
    pub strength_degradation: f64,
    /// 摩擦摆半径
    pub radius: Option<f64>,
    /// 慢速摩擦系数
    pub friction_slow: Option<f64>,
    /// 快速摩擦系数
    pub friction_fast: Option<f64>,
    /// 速率参数
    pub rate_parameter: Option<f64>,
    /// 抗拔
    pub uplift: bool,
    /// 抗拔间隙
    pub uplift_clearance: f64,
    /// T/C 受拉刚度
    pub tension_stiffness: Option<f64>,
    /// T/C 受拉屈服强度
    pub tension_yield_strength: Option<f64>,
}

impl Default for DirectionSpec {
    fn default() -> Self {
        Self {
            fixed: false,
            effective_stiffness: 0.0,
            effective_damping: 0.0,
            nonlinear: false,
            stiffness: None,
            damping: None,
            damping_exponent: None,
            curve: Vec::new(),
            hysteresis: HysteresisKind::Kinematic,
            opening: 0.0,
            yield_strength: None,
            post_yield_ratio: None,
            yield_exponent: None,
            stiffness_degradation: 0.0,
            strength_degradation: 0.0,
            radius: None,
            friction_slow: None,
            friction_fast: None,
            rate_parameter: None,
            uplift: false,
            uplift_clearance: 0.0,
            tension_stiffness: None,
            tension_yield_strength: None,
        }
    }
}

impl DirectionSpec {
    fn law_stiffness(&self) -> f64 {
        self.stiffness.unwrap_or(self.effective_stiffness)
    }

    fn validate(&self, id: u32, law: LinkLawType, dof: usize) -> Result<()> {
        let name = dof_name(dof);
        let finite_nonneg = |v: f64, label: &str| -> Result<()> {
            if !v.is_finite() || v < 0.0 {
                return Err(FemError::Invalid(format!(
                    "link {id} {name} 的 {label} 必须为有限非负值，实际 {v}"
                )));
            }
            Ok(())
        };
        finite_nonneg(self.effective_stiffness, "effectiveStiffness")?;
        finite_nonneg(self.effective_damping, "effectiveDamping")?;
        if let Some(k) = self.stiffness {
            finite_nonneg(k, "stiffness")?;
        }
        if let Some(c) = self.damping {
            finite_nonneg(c, "damping")?;
        }
        if let Some(a) = self.damping_exponent {
            if !a.is_finite() || a <= 0.0 {
                return Err(FemError::Invalid(format!(
                    "link {id} {name} 的 dampingExponent 必须为有限正数，实际 {a}"
                )));
            }
        }
        if self.stiffness_degradation != 0.0 || self.strength_degradation != 0.0 {
            return Err(FemError::NotImplementedOwned(format!(
                "link {id} {name}：stiffnessDegradation / strengthDegradation 尚未实现（不会静默忽略）"
            )));
        }
        if !self.opening.is_finite() || self.opening < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {id} {name} 的 opening 必须为有限非负值，实际 {}",
                self.opening
            )));
        }
        if !self.uplift_clearance.is_finite() || self.uplift_clearance < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {id} {name} 的 upliftClearance 必须为有限非负值"
            )));
        }
        for (i, p) in self.curve.iter().enumerate() {
            if !p.displacement.is_finite() || !p.force.is_finite() {
                return Err(FemError::Invalid(format!(
                    "link {id} {name} 的 curve 第 {i} 点非有限"
                )));
            }
        }
        if !self.curve.is_empty() {
            validate_curve(id, name, &self.curve)?;
        }
        // 摩擦摆 U1 轴向参数（无论 dirs[0].nonlinear 是否为 true 都会在竖向提离/受拉中使用）
        if dof == 0 && law.is_friction() {
            for (label, v) in [
                ("tensionStiffness", self.tension_stiffness.unwrap_or(0.0)),
                (
                    "tensionYieldStrength",
                    self.tension_yield_strength.unwrap_or(0.0),
                ),
                ("upliftClearance", self.uplift_clearance),
            ] {
                if !v.is_finite() || v < 0.0 {
                    return Err(FemError::Invalid(format!(
                        "link {id} {name} 的 {label} 必须为有限非负值，实际 {v}"
                    )));
                }
            }
        }
        if !self.fixed && self.nonlinear {
            match law {
                LinkLawType::MultiLinearElastic => {
                    if self.curve.is_empty()
                        && (!self.law_stiffness().is_finite() || self.law_stiffness() < 0.0)
                    {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：multi-linear-elastic 需要有限非负刚度或 curve"
                        )));
                    }
                }
                LinkLawType::MultiLinearPlastic => {
                    if self.hysteresis != HysteresisKind::Kinematic {
                        return Err(FemError::NotImplementedOwned(format!(
                            "link {id} {name}：multi-linear-plastic 的 hysteresis={:?} 尚未实现（当前只实现 kinematic）",
                            self.hysteresis
                        )));
                    }
                    if self.curve.len() > 2 {
                        return Err(FemError::NotImplementedOwned(format!(
                            "link {id} {name}：multi-linear-plastic 的多点（>2）随动硬化骨架尚未实现；\
                             请用 2 点双线性曲线或改用 multi-linear-elastic"
                        )));
                    }
                    if self.curve.len() < 2 {
                        let fy = self.yield_strength.unwrap_or(0.0);
                        if !fy.is_finite() || fy <= 0.0 {
                            return Err(FemError::Invalid(format!(
                                "link {id} {name}：multi-linear-plastic 需要 curve（≥2 点）或有限正 yieldStrength"
                            )));
                        }
                        let r = self.post_yield_ratio.unwrap_or(0.0);
                        if !r.is_finite() || !(0.0..1.0).contains(&r) {
                            return Err(FemError::Invalid(format!(
                                "link {id} {name}：multi-linear-plastic 的 postYieldStiffnessRatio 必须在 [0,1)，实际 {r}"
                            )));
                        }
                    }
                }
                LinkLawType::Gap | LinkLawType::Hook => {}
                LinkLawType::Damper => {
                    let c = self.damping.unwrap_or(0.0);
                    if !c.is_finite() || c <= 0.0 {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：damper 需要有限正 damping 系数"
                        )));
                    }
                }
                LinkLawType::PlasticWen => {
                    let k = self.law_stiffness();
                    let fy = self.yield_strength.unwrap_or(0.0);
                    if !k.is_finite() || k <= 0.0 || !fy.is_finite() || fy <= 0.0 {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：plastic-wen 需要有限正 stiffness 与 yieldStrength"
                        )));
                    }
                    let a = self.post_yield_ratio.unwrap_or(0.0);
                    if !a.is_finite() || !(0.0..1.0).contains(&a) {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：plastic-wen 的 postYieldStiffnessRatio 必须在 [0,1)，实际 {a}"
                        )));
                    }
                    let n = self.yield_exponent.unwrap_or(1.0);
                    if !n.is_finite() || n <= 0.0 {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：plastic-wen 的 yieldExponent 必须为有限正数"
                        )));
                    }
                }
                LinkLawType::RubberIsolator | LinkLawType::HighDampingRubberIsolator => {
                    let k = self.law_stiffness();
                    let fy = self.yield_strength.unwrap_or(0.0);
                    if !k.is_finite() || k <= 0.0 || !fy.is_finite() || fy <= 0.0 {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：隔震器需要有限正 stiffness 与 yieldStrength"
                        )));
                    }
                    let r = self.post_yield_ratio.unwrap_or(0.0);
                    if !r.is_finite() || !(0.0..1.0).contains(&r) {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：postYieldStiffnessRatio 必须在 [0,1)，实际 {r}"
                        )));
                    }
                }
                LinkLawType::FrictionIsolator | LinkLawType::TcFrictionIsolator => {
                    // 仅剪力/水平方向（非 U1）要求正摆半径 radius；U1 为轴向竖向承载方向
                    if dof != 0 {
                        let rad = self.radius.unwrap_or(0.0);
                        if !rad.is_finite() || rad <= 0.0 {
                            return Err(FemError::Invalid(format!(
                                "link {id} {name}：摩擦摆需要有限正 radius"
                            )));
                        }
                    }
                    for (label, v) in [
                        ("frictionCoefficientSlow", self.friction_slow.unwrap_or(0.0)),
                        ("frictionCoefficientFast", self.friction_fast.unwrap_or(0.0)),
                        ("rateParameter", self.rate_parameter.unwrap_or(0.0)),
                        ("tensionStiffness", self.tension_stiffness.unwrap_or(0.0)),
                        (
                            "tensionYieldStrength",
                            self.tension_yield_strength.unwrap_or(0.0),
                        ),
                    ] {
                        if !v.is_finite() || v < 0.0 {
                            return Err(FemError::Invalid(format!(
                                "link {id} {name} 的 {label} 必须为有限非负值，实际 {v}"
                            )));
                        }
                    }
                    let k = self.law_stiffness();
                    if !k.is_finite() || k <= 0.0 {
                        return Err(FemError::Invalid(format!(
                            "link {id} {name}：摩擦摆需要有限正 stiffness（或 effectiveStiffness）"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn dof_name(dof: usize) -> &'static str {
    ["U1", "U2", "U3", "R1", "R2", "R3"][dof]
}

fn validate_curve(id: u32, name: &str, curve: &[CurvePoint]) -> Result<()> {
    if curve.len() < 2 {
        return Err(FemError::Invalid(format!(
            "link {id} {name} 的 curve 至少需要 2 点"
        )));
    }
    for i in 1..curve.len() {
        if curve[i].displacement <= curve[i - 1].displacement {
            return Err(FemError::Invalid(format!(
                "link {id} {name} 的 curve 位移必须严格升序：第 {i} 点 {} ≤ 前一点 {}",
                curve[i].displacement,
                curve[i - 1].displacement
            )));
        }
    }
    for i in 1..curve.len() {
        let dx = curve[i].displacement - curve[i - 1].displacement;
        let df = curve[i].force - curve[i - 1].force;
        let slope = df / dx;
        if !slope.is_finite() || slope < 0.0 {
            return Err(FemError::Invalid(format!(
                "link {id} {name} 的 curve 斜率必须有限且非负：第 {i} 段斜率 {slope}"
            )));
        }
    }
    Ok(())
}

/// 分段线性求值（区间外按端段斜率线性外推）。
fn piecewise(curve: &[CurvePoint], d: f64) -> (f64, f64) {
    let n = curve.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 {
        return (curve[0].force, 0.0);
    }
    if d <= curve[0].displacement {
        let s = (curve[1].force - curve[0].force) / (curve[1].displacement - curve[0].displacement);
        return (curve[0].force + s * (d - curve[0].displacement), s);
    }
    if d >= curve[n - 1].displacement {
        let s = (curve[n - 1].force - curve[n - 2].force)
            / (curve[n - 1].displacement - curve[n - 2].displacement);
        return (curve[n - 1].force + s * (d - curve[n - 1].displacement), s);
    }
    let i = curve.partition_point(|p| p.displacement <= d);
    let (a, b) = (curve[i - 1], curve[i]);
    let s = (b.force - a.force) / (b.displacement - a.displacement);
    (a.force + s * (d - a.displacement), s)
}

/// 由曲线/参数得到双线性随动硬化参数 `(k, Fy, H)`。
fn bilinear_params(spec: &DirectionSpec, id: u32, dof: usize) -> Result<(f64, f64, f64)> {
    let name = dof_name(dof);
    let (k, fy, post) = if spec.curve.len() >= 2 {
        let k = (spec.curve[1].force - spec.curve[0].force)
            / (spec.curve[1].displacement - spec.curve[0].displacement);
        // 屈服点：首点就是原点时取第二点；否则取首点（从原点弹性加载到首点屈服）。
        let fy = if spec.curve[0].displacement == 0.0 && spec.curve[0].force == 0.0 {
            spec.curve[1].force.abs()
        } else {
            spec.curve[0].force.abs().max(spec.curve[1].force.abs())
        };
        let post = if spec.curve.len() >= 3 {
            (spec.curve[spec.curve.len() - 1].force - spec.curve[spec.curve.len() - 2].force)
                / (spec.curve[spec.curve.len() - 1].displacement
                    - spec.curve[spec.curve.len() - 2].displacement)
        } else if let Some(r) = spec.post_yield_ratio {
            k * r
        } else {
            0.0
        };
        (k, fy, post)
    } else {
        let k = spec.law_stiffness();
        let fy = spec.yield_strength.unwrap_or(f64::INFINITY);
        let r = spec.post_yield_ratio.unwrap_or(0.0);
        let post = k * r;
        (k, fy, post)
    };
    if !k.is_finite() || k <= 0.0 {
        return Err(FemError::Invalid(format!(
            "link {id} {name}：双线性塑性需要正初始刚度，实际 {k}"
        )));
    }
    if !fy.is_finite() || fy <= 0.0 {
        return Err(FemError::Invalid(format!(
            "link {id} {name}：双线性塑性需要正屈服强度，实际 {fy}"
        )));
    }
    if !post.is_finite() || post < 0.0 || post >= k {
        return Err(FemError::Invalid(format!(
            "link {id} {name}：屈服后刚度 {post} 必须在 [0, 初始刚度 {k}) 内"
        )));
    }
    let h = if post == 0.0 {
        0.0
    } else {
        k * post / (k - post)
    };
    Ok((k, fy, h))
}

fn kinematic_scalar(
    spec: &DirectionSpec,
    id: u32,
    dof: usize,
    committed: &ScalarState,
    d: f64,
) -> Result<(f64, f64, f64)> {
    let (k, fy, h) = bilinear_params(spec, id, dof)?;
    let p_old = committed.p;
    let q_trial = k * (d - p_old);
    let xi = q_trial - h * p_old;
    let (p, q, tangent) = if xi.abs() <= fy {
        (p_old, q_trial, k)
    } else {
        let dgamma = (xi.abs() - fy) / (k + h);
        let s = xi.signum();
        let p = p_old + dgamma * s;
        let q = q_trial - k * dgamma * s;
        let kt = if h == 0.0 { 0.0 } else { k * h / (k + h) };
        (p, q, kt)
    };
    Ok((q, tangent, p))
}

/// 标准 Bouc-Wen（β = γ = 0.5）隐式向后欧拉更新与一致切线：
/// `dz/du = (1/dy)·[1 − |z|^n · (0.5 + 0.5·sgn(z·du))]`。
///
/// * `du == 0`：返回 `(z0, (1 − |z0|^n)/dy)`（初始态 `z0 = 0` 时切线为弹性刚度 `k`，不奇异）；
/// * 卸载段（`z_lin·du ≤ 0`，全步满足 `z·du ≤ 0`）：线性弹性卸载 `z = z0 + du/dy`；
/// * 加载段（含初始加载 `z0 = 0` 与过零反向加载）：若 `z0·du < 0` 先线性卸到 `z = 0`，
///   余量按向后欧拉 `g(a) = a − a0 − |c_load|·(1 − a^n) = 0` 在 `[a0, 1]` 上带区间保护
///   Newton-二分求解，并输出精确隐式导数 `dz/du`。
fn wen_scalar(spec: &DirectionSpec, committed: &ScalarState, d: f64) -> (f64, f64, f64) {
    let k = spec.law_stiffness();
    let fy = spec.yield_strength.unwrap_or(1.0);
    let alpha = spec.post_yield_ratio.unwrap_or(0.0);
    let n = spec.yield_exponent.unwrap_or(1.0);
    let dy = fy / k;
    let du = d - committed.d_prev_of_state();
    let z0 = committed.z.clamp(-1.0, 1.0);
    let (z, dzdd) = if du == 0.0 {
        let a0 = z0.abs().min(1.0);
        (z0, (1.0 - a0.powf(n)) / dy)
    } else {
        let c = du / dy;
        let z_lin = z0 + c;
        if z_lin * du <= 0.0 {
            // 整步处于卸载侧（z 与 du 异号或到达零点）
            if z_lin.abs() <= 1.0 {
                (z_lin, 1.0 / dy)
            } else {
                (z_lin.signum(), 0.0)
            }
        } else {
            // 加载段（包含从 z0 = 0 的初始加载，以及 z0·du < 0 过零后的反向加载）
            let (a0, dc) = if z0 * du < 0.0 {
                (0.0, z_lin.abs())
            } else {
                (z0.abs().min(1.0), c.abs())
            };
            let sign = du.signum();
            let mut lo = a0;
            let mut hi = 1.0f64;
            let mut a = (a0 + dc).min(0.5 * (a0 + 1.0));
            for _ in 0..60 {
                let ap = a.powf(n);
                let g = a - a0 - dc * (1.0 - ap);
                if g.abs() < 1e-14 {
                    break;
                }
                if g < 0.0 {
                    lo = a;
                } else {
                    hi = a;
                }
                let dg = if a > 0.0 || n >= 1.0 {
                    1.0 + dc * n * a.powf(n - 1.0)
                } else {
                    f64::INFINITY
                };
                let next = if dg.is_finite() && dg > 0.0 {
                    a - g / dg
                } else {
                    0.5 * (lo + hi)
                };
                a = if next > lo && next < hi {
                    next
                } else {
                    0.5 * (lo + hi)
                };
                if (hi - lo) < 1e-14 {
                    break;
                }
            }
            let ap = a.powf(n);
            let dg = if a > 0.0 || n >= 1.0 {
                1.0 + dc * n * a.powf(n - 1.0)
            } else {
                f64::INFINITY
            };
            let dzdd = if dg.is_finite() && dg > 0.0 {
                (1.0 / dy) * (1.0 - ap) / dg
            } else {
                0.0
            };
            (sign * a, dzdd)
        }
    };
    let q = alpha * k * d + (1.0 - alpha) * fy * z;
    let tangent = alpha * k + (1.0 - alpha) * fy * dzdd;
    (q, tangent, z)
}

impl ScalarState {
    fn d_prev_of_state(&self) -> f64 {
        self.d_prev
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_scalar(
    law: LinkLawType,
    spec: &DirectionSpec,
    id: u32,
    dof: usize,
    committed: &ScalarState,
    d: f64,
    v: f64,
    normal_force: f64,
) -> Result<(f64, f64, ScalarState)> {
    let mut new = committed.clone();
    let (q, tangent) = match law {
        LinkLawType::MultiLinearElastic => {
            if spec.curve.is_empty() {
                (spec.law_stiffness() * d, spec.law_stiffness())
            } else {
                piecewise(&spec.curve, d)
            }
        }
        LinkLawType::MultiLinearPlastic => {
            let (q, kt, p) = kinematic_scalar(spec, id, dof, committed, d)?;
            new.p = p;
            (q, kt)
        }
        LinkLawType::Gap => {
            let closing = -d - spec.opening;
            if closing <= 0.0 {
                (0.0, 0.0)
            } else if spec.curve.is_empty() {
                let k = spec.law_stiffness();
                (-k * closing, k)
            } else {
                let (f, s) = piecewise(&spec.curve, closing);
                (-f, s)
            }
        }
        LinkLawType::Hook => {
            let opening = d - spec.opening;
            if opening <= 0.0 {
                (0.0, 0.0)
            } else if spec.curve.is_empty() {
                let k = spec.law_stiffness();
                (k * opening, k)
            } else {
                piecewise(&spec.curve, opening)
            }
        }
        LinkLawType::Damper => {
            // 速度相关力由 `damping_force` / `tangent_damping` 提供；
            // 这里的“弹性”内力与刚度恒为零（静力下速度=0 ⇒ 力=0）。
            let _ = (v, spec);
            (0.0, 0.0)
        }
        LinkLawType::PlasticWen => {
            let (q, kt, z) = wen_scalar(spec, committed, d);
            new.z = z;
            (q, kt)
        }
        LinkLawType::RubberIsolator
        | LinkLawType::HighDampingRubberIsolator
        | LinkLawType::FrictionIsolator
        | LinkLawType::TcFrictionIsolator => {
            if law.is_friction() {
                let n_eff = normal_force.max(0.0);
                if n_eff <= 0.0 {
                    // 提离 / 零轴压：无摩擦阻力与摆回复力
                    new.p = d;
                    (0.0, 0.0)
                } else {
                    let mu = friction_coeff(spec, v);
                    let k = spec.law_stiffness();
                    let radius = spec.radius.unwrap_or(0.0);
                    let k_pend = if radius > 0.0 { n_eff / radius } else { 0.0 };
                    if k_pend >= k {
                        new.p = d;
                        (k_pend * d, k_pend)
                    } else {
                        // 并联分解：摆回复力 F_pend = (N/R)·d + 理想弹塑性摩擦滑块（h = 0）
                        // 恒定轴力下与双线性随动硬化完全等价；变轴力下避免 h(N)·p_old 跳变
                        let k_fric = k - k_pend;
                        let fy_fric = mu * n_eff * (k_fric / k);
                        let p_old = committed.p;
                        let q_trial = k_fric * (d - p_old);
                        if fy_fric <= 0.0 {
                            new.p = d;
                            (k_pend * d, k_pend)
                        } else if q_trial.abs() <= fy_fric {
                            (k_pend * d + q_trial, k)
                        } else {
                            let s = q_trial.signum();
                            let dgamma = (q_trial.abs() - fy_fric) / k_fric;
                            new.p = p_old + dgamma * s;
                            let q_fric = fy_fric * s;
                            (k_pend * d + q_fric, k_pend)
                        }
                    }
                }
            } else {
                let (q, kt, p) = kinematic_scalar(spec, id, dof, committed, d)?;
                new.p = p;
                (q, kt)
            }
        }
    };
    Ok((q, tangent, new))
}

fn friction_coeff(spec: &DirectionSpec, v: f64) -> f64 {
    let slow = spec.friction_slow.unwrap_or(0.0);
    let fast = spec.friction_fast.unwrap_or(slow);
    let rate = spec.rate_parameter.unwrap_or(0.0);
    if rate <= 0.0 {
        slow
    } else {
        slow + (fast - slow) * v.abs() / (v.abs() + rate)
    }
}

fn eval_plane(
    committed: &PlaneState,
    d: [f64; 2],
    k: f64,
    fy: f64,
    h: f64,
) -> ([f64; 2], [f64; 4], [f64; 2]) {
    if fy <= 0.0 && h == 0.0 {
        return ([0.0, 0.0], [0.0; 4], d);
    }
    let p_old = committed.p;
    let q_trial = [k * (d[0] - p_old[0]), k * (d[1] - p_old[1])];
    let xi = [q_trial[0] - h * p_old[0], q_trial[1] - h * p_old[1]];
    let xi_norm = (xi[0] * xi[0] + xi[1] * xi[1]).sqrt();
    if xi_norm <= fy || xi_norm == 0.0 {
        return (q_trial, [k, 0.0, 0.0, k], p_old);
    }
    let n = [xi[0] / xi_norm, xi[1] / xi_norm];
    let dgamma = (xi_norm - fy) / (k + h);
    let p = [p_old[0] + dgamma * n[0], p_old[1] + dgamma * n[1]];
    let q = [
        q_trial[0] - k * dgamma * n[0],
        q_trial[1] - k * dgamma * n[1],
    ];
    // 一致算法切线：∂q/∂d = k·I − [k²/(k+h)](n⊗n) − [k²·Δγ/‖ξ‖](I − n⊗n)
    let c_n = if k + h > 0.0 { k * k / (k + h) } else { 0.0 };
    let c_t = k * k * dgamma / xi_norm;
    let k_iso = k - c_t;
    let c_aniso = c_n - c_t;
    let kt = [
        k_iso - c_aniso * n[0] * n[0],
        -c_aniso * n[0] * n[1],
        -c_aniso * n[1] * n[0],
        k_iso - c_aniso * n[1] * n[1],
    ];
    (q, kt, p)
}

#[derive(Debug, Clone, Default)]
struct ScalarState {
    p: f64,
    z: f64,
    d_prev: f64,
    q_prev: f64,
    energy: f64,
}

#[derive(Debug, Clone, Default)]
struct PlaneState {
    p: [f64; 2],
    d_prev: [f64; 2],
    q_prev: [f64; 2],
    energy: f64,
}

#[derive(Debug, Clone)]
struct TrialState {
    has: bool,
    d: [f64; 6],
    q: [f64; 6],
    k: [f64; 36],
    scalars: [ScalarState; 6],
    plane: PlaneState,
    n_vertical: f64,
    plane_active: bool,
}

impl Default for TrialState {
    fn default() -> Self {
        Self {
            has: false,
            d: [0.0; 6],
            q: [0.0; 6],
            k: [0.0; 36],
            scalars: std::array::from_fn(|_| ScalarState::default()),
            plane: PlaneState::default(),
            n_vertical: 0.0,
            plane_active: false,
        }
    }
}

#[derive(Debug, Clone)]
struct LinkState {
    committed: TrialState,
    trial: TrialState,
    velocity: [f64; 12],
}

/// 非线性 Link 单元。
#[derive(Debug, Clone)]
pub struct NonlinearLink {
    /// 单元编号
    pub id: u32,
    /// 节点
    pub nodes: [u32; 2],
    /// 本构类型
    pub law_type: LinkLawType,
    /// 6 个局部自由度的方向属性
    pub dirs: [DirectionSpec; 6],
    /// Link Angle（弧度）
    pub beta: f64,
    /// 显式局部轴（行 = x/y/z）
    pub axes: Option<[[f64; 3]; 3]>,
    /// 平动质量（kg）
    pub mass: f64,
    /// 转动惯量
    pub rot_inertia: [f64; 3],
    /// 总自重（N）
    pub weight: f64,
    /// P-Delta 参数（未实现）
    pub p_delta: Option<[f64; 4]>,
    /// 被固结的相对自由度（线性约束用）
    pub fixed: [bool; 6],
    state: RefCell<LinkState>,
    trial_active: Cell<bool>,
    comps: Vec<usize>,
}

impl NonlinearLink {
    /// 新建非线性 Link。
    pub fn new(id: u32, n1: u32, n2: u32, law_type: LinkLawType, dirs: [DirectionSpec; 6]) -> Self {
        let fixed = std::array::from_fn(|i| dirs[i].fixed);
        let zero = TrialState::default();
        Self {
            id,
            nodes: [n1, n2],
            law_type,
            dirs,
            beta: 0.0,
            axes: None,
            mass: 0.0,
            rot_inertia: [0.0; 3],
            weight: 0.0,
            p_delta: None,
            fixed,
            state: RefCell::new(LinkState {
                committed: zero.clone(),
                trial: zero,
                velocity: [0.0; 12],
            }),
            trial_active: Cell::new(false),
            comps: vec![0, 1, 2, 3, 4, 5],
        }
    }

    /// 设置 Link Angle。
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// 设置显式局部轴。
    pub fn with_axes(mut self, x: [f64; 3], y: [f64; 3]) -> Result<Self> {
        let ax = normalize3v(x, "局部 x 方向")?;
        let dot = ax[0] * y[0] + ax[1] * y[1] + ax[2] * y[2];
        let yo = [y[0] - dot * ax[0], y[1] - dot * ax[1], y[2] - dot * ax[2]];
        let ay = normalize3v(yo, "局部 y 方向（需与 x 不平行）")?;
        let z = [
            ax[1] * ay[2] - ax[2] * ay[1],
            ax[2] * ay[0] - ax[0] * ay[2],
            ax[0] * ay[1] - ax[1] * ay[0],
        ];
        let az = normalize3v(z, "局部 z 方向")?;
        self.axes = Some([ax, ay, az]);
        Ok(self)
    }

    /// 设置平动质量。
    pub fn with_mass(mut self, mass: f64) -> Self {
        self.mass = mass;
        self
    }

    /// 设置转动惯量。
    pub fn with_rot_inertia(mut self, r: [f64; 3]) -> Self {
        self.rot_inertia = r;
        self
    }

    /// 设置总自重（N）。
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// 设置 P-Delta（未实现，非零时报错）。
    pub fn with_p_delta(mut self, p: [f64; 4]) -> Self {
        self.p_delta = Some(p);
        self
    }

    /// 被固结的局部自由度。
    pub fn fixed_dofs(&self) -> Vec<usize> {
        (0..6).filter(|&i| self.fixed[i]).collect()
    }

    /// 校验全部参数。
    pub fn validate(&self) -> Result<()> {
        if self.p_delta.is_some_and(|p| p.iter().any(|v| *v != 0.0)) {
            return Err(FemError::NotImplementedOwned(format!(
                "nonlinear link {}：pDelta 几何刚度尚未实现（不会静默忽略）",
                self.id
            )));
        }
        if !self.beta.is_finite() {
            return Err(FemError::Invalid(format!(
                "nonlinear link {} 的 beta 必须有限，实际 {}",
                self.id, self.beta
            )));
        }
        if !self.mass.is_finite() || self.mass < 0.0 {
            return Err(FemError::Invalid(format!(
                "nonlinear link {} 的 mass 必须有限非负，实际 {}",
                self.id, self.mass
            )));
        }
        if self.rot_inertia.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(FemError::Invalid(format!(
                "nonlinear link {} 的 rotInertia 必须有限非负",
                self.id
            )));
        }
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(FemError::Invalid(format!(
                "nonlinear link {} 的 weight 必须为有限非负值，实际 {}",
                self.id, self.weight
            )));
        }
        if let Some(ax) = self.axes {
            for (i, row) in ax.iter().enumerate() {
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(FemError::Invalid(format!(
                        "nonlinear link {} 的局部轴 axes[{i}] 包含非有限值",
                        self.id
                    )));
                }
                let n = norm3(*row);
                if (n - 1.0).abs() > 1e-5 {
                    return Err(FemError::Invalid(format!(
                        "nonlinear link {} 的局部轴 axes[{i}] 必须为单位向量，实际范数 {n}",
                        self.id
                    )));
                }
            }
            let dot3 = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            let cross3 = |u: [f64; 3], v: [f64; 3]| {
                [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ]
            };
            for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                let d = dot3(ax[a], ax[b]);
                if d.abs() > 1e-5 {
                    return Err(FemError::Invalid(format!(
                        "nonlinear link {} 的局部轴 axes[{a}] 与 axes[{b}] 不正交（点积 {d}）",
                        self.id
                    )));
                }
            }
            let det = dot3(cross3(ax[0], ax[1]), ax[2]);
            if det <= 0.999 {
                return Err(FemError::Invalid(format!(
                    "nonlinear link {} 的局部轴 axes 必须构成右手正交基（行列式 {det}）",
                    self.id
                )));
            }
        }
        for (dof, spec) in self.dirs.iter().enumerate() {
            spec.validate(self.id, self.law_type, dof)?;
        }
        // 双轴隔震器 U2/U3 同时非线性时，当前各向同性径向回映要求两向参数一致（不静默丢弃 U3）
        if self.law_type.is_plane_capable()
            && self.dirs[1].nonlinear
            && self.dirs[2].nonlinear
            && !self.fixed[1]
            && !self.fixed[2]
        {
            let d1 = &self.dirs[1];
            let d2 = &self.dirs[2];
            let eq = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
            let same_opt = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(x), Some(y)) => eq(x, y),
                (None, None) => true,
                _ => false,
            };
            let mismatch = if self.law_type.is_friction() {
                !eq(d1.law_stiffness(), d2.law_stiffness())
                    || !same_opt(d1.radius, d2.radius)
                    || !same_opt(d1.friction_slow, d2.friction_slow)
                    || !same_opt(d1.friction_fast, d2.friction_fast)
                    || !same_opt(d1.rate_parameter, d2.rate_parameter)
            } else {
                !eq(d1.law_stiffness(), d2.law_stiffness())
                    || !same_opt(d1.yield_strength, d2.yield_strength)
                    || !same_opt(d1.post_yield_ratio, d2.post_yield_ratio)
            };
            if mismatch {
                return Err(FemError::NotImplementedOwned(format!(
                    "nonlinear link {}：双轴隔震器 U2/U3 非对称本构参数尚未实现（请使 U2/U3 参数一致）",
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// 返回当前 NonlinearLink 的 3×3 局部坐标基 `[u, v, w]`（行向量，右手正交）。
    pub(crate) fn local_frame(&self, p1: [f64; 3], p2: [f64; 3]) -> [[f64; 3]; 3] {
        if let Some(ax) = self.axes {
            if self.beta == 0.0 {
                return ax;
            }
            let (s, c) = self.beta.sin_cos();
            let v = ax[1];
            let w = ax[2];
            return [
                ax[0],
                [
                    c * v[0] + s * w[0],
                    c * v[1] + s * w[1],
                    c * v[2] + s * w[2],
                ],
                [
                    -s * v[0] + c * w[0],
                    -s * v[1] + c * w[1],
                    -s * v[2] + c * w[2],
                ],
            ];
        }
        let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        if norm3(d) <= SAP_VERTICAL_TOLERANCE {
            if self.beta == 0.0 {
                return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            }
            let (s, c) = self.beta.sin_cos();
            return [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]];
        }
        sap_link_axes(p1, p2, self.beta)
    }

    fn frame(&self, ctx: &ElemCtx) -> [[f64; 3]; 3] {
        self.local_frame(ctx.coords[0], ctx.coords[1])
    }

    fn local_deformation(&self, ctx: &ElemCtx) -> [f64; 6] {
        let r = self.frame(ctx);
        let u = ctx.local_u();
        if u.len() < 12 {
            return [0.0; 6];
        }
        let mut rel = [0.0; 6];
        // 平移块 + 转动块
        for i in 0..3 {
            let mut st = 0.0;
            let mut sr = 0.0;
            for j in 0..3 {
                st += r[i][j] * (u[6 + j] - u[j]);
                sr += r[i][j] * (u[9 + j] - u[3 + j]);
            }
            rel[i] = st;
            rel[3 + i] = sr;
        }
        rel
    }

    fn e0_matrix(local6: &[f64; 36]) -> [f64; 144] {
        let mut k = [0.0; 144];
        for i in 0..6 {
            for j in 0..6 {
                let v = local6[i * 6 + j];
                k[i * 12 + j] = v;
                k[(6 + i) * 12 + (6 + j)] = v;
                k[i * 12 + (6 + j)] = -v;
                k[(6 + i) * 12 + j] = -v;
            }
        }
        k
    }

    /// 由节点局部速度（12）计算局部**相对速度**（6）：`R·(v2 − v1)`。
    fn relative_velocity(&self, ctx: &ElemCtx) -> [f64; 6] {
        let vel = self.state.borrow().velocity;
        let r = self.frame(ctx);
        let mut rel = [0.0; 6];
        for i in 0..3 {
            let mut st = 0.0;
            let mut sr = 0.0;
            for j in 0..3 {
                st += r[i][j] * (vel[6 + j] - vel[j]);
                sr += r[i][j] * (vel[9 + j] - vel[3 + j]);
            }
            rel[i] = st;
            rel[3 + i] = sr;
        }
        rel
    }

    fn global_from_local6(&self, ctx: &ElemCtx, local6: &[f64; 36]) -> Vec<f64> {
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let k_local = Self::e0_matrix(local6);
        let f = [0.0; 12];
        transform_stiffness_and_force_12(&k_local, &f, &t).0
    }

    fn transform_force(&self, ctx: &ElemCtx, f_global: &[f64]) -> Vec<f64> {
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[i][j] * f_global[j];
            }
            out[i] = s;
        }
        out
    }

    fn effective_local6(&self, damping: bool) -> [f64; 36] {
        let mut m = [0.0; 36];
        for i in 0..6 {
            if self.fixed[i] {
                continue;
            }
            m[i * 6 + i] = if damping {
                self.dirs[i].effective_damping
            } else {
                self.dirs[i].effective_stiffness
            };
        }
        m
    }

    fn eval(&self, ctx: &ElemCtx) -> Result<([f64; 6], [f64; 36])> {
        self.validate()?;
        let d = self.local_deformation(ctx);
        let velocity = self.relative_velocity(ctx);
        let mut st = self.state.borrow_mut();
        let committed = st.committed.clone();
        let mut trial = TrialState {
            has: true,
            d,
            q: [0.0; 6],
            k: [0.0; 36],
            scalars: committed.scalars.clone(),
            plane: committed.plane.clone(),
            n_vertical: 0.0,
            plane_active: false,
        };
        let mut q = [0.0; 6];
        let mut k = [0.0; 36];
        let law = self.law_type;
        let plane_active = law.is_plane_capable()
            && self.dirs[1].nonlinear
            && self.dirs[2].nonlinear
            && !self.fixed[1]
            && !self.fixed[2];

        // 竖向力（摩擦摆的 N 耦合；也作为普通 U1 的弹性/受拉侧）。
        let mut n_force = self.weight;
        for i in 0..6 {
            if self.fixed[i] {
                continue;
            }
            if i == 0 && law.is_friction() {
                let k_v = self.dirs[0].law_stiffness();
                let clearance = self.dirs[0].uplift_clearance.max(0.0);
                let (q0, k_use) = if d[0] <= 0.0 {
                    // 受压侧：弹性受压刚度
                    (k_v * d[0], k_v)
                } else if matches!(law, LinkLawType::TcFrictionIsolator) {
                    // TC 摩擦摆受拉侧：超过间隙后按 tensionStiffness 抗拉并受 tensionYieldStrength 截断
                    if d[0] <= clearance {
                        (0.0, 0.0)
                    } else {
                        let kt = self.dirs[0]
                            .tension_stiffness
                            .unwrap_or(if self.dirs[0].uplift { 0.0 } else { k_v });
                        let raw = kt * (d[0] - clearance);
                        if let Some(ty) = self.dirs[0].tension_yield_strength {
                            if raw > ty {
                                (ty, 0.0)
                            } else {
                                (raw, kt)
                            }
                        } else {
                            (raw, kt)
                        }
                    }
                } else if self.dirs[0].uplift {
                    // 标准摩擦摆允许提离：受拉侧释放（不提供拉力）
                    (0.0, 0.0)
                } else {
                    (k_v * d[0], k_v)
                };
                q[0] = q0;
                k[0] = k_use;
                // 滑移面有效轴压力（N）：仅受压有效；若发生提离（位移超过 uplift_clearance，单位 m）则轴压归零
                let lifted = self.dirs[0].uplift && d[0] > clearance;
                n_force = if lifted {
                    0.0
                } else {
                    (self.weight - q0).max(0.0)
                };
                trial.n_vertical = n_force;
                continue;
            }
            let spec = &self.dirs[i];
            if plane_active && (i == 1 || i == 2) {
                continue;
            }
            if spec.nonlinear {
                let (qi, ki, ns) = eval_scalar(
                    law,
                    spec,
                    self.id,
                    i,
                    &committed.scalars[i],
                    d[i],
                    velocity[i],
                    n_force,
                )?;
                q[i] = qi;
                k[i * 6 + i] = ki;
                trial.scalars[i] = ns;
            } else {
                q[i] = spec.effective_stiffness * d[i];
                k[i * 6 + i] = spec.effective_stiffness;
            }
        }

        // U2/U3 双轴耦合（橡胶隔震器 / 摩擦摆）
        trial.plane_active = plane_active;
        if plane_active {
            let d2 = [d[1], d[2]];
            let (qp, kt, p) = if law.is_friction() {
                let n_eff = n_force.max(0.0);
                if n_eff <= 0.0 {
                    ([0.0, 0.0], [0.0; 4], d2)
                } else {
                    let spec = &self.dirs[1];
                    let kv = spec.law_stiffness();
                    let radius = spec.radius.unwrap_or(0.0);
                    let k_pend = if radius > 0.0 { n_eff / radius } else { 0.0 };
                    let mu = friction_coeff(spec, velocity[1].hypot(velocity[2]));
                    if k_pend >= kv {
                        (
                            [k_pend * d2[0], k_pend * d2[1]],
                            [k_pend, 0.0, 0.0, k_pend],
                            d2,
                        )
                    } else {
                        // 并联分解：摆回复力 (N/R)·d + 理想弹塑性双轴摩擦滑块（h = 0）
                        let k_fric = kv - k_pend;
                        let fy_fric = mu * n_eff * (k_fric / kv);
                        let (qf, ktf, pf) = eval_plane(&committed.plane, d2, k_fric, fy_fric, 0.0);
                        (
                            [k_pend * d2[0] + qf[0], k_pend * d2[1] + qf[1]],
                            [ktf[0] + k_pend, ktf[1], ktf[2], ktf[3] + k_pend],
                            pf,
                        )
                    }
                }
            } else {
                let spec = &self.dirs[1];
                let kv = spec.law_stiffness();
                let fy = spec.yield_strength.unwrap_or(f64::INFINITY);
                let r = spec.post_yield_ratio.unwrap_or(0.0);
                let k_post = kv * r;
                let h = if k_post > 0.0 {
                    kv * k_post / (kv - k_post)
                } else {
                    0.0
                };
                eval_plane(&committed.plane, d2, kv, fy, h)
            };
            q[1] = qp[0];
            q[2] = qp[1];
            k[7] = kt[0];
            k[8] = kt[1];
            k[13] = kt[2];
            k[14] = kt[3];
            trial.plane.p = p;
        }
        trial.q.copy_from_slice(&q);
        trial.k = k;
        st.trial = trial;
        Ok((q, k))
    }

    fn build_local_k_force(&self, q: &[f64; 6], k: &[f64; 36]) -> ([f64; 144], [f64; 12]) {
        let k_local = Self::e0_matrix(k);
        let f_local = [
            -q[0], -q[1], -q[2], -q[3], -q[4], -q[5], q[0], q[1], q[2], q[3], q[4], q[5],
        ];
        (k_local, f_local)
    }
}

fn normalize3v(v: [f64; 3], what: &str) -> Result<[f64; 3]> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1e-300 {
        return Err(FemError::Invalid(format!(
            "nonlinear link 局部轴：{what} 必须为非零有限向量，实际 {v:?}"
        )));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

impl Element for NonlinearLink {
    fn stiffness_signature(&self) -> u64 {
        let mut h = crate::element::signature::SigHasher::new()
            .str(std::any::type_name::<Self>())
            .str(self.law_type.name())
            .f64(self.beta)
            .f64(self.mass)
            .f64(self.weight);
        for &f in &self.fixed {
            h = h.bool(f);
        }
        h = h.bool(self.axes.is_some());
        if let Some(ax) = self.axes {
            for row in ax {
                h = h.array_f64(&row);
            }
        }
        for spec in &self.dirs {
            h = h
                .f64(spec.effective_stiffness)
                .f64(spec.effective_damping)
                .bool(spec.nonlinear)
                .f64(spec.law_stiffness())
                .f64(spec.opening)
                .f64(spec.yield_strength.unwrap_or(f64::NAN))
                .f64(spec.post_yield_ratio.unwrap_or(f64::NAN));
        }
        h.finish()
    }

    fn clear_loads(&mut self) -> Result<()> {
        Ok(())
    }

    fn precheck_clear_loads(&self) -> Result<()> {
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn node_ids(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(&self.nodes);
    }

    fn comps(&self) -> &[usize] {
        &self.comps
    }

    fn tangent(&self, ctx: &ElemCtx) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        if !self.trial_active.get() {
            // 线性分析路径（未调用 set_trial）：按 SAP 规则使用有效刚度。
            let local6 = self.effective_local6(false);
            let k = self.global_from_local6(ctx, &local6);
            let u = ctx.local_u();
            let n = k.len().isqrt();
            let mut f = vec![0.0; n];
            if u.len() == n {
                for i in 0..n {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += k[i * n + j] * u[j];
                    }
                    f[i] = s;
                }
            }
            return Ok((k, f));
        }
        let (q, k) = self.eval(ctx)?;
        let (k_local, f_local) = self.build_local_k_force(&q, &k);
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        Ok(transform_stiffness_and_force_12(&k_local, &f_local, &t))
    }

    fn elastic_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let local6 = self.effective_local6(false);
        Ok(self.global_from_local6(ctx, &local6))
    }

    fn damping(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        self.validate()?;
        let local6 = self.effective_local6(true);
        if local6.iter().all(|v| *v == 0.0) {
            return Ok(vec![0.0; 144]);
        }
        Ok(self.global_from_local6(ctx, &local6))
    }

    fn has_damping(&self) -> bool {
        self.dirs.iter().any(|d| d.effective_damping != 0.0)
    }

    fn is_nonlinear_link(&self) -> bool {
        true
    }

    fn is_link_suite_element(&self) -> bool {
        true
    }

    fn link_kind(&self) -> Option<&'static str> {
        Some(self.law_type.name())
    }

    fn link_local_deformation(&self, ctx: &ElemCtx) -> Result<Option<Vec<f64>>> {
        Ok(Some(self.local_deformation(ctx).to_vec()))
    }

    fn set_velocity(&self, v_local: &[f64]) {
        let mut st = self.state.borrow_mut();
        for (i, v) in v_local.iter().enumerate().take(12) {
            st.velocity[i] = *v;
        }
    }

    fn damping_force(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if !matches!(self.law_type, LinkLawType::Damper) {
            return Ok(vec![0.0; ctx.dof_index.len()]);
        }
        self.validate()?;
        let v = self.relative_velocity(ctx);
        let mut qd = [0.0; 6];
        for i in 0..6 {
            if self.fixed[i] || !self.dirs[i].nonlinear {
                continue;
            }
            let spec = &self.dirs[i];
            let c = spec.damping.unwrap_or(0.0);
            let a = spec.damping_exponent.unwrap_or(1.0);
            let eps = 1e-9;
            let r2 = v[i] * v[i] + eps * eps;
            qd[i] = c * v[i] * r2.powf((a - 1.0) * 0.5);
        }
        let f_local = [
            -qd[0], -qd[1], -qd[2], -qd[3], -qd[4], -qd[5], qd[0], qd[1], qd[2], qd[3], qd[4],
            qd[5],
        ];
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let mut out = vec![0.0; 12];
        for i in 0..12 {
            let mut s = 0.0;
            for j in 0..12 {
                s += t[j][i] * f_local[j];
            }
            out[i] = s;
        }
        Ok(out)
    }

    fn tangent_damping(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if !matches!(self.law_type, LinkLawType::Damper) {
            return Ok(vec![0.0; 144]);
        }
        self.validate()?;
        let v = self.relative_velocity(ctx);
        let mut c6 = [0.0; 36];
        for i in 0..6 {
            if self.fixed[i] || !self.dirs[i].nonlinear {
                continue;
            }
            let spec = &self.dirs[i];
            let c = spec.damping.unwrap_or(0.0);
            let a = spec.damping_exponent.unwrap_or(1.0);
            let eps = 1e-9;
            let r2 = v[i] * v[i] + eps * eps;
            let p = (a - 1.0) * 0.5;
            let kt = c * (r2.powf(p) + (a - 1.0) * v[i] * v[i] * r2.powf(p - 1.0));
            c6[i * 6 + i] = kt;
        }
        let k_local = Self::e0_matrix(&c6);
        let r = self.frame(ctx);
        let t = block_diag_transform_12(&r);
        let f = [0.0; 12];
        Ok(transform_stiffness_and_force_12(&k_local, &f, &t).0)
    }

    fn set_trial(&self, ctx: &ElemCtx) -> Result<()> {
        let _ = self.eval(ctx)?;
        self.trial_active.set(true);
        Ok(())
    }

    fn commit(&self) {
        let mut st = self.state.borrow_mut();
        let trial = st.trial.clone();
        if !trial.has {
            return;
        }
        let mut committed = trial.clone();
        // 累计耗能（外力功的梯形积分；对弹性本构净功为 0；循环滞回应为正）。
        let mut total_work = 0.0;
        for i in 0..6 {
            let old = &st.committed.scalars[i];
            let dd = trial.d[i] - old.d_prev;
            let w = 0.5 * (trial.q[i] + old.q_prev) * dd;
            committed.scalars[i].d_prev = trial.d[i];
            committed.scalars[i].q_prev = trial.q[i];
            committed.scalars[i].energy = old.energy + w;
            total_work += w;
        }
        let dd0 = trial.d[1] - st.committed.plane.d_prev[0];
        let dd1 = trial.d[2] - st.committed.plane.d_prev[1];
        let w = 0.5
            * ((trial.q[1] + st.committed.plane.q_prev[0]) * dd0
                + (trial.q[2] + st.committed.plane.q_prev[1]) * dd1);
        committed.plane.d_prev = [trial.d[1], trial.d[2]];
        committed.plane.q_prev = [trial.q[1], trial.q[2]];
        committed.plane.energy = st.committed.plane.energy + w;
        let _ = total_work;
        st.committed = committed;
        st.trial = st.committed.clone();
    }

    fn revert(&self) {
        let mut st = self.state.borrow_mut();
        st.trial = st.committed.clone();
    }

    fn reset(&self) {
        let mut st = self.state.borrow_mut();
        st.committed = TrialState::default();
        st.trial = TrialState::default();
        st.velocity = [0.0; 12];
        self.trial_active.set(false);
    }

    /// 6 个局部方向各 5 个标量（`p/ z/ d_prev/ q_prev/ energy`）+ 双轴面状态 7 个
    /// 标量，共 37 个 f64。
    ///
    /// `committed.d/q/k` 全部是当前构形的派生量（下一次 `set_trial` 会重算），
    /// 不保存；速度由时程结果单独给出，也不属于路径状态。
    fn export_stage_state(&self) -> Option<Vec<f64>> {
        let st = self.state.borrow();
        let committed = &st.committed;
        let mut values = Vec::with_capacity(37);
        for scalar in &committed.scalars {
            values.push(scalar.p);
            values.push(scalar.z);
            values.push(scalar.d_prev);
            values.push(scalar.q_prev);
            values.push(scalar.energy);
        }
        values.extend_from_slice(&committed.plane.p);
        values.extend_from_slice(&committed.plane.d_prev);
        values.extend_from_slice(&committed.plane.q_prev);
        values.push(committed.plane.energy);
        Some(values)
    }

    fn import_stage_state(&self, state: &[f64]) -> Result<()> {
        if state.len() != 37 {
            return Err(FemError::Dimension(format!(
                "nonlinear link {} 的内变量状态长度应为 37（6×5 标量 + 双轴面 7），实际 {}",
                self.id,
                state.len()
            )));
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "nonlinear link {} 的内变量状态含非有限值",
                self.id
            )));
        }
        let mut scalars: [ScalarState; 6] = std::array::from_fn(|_| ScalarState::default());
        for (i, scalar) in scalars.iter_mut().enumerate() {
            let base = i * 5;
            scalar.p = state[base];
            scalar.z = state[base + 1];
            scalar.d_prev = state[base + 2];
            scalar.q_prev = state[base + 3];
            scalar.energy = state[base + 4];
        }
        let plane_base = 30;
        let plane = PlaneState {
            p: [state[plane_base], state[plane_base + 1]],
            d_prev: [state[plane_base + 2], state[plane_base + 3]],
            q_prev: [state[plane_base + 4], state[plane_base + 5]],
            energy: state[plane_base + 6],
        };
        let imported = TrialState {
            has: true,
            d: [0.0; 6],
            q: [0.0; 6],
            k: [0.0; 36],
            scalars,
            plane,
            n_vertical: 0.0,
            plane_active: false,
        };
        let mut st = self.state.borrow_mut();
        st.committed = imported.clone();
        st.trial = imported;
        st.velocity = [0.0; 12];
        // 导入的是已提交状态；下一次非线性求解/恢复会调用 set_trial，
        // 若提前走 tangent 也应从这份状态重新评估，而不是误用线性有效刚度。
        self.trial_active.set(true);
        Ok(())
    }

    fn clear_staged_state(&self) {
        self.reset();
    }

    fn local_end_forces(&self, ctx: &ElemCtx, f_global: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if f_global.len() != 12 {
            return Err(FemError::Dimension(format!(
                "nonlinear_link {}: local_end_forces 输入长度 {} ≠ 12",
                self.id,
                f_global.len()
            )));
        }
        Ok(self.transform_force(ctx, f_global))
    }

    fn lumped_mass(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        let mut m = vec![0.0; ctx.dof_index.len()];
        if self.mass != 0.0 {
            let half = 0.5 * self.mass;
            for i in [0usize, 1, 2, 6, 7, 8] {
                m[i] += half;
            }
        }
        if self.rot_inertia.iter().any(|&v| v != 0.0) {
            let r = self.frame(ctx);
            for g in 0..3 {
                let mut ig = 0.0;
                for a in 0..3 {
                    ig += r[a][g] * r[a][g] * self.rot_inertia[a];
                }
                let half = 0.5 * ig;
                m[3 + g] += half;
                m[9 + g] += half;
            }
        }
        Ok(m)
    }

    fn self_weight(&self, ctx: &ElemCtx, g: f64) -> Result<Vec<f64>> {
        let mut f = vec![0.0; ctx.dof_index.len()];
        if g != 0.0 && self.weight != 0.0 {
            let half = 0.5 * self.weight * g.signum();
            f[2] -= half;
            f[8] -= half;
        }
        Ok(f)
    }

    fn staged_supported(&self) -> bool {
        false
    }

    fn geometric_stiffness(&self, ctx: &ElemCtx) -> Result<Vec<f64>> {
        if ctx.dof_index.len() != 12 {
            return Err(FemError::Dimension(format!(
                "nonlinear link {} 需要 12 个自由度，实际 {}",
                self.id,
                ctx.dof_index.len()
            )));
        }
        Ok(vec![0.0; 144])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_elastic(k: f64) -> DirectionSpec {
        DirectionSpec {
            effective_stiffness: k,
            nonlinear: true,
            stiffness: Some(k),
            ..Default::default()
        }
    }

    fn ctx<'a>(coords: &'a [[f64; 3]], u: &'a [f64], dof_index: &'a [usize]) -> ElemCtx<'a> {
        ElemCtx {
            coords,
            u,
            dof_index,
        }
    }

    fn make_link(law: LinkLawType, spec: DirectionSpec) -> NonlinearLink {
        let dirs: [DirectionSpec; 6] = std::array::from_fn(|_| spec.clone());
        NonlinearLink::new(1, 1, 2, law, dirs)
    }

    #[test]
    fn gap_only_compresses() {
        let mut spec = spec_elastic(1000.0);
        spec.opening = 0.01;
        let link = make_link(LinkLawType::Gap, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        // 拉伸 0.02：开口 0.01，拉力应为 0
        u[6] = 0.02;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!(f.iter().all(|v| v.abs() < 1e-12));
        // 压缩 0.02：闭合量 = 0.02 - 0.01 = 0.01
        u[6] = -0.02;
        link.reset();
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[0] - 10.0).abs() < 1e-9, "f0={}", f[0]);
        assert!((f[6] + 10.0).abs() < 1e-9, "f6={}", f[6]);
    }

    #[test]
    fn kinematic_unload_reload_hysteresis() {
        let mut spec = spec_elastic(1000.0);
        spec.yield_strength = Some(10.0);
        spec.post_yield_ratio = Some(0.1);
        let link = make_link(LinkLawType::MultiLinearPlastic, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        // 加载到 0.05：k=1000, Fy=10 => 屈服位移 0.01；力 = 10 + 0.1*1000*(0.05-0.01)=14
        let mut u = vec![0.0; 12];
        u[6] = 0.05;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[6] - 14.0).abs() < 1e-9, "加载 f={}", f[6]);
        link.commit();
        // 卸载到 0.02：斜率应为 k=1000 => ΔF = 1000*(0.02-0.05)=-30 => F=-16
        u[6] = 0.045;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[6] - 9.0).abs() < 1e-9, "卸载 f={}", f[6]);
    }

    #[test]
    fn wen_yield_saturates() {
        let mut spec = spec_elastic(1000.0);
        spec.yield_strength = Some(10.0);
        spec.post_yield_ratio = Some(0.2);
        spec.yield_exponent = Some(1.0);
        let link = make_link(LinkLawType::PlasticWen, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        // du = 0 初始态：切线必须等于弹性刚度 k = 1000（即便 alpha = 0 也不奇异）
        let c0 = ctx(&coords, &u, &dof);
        link.set_trial(&c0).unwrap();
        let (k0, f0) = link.tangent(&c0).unwrap();
        assert!(f0[6].abs() < 1e-12);
        assert!(
            (k0[6 * 12 + 6] - 1000.0).abs() < 1e-9,
            "k0={}",
            k0[6 * 12 + 6]
        );

        // 单步大位移 d = 0.05（dc = 5, n = 1）：向后欧拉精确解 z = 5/6
        u[6] = 0.05;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (k1, f) = link.tangent(&c).unwrap();
        let expected_1step = 0.2 * 1000.0 * 0.05 + 0.8 * 10.0 * (5.0 / 6.0);
        assert!(
            (f[6] - expected_1step).abs() < 1e-9,
            "wen 1-step f={} expected={expected_1step}",
            f[6]
        );
        // 有限差分校验一致切线
        let eps = 1e-7;
        u[6] = 0.05 + eps;
        let (_, fp) = link.tangent(&ctx(&coords, &u, &dof)).unwrap();
        u[6] = 0.05 - eps;
        let (_, fm) = link.tangent(&ctx(&coords, &u, &dof)).unwrap();
        let fd_kt = (fp[6] - fm[6]) / (2.0 * eps);
        assert!(
            (k1[6 * 12 + 6] - fd_kt).abs() < 1e-5,
            "wen kt={} fd={fd_kt}",
            k1[6 * 12 + 6]
        );

        // 多子步收敛至连续 ODE 解析解 z(5·dy) = 1 - e^-5 ≈ 0.99326
        link.reset();
        for s in 1..=200 {
            u[6] = 0.05 * (s as f64 / 200.0);
            let cs = ctx(&coords, &u, &dof);
            link.set_trial(&cs).unwrap();
            link.commit();
        }
        let (_, f_multi) = link.tangent(&ctx(&coords, &u, &dof)).unwrap();
        let analytic = 0.2 * 1000.0 * 0.05 + 0.8 * 10.0 * (1.0 - (-5.0f64).exp());
        assert!(
            (f_multi[6] - analytic).abs() < 0.05,
            "wen multi-step f={f_multi:?} analytic={analytic}"
        );
    }

    #[test]
    fn eval_plane_tangent_matches_finite_difference() {
        let mut spec = spec_elastic(1000.0);
        spec.yield_strength = Some(10.0);
        spec.post_yield_ratio = Some(0.1);
        let link = make_link(LinkLawType::RubberIsolator, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        // 先沿 U2 屈服并 commit，再施加非径向 U2+U3 加载
        u[7] = 0.03;
        link.set_trial(&ctx(&coords, &u, &dof)).unwrap();
        link.commit();
        u[7] = 0.04;
        u[8] = 0.05;
        link.set_trial(&ctx(&coords, &u, &dof)).unwrap();
        let (kt, _) = link.tangent(&ctx(&coords, &u, &dof)).unwrap();
        let eps = 1e-7;
        for (j, dof_j) in [7usize, 8usize].iter().enumerate() {
            let mut up = u.clone();
            let mut um = u.clone();
            up[*dof_j] += eps;
            um[*dof_j] -= eps;
            let (_, fp) = link.tangent(&ctx(&coords, &up, &dof)).unwrap();
            let (_, fm) = link.tangent(&ctx(&coords, &um, &dof)).unwrap();
            for (i, dof_i) in [7usize, 8usize].iter().enumerate() {
                let fd = (fp[*dof_i] - fm[*dof_i]) / (2.0 * eps);
                let an = kt[dof_i * 12 + dof_j];
                assert!(
                    (an - fd).abs() < 1e-4,
                    "plane tangent ({i},{j}) an={an} fd={fd}"
                );
            }
        }
    }

    #[test]
    fn friction_isolator_uplift_releases_tension_and_shear() {
        let mut plane = spec_elastic(10000.0);
        plane.radius = Some(2.0);
        plane.friction_slow = Some(0.2);
        plane.friction_fast = Some(0.2);
        let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
        dirs[0].effective_stiffness = 1000.0;
        dirs[0].stiffness = Some(1000.0);
        dirs[0].uplift = true;
        dirs[0].uplift_clearance = 0.002;
        dirs[1] = plane.clone();
        dirs[2] = plane;
        let link =
            NonlinearLink::new(1, 1, 2, LinkLawType::FrictionIsolator, dirs).with_weight(1000.0);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        // 提离超过 clearance=0.002m：竖向拉力为 0，水平剪切力与切线均为 0
        u[6] = 0.005;
        u[7] = 0.05;
        link.set_trial(&ctx(&coords, &u, &dof)).unwrap();
        let (k, f) = link.tangent(&ctx(&coords, &u, &dof)).unwrap();
        assert!(f[6].abs() < 1e-12, "uplift vertical f6={}", f[6]);
        assert!(f[7].abs() < 1e-12, "uplift shear f7={}", f[7]);
        assert!(
            k[7 * 12 + 7].abs() < 1e-12,
            "uplift tangent k77={}",
            k[7 * 12 + 7]
        );
    }

    #[test]
    fn multi_linear_elastic_accepts_symmetric_stiffening_and_softening() {
        for pts in [
            vec![
                CurvePoint {
                    displacement: -2.0,
                    force: -30.0,
                },
                CurvePoint {
                    displacement: -1.0,
                    force: -10.0,
                },
                CurvePoint {
                    displacement: 0.0,
                    force: 0.0,
                },
                CurvePoint {
                    displacement: 1.0,
                    force: 10.0,
                },
                CurvePoint {
                    displacement: 2.0,
                    force: 30.0,
                },
            ],
            vec![
                CurvePoint {
                    displacement: -2.0,
                    force: -15.0,
                },
                CurvePoint {
                    displacement: -1.0,
                    force: -10.0,
                },
                CurvePoint {
                    displacement: 0.0,
                    force: 0.0,
                },
                CurvePoint {
                    displacement: 1.0,
                    force: 10.0,
                },
                CurvePoint {
                    displacement: 2.0,
                    force: 15.0,
                },
            ],
        ] {
            let spec = DirectionSpec {
                nonlinear: true,
                curve: pts,
                ..Default::default()
            };
            let link = make_link(LinkLawType::MultiLinearElastic, spec);
            link.validate().unwrap();
        }
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn damper_zero_velocity_static_is_zero() {
        let mut spec = DirectionSpec::default();
        spec.nonlinear = true;
        spec.damping = Some(100.0);
        spec.damping_exponent = Some(1.0);
        let link = make_link(LinkLawType::Damper, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let u = vec![0.0; 12];
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!(f.iter().all(|v| v.abs() < 1e-12));
        // 速度 2 m/s => F = 200
        link.set_velocity(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let df = link.damping_force(&c).unwrap();
        assert!((df[0] + 200.0).abs() < 1e-6, "damping force {}", df[0]);
    }

    #[test]
    fn rubber_plane_yield_is_biaxial() {
        let mut spec = spec_elastic(1000.0);
        spec.yield_strength = Some(10.0);
        spec.post_yield_ratio = Some(0.1);
        let link = make_link(LinkLawType::RubberIsolator, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        u[7] = 0.006;
        u[8] = 0.006;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        let mag = (f[7] * f[7] + f[8] * f[8]).sqrt();
        // 径向：|u|=sqrt(2)*0.006 < dy=0.01 => 弹性 F=1000*|u| = 8.49
        assert!(
            (mag - 1000.0 * 0.006 * 2.0f64.sqrt()).abs() < 1e-6,
            "mag={mag}"
        );
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn multi_linear_elastic_interpolates_curve() {
        let mut spec = DirectionSpec::default();
        spec.nonlinear = true;
        spec.curve = vec![
            CurvePoint {
                displacement: 0.0,
                force: 0.0,
            },
            CurvePoint {
                displacement: 0.01,
                force: 10.0,
            },
            CurvePoint {
                displacement: 0.02,
                force: 25.0,
            },
        ];
        let link = make_link(LinkLawType::MultiLinearElastic, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        u[6] = 0.015;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[6] - 17.5).abs() < 1e-9, "f={}", f[6]);
    }

    #[test]
    fn hook_only_tensions() {
        let mut spec = spec_elastic(1000.0);
        spec.opening = 0.01;
        let link = make_link(LinkLawType::Hook, spec);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        u[6] = 0.02;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        // d=0.02, opening=0.01 → 拉力 k*(0.02-0.01)=10（节点2 端 +10）
        assert!((f[6] - 10.0).abs() < 1e-9, "f6={}", f[6]);
        u[6] = -0.02;
        link.reset();
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!(f.iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn friction_pendulum_yields_at_mu_n() {
        let mut plane = spec_elastic(10000.0);
        plane.yield_strength = None;
        plane.radius = Some(2.0);
        plane.friction_slow = Some(0.2);
        plane.friction_fast = Some(0.2);
        plane.rate_parameter = Some(0.0);
        let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
        dirs[1] = plane.clone();
        dirs[2] = plane;
        let link =
            NonlinearLink::new(1, 1, 2, LinkLawType::FrictionIsolator, dirs).with_weight(1000.0);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        // 小位移：弹性 F = k*d
        u[7] = 0.001;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        assert!((f[7] - 10.0).abs() < 1e-6, "elastic f7={}", f[7]);
        // 大位移：屈服力 μN = 0.2*1000 = 200，之后按 N/R=500 增长
        u[7] = 0.1;
        link.reset();
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        // 弹性预测 1000 > 200 → 屈服：F ≈ 200 + 500*(0.1 - 0.02) = 240
        assert!((f[7] - 240.0).abs() < 1e-6, "yield f7={}", f[7]);
    }

    #[test]
    fn tc_friction_isolator_caps_tension() {
        let mut plane = spec_elastic(10000.0);
        plane.radius = Some(2.0);
        plane.friction_slow = Some(0.2);
        plane.friction_fast = Some(0.2);
        plane.rate_parameter = Some(0.0);
        let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
        dirs[0].effective_stiffness = 1000.0;
        dirs[0].stiffness = Some(1000.0);
        dirs[0].tension_stiffness = Some(500.0);
        dirs[0].tension_yield_strength = Some(20.0);
        dirs[1] = plane.clone();
        dirs[2] = plane;
        let link =
            NonlinearLink::new(1, 1, 2, LinkLawType::TcFrictionIsolator, dirs).with_weight(1000.0);
        let coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let dof: Vec<usize> = (0..12).collect();
        let mut u = vec![0.0; 12];
        u[6] = 0.1;
        let c = ctx(&coords, &u, &dof);
        link.set_trial(&c).unwrap();
        let (_, f) = link.tangent(&c).unwrap();
        // 受拉：k=500, d=0.1 → 预测 50，屈服强度 20 ⇒ 20
        assert!((f[6] - 20.0).abs() < 1e-9, "tension f6={}", f[6]);
    }
}
