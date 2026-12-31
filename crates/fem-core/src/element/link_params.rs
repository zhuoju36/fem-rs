//! **Link 参数 JSON 解析（serde）**：`addLinkEx` / `addNonlinearLink` 的共享
//! 参数结构。wasm 与 sidecar v2 均通过本模块把 JSON 转成内核单元，保证两套
//! 接口字段口径一致。

use serde::Deserialize;

use super::link_extended::{FrequencyDependent, LinkEx};
use super::link_nonlinear::{
    CurvePoint, DirectionSpec, HysteresisKind, LinkLawType, NonlinearLink,
};
use crate::error::{FemError, Result};

/// 局部轴输入：`[[x,y,z],[x,y,z],[x,y,z]]` 或 9 个数的扁平数组。
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AxesInput {
    Rows([[f64; 3]; 3]),
    Flat([f64; 9]),
}

impl AxesInput {
    fn rows(&self) -> [[f64; 3]; 3] {
        match self {
            AxesInput::Rows(r) => *r,
            AxesInput::Flat(v) => [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]],
        }
    }
}

/// 固定自由度输入：`[bool;6]`、索引数组或 `"U1"` 等名称数组。
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum FixedInput {
    Bools([bool; 6]),
    Indices(Vec<u32>),
    Names(Vec<String>),
}

impl FixedInput {
    fn flags(&self) -> Result<[bool; 6]> {
        let mut f = [false; 6];
        match self {
            FixedInput::Bools(b) => return Ok(*b),
            FixedInput::Indices(v) => {
                for i in v {
                    let i = *i as usize;
                    if i >= 6 {
                        return Err(FemError::Invalid(format!("fixed 自由度索引 {i} 超出 0..5")));
                    }
                    f[i] = true;
                }
            }
            FixedInput::Names(v) => {
                for name in v {
                    let i = match name.as_str() {
                        "U1" => 0,
                        "U2" => 1,
                        "U3" => 2,
                        "R1" => 3,
                        "R2" => 4,
                        "R3" => 5,
                        other => {
                            return Err(FemError::Invalid(format!(
                                "fixed 方向 '{other}' 无效；应为 U1/U2/U3/R1/R2/R3"
                            )))
                        }
                    };
                    f[i] = true;
                }
            }
        }
        Ok(f)
    }
}

/// 频变属性 JSON。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FrequencyDependentParams {
    /// 频率点（Hz，严格升序）
    pub frequencies: Vec<f64>,
    /// 每个频率的 6×6 刚度（行主序 36）
    pub stiffness: Vec<Vec<f64>>,
    /// 每个频率的 6×6 阻尼（行主序 36）
    pub damping: Vec<Vec<f64>>,
}

impl FrequencyDependentParams {
    fn into_core(self) -> Result<FrequencyDependent> {
        let stiffness = self
            .stiffness
            .into_iter()
            .map(|v| vec36(v, "frequencyDependent.stiffness"))
            .collect::<Result<Vec<[f64; 36]>>>()?;
        let damping = self
            .damping
            .into_iter()
            .map(|v| vec36(v, "frequencyDependent.damping"))
            .collect::<Result<Vec<[f64; 36]>>>()?;
        Ok(FrequencyDependent {
            frequencies: self.frequencies,
            stiffness,
            damping,
        })
    }
}

fn vec36(v: Vec<f64>, what: &str) -> Result<[f64; 36]> {
    if v.len() != 36 {
        return Err(FemError::Invalid(format!(
            "{what} 必须恰有 36 个数，实际 {}",
            v.len()
        )));
    }
    let mut out = [0.0; 36];
    out.copy_from_slice(&v);
    Ok(out)
}

/// `addLinkEx` 的 `paramsJson`。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LinkExParams {
    /// 6 对角刚度
    #[serde(default)]
    pub k: Option<[f64; 6]>,
    /// 6 对角阻尼
    #[serde(default)]
    pub c: Option<[f64; 6]>,
    /// Link Angle（弧度）
    #[serde(default)]
    pub beta: Option<f64>,
    /// 显式局部轴
    #[serde(default)]
    pub axes: Option<AxesInput>,
    /// 平动质量
    #[serde(default)]
    pub mass: Option<f64>,
    /// 转动惯量
    #[serde(default)]
    pub rot_inertia: Option<[f64; 3]>,
    /// 总自重
    #[serde(default)]
    pub weight: Option<f64>,
    /// P-Delta 四项 `[PDM2I, PDM2J, PDM3I, PDM3J]`
    #[serde(default)]
    pub p_delta: Option<[f64; 4]>,
    /// 6×6 局部耦合刚度
    #[serde(default)]
    pub coupled_stiffness: Option<Vec<f64>>,
    /// 6×6 局部耦合阻尼
    #[serde(default)]
    pub coupled_damping: Option<Vec<f64>>,
    /// 被固结的相对自由度
    #[serde(default)]
    pub fixed: Option<FixedInput>,
    /// 频变属性
    #[serde(default)]
    pub frequency_dependent: Option<FrequencyDependentParams>,
}

impl LinkExParams {
    /// 解析 JSON 字符串。
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|e| FemError::Invalid(format!("LinkEx 参数 JSON 解析失败：{e}")))
    }

    /// 构造内核 `LinkEx`（并校验）。
    pub fn build(self, id: u32, n1: u32, n2: u32) -> Result<LinkEx> {
        let mut link = LinkEx::new(id, n1, n2, self.k.unwrap_or([0.0; 6]));
        if let Some(c) = self.c {
            link = link.with_damping(c);
        }
        if let Some(beta) = self.beta {
            link = link.with_beta(beta);
        }
        if let Some(mass) = self.mass {
            link = link.with_mass(mass);
        }
        if let Some(r) = self.rot_inertia {
            link = link.with_rot_inertia(r);
        }
        if let Some(w) = self.weight {
            link = link.with_weight(w);
        }
        if let Some(p) = self.p_delta {
            link = link.with_p_delta(p);
        }
        if let Some(k) = self.coupled_stiffness {
            link = link.with_coupled_stiffness(vec36(k, "coupledStiffness")?);
        }
        if let Some(c) = self.coupled_damping {
            link = link.with_coupled_damping(vec36(c, "coupledDamping")?);
        }
        if let Some(f) = self.fixed {
            link = link.with_fixed(f.flags()?);
        }
        if let Some(ax) = self.axes {
            let rows = ax.rows();
            validate_axes_rows_3(&rows)?;
            link = link.with_axes(rows[0], rows[1])?;
        }
        if let Some(fd) = self.frequency_dependent {
            link = link.with_frequency_dependent(fd.into_core()?);
        }
        link.validate()?;
        Ok(link)
    }
}

/// 折线点 JSON。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CurvePointDto {
    /// 位移
    pub displacement: f64,
    /// 力
    pub force: f64,
}

/// 方向属性 JSON（字段名与共享契约 `LinkDirectionalProps` 一致）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DirectionPropsDto {
    /// 固定
    #[serde(default)]
    pub fixed: Option<bool>,
    /// 有效刚度
    #[serde(default)]
    pub effective_stiffness: Option<f64>,
    /// 有效阻尼
    #[serde(default)]
    pub effective_damping: Option<f64>,
    /// 非线性
    #[serde(default)]
    pub nonlinear: Option<bool>,
    /// 初始/弹性刚度
    #[serde(default)]
    pub stiffness: Option<f64>,
    /// Damper 系数
    #[serde(default)]
    pub damping: Option<f64>,
    /// Damper 指数
    #[serde(default)]
    pub damping_exponent: Option<f64>,
    /// 曲线
    #[serde(default)]
    pub curve: Option<Vec<CurvePointDto>>,
    /// 滞后模型
    #[serde(default)]
    pub hysteresis: Option<String>,
    /// 初始开口
    #[serde(default)]
    pub opening: Option<f64>,
    /// 屈服强度
    #[serde(default)]
    pub yield_strength: Option<f64>,
    /// 屈服后刚度比
    #[serde(default)]
    pub post_yield_stiffness_ratio: Option<f64>,
    /// Wen 屈服指数
    #[serde(default)]
    pub yield_exponent: Option<f64>,
    /// 刚度退化
    #[serde(default)]
    pub stiffness_degradation: Option<f64>,
    /// 强度退化
    #[serde(default)]
    pub strength_degradation: Option<f64>,
    /// 摩擦摆半径
    #[serde(default)]
    pub radius: Option<f64>,
    /// 慢速摩擦系数
    #[serde(default)]
    pub friction_coefficient_slow: Option<f64>,
    /// 快速摩擦系数
    #[serde(default)]
    pub friction_coefficient_fast: Option<f64>,
    /// 速率参数
    #[serde(default)]
    pub rate_parameter: Option<f64>,
    /// 抗拔
    #[serde(default)]
    pub uplift: Option<bool>,
    /// 抗拔间隙
    #[serde(default)]
    pub uplift_clearance: Option<f64>,
    /// T/C 受拉刚度
    #[serde(default)]
    pub tension_stiffness: Option<f64>,
    /// T/C 受拉屈服强度
    #[serde(default)]
    pub tension_yield_strength: Option<f64>,
}

impl DirectionPropsDto {
    #[allow(clippy::field_reassign_with_default)]
    fn into_spec(self) -> Result<DirectionSpec> {
        let mut spec = DirectionSpec::default();
        spec.effective_stiffness = self.effective_stiffness.unwrap_or(0.0);
        spec.effective_damping = self.effective_damping.unwrap_or(0.0);
        spec.fixed = self.fixed.unwrap_or(false);
        spec.nonlinear = self.nonlinear.unwrap_or(false);
        spec.stiffness = self.stiffness;
        spec.damping = self.damping;
        spec.damping_exponent = self.damping_exponent;
        spec.curve = self
            .curve
            .unwrap_or_default()
            .into_iter()
            .map(|p| CurvePoint {
                displacement: p.displacement,
                force: p.force,
            })
            .collect();
        spec.hysteresis = match self.hysteresis.as_deref() {
            Some(s) => HysteresisKind::parse(s)?,
            None => HysteresisKind::Kinematic,
        };
        spec.opening = self.opening.unwrap_or(0.0);
        spec.yield_strength = self.yield_strength;
        spec.post_yield_ratio = self.post_yield_stiffness_ratio;
        spec.yield_exponent = self.yield_exponent;
        spec.stiffness_degradation = self.stiffness_degradation.unwrap_or(0.0);
        spec.strength_degradation = self.strength_degradation.unwrap_or(0.0);
        spec.radius = self.radius;
        spec.friction_slow = self.friction_coefficient_slow;
        spec.friction_fast = self.friction_coefficient_fast;
        spec.rate_parameter = self.rate_parameter;
        spec.uplift = self.uplift.unwrap_or(false);
        spec.uplift_clearance = self.uplift_clearance.unwrap_or(0.0);
        spec.tension_stiffness = self.tension_stiffness;
        spec.tension_yield_strength = self.tension_yield_strength;
        Ok(spec)
    }
}

/// `addNonlinearLink` 的 `paramsJson`（`type` 单独传）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NonlinearLinkParams {
    /// 方向属性（键 `U1`..`R3`）
    #[serde(default)]
    pub directions: std::collections::BTreeMap<String, DirectionPropsDto>,
    /// 平动质量
    #[serde(default)]
    pub mass: Option<f64>,
    /// 转动惯量
    #[serde(default)]
    pub rot_inertia: Option<[f64; 3]>,
    /// Link Angle
    #[serde(default)]
    pub beta: Option<f64>,
    /// 显式局部轴
    #[serde(default)]
    pub axes: Option<AxesInput>,
    /// P-Delta 四项
    #[serde(default)]
    pub p_delta: Option<[f64; 4]>,
    /// 总自重
    #[serde(default)]
    pub weight: Option<f64>,
}

impl NonlinearLinkParams {
    /// 解析 JSON 字符串。
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|e| FemError::Invalid(format!("NonlinearLink 参数 JSON 解析失败：{e}")))
    }

    /// 构造内核 `NonlinearLink`（并校验）。
    pub fn build(self, id: u32, n1: u32, n2: u32, law_type: LinkLawType) -> Result<NonlinearLink> {
        let mut dirs: [DirectionSpec; 6] = std::array::from_fn(|_| DirectionSpec::default());
        for (key, dto) in self.directions {
            let dof = match key.as_str() {
                "U1" => 0,
                "U2" => 1,
                "U3" => 2,
                "R1" => 3,
                "R2" => 4,
                "R3" => 5,
                other => {
                    return Err(FemError::Invalid(format!(
                        "directions 键 '{other}' 无效；应为 U1/U2/U3/R1/R2/R3"
                    )))
                }
            };
            dirs[dof] = dto.into_spec()?;
        }
        let mut link = NonlinearLink::new(id, n1, n2, law_type, dirs);
        if let Some(beta) = self.beta {
            link = link.with_beta(beta);
        }
        if let Some(mass) = self.mass {
            link = link.with_mass(mass);
        }
        if let Some(r) = self.rot_inertia {
            link = link.with_rot_inertia(r);
        }
        if let Some(w) = self.weight {
            link = link.with_weight(w);
        }
        if let Some(p) = self.p_delta {
            link = link.with_p_delta(p);
        }
        if let Some(ax) = self.axes {
            let rows = ax.rows();
            validate_axes_rows_3(&rows)?;
            link = link.with_axes(rows[0], rows[1])?;
        }
        link.validate()?;
        Ok(link)
    }
}

/// 校验 JSON 传入的 3×3 局部轴矩阵（不静默丢弃第 3 行）：
/// 所有分量必须有限、3 行均为非零向量且构成右手系（第 3 行与前两行叉积同向）。
fn validate_axes_rows_3(rows: &[[f64; 3]; 3]) -> Result<()> {
    for (i, row) in rows.iter().enumerate() {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Invalid(format!(
                "link 局部轴 axes[{i}] 包含非有限值"
            )));
        }
    }
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let nu = norm(rows[0]);
    let nv = norm(rows[1]);
    let nw = norm(rows[2]);
    if nu <= 1e-300 || nv <= 1e-300 || nw <= 1e-300 {
        return Err(FemError::Invalid("link 局部轴 axes 包含零向量".into()));
    }
    let u = [rows[0][0] / nu, rows[0][1] / nu, rows[0][2] / nu];
    let v = [rows[1][0] / nv, rows[1][1] / nv, rows[1][2] / nv];
    let w = [rows[2][0] / nw, rows[2][1] / nw, rows[2][2] / nw];
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let nc = norm(cross);
    if nc <= 1e-12 {
        return Err(FemError::Invalid(
            "link 局部轴 axes[0] 与 axes[1] 共线".into(),
        ));
    }
    let w_expected = [cross[0] / nc, cross[1] / nc, cross[2] / nc];
    let align = w_expected[0] * w[0] + w_expected[1] * w[1] + w_expected[2] * w[2];
    if align < 0.999 {
        return Err(FemError::Invalid(format!(
            "link 局部轴 axes[2] 与 axes[0]×axes[1] 不一致或为左手系（对齐度 {align}）"
        )));
    }
    Ok(())
}

/// 供 sidecar/wasm 统一检查 direction 对象中的未知字段等（保留公开类型）。
pub use DirectionPropsDto as LinkDirectionPropsDto;
