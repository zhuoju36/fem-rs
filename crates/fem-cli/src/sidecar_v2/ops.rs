//! 协议 v2 的**模型程序**：`model.extend` 里的 op → `fem-core` 操作。
//!
//! 设计口径（`bio/docs/plans/femrs-sidecar-protocol-v2.md` §3.6）：
//!
//! * op 名与参数名**逐方法对应** `FemrsModel` / `FemrsStagedModel`，sidecar 只做薄分发，
//!   不实现 Bio 的工况 / 组合 / 荷载折算逻辑；
//! * **顺序即语义**：按数组顺序施加，服务端不重排；
//! * 未知 op、未知参数、缺必填参数一律失败并定位到 `op` / `opIndex`；
//! * 内核不支持的参数（如共旋单元的 hinge/udl/density）由内核自身显式报错，
//!   这里只转发，不静默丢弃。
//!
//! 反向兼容说明：内核里 `truss` / `frame2d` 不是 BiO 元素词表的一部分，但
//! `FemrsModel` 有这两个入口；本模块同时支持它们（见 `capabilities.elements`
//! 的说明——BiO 词表只声明 22 种）。

use fem_core::analysis::{FactoredSystem, Loads};
use fem_core::element::cable::Cable;
use fem_core::element::catenary::{
    CatenaryCable, CatenaryLineLoad, CatenaryLoadFrame, CatenaryPointLoad,
};
use fem_core::element::continuum::{Hex8, Tet4};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::{Frame3D, Releases3D, SHEAR_FACTOR_RECT};
use fem_core::element::frame3d_corotational::Frame3DCorotational;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::hex8_j2::Hex8J2;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::link::Link;
use fem_core::element::link_nonlinear::LinkLawType;
use fem_core::element::link_params::{LinkExParams, NonlinearLinkParams};
use fem_core::element::plate_membrane::{Membrane3, Membrane4, Plate3, Plate4};
use fem_core::element::plate_membrane_corotational::{
    Membrane3Corotational, Membrane4Corotational, Plate3Corotational, Plate4Corotational,
};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell3_corotational::Shell3Corotational;
use fem_core::element::shell4::Shell4;
use fem_core::element::shell4_corotational::Shell4Corotational;
use fem_core::element::tension_membrane::TensionMembrane4;
use fem_core::element::truss::Truss;
use fem_core::element::truss_corotational::TrussCorotational;
use fem_core::element::truss_plastic::TrussPlastic;
use fem_core::element::Element;
use fem_core::material::{BimodularElastic1D, Orthotropic2D, Orthotropic3D};
use fem_core::model::{DofRef, Model};
use fem_core::transient::{GroundMotion, LoadPattern, TimeSeries};
use fem_core::FemError;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;

// ===========================================================================
// 正交各向异性 / 双模量（orthotropic，v2 parity with wasm / v1 ElementSpec）
// ===========================================================================

/// 与 v1 `Ortho2dSpec` 逐字段同义（camelCase）的**创建期**二维正交材料参数。
///
/// 用于 `add*` 的 `ortho` 字段（与 v1 `ElementSpec` 的 `ortho` 语义一致）；
/// 独立的 `setElementOrthotropic2D` 使用 wasm 的扁平参数（`matAngleRad` 等）。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Ortho2dSpec {
    e1: f64,
    e2: f64,
    nu12: f64,
    g12: f64,
    #[serde(default)]
    mat_angle: f64,
    #[serde(default)]
    e3: Option<f64>,
    #[serde(default)]
    nu13: Option<f64>,
    #[serde(default)]
    nu23: Option<f64>,
    #[serde(default)]
    alpha1: Option<f64>,
    #[serde(default)]
    alpha2: Option<f64>,
    #[serde(default)]
    g13: Option<f64>,
    #[serde(default)]
    g23: Option<f64>,
}

/// 与 v1 `Ortho3dSpec` 逐字段同义（camelCase）的**创建期**三维正交材料参数。
///
/// `localAngles` 是 3 个欧拉角；`matAxes` 是 3×3（嵌套数组，与 v1 相同）。
/// `setElementOrthotropic3D` 的 `matAxes` 则是 wasm 的扁平 9 个数。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Ortho3dSpec {
    e1: f64,
    e2: f64,
    e3: f64,
    nu12: f64,
    nu23: f64,
    nu13: f64,
    g12: f64,
    g23: f64,
    g13: f64,
    #[serde(default)]
    local_angles: Option<[f64; 3]>,
    #[serde(default)]
    mat_axes: Option<[[f64; 3]; 3]>,
    #[serde(default)]
    alpha1: Option<f64>,
    #[serde(default)]
    alpha2: Option<f64>,
    #[serde(default)]
    alpha3: Option<f64>,
}

impl Ortho3dSpec {
    fn to_material(&self) -> Orthotropic3D {
        let mut o = Orthotropic3D::new(
            self.e1, self.e2, self.e3, self.nu12, self.nu23, self.nu13, self.g12, self.g23,
            self.g13,
        );
        if self.alpha1.is_some() || self.alpha2.is_some() || self.alpha3.is_some() {
            o = o.with_thermal(
                self.alpha1.unwrap_or(0.0),
                self.alpha2.unwrap_or(0.0),
                self.alpha3.unwrap_or(0.0),
            );
        }
        o
    }
}

/// 二维正交材料 + 可选横向剪切。
type Ortho2dMaterial = (Orthotropic2D, Option<(f64, f64)>);
/// 创建期二维正交材料 + matAngle + 可选横向剪切。
type ParsedOrtho2d = (Orthotropic2D, f64, Option<(f64, f64)>);

/// 二维正交材料：校验 `e3/nu13/nu23` 与 `g13/g23` 的成组出现（与 v1 / wasm 相同），
/// alpha 可选（只给一个时另一个按 0），返回 `(材料, 可选横向剪切)`。
#[allow(clippy::too_many_arguments)]
fn build_ortho2d(
    api: &str,
    id: u32,
    e1: f64,
    e2: f64,
    nu12: f64,
    g12: f64,
    e3: Option<f64>,
    nu13: Option<f64>,
    nu23: Option<f64>,
    alpha1: Option<f64>,
    alpha2: Option<f64>,
    g13: Option<f64>,
    g23: Option<f64>,
) -> Result<Ortho2dMaterial, OpError> {
    let mut o = Orthotropic2D::new(e1, e2, nu12, g12);
    match (e3, nu13, nu23) {
        (Some(e3), Some(nu13), Some(nu23)) => o = o.with_out_of_plane(e3, nu13, nu23),
        (None, None, None) => {}
        _ => {
            return Err(OpError::invalid_model(format!(
                "{api}({id}): ortho 2d e3/nu13/nu23 must all be set or omitted"
            )))
        }
    }
    if alpha1.is_some() || alpha2.is_some() {
        o = o.with_thermal(alpha1.unwrap_or(0.0), alpha2.unwrap_or(0.0));
    }
    let ts = match (g13, g23) {
        (Some(g13), Some(g23)) => Some((g13, g23)),
        (None, None) => None,
        _ => {
            return Err(OpError::invalid_model(format!(
                "{api}({id}): ortho 2d g13/g23 must both be set or omitted"
            )))
        }
    };
    Ok((o, ts))
}

/// 创建期二维 `ortho`：返回 `(材料, matAngle, 横向剪切)`。
fn parse_ortho2d(spec: &Ortho2dSpec, api: &str, id: u32) -> Result<ParsedOrtho2d, OpError> {
    let (o, ts) = build_ortho2d(
        api,
        id,
        spec.e1,
        spec.e2,
        spec.nu12,
        spec.g12,
        spec.e3,
        spec.nu13,
        spec.nu23,
        spec.alpha1,
        spec.alpha2,
        spec.g13,
        spec.g23,
    )?;
    Ok((o, spec.mat_angle, ts))
}

/// 创建期应用二维正交材料；元素支持横向剪切（Shell4 / Plate4 及共旋版）时一并设置。
macro_rules! apply_ortho2d_with_shear {
    ($el:expr, $ortho:expr, $api:expr, $id:expr) => {{
        if let Some(spec) = ($ortho).as_ref() {
            let (mat, angle, ts) = parse_ortho2d(spec, $api, $id)?;
            $el = $el.with_orthotropic(mat, angle);
            if let Some((g13, g23)) = ts {
                $el = $el.with_transverse_shear(g13, g23);
            }
        }
    }};
}

/// 创建期应用二维正交材料；不支持横向剪切的元素收到 `g13/g23` 时显式失败。
macro_rules! apply_ortho2d_no_shear {
    ($el:expr, $ortho:expr, $api:expr, $id:expr) => {{
        if let Some(spec) = ($ortho).as_ref() {
            let (mat, angle, ts) = parse_ortho2d(spec, $api, $id)?;
            if ts.is_some() {
                return Err(OpError::invalid_model(format!(
                    "{}({}): transverse shear (g13/g23) is not supported on this element type",
                    $api, $id
                )));
            }
            $el = $el.with_orthotropic(mat, angle);
        }
    }};
}

/// 创建期应用三维正交材料（`localAngles` 先设，`matAxes` 存在时按 v1 优先级覆盖）。
macro_rules! apply_ortho3d {
    ($el:expr, $ortho:expr, $api:expr, $id:expr) => {{
        if let Some(spec) = ($ortho).as_ref() {
            let mat = spec.to_material();
            if let Some([a, b, c]) = spec.local_angles {
                $el = $el.with_local_angles(a, b, c);
            }
            $el = match spec.mat_axes {
                Some(axes) => $el.with_orthotropic_axes(mat, axes),
                None => $el.with_orthotropic(mat),
            };
            let _ = ($api, $id);
        }
    }};
}

/// 模型程序里的一个 op 失败。
#[derive(Debug, Clone)]
pub struct OpError {
    /// 稳定错误码（`invalid_op` / `invalid_op_args` / `invalid_model` / `unsupported_feature`）。
    pub code: &'static str,
    pub message: String,
}

impl OpError {
    pub fn invalid_op(op: &str) -> Self {
        Self {
            code: "invalid_op",
            message: format!("unknown model op '{op}'"),
        }
    }
    pub fn invalid_args(args: impl Into<String>) -> Self {
        Self {
            code: "invalid_op_args",
            message: format!("invalid op arguments: {}", args.into()),
        }
    }
    pub fn invalid_model(message: impl Into<String>) -> Self {
        Self {
            code: "invalid_model",
            message: message.into(),
        }
    }
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            code: "unsupported_feature",
            message: message.into(),
        }
    }
}

/// 把单元级荷载 setter / 清除的内核错误映射为稳定协议错误码。
///
/// `NOT_IMPLEMENTED` 保留为 `unsupported_feature`（Bio 据此回退逐工况），
/// 其余（类型不支持、未知单元、参数非法等）按建模错误 `invalid_model`。
fn element_load_error(op: &str, id: u32, e: FemError) -> OpError {
    match &e {
        FemError::NotImplemented(_) | FemError::NotImplementedOwned(_) => {
            OpError::unsupported(format!("{op}({id}): {e}"))
        }
        _ => OpError::invalid_model(format!("{op}({id}): {e}")),
    }
}

/// `model.update` 允许在 `model.commit` 之后施加的**只改荷载/质量、不改刚度**
/// 的 op 白名单。
///
/// 准备一次分解后逐工况改荷载必须保留因子；任何会改变刚度矩阵的 op
/// （增删节点/单元、修改材料/截面/厚度/释放/弹簧/固定集合/局部轴/MPC）
/// 都不在名单里，`model.update` 会显式拒绝，结构变更仍只能重建模型。
pub fn is_load_only_op(op: &str) -> bool {
    matches!(
        op,
        // 节点集中荷载 / 逐工况清荷载 / 单元荷载
        "addLoad"
            | "setLoad"
            | "clearLoads"
            | "clearElementLoad"
            | "setFrameLoad"
            | "setShellMembraneLoad"
            | "setElementPressure"
            | "setHex8FacePressure"
            | "setTet4FacePressure"
            | "setElementTemperature"
            | "setFrameTemperature"
            | "setShellTemperature"
            | "setSolidTemperature"
            | "setElementInitialStrain"
            | "setElementInitialStrain2D"
            // 集中质量（只影响质量与自重，不改变刚度）
            | "addNodalMass"
            // 荷载模式 / 地面运动（线性静力不使用，但同属荷载状态）
            | "addPattern"
            | "addPatternTable"
            | "setGroundMotion"
            | "setGroundMotionTable"
            | "clearGroundMotion"
            // 悬链线索荷载（模型含悬链线时批量路径本身显式拒绝）
            | "setCatenaryDistributedLoad"
            | "clearCatenaryLineLoads"
            | "addCatenaryLineLoad"
            | "setCatenaryLineLoads"
            | "clearCatenaryPointLoads"
            | "addCatenaryPointLoad"
            | "setCatenaryPointLoads"
            | "setCatenaryTemperature"
            | "setCatenaryInitialStrainLoad"
    )
}

/// `solve.batch` 每个工况允许的 op：只改**本工况的线性静力荷载状态**。
///
/// 包含节点荷载、单元荷载与逐工况清荷载；不包含质量、荷载模式、地面运动或
/// 悬链线索荷载——线性的批量矩阵 RHS 不消费它们，静默忽略会比拒绝更危险。
pub fn is_linear_batch_op(op: &str) -> bool {
    matches!(
        op,
        "addLoad"
            | "setLoad"
            | "clearLoads"
            | "clearElementLoad"
            | "setFrameLoad"
            | "setShellMembraneLoad"
            | "setElementPressure"
            | "setHex8FacePressure"
            | "setTet4FacePressure"
            | "setElementTemperature"
            | "setFrameTemperature"
            | "setShellTemperature"
            | "setSolidTemperature"
            | "setElementInitialStrain"
            | "setElementInitialStrain2D"
    )
}

/// 逐单元类型 / 端力口径记录（结果里随 `elementIds` 一起下发 `elementTypes` / `elementBases`）。
#[derive(Debug, Clone)]
pub struct ElemRecord {
    pub id: u32,
    /// BiO 元素类型 id（与 `FEMRS_SUPPORTED_TYPES` 同词表）。
    pub element_type: &'static str,
    /// 端力参照系：`"local"`（局部坐标/局部自由度顺序）或 `"global"`（全局节点分量）。
    pub force_basis: &'static str,
}

/// `FemModel` 侧的状态。字段直接对应 `fem-wasm` 的 `FemModel`。
pub struct ModelState {
    pub model: Model,
    pub loads: Loads,
    pub patterns: Vec<LoadPattern>,
    pub ground_motion: Option<GroundMotion>,
    /// 由批量求解（`solve` 的 `reuseFactor`）准备的纯刚度基分解。
    /// 结构是否仍匹配由内核 `FactoredSystem::solve_case` 的签名校验兜底。
    pub prepared_static: Option<FactoredSystem>,
    pub records: Vec<ElemRecord>,
    pub ops: usize,
}

impl ModelState {
    pub fn new(ndf: usize, dim: Option<usize>) -> Result<Self, OpError> {
        if ndf == 0 || ndf > 6 {
            return Err(OpError::invalid_model(format!(
                "invalid ndf {ndf}: expected 1..=6 (limits.ndfMax)"
            )));
        }
        let model = match dim {
            Some(d) => {
                Model::new_with_dim(ndf, d).map_err(|e| OpError::invalid_model(e.to_string()))?
            }
            None => Model::new(ndf),
        };
        Ok(Self {
            model,
            loads: Loads::new(),
            patterns: Vec::new(),
            ground_motion: None,
            prepared_static: None,
            records: Vec::new(),
            ops: 0,
        })
    }

    fn add_element(
        &mut self,
        element: Box<dyn Element>,
        element_type: &'static str,
        force_basis: &'static str,
        api: &str,
    ) -> Result<(), OpError> {
        let id = element.id();
        self.model
            .add_element(element)
            .map_err(|e| OpError::invalid_model(format!("{api}({id}): {e}")))?;
        self.records.push(ElemRecord {
            id,
            element_type,
            force_basis,
        });
        Ok(())
    }

    /// 提交时的模型自洽检查（与内核各求解入口的机构判定同一口径）。
    pub fn commit_check(&self) -> Result<(), OpError> {
        self.model
            .check_release_mechanisms()
            .map_err(|e| OpError::invalid_model(e.to_string()))
    }

    pub fn element_count(&self) -> usize {
        self.model.elements.len()
    }
    pub fn node_count(&self) -> usize {
        self.model.n_nodes()
    }

    /// 若已准备的批量分解与当前模型结构不再匹配，丢弃它。
    ///
    /// `model.update` 的合法荷载 op 里存在**会顺带改刚度**的个例（`Cable.eps0`
    /// 参与 `stiffness_signature`，`clearLoads` / `clearElementLoad` /
    /// `setElementInitialStrain` 都会改它）。因此每次 update 后都要检查；
    /// 缓存失效后下一次 `solve` 的 `reuseFactor:true` 会重新准备，不会永久锁死。
    pub fn drop_stale_prepared(&mut self) {
        let stale = self
            .prepared_static
            .as_ref()
            .map(|system| system.structure_matches(&self.model).is_err())
            .unwrap_or(false);
        if stale {
            self.prepared_static = None;
        }
    }
}

/// op 参数反序列化（严格：未知字段 / 缺失必填都失败）。
fn parse_args<T: DeserializeOwned>(op: &str, args: &Value) -> Result<T, OpError> {
    serde_json::from_value(args.clone()).map_err(|e| OpError::invalid_args(format!("{op}: {e}")))
}

fn nodes<const N: usize>(api: &str, nodes: &[u32]) -> Result<[u32; N], OpError> {
    nodes.try_into().map_err(|_| {
        OpError::invalid_args(format!("{api}: expected {N} nodes, got {}", nodes.len()))
    })
}

// ===========================================================================
// 参数结构（camelCase，与 `FemrsModel` 方法签名逐位对应；deny_unknown_fields）
// ===========================================================================

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddNodeArgs {
    id: u32,
    x: f64,
    y: f64,
    z: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddNodalMassArgs {
    node: u32,
    comp: u32,
    mass: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddLoadArgs {
    node: u32,
    comp: u32,
    value: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddTrussArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    #[serde(default)]
    density: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddTrussBimodularArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e_tension: f64,
    e_compression: f64,
    a: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddFrame2DArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    i: f64,
    #[serde(default)]
    hinge1: bool,
    #[serde(default)]
    hinge2: bool,
    #[serde(default)]
    udl: Option<f64>,
    #[serde(default)]
    density: Option<f64>,
}

/// `addFrame3D` / `addFrame3DCorotational` 的公共尾参。
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddFrame3DArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    iy: f64,
    iz: f64,
    j: f64,
    #[serde(default)]
    hinge1: bool,
    #[serde(default)]
    hinge2: bool,
    #[serde(default)]
    udl_y: Option<f64>,
    #[serde(default)]
    udl_z: Option<f64>,
    #[serde(default)]
    density: Option<f64>,
    #[serde(default)]
    nu: Option<f64>,
    #[serde(default)]
    as_y: Option<f64>,
    #[serde(default)]
    as_z: Option<f64>,
    /// 正交解耦剪切模量（v1 `ElementSpec` 的 `gY/gZ/gTorsion`）。三者同给，或只给
    /// `gTorsion`（等价于 `setElementShearModulus`）。
    #[serde(default)]
    g_y: Option<f64>,
    #[serde(default)]
    g_z: Option<f64>,
    #[serde(default)]
    g_torsion: Option<f64>,
    #[serde(default)]
    iyz: Option<f64>,
    #[serde(default)]
    oi_x: Option<f64>,
    #[serde(default)]
    oi_y: Option<f64>,
    #[serde(default)]
    oi_z: Option<f64>,
    #[serde(default)]
    oj_x: Option<f64>,
    #[serde(default)]
    oj_y: Option<f64>,
    #[serde(default)]
    oj_z: Option<f64>,
    /// 仅线性 `addFrame3D` 支持（每端 6 位释放掩码）。
    #[serde(default)]
    release_i: Option<u32>,
    #[serde(default)]
    release_j: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddFrame3DPlasticArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    iy: f64,
    iz: f64,
    j: f64,
    nu: f64,
    my_i: f64,
    mz_i: f64,
    my_j: f64,
    mz_j: f64,
    alpha: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddTrussCorotationalArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    #[serde(default)]
    density: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddCableArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    #[serde(default)]
    eps0: Option<f64>,
    #[serde(default)]
    density: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddCatenaryCableArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    unstressed_length: f64,
    #[serde(default)]
    density: Option<f64>,
    #[serde(default)]
    wx: Option<f64>,
    #[serde(default)]
    wy: Option<f64>,
    #[serde(default)]
    wz: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddCatenaryCableFromStrainArgs {
    id: u32,
    n1: u32,
    n2: u32,
    e: f64,
    a: f64,
    eps0: f64,
    #[serde(default)]
    density: Option<f64>,
    #[serde(default)]
    wx: Option<f64>,
    #[serde(default)]
    wy: Option<f64>,
    #[serde(default)]
    wz: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetCatenaryDistributedLoadArgs {
    id: u32,
    wx: f64,
    wy: f64,
    wz: f64,
    #[serde(default)]
    proportional: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CatenaryLineLoadSpec {
    #[serde(default)]
    frame: Option<String>,
    start: [f64; 3],
    end: [f64; 3],
    #[serde(default)]
    proportional: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetCatenaryLineLoadsArgs {
    id: u32,
    loads: Vec<CatenaryLineLoadSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CatenaryPointLoadSpec {
    at_fraction: f64,
    #[serde(default)]
    frame: Option<String>,
    force: [f64; 3],
    #[serde(default)]
    proportional: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ClearCatenaryLoadsArgs {
    id: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddCatenaryLineLoadArgs {
    id: u32,
    local: bool,
    s0x: f64,
    s0y: f64,
    s0z: f64,
    s1x: f64,
    s1y: f64,
    s1z: f64,
    #[serde(default)]
    proportional: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddCatenaryPointLoadArgs {
    id: u32,
    at_fraction: f64,
    local: bool,
    fx: f64,
    fy: f64,
    fz: f64,
    #[serde(default)]
    proportional: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetCatenaryPointLoadsArgs {
    id: u32,
    loads: Vec<CatenaryPointLoadSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetCatenaryTemperatureArgs {
    id: u32,
    delta_t: f64,
    alpha: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetCatenaryInitialStrainLoadArgs {
    id: u32,
    eps: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddShell3Args {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    thickness: f64,
    #[serde(default)]
    density: f64,
    #[serde(default)]
    pressure: Option<f64>,
    #[serde(default)]
    ortho: Option<Ortho2dSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddSurfaceArgs {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    thickness: f64,
    density: f64,
    #[serde(default)]
    pressure: Option<f64>,
    #[serde(default)]
    ortho: Option<Ortho2dSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddSurfaceNoPressureArgs {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    thickness: f64,
    density: f64,
    #[serde(default)]
    ortho: Option<Ortho2dSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddTensionMembraneArgs {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    thickness: f64,
    density: f64,
    #[serde(default)]
    pressure: Option<f64>,
    #[serde(default)]
    prestrain_x: Option<f64>,
    #[serde(default)]
    prestrain_y: Option<f64>,
    #[serde(default, rename = "prestrainXY")]
    prestrain_xy: Option<f64>,
    #[serde(default)]
    ortho: Option<Ortho2dSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddSolidArgs {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    density: f64,
    #[serde(default)]
    ortho: Option<Ortho3dSpec>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddHex8J2Args {
    id: u32,
    nodes: Vec<u32>,
    e: f64,
    nu: f64,
    fy: f64,
    #[serde(default)]
    h: Option<f64>,
    #[serde(default)]
    density: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddLinkArgs {
    id: u32,
    n1: u32,
    n2: u32,
    k1: f64,
    k2: f64,
    k3: f64,
    k4: f64,
    k5: f64,
    k6: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddLinkExArgs {
    id: u32,
    n1: u32,
    n2: u32,
    /// 与 wasm `addLinkEx` 的任意 JSON 对象同构
    params: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddNonlinearLinkArgs {
    id: u32,
    n1: u32,
    n2: u32,
    #[serde(rename = "type")]
    law_type: String,
    params: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetFrame3DOrthoShearArgs {
    id: u32,
    g_y: f64,
    g_z: f64,
    g_torsion: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetElementShearModulusArgs {
    id: u32,
    g: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetElementOrthotropic2DArgs {
    id: u32,
    e1: f64,
    e2: f64,
    nu12: f64,
    g12: f64,
    mat_angle_rad: f64,
    #[serde(default)]
    e3: Option<f64>,
    #[serde(default)]
    nu13: Option<f64>,
    #[serde(default)]
    nu23: Option<f64>,
    #[serde(default)]
    alpha1: Option<f64>,
    #[serde(default)]
    alpha2: Option<f64>,
    #[serde(default)]
    g13: Option<f64>,
    #[serde(default)]
    g23: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetElementOrthotropic3DArgs {
    id: u32,
    e1: f64,
    e2: f64,
    e3: f64,
    nu12: f64,
    nu23: f64,
    nu13: f64,
    g12: f64,
    g23: f64,
    g13: f64,
    #[serde(default)]
    local_angles: Option<Vec<f64>>,
    #[serde(default)]
    mat_axes: Option<Vec<f64>>,
    #[serde(default)]
    alpha1: Option<f64>,
    #[serde(default)]
    alpha2: Option<f64>,
    #[serde(default)]
    alpha3: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetFrameLoadArgs {
    id: u32,
    /// `"x"`、`"y"` 或 `"z"`（与 `FemrsModel.setFrameLoad` 的字符串一致；
    /// staged 版用数字 0/1/2）。
    comp: String,
    q1: f64,
    q2: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetFrame3DReleasesArgs {
    id: u32,
    release_i: u32,
    release_j: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetTemperatureArgs {
    id: u32,
    dt_uniform: f64,
    dt_gradient: f64,
    alpha: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetSolidTemperatureArgs {
    id: u32,
    dt_uniform: f64,
    alpha: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetFrameSectionDepthArgs {
    id: u32,
    depth: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetInitialStrainArgs {
    id: u32,
    eps0: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetInitialStrain2DArgs {
    id: u32,
    ex: f64,
    ey: f64,
    gxy: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetShellMembraneLoadArgs {
    id: u32,
    q1: f64,
    q2: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetFacePressureArgs {
    id: u32,
    face: u32,
    q: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FixNodeArgs {
    node: u32,
    comps: Vec<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetConstraintArgs {
    node: u32,
    comp: u32,
    value: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddSpringArgs {
    node: u32,
    comp: u32,
    k: f64,
}

/// MPI 参数名**不**转 camelCase：与 `module.ts` 的 `addMPC(slave_node, slave_comp,
/// master_nodes, master_comps, coefs, rhs)` 以及 Bio `FEMRS_OP_ARG_NAMES` 一致。
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddMpcArgs {
    slave_node: u32,
    slave_comp: u32,
    master_nodes: Vec<u32>,
    master_comps: Vec<u32>,
    coefs: Vec<f64>,
    #[serde(default)]
    rhs: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetNodeAxesArgs {
    node: u32,
    /// 9 个数、行优先（与 `FemrsModel.setNodeAxes` 一致）。
    axes: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddPatternArgs {
    node: u32,
    comp: u32,
    kind: String,
    #[serde(default)]
    a: Option<f64>,
    #[serde(default)]
    b: Option<f64>,
    #[serde(default)]
    c: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AddPatternTableArgs {
    node: u32,
    comp: u32,
    times: Vec<f64>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetGroundMotionArgs {
    comp: u32,
    kind: String,
    #[serde(default)]
    a: Option<f64>,
    #[serde(default)]
    b: Option<f64>,
    #[serde(default)]
    c: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SetGroundMotionTableArgs {
    comp: u32,
    times: Vec<f64>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct EmptyArgs {}

// ===========================================================================
// 闭式时间序列（与 wasm `addPattern` / `setGroundMotion` 同一口径）
// ===========================================================================

fn closed_form_series(kind: &str, a: f64, b: f64, c: f64) -> Result<TimeSeries, OpError> {
    Ok(match kind {
        "const" => TimeSeries::Constant(a),
        "linear" => TimeSeries::Linear { f0: a, slope: b },
        "trig" => TimeSeries::Trig {
            amp: a,
            period: b,
            phase: c,
        },
        other => {
            return Err(OpError::invalid_args(format!(
                "unknown time series kind '{other}'; expected const|linear|trig \
                 (use addPatternTable / setGroundMotionTable for tabulated waveforms)"
            )))
        }
    })
}

// ===========================================================================
// 模型 op 分发
// ===========================================================================

/// 施加一个 `FemModel` op。返回 `Err` 时调用方必须把该模型作废。
fn parse_catenary_frame(raw: Option<&str>, where_: &str) -> Result<CatenaryLoadFrame, OpError> {
    match raw.map(|v| v.to_ascii_lowercase()).as_deref() {
        None | Some("global") => Ok(CatenaryLoadFrame::Global),
        Some("local") => Ok(CatenaryLoadFrame::Local),
        Some(other) => Err(OpError::invalid_model(format!(
            "{where_}: frame 必须是 \"global\" 或 \"local\"，实际 {other:?}"
        ))),
    }
}

pub fn apply_model_op(m: &mut ModelState, op: &str, args: &Value) -> Result<(), OpError> {
    match op {
        "addNode" => {
            let a: AddNodeArgs = parse_args(op, args)?;
            m.model
                .add_node(a.id, [a.x, a.y, a.z])
                .map_err(|e| OpError::invalid_model(format!("addNode({}): {e}", a.id)))?;
        }
        "addNodalMass" => {
            let a: AddNodalMassArgs = parse_args(op, args)?;
            if !a.mass.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "addNodalMass: mass must be finite, got {}",
                    a.mass
                )));
            }
            m.model
                .add_nodal_mass(a.node, a.comp as usize, a.mass)
                .map_err(|e| OpError::invalid_model(format!("addNodalMass: {e}")))?;
        }
        "addTruss" => {
            let a: AddTrussArgs = parse_args(op, args)?;
            let ndim = m.model.ndf.min(m.model.dim());
            let mut el = Truss::new(a.id, [a.n1, a.n2], a.e, a.a, ndim);
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            el.validate()
                .map_err(|e| OpError::invalid_model(format!("addTruss({}): {e}", a.id)))?;
            m.add_element(Box::new(el), "truss", "global", "addTruss")?;
        }
        "addTrussBimodular" => {
            let a: AddTrussBimodularArgs = parse_args(op, args)?;
            if !a.a.is_finite() || a.a <= 0.0 {
                return Err(OpError::invalid_model(format!(
                    "addTrussBimodular({}): area A must be positive and finite, got {}",
                    a.id, a.a
                )));
            }
            let mat = BimodularElastic1D::try_new(a.e_tension, a.e_compression)
                .map_err(|e| OpError::invalid_model(format!("addTrussBimodular({}): {e}", a.id)))?;
            let ndim = m.model.ndf.min(m.model.dim());
            let el = TrussPlastic::new(a.id, [a.n1, a.n2], a.a, Box::new(mat), ndim);
            el.validate()
                .map_err(|e| OpError::invalid_model(format!("addTrussBimodular({}): {e}", a.id)))?;
            m.add_element(
                Box::new(el),
                "truss-bimodular",
                "global",
                "addTrussBimodular",
            )?;
        }
        "addFrame2D" => {
            let a: AddFrame2DArgs = parse_args(op, args)?;
            let mut el = Frame2D::new(a.id, [a.n1, a.n2], a.e, a.a, a.i).with_releases(
                if a.hinge1 {
                    Releases2D::hinge()
                } else {
                    Releases2D::fixed()
                },
                if a.hinge2 {
                    Releases2D::hinge()
                } else {
                    Releases2D::fixed()
                },
            );
            if let Some(w) = a.udl {
                el = el.with_udl(w);
            }
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            m.add_element(Box::new(el), "frame2d", "local", "addFrame2D")?;
        }
        "addFrame3D" => {
            let a: AddFrame3DArgs = parse_args(op, args)?;
            let nu = a.nu.unwrap_or(0.3);
            let mut r1 = if a.hinge1 {
                Releases3D::hinge()
            } else {
                Releases3D::fixed()
            };
            let mut r2 = if a.hinge2 {
                Releases3D::hinge()
            } else {
                Releases3D::fixed()
            };
            if let Some(bits) = a.release_i {
                r1 = r1.union(
                    Releases3D::from_bits(bits)
                        .map_err(|e| OpError::invalid_model(format!("addFrame3D: {e}")))?,
                );
            }
            if let Some(bits) = a.release_j {
                r2 = r2.union(
                    Releases3D::from_bits(bits)
                        .map_err(|e| OpError::invalid_model(format!("addFrame3D: {e}")))?,
                );
            }
            let mut el = Frame3D::new(a.id, [a.n1, a.n2], a.e, nu, a.a, a.iy, a.iz, a.j)
                .with_releases(r1, r2);
            if a.as_y.is_some() || a.as_z.is_some() {
                el = el.with_shear_areas(
                    a.as_y.unwrap_or(SHEAR_FACTOR_RECT * a.a),
                    a.as_z.unwrap_or(SHEAR_FACTOR_RECT * a.a),
                );
            }
            if let Some(w) = a.udl_y {
                el = el.with_udl(w, a.udl_z.unwrap_or(0.0));
            } else if let Some(w) = a.udl_z {
                el = el.with_udl(0.0, w);
            }
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            // 与 v1 `ElementSpec` 的 frame3d gY/gZ/gTorsion 同一规则：
            // 三者同给 → 正交解耦剪切；只给 gTorsion → 独立剪切模量覆盖。
            match (a.g_y, a.g_z, a.g_torsion) {
                (Some(gy), Some(gz), Some(gt)) => el = el.with_ortho_shear(gy, gz, gt),
                (None, None, Some(gt)) => el = el.with_shear_modulus(gt),
                (None, None, None) => {}
                _ => {
                    return Err(OpError::invalid_model(format!(
                        "addFrame3D({}): specify gY, gZ and gTorsion together, or gTorsion alone",
                        a.id
                    )))
                }
            }
            if let Some(v) = a.iyz {
                el = el.with_iyz(v);
            }
            if a.oi_x.is_some()
                || a.oi_y.is_some()
                || a.oi_z.is_some()
                || a.oj_x.is_some()
                || a.oj_y.is_some()
                || a.oj_z.is_some()
            {
                el = el.with_offsets(
                    [
                        a.oi_x.unwrap_or(0.0),
                        a.oi_y.unwrap_or(0.0),
                        a.oi_z.unwrap_or(0.0),
                    ],
                    [
                        a.oj_x.unwrap_or(0.0),
                        a.oj_y.unwrap_or(0.0),
                        a.oj_z.unwrap_or(0.0),
                    ],
                );
            }
            m.add_element(Box::new(el), "frame3d", "local", "addFrame3D")?;
        }
        "addFrame3DCorotational" => {
            let a: AddFrame3DArgs = parse_args(op, args)?;
            // 与 wasm `add_frame3d_corotational` 完全相同的显式能力边界。
            if a.hinge1 || a.hinge2 {
                return Err(OpError::unsupported(
                    "addFrame3DCorotational: co-rotational element does not support end releases \
                     (hinge1/hinge2); split the node or use linear addFrame3D for small displacements",
                ));
            }
            if a.udl_y.is_some_and(|w| w != 0.0) || a.udl_z.is_some_and(|w| w != 0.0) {
                return Err(OpError::unsupported(
                    "addFrame3DCorotational: co-rotational element does not support udl \
                     (apply equivalent nodal loads with addLoad)",
                ));
            }
            if a.density.is_some_and(|r| r > 0.0) {
                return Err(OpError::unsupported(
                    "addFrame3DCorotational: co-rotational element does not support density \
                     (nonlinear solve has no gravity term; apply equivalent nodal loads)",
                ));
            }
            for (v, name) in [(a.as_y, "asY"), (a.as_z, "asZ")] {
                if let Some(v) = v {
                    if v.is_finite() {
                        return Err(OpError::unsupported(format!(
                            "addFrame3DCorotational: co-rotational stiffness is Euler-Bernoulli and \
                             does not accept finite shear area {name}; omit it or pass Infinity"
                        )));
                    }
                }
            }
            if a.iyz.is_some_and(|v| v != 0.0) {
                return Err(OpError::unsupported(
                    "addFrame3DCorotational: co-rotational element does not support Iyz",
                ));
            }
            for (v, name) in [
                (a.oi_x, "oiX"),
                (a.oi_y, "oiY"),
                (a.oi_z, "oiZ"),
                (a.oj_x, "ojX"),
                (a.oj_y, "ojY"),
                (a.oj_z, "ojZ"),
            ] {
                if v.is_some_and(|e| e != 0.0) {
                    return Err(OpError::unsupported(format!(
                        "addFrame3DCorotational: co-rotational element does not support end offset {name}"
                    )));
                }
            }
            if a.release_i.unwrap_or(0) != 0 || a.release_j.unwrap_or(0) != 0 {
                return Err(OpError::unsupported(
                    "addFrame3DCorotational: co-rotational element does not support end releases                      (releaseI/releaseJ must be omitted or 0)",
                ));
            }
            let nu = a.nu.unwrap_or(0.3);
            let mut el =
                Frame3DCorotational::new(a.id, [a.n1, a.n2], a.e, nu, a.a, a.iy, a.iz, a.j);
            // wasm 的 `addFrame3DCorotational` 没有 gY/gZ/gTorsion 参数；但独立的
            // gTorsion 与 `setElementShearModulus` 同义、内核支持。其它组合显式拒绝。
            match (a.g_y, a.g_z, a.g_torsion) {
                (None, None, None) => {}
                (None, None, Some(gt)) => el = el.with_shear_modulus(gt),
                _ => {
                    return Err(OpError::unsupported(
                        "addFrame3DCorotational: only gTorsion alone is supported at creation \
                         (use setElementShearModulus); ortho shear (gY/gZ) is Frame3D-only",
                    ))
                }
            }
            m.add_element(
                Box::new(el),
                "frame3d-corotational",
                // 共旋梁柱的 local_end_forces 按目标构形（变形后）局部轴输出，
                // 6/12 元组口径与线性 frame3d 相同（见 Element::local_end_axes）。
                "local",
                "addFrame3DCorotational",
            )?;
        }
        "addFrame3DPlastic" => {
            let a: AddFrame3DPlasticArgs = parse_args(op, args)?;
            let alpha = if a.alpha > 0.0 { a.alpha } else { 0.02 };
            let el = Frame3DPlastic::new(a.id, [a.n1, a.n2], a.e, a.nu, a.a, a.iy, a.iz, a.j)
                .with_hinges(a.my_i, a.mz_i, a.my_j, a.mz_j)
                .with_hardening(alpha);
            m.add_element(
                Box::new(el),
                "frame3d-plastic",
                "local",
                "addFrame3DPlastic",
            )?;
        }
        "addTrussCorotational" => {
            let a: AddTrussCorotationalArgs = parse_args(op, args)?;
            if a.density.is_some_and(|r| r > 0.0) {
                return Err(OpError::unsupported(
                    "addTrussCorotational: does not support density (apply equivalent nodal loads)",
                ));
            }
            let ndim = m.model.ndf.min(m.model.dim());
            let el = TrussCorotational::new(a.id, [a.n1, a.n2], a.e, a.a, ndim);
            el.validate().map_err(|e| {
                OpError::invalid_model(format!("addTrussCorotational({}): {e}", a.id))
            })?;
            m.add_element(
                Box::new(el),
                "truss-corotational",
                // 共旋桁架按目标构形局部轴输出 2·ndim 元组；轴向符号与
                // Frame3D/线性桁架一致（N = −local[0] = +local[ndim]）。
                "local",
                "addTrussCorotational",
            )?;
        }
        "addCable" => {
            let a: AddCableArgs = parse_args(op, args)?;
            let ndim = m.model.ndf.min(m.model.dim());
            let mut el = Cable::new(a.id, [a.n1, a.n2], a.e, a.a, ndim);
            if let Some(eps0) = a.eps0 {
                el = el.with_initial_strain(eps0);
            }
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            el.validate()
                .map_err(|e| OpError::invalid_model(format!("addCable({}): {e}", a.id)))?;
            m.add_element(Box::new(el), "cable", "global", "addCable")?;
        }
        "addCatenaryCable" => {
            let a: AddCatenaryCableArgs = parse_args(op, args)?;
            let ndim = m.model.ndf.min(m.model.dim());
            let mut el =
                CatenaryCable::new(a.id, [a.n1, a.n2], a.e, a.a, a.unstressed_length, ndim)
                    .with_distributed_load([
                        a.wx.unwrap_or(0.0),
                        a.wy.unwrap_or(0.0),
                        a.wz.unwrap_or(0.0),
                    ]);
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            el.validate()
                .map_err(|e| OpError::invalid_model(format!("addCatenaryCable({}): {e}", a.id)))?;
            m.add_element(Box::new(el), "catenary-cable", "global", "addCatenaryCable")?;
        }
        "addCatenaryCableFromStrain" => {
            let a: AddCatenaryCableFromStrainArgs = parse_args(op, args)?;
            let ndim = m.model.ndf.min(m.model.dim());
            let p1 = m.model.node_pos(a.n1).map_err(|e| {
                OpError::invalid_model(format!("addCatenaryCableFromStrain({}): {e}", a.id))
            })?;
            let p2 = m.model.node_pos(a.n2).map_err(|e| {
                OpError::invalid_model(format!("addCatenaryCableFromStrain({}): {e}", a.id))
            })?;
            let coords = [m.model.node(p1).xyz, m.model.node(p2).xyz];
            let mut el = CatenaryCable::from_initial_strain(
                a.id,
                [a.n1, a.n2],
                a.e,
                a.a,
                a.eps0,
                ndim,
                coords,
            )
            .map_err(|e| {
                OpError::invalid_model(format!("addCatenaryCableFromStrain({}): {e}", a.id))
            })?
            .with_distributed_load([
                a.wx.unwrap_or(0.0),
                a.wy.unwrap_or(0.0),
                a.wz.unwrap_or(0.0),
            ]);
            if let Some(rho) = a.density {
                el = el.with_density(rho);
            }
            el.validate().map_err(|e| {
                OpError::invalid_model(format!("addCatenaryCableFromStrain({}): {e}", a.id))
            })?;
            m.add_element(
                Box::new(el),
                "catenary-cable",
                "global",
                "addCatenaryCableFromStrain",
            )?;
        }
        "addShell3" => {
            let a: AddShell3Args = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addShell3", &a.nodes)?;
            let mut el = Shell3::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_no_shear!(el, a.ortho, "addShell3", a.id);
            m.add_element(Box::new(el), "shell3", "global", "addShell3")?;
        }
        "addShell3Corotational" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addShell3Corotational", &a.nodes)?;
            let mut el =
                Shell3Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_no_shear!(el, a.ortho, "addShell3Corotational", a.id);
            m.add_element(
                Box::new(el),
                "shell3-corotational",
                "global",
                "addShell3Corotational",
            )?;
        }
        "addShell4" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addShell4", &a.nodes)?;
            let mut el = Shell4::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_with_shear!(el, a.ortho, "addShell4", a.id);
            m.add_element(Box::new(el), "shell4", "global", "addShell4")?;
        }
        "addShell4Corotational" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addShell4Corotational", &a.nodes)?;
            let mut el =
                Shell4Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_with_shear!(el, a.ortho, "addShell4Corotational", a.id);
            m.add_element(
                Box::new(el),
                "shell4-corotational",
                "global",
                "addShell4Corotational",
            )?;
        }
        "addPlate4" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addPlate4", &a.nodes)?;
            let mut el = Plate4::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_with_shear!(el, a.ortho, "addPlate4", a.id);
            m.add_element(Box::new(el), "plate4", "global", "addPlate4")?;
        }
        "addMembrane4" => {
            let a: AddSurfaceNoPressureArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addMembrane4", &a.nodes)?;
            let mut el = Membrane4::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            apply_ortho2d_no_shear!(el, a.ortho, "addMembrane4", a.id);
            m.add_element(Box::new(el), "membrane4", "global", "addMembrane4")?;
        }
        "addPlate3" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addPlate3", &a.nodes)?;
            let mut el = Plate3::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_no_shear!(el, a.ortho, "addPlate3", a.id);
            m.add_element(Box::new(el), "plate3", "global", "addPlate3")?;
        }
        "addMembrane3" => {
            let a: AddSurfaceNoPressureArgs = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addMembrane3", &a.nodes)?;
            let mut el = Membrane3::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            apply_ortho2d_no_shear!(el, a.ortho, "addMembrane3", a.id);
            m.add_element(Box::new(el), "membrane3", "global", "addMembrane3")?;
        }
        "addPlate4Corotational" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addPlate4Corotational", &a.nodes)?;
            let mut el =
                Plate4Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_with_shear!(el, a.ortho, "addPlate4Corotational", a.id);
            m.add_element(
                Box::new(el),
                "plate4-corotational",
                "global",
                "addPlate4Corotational",
            )?;
        }
        "addMembrane4Corotational" => {
            let a: AddSurfaceNoPressureArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addMembrane4Corotational", &a.nodes)?;
            let mut el =
                Membrane4Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            apply_ortho2d_no_shear!(el, a.ortho, "addMembrane4Corotational", a.id);
            m.add_element(
                Box::new(el),
                "membrane4-corotational",
                "global",
                "addMembrane4Corotational",
            )?;
        }
        "addPlate3Corotational" => {
            let a: AddSurfaceArgs = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addPlate3Corotational", &a.nodes)?;
            let mut el =
                Plate3Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_no_shear!(el, a.ortho, "addPlate3Corotational", a.id);
            m.add_element(
                Box::new(el),
                "plate3-corotational",
                "global",
                "addPlate3Corotational",
            )?;
        }
        "addMembrane3Corotational" => {
            let a: AddSurfaceNoPressureArgs = parse_args(op, args)?;
            let n: [u32; 3] = nodes("addMembrane3Corotational", &a.nodes)?;
            let mut el =
                Membrane3Corotational::new(a.id, n, a.e, a.nu, a.thickness).with_density(a.density);
            apply_ortho2d_no_shear!(el, a.ortho, "addMembrane3Corotational", a.id);
            m.add_element(
                Box::new(el),
                "membrane3-corotational",
                "global",
                "addMembrane3Corotational",
            )?;
        }
        "addTensionMembrane4" => {
            let a: AddTensionMembraneArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addTensionMembrane4", &a.nodes)?;
            let mut el = TensionMembrane4::new(a.id, n, a.e, a.nu, a.thickness)
                .with_density(a.density)
                .with_prestrain(
                    a.prestrain_x.unwrap_or(0.0),
                    a.prestrain_y.unwrap_or(0.0),
                    a.prestrain_xy.unwrap_or(0.0),
                );
            if let Some(q) = a.pressure {
                el = el.with_pressure(q);
            }
            apply_ortho2d_no_shear!(el, a.ortho, "addTensionMembrane4", a.id);
            m.add_element(
                Box::new(el),
                "tension-membrane4",
                "global",
                "addTensionMembrane4",
            )?;
        }
        "addHex8" => {
            let a: AddSolidArgs = parse_args(op, args)?;
            let n: [u32; 8] = nodes("addHex8", &a.nodes)?;
            let mut el = Hex8::new(a.id, n, a.e, a.nu).with_density(a.density);
            apply_ortho3d!(el, a.ortho, "addHex8", a.id);
            m.add_element(Box::new(el), "hex8", "global", "addHex8")?;
        }
        "addTet4" => {
            let a: AddSolidArgs = parse_args(op, args)?;
            let n: [u32; 4] = nodes("addTet4", &a.nodes)?;
            let mut el = Tet4::new(a.id, n, a.e, a.nu).with_density(a.density);
            apply_ortho3d!(el, a.ortho, "addTet4", a.id);
            m.add_element(Box::new(el), "tet4", "global", "addTet4")?;
        }
        "addHex8TL" => {
            let a: AddSolidArgs = parse_args(op, args)?;
            let n: [u32; 8] = nodes("addHex8TL", &a.nodes)?;
            let mut el = Hex8TL::new(a.id, n, a.e, a.nu).with_density(a.density);
            apply_ortho3d!(el, a.ortho, "addHex8TL", a.id);
            m.add_element(Box::new(el), "hex8-tl", "global", "addHex8TL")?;
        }
        "addHex8J2" => {
            let a: AddHex8J2Args = parse_args(op, args)?;
            let n: [u32; 8] = nodes("addHex8J2", &a.nodes)?;
            let h = a.h.unwrap_or(0.0);
            let density = a.density.unwrap_or(0.0);
            Hex8J2::validate_params(a.e, a.nu, a.fy, h, density)
                .map_err(|e| OpError::invalid_model(format!("addHex8J2({}): {e}", a.id)))?;
            m.model
                .add_hex8_j2_with_density(a.id, n, a.e, a.nu, a.fy, h, density)
                .map_err(|e| OpError::invalid_model(format!("addHex8J2({}): {e}", a.id)))?;
            m.records.push(ElemRecord {
                id: a.id,
                element_type: "hex8-j2",
                force_basis: "global",
            });
        }
        "addLink" => {
            let a: AddLinkArgs = parse_args(op, args)?;
            let el = Link::new(a.id, a.n1, a.n2, [a.k1, a.k2, a.k3, a.k4, a.k5, a.k6]);
            el.validate()
                .map_err(|e| OpError::invalid_model(format!("addLink({}): {e}", a.id)))?;
            // ADR-0076 F-06：`Link::local_end_forces` 在非零长（或 beta ≠ 0）时
            // 把端力旋到 SAP2000 局部 `(u, v, w)` 体系；零长且 beta = 0 时该局部
            // 系就是全局系、数值相同。统一标 `local` 才与内核输出口径一致
            // （标 `global` 会让消费方把局部分量当全局分量读）。
            m.add_element(Box::new(el), "link", "local", "addLink")?;
        }
        "addLinkEx" => {
            let a: AddLinkExArgs = parse_args(op, args)?;
            let p: LinkExParams = serde_json::from_value(a.params)
                .map_err(|e| OpError::invalid_model(format!("addLinkEx({}): params: {e}", a.id)))?;
            let el = p
                .build(a.id, a.n1, a.n2)
                .map_err(|e| element_load_error("addLinkEx", a.id, e))?;
            m.model
                .add_link_ex(el)
                .map_err(|e| element_load_error("addLinkEx", a.id, e))?;
            m.records.push(ElemRecord {
                id: a.id,
                element_type: "link",
                force_basis: "local",
            });
        }
        "addNonlinearLink" => {
            let a: AddNonlinearLinkArgs = parse_args(op, args)?;
            let law = LinkLawType::parse(&a.law_type)
                .map_err(|e| element_load_error("addNonlinearLink", a.id, e))?;
            let p: NonlinearLinkParams = serde_json::from_value(a.params).map_err(|e| {
                OpError::invalid_model(format!("addNonlinearLink({}): params: {e}", a.id))
            })?;
            let el = p
                .build(a.id, a.n1, a.n2, law)
                .map_err(|e| element_load_error("addNonlinearLink", a.id, e))?;
            m.model
                .add_nonlinear_link(el)
                .map_err(|e| element_load_error("addNonlinearLink", a.id, e))?;
            m.records.push(ElemRecord {
                id: a.id,
                element_type: "link",
                force_basis: "local",
            });
        }
        "setFrameLoad" => {
            let a: SetFrameLoadArgs = parse_args(op, args)?;
            let comp = match a.comp.as_str() {
                "x" => 0usize,
                "y" => 1usize,
                "z" => 2usize,
                other => {
                    return Err(OpError::invalid_model(format!(
                        "setFrameLoad: comp must be \"x\", \"y\" or \"z\", got \"{other}\""
                    )))
                }
            };
            m.model
                .set_element_local_distributed_load(a.id, comp, a.q1, a.q2)
                .map_err(|e| OpError::invalid_model(format!("setFrameLoad({}): {e}", a.id)))?;
        }
        "setFrame3DReleases" => {
            let a: SetFrame3DReleasesArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "setFrame3DReleases")?;
            el.set_release_bits(a.release_i, a.release_j).map_err(|e| {
                OpError::invalid_model(format!("setFrame3DReleases({}): {e}", a.id))
            })?;
        }
        "setElementTemperature" | "setFrameTemperature" | "setShellTemperature" => {
            let a: SetTemperatureArgs = parse_args(op, args)?;
            if !a.dt_uniform.is_finite() || !a.dt_gradient.is_finite() || !a.alpha.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "{op}: dtUniform/dtGradient/alpha must be finite"
                )));
            }
            m.model
                .set_element_temperature(a.id, a.dt_uniform, a.dt_gradient, a.alpha)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "setSolidTemperature" => {
            let a: SetSolidTemperatureArgs = parse_args(op, args)?;
            if !a.dt_uniform.is_finite() || !a.alpha.is_finite() {
                return Err(OpError::invalid_model(
                    "setSolidTemperature: dtUniform/alpha must be finite",
                ));
            }
            if !m.model.elements.iter().any(|e| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "setSolidTemperature: unknown element {}",
                    a.id
                )));
            }
            m.model
                .set_element_temperature(a.id, a.dt_uniform, 0.0, a.alpha)
                .map_err(|e| {
                    OpError::invalid_model(format!("setSolidTemperature({}): {e}", a.id))
                })?;
        }
        "setFrameSectionDepth" => {
            let a: SetFrameSectionDepthArgs = parse_args(op, args)?;
            if !a.depth.is_finite() || a.depth <= 0.0 {
                return Err(OpError::invalid_model(format!(
                    "setFrameSectionDepth: depth must be positive and finite (m), got {}",
                    a.depth
                )));
            }
            let el = find_element_mut(m, a.id, "setFrameSectionDepth")?;
            el.set_section_depth(a.depth).map_err(|e| {
                OpError::invalid_model(format!("setFrameSectionDepth({}): {e}", a.id))
            })?;
        }
        "setElementInitialStrain" => {
            let a: SetInitialStrainArgs = parse_args(op, args)?;
            if !a.eps0.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "setElementInitialStrain: eps0 must be finite, got {}",
                    a.eps0
                )));
            }
            let el = find_element_mut(m, a.id, "setElementInitialStrain")?;
            el.set_initial_strain(a.eps0).map_err(|e| {
                OpError::invalid_model(format!("setElementInitialStrain({}): {e}", a.id))
            })?;
        }
        "setCatenaryDistributedLoad" => {
            let a: SetCatenaryDistributedLoadArgs = parse_args(op, args)?;
            m.model
                .set_catenary_distributed_load(
                    a.id,
                    [a.wx, a.wy, a.wz],
                    a.proportional.unwrap_or(true),
                )
                .map_err(|e| {
                    OpError::invalid_model(format!("setCatenaryDistributedLoad({}): {e}", a.id))
                })?;
        }
        "setCatenaryLineLoads" => {
            let a: SetCatenaryLineLoadsArgs = parse_args(op, args)?;
            let mut loads = Vec::with_capacity(a.loads.len());
            for (i, spec) in a.loads.iter().enumerate() {
                let frame = parse_catenary_frame(
                    spec.frame.as_deref(),
                    &format!("setCatenaryLineLoads({}) 第 {i} 条", a.id),
                )?;
                loads.push(CatenaryLineLoad {
                    frame,
                    start: spec.start,
                    end: spec.end,
                    proportional: spec.proportional.unwrap_or(true),
                });
            }
            let el = find_element_mut(m, a.id, "setCatenaryLineLoads")?;
            el.set_catenary_line_loads(loads).map_err(|e| {
                OpError::invalid_model(format!("setCatenaryLineLoads({}): {e}", a.id))
            })?;
        }
        "clearCatenaryLineLoads" => {
            let a: ClearCatenaryLoadsArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "clearCatenaryLineLoads")?;
            el.clear_catenary_line_loads().map_err(|e| {
                OpError::invalid_model(format!("clearCatenaryLineLoads({}): {e}", a.id))
            })?;
        }
        "addCatenaryLineLoad" => {
            let a: AddCatenaryLineLoadArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "addCatenaryLineLoad")?;
            el.add_catenary_line_load(CatenaryLineLoad {
                frame: if a.local {
                    CatenaryLoadFrame::Local
                } else {
                    CatenaryLoadFrame::Global
                },
                start: [a.s0x, a.s0y, a.s0z],
                end: [a.s1x, a.s1y, a.s1z],
                proportional: a.proportional.unwrap_or(true),
            })
            .map_err(|e| OpError::invalid_model(format!("addCatenaryLineLoad({}): {e}", a.id)))?;
        }
        "clearCatenaryPointLoads" => {
            let a: ClearCatenaryLoadsArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "clearCatenaryPointLoads")?;
            el.clear_catenary_point_loads().map_err(|e| {
                OpError::invalid_model(format!("clearCatenaryPointLoads({}): {e}", a.id))
            })?;
        }
        "addCatenaryPointLoad" => {
            let a: AddCatenaryPointLoadArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "addCatenaryPointLoad")?;
            el.add_catenary_point_load(CatenaryPointLoad {
                frame: if a.local {
                    CatenaryLoadFrame::Local
                } else {
                    CatenaryLoadFrame::Global
                },
                at_fraction: a.at_fraction,
                force: [a.fx, a.fy, a.fz],
                proportional: a.proportional.unwrap_or(true),
            })
            .map_err(|e| OpError::invalid_model(format!("addCatenaryPointLoad({}): {e}", a.id)))?;
        }
        "setCatenaryPointLoads" => {
            let a: SetCatenaryPointLoadsArgs = parse_args(op, args)?;
            let mut loads = Vec::with_capacity(a.loads.len());
            for (i, spec) in a.loads.iter().enumerate() {
                let frame = parse_catenary_frame(
                    spec.frame.as_deref(),
                    &format!("setCatenaryPointLoads({}) 第 {i} 条", a.id),
                )?;
                loads.push(CatenaryPointLoad {
                    frame,
                    at_fraction: spec.at_fraction,
                    force: spec.force,
                    proportional: spec.proportional.unwrap_or(true),
                });
            }
            let el = find_element_mut(m, a.id, "setCatenaryPointLoads")?;
            el.set_catenary_point_loads(loads).map_err(|e| {
                OpError::invalid_model(format!("setCatenaryPointLoads({}): {e}", a.id))
            })?;
        }
        "setCatenaryTemperature" => {
            let a: SetCatenaryTemperatureArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "setCatenaryTemperature")?;
            el.set_catenary_temperature(a.delta_t, a.alpha)
                .map_err(|e| {
                    OpError::invalid_model(format!("setCatenaryTemperature({}): {e}", a.id))
                })?;
        }
        "setCatenaryInitialStrainLoad" => {
            let a: SetCatenaryInitialStrainLoadArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, "setCatenaryInitialStrainLoad")?;
            el.set_catenary_initial_strain_load(a.eps).map_err(|e| {
                OpError::invalid_model(format!("setCatenaryInitialStrainLoad({}): {e}", a.id))
            })?;
        }
        "setElementInitialStrain2D" => {
            let a: SetInitialStrain2DArgs = parse_args(op, args)?;
            if !a.ex.is_finite() || !a.ey.is_finite() || !a.gxy.is_finite() {
                return Err(OpError::invalid_model(
                    "setElementInitialStrain2D: ex/ey/gxy must be finite",
                ));
            }
            if !m.model.elements.iter().any(|e| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "setElementInitialStrain2D: unknown element {}",
                    a.id
                )));
            }
            m.model
                .set_element_initial_strain_2d(a.id, a.ex, a.ey, a.gxy)
                .map_err(|e| {
                    OpError::invalid_model(format!("setElementInitialStrain2D({}): {e}", a.id))
                })?;
        }
        "setShellMembraneLoad" => {
            let a: SetShellMembraneLoadArgs = parse_args(op, args)?;
            if !a.q1.is_finite() || !a.q2.is_finite() {
                return Err(OpError::invalid_model(
                    "setShellMembraneLoad: q1/q2 must be finite",
                ));
            }
            let el = find_element_mut(m, a.id, "setShellMembraneLoad")?;
            el.set_membrane_load(a.q1, a.q2).map_err(|e| {
                OpError::invalid_model(format!("setShellMembraneLoad({}): {e}", a.id))
            })?;
        }
        "setHex8FacePressure" | "setTet4FacePressure" => {
            let a: SetFacePressureArgs = parse_args(op, args)?;
            m.model
                .set_element_face_pressure(a.id, a.face as usize, a.q)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "setFrame3DOrthoShear" => {
            let a: SetFrame3DOrthoShearArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, op)?;
            el.set_frame_ortho_shear(a.g_y, a.g_z, a.g_torsion)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "setElementShearModulus" => {
            let a: SetElementShearModulusArgs = parse_args(op, args)?;
            let el = find_element_mut(m, a.id, op)?;
            el.set_shear_modulus(a.g)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "setElementOrthotropic2D" => {
            let a: SetElementOrthotropic2DArgs = parse_args(op, args)?;
            // 与 wasm `setElementOrthotropic2D` 相同：成组校验先于单元定位。
            let (mat, ts) = build_ortho2d(
                op, a.id, a.e1, a.e2, a.nu12, a.g12, a.e3, a.nu13, a.nu23, a.alpha1, a.alpha2,
                a.g13, a.g23,
            )?;
            let el = find_element_mut(m, a.id, op)?;
            el.set_orthotropic_2d(mat, a.mat_angle_rad, ts)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "setElementOrthotropic3D" => {
            let a: SetElementOrthotropic3DArgs = parse_args(op, args)?;
            // 长度校验与 wasm 同序：先于单元定位；错误的 localAngles/matAxes 长度是
            // 参数语义错误（INVALID_MODEL），不是未知字段。
            let local_angles = match &a.local_angles {
                Some(v) => {
                    if v.len() != 3 {
                        return Err(OpError::invalid_model(format!(
                            "{op}({}): localAngles must have length 3, got {}",
                            a.id,
                            v.len()
                        )));
                    }
                    Some([v[0], v[1], v[2]])
                }
                None => None,
            };
            let mat_axes = match &a.mat_axes {
                Some(v) => {
                    if v.len() != 9 {
                        return Err(OpError::invalid_model(format!(
                            "{op}({}): matAxes must have length 9, got {}",
                            a.id,
                            v.len()
                        )));
                    }
                    Some([[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]])
                }
                None => None,
            };
            let mut mat = Orthotropic3D::new(
                a.e1, a.e2, a.e3, a.nu12, a.nu23, a.nu13, a.g12, a.g23, a.g13,
            );
            if a.alpha1.is_some() || a.alpha2.is_some() || a.alpha3.is_some() {
                mat = mat.with_thermal(
                    a.alpha1.unwrap_or(0.0),
                    a.alpha2.unwrap_or(0.0),
                    a.alpha3.unwrap_or(0.0),
                );
            }
            let el = find_element_mut(m, a.id, op)?;
            el.set_orthotropic_3d(mat, local_angles, mat_axes)
                .map_err(|e| OpError::invalid_model(format!("{op}({}): {e}", a.id)))?;
        }
        "fixNode" => {
            let a: FixNodeArgs = parse_args(op, args)?;
            let comps: Vec<usize> = a.comps.iter().map(|&c| c as usize).collect();
            m.model
                .fix(a.node, &comps)
                .map_err(|e| OpError::invalid_model(format!("fixNode({}): {e}", a.node)))?;
        }
        "setConstraint" | "prescribeNode" => {
            let a: SetConstraintArgs = parse_args(op, args)?;
            m.model
                .set_constraint(a.node, a.comp as usize, a.value)
                .map_err(|e| OpError::invalid_model(format!("setConstraint({}): {e}", a.node)))?;
        }
        "addSpring" => {
            let a: AddSpringArgs = parse_args(op, args)?;
            m.model
                .add_spring(a.node, a.comp as usize, a.k)
                .map_err(|e| OpError::invalid_model(format!("addSpring({}): {e}", a.node)))?;
        }
        "addMPC" => {
            let a: AddMpcArgs = parse_args(op, args)?;
            if a.master_nodes.len() != a.master_comps.len() || a.master_nodes.len() != a.coefs.len()
            {
                return Err(OpError::invalid_args(format!(
                    "addMPC: masterNodes({}) / masterComps({}) / coefs({}) must have the same length",
                    a.master_nodes.len(),
                    a.master_comps.len(),
                    a.coefs.len()
                )));
            }
            let masters: Vec<(DofRef, f64)> = a
                .master_nodes
                .iter()
                .zip(a.master_comps.iter())
                .zip(a.coefs.iter())
                .map(|((&n, &c), &k)| (DofRef::new(n, c as usize), k))
                .collect();
            m.model
                .add_mpc(
                    DofRef::new(a.slave_node, a.slave_comp as usize),
                    &masters,
                    a.rhs,
                )
                .map_err(|e| OpError::invalid_model(format!("addMPC: {e}")))?;
        }
        "addRigidLink" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                master: u32,
                slave: u32,
            }
            let a: Args = parse_args(op, args)?;
            m.model
                .add_rigid_link(a.master, a.slave)
                .map_err(|e| OpError::invalid_model(format!("addRigidLink: {e}")))?;
        }
        "setNodeAxes" => {
            let a: SetNodeAxesArgs = parse_args(op, args)?;
            if a.axes.len() != 9 {
                return Err(OpError::invalid_args(format!(
                    "setNodeAxes: expected 9 row-major values (3x3), got {}",
                    a.axes.len()
                )));
            }
            let mat = [
                [a.axes[0], a.axes[1], a.axes[2]],
                [a.axes[3], a.axes[4], a.axes[5]],
                [a.axes[6], a.axes[7], a.axes[8]],
            ];
            m.model
                .set_node_axes(a.node, mat)
                .map_err(|e| OpError::invalid_model(format!("setNodeAxes({}): {e}", a.node)))?;
        }
        "clearNodeAxes" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                node: u32,
            }
            let a: Args = parse_args(op, args)?;
            m.model
                .clear_node_axes(a.node)
                .map_err(|e| OpError::invalid_model(format!("clearNodeAxes({}): {e}", a.node)))?;
        }
        "addLoad" => {
            let a: AddLoadArgs = parse_args(op, args)?;
            check_load_dof(m, a.node, a.comp, op)?;
            if !a.value.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "addLoad(node {}, comp {}): value must be finite, got {}",
                    a.node, a.comp, a.value
                )));
            }
            *m.loads.entry((a.node, a.comp as usize)).or_insert(0.0) += a.value;
        }
        "setLoad" => {
            let a: AddLoadArgs = parse_args(op, args)?;
            check_load_dof(m, a.node, a.comp, op)?;
            if !a.value.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "setLoad(node {}, comp {}): value must be finite, got {}",
                    a.node, a.comp, a.value
                )));
            }
            m.loads.insert((a.node, a.comp as usize), a.value);
        }
        "clearLoads" => {
            // 不接受任何参数（未知字段显式失败）。
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {}
            let _: Args = parse_args(op, args)?;
            // 与 wasm `clearLoads` 同一语义：先全量预检/清除单元荷载，成功后再
            // 清节点荷载；单元清除失败时节点荷载保持不动（不留半状态）。
            m.model
                .clear_all_element_loads()
                .map_err(|e| element_load_error(op, 0, e))?;
            m.loads.clear();
        }
        "setElementPressure" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                pressure: f64,
            }
            let a: Args = parse_args(op, args)?;
            if !a.pressure.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "setElementPressure({}): pressure must be finite, got {}",
                    a.id, a.pressure
                )));
            }
            m.model
                .set_element_pressure(a.id, a.pressure)
                .map_err(|e| element_load_error(op, a.id, e))?;
        }
        "clearElementLoad" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
            }
            let a: Args = parse_args(op, args)?;
            m.model
                .clear_element_loads(a.id)
                .map_err(|e| element_load_error(op, a.id, e))?;
        }
        "addPattern" => {
            let a: AddPatternArgs = parse_args(op, args)?;
            let series = closed_form_series(
                &a.kind,
                a.a.unwrap_or(0.0),
                a.b.unwrap_or(0.0),
                a.c.unwrap_or(0.0),
            )?;
            check_load_dof(m, a.node, a.comp, op)?;
            m.patterns.push(LoadPattern {
                node: a.node,
                comp: a.comp as usize,
                series,
            });
        }
        "addPatternTable" => {
            let a: AddPatternTableArgs = parse_args(op, args)?;
            check_load_dof(m, a.node, a.comp, op)?;
            let series = TimeSeries::table(a.times, a.values)
                .map_err(|e| OpError::invalid_args(format!("addPatternTable: {e}")))?;
            m.patterns.push(LoadPattern {
                node: a.node,
                comp: a.comp as usize,
                series,
            });
        }
        "setGroundMotion" => {
            let a: SetGroundMotionArgs = parse_args(op, args)?;
            let series = closed_form_series(
                &a.kind,
                a.a.unwrap_or(0.0),
                a.b.unwrap_or(0.0),
                a.c.unwrap_or(0.0),
            )?;
            m.ground_motion = Some(
                GroundMotion::new(a.comp as usize, series)
                    .map_err(|e| OpError::invalid_args(format!("setGroundMotion: {e}")))?,
            );
        }
        "setGroundMotionTable" => {
            let a: SetGroundMotionTableArgs = parse_args(op, args)?;
            let series = TimeSeries::table(a.times, a.values)
                .map_err(|e| OpError::invalid_args(format!("setGroundMotionTable: {e}")))?;
            m.ground_motion = Some(
                GroundMotion::new(a.comp as usize, series)
                    .map_err(|e| OpError::invalid_args(format!("setGroundMotionTable: {e}")))?,
            );
        }
        "clearGroundMotion" => {
            let _: EmptyArgs = parse_args(op, args)?;
            m.ground_motion = None;
        }
        other => return Err(OpError::invalid_op(other)),
    }
    m.ops += 1;
    Ok(())
}

fn find_element_mut<'a>(
    m: &'a mut ModelState,
    id: u32,
    api: &str,
) -> Result<&'a mut Box<dyn Element>, OpError> {
    m.model
        .elements
        .iter_mut()
        .find(|e| e.id() == id)
        .ok_or_else(|| OpError::invalid_model(format!("{api}: unknown element {id}")))
}

fn check_load_dof(m: &ModelState, node: u32, comp: u32, api: &str) -> Result<(), OpError> {
    m.model
        .dof_ref_index(DofRef::new(node, comp as usize))
        .map(|_| ())
        .map_err(|e| OpError::invalid_model(format!("{api}(node {node}, comp {comp}): {e}")))
}

// ===========================================================================
// 施工阶段程序（`FemrsStagedModel`）：记录建模操作、求解时按阶段重放
// ===========================================================================

/// 施工阶段单元（与 wasm `StagedFemModel` 的 6 类杆系单元一致）。
enum StagedElem {
    Frame3D {
        id: u32,
        n: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        density: f64,
    },
    Frame3DCorotational {
        id: u32,
        n: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        density: f64,
    },
    Frame3DPlastic {
        id: u32,
        n: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        my_i: f64,
        mz_i: f64,
        my_j: f64,
        mz_j: f64,
        alpha: f64,
        density: f64,
    },
    Truss {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        density: f64,
    },
    TrussCorotational {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        density: f64,
    },
    Cable {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        eps0: f64,
        density: f64,
    },
    Shell3 {
        id: u32,
        n: [u32; 3],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    },
    Shell4 {
        id: u32,
        n: [u32; 4],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    },
    CatenaryCable {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        /// 设计构形下的无应力原长（出生阶段按实际安装弦长重算）。
        unstressed_length: f64,
        density: f64,
    },
}

impl StagedElem {
    fn id(&self) -> u32 {
        match self {
            StagedElem::Frame3D { id, .. }
            | StagedElem::Frame3DCorotational { id, .. }
            | StagedElem::Frame3DPlastic { id, .. }
            | StagedElem::Truss { id, .. }
            | StagedElem::TrussCorotational { id, .. }
            | StagedElem::Cable { id, .. }
            | StagedElem::Shell3 { id, .. }
            | StagedElem::Shell4 { id, .. }
            | StagedElem::CatenaryCable { id, .. } => *id,
        }
    }

    /// 端力参照系（与 wasm `StagedFemModel` 同一口径）。
    fn force_basis(&self) -> &'static str {
        match self {
            StagedElem::Frame3D { .. }
            | StagedElem::Frame3DPlastic { .. }
            | StagedElem::Frame3DCorotational { .. }
            | StagedElem::TrussCorotational { .. } => "local",
            StagedElem::Truss { .. }
            | StagedElem::Cable { .. }
            | StagedElem::Shell3 { .. }
            | StagedElem::Shell4 { .. }
            | StagedElem::CatenaryCable { .. } => "global",
        }
    }

    fn force_type(&self) -> &'static str {
        match self {
            StagedElem::Frame3D { .. } => "frame3d",
            StagedElem::Frame3DCorotational { .. } => "frame3d-corotational",
            StagedElem::Frame3DPlastic { .. } => "frame3d-plastic",
            StagedElem::Truss { .. } => "truss",
            StagedElem::TrussCorotational { .. } => "truss-corotational",
            StagedElem::Cable { .. } => "cable",
            StagedElem::Shell3 { .. } => "shell3",
            StagedElem::Shell4 { .. } => "shell4",
            StagedElem::CatenaryCable { .. } => "catenary-cable",
        }
    }

    fn build(&self, ndim: usize) -> Result<Box<dyn Element>, OpError> {
        Ok(match self {
            StagedElem::Frame3D {
                id,
                n,
                e,
                nu,
                a,
                iy,
                iz,
                j,
                density,
            } => Box::new(Frame3D::new(*id, *n, *e, *nu, *a, *iy, *iz, *j).with_density(*density)),
            StagedElem::Frame3DCorotational {
                id,
                n,
                e,
                nu,
                a,
                iy,
                iz,
                j,
                density,
            } => Box::new(
                Frame3DCorotational::new(*id, *n, *e, *nu, *a, *iy, *iz, *j).with_density(*density),
            ),
            StagedElem::Frame3DPlastic {
                id,
                n,
                e,
                nu,
                a,
                iy,
                iz,
                j,
                my_i,
                mz_i,
                my_j,
                mz_j,
                alpha,
                density,
            } => {
                let alpha = if *alpha > 0.0 { *alpha } else { 0.02 };
                Box::new(
                    Frame3DPlastic::new(*id, *n, *e, *nu, *a, *iy, *iz, *j)
                        .with_hinges(*my_i, *mz_i, *my_j, *mz_j)
                        .with_hardening(alpha)
                        .with_density(*density),
                )
            }
            StagedElem::Truss {
                id,
                n,
                e,
                a,
                density,
            } => Box::new(Truss::new(*id, *n, *e, *a, ndim).with_density(*density)),
            StagedElem::TrussCorotational {
                id,
                n,
                e,
                a,
                density,
            } => Box::new(TrussCorotational::new(*id, *n, *e, *a, ndim).with_density(*density)),
            StagedElem::Cable {
                id,
                n,
                e,
                a,
                eps0,
                density,
            } => {
                let mut el = Cable::new(*id, *n, *e, *a, ndim).with_density(*density);
                if *eps0 != 0.0 {
                    el = el.with_initial_strain(*eps0);
                }
                Box::new(el)
            }
            StagedElem::Shell3 {
                id,
                n,
                e,
                nu,
                thickness,
                density,
                pressure,
            } => {
                let mut el = Shell3::new(*id, *n, *e, *nu, *thickness).with_density(*density);
                if let Some(q) = pressure {
                    el = el.with_pressure(*q);
                }
                Box::new(el)
            }
            StagedElem::Shell4 {
                id,
                n,
                e,
                nu,
                thickness,
                density,
                pressure,
            } => {
                let mut el = Shell4::new(*id, *n, *e, *nu, *thickness).with_density(*density);
                if let Some(q) = pressure {
                    el = el.with_pressure(*q);
                }
                Box::new(el)
            }
            StagedElem::CatenaryCable {
                id,
                n,
                e,
                a,
                unstressed_length,
                density,
            } => Box::new(
                CatenaryCable::new(*id, *n, *e, *a, *unstressed_length, ndim)
                    .with_density(*density),
            ),
        })
    }
}

/// `(单元 id, 正交材料, 材料角 rad, 可选横向剪切 (g13, g23))`
type ShellOrtho2DEntry = (u32, Orthotropic2D, f64, Option<(f64, f64)>);

/// 施工阶段建模状态（与 wasm `StagedFemModel` 同构）。
pub struct StagedState {
    ndf: usize,
    dim: Option<usize>,
    nodes: Vec<(u32, [f64; 3])>,
    constraints: Vec<(u32, usize)>,
    /// 每个阶段的 `gravity`（新激活单元的自重加速度）。
    stages: Vec<f64>,
    /// `(出生阶段, 单元定义)`
    elems: Vec<(usize, StagedElem)>,
    /// `(阶段, 结点, 分量, 值)` 阶段增量荷载
    loads: Vec<(usize, u32, usize, f64)>,
    /// `(单元 id, 局部分量, q1, q2)` 单元自身分布荷载（每个阶段都重建）
    udls: Vec<(u32, usize, f64, f64)>,
    /// `(单元 id, q1, q2)` 壳的面内（膜）均布牵引（每个阶段都重建）
    shell_membrane_loads: Vec<(u32, f64, f64)>,
    /// `(单元 id, 全局均布荷载 [wx,wy,wz], 是否比例)`：悬链线索荷载（每个阶段重建）
    catenary_loads: Vec<(u32, [f64; 3], bool)>,
    /// `(单元 id, 线荷载)`：悬链线索梯形/局部线荷载（每个阶段重建）
    catenary_line_loads: Vec<(u32, CatenaryLineLoad)>,
    /// `(单元 id, 索内集中力)`：悬链线索弧长内部集中荷载（每个阶段重建）
    catenary_point_loads: Vec<(u32, CatenaryPointLoad)>,
    /// `(单元 id, deltaT, alpha)`：悬链线索温度荷载（每个阶段重建）
    catenary_temperatures: Vec<(u32, f64, f64)>,
    /// `(单元 id, eps)`：悬链线索独立初应变荷载（每个阶段重建）
    catenary_initial_strains: Vec<(u32, f64)>,
    /// `(单元 id, 正交材料, 材料角 rad, 可选横向剪切 (g13, g23))`
    shell_ortho_2d: Vec<ShellOrtho2DEntry>,
    /// `(单元 id, dt_uniform, dt_gradient, alpha)`
    element_temperatures: Vec<(u32, f64, f64, f64)>,
    /// `(单元 id, ex, ey, gxy)`
    shell_initial_strains_2d: Vec<(u32, f64, f64, f64)>,
    pub ops: usize,
}

impl StagedState {
    pub fn new(ndf: usize, dim: Option<usize>) -> Result<Self, OpError> {
        if ndf == 0 || ndf > 6 {
            return Err(OpError::invalid_model(format!(
                "invalid ndf {ndf}: expected 1..=6 (limits.ndfMax)"
            )));
        }
        if let Some(d) = dim {
            Model::new_with_dim(ndf, d).map_err(|e| OpError::invalid_model(e.to_string()))?;
        }
        Ok(Self {
            ndf,
            dim,
            nodes: Vec::new(),
            constraints: Vec::new(),
            stages: Vec::new(),
            elems: Vec::new(),
            loads: Vec::new(),
            udls: Vec::new(),
            shell_membrane_loads: Vec::new(),
            catenary_loads: Vec::new(),
            catenary_line_loads: Vec::new(),
            catenary_point_loads: Vec::new(),
            catenary_temperatures: Vec::new(),
            catenary_initial_strains: Vec::new(),
            shell_ortho_2d: Vec::new(),
            element_temperatures: Vec::new(),
            shell_initial_strains_2d: Vec::new(),
            ops: 0,
        })
    }

    fn current_stage(&self) -> Result<usize, OpError> {
        if self.stages.is_empty() {
            return Err(OpError::invalid_model(
                "no construction stage yet: call beginStage(gravity) before adding elements/loads",
            ));
        }
        Ok(self.stages.len() - 1)
    }

    fn check_new_element_id(&self, id: u32) -> Result<(), OpError> {
        if self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(OpError::invalid_model(format!(
                "element id {id} duplicated: staged element ids must be globally unique"
            )));
        }
        Ok(())
    }

    fn density(density: Option<f64>) -> Result<f64, OpError> {
        match density {
            None => Ok(0.0),
            Some(rho) if rho.is_finite() && rho >= 0.0 => Ok(rho),
            Some(rho) => Err(OpError::invalid_model(format!(
                "density must be a non-negative finite value (kg/m^3), got {rho}"
            ))),
        }
    }

    fn staged_ndim(&self) -> usize {
        let dim = self.dim.unwrap_or(self.ndf.min(3));
        self.ndf.min(dim)
    }

    /// 按阶段重放：阶段 `k` 的活动子模型 + 该阶段的增量荷载。
    pub fn build_stage(&self, k: usize) -> Result<(Model, Loads), OpError> {
        let mut m = match self.dim {
            Some(d) => Model::new_with_dim(self.ndf, d)
                .map_err(|e| OpError::invalid_model(e.to_string()))?,
            None => Model::new(self.ndf),
        };
        for (id, xyz) in &self.nodes {
            m.add_node(*id, *xyz)
                .map_err(|e| OpError::invalid_model(format!("staged add_node({id}): {e}")))?;
        }
        for (node, comp) in &self.constraints {
            m.fix(*node, &[*comp])
                .map_err(|e| OpError::invalid_model(format!("staged fix({node}): {e}")))?;
        }
        let ndim = m.ndf.min(m.dim());
        for (stage, def) in &self.elems {
            if *stage > k {
                continue;
            }
            let mut el = def.build(ndim)?;
            let id = def.id();
            for (mid, q1, q2) in &self.shell_membrane_loads {
                if *mid == id {
                    el.set_membrane_load(*q1, *q2).map_err(|e| {
                        OpError::invalid_model(format!("staged setShellMembraneLoad({id}): {e}"))
                    })?;
                }
            }
            for (eid, ortho, angle, ts) in &self.shell_ortho_2d {
                if *eid == id {
                    el.set_orthotropic_2d(*ortho, *angle, *ts).map_err(|e| {
                        OpError::invalid_model(format!("staged setElementOrthotropic2D({id}): {e}"))
                    })?;
                }
            }
            m.add_element(el)
                .map_err(|e| OpError::invalid_model(format!("staged add_element({id}): {e}")))?;
            for (eid, comp, q1, q2) in &self.udls {
                if *eid == id {
                    m.set_element_local_distributed_load(*eid, *comp, *q1, *q2)
                        .map_err(|e| {
                            OpError::invalid_model(format!("staged setFrameLoad({eid}): {e}"))
                        })?;
                }
            }
            for (eid, w, proportional) in &self.catenary_loads {
                if *eid == id {
                    m.set_catenary_distributed_load(*eid, *w, *proportional)
                        .map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged setCatenaryDistributedLoad({eid}): {e}"
                            ))
                        })?;
                }
            }
            if let Some(el_mut) = m.elements.last_mut() {
                for (eid, load) in &self.catenary_line_loads {
                    if *eid == id {
                        el_mut.add_catenary_line_load(*load).map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged addCatenaryLineLoad({eid}): {e}"
                            ))
                        })?;
                    }
                }
                for (eid, load) in &self.catenary_point_loads {
                    if *eid == id {
                        el_mut.add_catenary_point_load(*load).map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged addCatenaryPointLoad({eid}): {e}"
                            ))
                        })?;
                    }
                }
                for (eid, dt, alpha) in &self.catenary_temperatures {
                    if *eid == id {
                        el_mut.set_catenary_temperature(*dt, *alpha).map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged setCatenaryTemperature({eid}): {e}"
                            ))
                        })?;
                    }
                }
                for (eid, eps) in &self.catenary_initial_strains {
                    if *eid == id {
                        el_mut.set_catenary_initial_strain_load(*eps).map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged setCatenaryInitialStrainLoad({eid}): {e}"
                            ))
                        })?;
                    }
                }
            }
            for (eid, dt_u, dt_g, alpha) in &self.element_temperatures {
                if *eid == id {
                    m.set_element_temperature(*eid, *dt_u, *dt_g, *alpha)
                        .map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged setElementTemperature({eid}): {e}"
                            ))
                        })?;
                }
            }
            for (eid, ex, ey, gxy) in &self.shell_initial_strains_2d {
                if *eid == id {
                    m.set_element_initial_strain_2d(*eid, *ex, *ey, *gxy)
                        .map_err(|e| {
                            OpError::invalid_model(format!(
                                "staged setElementInitialStrain2D({eid}): {e}"
                            ))
                        })?;
                }
            }
        }
        let mut loads = Loads::new();
        for (stage, node, comp, value) in &self.loads {
            if *stage == k {
                *loads.entry((*node, *comp)).or_insert(0.0) += *value;
            }
        }
        Ok((m, loads))
    }

    pub fn stage_gravities(&self) -> &[f64] {
        &self.stages
    }

    /// 施工阶段结果元数据用的单元类型 / 端力参照系（去重，按出现顺序）。
    pub fn element_records(&self) -> Vec<ElemRecord> {
        let mut out = Vec::new();
        for (_, def) in &self.elems {
            if !out.iter().any(|r: &ElemRecord| r.id == def.id()) {
                out.push(ElemRecord {
                    id: def.id(),
                    element_type: def.force_type(),
                    force_basis: def.force_basis(),
                });
            }
        }
        out
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn element_count(&self) -> usize {
        self.elems.len()
    }

    pub fn stage_count(&self) -> usize {
        self.stages.len()
    }
}

/// 施加一个 `FemrsStagedModel` op。
pub fn apply_staged_op(s: &mut StagedState, op: &str, args: &Value) -> Result<(), OpError> {
    match op {
        "addNode" => {
            let a: AddNodeArgs = parse_args(op, args)?;
            if s.nodes.iter().any(|(n, _)| *n == a.id) {
                return Err(OpError::invalid_model(format!(
                    "duplicate node id {} in staged program",
                    a.id
                )));
            }
            s.nodes.push((a.id, [a.x, a.y, a.z]));
        }
        "fixNode" => {
            let a: FixNodeArgs = parse_args(op, args)?;
            if !s.nodes.iter().any(|(n, _)| *n == a.node) {
                return Err(OpError::invalid_model(format!(
                    "fixNode({}): node not added yet",
                    a.node
                )));
            }
            for &c in &a.comps {
                if (c as usize) >= s.ndf {
                    return Err(OpError::invalid_model(format!(
                        "fixNode({}): component {c} exceeds ndf {}",
                        a.node, s.ndf
                    )));
                }
                s.constraints.push((a.node, c as usize));
            }
        }
        "beginStage" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                gravity: f64,
            }
            let a: Args = parse_args(op, args)?;
            if !a.gravity.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "beginStage: gravity must be finite, got {}",
                    a.gravity
                )));
            }
            s.stages.push(a.gravity);
        }
        "addFrame3D" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                iy: f64,
                iz: f64,
                j: f64,
                nu: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::Frame3D {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    nu: a.nu,
                    a: a.a,
                    iy: a.iy,
                    iz: a.iz,
                    j: a.j,
                    density,
                },
            ));
        }
        "addFrame3DCorotational" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                iy: f64,
                iz: f64,
                j: f64,
                nu: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::Frame3DCorotational {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    nu: a.nu,
                    a: a.a,
                    iy: a.iy,
                    iz: a.iz,
                    j: a.j,
                    density,
                },
            ));
        }
        "addFrame3DPlastic" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                iy: f64,
                iz: f64,
                j: f64,
                nu: f64,
                my_i: f64,
                mz_i: f64,
                my_j: f64,
                mz_j: f64,
                alpha: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::Frame3DPlastic {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    nu: a.nu,
                    a: a.a,
                    iy: a.iy,
                    iz: a.iz,
                    j: a.j,
                    my_i: a.my_i,
                    mz_i: a.mz_i,
                    my_j: a.my_j,
                    mz_j: a.mz_j,
                    alpha: a.alpha,
                    density,
                },
            ));
        }
        "addTruss" => {
            let a: AddTrussArgs = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::Truss {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    a: a.a,
                    density,
                },
            ));
        }
        "addTrussCorotational" => {
            let a: AddTrussCorotationalArgs = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::TrussCorotational {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    a: a.a,
                    density,
                },
            ));
        }
        "addCable" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                eps0: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            s.elems.push((
                stage,
                StagedElem::Cable {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    a: a.a,
                    eps0: a.eps0,
                    density,
                },
            ));
        }
        "addCatenaryCable" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                unstressed_length: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            if !s.nodes.iter().any(|(id, _)| *id == a.n1)
                || !s.nodes.iter().any(|(id, _)| *id == a.n2)
            {
                return Err(OpError::invalid_model(
                    "staged addCatenaryCable: endpoints must be added with addNode first",
                ));
            }
            let ndim = s.staged_ndim();
            CatenaryCable::new(a.id, [a.n1, a.n2], a.e, a.a, a.unstressed_length, ndim)
                .validate()
                .map_err(|e| {
                    OpError::invalid_model(format!("staged addCatenaryCable({}): {e}", a.id))
                })?;
            s.elems.push((
                stage,
                StagedElem::CatenaryCable {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    a: a.a,
                    unstressed_length: a.unstressed_length,
                    density,
                },
            ));
        }
        "addCatenaryCableFromStrain" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                n1: u32,
                n2: u32,
                e: f64,
                a: f64,
                eps0: f64,
                #[serde(default)]
                density: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(a.density)?;
            let find_node = |node: u32| {
                s.nodes
                    .iter()
                    .find(|(id, _)| *id == node)
                    .map(|(_, xyz)| *xyz)
            };
            let p1 = find_node(a.n1).ok_or_else(|| {
                OpError::invalid_model(
                    "staged addCatenaryCableFromStrain: endpoint must be added with addNode first",
                )
            })?;
            let p2 = find_node(a.n2).ok_or_else(|| {
                OpError::invalid_model(
                    "staged addCatenaryCableFromStrain: endpoint must be added with addNode first",
                )
            })?;
            let reference = CatenaryCable::from_initial_strain(
                a.id,
                [a.n1, a.n2],
                a.e,
                a.a,
                a.eps0,
                s.staged_ndim(),
                [p1, p2],
            )
            .map_err(|e| {
                OpError::invalid_model(format!("staged addCatenaryCableFromStrain({}): {e}", a.id))
            })?;
            reference.validate().map_err(|e| {
                OpError::invalid_model(format!("staged addCatenaryCableFromStrain({}): {e}", a.id))
            })?;
            s.elems.push((
                stage,
                StagedElem::CatenaryCable {
                    id: a.id,
                    n: [a.n1, a.n2],
                    e: a.e,
                    a: a.a,
                    unstressed_length: reference.unstressed_length,
                    density,
                },
            ));
        }
        "setCatenaryDistributedLoad" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                wx: f64,
                wy: f64,
                wz: f64,
                #[serde(default)]
                proportional: Option<bool>,
            }
            let a: Args = parse_args(op, args)?;
            if ![a.wx, a.wy, a.wz].iter().all(|v| v.is_finite()) {
                return Err(OpError::invalid_model(
                    "staged setCatenaryDistributedLoad: load components must be finite",
                ));
            }
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryDistributedLoad({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            s.catenary_loads.retain(|(id, _, _)| *id != a.id);
            s.catenary_loads
                .push((a.id, [a.wx, a.wy, a.wz], a.proportional.unwrap_or(true)));
        }
        "clearCatenaryLineLoads" => {
            let a: ClearCatenaryLoadsArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged clearCatenaryLineLoads({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            s.catenary_line_loads.retain(|(id, _)| *id != a.id);
        }
        "addCatenaryLineLoad" => {
            let a: AddCatenaryLineLoadArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged addCatenaryLineLoad({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            let start = [a.s0x, a.s0y, a.s0z];
            let end = [a.s1x, a.s1y, a.s1z];
            if start.iter().chain(end.iter()).any(|v| !v.is_finite()) {
                return Err(OpError::invalid_model(
                    "staged addCatenaryLineLoad: components must be finite",
                ));
            }
            s.catenary_line_loads.push((
                a.id,
                CatenaryLineLoad {
                    frame: if a.local {
                        CatenaryLoadFrame::Local
                    } else {
                        CatenaryLoadFrame::Global
                    },
                    start,
                    end,
                    proportional: a.proportional.unwrap_or(true),
                },
            ));
        }
        "setCatenaryLineLoads" => {
            let a: SetCatenaryLineLoadsArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryLineLoads({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            let mut loads = Vec::with_capacity(a.loads.len());
            for (i, spec) in a.loads.iter().enumerate() {
                let frame = parse_catenary_frame(
                    spec.frame.as_deref(),
                    &format!("staged setCatenaryLineLoads({}) 第 {i} 条", a.id),
                )?;
                if spec
                    .start
                    .iter()
                    .chain(spec.end.iter())
                    .any(|v| !v.is_finite())
                {
                    return Err(OpError::invalid_model(
                        "staged setCatenaryLineLoads: components must be finite",
                    ));
                }
                loads.push(CatenaryLineLoad {
                    frame,
                    start: spec.start,
                    end: spec.end,
                    proportional: spec.proportional.unwrap_or(true),
                });
            }
            s.catenary_line_loads.retain(|(id, _)| *id != a.id);
            for load in loads {
                s.catenary_line_loads.push((a.id, load));
            }
        }
        "clearCatenaryPointLoads" => {
            let a: ClearCatenaryLoadsArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged clearCatenaryPointLoads({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            s.catenary_point_loads.retain(|(id, _)| *id != a.id);
        }
        "addCatenaryPointLoad" => {
            let a: AddCatenaryPointLoadArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged addCatenaryPointLoad({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            if !a.at_fraction.is_finite() || a.at_fraction <= 0.0 || a.at_fraction >= 1.0 {
                return Err(OpError::invalid_model(format!(
                    "staged addCatenaryPointLoad({}): atFraction must be in (0, 1), got {}",
                    a.id, a.at_fraction
                )));
            }
            let force = [a.fx, a.fy, a.fz];
            if force.iter().any(|v| !v.is_finite()) {
                return Err(OpError::invalid_model(
                    "staged addCatenaryPointLoad: components must be finite",
                ));
            }
            s.catenary_point_loads.push((
                a.id,
                CatenaryPointLoad {
                    frame: if a.local {
                        CatenaryLoadFrame::Local
                    } else {
                        CatenaryLoadFrame::Global
                    },
                    at_fraction: a.at_fraction,
                    force,
                    proportional: a.proportional.unwrap_or(true),
                },
            ));
        }
        "setCatenaryPointLoads" => {
            let a: SetCatenaryPointLoadsArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryPointLoads({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            let mut loads = Vec::with_capacity(a.loads.len());
            for (i, spec) in a.loads.iter().enumerate() {
                let frame = parse_catenary_frame(
                    spec.frame.as_deref(),
                    &format!("staged setCatenaryPointLoads({}) 第 {i} 条", a.id),
                )?;
                if !spec.at_fraction.is_finite()
                    || spec.at_fraction <= 0.0
                    || spec.at_fraction >= 1.0
                {
                    return Err(OpError::invalid_model(format!(
                        "staged setCatenaryPointLoads({}): atFraction must be in (0, 1), got {}",
                        a.id, spec.at_fraction
                    )));
                }
                if spec.force.iter().any(|v| !v.is_finite()) {
                    return Err(OpError::invalid_model(
                        "staged setCatenaryPointLoads: components must be finite",
                    ));
                }
                loads.push(CatenaryPointLoad {
                    frame,
                    at_fraction: spec.at_fraction,
                    force: spec.force,
                    proportional: spec.proportional.unwrap_or(true),
                });
            }
            s.catenary_point_loads.retain(|(id, _)| *id != a.id);
            for load in loads {
                s.catenary_point_loads.push((a.id, load));
            }
        }
        "setCatenaryTemperature" => {
            let a: SetCatenaryTemperatureArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryTemperature({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            if !a.delta_t.is_finite() || !a.alpha.is_finite() {
                return Err(OpError::invalid_model(
                    "staged setCatenaryTemperature: deltaT/alpha must be finite",
                ));
            }
            s.catenary_temperatures.retain(|(id, _, _)| *id != a.id);
            s.catenary_temperatures.push((a.id, a.delta_t, a.alpha));
        }
        "setCatenaryInitialStrainLoad" => {
            let a: SetCatenaryInitialStrainLoadArgs = parse_args(op, args)?;
            if !s
                .elems
                .iter()
                .any(|(_, e)| e.id() == a.id && matches!(e, StagedElem::CatenaryCable { .. }))
            {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryInitialStrainLoad({}): element is not an added CatenaryCable",
                    a.id
                )));
            }
            if !a.eps.is_finite() || a.eps <= -1.0 {
                return Err(OpError::invalid_model(format!(
                    "staged setCatenaryInitialStrainLoad({}): eps must be finite and > -1, got {}",
                    a.id, a.eps
                )));
            }
            s.catenary_initial_strains.retain(|(id, _)| *id != a.id);
            s.catenary_initial_strains.push((a.id, a.eps));
        }
        "addShell3" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                nodes: Vec<u32>,
                e: f64,
                nu: f64,
                thickness: f64,
                #[serde(default)]
                density: f64,
                #[serde(default)]
                pressure: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            let n: [u32; 3] = nodes("staged addShell3", &a.nodes)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(Some(a.density))?;
            if let Some(q) = a.pressure {
                if !q.is_finite() {
                    return Err(OpError::invalid_model(format!(
                        "staged addShell3({}): pressure must be finite, got {q}",
                        a.id
                    )));
                }
            }
            if n.iter()
                .any(|node| !s.nodes.iter().any(|(id, _)| id == node))
            {
                return Err(OpError::invalid_model(
                    "staged addShell3: all nodes must be added with addNode first",
                ));
            }
            s.elems.push((
                stage,
                StagedElem::Shell3 {
                    id: a.id,
                    n,
                    e: a.e,
                    nu: a.nu,
                    thickness: a.thickness,
                    density,
                    pressure: a.pressure,
                },
            ));
        }
        "addShell4" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                nodes: Vec<u32>,
                e: f64,
                nu: f64,
                thickness: f64,
                #[serde(default)]
                density: f64,
                #[serde(default)]
                pressure: Option<f64>,
            }
            let a: Args = parse_args(op, args)?;
            let n: [u32; 4] = nodes("staged addShell4", &a.nodes)?;
            s.check_new_element_id(a.id)?;
            let stage = s.current_stage()?;
            let density = StagedState::density(Some(a.density))?;
            if let Some(q) = a.pressure {
                if !q.is_finite() {
                    return Err(OpError::invalid_model(format!(
                        "staged addShell4({}): pressure must be finite, got {q}",
                        a.id
                    )));
                }
            }
            if n.iter()
                .any(|node| !s.nodes.iter().any(|(id, _)| id == node))
            {
                return Err(OpError::invalid_model(
                    "staged addShell4: all nodes must be added with addNode first",
                ));
            }
            s.elems.push((
                stage,
                StagedElem::Shell4 {
                    id: a.id,
                    n,
                    e: a.e,
                    nu: a.nu,
                    thickness: a.thickness,
                    density,
                    pressure: a.pressure,
                },
            ));
        }
        "setShellMembraneLoad" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                q1: f64,
                q2: f64,
            }
            let a: Args = parse_args(op, args)?;
            if !a.q1.is_finite() || !a.q2.is_finite() {
                return Err(OpError::invalid_model(
                    "staged setShellMembraneLoad: q1/q2 must be finite",
                ));
            }
            if !s.elems.iter().any(|(_, e)| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "staged setShellMembraneLoad({}): element not added yet",
                    a.id
                )));
            }
            if !s.elems.iter().any(|(_, e)| {
                e.id() == a.id && matches!(e, StagedElem::Shell3 { .. } | StagedElem::Shell4 { .. })
            }) {
                return Err(OpError::invalid_model(format!(
                    "staged setShellMembraneLoad({}): element is not a Shell3 / Shell4",
                    a.id
                )));
            }
            s.shell_membrane_loads.retain(|(id, _, _)| *id != a.id);
            s.shell_membrane_loads.push((a.id, a.q1, a.q2));
        }
        "setElementOrthotropic2D" => {
            let a: SetElementOrthotropic2DArgs = parse_args(op, args)?;
            let (mat, ts) = build_ortho2d(
                op, a.id, a.e1, a.e2, a.nu12, a.g12, a.e3, a.nu13, a.nu23, a.alpha1, a.alpha2,
                a.g13, a.g23,
            )?;
            if !s.elems.iter().any(|(_, e)| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "staged setElementOrthotropic2D({}): element not added yet",
                    a.id
                )));
            }
            s.shell_ortho_2d.retain(|(id, _, _, _)| *id != a.id);
            s.shell_ortho_2d.push((a.id, mat, a.mat_angle_rad, ts));
        }
        "setElementTemperature" | "setFrameTemperature" | "setShellTemperature" => {
            let a: SetTemperatureArgs = parse_args(op, args)?;
            if !a.dt_uniform.is_finite() || !a.dt_gradient.is_finite() || !a.alpha.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "staged {op}: dtUniform/dtGradient/alpha must be finite"
                )));
            }
            if !s.elems.iter().any(|(_, e)| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "staged {op}({}): element not added yet",
                    a.id
                )));
            }
            s.element_temperatures.retain(|(id, _, _, _)| *id != a.id);
            s.element_temperatures
                .push((a.id, a.dt_uniform, a.dt_gradient, a.alpha));
        }
        "setElementInitialStrain2D" => {
            let a: SetInitialStrain2DArgs = parse_args(op, args)?;
            if !a.ex.is_finite() || !a.ey.is_finite() || !a.gxy.is_finite() {
                return Err(OpError::invalid_model(
                    "staged setElementInitialStrain2D: ex/ey/gxy must be finite",
                ));
            }
            if !s.elems.iter().any(|(_, e)| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "staged setElementInitialStrain2D({}): element not added yet",
                    a.id
                )));
            }
            s.shell_initial_strains_2d
                .retain(|(id, _, _, _)| *id != a.id);
            s.shell_initial_strains_2d.push((a.id, a.ex, a.ey, a.gxy));
        }
        "setFrameLoad" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase", deny_unknown_fields)]
            struct Args {
                id: u32,
                comp: u32,
                q1: f64,
                q2: f64,
            }
            let a: Args = parse_args(op, args)?;
            if !s.elems.iter().any(|(_, e)| e.id() == a.id) {
                return Err(OpError::invalid_model(format!(
                    "setFrameLoad({}): element not added yet",
                    a.id
                )));
            }
            if !a.q1.is_finite() || !a.q2.is_finite() {
                return Err(OpError::invalid_model("setFrameLoad: q1/q2 must be finite"));
            }
            s.udls
                .retain(|(eid, c, _, _)| !(*eid == a.id && *c == a.comp as usize));
            s.udls.push((a.id, a.comp as usize, a.q1, a.q2));
        }
        "addLoad" => {
            let a: AddLoadArgs = parse_args(op, args)?;
            let stage = s.current_stage()?;
            if !s.nodes.iter().any(|(n, _)| *n == a.node) {
                return Err(OpError::invalid_model(format!(
                    "addLoad(node {}): node not added yet",
                    a.node
                )));
            }
            if (a.comp as usize) >= s.ndf {
                return Err(OpError::invalid_model(format!(
                    "addLoad(node {}): component {} exceeds ndf {}",
                    a.node, a.comp, s.ndf
                )));
            }
            if !a.value.is_finite() {
                return Err(OpError::invalid_model(format!(
                    "addLoad: value must be finite, got {}",
                    a.value
                )));
            }
            s.loads.push((stage, a.node, a.comp as usize, a.value));
        }
        other => return Err(OpError::invalid_op(other)),
    }
    s.ops += 1;
    Ok(())
}

/// 程序的统一枚举。
// 两个变体大小差异（ModelState 更大）可接受：会话里每个模型只存一个，
// 且变体不需要频繁移动；用 Box 换来的间接访问收益不值得增加构造噪声。
#[allow(clippy::large_enum_variant)]
pub enum ProgramState {
    Model(ModelState),
    Staged(StagedState),
}

impl ProgramState {
    pub fn new(ndf: usize, dim: Option<usize>, kind: &str) -> Result<Self, OpError> {
        match kind {
            "model" => Ok(ProgramState::Model(ModelState::new(ndf, dim)?)),
            "staged" => Ok(ProgramState::Staged(StagedState::new(ndf, dim)?)),
            other => Err(OpError::invalid_args(format!(
                "unknown program kind '{other}'; expected \"model\" or \"staged\""
            ))),
        }
    }

    pub fn apply(&mut self, op: &str, args: &Value) -> Result<(), OpError> {
        match self {
            ProgramState::Model(m) => apply_model_op(m, op, args),
            ProgramState::Staged(s) => apply_staged_op(s, op, args),
        }
    }

    pub fn commit_check(&self) -> Result<(), OpError> {
        match self {
            ProgramState::Model(m) => m.commit_check(),
            ProgramState::Staged(s) => {
                if s.stage_count() == 0 {
                    return Err(OpError::invalid_model(
                        "staged program has no construction stage: call beginStage(gravity) at least once",
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn ops(&self) -> usize {
        match self {
            ProgramState::Model(m) => m.ops,
            ProgramState::Staged(s) => s.ops,
        }
    }

    pub fn node_count(&self) -> usize {
        match self {
            ProgramState::Model(m) => m.node_count(),
            ProgramState::Staged(s) => s.node_count(),
        }
    }

    pub fn element_count(&self) -> usize {
        match self {
            ProgramState::Model(m) => m.element_count(),
            ProgramState::Staged(s) => s.element_count(),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            ProgramState::Model(_) => "model",
            ProgramState::Staged(_) => "staged",
        }
    }

    /// 仅 `model` 程序持有批量分解缓存；`staged` 无操作。
    pub fn drop_stale_prepared(&mut self) {
        if let ProgramState::Model(m) = self {
            m.drop_stale_prepared();
        }
    }
}
