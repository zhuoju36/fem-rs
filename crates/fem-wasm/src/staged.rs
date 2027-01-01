use fem_core::analysis::Loads;
use fem_core::element::catenary::{CatenaryLineLoad, CatenaryLoadFrame, CatenaryPointLoad};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::material::Orthotropic2D;
use fem_core::model::Model;
use js_sys::{Float64Array, Uint32Array};
use wasm_bindgen::prelude::*;

use crate::helpers::{parse_nodes, to_js_error};

// ======================================================================
// 施工阶段非线性：StagedFemModel / solveStagedNonlinear
// ======================================================================

/// 施工阶段的一个单元定义（**只支持 2 结点杆系单元**，见内核
/// [`fem_core::staged::solve_staged_nonlinear`]）。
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
        /// 材料密度（kg/m³）；`0` = 无质量。用于 `beginStage(g)` 的阶段自重。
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
        /// 材料密度（kg/m³）。共旋单元**不支持自重**：`> 0` 且 `beginStage(g)`
        /// 的非零重力会显式报 `NOT_IMPLEMENTED`（不静默丢荷载）。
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
        /// 材料密度（kg/m³）。集中塑性铰单元**不支持自重**：`> 0` 且
        /// `beginStage(g)` 的非零重力会显式报 `NOT_IMPLEMENTED`。
        density: f64,
    },
    Truss {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        /// 材料密度（kg/m³）；`0` = 无质量。用于 `beginStage(g)` 的阶段自重。
        density: f64,
    },
    TrussCorotational {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        /// 材料密度（kg/m³）。共旋单元**不支持自重**（显式报错，不静默丢荷载）。
        density: f64,
    },
    Cable {
        id: u32,
        n: [u32; 2],
        e: f64,
        a: f64,
        eps0: f64,
        /// 材料密度（kg/m³）；`0` = 无质量。用于 `beginStage(g)` 的阶段自重。
        density: f64,
    },
    Shell3 {
        id: u32,
        n: [u32; 3],
        e: f64,
        nu: f64,
        thickness: f64,
        /// 材料密度（kg/m³）；`0` = 无质量。用于出生阶段自重 / 质量。
        density: f64,
        /// 法向均布压力（力/面积，正沿初始局部 +e3）。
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
        /// 设计构形下的无应力原长（出生阶段会按实际安装弦长重算）。
        unstressed_length: f64,
        /// 材料密度（kg/m³）；`0` = 无质量。用于出生阶段自重与质量。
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

    /// 该单元端力的**参照系**：`"local"` = 局部坐标/局部自由度顺序（线性
    /// `Frame3D`、集中塑性铰 `Frame3DPlastic`、**目标构形局部系**下的共旋
    /// 梁柱 `Frame3DCorotational` 与共旋桁架 `TrussCorotational`）；`"global"`
    /// = 全局节点分量（线性桁架 / 索 / 壳 / 实体）。与内核
    /// [`Element::local_end_forces`](fem_core::element::Element::local_end_forces)
    /// 的实际行为一一对应，下游据此解释 `elementForces` 的数值。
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

    /// 该单元的类型标签（与 `elementForceBases` 一样，逐段导出）。
    ///
    /// 取值：`frame3d` / `frame3d-corotational` / `frame3d-plastic` / `truss` /
    /// `truss-corotational` / `cable`。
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

    fn build(&self, ndim: usize) -> Result<Box<dyn fem_core::element::Element>, JsError> {
        use fem_core::element::cable::Cable;
        use fem_core::element::catenary::CatenaryCable;
        use fem_core::element::frame3d_corotational::Frame3DCorotational;
        use fem_core::element::truss_corotational::TrussCorotational;
        let el: Box<dyn fem_core::element::Element> = match self {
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
        };
        Ok(el)
    }
}

/// 校验施工阶段单元的密度参数（缺省 / `undefined` → 0，必须是**非负有限**值）。
///
/// `density` 是 `add*` 的**可选末位参数**：省略保持旧行为（无质量），给了就参与
/// `beginStage(gravity)` 的阶段自重。负值/非有限值在建模时即报错（不静默）。
fn staged_density(density: Option<f64>) -> Result<f64, JsError> {
    match density {
        None => Ok(0.0),
        Some(rho) if rho.is_finite() && rho >= 0.0 => Ok(rho),
        Some(rho) => Err(wasm_bindgen::JsError::new(&format!(
            "[INVALID_MODEL] density 必须是非负有限值（kg/m³），实际 {rho}"
        ))),
    }
}

/// `(单元 id, 正交材料, 材料角 rad, 可选横向剪切 (g13, g23))`
type ShellOrtho2DEntry = (u32, Orthotropic2D, f64, Option<(f64, f64)>);

/// **施工阶段建模器**（`solveStagedNonlinear` 的 JS 侧入口）。
///
/// ## 为什么单独一个建模器（而不是把 `FemModel[]` 传进来）
///
/// 内核入口 [`fem_core::staged::solve_staged_nonlinear`] 要求**每个阶段一个
/// `Model`**（各阶段的活动子模型是不同对象、同 id 单元是不同实例）。在 wasm
/// 边界上：
///
/// * 把 `FemModel` 实例数组传进来不可行（wasm-bindgen 不支持导出类型数组）；
/// * 让 JS 为每个阶段重复建 `FemModel` 也不够：**内核要求同 id 单元在相邻阶段
///   的结点完全一致**，并且每阶段模型都要包含**全部活动单元**（含旧单元的
///   分布荷载）。靠 JS 手工重复最容易漏。
///
/// 所以这里用"**记录建模操作、求解时按阶段重放**"：调用方只需按施工顺序写
/// `beginStage()` → `addFrame3D(...)` / `addLoad(...)`，重放由 Rust 侧完成，
/// 绝不会漏掉旧单元、也不会把旧单元在阶段之间建错。
///
/// ## 用法
///
/// ```js
/// const st = new StagedFemModel(6);          // 3D 框架 ndf = 6
/// st.addNode(1, 0, 0, 0);                    // 结点编号全局（一次建全）
/// st.addNode(2, 0, 0, 3);
/// st.addNode(3, 0, 0, 6);
/// st.fixNode(1, [0, 1, 2, 3, 4, 5]);
///
/// st.beginStage(0);                          // 阶段 1（gravity = 0）
/// st.addFrame3D(1, 1, 2, E, A, Iy, Iz, J, nu);
/// st.addLoad(2, 0, 5000);                    // 阶段 1 的增量荷载
///
/// st.beginStage(0);                          // 阶段 2
/// st.addFrame3D(2, 2, 3, E, A, Iy, Iz, J, nu);
/// st.addLoad(3, 0, 5000);
///
/// const r = st.solve(50, 1e-8, 4);           // maxIter, tolerance, substeps
/// // r.displacements / r.reactions：按阶段行主序扁平（stageCount × dofs）
/// ```
///
/// ## 语义速查
///
/// * 结点、约束**全局**：一次建好，所有阶段共用；
/// * 单元的"出生阶段" = 调用 `addFrame3D` / `addTruss` … 时的当前阶段；
/// * `addLoad` 是**该阶段新增**的荷载（累加到该阶段增量；不是累计值）；
/// * `setFrameLoad(id, comp, q1, q2)` 是**该单元自身**的分布荷载：它会随单元
///   在**每个**阶段模型里重建（旧单元也必须带），符合内核的调用约定；
/// * 每个阶段模型都包含"截至该阶段"的全部单元与**全部结点**，结点编号必须
///   全局一致（与内核要求相同）。
/// * **阶段自重**：`addFrame3D` / `addTruss` / `addCable` 的**可选末位参数**
///   `density`（kg/m³，缺省 0）配合 `beginStage(gravity)` 在单元**出生阶段**
///   计入自重；共旋 / 塑性铰单元的 `density > 0` + 非零 `gravity` 会显式报
///   `NOT_IMPLEMENTED`（不静默丢荷载）；
/// * **逐阶段端力**：`r.elementForces`（`[stage][element]` 扁平）+ 两级偏移
///   （`elementForceOffsets` 段偏移、`elementForceStageOffsets` 阶段偏移）+
///   `elementIds` + `elementForceBases`（`local` / `global`）+
///   `elementForceTypes`。数值必须与 `bases` 一起解释（线性框架/塑性铰/共旋
///   梁柱/共旋桁架是局部——其中共旋单元是**目标构形**局部系；线性桁架/索/
///   壳是全局），见 [`StagedNonlinearResultJs`] 各 getter 文档。
#[wasm_bindgen]
pub struct StagedFemModel {
    ndf: usize,
    dim: Option<usize>,
    nodes: Vec<(u32, [f64; 3])>,
    constraints: Vec<(u32, usize)>,
    /// 每个阶段的 `gravity`。
    stages: Vec<f64>,
    /// `(出生阶段, 单元定义)`
    elems: Vec<(usize, StagedElem)>,
    /// `(阶段, 结点, 分量, 值)`：阶段增量荷载
    loads: Vec<(usize, u32, usize, f64)>,
    /// `(单元 id, 局部方向, q1, q2)`：单元自身分布荷载（每个阶段都重建）
    udls: Vec<(u32, usize, f64, f64)>,
    /// `(单元 id, 全局均布荷载 [wx,wy,wz], 是否比例)`：悬链线索自身的
    /// 沿无应力弧长分布荷载（每个阶段模型都重建）。
    catenary_loads: Vec<(u32, [f64; 3], bool)>,
    /// `(单元 id, 线荷载)`：悬链线索的梯形/局部线荷载（每个阶段模型都重建）。
    catenary_line_loads: Vec<(u32, CatenaryLineLoad)>,
    /// `(单元 id, 索内集中力)`：悬链线索的弧长内部集中荷载（每个阶段模型都重建）。
    catenary_point_loads: Vec<(u32, CatenaryPointLoad)>,
    /// `(单元 id, deltaT, alpha)`：悬链线索温度荷载（每个阶段模型都重建）。
    catenary_temperatures: Vec<(u32, f64, f64)>,
    /// `(单元 id, eps)`：悬链线索独立初应变荷载（每个阶段模型都重建）。
    catenary_initial_strains: Vec<(u32, f64)>,
    /// `(单元 id, q1, q2)`：壳的面内（膜）均布牵引；每个阶段模型都重建。
    shell_membrane_loads: Vec<(u32, f64, f64)>,
    /// `(单元 id, 正交材料, 材料角 rad, 可选横向剪切 (g13, g23))`。
    shell_ortho_2d: Vec<ShellOrtho2DEntry>,
    /// `(单元 id, dt_uniform, dt_gradient, alpha)`：壳/框架等温度荷载。
    element_temperatures: Vec<(u32, f64, f64, f64)>,
    /// `(单元 id, ex, ey, gxy)`：壳/膜面内初始应变。
    shell_initial_strains_2d: Vec<(u32, f64, f64, f64)>,
}

impl StagedFemModel {
    fn current_stage(&self) -> Result<usize, JsError> {
        if self.stages.is_empty() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 还没开始任何施工阶段：先调用 beginStage(gravity) 再添加单元/荷载",
            ));
        }
        Ok(self.stages.len() - 1)
    }

    fn check_new_element_id(&self, id: u32) -> Result<(), JsError> {
        if self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] 单元 id {id} 重复：施工阶段里单元 id 必须全局唯一"
            )));
        }
        Ok(())
    }

    /// 与 `Model::new(ndf)` / `new_with_dim(ndf, dim)` 相同的几何维数推导。
    fn staged_ndim(&self) -> usize {
        let dim = self.dim.unwrap_or(self.ndf.min(3));
        self.ndf.min(dim)
    }

    fn node_xyz(&self, id: u32) -> Option<[f64; 3]> {
        self.nodes
            .iter()
            .find(|(node, _)| *node == id)
            .map(|(_, xyz)| *xyz)
    }

    /// 按阶段重放：阶段 `k` 的活动子模型 + 该阶段的增量荷载。
    pub(crate) fn build_stage(&self, k: usize) -> Result<(Model, Loads), JsError> {
        let mut m = match self.dim {
            Some(d) => Model::new_with_dim(self.ndf, d).map_err(to_js_error)?,
            None => Model::new(self.ndf),
        };
        for (id, xyz) in &self.nodes {
            m.add_node(*id, *xyz).map_err(to_js_error)?;
        }
        for (node, comp) in &self.constraints {
            m.fix(*node, &[*comp]).map_err(to_js_error)?;
        }
        let ndim = m.ndf.min(m.dim());
        for (stage, def) in &self.elems {
            if *stage > k {
                continue;
            }
            let mut el = def.build(ndim)?;
            let id = def.id();
            for (eid, q1, q2) in &self.shell_membrane_loads {
                if *eid == id {
                    el.set_membrane_load(*q1, *q2).map_err(to_js_error)?;
                }
            }
            for (eid, ortho, angle, ts) in &self.shell_ortho_2d {
                if *eid == id {
                    el.set_orthotropic_2d(*ortho, *angle, *ts)
                        .map_err(to_js_error)?;
                }
            }
            m.add_element(el).map_err(to_js_error)?;
            // ⚠️ 旧单元也必须重建自己的分布荷载（内核的调用约定：反力/端力
            // 恢复要用每个单元自己的 f_equiv）。
            for (eid, comp, q1, q2) in &self.udls {
                if *eid == id {
                    m.set_element_local_distributed_load(*eid, *comp, *q1, *q2)
                        .map_err(to_js_error)?;
                }
            }
            for (eid, w, proportional) in &self.catenary_loads {
                if *eid == id {
                    m.set_catenary_distributed_load(*eid, *w, *proportional)
                        .map_err(to_js_error)?;
                }
            }
            if let Some(el_mut) = m.elements.last_mut() {
                for (eid, load) in &self.catenary_line_loads {
                    if *eid == id {
                        el_mut.add_catenary_line_load(*load).map_err(to_js_error)?;
                    }
                }
                for (eid, load) in &self.catenary_point_loads {
                    if *eid == id {
                        el_mut.add_catenary_point_load(*load).map_err(to_js_error)?;
                    }
                }
                for (eid, dt, alpha) in &self.catenary_temperatures {
                    if *eid == id {
                        el_mut
                            .set_catenary_temperature(*dt, *alpha)
                            .map_err(to_js_error)?;
                    }
                }
                for (eid, eps) in &self.catenary_initial_strains {
                    if *eid == id {
                        el_mut
                            .set_catenary_initial_strain_load(*eps)
                            .map_err(to_js_error)?;
                    }
                }
            }
            for (eid, dt_u, dt_g, alpha) in &self.element_temperatures {
                if *eid == id {
                    m.set_element_temperature(*eid, *dt_u, *dt_g, *alpha)
                        .map_err(to_js_error)?;
                }
            }
            for (eid, ex, ey, gxy) in &self.shell_initial_strains_2d {
                if *eid == id {
                    m.set_element_initial_strain_2d(*eid, *ex, *ey, *gxy)
                        .map_err(to_js_error)?;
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
}

#[wasm_bindgen]
impl StagedFemModel {
    /// 新建施工阶段建模器（`ndf` = 每结点自由度个数；`dim` 按 `min(ndf, 3)` 推导）。
    #[wasm_bindgen(constructor)]
    pub fn new(ndf: u32) -> StagedFemModel {
        StagedFemModel {
            ndf: ndf as usize,
            dim: None,
            nodes: Vec::new(),
            constraints: Vec::new(),
            stages: Vec::new(),
            elems: Vec::new(),
            loads: Vec::new(),
            udls: Vec::new(),
            catenary_loads: Vec::new(),
            catenary_line_loads: Vec::new(),
            catenary_point_loads: Vec::new(),
            catenary_temperatures: Vec::new(),
            catenary_initial_strains: Vec::new(),
            shell_membrane_loads: Vec::new(),
            shell_ortho_2d: Vec::new(),
            element_temperatures: Vec::new(),
            shell_initial_strains_2d: Vec::new(),
        }
    }

    /// 新建并**显式声明**几何空间维数 `dim`（1/2/3，与 `FemModel.newWithDim` 同义）。
    #[wasm_bindgen(js_name = newWithDim)]
    pub fn new_with_dim(ndf: u32, dim: u32) -> Result<StagedFemModel, wasm_bindgen::JsError> {
        // 立即校验 dim（非法组合在建模时就报，而不是拖到 solve）
        Model::new_with_dim(ndf as usize, dim as usize).map_err(to_js_error)?;
        let mut model = Self::new(ndf);
        model.dim = Some(dim as usize);
        Ok(model)
    }

    /// 添加**全局**结点（所有阶段共用；结点编号必须全局一致）。
    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(
        &mut self,
        id: u32,
        x: f64,
        y: f64,
        z: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if self.nodes.iter().any(|(n, _)| *n == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[DUPLICATE_NODE] 结点 id {id} 重复"
            )));
        }
        self.nodes.push((id, [x, y, z]));
        Ok(())
    }

    /// 约束**全局**结点自由度（所有阶段共用；v1 只支持零位移约束）。
    ///
    /// 非零指定位移（支座移动 / 体系转换）在 v1 **显式不支持**——请用
    /// `fixNode`；需要指定位移的阶段化分析请对每个阶段单独调用内核
    /// `solve_static_nonlinear_from`。
    #[wasm_bindgen(js_name = fixNode)]
    pub fn fix_node(&mut self, node: u32, comps: &[u32]) -> Result<(), wasm_bindgen::JsError> {
        if !self.nodes.iter().any(|(n, _)| *n == node) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_NODE] 结点 {node} 尚未 addNode"
            )));
        }
        for &c in comps {
            if (c as usize) >= self.ndf {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[DIMENSION_MISMATCH] 分量 {c} 超出 ndf {}",
                    self.ndf
                )));
            }
            self.constraints.push((node, c as usize));
        }
        Ok(())
    }

    /// 开始一个新阶段（`gravity` 是该阶段**新激活单元**的自重加速度，0 = 不计）。
    ///
    /// 返回 1 基的阶段号。之后的 `addFrame3D` / `addTruss` / `addLoad` 都落在
    /// 这个阶段。
    #[wasm_bindgen(js_name = beginStage)]
    pub fn begin_stage(&mut self, gravity: f64) -> Result<u32, wasm_bindgen::JsError> {
        if !gravity.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] gravity 必须为有限值，实际 {gravity}"
            )));
        }
        self.stages.push(gravity);
        Ok(self.stages.len() as u32)
    }

    /// 当前阶段号（1 基；`0` = 还没 `beginStage`）。
    #[wasm_bindgen(getter, js_name = stageCount)]
    pub fn stage_count(&self) -> u32 {
        self.stages.len() as u32
    }

    /// 添加 6 自由度空间框架单元（弹性，Timoshenko；`nu` 缺省用 `0.3` 请显式给）。
    ///
    /// * `density` —— **可选末位参数**（kg/m³，`0`/省略 = 无质量）。`> 0` 时该
    ///   单元在**出生阶段**按 `beginStage(gravity)` 的 `gravity` 产生自重
    ///   （`ρ·A·L·g`，一致节点荷载）；旧调用 `addFrame3D(...9 个参数)` 仍然有效。
    #[wasm_bindgen(js_name = addFrame3D)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        nu: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::Frame3D {
                id,
                n: [n1, n2],
                e,
                nu,
                a,
                iy,
                iz,
                j,
                density,
            },
        ));
        Ok(())
    }

    /// 添加**共旋**空间框架单元（几何非线性：大位移 / 大转动、小应变）。
    ///
    /// * `density` —— 可选末位参数（kg/m³）。⚠️ **共旋单元不支持自重**：
    ///   给了 `density > 0` 且该阶段 `beginStage(gravity ≠ 0)` 时，求解会显式
    ///   报 `NOT_IMPLEMENTED`（而不是静默丢掉整阶段自重）。需要自重的构件请
    ///   用线性 `addFrame3D` 承担，或把自重折算成节点力用 `addLoad` 施加。
    #[wasm_bindgen(js_name = addFrame3DCorotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d_corotational(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        nu: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::Frame3DCorotational {
                id,
                n: [n1, n2],
                e,
                nu,
                a,
                iy,
                iz,
                j,
                density,
            },
        ));
        Ok(())
    }

    /// 添加**集中塑性铰**空间框架单元（材料非线性；`alpha` ≤ 0 取缺省 0.02）。
    ///
    /// 塑性铰状态（`θp / β / Wp`）由内核**跨阶段搬运**：同一 id 的单元在后续
    /// 阶段继续累积塑性转角，不会从 0 重来。
    #[wasm_bindgen(js_name = addFrame3DPlastic)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame3d_plastic(
        &mut self,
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
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::Frame3DPlastic {
                id,
                n: [n1, n2],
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
            },
        ));
        Ok(())
    }

    /// 添加轴向杆（桁架）单元；平动维数取 `min(ndf, dim)`，与 `FemModel.addTruss` 同口径。
    ///
    /// * `density` —— 可选末位参数（kg/m³，省略 = 无质量）；`> 0` 时在出生阶段
    ///   按 `beginStage(gravity)` 产生自重（沿全局 −z / 2D 模型沿 −y）。
    #[wasm_bindgen(js_name = addTruss)]
    pub fn add_truss(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::Truss {
                id,
                n: [n1, n2],
                e,
                a,
                density,
            },
        ));
        Ok(())
    }

    /// 添加共旋桁架单元（几何非线性）。
    ///
    /// * `density` —— 可选末位参数（kg/m³）。⚠️ **共旋单元不支持自重**：给了
    ///   `density > 0` 且该阶段 `beginStage(gravity ≠ 0)` 时会显式报
    ///   `NOT_IMPLEMENTED`（不静默丢荷载）。
    #[wasm_bindgen(js_name = addTrussCorotational)]
    pub fn add_truss_corotational(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::TrussCorotational {
                id,
                n: [n1, n2],
                e,
                a,
                density,
            },
        ));
        Ok(())
    }

    /// 添加只受拉索单元（`eps0` = 均匀初始应变，0 = 无预应力）。
    ///
    /// * `density` —— 可选末位参数（kg/m³，省略 = 无质量）；`> 0` 时在出生阶段
    ///   按 `beginStage(gravity)` 产生自重。旧调用（直到 `eps0`）仍然有效。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCable)]
    pub fn add_cable(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        eps0: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        self.elems.push((
            stage,
            StagedElem::Cable {
                id,
                n: [n1, n2],
                e,
                a,
                eps0,
                density,
            },
        ));
        Ok(())
    }

    /// 添加**施工阶段线性三角壳 `Shell3`**（CST 膜 + DKT 弯曲 + 钻孔，
    /// 3 结点 × 6 自由度）。
    ///
    /// 参数与 [`crate::FemModel::add_shell3`] 同口径：`id, nodes[3], e, nu,
    /// thickness, density, pressure?`。阶段求解器只支持**线性** Shell3
    /// （`staged_supported` 仅对完整 Shell 行为为真）；共旋三角壳没有阶段入口。
    /// 出生阶段按 `u_act` 做到无应力安装，`density` 在出生阶段参与自重。
    #[wasm_bindgen(js_name = addShell3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 3] = parse_nodes("StagedFemModel.addShell3", nodes)?;
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(Some(density))?;
        if n.iter().any(|node| self.node_xyz(*node).is_none()) {
            return Err(wasm_bindgen::JsError::new(
                "[UNKNOWN_NODE] addShell3 的结点必须先 addNode",
            ));
        }
        if let Some(q) = pressure {
            if !q.is_finite() {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] addShell3: pressure 必须是有限值，实际 {q}"
                )));
            }
        }
        self.elems.push((
            stage,
            StagedElem::Shell3 {
                id,
                n,
                e,
                nu,
                thickness,
                density,
                pressure,
            },
        ));
        Ok(())
    }

    /// 添加**施工阶段线性四角壳 `Shell4`**（Q4 膜 + MITC4 弯曲 + 钻孔，
    /// 4 结点 × 6 自由度）。
    ///
    /// 参数与 [`crate::FemModel::add_shell4`] 同口径：`id, nodes[4], e, nu,
    /// thickness, density, pressure?`。阶段求解器只支持线性壳；共旋壳没有入口。
    #[wasm_bindgen(js_name = addShell4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = parse_nodes("StagedFemModel.addShell4", nodes)?;
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(Some(density))?;
        if n.iter().any(|node| self.node_xyz(*node).is_none()) {
            return Err(wasm_bindgen::JsError::new(
                "[UNKNOWN_NODE] addShell4 的结点必须先 addNode",
            ));
        }
        if let Some(q) = pressure {
            if !q.is_finite() {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] addShell4: pressure 必须是有限值，实际 {q}"
                )));
            }
        }
        self.elems.push((
            stage,
            StagedElem::Shell4 {
                id,
                n,
                e,
                nu,
                thickness,
                density,
                pressure,
            },
        ));
        Ok(())
    }

    /// 设置/覆盖施工阶段壳单元的面内（膜）均布牵引 `(q1, q2)`（N/m²）。
    ///
    /// 壳阶段的荷载是单元自身属性：随该单元在**它出生后的每个阶段模型**里重建；
    /// 出生阶段的内核增量只计新激活单元的等效荷载，旧单元不会重复计入。
    #[wasm_bindgen(js_name = setShellMembraneLoad)]
    pub fn set_shell_membrane_load(
        &mut self,
        id: u32,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !q1.is_finite() || !q2.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setShellMembraneLoad: 面内牵引必须是有限值（N/m²），\
                 实际 q1 = {q1}, q2 = {q2}"
            )));
        }
        let exists = self.elems.iter().any(|(_, el)| el.id() == id);
        if !exists {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] setShellMembraneLoad: 未知单元 {id}"
            )));
        }
        if !self.elems.iter().any(|(_, el)| {
            el.id() == id && matches!(el, StagedElem::Shell3 { .. } | StagedElem::Shell4 { .. })
        }) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setShellMembraneLoad: 单元 {id} 不是施工阶段壳单元（Shell3 / Shell4）"
            )));
        }
        self.shell_membrane_loads.retain(|(eid, _, _)| *eid != id);
        self.shell_membrane_loads.push((id, q1, q2));
        Ok(())
    }

    /// 添加**施工阶段弹性悬链线索单元**（`CatenaryCable`，ADR-0001 二期）。
    ///
    /// * `unstressedLength` —— 设计构形下的无应力原长 `L_s > 0`；
    /// * `density` —— 可选末位参数（kg/m³，省略 = 无质量）；`> 0` 时在出生
    ///   阶段按 `beginStage(gravity)` 把自重写成沿无应力弧长的恒定死荷载；
    /// * 悬链线索**不使用** `u_act` 位移平移：出生时内核按实际安装弦长重算
    ///   无应力原长，初始应变 `L_s/L_0` 保持相对安装构形不变。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryCable)]
    pub fn add_catenary_cable(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        unstressed_length: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::CatenaryCable;
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        if self.node_xyz(n1).is_none() || self.node_xyz(n2).is_none() {
            return Err(wasm_bindgen::JsError::new(
                "[UNKNOWN_NODE] addCatenaryCable 的端点结点必须先 addNode",
            ));
        }
        CatenaryCable::new(id, [n1, n2], e, a, unstressed_length, self.staged_ndim())
            .validate()
            .map_err(to_js_error)?;
        self.elems.push((
            stage,
            StagedElem::CatenaryCable {
                id,
                n: [n1, n2],
                e,
                a,
                unstressed_length,
                density,
            },
        ));
        Ok(())
    }

    /// 由参考坐标几何弦长与均匀初应变 `eps0` 添加施工阶段悬链线索单元
    /// （`L_s = L₀·(1 + eps0)`）。
    ///
    /// 出生时无应力原长会按实际安装弦长重算；`eps0` 的符号与相对值保持不变
    /// （负 = 预张）。`density` 语义同 [`Self::add_catenary_cable`]。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryCableFromStrain)]
    pub fn add_catenary_cable_from_strain(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        eps0: f64,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::catenary::CatenaryCable;
        self.check_new_element_id(id)?;
        let stage = self.current_stage()?;
        let density = staged_density(density)?;
        let p1 = self.node_xyz(n1).ok_or_else(|| {
            wasm_bindgen::JsError::new(
                "[UNKNOWN_NODE] addCatenaryCableFromStrain 的端点结点尚未 addNode",
            )
        })?;
        let p2 = self.node_xyz(n2).ok_or_else(|| {
            wasm_bindgen::JsError::new(
                "[UNKNOWN_NODE] addCatenaryCableFromStrain 的端点结点尚未 addNode",
            )
        })?;
        let reference = CatenaryCable::from_initial_strain(
            id,
            [n1, n2],
            e,
            a,
            eps0,
            self.staged_ndim(),
            [p1, p2],
        )
        .map_err(to_js_error)?;
        reference.validate().map_err(to_js_error)?;
        self.elems.push((
            stage,
            StagedElem::CatenaryCable {
                id,
                n: [n1, n2],
                e,
                a,
                unstressed_length: reference.unstressed_length,
                density,
            },
        ));
        Ok(())
    }

    /// 设置或覆盖施工阶段悬链线索的**全局均布荷载** `[wx, wy, wz]`（N/m，
    /// 沿无应力弧长；`proportional = true` 随阶段内载荷因子缩放，`false` 为
    /// 恒定死荷载）。
    ///
    /// 该荷载是单元自身属性，随单元在它出生后的每个阶段模型里重建；出生阶段
    /// 由内核的 `staged_prepare_birth` 另加自重死荷载（与 `beginStage(gravity)`
    /// 配合，不会重复）。
    #[wasm_bindgen(js_name = setCatenaryDistributedLoad)]
    pub fn set_catenary_distributed_load(
        &mut self,
        id: u32,
        wx: f64,
        wy: f64,
        wz: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        let w = [wx, wy, wz];
        if w.iter().any(|v| !v.is_finite()) {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 悬链线索分布荷载分量必须为有限值",
            ));
        }
        self.catenary_loads.retain(|(eid, _, _)| *eid != id);
        self.catenary_loads
            .push((id, w, proportional.unwrap_or(true)));
        Ok(())
    }

    /// 清空施工阶段悬链线索的梯形 / 局部线荷载。
    #[wasm_bindgen(js_name = clearCatenaryLineLoads)]
    pub fn clear_catenary_line_loads(&mut self, id: u32) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        self.catenary_line_loads.retain(|(eid, _)| *eid != id);
        Ok(())
    }

    /// 为施工阶段悬链线索追加一条梯形 / 局部线荷载。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryLineLoad)]
    pub fn add_catenary_line_load(
        &mut self,
        id: u32,
        local: bool,
        s0x: f64,
        s0y: f64,
        s0z: f64,
        s1x: f64,
        s1y: f64,
        s1z: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        let start = [s0x, s0y, s0z];
        let end = [s1x, s1y, s1z];
        if start.iter().chain(end.iter()).any(|v| !v.is_finite()) {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 悬链线线荷载分量必须为有限值",
            ));
        }
        self.catenary_line_loads.push((
            id,
            CatenaryLineLoad {
                frame: if local {
                    CatenaryLoadFrame::Local
                } else {
                    CatenaryLoadFrame::Global
                },
                start,
                end,
                proportional: proportional.unwrap_or(true),
            },
        ));
        Ok(())
    }

    /// 清空施工阶段悬链线索的索内集中荷载。
    #[wasm_bindgen(js_name = clearCatenaryPointLoads)]
    pub fn clear_catenary_point_loads(&mut self, id: u32) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        self.catenary_point_loads.retain(|(eid, _)| *eid != id);
        Ok(())
    }

    /// 为施工阶段悬链线索追加一条弧长内部集中荷载。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCatenaryPointLoad)]
    pub fn add_catenary_point_load(
        &mut self,
        id: u32,
        at_fraction: f64,
        local: bool,
        fx: f64,
        fy: f64,
        fz: f64,
        proportional: Option<bool>,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        if !at_fraction.is_finite() || at_fraction <= 0.0 || at_fraction >= 1.0 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] addCatenaryPointLoad: atFraction 必须满足 0 < atFraction < 1，实际 {at_fraction}"
            )));
        }
        let force = [fx, fy, fz];
        if force.iter().any(|v| !v.is_finite()) {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 悬链线集中荷载分量必须为有限值",
            ));
        }
        self.catenary_point_loads.push((
            id,
            CatenaryPointLoad {
                frame: if local {
                    CatenaryLoadFrame::Local
                } else {
                    CatenaryLoadFrame::Global
                },
                at_fraction,
                force,
                proportional: proportional.unwrap_or(true),
            },
        ));
        Ok(())
    }

    /// 为施工阶段悬链线索设置温度荷载（覆盖）。
    #[wasm_bindgen(js_name = setCatenaryTemperature)]
    pub fn set_catenary_temperature(
        &mut self,
        id: u32,
        delta_t: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        if !delta_t.is_finite() || !alpha.is_finite() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] setCatenaryTemperature: deltaT 与 alpha 必须为有限值",
            ));
        }
        self.catenary_temperatures.retain(|(eid, _, _)| *eid != id);
        self.catenary_temperatures.push((id, delta_t, alpha));
        Ok(())
    }

    /// 为施工阶段悬链线索设置独立初始应变荷载（覆盖）。
    #[wasm_bindgen(js_name = setCatenaryInitialStrainLoad)]
    pub fn set_catenary_initial_strain_load(
        &mut self,
        id: u32,
        eps: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self
            .elems
            .iter()
            .any(|(_, el)| el.id() == id && matches!(el, StagedElem::CatenaryCable { .. }))
        {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 不是已添加的 CatenaryCable"
            )));
        }
        if !eps.is_finite() || eps <= -1.0 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setCatenaryInitialStrainLoad: eps 必须有限且 > -1，实际 {eps}"
            )));
        }
        self.catenary_initial_strains.retain(|(eid, _)| *eid != id);
        self.catenary_initial_strains.push((id, eps));
        Ok(())
    }

    /// 为施工阶段 Shell3 / Shell4 设置正交各向异性材料（与 `FemModel.setElementOrthotropic2D` 同签名）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = setElementOrthotropic2D)]
    pub fn set_element_orthotropic_2d(
        &mut self,
        id: u32,
        e1: f64,
        e2: f64,
        nu12: f64,
        g12: f64,
        mat_angle_rad: f64,
        e3: Option<f64>,
        nu13: Option<f64>,
        nu23: Option<f64>,
        alpha1: Option<f64>,
        alpha2: Option<f64>,
        g13: Option<f64>,
        g23: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let mut ortho = Orthotropic2D::new(e1, e2, nu12, g12);
        match (e3, nu13, nu23) {
            (Some(v_e3), Some(v_nu13), Some(v_nu23)) => {
                ortho = ortho.with_out_of_plane(v_e3, v_nu13, v_nu23);
            }
            (None, None, None) => {}
            _ => {
                return Err(wasm_bindgen::JsError::new(
                    "[INVALID_MODEL] setElementOrthotropic2D: 面外参数 e3 / nu13 / nu23 必须同时给出或同时省略",
                ));
            }
        }
        if alpha1.is_some() || alpha2.is_some() {
            ortho = ortho.with_thermal(alpha1.unwrap_or(0.0), alpha2.unwrap_or(0.0));
        }
        let ts = match (g13, g23) {
            (Some(v13), Some(v23)) => Some((v13, v23)),
            (None, None) => None,
            _ => {
                return Err(wasm_bindgen::JsError::new(
                    "[INVALID_MODEL] setElementOrthotropic2D: 横向剪切模量 g13 / g23 必须同时给出或同时省略",
                ));
            }
        };
        if !self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 尚未添加"
            )));
        }
        self.shell_ortho_2d.retain(|(eid, _, _, _)| *eid != id);
        self.shell_ortho_2d.push((id, ortho, mat_angle_rad, ts));
        Ok(())
    }

    /// 为施工阶段单元设置温度荷载（均匀 + 梯度）。
    #[wasm_bindgen(js_name = setElementTemperature)]
    pub fn set_element_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 尚未添加"
            )));
        }
        if !dt_uniform.is_finite() || !dt_gradient.is_finite() || !alpha.is_finite() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] setElementTemperature: dtUniform/dtGradient/alpha 必须为有限值",
            ));
        }
        self.element_temperatures
            .retain(|(eid, _, _, _)| *eid != id);
        self.element_temperatures
            .push((id, dt_uniform, dt_gradient, alpha));
        Ok(())
    }

    /// [`Self::set_element_temperature`] 的壳专用别名。
    #[wasm_bindgen(js_name = setShellTemperature)]
    pub fn set_shell_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_temperature(id, dt_uniform, dt_gradient, alpha)
    }

    /// 为施工阶段 Shell3 / Shell4 设置面内初始应变 `(ex, ey, gxy)`。
    #[wasm_bindgen(js_name = setElementInitialStrain2D)]
    pub fn set_element_initial_strain_2d(
        &mut self,
        id: u32,
        ex: f64,
        ey: f64,
        gxy: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 尚未添加"
            )));
        }
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] setElementInitialStrain2D: ex/ey/gxy 必须为有限值",
            ));
        }
        self.shell_initial_strains_2d
            .retain(|(eid, _, _, _)| *eid != id);
        self.shell_initial_strains_2d.push((id, ex, ey, gxy));
        Ok(())
    }

    /// 设置单元的**局部分布荷载**（`comp`：0 = 局部 x（轴向）、1 = 局部 y、2 = 局部 z）。
    ///
    /// 分布荷载是**单元自身**的属性：在阶段重放时该单元存在的**每个阶段模型**
    /// 都会带上它（旧单元也必须带，否则支座反力/端力少一份 `f_equiv`）。
    /// 但本阶段**增量荷载**只取**新增单元**的等效节点荷载——旧单元的分布荷载
    /// 已经在它出生的阶段计入，不会重复。
    #[wasm_bindgen(js_name = setFrameLoad)]
    pub fn set_frame_load(
        &mut self,
        id: u32,
        comp: u32,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !self.elems.iter().any(|(_, e)| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] 单元 {id} 尚未添加"
            )));
        }
        if !q1.is_finite() || !q2.is_finite() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 分布荷载集度必须为有限值",
            ));
        }
        self.udls
            .retain(|(eid, c, _, _)| !(*eid == id && *c == comp as usize));
        self.udls.push((id, comp as usize, q1, q2));
        Ok(())
    }

    /// 施加**本阶段新增**的集中荷载（同一 `(node, comp)` 多次调用**累加**）。
    #[wasm_bindgen(js_name = addLoad)]
    pub fn add_load(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let stage = self.current_stage()?;
        if !self.nodes.iter().any(|(n, _)| *n == node) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_NODE] 结点 {node} 尚未 addNode"
            )));
        }
        if (comp as usize) >= self.ndf {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[DIMENSION_MISMATCH] 荷载分量 {comp} 超出 ndf {}",
                self.ndf
            )));
        }
        if !value.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] 荷载值必须为有限值，实际 {value}"
            )));
        }
        self.loads.push((stage, node, comp as usize, value));
        Ok(())
    }

    /// **求解**：`maxIter` / `tolerance` / `substeps` 与 `FemModel.solveNonlinear`
    /// 同义（`0` 分别取缺省 50 / 1e-8 / 4）。
    #[wasm_bindgen(js_name = solve)]
    pub fn solve(
        &self,
        max_iter: u32,
        tolerance: f64,
        substeps: u32,
    ) -> Result<StagedNonlinearResultJs, wasm_bindgen::JsError> {
        use fem_core::staged::{
            solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
        };
        if self.stages.is_empty() {
            return Err(wasm_bindgen::JsError::new(
                "[INVALID_MODEL] 施工阶段列表为空：至少调用一次 beginStage(gravity)",
            ));
        }
        let models: Vec<(Model, Loads)> = (0..self.stages.len())
            .map(|k| self.build_stage(k))
            .collect::<Result<Vec<_>, _>>()?;
        let stages: Vec<StagedNonlinearStage<'_>> = models
            .iter()
            .enumerate()
            .map(|(k, (m, l))| StagedNonlinearStage {
                model: m,
                loads: l,
                gravity: self.stages[k],
            })
            .collect();
        let opts = StagedNonlinearOptions {
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tolerance: if tolerance > 0.0 { tolerance } else { 1e-8 },
            substeps: if substeps == 0 { 4 } else { substeps as usize },
        };
        let r = solve_staged_nonlinear(&stages, &opts).map_err(to_js_error)?;
        let mut displacements = Vec::new();
        let mut reactions = Vec::new();
        let mut iterations = Vec::with_capacity(r.stages.len());
        let mut activated = Vec::new();
        let mut activated_offsets = Vec::with_capacity(r.stages.len() + 1);
        activated_offsets.push(0u32);
        // 端力：所有阶段所有单元按 [stage][element] 顺序扁平拼接，配**两级偏移**
        // —— 段偏移（每个单元一段）+ 阶段偏移（每个阶段在段序列里的区间）。
        // 活动集逐阶段增长，各阶段单元数不同，所以不能只用一个 stageCount×(n+1)
        // 的二维偏移表达；两级偏移可自洽解码（段偏移末项 = elementForces.length）。
        let mut element_forces: Vec<f64> = Vec::new();
        let mut element_force_offsets: Vec<u32> = vec![0u32];
        let mut element_force_stage_offsets: Vec<u32> = vec![0u32];
        let mut element_ids: Vec<u32> = Vec::new();
        let element_force_bases = js_sys::Array::new();
        let element_force_types = js_sys::Array::new();
        for s in &r.stages {
            displacements.extend_from_slice(&s.displacements);
            reactions.extend_from_slice(&s.reactions);
            iterations.push(s.iterations as u32);
            activated.extend_from_slice(&s.activated);
            activated_offsets.push(activated.len() as u32);
            for ef in &s.element_forces {
                element_forces.extend_from_slice(&ef.local);
                element_force_offsets.push(element_forces.len() as u32);
                element_ids.push(ef.element_id);
                let def = self
                    .elems
                    .iter()
                    .find(|(_, d)| d.id() == ef.element_id)
                    .map(|(_, d)| d)
                    .ok_or_else(|| {
                        wasm_bindgen::JsError::new(&format!(
                            "[UNKNOWN_ELEMENT] 施工阶段结果里出现未记录的单元 id {}（内部错误）",
                            ef.element_id
                        ))
                    })?;
                element_force_bases.push(&wasm_bindgen::JsValue::from_str(def.force_basis()));
                element_force_types.push(&wasm_bindgen::JsValue::from_str(def.force_type()));
            }
            element_force_stage_offsets.push(element_ids.len() as u32);
        }
        Ok(StagedNonlinearResultJs {
            dofs: self
                .build_stage(0)
                .map(|(m, _)| m.n_dofs() as u32)
                .unwrap_or(0),
            stage_count: r.stages.len() as u32,
            displacements: Float64Array::from(&displacements[..]),
            reactions: Float64Array::from(&reactions[..]),
            iterations: Uint32Array::from(&iterations[..]),
            activated: Uint32Array::from(&activated[..]),
            activated_offsets: Uint32Array::from(&activated_offsets[..]),
            element_forces: Float64Array::from(&element_forces[..]),
            element_force_offsets: Uint32Array::from(&element_force_offsets[..]),
            element_force_stage_offsets: Uint32Array::from(&element_force_stage_offsets[..]),
            element_ids: Uint32Array::from(&element_ids[..]),
            element_force_bases,
            element_force_types,
            converged: r.converged,
        })
    }
}

/// 施工阶段求解结果（扁平数组，跨 wasm 边界 **一次拷贝**）。
#[wasm_bindgen]
pub struct StagedNonlinearResultJs {
    dofs: u32,
    stage_count: u32,
    displacements: Float64Array,
    reactions: Float64Array,
    iterations: Uint32Array,
    activated: Uint32Array,
    activated_offsets: Uint32Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    element_force_stage_offsets: Uint32Array,
    element_ids: Uint32Array,
    element_force_bases: js_sys::Array,
    element_force_types: js_sys::Array,
    converged: bool,
}

#[wasm_bindgen]
impl StagedNonlinearResultJs {
    /// 总自由度数（全局 dof 布局）。
    #[wasm_bindgen(getter)]
    pub fn dofs(&self) -> u32 {
        self.dofs
    }

    /// 阶段数。
    #[wasm_bindgen(getter, js_name = stageCount)]
    pub fn stage_count(&self) -> u32 {
        self.stage_count
    }

    /// **逐阶段位移**（`Float64Array`，长度 = `stageCount × dofs`，按阶段行主序）。
    ///
    /// 第 `k` 阶段：`displacements.slice(k*dofs, (k+1)*dofs)`。各阶段是**同一套
    /// 全局自由度**上的值，可直接相减（阶段增量位移）。
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }

    /// **逐阶段支座反力**（同布局；口径与 `solveNonlinear` 的 `reactions` 一致）。
    #[wasm_bindgen(getter)]
    pub fn reactions(&self) -> Float64Array {
        self.reactions.clone()
    }

    /// 每阶段 Newton 迭代总次数（`Uint32Array`，长度 = `stageCount`）。
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> Uint32Array {
        self.iterations.clone()
    }

    /// 各阶段**新激活单元 id**（`Uint32Array`，拼接；偏移见 `activatedOffsets`）。
    #[wasm_bindgen(getter)]
    pub fn activated(&self) -> Uint32Array {
        self.activated.clone()
    }

    /// 激活单元 id 的阶段偏移（`Uint32Array`，长度 = `stageCount + 1`，首元素 0）。
    #[wasm_bindgen(getter, js_name = activatedOffsets)]
    pub fn activated_offsets(&self) -> Uint32Array {
        self.activated_offsets.clone()
    }

    /// **逐阶段逐单元端力**（`Float64Array`，所有阶段所有单元**按 `[stage][element]`
    /// 顺序拼接**）。
    ///
    /// 段 `s`（从 0 起、按阶段顺序与各阶段模型里的单元顺序）的数值：
    /// `elementForces.slice(elementForceOffsets[s], elementForceOffsets[s+1])`，
    /// 长度 = 该单元自由度数（`Frame3D` / `Frame3DPlastic` 为 12，桁架 / 索为 6）。
    ///
    /// 端力的**符号**与内核 `ElementForces` 一致（节点作用在单元上的力），
    /// **参照系**见 [`Self::element_force_bases`]（`local` / `global`）——两者
    /// 必须一起读，否则数值无法解释（线性框架/塑性铰/共旋梁柱/共旋桁架是局部，
    /// 其中共旋单元是目标构形局部系；线性桁架/索/壳是全局）。
    ///
    /// 一致性约定（有测试断言）：`elementForceOffsets[last] === elementForces.length`、
    /// `elementForceOffsets.length === elementIds.length + 1`、
    /// `elementForceStageOffsets[stageCount] === elementIds.length`。
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn element_forces(&self) -> Float64Array {
        self.element_forces.clone()
    }

    /// 端力的**段偏移**（`Uint32Array`，长度 = 总段数 + 1，首元素 0；末元素 =
    /// `elementForces.length`）。
    ///
    /// 段 = (阶段, 该阶段模型里的单元) 的一个组合。活动集逐阶段增长，所以总段数
    /// = `Σ_stage (该阶段单元数)`；阶段 → 段的映射见 [`Self::element_force_stage_offsets`]。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }

    /// 端力的**阶段偏移**（`Uint32Array`，长度 = `stageCount + 1`，首元素 0）。
    ///
    /// 第 `k` 阶段的段区间：`[stageOffsets[k], stageOffsets[k+1])`（段索引，不是
    /// 数值下标）；配合 [`Self::element_force_offsets`] 即可取出该阶段所有单元的
    /// 端力。`stageOffsets[stageCount]` = 总段数 = `elementIds.length`。
    #[wasm_bindgen(getter, js_name = elementForceStageOffsets)]
    pub fn element_force_stage_offsets(&self) -> Uint32Array {
        self.element_force_stage_offsets.clone()
    }

    /// 端力各段对应的**单元 id**（`Uint32Array`，长度 = 总段数）。
    ///
    /// **不按 id 去重**：同一单元在多个阶段里出现就占多个段（每个阶段一行），
    /// 这样 `elementIds[s]` / `elementForceOffsets[s..s+1]` /
    /// `elementForceBases[s]` / `elementForceTypes[s]` 严格一一对应；
    /// 去重会破坏 `[stage][element]` 的定位关系。要"每单元一份"请自行按 id 取
    /// 最后一个阶段的值（施工完成态）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }

    /// 端力各段的**参照系**（JS `string[]`，长度 = 总段数，与 `elementIds` 一一对应）。
    ///
    /// * `"local"` —— 局部坐标/局部自由度顺序：线性 `addFrame3D`（12 元组
    ///   `[N,Vy,Vz,T,My,Mz]×2`，轴力 `N = −local[0]`）与 `addFrame3DPlastic`
    ///   （塑性铰单元端力也是局部）；`addFrame3DCorotational` 与
    ///   `addTrussCorotational` 是**目标构形（变形后）局部坐标系**下的端力
    ///   （局部 `u` 轴沿当前弦，12 元组/`2·ndim` 元组的顺序与符号同线性框架）；
    /// * `"global"` —— 全局节点分量：`addTruss` / `addCable`（无独立局部转角
    ///   坐标）。
    ///
    /// 与线性 `solveStatic()` / 非线性 `solveNonlinear()` 的 `elementForces`
    /// 口径一致（见各自文档的 `bases` 说明）。
    #[wasm_bindgen(getter, js_name = elementForceBases)]
    pub fn element_force_bases(&self) -> js_sys::Array {
        self.element_force_bases.clone()
    }

    /// 端力各段的**单元类型**（JS `string[]`，长度 = 总段数，与 `elementIds`
    /// 一一对应）。
    ///
    /// 取值：`frame3d` / `frame3d-corotational` / `frame3d-plastic` / `truss` /
    /// `truss-corotational` / `cable`。与 [`Self::element_force_bases`] 一起解释
    /// 数值：例如 `frame3d-plastic` + `local`，`frame3d-corotational` + `local`。
    #[wasm_bindgen(getter, js_name = elementForceTypes)]
    pub fn element_force_types(&self) -> js_sys::Array {
        self.element_force_types.clone()
    }

    /// 是否所有阶段都收敛（成功返回时恒为 `true`；不收敛会抛错）。
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// **最后一个阶段**（施工完成态）的位移（`Float64Array`，长度 = `dofs`）。
    #[wasm_bindgen(getter, js_name = finalDisplacements)]
    pub fn final_displacements(&self) -> Float64Array {
        let n = self.dofs as usize;
        let len = self.displacements.length() as usize;
        if n == 0 || len < n {
            return Float64Array::new_with_length(0);
        }
        self.displacements
            .subarray(len as u32 - n as u32, len as u32)
    }

    /// **最后一个阶段**的支座反力（长度 = `dofs`）。
    #[wasm_bindgen(getter, js_name = finalReactions)]
    pub fn final_reactions(&self) -> Float64Array {
        let n = self.dofs as usize;
        let len = self.reactions.length() as usize;
        if n == 0 || len < n {
            return Float64Array::new_with_length(0);
        }
        self.reactions.subarray(len as u32 - n as u32, len as u32)
    }
}
