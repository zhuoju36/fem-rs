//! 原生 NDJSON Sidecar 服务端（`femrs --sidecar`）。
//!
//! 协议约定：
//! - 启动后立刻向 `stdout` 写入一行 `ready` JSON；
//! - 逐行从 `stdin` 读取 JSON 请求，每条请求向 `stdout` 写回一行 JSON 响应；
//! - 支持 `ping` / `solve`（linear, modal, buckling, pdelta）/ `batch_solve`（原生多线程并行）/ `bench` / `shutdown`；
//! - 所有诊断信息只写 `stderr`，绝不污染 `stdout` 协议流。

use std::io::{BufRead, Write};
use std::time::Instant;

use fem_core::analysis::{
    solve_linear, solve_linear_iterative, solve_linear_ldlt, CoarseningKind, IterativeOptions,
    Loads,
};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::{Hex8, Quad4, Tet4, Tri3};
use fem_core::element::frame2d::Frame2D;
use fem_core::element::frame3d::{Frame3D, SHEAR_FACTOR_RECT};
use fem_core::element::link::Link;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::material::{Orthotropic2D, Orthotropic3D, PlaneKind};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SidecarRequest {
    Ping {
        #[serde(default)]
        id: Option<String>,
    },
    Shutdown {
        #[serde(default)]
        id: Option<String>,
    },
    Solve(Box<SolveRequest>),
    BatchSolve {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        max_threads: Option<usize>,
        jobs: Vec<SolveRequest>,
    },
    Bench {
        #[serde(default)]
        id: Option<String>,
        kind: String,
        n: usize,
        #[serde(default)]
        ldlt: bool,
        #[serde(default)]
        iterative: bool,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SolveRequest {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default = "default_analysis")]
    pub analysis: String,
    pub model: ModelSpec,
    #[serde(default)]
    pub loads: Vec<LoadSpec>,
    #[serde(default)]
    pub options: SolveRequestOptions,
}

fn default_analysis() -> String {
    "linear".to_string()
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SolveRequestOptions {
    #[serde(default)]
    pub solver: Option<String>,
    #[serde(default)]
    pub num_modes: Option<usize>,
    #[serde(default)]
    pub max_iter: Option<usize>,
    #[serde(default)]
    pub tol: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSpec {
    pub ndf: usize,
    pub nodes: Vec<NodeSpec>,
    #[serde(default)]
    pub elements: Vec<ElementSpec>,
    #[serde(default)]
    pub restraints: Vec<RestraintSpec>,
    #[serde(default)]
    pub springs: Vec<SpringSpec>,
    #[serde(default)]
    pub masses: Vec<MassSpec>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NodeSpec {
    pub id: u32,
    pub coords: [f64; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct RestraintSpec {
    pub node: u32,
    pub dofs: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpringSpec {
    pub node: u32,
    pub dof: usize,
    pub stiffness: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MassSpec {
    pub node: u32,
    pub dof: usize,
    pub mass: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoadSpec {
    pub node: u32,
    pub dof: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ortho2dSpec {
    pub e1: f64,
    pub e2: f64,
    pub nu12: f64,
    pub g12: f64,
    #[serde(default)]
    pub mat_angle: f64,
    #[serde(default)]
    pub e3: Option<f64>,
    #[serde(default)]
    pub nu13: Option<f64>,
    #[serde(default)]
    pub nu23: Option<f64>,
    #[serde(default)]
    pub alpha1: Option<f64>,
    #[serde(default)]
    pub alpha2: Option<f64>,
    #[serde(default)]
    pub g13: Option<f64>,
    #[serde(default)]
    pub g23: Option<f64>,
}

type ParsedOrtho2D = (Orthotropic2D, f64, Option<(f64, f64)>);

impl Ortho2dSpec {
    fn to_material(&self) -> Result<ParsedOrtho2D, String> {
        let mut o = Orthotropic2D::new(self.e1, self.e2, self.nu12, self.g12);
        match (self.e3, self.nu13, self.nu23) {
            (Some(e3), Some(nu13), Some(nu23)) => o = o.with_out_of_plane(e3, nu13, nu23),
            (None, None, None) => {}
            _ => return Err("ortho 2d e3/nu13/nu23 must all be set or omitted".to_string()),
        }
        if self.alpha1.is_some() || self.alpha2.is_some() {
            o = o.with_thermal(self.alpha1.unwrap_or(0.0), self.alpha2.unwrap_or(0.0));
        }
        let ts = match (self.g13, self.g23) {
            (Some(g13), Some(g23)) => Some((g13, g23)),
            (None, None) => None,
            _ => return Err("ortho 2d g13/g23 must both be set or omitted".to_string()),
        };
        Ok((o, self.mat_angle, ts))
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ortho3dSpec {
    pub e1: f64,
    pub e2: f64,
    pub e3: f64,
    pub nu12: f64,
    pub nu23: f64,
    pub nu13: f64,
    pub g12: f64,
    pub g23: f64,
    pub g13: f64,
    #[serde(default)]
    pub local_angles: Option<[f64; 3]>,
    #[serde(default)]
    pub mat_axes: Option<[[f64; 3]; 3]>,
    #[serde(default)]
    pub alpha1: Option<f64>,
    #[serde(default)]
    pub alpha2: Option<f64>,
    #[serde(default)]
    pub alpha3: Option<f64>,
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

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum ElementSpec {
    Truss {
        id: u32,
        nodes: [u32; 2],
        e: f64,
        a: f64,
        #[serde(default = "default_truss_dim")]
        dim: usize,
    },
    Frame2d {
        id: u32,
        nodes: [u32; 2],
        e: f64,
        a: f64,
        iz: f64,
    },
    Frame3d {
        id: u32,
        nodes: [u32; 2],
        e: f64,
        nu: f64,
        a: f64,
        iy: f64,
        iz: f64,
        j: f64,
        #[serde(default, rename = "gY")]
        g_y: Option<f64>,
        #[serde(default, rename = "gZ")]
        g_z: Option<f64>,
        #[serde(default, rename = "gTorsion")]
        g_torsion: Option<f64>,
        #[serde(default, rename = "asY")]
        as_y: Option<f64>,
        #[serde(default, rename = "asZ")]
        as_z: Option<f64>,
    },
    Quad4 {
        id: u32,
        nodes: [u32; 4],
        e: f64,
        nu: f64,
        thickness: f64,
        #[serde(default, rename = "planeStrain")]
        plane_strain: bool,
        #[serde(default)]
        ortho: Option<Ortho2dSpec>,
    },
    Tri3 {
        id: u32,
        nodes: [u32; 3],
        e: f64,
        nu: f64,
        thickness: f64,
        #[serde(default, rename = "planeStrain")]
        plane_strain: bool,
        #[serde(default)]
        ortho: Option<Ortho2dSpec>,
    },
    Shell4 {
        id: u32,
        nodes: [u32; 4],
        e: f64,
        nu: f64,
        thickness: f64,
        #[serde(default)]
        pressure: Option<f64>,
        #[serde(default)]
        ortho: Option<Ortho2dSpec>,
    },
    Hex8 {
        id: u32,
        nodes: [u32; 8],
        e: f64,
        nu: f64,
        #[serde(default)]
        ortho: Option<Ortho3dSpec>,
    },
    Tet4 {
        id: u32,
        nodes: [u32; 4],
        e: f64,
        nu: f64,
        #[serde(default)]
        ortho: Option<Ortho3dSpec>,
    },
    Link {
        id: u32,
        nodes: [u32; 2],
        stiffness: [f64; 6],
    },
}

fn default_truss_dim() -> usize {
    3
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SidecarResponse {
    Ready {
        #[serde(rename = "protocolVersion")]
        protocol_version: u32,
        #[serde(rename = "kernelVersion")]
        kernel_version: String,
        pid: u32,
        threads: usize,
    },
    Pong {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(rename = "kernelVersion")]
        kernel_version: String,
    },
    Bye {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Result {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        analysis: String,
        #[serde(rename = "timingMs")]
        timing_ms: f64,
        payload: SolvePayload,
    },
    BatchResult {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        threads: usize,
        #[serde(rename = "timingMs")]
        timing_ms: f64,
        results: Vec<SidecarResponse>,
    },
    BenchResult {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        kind: String,
        n: usize,
        dofs: usize,
        nnz: usize,
        #[serde(rename = "fillRatio")]
        fill_ratio: f64,
        #[serde(rename = "assemblyMs")]
        assembly_ms: f64,
        #[serde(rename = "symbolicMs")]
        symbolic_ms: f64,
        #[serde(rename = "numericMs")]
        numeric_ms: f64,
        #[serde(rename = "solveMs")]
        solve_ms: f64,
        #[serde(rename = "totalMs")]
        total_ms: f64,
        iterations: usize,
    },
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        code: String,
        message: String,
    },
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum SolvePayload {
    Linear {
        ndf: usize,
        #[serde(rename = "nodeIds")]
        node_ids: Vec<u32>,
        displacements: Vec<f64>,
        reactions: Vec<f64>,
    },
    Modal {
        eigenvalues: Vec<f64>,
        #[serde(rename = "frequenciesHz")]
        frequencies_hz: Vec<f64>,
        #[serde(rename = "periodsS")]
        periods_s: Vec<f64>,
        modes: Vec<Vec<f64>>,
        iterations: usize,
        converged: bool,
    },
    Buckling {
        #[serde(rename = "loadFactors")]
        load_factors: Vec<f64>,
        modes: Vec<Vec<f64>>,
        #[serde(rename = "referenceDisplacements")]
        reference_displacements: Vec<f64>,
        iterations: usize,
        converged: bool,
    },
    PDelta {
        ndf: usize,
        #[serde(rename = "nodeIds")]
        node_ids: Vec<u32>,
        displacements: Vec<f64>,
        reactions: Vec<f64>,
        iterations: usize,
        converged: bool,
    },
}

pub fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn build_model(spec: &ModelSpec) -> Result<(Model, Vec<u32>), String> {
    if spec.ndf == 0 || spec.ndf > 6 {
        return Err(format!("invalid ndf {}: expected 1..=6", spec.ndf));
    }
    let mut model = Model::new(spec.ndf);
    let mut node_ids = Vec::with_capacity(spec.nodes.len());
    for node in &spec.nodes {
        model
            .add_node(node.id, node.coords)
            .map_err(|e| format!("add_node({}): {e}", node.id))?;
        node_ids.push(node.id);
    }
    for el in &spec.elements {
        match el {
            ElementSpec::Truss {
                id,
                nodes,
                e,
                a,
                dim,
            } => {
                model
                    .add_element(Box::new(Truss::new(*id, *nodes, *e, *a, *dim)))
                    .map_err(|err| format!("add_element(truss {id}): {err}"))?;
            }
            ElementSpec::Frame2d {
                id,
                nodes,
                e,
                a,
                iz,
            } => {
                model
                    .add_element(Box::new(Frame2D::new(*id, *nodes, *e, *a, *iz)))
                    .map_err(|err| format!("add_element(frame2d {id}): {err}"))?;
            }
            ElementSpec::Frame3d {
                id,
                nodes,
                e,
                nu,
                a,
                iy,
                iz,
                j,
                g_y,
                g_z,
                g_torsion,
                as_y,
                as_z,
            } => {
                let mut elem = Frame3D::new(*id, *nodes, *e, *nu, *a, *iy, *iz, *j);
                if as_y.is_some() || as_z.is_some() {
                    elem = elem.with_shear_areas(
                        as_y.unwrap_or(SHEAR_FACTOR_RECT * *a),
                        as_z.unwrap_or(SHEAR_FACTOR_RECT * *a),
                    );
                }
                match (g_y, g_z, g_torsion) {
                    (Some(gy), Some(gz), Some(gt)) => elem = elem.with_ortho_shear(*gy, *gz, *gt),
                    (None, None, Some(gt)) => elem = elem.with_shear_modulus(*gt),
                    (None, None, None) => {}
                    _ => {
                        return Err(format!(
                            "add_element(frame3d {id}): specify all of (gY, gZ, gTorsion) or only gTorsion"
                        ));
                    }
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(frame3d {id}): {err}"))?;
            }
            ElementSpec::Quad4 {
                id,
                nodes,
                e,
                nu,
                thickness,
                plane_strain,
                ortho,
            } => {
                let plane = if *plane_strain {
                    PlaneKind::Strain
                } else {
                    PlaneKind::Stress
                };
                let mut elem = Quad4::new(*id, *nodes, *e, *nu, *thickness, plane);
                if let Some(o_spec) = ortho {
                    let (o, ang, ts) = o_spec
                        .to_material()
                        .map_err(|err| format!("add_element(quad4 {id}): {err}"))?;
                    if ts.is_some() {
                        return Err(format!(
                            "add_element(quad4 {id}): transverse shear not supported on quad4"
                        ));
                    }
                    elem = elem.with_orthotropic(o, ang);
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(quad4 {id}): {err}"))?;
            }
            ElementSpec::Tri3 {
                id,
                nodes,
                e,
                nu,
                thickness,
                plane_strain,
                ortho,
            } => {
                let plane = if *plane_strain {
                    PlaneKind::Strain
                } else {
                    PlaneKind::Stress
                };
                let mut elem = Tri3::new(*id, *nodes, *e, *nu, *thickness, plane);
                if let Some(o_spec) = ortho {
                    let (o, ang, ts) = o_spec
                        .to_material()
                        .map_err(|err| format!("add_element(tri3 {id}): {err}"))?;
                    if ts.is_some() {
                        return Err(format!(
                            "add_element(tri3 {id}): transverse shear not supported on tri3"
                        ));
                    }
                    elem = elem.with_orthotropic(o, ang);
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(tri3 {id}): {err}"))?;
            }
            ElementSpec::Shell4 {
                id,
                nodes,
                e,
                nu,
                thickness,
                pressure,
                ortho,
            } => {
                let mut elem = Shell4::new(*id, *nodes, *e, *nu, *thickness);
                if let Some(q) = pressure {
                    elem = elem.with_pressure(*q);
                }
                if let Some(o_spec) = ortho {
                    let (o, ang, ts) = o_spec
                        .to_material()
                        .map_err(|err| format!("add_element(shell4 {id}): {err}"))?;
                    elem = elem.with_orthotropic(o, ang);
                    if let Some((g13, g23)) = ts {
                        elem = elem.with_transverse_shear(g13, g23);
                    }
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(shell4 {id}): {err}"))?;
            }
            ElementSpec::Hex8 {
                id,
                nodes,
                e,
                nu,
                ortho,
            } => {
                let mut elem = Hex8::new(*id, *nodes, *e, *nu);
                if let Some(o_spec) = ortho {
                    if let Some([a, b, c]) = o_spec.local_angles {
                        elem = elem.with_local_angles(a, b, c);
                    }
                    let o = o_spec.to_material();
                    elem = match o_spec.mat_axes {
                        Some(axes) => elem.with_orthotropic_axes(o, axes),
                        None => elem.with_orthotropic(o),
                    };
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(hex8 {id}): {err}"))?;
            }
            ElementSpec::Tet4 {
                id,
                nodes,
                e,
                nu,
                ortho,
            } => {
                let mut elem = Tet4::new(*id, *nodes, *e, *nu);
                if let Some(o_spec) = ortho {
                    if let Some([a, b, c]) = o_spec.local_angles {
                        elem = elem.with_local_angles(a, b, c);
                    }
                    let o = o_spec.to_material();
                    elem = match o_spec.mat_axes {
                        Some(axes) => elem.with_orthotropic_axes(o, axes),
                        None => elem.with_orthotropic(o),
                    };
                }
                model
                    .add_element(Box::new(elem))
                    .map_err(|err| format!("add_element(tet4 {id}): {err}"))?;
            }
            ElementSpec::Link {
                id,
                nodes,
                stiffness,
            } => {
                model
                    .add_element(Box::new(Link::new(*id, nodes[0], nodes[1], *stiffness)))
                    .map_err(|err| format!("add_element(link {id}): {err}"))?;
            }
        }
    }
    for r in &spec.restraints {
        model
            .fix(r.node, &r.dofs)
            .map_err(|e| format!("fix(node {}): {e}", r.node))?;
    }
    for s in &spec.springs {
        model
            .add_spring(s.node, s.dof, s.stiffness)
            .map_err(|e| format!("add_spring(node {}, dof {}): {e}", s.node, s.dof))?;
    }
    for m in &spec.masses {
        model
            .add_nodal_mass(m.node, m.dof, m.mass)
            .map_err(|e| format!("add_nodal_mass(node {}, dof {}): {e}", m.node, m.dof))?;
    }
    Ok((model, node_ids))
}

fn build_loads(specs: &[LoadSpec]) -> Loads {
    let mut loads = Loads::new();
    for item in specs {
        *loads.entry((item.node, item.dof)).or_insert(0.0) += item.value;
    }
    loads
}

pub fn execute_solve(req: &SolveRequest) -> SidecarResponse {
    let t0 = Instant::now();
    let (model, node_ids) = match build_model(&req.model) {
        Ok(m) => m,
        Err(msg) => {
            return SidecarResponse::Error {
                id: req.id.clone(),
                code: "invalid_model".to_string(),
                message: msg,
            };
        }
    };
    let loads = build_loads(&req.loads);

    match req.analysis.as_str() {
        "linear" => {
            let solved = match req.options.solver.as_deref() {
                None | Some("direct") | Some("lu") => solve_linear(&model, &loads),
                Some("ldlt") => solve_linear_ldlt(&model, &loads),
                Some("amg") | Some("amg-pcg") | Some("iterative") => {
                    solve_linear_iterative(&model, &loads, &IterativeOptions::default())
                }
                Some(other) => {
                    return SidecarResponse::Error {
                        id: req.id.clone(),
                        code: "invalid_options".to_string(),
                        message: format!(
                            "unknown linear solver '{other}'; expected direct|ldlt|amg-pcg"
                        ),
                    };
                }
            };
            match solved {
                Ok(res) => SidecarResponse::Result {
                    id: req.id.clone(),
                    analysis: "linear".to_string(),
                    timing_ms: t0.elapsed().as_secs_f64() * 1e3,
                    payload: SolvePayload::Linear {
                        ndf: req.model.ndf,
                        node_ids,
                        displacements: res.displacements,
                        reactions: res.reactions,
                    },
                },
                Err(e) => SidecarResponse::Error {
                    id: req.id.clone(),
                    code: "solve_failed".to_string(),
                    message: e.to_string(),
                },
            }
        }
        "modal" => {
            let mut opts = ModalOptions::default();
            if let Some(n) = req.options.num_modes {
                opts.num_modes = n;
            }
            if let Some(iter) = req.options.max_iter {
                opts.max_iter = iter;
            }
            if let Some(tol) = req.options.tol {
                opts.tol = tol;
            }
            match solve_modal(&model, &opts) {
                Ok(res) => {
                    let periods_s = res
                        .frequencies
                        .iter()
                        .map(|&f| if f > 0.0 { 1.0 / f } else { 0.0 })
                        .collect();
                    SidecarResponse::Result {
                        id: req.id.clone(),
                        analysis: "modal".to_string(),
                        timing_ms: t0.elapsed().as_secs_f64() * 1e3,
                        payload: SolvePayload::Modal {
                            eigenvalues: res.eigenvalues,
                            frequencies_hz: res.frequencies,
                            periods_s,
                            modes: res.modes,
                            iterations: res.iterations,
                            converged: res.converged,
                        },
                    }
                }
                Err(e) => SidecarResponse::Error {
                    id: req.id.clone(),
                    code: "solve_failed".to_string(),
                    message: e.to_string(),
                },
            }
        }
        "buckling" => {
            let mut opts = BucklingOptions::default();
            if let Some(n) = req.options.num_modes {
                opts.num_modes = n;
            }
            if let Some(iter) = req.options.max_iter {
                opts.max_iter = iter;
            }
            if let Some(tol) = req.options.tol {
                opts.tol = tol;
            }
            match solve_buckling(&model, &loads, &opts) {
                Ok(res) => SidecarResponse::Result {
                    id: req.id.clone(),
                    analysis: "buckling".to_string(),
                    timing_ms: t0.elapsed().as_secs_f64() * 1e3,
                    payload: SolvePayload::Buckling {
                        load_factors: res.factors,
                        modes: res.modes,
                        reference_displacements: res.reference_displacements,
                        iterations: res.iterations,
                        converged: res.converged,
                    },
                },
                Err(e) => SidecarResponse::Error {
                    id: req.id.clone(),
                    code: "solve_failed".to_string(),
                    message: e.to_string(),
                },
            }
        }
        "pdelta" => {
            let mut opts = PDeltaOptions::default();
            if let Some(iter) = req.options.max_iter {
                opts.max_iter = iter;
            }
            if let Some(tol) = req.options.tol {
                opts.tolerance = tol;
            }
            match solve_p_delta(&model, &loads, &opts) {
                Ok(res) => SidecarResponse::Result {
                    id: req.id.clone(),
                    analysis: "pdelta".to_string(),
                    timing_ms: t0.elapsed().as_secs_f64() * 1e3,
                    payload: SolvePayload::PDelta {
                        ndf: req.model.ndf,
                        node_ids,
                        displacements: res.displacements,
                        reactions: res.reactions,
                        iterations: res.iterations,
                        converged: res.converged,
                    },
                },
                Err(e) => SidecarResponse::Error {
                    id: req.id.clone(),
                    code: "solve_failed".to_string(),
                    message: e.to_string(),
                },
            }
        }
        other => SidecarResponse::Error {
            id: req.id.clone(),
            code: "unsupported_analysis".to_string(),
            message: format!(
                "unsupported analysis '{other}'; expected linear|modal|buckling|pdelta"
            ),
        },
    }
}

/// 原生多线程并行批量求解（`std::thread::scope` 零额外依赖，保持输入顺序）。
pub fn execute_batch_solve(
    id: Option<String>,
    jobs: &[SolveRequest],
    max_threads: Option<usize>,
) -> SidecarResponse {
    let t0 = Instant::now();
    let total = jobs.len();
    if total == 0 {
        return SidecarResponse::BatchResult {
            id,
            threads: 1,
            timing_ms: 0.0,
            results: Vec::new(),
        };
    }

    let hw = available_threads();
    let workers = max_threads.unwrap_or(hw).clamp(1, hw).min(total);

    let results: Vec<SidecarResponse> = if workers <= 1 {
        jobs.iter().map(execute_solve).collect()
    } else {
        let chunk_size = total.div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || chunk.iter().map(execute_solve).collect::<Vec<_>>())
                })
                .collect();
            let mut merged = Vec::with_capacity(total);
            for handle in handles {
                match handle.join() {
                    Ok(part) => merged.extend(part),
                    Err(_) => merged.push(SidecarResponse::Error {
                        id: None,
                        code: "worker_panicked".to_string(),
                        message: "native sidecar worker thread panicked".to_string(),
                    }),
                }
            }
            merged
        })
    };

    SidecarResponse::BatchResult {
        id,
        threads: workers,
        timing_ms: t0.elapsed().as_secs_f64() * 1e3,
        results,
    }
}

/// 处理单行 NDJSON 请求；返回 `(响应, 是否退出)`。
pub fn handle_line(line: &str) -> (SidecarResponse, bool) {
    let req: SidecarRequest = match serde_json::from_str(line) {
        Ok(r) => r,
        Err(e) => {
            return (
                SidecarResponse::Error {
                    id: None,
                    code: "invalid_json".to_string(),
                    message: format!("failed to parse request JSON: {e}"),
                },
                false,
            );
        }
    };

    match req {
        SidecarRequest::Ping { id } => (
            SidecarResponse::Pong {
                id,
                kernel_version: fem_core::KERNEL_VERSION.to_string(),
            },
            false,
        ),
        SidecarRequest::Shutdown { id } => (SidecarResponse::Bye { id }, true),
        SidecarRequest::Solve(solve_req) => (execute_solve(&solve_req), false),
        SidecarRequest::BatchSolve {
            id,
            max_threads,
            jobs,
        } => (execute_batch_solve(id, &jobs, max_threads), false),
        SidecarRequest::Bench {
            id,
            kind,
            n,
            ldlt,
            iterative,
        } => {
            let res = if ldlt {
                fem_core::bench::run_ldlt(&kind, n)
            } else {
                fem_core::bench::run_full(&kind, n, iterative, CoarseningKind::RugeStuben)
            };
            let resp = match res {
                Ok(r) => SidecarResponse::BenchResult {
                    id,
                    kind: r.kind,
                    n,
                    dofs: r.dofs,
                    nnz: r.timing.nnz,
                    fill_ratio: r.timing.fill_ratio,
                    assembly_ms: r.timing.assembly_ms,
                    symbolic_ms: r.timing.symbolic_ms,
                    numeric_ms: r.timing.numeric_ms,
                    solve_ms: r.timing.solve_ms,
                    total_ms: r.timing.total_ms,
                    iterations: r.timing.iterations,
                },
                Err(e) => SidecarResponse::Error {
                    id,
                    code: "bench_failed".to_string(),
                    message: e.to_string(),
                },
            };
            (resp, false)
        }
    }
}

/// 在给定 `BufRead` / `Write` 流上运行 NDJSON Sidecar 主循环（便于单测与真实 stdio 共用）。
pub fn ready_response() -> SidecarResponse {
    SidecarResponse::Ready {
        protocol_version: PROTOCOL_VERSION,
        kernel_version: fem_core::KERNEL_VERSION.to_string(),
        pid: std::process::id(),
        threads: available_threads(),
    }
}

/// 写一条 v1 响应帧（供 `--sidecar` 的双协议入口复用）。
pub fn write_response<W: Write>(writer: &mut W, value: &SidecarResponse) -> std::io::Result<()> {
    write_json_line(writer, value)
}

pub fn serve_ndjson<R: BufRead, W: Write>(reader: R, mut writer: W) -> std::io::Result<()> {
    let ready = ready_response();
    write_json_line(&mut writer, &ready)?;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, should_exit) = handle_line(trimmed);
        write_json_line(&mut writer, &resp)?;
        if should_exit {
            break;
        }
    }
    Ok(())
}

fn write_json_line<W: Write>(writer: &mut W, value: &SidecarResponse) -> std::io::Result<()> {
    serde_json::to_writer(&mut *writer, value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writer.write_all(b"\n")?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn available_threads_is_at_least_one() {
        assert!(available_threads() >= 1);
    }

    #[test]
    fn serve_ndjson_stops_on_shutdown_and_skips_blank_lines() {
        let input = "\n   \n{\"type\":\"ping\",\"id\":\"p1\"}\n{\"type\":\"shutdown\",\"id\":\"s1\"}\n{\"type\":\"ping\",\"id\":\"ignored\"}\n";
        let mut out = Vec::new();
        serve_ndjson(Cursor::new(input.as_bytes()), &mut out).unwrap();

        let text = String::from_utf8(out).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["type"], "ready");
        assert_eq!(lines[0]["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(lines[1]["type"], "pong");
        assert_eq!(lines[1]["id"], "p1");
        assert_eq!(lines[2]["type"], "bye");
        assert_eq!(lines[2]["id"], "s1");
    }

    #[test]
    fn build_loads_accumulates_duplicate_dof_entries() {
        let loads = build_loads(&[
            LoadSpec {
                node: 2,
                dof: 0,
                value: 400.0,
            },
            LoadSpec {
                node: 2,
                dof: 0,
                value: 600.0,
            },
            LoadSpec {
                node: 3,
                dof: 1,
                value: -50.0,
            },
        ]);
        assert_eq!(loads.get(&(2, 0)).copied(), Some(1000.0));
        assert_eq!(loads.get(&(3, 1)).copied(), Some(-50.0));
    }

    #[test]
    fn handle_line_rejects_unknown_tag_and_invalid_ndf_gt_6() {
        let (resp_unknown, exit_u) = handle_line("{\"type\":\"unknown\"}");
        assert!(!exit_u);
        match resp_unknown {
            SidecarResponse::Error { code, .. } => assert_eq!(code, "invalid_json"),
            other => panic!("unexpected response: {other:?}"),
        }

        let (resp_ndf7, exit_7) =
            handle_line("{\"type\":\"solve\",\"id\":\"ndf7\",\"model\":{\"ndf\":7,\"nodes\":[]}}");
        assert!(!exit_7);
        match resp_ndf7 {
            SidecarResponse::Error { code, id, .. } => {
                assert_eq!(id.as_deref(), Some("ndf7"));
                assert_eq!(code, "invalid_model");
            }
            other => panic!("unexpected response: {other:?}"),
        }
    }
}
