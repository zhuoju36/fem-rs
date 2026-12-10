//! `fem-wasm` —— JS/TS 绑定层。
//!
//! 原则（见 `ROADMAP.md` §7）：
//! * 内核不感知 JS，跨界只传 `Float64Array` / `Uint32Array` / `serde` 结构；
//! * 结果以**拷贝**方式返回（wasm 内存增长会让 JS 侧视图失效，拷贝最安全）；
//! * 错误映射为带**稳定错误码**的 JS 异常，便于前端分支处理。

use fem_core::analysis::{solve_linear_with, Loads};
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::element::continuum::{Hex8, Quad4, Tet4, Tri3};
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::frame3d_plastic::Frame3DPlastic;
use fem_core::element::hex8_tl::Hex8TL;
use fem_core::element::link::Link;
use fem_core::element::plate_membrane::{Membrane4, Plate4};
use fem_core::element::shell3::Shell3;
use fem_core::element::shell4::Shell4;
use fem_core::element::truss::Truss;
use fem_core::material::PlaneKind;
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::model::Model;
use fem_core::pdelta::{solve_p_delta, PDeltaOptions};
use fem_core::transient::{
    solve_transient, GroundMotion, LoadPattern, TimeSeries, TransientOptions,
};
use js_sys::{Float64Array, Uint32Array};
use wasm_bindgen::prelude::*;

/// 内核版本。
#[wasm_bindgen]
pub fn version() -> String {
    fem_core::KERNEL_VERSION.to_string()
}

/// 运行一次性能基准，返回 CSV 行（供 native / wasm 对比）。
///
/// `kind`：`truss-chain` | `truss-grid` | `frame-grid` | `frame3d-grid`。
/// 返回格式：`kind,n,dofs,nnz,fill,assembly_ms,symbolic_ms,numeric_ms,solve_ms,total_ms,max_disp`
#[wasm_bindgen(js_name = bench)]
pub fn bench(kind: &str, n: u32) -> Result<String, wasm_bindgen::JsError> {
    bench_ex(kind, n, false, "rs")
}

/// 运行一次性能基准（对称 LDL^T 直接法）。
#[wasm_bindgen(js_name = benchLdlt)]
pub fn bench_ldlt(kind: &str, n: u32) -> Result<String, wasm_bindgen::JsError> {
    let r = fem_core::bench::run_ldlt(kind, n as usize).map_err(to_js_error)?;
    let t = r.timing;
    Ok(format!(
        "{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2}",
        r.kind,
        n,
        r.dofs,
        t.nnz,
        t.fill_ratio,
        t.assembly_ms,
        t.symbolic_ms,
        t.numeric_ms,
        t.solve_ms,
        t.total_ms
    ))
}

/// 运行一次性能基准（可指定求解器与 AMG 粗化策略）。
///
/// `iterative`：是否使用 AMG-PCG；`coarsening`：`rs` | `sa` | `agg` | `none`。
#[wasm_bindgen(js_name = benchEx)]
pub fn bench_ex(
    kind: &str,
    n: u32,
    iterative: bool,
    coarsening: &str,
) -> Result<String, wasm_bindgen::JsError> {
    use fem_core::analysis::CoarseningKind;
    let c = match coarsening {
        "sa" => CoarseningKind::SmoothedAggregation,
        "agg" => CoarseningKind::Aggregation,
        "none" => CoarseningKind::None,
        _ => CoarseningKind::RugeStuben,
    };
    let r = fem_core::bench::run_full(kind, n as usize, iterative, c).map_err(to_js_error)?;
    let t = r.timing;
    Ok(format!(
        "{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.6e}",
        r.kind,
        n,
        r.dofs,
        t.nnz,
        t.fill_ratio,
        t.assembly_ms,
        t.symbolic_ms,
        t.numeric_ms,
        t.solve_ms,
        t.total_ms,
        t.iterations,
        t.relative_residual,
        r.max_abs_disp
    ))
}

/// 有限元模型（JS 侧对象）。
#[wasm_bindgen]
pub struct FemModel {
    inner: Model,
    loads: Loads,
    patterns: Vec<LoadPattern>,
    /// 地面运动（基底加速度，一致激励）；`None` = 无地面运动。
    ground_motion: Option<GroundMotion>,
    /// 上一次 `solveNonlinear` / `solveNonlinearIncremental` 收敛构形的**完整
    /// 位移向量**（长度 = 总自由度数）。供 `solveNonlinearIncremental` 暖启动，
    /// 使往复/循环加载沿真实路径推进（见该方法文档）。
    last_displacements: Vec<f64>,
}

#[wasm_bindgen]
impl FemModel {
    /// 新建模型。`ndf` = **每节点自由度个数**（旧兼容入口）。
    ///
    /// * 1D 杆 `ndf = 1`；2D 桁架 `ndf = 2`；3D 桁架 `ndf = 3`；
    /// * 2D 框架（`u,v,θz`）`ndf = 3`；3D 框架 / 壳（`u,v,w,θx,θy,θz`）`ndf = 6`。
    ///
    /// 几何空间维数 `dim` 按 `min(ndf, 3)` **推导**（`ndf = 6 → 3`、`ndf = 3 → 3`），
    /// 与改造前逐位一致。`ndf = 3` 的"3D 桁架 / 2D 框架"歧义保持原样：
    /// `addTruss` 按 **3D 桁架** 取分量 `[0,1,2]`。
    ///
    /// ⚠️ **2D 框架 + 桁架支撑**的模型请改用 [`FemModel::new_with_dim`]`(3, 2)`
    /// 声明 2D 几何，否则桁架会按 3D 处理、把自重落到 `θz`（详见
    /// [`FemModel::add_truss`]）。
    ///
    /// 注意：wasm ABI 不支持 `usize`，跨界一律用 `u32`。
    #[wasm_bindgen(constructor)]
    pub fn new(ndf: u32) -> FemModel {
        FemModel {
            inner: Model::new(ndf as usize),
            loads: Loads::new(),
            patterns: Vec::new(),
            ground_motion: None,
            last_displacements: Vec::new(),
        }
    }

    /// 新建模型并**显式声明几何空间维数**：`ndf` = 每节点自由度个数，
    /// `dim` = 几何空间维数（1 / 2 / 3）。
    ///
    /// `dim` 与 `ndf` 独立：`dim = 2, ndf = 3` 是 2D 框架（`u,v,θz`），
    /// `dim = 3, ndf = 3` 是 3D 桁架（`u,v,w`）。`addTruss` /
    /// `addTrussCorotational` 按 `dim` 取平动分量
    /// （`min(ndf, dim)` 个，`dim = 2` 时 `comps = [0,1]`，**不碰 `θz`**）。
    ///
    /// # 校验（失败抛 `INVALID_MODEL`）
    ///
    /// * `dim ∈ {1, 2, 3}`；
    /// * `dim <= ndf`（1D 模型至少要有 1 个自由度）。
    ///
    /// ```js
    /// const m = FemModel.newWithDim(3, 2); // 2D 框架 + 桁架支撑：桁架只用 [0,1]
    /// m.dim;                              // 2（只读）
    /// ```
    ///
    /// JS 里是静态构造：`FemModel.newWithDim(ndf, dim)`（不是构造器重载，
    /// 因为 wasm-bindgen 每个类型只支持一个 `constructor`）。
    #[wasm_bindgen(js_name = newWithDim)]
    pub fn new_with_dim(ndf: u32, dim: u32) -> Result<FemModel, wasm_bindgen::JsError> {
        let inner = Model::new_with_dim(ndf as usize, dim as usize).map_err(to_js_error)?;
        Ok(FemModel {
            inner,
            loads: Loads::new(),
            patterns: Vec::new(),
            ground_motion: None,
            last_displacements: Vec::new(),
        })
    }

    /// 几何空间维数（只读，1/2/3）。
    ///
    /// 由 [`FemModel::new_with_dim`] 显式声明，或由 [`FemModel::new`] 按
    /// `min(ndf, 3)` 推导。桁架类单元按它取平动分量；`ndf = 3` 时它与
    /// `ndf` 相等，不能反推"3D 桁架还是 2D 框架"——要靠本属性区分。
    #[wasm_bindgen(getter)]
    pub fn dim(&self) -> u32 {
        self.inner.dim() as u32
    }

    /// 添加节点。
    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(
        &mut self,
        id: u32,
        x: f64,
        y: f64,
        z: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner.add_node(id, [x, y, z]).map_err(to_js_error)
    }

    /// 添加**轴向杆（桁架）单元**（1D/2D/3D 通用）。
    ///
    /// 单元只使用每节点前 `min(ndf, dim)` 个**平动**自由度分量 `[0]` / `[0,1]` /
    /// `[0,1,2]`（`dim` = 模型几何空间维数，见 [`FemModel::new_with_dim`]），
    /// 没有转角自由度：
    ///
    /// | 模型 | 桁架分量 |
    /// |---|---|
    /// | `ndf = 1/2` | `[0]` / `[0,1]` |
    /// | `ndf = 3, dim = 3`（3D 桁架） | `[0,1,2]`（`u,v,w`） |
    /// | **`ndf = 3, dim = 2`（2D 框架）** | **`[0,1]`（`u,v`）——不碰 `θz`** |
    /// | `ndf = 6, dim = 3`（3D 框架） | `[0,1,2]`（转角 `3..5` 不参与） |
    /// | `ndf = 6, dim = 2` | `[0,1]` |
    ///
    /// `ndf = 0`（非法模型）时返回 `INVALID_MODEL`；几何长度为零的杆在求解时
    /// 返回 `DEGENERATE_ELEMENT`。
    ///
    /// ⚠️ **2D 框架 + 桁架支撑必须声明 `dim = 2`**（`FemModel.newWithDim(3, 2)`）：
    /// `ndf = 3` 既可能是 3D 桁架、也可能是 2D 框架（`u,v,θz`），只看 `ndf`
    /// 无法区分。若用 `new FemModel(3)`（未声明，按 3D 处理），桁架会占用分量 2，
    /// 而它在 2D 框架模型里是 **`θz`**：
    ///
    /// * 自重沿 `-z` 落到 `θz` 上 → 支反力变成力矩量纲、竖向反力缺失；
    /// * 集中质量被摊到含 `θz` 的 3 个分量；
    /// * `θz` 被标记"已使用" → 纯桁架节点未约束时 `SingularMatrix`。
    ///
    /// 声明 `dim = 2` 后桁架只用 `[0,1]`，三个问题都消失。单位置契约不变。
    ///
    /// * `density` —— 材料密度（kg/m³，可选；`> 0` 时参与自重与集中质量，
    ///   `0`/省略 = 无质量）。旧调用 `addTruss(id, n1, n2, e, a)` 仍然有效
    ///   （末尾可选参数省略即 0）。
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
        // 桁架是**平动**单元：空间维数最多 3。取 min(ndf, dim)：
        //  - ndf = 6 → 最多 3（绝不把 3 转动当维数传进内核）；
        //  - ndf = 3, dim = 2 → 2（2D 框架里不碰 θz）；
        //  - ndf = 3, dim = 3 / ndf = 6, dim = 3 → 3（旧行为不变）。
        // 与 addTrussCorotational 保持同一口径。
        let ndim = self.inner.ndf.min(self.inner.dim());
        let mut el = Truss::new(id, [n1, n2], e, a, ndim);
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 早失败：ndf = 0 等非法维数在 addTruss 时就报 INVALID_MODEL
        el.validate().map_err(to_js_error)?;
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加**平面框架单元**（2 节点，每节点 3 自由度 u/v/θz）。
    ///
    /// ⚠️ 只适用于 **`ndf = 3` 且几何为 2D**（`FemModel.newWithDim(3, 2)`）的
    /// 平面模型：本单元 `comps = [0,1,2]` 表示 `(u, v, θz)`，而 6 自由度（3D）
    /// 模型里分量 2 是平动 `w`、`θz` 在分量 5。
    ///
    /// * `ndf ≠ 3` → 显式失败（`INVALID_MODEL`，消息说明 θz 的错位），
    ///   不会静默算错；3D 模型请用 `addFrame3D`；
    /// * `ndf = 3` 且模型**显式声明** `dim = 3`（`newWithDim(3, 3)`）→ 同样
    ///   显式失败，消息指引改用 `newWithDim(3, 2)` 或 `addFrame3D`；
    /// * 旧的 `new FemModel(3)`（`dim` 未声明，推导为 3）保持可用（向后兼容），
    ///   但该模型里加桁架会按 3D 处理 —— 混合模型请显式声明 `dim = 2`。
    ///
    /// * `hinge1` / `hinge2` —— 端部是否铰接（释放弯矩）
    /// * `udl` —— 局部 y 方向均布荷载（力/长度，可选）
    /// * `density` —— 材料密度（kg/m³，可选；>0 时参与自重与质量）
    #[wasm_bindgen(js_name = addFrame2D)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame2d(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        i: f64,
        hinge1: bool,
        hinge2: bool,
        udl: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let mut el = Frame2D::new(id, [n1, n2], e, a, i).with_releases(
            if hinge1 {
                Releases2D::hinge()
            } else {
                Releases2D::fixed()
            },
            if hinge2 {
                Releases2D::hinge()
            } else {
                Releases2D::fixed()
            },
        );
        if let Some(w) = udl {
            el = el.with_udl(w);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加**四边形平面单元**（平面应力/应变，2 自由度/节点）。
    #[wasm_bindgen(js_name = addQuad4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quad4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        plane_strain: bool,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addQuad4 需要 4 个节点"))?;
        let plane = if plane_strain {
            PlaneKind::Strain
        } else {
            PlaneKind::Stress
        };
        self.inner
            .add_element(Box::new(Quad4::new(id, n, e, nu, thickness, plane)))
            .map_err(to_js_error)
    }

    /// 添加**三角形平面单元**（常应变）。
    #[wasm_bindgen(js_name = addTri3)]
    pub fn add_tri3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        plane_strain: bool,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 3] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addTri3 需要 3 个节点"))?;
        let plane = if plane_strain {
            PlaneKind::Strain
        } else {
            PlaneKind::Stress
        };
        self.inner
            .add_element(Box::new(Tri3::new(id, n, e, nu, thickness, plane)))
            .map_err(to_js_error)
    }

    /// 添加**三角形平壳单元**（3 节点，6 自由度/节点：u,v,w,θx,θy,θz）。
    ///
    /// 膜为 CST 常应变三角，弯曲为 DKT 离散 Kirchhoff 三角（Batoz 1980），
    /// 钻孔 `θz` 加人工小刚度。自由度布局与 `addShell4` 逐位相同，可在同一模型
    /// 里混用。
    ///
    /// * `e` / `nu` —— 弹性模量与泊松比；
    /// * `thickness` —— 板厚（弯曲刚度按 `t³/12`）。
    ///
    /// 局部系与符号约定见内核 `shell3` 模块文档。
    #[wasm_bindgen(js_name = addShell3)]
    pub fn add_shell3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 3] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addShell3 需要 3 个节点"))?;
        self.inner
            .add_element(Box::new(Shell3::new(id, n, e, nu, thickness)))
            .map_err(to_js_error)
    }

    /// 添加**平壳单元**（4 节点，6 自由度/节点：u,v,w,θx,θy,θz）。
    ///
    /// 膜（Q4）+ 板弯曲（MITC4，无剪切锁死）+ 钻孔自由度。
    ///
    /// * `density` —— 材料密度（自重/集中质量用）；不要时传 0。
    /// * `pressure` —— **法向均布压力**（力/面积，`Option<f64>`，旧调用可省略）。
    ///   `None`/`undefined` 表示无面荷载，行为与旧版逐位一致。
    ///
    /// **压力方向约定**：局部 z（单元法向）由节点 **1→2→3→4 右手定则**决定，
    /// **正 `pressure` 沿 +n**。要"向下压"水平板（−全局 Z）传**负值**。
    ///
    /// ⚠️ 内核只认沿单元法向的标量。若 bio 侧拿到的是**全局方向**面荷载
    /// （如 `SurfaceLoad.global-Z = p`），先由调用方投影：
    ///
    /// ```text
    ///   q = p · n_z        // 水平板 n_z = +1 → q = p（向下压取 p 的符号）
    /// ```
    ///
    /// 其中 `n_z` 是节点 1→2→3→4 右手定则法向的全局 Z 分量；斜板/墙用
    /// `q = p_vec · n`（p_vec 为单位面积荷载向量，n 为单元法向单位向量）。
    /// 需要 `n` 的 JS 侧算法：`n = normalize((p3−p1) × (p4−p2))` 再按右手定则
    /// 校验方向（与内核 `local_frame` 一致）。内核不做全局→局部投影 —— 一个
    /// 全局方向荷载投影到翘曲单元后不是常数分布，属建模层决策。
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
        let n: [u32; 4] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addShell4 需要 4 个节点"))?;
        let mut el = Shell4::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.1 纯板单元 `Plate4`**（4 节点，每节点 6 自由度）。
    ///
    /// 纯板**只有弯曲 + 横向剪切**：局部 `u/v` 与 `θz` 刚度为**精确 0**
    /// （不是乘小系数）。被抑制的全局分量由内核的**零刚度自动约束**处理：
    /// 轴对齐面上 `diag(K) == 0`、无弹簧/MPC、且无外荷载/等效荷载时隐式固定；
    /// 有荷载则报 `INVALID_MODEL`（点名节点/分量/单元）。
    ///
    /// ## 能力边界（ADR-0029 / P4.1 + P4.2 倾斜面）
    ///
    /// * 面朝向：**任意平面**（P4.2）。倾斜/竖直面的结点由内核按面法向自动生成
    ///   局部基，零刚度方向在**局部基**下判定；同一结点两个不同法向的纯板/纯膜
    ///   → `INVALID_MODEL`（点名节点与单元）。**翘曲**（非平面）四边形仍拒绝
    ///   （`INCLINED_SURFACE_NOT_SUPPORTED`）。倾斜面的自动基不要求用户输入，
    ///   也**不接受**用户 `setNodeAxes` 同时存在（显式拒绝，不静默覆盖）；
    /// * `fixNode` / `setConstraint` 的分量在**倾斜结点**按内核自动局部基解释
    ///   （局部 `0/1/2` = 面内 `e1/e2`/法向），轴对齐结点仍是全局分量；
    ///   零约束（全固定边）在基变换下不变，可照旧使用；
    /// * 荷载：只接受法向压力 `pressure`（`q3`，正沿 +n）；`setShellMembraneLoad`
    ///   （面内牵引 q1/q2）→ `INVALID_MODEL`；
    /// * 温度：只接受梯度 `ΔT_g`；`setElementTemperature` 给非零均匀升温 →
    ///   `INVALID_MODEL`；面内非均匀温度（结点温度场）→ `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`（倾斜面两者都支持）；非线性/屈曲/
    ///   P-Δ/时程 → `NOT_IMPLEMENTED`（几何非线性用 `addPlate4Corotational`）；
    /// * 质量：同 `addShell4`（平动集中质量 `ρtA/4`，无转动惯量）；
    /// * 结果：`solveStatic().autoConstrained` / `solveModal().autoConstrained`
    ///   列出被内核隐式固定的全局自由度；倾斜结点用
    ///   `autoLocalAxisNodes` / `autoLocalAxes` 给出对应的自动局部基
    ///   （每结点 9 个数，行主序 `e1/e2/e3`）。轴对齐模型这两个数组为空。
    ///
    /// 参数与 [`Self::add_shell4`] 同口径：`id, nodes, e, nu, thickness,
    /// density, pressure`。
    #[wasm_bindgen(js_name = addPlate4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addPlate4 需要 4 个节点"))?;
        let mut el = Plate4::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.1 纯膜单元 `Membrane4`**（4 节点，每节点 6 自由度）。
    ///
    /// 纯膜**只有面内（膜）刚度**：局部 `w/θx/θy/θz` 刚度为**精确 0**。被抑制的
    /// 全局分量由内核零刚度自动约束处理（规则同 `addPlate4`）。
    ///
    /// * 面朝向：**任意平面**（P4.2 自动结点局部基，规则同 `addPlate4`）；
    ///   翘曲面 → `INCLINED_SURFACE_NOT_SUPPORTED`；
    /// * 荷载：用 [`Self::set_shell_membrane_load`] 施加面内牵引 `q1/q2`；
    ///   法向压力（`addMembrane4` 没有 pressure 参数）→ 纯膜无横向刚度，非法；
    /// * 温度：只接受均匀升温 `Δt`；非零梯度 → `INVALID_MODEL`（无弯曲自由度）；
    ///   面内非均匀温度（结点温度场）→ `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`（倾斜面两者都支持）；其它路径 →
    ///   `NOT_IMPLEMENTED`（面内大位移用 `addMembrane4Corotational`）；
    /// * 质量：同 `addShell4`；
    /// * 结果：`autoConstrained` 列出隐式固定的全局自由度（倾斜结点按
    ///   `autoLocalAxes` 的局部基解释）。
    #[wasm_bindgen(js_name = addMembrane4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addMembrane4 需要 4 个节点")
        })?;
        let el = Membrane4::new(id, n, e, nu, thickness).with_density(density);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2 共旋纯板 `Plate4Corotational`**（4 节点，只弯曲 + 横向剪切，
    /// 几何非线性）。
    ///
    /// 局部仍用 `Shell4` 的 MITC4 弯曲/剪切（膜与钻孔精确 0），外层是
    /// `Shell4Corotational` 的共旋框架。与线性 [`Self::add_plate4`] 的区别：
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]；
    /// * 线性静力（`solveStatic`）在零构形取切线，等价于线性 `addPlate4`；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`（消息点名共旋）；
    /// * 温度 → `NOT_IMPLEMENTED`（共旋下客观热应变未实现）；
    /// * 倾斜/竖直面：由内核自动结点局部基处理（与线性 `addPlate4` 同一套），
    ///   结点局部 `u/v/θz` 零刚度分量隐式固定；
    /// * 质量/自重：同 `addShell4`（按参考投影面积）。
    ///
    /// 参数与 [`Self::add_plate4`] 同口径：`id, nodes, e, nu, thickness,
    /// density, pressure`。压力是**死荷载**（沿初始局部法向）。
    #[wasm_bindgen(js_name = addPlate4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Plate4Corotational;
        let n: [u32; 4] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addPlate4Corotational 需要 4 个节点")
        })?;
        let mut el = Plate4Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2 共旋纯膜 `Membrane4Corotational`**（4 节点，只有面内刚度，
    /// 几何非线性）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]
    ///   （大位移膜、面内大位移；小应变假定）；
    /// * 面内牵引：用 [`Self::set_shell_membrane_load`]（与 `addMembrane4` 同口径）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `w/θx/θy/θz` 隐式固定）；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`；温度 → `NOT_IMPLEMENTED`；
    /// * 质量：同 `addShell4`。
    ///
    /// 参数与 [`Self::add_membrane4`] 同口径：`id, nodes, e, nu, thickness, density`。
    #[wasm_bindgen(js_name = addMembrane4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Membrane4Corotational;
        let n: [u32; 4] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addMembrane4Corotational 需要 4 个节点")
        })?;
        let el = Membrane4Corotational::new(id, n, e, nu, thickness).with_density(density);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2b 纯三角板 `Plate3`**（3 节点，每节点 6 自由度，只 DKT 弯曲）。
    ///
    /// 与 [`Self::add_plate4`] 的关系：同一条"完整壳去掉膜 + 钻孔"的纯板路线，
    /// 局部刚度换成 **DKT 离散 Kirchhoff 三角**（Batoz 1980，3 点积分；无横向
    /// 剪切，薄板不锁死）。参数与 `addPlate4` **同口径**：`id, nodes, E, nu, t,
    /// density, pressure`。
    ///
    /// * 刚度：只有弯曲；局部 `u/v/θz` 为**精确 0**，由内核零刚度自动约束隐式
    ///   固定（`autoConstrained` 列出；倾斜结点按 `autoLocalAxes` 的局部基解释）；
    /// * 面朝向：**任意平面**（P4.2 自动结点局部基）；三角形恒为平面，无翘曲；
    /// * 荷载：只接受法向压力 `pressure`（`q3`，正沿 +n）；`setShellMembraneLoad`
    ///   → `INVALID_MODEL`（纯板没有膜刚度）；
    /// * 温度：只接受梯度 `ΔT_g`（`setElementTemperature`）；非零均匀升温 →
    ///   `INVALID_MODEL`；面内非均匀温度 → `NOT_IMPLEMENTED`；
    /// * 分析：`solveStatic` / `solveModal`；非线性/屈曲/P-Δ/时程/施工阶段 →
    ///   `NOT_IMPLEMENTED`（几何非线性用 [`Self::add_plate3_corotational`]）；
    /// * 质量：平动集中质量 `ρtA/3`（无转动惯量）。
    #[wasm_bindgen(js_name = addPlate3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane::Plate3;
        let n: [u32; 3] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addPlate3 需要 3 个节点"))?;
        let mut el = Plate3::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2b 纯三角膜 `Membrane3`**（3 节点，每节点 6 自由度，只 CST 面内）。
    ///
    /// 与 [`Self::add_membrane4`] 的关系：同一条"完整壳去掉弯曲 + 钻孔"的纯膜
    /// 路线，局部刚度换成 **CST 常应变三角**（1 点积分）。参数与 `addMembrane4`
    /// **同口径**：`id, nodes, E, nu, t, density`。
    ///
    /// * 刚度：只有面内；局部 `w/θx/θy/θz` 为**精确 0**，由内核零刚度自动约束
    ///   隐式固定（倾斜结点按 `autoLocalAxes` 的局部基解释）；
    /// * 荷载：用 [`Self::set_shell_membrane_load`] 施加面内牵引 `q1/q2`；法向
    ///   压力（本入口没有 pressure 参数）→ 纯膜无横向刚度，非法；
    /// * 温度：只接受均匀升温 `Δt`；非零梯度 → `INVALID_MODEL`；
    /// * 分析：`solveStatic` / `solveModal`；面内大位移用
    ///   [`Self::add_membrane3_corotational`]；
    /// * 质量：平动集中质量 `ρtA/3`。
    #[wasm_bindgen(js_name = addMembrane3)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane3(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane::Membrane3;
        let n: [u32; 3] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addMembrane3 需要 3 个节点")
        })?;
        let el = Membrane3::new(id, n, e, nu, thickness).with_density(density);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2b 共旋三角板 `Plate3Corotational`**（3 节点，只 DKT 弯曲，
    /// 几何非线性）。
    ///
    /// 局部仍用 `Plate3` 的 DKT 弯曲（膜与钻孔精确 0），外层是与 P4.2 共旋四边形
    /// 壳**同一套**的共旋框架（参考系 + 节点旋转四元数平均 + 矩阵对数）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]；
    /// * 线性静力（`solveStatic`）在零构形取切线，等价于线性 `addPlate3`；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`（消息点名共旋）；
    /// * 温度 → `NOT_IMPLEMENTED`（共旋下客观热应变未实现）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `u/v/θz` 隐式固定）；
    /// * 质量/自重：按参考面积（`ρtA/3`）。
    ///
    /// 参数与 [`Self::add_plate3`] 同口径：`id, nodes, E, nu, t, density,
    /// pressure`。压力是**死荷载**（沿初始局部法向）。
    #[wasm_bindgen(js_name = addPlate3Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_plate3_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Plate3Corotational;
        let n: [u32; 3] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addPlate3Corotational 需要 3 个节点")
        })?;
        let mut el = Plate3Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4.2b 共旋三角膜 `Membrane3Corotational`**（3 节点，只有面内刚度，
    /// 几何非线性）。
    ///
    /// * **几何非线性**：接入 [`Self::solve_nonlinear`] / [`Self::solve_arc_length`]
    ///   （大位移膜、面内大位移；小应变假定）；
    /// * 面内牵引：用 [`Self::set_shell_membrane_load`]（与 `addMembrane3` 同口径）；
    /// * 倾斜/竖直面：自动结点局部基（结点局部 `w/θx/θy/θz` 隐式固定）；
    /// * 模态/屈曲/P-Δ/时程/施工阶段 → `NOT_IMPLEMENTED`；温度 → `NOT_IMPLEMENTED`；
    /// * 质量：按参考面积（`ρtA/3`）。
    ///
    /// 参数与 [`Self::add_membrane3`] 同口径：`id, nodes, E, nu, t, density`。
    #[wasm_bindgen(js_name = addMembrane3Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_membrane3_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::plate_membrane_corotational::Membrane3Corotational;
        let n: [u32; 3] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addMembrane3Corotational 需要 3 个节点")
        })?;
        let el = Membrane3Corotational::new(id, n, e, nu, thickness).with_density(density);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加 **P4-B 张拉膜 `tension_membrane4`**（只拉 + 预张力 + 几何非线性）。
    ///
    /// 4 结点平面膜，每结点 **3 个平动自由度**（`comps = [0,1,2]`）；TL 格式
    /// （Green–Lagrange 应变 + 第二 Piola 应力），显式装**几何刚度**。几何刚度
    /// 正是预张力给横向位移提供刚度的来源：没有它，平的膜在风压下是机构。
    ///
    /// ## 与 `addMembrane4Corotational` 的区别
    ///
    /// | | `membrane4_corotational` | `tension_membrane4` |
    /// |---|---|---|
    /// | 自由度 | 6 / 结点（含转动，转动被隐式固定） | **3 平动 / 结点** |
    /// | 横向荷载 | ❌ 无传力路径（`pressure` 直接拒绝） | ✅ 靠预张力几何刚度 |
    /// | 只拉 | ✅ 有（整块膜只对**面内**方向只拉；无横向承载路径） | ✅ 有（元素级 active set） |
    /// | 分析路径 | 非线性静力 / 弧长 | **只有非线性静力** |
    ///
    /// ## 参数
    ///
    /// * `id` / `nodes` —— 单元编号与 4 个结点（沿周边顺序）；
    /// * `e` / `nu` / `thickness` —— 材料与厚度（`thickness > 0`）；
    /// * `density` —— 材料密度（kg/m³，自重/质量；`0` = 不计）；
    /// * `pressure` —— 法向均布压力 `q3`（N/m²，**正沿初始局部 `+n`**，死荷载）；
    /// * `prestrain_x` / `prestrain_y` / `prestrain_xy` —— 面内**初始（无应力）**
    ///   应变（无量纲）。**负值 = 预张**（与 `addCable` 的 `eps0` 同号），
    ///   `prestrain_xy` 是**工程剪应变**。省略 = 0。
    ///   等双轴预张 `εx₀ = εy₀ = −ε` 时单位宽度预张力 `N₀ = E·t·ε/(1−ν)`。
    ///
    /// ## 只拉语义（元素级）
    ///
    /// 每个 2×2 Gauss 点算 `S = D(E − E₀)` 与主应力；**所有**积分点的最大主应力
    /// 都 ≤ 0 时整块膜判松弛：`f_int = 0`（不产生压力、预张力消失），切线退化到
    /// `ratio·K_mat + 小对角正则`（避免奇异）。只要还有一个积分点在拉，就按张紧
    /// 处理。**这是元素级松弛，不是褶皱（wrinkle）模型**：双向拉压混合时受压
    /// 方向不会被单独卸掉。
    ///
    /// ## 分析路径
    ///
    /// 只接入 [`Self::solve_nonlinear`]（及增量入口）。线性静力 / 模态 / 屈曲 /
    /// P-Δ / 时程 / 施工阶段 / 弧长法显式 `NOT_IMPLEMENTED`
    /// （`Model::ensure_no_tension_membrane`）。
    ///
    /// ## 结果
    ///
    /// [`Self::tension_membrane_results`] 输出每个单元的元素级代表值
    /// `Nx / Ny / Nxy`（N/m，第二 Piola 应力合力 = `S·t`）+ `slack` 标记。
    ///
    /// 参数：`id, nodes[4], e, nu, thickness, density, pressure?, prestrainX?,
    /// prestrainY?, prestrainXY?`。
    #[wasm_bindgen(js_name = addTensionMembrane4)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tension_membrane4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
        prestrain_x: Option<f64>,
        prestrain_y: Option<f64>,
        prestrain_xy: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::tension_membrane::TensionMembrane4;
        let n: [u32; 4] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addTensionMembrane4 需要 4 个节点")
        })?;
        let mut el = TensionMembrane4::new(id, n, e, nu, thickness)
            .with_density(density)
            .with_prestrain(
                prestrain_x.unwrap_or(0.0),
                prestrain_y.unwrap_or(0.0),
                prestrain_xy.unwrap_or(0.0),
            );
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 恢复所有**张拉膜**单元（`addTensionMembrane4`）的结果。
    ///
    /// 入参 `disp` 是 [`Self::solve_nonlinear`] 等返回的**全局位移向量**
    /// （长度 = `nDofs()`）。返回一个 JS 数组，每个元素对应一个张拉膜单元
    /// （其余单元跳过；顺序 = 单元添加顺序）：
    ///
    /// ```text
    ///   { element, nx, ny, nxy,            // N/m，第二 Piola 应力合力（拉为正）
    ///     sigmaX, sigmaY, tauXY,           // Pa，元素级面积加权平均
    ///     principalMax, principalMin,      // Pa
    ///     slack,                           // true = 只拉判据判为松弛，N = 0
    ///     area }                           // 参考面积 m²
    /// ```
    ///
    /// 元素级代表值：2×2 Gauss 点按 `detJ` 面积加权平均。松弛单元所有应力分量
    /// 与膜力恒为 0（不产生压力，也不保留预张力）。
    #[wasm_bindgen(js_name = tensionMembraneResults)]
    pub fn tension_membrane_results(
        &self,
        disp: &[f64],
    ) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let results = self
            .inner
            .tension_membrane_results(disp)
            .map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for r in &results {
            let obj = js_sys::Object::new();
            js_set(&obj, "element", &JsValue::from_f64(r.element as f64))?;
            js_set(&obj, "nx", &JsValue::from_f64(r.nx))?;
            js_set(&obj, "ny", &JsValue::from_f64(r.ny))?;
            js_set(&obj, "nxy", &JsValue::from_f64(r.nxy))?;
            js_set(&obj, "sigmaX", &JsValue::from_f64(r.sigma_x))?;
            js_set(&obj, "sigmaY", &JsValue::from_f64(r.sigma_y))?;
            js_set(&obj, "tauXY", &JsValue::from_f64(r.tau_xy))?;
            js_set(&obj, "principalMax", &JsValue::from_f64(r.principal[0]))?;
            js_set(&obj, "principalMin", &JsValue::from_f64(r.principal[1]))?;
            js_set(&obj, "slack", &JsValue::from_bool(r.slack))?;
            js_set(&obj, "area", &JsValue::from_f64(r.area))?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 添加**共旋 MITC4 壳单元**（几何非线性：大位移、大转动、小应变）。
    ///
    /// 参数与 [`Self::add_shell4`] **同口径**：`id, nodes, e, nu, thickness,
    /// density, pressure`。局部单元仍是现有 MITC4 线性壳（膜 Q4 + MITC4 弯曲 +
    /// 钻孔），外层包一层共旋框架（见 `fem_core::element::shell4_corotational`
    /// 模块文档）。
    ///
    /// ## 用法
    ///
    /// * **必须**用 [`Self::solve_nonlinear`]：唯一在**当前构形**上迭代的入口；
    /// * [`Self::solve_static`] / `solveStaticWithGravity`：在**零构形**取一次
    ///   切线，等价于线性 MITC4 壳——小位移下与 `addShell4` 一致，大位移下结果
    ///   无意义（与 `addFrame3DCorotational` 的既有约定相同）；
    /// * [`Self::solve_modal`]：`density > 0` 时有集中质量；质量与切线取初始构形；
    /// * [`Self::solve_buckling`]：未实现几何刚度 → `NOT_IMPLEMENTED`
    ///   （几何刚度已在一致切线里，屈曲请用增量加载 `solveNonlinear`）；
    /// * **温度**：不支持。`setShellTemperature` / `setElementTemperature` 会显式
    ///   报 `NOT_IMPLEMENTED`（共旋框架下温度自由曲率的客观性未实现）；
    /// * **膜荷载**：`setShellMembraneLoad` 支持（与 `addShell4` 同一约定）；
    /// * **压力**：`pressure` 参数与 `addShell4` 同一符号约定（正沿单元法向，
    ///   死荷载，按**初始**构形计算）；
    /// * **端部释放 / 截面偏移 / 塑性 / MPC**：不支持（与线性壳一致；非线性
    ///   路径对 MPC 仍整体显式拒绝）。
    ///
    /// ## 数值约定
    ///
    /// * 每节点 6 自由度 `[u,v,w,θx,θy,θz]`，**转动自由度是旋转向量**（弧度）；
    /// * 内力/切线由"能量精确梯度 + 数值微分几何项"给出（见内核模块文档）；
    /// * `elementForces` 的 `local` 是**全局节点分量**（共旋单元没有独立局部
    ///   转角坐标，与 `addFrame3DCorotational` 同口径）。
    #[wasm_bindgen(js_name = addShell4Corotational)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_shell4_corotational(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        thickness: f64,
        density: f64,
        pressure: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::shell4_corotational::Shell4Corotational;
        let n: [u32; 4] = nodes.try_into().map_err(|_| {
            wasm_bindgen::JsError::new("[INVALID_MODEL] addShell4Corotational 需要 4 个节点")
        })?;
        let mut el = Shell4Corotational::new(id, n, e, nu, thickness).with_density(density);
        if let Some(q) = pressure {
            el = el.with_pressure(q);
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加**六面体实体单元 `hex8`**（8 节点三线性，2×2×2 Gauss 完全积分）。
    ///
    /// ## 结点顺序（右手系，与内核 `Hex8` 一致）
    ///
    /// * **底面**：结点 `1-2-3-4` 依次围成四边形，**自底面外法向看逆时针**；
    /// * **顶面**：结点 `5-6-7-8` 与底面**同名结点沿厚度方向一一对应**
    ///   （`5` 在 `1` 的正上方、`6` 在 `2` 的正上方，依此类推）；
    /// * 底面结点编号在前、顶面在后。顺序反了会导致负 Jacobian，装配/应力恢复
    ///   显式报 `DEGENERATE_ELEMENT`（不静默得到负体积）。
    ///
    /// ## P5.1 能力边界（只交付**线性静力 + 模态**）
    ///
    /// | 能力 | hex8 | 说明 |
    /// |---|---|---|
    /// | 线性静力 `solveStatic` | ✅ | 3 自由度/结点（u,v,w） |
    /// | 模态 `solveModal` | ✅ | 需要 `density > 0`；集中质量 `ρV/8`/结点 |
    /// | 自重 | ✅ | 需要 `density > 0`，`solveStaticWithGravity` |
    /// | 应力恢复 | ✅ | `solidStresses(disp)`：2×2×2 Gauss + 单元重心 |
    /// | 面压力 / 温度 / 初始应变 | ❌ | 无对应入口（P5.2） |
    /// | 几何非线性 | ❌ | 本单元是**线性**单元；几何非线性用 `hex8_tl`（P5.2） |
    /// | 材料非线性 | ❌ | 材料非线性用 `hex8_j2`（P5.2b，`addHex8J2`） |
    /// | 非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 实体-框架共结点 = **铰接**
    ///
    /// 实体结点本身**没有转动自由度**（`comps = [0,1,2]`）。在 `ndf = 6` 的混合
    /// 模型里，未被任何框架/壳连接的实体结点，其转动分量 `[3,4,5]` 由内核按
    /// P4.1 规则**隐式固定**并列入 `autoConstrained`；一旦该结点同时连接框架，
    /// 框架提供转动刚度，内核不自动约束它 —— 这表示实体与框架在结点处**铰接**
    /// （实体不传递弯矩）。**刚接**需要刚性连接/MPC，归 P5.2，不能用共结点近似。
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 8 个结点号（顺序见上）；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量（与 `addShell4` 同语义：
    ///   只影响自重与集中质量，不影响刚度）。
    #[wasm_bindgen(js_name = addHex8)]
    pub fn add_hex8(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addHex8 需要 8 个节点"))?;
        self.inner
            .add_element(Box::new(Hex8::new(id, n, e, nu).with_density(density)))
            .map_err(to_js_error)
    }

    /// 添加**四面体实体单元 `tet4`**（4 节点常应变，1 点积分，重心即积分点）。
    ///
    /// ## 结点顺序（右手系，与内核 `Tet4` 一致）
    ///
    /// * **基面**：结点 `1-2-3` 自顶点 `4` 看**逆时针**（基面外法向背离顶点 4）；
    /// * **顶点**：结点 `4` 与基面 `1-2-3` 构成右手四面体（体积为正）。
    ///
    /// ## P5.1 能力边界（只交付**线性静力 + 模态**）
    ///
    /// | 能力 | tet4 | 说明 |
    /// |---|---|---|
    /// | 线性静力 `solveStatic` | ✅ | 3 自由度/结点（u,v,w） |
    /// | 模态 `solveModal` | ✅ | 需要 `density > 0`；集中质量 `ρV/4`/结点 |
    /// | 自重 | ✅ | 需要 `density > 0` |
    /// | 应力恢复 | ✅ | `solidStresses(disp)`：常应变 1 点（重心）+ 单元重心 |
    /// | 面压力 / 温度 / 初始应变 | ❌ | 无对应入口（P5.2） |
    /// | 几何 / 材料非线性 | ❌ | 几何非线性用 `hex8_tl`（P5.2）；材料非线性用 `hex8_j2`（P5.2b） |
    /// | 非线性静力 / 弧长 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 实体-框架共结点 = **铰接**（同 `addHex8`）
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 4 个结点号（顺序见上）；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量。
    #[wasm_bindgen(js_name = addTet4)]
    pub fn add_tet4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addTet4 需要 4 个节点"))?;
        self.inner
            .add_element(Box::new(Tet4::new(id, n, e, nu).with_density(density)))
            .map_err(to_js_error)
    }

    /// 添加**几何非线性六面体实体单元 `hex8_tl`**（8 节点，总 Lagrangian /
    /// Green–Lagrange 应变，线性弹性材料）。
    ///
    /// ## 结点顺序（与内核 `Hex8` / `Hex8TL` 完全一致）
    ///
    /// 同 [`Self::add_hex8`]：底面 `1-2-3-4` 自底面外法向看逆时针，顶面
    /// `5-6-7-8` 与底面同名结点一一对应。
    ///
    /// ## 能力边界（P5.2）
    ///
    /// | 能力 | hex8_tl | 说明 |
    /// |---|---|---|
    /// | 非线性静力 `solveNonlinear` | ✅ | 大位移 / 大转动 / 有限应变；Newton + 载荷增量 |
    /// | 弧长法 `solveArcLength` | ✅ | 越过极限点跟踪完整路径 |
    /// | 线性静力 `solveStatic` | ✅ | 零构形切线 = 线性 `hex8`（小变形极限） |
    /// | 面压力 `setHex8FacePressure` | ✅ | 6 个面，按**初始构形**面积（死荷载） |
    /// | 自重 / 集中质量 | ✅ | 按初始体积 `ρV₀`（`density > 0`） |
    /// | 温度 / 材料非线性 | ❌ | 温度用 `hex8`；材料非线性用 `hex8_j2`（P5.2b） |
    /// | 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` |
    ///
    /// ## 为什么必须用 `hex8_tl` 而不是线性 `hex8`
    ///
    /// 线性 `hex8` 用**小应变张量**：刚体转动会虚假产生应变与应力，大位移下
    /// 结果无意义。`hex8_tl` 用 **Green–Lagrange 应变**（客观），刚体转动零内力，
    /// 且切线包含**几何刚度**（`∫GᵀSG`），能捕捉大变形下的软化/硬化。
    ///
    /// * `id` —— 单元编号；
    /// * `nodes` —— 8 个结点号；
    /// * `e` / `nu` —— 弹性模量（Pa）与泊松比；
    /// * `density` —— 质量密度（kg/m³），`0` = 无质量（只影响自重/集中质量）。
    #[wasm_bindgen(js_name = addHex8TL)]
    pub fn add_hex8_tl(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        density: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addHex8TL 需要 8 个节点"))?;
        self.inner
            .add_element(Box::new(Hex8TL::new(id, n, e, nu).with_density(density)))
            .map_err(to_js_error)
    }

    /// 添加**J2 弹塑性六面体 `hex8_j2`**（8 节点，2×2×2 Gauss，小应变材料非线性；
    /// P5.2b）。
    ///
    /// ## 结点顺序（与 `hex8` / `hex8_tl` 完全一致）
    ///
    /// 同 [`Self::add_hex8`]：底面 `1-2-3-4` 自底面外法向看逆时针，顶面
    /// `5-6-7-8` 与底面同名结点一一对应。
    ///
    /// ## 能力边界（P5.2b）
    ///
    /// | 能力 | hex8_j2 | 说明 |
    /// |---|---|---|
    /// | 非线性静力 `solveNonlinear` | ✅ | Newton + 载荷增量；每步 commit/rollback 塑性状态 |
    /// | 增量非线性 `solveNonlinearIncremental` | ✅ | 循环加载必须用它（见 [`Self::solve_nonlinear_incremental`]） |
    /// | 弧长法 `solveArcLength` | ✅ | 越过极限点跟踪完整路径 |
    /// | 应力恢复 `solidStresses` | ✅ | 已提交塑性状态的 σ[6] + von Mises + `equivalentPlasticStrain` |
    /// | 线性静力 / 模态 / 屈曲 / P-Δ / 时程 / 施工阶段 | ❌ | 入口显式 `NOT_IMPLEMENTED` 并点名 `hex8_j2` |
    /// | 与 `hex8_tl` 混用 | ❌ | 几何+材料耦合未实现，显式拒绝 |
    /// | 面压力 / 温度 | ❌ | 无对应入口（需要时用 `hex8` / `hex8_tl` 的线性/几何路径） |
    /// | 自重 / 集中质量 | ✅ | `density > 0` 时按初始体积 `ρV/8`/结点 |
    ///
    /// ## 材料参数（单位）
    ///
    /// * `e` —— 弹性模量 `E`（Pa）；
    /// * `nu` —— 泊松比 `ν`（−1 < ν < 0.5）；
    /// * `fy` —— **初始屈服应力**（Pa，von Mises，> 0）；
    /// * `h` —— **等向硬化模量** `H`（Pa，省略 = 0 = 理想塑性；硬化比 = `H/E`）；
    /// * `density` —— 质量密度（kg/m³，省略 = 0 = 无质量）。
    ///
    /// 屈服函数：`q ≤ fy + H·εp`（`q` = von Mises 等效应力，`εp` = 等效塑性应变）。
    /// 只支持**各向同性线性硬化**；随动硬化/混合硬化未实现（见
    /// `docs/solid-elements.md` §9）。
    ///
    /// ## 用法
    ///
    /// ```js
    /// m.addHex8J2(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 235e6, 2e9, 7850.0);
    /// const r = m.solveNonlinear(10, 30, 1e-8);
    /// const stresses = m.solidStresses(r.displacements);
    /// // stresses[0].points[0].equivalentPlasticStrain >= 0
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addHex8J2)]
    pub fn add_hex8_j2(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
        fy: f64,
        h: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addHex8J2 需要 8 个节点"))?;
        self.inner
            .add_hex8_j2_with_density(id, n, e, nu, fy, h.unwrap_or(0.0), density.unwrap_or(0.0))
            .map_err(to_js_error)
    }

    /// **恢复所有实体单元（hex8 / tet4 / hex8_j2）的应力**（P5.1 / P5.2b）。
    ///
    /// `disp` 是 [`Self::solve_static`] / [`Self::solve_static_with_gravity`] 等
    /// 线性静力结果的 `displacements`（长度必须 = 模型总自由度数；否则
    /// `DIMENSION_MISMATCH`）。返回 **JS 数组**，顺序 = 单元添加顺序，只含
    /// 实体单元；字段为驼峰命名：
    ///
    /// ```js
    /// const r = m.solveStatic();
    /// const list = m.solidStresses(r.displacements);
    /// // list[i] = {
    /// //   element: 1,                 // 单元编号
    /// //   kind: "hex8",               // "hex8" | "tet4" | "hex8_j2"
    /// //   points: [                   // 积分点
    /// //     { xi, eta, zeta,          // 参数坐标（hex8 系 ∈ [-1,1]；
    /// //       sigma: [σxx,σyy,σzz,τxy,τyz,τzx], // Pa，拉为正
    /// //       vonMises,               // Pa
    /// //       equivalentPlasticStrain, // εp（无量纲）；线弹性单元为 null
    /// //       plastic },              // εp > 0；线弹性单元 false
    /// //     ...
    /// //   ],
    /// //   centroid: { xi:0, eta:0, zeta:0, sigma, vonMises, equivalentPlasticStrain, plastic },
    /// // };
    /// ```
    ///
    /// ## 积分点
    ///
    /// * `hex8`：`points.length === 8`，`2×2×2` Gauss（**与刚度积分同一套点与
    ///   顺序**），非均匀应力下逐点不同；
    /// * `tet4`：`points.length === 1`，常应变，参数坐标取体积重心
    ///   `(1/4, 1/4, 1/4)`；
    /// * `hex8_j2`：`points.length === 8`（同一套 2×2×2 Gauss），但 σ 来自
    ///   **已提交塑性状态**的返回映射（不是弹性预测 `D·ε`），并带
    ///   `equivalentPlasticStrain` / `plastic`。`disp` 必须是
    ///   `solveNonlinear` / `solveNonlinearIncremental` / `solveArcLength` 的
    ///   **收敛位移**（塑性应力路径相关，传别的位移是从已提交状态出发的增量预测）。
    ///
    /// `centroid` 是**另在参数原点 `(0,0,0)` 计算**的代表应力点；tet4 因常应变
    /// 与积分点值相同。
    ///
    /// ## 分量与符号
    ///
    /// `sigma = [σxx, σyy, σzz, τxy, τyz, τzx]`，与材料矩阵的工程应变顺序
    /// `[εx, εy, εz, γxy, γyz, γzx]` 一一对应；**拉为正**，单位 Pa（与 `e` 相同）。
    /// von Mises：`√[½((σx−σy)²+(σy−σz)²+(σz−σx)²)+3(τxy²+τyz²+τzx²)]`。
    ///
    /// 退化 Jacobian（零/负体积、结点顺序写反）→ `DEGENERATE_ELEMENT`，点名单元；
    /// 不静默返回 0 应力。
    #[wasm_bindgen(js_name = solidStresses)]
    pub fn solid_stresses(&self, disp: &[f64]) -> Result<js_sys::Array, wasm_bindgen::JsError> {
        let stresses = self.inner.solid_stresses(disp).map_err(to_js_error)?;
        let out = js_sys::Array::new();
        for es in &stresses {
            let obj = js_sys::Object::new();
            js_set(&obj, "element", &JsValue::from_f64(es.element as f64))?;
            js_set(&obj, "kind", &JsValue::from_str(es.kind.as_str()))?;
            let points = js_sys::Array::new();
            for p in &es.points {
                points.push(&solid_stress_point_to_js(p)?);
            }
            js_set(&obj, "points", points.as_ref())?;
            js_set(&obj, "centroid", &solid_stress_point_to_js(&es.centroid)?)?;
            out.push(&obj);
        }
        Ok(out)
    }

    /// 添加**空间框架单元**（2 节点，每节点 6 自由度）。
    ///
    /// 局部 x 轴沿杆轴，局部 y 轴取全局 x–y 平面内与杆轴垂直的方向。
    ///
    /// ## 端部释放（每端 6 个独立开关，共 12 个）
    ///
    /// * `hinge1` / `hinge2` —— **旧语义**：`true` = 该端球铰（释放 `ry + rz`，
    ///   轴力/剪力/扭矩仍传递）。行为与旧版完全一致；
    /// * `release_i` / `release_j` —— **可选**的每端位掩码（`u32`），
    ///   bit 0..5 对应局部自由度 `ux, uy, uz, rx, ry, rz`：
    ///
    ///   ```text
    ///     bit 0 = ux（轴力 N）        bit 1 = uy（局部 y 向剪力 V_y）
    ///     bit 2 = uz（局部 z 向剪力 V_z）  bit 3 = rx（扭矩 T）
    ///     bit 4 = ry（绕 y 弯矩 M_y）      bit 5 = rz（绕 z 弯矩 M_z）
    ///   ```
    ///
    ///   例：`0x30` = 球铰（`ry+rz`）、`0x39` = 销轴（`ux+rx+ry+rz`）、
    ///   `0x10` = 只释放绕 y 弯矩。与 `hinge1/hinge2` **同时给出时取并集**。
    ///   省略（`undefined`）时行为与旧版逐位一致。
    ///
    /// **机构限制**（内核显式报 `INVALID_MODEL`，不静默接受）：
    ///
    /// * 两端同时释放**同一平动分量**（`ux/uy/uz`）或**扭转** `rx` → 构件可
    ///   刚体平移/扭转，是机构（请只释放一端，或改用桁架单元/拆节点）；
    /// * 两端同时释放**弯曲**（`ry/rz`）允许（标准两端铰接）；
    /// * 非法位（≥ bit 6）→ `INVALID_MODEL`。
    ///
    /// 释放端的**实际端位移/转角**（含被凝聚掉的内部 `u_b`）用
    /// `solveStatic().elementEndDisplacements` 读取；`displacements` 上被释放的
    /// 节点自由度恒为 0（铰接节点的节点转角不是物理量）。
    ///
    /// 添加后也可用 [`Self::set_frame3d_releases`]（JS `setFrame3DReleases`）
    /// 修改释放。
    ///
    /// **默认 Timoshenko（含剪切变形）**：剪切面积 `A_s = κ·A`（矩形截面
    /// `κ = 5/6`，见 `fem_core::element::frame3d::SHEAR_FACTOR_RECT`），
    /// 剪切模量 `G = E/(2(1+ν))`；**扭转刚度 `GJ` 也用同一个 `G`**。
    ///
    /// * `udl_y` / `udl_z` —— 局部 y / z 方向**均布**荷载（力/长度）。这里只收均布；
    ///   需要三角形/梯形（线性变化）分布荷载时，添加单元后调用
    ///   [`Self::set_frame_load`]`(id, "y"|"z", q1, q2)`。
    /// * `density` —— 材料密度（kg/m³，可选；>0 时参与自重与质量）
    /// * `nu` —— 泊松比。`None` → **0.3**。⚠️ 0.3 只是**本 wasm 绑定层**的缺省，
    ///   内核 `Frame3D::new` 要求调用方必填 ν（不再写死 0.3）。
    /// * `as_y` / `as_z` —— 局部 y / z 向剪切面积。`None` → `κ·A`。
    ///   `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    ///   传 JS `Number.POSITIVE_INFINITY`（Rust `f64::INFINITY`）即该方向退化为
    ///   Euler–Bernoulli，可作为与经典梁理论对拍的开关。
    /// * `iyz` —— **惯性积** `Iyz = +∫_A y·z dA`（局部截面坐标，单位 m⁴）。
    ///   `None` / `0` → 主惯性轴（两向弯曲解耦，与旧版**逐位一致**）。
    ///   非零时弯曲刚度取 `E·[[Iy, Iyz],[Iyz, Iz]]`（Timoshenko `φ` 按精确解形式处理），
    ///   `Iyz` 让两个弯曲平面耦合：单独施加 `M_y` 会产生 `κ_z`。
    ///   ⚠️ **符号**：`+∫y·z dA`。截面绕杆轴转 β 时按
    ///   `Iyz = s·c·(I_y0 − I_z0)`（`y = y0c + z0s`、`z = −y0s + z0c`）换算；
    ///   喂错符号会得到**镜像的耦合方向**（结果看起来正常，但耦合反了）。
    ///   要求 `Iy·Iz > Iyz²`，否则 `INVALID_MODEL`。
    /// * `oi_x/oi_y/oi_z` —— 构件 **i 端端面相对节点的刚臂偏移（全局坐标，m）**；
    ///   `oj_*` 同理为 j 端。全部省略（或全 0）即无偏移，与旧版**逐位一致**。
    ///   语义与限制见内核 `frame3d` 模块文档"端部刚域偏移"：
    ///   * `K_node = Aᵀ·K_member·A`，`A₆ = [[I, −skew(r)],[0, I]]`（`u_m = u_n + θ×r`）；
    ///   * `elementForces` 报的是**构件端面**的力（`M_member = M_node − r×F`），
    ///     刚臂内部不输出内力；
    ///   * 节点侧关系为 `M_node = M_member + r × F_member`（偏心会带来附加节点弯矩）；
    ///   * 端部释放作用在**构件端面**（凝聚先于刚臂）；
    ///   * 自重/`udl` 经同一 `Aᵀ` 变换到节点（会得到附加节点弯矩）；
    ///   * **偏移不缩短构件**：构件弹性长度仍是节点间距。要建真实缩短的构件，
    ///     请在偏移点建节点（此时偏移为 0，模型完全精确）。
    ///
    /// ## 温度梯度用的截面高度 `h`（不在本方法参数里）
    ///
    /// [`Self::set_element_temperature`] 的温度梯度按 `κ0 = α·ΔT_g/h` 换算成曲率，
    /// 需要**沿局部 z 的截面高度** `h`。本方法没有 `h` 参数，所以：
    ///
    /// * 未显式给出 → 内核按**矩形等效** `h = sqrt(12·Iy/A)` 反算
    ///   （矩形截面**精确**；H 型钢 / 箱形 / 圆管等**偏**，温度弯矩按比例错）；
    /// * 非矩形截面请在添加单元后调用
    ///   [`Self::set_frame_section_depth`]（JS `setFrameSectionDepth`）给出
    ///   **真实外轮廓高度**；
    /// * **不要**改用缩放 `ΔTg` 来补偿错误的 `h`（那是本入口缺失时的补丁，
    ///   数学等价但不是物理输入）。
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
        hinge1: bool,
        hinge2: bool,
        udl_y: Option<f64>,
        udl_z: Option<f64>,
        density: Option<f64>,
        nu: Option<f64>,
        as_y: Option<f64>,
        as_z: Option<f64>,
        iyz: Option<f64>,
        oi_x: Option<f64>,
        oi_y: Option<f64>,
        oi_z: Option<f64>,
        oj_x: Option<f64>,
        oj_y: Option<f64>,
        oj_z: Option<f64>,
        release_i: Option<u32>,
        release_j: Option<u32>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::frame3d::{Releases3D, SHEAR_FACTOR_RECT};
        // 0.3 仅是 wasm 层的兼容缺省；内核不假定 ν
        let nu = nu.unwrap_or(0.3);
        // 释放：`hinge1/hinge2` 是旧语义（球铰 = ry+rz）；`release_i/release_j`
        // 是每端 6 位的**独立开关**位掩码（bit 0..5 = ux,uy,uz,rx,ry,rz）。
        // 两者同时给出时取**并集**（不静默忽略 hinge），非法位显式报错。
        let mut r1 = if hinge1 {
            Releases3D::hinge()
        } else {
            Releases3D::fixed()
        };
        let mut r2 = if hinge2 {
            Releases3D::hinge()
        } else {
            Releases3D::fixed()
        };
        if let Some(bits) = release_i {
            r1 = r1.union(Releases3D::from_bits(bits).map_err(to_js_error)?);
        }
        if let Some(bits) = release_j {
            r2 = r2.union(Releases3D::from_bits(bits).map_err(to_js_error)?);
        }
        let mut el = Frame3D::new(id, [n1, n2], e, nu, a, iy, iz, j).with_releases(r1, r2);
        // 只在显式给出剪切面积时覆盖，缺省方向仍用 κ·A（矩形截面）
        if as_y.is_some() || as_z.is_some() {
            el = el.with_shear_areas(
                as_y.unwrap_or(SHEAR_FACTOR_RECT * a),
                as_z.unwrap_or(SHEAR_FACTOR_RECT * a),
            );
        }
        if let Some(w) = udl_y {
            el = el.with_udl(w, udl_z.unwrap_or(0.0));
        } else if let Some(w) = udl_z {
            el = el.with_udl(0.0, w);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 惯性积 Iyz（尾部可选参数，缺省 0 ⇒ 与旧版逐位一致）
        if let Some(v) = iyz {
            el = el.with_iyz(v);
        }
        // 端部刚域偏移（全局坐标，全部省略即零偏移 ⇒ 与旧版逐位一致）
        if oi_x.is_some()
            || oi_y.is_some()
            || oi_z.is_some()
            || oj_x.is_some()
            || oj_y.is_some()
            || oj_z.is_some()
        {
            el = el.with_offsets(
                [
                    oi_x.unwrap_or(0.0),
                    oi_y.unwrap_or(0.0),
                    oi_z.unwrap_or(0.0),
                ],
                [
                    oj_x.unwrap_or(0.0),
                    oj_y.unwrap_or(0.0),
                    oj_z.unwrap_or(0.0),
                ],
            );
        }
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// **修改已添加**的 `addFrame3D` 单元的两端端部释放（每端 6 位独立开关）。
    ///
    /// 位掩码（**两端各一个 u32**，bit 0..5 对应局部自由度）：
    ///
    /// ```text
    ///   bit 0 = ux（轴力 N）      bit 1 = uy（局部 y 向剪力 V_y）
    ///   bit 2 = uz（局部 z 向剪力 V_z）  bit 3 = rx（扭矩 T）
    ///   bit 4 = ry（绕 y 弯矩 M_y）      bit 5 = rz（绕 z 弯矩 M_z）
    /// ```
    ///
    /// 例：只释放 j 端绕 z 弯矩 → `setFrame3DReleases(id, 0, 0b100000)`；
    /// 旧"球铰"等价于 `0b110000`（ry+rz）。
    ///
    /// ## 机构限制（与内核一致，失败不改变原状态）
    ///
    /// * 两端同时释放**同一平动分量**（`ux/uy/uz`）或**扭转** `rx` → `INVALID_MODEL`
    ///   （刚体平移/扭转，机构）；两端同时释放弯曲（`ry/rz`）允许；
    /// * 非法位（≥ bit 6）→ `INVALID_MODEL`（不静默截断）；
    /// * 单元不是 `frame3d` → `NOT_IMPLEMENTED`。
    ///
    /// 已有算例中把 j 端由固接改为铰接：`setFrame3DReleases(id, 0, 0b110000)`。
    #[wasm_bindgen(js_name = setFrame3DReleases)]
    pub fn set_frame3d_releases(
        &mut self,
        id: u32,
        release_i: u32,
        release_j: u32,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setFrame3DReleases: 未知单元 {id}"
                ))
            })?;
        el.set_release_bits(release_i, release_j)
            .map_err(to_js_error)
    }

    /// 添加**集中塑性铰空间框架单元**（弹性 Timoshenko 梁柱 + 两端双线性塑性铰）。
    ///
    /// 抗震 Pushover / 强柱弱梁塑性铰机制的最小模型：**材料非线性、小位移**。
    /// 弹性部分与 [`Self::add_frame3d`] **逐位一致**（Timoshenko，`G = E/(2(1+ν))`，
    /// 剪切面积 `κ·A`）；塑性铰只在 `|M| > My` 后才起作用。
    ///
    /// ## 参数
    ///
    /// * `e / a / iy / iz / j / nu` —— 与 `addFrame3D` 同义；
    /// * `my_i / mz_i / my_j / mz_j` —— i / j 端绕局部 y / z 的**截面塑性弯矩**
    ///   `My = W·fy`（单位 `N·m`；`W` 为塑性截面模量）。`≤ 0` 表示该端该轴不屈服。
    ///   柱（局部 x 沿柱轴）的平面内弯曲通常用 `mz`，梁（局部 x 沿梁轴）用 `my`；
    ///   请按单元的局部坐标轴给，不确定时两轴都给同一容量；
    /// * `alpha` —— **硬化比**（屈服后刚度 `= α·K_e`，`K_e` 为有效弹性转动刚度）。
    ///   传 `0`（或负）取**默认 0.02**。`0.02 ~ 0.05` 是工程常用范围。
    ///
    /// ## 用法与能力边界
    ///
    /// * **必须**用 [`Self::solve_nonlinear`] 做非线性分析；`solveStatic` 里它退化为
    ///   纯弹性（不屈服时与 `addFrame3D` **逐位一致**，可用来验证建模）。
    /// * 骨架：`|M| ≤ My` 时铰刚性（`θ_p = 0`）；屈服后 `M = s·My + H·θ_p`
    ///   （**线性随动硬化**，`H = α·K_e`）。状态量每端每轴
    ///   `{ θ_p（塑性转角）, β = H·θ_p（背应力）, W_p（累计耗散能）, max|M| }`；
    ///   弹性区间的上下屈服面为 `β ± My`。
    /// * 一致切线由**静力凝聚**给出：`K_t = K − K·B·(BᵀK B + H)⁻¹·BᵀK`，
    ///   Newton 收敛为超线性（实测阶数 ≈ 1.9）。
    /// * **显式不支持**（不静默忽略）：
    ///   - `Iyz ≠ 0`、端部刚域偏移 —— 本绑定不暴露参数；内核会报 `NOT_IMPLEMENTED`；
    ///   - 端部释放与塑性铰**互斥**（释放端弯矩恒为零，铰不可能屈服）——内核报
    ///     `INVALID_MODEL`；铰接处请拆节点；
    ///   - 双轴相关屈服面 —— 4 个铰按**单轴独立**屈服（`|M| ≤ My`），双向弯矩同时
    ///     接近屈服时会高估承载力；
    ///   - 分布荷载 / 自重 / 质量 —— 本单元返回零，请用等效节点力或其它单元承担；
    ///   - 共旋 / 大位移 / P-Δ —— 本单元是**小位移**材料非线性；几何非线性请用
    ///     [`Self::add_frame3d_corotational`]（但目前没有塑性铰）。
    /// * **往复/循环加载（滞回）**：支持！卸载沿弹性刚度回弹、反向在
    ///   `β − My` 处提前屈服（**包辛格效应**），等幅循环给出稳定滞回环
    ///   （环面积 = `4·My·θ_p,max`）。请用
    ///   [`Self::solve_nonlinear_incremental`] 从上一构形**暖启动**逐点驱动；
    ///   **不要**反复调用从零位移开始的 `solveNonlinear`（会得到错误的滞回环）。
    ///   **没有**捏拢（pinching）、强度/刚度退化、低周疲劳断裂。
    /// * 动力时程 `solveTransient` 不能直接用于塑性单元：该路径是**线性**的
    ///   （`K` 只装配一次）且本单元质量为零；抗震滞回请用位移控制的增量
    ///   静力分析。
    /// * **不适合**：局部屈曲、节点核心区/剪切破坏。
    ///
    /// ## 输出
    ///
    /// `solveNonlinear().elementForces` 给出与 `addFrame3D` 同口径的 **12 元组**
    /// 局部端力；塑性铰位置用 `|M| / My` 判断（各端 `mz_i/my_i/mz_j/my_j`）。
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
    ) -> Result<(), wasm_bindgen::JsError> {
        // alpha = 0（或负）→ 默认 0.02；内核里 alpha=0 表示理想弹塑（残余 1e-6），
        // 但 wasm API 按任务书约定把 0 解释为"未给出"，取常用默认值。
        let alpha = if alpha > 0.0 { alpha } else { 0.02 };
        let el = Frame3DPlastic::new(id, [n1, n2], e, nu, a, iy, iz, j)
            .with_hinges(my_i, mz_i, my_j, mz_j)
            .with_hardening(alpha);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 施加位移约束。
    #[wasm_bindgen(js_name = fixNode)]
    pub fn fix_node(&mut self, node: u32, comps: &[u32]) -> Result<(), wasm_bindgen::JsError> {
        let comps: Vec<usize> = comps.iter().map(|&c| c as usize).collect();
        self.inner.fix(node, &comps).map_err(to_js_error)
    }

    /// 施加**非零指定位移**（沉降 / 强制位移 / 给定位形）。
    ///
    /// 与 `fixNode` 的区别只是"约束值非零"。在 `solveNonlinear` 里，指定位移
    /// 与荷载走**同一条 λ 路径**：第 k 个载荷步取 `λ_k·value`，λ=0 时模型未变形。
    /// 线性入口 `solveStatic` 也支持（一次性施加到 `value`）。
    #[wasm_bindgen(js_name = prescribeNode)]
    pub fn prescribe_node(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .prescribe(node, comp as usize, value)
            .map_err(to_js_error)
    }

    /// 设置结点的**局部坐标轴**（3×3，行优先 9 个数）。
    ///
    /// `axes = [x'x, x'y, x'z,  y'x, y'y, y'z,  z'x, z'y, z'z]`：三行分别是
    /// 局部 `x / y / z` 轴在**全局**坐标系中的方向（单位、两两正交、右手系，
    /// 容差 `1e-9`）。
    ///
    /// 设置后该结点的 `fixNode` / `prescribeNode` 的**分量按局部系**解释，
    /// 例如"45° 斜面的滚动支座"（约束局部 `x'` 即斜面法向）：
    ///
    /// ```js
    /// const c = Math.SQRT1_2;
    /// m.setNodeAxes(2, [c, c, 0,  -c, c, 0,  0, 0, 1]);
    /// m.fixNode(2, [0]);          // u·x' = 0：沿 45° 斜面的滚动支座
    /// m.addLoad(2, 1, -P);        // 结点荷载仍按**全局**分量
    /// const r = m.solveStatic();  // 位移/反力仍按**全局**分量输出
    /// ```
    ///
    /// # 错误
    ///
    /// * 长度 ≠ 9 → `[INVALID_MODEL]`；
    /// * 非单位 / 非正交 / 左手系 / 非有限值 → `[INVALID_MODEL]`（消息含结点号与原因）；
    /// * 未知结点 → `[UNKNOWN_NODE]`；
    /// * 模型 `ndf ∉ {2, 3, 6}` → `[INVALID_MODEL]`。
    ///
    /// # 能力边界（fail-closed）
    ///
    /// **只支持线性静力**（`solveStatic` / `solveStaticWithGravity`）。模态
    /// `solveModal`、屈曲 `solveBuckling`、瞬态 `solveTransient`、非线性
    /// `solveNonlinear`、弧长、施工阶段、P-Δ、影响线/移动荷载在检测到任一结点
    /// 有局部轴时显式抛 `[NOT_IMPLEMENTED]`，绝不静默按全局轴算错。
    #[wasm_bindgen(js_name = setNodeAxes)]
    pub fn set_node_axes(&mut self, node: u32, axes: &[f64]) -> Result<(), wasm_bindgen::JsError> {
        if axes.len() != 9 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setNodeAxes 需要 9 个数（3×3 行优先：局部 x / y / z 轴在全局中的方向），\
                 实际传入 {} 个",
                axes.len()
            )));
        }
        let m = [
            [axes[0], axes[1], axes[2]],
            [axes[3], axes[4], axes[5]],
            [axes[6], axes[7], axes[8]],
        ];
        self.inner.set_node_axes(node, m).map_err(to_js_error)
    }

    /// 清除结点的**局部坐标轴**（恢复全局坐标轴）。幂等；未知结点抛
    /// `[UNKNOWN_NODE]`。
    #[wasm_bindgen(js_name = clearNodeAxes)]
    pub fn clear_node_axes(&mut self, node: u32) -> Result<(), wasm_bindgen::JsError> {
        self.inner.clear_node_axes(node).map_err(to_js_error)
    }

    /// 添加**共旋 3D 梁柱单元**（几何非线性：大位移 / 大转动、小应变）。
    ///
    /// ## 参数
    ///
    /// 参数表与 [`Self::add_frame3d`] **逐位一致**（尾部可选参数向后兼容），
    /// 便于 bio 侧两套单元共用同一个单元定义对象：
    /// `(id, n1, n2, e, a, iy, iz, j, hinge1, hinge2, udl_y, udl_z, density, nu,
    ///   as_y, as_z, iyz, oi_x, oi_y, oi_z, oj_x, oj_y, oj_z)`。
    /// 尾部新增的 `iyz` 与 6 个偏移参数在共旋单元上**一律显式报 `NOT_IMPLEMENTED`**
    /// （非零时），绝不静默忽略。
    ///
    /// ## 与线性 `addFrame3D` 的**能力差异**（不支持的一律显式报错，不静默忽略）
    ///
    /// | 参数 | 共旋单元 | 原因 / bio 侧改法 |
    /// |------|----------|-------------------|
    /// | `nu` | ✅ 支持 | 只进扭转刚度 `G = E/(2(1+ν))`；`None` → 0.3（wasm 层缺省）|
    /// | `hinge1/hinge2` | ❌ 报 `NOT_IMPLEMENTED` | 共旋局部刚度没有做静力凝聚；铰接处**拆节点**建模 |
    /// | `udl_y/udl_z` | ❌ 报 `NOT_IMPLEMENTED` | 随动/死荷载的分布力在共旋构形下要单独定义；改用 `addLoad` 施加等效节点力（端弯矩也要加）|
    /// | `density` | ❌ 报 `NOT_IMPLEMENTED` | 非线性求解目前没有重力项；自重改用 `addLoad` 等效节点力 |
    /// | `as_y/as_z` | ⚠️ 只接受 `Infinity`/省略 | 共旋单元局部刚度是 **Euler–Bernoulli**（无剪切变形）；传有限值会报错 |
    /// | `iyz` | ❌ 报 `NOT_IMPLEMENTED` | 共旋应变能的弯曲项是**对角**的 `EIy/EIz`（见 `frame3d_corotational` 模块文档）；要耦合弯曲请用线性 `addFrame3D`，或先按主轴建单元 |
    /// | `oi_*` / `oj_*` | ❌ 报 `NOT_IMPLEMENTED` | 共旋应变能按两节点连线定义构件几何，刚臂会改变运动学；请在偏移点建节点 + `addLink` 刚性连接 |
    ///
    /// ## 数值约定
    ///
    /// * 每节点 6 自由度 `[u, v, w, θx, θy, θz]`，**转动自由度是旋转向量**（弧度，
    ///   不是小角度近似的线性化量）；大转动下 `θ` 可达 O(1)。
    /// * 单元内力/切线由**应变能数值微分**给出（见
    ///   `fem_core::element::frame3d_corotational` 的模块文档），客观性由
    ///   `solveNonlinear` 的刚体旋转验收保证。
    /// ## 与其它入口的关系
    ///
    /// * `solveNonlinear` —— **唯一**正确的用法（当前构形上迭代）；
    /// * `solveStatic` / `solveStaticWithGravity` —— 会在**零构形**取一次切线，
    ///   等价于一根线性 Euler–Bernoulli 梁；小位移下可用，大位移下结果无意义；
    /// * `solveModal` —— 共旋单元没有集中质量（`lumped_mass` 为 0），质量矩阵会奇异；
    /// * `solveBuckling` —— 共旋单元未实现 `geometric_stiffness`，会显式报
    ///   `NOT_IMPLEMENTED`（几何刚度已经在单元切线里，用 `solveNonlinear` 做
    ///   增量加载即可看到失稳）；
    /// * `solveTransient` —— 无质量，不支持。
    ///
    /// ## 重复求解的状态语义
    ///
    /// 共旋单元是**无状态**的（应变能只由当前位移决定），同一个模型对象连续调用
    /// `solveNonlinear` 互不影响。若模型里混入了有状态单元（如塑性单元），后一次
    /// 求解会**接着**上一次的已提交状态继续（与 native 内核一致）。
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
        hinge1: bool,
        hinge2: bool,
        udl_y: Option<f64>,
        udl_z: Option<f64>,
        density: Option<f64>,
        nu: Option<f64>,
        as_y: Option<f64>,
        as_z: Option<f64>,
        iyz: Option<f64>,
        oi_x: Option<f64>,
        oi_y: Option<f64>,
        oi_z: Option<f64>,
        oj_x: Option<f64>,
        oj_y: Option<f64>,
        oj_z: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::frame3d_corotational::Frame3DCorotational;
        if hinge1 || hinge2 {
            return Err(unsupported(
                "共旋单元不支持端部释放（hinge1/hinge2）",
                "铰接处请拆成两个节点（各自建模），或用带释放的线性 addFrame3D（仅小位移）",
            ));
        }
        if udl_y.is_some_and(|w| w != 0.0) || udl_z.is_some_and(|w| w != 0.0) {
            return Err(unsupported(
                "共旋单元不支持 udl（局部均布荷载）",
                "请用 addLoad 施加等效节点力（两端剪力 + 端弯矩），见报告里的等效公式",
            ));
        }
        if density.is_some_and(|r| r > 0.0) {
            return Err(unsupported(
                "共旋单元不支持 density（自重 / 集中质量）",
                "非线性求解没有重力项；自重请用 addLoad 施加等效节点力",
            ));
        }
        for (v, name) in [(as_y, "as_y"), (as_z, "as_z")] {
            if let Some(v) = v {
                if v.is_finite() {
                    return Err(unsupported(
                        &format!("共旋单元局部刚度是 Euler–Bernoulli，不支持有限剪切面积 {name}"),
                        "请省略该参数或传 Number.POSITIVE_INFINITY（Euler–Bernoulli 等价）",
                    ));
                }
            }
        }
        if iyz.is_some_and(|v| v != 0.0) {
            return Err(unsupported(
                "共旋单元不支持惯性积 Iyz（局部应变能只有对角弯曲刚度 EIy/EIz）",
                "斜交截面的耦合弯曲只能用线性 addFrame3D（小位移）；                 或先用主轴方向建单元（Iyz = 0）再用 addFrame3DCorotational",
            ));
        }
        for (v, name) in [
            (oi_x, "oi_x"),
            (oi_y, "oi_y"),
            (oi_z, "oi_z"),
            (oj_x, "oj_x"),
            (oj_y, "oj_y"),
            (oj_z, "oj_z"),
        ] {
            if v.is_some_and(|e| e != 0.0) {
                return Err(unsupported(
                    &format!("共旋单元不支持端部刚域偏移 {name}"),
                    "共旋应变能按两节点连线定义构件，刚臂需另行建模：                     在偏移点建节点 + 用 addLink/addTruss 刚性连接，或改用线性 addFrame3D",
                ));
            }
        }
        let nu = nu.unwrap_or(0.3);
        let el = Frame3DCorotational::new(id, [n1, n2], e, nu, a, iy, iz, j);
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加**共旋桁架单元**（几何非线性：大位移、小应变；张力刚化 / 压杆失稳）。
    ///
    /// * 参数：`id, n1, n2, e, a`，末尾可选 `density`。
    /// * 自由度：取 `min(model.ndf, model.dim)` 个**平动**分量（共旋桁架没有
    ///   转角自由度，在 6 自由度模型里也能直接与共旋梁柱混用）。与 `addTruss`
    ///   同一口径：**2D 框架模型（`newWithDim(3, 2)`）里只取 `[0,1]`，不碰 `θz`**；
    ///   `dim` 未声明（`new FemModel(3)`）时按 3D 取 `[0,1,2]`。
    /// * `density` 目前**不支持**（报 `NOT_IMPLEMENTED`）：非线性求解没有重力项，
    ///   自重请用 `addLoad` 加等效节点力。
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
        use fem_core::element::truss_corotational::TrussCorotational;
        if density.is_some_and(|r| r > 0.0) {
            return Err(unsupported(
                "共旋桁架不支持 density（自重 / 集中质量）",
                "非线性求解没有重力项；自重请用 addLoad 施加等效节点力",
            ));
        }
        // 与 addTruss 同口径：平动单元，空间维数取 min(ndf, dim)（≤ 3）。
        let ndim = self.inner.ndf.min(self.inner.dim());
        let el = TrussCorotational::new(id, [n1, n2], e, a, ndim);
        // 早失败：ndf = 0 等非法维数在添加时就报 INVALID_MODEL（与 addTruss 一致）
        el.validate().map_err(to_js_error)?;
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 添加**只受拉索单元**（几何非线性 + 初始应变/预应力）。
    ///
    /// ## 参数
    ///
    /// * `id, n1, n2, e, a` —— 单元号、两节点、弹性模量（Pa）、截面面积（m²）；
    /// * `eps0` —— 可选**均匀初始（无应力）应变**（无量纲）。`eps0 < 0` = 预张
    ///   （无应力长度更短，索被拉紧）；省略 / `0` = 无预应力。等价于添加后再调
    ///   `setElementInitialStrain(id, eps0)`；
    /// * `density` —— 可选材料密度（kg/m³，参与线性路径的自重/集中质量；
    ///   非线性求解没有重力项，自重请用 `addLoad` 加等效节点力）。
    ///
    /// ## 自由度
    ///
    /// 索是**平动**单元：空间维数取 `min(ndf, dim)`（≤ 3）。与 `addTruss` 同一
    /// 口径——**2D 框架模型（`newWithDim(3, 2)`）里只取 `[0,1]`，不碰 `θz`**；
    /// `dim` 未声明（`new FemModel(3)`）时按 3D 取 `[0,1,2]`。
    ///
    /// ## 力学语义（与 `addTruss` 的区别）
    ///
    /// * **只受拉**：`εm = (l−L₀)/L₀ − ε0 > 0` 时 `N = EA·εm`；否则**松弛**，
    ///   `N = 0`、不产生压力；松弛时保留极小的正则刚度避免整体方程奇异；
    /// * **几何非线性**：张紧切线含几何刚度 `(N/l)(I − n⊗n)`（张力刚化），
    ///   大位移下与闭式解对拍（见 `scripts/smoke-prestress.mjs`）；
    /// * **初应变是内力**：松弛时预应力自然消失。因此索的初应变**必须**用
    ///   非线性求解（`solveNonlinear` / `solveNonlinearFrom`）才能真正追踪
    ///   张紧-松弛切换；`solveLinear` 只按 `u = 0` 状态线性化（不追踪松弛）。
    ///
    /// 错误：参数非有限、`e/a` 非正、`ndim` 非法 → `INVALID_MODEL`（不静默）。
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = addCable)]
    pub fn add_cable(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
        eps0: Option<f64>,
        density: Option<f64>,
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::cable::Cable;
        let ndim = self.inner.ndf.min(self.inner.dim());
        let mut el = Cable::new(id, [n1, n2], e, a, ndim);
        if let Some(eps0) = eps0 {
            el = el.with_initial_strain(eps0);
        }
        if let Some(rho) = density {
            el = el.with_density(rho);
        }
        // 早失败：非法 ndim / 非正 E、A / 非有限 eps0 在添加时就报错
        el.validate().map_err(to_js_error)?;
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// **几何非线性静力分析**（Newton–Raphson + 载荷增量 + 自动折半）。
    ///
    /// ## 参数
    ///
    /// * `load_steps` —— 载荷增量步数（`0` → 缺省 10）。荷载 `addLoad` 与指定位
    ///   移 `prescribeNode` 一起按 λ = 1/N, 2/N, …, 1 线性加载；
    /// * `max_iter` —— 每个增量步最大 Newton 迭代次数（`0` → 缺省 50）；
    /// * `tolerance` —— 残差**相对**容差（`0` → 缺省 1e-8），基准是当前载荷水平
    ///   `‖λF‖`。实际生效的门槛是 `max(tolerance·‖λF‖, 机器精度地板)`，
    ///   地板由单元刚度与几何尺度估算（共旋单元约 `ε·EA` 量级），避免为了
    ///   追求不可达的残差而空转。**实际达到的残差**见 `residualHistory`。
    ///
    /// ## 返回
    ///
    /// [`NonlinearResultJs`]：位移、端力（CSR 三件套）、反力、**弹簧力**
    /// （`springForces = k·u`，节点弹簧已纳入 Newton 装配）、每步迭代数与
    /// 残差历史、是否收敛、最终载荷因子，以及**稳定性诊断**
    /// （`negativePivots` / `instabilityDetected` / `snapThroughSuspected` /
    /// `warning`）。
    ///
    /// ⚠️ **bio 侧必须读取 `snapThroughSuspected`**：载荷控制下给定荷载超过
    /// 极限荷载时，求解器默认仍返回 `Ok`（向后兼容），但结果可能落在跳跃后的
    /// 分支。此时 `snapThroughSuspected === true`（且通常带 `warning`），
    /// 静力设计结果应判为不可用。是否需要改成 `Err` 由调用方决定。
    ///
    /// ## 载荷步语义（bio 侧必须知道的约定）
    ///
    /// * 载荷因子 `load_factor` 只会是 1（收敛）或报错 —— 力控制下不会停在中间；
    /// * 荷载**方向**在加载过程中不变（死荷载，非随动）；力矩同理；
    /// * 荷载=0 的工况（纯指定位移，如刚体旋转验收）只需求给定构形下的内力，
    ///   此时 `steps` = 1、`iterations` = 0。
    ///
    /// ## 往复/循环加载
    ///
    /// 本方法每次都从**未变形构形**开始，只适合单调加载。要做循环滞回（先推
    /// 后拉、等幅三角波），请改用 [`Self::solve_nonlinear_incremental`]：
    /// 它从上一收敛构形暖启动，才能保持塑性铰状态的加载历史一致。
    #[wasm_bindgen(js_name = solveNonlinear)]
    pub fn solve_nonlinear(
        &mut self,
        load_steps: u32,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<NonlinearResultJs, wasm_bindgen::JsError> {
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
        let opts = NonlinearOptions {
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            // wasm 只暴露一个容差：关掉能量判据，迭代次数/残差历史只反映残差判据
            energy_tol: 0.0,
            load_steps: if load_steps == 0 {
                10
            } else {
                load_steps as usize
            },
            max_cutbacks: 8,
        };
        let r = solve_static_nonlinear(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        self.last_displacements.clone_from(&r.displacements);
        Ok(nonlinear_to_js(r))
    }

    /// **增量（暖启动）非线性静力分析**：从**上一次** `solveNonlinear` /
    /// `solveNonlinearIncremental` 的收敛构形出发，把当前 `prescribeNode`
    /// 指定位移加载到目标值。
    ///
    /// ## 用途：往复 / 循环加载（滞回）
    ///
    /// `solveNonlinear` 每次都从**未变形构形**（`u = 0`）开始。对塑性铰单元
    /// 这种有状态单元而言，`u = 0` 配上已存储的塑性转角不构成任何物理加载
    /// 路径上的构形，反复调用会在零位移处产生虚假的反向塑性流动，**滞回环
    /// 面积与逐循环峰值力都是错的**。本方法保留上一次的收敛位移作为起点，
    /// 于是每次调用只推进 `上一构形 → 新目标` 这一段：
    ///
    /// ```js
    /// m.addFrame3DPlastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, my, 1e12, 1e12, 0.02);
    /// m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    /// m.prescribeNode(2, 0, 0.0);
    /// let u = [0, 0.3, 0.6, 0.3, 0, -0.3, -0.6, -0.3, 0]; // 三角波
    /// let path = [];
    /// for (const d of u) {
    ///   m.prescribeNode(2, 0, d);
    ///   const r = m.solveNonlinearIncremental(4, 60, 1e-10);
    ///   path.push([d, r.reactions[6]]);   // (位移, 侧向力) → 滞回环
    /// }
    /// ```
    ///
    /// ## 语义
    ///
    /// * 指定位移沿载荷因子 `λ` 从**上一构形值**线性过渡到新目标；
    /// * 外荷载（`addLoad`）仍按 `λ` 从 0 加到 1——纯位移控制的循环加载请
    ///   不要 `addLoad`；
    /// * 若模型在两次调用之间被修改（自由度总数变化），自动退化为从零位移
    ///   开始（等价于 `solveNonlinear`），并仍返回结果；
    /// * 返回结构与 `solveNonlinear` **完全一致**。
    #[wasm_bindgen(js_name = solveNonlinearIncremental)]
    pub fn solve_nonlinear_incremental(
        &mut self,
        load_steps: u32,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<NonlinearResultJs, wasm_bindgen::JsError> {
        use fem_core::nonlinear::{
            solve_static_nonlinear, solve_static_nonlinear_from, NonlinearOptions,
        };
        let opts = NonlinearOptions {
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            energy_tol: 0.0,
            load_steps: if load_steps == 0 {
                10
            } else {
                load_steps as usize
            },
            max_cutbacks: 8,
        };
        let n = self.inner.n_dofs();
        let r = if self.last_displacements.len() == n {
            // 取出后无论求解成功与否都放回（错误时也保留上一收敛构形，便于重试）
            let u0 = std::mem::take(&mut self.last_displacements);
            let res = solve_static_nonlinear_from(&self.inner, &self.loads, &u0, &opts);
            self.last_displacements = u0;
            res.map_err(to_js_error)?
        } else {
            solve_static_nonlinear(&self.inner, &self.loads, &opts).map_err(to_js_error)?
        };
        self.last_displacements.clone_from(&r.displacements);
        Ok(nonlinear_to_js(r))
    }

    /// **弧长法静力分析**（Crisfield 球面弧长）：跟踪越过极限点的**完整**平衡路径。
    ///
    /// ## 与 `solveNonlinear` 的本质区别
    ///
    /// * `solveNonlinear`：**载荷控制**——载荷因子 λ 是给定的，必须走到 1；给定荷载
    ///   超过极限荷载时主路径上无解，Newton 可能静默跳到"跳跃后"的分支
    ///   （`snapThroughSuspected === true`），位移/路径都是错的；
    /// * `solveArcLength`：把 λ 也当未知量，用弧长约束补一个方程。因此 λ 可以
    ///   **下降、甚至反号**，能连续跟踪极限点、下降段与二次上升段，不会换支。
    ///
    /// ## 参数
    ///
    /// * `max_steps` —— 最大增量步数（`0` → 缺省 100）；
    /// * `max_iter` —— 每步最大 Newton 迭代（`0` → 缺省 50）；
    /// * `tolerance` —— 残差相对容差（`0` → 缺省 1e-8）；
    /// * `psi` —— **首个增量步的载荷因子**（`≤0` 或非有限 → 缺省 0.1）。
    ///   初始弧长 `Δs₀ = psi·ψ·√2`（`ψ = ‖K₀⁻¹F_ref‖`），于是首步预测恰好
    ///   `Δλ = psi`、`‖Δu‖ = psi·ψ`。经验值 `0.05–0.2`。
    ///
    /// `addLoad` 给出的是**参考荷载** `F_ref`：路径点上的实际荷载 = `λ·F_ref`。
    /// `λ = 0` 对应未变形状态（`loadFactors[0] === 0`）。
    ///
    /// ## 返回
    ///
    /// [`ArcLengthResultJs`]：**扁平化**路径（`displacements` 按点行主序拼接，
    /// 每点 `dofsPerPoint` 个分量）+ `loadFactors` + `displacementNorms`，
    /// 以及末态的完整结果（位移/反力/端力 CSR）。
    ///
    /// 跨 wasm 边界**不**返回 `Float64Array[]`：100 步 × 数千自由度的
    /// `Vec<Vec<f64>>` 会变成上百个 `js_sys::Array` 小数组（GC 压力大、
    /// 每次读取都要跨边界拷贝），扁平 + offset 与端力 CSR 同风格。
    ///
    /// ## 错误
    ///
    /// 与内核一致：无自由自由度、参考荷载在自由自由度上恒为 0、**非零指定位移**
    /// （`prescribeNode` 非 0）—— 弧长法要求比例加载的单一参考荷载向量；
    /// 初始切线奇异（机构）。某步折半重试仍不收敛时**不抛错**，返回
    /// `converged === false` + 已收敛路径 + `failure` 文案。
    #[wasm_bindgen(js_name = solveArcLength)]
    pub fn solve_arc_length(
        &mut self,
        max_steps: u32,
        max_iter: u32,
        tolerance: f64,
        psi: f64,
    ) -> Result<ArcLengthResultJs, wasm_bindgen::JsError> {
        use fem_core::arclength::{solve_arc_length, ArcLengthOptions};
        let opts = ArcLengthOptions {
            max_steps: if max_steps == 0 {
                100
            } else {
                max_steps as usize
            },
            max_iter: if max_iter == 0 { 50 } else { max_iter as usize },
            tol: if tolerance > 0.0 { tolerance } else { 1e-8 },
            psi: if psi.is_finite() && psi > 0.0 {
                psi
            } else {
                0.1
            },
            adaptive: true,
        };
        let r = solve_arc_length(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let ndof = self.inner.n_dofs();
        // ---- 路径：扁平化（point-major）+ 摘要数组 ----
        let mut flat: Vec<f64> = Vec::with_capacity(r.path.len() * ndof);
        let mut lams: Vec<f64> = Vec::with_capacity(r.path.len());
        let mut norms: Vec<f64> = Vec::with_capacity(r.path.len());
        let mut point_iters: Vec<u32> = Vec::with_capacity(r.path.len());
        let mut point_np: Vec<u32> = Vec::with_capacity(r.path.len());
        for p in &r.path {
            flat.extend_from_slice(&p.displacements);
            lams.push(p.load_factor);
            let mut s = 0.0f64;
            for v in &p.displacements {
                s += v * v;
            }
            norms.push(s.sqrt());
            point_iters.push(p.iterations as u32);
            point_np.push(u32::try_from(p.negative_pivots).unwrap_or(u32::MAX));
        }
        // ---- 末态完整结果（位移/反力/端力 CSR）----
        let last = r.path.last().expect("弧长法路径至少含初始点");
        let mut ef: Vec<f64> = Vec::new();
        let mut ef_off: Vec<u32> = Vec::with_capacity(last.element_forces.len() + 1);
        let mut ef_ids: Vec<u32> = Vec::with_capacity(last.element_forces.len());
        ef_off.push(0);
        for e in &last.element_forces {
            ef.extend_from_slice(&e.local);
            ef_off.push(ef.len() as u32);
            ef_ids.push(e.element_id);
        }
        Ok(ArcLengthResultJs {
            point_count: r.path.len() as u32,
            dofs_per_point: ndof as u32,
            load_factors: Float64Array::from(&lams[..]),
            displacements: Float64Array::from(&flat[..]),
            displacement_norms: Float64Array::from(&norms[..]),
            point_iterations: Uint32Array::from(&point_iters[..]),
            negative_pivots: Uint32Array::from(&point_np[..]),
            arc_lengths: Float64Array::from(&r.arc_lengths[..]),
            arc_scale: r.arc_scale,
            initial_radius: r.initial_radius,
            limit_points: Uint32Array::from(
                &r.limit_points
                    .iter()
                    .map(|&k| u32::try_from(k).unwrap_or(u32::MAX))
                    .collect::<Vec<u32>>()[..],
            ),
            final_displacements: Float64Array::from(&last.displacements[..]),
            final_reactions: Float64Array::from(&last.reactions[..]),
            final_spring_forces: Float64Array::from(&r.final_spring_forces[..]),
            final_element_forces: Float64Array::from(&ef[..]),
            final_element_force_offsets: Uint32Array::from(&ef_off[..]),
            final_element_ids: Uint32Array::from(&ef_ids[..]),
            steps: r.steps as u32,
            converged: r.converged,
            instability_detected: r.instability_detected,
            failed_attempts: r.failed_attempts as u32,
            retried_steps: r.retried_steps as u32,
            total_iterations: r.total_iterations as u32,
            total_ms: r.total_ms,
            failure: r.failure.clone(),
        })
    }

    /// 添加**节点集中荷载**（节点号 + 自由度分量），语义是**累加** `F += value`。
    ///
    /// ## 与 [`Self::set_load`] 的区别（务必分清）
    ///
    /// * `addLoad` —— **累加**：同一 `(node, comp)` 多次调用，荷载相加，
    ///   `F_total = Σ value`；
    /// * `setLoad` —— **覆盖**：同一 `(node, comp)` 只保留最后一次设置的值。
    ///
    /// ## 为什么 `addLoad` 必须累加
    ///
    /// 内核装配集中荷载时就是 `f_applied[d] += value`
    /// （`fem_core::analysis::assemble`），"同一自由度上多个来源的荷载相加"
    /// 是线弹性分析的基本前提：分布荷载折算出的等效节点力会落到同一自由度、
    /// 荷载组合、逐条施加的工况都依赖它。若 `addLoad` 用 `HashMap::insert`
    /// 覆盖，第二次数值会**静默替换**第一次，内核与调用方都不报错。
    ///
    /// ## 实测教训（bio 侧 4 单元悬臂）
    ///
    /// bio 侧把竖向分布荷载逐条折算成节点力、对同一 `(node, comp)` 多次调用
    /// `addLoad`。旧实现（覆盖）只保留最后一条：**竖向反力从正确的 400 静默
    /// 变成 250**（位移只有正确值的 70%），既没有错误码也没有警告。改为累加后
    /// 反力恢复 400。**任何"逐条施加"的调用方都依赖累加语义**；需要重置某条
    /// 荷载时请显式改用 [`Self::set_load`]。
    ///
    /// ## 参数校验（失败抛带稳定错误码的异常）
    ///
    /// * `node` 不存在 → `UNKNOWN_NODE`；
    /// * `comp >= ndf`（每节点自由度数）→ `DIMENSION_MISMATCH`；
    /// * `value` 非有限（NaN / ±Infinity）→ `INVALID_MODEL`。
    ///
    /// 校验发生在**施加荷载时**（而不是拖到 `solveStatic`），越界自由度不会
    /// 静默插进一个永远用不到的位置；校验失败时**不修改**已有荷载。
    ///
    /// ```js
    /// m.addLoad(2, 1, -100); // F_y(2) = −100
    /// m.addLoad(2, 1,  -50); // F_y(2) = −150（累加）
    /// ```
    #[wasm_bindgen(js_name = addLoad)]
    pub fn add_load(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        check_load_dof(&self.inner, node, comp)?;
        check_load_value(node, comp, value)?;
        *self.loads.entry((node, comp as usize)).or_insert(0.0) += value;
        Ok(())
    }

    /// **覆盖**节点集中荷载：把 `(node, comp)` 的荷载**设为** `value`（不是累加）。
    ///
    /// 这是 [`Self::add_load`] 的显式"重置/替换"入口，供需要先清零再施加、
    /// 或替换某条既有荷载的调用方使用：
    ///
    /// ```js
    /// m.addLoad(2, 1, -100); // F_y(2) = −100
    /// m.addLoad(2, 1,  -50); // F_y(2) = −150（累加）
    /// m.setLoad(2, 1, -300); // F_y(2) = −300（覆盖）
    /// ```
    ///
    /// 参数校验与 [`Self::add_load`] 完全一致（未知节点 → `UNKNOWN_NODE`，
    /// `comp >= ndf` → `DIMENSION_MISMATCH`，非有限值 → `INVALID_MODEL`），
    /// 校验失败时不修改已有荷载。
    ///
    /// 注意：`setLoad(..., 0)` 是把荷载**设为 0**（数值上等价于不施加），
    /// 不是删除记录；被设为 0 的自由度仍会像 `addLoad(..., 0)` 一样参与装配。
    #[wasm_bindgen(js_name = setLoad)]
    pub fn set_load(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        check_load_dof(&self.inner, node, comp)?;
        check_load_value(node, comp, value)?;
        self.loads.insert((node, comp as usize), value);
        Ok(())
    }

    /// 设置框架单元的**局部线性分布荷载**（三角形 / 梯形）。
    ///
    /// 与 [`Self::add_load`]（节点集中荷载）平行：本接口把分布荷载直接设在
    /// **单元**上，在 `addFrame2D` / `addFrame3D` 之后按单元号调用。
    ///
    /// * `id` —— 单元号（`addFrame*` 的第一个参数）；
    /// * `comp` —— 局部平动方向：`"y"` 或 `"z"`（2D 框架只有 `"y"`）；
    /// * `q1` / `q2` —— 两端集度（N/m，沿局部 **+y / +z**）：`q1` 在节点 1
    ///   （`s = 0`）、`q2` 在节点 2（`s = L`），中间按
    ///   `q(s) = q1 + (q2 − q1)·s/L` 线性变化。三角形荷载取 `q1 = 0`（或 `q2 = 0`）；
    ///   `q1 == q2` 即均布，与 `addFrame*` 的 `udl_*` 路径**逐位一致**。
    ///
    /// 一致节点荷载闭式（剪力 + 端弯矩）与符号约定见内核 `frame3d` 模块文档
    /// "分布荷载的形函数与符号约定"。重复调用**覆盖**该方向此前的设置
    /// （含 `addFrame*` 的 `udl_*`）；只覆盖被点名的方向。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；方向非法 → `INVALID_MODEL`；
    /// 单元类型不支持分布荷载 → `NOT_IMPLEMENTED`（不静默忽略）。
    #[wasm_bindgen(js_name = setFrameLoad)]
    pub fn set_frame_load(
        &mut self,
        id: u32,
        comp: &str,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let c = match comp {
            "y" => 1usize,
            "z" => 2usize,
            other => {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] setFrameLoad 的 comp 只能是 \"y\" 或 \"z\"，实际 \"{other}\""
                )))
            }
        };
        self.inner
            .set_element_local_distributed_load(id, c, q1, q2)
            .map_err(to_js_error)
    }

    /// 设置单元的**温度荷载状态**：均匀升温、温度梯度与线膨胀系数。
    ///
    /// 温度产生的是**约束应变（初应变）**，**不是外力**：受约束时才有内力，
    /// 自由时内力为零。内核按单元类型分派（`addFrame2D` / `addFrame3D` /
    /// `addShell4` 支持；其它单元显式报 `NOT_IMPLEMENTED`，不静默忽略）。
    ///
    /// * `id` —— 单元号（`addFrame2D` / `addFrame3D` / `addShell4` 的第一个参数）；
    /// * `dtUniform` —— 均匀升温 `Δt`（K，沿截面 / 板厚常数）；
    /// * `dtGradient` —— 温度梯度（K）。各单元约定：
    ///   - `addFrame3D`：`T(+局部 z) − T(−局部 z)`（沿截面高度，绕 y 弯曲）；
    ///   - `addFrame2D`：`T(+局部 y) − T(−局部 y)`（沿截面高度，绕 z 弯曲）；
    ///   - `addShell4`：`T(+法向) − T(−法向)`（沿板厚）；
    ///   **正值 = 正侧更热**。梯度会产生自由曲率：`κ = −α·ΔT_g/h`（框架）/
    ///   `κ = α·ΔT_g/t`（壳），受约束时产生热弯矩。
    /// * `alpha` —— **线膨胀系数** `α`（1/K），由调用方按材料给出（内核不查表）。
    ///
    /// ## 梯度用的截面高度 `h`（框架）
    ///
    /// 温度梯度按 `κ0 = α·ΔT_g/h` 换算成曲率，所以需要**截面高度** `h`：
    ///
    /// 1. **优先**用 [`Self::set_frame_section_depth`]（JS `setFrameSectionDepth`）
    ///    给出**真实**高度——H 型钢/箱形/圆管等非矩形截面**必须**给，
    ///    因为矩形等效 `h = sqrt(12·I/A)` 只对矩形精确；
    /// 2. 未给出时内核按**矩形等效** `h = sqrt(12·I/A)` 反算；
    /// 3. **不要**在 JS 侧缩放 `ΔT_g` 去抵消错误的 `h`：`ΔT_g' = ΔT_g·h/h_real`
    ///    虽然数学等价，但那是本入口缺失时的补偿补丁，现在不需要了。
    ///
    /// 壳的温度梯度沿**板厚**，板厚已在 `addShell4` 里给出，无需此参数。
    ///
    /// 重复调用**覆盖**此前的温度状态（含 α）。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；
    /// 单元类型不支持温度 → `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setElementTemperature)]
    pub fn set_element_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setElementTemperature: 未知单元 {id}"
                ))
            })?;
        el.set_thermal_expansion(alpha).map_err(to_js_error)?;
        el.set_temperature(dt_uniform, dt_gradient)
            .map_err(to_js_error)
    }

    /// [`Self::set_element_temperature`] 的**框架专用别名**（语义完全相同）。
    ///
    /// 提供它是为了让建模层按单元类型写出自解释的调用；内核仍按单元类型分派，
    /// 不会因为别名而放宽校验。
    #[wasm_bindgen(js_name = setFrameTemperature)]
    pub fn set_frame_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        dt_gradient: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_temperature(id, dt_uniform, dt_gradient, alpha)
    }

    /// [`Self::set_element_temperature`] 的**壳专用别名**（语义完全相同）。
    ///
    /// 壳的温度梯度沿板厚 `t`，不需要额外的截面高度参数。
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

    /// 设置**实体单元（hex8 / hex8_tl）的面压力**（P5.2）：`face` 从 **1** 开始，
    /// `q` 的**正方向是该面的外法向**（压力从单元内部指向外部）；单位与 `e` 一致
    /// （力/面积，如 Pa = N/m²）。
    ///
    /// ## 面编号（`hex8` / `hex8_tl`，6 个面）
    ///
    /// `n0..n7` 是**单元结点数组的下标**（0 基，添加时 `nodes` 的顺序），不是节点号：
    ///
    /// | face | 参数面 | 结点（下标） | 外法向 |
    /// |---|---|---|---|
    /// | 1 | ζ = −1（底面） | `n0, n3, n2, n1` | −ζ |
    /// | 2 | ζ = +1（顶面） | `n4, n5, n6, n7` | +ζ |
    /// | 3 | η = −1 | `n0, n1, n5, n4` | −η |
    /// | 4 | η = +1 | `n3, n7, n6, n2` | +η |
    /// | 5 | ξ = −1 | `n0, n4, n7, n3` | −ξ |
    /// | 6 | ξ = +1 | `n1, n2, n6, n5` | +ξ |
    ///
    /// 每个面的结点顺序都满足右手定则 ⇒ 外法向（与前文 `addHex8` 的结点顺序一致）。
    ///
    /// ## 等效结点荷载
    ///
    /// `f_i = ∫_face N_i·q·(外法向面积向量)`：`hex8` 用 2×2 Gauss（双线性面精确到
    /// 几何精度；**平面矩形面上恰为每结点 `q·A/4`**，合力 `= q·A` 沿外法向、
    /// 作用线过面心），`hex8_tl` 按**初始构形**（死荷载）。退化面 / 零面积显式报
    /// `DEGENERATE_ELEMENT`（不静默给零荷载）。
    ///
    /// 重复调用**覆盖**该面的压力；`q = 0` 等价于清除该面。错误：单元不存在 →
    /// `UNKNOWN_ELEMENT`；面编号越界 / 非有限 `q` → `INVALID_MODEL`；单元不支持
    /// 面压力（框架/壳/板…）→ `NOT_IMPLEMENTED`。
    ///
    /// 例（立方体 x=1 面 1 MPa 外压 → 合力 +1e6 N 沿 +x）：
    ///
    /// ```js
    /// m.addHex8(1, [1,2,3,4,5,6,7,8], 200e9, 0.3, 0.0);
    /// m.setHex8FacePressure(1, 6, 1e6);   // 面 6 = ξ=+1 面
    /// ```
    #[wasm_bindgen(js_name = setHex8FacePressure)]
    pub fn set_hex8_face_pressure(
        &mut self,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_face_pressure_impl("setHex8FacePressure", id, face, q)
    }

    /// 设置 **`tet4` 的面压力**（P5.2）：`face` 从 **1** 开始，正 `q` 沿该面
    /// **外法向**。
    ///
    /// ## 面编号（`tet4`，4 个面；面 `i` 的对顶点是结点 `i`）
    ///
    /// `n0..n3` 是**单元结点数组的下标**（0 基）：
    ///
    /// | face | 对顶点 | 结点（下标） | 外法向 |
    /// |---|---|---|---|
    /// | 1 | n0 | `n1, n2, n3` | 背离 n0 |
    /// | 2 | n1 | `n0, n3, n2` | 背离 n1 |
    /// | 3 | n2 | `n0, n1, n3` | 背离 n2 |
    /// | 4 | n3 | `n0, n2, n1` | 背离 n3 |
    ///
    /// 常应变四面体的面是平面三角形：等效结点荷载 `= q·A/3` 每结点沿外法向，
    /// 合力 `= q·A`。退化面（零面积）→ `DEGENERATE_ELEMENT`；重复调用**覆盖**。
    #[wasm_bindgen(js_name = setTet4FacePressure)]
    pub fn set_tet4_face_pressure(
        &mut self,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.set_face_pressure_impl("setTet4FacePressure", id, face, q)
    }

    /// 设置**实体单元（hex8 / tet4）的均匀温度荷载**（P5.2）：`Δt = dtUniform`（K）
    /// 与线膨胀系数 `alpha`（1/K）。**只支持均匀升温**（实体没有唯一的温度梯度
    /// 方向 / 截面高度）。
    ///
    /// ## 物理语义（与 `setElementTemperature` 完全一致）
    ///
    /// 温度是**约束应变（初应变）**而不是外力：自由应变 `ε0 = α·Δt·[1,1,1,0,0,0]`，
    /// 等效结点荷载 `f = ∫ Bᵀ·D·ε0 dV`。
    ///
    /// * **自由膨胀**：内力 / 应力为 0（`solidStresses` 已扣掉 `ε0`）；
    /// * **全约束**：`σxx = σyy = σzz = −E·α·Δt/(1−2ν)`（三向应力状态）；
    /// * **单轴约束**（只固定一个方向）：`σ = −E·α·Δt`（单轴应力）。
    ///
    /// 与 [`Self::set_element_temperature`] 的差别只是**没有 `dtGradient` 参数**：
    /// 实体不支持梯度；若走 `setElementTemperature(id, Δt, ΔT_g≠0, α)` 会显式报
    /// `INVALID_MODEL`（点名单元与"只支持均匀升温"），绝不静默忽略梯度。
    ///
    /// 重复调用**覆盖**此前的温度状态（含 `alpha`）。错误：单元不存在 →
    /// `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；单元类型不支持温度
    /// （`hex8_tl` / 框架以外的单元…）→ `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setSolidTemperature)]
    pub fn set_solid_temperature(
        &mut self,
        id: u32,
        dt_uniform: f64,
        alpha: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !dt_uniform.is_finite() || !alpha.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setSolidTemperature: dtUniform = {dt_uniform},                  alpha = {alpha} 必须都是有限值"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] setSolidTemperature: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_temperature(id, dt_uniform, 0.0, alpha)
            .map_err(to_js_error)
    }

    /// 设置单元的**均匀初始（无应力）应变** `ε0`（无量纲），即**预应力**。
    ///
    /// 语义与温度荷载的均匀分量力学等价（`ε0 ↔ α·Δt`），但**不经过线膨胀
    /// 系数**：`α` 可以保持 0，因此"预应力工况"与"温度工况"在模型层可区分，
    /// 且量纲正确（应变无量纲，不是温度）。两者可**共存**，等效节点荷载相加。
    ///
    /// * `id` —— 单元号（`addFrame2D` / `addFrame3D` / `addTruss` / `addCable`
    ///   的第一个参数）；
    /// * `eps0` —— 无应力应变（无量纲）。`ε0 < 0` = **预张**（无应力长度更短，
    ///   轴力 `N > 0`）；`ε0 > 0` = **预压**。两端固定、`u = 0` 时 `N = −EA·ε0`。
    ///
    /// 只支持**沿杆长常数**的均匀初始应变（梯度是曲率，不属于初应变）。
    /// 内核按单元类型分派（Frame2D / Frame3D / Truss / Cable 支持；其它单元
    /// 显式报 `NOT_IMPLEMENTED`，不静默忽略）。重复调用**覆盖**。
    ///
    /// **膜/壳的面内初应变不要用本方法**：它需要三个分量 `(εx0, εy0, γxy0)`，
    /// 请用 [`Self::set_element_initial_strain_2d`]（JS
    /// `setElementInitialStrain2D`）。对膜/壳调用本方法会返回
    /// `NOT_IMPLEMENTED`，错误消息点名 `setElementInitialStrain2D`。
    ///
    /// 错误：单元不存在 → `UNKNOWN_ELEMENT`；参数非有限 → `INVALID_MODEL`；
    /// 单元类型不支持 → `NOT_IMPLEMENTED`。
    #[wasm_bindgen(js_name = setElementInitialStrain)]
    pub fn set_element_initial_strain(
        &mut self,
        id: u32,
        eps0: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !eps0.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setElementInitialStrain: eps0 必须是有限值，实际 {eps0}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setElementInitialStrain: 未知单元 {id}"
                ))
            })?;
        el.set_initial_strain(eps0).map_err(to_js_error)
    }

    /// 设置膜/壳单元的**面内（膜）初始（无应力）应变** `(εx0, εy0, γxy0)`，
    /// 即"面应变荷载"/面内预应力。
    ///
    /// 三个分量都是**单元局部坐标**下的量（`e1`/`e2` 约定见 `addShell4` /
    /// `addMembrane4` 的局部系说明），无量纲；`γxy0` 是**工程剪应变**。`ε0`
    /// 是无应力应变：机械应变 = 总应变 − 温度自由应变 − `ε0`，等效节点荷载
    /// 按 `∫ Bmᵀ·Dm·ε0 dA` 组装（与温度荷载同一套积分/局部→全局变换）。
    /// 因此**自由**膜/壳只产生 `u = ε0·x` 型一致应变、应力为零；**受约束**
    /// 时才有内力。与温度荷载**独立累加**（`α` 可保持 0，预应力工况可与温度
    /// 工况区分）。
    ///
    /// 支持：`addShell4` / `addShell3`（完整壳）与 `addMembrane4` /
    /// `addMembrane3`（纯膜）。`addPlate4` / `addPlate3`（纯弯，没有膜自由度）
    /// 显式报 `INVALID_MODEL` 并说明原因。重复调用**覆盖**此前的 `ε0`。
    ///
    /// 错误：参数非有限 → `INVALID_MODEL`；单元不存在 → `UNKNOWN_ELEMENT`；
    /// 单元类型不支持（纯板 / 框架 / 实体等）→ `INVALID_MODEL` 或
    /// `NOT_IMPLEMENTED`（消息说明原因）。
    #[wasm_bindgen(js_name = setElementInitialStrain2D)]
    pub fn set_element_initial_strain_2d(
        &mut self,
        id: u32,
        ex: f64,
        ey: f64,
        gxy: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !ex.is_finite() || !ey.is_finite() || !gxy.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setElementInitialStrain2D: 面内初始应变必须是有限值\
                 （无量纲），实际 ex = {ex}, ey = {ey}, gxy = {gxy}"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] setElementInitialStrain2D: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_initial_strain_2d(id, ex, ey, gxy)
            .map_err(to_js_error)
    }

    /// [`Self::set_element_initial_strain`] 的**桁架/索专用别名**（语义完全相同）。
    ///
    /// 提供它是为了让建模层按单元类型写出自解释的调用（预应力筋/索的初应变）；
    /// 内核仍按单元类型分派，不会因为别名而放宽校验。
    #[wasm_bindgen(js_name = addTrussStrain)]
    pub fn add_truss_strain(&mut self, id: u32, eps0: f64) -> Result<(), wasm_bindgen::JsError> {
        self.set_element_initial_strain(id, eps0)
    }

    /// 设置 **`addShell4` 单元的面内（膜）均布牵引** `(q1, q2)`（N/m²）。
    ///
    /// 与 [`Self::add_shell4`] 的法向压力 `pressure` **相互独立**：两者可同时
    /// 存在，一致节点力相加；膜荷载只影响**面内（膜）**变形，压力只影响面外
    /// （板弯曲）。重复调用**覆盖**此前的膜荷载（含 `(0,0)` ⇒ 等价于清除）。
    ///
    /// ## 方向约定（`q1/q2` 到底沿哪里）
    ///
    /// * `q1` 沿局部 **`e1`**：节点 **1→2** 边的方向；
    /// * `q2` 沿局部 **`e2` = `e3 × e1`**，其中 `e3` 是节点 1→2→3→4 右手定则
    ///   的法向（与 `addShell4` 的 `pressure` 同一个 `e3`）；
    /// * **正值沿该局部轴正向**。分量是**局部轴**下的量，不是全局 X/Y：
    ///   斜板/墙要用全局方向时，调用方先投影到该单元的 `(e1, e2)`：
    ///   `q1 = p_vec·e1`、`q2 = p_vec·e2`（`p_vec` 为单位面积牵引向量）。
    ///
    /// 注意：交换节点顺序（法向反号）时 `e2 = e3×e1` 也反号，因此 `q1` 的物理
    /// 方向不变、`q2` 反号——面内荷载**不随法向翻转**，这与压力不同。
    ///
    /// ## 一致节点力
    ///
    /// 4 节点双线性形函数下 `f_i = ∫ N_i·(q1 e1 + q2 e2) dA`；平面矩形退化为
    /// `f_i = (A/4)(q1 e1 + q2 e2)`，一般四边形用 2×2 Gauss，翘曲单元用**投影
    /// 面积**（见 `fem_core::element::shell4` 模块文档"面内荷载（膜荷载）"）。
    ///
    /// 错误：
    /// * 参数非有限 → `INVALID_MODEL`（不把可疑数值带进单元状态）；
    /// * 单元不存在 → `UNKNOWN_ELEMENT`；
    /// * 单元不是 `shell4` → `NOT_IMPLEMENTED`（不静默忽略）。
    #[wasm_bindgen(js_name = setShellMembraneLoad)]
    pub fn set_shell_membrane_load(
        &mut self,
        id: u32,
        q1: f64,
        q2: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        // 参数边界先于定位：与 setFrameSectionDepth 一致，任何单元类型下
        // 非有限值都先报 INVALID_MODEL。
        if !q1.is_finite() || !q2.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setShellMembraneLoad: 面内牵引必须是有限值（N/m²），\
                 实际 q1 = {q1}, q2 = {q2}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setShellMembraneLoad: 未知单元 {id}"
                ))
            })?;
        // 非 Shell4 单元由 Element 的默认实现显式报 NOT_IMPLEMENTED
        el.set_membrane_load(q1, q2).map_err(to_js_error)
    }

    /// 设置 **`addFrame3D` 单元的截面高度** `h`（米），用于温度梯度换算
    /// `κ0 = α·ΔTg/h`。
    ///
    /// ## 为什么需要它
    ///
    /// [`Self::set_element_temperature`] 的 `dtGradient` 要变成曲率
    /// `κ0 = α·ΔT_g/h`，就必须知道**沿局部 z 的截面高度** `h`。不调用本方法时
    /// 内核按**矩形等效** `h = sqrt(12·Iy/A)` 反算——这对矩形截面**精确**，
    /// 但对 H 型钢 / 箱形 / 圆管等截面偏大或偏小（`I/A` 不反映真实外轮廓高度），
    /// 温度弯矩会按 `h_real/h_eq` 的比例错。
    ///
    /// 给出**真实外轮廓高度**后，温度结果不再需要补偿：
    ///
    /// ```text
    ///   旧（无此 API）：ΔTg_kernel = ΔTg_真实 · h_eq / h_真实   ← 下游补丁
    ///   新（本 API）  ：setFrameSectionDepth(id, h_真实) + ΔTg_真实
    /// ```
    ///
    /// 两者数学等价（`κ0` 相同），但**只有后者是物理输入**；新代码请直接用本入口，
    /// **不要**再缩放 `ΔTg`。
    ///
    /// ## 参数与边界
    ///
    /// * `id` —— `addFrame3D` 的单元号；
    /// * `depth` —— 截面高度 `h`（m），必须**正的有限值**：`≤ 0` / `NaN` /
    ///   `±Infinity` → `INVALID_MODEL`（不给出可疑数值）。
    ///
    /// 只对 **`addFrame3D`** 有效（单元级状态，重复调用覆盖）：
    /// * 对 `addShell4` 调用 → `NOT_IMPLEMENTED`：壳的温度梯度沿**板厚**，
    ///   板厚已在 `addShell4` 的参数里给出，不需要也不应该走这个入口；
    /// * 对 `addTruss` / `addFrame2D` / 其它单元调用 → `NOT_IMPLEMENTED`（同一入口
    ///   只有 `Frame3D` 的"沿局部 z 的弯曲温度梯度"需要 `h`）；
    /// * 未知单元 → `UNKNOWN_ELEMENT`。
    ///
    /// 语义与内核 builder `Frame3D::with_section_depth` **完全相同**；本方法只写
    /// 单元状态，**不改**温度实现，因此对 `dtGradient = 0` 的模型结果无影响。
    #[wasm_bindgen(js_name = setFrameSectionDepth)]
    pub fn set_frame_section_depth(
        &mut self,
        id: u32,
        depth: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        // 参数边界先于定位：不把可疑数值带进单元状态（对任何单元类型一致）
        if !depth.is_finite() || depth <= 0.0 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] setFrameSectionDepth: 截面高度必须是正的有限值（米），\
                 实际 {depth}"
            )));
        }
        let el = self
            .inner
            .elements
            .iter_mut()
            .find(|e| e.id() == id)
            .ok_or_else(|| {
                wasm_bindgen::JsError::new(&format!(
                    "[UNKNOWN_ELEMENT] setFrameSectionDepth: 未知单元 {id}"
                ))
            })?;
        // 非 Frame3D 单元由 Element 的默认实现显式报 NOT_IMPLEMENTED（含壳/桁架说明）
        el.set_section_depth(depth).map_err(to_js_error)
    }

    /// 总自由度数。
    #[wasm_bindgen(getter, js_name = nDofs)]
    pub fn n_dofs(&self) -> u32 {
        self.inner.n_dofs() as u32
    }

    /// 添加**时程荷载模式**（瞬态分析用）。
    ///
    /// `kind`：`"const"`（a=值）｜`"linear"`（a=初值, b=斜率）｜`"trig"`（a=幅值, b=周期, c=相位）
    #[wasm_bindgen(js_name = addPattern)]
    pub fn add_pattern(
        &mut self,
        node: u32,
        comp: u32,
        kind: &str,
        a: f64,
        b: f64,
        c: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = closed_form_series(kind, a, b, c)?;
        self.patterns.push(LoadPattern {
            node,
            comp: comp as usize,
            series,
        });
        Ok(())
    }

    /// 添加**表格波形**的节点力时程模式（真实地震记录 / 任意离散波形）。
    ///
    /// * `times` —— 时间点（s），**严格递增**；
    /// * `values` —— 对应幅值（与 `times` 等长）。
    ///
    /// 校验在 Rust 侧（失败抛 `INVALID_OPTIONS`）：长度相等、至少 2 点、
    /// ≤ 10000 点（超出请先重采样）、时间严格递增、全部有限。
    /// 求值用**线性插值**；`t` 在 `[times[0], times[last]]` 外取**端点值**（不外推）。
    ///
    /// ```js
    /// // 例：0.02 s 采样的加速度记录
    /// m.addPatternTable(2, 0, times, values); // 节点 2、UX 方向
    /// m.solveTransient(0.01, 2000, 0.0, 0.0);
    /// ```
    #[wasm_bindgen(js_name = addPatternTable)]
    pub fn add_pattern_table(
        &mut self,
        node: u32,
        comp: u32,
        times: &[f64],
        values: &[f64],
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = TimeSeries::table(times.to_vec(), values.to_vec()).map_err(to_js_error)?;
        self.patterns.push(LoadPattern {
            node,
            comp: comp as usize,
            series,
        });
        Ok(())
    }

    /// 设置**地面运动**（基底加速度，一致激励）。每个时间步的荷载：
    ///
    /// ```text
    /// f_eff(t) = f_nodal(t) − M·r·a_g(t)      r = comp 方向平动自由度 = 1
    /// ```
    ///
    /// * `comp` —— 0=UX、1=UY、2=UZ（只支持平动；转动方向抛 `INVALID_OPTIONS`）；
    /// * `kind` —— 闭式波形，口径同 [`Self::add_pattern`]：
    ///   `"const"`（a=值）｜`"linear"`（a=初值, b=斜率）｜`"trig"`（a=幅值, b=周期, c=相位）。
    ///
    /// 与节点力时程（`addPattern` / `addPatternTable`）**同时生效**。
    /// 需要质量矩阵：模型必须由材料密度或 `addNodalMass` 给出质量，否则
    /// `solveTransient` 抛 `INVALID_MODEL`（不会当 0 静默计算）。
    #[wasm_bindgen(js_name = setGroundMotion)]
    pub fn set_ground_motion(
        &mut self,
        comp: u32,
        kind: &str,
        a: f64,
        b: f64,
        c: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = closed_form_series(kind, a, b, c)?;
        self.ground_motion = Some(GroundMotion::new(comp as usize, series).map_err(to_js_error)?);
        Ok(())
    }

    /// 设置**表格波形**的地面运动（真实地震加速度记录）。
    ///
    /// `comp` 口径同 [`Self::set_ground_motion`]；`times` / `values` 口径同
    /// [`Self::add_pattern_table`]（线性插值、端点钳位、Rust 侧校验 + 上限 10000 点）。
    #[wasm_bindgen(js_name = setGroundMotionTable)]
    pub fn set_ground_motion_table(
        &mut self,
        comp: u32,
        times: &[f64],
        values: &[f64],
    ) -> Result<(), wasm_bindgen::JsError> {
        let series = TimeSeries::table(times.to_vec(), values.to_vec()).map_err(to_js_error)?;
        self.ground_motion = Some(GroundMotion::new(comp as usize, series).map_err(to_js_error)?);
        Ok(())
    }

    /// 清除地面运动（回到 `ground_motion = None`，结果与旧实现逐位一致）。
    #[wasm_bindgen(js_name = clearGroundMotion)]
    pub fn clear_ground_motion(&mut self) {
        self.ground_motion = None;
    }

    /// **线性特征值屈曲分析**：在当前 `loads`（参考工况）的应力状态上求解
    /// `(K + λK_g)φ = 0`，返回屈曲因子（临界荷载 = 因子 × 参考荷载）。
    #[wasm_bindgen(js_name = solveBuckling)]
    pub fn solve_buckling_js(
        &self,
        num_modes: u32,
    ) -> Result<BucklingResultJs, wasm_bindgen::JsError> {
        let opts = BucklingOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        let r = solve_buckling(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let modes = js_sys::Array::new();
        for m in &r.modes {
            modes.push(&Float64Array::from(&m[..]));
        }
        Ok(BucklingResultJs {
            factors: Float64Array::from(&r.factors[..]),
            modes,
            iterations: r.iterations as u32,
            converged: r.converged,
        })
    }

    /// **瞬态动力分析**（Newmark-β 平均加速度法 + Rayleigh 阻尼）。
    ///
    /// ⚠️ 本路径是**线性**的：刚度 `K` 只在 `t = 0` 装配一次。**不能**用于
    /// 弹塑性时程——`addFrame3DPlastic` 单元的质量为零、刚度随塑性状态变化，
    /// 放进时会按常刚度处理（滞回耗能被静默丢弃）。抗震滞回请改用位移控制的
    /// 增量静力 [`Self::solve_nonlinear_incremental`]。
    #[wasm_bindgen(js_name = solveTransient)]
    pub fn solve_transient_js(
        &self,
        dt: f64,
        steps: u32,
        rayleigh_mass: f64,
        rayleigh_stiffness: f64,
    ) -> Result<TransientResultJs, wasm_bindgen::JsError> {
        let opts = TransientOptions {
            dt,
            steps: steps as usize,
            rayleigh_mass,
            rayleigh_stiffness,
            ground_motion: self.ground_motion.clone(),
            ..Default::default()
        };
        let r = solve_transient(&self.inner, &self.patterns, &opts).map_err(to_js_error)?;
        let to_arr = |h: &Vec<Vec<f64>>| {
            let arr = js_sys::Array::new();
            for v in h {
                arr.push(&Float64Array::from(&v[..]));
            }
            arr
        };
        Ok(TransientResultJs {
            time: Float64Array::from(&r.time[..]),
            displacements: to_arr(&r.displacements),
            velocities: to_arr(&r.velocities),
            accelerations: to_arr(&r.accelerations),
            spring_forces: to_arr(&r.spring_forces),
            energy: Float64Array::from(&r.energy[..]),
        })
    }

    /// **模态分析**：返回前 `num_modes` 阶自振频率与振型。
    ///
    /// 质量来自材料密度（自重）与 `addNodalMass` 指定的节点集中质量。
    ///
    /// 同时返回参与系数 / 有效模态质量（[`ModalResultJs::participation`]）：
    /// * `factors` —— 每阶每方向参与系数，展平 `[mode][dir]`（`dir: 0=X,1=Y,2=Z`）；
    /// * `effectiveMass` —— 有效模态质量（kg），布局同上；
    /// * `cumulativeRatio` —— 各方向累计质量参与比（长度 3，当前阶数下的最终值）；
    /// * `cumulativeRatios` —— **逐阶**累计质量参与比（`[mode][dir]`），
    ///   用于判断“取多少阶够”（工程上通常要求 ≥ 0.9）；
    /// * `totalMass` —— 各方向总质量（自由自由度，长度 3）。
    ///
    /// 请求阶数超过有质量自由度数时只返回 `rank(M)` 阶（其余为无限频率）。
    #[wasm_bindgen(js_name = solveModal)]
    pub fn solve_modal_js(&self, num_modes: u32) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = ModalOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        let r = solve_modal(&self.inner, &opts).map_err(to_js_error)?;
        let modes = js_sys::Array::new();
        for m in &r.modes {
            modes.push(&Float64Array::from(&m[..]));
        }
        // 参与系数：展平 + 逐阶累计表（判断阶数够不够用）
        let (pf, pem, pcr, pcrs, ptm, pnm, pnd) = match &r.participation {
            Some(p) => {
                let n_modes = p.factors.len() / 3;
                let mut table = vec![0.0f64; n_modes * 3];
                for d in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..n_modes {
                        sum += p.effective_mass[k * 3 + d];
                        table[k * 3 + d] = if p.total_mass[d] > 0.0 {
                            sum / p.total_mass[d]
                        } else {
                            0.0
                        };
                    }
                }
                (
                    Float64Array::from(&p.factors[..]),
                    Float64Array::from(&p.effective_mass[..]),
                    Float64Array::from(&p.cumulative_ratio[..]),
                    Float64Array::from(&table[..]),
                    Float64Array::from(&p.total_mass[..]),
                    n_modes as u32,
                    3u32,
                )
            }
            None => (
                Float64Array::new_with_length(0),
                Float64Array::new_with_length(0),
                Float64Array::new_with_length(0),
                Float64Array::new_with_length(0),
                Float64Array::new_with_length(0),
                0,
                3,
            ),
        };
        Ok(ModalResultJs {
            frequencies: Float64Array::from(&r.frequencies[..]),
            eigenvalues: Float64Array::from(&r.eigenvalues[..]),
            modes,
            iterations: r.iterations as u32,
            converged: r.converged,
            participation_factors: pf,
            participation_effective_mass: pem,
            participation_cumulative_ratio: pcr,
            participation_cumulative_ratios: pcrs,
            participation_total_mass: ptm,
            participation_num_modes: pnm,
            participation_num_dirs: pnd,
            auto_constrained: Uint32Array::from(
                &r.auto_constrained
                    .iter()
                    .map(|&d| d as u32)
                    .collect::<Vec<u32>>()[..],
            ),
            auto_local_axis_nodes: Uint32Array::from(
                &r.auto_local_axes
                    .iter()
                    .map(|a| a.node)
                    .collect::<Vec<u32>>()[..],
            ),
            auto_local_axes: Float64Array::from(&auto_axes_flat(&r.auto_local_axes)[..]),
        })
    }

    /// 添加**节点集中质量**（动力/模态分析用）。
    #[wasm_bindgen(js_name = addNodalMass)]
    pub fn add_nodal_mass(
        &mut self,
        node: u32,
        comp: u32,
        mass: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_nodal_mass(node, comp as usize, mass)
            .map_err(to_js_error)
    }

    /// 静力线性分析（无自重）。
    #[wasm_bindgen(js_name = solveStatic)]
    pub fn solve_static(&self) -> Result<StaticResult, wasm_bindgen::JsError> {
        self.solve_static_with_gravity(0.0)
    }

    /// 静力线性分析（计入自重，`gravity` 为重力加速度 m/s²）。
    #[wasm_bindgen(js_name = solveStaticWithGravity)]
    pub fn solve_static_with_gravity(
        &self,
        gravity: f64,
    ) -> Result<StaticResult, wasm_bindgen::JsError> {
        let r = solve_linear_with(&self.inner, &self.loads, gravity).map_err(to_js_error)?;
        // 端力按单元顺序拼接成扁平数组，配套 offsets（长度 = 单元数+1）与 ids，
        // 跨 wasm 边界只做 3 次 TypedArray 拷贝（单元数量级远小于自由度）。
        let mut flat: Vec<f64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(r.element_forces.len() + 1);
        let mut ids: Vec<u32> = Vec::with_capacity(r.element_forces.len());
        offsets.push(0);
        for ef in &r.element_forces {
            flat.extend_from_slice(&ef.local);
            offsets.push(flat.len() as u32);
            ids.push(ef.element_id);
        }
        // 端部位移（含释放端回代 u_b）同样扁平化，offsets 与端力一一对应
        let mut ed_flat: Vec<f64> = Vec::new();
        let mut ed_offsets: Vec<u32> = Vec::with_capacity(r.element_end_displacements.len() + 1);
        ed_offsets.push(0);
        for ed in &r.element_end_displacements {
            ed_flat.extend_from_slice(&ed.local);
            ed_offsets.push(ed_flat.len() as u32);
        }
        Ok(StaticResult {
            displacements: Float64Array::from(&r.displacements[..]),
            reactions: Float64Array::from(&r.reactions[..]),
            spring_forces: Float64Array::from(&r.spring_forces[..]),
            mpc_forces: Float64Array::from(&r.mpc_forces[..]),
            element_forces: Float64Array::from(&flat[..]),
            element_force_offsets: Uint32Array::from(&offsets[..]),
            element_end_displacements: Float64Array::from(&ed_flat[..]),
            element_end_displacement_offsets: Uint32Array::from(&ed_offsets[..]),
            element_ids: Uint32Array::from(&ids[..]),
            mass: Float64Array::from(&r.mass[..]),
            auto_constrained: Uint32Array::from(
                &r.auto_constrained
                    .iter()
                    .map(|&d| d as u32)
                    .collect::<Vec<u32>>()[..],
            ),
            auto_local_axis_nodes: Uint32Array::from(
                &r.auto_local_axes
                    .iter()
                    .map(|a| a.node)
                    .collect::<Vec<u32>>()[..],
            ),
            auto_local_axes: Float64Array::from(&auto_axes_flat(&r.auto_local_axes)[..]),
            n_dofs: r.n_dofs as u32,
            n_system_dofs: r.n_system_dofs as u32,
        })
    }

    /// **P-Δ 二阶分析**（几何刚度迭代；线性单元 + `K_g(u)`，非大位移 Newton）。
    ///
    /// 与 `solveStaticNonlinear`（共旋单元 + Newton，几何精确）的区别：
    /// P-Δ 用**线性**单元与应力刚度迭代，是二阶**近似**；接近临界荷载时有明显示误差。
    /// 与线性静力相比，它捕捉"轴力使侧移放大"的效应（高层整体稳定、二阶内力）。
    ///
    /// * `maxIter`：迭代上限（`0` → 20）；
    /// * `tolerance`：位移相对变化容差（`0` → 1e-6）。
    ///
    /// 结果字段与 `solveStatic` 对齐，另有 `iterations` / `converged` /
    /// `nearCritical` / `iterationHistory`（每轮相对位移变化，诊断用）。
    ///
    /// ⚠️ **不收敛时仍返回 Ok**（`converged=false`，取最后一轮值）：
    /// 二阶分析的失效模式不是崩，而是给一个平滑但错的放大系数，
    /// 所以调用方**必须**检查 `converged` 与 `nearCritical`，不能只看位移。
    #[wasm_bindgen(js_name = solvePDelta)]
    pub fn solve_p_delta(
        &self,
        max_iter: u32,
        tolerance: f64,
    ) -> Result<PDeltaResultJs, wasm_bindgen::JsError> {
        let opts = PDeltaOptions {
            max_iter: if max_iter == 0 { 20 } else { max_iter as usize },
            tolerance: if tolerance > 0.0 { tolerance } else { 1e-6 },
        };
        let r = solve_p_delta(&self.inner, &self.loads, &opts).map_err(to_js_error)?;
        let mut flat: Vec<f64> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(r.element_forces.len() + 1);
        let mut ids: Vec<u32> = Vec::with_capacity(r.element_forces.len());
        offsets.push(0);
        for ef in &r.element_forces {
            flat.extend_from_slice(&ef.local);
            offsets.push(flat.len() as u32);
            ids.push(ef.element_id);
        }
        Ok(PDeltaResultJs {
            displacements: Float64Array::from(&r.displacements[..]),
            reactions: Float64Array::from(&r.reactions[..]),
            spring_forces: Float64Array::from(&r.spring_forces[..]),
            element_forces: Float64Array::from(&flat[..]),
            element_force_offsets: Uint32Array::from(&offsets[..]),
            element_ids: Uint32Array::from(&ids[..]),
            iterations: r.iterations as u32,
            converged: r.converged,
            near_critical: r.near_critical,
            iteration_history: Float64Array::from(&r.iteration_history[..]),
        })
    }

    /// 设置自由度约束值（**指定位移 / 支座沉降**）。
    ///
    /// * `value = 0` 与 `fixNode` 完全等价（`fixNode` 就是它按分量的 0 值批量调用）；
    /// * `value ≠ 0`：把该自由度强制到 `value`，方向沿该分量的**全局正方向**。
    ///   例：`ndf = 6` 的空间模型中全局 Z 向上，中支座向下沉降 `δ` → 传 `-δ`；
    ///   水平支座沉降沿 +X → 传 `+δ`。转动的单位是 **rad**。
    /// * 同一自由度重复调用**覆盖**旧值（不叠加）。
    ///
    /// 指定位移端的反力同样出现在 `solveStatic().reactions` 中：
    /// `R = Σ f_int − F_applied` 对非零指定位移依然成立（节点平衡未被破坏）。
    #[wasm_bindgen(js_name = setConstraint)]
    pub fn set_constraint(
        &mut self,
        node: u32,
        comp: u32,
        value: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .set_constraint(node, comp as usize, value)
            .map_err(to_js_error)
    }

    /// 添加一条**线性多点约束（MPC）**：`u[slave] = Σ coef_k·u[master_k] + rhs`。
    ///
    /// ## 参数（三个数组等长，第 `k` 项构成一个主自由度）
    ///
    /// * `slaveNode` / `slaveComp` —— 被消去的自由度（节点号 + 分量）；
    /// * `masterNodes[k]` / `masterComps[k]` / `coefs[k]` —— 主自由度与系数；
    ///   同一主自由度重复出现会**合并系数**，合并后为 0 的项被丢弃；
    /// * `rhs` —— 常数项（位移量纲）。
    ///
    /// ## 语义与实现
    ///
    /// 内核用**从自由度消元**（静力凝聚）实现，不引入拉格朗日乘子：
    /// `K' = TᵀKT`、`f' = Tᵀ(f − K·rhs)`，方程组维数减小、仍对称正定，
    /// 直接法 / LDLᵀ / 默认 AMG 都可用。从自由度的位移在求解后按
    /// `u_s = Σc·u_m + rhs` 回代，约束力写入 `solveStatic().mpcForces`。
    ///
    /// ## 支持范围（**只在静力线性里支持**）
    ///
    /// * ✅ `solveStatic` / `solveStaticWithGravity`；
    /// * ❌ `solveModal` / `solveTransient` / `solveBuckling` / `solvePDelta`
    ///   （集中对角质量矩阵承载不了 `TᵀMT`）、`solveNonlinear` / `solveArcLength`
    ///   （自建装配路径）、`NodalBlock` 块 AMG —— 一律显式抛 `NOT_IMPLEMENTED`，
    ///   **绝不静默忽略约束**。
    ///
    /// ## 错误（`INVALID_MODEL` 等）
    ///
    /// 从自由度已被 `fixNode` / `setConstraint`（或反方向）、已被另一条 MPC 消元、
    /// 主自由度为自身、系数/`rhs` 非有限、合并后无主自由度、
    /// **成环**（`A→B→A`，含更长的环）全部显式报错。
    ///
    /// 便利接口 `addRigidDiaphragm` 会在内部按"每节点 3 条"调用本函数。
    #[wasm_bindgen(js_name = addMPC)]
    pub fn add_mpc(
        &mut self,
        slave_node: u32,
        slave_comp: u32,
        master_nodes: &[u32],
        master_comps: &[u32],
        coefs: &[f64],
        rhs: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if master_nodes.len() != master_comps.len() || master_nodes.len() != coefs.len() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[DIMENSION_MISMATCH] addMPC：masterNodes({}) / masterComps({}) / coefs({}) \
                 长度必须相同",
                master_nodes.len(),
                master_comps.len(),
                coefs.len()
            )));
        }
        let masters: Vec<(fem_core::model::DofRef, f64)> = master_nodes
            .iter()
            .zip(master_comps.iter())
            .zip(coefs.iter())
            .map(|((&n, &c), &k)| (fem_core::model::DofRef::new(n, c as usize), k))
            .collect();
        self.inner
            .add_mpc(
                fem_core::model::DofRef::new(slave_node, slave_comp as usize),
                &masters,
                rhs,
            )
            .map_err(to_js_error)
    }

    /// **刚性楼板**便利接口：把同平面节点的**面内平动 + 面外转动**绑到 3 个主自由度。
    ///
    /// ```text
    ///   u_a,i = T_a + coef_a·θ·(r_b)      θ_i = θ
    ///   u_b,i = T_b + coef_b·θ·(r_a)
    /// ```
    ///
    /// * `nodes` —— 参与刚性楼板的节点号（至少 1 个；重复项自动去重）；
    /// * `plane` —— `"XY"`（水平板，法向 +Z，面内转角 θ_z）、`"XZ"`（法向 +Y，θ_y）、
    ///   `"YZ"`（法向 +X，θ_x）；要求模型每节点 ≥ 6 自由度（含转角）；
    /// * `centerNode` —— 楼板控制节点（3 个主自由度所在节点）：
    ///   - **省略** → 内核在楼板节点**形心自动新建**一个节点当控制节点，并**返回它的节点号**。
    ///     代价：`nDofs` 增加 6（`displacements` / `reactions` / `mpcForces` 等数组
    ///     长度也随之 +6），新节点号 = 当前最大节点号 + 1；后续 `addNode` 请避开它。
    ///     **楼板水平支承就钉在这个控制节点上**（`fixNode(返回的节点号, [面内两个平动])`），
    ///     不要再去 fix 楼板从节点 —— 那会与消元冲突（`INVALID_MODEL`）。
    ///   - **给出** → 用该节点当控制节点（必须与楼板共面，坐标即转动中心）；
    ///     若它也在 `nodes` 里，它自身不加约束（它就是主自由度），返回该节点号。
    ///
    /// ## 不受约束的自由度
    ///
    /// 平面法向平动与两个**面内转角不受约束**：刚性楼板只管面内刚性，
    /// 不管板的面外弯曲/扭转（那是柔性楼板或壳单元的事）。
    ///
    /// ## 支持范围 / 错误
    ///
    /// 与 [`Self::add_mpc`] 相同（只有静力线性支持；模态/瞬态/屈曲/P-Δ/非线性/
    /// 弧长法抛 `NOT_IMPLEMENTED`）。`nodes` 为空、节点不存在、与所选平面不共面
    /// （容差 `1e-6 ×` 包围盒对角线）、2D/纯平动模型 → 显式报错。
    #[wasm_bindgen(js_name = addRigidDiaphragm)]
    pub fn add_rigid_diaphragm(
        &mut self,
        nodes: &[u32],
        plane: &str,
        center_node: Option<u32>,
    ) -> Result<u32, wasm_bindgen::JsError> {
        use fem_core::mpc::DiaphragmPlane;
        let plane = DiaphragmPlane::parse(plane).map_err(to_js_error)?;
        self.inner
            .add_rigid_diaphragm(nodes, plane, center_node)
            .map_err(to_js_error)
    }

    /// **刚性连接（刚接）便利接口**（P5.2）：`u_slave = u_master`，
    /// 即从节点的 **6 个自由度**（`u,v,w,θx,θy,θz`）全部等于主节点的同名自由度。
    ///
    /// 内部等价于对 `c = 0..5` 各调用一次
    /// [`Self::add_mpc`]`(slave, c, [master], [c], [1], 0)`；内核的成环 / 已约束 /
    /// 重复从自由度校验全部沿用（错误码一致），并且 6 条约束是**原子**的 ——
    /// 任何一条失败都会回滚，不会留下半条约束。
    ///
    /// ## 典型用途 1：框架-框架刚接（零长度刚接 / 重合节点合并）
    ///
    /// 两段梁柱在**坐标重合**的两个节点上由它连成刚接：弯矩/剪力/轴力全部可传，
    /// 结果与"共用同一个节点"的整根构件一致（`mpcForces`/端力可验证）。
    ///
    /// ```js
    /// m.addNode(2, L/2, 0, 0);
    /// m.addNode(3, L/2, 0, 0);      // 与节点 2 重合
    /// m.addFrame3D(1, 1, 2, ...);
    /// m.addFrame3D(2, 3, 4, ...);
    /// m.addRigidLink(2, 3);         // 节点 3 的 6 个自由度 = 节点 2
    /// ```
    ///
    /// ## 典型用途 2：实体-框架
    ///
    /// ⚠️ **只能约束平动**：实体结点没有转动刚度，因此把框架节点与一个重合的
    /// 实体节点"刚接"并不产生**弯矩传递** —— 实体-框架在共结点处仍等价于**铰接**
    /// （见 `addHex8` 文档）。真正的实体-框架刚接需要把框架转角写成两个实体结点
    /// 平动的 `(u_a − u_b)/h` 组合（直接用 `addMPC`），或用刚性梁单元。
    ///
    /// ## 前提 / 错误（全部 fail-closed）
    ///
    /// * 模型 `ndf >= 6`；2D / 纯平动模型 → `DIMENSION_MISMATCH`；
    /// * `master === slave` / 节点不存在 → `INVALID_MODEL` / `UNKNOWN_NODE`；
    /// * 从自由度已被 `fixNode` / 另一条 MPC 占用 → `INVALID_MODEL`；
    /// * 成环（先 `3←2` 再 `2←3`，含更长链）→ `INVALID_MODEL`，列出环路径；
    /// * 只在**静力线性**路径生效（与 `addMPC` 相同：模态/瞬态/屈曲/P-Δ/
    ///   非线性/弧长法显式 `NOT_IMPLEMENTED`，绝不静默忽略约束）。
    #[wasm_bindgen(js_name = addRigidLink)]
    pub fn add_rigid_link(&mut self, master: u32, slave: u32) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_rigid_link(master, slave)
            .map_err(to_js_error)
    }

    /// 添加**弹簧支座**：把节点 `node` 的分量 `comp` 用刚度 `k` 连到地面。
    ///
    /// ## 单位与语义（bio 侧接线必读）
    ///
    /// * `comp = 0/1/2`（平动）：`k` 单位 **N/m**；
    /// * `comp = 3/4/5`（转动）：`k` 单位 **N·m/rad**；
    /// * `k = 0`：**不连接**（不是无穷大刚度），调用无副作用 —— 6 分量刚度向量
    ///   （bio 的 `Restraint.springs` / `Support.springs`）可以直接逐分量循环传入；
    /// * 同一自由度多次调用按**并联**累加（`k_total = Σk`）。
    ///
    /// 弹簧只把 `k` 加到该自由度的对角：**增加刚度、不影响质量**，静力（含自重）/
    /// 模态/时程/屈曲/**非线性静力**都会自动包含它。它不是单元、不产生 `f_int`
    /// （但非线性残差与切线会显式叠加 `k·u` 与 `k`）。
    ///
    /// 弹簧力 `k·u` 可从 `solveStatic` / `solveNonlinear` / `solvePDelta` 的
    /// `springForces` 读取；弧长法末态读 `solveArcLength().finalSpringForces`，
    /// 时程读 `solveTransient().springForces`（逐步历程）。
    ///
    /// ## 反力口径
    ///
    /// * `solveStatic().springForces[d]` = `k·u`（**与位移同号**，即结构作用在
    ///   弹簧/地面上的力；工程设计里"弹簧反力"的惯用口径）；
    /// * `solveStatic().reactions[d]` = `−k·u`（地面经弹簧作用在结构上的力，
    ///   与固定支座反力同口径）。
    ///
    /// ## 冲突
    ///
    /// 同一自由度既约束（`fixNode` / `setConstraint`）又加弹簧 → 显式抛
    /// `INVALID_MODEL`（物理上矛盾）；`k < 0`、`NaN`、`Infinity` 同样抛错。
    #[wasm_bindgen(js_name = addSpring)]
    pub fn add_spring(
        &mut self,
        node: u32,
        comp: u32,
        k: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        self.inner
            .add_spring(node, comp as usize, k)
            .map_err(to_js_error)
    }

    /// 添加**线性 Link 单元**：零长度两节点、**全局坐标**下 6 个对角刚度。
    ///
    /// `k1 k2 k3` = 全局 X/Y/Z 平动刚度（**N/m**）；
    /// `k4 k5 k6` = 绕全局 X/Y/Z 的转动刚度（**N·m/rad**）。
    ///
    /// ## 语义
    ///
    /// * 两个节点通常**坐标重合**（零长度）；内核**完全不使用节点坐标**，
    ///   即 Link 的刚度与两节点相对位置无关 —— 这样避免"坐标略有差异时
    ///   局部轴翻转"的隐蔽错误。
    /// * 每个分量是一根弹簧：`F_c = k_c·(u_c2 − u_c1)`，两节点等值反号耦合；
    ///   刚体平移/转动不产生内力。
    /// * `k = 0` 表示该分量**不连接**（不是无穷大刚度）。⚠️ 若某个自由度
    ///   既没有 Link 刚度、也没有其它单元/约束提供刚度，整体矩阵会奇异
    ///   （明确报 `MATRIX_SINGULAR`）—— 这是"不连接"的直接后果。
    /// * **正负号**：转角/力矩沿全局轴右手定则，`k4..k6` 取正值；扭矩方向
    ///   由两节点相对转角 `θ2 − θ1` 的符号决定。
    /// * Link 是弹簧、**没有质量也不产生自重**：模态/时程的质量矩阵不受影响。
    ///
    /// ## 数值提示
    ///
    /// ⚠️ 用 `k = 1e15` 之类的大刚度模拟刚接会恶化整体条件数（与相邻单元
    /// 刚度差太多），求解精度与迭代法收敛都会受损。经验上弹性连接刚度与
    /// 相邻构件刚度的量级差**不建议超过 3 个数量级**；真正的刚接请直接
    /// **共用节点**（固结），不要用大刚度 Link。
    ///
    /// ## 端力导出
    ///
    /// `solveStatic().elementForces` 中 Link 给出 **12 元组**，顺序
    /// `[Fx1,Fy1,Fz1,Mx1,My1,Mz1,Fx2,Fy2,Fz2,Mx2,My2,Mz2]`，全部为**全局分量**，
    /// 符号与其它单元一致（节点作用在单元上的力）；节点2 一侧与节点1 等值反号。
    #[wasm_bindgen(js_name = addLink)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_link(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
        k5: f64,
        k6: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let el = Link::new(id, n1, n2, [k1, k2, k3, k4, k5, k6]);
        // 早失败：负刚度 / NaN / Infinity 在 addLink 时就报 INVALID_MODEL
        el.validate().map_err(to_js_error)?;
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// **影响线**：单位荷载沿 `path` 移动时，若干响应量随位置的变化。
    ///
    /// 对每个路径结点 `path[k]`，在全局自由度分量 `comp` 上施加
    /// `sign·1.0` 的集中荷载，解一次线性问题并提取 `responses`。
    /// 刚度矩阵只**装配 + 分解一次**，每个路径位置只做一次前代/回代
    /// （内核 `influence` 模块文档有完整的性能边界说明）。
    ///
    /// ## 参数
    ///
    /// * `path` —— `Uint32Array`，移动单位荷载经过的结点序列（不能为空）；
    /// * `comp` —— 施加的全局自由度分量（`0..ndf`；2D 框架竖向荷载用 `1`）；
    /// * `sign` —— 单位荷载符号（竖向向下取 `-1.0`，全局 y 向上为正）；
    /// * `responses` —— 响应对象数组，元素形如：
    ///   ```js
    ///   { kind: 'displacement', node, comp }  // 结点位移分量
    ///   { kind: 'reaction',     node, comp }  // 支座反力分量
    ///   { kind: 'endForce',     element, index } // 单元局部端力分量
    ///   ```
    ///   端力符号见内核 `analysis::ElementForces`（2D 框架左单元 `index = 5`
    ///   是右端截面正弯矩）。
    /// * `gravity` —— 可选，自重基准（`m/s²`）。省略 / `undefined` → `0`。
    ///   `gravity ≠ 0` 时每个位置的响应 = **自重态 + 单位荷载响应**；
    ///   纯影响线传 0（见内核 `influence` 模块文档"gravity 语义"）。
    ///
    /// ## 返回
    ///
    /// `InfluenceLine[]`（当前实现恒为单元素；`values[k]` 是长度为
    /// `responses.length` 的 `Float64Array`，`stations[k]` 是加载结点；
    /// 另附 `factorizations`（恒为 1）与 `substitutions`（= 路径点数）作为
    /// 分解复用的性能证据）。
    ///
    /// ## 错误（带稳定错误码的 JS 异常）
    ///
    /// 空路径 / `sign` 非有限 → `INVALID_MODEL`；`comp` 越界 / 端力下标越界 →
    /// `DIMENSION_MISMATCH`；未知结点 → `UNKNOWN_NODE`；未知单元 →
    /// `UNKNOWN_ELEMENT`；响应对象缺字段 / 未知 `kind` → `INVALID_MODEL`。
    ///
    /// ⚠️ 只对**线性**问题有效；非线性模型请逐位置重做非线性求解（不支持）。
    #[wasm_bindgen(js_name = solveInfluenceLines)]
    pub fn solve_influence_lines_js(
        &self,
        path: &[u32],
        comp: u32,
        sign: f64,
        responses: JsValue,
        gravity: Option<f64>,
    ) -> Result<JsValue, wasm_bindgen::JsError> {
        // 可选参数：JS 省略 / undefined / null → None → 0
        let gravity = gravity.unwrap_or(0.0);
        let responses = parse_influence_responses(&responses)?;
        let request = fem_core::influence::InfluenceRequest {
            path: path.to_vec(),
            comp: comp as usize,
            sign,
            responses,
        };
        let (lines, stats) =
            fem_core::influence::solve_influence_lines_with_stats(&self.inner, gravity, &request)
                .map_err(to_js_error)?;
        Ok(influence_lines_to_js(&lines, stats))
    }

    /// **移动荷载包络**：一列车沿 `path` 逐个结点前进，逐响应取最大/最小值。
    ///
    /// 第 `k` 个行进位置把车辆 `j`（`convoy[j] = [结点偏移, 幅值]`）放在
    /// `path[k + offset_j]`，幅值 `sign·magnitude_j`；越界车辆被忽略并计入
    /// `truncatedPositions`。刚度矩阵只**装配 + 分解一次**。
    ///
    /// ## 参数
    ///
    /// * `path` —— `Uint32Array`，列车前进经过的结点序列；
    /// * `comp` / `sign` —— 同 [`Self::solve_influence_lines_js`]；
    /// * `convoy` —— `[结点偏移, 幅值]` 二元数组的数组，例如 2 辆车相距 2 个
    ///   结点、各 1 N：`[[0, 1], [2, 1]]`；
    /// * `responses` —— 同 [`Self::solve_influence_lines_js`]；
    /// * `gravity` —— 可选自重基准（省略 / `undefined` → `0`）。
    ///
    /// ## 返回
    ///
    /// `MovingLoadEnvelope`：
    /// * `max` / `min` —— `Float64Array`，逐响应极值（含符号；含自重基准）；
    /// * `maxAt` / `minAt` —— `Uint32Array`，取到极值时**第一辆车**所在结点
    ///   （并列时返回第一个严格更优的位置，浮点并列可能落在任一并列位置）；
    /// * `stations` / `values` —— 实际参与包络的每个行进位置及其响应向量
    ///   （诊断用；与 `max`/`min` 同一次求解）；
    /// * `truncatedPositions` —— 至少一辆车越出路径末端的位置数；
    /// * `factorizations` / `substitutions` —— 分解次数（恒为 1）与回代次数
    ///   （= 参与包络的行进位置数），性能证据。
    ///
    /// ## 错误
    ///
    /// 同影响线；另外 `convoy` 为空、`convoy` 元素不是 `[offset, magnitude]`
    /// 二元组、幅值非有限、**所有车辆在所有位置都越界** → `INVALID_MODEL`。
    ///
    /// ⚠️ 只对**线性**问题有效（原因同影响线）。
    #[wasm_bindgen(js_name = solveMovingEnvelope)]
    pub fn solve_moving_envelope_js(
        &self,
        path: &[u32],
        comp: u32,
        sign: f64,
        convoy: JsValue,
        responses: JsValue,
        gravity: Option<f64>,
    ) -> Result<JsValue, wasm_bindgen::JsError> {
        let gravity = gravity.unwrap_or(0.0);
        let convoy = parse_convoy(&convoy)?;
        let responses = parse_influence_responses(&responses)?;
        let request = fem_core::influence::MovingLoadRequest {
            path: path.to_vec(),
            comp: comp as usize,
            sign,
            convoy,
            responses,
        };
        let (envelope, stats) =
            fem_core::influence::solve_moving_envelope_with_stats(&self.inner, gravity, &request)
                .map_err(to_js_error)?;
        Ok(moving_envelope_to_js(&envelope, stats))
    }
}

// ===========================================================================
// 影响线 / 移动荷载包络：JS 对象 ⇄ 内核结构的转换
// ===========================================================================

/// 读一个 JS 对象的字段（缺失 / 反射失败 → `INVALID_MODEL`）。
fn js_field(obj: &JsValue, key: &str, what: &str) -> Result<JsValue, wasm_bindgen::JsError> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key)).map_err(|_| {
        wasm_bindgen::JsError::new(&format!(
            "[INVALID_MODEL] {what} 缺少字段 \"{key}\"（应为数字 / 字符串）"
        ))
    })
}

/// 读一个非负整数字段（`node` / `comp` / `element` / `index` / 偏移）。
fn js_u32_field(obj: &JsValue, key: &str, what: &str) -> Result<u32, wasm_bindgen::JsError> {
    let v = js_field(obj, key, what)?;
    let f = v.as_f64().ok_or_else(|| {
        wasm_bindgen::JsError::new(&format!(
            "[INVALID_MODEL] {what}.\"{key}\" 必须是数字（非负整数）"
        ))
    })?;
    if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || f > u32::MAX as f64 {
        return Err(wasm_bindgen::JsError::new(&format!(
            "[INVALID_MODEL] {what}.\"{key}\" 必须是非负整数，实际 {f}"
        )));
    }
    Ok(f as u32)
}

/// 解析 `responses` 小对象数组 → 内核响应描述。
fn parse_influence_responses(
    v: &JsValue,
) -> Result<Vec<fem_core::influence::InfluenceResponse>, wasm_bindgen::JsError> {
    use fem_core::influence::InfluenceResponse;
    if !js_sys::Array::is_array(v) {
        return Err(wasm_bindgen::JsError::new(
            "[INVALID_MODEL] responses 必须是数组（元素为 { kind, ... } 小对象）",
        ));
    }
    let arr = js_sys::Array::from(v);
    let mut out = Vec::with_capacity(arr.length() as usize);
    for i in 0..arr.length() {
        let obj = arr.get(i);
        if obj.is_null() || obj.is_undefined() || !obj.is_object() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] responses[{i}] 必须是对象"
            )));
        }
        let what = format!("responses[{i}]");
        let kind_val = js_field(&obj, "kind", &what)?;
        let kind = kind_val.as_string().ok_or_else(|| {
            wasm_bindgen::JsError::new(&format!("[INVALID_MODEL] {what}.kind 必须是字符串"))
        })?;
        let r = match kind.as_str() {
            "displacement" => InfluenceResponse::Displacement {
                node: js_u32_field(&obj, "node", &what)?,
                comp: js_u32_field(&obj, "comp", &what)? as usize,
            },
            "reaction" => InfluenceResponse::Reaction {
                node: js_u32_field(&obj, "node", &what)?,
                comp: js_u32_field(&obj, "comp", &what)? as usize,
            },
            "endForce" => InfluenceResponse::EndForce {
                element: js_u32_field(&obj, "element", &what)?,
                index: js_u32_field(&obj, "index", &what)? as usize,
            },
            other => {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] {what}.kind = \"{other}\" 未知：只支持 \
                     \"displacement\" / \"reaction\" / \"endForce\""
                )))
            }
        };
        out.push(r);
    }
    Ok(out)
}

/// 解析 `convoy`：`[[结点偏移, 幅值], ...]`。
fn parse_convoy(v: &JsValue) -> Result<Vec<(usize, f64)>, wasm_bindgen::JsError> {
    if !js_sys::Array::is_array(v) {
        return Err(wasm_bindgen::JsError::new(
            "[INVALID_MODEL] convoy 必须是数组（元素为 [结点偏移, 幅值] 二元组）",
        ));
    }
    let arr = js_sys::Array::from(v);
    let mut out = Vec::with_capacity(arr.length() as usize);
    for i in 0..arr.length() {
        let pair = arr.get(i);
        if !js_sys::Array::is_array(&pair) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] convoy[{i}] 必须是 [结点偏移, 幅值] 二元数组"
            )));
        }
        let pair = js_sys::Array::from(&pair);
        if pair.length() != 2 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] convoy[{i}] 长度必须是 2（[结点偏移, 幅值]），实际 {}",
                pair.length()
            )));
        }
        let what = format!("convoy[{i}]");
        // 数组元素用 `Array::get` 读取
        let off_v = pair.get(0);
        let mag_v = pair.get(1);
        let off_f = off_v.as_f64().ok_or_else(|| {
            wasm_bindgen::JsError::new(&format!("[INVALID_MODEL] {what}[0]（结点偏移）必须是数字"))
        })?;
        if !off_f.is_finite() || off_f < 0.0 || off_f.fract() != 0.0 || off_f > u32::MAX as f64 {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] {what}[0]（结点偏移）必须是非负整数，实际 {off_f}"
            )));
        }
        let mag = mag_v.as_f64().ok_or_else(|| {
            wasm_bindgen::JsError::new(&format!("[INVALID_MODEL] {what}[1]（幅值）必须是数字"))
        })?;
        out.push((off_f as usize, mag));
    }
    Ok(out)
}

/// 影响线数组 → `InfluenceLine[]`（`values` 为 `Float64Array[]`，`stations` 为 `Uint32Array`）。
fn influence_lines_to_js(
    lines: &[fem_core::influence::InfluenceLine],
    stats: fem_core::influence::SolveStats,
) -> JsValue {
    let out = js_sys::Array::new();
    for line in lines {
        let obj = js_sys::Object::new();
        let values = js_sys::Array::new();
        for v in &line.values {
            values.push(&Float64Array::from(&v[..]));
        }
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("values"), &values);
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("stations"),
            &Uint32Array::from(&line.stations[..]),
        );
        // 性能证据：刚度矩阵分解次数（恒为 1）与回代次数（= 路径点数）
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("factorizations"),
            &JsValue::from_f64(stats.factorizations as f64),
        );
        let _ = js_sys::Reflect::set(
            &obj,
            &JsValue::from_str("substitutions"),
            &JsValue::from_f64(stats.substitutions as f64),
        );
        out.push(&obj);
    }
    out.into()
}

/// 移动荷载包络 → JS 对象（camelCase 字段，与其它结果对象一致）。
fn moving_envelope_to_js(
    env: &fem_core::influence::MovingLoadEnvelope,
    stats: fem_core::influence::SolveStats,
) -> JsValue {
    let obj = js_sys::Object::new();
    let values = js_sys::Array::new();
    for v in &env.values {
        values.push(&Float64Array::from(&v[..]));
    }
    let set = |key: &str, v: &JsValue| {
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(key), v);
    };
    set("max", &Float64Array::from(&env.max[..]).into());
    set("min", &Float64Array::from(&env.min[..]).into());
    set("maxAt", &Uint32Array::from(&env.max_at[..]).into());
    set("minAt", &Uint32Array::from(&env.min_at[..]).into());
    set("stations", &Uint32Array::from(&env.stations[..]).into());
    set("values", &values.into());
    set(
        "truncatedPositions",
        &JsValue::from_f64(env.truncated_positions as f64),
    );
    // 性能证据：分解次数（恒为 1）与回代次数（= 参与包络的行进位置数）
    set(
        "factorizations",
        &JsValue::from_f64(stats.factorizations as f64),
    );
    set(
        "substitutions",
        &JsValue::from_f64(stats.substitutions as f64),
    );
    obj.into()
}

/// 静力线性分析结果。
///
/// 注意：`js_sys::Float64Array` 不是 `Copy`，所以字段必须私有、
/// 通过 `#[wasm_bindgen(getter)]` 方法暴露（`Float64Array` 是 `Clone`，可以安全克隆）。
/// P-Δ 二阶分析结果。
///
/// 与 [`StaticResult`] 对齐（位移/反力/弹簧力/端力），另加迭代诊断。
/// 端力口径同线性路径（局部坐标，`frame3d` 12 元组）。
#[wasm_bindgen]
pub struct PDeltaResultJs {
    displacements: Float64Array,
    reactions: Float64Array,
    spring_forces: Float64Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    element_ids: Uint32Array,
    iterations: u32,
    converged: bool,
    near_critical: bool,
    iteration_history: Float64Array,
}

#[wasm_bindgen]
impl PDeltaResultJs {
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn reactions(&self) -> Float64Array {
        self.reactions.clone()
    }
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> Float64Array {
        self.spring_forces.clone()
    }
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn element_forces(&self) -> Float64Array {
        self.element_forces.clone()
    }
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }

    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }
    /// Newton 迭代次数（P-Δ 的几何刚度回代轮数）。
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    /// 是否收敛；false 时位移是最后一轮值，**不能当平衡解用**。
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }
    /// 是否接近临界荷载（迭代发散趋势或位移放大过大）。
    #[wasm_bindgen(getter, js_name = nearCritical)]
    pub fn near_critical(&self) -> bool {
        self.near_critical
    }
    /// 每轮迭代的位移相对变化（诊断用，长度 = iterations）。
    #[wasm_bindgen(getter, js_name = iterationHistory)]
    pub fn iteration_history(&self) -> Float64Array {
        self.iteration_history.clone()
    }
}

#[wasm_bindgen]
pub struct StaticResult {
    displacements: Float64Array,
    reactions: Float64Array,
    /// 弹簧支座反力（结构作用于地面，仅弹簧自由度非零）；与 reactions 反号。
    spring_forces: Float64Array,
    /// MPC 约束力（仅从自由度非零）；见内核 `LinearResult::mpc_forces`。
    mpc_forces: Float64Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    /// 逐单元局部端位移（扁平；与 `element_forces` 同 offsets 结构）
    element_end_displacements: Float64Array,
    element_end_displacement_offsets: Uint32Array,
    element_ids: Uint32Array,
    mass: Float64Array,
    /// 被零刚度自动约束的全局自由度（P4.1/P4.2 纯板/纯膜）
    auto_constrained: Uint32Array,
    /// P4.2 自动生成的结点局部基对应的结点号（`Uint32Array`；轴对齐/无板时为空）
    auto_local_axis_nodes: Uint32Array,
    /// P4.2 自动结点局部基（`Float64Array`，每个结点 9 个：行主序 e1/e2/e3）
    auto_local_axes: Float64Array,
    n_dofs: u32,
    n_system_dofs: u32,
}

#[wasm_bindgen]
impl StaticResult {
    /// 全局位移
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }

    /// 约束反力
    #[wasm_bindgen(getter)]
    pub fn reactions(&self) -> Float64Array {
        self.reactions.clone()
    }

    /// **逐单元局部端力**（按单元顺序拼接的 `Float64Array`，与 `elementIds` 一一对应）。
    ///
    /// 第 `i` 个单元的端力 = `elementForces.slice(offsets[i], offsets[i+1])`，
    /// 长度 = 该单元局部自由度数，顺序与内核 `Element::local_u` 一致。
    ///
    /// **符号约定**：局部端力 = **节点作用在单元上的力/力矩**
    /// （与内核 `f_int = K·u − f_equiv` 同号）；单元作用在节点上的力取其相反数。
    ///
    /// 分量含义：
    /// * `addFrame2D` → 6 元组 `[N1, V1, M1, N2, V2, M2]`（局部 `[u,v,θ]×2`）；
    ///   轴力 `N = −local[0]`（拉为正），左端弯矩图值 `M = −local[2]`、右端 `+local[5]`；
    /// * `addFrame3D` → 12 元组（局部 `[u,v,w,rx,ry,rz]×2`）；轴力 `N = −local[0]`，
    ///   扭矩 `T = −local[3]`；
    /// * `addTruss*` / 壳 / 实体 / 共旋单元 → 全局节点分量下的端力（无局部转角坐标）。
    ///
    /// 详细分量表见 `fem_core::analysis::ElementForces`。
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn element_forces(&self) -> Float64Array {
        self.element_forces.clone()
    }

    /// 端力偏移量（`Uint32Array`，长度 = 单元数 + 1，首元素恒为 0）。
    ///
    /// 第 `i` 个单元的端力区间为 `[offsets[i], offsets[i+1])`。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }

    /// **逐单元局部端位移**（按单元顺序拼接的 `Float64Array`，与 `elementIds`
    /// 一一对应；区间用 `elementEndDisplacementOffsets` 切分）。
    ///
    /// 对 `addFrame2D` / `addFrame3D` 是**局部坐标**下的构件端面位移/转角
    /// （6 / 12 元组，顺序同 `elementForces`）；**被端部释放的自由度上是回代
    /// 得到的真实端部位移 `u_b`**（`K_bb·u_b = f_b − K_ba·u_a`），与
    /// `elementForces` 上"释放端力恒为 0"严格配套。
    ///
    /// ⚠️ **画变形图/内力图请用它，不要用 `displacements` 的铰接节点自由度**：
    /// 被释放的节点自由度不进入方程组，`displacements` 上恒为 0；铰接节点两侧
    /// 构件各有独立端部转角（例如简支梁端部的真实转角就在这里）。
    ///
    /// 对没有局部转角坐标的单元（桁架/共旋/壳/实体）是**全局节点分量**的节点
    /// 位移（与 `displacements` 在该单元自由度上的分量相同）。
    #[wasm_bindgen(getter, js_name = elementEndDisplacements)]
    pub fn element_end_displacements(&self) -> Float64Array {
        self.element_end_displacements.clone()
    }

    /// 端位移偏移量（`Uint32Array`，长度 = 单元数 + 1，首元素恒为 0）。
    ///
    /// 第 `i` 个单元的端位移区间为 `[offsets[i], offsets[i+1])`，与
    /// `elementForceOffsets` 通常相同（同一单元的自由度数）。
    #[wasm_bindgen(getter, js_name = elementEndDisplacementOffsets)]
    pub fn element_end_displacement_offsets(&self) -> Uint32Array {
        self.element_end_displacement_offsets.clone()
    }

    /// 单元编号（`Uint32Array`，顺序与 `Model::elements` 一致）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }

    /// 集中质量（后续动力分析用）
    #[wasm_bindgen(getter)]
    pub fn mass(&self) -> Float64Array {
        self.mass.clone()
    }

    /// **被内核零刚度自动约束的全局自由度**（`Uint32Array`，升序；P4.1）。
    ///
    /// 这些**不是**用户显式加的支座：它们是相邻 `addPlate4` / `addMembrane4`
    /// 声明无刚度、装配后 `diag(K) == 0`、无弹簧/MPC、且没有外荷载/等效荷载的
    /// 全局分量。内核按隐式固定为 0 处理，反力口径与显式支座相同。
    /// 全局自由度编号 `d = nodeIndex * ndf + comp`（`nodeIndex` 从 0 开始）。
    #[wasm_bindgen(getter, js_name = autoConstrained)]
    pub fn auto_constrained(&self) -> Uint32Array {
        self.auto_constrained.clone()
    }

    /// **P4.2 自动结点局部基的结点号**（`Uint32Array`；轴对齐/无板模型为空）。
    #[wasm_bindgen(getter, js_name = autoLocalAxisNodes)]
    pub fn auto_local_axis_nodes(&self) -> Uint32Array {
        self.auto_local_axis_nodes.clone()
    }

    /// **P4.2 自动结点局部基**（`Float64Array`，每个结点 9 个：行主序 e1/e2/e3）。
    ///
    /// 只有**倾斜**纯板/纯膜的结点会生成（轴对齐面局部基 = 全局轴，不登记）。
    /// 与 [`Self::auto_constrained`] 配套：倾斜结点的约束分量号 `d % ndf`
    /// 按这里的局部基解释（局部 `0/1/2` = 面内 `e1/e2`/法向）。
    #[wasm_bindgen(getter, js_name = autoLocalAxes)]
    pub fn auto_local_axes(&self) -> Float64Array {
        self.auto_local_axes.clone()
    }

    /// 总自由度数（模型级）
    #[wasm_bindgen(getter, js_name = nDofs)]
    pub fn n_dofs(&self) -> u32 {
        self.n_dofs
    }

    /// 实际进入方程组的自由度个数（= 总自由度数 − 端部释放/无人使用的自由度）
    #[wasm_bindgen(getter, js_name = nSystemDofs)]
    pub fn n_system_dofs(&self) -> u32 {
        self.n_system_dofs
    }

    ///
    /// 平动分量单位 N，转动分量单位 N·m。
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> Float64Array {
        self.spring_forces.clone()
    }

    /// **MPC 约束力**（长度 = `nDofs`；仅**从自由度**非零，无 MPC 时全零）。
    ///
    /// 从自由度被消元，它的节点平衡由约束力维持：
    ///
    /// ```text
    ///   Q_s = Σ f_int[s] + k_s·u_s − F_applied[s]
    /// ```
    ///
    /// 符号：**约束作用在从自由度节点上的力**，沿该自由度正方向为正
    /// （与 `springForces` 同口径）。它是**内力**，不要和 `reactions`（支座反力）
    /// 一起求和核对整体平衡 —— 只有支座反力之和才等于 `−ΣF`。
    ///
    /// 详细推导见内核 `fem_core::mpc` 模块文档 §3。
    #[wasm_bindgen(getter, js_name = mpcForces)]
    pub fn mpc_forces(&self) -> Float64Array {
        self.mpc_forces.clone()
    }
}

/// 把内核错误映射为带稳定错误码的 JS 异常。
/// 解析闭式时间序列：`const`（a=值）｜`linear`（a=初值, b=斜率）｜
/// `trig`（a=幅值, b=周期, c=相位）。表格波形请用 `*Table` 入口。
fn closed_form_series(
    kind: &str,
    a: f64,
    b: f64,
    c: f64,
) -> Result<TimeSeries, wasm_bindgen::JsError> {
    Ok(match kind {
        "const" => TimeSeries::Constant(a),
        "linear" => TimeSeries::Linear { f0: a, slope: b },
        "trig" => TimeSeries::Trig {
            amp: a,
            period: b,
            phase: c,
        },
        other => {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] 未知时间序列类型: {other}（支持 const/linear/trig；\
                 表格波形请用 addPatternTable / setGroundMotionTable）"
            )))
        }
    })
}

fn to_js_error(e: fem_core::FemError) -> wasm_bindgen::JsError {
    wasm_bindgen::JsError::new(&format!("[{}] {e}", e.code()))
}

/// P4.2 自动结点局部基的扁平化：每个结点 9 个（行主序 `e1/e2/e3`）。
fn auto_axes_flat(axes: &[fem_core::analysis::AutoLocalAxis]) -> Vec<f64> {
    let mut out = Vec::with_capacity(axes.len() * 9);
    for a in axes {
        for row in &a.axes {
            out.extend_from_slice(row);
        }
    }
    out
}

/// 校验集中荷载的作用点：节点必须存在、分量必须 `< ndf`。
///
/// 复用内核 [`fem_core::model::Model::dof_ref_index`] 的统一校验口径：
/// 未知节点 → `UNKNOWN_NODE`；分量越界 → `DIMENSION_MISMATCH`。
fn check_load_dof(model: &Model, node: u32, comp: u32) -> Result<(), wasm_bindgen::JsError> {
    model
        .dof_ref_index(fem_core::model::DofRef::new(node, comp as usize))
        .map(|_| ())
        .map_err(to_js_error)
}

/// 校验集中荷载数值必须有限（NaN / ±Infinity → `INVALID_MODEL`）。
///
/// 非有限荷载进了装配只会得到 NaN 结果或误导性的奇异报错；在施加时就拦住。
fn check_load_value(node: u32, comp: u32, value: f64) -> Result<(), wasm_bindgen::JsError> {
    if value.is_finite() {
        return Ok(());
    }
    Err(wasm_bindgen::JsError::new(&format!(
        "[INVALID_MODEL] 节点 {node} 分量 {comp} 的集中荷载必须是有限值，实际 {value}"
    )))
}

/// `setHex8FacePressure` / `setTet4FacePressure` 的公共实现（按 `id` 找单元，
/// 面编号/面数/退化面由内核 `Element::set_face_pressure` 校验）。
impl FemModel {
    fn set_face_pressure_impl(
        &mut self,
        api: &str,
        id: u32,
        face: u32,
        q: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        if !q.is_finite() {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[INVALID_MODEL] {api}: 面 {face} 的压力 q = {q} 必须是有限值"
            )));
        }
        if !self.inner.elements.iter().any(|e| e.id() == id) {
            return Err(wasm_bindgen::JsError::new(&format!(
                "[UNKNOWN_ELEMENT] {api}: 未知单元 {id}"
            )));
        }
        self.inner
            .set_element_face_pressure(id, face as usize, q)
            .map_err(to_js_error)
    }
}

/// 内核**能力边界**的显式报错（不静默忽略参数）。
fn unsupported(what: &str, hint: &str) -> wasm_bindgen::JsError {
    wasm_bindgen::JsError::new(&format!("[NOT_IMPLEMENTED] {what}；{hint}"))
}

/// 给普通 JS 对象设置一个驼峰字段（失败时转成 JsError，不 panic）。
fn js_set(obj: &js_sys::Object, key: &str, value: &JsValue) -> Result<(), wasm_bindgen::JsError> {
    js_sys::Reflect::set(obj, &JsValue::from_str(key), value)
        .map(|_| ())
        .map_err(|e| wasm_bindgen::JsError::new(&format!("设置 JS 字段 {key} 失败：{e:?}")))
}

/// 把一个实体应力点写成普通 JS 对象（驼峰字段，见 `solidStresses` 文档）。
fn solid_stress_point_to_js(
    p: &fem_core::SolidStressPoint,
) -> Result<JsValue, wasm_bindgen::JsError> {
    let obj = js_sys::Object::new();
    js_set(&obj, "xi", &JsValue::from_f64(p.xi))?;
    js_set(&obj, "eta", &JsValue::from_f64(p.eta))?;
    js_set(&obj, "zeta", &JsValue::from_f64(p.zeta))?;
    let sigma = js_sys::Array::new();
    for v in p.sigma {
        sigma.push(&JsValue::from_f64(v));
    }
    js_set(&obj, "sigma", sigma.as_ref())?;
    js_set(&obj, "vonMises", &JsValue::from_f64(p.von_mises))?;
    // P5.2b：塑性内变量。线弹性单元（hex8/tet4）没有内变量 → null / false；
    // hex8_j2 输出等效塑性应变，`plastic = εp > 0`（弹性点 vs 已屈服点）。
    match p.equivalent_plastic_strain {
        Some(ep) => {
            js_set(&obj, "equivalentPlasticStrain", &JsValue::from_f64(ep))?;
            js_set(&obj, "plastic", &JsValue::from_bool(ep > 0.0))?;
        }
        None => {
            js_set(&obj, "equivalentPlasticStrain", &JsValue::NULL)?;
            js_set(&obj, "plastic", &JsValue::from_bool(false))?;
        }
    }
    Ok(obj.into())
}

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use super::*;

    /// wasm 与 native 走同一套内核：单杆解析解在两端一致。
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    /// **native 侧 P4.2b 三角板/膜 wasm 绑定冒烟**（`cargo test -p fem-wasm`）：
    ///
    /// * `addPlate3` 面压反力 = `−q·A`（一致节点力 `q·A/3`）；
    /// * `addMembrane3` + `setShellMembraneLoad` 面内反力 = `−q·A`；
    /// * `addPlate3Corotational` 进入 `solveNonlinear`（悬臂小挠度收敛到线性解）；
    /// * `addMembrane3Corotational` 几何非线性路径可用、模态路径显式拒绝；
    /// * `addPlate3` 的倾斜面自动局部基（`auto_concrete`）与水平参照一致。
    ///
    /// 结果走 `fem_core` 直接入口（`Float64Array` 只能在 wasm32 构造）；JS 侧
    /// 端到端由 `scripts/smoke-plate3-membrane3.mjs` 验证。
    #[test]
    fn tri_plate_membrane_bindings() {
        use fem_core::analysis::solve_linear;

        let (e, nu, t, l) = (200e9f64, 0.3f64, 0.1f64, 2.0f64);
        // 单个直角三角形，法向 +Z
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_node(3, 0.0, l, 0.0).unwrap();
        m.add_plate3(1, &[1, 2, 3], e, nu, t, 0.0, Some(-1000.0))
            .unwrap();
        m.add_membrane3(2, &[1, 2, 3], e, nu, t, 0.0).unwrap();
        m.set_shell_membrane_load(2, 500.0, 0.0).unwrap();
        // 三边固定（含转动），避免机构
        for n in 1..=3u32 {
            m.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let r = solve_linear(&m.inner, &m.loads).unwrap();
        let area = 0.5 * l * l;
        let rz: f64 = r.reactions.iter().skip(2).step_by(6).sum();
        let rx: f64 = r.reactions.iter().step_by(6).sum();
        assert!(
            (rz - 1000.0 * area).abs() < 1e-9 * (1000.0 * area),
            "addPlate3 面压反力合计 {rz:.6e} 应 = q·A = {:.6e}",
            1000.0 * area
        );
        assert!(
            (rx + 500.0 * area).abs() < 1e-9 * (500.0 * area),
            "addMembrane3 面内牵引反力合计 {rx:.6e} 应 = −q·A"
        );

        // 共旋三角板：悬臂末段集中力，几何非线性路径可跑通并与线性解接近
        let build = |corot: bool| {
            let mut cm = FemModel::new(6);
            for j in 0..=1u32 {
                for i in 0..=2u32 {
                    cm.add_node(j * 3 + i + 1, i as f64 * 2.0, j as f64 * 1.0, 0.0)
                        .unwrap();
                }
            }
            let mut eid = 0u32;
            for i in 0..2u32 {
                let n1 = i + 1;
                let n2 = i + 2;
                let n3 = i + 5; // 下一行（j = 1）的 i + 1 列
                let n4 = i + 4; // 下一行的 i 列
                for nodes in [[n1, n2, n3], [n1, n3, n4]] {
                    eid += 1;
                    if corot {
                        cm.add_plate3_corotational(eid, &nodes, e, nu, 0.2, 0.0, None)
                            .unwrap();
                    } else {
                        cm.add_plate3(eid, &nodes, e, nu, 0.2, 0.0, None).unwrap();
                    }
                }
            }
            for j in 0..=1u32 {
                cm.fix_node(1 + j * 3, &[0, 1, 2, 3, 4, 5]).unwrap();
                cm.add_load(3 + j * 3, 2, -50.0).unwrap();
            }
            cm
        };
        let lin = build(false);
        let co = build(true);
        let r_lin = solve_linear(&lin.inner, &lin.loads).unwrap();
        let opts = fem_core::nonlinear::NonlinearOptions {
            load_steps: 2,
            max_iter: 30,
            ..Default::default()
        };
        let r_co =
            fem_core::nonlinear::solve_static_nonlinear(&co.inner, &co.loads, &opts).unwrap();
        assert!(r_co.converged);
        let scale = r_lin
            .displacements
            .iter()
            .fold(0.0f64, |a, v| a.max(v.abs()));
        // tip = 节点 6（j=1、i=2），pos = 5 → dof = 5*6 + 2
        let dof = 5 * 6 + 2;
        assert!(
            (r_co.displacements[dof] - r_lin.displacements[dof]).abs() <= 1e-2 * scale,
            "小挠度共旋三角板应接近线性解（非线性 vs 线性差 {:.3e}）",
            (r_co.displacements[dof] - r_lin.displacements[dof]).abs()
        );

        // 共旋三角膜：几何非线性路径可用；模态显式拒绝（消息点名共旋）
        let mut cm = FemModel::new(6);
        cm.add_node(1, 0.0, 0.0, 0.0).unwrap();
        cm.add_node(2, 1.0, 0.0, 0.0).unwrap();
        cm.add_node(3, 0.0, 1.0, 0.0).unwrap();
        cm.add_membrane3_corotational(1, &[1, 2, 3], e, nu, t, 0.0)
            .unwrap();
        let err = fem_core::modal::solve_modal(
            &cm.inner,
            &fem_core::modal::ModalOptions {
                num_modes: 2,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), "NOT_IMPLEMENTED", "应显式拒绝：{err}");
        assert!(err.to_string().contains("共旋"), "消息应点名共旋：{err}");
    }

    /// **native 侧 P5.1 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
    ///
    /// * `addHex8` / `addTet4` 的结尾 `density` 参数确实落到集中质量
    ///   （Σm = ρV，density = 0 → 无质量）；
    /// * 通过 wasm 绑定构造的实体单元，内核 `Model::solid_stresses` 给出
    ///   单轴拉伸的精确应力（σzz = F/A，横向 ≈ 0）。
    ///
    /// 这里不碰 `js_sys::Array`（只能在 wasm32 里用）；JS 侧的数组/驼峰字段
    /// 由 `scripts/smoke-solid.mjs` 端到端验证。
    #[test]
    fn solid_binding_density_and_stress() {
        let (e, nu, a) = (200e9f64, 0.3f64, 1.0f64);
        let rho = 7850.0f64;
        let pts = [
            [0.0, 0.0, 0.0],
            [a, 0.0, 0.0],
            [a, a, 0.0],
            [0.0, a, 0.0],
            [0.0, 0.0, a],
            [a, 0.0, a],
            [a, a, a],
            [0.0, a, a],
        ];
        let build = |density: f64| -> FemModel {
            let mut m = FemModel::new(3);
            for (i, p) in pts.iter().enumerate() {
                m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
            }
            m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, density)
                .unwrap();
            for n in 1..=4u32 {
                m.fix_node(n, &[2]).unwrap();
            }
            m.fix_node(1, &[0, 1]).unwrap();
            m.fix_node(2, &[1]).unwrap();
            let force = 1.0e6; // σzz = F/A = 1 MPa
            for n in 5..=8u32 {
                m.add_load(n, 2, force / 4.0).unwrap();
            }
            m
        };

        let m = build(rho);
        let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        // 质量：每个平动方向的分量之和 = ρV = 7850×1（每个自由度分到 ρV/8）
        let total_mass: f64 = r.mass.iter().step_by(3).sum();
        let rel = (total_mass - rho * a * a * a).abs() / (rho * a * a * a);
        assert!(
            rel < 1e-12,
            "hex8 质量 {total_mass} vs ρV {}",
            rho * a * a * a
        );
        // 应力：σzz = 1 MPa，σxx/σyy ≈ 0
        let s = m.inner.solid_stresses(&r.displacements).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].kind.as_str(), "hex8");
        assert_eq!(s[0].points.len(), 8);
        assert!(
            (s[0].centroid.sigma[2] - 1.0e6).abs() / 1.0e6 < 1e-9,
            "σzz = {}",
            s[0].centroid.sigma[2]
        );
        assert!(
            s[0].centroid.sigma[0].abs() < 1e-3 && s[0].centroid.sigma[1].abs() < 1e-3,
            "横向应力应 ≈ 0：{:?}",
            s[0].centroid.sigma
        );

        // density = 0 → 无质量（刚度不变）
        let m0 = build(0.0);
        let r0 = fem_core::analysis::solve_linear(&m0.inner, &m0.loads).unwrap();
        assert!(r0.mass.iter().all(|&v| v == 0.0), "density=0 时质量应全 0");

        // tet4：density 参数落到 ρV（V = 1/6）
        let mut t = FemModel::new(3);
        for (i, p) in [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
            .iter()
            .enumerate()
        {
            t.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        t.add_tet4(1, &[1, 2, 3, 4], e, nu, 3000.0).unwrap();
        for n in 1..=4u32 {
            t.fix_node(n, &[0, 1, 2]).unwrap();
        }
        let rt = fem_core::analysis::solve_linear(&t.inner, &t.loads).unwrap();
        let total: f64 = rt.mass.iter().step_by(3).sum();
        let expect = 3000.0 * a * a * a / 6.0;
        assert!(
            (total - expect).abs() / expect < 1e-12,
            "tet4 质量 {total} vs ρV {expect}"
        );
        let st = t.inner.solid_stresses(&rt.displacements).unwrap();
        assert_eq!(st[0].kind.as_str(), "tet4");
        assert_eq!(st[0].points.len(), 1);
        assert_eq!(st[0].points[0].xi, 0.25);
    }

    /// **native 侧 P5.2 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
    ///
    /// * `addHex8TL`：零构形线性静力与 `addHex8` 一致，非线性静力给出大挠度；
    /// * `setHex8FacePressure` / `setTet4FacePressure`：合力 = `q·A` 沿外法向；
    /// * `setSolidTemperature`：全约束 `σ = −E·α·Δt/(1−2ν)`；
    /// * `addRigidLink`：两段框架刚接 = 连续梁；
    /// * 错误码：未知单元 `UNKNOWN_ELEMENT`、梯度 `INVALID_MODEL`。
    ///
    /// JS 侧的端到端由 `scripts/smoke-solid-p52.mjs` 验证（`solidStresses` 等
    /// JS 数组/驼峰字段只能在 wasm32 里构造）。
    #[test]
    fn solid_p52_bindings() {
        let (e, nu) = (200e9f64, 0.3f64);
        let cube = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // ---- 1) hex8_tl：线性静力与 hex8 一致 ----
        let build = |tl: bool| -> FemModel {
            let mut m = FemModel::new(3);
            for (i, p) in cube.iter().enumerate() {
                m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
            }
            if tl {
                m.add_hex8_tl(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
                    .unwrap();
            } else {
                m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
                    .unwrap();
            }
            m.fix_node(1, &[0, 1, 2]).unwrap();
            m.fix_node(2, &[1, 2]).unwrap();
            m.fix_node(5, &[1]).unwrap();
            m.fix_node(4, &[0]).unwrap();
            m.fix_node(8, &[0]).unwrap();
            for n in [2u32, 3, 6, 7] {
                m.add_load(n, 0, 2.5e5).unwrap();
            }
            m
        };
        // 结果走内核直接入口：`solveStatic()` 返回的 Float64Array 只能在 wasm32 构造
        let m_tl = build(true);
        let m_lin = build(false);
        let r_tl = fem_core::analysis::solve_linear(&m_tl.inner, &m_tl.loads).unwrap();
        let r_lin = fem_core::analysis::solve_linear(&m_lin.inner, &m_lin.loads).unwrap();
        let u_tl = &r_tl.displacements;
        let u_lin = &r_lin.displacements;
        let scale = u_lin.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for i in 0..u_lin.len() {
            assert!(
                (u_tl[i] - u_lin[i]).abs() <= 1e-12 * scale,
                "addHex8TL 线性静力应与 hex8 一致：分量 {i}"
            );
        }

        // ---- 2) 面压力：x=1 面 1 MPa → 反力 −q·A ----
        let mut m = FemModel::new(3);
        for (i, p) in cube.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
            .unwrap();
        m.set_hex8_face_pressure(1, 6, 1.0e6).unwrap();
        for n in [1u32, 4, 5, 8] {
            m.fix_node(n, &[0]).unwrap();
        }
        m.fix_node(1, &[1, 2]).unwrap();
        m.fix_node(2, &[2]).unwrap();
        let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        let rx: f64 = r.reactions.iter().step_by(3).sum();
        assert!(
            (rx + 1.0e6).abs() < 1e-6,
            "setHex8FacePressure 面 6 反力合计 {rx:.6e} 应 = −q·A"
        );
        // tet4：面 1（斜面）合力 q·A 沿 (1,1,1)/√3
        let mut t = FemModel::new(3);
        for (i, p) in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .iter()
        .enumerate()
        {
            t.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        t.add_tet4(1, &[1, 2, 3, 4], e, nu, 0.0).unwrap();
        t.set_tet4_face_pressure(1, 1, 3.0e6).unwrap();
        for n in 1..=4u32 {
            t.fix_node(n, &[0, 1, 2]).unwrap();
        }
        let rt = fem_core::analysis::solve_linear(&t.inner, &t.loads).unwrap();
        // 反力合力 = −q·A·n̂，A = √3/2，q·A = 3e6·√3/2
        let f = 3.0e6 * 3.0f64.sqrt() / 2.0;
        for c in 0..3 {
            let sum: f64 = rt.reactions.iter().skip(c).step_by(3).sum();
            let expect = -f / 3.0f64.sqrt();
            assert!(
                (sum - expect).abs() < 1e-6 * f,
                "setTet4FacePressure 分量 {c}：{sum:.6e} vs {expect:.6e}"
            );
        }

        // ---- 3) setSolidTemperature：全约束 σ = −E·α·Δt/(1−2ν) ----
        let mut mt = FemModel::new(3);
        for (i, p) in cube.iter().enumerate() {
            mt.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        mt.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
            .unwrap();
        mt.set_solid_temperature(1, 25.0, 1.2e-5).unwrap();
        for n in 1..=8u32 {
            mt.fix_node(n, &[0, 1, 2]).unwrap();
        }
        let rt = fem_core::analysis::solve_linear(&mt.inner, &mt.loads).unwrap();
        let sigma = -e * 1.2e-5 * 25.0 / (1.0 - 2.0 * 0.3);
        // x=1 面 4 个结点的 x 反力之和 = σ·A
        let reactions = &rt.reactions;
        let rx: f64 = [2u32, 3, 6, 7]
            .iter()
            .map(|&n| reactions[(n - 1) as usize * 3])
            .sum();
        assert!(
            (rx - sigma).abs() / sigma.abs() < 1e-9,
            "setSolidTemperature 全约束反力 {rx:.6e} vs {sigma:.6e}"
        );
        // 错误码（INVALID_MODEL / UNKNOWN_ELEMENT）在内核层
        // `tests/solid_p52.rs` 与 `scripts/smoke-solid-p52.mjs` 里验证：
        // native 下 `JsError::new` 是 wasm-bindgen 导入函数，不能调用。

        // ---- 4) addRigidLink：两段框架刚接 = 连续梁 ----
        let (a, iy, iz, j) = (0.01, 1.0e-4, 1.0e-4, 2.0e-4);
        let l = 10.0;
        let p = 1.0e5;
        let mut cont = FemModel::new(6);
        cont.add_node(1, 0.0, 0.0, 0.0).unwrap();
        cont.add_node(2, l * 0.5, 0.0, 0.0).unwrap();
        cont.add_node(3, l, 0.0, 0.0).unwrap();
        for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
            cont.add_frame3d(
                id, n1, n2, e, a, iy, iz, j, false, false, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None,
            )
            .unwrap();
        }
        cont.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        cont.add_load(3, 2, -p).unwrap();
        let r_cont = fem_core::analysis::solve_linear(&cont.inner, &cont.loads).unwrap();
        let mut split = FemModel::new(6);
        split.add_node(1, 0.0, 0.0, 0.0).unwrap();
        split.add_node(2, l * 0.5, 0.0, 0.0).unwrap();
        split.add_node(3, l * 0.5, 0.0, 0.0).unwrap();
        split.add_node(4, l, 0.0, 0.0).unwrap();
        for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 3, 4)] {
            split
                .add_frame3d(
                    id, n1, n2, e, a, iy, iz, j, false, false, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None,
                )
                .unwrap();
        }
        split.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        split.add_rigid_link(2, 3).unwrap();
        split.add_load(4, 2, -p).unwrap();
        let r_split = fem_core::analysis::solve_linear(&split.inner, &split.loads).unwrap();
        // 端部竖向位移：连续梁 3 → 拆分梁 4
        let w_cont = -r_cont.displacements[(3 - 1) * 6 + 2];
        let w_split = -r_split.displacements[(4 - 1) * 6 + 2];
        assert!(
            (w_split - w_cont).abs() / w_cont < 1e-10,
            "addRigidLink 刚接悬臂：{w_split:.6e} vs 连续梁 {w_cont:.6e}"
        );

        // ---- 5) hex8_tl 非线性：粗网格悬臂大挠度（PL²/EI = 3，nx = 8）----
        // 截面 1（y）×1（z）分 1×2 个单元（8×1×2 = 16 个单元，与内核基准同网格）
        let mut nl = FemModel::new(3);
        let (nx, ny, nz) = (8usize, 1usize, 2usize);
        let nid = |i: usize, j: usize, k: usize| -> u32 {
            (1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k) as u32
        };
        for i in 0..=nx {
            for j in 0..=ny {
                for k in 0..=nz {
                    nl.add_node(
                        nid(i, j, k),
                        l * i as f64 / nx as f64,
                        j as f64,
                        k as f64 / nz as f64,
                    )
                    .unwrap();
                }
            }
        }
        let mut eid = 1u32;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let n = [
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ];
                    nl.add_hex8_tl(eid, &n, e, nu, 0.0).unwrap();
                    eid += 1;
                }
            }
        }
        let mut tip = Vec::new();
        for j in 0..=ny {
            for k in 0..=nz {
                tip.push(nid(nx, j, k));
                nl.fix_node(nid(0, j, k), &[0, 1, 2]).unwrap();
            }
        }
        let ei = e / 12.0;
        let force = 3.0 * ei / (l * l);
        for &n in &tip {
            nl.add_load(n, 2, -force / tip.len() as f64).unwrap();
        }
        // 非线性结果走内核直接入口：`NonlinearResultJs` 的 Float64Array 构造
        // 只在 wasm32 可用（native 测试不能调 js-sys 导入函数）
        let opts = fem_core::nonlinear::NonlinearOptions {
            max_iter: 20,
            load_steps: 5,
            ..Default::default()
        };
        let r = fem_core::nonlinear::solve_static_nonlinear(&nl.inner, &nl.loads, &opts).unwrap();
        assert!(r.converged, "hex8_tl 非线性应收敛");
        let disp = &r.displacements;
        let w = tip
            .iter()
            .map(|&n| -disp[(n - 1) as usize * 3 + 2])
            .sum::<f64>()
            / tip.len() as f64;
        // 内核基准（tests/solid_p52.rs，8×1×2 网格）= 4.6243 m
        assert!(
            (w - 4.6243).abs() / 4.6243 < 0.01,
            "addHex8TL 大挠度绑定：w = {w:.4e}（基准 4.6243 m）"
        );
    }

    /// **wasm32 侧 solidStresses 冒烟**：返回普通 JS 数组 + 驼峰字段，
    /// 数值与内核一致（σzz = F/A = 1 MPa）。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn solid_stresses_js_array_via_wasm_api() {
        let (e, nu, a) = (200e9f64, 0.3f64, 1.0f64);
        let pts = [
            [0.0, 0.0, 0.0],
            [a, 0.0, 0.0],
            [a, a, 0.0],
            [0.0, a, 0.0],
            [0.0, 0.0, a],
            [a, 0.0, a],
            [a, a, a],
            [0.0, a, a],
        ];
        let mut m = FemModel::new(3);
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        m.add_hex8(1, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
            .unwrap();
        for n in 1..=4u32 {
            m.fix_node(n, &[2]).unwrap();
        }
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();
        for n in 5..=8u32 {
            m.add_load(n, 2, 2.5e5).unwrap();
        }
        let r = m.solve_static().unwrap();
        let u = r.displacements().to_vec();
        let list = m.solid_stresses(&u).unwrap();
        assert_eq!(list.length(), 1);
        let obj: JsValue = list.get(0);
        let kind = js_sys::Reflect::get(&obj, &JsValue::from_str("kind")).unwrap();
        assert_eq!(kind.as_string().as_deref(), Some("hex8"));
        let points: js_sys::Array = js_sys::Reflect::get(&obj, &JsValue::from_str("points"))
            .unwrap()
            .into();
        assert_eq!(points.length(), 8);
        let p0: JsValue = points.get(0);
        let sigma: js_sys::Array = js_sys::Reflect::get(&p0, &JsValue::from_str("sigma"))
            .unwrap()
            .into();
        assert_eq!(sigma.length(), 6);
        let szz = sigma.get(2).as_f64().unwrap();
        assert!((szz - 1.0e6).abs() / 1.0e6 < 1e-9, "σzz = {szz}");
        let vm = js_sys::Reflect::get(&p0, &JsValue::from_str("vonMises"))
            .unwrap()
            .as_f64()
            .unwrap();
        assert!((vm - 1.0e6).abs() / 1.0e6 < 1e-9, "von Mises = {vm}");
        let centroid: JsValue = js_sys::Reflect::get(&obj, &JsValue::from_str("centroid")).unwrap();
        let cxi = js_sys::Reflect::get(&centroid, &JsValue::from_str("xi"))
            .unwrap()
            .as_f64()
            .unwrap();
        assert_eq!(cxi, 0.0);
    }

    /// **native 侧 P5.2b `addHex8J2` 绑定冒烟**（`cargo test -p fem-wasm`）：
    ///
    /// * `addHex8J2` 的材料参数（E/ν/fy/H/density）正确映射到内核单元；
    /// * 进入 `solveNonlinear` 收敛，`solidStresses` 给出 `equivalentPlasticStrain`；
    /// * 线性静力 / 模态路径显式 `NOT_IMPLEMENTED` 并点名 `hex8_j2`；
    /// * 与 `hex8_tl` 混用显式拒绝。
    ///
    /// 结果走 `fem_core` 直接入口（JS 数组只能在 wasm32 构造）；JS 侧端到端由
    /// `scripts/smoke-solid-p52b.mjs` 验证。
    #[test]
    fn solid_p52b_bindings() {
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        let (e, nu, fy, h) = (200e9f64, 0.3f64, 235e6f64, 2e9f64);
        let mut m = FemModel::new(3);
        for (i, p) in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .iter()
        .enumerate()
        {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        // h 与 density 是 Option，本用例显式给出；再建一个省略中间参数的用例。
        m.add_hex8_j2(
            1,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            e,
            nu,
            fy,
            Some(h),
            Some(7850.0),
        )
        .unwrap();
        // 参数校验（fy ≤ 0 / 非 8 结点 → INVALID_MODEL）由核心入口覆盖
        // （`Model::add_hex8_j2` 的早校验 + tests/solid_p52b.rs）；wasm 的
        // `to_js_error` 在 native 上不能构造 JsError，所以这里不重复调用失败路径。

        // 单轴位移控制：底面 z 固定 + 消刚体转动，顶面指定位移
        for n in 1..=4u32 {
            m.fix_node(n, &[2]).unwrap();
        }
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();
        m.fix_node(5, &[0, 1]).unwrap();
        for n in 5..=8u32 {
            m.prescribe_node(n, 2, 5.0e-3).unwrap();
        }
        let r = solve_static_nonlinear(
            &m.inner,
            &m.loads,
            &NonlinearOptions {
                load_steps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.converged);
        let s = m.inner.solid_stresses(&r.displacements).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].kind.as_str(), "hex8_j2");
        let ep = s[0].points[0]
            .equivalent_plastic_strain
            .expect("hex8_j2 必须给出 εp");
        let sigma = e * (fy + h * 5.0e-3) / (e + h);
        let ep_expect = (sigma - fy) / h;
        assert!(
            (ep - ep_expect).abs() / ep_expect < 1e-3,
            "εp = {ep:.6e}，期望 {ep_expect:.6e}"
        );
        assert!(
            (s[0].points[0].sigma[2] - sigma).abs() / sigma < 1e-4,
            "σzz = {:.6e}，期望 {sigma:.6e}",
            s[0].points[0].sigma[2]
        );

        // 线性静力 / 模态显式拒绝并点名 hex8_j2
        // （wasm 的 solveStatic 结果含 Float64Array，原生测试只能走内核入口）
        let err = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap_err();
        assert_eq!(err.code(), "NOT_IMPLEMENTED");
        assert!(err.to_string().contains("hex8_j2"), "{err}");
        let err = fem_core::modal::solve_modal(&m.inner, &fem_core::modal::ModalOptions::default())
            .unwrap_err();
        assert!(err.to_string().contains("hex8_j2"), "{err}");

        // 与 hex8_tl 混用显式拒绝
        m.add_hex8_tl(2, &[1, 2, 3, 4, 5, 6, 7, 8], e, nu, 0.0)
            .unwrap();
        let err = solve_static_nonlinear(
            &m.inner,
            &m.loads,
            &NonlinearOptions {
                load_steps: 2,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), "NOT_IMPLEMENTED");
        assert!(err.to_string().contains("hex8_tl"), "{err}");
    }

    /// **native 侧 wasm 绑定冒烟**（`cargo test -p fem-wasm` 也会跑）：
    ///
    /// 1. `addFrame3DPlastic` 在未屈服时与 `addFrame3D` **逐位一致**（`solveStatic`）；
    /// 2. `solveNonlinear` 的单柱塑性铰位移与双线性骨架手算一致（< 1e-6）。
    ///
    /// 直接走 `fem_core` 的 `Model`/`Loads`（不碰 `Float64Array`，那个只能在 wasm32 里用），
    /// 但单元是通过 **wasm 绑定方法** `add_frame3d_plastic` 构造的 —— 绑定的参数映射、
    /// 单位、默认值都被覆盖。JS 侧的端到端由 `scripts/smoke-plastic.mjs` 验证。
    #[test]
    fn frame3d_plastic_binding_degenerates_and_yields() {
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};
        let (e, nu, a, iy, iz, j) = (200e9, 0.3, 0.012, 1.2e-4, 1.2e-4, 2.0e-4);
        let h = 4.0;
        let my = 1.0e5;
        let alpha = 0.02;
        let p = 1.5 * my / h;

        // ---- 1) 弹性退化：Frame3D vs Frame3DPlastic（容量 1e12） ----
        let build = |plastic: bool| {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, 0.0, 0.0, h).unwrap();
            if plastic {
                m.add_frame3d_plastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, 1e12, 1e12, 1e12, alpha)
                    .unwrap();
            } else {
                // 尾部可选参数全部省略 ⇒ 与 addFrame3D 的默认 Timoshenko 一致
                m.add_frame3d(
                    1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None,
                    None, None, None, None, None, None, None, None, None,
                )
                .unwrap();
            }
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.add_load(2, 0, p).unwrap();
            m
        };
        let m_lin = build(false);
        let m_pl = build(true);
        let r_lin = fem_core::analysis::solve_linear(&m_lin.inner, &m_lin.loads).unwrap();
        let r_pl = fem_core::analysis::solve_linear(&m_pl.inner, &m_pl.loads).unwrap();
        for (i, (x, y)) in r_lin
            .displacements
            .iter()
            .zip(r_pl.displacements.iter())
            .enumerate()
        {
            assert_eq!(x.to_bits(), y.to_bits(), "u[{i}] 不是逐位一致");
        }
        for (el, (x, y)) in r_lin
            .element_forces
            .iter()
            .zip(r_pl.element_forces.iter())
            .enumerate()
        {
            for (k, (fx, fy)) in x.local.iter().zip(y.local.iter()).enumerate() {
                assert_eq!(
                    fx.to_bits(),
                    fy.to_bits(),
                    "单元 {el} 端力[{k}] 不是逐位一致"
                );
            }
        }

        // ---- 2) 塑性铰：solveNonlinear 与手算对拍 ----
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 0.0, 0.0, h).unwrap();
        // i 端 mz 屈服（柱底），其余给大值
        m.add_frame3d_plastic(1, 1, 2, e, a, iy, iz, j, nu, 1e12, my, 1e12, 1e12, alpha)
            .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_load(2, 0, p).unwrap();
        let opts = NonlinearOptions {
            max_iter: 60,
            tol: 1e-10,
            energy_tol: 1e-12,
            load_steps: 10,
            max_cutbacks: 8,
        };
        let r = solve_static_nonlinear(&m.inner, &m.loads, &opts).unwrap();
        assert!(r.converged);

        // 手算（与 native 验收测试同一公式）
        let g = e / (2.0 * (1.0 + nu));
        let as_ = 5.0 / 6.0 * a;
        let phi = 12.0 * e * iz / (g * as_ * h * h);
        let ke = (4.0 + phi) * e * iz / (h * (1.0 + phi));
        let theta_p = (1.5 * my - my) / (alpha * ke);
        let u_elastic = p * h * h * h / (3.0 * e * iz) + p * h / (g * as_);
        let expected = u_elastic + theta_p * h;
        let got = r.displacements[6];
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel < 1e-6,
            "wasm 绑定塑性铰位移 {got} vs 手算 {expected}，相对 {rel}"
        );
    }

    /// **wasm 侧 Iyz 耦合冒烟**：施加 My ⇒ 出现 κz（与 2×2 解析系统对拍）。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn frame3d_iyz_couples_bending_through_wasm_api() {
        let (e, _nu, by, hz, l) = (2.0e11, 0.3, 0.40, 0.20, 4.0);
        let a = by * hz;
        let i_y0 = by * hz * hz * hz / 12.0;
        let i_z0 = hz * by * by * by / 12.0;
        let beta = 30f64.to_radians();
        let (si, co) = beta.sin_cos();
        let iy = i_y0 * co * co + i_z0 * si * si;
        let iz = i_z0 * co * co + i_y0 * si * si;
        let iyz = si * co * (i_y0 - i_z0);

        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        // 尾部可选参数：…, as_z = None, iyz, 六个偏移全 None
        m.add_frame3d(
            1,
            1,
            2,
            e,
            a,
            iy,
            iz,
            1e-3,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(iyz),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.fix_node(2, &[0, 3]).unwrap();
        m.add_load(2, 4, -2.0e4).unwrap(); // f_ry2 = −M_y，M_z = 0
        let r = m.solve_static().unwrap();
        let u = r.displacements().to_vec();
        // κ_y = −ry2/L、κ_z = rz2/L；纯 M_y 下 κ_z = −Iyz·κ_y/Iz
        let ky = -u[10] / l;
        let kz = u[11] / l;
        let expect = -iyz * ky / iz;
        assert!(
            (kz - expect).abs() / expect.abs() < 1e-10,
            "wasm Iyz 耦合：κ_z 实际 {kz:.12e}，解析 {expect:.12e}"
        );
        // κ_z/κ_y = 0.4 —— 耦合确实存在（不是小量）
        assert!(kz.abs() > 0.1 * ky.abs(), "wasm Iyz 耦合消失");
    }

    /// **wasm 侧偏移冒烟**：i 端轴向刚臂 e ⇒ 构件端面弯矩 P·L、节点弯矩 P(L+e)。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn frame3d_offset_end_force_via_wasm_api() {
        let (e, _nu, by, hz, l, p, ecc) = (2.0e11, 0.3, 0.30, 0.40, 4.0, 1.0e3, 0.25);
        let a = by * hz;
        let iy = by * hz * hz * hz / 12.0;
        let iz = hz * by * by * by / 12.0;
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_frame3d(
            1,
            1,
            2,
            e,
            a,
            iy,
            iz,
            1e-3,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(ecc),
            Some(0.0),
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_load(2, 2, -p).unwrap();
        let r = m.solve_static().unwrap();
        let ef = r.element_forces().to_vec();
        let re = r.reactions().to_vec();
        // 构件端面（局部 12 元组）：i 端弯矩 = −P·L
        assert!(
            (ef[4] + p * l).abs() / (p * l) < 1e-12,
            "构件端面弯矩应为 −P·L：{}",
            ef[4]
        );
        // 节点 i 弯矩 = −P(L+e)
        assert!(
            (re[4] + p * (l + ecc)).abs() / (p * (l + ecc)) < 1e-12,
            "节点弯矩应为 −P(L+e)：{}",
            re[4]
        );
    }

    /// 共旋单元对 `iyz` / 偏移显式报 `NOT_IMPLEMENTED`（绝不静默忽略）。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn corotational_rejects_iyz_and_offsets() {
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 4.0, 0.0, 0.0).unwrap();
        let err = m
            .add_frame3d_corotational(
                1,
                1,
                2,
                2e11,
                0.01,
                1e-3,
                2e-3,
                1e-4,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(3e-4),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("NOT_IMPLEMENTED"), "iyz 应被显式拒绝：{msg}");
        let err = m
            .add_frame3d_corotational(
                1,
                1,
                2,
                2e11,
                0.01,
                1e-3,
                2e-3,
                1e-4,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(0.2),
                Some(0.0),
                Some(0.0),
                None,
                None,
                None,
            )
            .unwrap_err();
        let msg = format!("{err:?}");
        assert!(msg.contains("NOT_IMPLEMENTED"), "偏移应被显式拒绝：{msg}");
        // 省略全部尾部参数仍然可用（向后兼容）
        m.add_frame3d_corotational(
            2, 1, 2, 2e11, 0.01, 1e-3, 2e-3, 1e-4, false, false, None, None, None, None, None,
            None, None, None, None, None, None, None, None,
        )
        .unwrap();
    }

    /// **wasm 侧膜荷载绑定冒烟**（native 也跑）：
    ///
    /// 1. `setShellMembraneLoad` 与手工 `addLoad(f = A/4·q)` 的解一致
    ///    （位移 + 反力，1e-12）——证明绑定把两个分量传对了；
    /// 2. 重复调用**覆盖**（先设一组、再设另一组，结果 == 直接设第二组）；
    /// 3. `(0,0)` 与不调用逐位一致（零荷载退化）。
    ///
    /// 错误码路径（非 `shell4` → `NOT_IMPLEMENTED`、非有限 → `INVALID_MODEL`、
    /// 未知单元 → `UNKNOWN_ELEMENT`）会构造 `JsError`，而 wasm-bindgen 导入函数
    /// 在 native 上不可调用；这些断言在 `scripts/smoke-membrane.mjs`（真实 wasm
    /// 产物）里执行。
    ///
    /// 注意：native 侧不能碰 `solve_static` 的 `Float64Array` getter
    /// （wasm-bindgen 导入函数只能在 wasm32 调用），这里直接走内核
    /// `fem_core::analysis::solve_linear`（与既有 native 绑定测试同一做法）。
    #[test]
    fn shell_membrane_load_binding() {
        use fem_core::analysis::solve_linear;

        let (e, nu, t, l) = (200e9, 0.3, 0.02, 1.0);
        let (q1, q2) = (1200.0, -800.0);

        let solve = |m: &FemModel| solve_linear(&m.inner, &m.loads).unwrap();

        let build = |attribute: Option<(f64, f64)>| {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, l, 0.0).unwrap();
            m.add_node(4, 0.0, l, 0.0).unwrap();
            m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
            if let Some((a, b)) = attribute {
                m.set_shell_membrane_load(1, a, b).unwrap();
            } else {
                // 手工一致节点力：A/4 = 0.25
                for n in 1..=4u32 {
                    m.add_load(n, 0, q1 * 0.25).unwrap();
                    m.add_load(n, 1, q2 * 0.25).unwrap();
                }
            }
            // 左边缘（节点 1/4）全固定
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
            m
        };

        let ma = build(Some((q1, q2)));
        let mb = build(None);
        let ra = solve(&ma);
        let rb = solve(&mb);
        let scale = ra
            .displacements
            .iter()
            .fold(0.0f64, |a, &v| a.max(v.abs()))
            .max(1e-300);
        for i in 0..ra.displacements.len() {
            assert!(
                (ra.displacements[i] - rb.displacements[i]).abs() <= 1e-12 * scale,
                "setShellMembraneLoad vs 手工节点力：自由度 {i} 位移 {:.12e} vs {:.12e}",
                ra.displacements[i],
                rb.displacements[i]
            );
        }
        let rscale = ra
            .reactions
            .iter()
            .fold(0.0f64, |a, &v| a.max(v.abs()))
            .max(1e-300);
        for i in 0..ra.reactions.len() {
            assert!(
                (ra.reactions[i] - rb.reactions[i]).abs() <= 1e-12 * rscale,
                "setShellMembraneLoad vs 手工节点力：反力 {i} {:.12e} vs {:.12e}",
                ra.reactions[i],
                rb.reactions[i]
            );
        }
        // 反力平衡：ΣR = −q·A（A = 1）
        let sum_rx: f64 = (0..4).map(|i| ra.reactions[6 * i]).sum();
        let sum_ry: f64 = (0..4).map(|i| ra.reactions[6 * i + 1]).sum();
        assert!(
            (sum_rx + q1).abs() <= 1e-9,
            "ΣRx 应为 −q1·A = {:.6e}，实际 {sum_rx:.12e}",
            -q1
        );
        assert!(
            (sum_ry + q2).abs() <= 1e-9,
            "ΣRy 应为 −q2·A = {:.6e}，实际 {sum_ry:.12e}",
            -q2
        );

        // 重复调用覆盖：先设 (999,999)，再设 (q1,q2) → 与直接设 (q1,q2) 逐位一致
        let mut cover = build(None);
        cover.set_shell_membrane_load(1, 999.0, 999.0).unwrap();
        cover.set_shell_membrane_load(1, q1, q2).unwrap();
        // 手工模型里的 addLoad 仍在；用一个纯属性模型对比
        let mut attr_only = FemModel::new(6);
        attr_only.add_node(1, 0.0, 0.0, 0.0).unwrap();
        attr_only.add_node(2, l, 0.0, 0.0).unwrap();
        attr_only.add_node(3, l, l, 0.0).unwrap();
        attr_only.add_node(4, 0.0, l, 0.0).unwrap();
        attr_only
            .add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None)
            .unwrap();
        attr_only.set_shell_membrane_load(1, 999.0, 999.0).unwrap();
        attr_only.set_shell_membrane_load(1, q1, q2).unwrap();
        attr_only.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        attr_only.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rc = solve(&attr_only);
        for i in 0..ra.displacements.len() {
            assert_eq!(
                rc.displacements[i].to_bits(),
                ra.displacements[i].to_bits(),
                "重复调用应覆盖：自由度 {i}"
            );
        }

        // (0,0) 与不设膜荷载逐位一致（这里不能用 build(None)：那条路径会手工加荷载）
        let mut mn = FemModel::new(6);
        mn.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mn.add_node(2, l, 0.0, 0.0).unwrap();
        mn.add_node(3, l, l, 0.0).unwrap();
        mn.add_node(4, 0.0, l, 0.0).unwrap();
        mn.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None)
            .unwrap();
        mn.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mn.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        let mz = build(Some((0.0, 0.0)));
        let rz = solve(&mz);
        let rn = solve(&mn);
        for i in 0..rn.displacements.len() {
            assert_eq!(
                rz.displacements[i].to_bits(),
                rn.displacements[i].to_bits(),
                "(0,0) 应与不设膜荷载逐位一致：自由度 {i}"
            );
        }

        // 错误码路径（非 shell4 / 非有限 / 未知单元）会构造 `JsError`，
        // 而 wasm-bindgen 导入函数在 native 上不可调用；这些断言放在
        // `scripts/smoke-membrane.mjs`（真实 wasm 产物）里执行。
    }

    /// wasm 侧验证**框架单元**：悬臂梁端部集中力（解析解 δ = PL³/3EI）
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn cantilever_frame_in_wasm() {
        let (e, a, i, l, p) = (200e9, 0.01, 1.0e-3, 5.0, 1000.0);
        let mut m = FemModel::new(3); // 2D 框架：u, v, θz
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_frame2d(1, 1, 2, e, a, i, false, false, None, None)
            .unwrap();
        m.fix_node(1, &[0, 1, 2]).unwrap();
        m.add_load(2, 1, -p).unwrap();

        let r = m.solve_static().unwrap();
        let u = r.displacements().to_vec();
        // 节点2 → 全局自由度 3,4,5（ux, uy, θz）
        let expected_v = -p * l * l * l / (3.0 * e * i);
        let expected_t = -p * l * l / (2.0 * e * i);
        assert!(
            (u[4] - expected_v).abs() / expected_v.abs() < 1e-10,
            "u_y = {}, expected {expected_v}",
            u[4]
        );
        assert!(
            (u[5] - expected_t).abs() / expected_t.abs() < 1e-10,
            "θz = {}, expected {expected_t}",
            u[5]
        );
    }

    // ========================================================================
    // addLoad / setLoad 的插入语义（累加 vs 覆盖）
    //
    // 这些是 native 测试：成功路径不构造 `JsError`（wasm-bindgen 导入函数在
    // native 上不可调用）；错误码路径由 `scripts/smoke-load-semantics.mjs`
    // 在真实 wasm 产物上验证。
    // ========================================================================

    /// 2D 桁架（ndf = 2）：节点 1 全固定，节点 2 只放开轴向。
    ///
    /// 轴向刚度 `EA/L` ⇒ 节点 2 轴向位移的解析解 `u = F·L/(E·A)`，便于逐位
    /// 对拍；模型小、无转动自由度，荷载语义的差异不会被别的数值细节掩盖。
    fn load_semantics_model() -> FemModel {
        let mut m = FemModel::new(2);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 2.0, 0.0, 0.0).unwrap();
        m.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();
        m
    }

    /// 节点 2 轴向自由度的全局索引（ndf = 2 ⇒ 位置 1 × 2 + 分量 0）。
    const AXIAL_DOF: usize = 2;

    /// 验收 1：同一 `(node, comp)` 两次 `addLoad(..., 100)` ⇒ 荷载 200。
    #[test]
    fn add_load_accumulates_on_same_dof() {
        let mut m = load_semantics_model();
        m.add_load(2, 0, 100.0).unwrap();
        m.add_load(2, 0, 100.0).unwrap();
        let f = *m
            .loads
            .get(&(2, 0))
            .expect("addLoad 后荷载集合里必须有 (2, 0)");
        assert!(
            (f - 200.0).abs() <= 1e-12,
            "两次 addLoad(100) 后该自由度荷载应为 200，实际 {f}"
        );

        // 位移 = F·L/(E·A) = 200 × 2 / (200e9 × 0.01) = 2e-7
        let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        let expected = 200.0 * 2.0 / (200e9 * 0.01);
        let got = r.displacements[AXIAL_DOF];
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel <= 1e-12,
            "累加后 u = {got:.12e}，期望 {expected:.12e}，相对误差 {rel:.2e}"
        );
    }

    /// 验收 2：`addLoad(100) + addLoad(100)` 与 `addLoad(200)` **逐位相同**。
    #[test]
    fn add_load_twice_is_bitwise_equal_to_single_sum() {
        let mut twice = load_semantics_model();
        twice.add_load(2, 0, 100.0).unwrap();
        twice.add_load(2, 0, 100.0).unwrap();

        let mut once = load_semantics_model();
        once.add_load(2, 0, 200.0).unwrap();

        let ra = fem_core::analysis::solve_linear(&twice.inner, &twice.loads).unwrap();
        let rb = fem_core::analysis::solve_linear(&once.inner, &once.loads).unwrap();
        for i in 0..ra.displacements.len() {
            assert_eq!(
                ra.displacements[i].to_bits(),
                rb.displacements[i].to_bits(),
                "位移自由度 {i} 不是逐位一致"
            );
        }
        for i in 0..ra.reactions.len() {
            assert_eq!(
                ra.reactions[i].to_bits(),
                rb.reactions[i].to_bits(),
                "反力自由度 {i} 不是逐位一致"
            );
        }
    }

    /// 验收 3：`addLoad(100)` 后 `setLoad(300)` ⇒ 300（显式覆盖，不累加）；
    /// 覆盖之后 `addLoad` 继续从 300 累加。
    #[test]
    fn set_load_overwrites_existing_value() {
        let mut m = load_semantics_model();
        m.add_load(2, 0, 100.0).unwrap();
        m.set_load(2, 0, 300.0).unwrap();
        assert_eq!(
            m.loads.get(&(2, 0)).copied(),
            Some(300.0),
            "setLoad 必须覆盖而不是累加"
        );

        let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        let expected = 300.0 * 2.0 / (200e9 * 0.01);
        let rel = (r.displacements[AXIAL_DOF] - expected).abs() / expected.abs();
        assert!(
            rel <= 1e-12,
            "setLoad(300) 后 u = {:.12e}，期望 {expected:.12e}，相对误差 {rel:.2e}",
            r.displacements[AXIAL_DOF]
        );

        // 覆盖后再累加：300 + 50 = 350（不是 100 + 50）
        m.add_load(2, 0, 50.0).unwrap();
        assert_eq!(
            m.loads.get(&(2, 0)).copied(),
            Some(350.0),
            "setLoad 之后 addLoad 应从新值继续累加"
        );
    }

    /// 验收 5（数值不变）：每个 `(node, comp)` 只调一次 `addLoad` 的既有调用
    /// 与直接 `Loads::insert` 的旧路径**逐位一致**。
    #[test]
    fn single_add_load_matches_legacy_loads_map_bitwise() {
        let mut via_api = load_semantics_model();
        via_api.add_load(2, 0, 250.0).unwrap();

        let mut legacy_loads = Loads::new();
        legacy_loads.insert((2, 0), 250.0);
        let legacy = load_semantics_model();

        let ra = fem_core::analysis::solve_linear(&via_api.inner, &via_api.loads).unwrap();
        let rb = fem_core::analysis::solve_linear(&legacy.inner, &legacy_loads).unwrap();
        for i in 0..ra.displacements.len() {
            assert_eq!(
                ra.displacements[i].to_bits(),
                rb.displacements[i].to_bits(),
                "单次 addLoad 与旧 Loads::insert 路径在自由度 {i} 上不逐位一致"
            );
        }
        for i in 0..ra.reactions.len() {
            assert_eq!(
                ra.reactions[i].to_bits(),
                rb.reactions[i].to_bits(),
                "单次 addLoad 与旧 Loads::insert 路径的反力在自由度 {i} 上不逐位一致"
            );
        }
    }

    /// **`setNodeAxes` 绑定的成功路径**（native 也跑）：9 个数 → 内核结点局部轴，
    /// 45° 斜支座的线性静力解与解析解一致；`clearNodeAxes` 恢复全局。
    #[test]
    fn set_node_axes_binding_roundtrip_and_solve() {
        let (e, a, l, p) = (200e9, 0.01, 4.0, 1000.0);
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let mut m = FemModel::new(3);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_truss(1, 1, 2, e, a, None).unwrap();
        m.fix_node(1, &[0, 1, 2]).unwrap();
        m.set_node_axes(2, &[c, c, 0.0, -c, c, 0.0, 0.0, 0.0, 1.0])
            .unwrap();
        m.fix_node(2, &[0, 2]).unwrap();
        m.add_load(2, 1, -p).unwrap();

        let r = fem_core::analysis::solve_linear(&m.inner, &m.loads).unwrap();
        let k = e * a / l;
        assert!((r.displacements[3] - p / k).abs() / (p / k) < 1e-12);
        assert!((r.displacements[4] + p / k).abs() / (p / k) < 1e-12);
        assert!((r.reactions[3] - p).abs() / p < 1e-12);
        assert!((r.reactions[4] - p).abs() / p < 1e-12);

        m.clear_node_axes(2).unwrap();
        assert!(m.inner.node_axes(1).is_none());
        assert!(!m.inner.has_node_axes());
    }

    /// `setNodeAxes` 长度 ≠ 9 / 左手系 → `[INVALID_MODEL]`（wasm 侧错误映射）。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn set_node_axes_rejects_wrong_length_and_left_handed() {
        let mut m = FemModel::new(3);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        let err = m.set_node_axes(1, &[1.0, 0.0, 0.0]).unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL"),
            "长度 ≠ 9 应报 INVALID_MODEL：{msg}"
        );
        let err = m
            .set_node_axes(1, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0])
            .unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL"),
            "左手系应报 INVALID_MODEL：{msg}"
        );
    }

    /// **12 个独立释放开关的 wasm 绑定**（native 侧实跑成功路径）：
    ///
    /// 1. `release_i/release_j` 位掩码与旧 `hinge` 语义一致（0x30 == 球铰）；
    /// 2. 释放 bend_y 的悬臂挠度对 Timoshenko 解析解；
    /// 3. 释放端力为 0、端位移出口给出真实转角（`u_b` 回代）；
    /// 4. `setFrame3DReleases` 修改已添加单元后与"一开始就球铰"逐位一致。
    ///
    /// 错误路径（非法位 / 机构 / 未知单元 / 非 frame3d）会构造 `JsError`，
    /// 而 wasm-bindgen 导入函数在 native 上不可调用 —— 这些断言在
    /// `frame3d_release_bits_wasm_runtime`（wasm32）里执行。
    #[test]
    fn frame3d_release_bits_binding() {
        use fem_core::analysis::solve_linear;
        let (e, nu, a, iy, iz, j, l) = (200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3, 3.0);
        let g = e / (2.0 * (1.0 + nu));
        let as_z = 5.0 / 6.0 * a;
        let p = 5.0e3;

        // j 端释放 bend_y（bit 4 = 0x10）的悬臂：自由端弯矩本来为 0，释放是 no-op
        let build = |release_j: Option<u32>, hinge2: bool| {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_frame3d(
                1, 1, 2, e, a, iy, iz, j, false, hinge2, None, None, None, None, None, None, None,
                None, None, None, None, None, None, None, release_j,
            )
            .unwrap();
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.add_load(2, 2, -p).unwrap();
            m
        };

        let m_bit = build(Some(0x10), false);
        let r_bit = solve_linear(&m_bit.inner, &m_bit.loads).unwrap();
        // 端部位移 = 解析挠度（Timoshenko）
        let expect = -(p * l * l * l / (3.0 * e * iy) + p * l / (g * as_z));
        let got = r_bit.displacements[8]; // 节点 2 的 uz
        assert!(
            (got - expect).abs() / expect.abs() < 1e-10,
            "位掩码释放 bend_y 的悬臂挠度 {got} vs 解析 {expect}"
        );
        // 释放端力恒为 0（ry2 = 局部索引 10）
        assert!(
            r_bit.element_forces[0].local[10].abs() < 1e-9 * p * l,
            "释放端弯矩应为 0：{}",
            r_bit.element_forces[0].local[10]
        );
        // 端位移出口：释放端 ry2 是回代得到的真实转角
        let ed = &r_bit.element_end_displacements[0].local;
        assert_eq!(ed.len(), 12);
        assert!(
            (ed[10].abs() - p * l * l / (2.0 * e * iy)).abs() < 1e-9 * p * l * l / (2.0 * e * iy),
            "端部转角应 = PL²/2EI，实际 {}",
            ed[10]
        );

        // 位掩码 0x30（ry+rz）与旧 hinge2 逐位一致
        let m_hinge = build(None, true);
        let m_bits = build(Some(0x30), false);
        let r_hinge = solve_linear(&m_hinge.inner, &m_hinge.loads).unwrap();
        let r_bits = solve_linear(&m_bits.inner, &m_bits.loads).unwrap();
        for (x, y) in r_hinge
            .displacements
            .iter()
            .zip(r_bits.displacements.iter())
        {
            assert_eq!(x.to_bits(), y.to_bits(), "0x30 与 hinge 位移不一致");
        }
        for (x, y) in r_hinge.element_forces[0]
            .local
            .iter()
            .zip(r_bits.element_forces[0].local.iter())
        {
            assert_eq!(x.to_bits(), y.to_bits(), "0x30 与 hinge 端力不一致");
        }

        // setFrame3DReleases：把固接悬臂 j 端改为球铰，结果 == 一开始就球铰
        let m_set = build(None, false);
        let mut m_set = m_set;
        m_set.set_frame3d_releases(1, 0, 0x30).unwrap();
        let r_set = solve_linear(&m_set.inner, &m_set.loads).unwrap();
        for (x, y) in r_hinge.element_forces[0]
            .local
            .iter()
            .zip(r_set.element_forces[0].local.iter())
        {
            assert_eq!(x.to_bits(), y.to_bits(), "setFrame3DReleases 后端力不一致");
        }
    }

    /// **wasm32 实跑**：`addFrame3D` 的位掩码释放 + `elementEndDisplacements`
    /// 跨边界（`Float64Array`）可用。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn frame3d_release_bits_wasm_runtime() {
        let (e, nu, a, iy, iz, j, l, p) = (200e9, 0.3, 0.12, 6.4e-4, 3.6e-4, 1e-3, 3.0, 5.0e3);
        let g = e / (2.0 * (1.0 + nu));
        let as_z = 5.0 / 6.0 * a;
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        // j 端只释放 bend_y（0x10）
        m.add_frame3d(
            1,
            1,
            2,
            e,
            a,
            iy,
            iz,
            j,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(0x10),
        )
        .unwrap();
        m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        m.add_load(2, 2, -p).unwrap();
        let r = m.solve_static().unwrap();
        let u = r.displacements().to_vec();
        let expect = -(p * l * l * l / (3.0 * e * iy) + p * l / (g * as_z));
        let got = u[8];
        assert!(
            (got - expect).abs() / expect.abs() < 1e-9,
            "wasm32 位掩码释放挠度 {got} vs 解析 {expect}"
        );
        let ed = r.element_end_displacements().to_vec();
        assert_eq!(ed.len(), 12);
        assert!(ed[10].abs() > 1e-9, "释放端 ry2 端位移应非零：{}", ed[10]);
        assert_eq!(
            r.element_end_displacement_offsets().to_vec(),
            vec![0u32, 12],
            "端位移 offsets 应为 [0, 12]"
        );

        // ---- 错误路径（只在 wasm32 可构造 JsError） ----
        // 1) 非法位 0x40
        let mut bad = FemModel::new(6);
        bad.add_node(1, 0.0, 0.0, 0.0).unwrap();
        bad.add_node(2, l, 0.0, 0.0).unwrap();
        let err = bad
            .add_frame3d(
                1,
                1,
                2,
                e,
                a,
                iy,
                iz,
                j,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(0x40),
            )
            .unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL") && msg.contains("0x40"),
            "非法位应报 INVALID_MODEL 并给出掩码：{msg}"
        );

        // 2) 两端同时释放 ux → 机构
        let mut mech = FemModel::new(6);
        mech.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mech.add_node(2, l, 0.0, 0.0).unwrap();
        let err = mech
            .add_frame3d(
                1,
                1,
                2,
                e,
                a,
                iy,
                iz,
                j,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(0x01),
                Some(0x01),
            )
            .unwrap_err();
        let msg = format!("{err:?}");
        assert!(
            msg.contains("INVALID_MODEL") && msg.contains("机构"),
            "两端同释放 ux 应报机构：{msg}"
        );

        // 3) setFrame3DReleases：非法组合失败后原状态不变
        let mut mm = FemModel::new(6);
        mm.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mm.add_node(2, l, 0.0, 0.0).unwrap();
        mm.add_frame3d(
            1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )
        .unwrap();
        mm.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mm.add_load(2, 2, -p).unwrap();
        // 初始固接解（仅用于确认非法调用前后可正常求解）
        mm.solve_static().unwrap();
        mm.set_frame3d_releases(1, 0, 0x30).unwrap();
        let err = mm.set_frame3d_releases(1, 0x01, 0x01).unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));
        let err = mm.set_frame3d_releases(999, 0, 0).unwrap_err();
        assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
        // 失败后释放集不变：端力仍与固接时一致
        let r1 = mm.solve_static().unwrap();
        // 注意：第一次 set 成功把 j 端改为球铰，这里比较的是"非法调用未改动"，
        // 故与成功设置后的结果一致（重新算一次作为基准）
        let mut mm2 = FemModel::new(6);
        mm2.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mm2.add_node(2, l, 0.0, 0.0).unwrap();
        mm2.add_frame3d(
            1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )
        .unwrap();
        mm2.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mm2.add_load(2, 2, -p).unwrap();
        mm2.set_frame3d_releases(1, 0, 0x30).unwrap();
        let r2 = mm2.solve_static().unwrap();
        for (x, y) in r1
            .element_forces()
            .to_vec()
            .iter()
            .zip(r2.element_forces().to_vec().iter())
        {
            assert_eq!(x.to_bits(), y.to_bits(), "非法调用不应改变释放状态");
        }

        // 4) 非 frame3d 单元 → NOT_IMPLEMENTED
        let mut mt = FemModel::new(3);
        mt.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mt.add_node(2, l, 0.0, 0.0).unwrap();
        mt.add_truss(1, 1, 2, e, a, None).unwrap();
        let err = mt.set_frame3d_releases(1, 0, 0).unwrap_err();
        assert!(
            format!("{err:?}").contains("NOT_IMPLEMENTED"),
            "非 frame3d 单元应报 NOT_IMPLEMENTED：{err:?}"
        );
    }
}

/// 模态分析结果（JS 侧）。
#[wasm_bindgen]
pub struct ModalResultJs {
    frequencies: Float64Array,
    eigenvalues: Float64Array,
    modes: js_sys::Array,
    iterations: u32,
    converged: bool,
    /// 参与系数展平 `[mode][dir]`（`dir: 0=X,1=Y,2=Z`）
    participation_factors: Float64Array,
    /// 有效模态质量（kg），布局同上
    participation_effective_mass: Float64Array,
    /// 各方向累计质量参与比（长度 3，最终值）
    participation_cumulative_ratio: Float64Array,
    /// 逐阶累计质量参与比 `[mode][dir]`（长度 = 模态数 × 3）
    participation_cumulative_ratios: Float64Array,
    /// 各方向总质量（长度 3）
    participation_total_mass: Float64Array,
    participation_num_modes: u32,
    participation_num_dirs: u32,
    /// 被零刚度自动约束的全局自由度（P4.1/P4.2 纯板/纯膜）
    auto_constrained: Uint32Array,
    /// P4.2 自动结点局部基的结点号
    auto_local_axis_nodes: Uint32Array,
    /// P4.2 自动结点局部基（每个结点 9 个，行主序）
    auto_local_axes: Float64Array,
}

#[wasm_bindgen]
impl ModalResultJs {
    /// 固有频率（Hz，升序）
    #[wasm_bindgen(getter)]
    pub fn frequencies(&self) -> Float64Array {
        self.frequencies.clone()
    }

    /// 特征值 λ = ω²
    #[wasm_bindgen(getter)]
    pub fn eigenvalues(&self) -> Float64Array {
        self.eigenvalues.clone()
    }

    /// 振型：`Array<Float64Array>`，每个长度 = 总自由度数（质量归一化）
    #[wasm_bindgen(getter)]
    pub fn modes(&self) -> js_sys::Array {
        self.modes.clone()
    }

    /// 子空间迭代次数
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// 是否收敛
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// **被内核零刚度自动约束的全局自由度**（`Uint32Array`，升序；P4.1）。
    ///
    /// 与 `solveStatic().autoConstrained` 同一口径；这些自由度在模态里不作为
    /// 未知量，其上的集中质量随自由度一起消去（零刚度 + 有质量 = 无限频率方向）。
    #[wasm_bindgen(getter, js_name = autoConstrained)]
    pub fn auto_constrained(&self) -> Uint32Array {
        self.auto_constrained.clone()
    }

    /// **P4.2 自动结点局部基的结点号**（空 = 轴对齐/无板）。
    #[wasm_bindgen(getter, js_name = autoLocalAxisNodes)]
    pub fn auto_local_axis_nodes(&self) -> Uint32Array {
        self.auto_local_axis_nodes.clone()
    }

    /// **P4.2 自动结点局部基**（每个结点 9 个，行主序 e1/e2/e3）。
    #[wasm_bindgen(getter, js_name = autoLocalAxes)]
    pub fn auto_local_axes(&self) -> Float64Array {
        self.auto_local_axes.clone()
    }

    /// 参与系数 / 有效模态质量（见 [`ModalParticipationJs`]）。
    #[wasm_bindgen(getter)]
    pub fn participation(&self) -> ModalParticipationJs {
        ModalParticipationJs {
            factors: self.participation_factors.clone(),
            effective_mass: self.participation_effective_mass.clone(),
            cumulative_ratio: self.participation_cumulative_ratio.clone(),
            cumulative_ratios: self.participation_cumulative_ratios.clone(),
            total_mass: self.participation_total_mass.clone(),
            num_modes: self.participation_num_modes,
            num_dirs: self.participation_num_dirs,
        }
    }

    /// 各方向累计质量参与比（长度 3，`0=X, 1=Y, 2=Z`）的快捷访问。
    ///
    /// 等价于 `result.participation.cumulativeRatio`。
    #[wasm_bindgen(getter, js_name = cumulativeRatio)]
    pub fn cumulative_ratio(&self) -> Float64Array {
        self.participation_cumulative_ratio.clone()
    }
}

/// 模态参与系数 / 有效模态质量（JS 侧）。
///
/// 布局一律 **`[mode][dir]` 展平**（`dir: 0 = X, 1 = Y, 2 = Z`），
/// 长度 = `numModes × numDirs`；`cumulativeRatio` / `totalMass` 长度 = 3。
///
/// ```js
/// const r = model.solveModal(12);
/// const p = r.participation;
/// // 判断取多少阶够：逐阶累计参与比首次 ≥ 0.9 的阶数
/// let needed = 1;
/// for (let k = 0; k < p.numModes; k++) {
///   if (p.cumulativeRatios[k * 3 + 0] >= 0.9) { needed = k + 1; break; }
/// }
/// ```
#[wasm_bindgen]
pub struct ModalParticipationJs {
    factors: Float64Array,
    effective_mass: Float64Array,
    cumulative_ratio: Float64Array,
    cumulative_ratios: Float64Array,
    total_mass: Float64Array,
    num_modes: u32,
    num_dirs: u32,
}

#[wasm_bindgen]
impl ModalParticipationJs {
    /// 每阶每方向参与系数 `Γ_j^d`，展平 `[mode][dir]`。
    #[wasm_bindgen(getter)]
    pub fn factors(&self) -> Float64Array {
        self.factors.clone()
    }

    /// 每阶每方向有效模态质量 `(Γ_j^d)²·m_j`（kg），布局同 `factors`。
    #[wasm_bindgen(getter, js_name = effectiveMass)]
    pub fn effective_mass(&self) -> Float64Array {
        self.effective_mass.clone()
    }

    /// 各方向累计质量参与比（长度 3，当前返回阶数下的最终值）。
    #[wasm_bindgen(getter, js_name = cumulativeRatio)]
    pub fn cumulative_ratio(&self) -> Float64Array {
        self.cumulative_ratio.clone()
    }

    /// **逐阶**累计质量参与比（`[mode][dir]`）：`cumulativeRatios[k*3+d]` 是前
    /// `k+1` 阶在方向 `d` 上的累计值。用它判断“阶数够不够”。
    #[wasm_bindgen(getter, js_name = cumulativeRatios)]
    pub fn cumulative_ratios(&self) -> Float64Array {
        self.cumulative_ratios.clone()
    }

    /// 各方向总质量（自由自由度，长度 3）。
    #[wasm_bindgen(getter, js_name = totalMass)]
    pub fn total_mass(&self) -> Float64Array {
        self.total_mass.clone()
    }

    /// 返回的模态阶数（= `factors.length / 3`）。
    #[wasm_bindgen(getter, js_name = numModes)]
    pub fn num_modes(&self) -> u32 {
        self.num_modes
    }

    /// 方向数（恒为 3：X/Y/Z）。
    #[wasm_bindgen(getter, js_name = numDirs)]
    pub fn num_dirs(&self) -> u32 {
        self.num_dirs
    }
}

/// 瞬态分析结果（JS 侧）。
#[wasm_bindgen]
pub struct TransientResultJs {
    time: Float64Array,
    displacements: js_sys::Array,
    velocities: js_sys::Array,
    accelerations: js_sys::Array,
    spring_forces: js_sys::Array,
    energy: Float64Array,
}

#[wasm_bindgen]
impl TransientResultJs {
    /// 时间点
    #[wasm_bindgen(getter)]
    pub fn time(&self) -> Float64Array {
        self.time.clone()
    }
    /// 位移历程：`Array<Float64Array>`
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> js_sys::Array {
        self.displacements.clone()
    }
    /// 速度历程
    #[wasm_bindgen(getter)]
    pub fn velocities(&self) -> js_sys::Array {
        self.velocities.clone()
    }
    /// 加速度历程
    #[wasm_bindgen(getter)]
    pub fn accelerations(&self) -> js_sys::Array {
        self.accelerations.clone()
    }
    /// **弹簧力历程** `k·u(t)`：`Array<Float64Array>`，每步长度 = 总自由度。
    /// 口径同 `solveStatic().springForces`（与位移同号 = 结构作用在地面上）。
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> js_sys::Array {
        self.spring_forces.clone()
    }
    /// 总能量（无阻尼时用于守恒检查）
    #[wasm_bindgen(getter)]
    pub fn energy(&self) -> Float64Array {
        self.energy.clone()
    }
}

/// 屈曲分析结果（JS 侧）。
#[wasm_bindgen]
pub struct BucklingResultJs {
    factors: Float64Array,
    modes: js_sys::Array,
    iterations: u32,
    converged: bool,
}

#[wasm_bindgen]
impl BucklingResultJs {
    /// 屈曲因子（升序；临界荷载 = 因子 × 参考工况荷载）
    #[wasm_bindgen(getter)]
    pub fn factors(&self) -> Float64Array {
        self.factors.clone()
    }
    /// 屈曲模态
    #[wasm_bindgen(getter)]
    pub fn modes(&self) -> js_sys::Array {
        self.modes.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }
}

/// **弧长法结果**（JS 侧）：扁平化的载荷-位移**路径** + 末态完整结果。
///
/// ## 为什么扁平化（而不是 `Float64Array[]`）
///
/// 路径点数量 × 自由度数可能上百万个 `f64`。若按 `Vec<Vec<f64>>` 返回，每个点都
/// 是一个独立的 `js_sys::Array`/`Float64Array` 小对象：100 步 × 数千自由度会产生
/// 上百个小数组，GC 压力大、每次读取都要跨边界拷贝一次。这里按**点行主序**拼成
/// 一个 `Float64Array`（`point k` 的分量在
/// `displacements[k*dofsPerPoint .. (k+1)*dofsPerPoint]`），与端力 CSR 同风格。
///
/// 画 `P–u` 曲线只需要 `loadFactors` 与 `displacementNorms`（或从扁平数组按
/// 观测自由度取列）；要做动画/后处理时再按需切片。
///
/// ## 路径约定
///
/// * `loadFactors[0] === 0`（未变形状态），`pointCount === steps + 1`；
/// * `loadFactors` 可以**下降甚至反号**——这是弧长法没有换支的直接证据；
/// * `limitPoints` 是路径点里**载荷极限点**（λ 局部极大）的下标。
#[wasm_bindgen]
pub struct ArcLengthResultJs {
    point_count: u32,
    dofs_per_point: u32,
    load_factors: Float64Array,
    displacements: Float64Array,
    displacement_norms: Float64Array,
    point_iterations: Uint32Array,
    negative_pivots: Uint32Array,
    arc_lengths: Float64Array,
    arc_scale: f64,
    initial_radius: f64,
    limit_points: Uint32Array,
    final_displacements: Float64Array,
    final_reactions: Float64Array,
    final_spring_forces: Float64Array,
    final_element_forces: Float64Array,
    final_element_force_offsets: Uint32Array,
    final_element_ids: Uint32Array,
    steps: u32,
    converged: bool,
    instability_detected: bool,
    failed_attempts: u32,
    retried_steps: u32,
    total_iterations: u32,
    total_ms: f64,
    failure: Option<String>,
}

#[wasm_bindgen]
impl ArcLengthResultJs {
    /// 路径点数（= `steps + 1`，含 λ=0 的初始点）。
    #[wasm_bindgen(getter, js_name = pointCount)]
    pub fn point_count(&self) -> u32 {
        self.point_count
    }

    /// 每个路径点的自由度数（`displacements` 的行宽）。行主序：
    /// 第 k 个点的分量 = `displacements[k*dofsPerPoint .. (k+1)*dofsPerPoint]`。
    #[wasm_bindgen(getter, js_name = dofsPerPoint)]
    pub fn dofs_per_point(&self) -> u32 {
        self.dofs_per_point
    }

    /// **路径的载荷因子**（长度 = `pointCount`；首元素 0）。
    ///
    /// 实际荷载 = `λ · F_ref`（`addLoad` 给的参考荷载）。越过极限点后 λ 会下降/
    /// 反号；`limitPoints` 给出局部极大的下标。
    #[wasm_bindgen(getter, js_name = loadFactors)]
    pub fn load_factors(&self) -> Float64Array {
        self.load_factors.clone()
    }

    /// **扁平化位移路径**（长度 = `pointCount * dofsPerPoint`，点行主序）。
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }

    /// 每个路径点的**总自由度位移范数** `‖u_k‖`（长度 = `pointCount`），
    /// 便于直接画 `λ–‖u‖` 曲线。
    #[wasm_bindgen(getter, js_name = displacementNorms)]
    pub fn displacement_norms(&self) -> Float64Array {
        self.displacement_norms.clone()
    }

    /// 每个路径点的 Newton 迭代次数（长度 = `pointCount`；初始点为 0）。
    #[wasm_bindgen(getter, js_name = pointIterations)]
    pub fn point_iterations(&self) -> Uint32Array {
        self.point_iterations.clone()
    }

    /// 每个路径点切线刚度的负主元数（长度 = `pointCount`；口径同
    /// `solveNonlinear().negativePivots`，0 = 稳定、>0 = 已越过极限点）。
    #[wasm_bindgen(getter, js_name = negativePivots)]
    pub fn negative_pivots(&self) -> Uint32Array {
        self.negative_pivots.clone()
    }

    /// 每个成功步**实际使用的弧长半径** `Δs_k`（长度 = `steps`，自适应历史）。
    #[wasm_bindgen(getter, js_name = arcLengths)]
    pub fn arc_lengths(&self) -> Float64Array {
        self.arc_lengths.clone()
    }

    /// 载荷因子尺度 ψ = ‖K₀⁻¹F_ref‖（球面约束里 λ 折算成长度用的尺度）。
    #[wasm_bindgen(getter, js_name = arcScale)]
    pub fn arc_scale(&self) -> f64 {
        self.arc_scale
    }

    /// 初始弧长半径 `Δs₀ = psi·ψ·√2`。
    #[wasm_bindgen(getter, js_name = initialRadius)]
    pub fn initial_radius(&self) -> f64 {
        self.initial_radius
    }

    /// 载荷极限点在路径里的下标（λ 的局部极大；长度 = 极限点个数）。
    #[wasm_bindgen(getter, js_name = limitPoints)]
    pub fn limit_points(&self) -> Uint32Array {
        self.limit_points.clone()
    }

    /// 末态位移（长度 = 总自由度）。
    #[wasm_bindgen(getter, js_name = finalDisplacements)]
    pub fn final_displacements(&self) -> Float64Array {
        self.final_displacements.clone()
    }

    /// 末态反力（仅被约束自由度非零）。
    #[wasm_bindgen(getter, js_name = finalReactions)]
    pub fn final_reactions(&self) -> Float64Array {
        self.final_reactions.clone()
    }

    /// 末态**弹簧力** `k·u`（长度 = 总自由度；仅 `addSpring` 自由度非零）。
    /// 口径同 `solveStatic().springForces`：与位移同号 = 结构作用在地面上的力。
    /// 逐点弹簧力在核心 `ArcLengthPoint::spring_forces`（wasm 只暴露末态）。
    #[wasm_bindgen(getter, js_name = finalSpringForces)]
    pub fn final_spring_forces(&self) -> Float64Array {
        self.final_spring_forces.clone()
    }

    /// 末态逐单元端力（CSR values，与 `elementIds` 一一对应）。
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn final_element_forces(&self) -> Float64Array {
        self.final_element_forces.clone()
    }

    /// 末态端力偏移（长度 = 单元数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn final_element_force_offsets(&self) -> Uint32Array {
        self.final_element_force_offsets.clone()
    }

    /// 末态单元编号（顺序 = `Model::elements`）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn final_element_ids(&self) -> Uint32Array {
        self.final_element_ids.clone()
    }

    /// 成功完成的增量步数（= `pointCount - 1`）。
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// 是否完成了请求的 `maxSteps` 步。
    ///
    /// **不是**"收敛到 λ=1"：弧长法没有目标载荷因子。`false` 表示某步折半重试
    /// 仍不收敛而提前结束，此时已收敛的路径仍然有效（原因见 `failure`）。
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// 是否检测到失稳（路径上负主元数增加过 = 跨过极限点/切线奇异）。
    #[wasm_bindgen(getter, js_name = instabilityDetected)]
    pub fn instability_detected(&self) -> bool {
        self.instability_detected
    }

    /// 失败（未收敛）的尝试步总数（每次失败后弧长折半重试）。
    #[wasm_bindgen(getter, js_name = failedAttempts)]
    pub fn failed_attempts(&self) -> u32 {
        self.failed_attempts
    }

    /// 至少折半重试过一次的成功步数（极限点附近会明显大于 0）。
    #[wasm_bindgen(getter, js_name = retriedSteps)]
    pub fn retried_steps(&self) -> u32 {
        self.retried_steps
    }

    /// Newton 迭代总次数（含失败尝试消耗的迭代）。
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.total_iterations
    }

    /// 总耗时（ms）。
    #[wasm_bindgen(getter, js_name = totalMs)]
    pub fn total_ms(&self) -> f64 {
        self.total_ms
    }

    /// 提前结束（`converged === false`）时的可操作原因（`undefined` = 无）。
    #[wasm_bindgen(getter)]
    pub fn failure(&self) -> Option<String> {
        self.failure.clone()
    }
}

/// 把内核 [`fem_core::nonlinear::NonlinearResult`] 转成 JS 结构。
///
/// 端力与残差历史都用 CSR（扁平 values + offsets）跨 wasm 边界，避免
/// `Float64Array[]` 的小数组 GC 压力；`solveNonlinear` 与
/// `solveNonlinearIncremental` 共用这一转换，保证两个入口的返回结构一致。
fn nonlinear_to_js(r: fem_core::nonlinear::NonlinearResult) -> NonlinearResultJs {
    // 端力：扁平 values + offsets + ids（与 StaticResult 同口径）
    let mut flat: Vec<f64> = Vec::new();
    let mut offsets: Vec<u32> = Vec::with_capacity(r.element_forces.len() + 1);
    let mut ids: Vec<u32> = Vec::with_capacity(r.element_forces.len());
    offsets.push(0);
    for ef in &r.element_forces {
        flat.extend_from_slice(&ef.local);
        offsets.push(flat.len() as u32);
        ids.push(ef.element_id);
    }
    // 残差历史：同样用 CSR 压成两个数组
    let mut hist: Vec<f64> = Vec::new();
    let mut hist_off: Vec<u32> = Vec::with_capacity(r.residual_history.len() + 1);
    hist_off.push(0);
    for step in &r.residual_history {
        hist.extend_from_slice(step);
        hist_off.push(hist.len() as u32);
    }
    NonlinearResultJs {
        displacements: Float64Array::from(&r.displacements[..]),
        reactions: Float64Array::from(&r.reactions[..]),
        spring_forces: Float64Array::from(&r.spring_forces[..]),
        element_forces: Float64Array::from(&flat[..]),
        element_force_offsets: Uint32Array::from(&offsets[..]),
        element_ids: Uint32Array::from(&ids[..]),
        step_iterations: Uint32Array::from(
            &r.step_iterations
                .iter()
                .map(|&n| n as u32)
                .collect::<Vec<u32>>()[..],
        ),
        residual_history: Float64Array::from(&hist[..]),
        residual_offsets: Uint32Array::from(&hist_off[..]),
        negative_pivots: Uint32Array::from(
            &r.negative_pivots
                .iter()
                .map(|&n| u32::try_from(n).unwrap_or(u32::MAX))
                .collect::<Vec<u32>>()[..],
        ),
        instability_detected: r.instability_detected,
        snap_through_suspected: r.snap_through_suspected,
        warning: r.warning.clone(),
        iterations: r.total_iterations as u32,
        steps: r.steps as u32,
        load_factor: r.load_factor,
        converged: r.converged,
    }
}

/// **几何非线性静力分析结果**（JS 侧）。
///
/// 字段命名与线性 [`StaticResult`] 对齐，便于 bio 侧共用结果读取代码。
///
/// ## 稳定性诊断（bio 侧必须读取）
///
/// 载荷控制下若给定荷载超过结构极限荷载，主平衡路径上不存在解；Newton 可能
/// 静默收敛到**跳跃后**的另一条平衡分支并返回 `converged = true`。此时：
///
/// * [`Self::snap_through_suspected`] `=== true` —— 本次结果疑似落在跳跃后的
///   分支。静力设计结果应判为**不可用**（不要展示位移云图/配筋），提示用户
///   减小荷载、改用位移控制或弧长法；
/// * [`Self::instability_detected`] `=== true` —— 加载路径跨过了切线刚度奇异点
///   （极限点）；位移控制下越过载荷极限点也会为 true，但那是连续路径、无换支，
///   此时 `snapThroughSuspected` 为 false；
/// * [`Self::negative_pivots`] —— 每个成功增量步的切线刚度负主元数（0 = 稳定），
///   可用来定位失稳发生在哪一步；
/// * [`Self::warning`] —— 当载荷因子达到 1 且检测到失稳时给出的可操作文案
///   （`undefined` = 无警告）。
#[wasm_bindgen]
pub struct NonlinearResultJs {
    displacements: Float64Array,
    reactions: Float64Array,
    spring_forces: Float64Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    element_ids: Uint32Array,
    step_iterations: Uint32Array,
    residual_history: Float64Array,
    residual_offsets: Uint32Array,
    negative_pivots: Uint32Array,
    instability_detected: bool,
    snap_through_suspected: bool,
    warning: Option<String>,
    iterations: u32,
    steps: u32,
    load_factor: f64,
    converged: bool,
}

#[wasm_bindgen]
impl NonlinearResultJs {
    /// 最终构形下的全局位移（长度 = 总自由度）。
    ///
    /// 转动自由度是**旋转向量**（弧度）；共旋单元在大位移下不动点位移可达跨度的
    /// 数十个百分点（还有"向支座方向内缩"的轴向位移）。
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> Float64Array {
        self.displacements.clone()
    }

    /// 约束反力（含指定位移处的反力；自由自由度上为 0）。
    #[wasm_bindgen(getter)]
    pub fn reactions(&self) -> Float64Array {
        self.reactions.clone()
    }

    /// **弹簧力** `k·u`（长度 = 总自由度；仅 `addSpring` 的自由度非零）。
    ///
    /// 符号：**与位移同号** —— **结构作用在弹簧/地面上**的力（工程设计里
    /// "弹簧反力"的惯用口径：向下压弹簧为正）。对应支座反力
    /// `reactions[d] = −springForces[d]`（弹簧自由度上），与 `solveStatic().springForces`
    /// 完全同口径。
    ///
    /// 弹簧已经**纳入非线性装配**（残差加 `k·u`、切线对角加 `k`）：这里的值就是
    /// 收敛构形下的 `k·u`，不是事后线性估算。
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> Float64Array {
        self.spring_forces.clone()
    }

    /// **最终构形下的逐单元端力**（CSR values，与 `elementIds` 一一对应）。
    ///
    /// 第 `i` 个单元：`elementForces.slice(offsets[i], offsets[i+1])`，
    /// 长度 = 该单元自由度数，顺序与内核 `Element::local_u` 一致。
    ///
    /// * 共旋梁柱 / 共旋桁架 / 其它无局部转角坐标的单元 → **全局节点分量**下的
    ///   端力（`Σ相邻单元端力 = 外荷载`，符号约定见 `ElementForces`）；
    /// * 线性 `addFrame3D` 混用时 → 该单元仍是**局部**端力（12 元组）。
    ///
    /// 端力是**当前（变形后）构形**下的内力，不是初始构形。
    #[wasm_bindgen(getter, js_name = elementForces)]
    pub fn element_forces(&self) -> Float64Array {
        self.element_forces.clone()
    }

    /// 端力偏移量（`Uint32Array`，长度 = 单元数 + 1，首元素恒为 0）。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }

    /// 单元编号（`Uint32Array`，顺序 = `Model::elements`）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }

    /// **每步** Newton 迭代次数（`Uint32Array`，长度 = `steps`）。
    #[wasm_bindgen(getter, js_name = stepIterations)]
    pub fn step_iterations(&self) -> Uint32Array {
        self.step_iterations.clone()
    }

    /// Newton 迭代总次数。
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// **残差历史**（CSR：`residualHistory[residualOffsets[i] .. residualOffsets[i+1]]`
    /// = 第 `i` 个增量步的相对残差序列 `‖R‖/‖λF‖`）。
    ///
    /// 序列首项是该步**未做任何修正前**的残差，末项是最后一次迭代开始时的残差
    /// （残差判据触发 ⇒ 即收敛残差）。收敛性诊断（Newton 收敛阶、是否贴到机器
    /// 精度地板）都看这个数组；`Math.log10` 相邻两项之比就是每步的下降量级。
    #[wasm_bindgen(getter, js_name = residualHistory)]
    pub fn residual_history(&self) -> Float64Array {
        self.residual_history.clone()
    }

    /// 残差历史偏移量（长度 = `steps` + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = residualOffsets)]
    pub fn residual_offsets(&self) -> Uint32Array {
        self.residual_offsets.clone()
    }

    /// **每个成功增量步的切线刚度负主元数**（`Uint32Array`，长度 = `steps`）。
    ///
    /// 对每个收敛构型（以及疑似跳支步的位移增量中点）做 `LDL^T` 分解，统计
    /// `D` 的负元素个数，即切线刚度的负特征值个数：
    ///
    /// * 全 `0` —— 全程稳定；
    /// * 由 `0` 变为 `≥ 1` —— 加载路径跨过了极限点/失稳；
    /// * 跳支步可能只在一个步点上出现非零（求解器一步跨过了不稳定区间）。
    ///
    /// 与 [`Self::stepIterations`] 一一对应，可用来定位失稳发生在第几步。
    #[wasm_bindgen(getter, js_name = negativePivots)]
    pub fn negative_pivots(&self) -> Uint32Array {
        self.negative_pivots.clone()
    }

    /// **是否检测到失稳**：负主元数在加载过程中增加过（跨过极限点）。
    ///
    /// 载荷控制与位移控制都会置位；它本身不区分"是否落在跳跃后的分支"
    /// （那看 [`Self::snap_through_suspected`]）。
    #[wasm_bindgen(getter, js_name = instabilityDetected)]
    pub fn instability_detected(&self) -> bool {
        self.instability_detected
    }

    /// **是否疑似跳支**：结果可能落在跳跃后的平衡分支上（载荷控制越过极限点）。
    ///
    /// 位移控制下路径连续、没有换支，因此只有"位移增量突跳"才会置位。
    /// `true` 时 bio 侧应把该结果判为不可用。
    #[wasm_bindgen(getter, js_name = snapThroughSuspected)]
    pub fn snap_through_suspected(&self) -> bool {
        self.snap_through_suspected
    }

    /// 载荷因子达到 1、但加载过程中检测到失稳时的可操作警告（`undefined` = 无）。
    ///
    /// 文案说明"载荷已超过极限点，结果可能落在跳跃后的分支"，并建议改用位移
    /// 控制/弧长法复核。求解器**不会**因此返回 `Err`（是否致命由调用方判断）。
    #[wasm_bindgen(getter)]
    pub fn warning(&self) -> Option<String> {
        self.warning.clone()
    }

    /// 成功完成的增量步数（正常情况下 = `loadSteps`；发生折半重试时会更多）。
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// 最终达到的载荷因子（力控制下收敛时恒为 1；不足 1 时函数会先报错）。
    #[wasm_bindgen(getter, js_name = loadFactor)]
    pub fn load_factor(&self) -> f64 {
        self.load_factor
    }

    /// 是否收敛到 `load_factor = 1`。
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }
}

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
}

impl StagedElem {
    fn id(&self) -> u32 {
        match self {
            StagedElem::Frame3D { id, .. }
            | StagedElem::Frame3DCorotational { id, .. }
            | StagedElem::Frame3DPlastic { id, .. }
            | StagedElem::Truss { id, .. }
            | StagedElem::TrussCorotational { id, .. }
            | StagedElem::Cable { id, .. } => *id,
        }
    }

    /// 该单元端力的**参照系**：`"local"` = 局部坐标/局部自由度顺序（线性
    /// `Frame3D`、集中塑性铰 `Frame3DPlastic`）；`"global"` = 全局节点分量
    /// （共旋梁柱 / 共旋桁架 / 线性桁架 / 索）。与内核
    /// [`Element::local_end_forces`](fem_core::element::Element::local_end_forces)
    /// 的实际行为一一对应，下游据此解释 `elementForces` 的数值。
    fn force_basis(&self) -> &'static str {
        match self {
            StagedElem::Frame3D { .. } | StagedElem::Frame3DPlastic { .. } => "local",
            StagedElem::Frame3DCorotational { .. }
            | StagedElem::Truss { .. }
            | StagedElem::TrussCorotational { .. }
            | StagedElem::Cable { .. } => "global",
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
        }
    }

    fn build(&self, ndim: usize) -> Result<Box<dyn fem_core::element::Element>, JsError> {
        use fem_core::element::cable::Cable;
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
///   `elementForceTypes`。数值必须与 `bases` 一起解释（共旋单元是全局分量、
///   线性框架/塑性铰是局部），见 [`StagedNonlinearResultJs`] 各 getter 文档。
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

    /// 按阶段重放：阶段 `k` 的活动子模型 + 该阶段的增量荷载。
    fn build_stage(&self, k: usize) -> Result<(Model, Loads), JsError> {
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
            m.add_element(def.build(ndim)?).map_err(to_js_error)?;
            // ⚠️ 旧单元也必须重建自己的分布荷载（内核的调用约定：反力/端力
            // 恢复要用每个单元自己的 f_equiv）。
            for (id, comp, q1, q2) in &self.udls {
                if *id == def.id() {
                    m.set_element_local_distributed_load(*id, *comp, *q1, *q2)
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
        }
    }

    /// 新建并**显式声明**几何空间维数 `dim`（1/2/3，与 `FemModel.newWithDim` 同义）。
    #[wasm_bindgen(js_name = newWithDim)]
    pub fn new_with_dim(ndf: u32, dim: u32) -> Result<StagedFemModel, wasm_bindgen::JsError> {
        // 立即校验 dim（非法组合在建模时就报，而不是拖到 solve）
        Model::new_with_dim(ndf as usize, dim as usize).map_err(to_js_error)?;
        Ok(StagedFemModel {
            ndf: ndf as usize,
            dim: Some(dim as usize),
            nodes: Vec::new(),
            constraints: Vec::new(),
            stages: Vec::new(),
            elems: Vec::new(),
            loads: Vec::new(),
            udls: Vec::new(),
        })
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

    /// 设置单元的**局部分布荷载**（`comp`：1 = 局部 y、2 = 局部 z）。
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
    /// 必须一起读，否则数值无法解释（共旋单元是全局分量、线性框架/塑性铰是局部）。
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
    ///   （塑性铰单元端力也是局部）；
    /// * `"global"` —— 全局节点分量：`addFrame3DCorotational` /
    ///   `addTruss` / `addTrussCorotational` / `addCable`（无独立局部转角坐标）。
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
    /// 数值：例如 `frame3d-plastic` + `local`，`frame3d-corotational` + `global`。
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

/// `setElementInitialStrain2D` 的 **native 侧**绑定冒烟（wasm32 端到端由
/// `scripts/smoke-shell-initial-strain.mjs` 覆盖）。
#[cfg(test)]
mod shell_initial_strain_tests {
    use super::*;

    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    /// 绑定把三分量传进内核：自由纯膜的位移应为 `u = ε0·x`（一致应变模式）。
    #[test]
    fn set_element_initial_strain_2d_binding_drives_solver() {
        use fem_core::analysis::solve_linear;

        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.add_node(3, 1.0, 1.0, 0.0).unwrap();
        m.add_node(4, 0.0, 1.0, 0.0).unwrap();
        m.add_membrane4(1, &[1, 2, 3, 4], 200e9, 0.3, 0.1, 0.0)
            .unwrap();
        m.set_element_initial_strain_2d(1, 1e-3, -2e-4, 0.0)
            .unwrap();
        // 3 个面内刚体模态
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(2, &[1]).unwrap();

        let r = solve_linear(&m.inner, &m.loads).unwrap();
        // 节点 3 = (1,1)：u = 1e-3，v = -2e-4
        assert!(
            (r.displacements[12] - 1e-3).abs() < 1e-15,
            "节点3 ux = {:.6e}，期望 1e-3",
            r.displacements[12]
        );
        assert!(
            (r.displacements[13] + 2e-4).abs() < 1e-15,
            "节点3 uy = {:.6e}，期望 -2e-4",
            r.displacements[13]
        );
    }

    #[derive(Clone, Copy)]
    enum Shell2DKind {
        Shell4,
        Shell3,
        Membrane3,
    }

    fn build_rotated_initial_strain_model(
        kind: Shell2DKind,
        angle: f64,
        ex: f64,
        ey: f64,
        gxy: f64,
        clamped: bool,
    ) -> FemModel {
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let (c, s) = (angle.cos(), angle.sin());
        let rot = |x: f64, y: f64| [c * x - s * y, s * x + c * y, 0.0];
        let mut m = FemModel::new(6);
        let is_quad = matches!(kind, Shell2DKind::Shell4);
        let pts: &[[f64; 3]] = if is_quad {
            &[rot(0.0, 0.0), rot(1.0, 0.0), rot(1.0, 1.0), rot(0.0, 1.0)]
        } else {
            &[rot(0.0, 0.0), rot(1.0, 0.0), rot(0.0, 1.0)]
        };
        for (i, p) in pts.iter().enumerate() {
            m.add_node(i as u32 + 1, p[0], p[1], p[2]).unwrap();
        }
        match kind {
            Shell2DKind::Shell4 => m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap(),
            Shell2DKind::Shell3 => m.add_shell3(1, &[1, 2, 3], e, nu, t).unwrap(),
            Shell2DKind::Membrane3 => m.add_membrane3(1, &[1, 2, 3], e, nu, t, 0.0).unwrap(),
        }
        m.set_element_initial_strain_2d(1, ex, ey, gxy).unwrap();
        if clamped {
            for n in 1..=(pts.len() as u32) {
                m.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
            }
        } else {
            // 消除 3 个面内刚体模态（1 固定 ux,uy；2 固定 uy）+ 3 个面外刚体模态（w=0）
            m.fix_node(1, &[0, 1, 2]).unwrap();
            m.fix_node(2, &[1, 2]).unwrap();
            m.fix_node(if is_quad { 4 } else { 3 }, &[2]).unwrap();
        }
        m
    }

    /// `setElementInitialStrain2D` 在 `addShell4` / `addShell3` / `addMembrane3` 上：
    /// 局部坐标（30° 旋转）的自由膨胀与全约束应力验证。
    #[test]
    fn set_element_initial_strain_2d_shell4_shell3_membrane3_local_axes_and_stress() {
        use fem_core::analysis::solve_linear;
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let angle = std::f64::consts::FRAC_PI_6;
        let (c, s) = (angle.cos(), angle.sin());
        let (ex, ey, gxy) = (8.0e-4, -3.0e-4, 4.0e-4);
        let cm = e / (1.0 - nu * nu);
        let gm = e / (2.0 * (1.0 + nu));
        let sigxx_exp = -cm * (ex + nu * ey);
        let sigyy_exp = -cm * (ey + nu * ex);
        let tauxy_exp = -gm * gxy;

        for kind in [
            Shell2DKind::Shell4,
            Shell2DKind::Shell3,
            Shell2DKind::Membrane3,
        ] {
            let is_quad = matches!(kind, Shell2DKind::Shell4);
            let m_free = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, false);
            let r_free = solve_linear(&m_free.inner, &m_free.loads).unwrap();
            let u = &r_free.displacements;
            // 局部轴 e1=(c,s), e2=(-s,c)：刚体转动下，轴向伸长和工程剪应变是几何不变量
            let idx_y = if is_quad { 3 } else { 2 } * 6;
            let eps_e1 = c * u[6] + s * u[7];
            let eps_e2 = -s * u[idx_y] + c * u[idx_y + 1];
            let gam_12 = (-s * u[6] + c * u[7]) + (c * u[idx_y] + s * u[idx_y + 1]);
            assert!((eps_e1 - ex).abs() < 1e-11 * ex);
            assert!((eps_e2 - ey).abs() < 1e-11 * ey.abs());
            assert!((gam_12 - gxy).abs() < 1e-11 * gxy);

            let m_clamp = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, true);
            let r_clamp = solve_linear(&m_clamp.inner, &m_clamp.loads).unwrap();
            let f = &r_clamp.element_forces[0].local;
            if is_quad {
                let f2x = c * f[6] + s * f[7];
                let f3x = c * f[12] + s * f[13];
                let f3y = -s * f[12] + c * f[13];
                let f4y = -s * f[18] + c * f[19];
                assert!(((f2x + f3x) / t - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
                assert!(((f3y + f4y) / t - sigyy_exp).abs() / sigyy_exp.abs() < 1e-9);
            } else {
                let area = 0.5;
                let f2x = c * f[6] + s * f[7];
                let f2y = -s * f[6] + c * f[7];
                let f3y = -s * f[12] + c * f[13];
                assert!((f2x / (area * t) - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
                assert!((f2y / (area * t) - tauxy_exp).abs() / tauxy_exp.abs() < 1e-9);
                assert!((f3y / (area * t) - sigyy_exp).abs() / sigyy_exp.abs() < 1e-9);
            }
        }
    }

    /// `wasm32` 端验证 `setElementInitialStrain2D`（Shell4/Shell3/Membrane3）及参数/单元拒收路径。
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn set_element_initial_strain_2d_wasm_and_rejections() {
        let angle = std::f64::consts::FRAC_PI_6;
        let (c, s) = (angle.cos(), angle.sin());
        let (ex, ey, gxy) = (6.0e-4, -2.0e-4, 3.0e-4);
        let (e, nu, t) = (200e9, 0.3, 0.1);
        let cm = e / (1.0 - nu * nu);
        let sigxx_exp = -cm * (ex + nu * ey);

        for kind in [
            Shell2DKind::Shell4,
            Shell2DKind::Shell3,
            Shell2DKind::Membrane3,
        ] {
            let m_free = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, false);
            let u = m_free.solve_static().unwrap().displacements().to_vec();
            let eps_e1 = c * u[6] + s * u[7];
            assert!((eps_e1 - ex).abs() < 1e-11 * ex);

            let m_clamp = build_rotated_initial_strain_model(kind, angle, ex, ey, gxy, true);
            let f = m_clamp.solve_static().unwrap().element_forces().to_vec();
            if matches!(kind, Shell2DKind::Shell4) {
                let f2x = c * f[6] + s * f[7];
                let f3x = c * f[12] + s * f[13];
                assert!(((f2x + f3x) / t - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
            } else {
                let f2x = c * f[6] + s * f[7];
                assert!((f2x / (0.5 * t) - sigxx_exp).abs() / sigxx_exp.abs() < 1e-9);
            }
        }

        // NaN / Inf / plate4 / plate3 / unknown element rejections
        let mut m = FemModel::new(6);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 1.0, 0.0, 0.0).unwrap();
        m.add_node(3, 1.0, 1.0, 0.0).unwrap();
        m.add_node(4, 0.0, 1.0, 0.0).unwrap();
        m.add_shell4(1, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
        m.add_plate4(2, &[1, 2, 3, 4], e, nu, t, 0.0, None).unwrap();
        m.add_plate3(3, &[1, 2, 3], e, nu, t, 0.0, None).unwrap();

        for bad in [
            (f64::NAN, 0.0, 0.0),
            (0.0, f64::INFINITY, 0.0),
            (0.0, 0.0, f64::NEG_INFINITY),
        ] {
            let err = m
                .set_element_initial_strain_2d(1, bad.0, bad.1, bad.2)
                .unwrap_err();
            assert!(format!("{err:?}").contains("INVALID_MODEL"));
        }
        let err = m
            .set_element_initial_strain_2d(2, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));
        let err = m
            .set_element_initial_strain_2d(3, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));
        let err = m
            .set_element_initial_strain_2d(999, 1e-3, 0.0, 0.0)
            .unwrap_err();
        assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
    }
}

/// 补全 `fem-wasm` 导出方法、结果结构与 JS 解析/错误路径的覆盖测试。
#[cfg(test)]
mod wasm_coverage_tests {
    #![allow(unused_imports)]
    use super::*;

    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    #[test]
    fn tri3_and_cable_bindings() {
        use fem_core::analysis::solve_linear;
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        // ---- addTri3（平面应力 & 平面应变） ----
        let (e, nu, t, l, sig) = (200e9, 0.3, 0.1, 2.0, 1.0e6);
        let solve_tri3 = |plane_strain: bool| {
            let mut m = FemModel::new(2);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, l, 0.0).unwrap();
            m.add_node(4, 0.0, l, 0.0).unwrap();
            m.add_tri3(1, &[1, 2, 3], e, nu, t, plane_strain).unwrap();
            m.add_tri3(2, &[1, 3, 4], e, nu, t, plane_strain).unwrap();
            m.fix_node(1, &[0, 1]).unwrap();
            m.fix_node(4, &[0]).unwrap();
            let f = sig * l * t;
            m.add_load(2, 0, f * 0.5).unwrap();
            m.add_load(3, 0, f * 0.5).unwrap();
            solve_linear(&m.inner, &m.loads).unwrap()
        };
        let rs = solve_tri3(false);
        assert!((rs.displacements[2] - sig * l / e).abs() < 1e-12);
        assert!((rs.displacements[7] + nu * sig * l / e).abs() < 1e-12);
        let re = solve_tri3(true);
        let ex_strain = (1.0 - nu * nu) * sig / e;
        assert!((re.displacements[2] - ex_strain * l).abs() < 1e-12);

        // ---- addCable（预张力、只受拉、density） ----
        let (a, lc, eps0, rho) = (1e-4, 5.0, -1e-3, 7850.0);
        let mut mc = FemModel::new(2);
        mc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mc.add_node(2, lc, 0.0, 0.0).unwrap();
        mc.add_cable(1, 1, 2, e, a, Some(eps0), Some(rho)).unwrap();
        mc.fix_node(1, &[0, 1]).unwrap();
        mc.fix_node(2, &[0, 1]).unwrap();
        let rl = solve_linear(&mc.inner, &mc.loads).unwrap();
        let total_m: f64 = rl.mass.iter().step_by(2).sum();
        assert!((total_m - rho * a * lc).abs() < 1e-10);
        // 固定端预张力 R1 = EA*eps0（负号 = 支座拉住节点1向左）
        assert!((rl.reactions[0] - e * a * eps0).abs() / (e * a * eps0.abs()) < 1e-12);

        // 压缩松弛 vs 拉伸：无预应力索，压位移 R ≈ 0，拉位移 R = EA·Δ/L
        let cable_disp = |du: f64| {
            let mut m = FemModel::new(2);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, lc, 0.0, 0.0).unwrap();
            m.add_cable(1, 1, 2, e, a, None, None).unwrap();
            m.fix_node(1, &[0, 1]).unwrap();
            m.fix_node(2, &[1]).unwrap();
            m.prescribe_node(2, 0, du).unwrap();
            solve_static_nonlinear(&m.inner, &m.loads, &NonlinearOptions::default()).unwrap()
        };
        let rt = cable_disp(0.01);
        let rc = cable_disp(-0.01);
        let expected_t = e * a * (0.01 / lc);
        assert!((rt.reactions[2] - expected_t).abs() / expected_t < 1e-6);
        assert!(rc.reactions[2].abs() < 1e-3 * expected_t);
    }

    #[test]
    fn shell3_plate4_and_corotational_bindings() {
        use fem_core::analysis::solve_linear;
        use fem_core::nonlinear::{solve_static_nonlinear, NonlinearOptions};

        let (e, nu, t, l) = (200e9, 0.3, 0.05, 2.0);
        // addPlate4：均布面压反力 = -q*A，集中质量 = rho*t*A
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, l, 0.0, 0.0).unwrap();
        mp.add_node(3, l, l, 0.0).unwrap();
        mp.add_node(4, 0.0, l, 0.0).unwrap();
        mp.add_plate4(1, &[1, 2, 3, 4], e, nu, t, 7850.0, Some(-1000.0))
            .unwrap();
        for n in 1..=4u32 {
            mp.fix_node(n, &[0, 1, 2, 3, 4, 5]).unwrap();
        }
        let rp = solve_linear(&mp.inner, &mp.loads).unwrap();
        let rz: f64 = rp.reactions.iter().skip(2).step_by(6).sum();
        assert!((rz - 1000.0 * l * l).abs() < 1e-6);
        let mass_z: f64 = rp.mass.iter().skip(2).step_by(6).sum();
        assert!((mass_z - 7850.0 * t * l * l).abs() < 1e-9);

        // addShell3：节点弯剪
        let mut ms3 = FemModel::new(6);
        ms3.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms3.add_node(2, l, 0.0, 0.0).unwrap();
        ms3.add_node(3, 0.0, l, 0.0).unwrap();
        ms3.add_shell3(1, &[1, 2, 3], e, nu, t).unwrap();
        ms3.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.fix_node(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.add_load(2, 2, -100.0).unwrap();
        let rs3 = solve_linear(&ms3.inner, &ms3.loads).unwrap();
        assert!(rs3.displacements[8] < 0.0);

        // addPlate4Corotational / addShell4Corotational：悬臂非线性
        let run_quad_corot = |is_shell: bool| {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, 1.0, 0.0).unwrap();
            m.add_node(4, 0.0, 1.0, 0.0).unwrap();
            if is_shell {
                m.add_shell4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                    .unwrap();
            } else {
                m.add_plate4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                    .unwrap();
            }
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
            solve_static_nonlinear(
                &m.inner,
                &m.loads,
                &NonlinearOptions {
                    load_steps: 2,
                    max_iter: 30,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let rpc = run_quad_corot(false);
        let rsc = run_quad_corot(true);
        assert!(rpc.converged && rpc.displacements[8] < 0.0);
        assert!(rsc.converged && rsc.displacements[8] < 0.0);

        // addMembrane4Corotational + setShellMembraneLoad
        let mut mmc = FemModel::new(6);
        mmc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mmc.add_node(2, 1.0, 0.0, 0.0).unwrap();
        mmc.add_node(3, 1.0, 1.0, 0.0).unwrap();
        mmc.add_node(4, 0.0, 1.0, 0.0).unwrap();
        mmc.add_membrane4_corotational(1, &[1, 2, 3, 4], e, nu, 0.05, 0.0)
            .unwrap();
        mmc.set_shell_membrane_load(1, 1000.0, 0.0).unwrap();
        mmc.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mmc.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rmc = solve_static_nonlinear(
            &mmc.inner,
            &mmc.loads,
            &NonlinearOptions {
                load_steps: 2,
                max_iter: 30,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(rmc.converged && rmc.displacements[6] > 0.0);
    }

    #[test]
    fn thermal_shell_frame_and_section_depth_bindings() {
        use fem_core::analysis::solve_linear;

        let (e, nu, alpha) = (200e9, 0.3, 1.2e-5);
        // setShellTemperature: 均匀升温自由膨胀 + 温度梯度全固支弯矩
        let mut ms = FemModel::new(6);
        ms.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms.add_node(2, 1.0, 0.0, 0.0).unwrap();
        ms.add_node(3, 1.0, 1.0, 0.0).unwrap();
        ms.add_node(4, 0.0, 1.0, 0.0).unwrap();
        ms.add_shell4(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, None)
            .unwrap();
        ms.set_shell_temperature(1, 40.0, 0.0, alpha).unwrap();
        ms.fix_node(1, &[0, 1, 2]).unwrap();
        ms.fix_node(2, &[1, 2]).unwrap();
        ms.fix_node(4, &[2]).unwrap();
        let rs = solve_linear(&ms.inner, &ms.loads).unwrap();
        assert!((rs.displacements[6] - alpha * 40.0).abs() < 1e-12);

        // setFrameTemperature + setFrameSectionDepth: 固支梁端弯矩 = E·Iy·α·ΔTg/h
        let (a, iy, iz, j, l, depth, dtg) = (0.01, 2.0e-4, 1.0e-4, 1e-4, 4.0, 0.5, 30.0);
        let mut mf = FemModel::new(6);
        mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mf.add_node(2, l, 0.0, 0.0).unwrap();
        mf.add_frame3d(
            1, 1, 2, e, a, iy, iz, j, false, false, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )
        .unwrap();
        mf.set_frame_section_depth(1, depth).unwrap();
        mf.set_frame_temperature(1, 0.0, dtg, alpha).unwrap();
        mf.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mf.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        let rf = solve_linear(&mf.inner, &mf.loads).unwrap();
        let m_exp = e * iy * alpha * dtg / depth;
        assert!((rf.reactions[4].abs() - m_exp).abs() / m_exp < 1e-10);
    }

    #[test]
    fn pattern_table_and_ground_motion_bindings() {
        use fem_core::transient::{solve_transient, TransientOptions};

        let (k, mass, dt, steps) = (1000.0, 10.0, 0.005, 20);
        let mk = || {
            let mut m = FemModel::new(1);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_spring(1, 0, k).unwrap();
            m.add_nodal_mass(1, 0, mass).unwrap();
            m
        };
        let mut mt = mk();
        mt.add_pattern_table(1, 0, &[0.0, 1.0], &[100.0, 100.0])
            .unwrap();
        let rt = solve_transient(
            &mt.inner,
            &mt.patterns,
            &TransientOptions {
                dt,
                steps,
                ..Default::default()
            },
        )
        .unwrap();

        let mut mg = mk();
        mg.set_ground_motion(0, "const", -10.0, 0.0, 0.0).unwrap();
        let rg = solve_transient(
            &mg.inner,
            &mg.patterns,
            &TransientOptions {
                dt,
                steps,
                ground_motion: mg.ground_motion.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((rt.displacements[steps][0] - rg.displacements[steps][0]).abs() < 1e-12);

        let mut mgt = mk();
        mgt.set_ground_motion_table(0, &[0.0, 1.0], &[-10.0, -10.0])
            .unwrap();
        let rgt = solve_transient(
            &mgt.inner,
            &mgt.patterns,
            &TransientOptions {
                dt,
                steps,
                ground_motion: mgt.ground_motion.clone(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!((rgt.displacements[steps][0] - rg.displacements[steps][0]).abs() < 1e-12);

        mg.clear_ground_motion();
        assert!(mg.ground_motion.is_none());
    }

    #[test]
    fn staged_new_with_dim_and_stage_count_binding() {
        use fem_core::staged::{
            solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearStage,
        };

        let mut st = StagedFemModel::new_with_dim(3, 2).unwrap();
        assert_eq!(st.stage_count(), 0);
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 4.0, 0.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1, 2]).unwrap();
        st.fix_node(2, &[1, 2]).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 1);
        assert_eq!(st.stage_count(), 1);
        st.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
        st.add_load(2, 0, 1000.0).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 2);
        assert_eq!(st.stage_count(), 2);

        let models = [st.build_stage(0).unwrap(), st.build_stage(1).unwrap()];
        let stages = [
            StagedNonlinearStage {
                model: &models[0].0,
                loads: &models[0].1,
                gravity: 0.0,
            },
            StagedNonlinearStage {
                model: &models[1].0,
                loads: &models[1].1,
                gravity: 0.0,
            },
        ];
        let r = solve_staged_nonlinear(&stages, &StagedNonlinearOptions::default()).unwrap();
        assert!(r.converged);
        let expect = 1000.0 * 4.0 / (200e9 * 0.01);
        assert!((r.stages[1].displacements[3] - expect).abs() / expect < 1e-10);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn version_and_tri3_and_cable_in_wasm() {
        let v = version();
        assert_eq!(v, fem_core::KERNEL_VERSION);
        assert!(!v.is_empty());

        let (e, nu, t, l, sig) = (200e9, 0.3, 0.1, 2.0, 1.0e6);
        let mut m = FemModel::new(2);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, l, 0.0, 0.0).unwrap();
        m.add_node(3, l, l, 0.0).unwrap();
        m.add_node(4, 0.0, l, 0.0).unwrap();
        m.add_tri3(1, &[1, 2, 3], e, nu, t, false).unwrap();
        m.add_tri3(2, &[1, 3, 4], e, nu, t, false).unwrap();
        m.fix_node(1, &[0, 1]).unwrap();
        m.fix_node(4, &[0]).unwrap();
        m.add_load(2, 0, sig * l * t * 0.5).unwrap();
        m.add_load(3, 0, sig * l * t * 0.5).unwrap();
        let u = m.solve_static().unwrap().displacements().to_vec();
        assert!((u[2] - sig * l / e).abs() < 1e-12);

        let mut mc = FemModel::new(2);
        mc.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mc.add_node(2, 5.0, 0.0, 0.0).unwrap();
        mc.add_cable(1, 1, 2, e, 1e-4, Some(-1e-3), None).unwrap();
        mc.fix_node(1, &[0, 1]).unwrap();
        mc.fix_node(2, &[1]).unwrap();
        mc.add_spring(2, 0, 1e3).unwrap();
        // 预张力 = 20 kN；施加 30 kN 拉力 ⇒ 净正伸长、左端负反力
        mc.add_load(2, 0, 30_000.0).unwrap();
        let rn = mc.solve_nonlinear(2, 20, 1e-8).unwrap();
        assert!(rn.converged());
        assert!(rn.displacements().to_vec()[2] > 0.0);
        assert!(rn.reactions().to_vec()[0] < 0.0);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn shell3_plate4_corotational_and_thermal_in_wasm() {
        let (e, nu, t, l) = (200e9, 0.3, 0.05, 2.0);
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, l, 0.0, 0.0).unwrap();
        mp.add_node(3, l, l, 0.0).unwrap();
        mp.add_node(4, 0.0, l, 0.0).unwrap();
        mp.add_plate4(1, &[1, 2, 3, 4], e, nu, t, 0.0, Some(-1000.0))
            .unwrap();
        mp.fix_node(1, &[2, 3, 4]).unwrap();
        mp.fix_node(2, &[2, 3, 4]).unwrap();
        mp.fix_node(3, &[2, 3, 4]).unwrap();
        mp.fix_node(4, &[2, 3, 4]).unwrap();
        let rp = mp.solve_static().unwrap();
        assert!(!rp.auto_constrained().to_vec().is_empty());

        let mut ms3 = FemModel::new(6);
        ms3.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms3.add_node(2, l, 0.0, 0.0).unwrap();
        ms3.add_node(3, 0.0, l, 0.0).unwrap();
        ms3.add_shell3(1, &[1, 2, 3], e, nu, t).unwrap();
        ms3.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.fix_node(3, &[0, 1, 2, 3, 4, 5]).unwrap();
        ms3.add_load(2, 2, -100.0).unwrap();
        assert!(ms3.solve_static().unwrap().displacements().to_vec()[8] < 0.0);

        for kind in 0..3 {
            let mut m = FemModel::new(6);
            m.add_node(1, 0.0, 0.0, 0.0).unwrap();
            m.add_node(2, l, 0.0, 0.0).unwrap();
            m.add_node(3, l, 1.0, 0.0).unwrap();
            m.add_node(4, 0.0, 1.0, 0.0).unwrap();
            match kind {
                0 => {
                    m.add_plate4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                        .unwrap();
                }
                1 => {
                    m.add_shell4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, Some(-100.0))
                        .unwrap();
                }
                _ => {
                    m.add_membrane4_corotational(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0)
                        .unwrap();
                    m.set_shell_membrane_load(1, 1000.0, 0.0).unwrap();
                }
            }
            m.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
            m.fix_node(4, &[0, 1, 2, 3, 4, 5]).unwrap();
            assert!(m.solve_nonlinear(2, 30, 1e-8).unwrap().converged());
        }

        // setShellTemperature + setFrameTemperature + setFrameSectionDepth + rejections
        let alpha = 1.2e-5;
        let mut ms = FemModel::new(6);
        ms.add_node(1, 0.0, 0.0, 0.0).unwrap();
        ms.add_node(2, 1.0, 0.0, 0.0).unwrap();
        ms.add_node(3, 1.0, 1.0, 0.0).unwrap();
        ms.add_node(4, 0.0, 1.0, 0.0).unwrap();
        ms.add_shell4(1, &[1, 2, 3, 4], e, nu, 0.1, 0.0, None)
            .unwrap();
        ms.set_shell_temperature(1, 25.0, 0.0, alpha).unwrap();
        ms.fix_node(1, &[0, 1, 2]).unwrap();
        ms.fix_node(2, &[1, 2]).unwrap();
        ms.fix_node(4, &[2]).unwrap();
        assert!(
            (ms.solve_static().unwrap().displacements().to_vec()[6] - alpha * 25.0).abs() < 1e-12
        );
        let err = ms.set_frame_section_depth(1, 0.3).unwrap_err();
        assert!(format!("{err:?}").contains("NOT_IMPLEMENTED"));

        let mut mf = FemModel::new(6);
        mf.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mf.add_node(2, 4.0, 0.0, 0.0).unwrap();
        mf.add_frame3d(
            1, 1, 2, e, 0.01, 2e-4, 1e-4, 1e-4, false, false, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None,
        )
        .unwrap();
        mf.set_frame_section_depth(1, 0.5).unwrap();
        mf.set_frame_temperature(1, 0.0, 30.0, alpha).unwrap();
        mf.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mf.fix_node(2, &[0, 1, 2, 3, 4, 5]).unwrap();
        let m_exp = e * 2e-4 * alpha * 30.0 / 0.5;
        assert!(
            (mf.solve_static().unwrap().reactions().to_vec()[4].abs() - m_exp).abs() / m_exp
                < 1e-10
        );
        for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let err = mf.set_frame_section_depth(1, bad).unwrap_err();
            assert!(format!("{err:?}").contains("INVALID_MODEL"));
        }
        let err = mf.set_frame_section_depth(99, 0.5).unwrap_err();
        assert!(format!("{err:?}").contains("UNKNOWN_ELEMENT"));
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn staged_fem_model_and_result_getters_in_wasm() {
        let err = StagedFemModel::new_with_dim(2, 3)
            .err()
            .expect("非法 dim 应返回 Err");
        assert!(format!("{err:?}").contains("INVALID_MODEL"));

        let mut st = StagedFemModel::new_with_dim(3, 2).unwrap();
        assert_eq!(st.stage_count(), 0);
        st.add_node(1, 0.0, 0.0, 0.0).unwrap();
        st.add_node(2, 4.0, 0.0, 0.0).unwrap();
        st.fix_node(1, &[0, 1, 2]).unwrap();
        st.fix_node(2, &[1, 2]).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 1);
        assert_eq!(st.stage_count(), 1);
        st.add_truss(1, 1, 2, 200e9, 0.01, None).unwrap();
        st.add_load(2, 0, 1000.0).unwrap();
        assert_eq!(st.begin_stage(0.0).unwrap(), 2);
        assert_eq!(st.stage_count(), 2);

        let r = st.solve(30, 1e-10, 2).unwrap();
        assert!(r.converged());
        assert_eq!(r.dofs(), 6);
        assert_eq!(r.stage_count(), 2);
        assert_eq!(r.displacements().to_vec().len(), 12);
        assert_eq!(r.reactions().to_vec().len(), 12);
        assert_eq!(r.iterations().to_vec().len(), 2);
        assert_eq!(r.activated().to_vec(), vec![1]);
        assert_eq!(r.activated_offsets().to_vec(), vec![0, 1, 1]);
        assert_eq!(r.element_ids().to_vec(), vec![1, 1]);
        assert_eq!(r.element_force_offsets().to_vec(), vec![0, 4, 8]);
        assert_eq!(r.element_force_stage_offsets().to_vec(), vec![0, 1, 2]);
        assert_eq!(r.element_forces().to_vec().len(), 8);
        assert_eq!(r.element_force_bases().length(), 2);
        assert_eq!(r.element_force_types().length(), 2);
        assert_eq!(r.final_displacements().to_vec().len(), 6);
        assert_eq!(r.final_reactions().to_vec().len(), 6);
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn transient_pdelta_buckling_and_arclength_getters_in_wasm() {
        // ---- TransientResultJs + GroundMotion ----
        let (k, mass, dt, steps) = (1000.0, 10.0, 0.005, 20);
        let mut mt = FemModel::new(1);
        mt.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mt.add_spring(1, 0, k).unwrap();
        mt.add_nodal_mass(1, 0, mass).unwrap();
        mt.add_pattern_table(1, 0, &[0.0, 1.0], &[100.0, 100.0])
            .unwrap();
        let tr = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr.time().to_vec().len(), steps as usize + 1);
        assert_eq!(tr.displacements().length(), steps + 1);
        assert_eq!(tr.velocities().length(), steps + 1);
        assert_eq!(tr.accelerations().length(), steps + 1);
        assert_eq!(tr.spring_forces().length(), steps + 1);
        assert_eq!(tr.energy().to_vec().len(), steps as usize + 1);

        mt.set_ground_motion(0, "const", -10.0, 0.0, 0.0).unwrap();
        let tr_gm = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr_gm.time().to_vec().len(), steps as usize + 1);
        mt.set_ground_motion_table(0, &[0.0, 1.0], &[-10.0, -10.0])
            .unwrap();
        let tr_gmt = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        assert_eq!(tr_gmt.energy().to_vec().len(), steps as usize + 1);
        mt.clear_ground_motion();
        let tr_clr = mt.solve_transient_js(dt, steps, 0.0, 0.0).unwrap();
        let u_tab = Float64Array::from(tr.displacements().get(steps)).to_vec()[0];
        let u_clr = Float64Array::from(tr_clr.displacements().get(steps)).to_vec()[0];
        assert!((u_tab - u_clr).abs() < 1e-12);
        let err = mt.set_ground_motion(3, "const", 1.0, 0.0, 0.0).unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_OPTIONS"));

        // ---- PDeltaResultJs.iterationHistory ----
        let (e, a, i, l) = (3.0e10, 0.16, 2.133e-3, 4.0);
        let pcr = std::f64::consts::PI * std::f64::consts::PI * e * i / (4.0 * l * l);
        let mut mp = FemModel::new(6);
        mp.add_node(1, 0.0, 0.0, 0.0).unwrap();
        mp.add_node(2, 0.0, 0.0, l).unwrap();
        mp.add_frame3d(
            1,
            1,
            2,
            e,
            a,
            i,
            i,
            2.0 * i,
            false,
            false,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        mp.fix_node(1, &[0, 1, 2, 3, 4, 5]).unwrap();
        mp.add_load(2, 0, 10000.0).unwrap();
        mp.add_load(2, 2, -0.5 * pcr).unwrap();
        let pd = mp.solve_p_delta(0, 1e-10).unwrap();
        assert!(pd.converged());
        assert_eq!(
            pd.iteration_history().to_vec().len(),
            pd.iterations() as usize
        );

        // ---- BucklingResultJs.modes ----
        let mut mb = FemModel::new(6);
        for k_i in 0..=6u32 {
            mb.add_node(k_i + 1, l * k_i as f64 / 6.0, 0.0, 0.0)
                .unwrap();
        }
        for k_i in 1..=6u32 {
            mb.add_frame3d(
                k_i,
                k_i,
                k_i + 1,
                e,
                a,
                i,
                i,
                2.0 * i,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap();
        }
        mb.fix_node(1, &[0, 1, 2, 3]).unwrap();
        mb.fix_node(7, &[1, 2]).unwrap();
        mb.add_load(7, 0, -1000.0).unwrap();
        let bk = mb.solve_buckling_js(2).unwrap();
        assert!(bk.converged());
        assert!(bk.iterations() > 0);
        assert!(!bk.factors().to_vec().is_empty());
        assert!(bk.modes().length() >= 1);
        assert_eq!(
            Float64Array::from(bk.modes().get(0)).to_vec().len(),
            mb.n_dofs() as usize
        );

        // ---- ArcLengthResultJs.{limitPoints, totalMs} ----
        let mut ma = FemModel::new(2);
        ma.add_node(1, -2.0, 0.0, 0.0).unwrap();
        ma.add_node(2, 0.0, 0.1, 0.0).unwrap();
        ma.add_node(3, 2.0, 0.0, 0.0).unwrap();
        ma.add_truss_corotational(1, 1, 2, 200e9, 1e-4, None)
            .unwrap();
        ma.add_truss_corotational(2, 2, 3, 200e9, 1e-4, None)
            .unwrap();
        ma.fix_node(1, &[0, 1]).unwrap();
        ma.fix_node(3, &[0, 1]).unwrap();
        ma.fix_node(2, &[0]).unwrap();
        ma.add_load(2, 1, -1.0e4).unwrap();
        let arc = ma.solve_arc_length(30, 40, 1e-8, 0.15).unwrap();
        assert!(!arc.limit_points().to_vec().is_empty());
        assert!(arc.total_ms().is_finite() && arc.total_ms() >= 0.0);
        assert!(arc.instability_detected());
        assert_eq!(arc.point_count(), arc.steps() + 1);
        assert_eq!(arc.dofs_per_point(), 6);
        assert_eq!(
            arc.load_factors().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.displacements().to_vec().len(),
            (arc.point_count() * 6) as usize
        );
        assert_eq!(
            arc.displacement_norms().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.point_iterations().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(
            arc.negative_pivots().to_vec().len(),
            arc.point_count() as usize
        );
        assert_eq!(arc.arc_lengths().to_vec().len(), arc.steps() as usize);
        assert!(arc.arc_scale() > 0.0 && arc.initial_radius() > 0.0);
        assert_eq!(arc.final_displacements().to_vec().len(), 6);
        assert_eq!(arc.final_reactions().to_vec().len(), 6);
        assert_eq!(arc.final_spring_forces().to_vec().len(), 6);
        assert_eq!(arc.final_element_ids().to_vec(), vec![1, 2]);
        assert_eq!(arc.final_element_force_offsets().to_vec(), vec![0, 4, 8]);
        assert_eq!(arc.final_element_forces().to_vec().len(), 8);
        let _ = (
            arc.failed_attempts(),
            arc.retried_steps(),
            arc.iterations(),
            arc.failure(),
        );
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn parse_influence_responses_and_parse_convoy_rejections_in_wasm() {
        let obj_with = |entries: &[(&str, JsValue)]| -> JsValue {
            let o = js_sys::Object::new();
            for (k, v) in entries {
                let _ = js_sys::Reflect::set(&o, &JsValue::from_str(k), v);
            }
            o.into()
        };
        let arr_of = |items: Vec<JsValue>| -> JsValue {
            let a = js_sys::Array::new();
            for v in items {
                a.push(&v);
            }
            a.into()
        };

        // parse_influence_responses invalid cases
        assert!(parse_influence_responses(&JsValue::NULL).is_err());
        assert!(parse_influence_responses(&JsValue::UNDEFINED).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::NULL])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::UNDEFINED])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![JsValue::from_f64(1.0)])).is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[(
            "kind",
            JsValue::from_f64(1.0)
        )])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[(
            "kind",
            JsValue::from_str("bad")
        )])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("displacement")),
            ("node", JsValue::NULL),
            ("comp", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("reaction")),
            ("node", JsValue::from_f64(-1.0)),
            ("comp", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("endForce")),
            ("element", JsValue::from_f64(1.5)),
            ("index", JsValue::from_f64(0.0)),
        ])]))
        .is_err());
        assert!(parse_influence_responses(&arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("endForce")),
            ("element", JsValue::from_f64(1.0)),
            ("index", JsValue::from_f64(f64::NAN)),
        ])]))
        .is_err());

        // parse_convoy invalid cases
        assert!(parse_convoy(&JsValue::NULL).is_err());
        assert!(parse_convoy(&arr_of(vec![JsValue::from_str("bad")])).is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![JsValue::from_f64(0.0)])])).is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::UNDEFINED,
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(-1.0),
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.5),
            JsValue::from_f64(1.0)
        ])]))
        .is_err());
        assert!(parse_convoy(&arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_str("1")
        ])]))
        .is_err());

        // solve_moving_envelope_js rejects NaN magnitude
        let mut m = FemModel::new(3);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 5.0, 0.0, 0.0).unwrap();
        m.add_frame2d(1, 1, 2, 200e9, 0.01, 1e-4, false, false, None, None)
            .unwrap();
        m.fix_node(1, &[0, 1, 2]).unwrap();
        let ok_resp = arr_of(vec![obj_with(&[
            ("kind", JsValue::from_str("displacement")),
            ("node", JsValue::from_f64(2.0)),
            ("comp", JsValue::from_f64(1.0)),
        ])]);
        let bad_convoy = arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_f64(f64::NAN),
        ])]);
        let err = m
            .solve_moving_envelope_js(&[1, 2], 1, -1.0, bad_convoy, ok_resp.clone(), None)
            .unwrap_err();
        assert!(format!("{err:?}").contains("INVALID_MODEL"));

        // non-finite gravity rejections
        let err_sg = match m.solve_static_with_gravity(f64::NAN) {
            Err(e) => e,
            Ok(_) => panic!("solve_static_with_gravity(NaN) should return Err"),
        };
        assert!(format!("{err_sg:?}").contains("INVALID_MODEL"));
        let err_ig = m
            .solve_influence_lines_js(&[1, 2], 1, -1.0, ok_resp.clone(), Some(f64::NAN))
            .unwrap_err();
        assert!(format!("{err_ig:?}").contains("INVALID_MODEL"));
        let ok_convoy = arr_of(vec![arr_of(vec![
            JsValue::from_f64(0.0),
            JsValue::from_f64(1.0),
        ])]);
        let err_eg = m
            .solve_moving_envelope_js(&[1, 2], 1, -1.0, ok_convoy, ok_resp, Some(f64::INFINITY))
            .unwrap_err();
        assert!(format!("{err_eg:?}").contains("INVALID_MODEL"));
    }
}
