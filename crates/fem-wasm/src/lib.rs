//! `fem-wasm` —— JS/TS 绑定层。
//!
//! 原则（见 `ROADMAP.md` §7）：
//! * 内核不感知 JS，跨界只传 `Float64Array` / `Uint32Array` / `serde` 结构；
//! * 结果以**拷贝**方式返回（wasm 内存增长会让 JS 侧视图失效，拷贝最安全）；
//! * 错误映射为带**稳定错误码**的 JS 异常，便于前端分支处理。

use fem_core::analysis::{solve_linear_with, Loads};
use fem_core::element::continuum::{Hex8, Quad4, Tet4, Tri3};
use fem_core::element::shell4::Shell4;
use fem_core::material::PlaneKind;
use fem_core::element::frame2d::{Frame2D, Releases2D};
use fem_core::element::frame3d::Frame3D;
use fem_core::element::link::Link;
use fem_core::element::truss::Truss;
use fem_core::buckling::{solve_buckling, BucklingOptions};
use fem_core::modal::{solve_modal, ModalOptions};
use fem_core::transient::{solve_transient, LoadPattern, TimeSeries, TransientOptions};
use fem_core::model::Model;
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
        r.kind, n, r.dofs, t.nnz, t.fill_ratio, t.assembly_ms, t.symbolic_ms, t.numeric_ms,
        t.solve_ms, t.total_ms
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
}

#[wasm_bindgen]
impl FemModel {
    /// 新建模型。`ndf` = 每节点自由度个数（1D=1, 2D=2, 3D=3）。
    ///
    /// 注意：wasm ABI 不支持 `usize`，跨界一律用 `u32`。
    #[wasm_bindgen(constructor)]
    pub fn new(ndf: u32) -> FemModel {
        FemModel {
            inner: Model::new(ndf as usize),
            loads: Loads::new(),
            patterns: Vec::new(),
        }
    }

    /// 添加节点。
    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(&mut self, id: u32, x: f64, y: f64, z: f64) -> Result<(), wasm_bindgen::JsError> {
        self.inner.add_node(id, [x, y, z]).map_err(to_js_error)
    }

    /// 添加轴向杆单元（1D/2D/3D 通用，取模型的 ndf）。
    #[wasm_bindgen(js_name = addTruss)]
    pub fn add_truss(
        &mut self,
        id: u32,
        n1: u32,
        n2: u32,
        e: f64,
        a: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let ncomp = self.inner.ndf;
        self.inner
            .add_element(Box::new(Truss::new(id, [n1, n2], e, a, ncomp)))
            .map_err(to_js_error)
    }

    /// 添加**平面框架单元**（2 节点，每节点 3 自由度 u/v/θz）。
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

    /// 添加**六面体实体单元**（8 节点，3 自由度/节点）。
    #[wasm_bindgen(js_name = addHex8)]
    pub fn add_hex8(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 8] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addHex8 需要 8 个节点"))?;
        self.inner
            .add_element(Box::new(Hex8::new(id, n, e, nu)))
            .map_err(to_js_error)
    }

    /// 添加**四面体实体单元**（4 节点，常应变）。
    #[wasm_bindgen(js_name = addTet4)]
    pub fn add_tet4(
        &mut self,
        id: u32,
        nodes: &[u32],
        e: f64,
        nu: f64,
    ) -> Result<(), wasm_bindgen::JsError> {
        let n: [u32; 4] = nodes
            .try_into()
            .map_err(|_| wasm_bindgen::JsError::new("[INVALID_MODEL] addTet4 需要 4 个节点"))?;
        self.inner
            .add_element(Box::new(Tet4::new(id, n, e, nu)))
            .map_err(to_js_error)
    }

    /// 添加**空间框架单元**（2 节点，每节点 6 自由度）。
    ///
    /// 局部 x 轴沿杆轴，局部 y 轴取全局 x–y 平面内与杆轴垂直的方向。
    ///
    /// **默认 Timoshenko（含剪切变形）**：剪切面积 `A_s = κ·A`（矩形截面
    /// `κ = 5/6`，见 `fem_core::element::frame3d::SHEAR_FACTOR_RECT`），
    /// 剪切模量 `G = E/(2(1+ν))`；**扭转刚度 `GJ` 也用同一个 `G`**。
    ///
    /// * `nu` —— 泊松比。`None` → **0.3**。⚠️ 0.3 只是**本 wasm 绑定层**的缺省，
    ///   内核 `Frame3D::new` 要求调用方必填 ν（不再写死 0.3）。
    /// * `as_y` / `as_z` —— 局部 y / z 向剪切面积。`None` → `κ·A`。
    ///   `as_y` 用于**绕 z** 弯曲（局部 y 向剪力），`as_z` 用于**绕 y** 弯曲。
    ///   传 JS `Number.POSITIVE_INFINITY`（Rust `f64::INFINITY`）即该方向退化为
    ///   Euler–Bernoulli，可作为与经典梁理论对拍的开关。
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
    ) -> Result<(), wasm_bindgen::JsError> {
        use fem_core::element::frame3d::{Releases3D, SHEAR_FACTOR_RECT};
        // 0.3 仅是 wasm 层的兼容缺省；内核不假定 ν
        let nu = nu.unwrap_or(0.3);
        let mut el = Frame3D::new(id, [n1, n2], e, nu, a, iy, iz, j).with_releases(
            if hinge1 {
                Releases3D::hinge()
            } else {
                Releases3D::fixed()
            },
            if hinge2 {
                Releases3D::hinge()
            } else {
                Releases3D::fixed()
            },
        );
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
        self.inner.add_element(Box::new(el)).map_err(to_js_error)
    }

    /// 施加位移约束。
    #[wasm_bindgen(js_name = fixNode)]
    pub fn fix_node(&mut self, node: u32, comps: &[u32]) -> Result<(), wasm_bindgen::JsError> {
        let comps: Vec<usize> = comps.iter().map(|&c| c as usize).collect();
        self.inner.fix(node, &comps).map_err(to_js_error)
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
    /// 弹簧只把 `k` 加到该自由度的对角：**增加刚度、不影响质量**，
    /// 静力（含自重）/模态/时程/屈曲都会自动包含它。它不是单元、不产生 `f_int`。
    ///
    /// ⚠️ `solveStaticNonlinear`（Newton 非线性静力）的装配只遍历单元，
    /// **不包含**节点弹簧：在含弹簧的模型上做非线性静力会静默忽略弹簧。
    /// 需要弹簧参与非线性时，请改用 `addLink` 把它建成单元。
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

    /// 添加集中荷载（节点 + 自由度分量）。
    #[wasm_bindgen(js_name = addLoad)]
    pub fn add_load(&mut self, node: u32, comp: u32, value: f64) -> Result<(), wasm_bindgen::JsError> {
        self.loads.insert((node, comp as usize), value);
        Ok(())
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
        let series = match kind {
            "const" => TimeSeries::Constant(a),
            "linear" => TimeSeries::Linear { f0: a, slope: b },
            "trig" => TimeSeries::Trig {
                amp: a,
                period: b,
                phase: c,
            },
            other => {
                return Err(wasm_bindgen::JsError::new(&format!(
                    "[INVALID_MODEL] 未知时间序列类型: {other}"
                )))
            }
        };
        self.patterns.push(LoadPattern {
            node,
            comp: comp as usize,
            series,
        });
        Ok(())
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
            energy: Float64Array::from(&r.energy[..]),
        })
    }

    /// **模态分析**：返回前 `num_modes` 阶自振频率与振型。
    ///
    /// 质量来自材料密度（自重）与 `addNodalMass` 指定的节点集中质量。
    #[wasm_bindgen(js_name = solveModal)]
    pub fn solve_modal_js(
        &self,
        num_modes: u32,
    ) -> Result<ModalResultJs, wasm_bindgen::JsError> {
        let opts = ModalOptions {
            num_modes: num_modes as usize,
            ..Default::default()
        };
        let r = solve_modal(&self.inner, &opts).map_err(to_js_error)?;
        let modes = js_sys::Array::new();
        for m in &r.modes {
            modes.push(&Float64Array::from(&m[..]));
        }
        Ok(ModalResultJs {
            frequencies: Float64Array::from(&r.frequencies[..]),
            eigenvalues: Float64Array::from(&r.eigenvalues[..]),
            modes,
            iterations: r.iterations as u32,
            converged: r.converged,
        })
    }

    /// 添加**节点集中质量**（动力/模态分析用）。
    #[wasm_bindgen(js_name = addNodalMass)]
    pub fn add_nodal_mass(&mut self, node: u32, comp: u32, mass: f64) -> Result<(), wasm_bindgen::JsError> {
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
        Ok(StaticResult {
            displacements: Float64Array::from(&r.displacements[..]),
            reactions: Float64Array::from(&r.reactions[..]),
            spring_forces: Float64Array::from(&r.spring_forces[..]),
            element_forces: Float64Array::from(&flat[..]),
            element_force_offsets: Uint32Array::from(&offsets[..]),
            element_ids: Uint32Array::from(&ids[..]),
            mass: Float64Array::from(&r.mass[..]),
            n_dofs: r.n_dofs as u32,
            n_system_dofs: r.n_system_dofs as u32,
        })
    }
}

/// 静力线性分析结果。
///
/// 注意：`js_sys::Float64Array` 不是 `Copy`，所以字段必须私有、
/// 通过 `#[wasm_bindgen(getter)]` 方法暴露（`Float64Array` 是 `Clone`，可以安全克隆）。
#[wasm_bindgen]
pub struct StaticResult {
    displacements: Float64Array,
    reactions: Float64Array,
    spring_forces: Float64Array,
    element_forces: Float64Array,
    element_force_offsets: Uint32Array,
    element_ids: Uint32Array,
    mass: Float64Array,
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

    /// **弹簧力** `k·u`（长度 = 总自由度数；仅弹簧支座自由度非零）。
    ///
    /// 符号：**与位移同号**，即结构作用在弹簧/地面上的力（"弹簧反力"）。
    /// 与 `reactions` 的关系：弹簧自由度上 `springForces[d] = −reactions[d]`。
    ///
    /// 平动分量单位 N，转动分量单位 N·m。
    #[wasm_bindgen(getter, js_name = springForces)]
    pub fn spring_forces(&self) -> Float64Array {
        self.spring_forces.clone()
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
}

/// 把内核错误映射为带稳定错误码的 JS 异常。
fn to_js_error(e: fem_core::FemError) -> wasm_bindgen::JsError {
    wasm_bindgen::JsError::new(&format!("[{}] {e}", e.code()))
}

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use super::*;

    /// wasm 与 native 走同一套内核：单杆解析解在两端一致。
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test;

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen_test]
    fn single_bar_in_wasm() {
        let mut m = FemModel::new(1);
        m.add_node(1, 0.0, 0.0, 0.0).unwrap();
        m.add_node(2, 5.0, 0.0, 0.0).unwrap();
        m.add_truss(1, 1, 2, 200e9, 0.01).unwrap();
        m.fix_node(1, &[0]).unwrap();
        m.add_load(2, 0, 1000.0).unwrap();

        let r = m.solve_static().unwrap();
        let expected = 1000.0 * 5.0 / (200e9 * 0.01);
        // js_sys 的 TypedArray 在 Rust 侧用 to_vec() 取回（JS 侧可直接索引）
        let u = r.displacements().to_vec();
        assert!((u[1] - expected).abs() / expected < 1e-10, "u = {}", u[1]);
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
}

/// 模态分析结果（JS 侧）。
#[wasm_bindgen]
pub struct ModalResultJs {
    frequencies: Float64Array,
    eigenvalues: Float64Array,
    modes: js_sys::Array,
    iterations: u32,
    converged: bool,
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
}

/// 瞬态分析结果（JS 侧）。
#[wasm_bindgen]
pub struct TransientResultJs {
    time: Float64Array,
    displacements: js_sys::Array,
    velocities: js_sys::Array,
    accelerations: js_sys::Array,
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
