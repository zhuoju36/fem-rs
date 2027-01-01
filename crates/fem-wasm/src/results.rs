use js_sys::{Float64Array, Uint32Array};
use wasm_bindgen::prelude::*;

/// 逐荷载步/帧最小单元状态快照的紧凑列（与 sidecar `stepState*` 同构）。
pub(crate) struct StepStateColumns {
    pub values: Vec<f64>,
    pub frame_offsets: Vec<u32>,
    pub element_ids: Vec<u32>,
    pub value_offsets: Vec<u32>,
}

/// 把 `Vec<Vec<ElementState>>` 压成四个列数组。
///
/// * `frameOffsets`（长度 = 帧数 + 1）→ 每帧在 `elementIds` 中的区间；
/// * `valueOffsets`（长度 = 条目数 + 1）→ 每个条目的值区间。
pub(crate) fn pack_step_states(
    snapshots: &[Vec<fem_core::state::ElementState>],
) -> StepStateColumns {
    let mut frame_offsets = Vec::with_capacity(snapshots.len() + 1);
    let mut ids = Vec::new();
    let mut value_offsets = vec![0u32];
    let mut values = Vec::new();
    frame_offsets.push(0u32);
    for snapshot in snapshots {
        for state in snapshot {
            ids.push(state.element_id);
            values.extend_from_slice(&state.values);
            value_offsets.push(values.len() as u32);
        }
        frame_offsets.push(ids.len() as u32);
    }
    StepStateColumns {
        values,
        frame_offsets,
        element_ids: ids,
        value_offsets,
    }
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
    pub(crate) displacements: Float64Array,
    pub(crate) reactions: Float64Array,
    pub(crate) spring_forces: Float64Array,
    pub(crate) element_forces: Float64Array,
    pub(crate) element_force_offsets: Uint32Array,
    pub(crate) element_ids: Uint32Array,
    pub(crate) iterations: u32,
    pub(crate) converged: bool,
    pub(crate) near_critical: bool,
    pub(crate) iteration_history: Float64Array,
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
    pub(crate) displacements: Float64Array,
    pub(crate) reactions: Float64Array,
    /// 弹簧支座反力（结构作用于地面，仅弹簧自由度非零）；与 reactions 反号。
    pub(crate) spring_forces: Float64Array,
    /// MPC 约束力（仅从自由度非零）；见内核 `LinearResult::mpc_forces`。
    pub(crate) mpc_forces: Float64Array,
    pub(crate) element_forces: Float64Array,
    pub(crate) element_force_offsets: Uint32Array,
    /// 逐单元局部端位移（扁平；与 `element_forces` 同 offsets 结构）
    pub(crate) element_end_displacements: Float64Array,
    pub(crate) element_end_displacement_offsets: Uint32Array,
    pub(crate) element_ids: Uint32Array,
    pub(crate) mass: Float64Array,
    /// 被零刚度自动约束的全局自由度（P4.1/P4.2 纯板/纯膜）
    pub(crate) auto_constrained: Uint32Array,
    /// P4.2 自动生成的结点局部基对应的结点号（`Uint32Array`；轴对齐/无板时为空）
    pub(crate) auto_local_axis_nodes: Uint32Array,
    /// P4.2 自动结点局部基（`Float64Array`，每个结点 9 个：行主序 e1/e2/e3）
    pub(crate) auto_local_axes: Float64Array,
    pub(crate) n_dofs: u32,
    pub(crate) n_system_dofs: u32,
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
    /// * `addFrame3DCorotational` / `addTrussCorotational` → **目标构形（变形后）
    ///   局部坐标系**下的端力（局部 `u` 轴沿当前弦，分量顺序/符号与线性框架相同）；
    /// * `addTruss*`（线性）/ 壳 / 实体 → 全局节点分量下的端力（无局部转角坐标）。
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

/// 模态分析结果（JS 侧）。
#[wasm_bindgen]
pub struct ModalResultJs {
    pub(crate) frequencies: Float64Array,
    pub(crate) eigenvalues: Float64Array,
    pub(crate) modes: js_sys::Array,
    pub(crate) iterations: u32,
    pub(crate) converged: bool,
    /// 参与系数展平 `[mode][dir]`（`dir: 0=X,1=Y,2=Z`）
    pub(crate) participation_factors: Float64Array,
    /// 有效模态质量（kg），布局同上
    pub(crate) participation_effective_mass: Float64Array,
    /// 各方向累计质量参与比（长度 3，最终值）
    pub(crate) participation_cumulative_ratio: Float64Array,
    /// 逐阶累计质量参与比 `[mode][dir]`（长度 = 模态数 × 3）
    pub(crate) participation_cumulative_ratios: Float64Array,
    /// 各方向总质量（长度 3）
    pub(crate) participation_total_mass: Float64Array,
    pub(crate) participation_num_modes: u32,
    pub(crate) participation_num_dirs: u32,
    /// 被零刚度自动约束的全局自由度（P4.1/P4.2 纯板/纯膜）
    pub(crate) auto_constrained: Uint32Array,
    /// P4.2 自动结点局部基的结点号
    pub(crate) auto_local_axis_nodes: Uint32Array,
    /// P4.2 自动结点局部基（每个结点 9 个，行主序）
    pub(crate) auto_local_axes: Float64Array,
    /// 逐模单元局部端力（CSR；`solveModalWithForces` 才有内容）。
    pub(crate) mode_element_forces: Float64Array,
    /// 逐模端力表的**按模态**偏移（长度 = 模态数 + 1）。
    pub(crate) mode_element_force_offsets: Uint32Array,
    /// 每个单元端力的偏移（长度 = 单元数 + 1；同一份布局在所有模态复用）。
    pub(crate) element_force_offsets: Uint32Array,
    /// 单元编号（顺序 = `Model::elements`）。
    pub(crate) element_ids: Uint32Array,
    /// 逐模支座反力（全局分量，`模态数 × nDofs` 展平；仅 `reactionDofs` 有效）。
    pub(crate) mode_reactions: Float64Array,
    /// 反力有效的全局自由度（升序）。
    pub(crate) reaction_dofs: Uint32Array,
    /// 被显式省略的弹簧支座自由度（升序）。
    pub(crate) omitted_reaction_dofs: Uint32Array,
    /// 是否请求并包含逐模端力 / 反力。
    pub(crate) mode_forces_included: bool,
    /// 逐模力对应的模态阶数（= `modes.length`；`solveModal` 无逐模力时为 0）。
    pub(crate) mode_forces_num_modes: u32,
    /// 逐模端力表是否可用（`false` = 整体省略，原因见 `modeForces.omitted`）。
    pub(crate) mode_element_forces_available: bool,
    /// 逐模反力表是否可用。
    pub(crate) mode_reactions_available: bool,
    /// 显式未提供的量，元素为 `{quantity, reason}` 对象（与 sidecar 同形）。
    pub(crate) mode_force_omitted: js_sys::Array,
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

    /// 逐模单元端力 / 支座反力（`solveModalWithForces` 才会填充；`solveModal`
    /// 返回 `modeForces.included = false`）。
    ///
    /// 逐模结果**未做** SRSS / CQC / ABS 组合，各阶可分别取用；谱组合与方向
    /// 组合由上层 TS 按响应谱方法完成。
    #[wasm_bindgen(getter, js_name = modeForces)]
    pub fn mode_forces(&self) -> ModalForcesJs {
        ModalForcesJs {
            included: self.mode_forces_included,
            num_modes: self.mode_forces_num_modes,
            element_forces_available: self.mode_element_forces_available,
            reactions_available: self.mode_reactions_available,
            element_ids: self.element_ids.clone(),
            element_force_offsets: self.element_force_offsets.clone(),
            mode_element_forces: self.mode_element_forces.clone(),
            mode_element_force_offsets: self.mode_element_force_offsets.clone(),
            mode_reactions: self.mode_reactions.clone(),
            reaction_dofs: self.reaction_dofs.clone(),
            omitted_reaction_dofs: self.omitted_reaction_dofs.clone(),
            omitted: self.mode_force_omitted.clone(),
        }
    }
}

/// 逐模态单元端力 / 支座反力（JS 侧）。
///
/// 由 [`ModalResultJs::mode_forces`] 取得；`solveModalWithForces(numModes)` 才会
/// 填充，`solveModal(numModes)` 返回 `included = false`（既有协议不变）。
///
/// ## 布局
///
/// * `elementIds` / `elementForceOffsets`：与 `solveStatic()` 的端力 CSR 完全同
///   一口径（`offset` 长度 = 单元数 + 1，首元素 0），单元顺序 = 模型单元顺序；
///   整表省略（`elementForcesAvailable = false`）时 `elementIds` /
///   `elementForceOffsets` / `modeElementForceOffsets` 都是**空数组**（不是 `[0]`）；
/// * `modeElementForces`：`模态数 × Σ_单元(端力长度)` 展平，第 `j` 阶从
///   `modeElementForceOffsets[j]` 开始；阶内第 `i` 个单元从
///   `elementForceOffsets[i]` 开始；
/// * `modeElementForceOffsets`：长度 = 模态数 + 1；
/// * `numModes`：本次逐模结果对应的模态阶数（= `modes.length`；与 sidecar
///   `meta.modeForces.numModes` 同语义）；
/// * `modeReactions`：`模态数 × nDofs` 展平（第 `j` 阶在
///   `[j*nDofs, (j+1)*nDofs)`；`nDofs = modes[0].length`）；
/// * `reactionDofs`：反力有效的自由度（模型显式约束）；`omittedReactionDofs`
///   是**未提供**的弹簧支座自由度（表中为 0 不代表反力为 0）；
/// * `omitted`：对象数组 `{quantity, reason}`（与 sidecar
///   `meta.modeForces.omitted` 同形）；`quantity` 的稳定标识为
///   `element-stresses` / `von-mises` / `spring-reactions` / `mode-reactions` /
///   `mode-element-forces`。
///
/// ## 单位 / 符号
///
/// 端力与 `solveStatic().elementForces` 同一坐标基与符号（frame2d/frame3d 局部
/// 坐标、Link 为 SAP2000 局部 `(u,v,w)`、其余单元为全局节点分量，同
/// `ElementForces` 约定）；是**线性化模态增量**，按 `q_j = Γ_j·S_a/ω_j²` 缩放后
/// 才是第 `j` 阶物理响应，再按 SRSS / CQC / ABS 组合。内核不做组合。
///
/// ⚠️ 壳 / 实体应力、von Mises 不在本结果中（见 `omitted`），不要由位移幅值反推。
#[wasm_bindgen]
pub struct ModalForcesJs {
    pub(crate) included: bool,
    /// 本次逐模结果对应的模态阶数（= `modes.length`）。
    pub(crate) num_modes: u32,
    pub(crate) element_forces_available: bool,
    pub(crate) reactions_available: bool,
    pub(crate) element_ids: Uint32Array,
    pub(crate) element_force_offsets: Uint32Array,
    pub(crate) mode_element_forces: Float64Array,
    pub(crate) mode_element_force_offsets: Uint32Array,
    pub(crate) mode_reactions: Float64Array,
    pub(crate) reaction_dofs: Uint32Array,
    pub(crate) omitted_reaction_dofs: Uint32Array,
    pub(crate) omitted: js_sys::Array,
}

#[wasm_bindgen]
impl ModalForcesJs {
    /// 是否包含逐模端力 / 反力（`solveModal` 为 `false`）。
    #[wasm_bindgen(getter)]
    pub fn included(&self) -> bool {
        self.included
    }

    /// 本次逐模结果对应的模态阶数（= `modes.length`）。
    ///
    /// 与 sidecar v2 `meta.modeForces.numModes` 同一语义，用于上层校验"逐模力
    /// 与模态同阶"。`included = false` 时为 0。
    #[wasm_bindgen(getter, js_name = numModes)]
    pub fn num_modes(&self) -> u32 {
        self.num_modes
    }

    /// 逐模端力表是否可用；`false` 时 `modeElementForces` 为空，原因见 `omitted`。
    #[wasm_bindgen(getter, js_name = elementForcesAvailable)]
    pub fn element_forces_available(&self) -> bool {
        self.element_forces_available
    }

    /// 逐模反力表是否可用；`false` 时 `modeReactions` 为空，原因见 `omitted`。
    #[wasm_bindgen(getter, js_name = reactionsAvailable)]
    pub fn reactions_available(&self) -> bool {
        self.reactions_available
    }

    /// 单元编号（顺序 = 模型单元顺序）。
    #[wasm_bindgen(getter, js_name = elementIds)]
    pub fn element_ids(&self) -> Uint32Array {
        self.element_ids.clone()
    }

    /// 每个单元端力的偏移（长度 = 单元数 + 1）。
    #[wasm_bindgen(getter, js_name = elementForceOffsets)]
    pub fn element_force_offsets(&self) -> Uint32Array {
        self.element_force_offsets.clone()
    }

    /// 逐模端力展平值。
    #[wasm_bindgen(getter, js_name = modeElementForces)]
    pub fn mode_element_forces(&self) -> Float64Array {
        self.mode_element_forces.clone()
    }

    /// 逐模端力的按模态偏移（长度 = 模态数 + 1）。
    #[wasm_bindgen(getter, js_name = modeElementForceOffsets)]
    pub fn mode_element_force_offsets(&self) -> Uint32Array {
        self.mode_element_force_offsets.clone()
    }

    /// 逐模反力（`模态数 × nDofs` 展平）。
    #[wasm_bindgen(getter, js_name = modeReactions)]
    pub fn mode_reactions(&self) -> Float64Array {
        self.mode_reactions.clone()
    }

    /// 反力有效的全局自由度（升序）。
    #[wasm_bindgen(getter, js_name = reactionDofs)]
    pub fn reaction_dofs(&self) -> Uint32Array {
        self.reaction_dofs.clone()
    }

    /// 被显式省略的弹簧支座自由度（升序；反力表中为 0 不代表反力为 0）。
    #[wasm_bindgen(getter, js_name = omittedReactionDofs)]
    pub fn omitted_reaction_dofs(&self) -> Uint32Array {
        self.omitted_reaction_dofs.clone()
    }

    /// 显式未提供的量，元素为 `{quantity, reason}` 对象。
    #[wasm_bindgen(getter)]
    pub fn omitted(&self) -> js_sys::Array {
        self.omitted.clone()
    }
}

/// 逐模端力 / 反力的原生打包结果（不依赖 `js_sys`，便于 native 测试验证暴露语义）。
pub(crate) struct PackedModalForces {
    pub(crate) included: bool,
    pub(crate) num_modes: u32,
    pub(crate) element_forces_available: bool,
    pub(crate) reactions_available: bool,
    pub(crate) element_ids: Vec<u32>,
    pub(crate) element_force_offsets: Vec<u32>,
    pub(crate) mode_element_forces: Vec<f64>,
    pub(crate) mode_element_force_offsets: Vec<u32>,
    pub(crate) mode_reactions: Vec<f64>,
    pub(crate) reaction_dofs: Vec<u32>,
    pub(crate) omitted_reaction_dofs: Vec<u32>,
    pub(crate) omitted: Vec<(String, String)>,
}

/// 把内核 [`fem_core::modal::ModalForces`] 打包成 wasm 侧 CSR / 扁平数组。
///
/// 与 sidecar 输出同一语义（端力 CSR、逐模偏移、反力表、显式缺省）；
/// 这里不碰 JS 类型，因此 native 测试可以直接断言布局。
pub(crate) fn pack_modal_forces(forces: &fem_core::modal::ModalForces) -> PackedModalForces {
    let mut element_ids = Vec::new();
    // 整表省略（element_forces == None）时偏移数组必须为空，而不是 `[0]`：
    // `[0]` 会看起来像"0 个单元的合法 CSR 表"，与 `elementForcesAvailable=false`
    // 自相矛盾（ADR-0076 F-17）。
    let mut element_force_offsets = Vec::new();
    let mut mode_element_forces = Vec::new();
    let mut mode_element_force_offsets = Vec::new();
    if let Some(tables) = &forces.element_forces {
        element_force_offsets.push(0);
        if let Some(first) = tables.first() {
            for ef in first {
                element_ids.push(ef.element_id);
                let next =
                    element_force_offsets.last().copied().unwrap_or(0) + ef.local.len() as u32;
                element_force_offsets.push(next);
            }
        }
        mode_element_force_offsets.push(0);
        for table in tables {
            for ef in table {
                mode_element_forces.extend_from_slice(&ef.local);
            }
            mode_element_force_offsets.push(mode_element_forces.len() as u32);
        }
    }
    let mut mode_reactions = Vec::new();
    if let Some(tables) = &forces.reactions {
        for table in tables {
            mode_reactions.extend_from_slice(table);
        }
    }
    PackedModalForces {
        included: true,
        num_modes: forces.num_modes as u32,
        element_forces_available: forces.element_forces.is_some(),
        reactions_available: forces.reactions.is_some(),
        element_ids,
        element_force_offsets,
        mode_element_forces,
        mode_element_force_offsets,
        mode_reactions,
        reaction_dofs: forces.reaction_dofs.iter().map(|&d| d as u32).collect(),
        omitted_reaction_dofs: forces
            .omitted_reaction_dofs
            .iter()
            .map(|&d| d as u32)
            .collect(),
        omitted: forces
            .omitted
            .iter()
            .map(|o| (o.quantity.to_string(), o.reason.clone()))
            .collect(),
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
    pub(crate) factors: Float64Array,
    pub(crate) effective_mass: Float64Array,
    pub(crate) cumulative_ratio: Float64Array,
    pub(crate) cumulative_ratios: Float64Array,
    pub(crate) total_mass: Float64Array,
    pub(crate) num_modes: u32,
    pub(crate) num_dirs: u32,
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
    pub(crate) time: Float64Array,
    pub(crate) displacements: js_sys::Array,
    pub(crate) velocities: js_sys::Array,
    pub(crate) accelerations: js_sys::Array,
    pub(crate) spring_forces: js_sys::Array,
    pub(crate) energy: Float64Array,
    /// 非线性时程的 Link 局部端力/局部位移（每步扁平数组）；线性时程为空
    pub(crate) link_forces: js_sys::Array,
    /// 非线性时程的 Link 单元 ID 列表（与 `linkForces` 顺序一致）；线性时程为空
    pub(crate) link_element_ids: Uint32Array,
    /// 非线性时程的 Link 类型列表（与 `linkForces` 顺序一致）；线性时程为空
    pub(crate) link_kinds: js_sys::Array,
    /// 非线性时程的累计时间子步二分次数（线性时程为 0）
    pub(crate) cutbacks: u32,
    /// 非线性时程 HHT-α 参数（线性时程为 `None`）
    pub(crate) alpha: Option<f64>,
    /// 逐帧最小单元状态快照（`stepState*` 紧凑列；线性时程无路径内变量，为空）。
    pub(crate) step_state_values: Float64Array,
    pub(crate) step_state_frame_offsets: Uint32Array,
    pub(crate) step_state_element_ids: Uint32Array,
    pub(crate) step_state_value_offsets: Uint32Array,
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
    /// **Link 局部端力/局部相对变形**：`Array<Float64Array>`，每步长度 =
    /// `18 × Link 数`（12 局部端力 + 6 局部相对变形）；线性时程为空数组。
    #[wasm_bindgen(getter, js_name = linkForces)]
    pub fn link_forces(&self) -> js_sys::Array {
        self.link_forces.clone()
    }
    /// 非线性时程的 Link 单元 ID 列表（顺序与 `linkForces` 对应）
    #[wasm_bindgen(getter, js_name = linkElementIds)]
    pub fn link_element_ids(&self) -> Uint32Array {
        self.link_element_ids.clone()
    }
    /// 非线性时程的 Link 类型列表（顺序与 `linkForces` 对应）
    #[wasm_bindgen(getter, js_name = linkKinds)]
    pub fn link_kinds(&self) -> js_sys::Array {
        self.link_kinds.clone()
    }
    /// 非线性时程累计时间子步二分次数（线性时程恒为 0）
    #[wasm_bindgen(getter)]
    pub fn cutbacks(&self) -> u32 {
        self.cutbacks
    }
    /// 非线性时程的 HHT-α 参数（线性时程为 `undefined`）
    #[wasm_bindgen(getter)]
    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }
    /// **逐帧最小单元状态值**（`Float64Array`；与 sidecar `stepStateValues` 同构）。
    ///
    /// 只含带历史变量且非全零的单元；线性时程没有路径内变量，数组为空。
    #[wasm_bindgen(getter, js_name = stepStateValues)]
    pub fn step_state_values(&self) -> Float64Array {
        self.step_state_values.clone()
    }
    /// 每帧在 `stepStateElementIds` 中的区间（长度 = 帧数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = stepStateFrameOffsets)]
    pub fn step_state_frame_offsets(&self) -> Uint32Array {
        self.step_state_frame_offsets.clone()
    }
    /// 状态条目对应的单元编号（顺序与快照一致）。
    #[wasm_bindgen(getter, js_name = stepStateElementIds)]
    pub fn step_state_element_ids(&self) -> Uint32Array {
        self.step_state_element_ids.clone()
    }
    /// 每个状态条目的值区间（长度 = 条目数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = stepStateValueOffsets)]
    pub fn step_state_value_offsets(&self) -> Uint32Array {
        self.step_state_value_offsets.clone()
    }
    /// 状态快照帧数（= `stepStateFrameOffsets.length - 1`）。
    #[wasm_bindgen(getter, js_name = stepStateFrames)]
    pub fn step_state_frames(&self) -> u32 {
        self.step_state_frame_offsets.length().saturating_sub(1)
    }
    /// 状态条目总数。
    #[wasm_bindgen(getter, js_name = stepStateElementCount)]
    pub fn step_state_element_count(&self) -> u32 {
        self.step_state_element_ids.length()
    }
    /// 状态值总数。
    #[wasm_bindgen(getter, js_name = stepStateValueCount)]
    pub fn step_state_value_count(&self) -> u32 {
        self.step_state_values.length()
    }
}

/// 稳态谐波结果（JS 侧）。
#[wasm_bindgen]
pub struct SteadyStateResultJs {
    pub(crate) frequencies: Float64Array,
    pub(crate) displacements: js_sys::Array,
    pub(crate) displacements_imag: js_sys::Array,
    pub(crate) velocities: js_sys::Array,
    pub(crate) velocities_imag: js_sys::Array,
    pub(crate) accelerations: js_sys::Array,
    pub(crate) accelerations_imag: js_sys::Array,
    pub(crate) displacement_amplitude: js_sys::Array,
    pub(crate) displacement_phase: js_sys::Array,
}

#[wasm_bindgen]
impl SteadyStateResultJs {
    /// 频率点（Hz）
    #[wasm_bindgen(getter)]
    pub fn frequencies(&self) -> Float64Array {
        self.frequencies.clone()
    }
    /// 位移复幅值实部：`Array<Float64Array>`（每频率一个总自由度向量）
    #[wasm_bindgen(getter)]
    pub fn displacements(&self) -> js_sys::Array {
        self.displacements.clone()
    }
    /// 位移复幅值虚部
    #[wasm_bindgen(getter, js_name = displacementsImag)]
    pub fn displacements_imag(&self) -> js_sys::Array {
        self.displacements_imag.clone()
    }
    /// 速度复幅值实部
    #[wasm_bindgen(getter)]
    pub fn velocities(&self) -> js_sys::Array {
        self.velocities.clone()
    }
    /// 速度复幅值虚部
    #[wasm_bindgen(getter, js_name = velocitiesImag)]
    pub fn velocities_imag(&self) -> js_sys::Array {
        self.velocities_imag.clone()
    }
    /// 加速度复幅值实部
    #[wasm_bindgen(getter)]
    pub fn accelerations(&self) -> js_sys::Array {
        self.accelerations.clone()
    }
    /// 加速度复幅值虚部
    #[wasm_bindgen(getter, js_name = accelerationsImag)]
    pub fn accelerations_imag(&self) -> js_sys::Array {
        self.accelerations_imag.clone()
    }
    /// 位移幅值
    #[wasm_bindgen(getter, js_name = displacementAmplitude)]
    pub fn displacement_amplitude(&self) -> js_sys::Array {
        self.displacement_amplitude.clone()
    }
    /// 位移相位（rad）
    #[wasm_bindgen(getter, js_name = displacementPhase)]
    pub fn displacement_phase(&self) -> js_sys::Array {
        self.displacement_phase.clone()
    }
}

/// 屈曲分析结果（JS 侧）。
#[wasm_bindgen]
pub struct BucklingResultJs {
    pub(crate) factors: Float64Array,
    pub(crate) modes: js_sys::Array,
    pub(crate) iterations: u32,
    pub(crate) converged: bool,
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
    pub(crate) point_count: u32,
    pub(crate) dofs_per_point: u32,
    pub(crate) load_factors: Float64Array,
    pub(crate) displacements: Float64Array,
    pub(crate) displacement_norms: Float64Array,
    pub(crate) point_iterations: Uint32Array,
    pub(crate) negative_pivots: Uint32Array,
    pub(crate) arc_lengths: Float64Array,
    pub(crate) arc_scale: f64,
    pub(crate) initial_radius: f64,
    pub(crate) limit_points: Uint32Array,
    pub(crate) final_displacements: Float64Array,
    pub(crate) final_reactions: Float64Array,
    pub(crate) final_spring_forces: Float64Array,
    pub(crate) final_element_forces: Float64Array,
    pub(crate) final_element_force_offsets: Uint32Array,
    pub(crate) final_element_ids: Uint32Array,
    pub(crate) steps: u32,
    pub(crate) converged: bool,
    pub(crate) instability_detected: bool,
    pub(crate) failed_attempts: u32,
    pub(crate) retried_steps: u32,
    pub(crate) total_iterations: u32,
    pub(crate) total_ms: f64,
    pub(crate) failure: Option<String>,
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
pub(crate) fn nonlinear_to_js(r: fem_core::nonlinear::NonlinearResult) -> NonlinearResultJs {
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
    // 逐增量步的荷载因子与总位移：按步行主序扁平化，体积比 Vec<Vec<f64>> 小。
    let mut step_load_factors: Vec<f64> = Vec::with_capacity(r.step_history.len());
    let mut step_displacements: Vec<f64> = Vec::new();
    for step in &r.step_history {
        step_load_factors.push(step.load_factor);
        step_displacements.extend_from_slice(&step.displacements);
    }
    // 残差历史：同样用 CSR 压成两个数组
    let mut hist: Vec<f64> = Vec::new();
    let mut hist_off: Vec<u32> = Vec::with_capacity(r.residual_history.len() + 1);
    hist_off.push(0);
    for step in &r.residual_history {
        hist.extend_from_slice(step);
        hist_off.push(hist.len() as u32);
    }
    let step_states = pack_step_states(&r.step_states);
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
        step_load_factors: Float64Array::from(&step_load_factors[..]),
        step_displacements: Float64Array::from(&step_displacements[..]),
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
        step_state_values: Float64Array::from(&step_states.values[..]),
        step_state_frame_offsets: Uint32Array::from(&step_states.frame_offsets[..]),
        step_state_element_ids: Uint32Array::from(&step_states.element_ids[..]),
        step_state_value_offsets: Uint32Array::from(&step_states.value_offsets[..]),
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
    pub(crate) displacements: Float64Array,
    pub(crate) reactions: Float64Array,
    pub(crate) spring_forces: Float64Array,
    pub(crate) element_forces: Float64Array,
    pub(crate) element_force_offsets: Uint32Array,
    pub(crate) element_ids: Uint32Array,
    pub(crate) step_iterations: Uint32Array,
    /// 每个成功增量步的荷载因子（长度 = `steps`）。
    pub(crate) step_load_factors: Float64Array,
    /// 每个成功增量步的总位移，按步行主序扁平化（长度 = `steps` × 总自由度数）。
    pub(crate) step_displacements: Float64Array,
    pub(crate) residual_history: Float64Array,
    pub(crate) residual_offsets: Uint32Array,
    pub(crate) negative_pivots: Uint32Array,
    pub(crate) instability_detected: bool,
    pub(crate) snap_through_suspected: bool,
    pub(crate) warning: Option<String>,
    pub(crate) iterations: u32,
    pub(crate) steps: u32,
    pub(crate) load_factor: f64,
    pub(crate) converged: bool,
    /// 逐荷载步最小单元状态快照（`stepState*` 紧凑列）。
    pub(crate) step_state_values: Float64Array,
    pub(crate) step_state_frame_offsets: Uint32Array,
    pub(crate) step_state_element_ids: Uint32Array,
    pub(crate) step_state_value_offsets: Uint32Array,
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
    /// * 共旋梁柱 / 共旋桁架 → **目标构形（变形后）局部坐标系**下的端力
    ///   （12 元组 / `2·ndim` 元组，分量顺序与符号同线性框架；局部轴可由
    ///   内核 `Element::local_end_axes` 取得）；
    /// * 线性 `addFrame3D`（12 元组）/ `addFrame2D`（6 元组）→ 初始构形局部端力；
    /// * 线性桁架 / 索 / 壳 / 实体 → **全局节点分量**下的端力。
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

    /// **每个成功增量步的荷载因子**（`Float64Array`，长度 = `steps`）。
    ///
    /// 第 `i` 步的收敛荷载因子；载荷控制下最后一步通常为 1。与
    /// `stepDisplacements` 的第 `i` 行、`stepIterations[i]` 一一对应。
    #[wasm_bindgen(getter, js_name = stepLoadFactors)]
    pub fn step_load_factors(&self) -> Float64Array {
        self.step_load_factors.clone()
    }

    /// **每个成功增量步的位移**（`Float64Array`，长度 = `steps` × 总自由度）。
    ///
    /// 按步行主序扁平化：第 `i` 步是 `[i*ndof .. (i+1)*ndof]`，行宽与
    /// [`Self::displacements`] 相同。界面可据此逐荷载步显示变形；
    /// 失败/折半的试探步不在其中。
    #[wasm_bindgen(getter, js_name = stepDisplacements)]
    pub fn step_displacements(&self) -> Float64Array {
        self.step_displacements.clone()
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
    /// **逐荷载步最小单元状态值**（`Float64Array`；与 sidecar `stepStateValues` 同构）。
    ///
    /// 只含带历史变量且非全零的单元；恢复某个荷载步的端力/反力时，把
    /// `stepStateFrameOffsets[k..k+2]` 与 `stepStateValueOffsets` 切出的状态
    /// 交给 [`crate::FemModel::step_recovery`] 的 `initialState` / `previousState`。
    #[wasm_bindgen(getter, js_name = stepStateValues)]
    pub fn step_state_values(&self) -> Float64Array {
        self.step_state_values.clone()
    }
    /// 每步在 `stepStateElementIds` 中的区间（长度 = 步数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = stepStateFrameOffsets)]
    pub fn step_state_frame_offsets(&self) -> Uint32Array {
        self.step_state_frame_offsets.clone()
    }
    /// 状态条目对应的单元编号（顺序与快照一致）。
    #[wasm_bindgen(getter, js_name = stepStateElementIds)]
    pub fn step_state_element_ids(&self) -> Uint32Array {
        self.step_state_element_ids.clone()
    }
    /// 每个状态条目的值区间（长度 = 条目数 + 1，首元素 0）。
    #[wasm_bindgen(getter, js_name = stepStateValueOffsets)]
    pub fn step_state_value_offsets(&self) -> Uint32Array {
        self.step_state_value_offsets.clone()
    }
    /// 状态快照帧数（= `stepStateFrameOffsets.length - 1`）。
    #[wasm_bindgen(getter, js_name = stepStateFrames)]
    pub fn step_state_frames(&self) -> u32 {
        self.step_state_frame_offsets.length().saturating_sub(1)
    }
    /// 状态条目总数。
    #[wasm_bindgen(getter, js_name = stepStateElementCount)]
    pub fn step_state_element_count(&self) -> u32 {
        self.step_state_element_ids.length()
    }
    /// 状态值总数。
    #[wasm_bindgen(getter, js_name = stepStateValueCount)]
    pub fn step_state_value_count(&self) -> u32 {
        self.step_state_values.length()
    }
}
