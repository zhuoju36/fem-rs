//! 模型：节点、自由度、单元、约束。

use std::collections::HashMap;

use crate::element::Element;
use crate::error::{FemError, Result};

/// 节点（全局坐标，3 分量；1D/2D 模型只用前若干分量）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub id: u32,
    pub xyz: [f64; 3],
}

/// 全局自由度引用：`节点号 + 分量号`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DofRef {
    pub node: u32,
    pub comp: usize,
}

/// 节点自由度的状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofState {
    /// 正常参与计算
    Active,
    /// 被所有相邻单元端部释放（铰接）→ 该自由度的内力恒为零，
    /// **从方程组中剔除**（其位移值无物理意义）
    Released,
    /// 无任何单元使用（例如 3-DOF 模型中的纯桁架节点的转角）
    Unused,
    /// 冲突：部分相邻单元释放、另一部分未释放 → 建模错误（应拆分为两个节点）
    Conflict,
}

/// 有限元模型。
///
/// 自由度编号规则：`dof_index = node_position * ndf + comp`，
/// 全局唯一且连续，便于用 `Vec<f64>` 存放位移向量。
#[derive(Debug)]
pub struct Model {
    /// 每节点自由度个数（3D 实体为 3，2D 框架为 3，2D 桁架为 2，1D 杆为 1）
    pub ndf: usize,
    nodes: Vec<Node>,
    index: HashMap<u32, usize>,
    pub elements: Vec<Box<dyn Element>>,
    /// 用户指定的节点集中质量：`nodal_mass[node_position][comp]`
    nodal_mass: Vec<Vec<f64>>,
    /// `constraint[node_position][comp]`：`Some(v)` 表示该自由度被约束为 `v`
    /// （`v = 0` 即普通固定；非零即**指定位移**，用于沉降/温度/patch test）
    constraint: Vec<Vec<Option<f64>>>,
}

impl Model {
    /// 新建模型，`ndf` 为每节点自由度个数。
    pub fn new(ndf: usize) -> Self {
        Self {
            ndf,
            nodes: Vec::new(),
            index: HashMap::new(),
            elements: Vec::new(),
            nodal_mass: Vec::new(),
            constraint: Vec::new(),
        }
    }

    /// 添加节点。节点号必须唯一。
    pub fn add_node(&mut self, id: u32, xyz: [f64; 3]) -> Result<()> {
        if self.index.contains_key(&id) {
            return Err(FemError::DuplicateNode(id));
        }
        self.index.insert(id, self.nodes.len());
        self.nodes.push(Node { id, xyz });
        self.nodal_mass.push(vec![0.0; self.ndf]);
        self.constraint.push(vec![None; self.ndf]);
        Ok(())
    }

    /// 节点号 → 内部位置。
    pub fn node_pos(&self, id: u32) -> Result<usize> {
        self.index
            .get(&id)
            .copied()
            .ok_or(FemError::UnknownNode(id))
    }

    /// 按内部位置取节点。
    pub fn node(&self, pos: usize) -> &Node {
        &self.nodes[pos]
    }

    /// 添加单元。
    pub fn add_element(&mut self, element: Box<dyn Element>) -> Result<()> {
        // 单元引用的节点必须存在
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        for id in &ids {
            if !self.index.contains_key(id) {
                return Err(FemError::UnknownNode(*id));
            }
        }
        // 单元使用的自由度分量必须在模型 ndf 范围内
        for &c in element.comps() {
            if c >= self.ndf {
                return Err(FemError::Dimension(format!(
                    "element {} uses component {c} but model ndf is {}",
                    element.id(),
                    self.ndf
                )));
            }
        }
        self.elements.push(element);
        Ok(())
    }

    /// 施加位移约束（约束值为 0）。`comps` 为该节点要约束的自由度分量。
    ///
    /// 等价于对每个分量调用 [`Model::set_constraint`]`(node, c, 0.0)`。
    pub fn fix(&mut self, node: u32, comps: &[usize]) -> Result<()> {
        for &c in comps {
            self.set_constraint(node, c, 0.0)?;
        }
        Ok(())
    }

    /// **设置自由度约束值**（若无则新增，已有则覆盖）。
    ///
    /// `value = 0` 即普通固定（[`Model::fix`] 就是它的特例）；非零值即
    /// **指定位移**，用于支座沉降、温度变形与 patch test。
    ///
    /// 语义：该自由度的位移被**强约束**为 `value`（沿该分量的**全局正方向**；
    /// 竖向沉降若定义"向下为正"，调用方需自行取负号 —— 例如全局 Z 向上时
    /// 沉降 `δ > 0`（向下）应传 `-δ`）。重复调用**覆盖**旧值，不叠加。
    ///
    /// 反力仍由 `R = Σ f_int − F_applied` 给出（推导见 `LinearResult::reactions`）：
    /// 指定位移只把该行换成 `u_d = value`（耦合项移到右端），节点平衡不被破坏，
    /// 故固定端/指定端的反力都正确。
    pub fn set_constraint(&mut self, node: u32, comp: usize, value: f64) -> Result<()> {
        let pos = self.node_pos(node)?;
        if comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "component {comp} exceeds ndf {}",
                self.ndf
            )));
        }
        if !value.is_finite() {
            return Err(FemError::Invalid(format!(
                "节点 {node} 分量 {comp} 的指定位移不是有限值：{value}"
            )));
        }
        self.constraint[pos][comp] = Some(value);
        Ok(())
    }

    /// 旧名，等价于 [`Model::set_constraint`]（保留以兼容既有测试/调用）。
    pub fn prescribe(&mut self, node: u32, comp: usize, value: f64) -> Result<()> {
        self.set_constraint(node, comp, value)
    }

    /// 节点位置与分量的约束标记。
    pub fn is_fixed(&self, node_pos: usize, comp: usize) -> bool {
        self.constraint[node_pos][comp].is_some()
    }

    /// 约束值（`None` = 自由）。
    pub fn constraint_value(&self, node_pos: usize, comp: usize) -> Option<f64> {
        self.constraint[node_pos][comp]
    }

    /// 添加**节点集中质量**（与单元自重生成的质量叠加）。
    pub fn add_nodal_mass(&mut self, node: u32, comp: usize, mass: f64) -> Result<()> {
        let pos = self.node_pos(node)?;
        if comp >= self.ndf {
            return Err(FemError::Dimension(format!(
                "component {comp} exceeds ndf {}",
                self.ndf
            )));
        }
        self.nodal_mass[pos][comp] += mass;
        Ok(())
    }

    /// **重置所有单元的内变量**（塑性应变等）到初始状态。
    ///
    /// 有状态单元（弹塑性）会记忆内变量；在同一模型上连续求解多次时，
    /// 第二次会从上一次的状态继续。要独立分析请先调用本方法。
    pub fn reset_state(&self) {
        for el in &self.elements {
            el.reset();
        }
    }

    /// 节点集中质量。
    pub fn nodal_mass(&self, node_pos: usize, comp: usize) -> f64 {
        self.nodal_mass[node_pos][comp]
    }

    /// 总自由度数。
    pub fn n_dofs(&self) -> usize {
        self.nodes.len() * self.ndf
    }

    /// 节点数。
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// 全局自由度索引（内部位置 + 分量 → 索引）。
    pub fn dof_index(&self, node_pos: usize, comp: usize) -> usize {
        node_pos * self.ndf + comp
    }

    /// 单元用到的全局自由度索引序列。
    pub fn element_dof_indices(&self, element: &dyn Element) -> Result<Vec<usize>> {
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        let mut out = Vec::with_capacity(ids.len() * element.comps().len());
        for id in ids {
            let pos = self.node_pos(id)?;
            for &c in element.comps() {
                out.push(self.dof_index(pos, c));
            }
        }
        Ok(out)
    }

    /// 单元涉及的节点坐标（按单元节点顺序）。
    pub fn element_coords(&self, element: &dyn Element) -> Result<Vec<[f64; 3]>> {
        let mut ids = Vec::new();
        element.node_ids(&mut ids);
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let pos = self.node_pos(id)?;
            out.push(self.nodes[pos].xyz);
        }
        Ok(out)
    }

    /// 分析每个节点自由度的状态（是否被端部释放、是否无人使用、是否冲突）。
    pub fn dof_states(&self) -> Result<Vec<Vec<DofState>>> {
        let mut users = vec![vec![0usize; self.ndf]; self.n_nodes()];
        let mut releasers = vec![vec![0usize; self.ndf]; self.n_nodes()];

        for element in &self.elements {
            let mut ids = Vec::new();
            element.node_ids(&mut ids);
            let released = element.released_dofs();
            let comps = element.comps();
            if released.len() != ids.len() * comps.len() {
                return Err(FemError::Dimension(format!(
                    "element {} returned {} release flags, expected {}",
                    element.id(),
                    released.len(),
                    ids.len() * comps.len()
                )));
            }
            let mut k = 0usize;
            for id in &ids {
                let pos = self.node_pos(*id)?;
                for (ci, &c) in comps.iter().enumerate() {
                    users[pos][c] += 1;
                    if released[k + ci] {
                        releasers[pos][c] += 1;
                    }
                }
                k += comps.len();
            }
        }

        let mut states = vec![vec![DofState::Active; self.ndf]; self.n_nodes()];
        for pos in 0..self.n_nodes() {
            for c in 0..self.ndf {
                states[pos][c] = if users[pos][c] == 0 {
                    DofState::Unused
                } else if releasers[pos][c] == users[pos][c] {
                    DofState::Released
                } else if releasers[pos][c] > 0 {
                    DofState::Conflict
                } else {
                    DofState::Active
                };
            }
        }
        Ok(states)
    }

    /// 校验模型是否存在自由度冲突（同一节点被部分单元释放、部分未释放）。
    pub fn check_release_consistency(&self) -> Result<()> {
        let states = self.dof_states()?;
        for (pos, row) in states.iter().enumerate() {
            for (c, st) in row.iter().enumerate() {
                if *st == DofState::Conflict {
                    return Err(FemError::Invalid(format!(
                        "节点 {} 的自由度 {} 被部分相邻单元端部释放、部分未释放：\
                         请把该节点拆分为两个节点（铰接处必须分节点）",
                        self.nodes[pos].id, c
                    )));
                }
            }
        }
        Ok(())
    }
}
