//! `fem-core` —— 与 wasm 解耦的纯有限元内核。
//!
//! 设计原则（详见 `ROADMAP.md` §5）：
//! 1. **不依赖 wasm 生态**，保证 native 与 wasm32 走同一套数值代码，CI 可双跑比对。
//! 2. **共享可变状态用索引 + arena**，不用 `Rc<RefCell<>>`；单元通过 `&[f64]` 读位移、
//!    通过局部矩阵累加内力。
//! 3. **小矩阵用定长数组**，避免热路径堆分配。
//! 4. 第三方数学库只经由 `fem-linalg` 访问。

pub mod analysis;
pub mod arclength;
pub mod assembly;
pub mod bench;
pub mod buckling;
mod dynamic_reactions;
pub mod element;
pub mod error;
pub mod influence;
mod legacy_buckling;
pub mod linalg;
pub mod material;
pub mod modal;
pub mod model;
pub mod mpc;
pub mod nonlinear;
pub mod nonlinear_transient;
pub mod pdelta;
pub mod shell_stress;
pub mod solid_stress;
pub mod staged;
pub mod state;
pub mod steady_state;
pub mod transient;

pub use error::{FemError, Result};
pub use model::Model;
pub use mpc::{DiaphragmPlane, MultiPointConstraint};
pub use shell_stress::{ShellElementKind, ShellElementStress, ShellStressPoint};
pub use solid_stress::{SolidElementKind, SolidElementStress, SolidStressPoint};
pub use staged::{
    solve_staged_nonlinear, StagedNonlinearOptions, StagedNonlinearResult, StagedNonlinearStage,
    StagedNonlinearStageResult,
};
pub use state::{capture_element_states, restore_element_states, ElementState};

/// 内核版本号，供 JS 侧做兼容性检查。
pub const KERNEL_VERSION: &str = env!("CARGO_PKG_VERSION");
