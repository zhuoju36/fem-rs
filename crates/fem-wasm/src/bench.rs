use wasm_bindgen::prelude::*;

use crate::helpers::to_js_error;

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
