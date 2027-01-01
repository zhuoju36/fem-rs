use fem_core::model::Model;
use fem_core::transient::TimeSeries;
use js_sys::{Float64Array, Uint32Array};
use wasm_bindgen::prelude::*;

pub(crate) fn parse_nodes<const N: usize>(api: &str, nodes: &[u32]) -> Result<[u32; N], JsError> {
    nodes
        .try_into()
        .map_err(|_| JsError::new(&format!("[INVALID_MODEL] {api} 需要 {N} 个节点")))
}

// ===========================================================================
// 影响线 / 移动荷载包络：JS 对象 ⇄ 内核结构的转换
// ===========================================================================

/// 读一个 JS 对象的字段（缺失 / 反射失败 → `INVALID_MODEL`）。
pub(crate) fn js_field(
    obj: &JsValue,
    key: &str,
    what: &str,
) -> Result<JsValue, wasm_bindgen::JsError> {
    js_sys::Reflect::get(obj, &JsValue::from_str(key)).map_err(|_| {
        wasm_bindgen::JsError::new(&format!(
            "[INVALID_MODEL] {what} 缺少字段 \"{key}\"（应为数字 / 字符串）"
        ))
    })
}

/// 读一个非负整数字段（`node` / `comp` / `element` / `index` / 偏移）。
pub(crate) fn js_u32_field(
    obj: &JsValue,
    key: &str,
    what: &str,
) -> Result<u32, wasm_bindgen::JsError> {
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
pub(crate) fn parse_influence_responses(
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
pub(crate) fn parse_convoy(v: &JsValue) -> Result<Vec<(usize, f64)>, wasm_bindgen::JsError> {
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
pub(crate) fn influence_lines_to_js(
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
pub(crate) fn moving_envelope_to_js(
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

/// 把内核错误映射为带稳定错误码的 JS 异常。
/// 解析闭式时间序列：`const`（a=值）｜`linear`（a=初值, b=斜率）｜
/// `trig`（a=幅值, b=周期, c=相位）。表格波形请用 `*Table` 入口。
pub(crate) fn closed_form_series(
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

pub(crate) fn to_js_error(e: fem_core::FemError) -> wasm_bindgen::JsError {
    wasm_bindgen::JsError::new(&format!("[{}] {e}", e.code()))
}

/// P4.2 自动结点局部基的扁平化：每个结点 9 个（行主序 `e1/e2/e3`）。
pub(crate) fn auto_axes_flat(axes: &[fem_core::analysis::AutoLocalAxis]) -> Vec<f64> {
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
pub(crate) fn check_load_dof(
    model: &Model,
    node: u32,
    comp: u32,
) -> Result<(), wasm_bindgen::JsError> {
    model
        .dof_ref_index(fem_core::model::DofRef::new(node, comp as usize))
        .map(|_| ())
        .map_err(to_js_error)
}

/// 校验集中荷载数值必须有限（NaN / ±Infinity → `INVALID_MODEL`）。
///
/// 非有限荷载进了装配只会得到 NaN 结果或误导性的奇异报错；在施加时就拦住。
pub(crate) fn check_load_value(
    node: u32,
    comp: u32,
    value: f64,
) -> Result<(), wasm_bindgen::JsError> {
    if value.is_finite() {
        return Ok(());
    }
    Err(wasm_bindgen::JsError::new(&format!(
        "[INVALID_MODEL] 节点 {node} 分量 {comp} 的集中荷载必须是有限值，实际 {value}"
    )))
}

/// 内核**能力边界**的显式报错（不静默忽略参数）。
pub(crate) fn unsupported(what: &str, hint: &str) -> wasm_bindgen::JsError {
    wasm_bindgen::JsError::new(&format!("[NOT_IMPLEMENTED] {what}；{hint}"))
}

/// 给普通 JS 对象设置一个驼峰字段（失败时转成 JsError，不 panic）。
pub(crate) fn js_set(
    obj: &js_sys::Object,
    key: &str,
    value: &JsValue,
) -> Result<(), wasm_bindgen::JsError> {
    js_sys::Reflect::set(obj, &JsValue::from_str(key), value)
        .map(|_| ())
        .map_err(|e| wasm_bindgen::JsError::new(&format!("设置 JS 字段 {key} 失败：{e:?}")))
}

/// 把一个实体应力点写成普通 JS 对象（驼峰字段，见 `solidStresses` 文档）。
pub(crate) fn solid_stress_point_to_js(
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

fn vec3_to_js(arr: [f64; 3]) -> js_sys::Array {
    let out = js_sys::Array::new();
    for v in arr {
        out.push(&JsValue::from_f64(v));
    }
    out
}

fn opt_vec3_to_js(v: Option<[f64; 3]>) -> JsValue {
    match v {
        Some(arr) => vec3_to_js(arr).into(),
        None => JsValue::NULL,
    }
}

/// 把一个壳/板/膜面内应力点写成普通 JS 对象（驼峰字段，见 `shellStresses` 文档）。
pub(crate) fn shell_stress_point_to_js(
    p: &fem_core::shell_stress::ShellStressPoint,
) -> Result<JsValue, wasm_bindgen::JsError> {
    let obj = js_sys::Object::new();
    js_set(&obj, "xi", &JsValue::from_f64(p.xi))?;
    js_set(&obj, "eta", &JsValue::from_f64(p.eta))?;
    js_set(&obj, "membrane", &opt_vec3_to_js(p.membrane))?;
    js_set(&obj, "membraneForces", &opt_vec3_to_js(p.membrane_forces))?;
    js_set(&obj, "bendingMoments", &opt_vec3_to_js(p.bending_moments))?;
    js_set(&obj, "sigmaTop", vec3_to_js(p.sigma_top).as_ref())?;
    js_set(&obj, "sigmaBottom", vec3_to_js(p.sigma_bottom).as_ref())?;
    js_set(&obj, "vonMisesTop", &JsValue::from_f64(p.von_mises_top))?;
    js_set(
        &obj,
        "vonMisesBottom",
        &JsValue::from_f64(p.von_mises_bottom),
    )?;
    Ok(obj.into())
}
