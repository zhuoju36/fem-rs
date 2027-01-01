//! 协议 v2 单测：握手 / 能力 / 会话 / 模型程序 / 结果分块 / 错误码 / 查询 / 关闭。
//!
//! 全部走 `Session::handle_line` 或 `serve_v2`，不启动子进程（真实二进制冒烟在
//! `crates/fem-cli/tests/sidecar_v2.rs`）。

use super::*;
use serde_json::json;

fn drive(input: &[Value]) -> (Vec<Value>, String) {
    let mut session = Session::new();
    let mut responses = Vec::new();
    for req in input {
        let (resp, exit) = session.handle_line(&serde_json::to_string(req).unwrap());
        responses.push(resp);
        if exit {
            break;
        }
    }
    (responses, session.session_id.clone())
}

fn hello() -> Value {
    json!({"type":"hello","protocolVersion":2,"client":"test"})
}

/// 一个最小的线性桁架（ndf = 1）：节点 1 固定，节点 2 受 1000 N 轴向力。
fn truss_ops() -> Vec<Value> {
    vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ]
}

/// 打开会话、建模型并 commit；返回 `(session, modelId, commit 响应)`。
fn build_model(
    ndf: usize,
    dim: Option<usize>,
    program: &str,
    ops: Vec<Value>,
) -> (Session, String, Value) {
    let mut session = Session::new();
    let (ready, _) = session.handle_line(&hello().to_string());
    assert_eq!(ready["type"], "ready");
    let mut begin = json!({"type":"model.begin","ndf":ndf,"id":"b"});
    if let Some(d) = dim {
        begin["dim"] = json!(d);
    }
    if program != "model" {
        begin["program"] = json!(program);
    }
    let (resp, _) = session.handle_line(&begin.to_string());
    assert_eq!(resp["type"], "model", "begin failed: {resp}");
    let model_id = resp["modelId"].as_str().unwrap().to_string();
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","id":"e","modelId":model_id,"index":0,"ops":ops}).to_string(),
    );
    assert_eq!(resp["type"], "model.ack", "extend failed: {resp}");
    let (resp, _) = session
        .handle_line(&json!({"type":"model.commit","id":"c","modelId":model_id}).to_string());
    assert_eq!(resp["type"], "model.committed", "commit failed: {resp}");
    (session, model_id, resp)
}

fn solve(session: &mut Session, model_id: &str, analysis: &str, options: Option<Value>) -> Value {
    let mut req = json!({"type":"solve","id":"s","modelId":model_id,"analysis":analysis});
    if let Some(o) = options {
        req["options"] = o;
    }
    let (resp, _) = session.handle_line(&req.to_string());
    resp
}

/// 新建模型并 extend 一批 op，断言 extend 失败且定位到 `expect_op`；返回错误帧。
fn extend_error(ndf: usize, ops: Vec<Value>, expect_op: &str) -> Value {
    let mut session = Session::new();
    let (ready, _) = session.handle_line(&hello().to_string());
    assert_eq!(ready["type"], "ready");
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":ndf,"id":"b"}).to_string());
    assert_eq!(resp["type"], "model", "{resp}");
    let model_id = resp["modelId"].as_str().unwrap().to_string();
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":0,"ops":ops}).to_string(),
    );
    assert_eq!(
        resp["type"], "error",
        "expected failure at {expect_op}: {resp}"
    );
    assert_eq!(resp["op"], expect_op, "{resp}");
    resp
}

fn column_length(open: &Value, name: &str) -> usize {
    open["columns"]
        .as_array()
        .unwrap_or_else(|| panic!("result.open has no columns: {open}"))
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("column '{name}' missing in {open}"))["length"]
        .as_u64()
        .unwrap() as usize
}

fn column_shape(open: &Value, name: &str) -> Option<Vec<u64>> {
    let col = open["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("column '{name}' missing in {open}"));
    col.get("shape")
        .and_then(|s| s.as_array())
        .map(|dims| dims.iter().map(|d| d.as_u64().unwrap()).collect::<Vec<_>>())
}

fn read_f64(session: &mut Session, open: &Value, name: &str) -> Vec<f64> {
    let result_id = open["resultId"].as_str().unwrap();
    let len = column_length(open, name);
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","id":"r","resultId":result_id,"column":name,"offset":0,"count":len}).to_string(),
    );
    assert_eq!(resp["type"], "result.data", "read {name} failed: {resp}");
    assert_eq!(resp["count"], len);
    let values = decode_f64(resp["data"].as_str().unwrap()).unwrap();
    assert_eq!(values.len(), len);
    values
}

fn read_u32(session: &mut Session, open: &Value, name: &str) -> Vec<u32> {
    let result_id = open["resultId"].as_str().unwrap();
    let len = column_length(open, name);
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","id":"r","resultId":result_id,"column":name,"offset":0,"count":len}).to_string(),
    );
    assert_eq!(resp["type"], "result.data", "read {name} failed: {resp}");
    assert_eq!(resp["count"], len);
    let values = decode_u32(resp["data"].as_str().unwrap()).unwrap();
    assert_eq!(values.len(), len);
    values
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

/// 3D 悬臂梁：节点 1 固定，节点 2 受横向力。返回 `(session, modelId)`。
fn cantilever_model() -> (Session, String) {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"density":7850.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
    ];
    let (s, id, _) = build_model(6, None, "model", ops);
    (s, id)
}

// ===========================================================================
// 握手 / 会话 / 协议级错误
// ===========================================================================

#[test]
fn handshake_reports_version_capabilities_and_session() {
    let (resps, session_id) = drive(&[hello()]);
    let ready = &resps[0];
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 2);
    assert_eq!(ready["kernelVersion"], fem_core::KERNEL_VERSION);
    assert_eq!(ready["sessionId"], session_id);
    assert_eq!(ready["capabilities"]["analysis"], json!(KERNEL_ANALYSES));
    assert_eq!(ready["capabilities"]["elements"], json!(BIO_ELEMENTS));
    assert_eq!(ready["capabilities"]["limits"]["ndfMax"], 6);
    assert_eq!(
        ready["capabilities"]["limits"]["maxResultValuesPerRead"],
        MAX_RESULT_VALUES_PER_READ
    );
    assert_eq!(
        ready["capabilities"]["limits"]["maxBatchOpsPerCase"],
        MAX_BATCH_OPS_PER_CASE
    );
    // 能力是稳定字符串 tags；位掩码不出现。
    let features = ready["capabilities"]["features"].as_array().unwrap();
    assert!(features.iter().any(|f| f == "modal.participation"));
    assert!(features.iter().any(|f| f == "result.element-forces"));
    assert!(features.iter().any(|f| f == "query.solid-stresses"));
    assert!(features.iter().any(|f| f == "query.shell-stresses"));
    assert!(features.iter().any(|f| f == "query.catenary-shape"));
    assert!(features.iter().any(|f| f == "linear.batch-rhs"));
    // Bio 的 23 类元素全部声明；内核额外的 truss/frame2d 不在 elements 里。
    assert_eq!(BIO_ELEMENTS.len(), 23);
    assert!(BIO_ELEMENTS.contains(&"shell3-corotational"));
    assert!(!BIO_ELEMENTS.contains(&"truss"));
    assert!(!BIO_ELEMENTS.contains(&"frame2d"));
    assert!(features.iter().any(|f| f == "kernel-element.truss"));
}

#[test]
fn commands_before_hello_are_rejected_and_fatal() {
    let (resps, _) = drive(&[json!({"type":"ping"})]);
    assert_eq!(resps[0]["type"], "error");
    assert_eq!(resps[0]["code"], "hello_required");
    let mut session = Session::new();
    let (resp, exit) = session.handle_line(&json!({"type":"ping"}).to_string());
    assert_eq!(resp["code"], "hello_required");
    assert!(exit);
}

#[test]
fn protocol_version_mismatch_fails_closed() {
    let (resps, _) = drive(&[json!({"type":"hello","protocolVersion":1})]);
    assert_eq!(resps[0]["type"], "error");
    assert_eq!(resps[0]["code"], "unsupported_protocol_version");
    let mut session = Session::new();
    let (_, exit) = session.handle_line(&json!({"type":"hello","protocolVersion":1}).to_string());
    assert!(exit);
    // 版本不匹配后不得继续处理命令。
    let (resps, _) = drive(&[json!({"type":"hello","protocolVersion":1}), hello()]);
    assert_eq!(resps.len(), 1);
}

#[test]
fn second_hello_is_a_session_error() {
    let (resps, _) = drive(&[hello(), hello()]);
    assert_eq!(resps[0]["type"], "ready");
    assert_eq!(resps[1]["code"], "session_mismatch");
}

#[test]
fn unknown_message_is_fatal_and_unknown_json_is_fatal() {
    let mut session = Session::new();
    let (resp, exit) = session.handle_line(&hello().to_string());
    assert_eq!(resp["type"], "ready");
    assert!(!exit);
    let (resp, exit) = session.handle_line("{\"type\":\"bogus\"}");
    assert_eq!(resp["code"], "unknown_message");
    assert!(exit);

    let mut session = Session::new();
    let (resp, exit) = session.handle_line("{not json");
    assert_eq!(resp["code"], "invalid_json");
    assert!(exit);
}

#[test]
fn v1_only_commands_and_cancel_are_explicitly_unsupported() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    for (kind, code) in [
        ("batch_solve", "unsupported_feature"),
        ("bench", "unsupported_feature"),
        ("cancel", "unsupported_feature"),
    ] {
        let (resp, exit) = session.handle_line(&json!({"type":kind}).to_string());
        assert_eq!(resp["code"], code, "{kind}");
        assert!(!exit, "{kind} must be non-fatal");
    }
    // 会话仍可用。
    let (resp, _) = session.handle_line(&json!({"type":"ping"}).to_string());
    assert_eq!(resp["type"], "pong");
}

#[test]
fn serve_v2_is_client_first_and_shuts_down() {
    let input = format!(
        "{}\n{}\n{}\n",
        json!({"type":"hello","protocolVersion":2}),
        json!({"type":"ping","id":"p1"}),
        json!({"type":"shutdown","id":"x"})
    );
    let mut out = Vec::new();
    serve_v2(std::io::Cursor::new(input.as_bytes()), &mut out).unwrap();
    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["type"], "ready");
    assert_eq!(lines[0]["id"], Value::Null);
    assert_eq!(lines[1]["type"], "pong");
    assert_eq!(lines[1]["id"], "p1");
    assert_eq!(lines[2]["type"], "bye");
}

#[test]
fn empty_input_produces_no_output_in_v2() {
    // v1 是服务端先发 ready；v2 客户端先发 hello，所以没有 hello 就没有任何帧。
    let mut out = Vec::new();
    serve_v2(std::io::Cursor::new(b""), &mut out).unwrap();
    assert!(out.is_empty());
}

// ===========================================================================
// 模型构建 / op 校验
// ===========================================================================

#[test]
fn model_program_builds_and_solves_truss() {
    let (mut session, model_id, commit) = build_model(1, None, "model", truss_ops());
    assert_eq!(commit["counts"]["nodes"], 2);
    assert_eq!(commit["counts"]["elements"], 1);

    let open = solve(&mut session, &model_id, "linear", Some(json!({})));
    assert_eq!(open["type"], "result.open", "got {open}");
    assert_eq!(open["analysis"], "linear");
    assert_eq!(open["meta"]["ndf"], 1);
    assert_eq!(open["meta"]["nDofs"], 2);

    let values = read_f64(&mut session, &open, "displacements");
    let expected = 1000.0 * 5.0 / (200e9 * 0.01);
    assert!(close(values[1], expected, 1e-9), "{values:?}");

    // elementForces CSR + types/bases：桁架端力是全局分量。
    assert_eq!(open["meta"]["elementTypes"], json!(["truss"]));
    assert_eq!(open["meta"]["elementBases"], json!(["global"]));
    let offsets = read_u32(&mut session, &open, "elementForceOffsets");
    assert_eq!(offsets, vec![0, 2]);
    let values = read_f64(&mut session, &open, "elementForces");
    assert_eq!(values.len(), 2);
    // 轴力：N = 1000 N（拉）——桁架端力是全局节点分量，长度 = 2 × ndf = 2
    assert!((values[0].abs() - 1000.0).abs() < 1e-6, "{values:?}");
    // 端部位移 / 自动约束 / 质量 等字段都在。
    assert!(open["columns"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "elementEndDisplacements"));
    assert!(open["columns"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "mass"));
    assert!(open["columns"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "mpcForces"));
    assert!(open["columns"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "autoConstrained"));

    // 同一模型可重复求解（句柄与模型复用）。
    let open2 = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open2["type"], "result.open");
    assert_ne!(open2["resultId"], open["resultId"]);
}

#[test]
fn solve_requires_commit_and_known_model() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let model_id = resp["modelId"].as_str().unwrap().to_string();
    session.handle_line(
        &json!({"type":"model.extend","id":"e","modelId":model_id,"index":0,"ops":truss_ops()})
            .to_string(),
    );
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["code"], "model_not_committed");

    let open = solve(&mut session, "m-nope", "linear", None);
    assert_eq!(open["code"], "unknown_model");

    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":0,"id":"b0"}).to_string());
    assert_eq!(resp["code"], "invalid_model");
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":7,"id":"b7"}).to_string());
    assert_eq!(resp["code"], "invalid_model");
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"program":"nope"}).to_string());
    assert_eq!(resp["code"], "invalid_op_args");
}

#[test]
fn extend_sequence_and_unknown_ops_fail_with_location() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let model_id = resp["modelId"].as_str().unwrap().to_string();

    // 乱序（首个 index 必须是 0）。
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":1,"ops":[]}).to_string(),
    );
    assert_eq!(resp["code"], "model_sequence_mismatch");

    // 未知 op 定位到 opIndex / op，模型作废。
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":0,"ops":[
            {"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}},
            {"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}},
            {"op":"teleportNode","args":{}}
        ]})
        .to_string(),
    );
    assert_eq!(resp["code"], "invalid_op");
    assert_eq!(resp["opIndex"], 2);
    assert_eq!(resp["op"], "teleportNode");

    // 作废后不能再 extend / commit / solve。
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":1,"ops":[]}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_model");
    let (resp, _) =
        session.handle_line(&json!({"type":"model.commit","modelId":model_id}).to_string());
    assert_eq!(resp["code"], "invalid_model");
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["code"], "invalid_model");

    // release 后句柄失效。
    let (resp, _) =
        session.handle_line(&json!({"type":"model.release","modelId":model_id}).to_string());
    assert_eq!(resp["type"], "model.released");
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["code"], "unknown_model");
}

#[test]
fn unknown_argument_fields_and_unknown_op_fields_are_rejected() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let model_id = resp["modelId"].as_str().unwrap().to_string();

    // 未知 op 字段（op 帧只允许 op / args）。
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":0,"ops":[
            {"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0},"extra":1}
        ]})
        .to_string(),
    );
    assert_eq!(resp["code"], "invalid_op_args");
    let (resp, _) =
        session.handle_line(&json!({"type":"model.release","modelId":model_id}).to_string());
    assert_eq!(resp["type"], "model.released");

    // 未知 args 字段 / 缺必填字段 / 非有限值（JSON 里不存在 NaN，用字符串顶替）。
    for (index, op) in [
        (
            0usize,
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0,"w":1.0}}),
        ),
        (
            1usize,
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0}}),
        ),
        (
            2usize,
            json!({"op":"addNode","args":{"id":1,"x":"nan","y":0.0,"z":0.0}}),
        ),
    ] {
        let (resp, _) =
            session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
        let mid = resp["modelId"].as_str().unwrap().to_string();
        let _ = index;
        let (resp, _) = session.handle_line(
            &json!({"type":"model.extend","modelId":mid,"index":0,"ops":[op]}).to_string(),
        );
        assert_eq!(resp["code"], "invalid_op_args", "case {index}: {resp}");
        assert_eq!(resp["opIndex"], 0);
        session.handle_line(&json!({"type":"model.release","modelId":mid}).to_string());
    }

    // 子字段错误：frame3d 的 releaseJ 非法位 / 共旋单元带 hinge（内核能力边界）。
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":6,"id":"b"}).to_string());
    let mid = resp["modelId"].as_str().unwrap().to_string();
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":mid,"index":0,"ops":[
            {"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}},
            {"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}},
            {"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"releaseJ":64}}
        ]}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_model", "{resp}");
    assert_eq!(resp["opIndex"], 2);
    assert_eq!(resp["op"], "addFrame3D");
}

#[test]
fn chunked_build_reports_applied_counts_and_rejects_oversized_chunks() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let model_id = resp["modelId"].as_str().unwrap().to_string();
    let ops = truss_ops();
    for (chunk, part) in ops.chunks(2).enumerate() {
        let (resp, _) = session.handle_line(
            &json!({"type":"model.extend","modelId":model_id,"index":chunk,"ops":part}).to_string(),
        );
        assert_eq!(resp["type"], "model.ack");
        assert_eq!(resp["applied"], part.len());
        // 重复 index → sequence mismatch
        let (again, _) = session.handle_line(
            &json!({"type":"model.extend","modelId":model_id,"index":chunk,"ops":[]}).to_string(),
        );
        assert_eq!(again["code"], "model_sequence_mismatch");
    }
    let (resp, _) =
        session.handle_line(&json!({"type":"model.commit","modelId":model_id}).to_string());
    assert_eq!(resp["type"], "model.committed");
    assert_eq!(resp["counts"]["ops"], 5);
    // 已 commit 后不能 extend。
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":model_id,"index":3,"ops":[]}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_model");

    // 超大 chunk 被拒。
    let mut session2 = Session::new();
    session2.handle_line(&hello().to_string());
    let (resp, _) =
        session2.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let mid = resp["modelId"].as_str().unwrap().to_string();
    let big: Vec<Value> = (0..=MAX_OPS_PER_CHUNK)
        .map(|i| json!({"op":"addNode","args":{"id":i as u32 + 1,"x":0.0,"y":0.0,"z":0.0}}))
        .collect();
    let (resp, _) = session2
        .handle_line(&json!({"type":"model.extend","modelId":mid,"index":0,"ops":big}).to_string());
    assert_eq!(resp["code"], "invalid_op_args");
}

#[test]
fn model_handle_limit_is_reported_and_status_lists_handles() {
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let mut ids = Vec::new();
    for _ in 0..MAX_MODELS {
        let (resp, _) = session.handle_line(&json!({"type":"model.begin","ndf":1}).to_string());
        assert_eq!(resp["type"], "model");
        ids.push(resp["modelId"].as_str().unwrap().to_string());
    }
    let (resp, _) = session.handle_line(&json!({"type":"model.begin","ndf":1}).to_string());
    assert_eq!(resp["code"], "resource_limit");

    let (status, _) = session.handle_line(&json!({"type":"status"}).to_string());
    assert_eq!(status["type"], "status");
    assert_eq!(status["sessionId"], session.session_id);
    assert_eq!(status["models"].as_array().unwrap().len(), MAX_MODELS);
    assert_eq!(status["models"][0]["nextIndex"], 0);
    assert_eq!(status["models"][0]["committed"], false);
}

// ===========================================================================
// 结果字段
// ===========================================================================

#[test]
fn frame3d_linear_full_fields_and_end_displacements() {
    let (mut session, model_id) = cantilever_model();
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["elementTypes"], json!(["frame3d"]));
    assert_eq!(open["meta"]["elementBases"], json!(["local"]));

    // 端力：12 元组，固定端弯矩 = -F·L 的符号约定（局部端力 = 节点作用在单元上的力）
    let forces = read_f64(&mut session, &open, "elementForces");
    assert_eq!(forces.len(), 12);
    assert!(
        (forces[4].abs() - 3000.0).abs() < 1e-6,
        "My at i: {forces:?}"
    );

    // 端位移也是 12 元组，且与偏移量配套。
    let ed = read_f64(&mut session, &open, "elementEndDisplacements");
    assert_eq!(ed.len(), 12);
    let ed_off = read_u32(&mut session, &open, "elementEndDisplacementOffsets");
    assert_eq!(ed_off, vec![0, 12]);

    // 位移：悬臂端挠度 = F L^3/(3EI)（Timoshenko 略大），用核对自己的反力/位移关系
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp.len(), 12);
    assert!(disp[7] < -1e-4, "tip deflection: {:?}", disp[7]);
    // 反力在固定端为 +1000（y 向），其余 0。
    let reactions = read_f64(&mut session, &open, "reactions");
    assert!((reactions[1] - 1000.0).abs() < 1e-6, "{reactions:?}");
    // 质量：density × A × L / 2 每端
    let mass = read_f64(&mut session, &open, "mass");
    assert_eq!(mass.len(), 12);
    assert!(
        close(mass[7], 7850.0 * 0.01 * 3.0 / 2.0, 1e-12),
        "{:?}",
        mass[7]
    );
    // 弹簧力 / MPC 力无弹簧无 MPC → 全 0（但这些列是内核导出的，不是占位）。
    let spring = read_f64(&mut session, &open, "springForces");
    assert!(spring.iter().all(|v| *v == 0.0));
    let mpc = read_f64(&mut session, &open, "mpcForces");
    assert!(mpc.iter().all(|v| *v == 0.0));
    // autoConstrained 为空（无纯板/纯膜）。
    let auto = read_u32(&mut session, &open, "autoConstrained");
    assert!(auto.is_empty());
}

#[test]
fn releases_and_udl_are_applied_and_end_displacements_back_substitute() {
    // j 端释放 ry/rz（0b110000），端部受横向力：节点 2 转角不进方程组，
    // 但 elementEndDisplacements 给出回代后的真实端部转角。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"releaseJ":48}}),
        json!({"op":"setFrameLoad","args":{"id":1,"comp":"y","q1":-1000.0,"q2":-1000.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let forces = read_f64(&mut session, &open, "elementForces");
    // 释放端弯矩恒为 0
    assert!(
        forces[10].abs() < 1e-6 && forces[11].abs() < 1e-6,
        "{forces:?}"
    );
    // 释放端的节点转角在 displacements 上恒为 0
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp[10], 0.0);
    assert_eq!(disp[11], 0.0);
    // 端位移回代值非零（真转角）
    let ed = read_f64(&mut session, &open, "elementEndDisplacements");
    assert!(
        ed[11].abs() > 1e-9,
        "released rotation should be back-substituted: {ed:?}"
    );

    // setFrame3DReleases 的效果：悬臂梁，j 端转角被约束（仅平动自由），端部竖向力。
    // 不释放时 j 端弯矩非零；释放 ry/rz 后 j 端弯矩恒为 0（其余结果仍有效）。
    let rot_fixed = |release_j: Option<u32>| {
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
            json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
            json!({"op":"fixNode","args":{"node":2,"comps":[3,4,5]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
        ]
        .into_iter()
        .chain(release_j.map(|bits| {
            json!({"op":"setFrame3DReleases","args":{"id":1,"releaseI":0,"releaseJ":bits}})
        }))
        .collect::<Vec<_>>()
    };
    let (mut session, model_id, _) = build_model(6, None, "model", rot_fixed(None));
    let open = solve(&mut session, &model_id, "linear", None);
    let forces = read_f64(&mut session, &open, "elementForces");
    assert!(
        forces[10].abs() + forces[11].abs() > 1.0,
        "j-end bending moment should be nonzero without release: {forces:?}"
    );
    let (mut session, model_id, _) = build_model(6, None, "model", rot_fixed(Some(48)));
    let open = solve(&mut session, &model_id, "linear", None);
    let forces = read_f64(&mut session, &open, "elementForces");
    assert!(
        forces[10].abs() < 1e-6 && forces[11].abs() < 1e-6,
        "{forces:?}"
    );
    // 端位移回代：释放端的转角与约束到 0 的节点转角不同（有真实铰转角）。
    let ed = read_f64(&mut session, &open, "elementEndDisplacements");
    assert!(ed[10].abs() + ed[11].abs() > 1e-9, "{ed:?}");
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp[10], 0.0);
    assert_eq!(disp[11], 0.0);
}

#[test]
fn spring_prescribed_displacement_and_mpc_are_exposed_in_linear_results() {
    // 节点 2 用弹簧支撑（y 向 1e6 N/m）；节点 3 y 向从属于节点 2（MPC）。
    // 弹簧 + MPC + 零值约束（fixNode 等价 setConstraint(...,0)）。
    let (mut session, model_id, _) = build_model(
        6,
        None,
        "model",
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":1.0}}),
            json!({"op":"addNode","args":{"id":3,"x":0.0,"y":0.0,"z":1.0}}),
            json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
            json!({"op":"addSpring","args":{"node":2,"comp":1,"k":1e6}}),
            json!({"op":"fixNode","args":{"node":2,"comps":[0,2,3,4,5]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
            json!({"op":"addMPC","args":{"slave_node":3,"slave_comp":1,"master_nodes":[2],"master_comps":[1],"coefs":[1.0],"rhs":0.0}}),
            json!({"op":"addLoad","args":{"node":3,"comp":1,"value":-500.0}}),
        ],
    );
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let spring = read_f64(&mut session, &open, "springForces");
    let disp = read_f64(&mut session, &open, "displacements");
    // 弹簧力 k·u，u_y(2) 来自完整方程（杆弯曲刚度与弹簧并联）。
    assert!(spring[7] < 0.0, "{spring:?}");
    assert!(
        close(spring[7], 1e6 * disp[7], 1e-9),
        "{} vs {}",
        spring[7],
        disp[7]
    );
    // 弹簧自由度上的反力 = -k·u。
    let reactions = read_f64(&mut session, &open, "reactions");
    assert!(close(reactions[7], -spring[7], 1e-9), "{reactions:?}");
    let mpc = read_f64(&mut session, &open, "mpcForces");
    // 从自由度 3 的约束力非零（把 500 N 传给主自由度）
    assert!(mpc[13].abs() > 100.0, "{mpc:?}");
    // MPC 回代：u_slave = u_master + 0（节点 3 从 12 起，y 分量 = 13）
    assert!(close(disp[13], disp[7], 1e-12), "{disp:?}");
}

#[test]
fn modal_reports_frequencies_participation_and_auto_fields() {
    let (mut session, model_id) = cantilever_model();
    let open = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 2})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "modal");
    assert_eq!(open["meta"]["converged"], true);
    assert_eq!(open["meta"]["numModes"], 2);
    assert_eq!(open["meta"]["modeLength"], 12);
    assert_eq!(open["meta"]["participation"]["numModes"], 2);
    assert_eq!(open["meta"]["participation"]["numDirs"], 3);

    let freqs = read_f64(&mut session, &open, "frequencies");
    assert_eq!(freqs.len(), 2);
    assert!(freqs[0] > 0.0 && freqs[1] > freqs[0], "{freqs:?}");
    let factors = read_f64(&mut session, &open, "participation.factors");
    assert_eq!(factors.len(), 6);
    let total = read_f64(&mut session, &open, "participation.totalMass");
    assert_eq!(total.len(), 3);
    let cumulative = read_f64(&mut session, &open, "participation.cumulativeRatios");
    assert_eq!(cumulative.len(), 6);
    // 逐阶累计参与比 = 有效质量之和 / 总质量。
    let eff = read_f64(&mut session, &open, "participation.effectiveMass");
    assert_eq!(eff.len(), 6);
    for k in 0..2 {
        for d in 0..3 {
            let expected = if total[d] > 0.0 {
                (eff[d] + if k == 1 { eff[3 + d] } else { 0.0 }) / total[d]
            } else {
                0.0
            };
            assert!(
                close(cumulative[k * 3 + d], expected, 1e-12),
                "{cumulative:?}"
            );
        }
    }
    // 模态振型是行主序扁平（2 × 12），列上带 shape=[numModes, modeLength]。
    let modes = read_f64(&mut session, &open, "modes");
    assert_eq!(modes.len(), 24);
    assert_eq!(column_shape(&open, "modes"), Some(vec![2, 12]));
    assert_eq!(
        column_shape(&open, "participation.factors"),
        Some(vec![2, 3])
    );
    let auto = read_u32(&mut session, &open, "autoConstrained");
    assert!(auto.is_empty());
}

/// B-06：`tol` / `maxIter` / `subspaceExtra` 进入 modal 求解（并真正改变内核行为）。
/// `maxIter=1` 时内核不可能满足"至少两轮迭代"的收敛判据，`converged` 必须为 false；
/// 同一模型放宽迭代上限后仍应收敛，证明迭代参数到达内核而不是被 DTO 丢弃。
#[test]
fn modal_solver_options_reach_the_kernel() {
    let (mut session, model_id) = cantilever_model();
    let one_iteration = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "maxIter": 1,
            "tol": 1e-3,
            "subspaceExtra": 0
        })),
    );
    assert_eq!(one_iteration["type"], "result.open", "{one_iteration}");
    assert_eq!(one_iteration["meta"]["numModes"], 2);
    assert_eq!(
        one_iteration["meta"]["converged"], false,
        "maxIter=1 必须被真正传给内核：迭代上限 1 不可能收敛"
    );

    let converged = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "maxIter": 100,
            "tol": 1e-10,
            "subspaceExtra": 8
        })),
    );
    assert_eq!(converged["type"], "result.open", "{converged}");
    assert_eq!(converged["meta"]["converged"], true);

    // 子空间维数与容差也必须真正到达内核：把 extra 设为 0（p = q）后，
    // 同一模型在 4 轮内无法收敛；恢复默认 extra=8 后 2 轮即收敛。
    let extra0 = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "maxIter": 4,
            "tol": 1.0e-30,
            "subspaceExtra": 0
        })),
    );
    assert_eq!(extra0["type"], "result.open", "{extra0}");
    assert_eq!(
        extra0["meta"]["converged"], false,
        "subspaceExtra=0 必须被传给内核：p=q 时该模型 4 轮内不收敛"
    );
    assert_eq!(extra0["meta"]["iterations"], 4);
    let extra8 = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "maxIter": 4,
            "tol": 1.0e-30,
            "subspaceExtra": 8
        })),
    );
    assert_eq!(extra8["type"], "result.open", "{extra8}");
    assert_eq!(extra8["meta"]["converged"], true);
    assert!(
        extra8["meta"]["iterations"].as_u64().unwrap_or(99) < 4,
        "extra=8 应在 4 轮内收敛，实际 {}",
        extra8["meta"]["iterations"]
    );

    // 相同迭代上限与子空间维数（extra=0）下，极松的容差第 2 轮即判收敛，
    // 极紧的容差跑满 4 轮仍不收敛——证明 tol 也进入了内核，而不是被丢弃。
    let loose = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "maxIter": 4,
            "tol": 1.0e9,
            "subspaceExtra": 0
        })),
    );
    assert_eq!(loose["type"], "result.open", "{loose}");
    assert_eq!(
        loose["meta"]["converged"], true,
        "极松容差应在第 2 轮判收敛"
    );
    assert_eq!(loose["meta"]["iterations"], 2);
}

/// 逐模端力 / 反力：默认 modal 结果不变；`includeModeForces` 打开后新增列与
/// `modeForces` 元数据，布局与 wasm `solveModalWithForces` 同一语义。
#[test]
fn modal_mode_forces_are_opt_in_and_expose_per_mode_tables() {
    let (mut session, model_id) = cantilever_model();
    let plain = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 2})),
    );
    assert_eq!(plain["type"], "result.open");
    assert!(
        plain["meta"].get("modeForces").is_none(),
        "未请求时不应出现 modeForces 元数据：{:?}",
        plain["meta"]
    );
    assert!(plain["columns"]
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c["name"] != "modeElementForces"));

    let open = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 2, "includeModeForces": true})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["modeForces"]["included"], true);
    assert_eq!(open["meta"]["modeForces"]["numModes"], 2);
    assert_eq!(open["meta"]["modeForces"]["elementForcesAvailable"], true);
    assert_eq!(open["meta"]["modeForces"]["reactionsAvailable"], true);

    // 端力 CSR：单元编号 / 单元内偏移与静力同口径；按模态偏移单独给出。
    assert_eq!(read_u32(&mut session, &open, "elementIds"), vec![1]);
    assert_eq!(
        read_u32(&mut session, &open, "elementForceOffsets"),
        vec![0, 12]
    );
    assert_eq!(
        read_u32(&mut session, &open, "modeElementForceOffsets"),
        vec![0, 12, 24]
    );
    assert_eq!(column_shape(&open, "modeElementForces"), Some(vec![2, 12]));
    let forces = read_f64(&mut session, &open, "modeElementForces");
    assert_eq!(forces.len(), 24);
    assert!(forces.iter().any(|v| v.abs() > 1e-9), "逐模端力不应全零");
    assert_eq!(open["meta"]["elementTypes"], json!(["frame3d"]));
    assert_eq!(open["meta"]["elementBases"], json!(["local"]));

    // 反力：模态数 × nDofs 展平；固定端 6 个分量有效。
    assert_eq!(read_f64(&mut session, &open, "modeReactions").len(), 24);
    assert_eq!(column_shape(&open, "modeReactions"), Some(vec![2, 12]));
    assert_eq!(
        open["meta"]["modeForces"]["reactionDofs"],
        json!([0, 1, 2, 3, 4, 5])
    );
    assert_eq!(open["meta"]["modeForces"]["omittedReactionDofs"], json!([]));

    let omitted = open["meta"]["modeForces"]["omitted"]
        .as_array()
        .expect("omitted 应为数组");
    assert!(omitted.iter().any(|o| o["quantity"] == "element-stresses"));
    assert!(omitted.iter().any(|o| o["quantity"] == "von-mises"));
    // 没有弹簧支座时不应出现 spring-reactions。
    assert!(!omitted.iter().any(|o| o["quantity"] == "spring-reactions"));
}

/// B-08：`maxForceScalars` 可收紧单表上限；超限仍整表省略且不截断。
#[test]
fn modal_mode_forces_honor_max_force_scalars_option() {
    let (mut session, model_id) = cantilever_model();
    let open = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({
            "numModes": 2,
            "includeModeForces": true,
            "maxForceScalars": 1
        })),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["modeForces"]["included"], true);
    assert_eq!(
        open["meta"]["modeForces"]["elementForcesAvailable"], false,
        "显式上限 1 应让端力表整表省略"
    );
    assert_eq!(
        open["meta"]["modeForces"]["reactionsAvailable"], false,
        "显式上限 1 应让反力表整表省略"
    );
    assert!(
        open["columns"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["name"] != "modeElementForces" && c["name"] != "modeReactions"),
        "整表省略时不得输出残留列或半张表"
    );
    let omitted = open["meta"]["modeForces"]["omitted"]
        .as_array()
        .expect("omitted 应为数组");
    assert!(omitted
        .iter()
        .any(|o| o["quantity"] == "mode-element-forces"));
    assert!(omitted.iter().any(|o| o["quantity"] == "mode-reactions"));
}

/// 弹簧支座反力在 sidecar 中同样显式省略（列出自由度与原因，不补零冒充）。
#[test]
fn modal_mode_forces_list_omitted_spring_reaction_dofs() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1000.0}}),
        json!({"op":"addSpring","args":{"node":2,"comp":0,"k":2.0e5}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 1, "includeModeForces": true})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["modeForces"]["reactionDofs"], json!([0]));
    assert_eq!(
        open["meta"]["modeForces"]["omittedReactionDofs"],
        json!([1])
    );
    let omitted = open["meta"]["modeForces"]["omitted"]
        .as_array()
        .expect("omitted 应为数组");
    assert!(omitted.iter().any(|o| o["quantity"] == "spring-reactions"));
    // 端力表仍然完整给出（弹簧不产生单元端力，固定端反力仍由单元轴力恢复）。
    assert_eq!(open["meta"]["modeForces"]["elementForcesAvailable"], true);
    let reactions = read_f64(&mut session, &open, "modeReactions");
    assert_eq!(reactions.len(), 2);
    assert_eq!(reactions[1], 0.0);
}

#[test]
fn buckling_entry_reports_factors_modes_and_reference_displacements() {
    // 竖向悬臂柱（沿 z），柱顶轴压 P。Euler 临界荷载 P_cr = π²EI/(4L²)
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":2,"value":-1.0e5}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "buckling",
        Some(json!({"numModes": 1})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "buckling");
    assert_eq!(open["meta"]["modeLength"], 12);
    let factors = read_f64(&mut session, &open, "factors");
    assert_eq!(factors.len(), 1);
    // 单单元悬臂柱的屈曲因子是正有限值（离散误差由单元数决定，这里不钉解析解）。
    assert!(factors[0].is_finite() && factors[0] > 1.0, "{factors:?}");
    // 参考荷载放大 2 倍 → 屈曲因子减半（线性特征值问题的口径）。
    let (mut session2, model2, _) = build_model(
        6,
        None,
        "model",
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
            json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":2,"value":-2.0e5}}),
        ],
    );
    let open2 = solve(
        &mut session2,
        &model2,
        "buckling",
        Some(json!({"numModes": 1})),
    );
    let factors2 = read_f64(&mut session2, &open2, "factors");
    assert!(
        close(factors2[0] * 2.0, factors[0], 1e-2),
        "{} vs {}",
        factors2[0],
        factors[0]
    );
    let modes = read_f64(&mut session, &open, "modes");
    assert_eq!(modes.len(), 12);
    let reference = read_f64(&mut session, &open, "referenceDisplacements");
    assert_eq!(reference.len(), 12);
}

#[test]
fn pdelta_entry_reports_diagnostics() {
    // 竖向悬臂柱 + 柱顶轴压 + 水平力；P-Δ 结果要带 nearCritical / iterationHistory。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
        json!({"op":"addLoad","args":{"node":2,"comp":2,"value":-1.0e5}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "pdelta",
        Some(json!({"maxIter": 20, "tolerance": 1e-8})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "pdelta");
    assert!(open["meta"].get("nearCritical").is_some());
    assert_eq!(open["meta"]["converged"], true);
    assert!(open["meta"]["iterations"].as_u64().unwrap() >= 1);
    let history = read_f64(&mut session, &open, "iterationHistory");
    assert!(!history.is_empty());
    assert!(open["meta"]["amplification"].as_f64().unwrap() > 0.0);
    let disp = read_f64(&mut session, &open, "displacements");
    assert!(disp[6] > 1e-4, "lateral displacement: {:?}", disp[6]);
    // 别名 p-delta 走同一入口。
    let open_alias = solve(&mut session, &model_id, "p-delta", None);
    assert_eq!(open_alias["type"], "result.open", "{open_alias}");
}

#[test]
fn nonlinear_and_arclength_entries_report_diagnostics_and_paths() {
    let core_ops = |element_op: Value| {
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
            element_op,
            json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
        ]
    };
    let corot = core_ops(
        json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
    );
    let (mut session, model_id, _) = build_model(6, None, "model", corot.clone());
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 2, "maxIter": 30, "tol": 1e-8})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "nonlinear");
    assert_eq!(open["meta"]["converged"], true);
    assert_eq!(open["meta"]["loadFactor"], 1.0);
    assert_eq!(open["meta"]["steps"], 2);
    assert_eq!(open["meta"]["snapThroughSuspected"], false);
    assert_eq!(open["meta"]["instabilityDetected"], false);
    let step_iters = read_u32(&mut session, &open, "stepIterations");
    assert!(step_iters.len() >= 2);
    // F-17：`stepDisplacements` 按步行主序扁平，列描述必须带 [steps, nDofs]。
    assert_eq!(
        column_shape(&open, "stepDisplacements"),
        Some(vec![2, 12]),
        "stepDisplacements 应声明 shape=[steps, nDofs]"
    );
    assert_eq!(
        read_f64(&mut session, &open, "stepDisplacements").len(),
        2 * 12
    );
    let residual = read_f64(&mut session, &open, "residualHistory");
    let residual_off = read_u32(&mut session, &open, "residualOffsets");
    assert_eq!(residual_off.len(), step_iters.len() + 1);
    assert_eq!(*residual_off.last().unwrap() as usize, residual.len());
    let pivots = read_u32(&mut session, &open, "negativePivots");
    assert_eq!(pivots.len(), step_iters.len());
    // 非线性端力是目标构形局部坐标系（共旋单元）
    assert_eq!(
        open["meta"]["elementTypes"],
        json!(["frame3d-corotational"])
    );
    assert_eq!(open["meta"]["elementBases"], json!(["local"]));
    let forces = read_f64(&mut session, &open, "elementForces");
    assert_eq!(forces.len(), 12);
    // 别名 nonlinear-static 走同一入口。
    let alias = solve(&mut session, &model_id, "nonlinear-static", None);
    assert_eq!(alias["type"], "result.open", "{alias}");

    // 弧长法
    let (mut session, model_id, _) = build_model(6, None, "model", corot);
    let open = solve(
        &mut session,
        &model_id,
        "arc-length",
        Some(json!({"maxSteps": 3, "maxIter": 30, "tol": 1e-8, "psi": 0.2})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "arc-length");
    let point_count = open["meta"]["pointCount"].as_u64().unwrap() as usize;
    assert_eq!(point_count, 4);
    assert_eq!(open["meta"]["dofsPerPoint"], 12);
    let load_factors = read_f64(&mut session, &open, "loadFactors");
    assert_eq!(load_factors.len(), point_count);
    assert_eq!(load_factors[0], 0.0);
    let path = read_f64(&mut session, &open, "displacements");
    assert_eq!(path.len(), point_count * 12);
    assert_eq!(column_shape(&open, "displacements"), Some(vec![4, 12]));
    let final_disp = read_f64(&mut session, &open, "finalDisplacements");
    assert_eq!(final_disp.len(), 12);
    let limit = read_u32(&mut session, &open, "limitPoints");
    let _ = limit;
    let norms = read_f64(&mut session, &open, "displacementNorms");
    assert_eq!(norms.len(), point_count);
    assert_eq!(
        open["meta"]["elementTypes"],
        json!(["frame3d-corotational"])
    );
}

#[test]
fn arc_length_point_results_and_step_recovery_roundtrip_through_sidecar() {
    // 两杆浅拱 + 顶点竖向弹簧：路径跨过载荷极限点，且逐点有非零反力/弹簧力。
    let (a, h) = (10.0_f64, 1.0_f64);
    let (e, area) = (200e9_f64, 0.01_f64);
    let l0 = (a * a + h * h).sqrt();
    let l_cr = (l0 * a * a).cbrt();
    let x_cr = (l_cr * l_cr - a * a).sqrt();
    let p_cr = 2.0 * e * area / l0 * x_cr * (l0 / l_cr - 1.0);
    let k_spring = 1.0e5_f64;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":-a,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":a,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":0.0,"y":h,"z":0.0}}),
        json!({"op":"addTrussCorotational","args":{"id":1,"n1":1,"n2":3,"e":e,"a":area}}),
        json!({"op":"addTrussCorotational","args":{"id":2,"n1":2,"n2":3,"e":e,"a":area}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,2]}}),
        json!({"op":"addSpring","args":{"node":3,"comp":1,"k":k_spring}}),
        json!({"op":"addLoad","args":{"node":3,"comp":1,"value":-p_cr}}),
    ];
    let (mut session, model_id, _) = build_model(3, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "arc-length",
        Some(json!({"maxSteps": 20, "maxIter": 30, "tol": 1e-8, "psi": 0.1})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let point_count = open["meta"]["pointCount"].as_u64().unwrap() as usize;
    assert_eq!(point_count, 21);
    assert_eq!(open["meta"]["dofsPerPoint"], 9);
    assert_eq!(open["meta"]["stepStateFrames"], point_count);
    assert_eq!(column_shape(&open, "displacements"), Some(vec![21, 9]));
    assert_eq!(column_shape(&open, "reactions"), Some(vec![21, 9]));
    assert_eq!(column_shape(&open, "springForces"), Some(vec![21, 9]));

    let load_factors = read_f64(&mut session, &open, "loadFactors");
    let disp = read_f64(&mut session, &open, "displacements");
    let reactions = read_f64(&mut session, &open, "reactions");
    let springs = read_f64(&mut session, &open, "springForces");
    let final_disp = read_f64(&mut session, &open, "finalDisplacements");
    let final_reactions = read_f64(&mut session, &open, "finalReactions");
    let final_springs = read_f64(&mut session, &open, "finalSpringForces");
    let final_forces = read_f64(&mut session, &open, "elementForces");
    assert_eq!(final_disp.len(), 9);
    assert_eq!(final_reactions.len(), 9);
    assert_eq!(final_springs.len(), 9);
    let dofs = 9usize;
    let apex_dof = 7usize;
    // 逐点弹簧力 = k·u；末态兼容列与点行末行一致。
    for k in 0..point_count {
        assert_eq!(load_factors.len(), point_count);
        assert!(
            close(
                springs[k * dofs + apex_dof],
                k_spring * disp[k * dofs + apex_dof],
                1e-10
            ),
            "点 {k} 弹簧力不等于 k·u"
        );
    }
    for d in 0..dofs {
        assert!(close(
            final_disp[d],
            disp[(point_count - 1) * dofs + d],
            1e-12
        ));
        assert!(close(
            final_reactions[d],
            reactions[(point_count - 1) * dofs + d],
            1e-12
        ));
        assert!(close(
            final_springs[d],
            springs[(point_count - 1) * dofs + d],
            1e-12
        ));
    }

    let limit = read_u32(&mut session, &open, "limitPoints");
    assert!(!limit.is_empty(), "路径应跨过载荷极限点");
    let lp = limit[0] as usize;
    assert!(lp > 0 && lp + 1 < point_count, "极限点前后都应有路径点");

    // stepState 帧与路径点一一对齐（含初始点 λ=0）。
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    assert_eq!(state_frames.len(), point_count + 1);
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );

    // 1) 初始点（λ=0）：同帧作为 initialState/previousState，恢复结果全零。
    let recovered0 = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"arc-length",
            "displacements": disp[0..dofs].to_vec(),
            "loadFactor": load_factors[0],
            "initialState": initial.clone(),
            "previousState": initial.clone(),
        })),
    );
    assert_eq!(recovered0["type"], "result.open", "{recovered0}");
    assert_eq!(recovered0["meta"]["kind"], "arc-length");
    assert_eq!(recovered0["meta"]["loadFactor"], 0.0);
    let rec0_reactions = read_f64(&mut session, &recovered0, "reactions");
    let rec0_springs = read_f64(&mut session, &recovered0, "springForces");
    let rec0_forces = read_f64(&mut session, &recovered0, "elementForces");
    for d in 0..dofs {
        assert!(close(rec0_reactions[d], reactions[d], 1e-12));
        assert!(close(rec0_springs[d], springs[d], 1e-12));
    }
    assert!(
        rec0_forces.iter().all(|v| v.abs() < 1e-12),
        "{rec0_forces:?}"
    );

    // 2) 极限点之后的一个中间点：反力/弹簧力与点列一致。
    let k = lp + 1;
    let previous = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        k,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"arc-length",
            "displacements": disp[k * dofs..(k + 1) * dofs].to_vec(),
            "loadFactor": load_factors[k],
            "initialState": initial,
            "previousState": previous,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    let rec_reactions = read_f64(&mut session, &recovered, "reactions");
    let rec_springs = read_f64(&mut session, &recovered, "springForces");
    for d in 0..dofs {
        assert!(
            close(rec_reactions[d], reactions[k * dofs + d], 1e-9),
            "点 {k} 反力[{d}] 不一致"
        );
        assert!(
            close(rec_springs[d], springs[k * dofs + d], 1e-9),
            "点 {k} 弹簧力[{d}] 不一致"
        );
    }

    // 3) 末点：端力与既有末态端力列一致。
    let last = point_count - 1;
    let previous_last = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        last,
    );
    let initial_last = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let recovered_last = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"arc-length",
            "displacements": disp[last * dofs..(last + 1) * dofs].to_vec(),
            "loadFactor": load_factors[last],
            "initialState": initial_last,
            "previousState": previous_last,
        })),
    );
    assert_eq!(recovered_last["type"], "result.open", "{recovered_last}");
    let last_forces = read_f64(&mut session, &recovered_last, "elementForces");
    assert_eq!(last_forces.len(), final_forces.len());
    for (a, b) in last_forces.iter().zip(final_forces.iter()) {
        assert!(close(*a, *b, 1e-9), "末点恢复端力不一致: {a} vs {b}");
    }

    // 不存在的 kind 仍给出明确错误（旧调用兼容）。
    let bad = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({"kind":"nope","displacements":[0.0]})),
    );
    assert_eq!(bad["type"], "error", "{bad}");
    assert_eq!(bad["code"], "invalid_options", "{bad}");
}

#[test]
fn arc_length_stateful_step_recovery_uses_point_aligned_state_frames() {
    // 3D 塑性铰悬臂：弧长路径跨过屈服 ⇒ `stepState*` 帧里必须有真实历史变量，
    // 按点恢复才能与求解时的端力/反力同口径。
    let my = 1.0e5;
    let p = 1.5 * my / 4.0;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":4.0}}),
        json!({"op":"addFrame3DPlastic","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.012,"iy":1.2e-4,"iz":1.2e-4,"j":2e-4,"nu":0.3,"myI":1e12,"mzI":my,"myJ":1e12,"mzJ":1e12,"alpha":0.02}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":p}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "arc-length",
        Some(json!({"maxSteps": 12, "maxIter": 80, "tol": 1e-10, "psi": 0.1})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let point_count = open["meta"]["pointCount"].as_u64().unwrap() as usize;
    assert_eq!(point_count, 13);
    assert_eq!(open["meta"]["stepStateFrames"], point_count);
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    assert_eq!(state_frames.len(), point_count + 1);
    assert!(
        state_ids.contains(&1),
        "塑性铰单元应出现在弧长路径点的状态里"
    );
    assert!(!state_values.is_empty());
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let load_factors = read_f64(&mut session, &open, "loadFactors");
    let disp = read_f64(&mut session, &open, "displacements");
    let reactions = read_f64(&mut session, &open, "reactions");
    let final_forces = read_f64(&mut session, &open, "elementForces");
    let dofs = 12usize;
    let last = point_count - 1;
    let previous_last = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        last,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"arc-length",
            "displacements": disp[last * dofs..(last + 1) * dofs].to_vec(),
            "loadFactor": load_factors[last],
            "initialState": initial,
            "previousState": previous_last,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    let rec_forces = read_f64(&mut session, &recovered, "elementForces");
    assert_eq!(rec_forces.len(), final_forces.len());
    for (a, b) in rec_forces.iter().zip(final_forces.iter()) {
        assert!(close(*a, *b, 1e-8), "塑性末点恢复端力不一致: {a} vs {b}");
    }
    let rec_reactions = read_f64(&mut session, &recovered, "reactions");
    for d in 0..dofs {
        assert!(
            close(rec_reactions[d], reactions[last * dofs + d], 1e-8),
            "塑性末点恢复反力[{d}]不一致"
        );
    }
}

#[test]
fn transient_entry_reports_time_history() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1000.0}}),
        json!({"op":"addPattern","args":{"node":2,"comp":0,"kind":"const","a":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 10, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "transient");
    assert_eq!(open["meta"]["stateLength"], 2);
    let time = read_f64(&mut session, &open, "time");
    assert_eq!(time.len(), 11);
    assert_eq!(time[0], 0.0);
    assert!(close(time[10], 0.1, 1e-12), "{time:?}");
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp.len(), 11 * 2);
    assert_eq!(column_shape(&open, "displacements"), Some(vec![11, 2]));
    let vel = read_f64(&mut session, &open, "velocities");
    let acc = read_f64(&mut session, &open, "accelerations");
    let spring = read_f64(&mut session, &open, "springForces");
    let energy = read_f64(&mut session, &open, "energy");
    assert_eq!(vel.len(), 22);
    assert_eq!(acc.len(), 22);
    assert_eq!(spring.len(), 22);
    assert_eq!(energy.len(), 11);
    assert!(energy[5] > 0.0, "{energy:?}");

    // 别名 time-history；以及缺参数/未知选项显式失败。
    let alias = solve(
        &mut session,
        &model_id,
        "time-history",
        Some(json!({"dt": 0.01, "steps": 2, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(alias["type"], "result.open", "{alias}");
    let missing = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 2})),
    );
    assert_eq!(missing["code"], "invalid_options", "{missing}");
    let unknown = solve(
        &mut session,
        &model_id,
        "transient",
        Some(
            json!({"dt": 0.01, "steps": 2, "rayleighMass": 0.0, "rayleighStiffness": 0.0, "beta": 0.25}),
        ),
    );
    assert_eq!(unknown["code"], "invalid_options", "{unknown}");
    let bad_steps = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 0, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(bad_steps["code"], "invalid_options", "{bad_steps}");
}

#[test]
fn link_ex_nonlinear_transient_and_steady_state_entries() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addLinkEx","args":{
            "id":1,"n1":1,"n2":2,
            "params":{"k":[1000.0,0.0,0.0,0.0,0.0,0.0],"mass":4.0}
        }}),
        json!({"op":"addNonlinearLink","args":{
            "id":2,"n1":1,"n2":2,"type":"damper",
            "params":{"directions":{"U1":{"nonlinear":true,"damping":5.0,"dampingExponent":1.0}}}
        }}),
        json!({"op":"fixNode","args":{"node":1,"comps":[1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addPattern","args":{"node":1,"comp":0,"kind":"const","a":10.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);

    // ---- 稳态谐波（f = 0 静态极限）：u = 10/1000 = 0.01
    let open = solve(
        &mut session,
        &model_id,
        "steady-state",
        Some(json!({"frequencies":[0.0]})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "steady-state");
    let dr = read_f64(&mut session, &open, "displacements");
    assert_eq!(dr.len(), 12);
    assert!(close(dr[0], 0.01, 1e-12), "u={}", dr[0]);
    assert_eq!(open["meta"]["ndf"], 6);

    // ---- 非线性瞬态：time-history 扩展 + linkForces + linkElementIds
    let nl = solve(
        &mut session,
        &model_id,
        "nonlinear-transient",
        Some(json!({
            "dt":0.01,"steps":5,"rayleighMass":0.0,"rayleighStiffness":0.0,
            "alpha":0.0
        })),
    );
    assert_eq!(nl["type"], "result.open", "{nl}");
    assert_eq!(nl["analysis"], "nonlinear-transient");
    let time = read_f64(&mut session, &nl, "time");
    assert_eq!(time.len(), 6);
    assert!(close(time[5], 0.05, 1e-12));
    assert_eq!(column_shape(&nl, "displacements"), Some(vec![6, 12]));
    let links = read_f64(&mut session, &nl, "linkForces");
    assert_eq!(links.len(), 6 * 36, "2 links × 18 values per step");
    assert_eq!(column_shape(&nl, "linkForces"), Some(vec![6, 36]));
    let ids = read_u32(&mut session, &nl, "linkElementIds");
    assert_eq!(ids, vec![1, 2]);
    assert_eq!(nl["meta"]["cutbacks"], 0);
    assert_eq!(column_shape(&nl, "springForces"), Some(vec![6, 12]));

    // ---- 未知选项显式失败
    let bad = solve(
        &mut session,
        &model_id,
        "nonlinear-transient",
        Some(json!({"dt":0.01,"steps":2,"rayleighMass":0.0,"rayleighStiffness":0.0,"foo":1})),
    );
    assert_eq!(bad["code"], "invalid_options", "{bad}");
}

#[test]
fn unknown_options_and_analysis_are_explicit() {
    let (mut session, model_id) = cantilever_model();
    let bad = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.81, "solver": "direct", "bogus": 1})),
    );
    assert_eq!(bad["code"], "invalid_options", "{bad}");
    let bad_solver = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"solver": "magic"})),
    );
    assert_eq!(bad_solver["code"], "invalid_options", "{bad_solver}");
    let unknown = solve(&mut session, &model_id, "teleport", None);
    assert_eq!(unknown["code"], "unsupported_analysis", "{unknown}");
    let spectrum = solve(&mut session, &model_id, "response-spectrum", None);
    assert_eq!(spectrum["code"], "unsupported_analysis", "{spectrum}");
    assert!(
        spectrum["message"].as_str().unwrap().contains("modal"),
        "{spectrum}"
    );
    // 模态选项未知字段。
    let bad_modal = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 1, "junk": true})),
    );
    assert_eq!(bad_modal["code"], "invalid_options", "{bad_modal}");
    // `tol` 与 `tolerance` 同时给出是歧义，显式失败。
    let both = solve(
        &mut session,
        &model_id,
        "pdelta",
        Some(json!({"tol": 1e-6, "tolerance": 1e-6})),
    );
    assert_eq!(both["code"], "invalid_options", "{both}");
    // 重力只对 linear 有效；其它分析显式拒绝未知选项。
    let bad_pdelta = solve(
        &mut session,
        &model_id,
        "pdelta",
        Some(json!({"gravity": 9.81})),
    );
    assert_eq!(bad_pdelta["code"], "invalid_options", "{bad_pdelta}");
    // ldlt 不支持重力。
    let bad_gravity = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"solver": "ldlt", "gravity": 9.81})),
    );
    assert_eq!(bad_gravity["code"], "invalid_options", "{bad_gravity}");
}

#[test]
fn gravity_is_passed_to_linear() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"density":7850.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.80665})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let reactions = read_f64(&mut session, &open, "reactions");
    // 总竖向反力 = ρ·A·L·g（向上为正，重力向下）
    let weight = 7850.0 * 0.01 * 3.0 * 9.80665;
    assert!(close(reactions[2], weight, 1e-9), "{reactions:?}");
    // 不给 gravity 时反力为 0。
    let open0 = solve(&mut session, &model_id, "linear", None);
    let reactions0 = read_f64(&mut session, &open0, "reactions");
    assert_eq!(reactions0[2], 0.0);
}

// ===========================================================================
// 单元 op 覆盖
// ===========================================================================

fn cube_nodes() -> Vec<Value> {
    let coords = [
        (1u32, 0.0, 0.0, 0.0),
        (2, 1.0, 0.0, 0.0),
        (3, 1.0, 1.0, 0.0),
        (4, 0.0, 1.0, 0.0),
        (5, 0.0, 0.0, 1.0),
        (6, 1.0, 0.0, 1.0),
        (7, 1.0, 1.0, 1.0),
        (8, 0.0, 1.0, 1.0),
    ];
    coords
        .iter()
        .map(|(id, x, y, z)| json!({"op":"addNode","args":{"id":id,"x":x,"y":y,"z":z}}))
        .collect()
}

#[test]
fn all_22_bio_element_ops_and_kernel_extras_are_buildable() {
    let mut ops = cube_nodes();
    // 空间杆系
    ops.push(json!({"op":"addFrame3D","args":{"id":101,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}));
    ops.push(json!({"op":"addFrame3DCorotational","args":{"id":102,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}));
    ops.push(json!({"op":"addFrame3DPlastic","args":{"id":103,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"myI":1000.0,"mzI":1000.0,"myJ":1000.0,"mzJ":1000.0,"alpha":0.02}}));
    ops.push(
        json!({"op":"addTrussCorotational","args":{"id":104,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
    );
    ops.push(json!({"op":"addCable","args":{"id":105,"n1":1,"n2":2,"e":200e9,"a":0.01,"eps0":0.0,"density":0.0}}));
    ops.push(json!({"op":"addTruss","args":{"id":106,"n1":1,"n2":2,"e":200e9,"a":0.01}}));
    // 面单元
    ops.push(json!({"op":"addShell3","args":{"id":201,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addShell3Corotational","args":{"id":213,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addShell4","args":{"id":202,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addShell4Corotational","args":{"id":203,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addPlate4","args":{"id":204,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addMembrane4","args":{"id":205,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addPlate3","args":{"id":206,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addMembrane3","args":{"id":207,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addPlate4Corotational","args":{"id":208,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addMembrane4Corotational","args":{"id":209,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addPlate3Corotational","args":{"id":210,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addMembrane3Corotational","args":{"id":211,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    ops.push(json!({"op":"addTensionMembrane4","args":{"id":212,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.01,"density":0.0,"prestrainX":-0.001,"prestrainY":-0.001,"prestrainXY":0.0,"ortho":{"e1":30e9,"e2":30e9,"nu12":0.2,"g12":12.5e9}}}));
    // 实体
    ops.push(json!({"op":"addHex8","args":{"id":301,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"e3":30e9,"nu12":0.2,"nu23":0.2,"nu13":0.2,"g12":12.5e9,"g23":12.5e9,"g13":12.5e9,"localAngles":[0.0,0.0,0.0]}}}));
    ops.push(json!({"op":"addHex8TL","args":{"id":302,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"e3":30e9,"nu12":0.2,"nu23":0.2,"nu13":0.2,"g12":12.5e9,"g23":12.5e9,"g13":12.5e9,"matAxes":[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]}}}));
    ops.push(json!({"op":"addHex8J2","args":{"id":303,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"fy":100e6,"h":1e9,"density":0.0}}));
    ops.push(json!({"op":"addTet4","args":{"id":304,"nodes":[1,2,3,5],"e":30e9,"nu":0.2,"density":2500.0,"ortho":{"e1":30e9,"e2":30e9,"e3":30e9,"nu12":0.2,"nu23":0.2,"nu13":0.2,"g12":12.5e9,"g23":12.5e9,"g13":12.5e9}}}));
    ops.push(json!({"op":"addLink","args":{"id":305,"n1":1,"n2":8,"k1":1e6,"k2":1e6,"k3":1e6,"k4":1e6,"k5":1e6,"k6":1e6}}));

    // 全部 24 个内核单元 op（23 类 BiO 元素 + 内核额外的 truss）可构建、commit。
    let (mut session, _model_id, commit) = build_model(6, None, "model", ops.clone());
    assert_eq!(commit["counts"]["elements"], 24);
    let (status, _) = session.handle_line(&json!({"type":"status"}).to_string());
    assert_eq!(status["models"][0]["elements"], 24);

    // 线性静力对 tension-membrane4 / hex8-j2 显式拒绝（内核能力边界），
    // 因此求值覆盖用去掉这两个单元的构建（其余 22 个单元都在同一模型里）。
    let linear_ops: Vec<Value> = ops
        .iter()
        .filter(|op| op["op"] != "addTensionMembrane4" && op["op"] != "addHex8J2")
        .cloned()
        .collect();
    let (mut session, model_id, _) = build_model(6, None, "model", linear_ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let ids = read_u32(&mut session, &open, "elementIds");
    assert_eq!(ids.len(), 22);
    let types = open["meta"]["elementTypes"].as_array().unwrap();
    assert_eq!(types.len(), 22);
    for t in [
        "frame3d",
        "frame3d-corotational",
        "frame3d-plastic",
        "truss-corotational",
        "cable",
        "shell3",
        "shell3-corotational",
        "shell4",
        "shell4-corotational",
        "plate4",
        "membrane4",
        "plate3",
        "membrane3",
        "plate4-corotational",
        "membrane4-corotational",
        "plate3-corotational",
        "membrane3-corotational",
        "hex8",
        "hex8-tl",
        "tet4",
        "link",
        "truss",
    ] {
        assert!(
            types.iter().any(|v| v == t),
            "element type {t} missing from meta: {types:?}"
        );
    }

    // 内核能力边界必须显式失败（hex8-j2 不走线性静力）。
    let (mut session, model_id, _) = build_model(
        6,
        None,
        "model",
        [
            cube_nodes(),
            vec![
                json!({"op":"addHex8J2","args":{"id":303,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"fy":100e6}}),
                json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
            ],
        ]
        .concat(),
    );
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["code"], "unsupported_feature", "{open}");
    assert!(
        open["message"].as_str().unwrap().contains("hex8_j2"),
        "{open}"
    );

    // frame2d / truss（内核额外单元）在 ndf = 3, dim = 2 的 2D 模型里。
    let two_d = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame2D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"i":2e-4,"hinge1":false,"hinge2":false,"udl":0.0,"density":7850.0}}),
        json!({"op":"addTruss","args":{"id":2,"n1":1,"n2":2,"e":200e9,"a":0.001}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(3, Some(2), "model", two_d);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["elementTypes"], json!(["frame2d", "truss"]));
    assert_eq!(open["meta"]["elementBases"], json!(["local", "global"]));
}

/// ADR-0076 F-06：非零长 Link 的端力是 SAP2000 局部 `(u, v, w)`，sidecar 的
/// `elementBases` 必须标 `local`（不能沿用旧的 `global`）。
#[test]
fn link_end_forces_use_sap2000_local_basis() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        // 斜向 Link：u 轴 = (0.6, 0.8, 0)，v 轴 = (0, 0, 1)，w 轴 = (0.8, -0.6, 0)
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":4.0,"z":0.0}}),
        json!({"op":"addLink","args":{"id":1,"n1":1,"n2":2,"k1":1e6,"k2":0.0,"k3":0.0,"k4":0.0,"k5":0.0,"k6":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        // 只留 node2 的全局 X 平动自由，其余方向约束（link 只有 k1，避免奇异）
        json!({"op":"fixNode","args":{"node":2,"comps":[1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["elementTypes"], json!(["link"]));
    assert_eq!(
        open["meta"]["elementBases"],
        json!(["local"]),
        "Link::local_end_forces 是 SAP2000 局部 (u,v,w)"
    );
    let forces = read_f64(&mut session, &open, "elementForces");
    assert_eq!(forces.len(), 12);
    // 只有局部 u 有刚度（k1）；node2 其余方向被约束，因此全局 X 荷载 1000 在
    // 局部 u 上的端力幅值 = 1000 / u_x = 1000 / 0.6（平衡要求 f_u·0.6 = 1000）。
    // 若按全局分量误读，i 端会读成 (-1000, -1333.33, 0)；SAP2000 局部则是
    // (-1666.67, 0, 0)，v 分量必须是 0。
    let fu = 1000.0 / 0.6;
    assert!(close(forces[0], -fu, 1e-9), "{forces:?}");
    assert!(close(forces[6], fu, 1e-9), "{forces:?}");
    assert!(close(forces[1], 0.0, 1e-12), "{forces:?}");
    assert!(close(forces[2], 0.0, 1e-12), "{forces:?}");
}

// ===========================================================================
// 荷载 / 约束 / 温度 / 初应变 / 面压 / 时程 op
// ===========================================================================

#[test]
fn temperature_initial_strain_section_depth_and_solid_ops_are_built() {
    // 两端固定的 frame3d 杆：升温 → 轴力 = -EAαΔT（压）。
    // （温度只在 frame2d/frame3d/shell4 有实现；truss 会显式 NOT_IMPLEMENTED。）
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01,"iy":1e-4,"iz":1e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"setElementTemperature","args":{"id":1,"dtUniform":50.0,"dtGradient":0.0,"alpha":1.2e-5}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let forces = read_f64(&mut session, &open, "elementForces");
    // 轴力 N = -EA α ΔT = -200e9*0.01*1.2e-5*50 = -1.2e6 N（压）
    // 局部端力 local[0] = -N；N = -EAαΔT（压）→ local[0] = +EAαΔT
    let expected = 200e9 * 0.01 * 1.2e-5 * 50.0;
    assert!(close(forces[0], expected, 1e-9), "{forces:?} vs {expected}");

    // 初应变（预张）：两端固定，eps0 < 0 → 轴力 > 0。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01,"iy":1e-4,"iz":1e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"setElementInitialStrain","args":{"id":1,"eps0":-0.001}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    let forces = read_f64(&mut session, &open, "elementForces");
    // 预张 eps0<0 → N = -EA·eps0 = +2e6 N（拉）；局部端力 local[0] = -N
    assert!(close(forces[0], -2.0e6, 1e-9), "{forces:?}");

    // 壳温度梯度 + 膜荷载 + 面内初应变 + 壳压力（都在 addShell4 之后）。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":2.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":2.0,"y":2.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":2.0,"z":0.0}}),
        json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"pressure":0.0}}),
        json!({"op":"setShellMembraneLoad","args":{"id":1,"q1":0.0,"q2":0.0}}),
        json!({"op":"setElementInitialStrain2D","args":{"id":1,"ex":0.0,"ey":0.0,"gxy":0.0}}),
        json!({"op":"setElementTemperature","args":{"id":1,"dtUniform":0.0,"dtGradient":0.0,"alpha":1.2e-5}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2,3,4,5]}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");

    // 实体面压 / 实体温度：单单元立方体，固定底面，顶面压力。
    let mut ops = cube_nodes();
    ops.extend([
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"setHex8FacePressure","args":{"id":1,"face":2,"q":1e6}}),
        json!({"op":"setSolidTemperature","args":{"id":1,"dtUniform":0.0,"alpha":1.2e-5}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
    ]);
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let reactions = read_f64(&mut session, &open, "reactions");
    // 顶面压力合力 = 1e6 N 向上 → 底面反力 z 分量和 ≈ -1e6。
    let sum_z: f64 = [0usize, 1, 2, 3].iter().map(|i| reactions[i * 6 + 2]).sum();
    assert!(close(sum_z, -1e6, 1e-6), "sum_z = {sum_z}");

    // 实体不支持温度梯度：非零 dtGradient 必须显式失败（不静默忽略）。
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) = session.handle_line(&json!({"type":"model.begin","ndf":6}).to_string());
    let mid = resp["modelId"].as_str().unwrap().to_string();
    let mut ops = cube_nodes();
    ops.extend([
        json!({"op":"addTet4","args":{"id":1,"nodes":[1,2,3,5],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"setElementTemperature","args":{"id":1,"dtUniform":50.0,"dtGradient":1.0,"alpha":1.2e-5}}),
    ]);
    let (resp, _) = session
        .handle_line(&json!({"type":"model.extend","modelId":mid,"index":0,"ops":ops}).to_string());
    assert_eq!(resp["code"], "invalid_model", "{resp}");
    assert_eq!(resp["op"], "setElementTemperature");
    session.handle_line(&json!({"type":"model.release","modelId":mid}).to_string());

    // 对 tet4 使用 setSolidTemperature 走均匀升温，可正常构建。
    let mut ops = cube_nodes();
    ops.extend([
        json!({"op":"addTet4","args":{"id":1,"nodes":[1,2,3,5],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"setSolidTemperature","args":{"id":1,"dtUniform":50.0,"alpha":1.2e-5}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":5,"comps":[0,1,2]}}),
    ]);
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
}

#[test]
fn time_series_and_ground_motion_ops_are_built() {
    // addPatternTable + setGroundMotionTable（表格波形）；时程求解走它们。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1000.0}}),
        json!({"op":"setGroundMotion","args":{"comp":0,"kind":"trig","a":1.0,"b":1.0,"c":0.0}}),
        json!({"op":"addPatternTable","args":{"node":2,"comp":0,"times":[0.0,0.5,1.0],"values":[0.0,100.0,0.0]}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.05, "steps": 4, "rayleighMass": 0.1, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");

    // 非法表格（长度不等）→ invalid_op_args 且模型作废。
    let (mut session, model_id, _) = build_model(1, None, "model", truss_ops());
    let ops = vec![
        json!({"op":"addPatternTable","args":{"node":2,"comp":0,"times":[0.0,1.0],"values":[1.0]}}),
    ];
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b2"}).to_string());
    let mid2 = resp["modelId"].as_str().unwrap().to_string();
    // 复制节点/单元到新模型再施加非法 op，确认失败定位。
    let mut ops2 = truss_ops();
    ops2.retain(|o| o["op"] != "addLoad");
    ops2.extend(ops);
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":mid2,"index":0,"ops":ops2}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_op_args", "{resp}");
    assert_eq!(resp["op"], "addPatternTable");
    let _ = (model_id, session);
}

#[test]
fn prescribe_node_is_an_alias_of_set_constraint() {
    // 两端铰接杆，节点 2 指定位移 0.001；轴力 N = EA·δ/L。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"prescribeNode","args":{"node":2,"comp":0,"value":0.001}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp[1], 0.001);
    let reactions = read_f64(&mut session, &open, "reactions");
    // 节点 2 被强制伸长：节点 2 的反力沿 +x，节点 1 的反力相反，大小 = EA·δ/L。
    let n = 200e9 * 0.01 * 0.001 / 5.0;
    assert!(close(reactions[1], n, 1e-9), "{reactions:?} vs {n}");
    assert!(close(reactions[0], -n, 1e-9), "{reactions:?}");
}

#[test]
fn set_load_overwrites_and_add_load_accumulates() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    let disp = read_f64(&mut session, &open, "displacements");
    let u2000 = 2000.0 * 5.0 / (200e9 * 0.01);
    assert!(close(disp[1], u2000, 1e-9), "{disp:?}");

    // setLoad 覆盖为 500。
    let (mut session, model_id, _) = build_model(
        1,
        None,
        "model",
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
            json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
            json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
            json!({"op":"setLoad","args":{"node":2,"comp":0,"value":500.0}}),
        ],
    );
    let open = solve(&mut session, &model_id, "linear", None);
    let disp = read_f64(&mut session, &open, "displacements");
    let u500 = 500.0 * 5.0 / (200e9 * 0.01);
    assert!(close(disp[1], u500, 1e-9), "{disp:?}");

    // 越界自由度在施加时即失败，不拖到求解。
    let (mut session, _mid, _) = build_model(
        1,
        None,
        "model",
        vec![json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}})],
    );
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":1,"id":"b"}).to_string());
    let mid = resp["modelId"].as_str().unwrap().to_string();
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":mid,"index":0,"ops":[
            {"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}},
            {"op":"addLoad","args":{"node":1,"comp":1,"value":1.0}}
        ]})
        .to_string(),
    );
    assert_eq!(resp["code"], "invalid_model", "{resp}");
    assert_eq!(resp["op"], "addLoad");
}

#[test]
fn node_local_axes_and_rigid_link_ops_are_built() {
    // 45° 斜向滚动支座：fixNode 的分量按局部系解释（这里只用 addNodeAxes 验证可建可解）。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addRigidLink","args":{"master":2,"slave":3}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
        json!({"op":"addLoad","args":{"node":3,"comp":0,"value":1000.0}}),
    ];
    // ndf=1 没有 6 自由度 → rigid-link 要求 ndf>=6；这里用 6 自由度梁模型。
    let ops6: Vec<Value> = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":6.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"addFrame3D","args":{"id":2,"n1":3,"n2":4,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addRigidLink","args":{"master":2,"slave":3}}),
        json!({"op":"addLoad","args":{"node":4,"comp":1,"value":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops6);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    // 刚接：节点 3 的位移 = 节点 2 的位移（6 自由度全部相等；节点 2 从 6 起，节点 3 从 12 起）
    for c in 0..6 {
        assert!(close(disp[12 + c], disp[6 + c], 1e-12), "dof {c}: {disp:?}");
    }
    let mpc = read_f64(&mut session, &open, "mpcForces");
    assert!(mpc.iter().any(|v| v.abs() > 1.0), "mpcForces: {mpc:?}");

    // setNodeAxes：把节点 2 的局部 x 转 45°，约束局部 x → 位移沿局部系。
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let axes = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":1.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"setNodeAxes","args":{"node":2,"axes":[s,s,0.0,-s,s,0.0,0.0,0.0,1.0]}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", axes);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    // 约束的是局部 x：全局 u_x = -u_y = d 型；这里只断言两者大小相等、符号相反。
    assert!(close(disp[6], -disp[7], 1e-9), "{disp:?}");
    // 模态不支持结点局部轴（内核显式拒绝）。
    let modal = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 1})),
    );
    assert_eq!(modal["code"], "unsupported_feature", "{modal}");
    // 清除局部轴后模态才能走（这里仅验证 clearNodeAxes op 被接受）。
    let (mut session, model_id, _) = build_model(
        6,
        None,
        "model",
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":1.0}}),
            json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"density":7850.0}}),
            json!({"op":"setNodeAxes","args":{"node":2,"axes":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]}}),
            json!({"op":"clearNodeAxes","args":{"node":2}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        ],
    );
    let open = solve(
        &mut session,
        &model_id,
        "modal",
        Some(json!({"numModes": 1})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let _ = ops;
}

// ===========================================================================
// 派生查询
// ===========================================================================

#[test]
fn solid_stress_query_reports_points_centroid_and_kinds() {
    let mut ops = cube_nodes();
    ops.extend([
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
        json!({"op":"setHex8FacePressure","args":{"id":1,"face":2,"q":1e6}}),
    ]);
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"solid-stresses"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["analysis"], "query.solid-stresses");
    assert_eq!(q["meta"]["kinds"], json!(["hex8"]));
    assert_eq!(q["meta"]["hasPlasticity"], false);
    let ids = read_u32(&mut session, &q, "elementIds");
    assert_eq!(ids, vec![1]);
    let offsets = read_u32(&mut session, &q, "pointOffsets");
    assert_eq!(offsets, vec![0, 8]);
    let sigmas = read_f64(&mut session, &q, "sigmas");
    assert_eq!(sigmas.len(), 8 * 6);
    assert_eq!(column_shape(&q, "sigmas"), Some(vec![8, 6]));
    let vm = read_f64(&mut session, &q, "vonMises");
    assert_eq!(vm.len(), 8);
    let eq = read_f64(&mut session, &q, "equivalentPlasticStrains");
    assert!(
        eq.iter().all(|v| v.is_nan()),
        "linear hex8 has no plasticity: {eq:?}"
    );
    let plastic = read_u32(&mut session, &q, "plastic");
    assert!(plastic.iter().all(|v| *v == 0));
    let centroid_sigmas = read_f64(&mut session, &q, "centroidSigmas");
    assert_eq!(centroid_sigmas.len(), 6);
    // 顶面压力 +z（外法向）→ σzz = +1e6 Pa（拉为正）；侧面应力为泊松效应。
    assert!(close(centroid_sigmas[2], 1e6, 1e-2), "{centroid_sigmas:?}");

    // 查询结果可读，但不可作为另一个查询的位移源。
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q2","modelId":model_id,"fromResultId":q["resultId"],"kind":"solid-stresses"}).to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
    // 未知 kind / 未知 result / 错误模型归属。
    let (bad, _) = session.handle_line(
        &json!({"type":"query","modelId":model_id,"fromResultId":result_id,"kind":"magic"})
            .to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
    let (bad, _) = session.handle_line(
        &json!({"type":"query","modelId":model_id,"fromResultId":"res-999","kind":"solid-stresses"}).to_string(),
    );
    assert_eq!(bad["code"], "unknown_result", "{bad}");
    let (bad, _) = session.handle_line(
        &json!({"type":"query","modelId":"m-999","fromResultId":result_id,"kind":"solid-stresses"})
            .to_string(),
    );
    assert_eq!(bad["code"], "unknown_model", "{bad}");
}

#[test]
fn tension_membrane_query_reports_element_values() {
    // 张拉膜只支持非线性静力；用预张力让平面膜对横向压力有刚度。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":2.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":2.0,"y":2.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":2.0,"z":0.0}}),
        json!({"op":"addTensionMembrane4","args":{"id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.01,"density":0.0,"pressure":-100.0,"prestrainX":-0.001,"prestrainY":-0.001,"prestrainXY":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1]}}),
    ];
    let (mut session, model_id, _) = build_model(3, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 2, "maxIter": 30, "tolerance": 1e-8})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"tension-membrane"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["analysis"], "query.tension-membrane");
    let ids = read_u32(&mut session, &q, "elementIds");
    assert_eq!(ids, vec![1]);
    for name in [
        "nx",
        "ny",
        "nxy",
        "sigmaX",
        "sigmaY",
        "tauXY",
        "principalMax",
        "principalMin",
        "area",
    ] {
        let values = read_f64(&mut session, &q, name);
        assert_eq!(values.len(), 1, "{name}");
    }
    let slack = read_u32(&mut session, &q, "slack");
    assert_eq!(slack, vec![0]);
}

// ===========================================================================
// 分块读取 / 释放
// ===========================================================================

#[test]
fn result_read_chunks_bounds_and_errors() {
    let (mut session, model_id) = cantilever_model();
    let open = solve(&mut session, &model_id, "linear", None);
    let result_id = open["resultId"].as_str().unwrap();
    // 只取一段：offset 6, count 3 → 位移 node2 的 3 个平动分量。
    let (chunk, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":6,"count":3}).to_string(),
    );
    assert_eq!(chunk["type"], "result.data");
    assert_eq!(chunk["offset"], 6);
    assert_eq!(chunk["count"], 3);
    let values = decode_f64(chunk["data"].as_str().unwrap()).unwrap();
    assert_eq!(values.len(), 3);
    // 与整列的第 6..9 项一致。
    let all = read_f64(&mut session, &open, "displacements");
    assert_eq!(&values[..], &all[6..9]);

    // count 超过剩余长度 → 截断并回带实际 count。
    let (chunk, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":10,"count":100}).to_string(),
    );
    assert_eq!(chunk["count"], 2);

    // offset 越界 / count 超上限 / 未知列 / 未知结果。
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":13,"count":1}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_query", "{resp}");
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":MAX_RESULT_VALUES_PER_READ + 1}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_query", "{resp}");
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"nope","offset":0,"count":1})
            .to_string(),
    );
    assert_eq!(resp["code"], "unknown_column", "{resp}");
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":"res-404","column":"displacements","offset":0,"count":1}).to_string(),
    );
    assert_eq!(resp["code"], "unknown_result", "{resp}");

    // u32 列用 u32le-base64。
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"elementIds","offset":0,"count":1}).to_string(),
    );
    assert_eq!(resp["dtype"], "u32");
    assert_eq!(resp["encoding"], "u32le-base64");
    assert_eq!(decode_u32(resp["data"].as_str().unwrap()).unwrap(), vec![1]);

    // 释放结果后句柄失效；模型仍在。
    let (resp, _) =
        session.handle_line(&json!({"type":"result.release","resultId":result_id}).to_string());
    assert_eq!(resp["type"], "result.released");
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":1}).to_string(),
    );
    assert_eq!(resp["code"], "unknown_result", "{resp}");
    // 释放模型会连带释放其上的结果。
    let open2 = solve(&mut session, &model_id, "linear", None);
    let rid2 = open2["resultId"].as_str().unwrap().to_string();
    let (resp, _) =
        session.handle_line(&json!({"type":"model.release","modelId":model_id}).to_string());
    assert_eq!(resp["type"], "model.released");
    let (resp, _) = session.handle_line(
        &json!({"type":"result.read","resultId":rid2,"column":"displacements","offset":0,"count":1}).to_string(),
    );
    assert_eq!(resp["code"], "unknown_result", "{resp}");
}

// ===========================================================================
// 施工阶段
// ===========================================================================

#[test]
fn staged_program_solves_two_stages_and_reports_stage_results() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"addNode","args":{"id":3,"x":0.0,"y":0.0,"z":6.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addFrame3D","args":{"id":2,"n1":2,"n2":3,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"addLoad","args":{"node":3,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, commit) = build_model(6, None, "staged", ops.clone());
    assert_eq!(commit["counts"]["stages"], 2);
    assert_eq!(commit["counts"]["elements"], 2);
    // Bio 的分析名是 `staged-nonlinear`；`staged` 也接受为别名。
    let open = solve(
        &mut session,
        &model_id,
        "staged-nonlinear",
        Some(json!({"maxIter": 50, "tol": 1e-8, "substeps": 2})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "staged");
    assert_eq!(open["meta"]["stageCount"], 2);
    assert_eq!(open["meta"]["dofs"], 18);
    assert_eq!(open["meta"]["converged"], true);

    // 逐阶段位移（2 × 18）；逐阶段反力；迭代；激活单元；逐阶段端力两级偏移。
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp.len(), 36);
    assert_eq!(column_shape(&open, "displacements"), Some(vec![2, 18]));
    let reactions = read_f64(&mut session, &open, "reactions");
    assert_eq!(reactions.len(), 36);
    let iterations = read_u32(&mut session, &open, "iterations");
    assert_eq!(iterations.len(), 2);
    let activated = read_u32(&mut session, &open, "activated");
    assert_eq!(activated, vec![1, 2]);
    let activated_offsets = read_u32(&mut session, &open, "activatedOffsets");
    assert_eq!(activated_offsets, vec![0, 1, 2]);
    let stage_offsets = read_u32(&mut session, &open, "elementForceStageOffsets");
    // 阶段 1：1 个单元；阶段 2：2 个单元（旧单元也要重建）→ 3 段
    assert_eq!(stage_offsets, vec![0, 1, 3]);
    let ids = read_u32(&mut session, &open, "elementIds");
    assert_eq!(ids, vec![1, 1, 2]);
    assert_eq!(
        open["meta"]["elementForceTypes"],
        json!(["frame3d", "frame3d", "frame3d"])
    );
    assert_eq!(
        open["meta"]["elementForceBases"],
        json!(["local", "local", "local"])
    );
    let offsets = read_u32(&mut session, &open, "elementForceOffsets");
    assert_eq!(offsets.len(), 4);
    assert_eq!(*offsets.last().unwrap() as usize, 3 * 12);
    let final_disp = read_f64(&mut session, &open, "finalDisplacements");
    assert_eq!(final_disp.len(), 18);
    assert_eq!(&final_disp[..], &disp[18..]);

    // 非 staged 分析在 staged 程序上显式失败；模型程序上的 staged 分析也显式失败。
    let (bad, _) = session
        .handle_line(&json!({"type":"solve","modelId":model_id,"analysis":"linear"}).to_string());
    assert_eq!(bad["code"], "unsupported_analysis", "{bad}");
    let (mut session2, mid2) = cantilever_model();
    let bad = solve(&mut session2, &mid2, "staged", None);
    assert_eq!(bad["code"], "unsupported_analysis", "{bad}");
    // staged 程序上的派生查询显式失败。
    let (mut session3, mid3, _) = build_model(6, None, "staged", ops);
    let open = solve(&mut session3, &mid3, "staged", None);
    let rid = open["resultId"].as_str().unwrap();
    let (bad, _) = session3.handle_line(
        &json!({"type":"query","modelId":mid3,"fromResultId":rid,"kind":"solid-stresses"})
            .to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
}

#[test]
fn staged_program_supports_catenary_cable_ops() {
    let e: f64 = 2.0e11;
    let a: f64 = 1.0e-3;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":10.0,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1]}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addCatenaryCableFromStrain","args":{"id":1,"n1":1,"n2":2,"e":e,"a":a,"eps0":-0.001,"density":7850.0}}),
        json!({"op":"setCatenaryDistributedLoad","args":{"id":1,"wx":0.0,"wy":-1000.0,"wz":0.0,"proportional":true}}),
        json!({"op":"addCatenaryCable","args":{"id":2,"n1":2,"n2":3,"e":e,"a":a,"unstressedLength":5.0,"density":7850.0}}),
        json!({"op":"setCatenaryDistributedLoad","args":{"id":2,"wx":0.0,"wy":-1000.0,"wz":0.0,"proportional":true}}),
    ];
    let (mut session, model_id, commit) = build_model(2, Some(2), "staged", ops);
    assert_eq!(commit["counts"]["stages"], 1);
    assert_eq!(commit["counts"]["elements"], 2);
    let open = solve(
        &mut session,
        &model_id,
        "staged-nonlinear",
        Some(json!({"maxIter": 60, "tol": 1e-10, "substeps": 2})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["analysis"], "staged");
    assert_eq!(open["meta"]["converged"], true);
    assert_eq!(open["meta"]["dofs"], 6);
    let disp = read_f64(&mut session, &open, "displacements");
    assert_eq!(disp.len(), 6);
    assert!(disp.iter().all(|v| v.is_finite()));
}

#[test]
fn staged_requires_begin_stage_and_rejects_non_staged_ops() {
    // 没有 beginStage → commit 失败（显式）。
    let (mut session, _mid, _) = {
        let mut session = Session::new();
        session.handle_line(&hello().to_string());
        let (resp, _) = session.handle_line(
            &json!({"type":"model.begin","ndf":6,"program":"staged","id":"b"}).to_string(),
        );
        assert_eq!(resp["type"], "model");
        let mid = resp["modelId"].as_str().unwrap().to_string();
        let (resp, _) = session.handle_line(
            &json!({"type":"model.extend","modelId":mid,"index":0,"ops":[
                {"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}
            ]})
            .to_string(),
        );
        assert_eq!(resp["type"], "model.ack");
        let (resp, _) =
            session.handle_line(&json!({"type":"model.commit","modelId":mid}).to_string());
        assert_eq!(resp["code"], "invalid_model", "{resp}");
        (session, mid, resp)
    };
    let _ = (&mut session, _mid);

    // staged 程序里不支持的 op（如 addMembrane4）→ invalid_op。
    let mut session = Session::new();
    session.handle_line(&hello().to_string());
    let (resp, _) =
        session.handle_line(&json!({"type":"model.begin","ndf":6,"program":"staged"}).to_string());
    let mid = resp["modelId"].as_str().unwrap().to_string();
    let (resp, _) = session.handle_line(
        &json!({"type":"model.extend","modelId":mid,"index":0,"ops":[
            {"op":"beginStage","args":{"gravity":0.0}},
            {"op":"addMembrane4","args":{"id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":0.0}}
        ]}).to_string(),
    );
    assert_eq!(resp["code"], "invalid_op", "{resp}");
    assert_eq!(resp["op"], "addMembrane4");
}

// ===========================================================================
// 能力 / 版本规则的补充断言
// ===========================================================================

#[test]
fn capabilities_cover_bio_analysis_and_result_features() {
    let caps = capabilities();
    let analysis = caps["analysis"].as_array().unwrap();
    for name in [
        "linear",
        "modal",
        "buckling",
        "pdelta",
        "nonlinear",
        "arc-length",
        "transient",
    ] {
        assert!(
            analysis.iter().any(|a| a == name),
            "missing analysis {name}"
        );
    }
    assert!(!analysis.iter().any(|a| a == "response-spectrum"));
    let features = caps["features"].as_array().unwrap();
    for tag in [
        "gravity",
        "modal.participation",
        "modal.solver-options",
        "frame3d.releases",
        "frame3d.udl",
        "frame3d.ramp",
        "frame3d.offsets",
        "frame3d.iyz",
        "frame3d.shear-areas",
        "shell4.pressure",
        "shell4.membrane-load",
        "mpc",
        "node-local-axes",
        "springs",
        "prescribed-displacement",
        "temperature",
        "initial-strain",
        "initial-strain-2d",
        "solid.face-pressure",
        "load.series",
        "ground-motion",
        "result.element-forces",
        "result.element-end-displacements",
        "result.spring-forces",
        "result.arclength-point-results",
        "step-recovery",
        "step-recovery.arc-length",
        "step-recovery.hht",
        "result.auto-constrained",
        "result.auto-local-axes",
        "result.chunked-read",
        "result.step-state",
        "step-recovery",
        "step-recovery.batch",
        "query.solid-stresses",
        "query.tension-membrane",
        "query.shell-stresses",
        "query.catenary",
        "query.catenary-shape",
        "staged",
        "orthotropic-2d",
        "orthotropic-3d",
        "frame3d.ortho-shear",
        "frame3d.shear-modulus",
        "kernel-element.truss-bimodular",
    ] {
        assert!(features.iter().any(|f| f == tag), "missing feature {tag}");
    }
}

#[test]
fn v1_protocol_is_untouched_by_v2_module() {
    // v1 的 ready 是服务端先发、protocolVersion = 1；v2 的 Session 不会发出它。
    let mut out = Vec::new();
    use crate::sidecar;
    let input = "{\"type\":\"ping\",\"id\":\"p\"}\n{\"type\":\"shutdown\",\"id\":\"s\"}\n";
    sidecar::serve_ndjson(std::io::Cursor::new(input.as_bytes()), &mut out).unwrap();
    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[0]["type"], "ready");
    assert_eq!(lines[0]["protocolVersion"], sidecar::PROTOCOL_VERSION);
    assert_eq!(sidecar::PROTOCOL_VERSION, 1);
    assert_eq!(lines[1]["type"], "pong");
    assert_eq!(lines[2]["type"], "bye");
}

#[test]
fn hex8_j2_nonlinear_stress_query_exposes_plasticity() {
    let mut ops = cube_nodes();
    ops.extend([
        json!({"op":"addHex8J2","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"fy":3.5e8,"h":1e10,"density":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
        json!({"op":"addLoad","args":{"node":5,"comp":2,"value":-1.0e8}}),
        json!({"op":"addLoad","args":{"node":6,"comp":2,"value":-1.0e8}}),
        json!({"op":"addLoad","args":{"node":7,"comp":2,"value":-1.0e8}}),
        json!({"op":"addLoad","args":{"node":8,"comp":2,"value":-1.0e8}}),
    ]);
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 5, "maxIter": 50, "tolerance": 1e-8})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["converged"], true, "{open}");
    let result_id = open["resultId"].as_str().unwrap();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"solid-stresses"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["meta"]["kinds"], json!(["hex8_j2"]));
    assert_eq!(q["meta"]["hasPlasticity"], true, "{q}");
    let eq = read_f64(&mut session, &q, "equivalentPlasticStrains");
    assert!(
        eq.iter().any(|v| *v > 0.0),
        "expected plastic points: {eq:?}"
    );
    let plastic = read_u32(&mut session, &q, "plastic");
    assert!(plastic.contains(&1), "{plastic:?}");
    let centroid_plastic = read_u32(&mut session, &q, "centroidPlastic");
    assert_eq!(centroid_plastic, vec![1]);
}

// ===========================================================================
// 正交各向异性 / 双模量（Stage 1–5）
// ===========================================================================

/// 悬臂梁 op 集：`frame_op` 是 `addFrame3D`/`addFrame3DCorotational`，`extra` 是
/// 紧随其后的 setter 等；最后固定节点 1、节点 2 加 y 向 -1000 N。
fn cantilever_with(frame_op: Value, extra: Vec<Value>) -> Vec<Value> {
    let mut ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        frame_op,
    ];
    ops.extend(extra);
    ops.extend([
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
    ]);
    ops
}

fn frame3d_basic() -> Value {
    json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}})
}

fn frame3d_corotational() -> Value {
    json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}})
}

fn cantilever_tip_y(frame_op: Value, extra: Vec<Value>) -> f64 {
    let (mut session, model_id, _) =
        build_model(6, None, "model", cantilever_with(frame_op, extra));
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    disp[7]
}

#[test]
fn frame3d_ortho_shear_creation_setter_and_shear_modulus_match() {
    let g = 1.0e8;
    let base = cantilever_tip_y(frame3d_basic(), vec![]);
    // 创建期 gY/gZ/gTorsion（v1 ElementSpec 语义）。
    let created = cantilever_tip_y(
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gY":g,"gZ":g,"gTorsion":g}}),
        vec![],
    );
    // 独立 setter：与创建期逐个参数同义。
    let setter = cantilever_tip_y(
        frame3d_basic(),
        vec![json!({"op":"setFrame3DOrthoShear","args":{"id":1,"gY":g,"gZ":g,"gTorsion":g}})],
    );
    assert!(close(created, setter, 1e-12), "{created} vs {setter}");
    // 剪切模量降低（1e8 远小于默认 G≈80.8e9）→ 剪切变形显著增大。
    assert!(
        created.abs() > 2.0 * base.abs(),
        "ortho shear should increase tip deflection: base={base}, ortho={created}"
    );

    // 只给 gTorsion 等价于 setElementShearModulus（v1 同一规则）。
    let torsion_only = cantilever_tip_y(
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gTorsion":g}}),
        vec![],
    );
    let shear_setter = cantilever_tip_y(
        frame3d_basic(),
        vec![json!({"op":"setElementShearModulus","args":{"id":1,"g":g}})],
    );
    assert!(
        close(torsion_only, shear_setter, 1e-12),
        "{torsion_only} vs {shear_setter}"
    );

    // 共旋梁：创建期只接受 gTorsion（等价于 setElementShearModulus）。
    let co_torsion = cantilever_tip_y(
        json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gTorsion":g}}),
        vec![],
    );
    let co_setter = cantilever_tip_y(
        frame3d_corotational(),
        vec![json!({"op":"setElementShearModulus","args":{"id":1,"g":g}})],
    );
    assert!(
        close(co_torsion, co_setter, 1e-12),
        "{co_torsion} vs {co_setter}"
    );
}

#[test]
fn frame3d_ortho_shear_invalid_groups_are_explicit() {
    let base = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
    ];
    let mut ops = base.clone();
    ops.push(json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gY":1e8}}));
    let err = extend_error(6, ops, "addFrame3D");
    assert_eq!(err["code"], "invalid_model", "{err}");

    let mut ops = base.clone();
    ops.push(json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gY":1e8,"gZ":1e8}}));
    let err = extend_error(6, ops, "addFrame3D");
    assert_eq!(err["code"], "invalid_model", "{err}");

    // 共旋单元创建期不支持 gY/gZ（只有 gTorsion；否则用 setElementShearModulus）。
    let mut ops = base;
    ops.push(json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gY":1e8,"gZ":1e8,"gTorsion":1e8}}));
    let err = extend_error(6, ops, "addFrame3DCorotational");
    assert_eq!(err["code"], "unsupported_feature", "{err}");
}

fn shell4_nodes() -> Vec<Value> {
    vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":2.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":2.0,"y":2.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":2.0,"z":0.0}}),
    ]
}

fn shell4_pressure_ops(ortho: Option<Value>, extra: Vec<Value>) -> Vec<Value> {
    let mut ops = shell4_nodes();
    let mut add = json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,"thickness":0.2,"density":2500.0,"pressure":-1000.0}});
    if let Some(o) = ortho {
        add["args"]["ortho"] = o;
    }
    ops.push(add);
    ops.extend(extra);
    ops.extend([
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2,3,4,5]}}),
    ]);
    ops
}

fn shell4_tip_w(ortho: Option<Value>, extra: Vec<Value>) -> Vec<f64> {
    let (mut session, model_id, _) =
        build_model(6, None, "model", shell4_pressure_ops(ortho, extra));
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    read_f64(&mut session, &open, "displacements")
}

#[test]
fn shell4_orthotropic_2d_creation_and_setter_match_isotropic() {
    let e = 30e9;
    let nu = 0.2;
    let g = e / (2.0 * (1.0 + nu));
    let base = shell4_tip_w(None, vec![]);
    let ortho = json!({
        "e1": e, "e2": e, "nu12": nu, "g12": g,
        "e3": e, "nu13": nu, "nu23": nu,
        "alpha1": 1.2e-5, "g13": g, "g23": g,
    });
    // 创建期 `ortho`（v1 ElementSpec 语义；matAngle 缺省 0）。
    let created = shell4_tip_w(Some(ortho), vec![]);
    // 独立 setter：wasm 扁平参数（含面外、横向剪切、alpha 只给一个）。
    let setter = shell4_tip_w(
        None,
        vec![json!({"op":"setElementOrthotropic2D","args":{
            "id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,
            "e3":e,"nu13":nu,"nu23":nu,"alpha1":1.2e-5,"g13":g,"g23":g
        }})],
    );
    for (a, b) in base.iter().zip(created.iter()) {
        assert!(close(*a, *b, 1e-9), "creation vs isotropic: {a} vs {b}");
    }
    for (a, b) in base.iter().zip(setter.iter()) {
        assert!(close(*a, *b, 1e-9), "setter vs isotropic: {a} vs {b}");
    }
    // 横向剪切模量（壳的唯一独立参数）降低 → 挠度增大。
    let soft = json!({
        "e1": e, "e2": e, "nu12": nu, "g12": g,
        "g13": 1.0e8, "g23": 1.0e8,
    });
    let soft_created = shell4_tip_w(Some(soft), vec![]);
    let soft_setter = shell4_tip_w(
        None,
        vec![json!({"op":"setElementOrthotropic2D","args":{
            "id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,"g13":1.0e8,"g23":1.0e8
        }})],
    );
    let base_w = base[8];
    assert!(
        soft_created[8].abs() > 1.5 * base_w.abs(),
        "soft transverse shear should increase deflection: base={base_w}, soft={}",
        soft_created[8]
    );
    for (a, b) in soft_created.iter().zip(soft_setter.iter()) {
        assert!(close(*a, *b, 1e-9), "{a} vs {b}");
    }
}

fn fixed_cube_ops(hex_op: Value, extra: Vec<Value>) -> Vec<Value> {
    let mut ops = cube_nodes();
    ops.push(hex_op);
    ops.extend(extra);
    ops.extend([
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
        json!({"op":"setHex8FacePressure","args":{"id":1,"face":2,"q":1e6}}),
    ]);
    ops
}

fn fixed_cube_disp(hex_op: Value, extra: Vec<Value>) -> Vec<f64> {
    let (mut session, model_id, _) = build_model(6, None, "model", fixed_cube_ops(hex_op, extra));
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    read_f64(&mut session, &open, "displacements")
}

fn hex8_basic() -> Value {
    json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0}})
}

#[test]
fn hex8_orthotropic_3d_creation_and_setter_match_isotropic() {
    let e = 30e9;
    let nu = 0.2;
    let g = e / (2.0 * (1.0 + nu));
    let base = fixed_cube_disp(hex8_basic(), vec![]);
    let base_ortho = json!({
        "e1": e, "e2": e, "e3": e,
        "nu12": nu, "nu23": nu, "nu13": nu,
        "g12": g, "g23": g, "g13": g,
    });
    // 创建期 ortho（localAngles [0,0,0]）。
    let mut created_ortho = base_ortho.clone();
    created_ortho["localAngles"] = json!([0.0, 0.0, 0.0]);
    let created = fixed_cube_disp(
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0,"ortho":created_ortho}}),
        vec![],
    );
    // 创建期 ortho（matAxes 嵌套 3×3 单位阵；localAngles 同时给也接受，matAxes 优先）。
    let mut axes_ortho = base_ortho.clone();
    axes_ortho["matAxes"] = json!([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    axes_ortho["localAngles"] = json!([0.0, 0.0, 0.0]);
    let axes = fixed_cube_disp(
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0,"ortho":axes_ortho}}),
        vec![],
    );
    // 独立 setter：localAngles 长度 3、alpha 可选（只给 alpha1）。
    let setter = fixed_cube_disp(
        hex8_basic(),
        vec![json!({"op":"setElementOrthotropic3D","args":{
            "id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,
            "g12":g,"g23":g,"g13":g,"localAngles":[0.0,0.0,0.0],"alpha1":1.2e-5
        }})],
    );
    // 独立 setter：matAxes 扁平 9 个数。
    let setter_axes = fixed_cube_disp(
        hex8_basic(),
        vec![json!({"op":"setElementOrthotropic3D","args":{
            "id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,
            "g12":g,"g23":g,"g13":g,"matAxes":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]
        }})],
    );
    for (label, disp) in [
        ("creation localAngles", &created),
        ("creation matAxes", &axes),
        ("setter localAngles", &setter),
        ("setter matAxes", &setter_axes),
    ] {
        for (a, b) in base.iter().zip(disp.iter()) {
            assert!(close(*a, *b, 1e-9), "{label}: {a} vs {b}");
        }
    }
}

#[test]
fn orthotropic_argument_errors_are_explicit() {
    let shell = shell4_nodes();
    let hex = cube_nodes();
    let frame = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
    ];
    let e = 30e9;
    let nu = 0.2;
    let g = e / (2.0 * (1.0 + nu));
    let ortho_basic = json!({"e1": e, "e2": e, "nu12": nu, "g12": g});
    let ortho3d_basic = json!({
        "e1": e, "e2": e, "e3": e, "nu12": nu, "nu23": nu, "nu13": nu,
        "g12": g, "g23": g, "g13": g
    });

    // 2D 创建期：e3/nu13/nu23 必须成组；g13/g23 必须成对。
    let mut ops = shell.clone();
    let mut o = ortho_basic.clone();
    o["e3"] = json!(e);
    ops.push(json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":0.0,"ortho":o}}));
    let err = extend_error(6, ops, "addShell4");
    assert_eq!(err["code"], "invalid_model", "{err}");

    let mut ops = shell.clone();
    let mut o = ortho_basic.clone();
    o["g13"] = json!(g);
    ops.push(json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":0.0,"ortho":o}}));
    let err = extend_error(6, ops, "addShell4");
    assert_eq!(err["code"], "invalid_model", "{err}");

    // 不支持横向剪切的类型收到 g13/g23 → 显式失败（不是静默忽略）。
    let mut ops = shell.clone();
    let mut o = ortho_basic.clone();
    o["g13"] = json!(g);
    o["g23"] = json!(g);
    ops.push(json!({"op":"addMembrane4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":0.0,"ortho":o}}));
    let err = extend_error(6, ops, "addMembrane4");
    assert_eq!(err["code"], "invalid_model", "{err}");

    // ortho 对象内未知字段（严格拒绝）。
    let mut ops = shell.clone();
    let mut o = ortho_basic.clone();
    o["foo"] = json!(1);
    ops.push(json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":0.0,"ortho":o}}));
    let err = extend_error(6, ops, "addShell4");
    assert_eq!(err["code"], "invalid_op_args", "{err}");

    // 2D setter：成组校验（e3 只给一个 / g13 只给一个）与未知字段。
    let base_shell = || {
        let mut ops = shell.clone();
        ops.push(json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":0.0}}));
        ops
    };
    for (extra, expected_code) in [
        (
            json!({"id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,"e3":e}),
            "invalid_model",
        ),
        (
            json!({"id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,"g13":g}),
            "invalid_model",
        ),
        (
            json!({"id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,"bogus":1}),
            "invalid_op_args",
        ),
    ] {
        let mut ops = base_shell();
        ops.push(json!({"op":"setElementOrthotropic2D","args":extra}));
        let err = extend_error(6, ops, "setElementOrthotropic2D");
        assert_eq!(err["code"], expected_code, "{err}");
    }
    // 2D setter 用在三维实体上 → 显式 NOT_IMPLEMENTED（映射为 invalid_model）。
    let mut ops = hex.clone();
    ops.push(hex8_basic());
    ops.push(json!({"op":"setElementOrthotropic2D","args":{"id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0}}));
    let err = extend_error(6, ops, "setElementOrthotropic2D");
    assert_eq!(err["code"], "invalid_model", "{err}");
    assert!(
        err["message"].as_str().unwrap().contains("not implemented"),
        "{err}"
    );

    // 3D setter：localAngles 长度 3、matAxes 长度 9。
    let base_hex = || {
        let mut ops = hex.clone();
        ops.push(hex8_basic());
        ops
    };
    for (extra, expected_code) in [
        (
            json!({"id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,"g12":g,"g23":g,"g13":g,"localAngles":[0.0,0.0]}),
            "invalid_model",
        ),
        (
            json!({"id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,"g12":g,"g23":g,"g13":g,"matAxes":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0]}),
            "invalid_model",
        ),
        (
            json!({"id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,"g12":g,"g23":g,"g13":g,"bogus":1}),
            "invalid_op_args",
        ),
    ] {
        let mut ops = base_hex();
        ops.push(json!({"op":"setElementOrthotropic3D","args":extra}));
        let err = extend_error(6, ops, "setElementOrthotropic3D");
        assert_eq!(err["code"], expected_code, "{err}");
    }
    // 3D setter 用在壳上 → invalid_model。
    let mut ops = base_shell();
    ops.push(json!({"op":"setElementOrthotropic3D","args":{"id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,"g12":g,"g23":g,"g13":g}}));
    let err = extend_error(6, ops, "setElementOrthotropic3D");
    assert_eq!(err["code"], "invalid_model", "{err}");

    // frame3d 专用 setter 用在壳上 → invalid_model。
    let mut ops = base_shell();
    ops.push(json!({"op":"setFrame3DOrthoShear","args":{"id":1,"gY":g,"gZ":g,"gTorsion":g}}));
    let err = extend_error(6, ops, "setFrame3DOrthoShear");
    assert_eq!(err["code"], "invalid_model", "{err}");

    let mut ops = base_shell();
    ops.push(json!({"op":"setElementShearModulus","args":{"id":1,"g":g}}));
    let err = extend_error(6, ops, "setElementShearModulus");
    assert_eq!(err["code"], "invalid_model", "{err}");

    // setter 未知字段。
    let base_frame = || {
        let mut ops = frame.clone();
        ops.push(frame3d_basic());
        ops
    };
    let mut ops = base_frame();
    ops.push(
        json!({"op":"setFrame3DOrthoShear","args":{"id":1,"gY":g,"gZ":g,"gTorsion":g,"bogus":1}}),
    );
    let err = extend_error(6, ops, "setFrame3DOrthoShear");
    assert_eq!(err["code"], "invalid_op_args", "{err}");

    // addTrussBimodular 校验：模量/面积非法显式失败。
    let truss_nodes = || {
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        ]
    };
    for args in [
        json!({"id":1,"n1":1,"n2":2,"eTension":0.0,"eCompression":200e9,"a":0.01}),
        json!({"id":1,"n1":1,"n2":2,"eTension":200e9,"eCompression":-1.0,"a":0.01}),
        json!({"id":1,"n1":1,"n2":2,"eTension":200e9,"eCompression":100e9,"a":0.0}),
    ] {
        let mut ops = truss_nodes();
        ops.push(json!({"op":"addTrussBimodular","args":args}));
        let err = extend_error(1, ops, "addTrussBimodular");
        assert_eq!(err["code"], "invalid_model", "{err}");
    }
    // hex8-j2 不支持 ortho 字段（未知字段显式拒绝）。
    let mut ops = hex;
    ops.push(json!({"op":"addHex8J2","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"fy":1e8,"ortho":ortho3d_basic}}));
    let err = extend_error(6, ops, "addHex8J2");
    assert_eq!(err["code"], "invalid_op_args", "{err}");
}

#[test]
fn truss_bimodular_uses_tension_and_compression_moduli() {
    let ops_with_load = |load: f64| {
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
            json!({"op":"addTrussBimodular","args":{"id":1,"n1":1,"n2":2,"eTension":200e9,"eCompression":100e9,"a":0.01}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
            json!({"op":"addLoad","args":{"node":2,"comp":0,"value":load}}),
        ]
    };
    let run = |load: f64| -> Vec<f64> {
        let (mut session, model_id, _) = build_model(1, None, "model", ops_with_load(load));
        let open = solve(
            &mut session,
            &model_id,
            "nonlinear",
            Some(json!({"loadSteps": 2, "maxIter": 30, "tol": 1e-8})),
        );
        assert_eq!(open["type"], "result.open", "{open}");
        assert_eq!(open["meta"]["elementTypes"], json!(["truss-bimodular"]));
        read_f64(&mut session, &open, "displacements")
    };
    // 受拉（ε>0）用 eTension=200e9：u = FL/(EA) = 2.5e-6。
    let tension = run(1000.0);
    let expected_tension = 1000.0 * 5.0 / (200e9 * 0.01);
    assert!(close(tension[1], expected_tension, 1e-9), "{tension:?}");
    // 受压（ε<0）用 eCompression=100e9：u = -5e-6。
    let compression = run(-1000.0);
    let expected_compression = -1000.0 * 5.0 / (100e9 * 0.01);
    assert!(
        close(compression[1], expected_compression, 1e-9),
        "{compression:?}"
    );
}

#[test]
fn catenary_cable_solves_and_queries_via_sidecar_v2() {
    let e: f64 = 2.0e11;
    let a: f64 = 1.0e-3;
    let q_load: f64 = 1_000.0;
    let l_s_total: f64 = 102.0;
    let h_true: f64 = 120_000.0;
    let v_true: f64 = 0.5 * q_load * l_s_total;
    let l_span = (2.0 * h_true / q_load) * (v_true / h_true).asinh() + h_true * l_s_total / (e * a);
    let sag_true = (h_true / q_load) * ((v_true / h_true).hypot(1.0) - 1.0)
        + q_load * l_s_total * l_s_total / (8.0 * e * a);

    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.5 * l_span,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":l_span,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1]}}),
        json!({"op":"addCatenaryCable","args":{"id":1,"n1":1,"n2":2,"e":e,"a":a,"unstressedLength":0.5 * l_s_total,"density":7850.0,"wx":0.0,"wy":-q_load,"wz":0.0}}),
        json!({"op":"addCatenaryCableFromStrain","args":{"id":2,"n1":2,"n2":3,"e":e,"a":a,"eps0":l_s_total / l_span - 1.0}}),
        json!({"op":"setCatenaryDistributedLoad","args":{"id":2,"wx":0.0,"wy":-q_load,"wz":0.0,"proportional":true}}),
    ];
    let (mut session, model_id, _) = build_model(2, Some(2), "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 10, "maxIter": 60, "tol": 1e-11})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    assert!(close(-disp[3], sag_true, 1e-9), "disp={disp:?}");

    let result_id = open["resultId"].as_str().unwrap();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q-cat","modelId":model_id,"fromResultId":result_id,"kind":"catenary"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["analysis"], "query.catenary");
    let ids = read_u32(&mut session, &q, "elementIds");
    assert_eq!(ids, vec![1, 2]);
    let min_tension = read_f64(&mut session, &q, "minTension");
    assert!(close(min_tension[0], h_true, 1e-9));
    assert!(close(min_tension[1], h_true, 1e-9));

    // catenary-shape：按请求顺序返回每个单元的采样点（扁平 xyz）。
    let (shape, _) = session.handle_line(
        &json!({
            "type":"query","id":"q-cat-shape","modelId":model_id,
            "fromResultId":result_id,"kind":"catenary-shape",
            "args":{"catenaryElementIds":[1,2],"pointsPerElement":5}
        })
        .to_string(),
    );
    assert_eq!(shape["type"], "result.open", "{shape}");
    assert_eq!(shape["analysis"], "query.catenary-shape");
    assert_eq!(read_u32(&mut session, &shape, "elementIds"), vec![1, 2]);
    assert_eq!(
        read_u32(&mut session, &shape, "pointOffsets"),
        vec![0, 5, 10]
    );
    assert_eq!(column_shape(&shape, "points"), Some(vec![10, 3]));
    assert_eq!(shape["meta"]["pointsPerElement"], json!(5));
    assert_eq!(shape["meta"]["pointCount"], json!(10));
    let points = read_f64(&mut session, &shape, "points");
    assert_eq!(points.len(), 30);
    assert!(points.iter().all(|v| v.is_finite()));
    // 单元 1 首点固定在节点 1；末点与节点 2 的变形位置一致。
    assert!(close(points[0], 0.0, 1e-12));
    assert!(close(points[1], 0.0, 1e-12));
    assert!(
        close(points[12], 0.5 * l_span + disp[2], 1e-9),
        "{points:?}"
    );
    assert!(close(points[13], disp[3], 1e-9), "{points:?}");
    // 采样点中段应低于首末点的弦线（真实垂度，不是直线）。
    let chord_mid = 0.5 * (points[1] + points[13]);
    assert!(
        points[7] < chord_mid,
        "point y={} chord={chord_mid}",
        points[7]
    );

    // 参数校验：缺 args、点太少、非正整数 id、未知字段、无参数查询带 args。
    for (args, expected_code) in [
        (None, "invalid_query"),
        (
            Some(json!({"catenaryElementIds":[1],"pointsPerElement":1})),
            "invalid_query",
        ),
        (
            Some(json!({"catenaryElementIds":[0],"pointsPerElement":5})),
            "invalid_query",
        ),
        (
            Some(json!({"catenaryElementIds":[1],"pointsPerElement":5,"bogus":1})),
            "invalid_query",
        ),
    ] {
        let mut req = json!({
            "type":"query","id":"bad","modelId":model_id,"fromResultId":result_id,
            "kind":"catenary-shape"
        });
        if let Some(a) = args {
            req["args"] = a;
        }
        let (bad, _) = session.handle_line(&req.to_string());
        assert_eq!(bad["type"], "error", "{bad}");
        assert_eq!(bad["code"], expected_code, "{bad}");
    }
    let (bad, _) = session.handle_line(
        &json!({
            "type":"query","modelId":model_id,"fromResultId":result_id,
            "kind":"catenary","args":{"catenaryElementIds":[1],"pointsPerElement":5}
        })
        .to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
    // 未知单元 id → 内核错误（不返回伪造的空结果）。
    let (bad, _) = session.handle_line(
        &json!({
            "type":"query","modelId":model_id,"fromResultId":result_id,
            "kind":"catenary-shape",
            "args":{"catenaryElementIds":[999],"pointsPerElement":5}
        })
        .to_string(),
    );
    assert_eq!(bad["type"], "error", "{bad}");
}

#[test]
fn arc_length_catenary_query_uses_final_lambda_and_staged_supports_advanced_ops() {
    // 1. 弧长法 + query("catenary") / query("catenary-shape") 必须按末步 λ（而非 λ=1）求端力与索形。
    let mut ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":10.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":20.0,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1]}}),
    ];
    let q = -400.0;
    for (id, n1, n2) in [(1u32, 1u32, 2u32), (2, 2, 3)] {
        ops.push(json!({"op":"addCatenaryCableFromStrain","args":{"id":id,"n1":n1,"n2":n2,"e":2.0e11,"a":1.0e-3,"eps0":-0.005}}));
        ops.push(json!({"op":"setCatenaryDistributedLoad","args":{"id":id,"wx":0.0,"wy":q,"wz":0.0,"proportional":true}}));
    }
    let (mut session, model_id, _) = build_model(2, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "arc-length",
        Some(json!({"maxSteps":2,"maxIter":40,"tol":1e-9,"psi":0.1})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let lams = read_f64(&mut session, &open, "loadFactors");
    let final_lam = *lams.last().unwrap();
    assert!(
        (final_lam - 1.0).abs() > 1e-2,
        "arc-length final λ should differ from 1.0 for this test, got {final_lam}"
    );

    let (cat_q, _) = session.handle_line(
        &json!({"type":"query","id":"qc","modelId":model_id,"fromResultId":open["resultId"],"kind":"catenary"}).to_string(),
    );
    assert_eq!(cat_q["type"], "result.open", "{cat_q}");
    let f1 = read_f64(&mut session, &cat_q, "endForce1");
    let f2 = read_f64(&mut session, &cat_q, "endForce2");
    // 平衡核对：单索两端的 Y 方向内力之和 = -(λ * q * L_s)，不能等于 λ=1 的值。
    let l_s = 10.0 * (1.0 - 0.005);
    let expected_fy_sum = -final_lam * q * l_s;
    let actual_fy_sum = f1[1] + f2[1];
    assert!(
        close(actual_fy_sum, expected_fy_sum, 1e-6),
        "arc-length catenary query ΣFy={actual_fy_sum} vs expected at final λ={expected_fy_sum}"
    );

    let (shape_q, _) = session.handle_line(
        &json!({
            "type":"query","id":"qs","modelId":model_id,"fromResultId":open["resultId"],
            "kind":"catenary-shape","args":{"catenaryElementIds":[1],"pointsPerElement":5}
        })
        .to_string(),
    );
    assert_eq!(shape_q["type"], "result.open", "{shape_q}");

    // 2. staged addShell3 支持省略 density，以及 staged catenary/shell 高级荷载 op。
    let staged_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":10.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":0.0,"y":2.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addCatenaryCable","args":{"id":1,"n1":1,"n2":3,"e":2.0e11,"a":1.0e-3,"unstressedLength":1.99}}),
        json!({"op":"addCatenaryLineLoad","args":{"id":1,"local":false,"s0x":0.0,"s0y":0.0,"s0z":-100.0,"s1x":0.0,"s1y":0.0,"s1z":-200.0,"proportional":true}}),
        json!({"op":"addCatenaryPointLoad","args":{"id":1,"atFraction":0.5,"local":false,"fx":0.0,"fy":0.0,"fz":-500.0,"proportional":true}}),
        json!({"op":"setCatenaryTemperature","args":{"id":1,"deltaT":-20.0,"alpha":1.2e-5}}),
        json!({"op":"setCatenaryInitialStrainLoad","args":{"id":1,"eps":-1.0e-4}}),
        json!({"op":"addShell3","args":{"id":2,"nodes":[1,2,3],"e":30e9,"nu":0.2,"thickness":0.2}}),
        json!({"op":"setShellTemperature","args":{"id":2,"dtUniform":10.0,"dtGradient":0.0,"alpha":1.0e-5}}),
        json!({"op":"setElementInitialStrain2D","args":{"id":2,"ex":-1.0e-4,"ey":0.0,"gxy":0.0}}),
        json!({"op":"setElementOrthotropic2D","args":{"id":2,"e1":30e9,"e2":20e9,"nu12":0.2,"g12":10e9,"matAngleRad":0.0}}),
    ];
    let (mut session2, staged_id, commit2) = build_model(6, None, "staged", staged_ops);
    assert_eq!(commit2["counts"]["elements"], 2);
    let staged_res = solve(
        &mut session2,
        &staged_id,
        "staged-nonlinear",
        Some(json!({"substeps":2,"maxIter":40,"tolerance":1e-8})),
    );
    assert_eq!(staged_res["type"], "result.open", "{staged_res}");
    assert_eq!(staged_res["meta"]["converged"], json!(true));
}

/// `setFrameLoad` 的 `"x"` 分量（局部轴向）：单杆悬臂、左端固定，
/// 线性轴向分布荷载 `q1=0 → q2=300 N/m`，右端位移应与
/// `u(L) = L²(q1 + 2q2)/(6EA)` 一致。
#[test]
fn set_frame_load_axial_component_is_applied() {
    let l = 4.0f64;
    let (e, a) = (210e9f64, 0.01f64);
    let (q1, q2) = (0.0f64, 300.0f64);
    let frame = json!({
        "id": 1,
        "n1": 1,
        "n2": 2,
        "e": e,
        "a": a,
        "iy": 1e-4,
        "iz": 2e-4,
        "j": 1e-4,
        "nu": 0.3,
    });
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":l,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":frame}),
        json!({"op":"setFrameLoad","args":{"id":1,"comp":"x","q1":q1,"q2":q2}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let disp = read_f64(&mut session, &open, "displacements");
    let expected = l * l * (q1 + 2.0 * q2) / (6.0 * e * a);
    let actual = disp[6];
    assert!(
        (actual - expected).abs() <= 1e-10 * expected.abs(),
        "axial distributed load: actual={actual}, expected={expected}"
    );
}

// ===========================================================================
// 线性静力批量复用（reuseFactor + model.update）T5
// ===========================================================================

fn f64_bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// 线性结果的全部数值列逐位对拍（列名与 `FemrsStaticResult` 字段同名）。
fn assert_same_linear_columns(session: &mut Session, a: &Value, b: &Value, ctx: &str) {
    for name in [
        "displacements",
        "reactions",
        "springForces",
        "mpcForces",
        "mass",
        "elementForces",
        "elementEndDisplacements",
        "autoLocalAxes",
    ] {
        let va = read_f64(session, a, name);
        let vb = read_f64(session, b, name);
        assert_eq!(f64_bits(&va), f64_bits(&vb), "{ctx}: column {name}");
    }
    for name in [
        "elementForceOffsets",
        "elementEndDisplacementOffsets",
        "elementIds",
        "autoConstrained",
        "autoLocalAxisNodes",
    ] {
        assert_eq!(
            read_u32(session, a, name),
            read_u32(session, b, name),
            "{ctx}: column {name}"
        );
    }
    for key in ["ndf", "nDofs", "nSystemDofs"] {
        assert_eq!(a["meta"][key], b["meta"][key], "{ctx}: meta {key}");
    }
}

fn update_model(session: &mut Session, model_id: &str, ops: Vec<Value>) -> Value {
    let (resp, _) = session.handle_line(
        &json!({"type":"model.update","id":"u","modelId":model_id,"ops":ops}).to_string(),
    );
    resp
}

/// 当前模型是否还有已准备的批量分解（仅 model 程序）。
fn prepared_static_present(session: &Session, model_id: &str) -> bool {
    match &session.models.get(model_id).expect("model exists").state {
        ProgramState::Model(m) => m.prepared_static.is_some(),
        _ => panic!("test model should be a model program"),
    }
}

#[test]
fn linear_reuse_factor_matches_legacy_across_load_updates() {
    let (mut session, model_id) = cantilever_model();

    // 旧路径与 prepared 路径：首次 reuseFactor 触发准备并求解。
    let legacy_a = solve(&mut session, &model_id, "linear", None);
    assert_eq!(legacy_a["type"], "result.open", "{legacy_a}");
    let prepared_a = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_a["type"], "result.open", "{prepared_a}");
    assert_same_linear_columns(&mut session, &legacy_a, &prepared_a, "工况 A");

    // 逐工况清荷载 / 改节点荷载 / 改框架分布荷载；分解必须保留。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-2500.0}}),
            json!({"op":"setFrameLoad","args":{"id":1,"comp":"y","q1":-100.0,"q2":-200.0}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert_eq!(updated["applied"], 3);
    assert!(
        prepared_static_present(&session, &model_id),
        "只改节点/框架荷载后已准备因子应保留"
    );

    let legacy_b = solve(&mut session, &model_id, "linear", None);
    let prepared_b = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_b["type"], "result.open", "{prepared_b}");
    assert_same_linear_columns(&mut session, &legacy_b, &prepared_b, "工况 B");

    let disp_a = read_f64(&mut session, &prepared_a, "displacements");
    let disp_b = read_f64(&mut session, &prepared_b, "displacements");
    assert_ne!(
        f64_bits(&disp_a),
        f64_bits(&disp_b),
        "不同荷载工况的位移不应相同"
    );

    // setLoad 覆盖 + clearElementLoad 后继续复用。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"setLoad","args":{"node":2,"comp":1,"value":-750.0}}),
            json!({"op":"setLoad","args":{"node":2,"comp":2,"value":0.0}}),
            json!({"op":"clearElementLoad","args":{"id":1}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert_eq!(updated["applied"], 3);

    let legacy_c = solve(&mut session, &model_id, "linear", None);
    let prepared_c = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_c["type"], "result.open", "{prepared_c}");
    assert_same_linear_columns(&mut session, &legacy_c, &prepared_c, "工况 C");

    // 非 Cable 单元的初应变只是荷载：不改变刚度签名，因子必须保留。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"setElementInitialStrain","args":{"id":1,"eps0":0.0}})],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert!(
        prepared_static_present(&session, &model_id),
        "框架初应变（荷载）不应丢弃因子"
    );
    let legacy_d = solve(&mut session, &model_id, "linear", None);
    let prepared_d = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_d["type"], "result.open", "{prepared_d}");
    assert_same_linear_columns(&mut session, &legacy_d, &prepared_d, "工况 D 初应变");
}

#[test]
fn linear_reuse_factor_gravity_and_shell_pressure_cases() {
    let mut ops = shell4_nodes();
    ops.push(json!({"op":"addShell4","args":{
        "id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,
        "thickness":0.2,"density":2500.0,"pressure":0.0
    }}));
    ops.extend([
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2,3,4,5]}}),
    ]);
    let (mut session, model_id, _) = build_model(6, None, "model", ops);

    // 工况 1：仅自重。
    let legacy_g = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.81})),
    );
    assert_eq!(legacy_g["type"], "result.open", "{legacy_g}");
    let prepared_g = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.81, "reuseFactor": true})),
    );
    assert_eq!(prepared_g["type"], "result.open", "{prepared_g}");
    assert_same_linear_columns(&mut session, &legacy_g, &prepared_g, "自重工况");

    // 工况 2：自重 + 壳压。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"setElementPressure","args":{"id":1,"pressure":-1000.0}})],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    let legacy_gp = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.81})),
    );
    let prepared_gp = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"gravity": 9.81, "reuseFactor": true})),
    );
    assert_eq!(prepared_gp["type"], "result.open", "{prepared_gp}");
    assert_same_linear_columns(&mut session, &legacy_gp, &prepared_gp, "自重+壳压工况");
    assert_ne!(
        f64_bits(&read_f64(&mut session, &prepared_g, "reactions")),
        f64_bits(&read_f64(&mut session, &prepared_gp, "reactions")),
        "壳压应改变反力"
    );

    // 工况 3：clearLoads 后改成节点荷载（无自重）。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"addLoad","args":{"node":2,"comp":2,"value":-500.0}}),
            json!({"op":"addLoad","args":{"node":3,"comp":2,"value":-500.0}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    let legacy_c = solve(&mut session, &model_id, "linear", None);
    let prepared_c = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_c["type"], "result.open", "{prepared_c}");
    assert_same_linear_columns(&mut session, &legacy_c, &prepared_c, "节点荷载工况");
    assert_ne!(
        f64_bits(&read_f64(&mut session, &prepared_c, "displacements")),
        f64_bits(&read_f64(&mut session, &prepared_g, "displacements")),
        "节点荷载工况与自重工况结果应不同"
    );

    // 工况 4：clearLoads 后只留新壳压；clearElementLoad 单单元清荷载。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"setElementPressure","args":{"id":1,"pressure":-2500.0}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    let legacy_d = solve(&mut session, &model_id, "linear", None);
    let prepared_d = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_d["type"], "result.open", "{prepared_d}");
    assert_same_linear_columns(&mut session, &legacy_d, &prepared_d, "新壳压工况");

    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearElementLoad","args":{"id":1}}),
            json!({"op":"setLoad","args":{"node":2,"comp":2,"value":-250.0}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    let legacy_e = solve(&mut session, &model_id, "linear", None);
    let prepared_e = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_e["type"], "result.open", "{prepared_e}");
    assert_same_linear_columns(&mut session, &legacy_e, &prepared_e, "清单元荷载后");
}

#[test]
fn linear_reuse_factor_rejects_structure_updates_and_stale_structure() {
    let (mut session, model_id) = cantilever_model();
    let prepared = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared["type"], "result.open", "{prepared}");

    // 结构 op 必须在施加前拒绝（带 op/opIndex），不得改模型或丢弃已准备因子。
    let rejected = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"fixNode","args":{"node":2,"comps":[1]}}),
        ],
    );
    assert_eq!(rejected["type"], "error", "{rejected}");
    assert_eq!(rejected["code"], "unsupported_feature", "{rejected}");
    assert_eq!(rejected["op"], "fixNode", "{rejected}");
    assert_eq!(rejected["opIndex"], 1, "{rejected}");
    assert_eq!(rejected["applied"], 0, "{rejected}");

    // 拒绝是"整体不施加"：前序 clearLoads 也不应生效（模型仍未变）。
    let prepared_again = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared_again["type"], "result.open", "{prepared_again}");
    assert_same_linear_columns(
        &mut session,
        &prepared,
        &prepared_again,
        "结构 op 被拒绝后因子仍有效",
    );

    // 允许的荷载 op 失败（框架没有壳压）：非致命，模型与因子仍可用。
    let failed = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"setElementPressure","args":{"id":1,"pressure":100.0}})],
    );
    assert_eq!(failed["type"], "error", "{failed}");
    assert_eq!(failed["code"], "unsupported_feature", "{failed}");
    assert_eq!(failed["op"], "setElementPressure", "{failed}");
    assert_eq!(failed["opIndex"], 0, "{failed}");
    assert_eq!(failed["applied"], 0, "{failed}");

    // 若结构在协议之外被改动（例如内核签名变化），下次复用必须报 invalid_model，
    // 不能静默用旧 K。
    if let Some(entry) = session.models.get_mut(&model_id) {
        match &mut entry.state {
            ProgramState::Model(m) => {
                m.model
                    .set_constraint(2, 1, 0.0)
                    .expect("模型内核上新增支座");
            }
            _ => panic!("测试模型应为 model program"),
        }
    }
    let stale = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(stale["type"], "error", "{stale}");
    assert_eq!(stale["code"], "invalid_model", "{stale}");
    assert!(
        stale["message"]
            .as_str()
            .unwrap()
            .contains("[INVALID_MODEL]"),
        "{stale}"
    );
    // 旧路径（每次重新装配/分解）仍可用。
    let legacy_after = solve(&mut session, &model_id, "linear", None);
    assert_eq!(legacy_after["type"], "result.open", "{legacy_after}");
    // 复用路径在失配后已丢弃缓存；下一次 reuseFactor 自动重新准备并成功。
    assert!(
        !prepared_static_present(&session, &model_id),
        "结构失配的 solve 失败后应丢弃旧因子"
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    assert_same_linear_columns(&mut session, &legacy_after, &recovered, "失配后重新准备");
}

#[test]
fn linear_reuse_factor_rejects_mpc_and_catenary_but_legacy_still_works() {
    // MPC 模型：从自由度 3x 跟随 2x；旧线性路径支持 MPC。
    let mpc_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addMPC","args":{"slave_node":3,"slave_comp":0,"master_nodes":[2],"master_comps":[0],"coefs":[1.0],"rhs":0.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", mpc_ops);
    let legacy = solve(&mut session, &model_id, "linear", None);
    assert_eq!(legacy["type"], "result.open", "{legacy}");
    let reused = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(reused["type"], "error", "{reused}");
    assert_eq!(reused["code"], "unsupported_feature", "{reused}");
    assert!(
        reused["message"].as_str().unwrap().contains("MPC"),
        "{reused}"
    );

    // 悬链线索模型：批量同样不支持。
    let cat_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":10.0,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1]}}),
        json!({"op":"addCatenaryCable","args":{"id":1,"n1":1,"n2":2,"e":2.0e11,"a":1.0e-3,"unstressedLength":10.0}}),
    ];
    let (mut session, model_id, _) = build_model(2, Some(2), "model", cat_ops);
    let reused = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(reused["type"], "error", "{reused}");
    assert_eq!(reused["code"], "unsupported_feature", "{reused}");
    assert!(
        reused["message"].as_str().unwrap().contains("悬链线"),
        "{reused}"
    );
}

#[test]
fn linear_reuse_factor_rejects_incompatible_solver_options() {
    let (mut session, model_id) = cantilever_model();
    for solver in ["ldlt", "amg-pcg", "iterative"] {
        let resp = solve(
            &mut session,
            &model_id,
            "linear",
            Some(json!({"reuseFactor": true, "solver": solver})),
        );
        assert_eq!(resp["type"], "error", "{resp}");
        assert_eq!(resp["code"], "invalid_options", "{resp}");
        assert!(
            resp["message"].as_str().unwrap().contains("reuseFactor"),
            "{resp}"
        );
    }
    // 非 bool / 未知选项仍走既有严格选项校验。
    for options in [
        json!({"reuseFactor": "yes"}),
        json!({"reuseFactor": true, "bogus": 1}),
    ] {
        let resp = solve(&mut session, &model_id, "linear", Some(options));
        assert_eq!(resp["type"], "error", "{resp}");
        assert_eq!(resp["code"], "invalid_options", "{resp}");
    }
    // reuseFactor:false 与旧路径完全兼容。
    let legacy = solve(&mut session, &model_id, "linear", None);
    let explicit_false = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": false})),
    );
    assert_eq!(explicit_false["type"], "result.open", "{explicit_false}");
    assert_same_linear_columns(
        &mut session,
        &legacy,
        &explicit_false,
        "reuseFactor=false 与旧路径",
    );
}

#[test]
fn model_update_load_ops_validate_arguments_and_error_codes() {
    let (mut session, model_id) = cantilever_model();
    let prepared = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared["type"], "result.open", "{prepared}");

    // 未知 op / 结构 op 都带 opIndex；结构 op 是 unsupported_feature。
    let resp = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"teleportNode","args":{}})],
    );
    assert_eq!(resp["code"], "unsupported_feature", "{resp}");
    assert_eq!(resp["opIndex"], 0, "{resp}");

    // clearLoads 不接受未知参数。
    let resp = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"clearLoads","args":{"bogus":1}})],
    );
    assert_eq!(resp["code"], "invalid_op_args", "{resp}");
    assert_eq!(resp["op"], "clearLoads", "{resp}");
    assert_eq!(resp["opIndex"], 0, "{resp}");

    // 参数类型错误 / 未知单元。
    let resp = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"setElementPressure","args":{"id":1,"pressure":"NaN"}})],
    );
    assert_eq!(resp["code"], "invalid_op_args", "{resp}");
    let resp = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"clearElementLoad","args":{"id":999}})],
    );
    assert_eq!(resp["code"], "invalid_model", "{resp}");
    assert_eq!(resp["op"], "clearElementLoad", "{resp}");

    // 失败不使模型作废：因子仍可复用。
    let again = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(again["type"], "result.open", "{again}");
    assert_same_linear_columns(&mut session, &prepared, &again, "op 失败后复用");

    // model.update 只允许已提交模型。
    let (mut s2, mid2, _) = {
        let mut s = Session::new();
        s.handle_line(&hello().to_string());
        let (resp, _) = s.handle_line(&json!({"type":"model.begin","ndf":1}).to_string());
        let mid = resp["modelId"].as_str().unwrap().to_string();
        (s, mid, resp)
    };
    let resp = update_model(
        &mut s2,
        &mid2,
        vec![json!({"op":"addLoad","args":{"node":1,"comp":0,"value":1.0}})],
    );
    assert_eq!(resp["code"], "model_not_committed", "{resp}");
}

#[test]
fn capabilities_advertise_linear_reuse_and_load_update() {
    let (resps, _) = drive(&[hello()]);
    let features = resps[0]["capabilities"]["features"].as_array().unwrap();
    for tag in ["linear.reuse-factor", "model.load-update"] {
        assert!(
            features.iter().any(|f| f == tag),
            "capabilities.features 缺少 {tag}: {features:?}"
        );
    }
}

#[test]
fn linear_reuse_factor_recovers_after_cable_eps0_changes() {
    // 2D Cable：eps0 参与刚度签名。clearLoads / clearElementLoad /
    // setElementInitialStrain 是合法荷载 op，但都会改 Cable.eps0；缓存必须在
    // update 后被检测并丢弃，下一次 reuseFactor 重新准备，不能永久 invalid_model。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":2.0,"y":0.0,"z":0.0}}),
        json!({"op":"addCable","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01,"eps0":-0.001,"density":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[1]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(2, Some(2), "model", ops);

    let first = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(first["type"], "result.open", "{first}");
    assert!(prepared_static_present(&session, &model_id));

    // 1) clearLoads 把 Cable.eps0 清零（同时清节点荷载），再恢复节点荷载。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
        ],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert!(
        !prepared_static_present(&session, &model_id),
        "Cable.eps0 被 clearLoads 修改后旧因子必须被丢弃"
    );
    let legacy_clear = solve(&mut session, &model_id, "linear", None);
    let reused_clear = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(legacy_clear["type"], "result.open", "{legacy_clear}");
    assert_eq!(reused_clear["type"], "result.open", "{reused_clear}");
    assert_same_linear_columns(&mut session, &legacy_clear, &reused_clear, "clearLoads 后");
    assert!(prepared_static_present(&session, &model_id));

    // 2) setElementInitialStrain 把 eps0 改回 -0.001。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"setElementInitialStrain","args":{"id":1,"eps0":-0.001}})],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert!(
        !prepared_static_present(&session, &model_id),
        "Cable.eps0 被 setElementInitialStrain 修改后旧因子必须被丢弃"
    );
    let legacy_strain = solve(&mut session, &model_id, "linear", None);
    let reused_strain = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(legacy_strain["type"], "result.open", "{legacy_strain}");
    assert_eq!(reused_strain["type"], "result.open", "{reused_strain}");
    assert_same_linear_columns(
        &mut session,
        &legacy_strain,
        &reused_strain,
        "setElementInitialStrain 后",
    );

    // 3) clearElementLoad 再次清 Cable.eps0。
    let updated = update_model(
        &mut session,
        &model_id,
        vec![json!({"op":"clearElementLoad","args":{"id":1}})],
    );
    assert_eq!(updated["type"], "model.updated", "{updated}");
    assert!(
        !prepared_static_present(&session, &model_id),
        "Cable.eps0 被 clearElementLoad 修改后旧因子必须被丢弃"
    );
    let legacy_element = solve(&mut session, &model_id, "linear", None);
    let reused_element = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(legacy_element["type"], "result.open", "{legacy_element}");
    assert_eq!(reused_element["type"], "result.open", "{reused_element}");
    assert_same_linear_columns(
        &mut session,
        &legacy_element,
        &reused_element,
        "clearElementLoad 后",
    );
}

#[test]
fn model_update_rejects_per_case_prescribed_displacement_and_staged_program() {
    // sidecar Phase 1 不支持在 model.update 里改约束（setConstraint/prescribeNode）。
    let (mut session, model_id) = cantilever_model();
    let prepared = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared["type"], "result.open", "{prepared}");
    for op in ["setConstraint", "prescribeNode"] {
        let rejected = update_model(
            &mut session,
            &model_id,
            vec![json!({"op":op,"args":{"node":2,"comp":1,"value":0.01}})],
        );
        assert_eq!(rejected["type"], "error", "{rejected}");
        assert_eq!(rejected["code"], "unsupported_feature", "{rejected}");
        assert_eq!(rejected["op"], op, "{rejected}");
        assert_eq!(rejected["opIndex"], 0, "{rejected}");
        assert_eq!(rejected["applied"], 0, "{rejected}");
    }
    // 结构没变、缓存仍在，下一次复用照常成功。
    let again = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(again["type"], "result.open", "{again}");
    assert_same_linear_columns(&mut session, &prepared, &again, "拒绝约束 op 后");
    assert!(prepared_static_present(&session, &model_id));

    // staged 程序不能走 model.update。
    let staged_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
    ];
    let (mut s2, mid2, _) = build_model(6, None, "staged", staged_ops);
    let resp = update_model(
        &mut s2,
        &mid2,
        vec![json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}})],
    );
    assert_eq!(resp["type"], "error", "{resp}");
    assert_eq!(resp["code"], "unsupported_feature", "{resp}");
    assert!(
        resp["message"]
            .as_str()
            .unwrap()
            .contains("program 'model'"),
        "{resp}"
    );
}

#[test]
fn model_update_partial_failure_reports_applied_and_keeps_model_usable() {
    let (mut session, model_id) = cantilever_model();
    let prepared = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared["type"], "result.open", "{prepared}");

    // 第 0 个成功（清节点荷载），第 1 个成功（清单元荷载），第 2 个运行期失败
    // （框架没有壳压）。错误帧必须回带 applied=2，且前两个 op 不回滚。
    let failed = update_model(
        &mut session,
        &model_id,
        vec![
            json!({"op":"clearLoads","args":{}}),
            json!({"op":"clearElementLoad","args":{"id":1}}),
            json!({"op":"setElementPressure","args":{"id":1,"pressure":100.0}}),
        ],
    );
    assert_eq!(failed["type"], "error", "{failed}");
    assert_eq!(failed["code"], "unsupported_feature", "{failed}");
    assert_eq!(failed["op"], "setElementPressure", "{failed}");
    assert_eq!(failed["opIndex"], 2, "{failed}");
    assert_eq!(failed["applied"], 2, "{failed}");

    // 模型未作废；前序 clearLoads 已生效（节点荷载被清），旧路径与复用路径一致。
    let legacy = solve(&mut session, &model_id, "linear", None);
    let reused = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(legacy["type"], "result.open", "{legacy}");
    assert_eq!(reused["type"], "result.open", "{reused}");
    assert_same_linear_columns(&mut session, &legacy, &reused, "部分失败后");
    let disp = read_f64(&mut session, &legacy, "displacements");
    assert!(
        disp.iter().all(|v| *v == 0.0),
        "clearLoads 应已清掉节点荷载（无其它荷载）：{disp:?}"
    );
}

#[test]
fn analysis_invalid_errors_keep_solve_failed_except_batch_structure() {
    // 审计回归：非批量分析里的 FemError::Invalid 必须保持旧协议的 solve_failed，
    // 不能因为批量路径需要 invalid_model 就被全局改码。
    let assert_solve_failed = |resp: &Value, what: &str| {
        assert_eq!(resp["type"], "error", "{what}: {resp}");
        assert_eq!(resp["code"], "solve_failed", "{what}: {resp}");
        assert!(
            resp["message"]
                .as_str()
                .unwrap()
                .contains("[INVALID_MODEL]"),
            "{what}: 应保留内核 INVALID_MODEL 文案：{resp}"
        );
    };

    // 1) 旧 linear solve：纯板面内自由度（无膜刚度）上加载 → 装配期 INVALID_MODEL。
    let mut ops = shell4_nodes();
    ops.push(json!({"op":"addPlate4","args":{
        "id":1,"nodes":[1,2,3,4],"e":30e9,"nu":0.2,
        "thickness":0.2,"density":0.0
    }}));
    ops.push(json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}));
    ops.push(json!({"op":"addLoad","args":{"node":2,"comp":0,"value":100.0}}));
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let direct = solve(&mut session, &model_id, "linear", None);
    assert_solve_failed(&direct, "旧 linear direct");
    let iterative = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"solver": "amg-pcg"})),
    );
    assert_solve_failed(&iterative, "linear 迭代求解选项");

    // 2) 非线性不收敛（共旋梁，单步 + maxIter=1 + 极大荷载）。
    let nl_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-5.0e6}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", nl_ops);
    let nonlinear = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 1, "maxIter": 1, "tol": 1e-12})),
    );
    assert_solve_failed(&nonlinear, "nonlinear 不收敛");

    // 3) 弧长法拒绝非零指定位移。
    let arc_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"setConstraint","args":{"node":2,"comp":1,"value":0.01}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", arc_ops);
    let arc = solve(
        &mut session,
        &model_id,
        "arc-length",
        Some(json!({"maxSteps": 3, "maxIter": 30, "tol": 1e-8})),
    );
    assert_solve_failed(&arc, "arc-length 非零指定位移");

    // 4) 屈曲：纯拉力柱没有正特征值（请求 1 阶）。
    let buck_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":3.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":2,"value":2.0e5}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", buck_ops);
    let buck = solve(
        &mut session,
        &model_id,
        "buckling",
        Some(json!({"numModes": 1})),
    );
    assert_solve_failed(&buck, "buckling 正特征值不足");

    // 5) 批量复用路径的结构失配仍必须是 invalid_model（与上面旧分析区分开）。
    let (mut session, model_id) = cantilever_model();
    let prepared = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(prepared["type"], "result.open", "{prepared}");
    mpc_insert_after_commit_for_test(&mut session, &model_id);
    let stale = solve(
        &mut session,
        &model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(stale["type"], "error", "{stale}");
    assert_eq!(stale["code"], "invalid_model", "{stale}");
    assert!(
        stale["message"]
            .as_str()
            .unwrap()
            .contains("[INVALID_MODEL]"),
        "{stale}"
    );
}

/// 测试辅助：在 commit 后直接改内核模型（模拟协议外结构变化），使批量因子失配。
fn mpc_insert_after_commit_for_test(session: &mut Session, model_id: &str) {
    if let Some(entry) = session.models.get_mut(model_id) {
        match &mut entry.state {
            ProgramState::Model(m) => {
                m.model
                    .set_constraint(2, 1, 0.0)
                    .expect("测试模型内核上新增支座");
            }
            _ => panic!("测试模型应为 model program"),
        }
    }
}

#[test]
fn sidecar_v2_rejects_invalid_modal_options_and_stale_query_after_model_update() {
    // 1) A-07 / A-09：能力位包含 modal.mode-forces.max-scalars，且非法模态选项返 invalid_options。
    let caps = capabilities();
    let features = caps["features"].as_array().unwrap();
    assert!(features
        .iter()
        .any(|f| f.as_str() == Some("modal.mode-forces.max-scalars")));

    let (mut session, model_id) = cantilever_model();
    for bad_opts in [
        json!({"numModes": 0}),
        json!({"maxIter": 0}),
        json!({"tol": 0.0}),
        json!({"tol": -1e-6}),
    ] {
        let resp = solve(&mut session, &model_id, "modal", Some(bad_opts.clone()));
        assert_eq!(resp["type"], "error", "opts={bad_opts} resp={resp}");
        assert_eq!(
            resp["code"], "invalid_options",
            "opts={bad_opts} resp={resp}"
        );
    }

    // 2) A-08：model.update 修改荷载后，旧 resultId 不可再用于派生 query（防混算新温度/新荷载）。
    let hex_ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":1.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":5,"x":0.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":6,"x":1.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":7,"x":1.0,"y":1.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":8,"x":0.0,"y":1.0,"z":1.0}}),
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,2]}}),
        json!({"op":"fixNode","args":{"node":5,"comps":[0,1]}}),
        json!({"op":"setSolidTemperature","args":{"id":1,"dtUniform":100.0,"alpha":1e-5}}),
    ];
    let (mut session, solid_model_id, _) = build_model(3, None, "model", hex_ops);
    let res1 = solve(
        &mut session,
        &solid_model_id,
        "linear",
        Some(json!({"reuseFactor": true})),
    );
    assert_eq!(res1["type"], "result.open", "{res1}");
    let res1_id = res1["resultId"].as_str().unwrap().to_string();

    // 切换荷载前查询正常
    let (q_ok, _) = session.handle_line(
        &json!({"type":"query","modelId":solid_model_id,"fromResultId":res1_id,"kind":"solid-stresses"})
            .to_string(),
    );
    assert_eq!(q_ok["type"], "result.open", "{q_ok}");

    // 执行 model.update 清荷载后，对旧 res1_id 执行派生 query 必须被拒绝
    let (upd, _) = session.handle_line(
        &json!({"type":"model.update","modelId":solid_model_id,"ops":[{"op":"clearLoads","args":{}}]})
            .to_string(),
    );
    assert_eq!(upd["type"], "model.updated", "{upd}");

    let (q_stale, _) = session.handle_line(
        &json!({"type":"query","modelId":solid_model_id,"fromResultId":res1_id,"kind":"solid-stresses"})
            .to_string(),
    );
    assert_eq!(q_stale["type"], "error", "{q_stale}");
    assert_eq!(q_stale["code"], "invalid_query", "{q_stale}");

    // 现有结果列（result.read）仍可正常读取
    let (rd, _) = session.handle_line(
        &json!({"type":"result.read","resultId":res1_id,"column":"displacements","offset":0,"count":3})
            .to_string(),
    );
    assert_eq!(rd["type"], "result.data", "{rd}");
}

// ===========================================================================
// 线性静力矩阵 RHS 批量（solve.batch）
// ===========================================================================

#[test]
fn solve_batch_returns_per_case_results_matching_single_solve() {
    let (mut session, model_id) = cantilever_model();
    let cases = vec![
        (
            "A",
            vec![
                json!({"op":"clearLoads","args":{}}),
                json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-2500.0}}),
            ],
            0.0_f64,
        ),
        (
            "B",
            vec![
                json!({"op":"clearLoads","args":{}}),
                json!({"op":"setFrameLoad","args":{"id":1,"comp":"y","q1":-100.0,"q2":-200.0}}),
                json!({"op":"addLoad","args":{"node":2,"comp":2,"value":500.0}}),
            ],
            9.81_f64,
        ),
    ];

    // 旧路径：逐工况 model.update + 单工况 solve，作为逐位基准。
    let mut expected = Vec::new();
    for (case_id, ops, gravity) in &cases {
        let updated = update_model(&mut session, &model_id, ops.clone());
        assert_eq!(updated["type"], "model.updated", "{updated}");
        let opts = if *gravity == 0.0 {
            None
        } else {
            Some(json!({"gravity": gravity}))
        };
        let open = solve(&mut session, &model_id, "linear", opts);
        assert_eq!(open["type"], "result.open", "{open}");
        expected.push((*case_id, open));
    }

    let batch_cases: Vec<Value> = cases
        .iter()
        .map(|(case_id, ops, gravity)| {
            json!({
                "caseId": case_id,
                "gravity": gravity,
                "ops": ops,
            })
        })
        .collect();
    let (batch, _) = session.handle_line(
        &json!({
            "type": "solve.batch",
            "id": "batch",
            "modelId": model_id,
            "analysis": "linear",
            "cases": batch_cases,
        })
        .to_string(),
    );
    assert_eq!(batch["type"], "results.open", "{batch}");
    let frames = batch["results"].as_array().expect("results array");
    assert_eq!(frames.len(), expected.len());
    for ((case_id, expected_open), actual) in expected.iter().zip(frames) {
        assert_eq!(actual["caseId"], *case_id, "{actual}");
        assert_eq!(actual["analysis"], "linear", "{actual}");
        assert_same_linear_columns(&mut session, actual, expected_open, case_id);
    }
}

#[test]
fn solve_batch_rejects_structural_op_and_duplicate_case_id() {
    let (mut session, model_id) = cantilever_model();

    for (id, case_id, ops, expect_code) in [
        (
            "bad-op",
            "A",
            vec![json!({"op":"addNode","args":{"id":99,"x":0.0,"y":0.0,"z":0.0}})],
            "unsupported_feature",
        ),
        ("dup-id", "A", vec![], "invalid_options"),
    ] {
        let cases = if id == "dup-id" {
            vec![
                json!({"caseId": case_id, "ops": ops}),
                json!({"caseId": "A", "ops": []}),
            ]
        } else {
            vec![json!({"caseId": case_id, "ops": ops})]
        };
        let (resp, _) = session.handle_line(
            &json!({
                "type": "solve.batch",
                "id": id,
                "modelId": model_id,
                "analysis": "linear",
                "cases": cases,
            })
            .to_string(),
        );
        assert_eq!(resp["type"], "error", "{resp}");
        assert_eq!(resp["code"], expect_code, "{resp}");
    }
}

/// 从 `stepState*` 列里切出某一帧的独立状态 DTO，供 `step-recovery` 使用。
fn state_frame(
    frame_offsets: &[u32],
    ids: &[u32],
    value_offsets: &[u32],
    values: &[f64],
    frame: usize,
) -> Value {
    let start = frame_offsets[frame] as usize;
    let end = frame_offsets[frame + 1] as usize;
    let mut frame_ids = Vec::new();
    let mut frame_offsets_out = vec![0u32];
    let mut frame_values = Vec::new();
    for entry in start..end {
        frame_ids.push(ids[entry]);
        let a = value_offsets[entry] as usize;
        let b = value_offsets[entry + 1] as usize;
        frame_values.extend_from_slice(&values[a..b]);
        frame_offsets_out.push(frame_values.len() as u32);
    }
    json!({
        "elementIds": frame_ids,
        "valueOffsets": frame_offsets_out,
        "values": frame_values,
    })
}

/// 从 `stageUAct*` 列里切出某个阶段的安装构形 DTO，供 staged `step-recovery` 使用。
fn staged_u_act_frame(
    stage_offsets: &[u32],
    ids: &[u32],
    value_offsets: &[u32],
    values: &[f64],
    stage: usize,
) -> Value {
    let start = stage_offsets[stage] as usize;
    let end = stage_offsets[stage + 1] as usize;
    let mut frame_ids = Vec::new();
    let mut frame_offsets = vec![0u32];
    let mut frame_values = Vec::new();
    for entry in start..end {
        frame_ids.push(ids[entry]);
        let a = value_offsets[entry] as usize;
        let b = value_offsets[entry + 1] as usize;
        frame_values.extend_from_slice(&values[a..b]);
        frame_offsets.push(frame_values.len() as u32);
    }
    json!({
        "elementIds": frame_ids,
        "valueOffsets": frame_offsets,
        "values": frame_values,
    })
}

#[test]
fn nonlinear_step_state_and_recovery_roundtrip_through_sidecar() {
    let my = 1.0e5;
    let p = 1.5 * my / 4.0;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":4.0}}),
        json!({"op":"addFrame3DPlastic","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.012,"iy":1.2e-4,"iz":1.2e-4,"j":2e-4,"nu":0.3,"myI":1e12,"mzI":my,"myJ":1e12,"mzJ":1e12,"alpha":0.02}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":p}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 10, "maxIter": 80, "tol": 1e-10})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["stepStateFrames"], open["meta"]["steps"]);
    let steps = open["meta"]["steps"].as_u64().unwrap() as usize;
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    assert_eq!(state_frames.len(), steps + 1);
    assert!(state_ids.contains(&1), "塑性铰单元应出现在最小状态里");

    let step_disp = read_f64(&mut session, &open, "stepDisplacements");
    let load_factors = read_f64(&mut session, &open, "stepLoadFactors");
    let last = steps - 1;
    let dofs = 12usize;
    let target_disp = step_disp[last * dofs..(last + 1) * dofs].to_vec();
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let previous = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        last,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"nonlinear-static",
            "displacements": target_disp,
            "loadFactor": load_factors[last],
            "initialState": initial,
            "previousState": previous,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    assert_eq!(recovered["analysis"], "step-recovery");

    let final_forces = read_f64(&mut session, &open, "elementForces");
    let recovered_forces = read_f64(&mut session, &recovered, "elementForces");
    assert_eq!(recovered_forces.len(), final_forces.len());
    for (a, b) in recovered_forces.iter().zip(final_forces.iter()) {
        assert!(close(*a, *b, 1e-9), "恢复端力不一致: {a} vs {b}");
    }
    let final_reactions = read_f64(&mut session, &open, "reactions");
    let recovered_reactions = read_f64(&mut session, &recovered, "reactions");
    for (a, b) in recovered_reactions.iter().zip(final_reactions.iter()) {
        assert!(close(*a, *b, 1e-9), "恢复反力不一致: {a} vs {b}");
    }
}

/// 施工阶段：逐阶段/逐步列与 staged step-recovery 的端到端往返。
#[test]
fn staged_step_history_columns_and_recovery_roundtrip_through_sidecar() {
    let my = 1.2e5;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":6.0,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.02,"iy":1e-4,"iz":1e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"addLoad","args":{"node":2,"comp":2,"value":1000.0}}),
        json!({"op":"beginStage","args":{"gravity":0.0}}),
        json!({"op":"addFrame3DPlastic","args":{"id":2,"n1":2,"n2":3,"e":200e9,"a":0.02,"iy":1e-4,"iz":1e-4,"j":1e-4,"nu":0.3,"myI":0.0,"mzI":my,"myJ":0.0,"mzJ":my,"alpha":0.02}}),
        json!({"op":"addLoad","args":{"node":3,"comp":2,"value":60000.0}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[]}}),
    ];
    // 上面最后一条空 fix 是多余的占位（不改变约束），保留 ops 结构与多阶段一致。
    let (mut session, model_id, commit) = build_model(6, None, "staged", ops);
    assert_eq!(commit["counts"]["stages"], 2);
    let open = solve(
        &mut session,
        &model_id,
        "staged-nonlinear",
        Some(json!({"maxIter": 80, "tol": 1e-10, "substeps": 4})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["meta"]["stepCount"], open["meta"]["stepStateFrames"]);
    let stage_count = open["meta"]["stageCount"].as_u64().unwrap() as usize;
    let dofs = open["meta"]["dofs"].as_u64().unwrap() as usize;
    let total_steps = open["meta"]["stepCount"].as_u64().unwrap() as usize;
    let step_stage_offsets = read_u32(&mut session, &open, "stepStageOffsets");
    assert_eq!(step_stage_offsets.len(), stage_count + 1);
    assert_eq!(*step_stage_offsets.last().unwrap() as usize, total_steps);
    assert_eq!(
        step_stage_offsets[1] - step_stage_offsets[0],
        1,
        "阶段 0 是线性阶段，应只有 1 个步"
    );
    let stage1_steps = (step_stage_offsets[2] - step_stage_offsets[1]) as usize;
    assert!(stage1_steps >= 2, "阶段 1 含塑性铰，应有多个成功步");
    assert_eq!(
        column_shape(&open, "stepDisplacements"),
        Some(vec![total_steps as u64, dofs as u64])
    );

    let step_load_factors = read_f64(&mut session, &open, "stepLoadFactors");
    let step_disp = read_f64(&mut session, &open, "stepDisplacements");
    let step_reactions = read_f64(&mut session, &open, "stepReactions");
    let step_spring = read_f64(&mut session, &open, "stepSpringForces");
    let step_state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let step_state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let step_state_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let step_state_values = read_f64(&mut session, &open, "stepStateValues");
    let step_element_offsets = read_u32(&mut session, &open, "stepElementOffsets");
    let step_force_offsets = read_u32(&mut session, &open, "stepElementForceOffsets");
    let step_force_ids = read_u32(&mut session, &open, "stepElementIds");
    let step_forces = read_f64(&mut session, &open, "stepElementForces");
    let u_act_stage_offsets = read_u32(&mut session, &open, "stageUActStageOffsets");
    let u_act_ids = read_u32(&mut session, &open, "stageUActElementIds");
    let u_act_value_offsets = read_u32(&mut session, &open, "stageUActValueOffsets");
    let u_act_values = read_f64(&mut session, &open, "stageUActValues");
    assert_eq!(step_state_frames.len(), total_steps + 1);
    assert_eq!(step_state_frames[0], 0);
    assert_eq!(
        *step_state_frames.last().unwrap() as usize,
        step_state_ids.len()
    );
    assert_eq!(u_act_stage_offsets.len(), stage_count + 1);
    assert_eq!(
        u_act_stage_offsets[0], u_act_stage_offsets[1],
        "阶段 0 的单元出生于零位移，u_act 为空"
    );
    let stage1_u_act: Vec<u32> =
        u_act_ids[u_act_stage_offsets[1] as usize..u_act_stage_offsets[2] as usize].to_vec();
    assert!(
        stage1_u_act.contains(&2),
        "阶段 1 新激活单元 2 应带非零安装构形，实际 {stage1_u_act:?}"
    );

    // 全部阶段、全部成功步：从最小状态 + 安装构形恢复，对照逐步结果列。
    for stage in 0..stage_count {
        let u_act = staged_u_act_frame(
            &u_act_stage_offsets,
            &u_act_ids,
            &u_act_value_offsets,
            &u_act_values,
            stage,
        );
        let first = step_stage_offsets[stage] as usize;
        let last = step_stage_offsets[stage + 1] as usize;
        for g in first..last {
            let disp = step_disp[g * dofs..(g + 1) * dofs].to_vec();
            let previous = state_frame(
                &step_state_frames,
                &step_state_ids,
                &step_state_offsets,
                &step_state_values,
                g,
            );
            let recovered = solve(
                &mut session,
                &model_id,
                "step-recovery",
                Some(json!({
                    "kind":"staged",
                    "stage":stage,
                    "step":g - first,
                    "displacements":disp,
                    "loadFactor":step_load_factors[g],
                    "previousState":previous,
                    "uAct":u_act,
                })),
            );
            assert_eq!(recovered["type"], "result.open", "{recovered}");
            assert_eq!(recovered["analysis"], "step-recovery");
            assert_eq!(recovered["meta"]["stage"], json!(stage));
            assert_eq!(recovered["meta"]["step"], json!(g - first));
            let recovered_reactions = read_f64(&mut session, &recovered, "reactions");
            let recovered_spring = read_f64(&mut session, &recovered, "springForces");
            let recovered_forces = read_f64(&mut session, &recovered, "elementForces");
            let recovered_ids = read_u32(&mut session, &recovered, "elementIds");
            for d in 0..dofs {
                assert!(
                    close(recovered_reactions[d], step_reactions[g * dofs + d], 1e-9),
                    "stage {stage} step {g} reaction[{d}]: {} vs {}",
                    recovered_reactions[d],
                    step_reactions[g * dofs + d]
                );
                assert!(close(recovered_spring[d], step_spring[g * dofs + d], 1e-9));
            }
            let es = step_element_offsets[g] as usize;
            let ee = step_element_offsets[g + 1] as usize;
            assert_eq!(recovered_ids.len(), ee - es);
            let mut expected_forces = Vec::new();
            for idx in es..ee {
                assert_eq!(recovered_ids[idx - es], step_force_ids[idx]);
                let a = step_force_offsets[idx] as usize;
                let b = step_force_offsets[idx + 1] as usize;
                expected_forces.extend_from_slice(&step_forces[a..b]);
            }
            assert_eq!(recovered_forces.len(), expected_forces.len());
            for (a, b) in recovered_forces.iter().zip(expected_forces.iter()) {
                assert!(close(*a, *b, 1e-9), "stage {stage} step {g}: {a} vs {b}");
            }
        }
    }

    // 最后一个阶段步 = 阶段末结果列。
    let stage_end_reactions = read_f64(&mut session, &open, "reactions");
    let last_global = total_steps - 1;
    for d in 0..dofs {
        assert!(close(
            step_reactions[last_global * dofs + d],
            stage_end_reactions[(stage_count - 1) * dofs + d],
            1e-12
        ));
    }

    // 失败的恢复请求语义：阶段越界 / kind 不对 / 非法负载因子均显式 invalid_options。
    let disp0 = step_disp[dofs..2 * dofs].to_vec();
    let previous0 = state_frame(
        &step_state_frames,
        &step_state_ids,
        &step_state_offsets,
        &step_state_values,
        1,
    );
    let u_act1 = staged_u_act_frame(
        &u_act_stage_offsets,
        &u_act_ids,
        &u_act_value_offsets,
        &u_act_values,
        1,
    );
    let bad = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"staged","stage":2,"displacements":disp0,
            "loadFactor":1.0,"previousState":previous0,"uAct":u_act1,
        })),
    );
    assert_eq!(bad["code"], "invalid_options", "{bad}");
    let bad = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"nonlinear-static","stage":0,"displacements":disp0,
            "loadFactor":1.0,"previousState":previous0,"uAct":u_act1,
        })),
    );
    assert_eq!(bad["code"], "invalid_options", "{bad}");
    let bad = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"staged","stage":1,"displacements":disp0,
            "loadFactor":1.0e300,"previousState":previous0,"uAct":u_act1,
        })),
    );
    // 1e300 是有限数，会进入恢复；该位移不是这个载荷因子下的构形，但仍应返回
    // 一个（有限或经内核校验失败）的错误/结果，而不是 panic。这里只要求帧结构合法。
    assert!(
        bad["type"] == "result.open" || bad["type"] == "error",
        "{bad}"
    );
}

#[test]
fn transient_step_recovery_returns_reactions_through_sidecar() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1000.0}}),
        json!({"op":"addPattern","args":{"node":2,"comp":0,"kind":"const","a":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 10, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let time = read_f64(&mut session, &open, "time");
    let disp = read_f64(&mut session, &open, "displacements");
    let vel = read_f64(&mut session, &open, "velocities");
    let frame = time.len() - 1;
    let last_disp = disp[frame * 2..(frame + 1) * 2].to_vec();
    let last_vel = vel[frame * 2..(frame + 1) * 2].to_vec();
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"transient",
            "displacements": last_disp,
            "velocities": last_vel,
            "time": time[frame],
            "rayleighMass": 0.0,
            "rayleighStiffness": 0.0,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    let reactions = read_f64(&mut session, &recovered, "reactions");
    assert_eq!(reactions.len(), 2);
    let stiffness = 200e9 * 0.01 / 5.0;
    assert!(
        close(reactions[0], -stiffness * last_disp[1], 1e-9),
        "固定端反力 {} 应等于杆端内力 {}",
        reactions[0],
        -stiffness * last_disp[1]
    );
    assert!(
        close(reactions[1], 0.0, 1e-12),
        "自由结点反力应为 0: {}",
        reactions[1]
    );
}

/// 共旋梁柱在非线性静力结果与 `step-recovery` 中都必须标 `local`，且逐位一致
/// （端力是目标构形局部坐标系下的 12 元组，不再是旧实现的全局节点分量）。
#[test]
fn corotational_nonlinear_step_recovery_is_local_and_matches_result() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":4.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01,"iy":2e-4,"iz":1e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":2,"value":-5000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 4, "maxIter": 80, "tol": 1e-10})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(
        open["meta"]["elementTypes"],
        json!(["frame3d-corotational"])
    );
    assert_eq!(
        open["meta"]["elementBases"],
        json!(["local"]),
        "共旋梁柱端力是目标构形局部坐标系"
    );
    let final_forces = read_f64(&mut session, &open, "elementForces");
    assert_eq!(final_forces.len(), 12);
    assert!(
        final_forces.iter().any(|v| v.abs() > 1e-6),
        "应产生非零端力"
    );

    let steps = open["meta"]["steps"].as_u64().unwrap() as usize;
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    assert_eq!(state_frames.len(), steps + 1);
    // 共旋梁柱无材料内变量：初始状态快照可以为空，但恢复仍必须给出局部端力。
    let last = steps - 1;
    let dofs = 12usize;
    let step_disp = read_f64(&mut session, &open, "stepDisplacements");
    let load_factors = read_f64(&mut session, &open, "stepLoadFactors");
    let target_disp = step_disp[last * dofs..(last + 1) * dofs].to_vec();
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let previous = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        last,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"nonlinear-static",
            "displacements": target_disp,
            "loadFactor": load_factors[last],
            "initialState": initial,
            "previousState": previous,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    assert_eq!(recovered["analysis"], "step-recovery");
    assert_eq!(
        recovered["meta"]["elementTypes"],
        json!(["frame3d-corotational"])
    );
    assert_eq!(
        recovered["meta"]["elementBases"],
        json!(["local"]),
        "step-recovery 与求解结果同口径（目标构形局部系）"
    );
    let recovered_forces = read_f64(&mut session, &recovered, "elementForces");
    assert_eq!(recovered_forces.len(), final_forces.len());
    for (a, b) in recovered_forces.iter().zip(final_forces.iter()) {
        assert!(close(*a, *b, 1e-9), "恢复端力不一致: {a} vs {b}");
    }
}

/// 非线性时程按帧恢复也必须返回目标构形局部端力（`elementBases = local`）。
#[test]
fn corotational_nonlinear_transient_step_recovery_is_local() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":4.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3DCorotational","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01,"iy":2e-4,"iz":1e-4,"j":1e-4,"nu":0.3}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":2,"mass":100.0}}),
        json!({"op":"addPattern","args":{"node":2,"comp":2,"kind":"const","a":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear-transient",
        Some(json!({"dt":0.01,"steps":3,"rayleighMass":0.0,"rayleighStiffness":0.0,"alpha":0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let time = read_f64(&mut session, &open, "time");
    assert_eq!(time.len(), 4);
    let disp = read_f64(&mut session, &open, "displacements");
    let vel = read_f64(&mut session, &open, "velocities");
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    let frame = time.len() - 1;
    let dofs = 12usize;
    let target_disp = disp[frame * dofs..(frame + 1) * dofs].to_vec();
    let target_vel = vel[frame * dofs..(frame + 1) * dofs].to_vec();
    let previous = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        frame,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"nonlinear-transient",
            "displacements": target_disp,
            "velocities": target_vel,
            "time": time[frame],
            "previousState": previous,
            "rayleighMass": 0.0,
            "rayleighStiffness": 0.0,
            "alpha": 0.0,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    assert_eq!(
        recovered["meta"]["elementTypes"],
        json!(["frame3d-corotational"])
    );
    assert_eq!(
        recovered["meta"]["elementBases"],
        json!(["local"]),
        "时程帧恢复端力应为目标构形局部系"
    );
    let forces = read_f64(&mut session, &recovered, "elementForces");
    assert_eq!(forces.len(), 12);
    assert!(
        forces.iter().any(|v| v.abs() > 1e-6),
        "恢复的局部端力不应全为零"
    );
}

#[test]
fn transient_step_recovery_handles_catenary_preload_through_sidecar() {
    let e: f64 = 2.0e11;
    let a: f64 = 1.0e-3;
    let q: f64 = 400.0;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":10.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":20.0,"y":0.0,"z":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1]}}),
        json!({"op":"addCatenaryCable","args":{"id":1,"n1":1,"n2":2,"e":e,"a":a,"unstressedLength":10.1,"density":7850.0,"wx":0.0,"wy":-q,"wz":0.0}}),
        json!({"op":"addCatenaryCable","args":{"id":2,"n1":2,"n2":3,"e":e,"a":a,"unstressedLength":10.1,"density":7850.0,"wx":0.0,"wy":-q,"wz":0.0}}),
        json!({"op":"addPattern","args":{"node":2,"comp":1,"kind":"const","a":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(2, Some(2), "model", ops);

    // 零增量线性静力结果就是预加载参考构形（含绝对端力/反力）。
    let reference = solve(&mut session, &model_id, "linear", None);
    assert_eq!(reference["type"], "result.open", "{reference}");
    let ref_forces = read_f64(&mut session, &reference, "elementForces");
    let ref_reactions = read_f64(&mut session, &reference, "reactions");

    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.002, "steps": 4, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let time = read_f64(&mut session, &open, "time");
    let disp = read_f64(&mut session, &open, "displacements");
    let vel = read_f64(&mut session, &open, "velocities");
    let ndof = 6usize;

    let t0_disp = disp[0..ndof].to_vec();
    let t0_vel = vel[0..ndof].to_vec();
    let t0 = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"transient",
            "displacements": t0_disp,
            "velocities": t0_vel,
            "time": time[0],
            "rayleighMass": 0.0,
            "rayleighStiffness": 0.0,
        })),
    );
    assert_eq!(t0["type"], "result.open", "{t0}");
    let t0_forces = read_f64(&mut session, &t0, "elementForces");
    assert_eq!(t0_forces.len(), ref_forces.len());
    for (actual, expected) in t0_forces.iter().zip(ref_forces.iter()) {
        assert!(
            close(*actual, *expected, 1e-9),
            "t=0 悬链线端力应等于预加载参考端力: {actual} vs {expected}"
        );
    }
    let t0_reactions = read_f64(&mut session, &t0, "reactions");
    for (actual, expected) in t0_reactions.iter().zip(ref_reactions.iter()) {
        assert!(
            close(*actual, *expected, 1e-9),
            "t=0 悬链线反力应等于预加载参考反力: {actual} vs {expected}"
        );
    }

    // 后续帧同样必须可以恢复（不再返回 unsupported_feature/not_implemented）。
    let last = time.len() - 1;
    let last_disp = disp[last * ndof..(last + 1) * ndof].to_vec();
    let last_vel = vel[last * ndof..(last + 1) * ndof].to_vec();
    let last_recovery = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"transient",
            "displacements": last_disp,
            "velocities": last_vel,
            "time": time[last],
            "rayleighMass": 0.0,
            "rayleighStiffness": 0.0,
        })),
    );
    assert_eq!(last_recovery["type"], "result.open", "{last_recovery}");
    let last_forces = read_f64(&mut session, &last_recovery, "elementForces");
    assert_eq!(last_forces.len(), ref_forces.len());
    assert!(last_forces.iter().all(|value| value.is_finite()));
    assert!(
        last_forces
            .iter()
            .zip(ref_forces.iter())
            .any(|(actual, reference)| !close(*actual, *reference, 1e-6)),
        "后续帧端力应随动力增量变化，不能恒等于预加载参考"
    );
    let last_reactions = read_f64(&mut session, &last_recovery, "reactions");
    assert!(last_reactions.iter().all(|value| value.is_finite()));
}

#[test]
fn nonlinear_step_recovery_batch_matches_single_recovery() {
    let my = 1.0e5;
    let p = 1.5 * my / 4.0;
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":4.0}}),
        json!({"op":"addFrame3DPlastic","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.012,"iy":1.2e-4,"iz":1.2e-4,"j":2e-4,"nu":0.3,"myI":1e12,"mzI":my,"myJ":1e12,"mzJ":1e12,"alpha":0.02}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":p}}),
    ];
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 10, "maxIter": 80, "tol": 1e-10})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let steps = open["meta"]["steps"].as_u64().unwrap() as usize;
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    let step_disp = read_f64(&mut session, &open, "stepDisplacements");
    let load_factors = read_f64(&mut session, &open, "stepLoadFactors");
    let dofs = 12usize;
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let target_steps = [steps / 2, steps - 1];
    let requests: Vec<Value> = target_steps
        .iter()
        .map(|&step| {
            json!({
                "kind":"nonlinear-static",
                "displacements": step_disp[step * dofs..(step + 1) * dofs].to_vec(),
                "loadFactor": load_factors[step],
                "initialState": initial.clone(),
                "previousState": state_frame(
                    &state_frames,
                    &state_ids,
                    &state_value_offsets,
                    &state_values,
                    step,
                ),
            })
        })
        .collect();

    let singles: Vec<Value> = requests
        .iter()
        .map(|req| {
            let single = solve(&mut session, &model_id, "step-recovery", Some(req.clone()));
            assert_eq!(single["type"], "result.open", "{single}");
            single
        })
        .collect();
    let batch = solve(
        &mut session,
        &model_id,
        "step-recovery-batch",
        Some(json!({"requests": requests})),
    );
    assert_eq!(batch["type"], "result.open", "{batch}");
    assert_eq!(batch["analysis"], "step-recovery-batch");
    assert_eq!(batch["meta"]["batchCount"], json!(2));
    assert_eq!(
        batch["meta"]["kinds"],
        json!(["nonlinear-static", "nonlinear-static"])
    );
    let disp_off = read_u32(&mut session, &batch, "displacementOffsets");
    let vel_off = read_u32(&mut session, &batch, "velocityOffsets");
    let reaction_off = read_u32(&mut session, &batch, "reactionOffsets");
    let spring_off = read_u32(&mut session, &batch, "springForceOffsets");
    let item_off = read_u32(&mut session, &batch, "elementForceItemOffsets");
    let elem_off = read_u32(&mut session, &batch, "elementForceOffsets");
    let all_disp = read_f64(&mut session, &batch, "displacements");
    let all_vel = read_f64(&mut session, &batch, "velocities");
    let all_reactions = read_f64(&mut session, &batch, "reactions");
    let all_spring = read_f64(&mut session, &batch, "springForces");
    let all_elem = read_f64(&mut session, &batch, "elementForces");
    let all_ids = read_u32(&mut session, &batch, "elementIds");
    assert_eq!(disp_off.len(), 3);
    assert_eq!(vel_off, vec![0, 0, 0], "nonlinear-static 不导出速度");
    assert!(all_vel.is_empty());
    assert_eq!(reaction_off.len(), 3);
    assert_eq!(spring_off.len(), 3);
    assert_eq!(item_off.len(), 3);
    assert_eq!(disp_off[0], 0);
    assert_eq!(disp_off[2] as usize, all_disp.len());
    assert_eq!(elem_off[0], 0);
    assert_eq!(*elem_off.last().unwrap() as usize, all_elem.len());

    for (i, single) in singles.iter().enumerate() {
        let s_disp = read_f64(&mut session, single, "displacements");
        let s_reactions = read_f64(&mut session, single, "reactions");
        let s_spring = read_f64(&mut session, single, "springForces");
        let s_ids = read_u32(&mut session, single, "elementIds");
        let s_offsets = read_u32(&mut session, single, "elementForceOffsets");
        let s_forces = read_f64(&mut session, single, "elementForces");
        assert_eq!(
            &all_disp[disp_off[i] as usize..disp_off[i + 1] as usize],
            &s_disp[..],
            "第 {i} 项位移应逐位一致"
        );
        assert!(
            all_vel[vel_off[i] as usize..vel_off[i + 1] as usize].is_empty(),
            "第 {i} 项 nonlinear-static 不应有速度"
        );
        assert_eq!(
            &all_reactions[reaction_off[i] as usize..reaction_off[i + 1] as usize],
            &s_reactions[..],
            "第 {i} 项反力应逐位一致"
        );
        assert_eq!(
            &all_spring[spring_off[i] as usize..spring_off[i + 1] as usize],
            &s_spring[..],
            "第 {i} 项弹簧力应逐位一致"
        );
        let e0 = item_off[i] as usize;
        let e1 = item_off[i + 1] as usize;
        assert_eq!(&all_ids[e0..e1], &s_ids[..], "第 {i} 项单元编号一致");
        let v0 = elem_off[e0] as usize;
        let v1 = elem_off[e1] as usize;
        assert_eq!(&all_elem[v0..v1], &s_forces[..], "第 {i} 项端力一致");
        let rebased: Vec<u32> = elem_off[e0..=e1].iter().map(|v| v - v0 as u32).collect();
        assert_eq!(rebased, s_offsets, "第 {i} 项端力偏移一致");
        assert_eq!(
            batch["meta"]["items"][i]["loadFactor"], single["meta"]["loadFactor"],
            "第 {i} 项载荷因子一致"
        );
    }
}

#[test]
fn transient_step_recovery_batch_matches_single_recovery() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1000.0}}),
        json!({"op":"addPattern","args":{"node":2,"comp":0,"kind":"const","a":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 10, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let time = read_f64(&mut session, &open, "time");
    let disp = read_f64(&mut session, &open, "displacements");
    let vel = read_f64(&mut session, &open, "velocities");
    let frames = [time.len() - 2, time.len() - 1];
    let requests: Vec<Value> = frames
        .iter()
        .map(|&frame| {
            json!({
                "kind":"transient",
                "displacements": disp[frame * 2..(frame + 1) * 2].to_vec(),
                "velocities": vel[frame * 2..(frame + 1) * 2].to_vec(),
                "time": time[frame],
                "rayleighMass": 0.0,
                "rayleighStiffness": 0.0,
            })
        })
        .collect();
    let singles: Vec<Value> = requests
        .iter()
        .map(|req| {
            let single = solve(&mut session, &model_id, "step-recovery", Some(req.clone()));
            assert_eq!(single["type"], "result.open", "{single}");
            single
        })
        .collect();
    let batch = solve(
        &mut session,
        &model_id,
        "step-recovery-batch",
        Some(json!({"requests": requests})),
    );
    assert_eq!(batch["type"], "result.open", "{batch}");
    assert_eq!(batch["meta"]["kinds"], json!(["transient", "transient"]));
    let disp_off = read_u32(&mut session, &batch, "displacementOffsets");
    let vel_off = read_u32(&mut session, &batch, "velocityOffsets");
    let reaction_off = read_u32(&mut session, &batch, "reactionOffsets");
    let spring_off = read_u32(&mut session, &batch, "springForceOffsets");
    let item_off = read_u32(&mut session, &batch, "elementForceItemOffsets");
    let elem_off = read_u32(&mut session, &batch, "elementForceOffsets");
    let all_disp = read_f64(&mut session, &batch, "displacements");
    let all_vel = read_f64(&mut session, &batch, "velocities");
    let all_reactions = read_f64(&mut session, &batch, "reactions");
    let all_spring = read_f64(&mut session, &batch, "springForces");
    let all_elem = read_f64(&mut session, &batch, "elementForces");
    let all_ids = read_u32(&mut session, &batch, "elementIds");
    assert_eq!(disp_off.len(), 3);
    assert_eq!(vel_off.len(), 3);
    assert_eq!(vel_off[2] as usize, all_vel.len());
    assert!(!all_vel.is_empty(), "时程恢复必须返回速度");

    for (i, single) in singles.iter().enumerate() {
        let s_disp = read_f64(&mut session, single, "displacements");
        let s_vel = read_f64(&mut session, single, "velocities");
        let s_reactions = read_f64(&mut session, single, "reactions");
        let s_spring = read_f64(&mut session, single, "springForces");
        let s_ids = read_u32(&mut session, single, "elementIds");
        let s_offsets = read_u32(&mut session, single, "elementForceOffsets");
        let s_forces = read_f64(&mut session, single, "elementForces");
        assert_eq!(
            &all_disp[disp_off[i] as usize..disp_off[i + 1] as usize],
            &s_disp[..]
        );
        assert_eq!(
            &all_vel[vel_off[i] as usize..vel_off[i + 1] as usize],
            &s_vel[..]
        );
        assert_eq!(
            &all_reactions[reaction_off[i] as usize..reaction_off[i + 1] as usize],
            &s_reactions[..]
        );
        assert_eq!(
            &all_spring[spring_off[i] as usize..spring_off[i + 1] as usize],
            &s_spring[..]
        );
        let e0 = item_off[i] as usize;
        let e1 = item_off[i + 1] as usize;
        assert_eq!(&all_ids[e0..e1], &s_ids[..]);
        let v0 = elem_off[e0] as usize;
        let v1 = elem_off[e1] as usize;
        assert_eq!(&all_elem[v0..v1], &s_forces[..]);
        let rebased: Vec<u32> = elem_off[e0..=e1].iter().map(|v| v - v0 as u32).collect();
        assert_eq!(rebased, s_offsets);
        assert_eq!(batch["meta"]["items"][i]["time"], single["meta"]["time"]);
        assert_eq!(
            batch["meta"]["items"][i]["rayleighMass"],
            single["meta"]["rayleighMass"]
        );
        assert_eq!(
            batch["meta"]["items"][i]["rayleighStiffness"],
            single["meta"]["rayleighStiffness"]
        );
    }
}

#[test]
fn step_recovery_batch_validates_options_and_is_rejected_for_staged() {
    let (mut session, model_id) = cantilever_model();
    for (bad, expected_fragment) in [
        (json!({}), "missing field `requests`"),
        (json!({"requests": []}), "requests 不能为空"),
        (
            json!({"requests": [{"kind": "nonlinear-static"}]}),
            "missing field `displacements`",
        ),
        (
            json!({"requests": [{"kind": "bogus", "displacements": []}]}),
            "仅支持",
        ),
        (json!({"unknown": 1}), "unknown field"),
    ] {
        let resp = solve(
            &mut session,
            &model_id,
            "step-recovery-batch",
            Some(bad.clone()),
        );
        assert_eq!(resp["type"], "error", "opts={bad} resp={resp}");
        assert_eq!(resp["code"], "invalid_options", "opts={bad} resp={resp}");
        assert!(
            resp["message"]
                .as_str()
                .unwrap()
                .contains(expected_fragment),
            "opts={bad} resp={resp}"
        );
    }

    let mut staged = Session::new();
    let (ready, _) = staged.handle_line(&hello().to_string());
    assert_eq!(ready["type"], "ready");
    let (beg, _) = staged.handle_line(
        &json!({"type":"model.begin","id":"b","ndf":6,"program":"staged"}).to_string(),
    );
    let staged_id = beg["modelId"].as_str().unwrap().to_string();
    let (ext, _) = staged.handle_line(
        &json!({
            "type":"model.extend",
            "id":"e",
            "modelId":staged_id,
            "index":0,
            "ops":[{"op":"beginStage","args":{"gravity":0.0}}]
        })
        .to_string(),
    );
    assert_eq!(ext["type"], "model.ack", "{ext}");
    let (commit, _) = staged
        .handle_line(&json!({"type":"model.commit","id":"c","modelId":staged_id}).to_string());
    assert_eq!(commit["type"], "model.committed", "{commit}");
    let resp = solve(
        &mut staged,
        &staged_id,
        "step-recovery-batch",
        Some(json!({"requests": []})),
    );
    assert_eq!(resp["type"], "error", "{resp}");
    assert_eq!(resp["code"], "unsupported_analysis", "{resp}");
}

#[test]
fn add_link_ex_pdelta_maps_not_implemented_to_unsupported_feature_and_aliases_work() {
    // 1) addLinkEx 非零 pDelta 必须映射为 unsupported_feature（而非 invalid_model）
    let mut session = Session::new();
    let (ready, _) = session.handle_line(&hello().to_string());
    assert_eq!(ready["type"], "ready");
    let (beg, _) = session
        .handle_line(&json!({"type":"model.begin","id":"b","ndf":6,"program":"model"}).to_string());
    let mid = beg["modelId"].as_str().unwrap().to_string();
    let (ext, _) = session.handle_line(
        &json!({
            "type": "model.extend",
            "id": "e",
            "modelId": mid,
            "index": 0,
            "ops": [
                {"op": "addNode", "args": {"id": 1, "x": 0.0, "y": 0.0, "z": 0.0}},
                {"op": "addNode", "args": {"id": 2, "x": 1.0, "y": 0.0, "z": 0.0}},
                {"op": "addLinkEx", "args": {
                    "id": 1, "n1": 1, "n2": 2,
                    "params": {"k": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0], "pDelta": [0.5, 0.0, 0.0, 0.0]}
                }}
            ]
        })
        .to_string(),
    );
    assert_eq!(ext["type"], "error", "{ext}");
    assert_eq!(ext["code"], "unsupported_feature", "{ext}");

    // 2) "linear-static" 与 "nonlinear-time-history" 别名必须被单工况 solve 接受，且 maxIter=0 被拒绝
    let (mut s2, m2, _) = build_model(
        6,
        None,
        "model",
        vec![
            json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addNode","args":{"id":2,"x":0.0,"y":0.0,"z":0.0}}),
            json!({"op":"addLinkEx","args":{"id":1,"n1":1,"n2":2,"params":{"k":[1000.0,0.0,0.0,0.0,0.0,0.0],"mass":4.0}}}),
            json!({"op":"fixNode","args":{"node":1,"comps":[1,2,3,4,5]}}),
            json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2,3,4,5]}}),
            json!({"op":"addLoad","args":{"node":1,"comp":0,"value":10.0}}),
        ],
    );
    let lin = solve(&mut s2, &m2, "linear-static", None);
    assert_eq!(lin["type"], "result.open", "{lin}");
    let nlth = solve(
        &mut s2,
        &m2,
        "nonlinear-time-history",
        Some(json!({"dt": 0.01, "steps": 2, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(nlth["type"], "result.open", "{nlth}");
    let bad_iter = solve(
        &mut s2,
        &m2,
        "nonlinear-time-history",
        Some(
            json!({"dt": 0.01, "steps": 2, "rayleighMass": 0.0, "rayleighStiffness": 0.0, "maxIter": 0}),
        ),
    );
    assert_eq!(bad_iter["type"], "error", "{bad_iter}");
    assert_eq!(bad_iter["code"], "invalid_options", "{bad_iter}");
}

#[test]
fn solve_batch_advances_load_epoch_even_on_mid_batch_failure() {
    // 含一个已算完的线性结果 res-1；随后 solve.batch 在 case 0 改荷载、case 1 失败。
    // 之后对 res-1 做需要匹配 load_epoch 的 query 必须被 stale_query 拦截（不静默用脏模型状态）。
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":1.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":5,"x":0.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":6,"x":1.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":7,"x":1.0,"y":1.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":8,"x":0.0,"y":1.0,"z":1.0}}),
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":30e9,"nu":0.2,"density":0.0}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
        json!({"op":"addLoad","args":{"node":5,"comp":2,"value":-1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(3, None, "model", ops);
    let r1 = solve(&mut session, &model_id, "linear", None);
    assert_eq!(r1["type"], "result.open", "{r1}");
    let res_id = r1["resultId"].as_str().unwrap().to_string();

    // case 0 成功修改荷载，case 1 试图引用不存在节点触发中途失败
    let (batch_err, _) = session.handle_line(
        &json!({
            "type": "solve.batch",
            "id": "b-fail",
            "modelId": model_id,
            "analysis": "linear",
            "cases": [
                {"caseId": "C1", "ops": [{"op": "addLoad", "args": {"node": 6, "comp": 2, "value": -500.0}}]},
                {"caseId": "C2", "ops": [{"op": "addLoad", "args": {"node": 999, "comp": 2, "value": -500.0}}]},
            ]
        })
        .to_string(),
    );
    assert_eq!(batch_err["type"], "error", "{batch_err}");

    let (q, _) = session.handle_line(
        &json!({
            "type": "query",
            "id": "q-stale",
            "modelId": model_id,
            "fromResultId": res_id,
            "kind": "solid-stresses",
        })
        .to_string(),
    );
    assert_eq!(q["type"], "error", "{q}");
    assert_eq!(q["code"], "invalid_query", "{q}");
    assert!(
        q["message"]
            .as_str()
            .unwrap_or("")
            .contains("earlier load state"),
        "{q}"
    );
}

// ===========================================================================
// 普通壳/板/膜面内应力查询（query.shell-stresses）
// ===========================================================================

fn shell_membrane_mesh_ops() -> Vec<Value> {
    let mut ops = Vec::new();
    let id = |i: usize, j: usize| (j * 3 + i + 1) as u32;
    for j in 0..=2 {
        for i in 0..=2 {
            ops.push(json!({"op":"addNode","args":{"id":id(i,j),"x":i as f64 * 0.5,"y":j as f64 * 0.5,"z":0.0}}));
        }
    }
    let mut eid = 0u32;
    for j in 0..2 {
        for i in 0..2 {
            eid += 1;
            ops.push(json!({"op":"addMembrane4","args":{"id":eid,"nodes":[id(i,j),id(i+1,j),id(i+1,j+1),id(i,j+1)],"e":2.0e11,"nu":0.3,"thickness":0.1,"density":0.0}}));
        }
    }
    for j in 0..=2 {
        for i in 0..=2 {
            let node = id(i, j);
            ops.push(json!({"op":"fixNode","args":{"node":node,"comps":[2,3,4,5]}}));
            if i == 0 {
                ops.push(json!({"op":"fixNode","args":{"node":node,"comps":[0]}}));
            }
            if i == 2 {
                ops.push(
                    json!({"op":"setConstraint","args":{"node":node,"comp":0,"value":1.0e-4}}),
                );
            }
        }
    }
    ops.push(json!({"op":"fixNode","args":{"node":id(0,0),"comps":[1]}}));
    ops
}

#[test]
fn shell_stress_query_reports_columns_and_nan_for_missing_components() {
    // 1) 纯膜：面内单轴拉伸，模板结果为 σ11 = E·εx（自由泊松收缩）。
    let (mut session, model_id, _) = build_model(6, None, "model", shell_membrane_mesh_ops());
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["analysis"], "query.shell-stresses");
    assert_eq!(
        q["meta"]["kinds"],
        json!(["membrane4", "membrane4", "membrane4", "membrane4"])
    );
    assert_eq!(q["meta"]["elementCount"], 4);
    assert_eq!(q["meta"]["pointCount"], 16);
    let ids = read_u32(&mut session, &q, "elementIds");
    assert_eq!(ids, vec![1, 2, 3, 4]);
    assert_eq!(
        read_u32(&mut session, &q, "pointOffsets"),
        vec![0, 4, 8, 12, 16]
    );
    assert_eq!(
        read_u32(&mut session, &q, "elementHasMembrane"),
        vec![1, 1, 1, 1]
    );
    assert_eq!(
        read_u32(&mut session, &q, "elementHasBending"),
        vec![0, 0, 0, 0]
    );
    let sigma_top = read_f64(&mut session, &q, "sigmaTop");
    assert_eq!(sigma_top.len(), 16 * 3);
    assert_eq!(column_shape(&q, "sigmaTop"), Some(vec![16, 3]));
    assert!(close(sigma_top[0], 2.0e7, 1e-9), "{sigma_top:?}");
    assert!(sigma_top[1].abs() <= 1e-7, "{sigma_top:?}");
    let sigma_bottom = read_f64(&mut session, &q, "sigmaBottom");
    for (a, b) in sigma_top.iter().zip(sigma_bottom.iter()) {
        assert!(close(*a, *b, 1e-12), "纯膜上下表面应相同: {a} vs {b}");
    }
    let forces = read_f64(&mut session, &q, "membraneForces");
    assert!(close(forces[0], 2.0e6, 1e-9), "{forces:?}");
    let moments = read_f64(&mut session, &q, "bendingMoments");
    assert!(
        moments.iter().all(|v| v.is_nan()),
        "纯膜弯矩应为 NaN: {moments:?}"
    );
    let vm = read_f64(&mut session, &q, "vonMisesTop");
    assert!(close(vm[0], 2.0e7, 1e-9), "{vm:?}");
    let axes = read_f64(&mut session, &q, "localAxes");
    assert_eq!(axes.len(), 4 * 9);
    assert_eq!(column_shape(&q, "localAxes"), Some(vec![4, 9]));
    assert_eq!(&axes[0..9], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let ctop = read_f64(&mut session, &q, "centroidSigmaTop");
    assert_eq!(ctop.len(), 4 * 3);
    assert!(close(ctop[0], 2.0e7, 1e-9), "{ctop:?}");

    // 查询结果不可作为另一个查询的位移源（与 solid-stresses 同口径）。
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q2","modelId":model_id,"fromResultId":q["resultId"],"kind":"shell-stresses"}).to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");

    // 2) 纯板：无膜刚度 ⇒ 膜应力/膜力列为 NaN、hasMembrane=0；弯矩/上下表面为数值。
    let mut ops = Vec::new();
    for (id, x, y) in [(1, 0.0, 0.0), (2, 1.0, 0.0), (3, 1.0, 1.0), (4, 0.0, 1.0)] {
        ops.push(json!({"op":"addNode","args":{"id":id,"x":x,"y":y,"z":0.0}}));
    }
    ops.push(json!({"op":"addPlate4","args":{"id":1,"nodes":[1,2,3,4],"e":2.0e11,"nu":0.3,"thickness":0.1,"density":0.0}}));
    for node in 1..=4 {
        ops.push(json!({"op":"fixNode","args":{"node":node,"comps":[0,1,2,3,4,5]}}));
    }
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    let (q, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses"}).to_string(),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["meta"]["kinds"], json!(["plate4"]));
    assert_eq!(read_u32(&mut session, &q, "elementHasMembrane"), vec![0]);
    assert_eq!(read_u32(&mut session, &q, "elementHasBending"), vec![1]);
    assert!(read_f64(&mut session, &q, "membraneStresses")
        .iter()
        .all(|v| v.is_nan()));
    assert!(read_f64(&mut session, &q, "membraneForces")
        .iter()
        .all(|v| v.is_nan()));
    assert!(read_f64(&mut session, &q, "bendingMoments")
        .iter()
        .all(|v| *v == 0.0));
    assert!(read_f64(&mut session, &q, "sigmaTop")
        .iter()
        .all(|v| *v == 0.0));
}

#[test]
fn shell_stress_query_without_shell_model_fails_explicitly() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":2.0e11,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[1,2]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ];
    let (mut session, model_id, _) = build_model(3, None, "model", ops);
    let open = solve(&mut session, &model_id, "linear", None);
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses"}).to_string(),
    );
    assert_eq!(bad["type"], "error", "{bad}");
    assert_eq!(bad["code"], "solve_failed", "{bad}");
    assert!(
        bad["message"].as_str().unwrap_or("").contains("没有壳"),
        "{bad}"
    );
}

#[test]
fn shell_stress_query_selects_nonlinear_steps_and_matches_final() {
    // 共旋壳悬臂板条：2 个单元沿 x、1 个沿 y。
    let id = |i: usize, j: usize| (j * 3 + i + 1) as u32;
    let mut ops = Vec::new();
    for j in 0..=1 {
        for i in 0..=2 {
            ops.push(json!({"op":"addNode","args":{"id":id(i,j),"x":i as f64 * 0.5,"y":j as f64,"z":0.0}}));
        }
    }
    let mut eid = 0u32;
    for i in 0..2 {
        eid += 1;
        ops.push(json!({"op":"addShell4Corotational","args":{"id":eid,"nodes":[id(i,0),id(i+1,0),id(i+1,1),id(i,1)],"e":2.0e11,"nu":0.3,"thickness":0.1,"density":1000.0}}));
    }
    for j in 0..=1 {
        ops.push(json!({"op":"fixNode","args":{"node":id(0,j),"comps":[0,1,2,3,4,5]}}));
        ops.push(json!({"op":"addLoad","args":{"node":id(2,j),"comp":2,"value":5000.0}}));
    }
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 3, "maxIter": 40, "tolerance": 1e-10})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let steps = open["meta"]["steps"].as_u64().unwrap() as usize;
    assert!(steps >= 2, "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    let query = |session: &mut Session, args: Option<Value>| -> Value {
        let mut req = json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses"});
        if let Some(a) = args {
            req["args"] = a;
        }
        let (q, _) = session.handle_line(&req.to_string());
        q
    };
    let final_q = query(&mut session, None);
    assert_eq!(final_q["type"], "result.open", "{final_q}");
    let last_q = query(&mut session, Some(json!({"stepIndex": steps - 1})));
    assert_eq!(last_q["type"], "result.open", "{last_q}");
    let first_q = query(&mut session, Some(json!({"stepIndex": 0})));
    assert_eq!(first_q["type"], "result.open", "{first_q}");
    for col in [
        "sigmaTop",
        "sigmaBottom",
        "centroidSigmaTop",
        "centroidSigmaBottom",
    ] {
        let a = read_f64(&mut session, &final_q, col);
        let b = read_f64(&mut session, &last_q, col);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(close(*x, *y, 1e-12), "{col}: 最后一步 {x} vs 完整 {y}");
        }
        let first = read_f64(&mut session, &first_q, col);
        let max_first = first.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let max_last = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            max_first > 0.0 && max_first < max_last,
            "{col}: 第一步应小于最后一步"
        );
    }
    // 越界 / 错误参数 / 不支持的参数组合。
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses","args":{"stepIndex":steps}}).to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses","args":{"frameIndex":0}}).to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");
    let (bad, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses","args":{"bogus":1}}).to_string(),
    );
    assert_eq!(bad["code"], "invalid_query", "{bad}");

    // 逐步恢复端力结果（step-recovery）带 displacements 列，可直接作为面应力查询源，
    // 且与原始结果的最后一步一致。
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    let step_disp = read_f64(&mut session, &open, "stepDisplacements");
    let load_factors = read_f64(&mut session, &open, "stepLoadFactors");
    let dofs = 36usize;
    let last = steps - 1;
    let target_disp = step_disp[last * dofs..(last + 1) * dofs].to_vec();
    let initial = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        0,
    );
    let previous = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        last,
    );
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind":"nonlinear-static",
            "displacements": target_disp,
            "loadFactor": load_factors[last],
            "initialState": initial,
            "previousState": previous,
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    let recovered_id = recovered["resultId"].as_str().unwrap().to_string();
    let (rq, _) = session.handle_line(
        &json!({"type":"query","id":"q","modelId":model_id,"fromResultId":recovered_id,"kind":"shell-stresses"}).to_string(),
    );
    assert_eq!(rq["type"], "result.open", "{rq}");
    for col in ["sigmaTop", "sigmaBottom", "centroidSigmaTop"] {
        let a = read_f64(&mut session, &last_q, col);
        let b = read_f64(&mut session, &rq, col);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(close(*x, *y, 1e-12), "{col}: 逐步恢复 {x} vs 原结果 {y}");
        }
    }
}

#[test]
fn shell_stress_query_selects_transient_frame() {
    let mut ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":1.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":1.0,"z":0.0}}),
        json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":2.0e11,"nu":0.3,"thickness":0.1,"density":1000.0}}),
    ];
    ops.push(json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}));
    ops.push(json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2,3,4,5]}}));
    ops.push(json!({"op":"addPattern","args":{"node":2,"comp":2,"kind":"const","a":100.0}}));
    ops.push(json!({"op":"addPattern","args":{"node":3,"comp":2,"kind":"const","a":100.0}}));
    let (mut session, model_id, _) = build_model(6, None, "model", ops);
    let open = solve(
        &mut session,
        &model_id,
        "transient",
        Some(json!({"dt": 0.01, "steps": 3, "rayleighMass": 0.0, "rayleighStiffness": 0.0})),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    let query = |session: &mut Session, args: Option<Value>| -> Value {
        let mut req = json!({"type":"query","id":"q","modelId":model_id,"fromResultId":result_id,"kind":"shell-stresses"});
        if let Some(a) = args {
            req["args"] = a;
        }
        let (q, _) = session.handle_line(&req.to_string());
        q
    };
    let final_q = query(&mut session, None);
    assert_eq!(final_q["type"], "result.open", "{final_q}");
    let frame0 = query(&mut session, Some(json!({"frameIndex": 0})));
    assert_eq!(frame0["type"], "result.open", "{frame0}");
    // t=0 位移为零 ⇒ 应力为零；末帧应有非零应力。
    let top0 = read_f64(&mut session, &frame0, "sigmaTop");
    assert!(
        top0.iter().all(|v| v.abs() <= 1e-9),
        "t=0 应力应为零: {top0:?}"
    );
    let top_last = read_f64(&mut session, &final_q, "sigmaTop");
    assert!(
        top_last.iter().fold(0.0f64, |m, v| m.max(v.abs())) > 0.0,
        "末帧应有非零应力"
    );
    // stepIndex 在时程中作为 frameIndex 的同义参数也被接受。
    let via_step = query(&mut session, Some(json!({"stepIndex": 0})));
    let top_step = read_f64(&mut session, &via_step, "sigmaTop");
    assert!(top_step.iter().all(|v| v.abs() <= 1e-9), "{top_step:?}");
}
#[test]
fn nonlinear_transient_hht_step_recovery_through_sidecar() {
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addNodalMass","args":{"node":2,"comp":0,"mass":1.0e5}}),
        json!({"op":"addPattern","args":{"node":2,"comp":0,"kind":"const","a":1.0e6}}),
    ];
    let (mut session, model_id, _) = build_model(1, None, "model", ops);
    let alpha = -0.05;
    let rayleigh_mass = 0.5;
    let rayleigh_stiffness = 0.02;
    let open = solve(
        &mut session,
        &model_id,
        "nonlinear-transient",
        Some(json!({
            "dt": 0.01,
            "steps": 10,
            "rayleighMass": rayleigh_mass,
            "rayleighStiffness": rayleigh_stiffness,
            "alpha": alpha,
        })),
    );
    assert_eq!(open["type"], "result.open", "{open}");
    assert!(
        close(open["meta"]["alpha"].as_f64().unwrap(), alpha, 1e-15),
        "非线性时程结果应回传 alpha: {open}"
    );
    let time = read_f64(&mut session, &open, "time");
    let disp = read_f64(&mut session, &open, "displacements");
    let vel = read_f64(&mut session, &open, "velocities");
    let state_frames = read_u32(&mut session, &open, "stepStateFrameOffsets");
    let state_ids = read_u32(&mut session, &open, "stepStateElementIds");
    let state_value_offsets = read_u32(&mut session, &open, "stepStateValueOffsets");
    let state_values = read_f64(&mut session, &open, "stepStateValues");
    let frame = time.len() - 1;
    let last_disp = disp[frame * 2..(frame + 1) * 2].to_vec();
    let last_vel = vel[frame * 2..(frame + 1) * 2].to_vec();
    let previous_state = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        frame,
    );
    let previous_frame_state = state_frame(
        &state_frames,
        &state_ids,
        &state_value_offsets,
        &state_values,
        frame - 1,
    );
    let prev_disp = disp[(frame - 1) * 2..frame * 2].to_vec();
    let prev_vel = vel[(frame - 1) * 2..frame * 2].to_vec();
    let recovered = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind": "nonlinear-transient",
            "displacements": last_disp,
            "velocities": last_vel,
            "time": time[frame],
            "previousState": previous_state,
            "rayleighMass": rayleigh_mass,
            "rayleighStiffness": rayleigh_stiffness,
            "alpha": alpha,
            "previousFrame": {
                "time": time[frame - 1],
                "displacements": prev_disp,
                "velocities": prev_vel,
                "state": previous_frame_state,
            },
        })),
    );
    assert_eq!(recovered["type"], "result.open", "{recovered}");
    let reactions = read_f64(&mut session, &recovered, "reactions");
    let stiffness = 200e9 * 0.01 / 5.0;
    let term = |idx: usize| {
        -stiffness * disp[idx * 2 + 1] - rayleigh_stiffness * stiffness * vel[idx * 2 + 1]
    };
    let expected = (1.0 + alpha) * term(frame) - alpha * term(frame - 1);
    assert!(
        close(reactions[0], expected, 1e-9),
        "固定端 HHT 反力 {} 应为 (1+α)T_n−αT_(n−1) = {}",
        reactions[0],
        expected
    );

    // 旧调用缺少 alpha：明确报错，绝不回退到瞬时平衡。
    let missing_alpha = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind": "nonlinear-transient",
            "displacements": disp[frame * 2..(frame + 1) * 2].to_vec(),
            "velocities": vel[frame * 2..(frame + 1) * 2].to_vec(),
            "time": time[frame],
            "previousState": state_frame(
                &state_frames,
                &state_ids,
                &state_value_offsets,
                &state_values,
                frame,
            ),
            "rayleighMass": rayleigh_mass,
            "rayleighStiffness": rayleigh_stiffness,
        })),
    );
    assert_eq!(missing_alpha["type"], "error", "{missing_alpha}");
    assert_eq!(missing_alpha["code"], "invalid_options", "{missing_alpha}");

    // alpha ≠ 0 且非首帧缺少上一帧历史：明确报错。
    let missing_history = solve(
        &mut session,
        &model_id,
        "step-recovery",
        Some(json!({
            "kind": "nonlinear-transient",
            "displacements": disp[frame * 2..(frame + 1) * 2].to_vec(),
            "velocities": vel[frame * 2..(frame + 1) * 2].to_vec(),
            "time": time[frame],
            "previousState": state_frame(
                &state_frames,
                &state_ids,
                &state_value_offsets,
                &state_values,
                frame,
            ),
            "rayleighMass": rayleigh_mass,
            "rayleighStiffness": rayleigh_stiffness,
            "alpha": alpha,
        })),
    );
    assert_eq!(missing_history["type"], "error", "{missing_history}");
    assert_eq!(
        missing_history["code"], "invalid_options",
        "{missing_history}"
    );
}

/// F3-H3 / F3-M5 / F3-L1:
/// 1. `query("shell-stresses")` 支持 `arc-length`（默认末态与 `stepIndex`）并拒绝 `frameIndex`；
/// 2. `query` 对 `steady-state` / `modal` / `step-recovery-batch` 显式返回 `invalid_query`；
/// 3. `query("catenary")` 复用 `step-recovery` 的 `meta.loadFactor`（不再写死 1.0）；
/// 4. 资源上限（`catenaryPointsPerElement` / `pointsPerElement` / `step-recovery-batch` 项数）显式拒绝。
#[test]
fn query_source_allowlist_arclength_shell_stresses_and_resource_bounds() {
    let send = |session: &mut Session, req: Value| session.handle_line(&req.to_string()).0;

    // 1. 壳模型：arc-length + shell-stresses（末态与 stepIndex），并检查 steady-state 被拒
    let shell_ops = vec![
        json!({"op": "addNode", "args": {"id": 1, "x": 0.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 2, "x": 1.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 3, "x": 1.0, "y": 1.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 4, "x": 0.0, "y": 1.0, "z": 0.0}}),
        json!({"op": "addShell4Corotational", "args": {
            "id": 1, "nodes": [1, 2, 3, 4],
            "e": 200e9, "nu": 0.3, "thickness": 0.05, "density": 1000.0
        }}),
        json!({"op": "fixNode", "args": {"node": 1, "comps": [0, 1, 2, 3, 4, 5]}}),
        json!({"op": "fixNode", "args": {"node": 4, "comps": [0, 1, 2, 3, 4, 5]}}),
        json!({"op": "addLoad", "args": {"node": 2, "comp": 2, "value": 5.0e3}}),
        json!({"op": "addLoad", "args": {"node": 3, "comp": 2, "value": 5.0e3}}),
    ];
    let (mut session, shell_id, _) = build_model(6, None, "model", shell_ops);

    let arc = solve(
        &mut session,
        &shell_id,
        "arc-length",
        Some(json!({"maxSteps": 3, "psi": 0.25})),
    );
    assert_eq!(arc["type"], "result.open", "{arc}");
    let arc_res_id = arc["resultId"].as_str().unwrap().to_string();

    // 默认（末态）查询 arc-length 的 shell-stresses 必须成功
    let q_final = send(
        &mut session,
        json!({
            "type": "query",
            "modelId": shell_id,
            "fromResultId": arc_res_id,
            "kind": "shell-stresses"
        }),
    );
    assert_eq!(q_final["type"], "result.open", "{q_final}");

    // 按路径点 stepIndex 查询 arc-length 的 shell-stresses 必须成功
    let q_step = send(
        &mut session,
        json!({
            "type": "query",
            "modelId": shell_id,
            "fromResultId": arc_res_id,
            "kind": "shell-stresses",
            "args": {"stepIndex": 1}
        }),
    );
    assert_eq!(q_step["type"], "result.open", "{q_step}");
    // 末态应力与 stepIndex=1 不同（载荷因子增大）
    let top_final = read_f64(&mut session, &q_final, "sigmaTop");
    let top_step1 = read_f64(&mut session, &q_step, "sigmaTop");
    assert_ne!(top_final, top_step1);

    // arc-length 拒绝 frameIndex
    let q_bad_frame = send(
        &mut session,
        json!({
            "type": "query",
            "modelId": shell_id,
            "fromResultId": arc_res_id,
            "kind": "shell-stresses",
            "args": {"frameIndex": 1}
        }),
    );
    assert_eq!(q_bad_frame["type"], "error", "{q_bad_frame}");
    assert_eq!(q_bad_frame["code"], "invalid_query", "{q_bad_frame}");

    // steady-state 结果（含 1 个频率时 displacements 长度恰好等于 n_dofs）必须被 query 拒绝
    let ss = solve(
        &mut session,
        &shell_id,
        "steady-state",
        Some(json!({"frequencies": [1.0]})),
    );
    assert_eq!(ss["type"], "result.open", "{ss}");
    let ss_res_id = ss["resultId"].as_str().unwrap().to_string();
    let q_ss = send(
        &mut session,
        json!({
            "type": "query",
            "modelId": shell_id,
            "fromResultId": ss_res_id,
            "kind": "shell-stresses"
        }),
    );
    assert_eq!(q_ss["type"], "error", "{q_ss}");
    assert_eq!(q_ss["code"], "invalid_query", "{q_ss}");

    // 2. 悬链线模型：step-recovery 在中间步 λ=0.5 后的 query("catenary") 必须按 λ=0.5 算张力
    let cat_ops = vec![
        json!({"op": "addNode", "args": {"id": 1, "x": 0.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 2, "x": 10.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 3, "x": 20.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addCatenaryCable", "args": {
            "id": 1, "n1": 1, "n2": 2, "e": 150e9, "a": 1.0e-3,
            "unstressedLength": 9.99, "wx": 0.0, "wy": -1000.0, "wz": 0.0
        }}),
        json!({"op": "addCatenaryCable", "args": {
            "id": 2, "n1": 2, "n2": 3, "e": 150e9, "a": 1.0e-3,
            "unstressedLength": 9.99, "wx": 0.0, "wy": -1000.0, "wz": 0.0
        }}),
        json!({"op": "fixNode", "args": {"node": 1, "comps": [0, 1]}}),
        json!({"op": "fixNode", "args": {"node": 3, "comps": [0, 1]}}),
    ];
    let (mut cat_session, cat_id, _) = build_model(2, Some(2), "model", cat_ops);
    let cat_nl = solve(
        &mut cat_session,
        &cat_id,
        "nonlinear",
        Some(json!({"loadSteps": 4})),
    );
    assert_eq!(cat_nl["type"], "result.open", "{cat_nl}");
    let step_disp = read_f64(&mut cat_session, &cat_nl, "stepDisplacements");
    let step_lam = read_f64(&mut cat_session, &cat_nl, "stepLoadFactors");
    let st_frames = read_u32(&mut cat_session, &cat_nl, "stepStateFrameOffsets");
    let st_ids = read_u32(&mut cat_session, &cat_nl, "stepStateElementIds");
    let st_voff = read_u32(&mut cat_session, &cat_nl, "stepStateValueOffsets");
    let st_vals = read_f64(&mut cat_session, &cat_nl, "stepStateValues");
    let ndof = 6;
    let step = 1; // λ = 0.5
    let rec = solve(
        &mut cat_session,
        &cat_id,
        "step-recovery",
        Some(json!({
            "kind": "nonlinear-static",
            "displacements": step_disp[step * ndof..(step + 1) * ndof].to_vec(),
            "loadFactor": step_lam[step],
            "initialState": state_frame(&st_frames, &st_ids, &st_voff, &st_vals, 0),
            "previousState": state_frame(&st_frames, &st_ids, &st_voff, &st_vals, step),
        })),
    );
    assert_eq!(rec["type"], "result.open", "{rec}");
    let embedded_t1 = read_f64(&mut cat_session, &rec, "catenaryForces.tension1");
    let rec_res_id = rec["resultId"].as_str().unwrap().to_string();
    let queried_cat = send(
        &mut cat_session,
        json!({
            "type": "query",
            "modelId": cat_id,
            "fromResultId": rec_res_id,
            "kind": "catenary"
        }),
    );
    assert_eq!(queried_cat["type"], "result.open", "{queried_cat}");
    let queried_t1 = read_f64(&mut cat_session, &queried_cat, "tension1");
    assert_eq!(embedded_t1.len(), queried_t1.len());
    for (a, b) in embedded_t1.iter().zip(queried_t1.iter()) {
        assert!(
            (a - b).abs() <= 1e-10 * a.abs().max(1.0),
            "step-recovery 的 catenary 查询必须复用 meta.loadFactor: {a} vs {b}"
        );
    }

    // 3. 超大 catenaryPointsPerElement / pointsPerElement / step-recovery-batch 上限被显式拒绝
    let bad_pts = solve(
        &mut cat_session,
        &cat_id,
        "step-recovery",
        Some(json!({
            "kind": "nonlinear-static",
            "displacements": step_disp[step * ndof..(step + 1) * ndof].to_vec(),
            "loadFactor": step_lam[step],
            "initialState": state_frame(&st_frames, &st_ids, &st_voff, &st_vals, 0),
            "previousState": state_frame(&st_frames, &st_ids, &st_voff, &st_vals, step),
            "catenaryPointsPerElement": 100_000,
        })),
    );
    assert_eq!(bad_pts["type"], "error", "{bad_pts}");
    assert_eq!(bad_pts["code"], "invalid_options", "{bad_pts}");

    let bad_shape = send(
        &mut cat_session,
        json!({
            "type": "query",
            "modelId": cat_id,
            "fromResultId": rec_res_id,
            "kind": "catenary-shape",
            "args": {"catenaryElementIds": [1], "pointsPerElement": 100_000}
        }),
    );
    assert_eq!(bad_shape["type"], "error", "{bad_shape}");
    assert_eq!(bad_shape["code"], "invalid_query", "{bad_shape}");

    let huge_batch = solve(
        &mut cat_session,
        &cat_id,
        "step-recovery-batch",
        Some(json!({"requests": vec![json!({}); 4097]})),
    );
    assert_eq!(huge_batch["type"], "error", "{huge_batch}");
    assert_eq!(huge_batch["code"], "resource_limit", "{huge_batch}");
}

/// F3-M6 & F3-M7:
/// 1. 混合 `hex8` + `hex8-tl` 模型上 `query("solid-stresses")` 显式报告 `meta.skippedElementIds/Kinds/Reasons`；
/// 2. `step-recovery` 对跨 `kind` 无关选项字段统一返回 `invalid_options`。
#[test]
fn solid_stress_query_reports_hex8_tl_skipped_and_step_recovery_rejects_cross_kind_options() {
    let send = |session: &mut Session, req: Value| session.handle_line(&req.to_string()).0;

    // 1. hex8-tl 非线性求解后 query("solid-stresses") 必须显式报告 skippedElementIds/Kinds/Reasons
    let mut ops = Vec::new();
    let pts = [
        (1, 0.0, 0.0, 0.0),
        (2, 1.0, 0.0, 0.0),
        (3, 1.0, 1.0, 0.0),
        (4, 0.0, 1.0, 0.0),
        (5, 0.0, 0.0, 1.0),
        (6, 1.0, 0.0, 1.0),
        (7, 1.0, 1.0, 1.0),
        (8, 0.0, 1.0, 1.0),
    ];
    for (id, x, y, z) in pts {
        ops.push(json!({"op": "addNode", "args": {"id": id, "x": x, "y": y, "z": z}}));
    }
    ops.push(json!({"op": "addHex8TL", "args": {
        "id": 2, "nodes": [1, 2, 3, 4, 5, 6, 7, 8], "e": 200e9, "nu": 0.3, "density": 0.0
    }}));
    for n in 1..=4u32 {
        ops.push(json!({"op": "fixNode", "args": {"node": n, "comps": [0, 1, 2]}}));
    }
    for n in 5..=8u32 {
        ops.push(json!({"op": "addLoad", "args": {"node": n, "comp": 2, "value": 1000.0}}));
    }
    let (mut session, model_id, _) = build_model(3, None, "model", ops);
    let nl = solve(
        &mut session,
        &model_id,
        "nonlinear",
        Some(json!({"loadSteps": 2})),
    );
    assert_eq!(nl["type"], "result.open", "{nl}");
    let nl_res_id = nl["resultId"].as_str().unwrap().to_string();
    let q = send(
        &mut session,
        json!({
            "type": "query",
            "modelId": model_id,
            "fromResultId": nl_res_id,
            "kind": "solid-stresses"
        }),
    );
    assert_eq!(q["type"], "result.open", "{q}");
    assert_eq!(q["meta"]["kinds"], json!([]));
    assert_eq!(q["meta"]["skippedElementIds"], json!([2]));
    assert_eq!(q["meta"]["skippedKinds"], json!(["hex8-tl"]));
    let reasons = q["meta"]["skippedReasons"].as_array().unwrap();
    assert_eq!(reasons.len(), 1);
    assert!(reasons[0].as_str().unwrap().contains("hex8-tl"));

    // 2. step-recovery 跨 kind 无关选项字段显式拒绝
    let empty_state = json!({"elementIds": [], "valueOffsets": [0], "values": []});
    let zero_u = vec![0.0; 24];
    for bad_opts in [
        // nonlinear-static 带 alpha
        json!({
            "kind": "nonlinear-static",
            "displacements": zero_u,
            "loadFactor": 1.0,
            "initialState": empty_state,
            "previousState": empty_state,
            "alpha": -0.05,
        }),
        // arc-length 带 catenaryPointsPerElement
        json!({
            "kind": "arc-length",
            "displacements": zero_u,
            "loadFactor": 1.0,
            "initialState": empty_state,
            "previousState": empty_state,
            "catenaryPointsPerElement": 11,
        }),
        // transient 带 loadFactor
        json!({
            "kind": "transient",
            "displacements": zero_u,
            "velocities": zero_u,
            "time": 0.1,
            "loadFactor": 1.0,
        }),
        // nonlinear-transient 带 initialState
        json!({
            "kind": "nonlinear-transient",
            "displacements": zero_u,
            "velocities": zero_u,
            "time": 0.1,
            "previousState": empty_state,
            "initialState": empty_state,
            "alpha": 0.0,
        }),
    ] {
        let err = solve(&mut session, &model_id, "step-recovery", Some(bad_opts));
        assert_eq!(err["type"], "error", "{err}");
        assert_eq!(err["code"], "invalid_options", "{err}");
        assert!(
            err["message"]
                .as_str()
                .unwrap()
                .contains("不接受无关选项字段"),
            "{err}"
        );
    }

    // staged 程序上的 step-recovery 也拒绝无关选项字段（例如 time）
    let staged_ops = vec![
        json!({"op": "beginStage", "args": {"gravity": 0.0}}),
        json!({"op": "addNode", "args": {"id": 1, "x": 0.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addNode", "args": {"id": 2, "x": 1.0, "y": 0.0, "z": 0.0}}),
        json!({"op": "addTruss", "args": {"id": 1, "n1": 1, "n2": 2, "e": 200e9, "a": 0.01}}),
        json!({"op": "fixNode", "args": {"node": 1, "comps": [0]}}),
    ];
    let (mut s_session, staged_id, _) = build_model(1, None, "staged", staged_ops);
    let bad_staged = solve(
        &mut s_session,
        &staged_id,
        "step-recovery",
        Some(json!({
            "kind": "staged",
            "stage": 0,
            "loadFactor": 1.0,
            "displacements": [0.0, 0.0],
            "previousState": empty_state,
            "uAct": empty_state,
            "time": 0.5,
        })),
    );
    assert_eq!(bad_staged["type"], "error", "{bad_staged}");
    assert_eq!(bad_staged["code"], "invalid_options", "{bad_staged}");
    assert!(
        bad_staged["message"]
            .as_str()
            .unwrap()
            .contains("不接受无关选项字段"),
        "{bad_staged}"
    );
}
