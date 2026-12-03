//! End-to-end integration tests for `femrs --sidecar` NDJSON protocol.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{json, Value};

fn spawn_sidecar() -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    let bin = env!("CARGO_BIN_EXE_femrs");
    let mut child = Command::new(bin)
        .arg("--sidecar")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn femrs --sidecar");
    let stdin = child.stdin.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    (child, stdin, stdout)
}

fn read_json_line(reader: &mut BufReader<std::process::ChildStdout>) -> Value {
    let mut line = String::new();
    let n = reader.read_line(&mut line).expect("read stdout line");
    assert!(n > 0, "unexpected EOF from femrs --sidecar");
    serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON line: {line:?} ({e})"))
}

fn send_json_line(stdin: &mut std::process::ChildStdin, v: &Value) {
    writeln!(stdin, "{}", serde_json::to_string(v).unwrap()).expect("write stdin line");
    stdin.flush().expect("flush stdin");
}

#[test]
fn sidecar_handshake_ping_linear_and_shutdown() {
    let (mut child, mut stdin, mut stdout) = spawn_sidecar();

    // 1. Ready handshake
    let ready = read_json_line(&mut stdout);
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 1);
    assert!(ready["threads"].as_u64().unwrap() >= 1);

    // 2. Ping / Pong
    send_json_line(&mut stdin, &json!({ "type": "ping", "id": "p1" }));
    let pong = read_json_line(&mut stdout);
    assert_eq!(pong["type"], "pong");
    assert_eq!(pong["id"], "p1");

    // 3. Linear truss analytical benchmark: u = F*L / (E*A) = 1000*5 / (200e9*0.01) = 2.5e-6
    let req = json!({
        "type": "solve",
        "id": "truss-1",
        "analysis": "linear",
        "options": { "solver": "ldlt" },
        "model": {
            "ndf": 1,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [5.0, 0.0, 0.0] }
            ],
            "elements": [
                { "kind": "truss", "id": 1, "nodes": [1, 2], "e": 200e9, "a": 0.01, "dim": 1 }
            ],
            "restraints": [
                { "node": 1, "dofs": [0] }
            ]
        },
        "loads": [
            { "node": 2, "dof": 0, "value": 1000.0 }
        ]
    });
    send_json_line(&mut stdin, &req);
    let resp = read_json_line(&mut stdout);
    assert_eq!(resp["type"], "result");
    assert_eq!(resp["id"], "truss-1");
    assert_eq!(resp["analysis"], "linear");
    let u2 = resp["payload"]["displacements"][1].as_f64().unwrap();
    let analytic = 1000.0 * 5.0 / (200e9 * 0.01);
    assert!(
        (u2 - analytic).abs() / analytic < 1e-12,
        "u2={u2}, analytic={analytic}"
    );
    let r1 = resp["payload"]["reactions"][0].as_f64().unwrap();
    assert!((r1 + 1000.0).abs() < 1e-9, "r1={r1}");

    // 4. Shutdown cleanly
    send_json_line(&mut stdin, &json!({ "type": "shutdown", "id": "bye-1" }));
    let bye = read_json_line(&mut stdout);
    assert_eq!(bye["type"], "bye");
    assert_eq!(bye["id"], "bye-1");

    let status = child.wait().expect("wait sidecar exit");
    assert!(status.success(), "sidecar exited with {status}");
}

#[test]
fn sidecar_parallel_batch_solve_preserves_order_and_accuracy() {
    let (mut child, mut stdin, mut stdout) = spawn_sidecar();
    let _ready = read_json_line(&mut stdout);

    let jobs: Vec<Value> = (1..=8)
        .map(|k| {
            let force = (k as f64) * 1000.0;
            json!({
                "id": format!("case-{k}"),
                "analysis": "linear",
                "model": {
                    "ndf": 1,
                    "nodes": [
                        { "id": 1, "coords": [0.0, 0.0, 0.0] },
                        { "id": 2, "coords": [4.0, 0.0, 0.0] }
                    ],
                    "elements": [
                        { "kind": "truss", "id": 1, "nodes": [1, 2], "e": 200e9, "a": 0.01, "dim": 1 }
                    ],
                    "restraints": [
                        { "node": 1, "dofs": [0] }
                    ]
                },
                "loads": [
                    { "node": 2, "dof": 0, "value": force }
                ]
            })
        })
        .collect();

    send_json_line(
        &mut stdin,
        &json!({
            "type": "batch_solve",
            "id": "batch-1",
            "max_threads": 4,
            "jobs": jobs
        }),
    );

    let resp = read_json_line(&mut stdout);
    assert_eq!(resp["type"], "batch_result");
    assert_eq!(resp["id"], "batch-1");
    let results = resp["results"].as_array().unwrap();
    assert_eq!(results.len(), 8);
    for (idx, item) in results.iter().enumerate() {
        let k = idx + 1;
        assert_eq!(item["type"], "result");
        assert_eq!(item["id"], format!("case-{k}"));
        let u2 = item["payload"]["displacements"][1].as_f64().unwrap();
        let expected = (k as f64) * 1000.0 * 4.0 / (200e9 * 0.01);
        assert!(
            (u2 - expected).abs() / expected < 1e-12,
            "case {k}: u2={u2}, expected={expected}"
        );
    }

    drop(stdin);
    let status = child.wait().expect("wait sidecar exit on EOF");
    assert!(status.success());
}

#[test]
fn sidecar_handles_errors_without_crashing() {
    let (mut child, mut stdin, mut stdout) = spawn_sidecar();
    let _ready = read_json_line(&mut stdout);

    // 1. Malformed JSON
    writeln!(stdin, "{{not valid json").unwrap();
    stdin.flush().unwrap();
    let err1 = read_json_line(&mut stdout);
    assert_eq!(err1["type"], "error");
    assert_eq!(err1["code"], "invalid_json");

    // 2. Unsupported analysis type
    send_json_line(
        &mut stdin,
        &json!({
            "type": "solve",
            "id": "bad-analysis",
            "analysis": "nonexistent",
            "model": {
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }]
            }
        }),
    );
    let err2 = read_json_line(&mut stdout);
    assert_eq!(err2["type"], "error");
    assert_eq!(err2["id"], "bad-analysis");
    assert_eq!(err2["code"], "unsupported_analysis");

    // 3. Sidecar is still alive and responsive
    send_json_line(&mut stdin, &json!({ "type": "ping", "id": "still-alive" }));
    let pong = read_json_line(&mut stdout);
    assert_eq!(pong["type"], "pong");
    assert_eq!(pong["id"], "still-alive");

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn sidecar_modal_buckling_pdelta_and_bench() {
    let (mut child, mut stdin, mut stdout) = spawn_sidecar();
    let _ready = read_json_line(&mut stdout);

    // 2D cantilever column (4 elements of 1m = 4m, fixed at node 1)
    let cantilever = json!({
        "ndf": 3,
        "nodes": [
            { "id": 1, "coords": [0.0, 0.0, 0.0] },
            { "id": 2, "coords": [0.0, 1.0, 0.0] },
            { "id": 3, "coords": [0.0, 2.0, 0.0] },
            { "id": 4, "coords": [0.0, 3.0, 0.0] },
            { "id": 5, "coords": [0.0, 4.0, 0.0] }
        ],
        "elements": [
            { "kind": "frame2d", "id": 1, "nodes": [1, 2], "e": 200e9, "a": 0.01, "iz": 1e-4 },
            { "kind": "frame2d", "id": 2, "nodes": [2, 3], "e": 200e9, "a": 0.01, "iz": 1e-4 },
            { "kind": "frame2d", "id": 3, "nodes": [3, 4], "e": 200e9, "a": 0.01, "iz": 1e-4 },
            { "kind": "frame2d", "id": 4, "nodes": [4, 5], "e": 200e9, "a": 0.01, "iz": 1e-4 }
        ],
        "restraints": [
            { "node": 1, "dofs": [0, 1, 2] }
        ],
        "masses": [
            { "node": 2, "dof": 0, "mass": 100.0 },
            { "node": 3, "dof": 0, "mass": 100.0 },
            { "node": 4, "dof": 0, "mass": 100.0 },
            { "node": 5, "dof": 0, "mass": 100.0 }
        ]
    });

    // 1. Modal
    send_json_line(
        &mut stdin,
        &json!({
            "type": "solve",
            "id": "modal-1",
            "analysis": "modal",
            "options": { "numModes": 2 },
            "model": cantilever
        }),
    );
    let modal = read_json_line(&mut stdout);
    assert_eq!(modal["type"], "result");
    assert_eq!(modal["payload"]["converged"], true);
    let freqs = modal["payload"]["frequenciesHz"].as_array().unwrap();
    assert_eq!(freqs.len(), 2);
    assert!(freqs[0].as_f64().unwrap() > 0.0);

    // 2. Buckling (axial compression at tip)
    send_json_line(
        &mut stdin,
        &json!({
            "type": "solve",
            "id": "buckling-1",
            "analysis": "buckling",
            "options": { "numModes": 1 },
            "model": cantilever,
            "loads": [
                { "node": 5, "dof": 1, "value": -1000.0 }
            ]
        }),
    );
    let buckling = read_json_line(&mut stdout);
    assert_eq!(buckling["type"], "result");
    let lambda = buckling["payload"]["loadFactors"][0].as_f64().unwrap();
    // Euler critical load for cantilever: pi^2 * E * I / (4 * L^2) = pi^2 * 2e7 / 64 ≈ 3.084e6 N -> factor ≈ 3084
    let euler_factor = std::f64::consts::PI.powi(2) * 200e9 * 1e-4 / (4.0 * 16.0) / 1000.0;
    assert!(
        (lambda - euler_factor).abs() / euler_factor < 0.02,
        "lambda={lambda}, euler={euler_factor}"
    );

    // 3. P-Delta (compression + lateral tip force)
    send_json_line(
        &mut stdin,
        &json!({
            "type": "solve",
            "id": "pdelta-1",
            "analysis": "pdelta",
            "model": cantilever,
            "loads": [
                { "node": 5, "dof": 1, "value": -100_000.0 },
                { "node": 5, "dof": 0, "value": 1000.0 }
            ]
        }),
    );
    let pdelta = read_json_line(&mut stdout);
    assert_eq!(pdelta["type"], "result");
    assert_eq!(pdelta["payload"]["converged"], true);
    assert!(pdelta["payload"]["displacements"][12].as_f64().unwrap() > 0.0);

    // 4. Native bench via sidecar
    send_json_line(
        &mut stdin,
        &json!({ "type": "bench", "id": "bench-1", "kind": "truss-chain", "n": 200 }),
    );
    let bench = read_json_line(&mut stdout);
    assert_eq!(bench["type"], "bench_result");
    assert_eq!(bench["dofs"], 200);

    drop(stdin);
    assert!(child.wait().unwrap().success());
}
