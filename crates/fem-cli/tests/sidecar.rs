//! End-to-end integration tests for `femrs --sidecar` NDJSON protocol and CLI flags.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const IO_TIMEOUT: Duration = Duration::from_secs(10);

struct SidecarChild {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    rx: mpsc::Receiver<std::io::Result<Option<String>>>,
    _reader_thread: Option<std::thread::JoinHandle<()>>,
}

impl SidecarChild {
    fn spawn() -> Self {
        let bin = env!("CARGO_BIN_EXE_femrs");
        let mut child = Command::new(bin)
            .arg("--sidecar")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn femrs --sidecar");

        let stdin = child.stdin.take().expect("sidecar stdin");
        let stdout = child.stdout.take().expect("sidecar stdout");
        let (tx, rx) = mpsc::channel();
        let reader_thread = std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = tx.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Ok(Some(line))).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });

        Self {
            child: Some(child),
            stdin: Some(stdin),
            rx,
            _reader_thread: Some(reader_thread),
        }
    }

    fn send_raw_line(&mut self, line: &str) {
        let stdin = self.stdin.as_mut().expect("stdin already closed");
        writeln!(stdin, "{line}").expect("write raw stdin line");
        stdin.flush().expect("flush stdin");
    }

    fn send_json(&mut self, v: &Value) {
        self.send_raw_line(&serde_json::to_string(v).unwrap());
    }

    fn read_json(&mut self) -> Value {
        let msg = self
            .rx
            .recv_timeout(IO_TIMEOUT)
            .unwrap_or_else(|e| panic!("timed out waiting for sidecar stdout line ({e})"));
        let line = msg
            .expect("read stdout line")
            .expect("unexpected EOF from femrs --sidecar");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON line: {line:?} ({e})"))
    }

    fn expect_eof(&mut self) {
        let msg = self
            .rx
            .recv_timeout(IO_TIMEOUT)
            .unwrap_or_else(|e| panic!("timed out waiting for sidecar stdout EOF ({e})"));
        match msg {
            Ok(None) => {}
            Ok(Some(extra)) => panic!("expected EOF, got unexpected trailing line: {extra:?}"),
            Err(e) => panic!("stdout read error while expecting EOF: {e}"),
        }
    }

    fn close_stdin_and_wait(mut self) -> ExitStatus {
        drop(self.stdin.take());
        self.wait_with_timeout()
    }

    fn wait_with_timeout(&mut self) -> ExitStatus {
        let mut child = self.child.take().expect("child already waited");
        let deadline = Instant::now() + IO_TIMEOUT;
        loop {
            match child.try_wait().expect("try_wait sidecar") {
                Some(status) => return status,
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("sidecar did not exit within {IO_TIMEOUT:?}");
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

impl Drop for SidecarChild {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            if let Ok(None) = child.try_wait() {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
    }
}

fn truss_solve_job(id: &str, force: f64, length: f64, solver: Option<&str>) -> Value {
    let mut job = json!({
        "id": id,
        "analysis": "linear",
        "model": {
            "ndf": 1,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [length, 0.0, 0.0] }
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
    });
    if let Some(s) = solver {
        job["options"] = json!({ "solver": s });
    }
    job
}

#[test]
fn sidecar_handshake_ping_linear_and_shutdown() {
    let mut proc = SidecarChild::spawn();

    // 1. Ready handshake fields
    let ready = proc.read_json();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 1);
    assert!(!ready["kernelVersion"].as_str().unwrap().is_empty());
    assert!(ready["pid"].as_u64().unwrap() > 0);
    assert!(ready["threads"].as_u64().unwrap() >= 1);

    // 2. Ping / Pong
    proc.send_json(&json!({ "type": "ping", "id": "p1" }));
    let pong = proc.read_json();
    assert_eq!(pong["type"], "pong");
    assert_eq!(pong["id"], "p1");
    assert_eq!(pong["kernelVersion"], ready["kernelVersion"]);

    // 3. Linear truss analytical benchmark: u = F*L / (E*A) = 1000*5 / (200e9*0.01) = 2.5e-6
    let mut req = truss_solve_job("truss-1", 1000.0, 5.0, Some("ldlt"));
    req["type"] = json!("solve");
    proc.send_json(&req);
    let resp = proc.read_json();
    assert_eq!(resp["type"], "result");
    assert_eq!(resp["id"], "truss-1");
    assert_eq!(resp["analysis"], "linear");
    assert!(resp["timingMs"].as_f64().unwrap() >= 0.0);
    let u2 = resp["payload"]["displacements"][1].as_f64().unwrap();
    let analytic = 1000.0 * 5.0 / (200e9 * 0.01);
    assert!(
        (u2 - analytic).abs() / analytic < 1e-12,
        "u2={u2}, analytic={analytic}"
    );
    let r1 = resp["payload"]["reactions"][0].as_f64().unwrap();
    assert!((r1 + 1000.0).abs() < 1e-9, "r1={r1}");

    // 4. Shutdown cleanly & ignore trailing requests after shutdown
    proc.send_json(&json!({ "type": "shutdown", "id": "bye-1" }));
    let bye = proc.read_json();
    assert_eq!(bye["type"], "bye");
    assert_eq!(bye["id"], "bye-1");

    // Process exits cleanly after shutdown without emitting trailing responses
    proc.expect_eof();
    let status = proc.close_stdin_and_wait();
    assert!(status.success(), "sidecar exited with {status}");
}

#[test]
fn sidecar_ignores_trailing_requests_sent_with_shutdown() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    // Write shutdown + trailing ping in one buffer before sidecar reads the second line
    let batch_input =
        "{\"type\":\"shutdown\",\"id\":\"s1\"}\n{\"type\":\"ping\",\"id\":\"after-shutdown\"}\n";
    {
        let stdin = proc.stdin.as_mut().unwrap();
        stdin.write_all(batch_input.as_bytes()).unwrap();
        stdin.flush().unwrap();
    }

    let bye = proc.read_json();
    assert_eq!(bye["type"], "bye");
    assert_eq!(bye["id"], "s1");

    proc.expect_eof();
    let status = proc.close_stdin_and_wait();
    assert!(status.success(), "sidecar exited with {status}");
}

#[test]
fn sidecar_supports_frame3d_shell4_link_and_springs() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    // 1. Frame3D axial cantilever: u_x = F*L / (E*A) = 2000*4 / (200e9*0.01) = 4e-6
    proc.send_json(&json!({
        "type": "solve",
        "id": "frame3d-1",
        "analysis": "linear",
        "model": {
            "ndf": 6,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [4.0, 0.0, 0.0] }
            ],
            "elements": [
                {
                    "kind": "frame3d",
                    "id": 1,
                    "nodes": [1, 2],
                    "e": 200e9,
                    "nu": 0.3,
                    "a": 0.01,
                    "iy": 1e-4,
                    "iz": 1e-4,
                    "j": 2e-4
                }
            ],
            "restraints": [
                { "node": 1, "dofs": [0, 1, 2, 3, 4, 5] }
            ]
        },
        "loads": [
            { "node": 2, "dof": 0, "value": 2000.0 },
            { "node": 2, "dof": 1, "value": 500.0 }
        ]
    }));
    let f3d = proc.read_json();
    assert_eq!(f3d["type"], "result");
    assert_eq!(f3d["payload"]["ndf"], 6);
    let disp_f3d = f3d["payload"]["displacements"].as_array().unwrap();
    assert_eq!(disp_f3d.len(), 12);
    let ux_f3d = disp_f3d[6].as_f64().unwrap();
    let uy_f3d = disp_f3d[7].as_f64().unwrap();
    let expect_ux = 2000.0 * 4.0 / (200e9 * 0.01);
    assert!(
        (ux_f3d - expect_ux).abs() / expect_ux < 1e-10,
        "ux={ux_f3d}"
    );
    assert!(uy_f3d > 0.0, "uy={uy_f3d}");
    let rx_f3d = f3d["payload"]["reactions"][0].as_f64().unwrap();
    assert!((rx_f3d + 2000.0).abs() < 1e-7, "rx={rx_f3d}");

    // 2. Shell4 cantilever plate under transverse tip load (Z)
    proc.send_json(&json!({
        "type": "solve",
        "id": "shell4-1",
        "analysis": "linear",
        "model": {
            "ndf": 6,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [2.0, 0.0, 0.0] },
                { "id": 3, "coords": [2.0, 1.0, 0.0] },
                { "id": 4, "coords": [0.0, 1.0, 0.0] }
            ],
            "elements": [
                { "kind": "shell4", "id": 1, "nodes": [1, 2, 3, 4], "e": 210e9, "nu": 0.3, "thickness": 0.05 }
            ],
            "restraints": [
                { "node": 1, "dofs": [0, 1, 2, 3, 4, 5] },
                { "node": 4, "dofs": [0, 1, 2, 3, 4, 5] }
            ]
        },
        "loads": [
            { "node": 2, "dof": 2, "value": 1000.0 },
            { "node": 3, "dof": 2, "value": 1000.0 }
        ]
    }));
    let sh4 = proc.read_json();
    assert_eq!(sh4["type"], "result");
    let disp_sh4 = sh4["payload"]["displacements"].as_array().unwrap();
    assert_eq!(disp_sh4.len(), 24);
    assert!(disp_sh4[6 + 2].as_f64().unwrap() > 0.0);
    assert!(disp_sh4[2 * 6 + 2].as_f64().unwrap() > 0.0);
    let react_sh4 = sh4["payload"]["reactions"].as_array().unwrap();
    let rz_sum = react_sh4[2].as_f64().unwrap() + react_sh4[3 * 6 + 2].as_f64().unwrap();
    assert!((rz_sum + 2000.0).abs() < 1e-6, "rz_sum={rz_sum}");

    // 3. Link element + ModelSpec.springs
    // Node 1 fixed, Node 2 connected via Link (kx=1000) + Spring (kx=500) => keff=1500, F=1500 => ux=1.0
    proc.send_json(&json!({
        "type": "solve",
        "id": "link-spring-1",
        "analysis": "linear",
        "model": {
            "ndf": 6,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [0.0, 0.0, 0.0] }
            ],
            "elements": [
                { "kind": "link", "id": 1, "nodes": [1, 2], "stiffness": [1000.0, 2000.0, 3000.0, 400.0, 500.0, 600.0] }
            ],
            "restraints": [
                { "node": 1, "dofs": [0, 1, 2, 3, 4, 5] }
            ],
            "springs": [
                { "node": 2, "dof": 0, "stiffness": 500.0 }
            ]
        },
        "loads": [
            { "node": 2, "dof": 0, "value": 1500.0 }
        ]
    }));
    let link_resp = proc.read_json();
    assert_eq!(link_resp["type"], "result");
    let ux_link = link_resp["payload"]["displacements"][6].as_f64().unwrap();
    assert!((ux_link - 1.0).abs() < 1e-12, "ux_link={ux_link}");

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}

#[test]
fn sidecar_solver_selection_and_invalid_options() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    let expected = 1000.0 * 5.0 / (200e9 * 0.01);
    for solver in ["direct", "lu", "ldlt", "amg", "amg-pcg", "iterative"] {
        let mut req = truss_solve_job(&format!("s-{solver}"), 1000.0, 5.0, Some(solver));
        req["type"] = json!("solve");
        proc.send_json(&req);
        let resp = proc.read_json();
        assert_eq!(resp["type"], "result", "solver={solver} resp={resp}");
        let u2 = resp["payload"]["displacements"][1].as_f64().unwrap();
        assert!(
            (u2 - expected).abs() / expected < 1e-8,
            "solver={solver}: u2={u2}, expected={expected}"
        );
    }

    // Unknown solver -> invalid_options
    let mut bad = truss_solve_job("s-bogus", 1000.0, 5.0, Some("bogus"));
    bad["type"] = json!("solve");
    proc.send_json(&bad);
    let err = proc.read_json();
    assert_eq!(err["type"], "error");
    assert_eq!(err["id"], "s-bogus");
    assert_eq!(err["code"], "invalid_options");

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}

#[test]
fn sidecar_batch_solve_modes_empty_sequential_default_and_partial_errors() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    // 1. Empty jobs: []
    proc.send_json(&json!({
        "type": "batch_solve",
        "id": "batch-empty",
        "jobs": []
    }));
    let empty_resp = proc.read_json();
    assert_eq!(empty_resp["type"], "batch_result");
    assert_eq!(empty_resp["id"], "batch-empty");
    assert_eq!(empty_resp["threads"], 1);
    assert_eq!(empty_resp["timingMs"], 0.0);
    assert_eq!(empty_resp["results"].as_array().unwrap().len(), 0);

    // 2. Sequential max_threads: Some(1)
    let seq_jobs: Vec<Value> = (1..=4)
        .map(|k| truss_solve_job(&format!("seq-{k}"), (k as f64) * 500.0, 4.0, None))
        .collect();
    proc.send_json(&json!({
        "type": "batch_solve",
        "id": "batch-seq",
        "max_threads": 1,
        "jobs": seq_jobs
    }));
    let seq_resp = proc.read_json();
    assert_eq!(seq_resp["type"], "batch_result");
    assert_eq!(seq_resp["threads"], 1);
    assert!(seq_resp["timingMs"].as_f64().unwrap() >= 0.0);
    let seq_results = seq_resp["results"].as_array().unwrap();
    assert_eq!(seq_results.len(), 4);
    for (i, item) in seq_results.iter().enumerate() {
        let k = i + 1;
        assert_eq!(item["type"], "result");
        assert_eq!(item["id"], format!("seq-{k}"));
        let u2 = item["payload"]["displacements"][1].as_f64().unwrap();
        let expected = (k as f64) * 500.0 * 4.0 / (200e9 * 0.01);
        assert!((u2 - expected).abs() / expected < 1e-12);
    }

    // 3. Default max_threads: None (omit field) + 4. Mixed valid & error jobs
    let mixed_jobs = vec![
        truss_solve_job("mix-ok-1", 1000.0, 4.0, None),
        json!({
            "id": "mix-bad-model",
            "analysis": "linear",
            "model": { "ndf": 0, "nodes": [] }
        }),
        json!({
            "id": "mix-bad-analysis",
            "analysis": "unknown_kind",
            "model": {
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }]
            }
        }),
        truss_solve_job("mix-ok-2", 2000.0, 4.0, None),
    ];
    proc.send_json(&json!({
        "type": "batch_solve",
        "id": "batch-mixed",
        "jobs": mixed_jobs
    }));
    let mix_resp = proc.read_json();
    assert_eq!(mix_resp["type"], "batch_result");
    assert_eq!(mix_resp["id"], "batch-mixed");
    assert!(mix_resp["threads"].as_u64().unwrap() >= 1);
    assert!(mix_resp["timingMs"].as_f64().unwrap() >= 0.0);
    let mix_results = mix_resp["results"].as_array().unwrap();
    assert_eq!(mix_results.len(), 4);
    assert_eq!(mix_results[0]["type"], "result");
    assert_eq!(mix_results[0]["id"], "mix-ok-1");
    assert_eq!(mix_results[1]["type"], "error");
    assert_eq!(mix_results[1]["id"], "mix-bad-model");
    assert_eq!(mix_results[1]["code"], "invalid_model");
    assert_eq!(mix_results[2]["type"], "error");
    assert_eq!(mix_results[2]["id"], "mix-bad-analysis");
    assert_eq!(mix_results[2]["code"], "unsupported_analysis");
    assert_eq!(mix_results[3]["type"], "result");
    assert_eq!(mix_results[3]["id"], "mix-ok-2");

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}

#[test]
fn sidecar_error_paths_blank_lines_and_solve_failures() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    // Blank / whitespace lines ignored cleanly
    proc.send_raw_line("");
    proc.send_raw_line("   \t   ");
    proc.send_json(&json!({ "type": "ping", "id": "after-blank" }));
    let pong = proc.read_json();
    assert_eq!(pong["type"], "pong");
    assert_eq!(pong["id"], "after-blank");

    // Malformed JSON -> invalid_json
    proc.send_raw_line("{not valid json");
    let err_malformed = proc.read_json();
    assert_eq!(err_malformed["type"], "error");
    assert_eq!(err_malformed["code"], "invalid_json");

    // Unknown command tag -> invalid_json
    proc.send_json(&json!({ "type": "unknown", "id": "u1" }));
    let err_unknown = proc.read_json();
    assert_eq!(err_unknown["type"], "error");
    assert_eq!(err_unknown["code"], "invalid_json");

    // Invalid model variants -> invalid_model
    let invalid_models = [
        (
            "bad-ndf-0",
            json!({ "ndf": 0, "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }] }),
        ),
        (
            "dup-node",
            json!({
                "ndf": 1,
                "nodes": [
                    { "id": 1, "coords": [0.0, 0.0, 0.0] },
                    { "id": 1, "coords": [1.0, 0.0, 0.0] }
                ]
            }),
        ),
        (
            "unknown-node-elem",
            json!({
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }],
                "elements": [{ "kind": "truss", "id": 1, "nodes": [1, 99], "e": 200e9, "a": 0.01, "dim": 1 }]
            }),
        ),
        (
            "unknown-node-restraint",
            json!({
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }],
                "restraints": [{ "node": 99, "dofs": [0] }]
            }),
        ),
        (
            "unknown-node-spring",
            json!({
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }],
                "springs": [{ "node": 99, "dof": 0, "stiffness": 100.0 }]
            }),
        ),
        (
            "unknown-node-mass",
            json!({
                "ndf": 1,
                "nodes": [{ "id": 1, "coords": [0.0, 0.0, 0.0] }],
                "masses": [{ "node": 99, "dof": 0, "mass": 10.0 }]
            }),
        ),
    ];
    for (id, model) in invalid_models {
        proc.send_json(&json!({
            "type": "solve",
            "id": id,
            "analysis": "linear",
            "model": model
        }));
        let resp = proc.read_json();
        assert_eq!(resp["type"], "error", "id={id} resp={resp}");
        assert_eq!(resp["id"], id);
        assert_eq!(resp["code"], "invalid_model", "id={id} resp={resp}");
    }

    // Singular / unrestrained model -> solve_failed
    proc.send_json(&json!({
        "type": "solve",
        "id": "singular-1",
        "analysis": "linear",
        "model": {
            "ndf": 1,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [5.0, 0.0, 0.0] }
            ],
            "elements": [
                { "kind": "truss", "id": 1, "nodes": [1, 2], "e": 200e9, "a": 0.01, "dim": 1 }
            ]
        },
        "loads": [{ "node": 2, "dof": 0, "value": 1000.0 }]
    }));
    let err_solve = proc.read_json();
    assert_eq!(err_solve["type"], "error");
    assert_eq!(err_solve["id"], "singular-1");
    assert_eq!(err_solve["code"], "solve_failed");

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}

#[test]
fn sidecar_modal_buckling_pdelta_and_bench_modes() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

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
    proc.send_json(&json!({
        "type": "solve",
        "id": "modal-1",
        "analysis": "modal",
        "options": { "numModes": 2 },
        "model": cantilever
    }));
    let modal = proc.read_json();
    assert_eq!(modal["type"], "result");
    assert_eq!(modal["payload"]["converged"], true);
    let freqs = modal["payload"]["frequenciesHz"].as_array().unwrap();
    assert_eq!(freqs.len(), 2);
    assert!(freqs[0].as_f64().unwrap() > 0.0);

    // 2. Buckling (axial compression at tip)
    proc.send_json(&json!({
        "type": "solve",
        "id": "buckling-1",
        "analysis": "buckling",
        "options": { "numModes": 1 },
        "model": cantilever,
        "loads": [
            { "node": 5, "dof": 1, "value": -1000.0 }
        ]
    }));
    let buckling = proc.read_json();
    assert_eq!(buckling["type"], "result");
    let lambda = buckling["payload"]["loadFactors"][0].as_f64().unwrap();
    let euler_factor = std::f64::consts::PI.powi(2) * 200e9 * 1e-4 / (4.0 * 16.0) / 1000.0;
    assert!(
        (lambda - euler_factor).abs() / euler_factor < 0.02,
        "lambda={lambda}, euler={euler_factor}"
    );

    // 3. P-Delta (compression + lateral tip force)
    proc.send_json(&json!({
        "type": "solve",
        "id": "pdelta-1",
        "analysis": "pdelta",
        "model": cantilever,
        "loads": [
            { "node": 5, "dof": 1, "value": -100_000.0 },
            { "node": 5, "dof": 0, "value": 1000.0 }
        ]
    }));
    let pdelta = proc.read_json();
    assert_eq!(pdelta["type"], "result");
    assert_eq!(pdelta["payload"]["converged"], true);
    assert!(pdelta["payload"]["displacements"][12].as_f64().unwrap() > 0.0);

    // 4. Native bench via sidecar: direct, ldlt, iterative, invalid kind
    proc.send_json(
        &json!({ "type": "bench", "id": "bench-direct", "kind": "truss-chain", "n": 200 }),
    );
    let bench_direct = proc.read_json();
    assert_eq!(bench_direct["type"], "bench_result");
    assert_eq!(bench_direct["dofs"], 200);

    proc.send_json(&json!({ "type": "bench", "id": "bench-ldlt", "kind": "truss-chain", "n": 100, "ldlt": true }));
    let bench_ldlt = proc.read_json();
    assert_eq!(bench_ldlt["type"], "bench_result");
    assert_eq!(bench_ldlt["dofs"], 100);

    proc.send_json(&json!({ "type": "bench", "id": "bench-iter", "kind": "truss-chain", "n": 50, "iterative": true }));
    let bench_iter = proc.read_json();
    assert_eq!(bench_iter["type"], "bench_result");
    assert_eq!(bench_iter["dofs"], 50);
    assert!(bench_iter["iterations"].as_u64().unwrap() >= 1);

    proc.send_json(
        &json!({ "type": "bench", "id": "bench-bad", "kind": "nonexistent-bench", "n": 10 }),
    );
    let bench_err = proc.read_json();
    assert_eq!(bench_err["type"], "error");
    assert_eq!(bench_err["id"], "bench-bad");
    assert_eq!(bench_err["code"], "bench_failed");

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}

#[test]
fn cli_version_flags_print_version_and_exit_cleanly() {
    let bin = env!("CARGO_BIN_EXE_femrs");
    for flag in ["--version", "-V"] {
        let out = Command::new(bin)
            .arg(flag)
            .output()
            .unwrap_or_else(|e| panic!("failed to run femrs {flag}: {e}"));
        assert!(out.status.success(), "{flag} failed: {}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let trimmed = stdout.trim();
        assert!(
            trimmed.starts_with("femrs ") && trimmed.len() > "femrs ".len(),
            "{flag} unexpected stdout: {trimmed:?}"
        );
    }
}

#[test]
fn sidecar_orthotropic_elements_solve_accurately() {
    let mut proc = SidecarChild::spawn();
    let _ready = proc.read_json();

    // 1. Frame3d with decoupled (gY, gZ, gTorsion)
    proc.send_json(&json!({
        "type": "solve",
        "id": "ortho-frame3d",
        "analysis": "linear",
        "model": {
            "ndf": 6,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [2.0, 0.0, 0.0] }
            ],
            "elements": [{
                "kind": "frame3d",
                "id": 1,
                "nodes": [1, 2],
                "e": 12e9,
                "nu": 0.3,
                "a": 0.08,
                "iy": 0.0002666666666666667,
                "iz": 0.0010666666666666668,
                "j": 0.0005,
                "asY": 0.06666666666666667,
                "asZ": 0.06666666666666667,
                "gY": 0.4e9,
                "gZ": 2.4e9,
                "gTorsion": 0.8e9
            }],
            "restraints": [{ "node": 1, "dofs": [0, 1, 2, 3, 4, 5] }]
        },
        "loads": [{ "node": 2, "dof": 2, "value": 10000.0 }]
    }));
    let rf = proc.read_json();
    assert_eq!(rf["type"], "result");
    let uz = rf["payload"]["displacements"][8].as_f64().unwrap();
    let exact_uz = 10000.0 * 8.0 / (3.0 * 12e9 * 0.0010666666666666668)
        + 10000.0 * 2.0 / (0.4e9 * 0.06666666666666667);
    assert!((uz - exact_uz).abs() / exact_uz < 1e-12);

    // 2. Quad4 30-deg rotated off-axis orthotropic tension-shear coupling
    proc.send_json(&json!({
        "type": "solve",
        "id": "ortho-quad4",
        "analysis": "linear",
        "model": {
            "ndf": 2,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [1.0, 0.0, 0.0] },
                { "id": 3, "coords": [1.0, 1.0, 0.0] },
                { "id": 4, "coords": [0.0, 1.0, 0.0] }
            ],
            "elements": [{
                "kind": "quad4",
                "id": 1,
                "nodes": [1, 2, 3, 4],
                "e": 1.0,
                "nu": 0.0,
                "thickness": 1.0,
                "ortho": {
                    "e1": 140e9,
                    "e2": 10e9,
                    "nu12": 0.3,
                    "g12": 5e9,
                    "matAngle": 0.5235987755982988
                }
            }],
            "restraints": [
                { "node": 1, "dofs": [0, 1] },
                { "node": 2, "dofs": [1] }
            ]
        },
        "loads": [
            { "node": 2, "dof": 0, "value": 5e5 },
            { "node": 3, "dof": 0, "value": 5e5 },
            { "node": 4, "dof": 0, "value": -5e5 }
        ]
    }));
    let rq = proc.read_json();
    assert_eq!(rq["type"], "result");
    assert!(rq["payload"]["displacements"][6].as_f64().unwrap().abs() > 1e-6);

    // 3. Hex8 rotated orthotropic uniaxial tension
    proc.send_json(&json!({
        "type": "solve",
        "id": "ortho-hex8",
        "analysis": "linear",
        "model": {
            "ndf": 3,
            "nodes": [
                { "id": 1, "coords": [0.0, 0.0, 0.0] },
                { "id": 2, "coords": [1.0, 0.0, 0.0] },
                { "id": 3, "coords": [1.0, 1.0, 0.0] },
                { "id": 4, "coords": [0.0, 1.0, 0.0] },
                { "id": 5, "coords": [0.0, 0.0, 1.0] },
                { "id": 6, "coords": [1.0, 0.0, 1.0] },
                { "id": 7, "coords": [1.0, 1.0, 1.0] },
                { "id": 8, "coords": [0.0, 1.0, 1.0] }
            ],
            "elements": [{
                "kind": "hex8",
                "id": 1,
                "nodes": [1, 2, 3, 4, 5, 6, 7, 8],
                "e": 1.0,
                "nu": 0.0,
                "ortho": {
                    "e1": 15e9,
                    "e2": 1.2e9,
                    "e3": 0.8e9,
                    "nu12": 0.35,
                    "nu23": 0.42,
                    "nu13": 0.45,
                    "g12": 1.0e9,
                    "g23": 0.25e9,
                    "g13": 0.9e9,
                    "localAngles": [0.0, 0.0, 0.0]
                }
            }],
            "restraints": [
                { "node": 1, "dofs": [0, 1, 2] },
                { "node": 4, "dofs": [0, 2] },
                { "node": 5, "dofs": [0, 1] },
                { "node": 8, "dofs": [0] }
            ]
        },
        "loads": [
            { "node": 2, "dof": 0, "value": 2.5e5 },
            { "node": 3, "dof": 0, "value": 2.5e5 },
            { "node": 6, "dof": 0, "value": 2.5e5 },
            { "node": 7, "dof": 0, "value": 2.5e5 }
        ]
    }));
    let rh = proc.read_json();
    assert_eq!(rh["type"], "result");
    let ux2 = rh["payload"]["displacements"][3].as_f64().unwrap();
    assert!((ux2 - 1e6 / 15e9).abs() < 1e-13);

    let status = proc.close_stdin_and_wait();
    assert!(status.success());
}
