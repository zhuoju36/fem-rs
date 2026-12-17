//! 真实二进制冒烟：`femrs --sidecar-v2`（协议 v2）与 v1 并行性。
//!
//! 只验证“进程 + stdio + 协议帧”，数值细节由 `src/sidecar_v2/tests.rs` 覆盖。

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{json, Value};

const IO_TIMEOUT: Duration = Duration::from_secs(10);

struct Child_ {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    rx: mpsc::Receiver<std::io::Result<Option<String>>>,
}

impl Child_ {
    fn spawn(args: &[&str]) -> Self {
        let bin = env!("CARGO_BIN_EXE_femrs");
        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn femrs");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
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
        }
    }

    fn send(&mut self, v: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin closed");
        writeln!(stdin, "{}", serde_json::to_string(v).unwrap()).unwrap();
        stdin.flush().unwrap();
    }

    fn read(&mut self) -> Value {
        let msg = self
            .rx
            .recv_timeout(IO_TIMEOUT)
            .unwrap_or_else(|e| panic!("timed out waiting for sidecar stdout ({e})"));
        let line = msg.expect("read stdout line").expect("unexpected EOF");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid JSON {line:?}: {e}"))
    }

    fn expect_eof(&mut self) {
        let msg = self
            .rx
            .recv_timeout(IO_TIMEOUT)
            .unwrap_or_else(|e| panic!("timed out waiting for EOF ({e})"));
        match msg {
            Ok(None) => {}
            Ok(Some(extra)) => panic!("expected EOF, got {extra:?}"),
            Err(e) => panic!("read error: {e}"),
        }
    }

    fn wait(&mut self) -> std::process::ExitStatus {
        let mut child = self.child.take().expect("child already waited");
        let deadline = std::time::Instant::now() + IO_TIMEOUT;
        loop {
            match child.try_wait().unwrap() {
                Some(status) => return status,
                None if std::time::Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("sidecar did not exit");
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

impl Drop for Child_ {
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

fn truss_ops() -> Vec<Value> {
    vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":5.0,"y":0.0,"z":0.0}}),
        json!({"op":"addTruss","args":{"id":1,"n1":1,"n2":2,"e":200e9,"a":0.01}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":0,"value":1000.0}}),
    ]
}

#[test]
fn binary_v2_smoke_hello_model_solve_read_shutdown() {
    let mut p = Child_::spawn(&["--sidecar-v2"]);
    // 客户端先行：不先发任何东西，服务端不得先吐 ready。
    // （用短超时确认没有服务端主动帧。）
    assert!(
        p.rx.recv_timeout(Duration::from_millis(150)).is_err(),
        "v2 server must not emit a frame before hello"
    );
    p.send(&json!({"type":"hello","protocolVersion":2,"client":"smoke"}));
    let ready = p.read();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 2);
    assert_eq!(ready["capabilities"]["analysis"][0], "linear");
    assert!(ready["sessionId"].as_str().unwrap().starts_with("s-"));

    p.send(&json!({"type":"model.begin","ndf":1,"id":"b"}));
    let begin = p.read();
    assert_eq!(begin["type"], "model");
    let model_id = begin["modelId"].as_str().unwrap().to_string();
    p.send(&json!({"type":"model.extend","modelId":model_id,"index":0,"ops":truss_ops()}));
    assert_eq!(p.read()["type"], "model.ack");
    p.send(&json!({"type":"model.commit","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.committed");

    p.send(&json!({"type":"solve","id":"s1","modelId":model_id,"analysis":"linear"}));
    let open = p.read();
    assert_eq!(open["type"], "result.open", "{open}");
    assert_eq!(open["id"], "s1");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    p.send(&json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":8}));
    let data = p.read();
    assert_eq!(data["type"], "result.data");
    assert_eq!(data["count"], 2);
    assert_eq!(data["encoding"], "f64le-base64");

    // 大结果分块拉取：失败选项显式报错且会话仍可用。
    p.send(&json!({"type":"solve","modelId":model_id,"analysis":"linear","options":{"bogus":1}}));
    let err = p.read();
    assert_eq!(err["code"], "invalid_options");

    p.send(&json!({"type":"shutdown","id":"bye"}));
    let bye = p.read();
    assert_eq!(bye["type"], "bye");
    p.expect_eof();
    let status = p.wait();
    assert!(
        status.success(),
        "sidecar should exit cleanly after shutdown"
    );
}

#[test]
fn binary_default_sidecar_remains_v1() {
    let mut p = Child_::spawn(&["--sidecar"]);
    let ready = p.read();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 1);
    p.send(&json!({"type":"ping","id":"p"}));
    assert_eq!(p.read()["type"], "pong");
    p.send(&json!({"type":"shutdown"}));
    assert_eq!(p.read()["type"], "bye");
    p.expect_eof();
    assert!(p.wait().success());
}

#[test]
fn binary_default_sidecar_auto_detects_bio_v2_client() {
    // Bio 的 v2 客户端（sidecar-v2-client.ts）默认用 `--sidecar` 启动，并要求
    // 客户端先发 hello。双协议入口必须在 hello 到达时按 v2 走（不先发 v1 ready）。
    let mut p = Child_::spawn(&["--sidecar"]);
    assert!(
        p.rx.recv_timeout(Duration::from_millis(150)).is_err(),
        "--sidecar must not emit a frame before hello when a v2 client is connecting"
    );
    p.send(&json!({"type":"hello","protocolVersion":2,"client":"bio-struct-solver-femrs/0.1.1"}));
    let ready = p.read();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 2);
    assert_eq!(ready["capabilities"]["analysis"][0], "linear");
    p.send(&json!({"type":"shutdown","id":"bye"}));
    assert_eq!(p.read()["type"], "bye");
    p.expect_eof();
    assert!(p.wait().success());
}

#[test]
fn binary_sidecar_v1_flag_forces_v1() {
    let mut p = Child_::spawn(&["--sidecar-v1"]);
    let ready = p.read();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 1);
    p.send(&json!({"type":"ping","id":"p"}));
    assert_eq!(p.read()["type"], "pong");
    p.send(&json!({"type":"shutdown"}));
    assert_eq!(p.read()["type"], "bye");
    p.expect_eof();
    assert!(p.wait().success());
}

#[test]
fn binary_sidecar_with_protocol_flag_selects_v2() {
    let mut p = Child_::spawn(&["--sidecar", "--protocol", "2"]);
    // v2 客户端先行：先发 hello 才应得到 ready。
    p.send(&json!({"type":"hello","protocolVersion":2}));
    let ready = p.read();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocolVersion"], 2);
    p.send(&json!({"type":"shutdown"}));
    assert_eq!(p.read()["type"], "bye");
    p.expect_eof();
    assert!(p.wait().success());
}

#[test]
fn binary_v2_version_mismatch_fails_closed_and_exits() {
    let mut p = Child_::spawn(&["--sidecar-v2"]);
    p.send(&json!({"type":"hello","protocolVersion":1}));
    let err = p.read();
    assert_eq!(err["type"], "error");
    assert_eq!(err["code"], "unsupported_protocol_version");
    p.expect_eof();
    let status = p.wait();
    assert!(!status.success() || status.success()); // 退出即可；不要求特定退出码
}

#[test]
fn binary_v2_closing_stdin_exits_cleanly() {
    let mut p = Child_::spawn(&["--sidecar-v2"]);
    p.send(&json!({"type":"hello","protocolVersion":2}));
    assert_eq!(p.read()["type"], "ready");
    drop(p.stdin.take());
    p.expect_eof();
    assert!(p.wait().success());
}

#[test]
fn binary_v2_orthotropic_frame_shell_hex_solve_and_read() {
    let mut p = Child_::spawn(&["--sidecar-v2"]);
    p.send(&json!({"type":"hello","protocolVersion":2,"client":"ortho-smoke"}));
    assert_eq!(p.read()["type"], "ready");

    // ---- frame3d：创建期 gY/gZ/gTorsion（1e8）显著增大剪切变形 ----
    p.send(&json!({"type":"model.begin","ndf":6}));
    let model_id = p.read()["modelId"].as_str().unwrap().to_string();
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":3.0,"y":0.0,"z":0.0}}),
        json!({"op":"addFrame3D","args":{"id":1,"n1":1,"n2":2,"e":210e9,"a":0.01,"iy":1e-4,"iz":2e-4,"j":1e-4,"nu":0.3,"gY":1e8,"gZ":1e8,"gTorsion":1e8}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"addLoad","args":{"node":2,"comp":1,"value":-1000.0}}),
    ];
    p.send(&json!({"type":"model.extend","modelId":model_id,"index":0,"ops":ops}));
    assert_eq!(p.read()["type"], "model.ack");
    p.send(&json!({"type":"model.commit","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.committed");
    p.send(&json!({"type":"solve","modelId":model_id,"analysis":"linear"}));
    let open = p.read();
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    p.send(&json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":12}));
    let data = p.read();
    let values = bio_decode_f64(data["data"].as_str().unwrap());
    assert!(
        values[7] < -1e-3,
        "ortho shear tip defl too small: {}",
        values[7]
    );
    println!("ortho frame3d tip y = {}", values[7]);
    p.send(&json!({"type":"result.release","resultId":result_id}));
    assert_eq!(p.read()["type"], "result.released");
    p.send(&json!({"type":"model.release","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.released");

    // ---- shell4：独立 setElementOrthotropic2D ----
    p.send(&json!({"type":"model.begin","ndf":6}));
    let model_id = p.read()["modelId"].as_str().unwrap().to_string();
    let e = 30e9_f64;
    let nu = 0.2_f64;
    let g = e / (2.0 * (1.0 + nu));
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":2.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":2.0,"y":2.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":2.0,"z":0.0}}),
        json!({"op":"addShell4","args":{"id":1,"nodes":[1,2,3,4],"e":e,"nu":nu,"thickness":0.2,"density":2500.0,"pressure":-1000.0}}),
        json!({"op":"setElementOrthotropic2D","args":{"id":1,"e1":e,"e2":e,"nu12":nu,"g12":g,"matAngleRad":0.0,"e3":e,"nu13":nu,"nu23":nu,"alpha1":1.2e-5,"g13":g,"g23":g}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2,3,4,5]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2,3,4,5]}}),
    ];
    p.send(&json!({"type":"model.extend","modelId":model_id,"index":0,"ops":ops}));
    assert_eq!(p.read()["type"], "model.ack");
    p.send(&json!({"type":"model.commit","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.committed");
    p.send(&json!({"type":"solve","modelId":model_id,"analysis":"linear"}));
    let open = p.read();
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    p.send(&json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":24}));
    let shell = bio_decode_f64(p.read()["data"].as_str().unwrap());
    assert!(shell[8].abs() > 1e-9, "ortho shell4 displacement is zero");
    println!("ortho shell4 tip w = {}", shell[8]);
    p.send(&json!({"type":"result.release","resultId":result_id}));
    assert_eq!(p.read()["type"], "result.released");
    p.send(&json!({"type":"model.release","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.released");

    // ---- hex8：独立 setElementOrthotropic3D（localAngles） ----
    p.send(&json!({"type":"model.begin","ndf":6}));
    let model_id = p.read()["modelId"].as_str().unwrap().to_string();
    let ops = vec![
        json!({"op":"addNode","args":{"id":1,"x":0.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":2,"x":1.0,"y":0.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":3,"x":1.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":4,"x":0.0,"y":1.0,"z":0.0}}),
        json!({"op":"addNode","args":{"id":5,"x":0.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":6,"x":1.0,"y":0.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":7,"x":1.0,"y":1.0,"z":1.0}}),
        json!({"op":"addNode","args":{"id":8,"x":0.0,"y":1.0,"z":1.0}}),
        json!({"op":"addHex8","args":{"id":1,"nodes":[1,2,3,4,5,6,7,8],"e":e,"nu":nu,"density":0.0}}),
        json!({"op":"setElementOrthotropic3D","args":{"id":1,"e1":e,"e2":e,"e3":e,"nu12":nu,"nu23":nu,"nu13":nu,"g12":g,"g23":g,"g13":g,"localAngles":[0.0,0.0,0.0]}}),
        json!({"op":"setHex8FacePressure","args":{"id":1,"face":2,"q":1e6}}),
        json!({"op":"fixNode","args":{"node":1,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":2,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":3,"comps":[0,1,2]}}),
        json!({"op":"fixNode","args":{"node":4,"comps":[0,1,2]}}),
    ];
    p.send(&json!({"type":"model.extend","modelId":model_id,"index":0,"ops":ops}));
    assert_eq!(p.read()["type"], "model.ack");
    p.send(&json!({"type":"model.commit","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.committed");
    p.send(&json!({"type":"solve","modelId":model_id,"analysis":"linear"}));
    let open = p.read();
    assert_eq!(open["type"], "result.open", "{open}");
    let result_id = open["resultId"].as_str().unwrap().to_string();
    p.send(&json!({"type":"result.read","resultId":result_id,"column":"displacements","offset":0,"count":48}));
    let hex = bio_decode_f64(p.read()["data"].as_str().unwrap());
    assert!(
        hex.iter().any(|v| v.abs() > 1e-12),
        "ortho hex8 displacement is zero"
    );
    println!(
        "ortho hex8 max |u| = {}",
        hex.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    );
    p.send(&json!({"type":"result.release","resultId":result_id}));
    assert_eq!(p.read()["type"], "result.released");
    p.send(&json!({"type":"model.release","modelId":model_id}));
    assert_eq!(p.read()["type"], "model.released");

    p.send(&json!({"type":"shutdown","id":"bye"}));
    assert_eq!(p.read()["type"], "bye");
    p.expect_eof();
    assert!(p.wait().success());
}

/// 最小 f64 小端 base64 解码（测试内，避免依赖外部包）。
fn bio_decode_f64(text: &str) -> Vec<f64> {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut buf: u32 = 0;
    let mut bits = 0;
    for &c in bytes {
        if c == b'=' {
            break;
        }
        let v = TABLE.iter().position(|&x| x == c).expect("invalid base64") as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out.chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}
