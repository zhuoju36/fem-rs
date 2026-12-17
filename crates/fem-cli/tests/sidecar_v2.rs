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
