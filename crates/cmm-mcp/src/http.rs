//! Zero-dependency local HTTP/1.1 JSON bridge for custom harnesses, web agents, or scripts.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /telemetry`
//! - `POST /remember`
//! - `POST /recall`
//! - `POST /consolidate`

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};

use cmm_core::ComputeDevice;
use cmm_memory::{ContinuousMemoryEngine, RememberRequest};
use serde_json::{json, Value};

pub fn run_http_server(addr: &str, store_path: PathBuf) -> io::Result<()> {
    run_http_server_with_device(addr, store_path, ComputeDevice::Auto)
}

pub fn run_http_server_with_device(
    addr: &str,
    store_path: PathBuf,
    device: ComputeDevice,
) -> io::Result<()> {
    let mut engine = ContinuousMemoryEngine::load_or_create(&store_path)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
    engine.set_device(device);

    let listener = TcpListener::bind(addr)?;
    eprintln!(
        "cmm-rs HTTP bridge listening on http://{addr} (backend: {})",
        engine.device_info().active_backend
    );

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = handle_conn(&mut stream, &mut engine, &store_path);
    }
    Ok(())
}

fn handle_conn(
    stream: &mut TcpStream,
    engine: &mut ContinuousMemoryEngine,
    store_path: &Path,
) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, resp_json) = match (method, path) {
        ("GET", "/health") => ("200 OK", json!({ "status": "ok", "engine": "cmm-rs" })),
        ("GET", "/telemetry") => ("200 OK", json!(engine.stats())),
        ("POST", "/remember") => match serde_json::from_slice::<RememberRequest>(&body) {
            Ok(req) => persist(engine, store_path, |engine| json!(engine.remember(req))),
            Err(e) => ("400 Bad Request", json!({ "error": e.to_string() })),
        },
        ("POST", "/recall") => match serde_json::from_slice::<Value>(&body) {
            Ok(v) => {
                let q = v.get("query").and_then(|x| x.as_str()).unwrap_or("");
                let ns = v.get("namespace").and_then(|x| x.as_str());
                let top_k = v.get("top_k").and_then(|x| x.as_u64()).unwrap_or(5) as usize;
                persist(
                    engine,
                    store_path,
                    |engine| json!({ "matches": engine.recall(q, ns, top_k, false) }),
                )
            }
            Err(e) => ("400 Bad Request", json!({ "error": e.to_string() })),
        },
        ("POST", "/consolidate") => persist(
            engine,
            store_path,
            |engine| json!({ "promoted_to_ltm": engine.consolidate(3) }),
        ),
        _ => ("404 Not Found", json!({ "error": "Not found" })),
    };

    let payload = serde_json::to_string(&resp_json).unwrap_or_else(|_| "{}".into());
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )?;
    stream.flush()
}

fn persist(
    engine: &mut ContinuousMemoryEngine,
    path: &Path,
    mutate: impl FnOnce(&mut ContinuousMemoryEngine) -> Value,
) -> (&'static str, Value) {
    match crate::mutate_and_save(engine, path, mutate) {
        Ok(payload) => ("200 OK", payload),
        Err(err) => (
            "500 Internal Server Error",
            json!({ "error": format!("Failed to save memory store: {err}") }),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_persistence_returns_http_error() {
        let parent = std::env::temp_dir().join(format!("cmm-http-file-{}", std::process::id()));
        std::fs::write(&parent, "not a directory").unwrap();
        let mut engine = ContinuousMemoryEngine::default_agent();
        let (status, response) = persist(
            &mut engine,
            &parent.join("memory.json"),
            |engine| json!({"matches": engine.recall("test", None, 1, false)}),
        );
        std::fs::remove_file(parent).unwrap();
        assert_eq!(status, "500 Internal Server Error");
        assert!(response["error"]
            .as_str()
            .unwrap()
            .contains("Failed to save"));
        assert_eq!(engine.total_recalls, 0);
    }
}
