//! Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
//!
//! Plug-and-play compatible with Claude Code, OpenAI Codex CLI, T3 Code,
//! Google Antigravity, Cursor, Windsurf, Zed, and any MCP-compliant harness.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use cmm_core::ComputeDevice;
use cmm_memory::{ContinuousMemoryEngine, MemoryKind, RememberRequest};
use serde_json::{json, Value};

pub struct McpServer {
    pub engine: ContinuousMemoryEngine,
    pub store_path: PathBuf,
}

impl McpServer {
    pub fn open(store_path: PathBuf) -> Result<Self, cmm_memory::MemoryError> {
        Self::open_with_device(store_path, ComputeDevice::Auto)
    }

    pub fn open_with_device(
        store_path: PathBuf,
        device: ComputeDevice,
    ) -> Result<Self, cmm_memory::MemoryError> {
        let mut engine = ContinuousMemoryEngine::load_or_create(&store_path)?;
        engine.set_device(device);
        Ok(Self { engine, store_path })
    }

    /// Run blocking JSON-RPC 2.0 stdio loop until EOF.
    pub fn run_stdio(&mut self) -> io::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = stdout.lock();

        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let req: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": { "code": -32700, "message": format!("Parse error: {e}") }
                    });
                    writeln!(out, "{}", resp)?;
                    out.flush()?;
                    continue;
                }
            };

            if let Some(resp) = self.handle_request(&req) {
                writeln!(out, "{}", resp)?;
                out.flush()?;
            }
        }
        Ok(())
    }

    /// Handle a single JSON-RPC 2.0 request. Returns `None` for notifications.
    pub fn handle_request(&mut self, req: &Value) -> Option<Value> {
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let id = req.get("id").cloned();

        // Notifications have no id and require no response
        if id.is_none() || method.starts_with("notifications/") {
            return None;
        }
        let id = id.unwrap();

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false }
                },
                "serverInfo": {
                    "name": "cmm-rs",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                self.call_tool(name, &args)
            }
            "resources/list" => Ok(json!({
                "resources": [
                    {
                        "uri": "cmm://memory/summary",
                        "name": "Continuous Memory Summary",
                        "description": "Active long-term facts, preferences, decisions, and bug fixes",
                        "mimeType": "text/plain"
                    },
                    {
                        "uri": "cmm://memory/telemetry",
                        "name": "Plastic-CMM Neural Telemetry",
                        "description": "Interpretable STM/LTM/Sink attention weights and fast-weight plasticity state",
                        "mimeType": "application/json"
                    }
                ]
            })),
            "resources/read" => {
                let uri = req
                    .get("params")
                    .and_then(|p| p.get("uri"))
                    .and_then(|u| u.as_str())
                    .unwrap_or("");
                self.read_resource(uri)
            }
            _ => Err((-32601, format!("Method not found: {method}"))),
        };

        Some(match result {
            Ok(val) => json!({ "jsonrpc": "2.0", "id": id, "result": val }),
            Err((code, msg)) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            }),
        })
    }

    fn persist<T>(&mut self, mutate: impl FnOnce(&mut ContinuousMemoryEngine) -> T) -> Value
    where
        T: serde::Serialize,
    {
        match crate::mutate_and_save(&mut self.engine, &self.store_path, mutate) {
            Ok(result) => tool_json_result(&result),
            Err(err) => json!({
                "isError": true,
                "content": [{"type": "text", "text": format!("Failed to save memory store: {err}")}]
            }),
        }
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Result<Value, (i32, String)> {
        match name {
            "memory_remember" => {
                let content = args
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "Missing required argument: content".to_string()))?
                    .to_string();
                let namespace = args
                    .get("namespace")
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string();
                let kind = args
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .map(MemoryKind::from_str_lossy)
                    .unwrap_or(MemoryKind::Fact);
                let key = args
                    .get("key")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let tags = args
                    .get("tags")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let importance = args
                    .get("importance")
                    .and_then(|v| v.as_f64())
                    .map(|f| f as f32)
                    .unwrap_or(0.65);

                let request = RememberRequest {
                    content,
                    namespace,
                    kind,
                    key,
                    tags,
                    importance,
                };
                Ok(self.persist(|engine| engine.remember(request)))
            }
            "memory_recall" => {
                let query = args
                    .get("query")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "Missing required argument: query".to_string()))?;
                let namespace = args.get("namespace").and_then(|v| v.as_str());
                let top_k = args.get("top_k").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
                let include_superseded = args
                    .get("include_superseded")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

                Ok(self
                    .persist(|engine| engine.recall(query, namespace, top_k, include_superseded)))
            }
            "memory_consolidate" => {
                let ticks = args.get("ticks").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
                Ok(self.persist(|engine| {
                    let promoted = engine.consolidate(ticks);
                    json!({
                        "promoted_to_ltm": promoted,
                        "telemetry": engine.last_telemetry
                    })
                }))
            }
            "memory_telemetry" => {
                let stats = self.engine.stats();
                Ok(tool_json_result(&stats))
            }
            "memory_inspect" => {
                let namespace = args.get("namespace").and_then(|v| v.as_str());
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
                let items: Vec<Value> = self
                    .engine
                    .records
                    .iter()
                    .rev()
                    .filter(|r| r.superseded_by.is_none())
                    .filter(|r| namespace.map_or(true, |ns| r.namespace == ns))
                    .take(limit)
                    .map(|r| {
                        json!({
                            "id": r.id,
                            "namespace": r.namespace,
                            "tier": r.tier,
                            "kind": r.kind,
                            "key": r.key,
                            "content": r.content,
                            "importance": r.importance,
                            "recall_count": r.recall_count
                        })
                    })
                    .collect();
                Ok(tool_json_result(&items))
            }
            "memory_forget" => {
                let id = args
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or((-32602, "Missing required argument: id".to_string()))?;
                Ok(self.persist(|engine| json!({ "id": id, "removed": engine.forget(id) })))
            }
            "memory_reset" => {
                let clear_records = args
                    .get("clear_records")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(self.persist(|engine| {
                    engine.reset(clear_records);
                    json!({ "reset": true, "clear_records": clear_records })
                }))
            }
            _ => Err((-32601, format!("Unknown tool: {name}"))),
        }
    }

    fn read_resource(&self, uri: &str) -> Result<Value, (i32, String)> {
        match uri {
            "cmm://memory/summary" => {
                let mut lines = Vec::new();
                for r in self.engine.records.iter().rev() {
                    if r.superseded_by.is_none() {
                        lines.push(format!(
                            "[{}|{:?}|{}] {}",
                            r.namespace, r.kind, r.id, r.content
                        ));
                    }
                    if lines.len() >= 30 {
                        break;
                    }
                }
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "text/plain",
                        "text": lines.join("\n")
                    }]
                }))
            }
            "cmm://memory/telemetry" => {
                let stats = self.engine.stats();
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&stats).unwrap_or_default()
                    }]
                }))
            }
            _ => Err((-32602, format!("Unknown resource URI: {uri}"))),
        }
    }
}

fn tool_json_result<T: serde::Serialize>(val: &T) -> Value {
    let text = serde_json::to_string_pretty(val).unwrap_or_else(|_| "{}".to_string());
    json!({
        "content": [{ "type": "text", "text": text }]
    })
}

pub fn tool_definitions() -> Value {
    json!([
        {
            "name": "memory_remember",
            "description": "Store a fact, user preference, architectural decision, code context, or error fix into Plastic-CMM continuous memory. Automatically gates STM vs LTM storage and supersedes outdated entries sharing the same key.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Memory text to store" },
                    "namespace": { "type": "string", "description": "Project or scope namespace (default: 'default')" },
                    "kind": { "type": "string", "enum": ["fact", "preference", "decision", "code_context", "error_fix", "episode"] },
                    "key": { "type": "string", "description": "Optional canonical key (e.g. 'package_manager') to automatically supersede stale values" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "importance": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                },
                "required": ["content"]
            }
        },
        {
            "name": "memory_recall",
            "description": "Recall top-k relevant memories using Plastic-CMM hybrid semantic, lexical, and neural synchronization resonance scoring.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query or current task description" },
                    "namespace": { "type": "string", "description": "Optional namespace filter (always includes 'global')" },
                    "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5 },
                    "include_superseded": { "type": "boolean", "default": false }
                },
                "required": ["query"]
            }
        },
        {
            "name": "memory_consolidate",
            "description": "Run a sleep-like LTM consolidation pass in Plastic-CMM to self-organize long-term memory slots and promote salient STM items.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticks": { "type": "integer", "minimum": 1, "maximum": 20, "default": 3 }
                }
            }
        },
        {
            "name": "memory_telemetry",
            "description": "Inspect interpretable Plastic-CMM telemetry: STM->LTM read rate, LTM->STM write rate, Sink bypass rate, plasticity norm ratio, and memory counts.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "memory_inspect",
            "description": "List active memories in the store, optionally filtered by namespace.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" },
                    "limit": { "type": "integer", "default": 20 }
                }
            }
        },
        {
            "name": "memory_forget",
            "description": "Delete a memory record by its ID.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        },
        {
            "name": "memory_reset",
            "description": "Reset Plastic-CMM neural state and optionally clear stored records.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "clear_records": { "type": "boolean", "default": false }
                }
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_reports_persistence_errors() {
        let path = std::env::temp_dir().join(format!("cmm-mcp-file-{}", std::process::id()));
        std::fs::write(&path, "not a directory").unwrap();
        let mut srv = McpServer::open(path.join("memory.json")).unwrap();
        let response = srv
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_remember", "arguments": {"content": "test"}}
            }))
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(response.get("error").is_none());
        assert_eq!(response["result"]["isError"], true);
        assert!(response["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Failed to save memory store"));
    }

    #[test]
    fn failed_reset_keeps_live_state() {
        let path = std::env::temp_dir().join(format!("cmm-mcp-reset-{}", std::process::id()));
        std::fs::write(&path, "not a directory").unwrap();
        let mut srv = McpServer::open(path.join("memory.json")).unwrap();
        srv.engine
            .remember(serde_json::from_value(json!({"content": "keep me"})).unwrap());
        let before = serde_json::to_value(&srv.engine).unwrap();
        let reply = srv
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_reset", "arguments": {"clear_records": true}}
            }))
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(reply["result"]["isError"], true);
        assert_eq!(serde_json::to_value(&srv.engine).unwrap(), before);
    }

    #[test]
    fn test_mcp_roundtrip() {
        let path = std::env::temp_dir().join("cmm_mcp_test_store.json");
        let _ = std::fs::remove_file(&path);
        let mut srv = McpServer::open(path.clone()).unwrap();

        let init = srv
            .handle_request(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "cmm-rs");

        let rem = srv
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_remember",
                    "arguments": {
                        "content": "Always run cargo clippy before pushing",
                        "namespace": "rust-app",
                        "kind": "preference"
                    }
                }
            }))
            .unwrap();
        assert!(rem.get("error").is_none());

        let rec = srv
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {
                        "query": "linting before git push",
                        "namespace": "rust-app",
                        "top_k": 3
                    }
                }
            }))
            .unwrap();
        let text = rec["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("cargo clippy"));
        let _ = std::fs::remove_file(&path);
    }
}
