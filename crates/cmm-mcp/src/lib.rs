//! `cmm-mcp`: MCP stdio server, local HTTP JSON bridge, and plug-and-play harness configurator.

pub mod harness;
pub mod http;
pub mod mcp;

pub use harness::{apply_config, generate_config, GeneratedConfig, Harness};
pub use http::run_http_server;
pub use mcp::McpServer;
