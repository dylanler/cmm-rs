//! `cmm-mcp`: MCP stdio server, local HTTP JSON bridge, and plug-and-play harness configurator.

pub mod harness;
pub mod http;
pub mod mcp;

pub use harness::{apply_config, generate_config, GeneratedConfig, Harness};
pub use http::{run_http_server, run_http_server_with_device};
pub use mcp::McpServer;

fn mutate_and_save<T>(
    engine: &mut cmm_memory::ContinuousMemoryEngine,
    path: &std::path::Path,
    mutate: impl FnOnce(&mut cmm_memory::ContinuousMemoryEngine) -> T,
) -> Result<T, cmm_memory::MemoryError> {
    let mut updated = engine.clone();
    let result = mutate(&mut updated);
    updated.save(path)?;
    *engine = updated;
    Ok(result)
}
