use std::path::PathBuf;

use clap::{Parser, Subcommand};
use cmm_core::{ComputeDevice, ComputeRuntime};
use cmm_mcp::{apply_config, generate_config, run_http_server_with_device, Harness, McpServer};
use cmm_memory::{ContinuousMemoryEngine, MemoryKind, RememberRequest};

#[derive(Parser)]
#[command(
    name = "cmm",
    version,
    about = "Continuous Memory Machine (Plastic-CMM) — plug-and-play Rust memory engine for AI coding harnesses"
)]
struct Cli {
    /// Path to persistent memory store JSON file
    #[arg(long, global = true, default_value_os_t = default_store_path())]
    store: PathBuf,

    /// Compute device backend: auto | cpu | gpu (build with `--features gpu` to enable wgpu GPU acceleration)
    #[arg(long, global = true, default_value_t = default_device())]
    device: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the MCP server (stdio) or local HTTP JSON bridge
    Serve {
        /// Run MCP JSON-RPC 2.0 server over stdio (default)
        #[arg(long, conflicts_with = "http")]
        stdio: bool,
        /// Run local HTTP JSON server on the given bind address (e.g. 127.0.0.1:7331)
        #[arg(long)]
        http: Option<String>,
    },
    /// Generate or install plug-and-play config for a coding harness
    Init {
        /// Harness name: claude-code | codex | t3-code | antigravity | cursor | windsurf | generic | all
        harness: String,
        /// Write/merge the config directly into the harness config file
        #[arg(long)]
        apply: bool,
        /// Use project-scoped config path (e.g. .mcp.json) when supported
        #[arg(long)]
        project: bool,
    },
    /// Store a memory record into Plastic-CMM
    Remember {
        content: String,
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long, default_value = "fact")]
        kind: String,
        #[arg(long)]
        key: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, default_value_t = 0.7)]
        importance: f32,
    },
    /// Recall top-k relevant memories
    Recall {
        query: String,
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long)]
        include_superseded: bool,
    },
    /// Run a sleep-like LTM consolidation pass
    Consolidate {
        #[arg(long, default_value_t = 3)]
        ticks: usize,
    },
    /// Inspect live Plastic-CMM attention & plasticity telemetry
    Telemetry,
    /// List active memories
    Inspect {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Delete a memory by ID
    Forget { id: String },
    /// Show active compute backend (CPU SIMD / wgpu GPU adapter)
    Device,
}

fn default_device() -> String {
    std::env::var("CMM_DEVICE").unwrap_or_else(|_| "auto".to_string())
}

fn default_store_path() -> PathBuf {
    let store_in = |home: Option<std::ffi::OsString>| {
        home.filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_default()
            .join(".cmm-rs")
            .join("memory.json")
    };
    let home = std::env::var_os("HOME");
    if cfg!(windows) {
        let preferred = store_in(std::env::var_os("USERPROFILE"));
        let legacy = store_in(home);
        if !preferred.exists() && legacy.is_file() {
            return std::path::absolute(&legacy).unwrap_or(legacy);
        }
        return preferred;
    }
    store_in(home)
}

fn main() {
    let cli = Cli::parse();
    let store_path = cli.store;
    let device = ComputeDevice::from_str_lossy(&cli.device);

    match cli.command {
        Commands::Device => {
            let rt = ComputeRuntime::new(device);
            println!("{}", serde_json::to_string_pretty(rt.info()).unwrap());
        }
        Commands::Serve { http, .. } => {
            if let Some(addr) = http {
                if let Err(e) = run_http_server_with_device(&addr, store_path, device) {
                    eprintln!("HTTP server error: {e}");
                    std::process::exit(1);
                }
            } else {
                let mut srv = McpServer::open_with_device(store_path, device).unwrap_or_else(|e| {
                    eprintln!("Failed to open memory store: {e}");
                    std::process::exit(1);
                });
                if let Err(e) = srv.run_stdio() {
                    eprintln!("MCP stdio error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Commands::Init {
            harness,
            apply,
            project,
        } => {
            let bin = std::env::current_exe()
                .ok()
                .and_then(|p| p.to_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "cmm".to_string());

            let targets: Vec<Harness> = if harness.eq_ignore_ascii_case("all") {
                vec![
                    Harness::ClaudeCode,
                    Harness::Codex,
                    Harness::T3Code,
                    Harness::Antigravity,
                    Harness::Cursor,
                    Harness::Windsurf,
                ]
            } else if let Some(h) = Harness::from_name(&harness) {
                vec![h]
            } else {
                eprintln!(
                    "Unknown harness '{harness}'. Supported: claude-code, codex, t3-code, antigravity, cursor, windsurf, generic, all"
                );
                std::process::exit(1);
            };

            let store = store_path.to_str().unwrap_or_else(|| {
                eprintln!("The memory store path cannot be represented in the harness config");
                std::process::exit(1);
            });
            let mut failed = false;
            for h in targets {
                let gen = generate_config(h, &bin, store, project);
                println!(
                    "=== {} ({}) ===",
                    h.display_name(),
                    gen.target_path.display()
                );
                println!("{}", gen.content);
                println!("Note: {}", gen.notes);
                if apply {
                    match apply_config(&gen) {
                        Ok(()) => println!("Installed -> {}\n", gen.target_path.display()),
                        Err(e) => {
                            eprintln!("Failed to install: {e}\n");
                            failed = true;
                        }
                    }
                } else {
                    println!("(Dry run — pass --apply to write automatically)\n");
                }
            }
            if failed {
                std::process::exit(1);
            }
        }
        Commands::Remember {
            content,
            namespace,
            kind,
            key,
            tags,
            importance,
        } => {
            let mut eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            eng.set_device(device);
            let outcome = eng.remember(RememberRequest {
                content,
                namespace,
                kind: MemoryKind::from_str_lossy(&kind),
                key,
                tags,
                importance,
            });
            eng.save(&store_path).unwrap();
            println!("{}", serde_json::to_string_pretty(&outcome).unwrap());
        }
        Commands::Recall {
            query,
            namespace,
            top_k,
            include_superseded,
        } => {
            let mut eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            eng.set_device(device);
            let matches = eng.recall(&query, namespace.as_deref(), top_k, include_superseded);
            eng.save(&store_path).unwrap();
            println!("{}", serde_json::to_string_pretty(&matches).unwrap());
        }
        Commands::Consolidate { ticks } => {
            let mut eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            eng.set_device(device);
            let promoted = eng.consolidate(ticks);
            eng.save(&store_path).unwrap();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "promoted_to_ltm": promoted,
                    "telemetry": eng.last_telemetry
                }))
                .unwrap()
            );
        }
        Commands::Telemetry => {
            let mut eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            eng.set_device(device);
            println!("{}", serde_json::to_string_pretty(&eng.stats()).unwrap());
        }
        Commands::Inspect { namespace, limit } => {
            let eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            for r in eng
                .records
                .iter()
                .rev()
                .filter(|r| r.superseded_by.is_none())
                .filter(|r| namespace.as_deref().map_or(true, |ns| r.namespace == ns))
                .take(limit)
            {
                println!(
                    "[{} | {:?} | {:?} | recalls={}] {}",
                    r.id, r.tier, r.kind, r.recall_count, r.content
                );
            }
        }
        Commands::Forget { id } => {
            let mut eng = ContinuousMemoryEngine::load_or_create(&store_path).unwrap();
            let removed = eng.forget(&id);
            eng.save(&store_path).unwrap();
            println!("{{\"id\": \"{id}\", \"removed\": {removed}}}");
        }
    }
}
