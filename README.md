# `cmm-rs` — Continuous Memory Machines in Rust

**Plug-and-play continuous memory for AI coding harnesses (Claude Code, Codex CLI, T3 Code, Google Antigravity, Cursor, Windsurf) and Rust applications — powered by an optimized AVX2+FMA implementation and research extension of Sakana AI's *Continuous Memory Machine (CMM)* & *Plastic CTM*.**

[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg)](#license)
[![MCP](https://img.shields.io/badge/MCP-2024--11--05-green.svg)](#plug-and-play-harness-setup)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-dylanler-cmm-rs-89d0e949/badge.svg)](https://www.tensorblock.co/mcp/servers/github-dylanler-cmm-rs-89d0e949)


---

## Why `cmm-rs`?

Based on Sakana AI's *"From Continuous Thought to Continuous Memory"* (2026) — [Blog](https://pub.sakana.ai/cmm), [CMM Paper (arXiv:2610.07907)](https://arxiv.org/abs/2610.07907), and [Plastic CTM Paper (TMLR)](https://openreview.net/forum?id=8z0trg6tku) — `cmm-rs` implements **all** core architectures in pure, zero-C-dependency Rust and introduces **Plastic-CMM (`pCMM`)**, unifying both research branches into a single production-ready memory engine:

| Feature | CTM (2025) | CMM (2026) | Plastic CTM (2026) | **Plastic-CMM (`cmm-rs`)** |
|---|:---:|:---:|:---:|:---:|
| Neuron-Level Models (per-neuron temporal MLPs $g_i$) | Yes | Yes | Yes | **Yes** |
| Exponential-Decay Synchronization ($S^t$) | Yes | Yes | Yes | **Yes** |
| Separate Matrix-Valued STM ($A^t$) & Persistent LTM ($B^t$) | — | Yes | — | **Yes** |
| Shared Memory Transformer + Sink Token ($s$) | — | Yes | — | **Yes** |
| Synchronization-Driven Fast-Weight Plastic Synapses ($P^t$) | — | — | Yes | **Yes** |
| **Surprise-Modulated Plasticity** (novelty-scaled fast weights) | — | — | — | **Yes (New)** |
| **Sink-Gated Consolidation & Salience-Weighted LTM Protection** | — | — | — | **Yes (New)** |
| **Plug-and-Play MCP Server + HTTP Bridge + Harness Auto-Init** | — | — | — | **Yes (New)** |

### Key Quality-of-Life Features
- **Zero API keys, zero model downloads, zero Python runtime required**: built-in code-aware hybrid embedder (splits `snake_case`/`camelCase`, bigrams, char trigrams) + pluggable `Embedder` trait.
- **Automatic contradiction superseding**: updating a preference or decision (e.g. migrating `npm` -> `bun` or `Postgres 15` -> `17`) automatically supersedes the stale record so agents never hallucinate outdated conventions.
- **Project-scoped namespaces + `global` preferences**: project memories stay isolated while global user preferences apply everywhere.
- **Interpretable live telemetry**: inspect `stm_to_ltm`, `ltm_to_stm`, `stm_to_sink`, `ltm_to_ltm`, `surprise`, and `plasticity_ratio` (`||P^t||_F / ||W||_F`) at any time.
- **Blazing-fast AVX2+FMA Rust**: up to **10.8× GEMV speedup**, **~122 µs** per `Plastic-CMM` neural step (`D=64`), and **~88 µs** median agent recall.

---

## 30-Second Quickstart

### 1. Install the CLI

Download the archive for your platform from [GitHub Releases](https://github.com/dylanler/cmm-rs/releases)
when available, or install from a checkout with Rust:

```bash
git clone https://github.com/dylanler/cmm-rs.git
cd cmm-rs
cargo install --locked --path crates/cmm-cli
```

### 2. One-Command Plug-and-Play Harness Setup

`cmm init <harness> --apply` automatically generates and safely merges the MCP server config without overwriting your existing MCP servers:

```bash
# Claude Code (project .mcp.json or global ~/.claude.json)
cmm init claude-code --project --apply
# Or via Claude CLI:
claude mcp add cmm -- cmm serve --stdio

# OpenAI Codex CLI (~/.codex/config.toml)
cmm init codex --apply

# T3 Code (.t3code/mcp.json)
cmm init t3-code --apply

# Google Antigravity (~/.gemini/antigravity/mcp_config.json)
cmm init antigravity --apply

# Cursor / Windsurf / All supported harnesses at once
cmm init cursor --apply
cmm init all          # dry-run preview for every harness
```

### 3. Use Directly from CLI or HTTP Bridge

```bash
# Store memories
cmm remember "Migrated webapp package manager from npm to bun" \
  --namespace webapp --kind preference --key pkg_mgr --importance 0.95

# Recall relevant context
cmm recall "which package manager should I use?" --namespace webapp --top-k 5

# Trigger sleep-like LTM consolidation
cmm consolidate --ticks 3

# Inspect interpretable CMM attention & plasticity telemetry
cmm telemetry

# Optional: start local HTTP JSON bridge for custom harnesses
cmm serve --http 127.0.0.1:7331
```

---

## Plug-and-Play Harness Setup

For a client that accepts an `mcpServers` JSON object, this is the minimal
configuration if `cmm` is on the client's PATH:

```json
{
  "mcpServers": {
    "cmm": { "command": "cmm", "args": ["serve", "--stdio"] }
  }
}
```

Add `"--store", "/absolute/path/to/memory.json"` to the argument list to use an
explicit store. Otherwise the store is `.cmm-rs/memory.json` under your home
directory (or relative to the working directory if no home is available).

mcp-name: io.github.dylanler/cmm-rs

### MCP Tools Exposed (`cmm serve --stdio`)

| MCP Tool | Purpose |
|---|---|
| `memory_remember` | Store facts, preferences, decisions, code context, or bug fixes into Plastic-CMM (auto STM/LTM gating + key superseding) |
| `memory_recall` | Hybrid semantic + lexical + neural synchronization recall with recall-driven reinforcement |
| `memory_consolidate` | Sleep-like LTM self-organization pass & STM-to-LTM promotion |
| `memory_telemetry` | Live interpretable attention weights (`stm_to_ltm`, `stm_to_sink`, `ltm_to_ltm`), `surprise`, and `plasticity_ratio` |
| `memory_inspect` | List active memories filtered by namespace |
| `memory_forget` | Remove a specific memory by ID |
| `memory_reset` | Reset neural state (and optionally clear stored records) |

**MCP Resources**: `cmm://memory/summary` (compact LTM context) and `cmm://memory/telemetry` (live JSON diagnostics).

### Embedding as a Rust Library

Run the [remember and recall example](crates/cmm-memory/examples/remember_and_recall.rs)
with `cargo run --locked -p cmm-memory --example remember_and_recall`.

```rust
use cmm_core::{CmmConfig, PlasticCmmCell};
use cmm_memory::{ContinuousMemoryEngine, MemoryKind, RememberRequest};

fn main() {
    // 1. High-level Continuous Agent Memory Engine
    let mut engine = ContinuousMemoryEngine::default_agent();
    engine.remember(RememberRequest {
        content: "Always run cargo clippy --all-targets before pushing".into(),
        namespace: "my-repo".into(),
        kind: MemoryKind::Preference,
        key: Some("lint_cmd".into()),
        tags: vec!["rust".into(), "ci".into()],
        importance: 0.9,
    });
    let hits = engine.recall("lint check before git push", Some("my-repo"), 3, false);
    println!("Top match: {} (score={:.3})", hits[0].content, hits[0].score);

    // 2. Low-level Neural Plastic-CMM Cell (for ML / RL / sequence modeling)
    let mut cell = PlasticCmmCell::new(CmmConfig::compact(32));
    let out = cell.step(&vec![0.1f32; 32]);
    println!(
        "STM->LTM={:.3} STM->Sink={:.3} Plasticity={:.3}",
        out.telemetry.attention.stm_to_ltm,
        out.telemetry.attention.stm_to_sink,
        out.telemetry.plasticity_ratio,
    );
}
```

---

## Evaluation Results & Benchmarks

Reproduce every number and chart below in ~10 seconds:

```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --bin cmm-eval
python3 scripts/plot_evals.py
```

### 1. Delayed Recall Across Distractor Horizons (3 Seeds, Mean ± SD)

Tests whether persistent LTM + plasticity preserves early information across long distractor horizons (`H = 8, 16, 32, 48`; random chance = 12.5%).

![Delayed Recall Horizon Scaling](docs/charts/01_delayed_recall_horizon.png)

| Architecture | H = 8 (%) | H = 16 (%) | H = 32 (%) | H = 48 (%) |
|---|---:|---:|---:|---:|
| **Plastic-CMM (Ours)** | 95.0 ± 4.9 | 88.3 ± 10.3 | **83.3 ± 13.0** | **86.1 ± 14.2** |
| CMM (Sakana AI) | **99.4 ± 0.8** | 88.3 ± 6.8 | 74.4 ± 10.3 | 82.8 ± 7.0 |
| LSTM (LayerNorm) | **99.4 ± 0.8** | **88.9 ± 6.3** | 65.0 ± 11.8 | 53.3 ± 15.5 |
| Plastic-CTM (Sakana AI) | 72.2 ± 10.2 | 35.6 ± 12.3 | 24.4 ± 3.4 | 22.2 ± 3.1 |
| CTM (Sakana AI) | 66.7 ± 8.9 | 33.3 ± 7.1 | 18.9 ± 7.7 | 14.4 ± 5.5 |
| CMM-STM (Ablation, No LTM) | 62.2 ± 11.3 | 25.6 ± 6.1 | 15.0 ± 1.4 | 16.7 ± 2.7 |

### 2. Continual Learning & Plasticity-Disabled Ablation

Replicates the Sequential Split-Task evaluation (Figure 18 of the Plastic CTM paper): disabling plasticity at inference time causes a **-25.0% Set A retention drop** in `Plastic-CTM`, while dual STM/LTM + sink-gated protection in `Plastic-CMM` achieves **100% Set A retention**.

![Continual Learning & Plasticity Ablation](docs/charts/02_continual_plasticity_ablation.png)

| Architecture | Variant | Set A Immediate (%) | Set A Retention (%) | Set B Accuracy (%) |
|---|---|---:|---:|---:|
| CTM | Baseline (No LTM / No Plasticity) | 100.0 | 73.3 | 53.3 |
| CMM | Dual STM/LTM | 100.0 | **100.0** | **81.7** |
| Plastic-CTM | Plasticity ON | 100.0 | 95.0 | 70.0 |
| Plastic-CTM | Plasticity OFF (Ablation) | 98.3 | 70.0 (**-25.0**) | 71.7 |
| **Plastic-CMM (Ours)** | **Full (Plasticity + Sink-Gated LTM)** | **100.0** | **100.0** | 71.7 |
| Plastic-CMM | Plasticity OFF (Ablation) | 100.0 | 100.0 | 68.3 |

### 3. Multi-Session Coding Agent Harness Memory Benchmark (100+ Turns)

Evaluates needle-in-a-haystack recall, preference retention, contradiction superseding (`npm` -> `bun`, `Postgres 15` -> `17`, `REST` -> `gRPC`), and namespace isolation across 100+ turns of realistic coding chatter.

![Multi-Session Coding Agent Memory Benchmark](docs/charts/03_agent_memory_benchmark.png)

| Memory System | Recall@1 (%) | Recall@3 (%) | MRR | Contradiction Resolution (%) | Avg Recall (µs) |
|---|---:|---:|---:|---:|---:|
| Sliding Window (Last 16 Turns) | 0.0 | 0.0 | 0.000 | 0.0 | 17.7 |
| Flat Vector Cosine Store | 50.0 | 70.0 | 0.583 | 33.3 | 8.0 |
| Flat Lexical Store | 70.0 | 100.0 | 0.850 | 33.3 | 112.2 |
| **Plastic-CMM (`cmm-rs`)** | **90.0** | **100.0** | **0.950** | **100.0** | **30.6** |

### 4. 500-Turn Adversarial Stress Test & Live NVIDIA L4 GPU Benchmark

Tests long-horizon coding-agent memory under **3-hop chained migrations (`v1 → v2 → v3`)**, **180+ keyword-poisoned distractors**, and **4-namespace isolation** (`backend`, `frontend`, `infra`, `global`) where naive vector/lexical/hybrid stores retrieve stale `v1`/`v2` facts or leak across namespaces. Also benchmarks the optional `wgpu` WGSL GPU shaders live on an **NVIDIA L4 (Vulkan 1.4)** via Modal (`scripts/modal_gpu_test.py`).

![Adversarial 500-Turn Stress Test and NVIDIA L4 GPU Benchmark](docs/charts/06_adversarial_stress_and_gpu.png)

**500-Turn Adversarial Stress Test**

| Memory System | Overall R@1 (%) | Overall R@3 (%) | MRR | Chained v1→v2→v3 (%) | Adversarial Noise (%) | 4-NS Isolation (%) | Avg Recall (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sliding Window (Last 32) | 8.3 | 8.3 | 0.083 | 0.0 | 0.0 | 25.0 | 116.5 |
| Flat Vector Store | 33.3 | 41.7 | 0.375 | 0.0 | 100.0 | 25.0 | 79.6 |
| Flat Lexical Store | 50.0 | 91.7 | 0.667 | 0.0 | 100.0 | 75.0 | 1,584.8 |
| Flat Hybrid (No CLS/Supersede) | 41.7 | 83.3 | 0.597 | 0.0 | 100.0 | 50.0 | 1,618.7 |
| **Plastic-CMM (`cmm-rs`)** | **100.0** | **100.0** | **1.000** | **100.0** | **100.0** | **100.0** | **175.2** |

**Live NVIDIA L4 (Vulkan) vs. CPU (AVX2+FMA) Compute Benchmark (end-to-end incl. PCIe transfer)**

| Workload | CPU (AVX2+FMA) | GPU (NVIDIA L4 Vulkan) | Speedup | Max Abs Diff vs CPU |
|---|---:|---:|---:|---:|
| `linear_seq (256×512→512)` | 3.71 ms | 6.08 ms | 0.61× *(CPU faster)* | `5.07e-7` |
| `linear_seq (512×512→1024)` | 15.16 ms | **10.93 ms** | **1.39×** | `6.26e-7` |
| `linear_seq (1024×512→1024)` | 29.12 ms | **18.74 ms** | **1.55×** | `5.36e-7` |
| `batch_dot (50k×256)` *(PCIe-bound)* | **4.20 ms** | 48.78 ms | 0.09× *(Auto keeps on CPU)* | `1.19e-6` |

> **Hardware-calibrated `Auto` dispatch**: Because host-uploaded `batch_dot` is O(N) FLOPs / O(N) bytes (PCIe-bound), `ComputeDevice::Auto` automatically keeps `batch_dot` and small Transformer projections on register-blocked AVX2+FMA/NEON CPU, and offloads large `linear_seq` GEMMs (≥64M FLOPs) to the shared process-wide `wgpu` GPU context.

### 5. Interpretable Attention & Surprise Telemetry

Mirrors Figure 12 of the CMM paper: `Plastic-CMM` exposes live attention routing (`STM -> LTM`, `LTM -> STM`, `LTM -> LTM`, `STM -> Sink`) alongside online prediction surprise and fast-weight plasticity norm.

![Interpretable Attention Telemetry](docs/charts/04_attention_telemetry.png)

### 6. Rust AVX2+FMA SIMD Optimization & Latency Scaling

Measured on a single x86_64 AVX2+FMA core (`--release`, LTO fat, `target-cpu=native`), using 4-row register-blocked AVX2+FMA GEMM/GEMV, zero-allocation recurrent cell scratch buffers, fast Padé `tanh`/`GELU`, incremental Frobenius plasticity tracking, and contiguous pre-tokenized recall indexing.

![Rust AVX2+FMA SIMD Speedup and Latency](docs/charts/05_rust_performance_simd.png)

| Benchmark | Metric | Result |
|---|---|---|
| 4-Row Blocked AVX2+FMA GEMV (`D=64`) | Speedup vs naive loop | **12.46×** (171 ns vs 2,124 ns) |
| 4-Row Blocked AVX2+FMA GEMV (`D=256`) | Speedup vs naive loop | **16.07×** (2.21 µs vs 35.46 µs) |
| `Plastic-CMM` Neural Step (`D=32`) | Latency / Throughput | **38.3 µs/step** (~26,135 steps/sec) |
| `Plastic-CMM` Neural Step (`D=64`) | Latency / Throughput | **67.0 µs/step** (~14,933 steps/sec) |
| Agent `remember()` (50–1,000 memories) | Median (p50) Latency | **69.4–76.6 µs** (constant $O(1)$ neural step) |
| Agent `recall()` (50 / 200 / 1,000 memories) | Median (p50) Latency | **22.8 µs / 74.2 µs / 370.8 µs** |

---

## Optional GPU Acceleration (`--features gpu`)

`cmm-rs` stays **zero-GPU-dependency by default** so it builds fast anywhere and runs in microseconds on CPU. Users with NVIDIA (Vulkan), AMD (Vulkan), Apple Silicon (Metal), or Windows (DX12) GPUs can opt into cross-platform **`wgpu`** GPU compute shaders for large Memory Transformer layers and batched memory-store recall:

```bash
# Build with optional cross-platform GPU compute support (Vulkan / Metal / DX12)
RUSTFLAGS="-C target-cpu=native" cargo build --release --features gpu --bin cmm

# Inspect detected CPU SIMD and GPU adapter
./target/release/cmm device

# Select compute device via CLI flag or CMM_DEVICE env var: auto | cpu | gpu
./target/release/cmm --device auto serve --stdio   # Uses discrete/integrated GPU for large ops, CPU for tiny ops
./target/release/cmm --device gpu  serve --stdio   # Prefer GPU compute shaders (lowers offload threshold)
./target/release/cmm --device cpu  serve --stdio   # Force CPU AVX2+FMA / NEON path
```

In Rust library code:

```rust
use cmm_core::{CmmConfig, ComputeDevice};
use cmm_memory::ContinuousMemoryEngine;

let cfg = CmmConfig::agent_default().with_device(ComputeDevice::Gpu);
let mut engine = ContinuousMemoryEngine::new(cfg);
println!("Active backend: {}", engine.device_info().active_backend);
```

> In `auto` mode, `cmm-rs` skips CPU-emulated software rasterizers (e.g. Mesa `llvmpipe`) and automatically falls back to register-blocked AVX2+FMA / NEON CPU kernels when no hardware GPU is present or when workloads are below the GPU dispatch threshold.

---

## Workspace Architecture

```text
cmm-rs/
├── crates/
│   ├── cmm-core/     # Zero-C-dep SIMD math, NLMs, Synchronization, Memory Transformer,
│   │                 # LSTM, CTM, CMM, Plastic-CTM, and unified Plastic-CMM
│   ├── cmm-memory/   # ContinuousMemoryEngine, code-aware LocalHybridEmbedder,
│   │                 # sink-gated consolidation, contradiction superseding, atomic persistence
│   ├── cmm-mcp/      # MCP JSON-RPC 2.0 stdio server, local HTTP bridge, harness auto-init
│   ├── cmm-cli/      # `cmm` CLI binary
│   └── cmm-eval/     # `cmm-eval` reproducible research + agentic + SIMD benchmark suite
├── scripts/
│   └── plot_evals.py # Generates publication-grade charts from eval_results/results.json
├── docs/charts/      # Evaluation PNG charts
└── eval_results/     # Raw JSON benchmark outputs
```

---

## References

1. Ciaran Regan, Kai Arulkumaran, Luke Darlow, Stefania Druga, Sebastian Risi, Llion Jones. *Continuous Memory Machines.* NeurIPS 2026 PALM Workshop. [arXiv:2610.07907](https://arxiv.org/abs/2610.07907)
2. Ciaran Regan, Kai Arulkumaran, Sebastian Risi, Llion Jones. *Differentiable Plastic Recurrent Neural Networks: A Systematic Evaluation.* TMLR 2026. [OpenReview](https://openreview.net/forum?id=8z0trg6tku)
3. Sakana AI Blog. *From Continuous Thought to Continuous Memory.* [pub.sakana.ai/cmm](https://pub.sakana.ai/cmm)

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md) for project development.
