#!/usr/bin/env python3
"""Generate publication-grade evaluation charts from eval_results/results.json."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "eval_results" / "results.json").read_text())
OUT = ROOT / "docs" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "legend.facecolor": "#0f172a",
    "legend.edgecolor": "#475569",
})

PALETTE = {
    "Plastic-CMM": "#38bdf8",   # bright sky cyan (hero)
    "CMM": "#a78bfa",           # violet
    "Plastic-CTM": "#34d399",   # emerald
    "LSTM": "#fbbf24",          # amber
    "CTM": "#fb7185",           # rose
    "CMM-STM": "#94a3b8",       # slate
}

# 1. Delayed Recall Horizon Scaling
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
archs = ["Plastic-CMM", "CMM", "LSTM", "Plastic-CTM", "CTM", "CMM-STM"]
for arch in archs:
    pts = sorted([p for p in DATA["delayed_recall"] if p["architecture"] == arch], key=lambda x: x["horizon"])
    xs = [p["horizon"] for p in pts]
    ys = [p["mean_acc"] for p in pts]
    es = [p["std_acc"] for p in pts]
    lw = 3.0 if arch == "Plastic-CMM" else (2.2 if arch == "CMM" else 1.7)
    ax.plot(xs, ys, marker="o", linewidth=lw, label=arch, color=PALETTE[arch], markersize=7 if arch == "Plastic-CMM" else 5)
    ax.fill_between(xs, [y - e for y, e in zip(ys, es)], [min(100, y + e) for y, e in zip(ys, es)], color=PALETTE[arch], alpha=0.10)

ax.axhline(12.5, color="#64748b", linestyle=":", linewidth=1.2, label="Random Chance (12.5%)")
ax.set_title("Delayed Recall Across Distractor Horizons (3 Seeds, Mean ± SD)")
ax.set_xlabel("Distractor Horizon (Steps Between Write & Recall)")
ax.set_ylabel("Recall Accuracy (%)")
ax.set_xticks([8, 16, 32, 48])
ax.set_ylim(0, 108)
ax.grid(True)
ax.legend(loc="lower left", ncol=2, frameon=True)
fig.tight_layout()
fig.savefig(OUT / "01_delayed_recall_horizon.png", dpi=180)
plt.close(fig)

# 2. Continual Learning & Plasticity-Disabled Ablation
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
rows = DATA["continual_ablation"]
labels = [f"{r['architecture']}\n({r['variant'].split('(')[0].strip()})" if "OFF" not in r["variant"] else f"{r['architecture']}\n(Plasticity OFF)" for r in rows]
x = np.arange(len(rows))
w = 0.26
b1 = ax.bar(x - w, [r["set_a_immediate"] for r in rows], w, label="Set A Immediate", color="#60a5fa")
b2 = ax.bar(x, [r["set_a_retention"] for r in rows], w, label="Set A Retention (After Set B)", color="#34d399")
b3 = ax.bar(x + w, [r["set_b_accuracy"] for r in rows], w, label="Set B Accuracy", color="#c084fc")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#e2e8f0")

ax.set_title("Continual Learning Retention & Plasticity-Disabled Ablation")
ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 114)
ax.grid(True, axis="y")
ax.legend(loc="lower right", frameon=True)
fig.tight_layout()
fig.savefig(OUT / "02_continual_plasticity_ablation.png", dpi=180)
plt.close(fig)

# 3. Multi-Session Coding Agent Harness Memory Benchmark
fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
ab = DATA["agent_memory_bench"]
sys_names = [r["system"] for r in ab]
x = np.arange(len(ab))
w = 0.20
m1 = ax.bar(x - 1.5 * w, [r["recall_at_1"] for r in ab], w, label="Recall@1 (%)", color="#38bdf8")
m2 = ax.bar(x - 0.5 * w, [r["recall_at_3"] for r in ab], w, label="Recall@3 (%)", color="#818cf8")
m3 = ax.bar(x + 0.5 * w, [r["mrr"] * 100.0 for r in ab], w, label="MRR × 100", color="#34d399")
m4 = ax.bar(x + 1.5 * w, [r["contradiction_acc"] for r in ab], w, label="Contradiction Resolution (%)", color="#fbbf24")

for bars in (m1, m2, m3, m4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8.5)

ax.set_title("Multi-Session Coding Agent Memory Benchmark (100+ Turn Horizon)", pad=28)
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(sys_names, fontsize=10)
ax.set_ylim(0, 112)
ax.grid(True, axis="y")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=True, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "03_agent_memory_benchmark.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 4. Interpretable Attention Telemetry Across Behavioral Regimes
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=180)
att = DATA["attention_regimes"]
regimes = [r["regime"].replace(". ", ".\n") for r in att]
x = np.arange(len(att))
w = 0.2
ax1.bar(x - 1.5 * w, [r["stm_to_ltm"] for r in att], w, label="STM → LTM (Read)", color="#38bdf8")
ax1.bar(x - 0.5 * w, [r["ltm_to_stm"] for r in att], w, label="LTM → STM (Write)", color="#34d399")
ax1.bar(x + 0.5 * w, [r["ltm_to_ltm"] for r in att], w, label="LTM → LTM (Organize)", color="#a78bfa")
ax1.bar(x + 1.5 * w, [r["stm_to_sink"] for r in att], w, label="STM → Sink (Bypass)", color="#fb7185")
ax1.set_title("Memory Transformer Attention Mass")
ax1.set_ylabel("Mean Attention Weight")
ax1.set_xticks(x)
ax1.set_xticklabels(regimes, fontsize=9)
ax1.set_ylim(0, 0.72)
ax1.grid(True, axis="y")
ax1.legend(fontsize=8.5, loc="upper right")

ax2.bar(x - 0.2, [r["surprise"] for r in att], 0.35, label="Prediction Surprise", color="#fbbf24")
ax2.bar(x + 0.2, [r["plasticity_ratio"] for r in att], 0.35, label="Plasticity ||P||/||W||", color="#38bdf8")
ax2.set_title("Online Surprise & Fast-Weight Plasticity")
ax2.set_ylabel("Magnitude")
ax2.set_xticks(x)
ax2.set_xticklabels(regimes, fontsize=9)
ax2.set_ylim(0, 1.25)
ax2.grid(True, axis="y")
ax2.legend(fontsize=9, loc="upper right")

fig.suptitle("Plastic-CMM Interpretable Telemetry Across Regimes", fontsize=14, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "04_attention_telemetry.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 5. Rust AVX2+FMA SIMD Speedup & Engine Latency Scaling
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=180)
gb = DATA["gemv_bench"]
dims = [str(r["dim"]) for r in gb]
speedups = [r["speedup"] for r in gb]
bars = ax1.bar(dims, speedups, color=["#60a5fa", "#38bdf8", "#34d399", "#a78bfa"], width=0.55)
for bar, sp in zip(bars, speedups):
    ax1.text(bar.get_x() + bar.get_width() / 2, sp + 0.25, f"{sp:.2f}×", ha="center", va="bottom", fontweight="bold")
ax1.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.2)
ax1.set_title("Rust AVX2+FMA GEMV Speedup vs Naive")
ax1.set_xlabel("Matrix Dimension (D × D)")
ax1.set_ylabel("Speedup (×)")
ax1.set_ylim(0, max(speedups) * 1.2)
ax1.grid(True, axis="y")

el = DATA["engine_latency_bench"]
sizes = [str(r["num_memories"]) for r in el]
x2 = np.arange(len(el))
w2 = 0.24
ax2.bar(x2 - w2, [r["remember_p50_us"] for r in el], w2, label="remember() p50", color="#34d399")
ax2.bar(x2, [r["recall_p50_us"] for r in el], w2, label="recall() p50", color="#38bdf8")
ax2.bar(x2 + w2, [r["recall_p99_us"] for r in el], w2, label="recall() p99", color="#fbbf24")
for idx, r in enumerate(el):
    ax2.text(idx - w2, r["remember_p50_us"] + 30, f"{r['remember_p50_us']:.0f}µs", ha="center", fontsize=8)
    ax2.text(idx, r["recall_p50_us"] + 30, f"{r['recall_p50_us']:.0f}µs", ha="center", fontsize=8)
    ax2.text(idx + w2, r["recall_p99_us"] + 30, f"{r['recall_p99_us']:.0f}µs", ha="center", fontsize=8)
ax2.set_title("Agent Memory Latency (Release Rust)")
ax2.set_xlabel("Active Stored Memories")
ax2.set_ylabel("Latency (µs, lower is better)")
ax2.set_xticks(x2)
ax2.set_xticklabels(sizes)
ax2.set_ylim(0, max(r["recall_p99_us"] for r in el) * 1.18)
ax2.grid(True, axis="y")
ax2.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(OUT / "05_rust_performance_simd.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# 6. Adversarial 500-Turn Stress Test & CPU vs GPU Compute Benchmark
adv = DATA.get("adversarial_stress_bench", [])
gpub = DATA.get("gpu_compute_bench", [])
if adv:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=180)
    names = [
        r["system"]
        .replace(" (Last 32)", "\n(Last 32)")
        .replace(" (No CLS/Supersede)", "\n(No CLS/Supersede)")
        .replace(" (cmm-rs)", "\n(cmm-rs)")
        for r in adv
    ]
    x = np.arange(len(adv))
    w = 0.25
    r1 = [r["overall_r1"] for r in adv]
    ch = [r["chained_update_acc"] for r in adv]
    iso = [r["cross_ns_isolation"] for r in adv]

    ax1.bar(x - w, r1, w, label="Overall R@1 (%)", color="#38bdf8")
    ax1.bar(x, ch, w, label="Chained v1→v2→v3 (%)", color="#a78bfa")
    ax1.bar(x + w, iso, w, label="4-NS Isolation (%)", color="#34d399")
    for idx in range(len(adv)):
        ax1.text(idx - w, r1[idx] + 2, f"{r1[idx]:.0f}", ha="center", fontsize=8, fontweight="bold")
        ax1.text(idx, ch[idx] + 2, f"{ch[idx]:.0f}", ha="center", fontsize=8)
        ax1.text(idx + w, iso[idx] + 2, f"{iso[idx]:.0f}", ha="center", fontsize=8)
    ax1.set_title("500-Turn Adversarial Stress Test", fontsize=11.5)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    if gpub:
        wlabels = [
            r["workload"]
            .replace(" (", "\n(")
            .replace("->", "→")
            for r in gpub
        ]
        xg = np.arange(len(gpub))
        wg = 0.34
        cpu_ms = [r["cpu_ms"] for r in gpub]
        gpu_ms = [r["gpu_ms"] for r in gpub]
        gpu_active = any(r["gpu_active"] for r in gpub)
        gpu_lbl = "wgpu GPU (w/ PCIe)" if gpu_active else "CPU Fallback (No GPU)"
        ax2.bar(xg - wg / 2, cpu_ms, wg, label="CPU (AVX2+FMA)", color="#60a5fa")
        ax2.bar(xg + wg / 2, gpu_ms, wg, label=gpu_lbl, color="#f472b6" if gpu_active else "#94a3b8")
        for idx, r in enumerate(gpub):
            top = max(cpu_ms[idx], gpu_ms[idx])
            ax2.text(
                idx,
                top * 1.04 + 0.05,
                f"{r['speedup']:.2f}×",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#34d399" if r["speedup"] > 1.05 else "#e2e8f0",
            )
        title_suffix = gpub[0]["gpu_backend"].split("+")[0].strip() if gpu_active else "CPU Fallback"
        ax2.set_title(f"CPU vs {title_suffix}", fontsize=11.5)
        ax2.set_ylabel("Latency (ms, lower is better)")
        ax2.set_xticks(xg)
        ax2.set_xticklabels(wlabels, fontsize=7.5)
        ax2.set_ylim(0, max(max(cpu_ms), max(gpu_ms)) * 1.24)
        ax2.grid(True, axis="y")
        ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "06_adversarial_stress_and_gpu.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

print("Generated 6 charts in", OUT)
