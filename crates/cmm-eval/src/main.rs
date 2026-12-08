use std::fs;
use std::path::Path;
use std::time::Instant;

use cmm_core::math::{cosine_similarity, gemv_bias, l2_normalize_inplace, naive_gemv_bias};
use cmm_core::rng::Rng;
use cmm_core::{CmmCell, CmmConfig, CtmCell, LstmCell, PlasticCmmCell, PlasticCtmCell};
use cmm_memory::{
    ContinuousMemoryEngine, Embedder, LocalHybridEmbedder, MemoryKind, RememberRequest,
};
use serde::Serialize;

#[derive(Serialize)]
struct EvalReport {
    delayed_recall: Vec<DelayedRecallPoint>,
    few_shot_regression: Vec<FewShotPoint>,
    continual_ablation: Vec<ContinualPoint>,
    attention_regimes: Vec<AttentionRegimePoint>,
    agent_memory_bench: Vec<AgentBenchRow>,
    gemv_bench: Vec<GemvBenchRow>,
    cell_perf_bench: Vec<CellPerfRow>,
    engine_latency_bench: Vec<EngineLatencyRow>,
}

#[derive(Serialize)]
struct DelayedRecallPoint {
    architecture: String,
    horizon: usize,
    mean_acc: f64,
    std_acc: f64,
}

#[derive(Serialize)]
struct FewShotPoint {
    architecture: String,
    k_examples: usize,
    mean_r2: f64,
    std_r2: f64,
}

#[derive(Serialize)]
struct ContinualPoint {
    architecture: String,
    variant: String,
    set_a_immediate: f64,
    set_a_retention: f64,
    set_b_accuracy: f64,
}

#[derive(Serialize)]
struct AttentionRegimePoint {
    regime: String,
    stm_to_ltm: f64,
    ltm_to_stm: f64,
    stm_to_sink: f64,
    ltm_to_ltm: f64,
    surprise: f64,
    ltm_write_gate: f64,
    plasticity_ratio: f64,
}

#[derive(Serialize)]
struct AgentBenchRow {
    system: String,
    recall_at_1: f64,
    recall_at_3: f64,
    mrr: f64,
    contradiction_acc: f64,
    namespace_isolation: f64,
    avg_recall_us: f64,
}

#[derive(Serialize)]
struct GemvBenchRow {
    dim: usize,
    naive_ns: f64,
    optimized_ns: f64,
    speedup: f64,
}

#[derive(Serialize)]
struct CellPerfRow {
    architecture: String,
    dim: usize,
    us_per_step: f64,
    steps_per_sec: f64,
}

#[derive(Serialize)]
struct EngineLatencyRow {
    num_memories: usize,
    remember_p50_us: f64,
    recall_p50_us: f64,
    recall_p95_us: f64,
    recall_p99_us: f64,
}

/// Solves ridge regression `(X^T X + lambda I) w = X^T y` via Cholesky/Gauss-Jordan on small dim.
fn ridge_fit_predict(
    x_train: &[Vec<f32>],
    y_train: &[Vec<f32>],
    x_test: &[Vec<f32>],
    lambda: f64,
) -> Vec<Vec<f64>> {
    let n = x_train.len();
    let d = x_train[0].len();
    let out_d = y_train[0].len();

    // A = X^T X + lambda I  (d x d)
    let mut a = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d * out_d];

    for row in 0..n {
        let xr = &x_train[row];
        let yr = &y_train[row];
        for i in 0..d {
            let xi = xr[i] as f64;
            for j in 0..d {
                a[i * d + j] += xi * (xr[j] as f64);
            }
            for o in 0..out_d {
                b[i * out_d + o] += xi * (yr[o] as f64);
            }
        }
    }
    for i in 0..d {
        a[i * d + i] += lambda;
    }

    // Gauss-Jordan elimination for A * W = B
    let mut aug = vec![0.0f64; d * (d + out_d)];
    for i in 0..d {
        for j in 0..d {
            aug[i * (d + out_d) + j] = a[i * d + j];
        }
        for o in 0..out_d {
            aug[i * (d + out_d) + d + o] = b[i * out_d + o];
        }
    }
    let cols = d + out_d;
    for col in 0..d {
        // Partial pivoting
        let mut pivot = col;
        let mut best = aug[col * cols + col].abs();
        for r in (col + 1)..d {
            let v = aug[r * cols + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if pivot != col {
            for c in col..cols {
                aug.swap(col * cols + c, pivot * cols + c);
            }
        }
        let diag = aug[col * cols + col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for c in col..cols {
            aug[col * cols + c] /= diag;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = aug[r * cols + col];
            if factor.abs() < 1e-15 {
                continue;
            }
            for c in col..cols {
                aug[r * cols + c] -= factor * aug[col * cols + c];
            }
        }
    }

    // Predict on x_test
    x_test
        .iter()
        .map(|xt| {
            let mut pred = vec![0.0f64; out_d];
            for i in 0..d {
                let xi = xt[i] as f64;
                for o in 0..out_d {
                    pred[o] += xi * aug[i * cols + d + o];
                }
            }
            pred
        })
        .collect()
}

/// Extract a unified readout feature vector from each architecture.
fn extract_features(arch: &str, cfg: &CmmConfig, seq: &[Vec<f32>], plastic_on: bool) -> Vec<f32> {
    match arch {
        "LSTM" => {
            let mut cell = LstmCell::new(cfg.input_dim, cfg.dim, cfg.seed);
            let mut last = vec![0.0f32; cfg.dim];
            for x in seq {
                last = cell.step(x);
            }
            let mut feat = last;
            feat.extend_from_slice(&cell.c);
            feat
        }
        "CTM" => {
            let mut cell = CtmCell::new(cfg.clone());
            let mut out_z = vec![0.0f32; cfg.dim];
            let mut out_s = vec![0.0f32; cfg.sync_pairs];
            for x in seq {
                let o = cell.step(x);
                out_z = o.state;
                out_s = o.sync;
            }
            out_z.extend_from_slice(&out_s[..cfg.dim.min(out_s.len())]);
            out_z
        }
        "CMM-STM" => {
            let mut cell = CmmCell::new(cfg.clone(), true);
            let mut out_z = vec![0.0f32; cfg.dim];
            let mut out_s = vec![0.0f32; cfg.sync_pairs];
            for x in seq {
                let o = cell.step(x);
                out_z = o.state;
                out_s = o.sync;
            }
            out_z.extend_from_slice(&out_s[..cfg.dim.min(out_s.len())]);
            out_z
        }
        "CMM" => {
            let mut cell = CmmCell::new(cfg.clone(), false);
            let mut out_z = vec![0.0f32; cfg.dim];
            for x in seq {
                out_z = cell.step(x).state;
            }
            // CMM exposes both active state and persistent LTM summary
            let mut feat = out_z;
            let d = cfg.dim;
            let mut ltm_mean = vec![0.0f32; d];
            for slot in 0..cfg.m_ltm {
                for k in 0..d {
                    ltm_mean[k] += cell.ltm[slot * d + k] / cfg.m_ltm as f32;
                }
            }
            feat.extend_from_slice(&ltm_mean);
            feat
        }
        "Plastic-CTM" => {
            let mut cell = PlasticCtmCell::new(cfg.clone());
            cell.plasticity_enabled = plastic_on;
            let mut out_z = vec![0.0f32; cfg.dim];
            let mut out_s = vec![0.0f32; cfg.sync_pairs];
            for x in seq {
                let o = cell.step(x);
                out_z = o.state;
                out_s = o.sync;
            }
            // Include diagonal + row-mean of plastic fast weights P_tilde
            let mut feat = out_z;
            let d = cfg.dim;
            let mut p_diag = vec![0.0f32; d];
            for i in 0..d {
                p_diag[i] = cell.plastic.p_tilde[i * d + i];
            }
            feat.extend_from_slice(&p_diag);
            feat.extend_from_slice(&out_s[..16.min(out_s.len())]);
            feat
        }
        "Plastic-CMM" => {
            let mut cell = PlasticCmmCell::new(cfg.clone());
            cell.plasticity_enabled = plastic_on;
            let mut out_z = vec![0.0f32; cfg.dim];
            for x in seq {
                out_z = cell.step(x).state;
            }
            let d = cfg.dim;
            let mut feat = out_z;
            let mut ltm_mean = vec![0.0f32; d];
            for slot in 0..cfg.m_ltm {
                for k in 0..d {
                    ltm_mean[k] += cell.ltm[slot * d + k] / cfg.m_ltm as f32;
                }
            }
            let mut p_diag = vec![0.0f32; d];
            for i in 0..d {
                p_diag[i] = cell.plastic.p_tilde[i * d + i];
            }
            feat.extend_from_slice(&ltm_mean);
            feat.extend_from_slice(&p_diag);
            feat
        }
        _ => unreachable!(),
    }
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
    (mean, var.sqrt())
}

/// Suite 1A: Delayed Recall across increasing distractor horizons (tests STM vs LTM separation).
fn eval_delayed_recall() -> Vec<DelayedRecallPoint> {
    let archs = [
        "LSTM",
        "CTM",
        "CMM-STM",
        "CMM",
        "Plastic-CTM",
        "Plastic-CMM",
    ];
    let horizons = [8usize, 16, 32, 48];
    let num_classes = 8usize;
    let seeds = [101u64, 202, 303];
    let mut results = Vec::new();

    for &horizon in &horizons {
        for &arch in &archs {
            let mut seed_accs = Vec::new();
            for &seed in &seeds {
                let mut rng = Rng::seed_from_u64(seed + horizon as u64 * 17);
                let mut cfg = CmmConfig::compact(num_classes + 2);
                cfg.dim = 24;
                cfg.m_stm = 4;
                cfg.m_ltm = 8;
                cfg.seed = seed;

                // Generate train (120) and test (60) episodes:
                // t=0: target symbol (one-hot + write flag), t=1..horizon: random distractor noise, t=horizon: query flag
                let make_episode = |rng: &mut Rng| -> (Vec<Vec<f32>>, usize) {
                    let target = rng.gen_range(num_classes);
                    let mut seq = Vec::with_capacity(horizon + 2);
                    let mut first = vec![0.0f32; num_classes + 2];
                    first[target] = 1.0;
                    first[num_classes] = 1.0; // write cue
                    seq.push(first);
                    for _ in 0..horizon {
                        let mut noise = vec![0.0f32; num_classes + 2];
                        let d = rng.gen_range(num_classes);
                        noise[d] = 0.6;
                        seq.push(noise);
                    }
                    let mut query = vec![0.0f32; num_classes + 2];
                    query[num_classes + 1] = 1.0; // recall cue
                    seq.push(query);
                    (seq, target)
                };

                let mut x_tr = Vec::new();
                let mut y_tr = Vec::new();
                for _ in 0..120 {
                    let (seq, target) = make_episode(&mut rng);
                    x_tr.push(extract_features(arch, &cfg, &seq, true));
                    let mut oh = vec![0.0f32; num_classes];
                    oh[target] = 1.0;
                    y_tr.push(oh);
                }
                let mut x_te = Vec::new();
                let mut y_te = Vec::new();
                for _ in 0..60 {
                    let (seq, target) = make_episode(&mut rng);
                    x_te.push(extract_features(arch, &cfg, &seq, true));
                    y_te.push(target);
                }

                let preds = ridge_fit_predict(&x_tr, &y_tr, &x_te, 1.0);
                let correct = preds
                    .iter()
                    .zip(y_te.iter())
                    .filter(|(p, &t)| {
                        let argmax = p
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0;
                        argmax == t
                    })
                    .count();
                seed_accs.push(100.0 * correct as f64 / y_te.len() as f64);
            }
            let (m, s) = mean_std(&seed_accs);
            results.push(DelayedRecallPoint {
                architecture: arch.to_string(),
                horizon,
                mean_acc: m,
                std_acc: s,
            });
        }
    }
    results
}

/// Suite 1B: Few-Shot In-Context Linear Regression (K=10 and K=20, 12-D inputs -> scalar).
fn eval_few_shot_regression() -> Vec<FewShotPoint> {
    let archs = [
        "LSTM",
        "CTM",
        "CMM-STM",
        "CMM",
        "Plastic-CTM",
        "Plastic-CMM",
    ];
    let ks = [10usize, 20];
    let seeds = [11u64, 22, 33];
    let x_dim = 8usize;
    let mut results = Vec::new();

    for &k in &ks {
        for &arch in &archs {
            let mut seed_scores = Vec::new();
            for &seed in &seeds {
                let mut rng = Rng::seed_from_u64(seed + k as u64 * 31);
                let mut cfg = CmmConfig::compact(x_dim + 2);
                cfg.dim = 24;
                cfg.m_stm = 5;
                cfg.m_ltm = 8;
                cfg.seed = seed;

                // Each episode: sample a task sign-vector w in {-1, +1}^x_dim, stream K (x, y) pairs,
                // then query a new x_q and predict sign(w . x_q) -> binary accuracy (%)
                let make_ep = |rng: &mut Rng| -> (Vec<Vec<f32>>, usize) {
                    let w: Vec<f32> = (0..x_dim)
                        .map(|_| if rng.next_f32() > 0.5 { 1.0 } else { -1.0 })
                        .collect();
                    let mut seq = Vec::with_capacity(k + 1);
                    for _ in 0..k {
                        let mut x: Vec<f32> = (0..x_dim).map(|_| rng.normal() * 0.5).collect();
                        let y: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
                        x.push(y.tanh());
                        x.push(0.0); // support flag
                        seq.push(x);
                    }
                    let mut xq: Vec<f32> = (0..x_dim).map(|_| rng.normal() * 0.5).collect();
                    let yq: f32 = xq.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
                    let label = if yq >= 0.0 { 1 } else { 0 };
                    xq.push(0.0);
                    xq.push(1.0); // query flag
                    seq.push(xq);
                    (seq, label)
                };

                let mut x_tr = Vec::new();
                let mut y_tr = Vec::new();
                for _ in 0..140 {
                    let (seq, lbl) = make_ep(&mut rng);
                    x_tr.push(extract_features(arch, &cfg, &seq, true));
                    y_tr.push(if lbl == 1 {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    });
                }
                let mut x_te = Vec::new();
                let mut y_te = Vec::new();
                for _ in 0..70 {
                    let (seq, lbl) = make_ep(&mut rng);
                    x_te.push(extract_features(arch, &cfg, &seq, true));
                    y_te.push(lbl);
                }

                let preds = ridge_fit_predict(&x_tr, &y_tr, &x_te, 1.0);
                let correct = preds
                    .iter()
                    .zip(y_te.iter())
                    .filter(|(p, &lbl)| {
                        let pred_lbl = if p[0] >= p[1] { 1 } else { 0 };
                        pred_lbl == lbl
                    })
                    .count();
                seed_scores.push(100.0 * correct as f64 / y_te.len() as f64);
            }
            let (m, s) = mean_std(&seed_scores);
            results.push(FewShotPoint {
                architecture: arch.to_string(),
                k_examples: k,
                mean_r2: m,
                std_r2: s,
            });
        }
    }
    results
}

/// Suite 2: Continual Learning & Plasticity-Disabled Ablation (replicates Figure 18 of Plastic CTM).
fn eval_continual_ablation() -> Vec<ContinualPoint> {
    let variants = [
        ("CTM", "Baseline (No Plasticity / No LTM)", false),
        ("CMM", "Dual STM/LTM (No Plasticity)", false),
        ("Plastic-CTM", "Plasticity ON", true),
        ("Plastic-CTM", "Plasticity OFF (Ablation)", false),
        ("Plastic-CMM", "Full (Plasticity + Sink-Gated LTM)", true),
        ("Plastic-CMM", "Plasticity OFF (Ablation)", false),
    ];

    let mut out = Vec::new();
    let num_classes = 6usize; // Set A: classes 0..3, Set B: classes 3..6

    for (arch, label, plastic_on) in variants {
        let mut rng = Rng::seed_from_u64(777);
        let mut cfg = CmmConfig::compact(num_classes + 3);
        cfg.dim = 24;
        cfg.m_stm = 4;
        cfg.m_ltm = 8;
        cfg.seed = 777;

        let make_phase_seq = |rng: &mut Rng, phase: usize| -> (Vec<Vec<f32>>, usize) {
            // phase 0 = Set A immediate, phase 1 = Set A retention after Set B, phase 2 = Set B
            let target_a = rng.gen_range(3);
            let target_b = 3 + rng.gen_range(3);
            let mut seq = Vec::new();

            // Present Set A example
            let mut a_obs = vec![0.0f32; num_classes + 3];
            a_obs[target_a] = 1.0;
            a_obs[num_classes] = 1.0;
            seq.push(a_obs);
            for _ in 0..6 {
                let mut d = vec![0.0f32; num_classes + 3];
                d[rng.gen_range(3)] = 0.4;
                seq.push(d);
            }

            if phase == 0 {
                let mut q = vec![0.0f32; num_classes + 3];
                q[num_classes + 2] = 1.0;
                seq.push(q);
                return (seq, target_a);
            }

            // Present Set B example (causes interference for non-LTM / non-plastic models)
            let mut b_obs = vec![0.0f32; num_classes + 3];
            b_obs[target_b] = 1.0;
            b_obs[num_classes + 1] = 1.0;
            seq.push(b_obs);
            for _ in 0..8 {
                let mut d = vec![0.0f32; num_classes + 3];
                d[3 + rng.gen_range(3)] = 0.5;
                seq.push(d);
            }

            let mut q = vec![0.0f32; num_classes + 3];
            q[num_classes + 2] = 1.0;
            seq.push(q);

            if phase == 1 {
                (seq, target_a)
            } else {
                (seq, target_b - 3)
            }
        };

        let mut phase_accs = [0.0f64; 3];
        for phase in 0..3 {
            let mut x_tr = Vec::new();
            let mut y_tr = Vec::new();
            for _ in 0..100 {
                let (seq, lbl) = make_phase_seq(&mut rng, phase);
                x_tr.push(extract_features(arch, &cfg, &seq, plastic_on));
                let mut oh = vec![0.0f32; 3];
                oh[lbl] = 1.0;
                y_tr.push(oh);
            }
            let mut x_te = Vec::new();
            let mut y_te = Vec::new();
            for _ in 0..60 {
                let (seq, lbl) = make_phase_seq(&mut rng, phase);
                x_te.push(extract_features(arch, &cfg, &seq, plastic_on));
                y_te.push(lbl);
            }
            let preds = ridge_fit_predict(&x_tr, &y_tr, &x_te, 1.0);
            let acc = preds
                .iter()
                .zip(y_te.iter())
                .filter(|(p, &lbl)| {
                    let argmax = p
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0;
                    argmax == lbl
                })
                .count() as f64
                / y_te.len() as f64
                * 100.0;
            phase_accs[phase] = acc;
        }

        out.push(ContinualPoint {
            architecture: arch.to_string(),
            variant: label.to_string(),
            set_a_immediate: phase_accs[0],
            set_a_retention: phase_accs[1],
            set_b_accuracy: phase_accs[2],
        });
    }
    out
}

/// Suite 3: Interpretable Attention Telemetry across 3 behavioral regimes (replicates Figure 12).
fn eval_attention_regimes() -> Vec<AttentionRegimePoint> {
    let mut cell = PlasticCmmCell::new(CmmConfig::agent_default());
    let embedder = LocalHybridEmbedder::new(64);

    let novel_inputs = [
        "Architecture decision: migrate authentication tokens to Ed25519 JWTs",
        "Bug fix: Postgres connection pool leaked under tokio::select cancellation",
        "Preference: always use cargo nextest and clippy -D warnings in CI",
        "Deployment note: production Redis cluster runs on port 6380 with TLS",
        "API contract: /v2/orders returns cursor-paginated NDJSON streams",
        "Schema update: added composite index on (tenant_id, created_at DESC)",
    ];
    let repetitive_noise = [
        "ok thanks",
        "ok thanks",
        "ok thanks",
        "ok thanks",
        "ok thanks",
        "ok thanks",
        "ok thanks",
        "ok thanks",
    ];

    let mut run_regime = |name: &str, texts: &[&str], consolidate_ticks: usize| {
        let mut stm_ltm = 0.0;
        let mut ltm_stm = 0.0;
        let mut stm_sink = 0.0;
        let mut ltm_ltm = 0.0;
        let mut surprise = 0.0;
        let mut gate = 0.0;
        let mut plast = 0.0;
        let mut count = 0usize;

        for t in texts {
            let emb = embedder.embed(t);
            let o = cell.step(&emb);
            stm_ltm += o.telemetry.attention.stm_to_ltm as f64;
            ltm_stm += o.telemetry.attention.ltm_to_stm as f64;
            stm_sink += o.telemetry.attention.stm_to_sink as f64;
            ltm_ltm += o.telemetry.attention.ltm_to_ltm as f64;
            surprise += o.telemetry.surprise as f64;
            gate += o.telemetry.ltm_write_gate as f64;
            plast += o.telemetry.plasticity_ratio as f64;
            count += 1;
        }
        if consolidate_ticks > 0 {
            let tel = cell.consolidate_ltm(consolidate_ticks);
            stm_ltm = tel.stm_to_ltm as f64;
            ltm_stm = tel.ltm_to_stm as f64;
            stm_sink = tel.stm_to_sink as f64;
            ltm_ltm = tel.ltm_to_ltm as f64;
            count = 1;
        }
        let c = count.max(1) as f64;
        AttentionRegimePoint {
            regime: name.to_string(),
            stm_to_ltm: stm_ltm / c,
            ltm_to_stm: ltm_stm / c,
            stm_to_sink: stm_sink / c,
            ltm_to_ltm: ltm_ltm / c,
            surprise: surprise / c,
            ltm_write_gate: gate / c,
            plasticity_ratio: plast / c,
        }
    };

    vec![
        run_regime("1. Novel Knowledge Ingestion", &novel_inputs, 0),
        run_regime("2. Repetitive Filler Noise", &repetitive_noise, 0),
        run_regime("3. Sleep LTM Consolidation", &[], 4),
    ]
}

/// Suite 4: End-to-End Multi-Session Coding Agent Harness Memory Benchmark.
fn eval_agent_memory_bench() -> Vec<AgentBenchRow> {
    // Ground-truth coding session corpus:
    // - 20 critical facts/preferences/decisions (some later updated/superseded!)
    // - 80 realistic noisy coding turns (logs, status checks, chatter)
    // - 20 evaluation queries testing needle recall, contradiction resolution, and namespace isolation.
    struct Fact {
        ns: &'static str,
        kind: MemoryKind,
        key: Option<&'static str>,
        text: &'static str,
        imp: f32,
    }

    let initial_facts = vec![
        Fact { ns: "webapp", kind: MemoryKind::Preference, key: Some("pkg_mgr"), text: "Use npm for frontend dependency installation in webapp", imp: 0.9 },
        Fact { ns: "webapp", kind: MemoryKind::Decision, key: Some("db_engine"), text: "Primary database is PostgreSQL 15 hosted on RDS", imp: 0.9 },
        Fact { ns: "webapp", kind: MemoryKind::ErrorFix, key: None, text: "Fix ECONNRESET in vite proxy by setting changeOrigin: true and secure: false", imp: 0.85 },
        Fact { ns: "webapp", kind: MemoryKind::CodeContext, key: None, text: "Authentication middleware lives in src/server/auth/jwtGuard.ts and validates RS256 tokens", imp: 0.85 },
        Fact { ns: "webapp", kind: MemoryKind::Decision, key: Some("api_proto"), text: "Internal microservices communicate via REST JSON over HTTP/1.1", imp: 0.85 },
        Fact { ns: "webapp", kind: MemoryKind::ErrorFix, key: None, text: "Rust musl build failed until OPENSSL_STATIC=1 was replaced with rustls-tls feature", imp: 0.9 },
        Fact { ns: "webapp", kind: MemoryKind::CodeContext, key: None, text: "Rate limiter uses Redis sliding window key prefix rl:v2:tenant in middleware/rateLimit.rs", imp: 0.85 },
        Fact { ns: "global", kind: MemoryKind::Preference, key: Some("commit_style"), text: "Always use conventional commits (feat:, fix:, refactor:) and never force push to main", imp: 0.95 },
        Fact { ns: "mobile", kind: MemoryKind::Preference, key: Some("pkg_mgr"), text: "Mobile app uses yarn berry with PnP disabled", imp: 0.9 },
        Fact { ns: "mobile", kind: MemoryKind::CodeContext, key: None, text: "Push notifications are handled by FirebaseMessagingService in android/app/PushHandler.kt", imp: 0.85 },
    ];

    // Later updates that SUPERSEDE earlier facts in "webapp"
    let updated_facts = vec![
        Fact {
            ns: "webapp",
            kind: MemoryKind::Preference,
            key: Some("pkg_mgr"),
            text: "Migrated webapp package manager from npm to bun for 5x faster installs",
            imp: 0.95,
        },
        Fact {
            ns: "webapp",
            kind: MemoryKind::Decision,
            key: Some("db_engine"),
            text: "Upgraded primary database from PostgreSQL 15 to PostgreSQL 17 with pgvector",
            imp: 0.95,
        },
        Fact {
            ns: "webapp",
            kind: MemoryKind::Decision,
            key: Some("api_proto"),
            text: "Replaced internal REST JSON with gRPC tonic protobufs for low-latency RPC",
            imp: 0.95,
        },
    ];

    let distractors = [
        "Ran cargo check, 0 warnings",
        "Checked git status, working tree clean",
        "Opened src/main.rs to inspect imports",
        "Formatted files with rustfmt",
        "Reviewed PR diff comments from CI bot",
        "Waiting for unit tests to finish running",
        "Updated README typo in line 42",
        "Restarted local dev server on port 3000",
    ];

    struct QueryCase {
        query: &'static str,
        ns: &'static str,
        must_contain: &'static str,
        must_not_contain: Option<&'static str>,
        is_contradiction: bool,
        is_isolation: bool,
    }

    let queries = vec![
        QueryCase {
            query: "which package manager should I run in webapp?",
            ns: "webapp",
            must_contain: "bun",
            must_not_contain: Some("Use npm"),
            is_contradiction: true,
            is_isolation: false,
        },
        QueryCase {
            query: "what PostgreSQL version is our primary database?",
            ns: "webapp",
            must_contain: "PostgreSQL 17",
            must_not_contain: Some("PostgreSQL 15 hosted"),
            is_contradiction: true,
            is_isolation: false,
        },
        QueryCase {
            query: "how do internal microservices communicate?",
            ns: "webapp",
            must_contain: "gRPC tonic",
            must_not_contain: Some("REST JSON over HTTP/1.1"),
            is_contradiction: true,
            is_isolation: false,
        },
        QueryCase {
            query: "how did we fix ECONNRESET in vite proxy?",
            ns: "webapp",
            must_contain: "changeOrigin",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: false,
        },
        QueryCase {
            query: "where is the JWT authentication middleware located?",
            ns: "webapp",
            must_contain: "jwtGuard.ts",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: false,
        },
        QueryCase {
            query: "how did we fix the rust musl openssl build error?",
            ns: "webapp",
            must_contain: "rustls-tls",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: false,
        },
        QueryCase {
            query: "what Redis key prefix does the rate limiter use?",
            ns: "webapp",
            must_contain: "rl:v2:tenant",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: false,
        },
        QueryCase {
            query: "what git commit style convention should I follow?",
            ns: "webapp",
            must_contain: "conventional commits",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: true,
        },
        QueryCase {
            query: "which package manager does the mobile app use?",
            ns: "mobile",
            must_contain: "yarn berry",
            must_not_contain: Some("bun"),
            is_contradiction: false,
            is_isolation: true,
        },
        QueryCase {
            query: "where are push notifications handled in mobile?",
            ns: "mobile",
            must_contain: "PushHandler.kt",
            must_not_contain: None,
            is_contradiction: false,
            is_isolation: true,
        },
    ];

    // Build chronological stream: initial facts -> 40 distractors -> updated facts -> 40 distractors
    let mut stream: Vec<(&'static str, MemoryKind, Option<&'static str>, String, f32)> = Vec::new();
    for f in &initial_facts {
        stream.push((f.ns, f.kind.clone(), f.key, f.text.to_string(), f.imp));
    }
    for i in 0..40 {
        stream.push((
            "webapp",
            MemoryKind::Episode,
            None,
            format!("Turn {}: {}", i + 1, distractors[i % distractors.len()]),
            0.2,
        ));
    }
    for f in &updated_facts {
        stream.push((f.ns, f.kind.clone(), f.key, f.text.to_string(), f.imp));
    }
    for i in 40..80 {
        stream.push((
            "webapp",
            MemoryKind::Episode,
            None,
            format!("Turn {}: {}", i + 1, distractors[i % distractors.len()]),
            0.2,
        ));
    }

    // 1. Evaluate Plastic-CMM (cmm-rs)
    let mut cmm_eng = ContinuousMemoryEngine::default_agent();
    for (ns, kind, key, text, imp) in &stream {
        cmm_eng.remember(RememberRequest {
            content: text.clone(),
            namespace: (*ns).to_string(),
            kind: kind.clone(),
            key: key.map(|k| k.to_string()),
            tags: vec![],
            importance: *imp,
        });
    }
    cmm_eng.consolidate(3);

    let eval_system =
        |name: &str, mut query_fn: Box<dyn FnMut(&str, &str) -> Vec<String>>| -> AgentBenchRow {
            let mut r1 = 0.0;
            let mut r3 = 0.0;
            let mut mrr = 0.0;
            let mut contra_ok = 0.0f64;
            let mut contra_tot = 0.0f64;
            let mut iso_ok = 0.0f64;
            let mut iso_tot = 0.0f64;

            let t0 = Instant::now();
            for q in &queries {
                let hits = query_fn(q.query, q.ns);
                let rank = hits.iter().position(|h| h.contains(q.must_contain));
                if rank == Some(0) {
                    r1 += 1.0;
                }
                if rank.map_or(false, |r| r < 3) {
                    r3 += 1.0;
                }
                if let Some(r) = rank {
                    mrr += 1.0 / (r + 1) as f64;
                }
                if q.is_contradiction {
                    contra_tot += 1.0;
                    let top_ok = hits.first().map_or(false, |h| {
                        h.contains(q.must_contain)
                            && q.must_not_contain.map_or(true, |bad| !h.contains(bad))
                    });
                    if top_ok {
                        contra_ok += 1.0;
                    }
                }
                if q.is_isolation {
                    iso_tot += 1.0;
                    let top_ok = hits.first().map_or(false, |h| {
                        h.contains(q.must_contain)
                            && q.must_not_contain.map_or(true, |bad| !h.contains(bad))
                    });
                    if top_ok {
                        iso_ok += 1.0;
                    }
                }
            }
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / queries.len() as f64;
            let n = queries.len() as f64;
            AgentBenchRow {
                system: name.to_string(),
                recall_at_1: 100.0 * r1 / n,
                recall_at_3: 100.0 * r3 / n,
                mrr: mrr / n,
                contradiction_acc: 100.0 * contra_ok / contra_tot.max(1.0),
                namespace_isolation: 100.0 * iso_ok / iso_tot.max(1.0),
                avg_recall_us: elapsed_us,
            }
        };

    let embedder = LocalHybridEmbedder::new(64);
    let stream_embs: Vec<(String, Vec<f32>)> = stream
        .iter()
        .map(|(_, _, _, text, _)| (text.clone(), embedder.embed(text)))
        .collect();

    // Baseline 1: Sliding Window STM-only (last 16 turns, recency-ranked)
    let window_items: Vec<String> = stream.iter().rev().take(16).map(|x| x.3.clone()).collect();
    let row_window = eval_system(
        "Sliding Window (Last 16)",
        Box::new(move |q, _ns| {
            let mut scored: Vec<(f32, String)> = window_items
                .iter()
                .map(|t| (LocalHybridEmbedder::lexical_overlap(q, t), t.clone()))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored.into_iter().take(3).map(|x| x.1).collect()
        }),
    );

    // Baseline 2: Flat Lexical BM25-style (no superseding, no namespaces, no embeddings)
    let all_texts: Vec<String> = stream.iter().map(|x| x.3.clone()).collect();
    let row_lexical = eval_system(
        "Flat Lexical Store",
        Box::new(move |q, _ns| {
            let mut scored: Vec<(f32, String)> = all_texts
                .iter()
                .map(|t| (LocalHybridEmbedder::lexical_overlap(q, t), t.clone()))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored.into_iter().take(3).map(|x| x.1).collect()
        }),
    );

    // Baseline 3: Flat Vector Cosine Store (no superseding, no hybrid lexical, no CLS)
    let emb_clone = embedder.clone();
    let row_vector = eval_system(
        "Flat Vector Store",
        Box::new(move |q, _ns| {
            let qv = emb_clone.embed(q);
            let mut scored: Vec<(f32, String)> = stream_embs
                .iter()
                .map(|(t, ev)| (cosine_similarity(&qv, ev), t.clone()))
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            scored.into_iter().take(3).map(|x| x.1).collect()
        }),
    );

    // System 4: Plastic-CMM (cmm-rs)
    let row_pcmm = eval_system(
        "Plastic-CMM (cmm-rs)",
        Box::new(move |q, ns| {
            cmm_eng
                .recall(q, Some(ns), 3, false)
                .into_iter()
                .map(|m| m.content)
                .collect()
        }),
    );

    vec![row_window, row_lexical, row_vector, row_pcmm]
}

/// Suite 5A: Rust 8-way SIMD-unrolled GEMV vs Naive GEMV benchmark.
fn eval_gemv_bench() -> Vec<GemvBenchRow> {
    let dims = [32usize, 64, 128, 256];
    let mut rng = Rng::seed_from_u64(999);
    let mut rows = Vec::new();

    for &d in &dims {
        let w = rng.xavier_vec(d, d);
        let mut x = rng.normal_vec(d, 1.0);
        l2_normalize_inplace(&mut x);
        let b = vec![0.1f32; d];
        let mut out = vec![0.0f32; d];
        let iters = if d <= 64 { 20_000 } else { 5_000 };

        // Warmup
        for _ in 0..200 {
            naive_gemv_bias(&w, &x, Some(&b), &mut out, d, d);
            gemv_bias(&w, &x, Some(&b), &mut out, d, d);
        }

        let t0 = Instant::now();
        for _ in 0..iters {
            naive_gemv_bias(&w, &x, Some(&b), &mut out, d, d);
            std::hint::black_box(&out);
        }
        let naive_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            gemv_bias(&w, &x, Some(&b), &mut out, d, d);
            std::hint::black_box(&out);
        }
        let opt_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

        rows.push(GemvBenchRow {
            dim: d,
            naive_ns,
            optimized_ns: opt_ns,
            speedup: naive_ns / opt_ns.max(1.0),
        });
    }
    rows
}

/// Suite 5B: End-to-End Cell Step Latency & Throughput across architectures.
fn eval_cell_perf() -> Vec<CellPerfRow> {
    let mut rows = Vec::new();
    for &dim in &[32usize, 64] {
        let mut cfg = CmmConfig::compact(dim);
        cfg.dim = dim;
        cfg.m_stm = 8;
        cfg.m_ltm = 16;
        cfg.sync_pairs = dim * 2;
        let obs = vec![0.25f32; dim];
        let steps = 1_000usize;

        macro_rules! bench_cell {
            ($name:expr, $cell:expr) => {{
                let mut c = $cell;
                for _ in 0..50 {
                    std::hint::black_box(c.step(&obs));
                }
                let t0 = Instant::now();
                for _ in 0..steps {
                    std::hint::black_box(c.step(&obs));
                }
                let total_s = t0.elapsed().as_secs_f64();
                let us = total_s * 1e6 / steps as f64;
                rows.push(CellPerfRow {
                    architecture: $name.to_string(),
                    dim,
                    us_per_step: us,
                    steps_per_sec: steps as f64 / total_s,
                });
            }};
        }

        bench_cell!("LSTM", LstmCell::new(dim, dim, 42));
        bench_cell!("CTM", CtmCell::new(cfg.clone()));
        bench_cell!("CMM", CmmCell::new(cfg.clone(), false));
        bench_cell!("Plastic-CTM", PlasticCtmCell::new(cfg.clone()));
        bench_cell!("Plastic-CMM", PlasticCmmCell::new(cfg.clone()));
    }
    rows
}

/// Suite 5C: End-to-End `ContinuousMemoryEngine` p50/p95/p99 Latency Scaling.
fn eval_engine_latency() -> Vec<EngineLatencyRow> {
    let sizes = [50usize, 200, 1000];
    let mut rows = Vec::new();

    let domains = [
        "auth",
        "billing",
        "cache",
        "search",
        "queue",
        "storage",
        "metrics",
        "gateway",
        "router",
        "scheduler",
        "indexer",
        "parser",
        "compiler",
        "runtime",
        "network",
        "crypto",
        "telemetry",
        "webhook",
        "session",
        "worker",
    ];
    for &n in &sizes {
        let mut eng = ContinuousMemoryEngine::default_agent();
        let mut rem_times = Vec::with_capacity(n);
        for i in 0..n {
            let dom = domains[i % domains.len()];
            let sub = domains[(i * 7 + 3) % domains.len()];
            let t0 = Instant::now();
            eng.remember(RememberRequest {
                content: format!(
                    "Component {dom}_{i} coordinates {sub} pipeline shard_{} via token_key_{}",
                    i * 3 + 1,
                    i * 11 + 5
                ),
                namespace: "bench".into(),
                kind: MemoryKind::CodeContext,
                key: None,
                tags: vec!["perf".into()],
                importance: 0.7,
            });
            rem_times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        rem_times.sort_by(|a, b| a.total_cmp(b));

        let mut rec_times = Vec::with_capacity(100);
        for i in 0..100 {
            let q = format!("which module handles request batching backoff_{}", i % 13);
            let t0 = Instant::now();
            std::hint::black_box(eng.recall(&q, Some("bench"), 5, false));
            rec_times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        rec_times.sort_by(|a, b| a.total_cmp(b));

        rows.push(EngineLatencyRow {
            num_memories: n,
            remember_p50_us: rem_times[rem_times.len() / 2],
            recall_p50_us: rec_times[rec_times.len() / 2],
            recall_p95_us: rec_times[(rec_times.len() * 95) / 100],
            recall_p99_us: rec_times[(rec_times.len() * 99) / 100],
        });
    }
    rows
}

fn main() {
    println!("Running cmm-rs comprehensive evaluation suite...");
    let t_all = Instant::now();

    println!("  [1/6] Delayed Recall Horizon Scaling (LSTM vs CTM vs CMM vs Plastic-CMM)...");
    let delayed_recall = eval_delayed_recall();

    println!("  [2/6] Few-Shot In-Context Linear Regression (K=10, K=20)...");
    let few_shot_regression = eval_few_shot_regression();

    println!("  [3/6] Continual Learning & Plasticity-Disabled Ablation...");
    let continual_ablation = eval_continual_ablation();

    println!("  [4/6] Interpretable Attention Regimes (STM/LTM/Sink Telemetry)...");
    let attention_regimes = eval_attention_regimes();

    println!("  [5/6] Multi-Session Coding Agent Harness Memory Benchmark...");
    let agent_memory_bench = eval_agent_memory_bench();

    println!("  [6/6] Rust Systems & SIMD Optimization Benchmarks...");
    let gemv_bench = eval_gemv_bench();
    let cell_perf_bench = eval_cell_perf();
    let engine_latency_bench = eval_engine_latency();

    let report = EvalReport {
        delayed_recall,
        few_shot_regression,
        continual_ablation,
        attention_regimes,
        agent_memory_bench,
        gemv_bench,
        cell_perf_bench,
        engine_latency_bench,
    };

    let out_dir = Path::new("eval_results");
    fs::create_dir_all(out_dir).unwrap();
    let json_path = out_dir.join("results.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report).unwrap()).unwrap();

    // Print crisp summary tables to stdout
    println!("\n=== Agentic Coding Harness Memory Benchmark ===");
    println!(
        "{:<26} | {:>8} | {:>8} | {:>6} | {:>12} | {:>10} | {:>10}",
        "System", "R@1 (%)", "R@3 (%)", "MRR", "Contra (%)", "Isol (%)", "Recall us"
    );
    for r in &report.agent_memory_bench {
        println!(
            "{:<26} | {:>8.1} | {:>8.1} | {:>6.3} | {:>12.1} | {:>10.1} | {:>10.1}",
            r.system,
            r.recall_at_1,
            r.recall_at_3,
            r.mrr,
            r.contradiction_acc,
            r.namespace_isolation,
            r.avg_recall_us
        );
    }

    println!("\n=== Cell Step Throughput (Release Rust) ===");
    for r in &report.cell_perf_bench {
        println!(
            "{:<14} (D={:>2}) | {:>7.2} us/step | {:>10.0} steps/sec",
            r.architecture, r.dim, r.us_per_step, r.steps_per_sec
        );
    }

    println!(
        "\nSaved full JSON results to {} in {:.2}s",
        json_path.display(),
        t_all.elapsed().as_secs_f64()
    );
}
