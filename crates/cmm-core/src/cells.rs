//! Recurrent memory cell architectures:
//! - `LstmCell`: Layer-normalized LSTM baseline
//! - `CtmCell`: Continuous Thought Machine (Sakana AI, 2025)
//! - `CmmCell`: Continuous Memory Machine (Sakana AI, 2026) + `CMM-STM` ablation
//! - `PlasticCtmCell`: Plastic CTM with synchronization-driven fast weights (Sakana AI, 2026)
//! - `PlasticCmmCell`: Unified Plastic-CMM (our research improvement combining dual STM/LTM
//!   Transformer + Sink-Gated Consolidation + Surprise-Modulated Synchronization Plasticity
//!   + Salience-Weighted LTM Protection)

use serde::{Deserialize, Serialize};

use crate::device::{ComputeDevice, ComputeRuntime, DeviceInfo};
use crate::math::{fast_tanh, gemv_bias, l2_norm, layer_norm_simple_inplace, sigmoid};
use crate::nlm::NeuronLevelModels;
use crate::rng::Rng;
use crate::sync::{DensePlasticState, PairedSynchronization};
use crate::transformer::{AttentionTelemetry, MemoryTransformer, TransformerWorkspace};

/// Reusable scratch buffers for zero-allocation recurrent cell steps.
#[derive(Clone, Debug, Default)]
struct CellScratch {
    concat: Vec<f32>,
    proj: Vec<f32>,
    a_t: Vec<f32>,
    ltm_tilde: Vec<f32>,
    stm_tilde: Vec<f32>,
    z_next: Vec<f32>,
    sync_out: Vec<f32>,
}

impl CellScratch {
    #[inline]
    fn ensure(
        &mut self,
        concat_dim: usize,
        dim: usize,
        m_ltm: usize,
        m_stm: usize,
        sync_pairs: usize,
    ) {
        if self.concat.len() != concat_dim {
            self.concat.resize(concat_dim, 0.0);
        }
        if self.proj.len() != dim {
            self.proj.resize(dim, 0.0);
            self.a_t.resize(dim, 0.0);
            self.z_next.resize(dim, 0.0);
        }
        if self.ltm_tilde.len() != m_ltm * dim {
            self.ltm_tilde.resize(m_ltm * dim, 0.0);
        }
        if self.stm_tilde.len() != m_stm * dim {
            self.stm_tilde.resize(m_stm * dim, 0.0);
        }
        if self.sync_out.len() != sync_pairs {
            self.sync_out.resize(sync_pairs, 0.0);
        }
    }
}

/// Configuration for CTM / CMM / Plastic-CTM / Plastic-CMM architectures.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CmmConfig {
    /// External observation / input embedding dimension.
    pub input_dim: usize,
    /// Latent neuron dimension `D`.
    pub dim: usize,
    /// Short-term memory sliding window length `M_S`.
    pub m_stm: usize,
    /// Long-term memory persistent slot count `M_L`.
    pub m_ltm: usize,
    /// Hidden width inside each Neuron-Level Model MLP.
    pub nlm_hidden: usize,
    /// Number of attention heads in the Memory Transformer.
    pub num_heads: usize,
    /// Number of Transformer layers.
    pub num_layers: usize,
    /// Number of synchronization pairs for the readout representation.
    pub sync_pairs: usize,
    /// Fast-weight plasticity strength `beta` (Plastic CTM & Plastic-CMM).
    pub plasticity_beta: f32,
    /// Sink-gate threshold for adaptive consolidation (Plastic-CMM).
    pub sink_gate_threshold: f32,
    /// Surprise modulation gain for plasticity (Plastic-CMM).
    pub surprise_gain: f32,
    /// Compute device preference (`auto`, `cpu`, or `gpu` when compiled with `--features gpu`).
    #[serde(default)]
    pub device: ComputeDevice,
    /// Deterministic initialization seed.
    pub seed: u64,
}

impl Default for CmmConfig {
    fn default() -> Self {
        Self::agent_default()
    }
}

impl CmmConfig {
    /// Fast, compact config for unit tests and quick algorithmic benchmarks.
    pub fn compact(input_dim: usize) -> Self {
        Self {
            input_dim,
            dim: 32,
            m_stm: 6,
            m_ltm: 8,
            nlm_hidden: 8,
            num_heads: 4,
            num_layers: 1,
            sync_pairs: 64,
            plasticity_beta: 0.35,
            sink_gate_threshold: 0.45,
            surprise_gain: 1.5,
            device: ComputeDevice::Auto,
            seed: 42,
        }
    }

    /// Balanced production config for real-time coding agent memory (sub-millisecond step).
    pub fn agent_default() -> Self {
        Self {
            input_dim: 64,
            dim: 64,
            m_stm: 8,
            m_ltm: 16,
            nlm_hidden: 12,
            num_heads: 4,
            num_layers: 1,
            sync_pairs: 128,
            plasticity_beta: 0.40,
            sink_gate_threshold: 0.45,
            surprise_gain: 1.6,
            device: ComputeDevice::Auto,
            seed: 1337,
        }
    }

    pub fn with_device(mut self, device: ComputeDevice) -> Self {
        self.device = device;
        self
    }
}

/// Live interpretable telemetry emitted on every recurrent step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StepTelemetry {
    pub attention: AttentionTelemetry,
    /// Ratio ||P^t||_F / ||W||_F measuring active fast-weight adaptation.
    pub plasticity_ratio: f32,
    /// Normalized prediction surprise ||a^t - a_hat^t|| / ||a^t||.
    pub surprise: f32,
    /// Effective LTM write gate in [0, 1] (0 = fully bypassed via sink, 1 = full write).
    pub ltm_write_gate: f32,
    /// Fraction of LTM slots actively holding non-trivial energy.
    pub ltm_utilization: f32,
}

/// Output of a single recurrent step.
#[derive(Clone, Debug)]
pub struct StepOutput {
    /// Next activated state `z^{t+1}` of length `dim`.
    pub state: Vec<f32>,
    /// Synchronization readout vector `S^{t+1}` of length `sync_pairs`.
    pub sync: Vec<f32>,
    /// Interpretable memory and plasticity telemetry.
    pub telemetry: StepTelemetry,
}

/// Layer-normalized LSTM baseline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LstmCell {
    pub input_dim: usize,
    pub dim: usize,
    w_gates: Vec<f32>, // (4 * dim, input_dim + dim)
    b_gates: Vec<f32>, // (4 * dim)
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

impl LstmCell {
    pub fn new(input_dim: usize, dim: usize, seed: u64) -> Self {
        let mut rng = Rng::seed_from_u64(seed);
        let concat_dim = input_dim + dim;
        let mut b_gates = vec![0.0; 4 * dim];
        // Initialize forget-gate bias to +1.0 (standard best practice)
        for i in dim..2 * dim {
            b_gates[i] = 1.0;
        }
        Self {
            input_dim,
            dim,
            w_gates: rng.xavier_vec(4 * dim, concat_dim),
            b_gates,
            h: vec![0.0; dim],
            c: vec![0.0; dim],
        }
    }

    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    pub fn step(&mut self, obs: &[f32]) -> Vec<f32> {
        let mut concat = Vec::with_capacity(self.input_dim + self.dim);
        concat.extend_from_slice(&self.h);
        concat.extend_from_slice(obs);

        let mut gates = vec![0.0f32; 4 * self.dim];
        gemv_bias(
            &self.w_gates,
            &concat,
            Some(&self.b_gates),
            &mut gates,
            4 * self.dim,
            concat.len(),
        );

        let d = self.dim;
        for i in 0..d {
            let ig = sigmoid(gates[i]);
            let fg = sigmoid(gates[d + i]);
            let og = sigmoid(gates[2 * d + i]);
            let gg = gates[3 * d + i].tanh();
            self.c[i] = fg * self.c[i] + ig * gg;
            self.h[i] = og * self.c[i].tanh();
        }
        layer_norm_simple_inplace(&mut self.h, 1e-5);
        self.h.clone()
    }
}

/// Continuous Thought Machine (CTM) — Sakana AI (2025).
///
/// Maintains only a sliding Short-Term Memory `A^t` fed into Neuron-Level Models
/// and an exponentially decaying Synchronization readout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CtmCell {
    pub cfg: CmmConfig,
    w_syn: Vec<f32>, // (dim, dim + input_dim)
    b_syn: Vec<f32>,
    pub nlms: NeuronLevelModels,
    pub sync: PairedSynchronization,
    /// Sliding STM buffer of shape `(m_stm, dim)`.
    pub stm: Vec<f32>,
    /// Current activated state `z^t` of shape `(dim,)`.
    pub z: Vec<f32>,
}

impl CtmCell {
    pub fn new(cfg: CmmConfig) -> Self {
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let concat_dim = cfg.dim + cfg.input_dim;
        Self {
            w_syn: rng.xavier_vec(cfg.dim, concat_dim),
            b_syn: vec![0.0; cfg.dim],
            nlms: NeuronLevelModels::new(cfg.dim, cfg.m_stm, cfg.nlm_hidden, &mut rng),
            sync: PairedSynchronization::new(cfg.dim, cfg.sync_pairs, &mut rng),
            stm: vec![0.0; cfg.m_stm * cfg.dim],
            z: vec![0.0; cfg.dim],
            cfg,
        }
    }

    pub fn reset(&mut self) {
        self.stm.fill(0.0);
        self.z.fill(0.0);
        self.sync.reset();
    }

    pub fn step(&mut self, obs: &[f32]) -> StepOutput {
        let d = self.cfg.dim;
        let mut concat = Vec::with_capacity(d + self.cfg.input_dim);
        concat.extend_from_slice(&self.z);
        concat.extend_from_slice(obs);

        // Eq (1): a^t = f(z^t, o^t)
        let mut a_t = vec![0.0f32; d];
        gemv_bias(
            &self.w_syn,
            &concat,
            Some(&self.b_syn),
            &mut a_t,
            d,
            concat.len(),
        );
        layer_norm_simple_inplace(&mut a_t, 1e-5);

        // Shift sliding STM window left and append a^t
        self.stm.copy_within(d.., 0);
        self.stm[(self.cfg.m_stm - 1) * d..].copy_from_slice(&a_t);

        // Eq (2): z_i^{t+1} = g_i(A_i^t)
        let mut z_next = vec![0.0f32; d];
        self.nlms.forward(&self.stm, &mut z_next);
        self.z.copy_from_slice(&z_next);

        // Eq (3): S^{t+1}
        let mut sync_out = vec![0.0f32; self.cfg.sync_pairs];
        self.sync.update(&self.z, &mut sync_out);

        StepOutput {
            state: z_next,
            sync: sync_out,
            telemetry: StepTelemetry::default(),
        }
    }
}

/// Continuous Memory Machine (CMM) — Sakana AI (2026).
///
/// Augments CTM with a persistent matrix-valued Long-Term Memory `B^t` and a shared
/// Memory Transformer that jointly updates `[s, B^{t-1}, A^t]`.
/// Set `stm_only = true` to run the `CMM-STM` ablation from the paper.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CmmCell {
    pub cfg: CmmConfig,
    pub stm_only: bool,
    w_syn: Vec<f32>,
    b_syn: Vec<f32>,
    pub transformer: MemoryTransformer,
    pub nlms: NeuronLevelModels,
    pub sync: PairedSynchronization,
    /// Rolling Short-Term Memory `A^t` of shape `(m_stm, dim)`.
    pub stm: Vec<f32>,
    /// Persistent Long-Term Memory `B^t` of shape `(m_ltm, dim)`.
    pub ltm: Vec<f32>,
    /// Learned initial LTM state.
    ltm_init: Vec<f32>,
    pub z: Vec<f32>,
    #[serde(skip)]
    ws: TransformerWorkspace,
    #[serde(skip)]
    scratch: CellScratch,
    #[serde(skip)]
    runtime: ComputeRuntime,
}

impl CmmCell {
    pub fn new(cfg: CmmConfig, stm_only: bool) -> Self {
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let concat_dim = cfg.dim + cfg.input_dim;
        let m_ltm = if stm_only { 0 } else { cfg.m_ltm };
        let ltm_init = rng.normal_vec(m_ltm * cfg.dim, 0.02);
        let runtime = ComputeRuntime::new(cfg.device);
        Self {
            w_syn: rng.xavier_vec(cfg.dim, concat_dim),
            b_syn: vec![0.0; cfg.dim],
            transformer: MemoryTransformer::new(
                cfg.dim,
                cfg.num_heads,
                cfg.num_layers,
                2,
                &mut rng,
            ),
            nlms: NeuronLevelModels::new(cfg.dim, cfg.m_stm, cfg.nlm_hidden, &mut rng),
            sync: PairedSynchronization::new(cfg.dim, cfg.sync_pairs, &mut rng),
            stm: vec![0.0; cfg.m_stm * cfg.dim],
            ltm: ltm_init.clone(),
            ltm_init,
            z: vec![0.0; cfg.dim],
            ws: TransformerWorkspace::default(),
            scratch: CellScratch::default(),
            runtime,
            cfg,
            stm_only,
        }
    }

    pub fn set_device(&mut self, device: ComputeDevice) {
        self.cfg.device = device;
        self.runtime = ComputeRuntime::new(device);
    }

    pub fn reset(&mut self) {
        self.stm.fill(0.0);
        self.ltm.copy_from_slice(&self.ltm_init);
        self.z.fill(0.0);
        self.sync.reset();
    }

    pub fn step(&mut self, obs: &[f32]) -> StepOutput {
        let d = self.cfg.dim;
        let m_ltm = if self.stm_only { 0 } else { self.cfg.m_ltm };
        let concat_dim = d + self.cfg.input_dim;
        self.scratch
            .ensure(concat_dim, d, m_ltm, self.cfg.m_stm, self.cfg.sync_pairs);

        self.scratch.concat[..d].copy_from_slice(&self.z);
        self.scratch.concat[d..].copy_from_slice(obs);

        gemv_bias(
            &self.w_syn,
            &self.scratch.concat,
            Some(&self.b_syn),
            &mut self.scratch.a_t,
            d,
            concat_dim,
        );
        layer_norm_simple_inplace(&mut self.scratch.a_t, 1e-5);

        // Append a^t to rolling STM A^t (note: raw A^t stays rolling, A_tilde^t is discarded after NLMs!)
        self.stm.copy_within(d.., 0);
        self.stm[(self.cfg.m_stm - 1) * d..].copy_from_slice(&self.scratch.a_t);

        // Eq (4): s_tilde, B_tilde, A_tilde = Transformer(s, B^{t-1}, A^t)
        let attn_tel = self.transformer.forward(
            &self.ltm,
            m_ltm,
            &self.stm,
            self.cfg.m_stm,
            &mut self.scratch.ltm_tilde,
            &mut self.scratch.stm_tilde,
            &self.runtime,
            &mut self.ws,
        );

        if m_ltm > 0 {
            self.ltm.copy_from_slice(&self.scratch.ltm_tilde);
        }

        // NLMs run on transformed STM A_tilde^t
        self.nlms
            .forward(&self.scratch.stm_tilde, &mut self.scratch.z_next);
        self.z.copy_from_slice(&self.scratch.z_next);

        self.sync.update(&self.z, &mut self.scratch.sync_out);

        let ltm_util = compute_ltm_utilization(&self.ltm, m_ltm, d);
        StepOutput {
            state: self.scratch.z_next.clone(),
            sync: self.scratch.sync_out.clone(),
            telemetry: StepTelemetry {
                attention: attn_tel,
                plasticity_ratio: 0.0,
                surprise: 0.0,
                ltm_write_gate: if m_ltm > 0 { 1.0 } else { 0.0 },
                ltm_utilization: ltm_util,
            },
        }
    }
}

/// Plastic Continuous Thought Machine (Plastic CTM) — Sakana AI (2026).
///
/// Uses ongoing neural synchronization `z^{t+1} (z^{t+1})^T` to drive inference-time
/// fast-weight updates to the synapse matrix:
///     G^t = (W + P^t) / ||W + P^t||_F,   a^t = G^t W_down concat(z^t, o^t)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlasticCtmCell {
    pub cfg: CmmConfig,
    pub plasticity_enabled: bool,
    w_down: Vec<f32>, // (dim, dim + input_dim)
    w_slow: Vec<f32>, // (dim, dim)
    w_slow_norm: f32,
    b_syn: Vec<f32>,
    pub plastic: DensePlasticState,
    pub nlms: NeuronLevelModels,
    pub sync: PairedSynchronization,
    pub stm: Vec<f32>,
    pub z: Vec<f32>,
    #[serde(skip)]
    g_buf: Vec<f32>,
}

impl PlasticCtmCell {
    pub fn new(cfg: CmmConfig) -> Self {
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let concat_dim = cfg.dim + cfg.input_dim;
        let w_slow = rng.xavier_vec(cfg.dim, cfg.dim);
        let w_slow_norm = l2_norm(&w_slow);
        Self {
            w_down: rng.xavier_vec(cfg.dim, concat_dim),
            w_slow,
            w_slow_norm,
            b_syn: vec![0.0; cfg.dim],
            plastic: DensePlasticState::new(cfg.dim, cfg.plasticity_beta, &mut rng),
            nlms: NeuronLevelModels::new(cfg.dim, cfg.m_stm, cfg.nlm_hidden, &mut rng),
            sync: PairedSynchronization::new(cfg.dim, cfg.sync_pairs, &mut rng),
            stm: vec![0.0; cfg.m_stm * cfg.dim],
            z: vec![0.0; cfg.dim],
            g_buf: vec![0.0; cfg.dim * cfg.dim],
            plasticity_enabled: true,
            cfg,
        }
    }

    pub fn reset(&mut self) {
        self.stm.fill(0.0);
        self.z.fill(0.0);
        self.plastic.reset();
        self.sync.reset();
    }

    pub fn step(&mut self, obs: &[f32]) -> StepOutput {
        let d = self.cfg.dim;
        if self.g_buf.len() != d * d {
            self.g_buf.resize(d * d, 0.0);
        }

        let mut concat = Vec::with_capacity(d + self.cfg.input_dim);
        concat.extend_from_slice(&self.z);
        concat.extend_from_slice(obs);

        // W_down * concat(z^t, o^t)
        let mut proj = vec![0.0f32; d];
        gemv_bias(&self.w_down, &concat, None, &mut proj, d, concat.len());

        // Eq (7)-(8): G^t = (W + P^t) / ||W + P^t||_F, a^t = G^t * proj
        let p_ratio = self.plastic.effective_weights(
            &self.w_slow,
            self.w_slow_norm,
            self.plasticity_enabled,
            &mut self.g_buf,
        );
        let mut a_t = vec![0.0f32; d];
        gemv_bias(&self.g_buf, &proj, Some(&self.b_syn), &mut a_t, d, d);
        layer_norm_simple_inplace(&mut a_t, 1e-5);

        self.stm.copy_within(d.., 0);
        self.stm[(self.cfg.m_stm - 1) * d..].copy_from_slice(&a_t);

        let mut z_next = vec![0.0f32; d];
        self.nlms.forward(&self.stm, &mut z_next);
        self.z.copy_from_slice(&z_next);

        // Eq (6): Synchronization-driven fast-weight update
        if self.plasticity_enabled {
            self.plastic.update(&self.z, 1.0);
        }

        let mut sync_out = vec![0.0f32; self.cfg.sync_pairs];
        self.sync.update(&self.z, &mut sync_out);

        StepOutput {
            state: z_next,
            sync: sync_out,
            telemetry: StepTelemetry {
                attention: AttentionTelemetry::default(),
                plasticity_ratio: p_ratio,
                surprise: 0.0,
                ltm_write_gate: 0.0,
                ltm_utilization: 0.0,
            },
        }
    }
}

/// **Plastic-CMM (pCMM)** — Unified Research Extension of Sakana AI's CMM + Plastic CTM.
///
/// Combines four synergistic mechanisms:
/// 1. **Dual Matrix-Valued STM/LTM + Shared Memory Transformer** (from CMM)
/// 2. **Synchronization-Driven Fast-Weight Plastic Synapses** (from Plastic CTM)
/// 3. **Surprise-Modulated Plasticity**: scales fast-weight writes by normalized prediction
///    surprise so rare, novel facts adapt synapses faster while repetitive noise does not
///    wash out existing associations.
/// 4. **Sink-Gated Consolidation & Salience-Weighted LTM Protection**: uses the Memory
///    Transformer's sink attention mass to gate LTM writes, and protects high-salience
///    frequently-recalled LTM slots against catastrophic overwriting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlasticCmmCell {
    pub cfg: CmmConfig,
    pub plasticity_enabled: bool,
    pub sink_gating_enabled: bool,
    w_down: Vec<f32>,
    w_slow: Vec<f32>,
    w_slow_norm: f32,
    b_syn: Vec<f32>,
    pub plastic: DensePlasticState,
    pub transformer: MemoryTransformer,
    pub nlms: NeuronLevelModels,
    pub sync: PairedSynchronization,
    /// Rolling Short-Term Memory `A^t` of shape `(m_stm, dim)`.
    pub stm: Vec<f32>,
    /// Persistent Long-Term Memory `B^t` of shape `(m_ltm, dim)`.
    pub ltm: Vec<f32>,
    ltm_init: Vec<f32>,
    /// Per-slot EMA of incoming STM->LTM read attention for forgetting protection.
    pub ltm_salience: Vec<f32>,
    /// Running EMA of pre-activations for online prediction surprise estimation.
    prev_a_ema: Vec<f32>,
    pub z: Vec<f32>,
    #[serde(skip)]
    ws: TransformerWorkspace,
    #[serde(skip)]
    g_buf: Vec<f32>,
    #[serde(skip)]
    scratch: CellScratch,
    #[serde(skip)]
    runtime: ComputeRuntime,
}

impl PlasticCmmCell {
    pub fn new(cfg: CmmConfig) -> Self {
        let mut rng = Rng::seed_from_u64(cfg.seed);
        let concat_dim = cfg.dim + cfg.input_dim;
        let w_slow = rng.xavier_vec(cfg.dim, cfg.dim);
        let w_slow_norm = l2_norm(&w_slow);
        let ltm_init = rng.normal_vec(cfg.m_ltm * cfg.dim, 0.02);
        let runtime = ComputeRuntime::new(cfg.device);
        Self {
            w_down: rng.xavier_vec(cfg.dim, concat_dim),
            w_slow,
            w_slow_norm,
            b_syn: vec![0.0; cfg.dim],
            plastic: DensePlasticState::new(cfg.dim, cfg.plasticity_beta, &mut rng),
            transformer: MemoryTransformer::new(
                cfg.dim,
                cfg.num_heads,
                cfg.num_layers,
                2,
                &mut rng,
            ),
            nlms: NeuronLevelModels::new(cfg.dim, cfg.m_stm, cfg.nlm_hidden, &mut rng),
            sync: PairedSynchronization::new(cfg.dim, cfg.sync_pairs, &mut rng),
            stm: vec![0.0; cfg.m_stm * cfg.dim],
            ltm: ltm_init.clone(),
            ltm_init,
            ltm_salience: vec![0.0; cfg.m_ltm],
            prev_a_ema: vec![0.0; cfg.dim],
            z: vec![0.0; cfg.dim],
            ws: TransformerWorkspace::default(),
            g_buf: vec![0.0; cfg.dim * cfg.dim],
            scratch: CellScratch::default(),
            runtime,
            plasticity_enabled: true,
            sink_gating_enabled: true,
            cfg,
        }
    }

    pub fn set_device(&mut self, device: ComputeDevice) {
        self.cfg.device = device;
        self.runtime = ComputeRuntime::new(device);
    }

    pub fn runtime(&self) -> &ComputeRuntime {
        &self.runtime
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.runtime.info()
    }

    pub fn reset(&mut self) {
        self.stm.fill(0.0);
        self.ltm.copy_from_slice(&self.ltm_init);
        self.ltm_salience.fill(0.0);
        self.prev_a_ema.fill(0.0);
        self.z.fill(0.0);
        self.plastic.reset();
        self.sync.reset();
    }

    /// Execute one continuous memory tick using reusable zero-allocation scratch buffers.
    pub fn step(&mut self, obs: &[f32]) -> StepOutput {
        let d = self.cfg.dim;
        let m_ltm = self.cfg.m_ltm;
        let concat_dim = d + self.cfg.input_dim;
        if self.g_buf.len() != d * d {
            self.g_buf.resize(d * d, 0.0);
        }
        self.scratch
            .ensure(concat_dim, d, m_ltm, self.cfg.m_stm, self.cfg.sync_pairs);

        self.scratch.concat[..d].copy_from_slice(&self.z);
        self.scratch.concat[d..].copy_from_slice(obs);

        // 1. Plastic Synapse Projection: G^t W_down concat(z^t, o^t)
        gemv_bias(
            &self.w_down,
            &self.scratch.concat,
            None,
            &mut self.scratch.proj,
            d,
            concat_dim,
        );

        let p_ratio = self.plastic.effective_weights(
            &self.w_slow,
            self.w_slow_norm,
            self.plasticity_enabled,
            &mut self.g_buf,
        );
        gemv_bias(
            &self.g_buf,
            &self.scratch.proj,
            Some(&self.b_syn),
            &mut self.scratch.a_t,
            d,
            d,
        );
        layer_norm_simple_inplace(&mut self.scratch.a_t, 1e-5);

        // 2. Prediction Surprise = ||a^t - a_ema|| / (||a^t|| + eps)
        let mut diff_sq = 0.0f32;
        for i in 0..d {
            let av = self.scratch.a_t[i];
            let diff = av - self.prev_a_ema[i];
            diff_sq += diff * diff;
            self.prev_a_ema[i] = 0.85 * self.prev_a_ema[i] + 0.15 * av;
        }
        let surprise = (diff_sq.sqrt() / (l2_norm(&self.scratch.a_t) + 1e-5)).clamp(0.0, 2.0);

        // 3. Append a^t to sliding STM A^t
        self.stm.copy_within(d.., 0);
        self.stm[(self.cfg.m_stm - 1) * d..].copy_from_slice(&self.scratch.a_t);

        // 4. Shared Memory Transformer over [s, B^{t-1}, A^t]
        let attn_tel = self.transformer.forward(
            &self.ltm,
            m_ltm,
            &self.stm,
            self.cfg.m_stm,
            &mut self.scratch.ltm_tilde,
            &mut self.scratch.stm_tilde,
            &self.runtime,
            &mut self.ws,
        );

        // 5. Sink-Gated Consolidation + Salience-Weighted LTM Protection
        let base_write_gate = if self.sink_gating_enabled {
            let excess_sink = (attn_tel.stm_to_sink - self.cfg.sink_gate_threshold).max(0.0);
            (1.0 - 1.5 * excess_sink).clamp(0.15, 1.0)
        } else {
            1.0
        };

        for slot in 0..m_ltm {
            let read_mass = attn_tel
                .ltm_slot_read_mass
                .get(slot)
                .copied()
                .unwrap_or(0.0);
            self.ltm_salience[slot] = 0.90 * self.ltm_salience[slot] + 0.10 * read_mass;
            let protection = (self.ltm_salience[slot] * 2.5).clamp(0.0, 0.70);
            let slot_write = (base_write_gate * (1.0 - protection)).clamp(0.10, 1.0);
            let keep = 1.0 - slot_write;
            let off = slot * d;
            for k in 0..d {
                self.ltm[off + k] =
                    keep * self.ltm[off + k] + slot_write * self.scratch.ltm_tilde[off + k];
            }
        }

        // 6. Neuron-Level Models over transformed STM
        self.nlms
            .forward(&self.scratch.stm_tilde, &mut self.scratch.z_next);
        self.z.copy_from_slice(&self.scratch.z_next);

        // 7. Surprise-Modulated Synchronization Fast-Weight Update
        if self.plasticity_enabled {
            let mod_gain = 0.5 + sigmoid(self.cfg.surprise_gain * (surprise - 0.5));
            self.plastic.update(&self.z, mod_gain);
        }

        // 8. Synchronization readout
        self.sync.update(&self.z, &mut self.scratch.sync_out);

        let ltm_util = compute_ltm_utilization(&self.ltm, m_ltm, d);
        StepOutput {
            state: self.scratch.z_next.clone(),
            sync: self.scratch.sync_out.clone(),
            telemetry: StepTelemetry {
                attention: attn_tel,
                plasticity_ratio: p_ratio,
                surprise,
                ltm_write_gate: base_write_gate,
                ltm_utilization: ltm_util,
            },
        }
    }

    /// Explicit "sleep" consolidation pass: runs the Memory Transformer on LTM with zero
    /// external input to self-organize long-term memory slots without perturbing STM.
    pub fn consolidate_ltm(&mut self, ticks: usize) -> AttentionTelemetry {
        let d = self.cfg.dim;
        let m_ltm = self.cfg.m_ltm;
        self.scratch.ensure(
            d + self.cfg.input_dim,
            d,
            m_ltm,
            self.cfg.m_stm,
            self.cfg.sync_pairs,
        );
        let mut tel = AttentionTelemetry::default();
        for _ in 0..ticks {
            tel = self.transformer.forward(
                &self.ltm,
                m_ltm,
                &self.stm,
                self.cfg.m_stm,
                &mut self.scratch.ltm_tilde,
                &mut self.scratch.stm_tilde,
                &self.runtime,
                &mut self.ws,
            );
            for i in 0..self.ltm.len() {
                self.ltm[i] = 0.7 * self.ltm[i] + 0.3 * self.scratch.ltm_tilde[i];
            }
        }
        tel
    }

    /// Fast, read-only query probe: projects `query_emb` through the current plastic synapse
    /// and computes a synchronization resonance vector + LTM slot similarities without cloning
    /// or mutating the Memory Transformer state.
    pub fn probe_query(&self, query_emb: &[f32]) -> (Vec<f32>, Vec<(usize, f32)>) {
        let d = self.cfg.dim;
        let mut concat = Vec::with_capacity(d + self.cfg.input_dim);
        concat.extend_from_slice(&self.z);
        concat.extend_from_slice(query_emb);

        let mut proj = vec![0.0f32; d];
        gemv_bias(&self.w_down, &concat, None, &mut proj, d, concat.len());

        // Compute plastic-adapted state z_probe
        let mut g_tmp = vec![0.0f32; d * d];
        self.plastic.effective_weights(
            &self.w_slow,
            self.w_slow_norm,
            self.plasticity_enabled,
            &mut g_tmp,
        );
        let mut z_probe = vec![0.0f32; d];
        gemv_bias(&g_tmp, &proj, Some(&self.b_syn), &mut z_probe, d, d);
        layer_norm_simple_inplace(&mut z_probe, 1e-5);
        for x in z_probe.iter_mut() {
            *x = fast_tanh(*x);
        }

        // Instantaneous synchronization signature for query
        let mut q_sync = vec![0.0f32; self.sync.num_pairs];
        for k in 0..self.sync.num_pairs {
            let decay = self.sync.decay[k];
            let prod = z_probe[self.sync.left_idx[k]] * z_probe[self.sync.right_idx[k]];
            let a = decay * self.sync.alpha[k] + prod;
            let b = decay * self.sync.beta[k] + 1.0;
            q_sync[k] = a / (b + 1e-6).sqrt();
        }

        let mut scores: Vec<(usize, f32)> = (0..self.cfg.m_ltm)
            .map(|slot| {
                let s = &self.ltm[slot * d..(slot + 1) * d];
                (slot, crate::math::cosine_similarity(&proj, s))
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        (q_sync, scores)
    }

    /// Query LTM slots by cosine similarity against a projected query vector.
    /// Returns `(slot_index, similarity)` sorted descending.
    pub fn query_ltm(&self, query_emb: &[f32]) -> Vec<(usize, f32)> {
        let d = self.cfg.dim;
        let mut concat = Vec::with_capacity(d + self.cfg.input_dim);
        concat.extend_from_slice(&self.z);
        concat.extend_from_slice(query_emb);
        let mut q_proj = vec![0.0f32; d];
        gemv_bias(&self.w_down, &concat, None, &mut q_proj, d, concat.len());

        let mut scores: Vec<(usize, f32)> = (0..self.cfg.m_ltm)
            .map(|slot| {
                let s = &self.ltm[slot * d..(slot + 1) * d];
                (slot, crate::math::cosine_similarity(&q_proj, s))
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores
    }

    pub fn param_count(&self) -> usize {
        self.w_down.len()
            + self.w_slow.len()
            + self.b_syn.len()
            + self.plastic.retention.len()
            + self.transformer.param_count()
            + self.nlms.param_count()
    }
}

fn compute_ltm_utilization(ltm: &[f32], m_ltm: usize, dim: usize) -> f32 {
    if m_ltm == 0 {
        return 0.0;
    }
    let active = (0..m_ltm)
        .filter(|&slot| l2_norm(&ltm[slot * dim..(slot + 1) * dim]) > 0.15)
        .count();
    active as f32 / m_ltm as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_cells_step_without_nan() {
        let cfg = CmmConfig::compact(16);
        let obs = vec![0.5f32; 16];

        let mut lstm = LstmCell::new(16, 32, 1);
        let mut ctm = CtmCell::new(cfg.clone());
        let mut cmm = CmmCell::new(cfg.clone(), false);
        let mut cmm_stm = CmmCell::new(cfg.clone(), true);
        let mut pctm = PlasticCtmCell::new(cfg.clone());
        let mut pcmm = PlasticCmmCell::new(cfg);

        for _ in 0..10 {
            let h = lstm.step(&obs);
            assert!(h.iter().all(|x| x.is_finite()));

            let o1 = ctm.step(&obs);
            assert!(o1.state.iter().all(|x| x.is_finite()));
            assert!(o1.sync.iter().all(|x| x.is_finite()));

            let o2 = cmm.step(&obs);
            assert!(o2.state.iter().all(|x| x.is_finite()));
            let sum_stm_attn = o2.telemetry.attention.stm_to_sink
                + o2.telemetry.attention.stm_to_ltm
                + o2.telemetry.attention.stm_to_stm;
            assert!(
                (sum_stm_attn - 1.0).abs() < 1e-3,
                "STM attn mass must sum to 1, got {sum_stm_attn}"
            );

            let o3 = cmm_stm.step(&obs);
            assert_eq!(o3.telemetry.attention.stm_to_ltm, 0.0);

            let o4 = pctm.step(&obs);
            assert!(o4.state.iter().all(|x| x.is_finite()));

            let o5 = pcmm.step(&obs);
            assert!(o5.state.iter().all(|x| x.is_finite()));
            assert!(o5.telemetry.plasticity_ratio >= 0.0);
        }
        assert!(pcmm.telemetry_plasticity_active(&obs));
    }
}

impl PlasticCmmCell {
    #[cfg(test)]
    fn telemetry_plasticity_active(&mut self, obs: &[f32]) -> bool {
        let out = self.step(obs);
        out.telemetry.plasticity_ratio > 0.0
    }
}
