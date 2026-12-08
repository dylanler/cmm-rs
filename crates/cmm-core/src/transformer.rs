//! Shared Memory Transformer for Continuous Memory Machines (CMM).
//!
//! Jointly processes the concatenated token sequence `[s, B^{t-1}, A^t]`:
//! - Token 0: learnable sink token `s` (allows bypassing memory reads/writes)
//! - Tokens `1 .. 1 + m_ltm`: persistent Long-Term Memory `B^{t-1}`
//! - Tokens `1 + m_ltm .. 1 + m_ltm + m_stm`: sliding Short-Term Memory `A^t`
//!
//! Emits `AttentionTelemetry` exposing interpretable cross-memory attention patterns
//! (Figure 12 of the CMM paper) and per-slot LTM read salience.

use serde::{Deserialize, Serialize};

use crate::device::ComputeRuntime;
use crate::math::{dot, fma_axpy, gelu, layer_norm, softmax_inplace};
use crate::rng::Rng;

/// Interpretable cross-memory attention breakdown from a single Transformer step.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AttentionTelemetry {
    /// Mean attention from STM tokens -> LTM slots (reading from LTM).
    pub stm_to_ltm: f32,
    /// Mean attention from LTM slots -> STM tokens (writing into LTM).
    pub ltm_to_stm: f32,
    /// Mean attention from STM tokens -> Sink token (bypassing memory).
    pub stm_to_sink: f32,
    /// Mean attention from LTM slots -> Sink token (preserving LTM without overwrite).
    pub ltm_to_sink: f32,
    /// Mean attention from STM -> STM (working-memory computation).
    pub stm_to_stm: f32,
    /// Mean attention from LTM -> LTM (long-term self-organization / sorting).
    pub ltm_to_ltm: f32,
    /// Per-slot incoming attention from STM (length = m_ltm), measuring slot utility.
    pub ltm_slot_read_mass: Vec<f32>,
}

/// Reusable scratch buffers to achieve zero-allocation forward passes in the hot loop.
#[derive(Clone, Debug, Default)]
pub struct TransformerWorkspace {
    pub seq_in: Vec<f32>,
    pub norm1: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub mid: Vec<f32>,
    pub norm2: Vec<f32>,
    pub ffn_h: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub seq_out: Vec<f32>,
    pub ltm_slot_read: Vec<f32>,
}

impl TransformerWorkspace {
    pub fn ensure(&mut self, seq_len: usize, dim: usize, ffn_dim: usize, m_ltm: usize) {
        let sd = seq_len * dim;
        if self.seq_in.len() != sd {
            self.seq_in.resize(sd, 0.0);
            self.norm1.resize(sd, 0.0);
            self.q.resize(sd, 0.0);
            self.k.resize(sd, 0.0);
            self.v.resize(sd, 0.0);
            self.attn_out.resize(sd, 0.0);
            self.proj_out.resize(sd, 0.0);
            self.mid.resize(sd, 0.0);
            self.norm2.resize(sd, 0.0);
            self.ffn_out.resize(sd, 0.0);
            self.seq_out.resize(sd, 0.0);
        }
        if self.attn_scores.len() != seq_len {
            self.attn_scores.resize(seq_len, 0.0);
        }
        if self.ffn_h.len() != seq_len * ffn_dim {
            self.ffn_h.resize(seq_len * ffn_dim, 0.0);
        }
        if self.ltm_slot_read.len() != m_ltm {
            self.ltm_slot_read.resize(m_ltm, 0.0);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransformerBlock {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,

    pub ln1_gamma: Vec<f32>,
    pub ln1_beta: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,

    pub ln2_gamma: Vec<f32>,
    pub ln2_beta: Vec<f32>,
    pub w_ff1: Vec<f32>,
    pub b_ff1: Vec<f32>,
    pub w_ff2: Vec<f32>,
    pub b_ff2: Vec<f32>,
}

impl TransformerBlock {
    pub fn new(dim: usize, num_heads: usize, ffn_dim: usize, rng: &mut Rng) -> Self {
        assert!(dim % num_heads == 0, "dim must be divisible by num_heads");
        let head_dim = dim / num_heads;
        Self {
            dim,
            num_heads,
            head_dim,
            ffn_dim,
            ln1_gamma: vec![1.0; dim],
            ln1_beta: vec![0.0; dim],
            wq: rng.xavier_vec(dim, dim),
            wk: rng.xavier_vec(dim, dim),
            wv: rng.xavier_vec(dim, dim),
            wo: rng.xavier_vec(dim, dim),
            ln2_gamma: vec![1.0; dim],
            ln2_beta: vec![0.0; dim],
            w_ff1: rng.xavier_vec(ffn_dim, dim),
            b_ff1: vec![0.0; ffn_dim],
            w_ff2: rng.xavier_vec(dim, ffn_dim),
            b_ff2: vec![0.0; dim],
        }
    }

    /// Forward pass over `seq_len` tokens of dimension `dim`.
    /// Reads from `ws.seq_in`, writes updated sequence into `ws.seq_out`, and returns attention telemetry.
    pub fn forward(
        &self,
        seq_len: usize,
        m_ltm: usize,
        m_stm: usize,
        runtime: &ComputeRuntime,
        ws: &mut TransformerWorkspace,
    ) -> AttentionTelemetry {
        let d = self.dim;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Pre-LayerNorm
        for t in 0..seq_len {
            layer_norm(
                &ws.seq_in[t * d..(t + 1) * d],
                &self.ln1_gamma,
                &self.ln1_beta,
                &mut ws.norm1[t * d..(t + 1) * d],
                1e-5,
            );
        }

        // 2. Q, K, V projections (register-blocked AVX2 or GPU WGSL)
        runtime.linear_seq(&ws.norm1, &self.wq, None, &mut ws.q, seq_len, d, d);
        runtime.linear_seq(&ws.norm1, &self.wk, None, &mut ws.k, seq_len, d, d);
        runtime.linear_seq(&ws.norm1, &self.wv, None, &mut ws.v, seq_len, d, d);

        ws.attn_out.fill(0.0);
        ws.ltm_slot_read.fill(0.0);

        let mut stm_to_ltm = 0.0f32;
        let mut ltm_to_stm = 0.0f32;
        let mut stm_to_sink = 0.0f32;
        let mut ltm_to_sink = 0.0f32;
        let mut stm_to_stm = 0.0f32;
        let mut ltm_to_ltm = 0.0f32;

        let ltm_start = 1;
        let stm_start = 1 + m_ltm;

        // 3. Multi-head scaled dot-product attention
        for h in 0..nh {
            let h_off = h * hd;
            for i in 0..seq_len {
                let qi = &ws.q[i * d + h_off..i * d + h_off + hd];
                for j in 0..seq_len {
                    let kj = &ws.k[j * d + h_off..j * d + h_off + hd];
                    ws.attn_scores[j] = dot(qi, kj) * scale;
                }
                softmax_inplace(&mut ws.attn_scores[..seq_len]);

                // Accumulate interpretable attention telemetry
                if i >= stm_start {
                    stm_to_sink += ws.attn_scores[0];
                    for j in ltm_start..stm_start {
                        let w = ws.attn_scores[j];
                        stm_to_ltm += w;
                        ws.ltm_slot_read[j - ltm_start] += w;
                    }
                    for j in stm_start..seq_len {
                        stm_to_stm += ws.attn_scores[j];
                    }
                } else if i >= ltm_start {
                    ltm_to_sink += ws.attn_scores[0];
                    for j in ltm_start..stm_start {
                        ltm_to_ltm += ws.attn_scores[j];
                    }
                    for j in stm_start..seq_len {
                        ltm_to_stm += ws.attn_scores[j];
                    }
                }

                // Weighted sum over values using SIMD FMA axpy
                let out_i = &mut ws.attn_out[i * d + h_off..i * d + h_off + hd];
                for j in 0..seq_len {
                    let w = ws.attn_scores[j];
                    let vj = &ws.v[j * d + h_off..j * d + h_off + hd];
                    fma_axpy(out_i, vj, w);
                }
            }
        }

        // 4. Output projection + residual
        runtime.linear_seq(
            &ws.attn_out,
            &self.wo,
            None,
            &mut ws.proj_out,
            seq_len,
            d,
            d,
        );
        for idx in 0..seq_len * d {
            ws.mid[idx] = ws.seq_in[idx] + ws.proj_out[idx];
        }

        // 5. Pre-LN + FFN + residual
        for t in 0..seq_len {
            layer_norm(
                &ws.mid[t * d..(t + 1) * d],
                &self.ln2_gamma,
                &self.ln2_beta,
                &mut ws.norm2[t * d..(t + 1) * d],
                1e-5,
            );
        }
        runtime.linear_seq(
            &ws.norm2,
            &self.w_ff1,
            Some(&self.b_ff1),
            &mut ws.ffn_h,
            seq_len,
            d,
            self.ffn_dim,
        );
        for x in ws.ffn_h.iter_mut() {
            *x = gelu(*x);
        }
        runtime.linear_seq(
            &ws.ffn_h,
            &self.w_ff2,
            Some(&self.b_ff2),
            &mut ws.ffn_out,
            seq_len,
            self.ffn_dim,
            d,
        );
        for idx in 0..seq_len * d {
            ws.seq_out[idx] = ws.mid[idx] + ws.ffn_out[idx];
        }

        // Normalize telemetry by (num_heads * num_queries)
        let stm_denom = (nh * m_stm.max(1)) as f32;
        let ltm_denom = (nh * m_ltm.max(1)) as f32;
        for v in ws.ltm_slot_read.iter_mut() {
            *v /= stm_denom;
        }

        AttentionTelemetry {
            stm_to_ltm: stm_to_ltm / stm_denom,
            ltm_to_stm: if m_ltm > 0 {
                ltm_to_stm / ltm_denom
            } else {
                0.0
            },
            stm_to_sink: stm_to_sink / stm_denom,
            ltm_to_sink: if m_ltm > 0 {
                ltm_to_sink / ltm_denom
            } else {
                0.0
            },
            stm_to_stm: stm_to_stm / stm_denom,
            ltm_to_ltm: if m_ltm > 0 {
                ltm_to_ltm / ltm_denom
            } else {
                0.0
            },
            ltm_slot_read_mass: ws.ltm_slot_read.clone(),
        }
    }

    pub fn param_count(&self) -> usize {
        self.ln1_gamma.len()
            + self.ln1_beta.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.ln2_gamma.len()
            + self.ln2_beta.len()
            + self.w_ff1.len()
            + self.b_ff1.len()
            + self.w_ff2.len()
            + self.b_ff2.len()
    }
}

/// Multi-layer Shared Memory Transformer with learnable sink token and type embeddings.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryTransformer {
    pub dim: usize,
    pub sink_token: Vec<f32>,
    pub ltm_type_emb: Vec<f32>,
    pub stm_type_emb: Vec<f32>,
    pub blocks: Vec<TransformerBlock>,
}

impl MemoryTransformer {
    pub fn new(
        dim: usize,
        num_heads: usize,
        num_layers: usize,
        ffn_mult: usize,
        rng: &mut Rng,
    ) -> Self {
        let ffn_dim = dim * ffn_mult;
        let blocks = (0..num_layers)
            .map(|_| TransformerBlock::new(dim, num_heads, ffn_dim, rng))
            .collect();
        Self {
            dim,
            sink_token: rng.normal_vec(dim, 0.02),
            ltm_type_emb: rng.normal_vec(dim, 0.02),
            stm_type_emb: rng.normal_vec(dim, 0.02),
            blocks,
        }
    }

    /// Jointly update `[s, B^{t-1}, A^t]` -> `(B_tilde, A_tilde, telemetry)`.
    /// Writes updated LTM into `ltm_out` and updated STM into `stm_out`.
    pub fn forward(
        &self,
        ltm: &[f32],
        m_ltm: usize,
        stm: &[f32],
        m_stm: usize,
        ltm_out: &mut [f32],
        stm_out: &mut [f32],
        runtime: &ComputeRuntime,
        ws: &mut TransformerWorkspace,
    ) -> AttentionTelemetry {
        let d = self.dim;
        let seq_len = 1 + m_ltm + m_stm;
        let ffn_dim = self.blocks[0].ffn_dim;
        ws.ensure(seq_len, d, ffn_dim, m_ltm);

        // Pack [sink, LTM + type_emb, STM + type_emb]
        ws.seq_in[0..d].copy_from_slice(&self.sink_token);
        for slot in 0..m_ltm {
            let dst = &mut ws.seq_in[(1 + slot) * d..(2 + slot) * d];
            let src = &ltm[slot * d..(slot + 1) * d];
            for k in 0..d {
                dst[k] = src[k] + self.ltm_type_emb[k];
            }
        }
        for slot in 0..m_stm {
            let dst = &mut ws.seq_in[(1 + m_ltm + slot) * d..(2 + m_ltm + slot) * d];
            let src = &stm[slot * d..(slot + 1) * d];
            for k in 0..d {
                dst[k] = src[k] + self.stm_type_emb[k];
            }
        }

        let mut last_telemetry = AttentionTelemetry::default();
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            if layer_idx > 0 {
                ws.seq_in.copy_from_slice(&ws.seq_out);
            }
            last_telemetry = block.forward(seq_len, m_ltm, m_stm, runtime, ws);
        }

        if m_ltm > 0 {
            ltm_out.copy_from_slice(&ws.seq_out[d..(1 + m_ltm) * d]);
        }
        stm_out.copy_from_slice(&ws.seq_out[(1 + m_ltm) * d..seq_len * d]);
        last_telemetry
    }

    pub fn param_count(&self) -> usize {
        self.sink_token.len()
            + self.ltm_type_emb.len()
            + self.stm_type_emb.len()
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
    }
}
