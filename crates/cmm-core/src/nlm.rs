//! Neuron-Level Models (NLMs) from the Continuous Thought Machine / Continuous Memory Machine.
//!
//! Each neuron `i` in `0..dim` owns a uniquely parameterized 2-layer MLP `g_i`:
//!     z_i^{t+1} = g_i(A_i^t)
//! where `A_i^t` is the `m_stm`-length sliding window of recent pre-activations for neuron `i`.

use serde::{Deserialize, Serialize};

use crate::math::{dot, fast_tanh, gelu};
use crate::rng::Rng;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronLevelModels {
    pub dim: usize,
    pub m_stm: usize,
    pub hidden: usize,
    /// Shape: (dim, hidden, m_stm) laid out contiguously per neuron for L1 cache locality.
    pub w1: Vec<f32>,
    /// Shape: (dim, hidden)
    pub b1: Vec<f32>,
    /// Shape: (dim, hidden)
    pub w2: Vec<f32>,
    /// Shape: (dim)
    pub b2: Vec<f32>,
}

impl NeuronLevelModels {
    pub fn new(dim: usize, m_stm: usize, hidden: usize, rng: &mut Rng) -> Self {
        let s1 = (2.0 / (m_stm + hidden) as f32).sqrt();
        let s2 = (2.0 / (hidden + 1) as f32).sqrt();
        Self {
            dim,
            m_stm,
            hidden,
            w1: (0..dim * hidden * m_stm)
                .map(|_| rng.uniform(-s1, s1))
                .collect(),
            b1: vec![0.0; dim * hidden],
            w2: (0..dim * hidden).map(|_| rng.uniform(-s2, s2)).collect(),
            b2: vec![0.0; dim],
        }
    }

    /// Evaluate all `dim` neuron-level models over STM matrix `stm_tokens` of shape `(m_stm, dim)`.
    ///
    /// `stm_tokens[t * dim + i]` is token `t`'s pre-activation for neuron `i`.
    /// Writes the next activated state `z^{t+1}` into `out_z` of length `dim`.
    pub fn forward(&self, stm_tokens: &[f32], out_z: &mut [f32]) {
        debug_assert_eq!(stm_tokens.len(), self.m_stm * self.dim);
        debug_assert_eq!(out_z.len(), self.dim);

        let mut hist = [0.0f32; 64]; // Stack buffer for common m_stm <= 64 (zero alloc!)
        let use_stack = self.m_stm <= 64;
        let mut heap_hist = if use_stack {
            Vec::new()
        } else {
            vec![0.0f32; self.m_stm]
        };

        for i in 0..self.dim {
            let h_slice: &mut [f32] = if use_stack {
                &mut hist[..self.m_stm]
            } else {
                &mut heap_hist[..self.m_stm]
            };
            for t in 0..self.m_stm {
                h_slice[t] = stm_tokens[t * self.dim + i];
            }

            let w1_base = i * self.hidden * self.m_stm;
            let b1_base = i * self.hidden;
            let w2_base = i * self.hidden;

            let mut acc = self.b2[i];
            for h in 0..self.hidden {
                let w_row = &self.w1[w1_base + h * self.m_stm..w1_base + (h + 1) * self.m_stm];
                let act = gelu(dot(w_row, h_slice) + self.b1[b1_base + h]);
                acc += self.w2[w2_base + h] * act;
            }
            // Residual shortcut from most recent pre-activation stabilizes deep recurrence
            let latest = h_slice[self.m_stm - 1];
            out_z[i] = fast_tanh(acc + 0.25 * latest);
        }
    }

    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
}
