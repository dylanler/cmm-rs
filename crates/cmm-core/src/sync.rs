//! Incremental O(1) Exponential-Decay Neuron Synchronization.
//!
//! Implements Equation (3) from Sakana AI's CTM/CMM papers:
//!     S_{ij}^{t+1} = alpha_{ij}^{t+1} / sqrt(beta_{ij}^{t+1} + eps)
//! where:
//!     alpha_{ij}^{t+1} = exp(-r_{ij}) * alpha_{ij}^t + z_i^{t+1} * z_j^{t+1}
//!     beta_{ij}^{t+1}  = exp(-r_{ij}) * beta_{ij}^t  + 1
//!
//! Supports both:
//! - Sparse paired synchronization (O(K) readout vector)
//! - Dense D x D synchronization matrix (used by Plastic CTM / Plastic-CMM fast weights)

use serde::{Deserialize, Serialize};

use crate::math::softplus;
use crate::rng::Rng;

/// Sparse paired synchronization readout (used by CTM and CMM output heads).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairedSynchronization {
    pub num_pairs: usize,
    pub left_idx: Vec<usize>,
    pub right_idx: Vec<usize>,
    /// Precomputed decay factors `exp(-r_k)` in (0, 1].
    pub decay: Vec<f32>,
    /// Running numerator alpha_k.
    pub alpha: Vec<f32>,
    /// Running denominator beta_k.
    pub beta: Vec<f32>,
}

impl PairedSynchronization {
    pub fn new(dim: usize, num_pairs: usize, rng: &mut Rng) -> Self {
        let mut left_idx = Vec::with_capacity(num_pairs);
        let mut right_idx = Vec::with_capacity(num_pairs);
        let mut decay = Vec::with_capacity(num_pairs);

        for k in 0..num_pairs {
            // Mix structured diagonal/neighbor pairs with random cross-neuron pairs
            let (i, j) = if k < dim {
                (k, k)
            } else if k < 2 * dim {
                (k - dim, (k - dim + 1) % dim)
            } else {
                (rng.gen_range(dim), rng.gen_range(dim))
            };
            left_idx.push(i);
            right_idx.push(j);
            // Multi-timescale decays spanning fast (0.3) to slow (0.98)
            let r = softplus(rng.uniform(-2.5, 0.5));
            decay.push((-r).exp().clamp(0.05, 0.995));
        }

        Self {
            num_pairs,
            left_idx,
            right_idx,
            decay,
            alpha: vec![0.0; num_pairs],
            beta: vec![0.0; num_pairs],
        }
    }

    pub fn reset(&mut self) {
        self.alpha.fill(0.0);
        self.beta.fill(0.0);
    }

    /// Incremental O(num_pairs) synchronization update.
    pub fn update(&mut self, z: &[f32], out_sync: &mut [f32]) {
        debug_assert_eq!(out_sync.len(), self.num_pairs);
        for k in 0..self.num_pairs {
            let d = self.decay[k];
            let prod = z[self.left_idx[k]] * z[self.right_idx[k]];
            let a = d * self.alpha[k] + prod;
            let b = d * self.beta[k] + 1.0;
            self.alpha[k] = a;
            self.beta[k] = b;
            out_sync[k] = a / (b + 1e-6).sqrt();
        }
    }
}

/// Dense D x D synchronization matrix for Plastic CTM / Plastic-CMM fast weights.
///
/// Implements Equation (6) from the Plastic CTM paper:
///     P_tilde^{t+1} = (1 - eta) * P_tilde^t + z^{t+1} (z^{t+1})^T,  eta_{ij} = 1 - exp(-r_{ij})
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DensePlasticState {
    pub dim: usize,
    /// Per-synapse retention factor `1 - eta_{ij} = exp(-r_{ij})` of shape (dim, dim).
    pub retention: Vec<f32>,
    /// Unnormalized plastic trace `P_tilde` of shape (dim, dim).
    pub p_tilde: Vec<f32>,
    /// Learned plasticity strength scalar `beta`.
    pub beta: f32,
    /// Cached squared Frobenius norm `||P_tilde||_F^2` updated incrementally in `update()`.
    #[serde(default)]
    pub p_norm_sq: f32,
}

impl DensePlasticState {
    pub fn new(dim: usize, beta: f32, rng: &mut Rng) -> Self {
        let retention = (0..dim * dim)
            .map(|_| {
                let r = softplus(rng.uniform(-3.0, -0.5));
                (-r).exp().clamp(0.5, 0.995)
            })
            .collect();
        Self {
            dim,
            retention,
            p_tilde: vec![0.0; dim * dim],
            beta,
            p_norm_sq: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.p_tilde.fill(0.0);
        self.p_norm_sq = 0.0;
    }

    /// Update `P_tilde` with synchronization outer product `z * z^T` scaled by `surprise_gain`,
    /// maintaining `p_norm_sq` incrementally in the same cache pass.
    pub fn update(&mut self, z: &[f32], surprise_gain: f32) {
        debug_assert_eq!(z.len(), self.dim);
        let d = self.dim;
        let mut norm_sq = 0.0f32;
        for i in 0..d {
            let zi = z[i] * surprise_gain;
            let row_off = i * d;
            let p_row = &mut self.p_tilde[row_off..row_off + d];
            let r_row = &self.retention[row_off..row_off + d];
            for j in 0..d {
                let v = r_row[j] * p_row[j] + zi * z[j];
                p_row[j] = v;
                norm_sq += v * v;
            }
        }
        self.p_norm_sq = norm_sq;
    }

    /// Compute Frobenius-rescaled effective weight matrix `G^t = (W + P^t) / ||W + P^t||_F`
    /// where `P^t = alpha^t * P_tilde^t` and `alpha^t = beta * ||W||_F / ||P_tilde^t||_F`.
    ///
    /// Returns the plasticity ratio `||P^t||_F / ||W||_F` for telemetry.
    pub fn effective_weights(
        &self,
        w_slow: &[f32],
        w_norm: f32,
        enabled: bool,
        out_g: &mut [f32],
    ) -> f32 {
        debug_assert_eq!(w_slow.len(), self.dim * self.dim);
        debug_assert_eq!(out_g.len(), self.dim * self.dim);

        if !enabled {
            let inv = 1.0 / w_norm.max(1e-8);
            for i in 0..w_slow.len() {
                out_g[i] = w_slow[i] * inv;
            }
            return 0.0;
        }

        let p_norm = if self.p_norm_sq > 0.0 {
            self.p_norm_sq.sqrt()
        } else {
            crate::math::l2_norm(&self.p_tilde)
        };
        if p_norm < 1e-8 {
            let inv = 1.0 / w_norm.max(1e-8);
            for i in 0..w_slow.len() {
                out_g[i] = w_slow[i] * inv;
            }
            return 0.0;
        }

        let alpha = self.beta * (w_norm / p_norm);
        let mut g_sq = 0.0f32;
        for i in 0..w_slow.len() {
            let val = w_slow[i] + alpha * self.p_tilde[i];
            out_g[i] = val;
            g_sq += val * val;
        }
        let inv_g = 1.0 / g_sq.sqrt().max(1e-8);
        for x in out_g.iter_mut() {
            *x *= inv_g;
        }
        (alpha * p_norm) / w_norm.max(1e-8)
    }
}
