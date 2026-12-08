//! `ContinuousMemoryEngine`: Plug-and-play agentic memory powered by `PlasticCmmCell`.
//!
//! Combines:
//! - Dual-store Complementary Learning Systems (STM working buffer + LTM persistent store)
//! - Sink-gated auto-consolidation (prevents noisy filler from polluting LTM)
//! - Surprise-modulated fast-weight plasticity (rapid in-session adaptation)
//! - Key/entity-aware contradiction superseding (updates stale facts cleanly)
//! - Atomic disk persistence & full interpretable telemetry

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use cmm_core::math::{cosine_similarity, l2_norm};
use cmm_core::{CmmConfig, ComputeDevice, DeviceInfo, PlasticCmmCell, StepTelemetry};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::embed::{Embedder, LocalHybridEmbedder};

#[derive(Error, Debug)]
pub enum MemoryError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    Fact,
    Preference,
    Decision,
    CodeContext,
    ErrorFix,
    Episode,
}

impl Default for MemoryKind {
    fn default() -> Self {
        Self::Fact
    }
}

impl MemoryKind {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "preference" | "pref" | "rule" => Self::Preference,
            "decision" | "arch" => Self::Decision,
            "code" | "code_context" | "symbol" => Self::CodeContext,
            "error" | "error_fix" | "fix" | "bug" => Self::ErrorFix,
            "episode" | "turn" | "log" => Self::Episode,
            _ => Self::Fact,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    ShortTerm,
    LongTerm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    pub namespace: String,
    pub content: String,
    pub kind: MemoryKind,
    pub tier: MemoryTier,
    /// Optional canonical key (e.g. "package_manager", "db_engine") for automatic superseding.
    pub key: Option<String>,
    pub tags: Vec<String>,
    pub importance: f32,
    pub surprise: f32,
    pub created_at: u64,
    pub last_recalled_at: u64,
    pub recall_count: u32,
    pub ltm_slot: usize,
    pub embedding: Vec<f32>,
    pub sync_signature: Vec<f32>,
    /// If superseded by a newer update/correction, stores the newer record's ID.
    pub superseded_by: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RememberRequest {
    pub content: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub kind: MemoryKind,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Explicit importance hint in [0.0, 1.0]. Defaults to 0.6.
    #[serde(default = "default_importance")]
    pub importance: f32,
}

fn default_namespace() -> String {
    "default".to_string()
}

fn default_importance() -> f32 {
    0.6
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RememberOutcome {
    pub id: String,
    pub tier: MemoryTier,
    pub superseded_ids: Vec<String>,
    pub surprise: f32,
    pub ltm_write_gate: f32,
    pub plasticity_ratio: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecallMatch {
    pub id: String,
    pub namespace: String,
    pub content: String,
    pub kind: MemoryKind,
    pub tier: MemoryTier,
    pub key: Option<String>,
    pub tags: Vec<String>,
    pub score: f32,
    pub semantic_score: f32,
    pub lexical_score: f32,
    pub sync_score: f32,
    pub recall_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineStats {
    pub total_records: usize,
    pub active_ltm_records: usize,
    pub active_stm_records: usize,
    pub superseded_records: usize,
    pub total_steps: u64,
    pub total_recalls: u64,
    pub namespaces: Vec<String>,
    pub device: DeviceInfo,
    pub last_telemetry: StepTelemetry,
}

/// Contiguous SIMD/GPU-friendly index built lazily in RAM and kept in sync with `records`.
#[derive(Clone, Debug, Default)]
struct MemoryIndex {
    /// Number of indexed records; if != records.len() we rebuild lazily (e.g. after JSON load).
    indexed_len: usize,
    emb_dim: usize,
    sync_dim: usize,
    /// Contiguous row-major unit-normalized embeddings `(N, emb_dim)`.
    emb_matrix: Vec<f32>,
    /// Contiguous row-major unit-normalized sync signatures `(N, sync_dim)`.
    sync_matrix: Vec<f32>,
    /// Pre-tokenized, sorted unique tokens per record for zero-alloc lexical overlap.
    doc_tokens: Vec<Vec<String>>,
    /// Reusable score scratch buffers.
    sem_scores: Vec<f32>,
    sync_scores: Vec<f32>,
}

impl MemoryIndex {
    fn clear(&mut self) {
        self.indexed_len = 0;
        self.emb_matrix.clear();
        self.sync_matrix.clear();
        self.doc_tokens.clear();
    }

    fn push_record(&mut self, rec: &MemoryRecord, emb_dim: usize, sync_dim: usize) {
        self.emb_dim = emb_dim;
        self.sync_dim = sync_dim;
        append_normalized(&mut self.emb_matrix, &rec.embedding, emb_dim);
        append_normalized(&mut self.sync_matrix, &rec.sync_signature, sync_dim);
        self.doc_tokens
            .push(LocalHybridEmbedder::tokenize_sorted_unique(&rec.content));
        self.indexed_len += 1;
    }

    fn ensure_built(&mut self, records: &[MemoryRecord], emb_dim: usize, sync_dim: usize) {
        if self.indexed_len == records.len() && self.emb_dim == emb_dim && self.sync_dim == sync_dim
        {
            return;
        }
        self.clear();
        self.emb_dim = emb_dim;
        self.sync_dim = sync_dim;
        self.emb_matrix.reserve(records.len() * emb_dim);
        self.sync_matrix.reserve(records.len() * sync_dim);
        self.doc_tokens.reserve(records.len());
        for rec in records {
            self.push_record(rec, emb_dim, sync_dim);
        }
    }
}

#[inline]
fn append_normalized(dst: &mut Vec<f32>, src: &[f32], dim: usize) {
    let start = dst.len();
    dst.resize(start + dim, 0.0);
    let n = src.len().min(dim);
    let norm = l2_norm(&src[..n]);
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for i in 0..n {
            dst[start + i] = src[i] * inv;
        }
    }
}

/// Persistent serializable state of the Continuous Memory Engine.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContinuousMemoryEngine {
    pub cell: PlasticCmmCell,
    pub records: Vec<MemoryRecord>,
    pub stm_capacity: usize,
    pub total_steps: u64,
    pub total_recalls: u64,
    pub last_telemetry: StepTelemetry,
    next_id: u64,
    #[serde(skip)]
    index: MemoryIndex,
}

impl ContinuousMemoryEngine {
    pub fn new(cfg: CmmConfig) -> Self {
        Self {
            stm_capacity: cfg.m_stm * 4,
            cell: PlasticCmmCell::new(cfg),
            records: Vec::new(),
            total_steps: 0,
            total_recalls: 0,
            last_telemetry: StepTelemetry::default(),
            next_id: 1,
            index: MemoryIndex::default(),
        }
    }

    pub fn default_agent() -> Self {
        Self::new(CmmConfig::agent_default())
    }

    pub fn set_device(&mut self, device: ComputeDevice) {
        self.cell.set_device(device);
    }

    pub fn device_info(&self) -> &DeviceInfo {
        self.cell.device_info()
    }

    pub fn load_or_create<P: AsRef<Path>>(path: P) -> Result<Self, MemoryError> {
        let p = path.as_ref();
        if p.exists() {
            let raw = fs::read_to_string(p)?;
            let engine: Self = serde_json::from_str(&raw)?;
            Ok(engine)
        } else {
            Ok(Self::default_agent())
        }
    }

    /// Atomic save to disk (writes temp file then renames).
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), MemoryError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = p.with_extension("json.tmp");
        let serialized = serde_json::to_string_pretty(self)?;
        fs::write(&tmp, serialized)?;
        fs::rename(&tmp, p)?;
        Ok(())
    }

    fn embedder(&self) -> LocalHybridEmbedder {
        LocalHybridEmbedder::new(self.cell.cfg.input_dim)
    }

    /// Store a new observation / memory into the Continuous Memory Machine.
    pub fn remember(&mut self, req: RememberRequest) -> RememberOutcome {
        let embedder = self.embedder();
        let emb = embedder.embed(&req.content);
        let step_out = self.cell.step(&emb);
        self.total_steps += 1;
        self.last_telemetry = step_out.telemetry.clone();

        let now = unix_now();
        let id = format!("mem_{:06}", self.next_id);
        self.next_id += 1;

        // Determine STM vs LTM placement via sink-gated consolidation & importance/surprise
        let salience = (0.55 * req.importance.clamp(0.0, 1.0)
            + 0.30 * (step_out.telemetry.surprise / 1.5).clamp(0.0, 1.0)
            + 0.15 * step_out.telemetry.ltm_write_gate)
            .clamp(0.0, 1.0);

        let tier = if salience >= 0.42
            || matches!(
                req.kind,
                MemoryKind::Preference | MemoryKind::Decision | MemoryKind::ErrorFix
            )
            || req.key.is_some()
        {
            MemoryTier::LongTerm
        } else {
            MemoryTier::ShortTerm
        };

        // Pick best matching LTM slot via cell's query_ltm
        let ltm_slot = self
            .cell
            .query_ltm(&emb)
            .first()
            .map(|&(slot, _)| slot)
            .unwrap_or(0);

        // Contradiction / update superseding:
        // 1. Exact matching `key` within same namespace
        // 2. Near-duplicate content update (very high cosine similarity >= 0.88)
        let mut superseded_ids = Vec::new();
        for rec in self.records.iter_mut() {
            if rec.superseded_by.is_some() || rec.namespace != req.namespace {
                continue;
            }
            let same_key = match (&req.key, &rec.key) {
                (Some(k1), Some(k2)) => k1.eq_ignore_ascii_case(k2),
                _ => false,
            };
            let near_dup = cosine_similarity(&rec.embedding, &emb) >= 0.90;
            if same_key || near_dup {
                rec.superseded_by = Some(id.clone());
                superseded_ids.push(rec.id.clone());
            }
        }

        let rec = MemoryRecord {
            id: id.clone(),
            namespace: req.namespace,
            content: req.content,
            kind: req.kind,
            tier: tier.clone(),
            key: req.key,
            tags: req.tags,
            importance: req.importance.clamp(0.0, 1.0),
            surprise: step_out.telemetry.surprise,
            created_at: now,
            last_recalled_at: now,
            recall_count: 0,
            ltm_slot,
            embedding: emb,
            sync_signature: step_out.sync,
            superseded_by: None,
        };
        let emb_dim = self.cell.cfg.input_dim;
        let sync_dim = self.cell.cfg.sync_pairs;
        let had_index =
            self.index.indexed_len == self.records.len() && self.index.emb_dim == emb_dim;
        self.records.push(rec);
        if had_index {
            if let Some(last) = self.records.last() {
                self.index.push_record(last, emb_dim, sync_dim);
            }
        }
        self.enforce_stm_capacity();

        RememberOutcome {
            id,
            tier,
            superseded_ids,
            surprise: step_out.telemetry.surprise,
            ltm_write_gate: step_out.telemetry.ltm_write_gate,
            plasticity_ratio: step_out.telemetry.plasticity_ratio,
        }
    }

    /// Recall top-k relevant memories using contiguous SIMD/GPU batch scoring +
    /// pre-tokenized lexical overlap + synchronization resonance + salience scoring.
    pub fn recall(
        &mut self,
        query: &str,
        namespace: Option<&str>,
        top_k: usize,
        include_superseded: bool,
    ) -> Vec<RecallMatch> {
        let n = self.records.len();
        if n == 0 || top_k == 0 {
            self.total_recalls += 1;
            return Vec::new();
        }

        let emb_dim = self.cell.cfg.input_dim;
        let sync_dim = self.cell.cfg.sync_pairs;
        self.index.ensure_built(&self.records, emb_dim, sync_dim);

        let embedder = self.embedder();
        let q_emb = embedder.embed(query);

        // Fast read-only Plastic-CMM probe (zero Transformer clone)
        let (mut q_sync, ltm_scores_vec) = self.cell.probe_query(&q_emb);
        let q_sync_norm = l2_norm(&q_sync);
        if q_sync_norm > 1e-8 {
            let inv = 1.0 / q_sync_norm;
            for v in q_sync.iter_mut() {
                *v *= inv;
            }
        }

        // Dense slot score lookup array (eliminates HashMap overhead)
        let mut ltm_slot_scores = [0.0f32; 128];
        for (slot, s) in ltm_scores_vec {
            if slot < ltm_slot_scores.len() {
                ltm_slot_scores[slot] = s.max(0.0);
            }
        }

        // Contiguous SIMD/GPU batched dot products over all records
        if self.index.sem_scores.len() != n {
            self.index.sem_scores.resize(n, 0.0);
            self.index.sync_scores.resize(n, 0.0);
        }
        let runtime = self.cell.runtime();
        runtime.batch_dot(
            &self.index.emb_matrix,
            &q_emb,
            &mut self.index.sem_scores,
            n,
            emb_dim,
        );
        runtime.batch_dot(
            &self.index.sync_matrix,
            &q_sync,
            &mut self.index.sync_scores,
            n,
            sync_dim,
        );

        // Tokenize query ONCE
        let (q_toks, q_total_weight) = LocalHybridEmbedder::tokenize_query_weighted(query);
        let now = unix_now();

        // Lightweight candidate scoring (zero String cloning until top_k selection)
        let mut candidates: Vec<(usize, f32, f32, f32, f32)> = Vec::with_capacity(n);

        for (idx, rec) in self.records.iter().enumerate() {
            if !include_superseded && rec.superseded_by.is_some() {
                continue;
            }
            if let Some(ns) = namespace {
                if rec.namespace != ns && rec.namespace != "global" {
                    continue;
                }
            }

            let sem = self.index.sem_scores[idx].max(0.0);
            let lex = LocalHybridEmbedder::lexical_overlap_pretokenized(
                &q_toks,
                q_total_weight,
                &self.index.doc_tokens[idx],
            );
            let sync_sim = self.index.sync_scores[idx].max(0.0);
            let ltm_slot_sim = if rec.ltm_slot < ltm_slot_scores.len() {
                ltm_slot_scores[rec.ltm_slot]
            } else {
                0.0
            };

            let age_hours = now.saturating_sub(rec.last_recalled_at) as f32 / 3600.0;
            let recency = 1.0 / (1.0 + 0.01 * age_hours);
            let reinforce = ((rec.recall_count as f32 + 1.0).ln() * 0.04).min(0.15);
            let tier_bonus = match rec.tier {
                MemoryTier::LongTerm => 0.04,
                MemoryTier::ShortTerm => 0.02,
            };

            let score = 0.42 * sem
                + 0.34 * lex
                + 0.08 * sync_sim
                + 0.04 * ltm_slot_sim
                + 0.06 * rec.importance
                + 0.04 * recency
                + reinforce
                + tier_bonus;

            candidates.push((idx, score, sem, lex, sync_sim));
        }

        if candidates.len() > top_k {
            candidates.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(top_k);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Reinforce only the final top_k winners and materialize RecallMatch structs
        self.total_recalls += 1;
        let mut results = Vec::with_capacity(candidates.len());
        for (idx, score, sem, lex, sync_sim) in candidates {
            let rec = &mut self.records[idx];
            rec.recall_count += 1;
            rec.last_recalled_at = now;
            if rec.tier == MemoryTier::ShortTerm && rec.recall_count >= 2 {
                rec.tier = MemoryTier::LongTerm;
            }
            results.push(RecallMatch {
                id: rec.id.clone(),
                namespace: rec.namespace.clone(),
                content: rec.content.clone(),
                kind: rec.kind.clone(),
                tier: rec.tier.clone(),
                key: rec.key.clone(),
                tags: rec.tags.clone(),
                score,
                semantic_score: sem,
                lexical_score: lex,
                sync_score: sync_sim,
                recall_count: rec.recall_count,
            });
        }
        results
    }

    /// Run a "sleep" consolidation pass:
    /// - Self-organizes LTM slots in `PlasticCmmCell`
    /// - Promotes frequently-recalled or high-importance STM items to LTM
    /// - Returns count of promoted items
    pub fn consolidate(&mut self, ticks: usize) -> usize {
        let tel = self.cell.consolidate_ltm(ticks.max(1));
        self.last_telemetry.attention = tel;

        let mut promoted = 0;
        for rec in self.records.iter_mut() {
            if rec.superseded_by.is_none()
                && rec.tier == MemoryTier::ShortTerm
                && (rec.recall_count >= 1 || rec.importance >= 0.7 || rec.surprise >= 0.9)
            {
                rec.tier = MemoryTier::LongTerm;
                promoted += 1;
            }
        }
        promoted
    }

    /// Soft-delete or permanently remove a memory by ID.
    pub fn forget(&mut self, id: &str) -> bool {
        let before = self.records.len();
        self.records.retain(|r| r.id != id);
        if self.records.len() < before {
            self.index.clear();
            true
        } else {
            false
        }
    }

    /// Reset neural state and optionally clear all records.
    pub fn reset(&mut self, clear_records: bool) {
        self.cell.reset();
        if clear_records {
            self.records.clear();
            self.index.clear();
        }
    }

    pub fn stats(&self) -> EngineStats {
        let mut active_ltm = 0;
        let mut active_stm = 0;
        let mut superseded = 0;
        let mut ns_set = std::collections::BTreeSet::new();

        for r in &self.records {
            ns_set.insert(r.namespace.clone());
            if r.superseded_by.is_some() {
                superseded += 1;
            } else {
                match r.tier {
                    MemoryTier::LongTerm => active_ltm += 1,
                    MemoryTier::ShortTerm => active_stm += 1,
                }
            }
        }

        EngineStats {
            total_records: self.records.len(),
            active_ltm_records: active_ltm,
            active_stm_records: active_stm,
            superseded_records: superseded,
            total_steps: self.total_steps,
            total_recalls: self.total_recalls,
            namespaces: ns_set.into_iter().collect(),
            device: self.cell.device_info().clone(),
            last_telemetry: self.last_telemetry.clone(),
        }
    }

    fn enforce_stm_capacity(&mut self) {
        let stm_indices: Vec<usize> = self
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.superseded_by.is_none() && r.tier == MemoryTier::ShortTerm)
            .map(|(i, _)| i)
            .collect();

        if stm_indices.len() > self.stm_capacity {
            let excess = stm_indices.len() - self.stm_capacity;
            let to_drop: std::collections::HashSet<usize> =
                stm_indices.into_iter().take(excess).collect();
            let mut idx = 0;
            self.records.retain(|_| {
                let keep = !to_drop.contains(&idx);
                idx += 1;
                keep
            });
            self.index.clear();
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remember_recall_and_supersede() {
        let mut eng = ContinuousMemoryEngine::default_agent();

        let o1 = eng.remember(RememberRequest {
            content: "Project uses pnpm as the package manager".into(),
            namespace: "myapp".into(),
            kind: MemoryKind::Preference,
            key: Some("package_manager".into()),
            tags: vec!["tooling".into()],
            importance: 0.9,
        });
        assert_eq!(o1.tier, MemoryTier::LongTerm);

        let o2 = eng.remember(RememberRequest {
            content: "Switched package manager from pnpm to bun for faster installs".into(),
            namespace: "myapp".into(),
            kind: MemoryKind::Preference,
            key: Some("package_manager".into()),
            tags: vec!["tooling".into()],
            importance: 0.95,
        });
        assert_eq!(o2.superseded_ids, vec![o1.id]);

        let hits = eng.recall(
            "which package manager should I use?",
            Some("myapp"),
            3,
            false,
        );
        assert_eq!(hits.len(), 1);
        assert!(hits[0].content.contains("bun"));
    }
}
