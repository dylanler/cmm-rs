//! Fast, zero-dependency local hybrid text embedder + pluggable `Embedder` trait.
//!
//! Combines:
//! - Code-aware tokenization (splits snake_case, camelCase, paths, symbols)
//! - Word unigrams + bigrams with stopword downweighting
//! - Character trigrams for typo tolerance and identifier subword matching
//! - Deterministic FNV-1a signed random projection onto the unit hypersphere

use cmm_core::math::l2_normalize_inplace;

/// Pluggable embedding interface (implement this for OpenAI, Ollama, Candle, etc.).
pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Zero-dependency, sub-microsecond local hybrid embedder tailored for code and agent text.
#[derive(Clone, Debug)]
pub struct LocalHybridEmbedder {
    dim: usize,
}

impl LocalHybridEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0);
        Self { dim }
    }

    /// Extract normalized, code-aware tokens (handles `snake_case`, `camelCase`, paths).
    pub fn tokenize(text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut cur = String::new();
        let mut prev_lower = false;

        for ch in text.chars() {
            if ch.is_ascii_alphanumeric() {
                // Split camelCase boundary
                if ch.is_ascii_uppercase() && prev_lower && !cur.is_empty() {
                    tokens.push(cur.to_ascii_lowercase());
                    cur.clear();
                }
                prev_lower = ch.is_ascii_lowercase();
                cur.push(ch);
            } else {
                if !cur.is_empty() {
                    tokens.push(cur.to_ascii_lowercase());
                    cur.clear();
                }
                prev_lower = false;
            }
        }
        if !cur.is_empty() {
            tokens.push(cur.to_ascii_lowercase());
        }
        tokens
    }

    /// Tokenize and deduplicate a document into a sorted token list for zero-alloc recall matching.
    pub fn tokenize_sorted_unique(text: &str) -> Vec<String> {
        let mut toks = Self::tokenize(text);
        toks.sort_unstable();
        toks.dedup();
        toks
    }

    /// Tokenize a query once into `(token, idf_weight)` pairs and total weight.
    pub fn tokenize_query_weighted(query: &str) -> (Vec<(String, f32)>, f32) {
        let mut out = Vec::new();
        let mut total_weight = 0.0f32;
        for t in Self::tokenize(query) {
            if !is_stopword(&t) && t.len() >= 2 {
                let w = 1.0 + (t.len().min(12) as f32) * 0.15;
                total_weight += w;
                out.push((t, w));
            }
        }
        (out, total_weight)
    }

    /// Zero-allocation lexical overlap against a pre-tokenized, sorted document token slice.
    #[inline]
    pub fn lexical_overlap_pretokenized(
        q_toks: &[(String, f32)],
        total_weight: f32,
        doc_tokens: &[String],
    ) -> f32 {
        if q_toks.is_empty() || doc_tokens.is_empty() {
            return 0.0;
        }
        let mut matched_weight = 0.0f32;
        for (t, w) in q_toks {
            if doc_tokens.binary_search(t).is_ok() {
                matched_weight += *w;
            } else if t.len() >= 5 {
                let prefix = &t[..5];
                // Binary search to first token >= prefix; check if any starts with prefix
                let pos = doc_tokens.partition_point(|dt| dt.as_str() < prefix);
                if pos < doc_tokens.len() && doc_tokens[pos].starts_with(prefix) {
                    matched_weight += *w * 0.8;
                }
            }
        }
        (matched_weight / total_weight.max(1e-6)).clamp(0.0, 1.0)
    }

    /// Compute lexical overlap score (BM25-inspired IDF-weighted token + stem match) in [0, 1].
    pub fn lexical_overlap(query: &str, doc: &str) -> f32 {
        let (q_toks, total_weight) = Self::tokenize_query_weighted(query);
        if q_toks.is_empty() {
            return 0.0;
        }
        let d_toks = Self::tokenize_sorted_unique(doc);
        Self::lexical_overlap_pretokenized(&q_toks, total_weight, &d_toks)
    }
}

impl Embedder for LocalHybridEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dim];
        let tokens = Self::tokenize(text);
        if tokens.is_empty() {
            return vec;
        }

        // 1. Word unigrams (weight 1.0, stopwords 0.15)
        for tok in &tokens {
            let w = if is_stopword(tok) { 0.15 } else { 1.0 };
            project_feature(&mut vec, tok.as_bytes(), 0x517cc1b727220a95, w);

            // 2. Character trigrams for subword/identifier generalization
            let bytes = tok.as_bytes();
            if bytes.len() >= 3 && !is_stopword(tok) {
                for win in bytes.windows(3) {
                    project_feature(&mut vec, win, 0x9e3779b97f4a7c15, 0.35);
                }
            }
        }

        // 3. Word bigrams for phrase structure
        for pair in tokens.windows(2) {
            let mut buf = Vec::with_capacity(pair[0].len() + pair[1].len() + 1);
            buf.extend_from_slice(pair[0].as_bytes());
            buf.push(b'_');
            buf.extend_from_slice(pair[1].as_bytes());
            project_feature(&mut vec, &buf, 0xbf58476d1ce4e5b9, 0.75);
        }

        l2_normalize_inplace(&mut vec);
        vec
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Multi-probe signed feature hashing (2 probes per feature reduces collisions).
#[inline]
fn project_feature(vec: &mut [f32], bytes: &[u8], seed: u64, weight: f32) {
    let d = vec.len();
    let h1 = fnv1a_64(bytes, seed);
    let idx1 = (h1 as usize) % d;
    let sign1 = if (h1 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx1] += sign1 * weight;

    let h2 = fnv1a_64(bytes, seed.wrapping_mul(0x94d049bb133111eb));
    let idx2 = (h2 as usize) % d;
    let sign2 = if (h2 >> 63) == 0 { 1.0 } else { -1.0 };
    vec[idx2] += sign2 * weight * 0.5;
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "a"
            | "an"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "to"
            | "of"
            | "and"
            | "in"
            | "that"
            | "it"
            | "for"
            | "on"
            | "with"
            | "as"
            | "at"
            | "by"
            | "this"
            | "from"
            | "or"
            | "we"
            | "i"
            | "you"
            | "they"
            | "he"
            | "she"
            | "do"
            | "does"
            | "did"
    )
}
