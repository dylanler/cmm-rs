//! `cmm-memory`: Plug-and-play continuous agent memory engine powered by `PlasticCmmCell`.

pub mod embed;
pub mod store;

pub use embed::{Embedder, LocalHybridEmbedder};
pub use store::{
    ContinuousMemoryEngine, EngineStats, MemoryError, MemoryKind, MemoryRecord, MemoryTier,
    RecallMatch, RememberOutcome, RememberRequest,
};
