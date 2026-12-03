//! `cmm-core`: Optimized Rust implementation of Continuous Memory Machines (CMM),
//! Plastic Continuous Thought Machines (Plastic CTM), and Unified Plastic-CMM.
//!
//! Based on Sakana AI's *"From Continuous Thought to Continuous Memory"* (2026):
//! - Continuous Memory Machines (arXiv:2610.07907)
//! - Differentiable Plastic Recurrent Neural Networks (TMLR 2026)

pub mod cells;
pub mod device;
pub mod math;
pub mod nlm;
pub mod rng;
pub mod sync;
pub mod transformer;

pub use cells::{
    CmmCell, CmmConfig, CtmCell, LstmCell, PlasticCmmCell, PlasticCtmCell, StepOutput,
    StepTelemetry,
};
pub use device::{ComputeDevice, ComputeRuntime, DeviceInfo};
pub use transformer::AttentionTelemetry;
