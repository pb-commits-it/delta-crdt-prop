//! Deterministic multi-peer network-chaos simulator, Byzantine proof engine,
//! 14-tag property fuzzer, and CPU microbenchmark suite for [`delta_crdt`].

#![forbid(unsafe_code)]

pub mod adversarial;
pub mod bench;
pub mod byzantine;
pub mod chaos;
pub mod fuzz;
pub mod rng;
pub mod sha256;

pub use adversarial::{AdversarialRow, run_adversarial_report};
pub use bench::{
    BenchReport, CompressionRow, LatencyStats, ScalingRow, run_benchmarks, run_scaling_benchmarks,
};
pub use byzantine::{
    ByzantineConfig, ByzantineReport, run_byzantine_proof, verify_equivocation_semilattice_safety,
};
pub use chaos::{ChaosConfig, ChaosReport, CrdtChaosSummary, run_chaos_proof};
pub use fuzz::{
    FuzzConfig, FuzzReport, MIN_NON_VACUOUS_WIRE_CASES, WIRE_TAG_COUNT, run_lattice_fuzz,
};
pub use rng::SimRng;
pub use sha256::{sha256, sha256_hex};
