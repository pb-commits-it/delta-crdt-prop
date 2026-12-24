//! Deterministic multi-peer network-chaos simulator, property fuzzer, and
//! CPU microbenchmark suite for [`delta_crdt`].

#![forbid(unsafe_code)]

pub mod adversarial;
pub mod bench;
pub mod chaos;
pub mod fuzz;
pub mod rng;
pub mod sha256;

pub use adversarial::{AdversarialRow, run_adversarial_report};
pub use bench::{BenchReport, CompressionRow, LatencyStats, run_benchmarks};
pub use chaos::{ChaosConfig, ChaosReport, CrdtChaosSummary, run_chaos_proof};
pub use fuzz::{FuzzConfig, FuzzReport, run_lattice_fuzz};
pub use rng::SimRng;
pub use sha256::{sha256, sha256_hex};
