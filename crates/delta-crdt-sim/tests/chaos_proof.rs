//! Integration tests for deterministic network-chaos convergence, SHA-256
//! FIPS 180-4 vectors, and adversarial wire/semilattice fuzzing.

use delta_crdt_sim::{ChaosConfig, FuzzConfig, run_chaos_proof, run_lattice_fuzz, sha256_hex};

#[test]
fn sha256_matches_fips_180_4_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let million_a = vec![b'a'; 1_000_000];
    assert_eq!(
        sha256_hex(&million_a),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn chaos_proof_8_peers_converges_deterministically_with_bounded_tombstones() {
    let cfg = ChaosConfig {
        peers: 8,
        total_ops: 20_000,
        seed: 0x2026_1223,
        drop_pct: 20,
        dup_pct: 15,
        max_delay_ticks: 16,
        partition_period: 250,
        sync_period: 200,
    };

    let rep_a = run_chaos_proof(&cfg);
    let rep_b = run_chaos_proof(&cfg);

    // Deterministic reproducibility: identical seed => identical canonical SHA-256 digests
    assert_eq!(rep_a, rep_b);
    assert!(rep_a.all_converged);
    assert_eq!(rep_a.aworset.final_tombstones, 0);
    assert_eq!(rep_a.mvreg.final_tombstones, 0);
    assert_eq!(rep_a.lwwmap.final_tombstones, 0);
    assert!(rep_a.aworset.max_context_intervals <= cfg.peers);
    assert!(rep_a.mvreg.max_context_intervals <= cfg.peers);
    assert!(rep_a.lwwmap.max_context_intervals <= cfg.peers);
    assert!(
        rep_a.fugue.final_tombstones <= 4 * rep_a.fugue.final_live_len + 4,
        "Fugue tombstone bound violated: {} > 4*{} + 4",
        rep_a.fugue.final_tombstones,
        rep_a.fugue.final_live_len
    );
    assert_eq!(rep_a.fugue_drain_tombstones, 0);
    assert_eq!(rep_a.fugue_drain_nodes, 0);
    assert!(rep_a.packets_dropped > 0);
    assert!(rep_a.packets_duplicated > 0);
    assert!(rep_a.packets_reordered > 0);
    assert!(rep_a.partition_epochs > 0);
}

#[test]
fn adversarial_wire_and_semilattice_fuzz_12k_cases_zero_panics() {
    let report = run_lattice_fuzz(&FuzzConfig {
        seed: 0xDEAD_BEEF_51A7,
        semilattice_trials: 120,
        wire_fuzz_cases: 12_000,
    });
    assert_eq!(report.semilattice_trials, 120);
    assert_eq!(report.wire_fuzz_cases, 12_000);
    assert_eq!(report.wire_accepted_valid, report.wire_roundtrip_verified);
    assert!(report.wire_rejected_errors >= 11_000);
}
