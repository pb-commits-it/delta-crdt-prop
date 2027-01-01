//! Integration tests for the deterministic 8-peer Byzantine proof suite,
//! out-of-scope self-equivocation semilattice safety, and non-vacuous 14-tag
//! wire/property fuzzing.

use std::process::Command;

use delta_crdt_sim::{
    ByzantineConfig, FuzzConfig, WIRE_TAG_COUNT, run_byzantine_proof, run_lattice_fuzz,
    verify_equivocation_semilattice_safety,
};

#[test]
fn byzantine_proof_8_peers_deterministic_non_vacuous_and_full_state_converged() {
    let cfg = ByzantineConfig {
        peers: 8,
        byzantine_peers: 2,
        total_ops: 16_000,
        seed: 0x2026_1230_0020,
        drop_pct: 20,
        dup_pct: 15,
        max_delay_ticks: 12,
        partition_period: 500,
        sync_period: 400,
    };

    let rep_a = run_byzantine_proof(&cfg);
    let rep_b = run_byzantine_proof(&cfg);

    assert_eq!(rep_a, rep_b, "Byzantine proof must be 100% deterministic");
    assert!(
        rep_a.honest_all_converged,
        "honest peers must converge full state"
    );
    assert!(
        rep_a.all_guards_passed(),
        "all Byzantine effect guards must pass: {rep_a:#?}"
    );

    assert!(rep_a.malformed_deltas_rejected > 0);
    for (idx, &cnt) in rep_a.malformed_tags_rejected.iter().enumerate() {
        assert!(cnt > 0, "tag index {idx} had 0 malformed rejections");
    }
    assert!(rep_a.forged_reports_rejected > 0);
    assert_eq!(
        rep_a.forged_report_honest_row_unchanged,
        rep_a.forged_reports_rejected
    );
    assert!(rep_a.premature_gc_stranded_nodes > 0);
    assert_eq!(
        rep_a.stranded_nodes_repaired,
        rep_a.premature_gc_stranded_nodes
    );
    assert_eq!(rep_a.remaining_stranded_nodes, 0);
    assert!(rep_a.cycle_deltas_joined > 0);
    assert!(rep_a.spoofed_sync_frames_rejected > 0);
    assert!(rep_a.crash_restarts_with_tampered_storage > 0);
    assert!(rep_a.torn_tail_recoveries > 0);
    assert_eq!(rep_a.fugue_drain_tombstones, 0);
    assert_eq!(rep_a.fugue_drain_nodes, 0);
    assert_eq!(rep_a.doc_drain_tombstones, 0);
    assert_eq!(rep_a.doc_drain_text_nodes, 0);
}

#[test]
fn fault_class_7_self_equivocation_preserves_semilattice_laws_without_panics() {
    verify_equivocation_semilattice_safety(0x2026_1230_0077);
}

#[test]
fn fourteen_tag_wire_and_five_crdt_property_fuzzer_is_non_vacuous() {
    let report = run_lattice_fuzz(&FuzzConfig {
        seed: 0x2026_1230_0021,
        semilattice_trials: 150,
        wire_fuzz_cases: 20_000,
    });
    assert!(
        report.is_non_vacuous(),
        "14-tag fuzzer must pass all non-vacuity guards"
    );
    assert_eq!(report.semilattice_trials, 150);
    assert_eq!(report.wire_fuzz_cases, 20_000);
    assert_eq!(report.wire_accepted_valid, report.wire_roundtrip_verified);
    for i in 0..WIRE_TAG_COUNT {
        assert!(report.tag_accepted[i] > 0, "tag {i} accepted == 0");
        assert!(report.tag_rejected[i] > 0, "tag {i} rejected == 0");
    }
}

#[test]
fn non_vacuity_rejects_zero_wire_cases_and_cli_exits_code_one() {
    let vacuous = run_lattice_fuzz(&FuzzConfig {
        seed: 1,
        semilattice_trials: 1,
        wire_fuzz_cases: 0,
    });
    assert!(!vacuous.is_non_vacuous());

    let bin = env!("CARGO_BIN_EXE_delta-crdt-sim");
    let status = Command::new(bin)
        .args(["lattice-fuzz", "--trials", "1", "--wire-cases", "0"])
        .status()
        .expect("spawn delta-crdt-sim");
    assert_eq!(
        status.code(),
        Some(1),
        "vacuous lattice-fuzz invocation must fail closed with exit code 1 (not 0 or usage error 2)"
    );
}

#[test]
fn cli_rejects_invalid_peers_byzantine_and_percentages_with_exit_code_two() {
    let bin = env!("CARGO_BIN_EXE_delta-crdt-sim");
    let invalid_invocations: &[&[&str]] = &[
        &["chaos-proof", "--peers", "1"],
        &["chaos-proof", "--drop-pct", "101"],
        &["chaos-proof", "--dup-pct", "150"],
        &["byzantine-proof", "--peers", "3"],
        &["byzantine-proof", "--peers", "4", "--byzantine", "0"],
        &["byzantine-proof", "--peers", "4", "--byzantine", "3"],
        &[
            "byzantine-proof",
            "--peers",
            "8",
            "--byzantine",
            "18446744073709551615",
        ],
        &[
            "byzantine-proof",
            "--peers",
            "8",
            "--byzantine",
            "18446744073709551614",
        ],
        &["byzantine-proof", "--drop-pct", "101"],
        &["byzantine-proof", "--dup-pct", "101"],
    ];
    for args in invalid_invocations {
        let status = Command::new(bin)
            .args(*args)
            .status()
            .expect("spawn delta-crdt-sim");
        assert_eq!(
            status.code(),
            Some(2),
            "expected usage exit code 2 for args {args:?}, got {:?}",
            status.code()
        );
    }
}
