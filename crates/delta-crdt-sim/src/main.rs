//! CLI entrypoint for `delta-crdt-sim`: deterministic 8-peer chaos &
//! Byzantine proofs, 14-tag semilattice & wire fuzzing, CPU benchmarks, and
//! canonical wire vectors.

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use delta_crdt::{
    AwOrSet, DeltaLog, DocMap, Fugue, LwwMap, MvRegister, Snapshot, StorageLimits, SyncFrame,
    WireEncode, WireTag,
};
use delta_crdt_sim::{
    ByzantineConfig, ChaosConfig, CrdtChaosSummary, FuzzConfig, run_adversarial_report,
    run_benchmarks, run_byzantine_proof, run_chaos_proof, run_lattice_fuzz, run_scaling_benchmarks,
};

fn usage() {
    eprintln!(
        "Usage: delta-crdt-sim <subcommand> [options]\n\n\
         Subcommands:\n  \
         chaos-proof      [--peers N] [--ops N] [--seed N] [--drop-pct N] [--dup-pct N] [--max-delay N]\n  \
         byzantine-proof  [--peers N] [--byzantine N] [--ops N] [--seed N] [--drop-pct N] [--dup-pct N] [--max-delay N]\n  \
         lattice-fuzz     [--trials N] [--wire-cases N] [--seed N]\n  \
         bench-report     [--samples N] [--scaling]\n  \
         adversarial-report\n  \
         wire-vectors"
    );
}

fn parse_u64_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<u64, String> {
    *idx += 1;
    let raw = args
        .get(*idx)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {raw}"))
}

fn parse_usize_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<usize, String> {
    let v = parse_u64_arg(args, idx, flag)?;
    usize::try_from(v).map_err(|_| format!("value too large for {flag}: {v}"))
}

fn parse_u8_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<u8, String> {
    let v = parse_u64_arg(args, idx, flag)?;
    u8::try_from(v).map_err(|_| format!("value out of u8 range for {flag}: {v}"))
}

fn print_crdt_row(name: &str, row: &CrdtChaosSummary) {
    println!(
        "  {name:<11} ops={:<7} live={:<5} peak_tomb={:<5} final_tomb={:<4} max_iv={:<3} wire={:<6} B converged={} sha256={}",
        row.ops,
        row.final_live_len,
        row.peak_tombstones,
        row.final_tombstones,
        row.max_context_intervals,
        row.final_wire_bytes,
        row.converged,
        row.sha256
    );
}

fn cmd_chaos_proof(args: &[String]) -> Result<ExitCode, String> {
    let mut cfg = ChaosConfig::default();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--peers" => cfg.peers = parse_usize_arg(args, &mut idx, "--peers")?,
            "--ops" => cfg.total_ops = parse_usize_arg(args, &mut idx, "--ops")?,
            "--seed" => cfg.seed = parse_u64_arg(args, &mut idx, "--seed")?,
            "--drop-pct" => cfg.drop_pct = parse_u8_arg(args, &mut idx, "--drop-pct")?,
            "--dup-pct" => cfg.dup_pct = parse_u8_arg(args, &mut idx, "--dup-pct")?,
            "--max-delay" => cfg.max_delay_ticks = parse_u64_arg(args, &mut idx, "--max-delay")?,
            other => return Err(format!("unknown option: {other}")),
        }
        idx += 1;
    }

    if cfg.peers < 2 {
        return Err(format!("--peers must be >= 2 (got {})", cfg.peers));
    }
    if cfg.drop_pct > 100 {
        return Err(format!(
            "--drop-pct must be in 0..=100 (got {})",
            cfg.drop_pct
        ));
    }
    if cfg.dup_pct > 100 {
        return Err(format!(
            "--dup-pct must be in 0..=100 (got {})",
            cfg.dup_pct
        ));
    }

    let t0 = Instant::now();
    let rep = run_chaos_proof(&cfg);
    let elapsed = t0.elapsed();
    let secs = elapsed.as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    let ops_per_sec = if secs > 0.0 {
        (cfg.total_ops as f64) / secs
    } else {
        0.0
    };

    println!(
        "=== delta-crdt-sim chaos-proof (peers={}, ops={}, seed={:#x}, drop={}%, dup={}%, max_delay={}) ===",
        rep.config.peers,
        rep.config.total_ops,
        rep.config.seed,
        rep.config.drop_pct,
        rep.config.dup_pct,
        rep.config.max_delay_ticks
    );
    println!("elapsed: {secs:.3} s ({ops_per_sec:.0} ops/s)");
    println!(
        "network: sent={} delivered={} dropped={} duplicated={} reordered={} wire_bytes={} partitions={} sync_rounds={} gc_runs={}",
        rep.packets_sent,
        rep.packets_delivered,
        rep.packets_dropped,
        rep.packets_duplicated,
        rep.packets_reordered,
        rep.total_wire_bytes_sent,
        rep.partition_epochs,
        rep.sync_rounds,
        rep.gc_compactions
    );
    print_crdt_row("AW-ORSet", &rep.aworset);
    print_crdt_row("MV-Register", &rep.mvreg);
    print_crdt_row("LWW-Map", &rep.lwwmap);
    print_crdt_row("Fugue", &rep.fugue);
    println!(
        "fugue_drain_to_empty: tombstones={} nodes={}",
        rep.fugue_drain_tombstones, rep.fugue_drain_nodes
    );
    println!("all_converged: {}", rep.all_converged);

    let fugue_bound_ok = rep.fugue.final_tombstones <= 4 * rep.fugue.final_live_len + 4;
    if rep.all_converged
        && rep.aworset.final_tombstones == 0
        && rep.mvreg.final_tombstones == 0
        && rep.lwwmap.final_tombstones == 0
        && fugue_bound_ok
        && rep.fugue_drain_tombstones == 0
        && rep.fugue_drain_nodes == 0
    {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_byzantine_proof(args: &[String]) -> Result<ExitCode, String> {
    let mut cfg = ByzantineConfig::default();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--peers" => cfg.peers = parse_usize_arg(args, &mut idx, "--peers")?,
            "--byzantine" => {
                cfg.byzantine_peers = parse_usize_arg(args, &mut idx, "--byzantine")?;
            }
            "--ops" => cfg.total_ops = parse_usize_arg(args, &mut idx, "--ops")?,
            "--seed" => cfg.seed = parse_u64_arg(args, &mut idx, "--seed")?,
            "--drop-pct" => cfg.drop_pct = parse_u8_arg(args, &mut idx, "--drop-pct")?,
            "--dup-pct" => cfg.dup_pct = parse_u8_arg(args, &mut idx, "--dup-pct")?,
            "--max-delay" => cfg.max_delay_ticks = parse_u64_arg(args, &mut idx, "--max-delay")?,
            other => return Err(format!("unknown option: {other}")),
        }
        idx += 1;
    }

    if cfg.peers < 4 {
        return Err(format!(
            "--peers must be >= 4 for byzantine-proof (got {})",
            cfg.peers
        ));
    }
    if cfg.byzantine_peers < 1 || cfg.byzantine_peers.saturating_add(2) > cfg.peers {
        return Err(format!(
            "--byzantine must be in 1..={} for --peers {} (got {})",
            cfg.peers - 2,
            cfg.peers,
            cfg.byzantine_peers
        ));
    }
    if cfg.drop_pct > 100 {
        return Err(format!(
            "--drop-pct must be in 0..=100 (got {})",
            cfg.drop_pct
        ));
    }
    if cfg.dup_pct > 100 {
        return Err(format!(
            "--dup-pct must be in 0..=100 (got {})",
            cfg.dup_pct
        ));
    }

    let t0 = Instant::now();
    let rep = run_byzantine_proof(&cfg);
    let secs = t0.elapsed().as_secs_f64();
    #[allow(clippy::cast_precision_loss)]
    let ops_per_sec = if secs > 0.0 {
        (cfg.total_ops as f64) / secs
    } else {
        0.0
    };

    println!(
        "=== delta-crdt-sim byzantine-proof (peers={}, honest={}, byzantine={}, ops={}, seed={:#x}) ===",
        rep.config.peers,
        rep.honest_peers,
        rep.config.byzantine_peers,
        rep.config.total_ops,
        rep.config.seed
    );
    println!("elapsed: {secs:.3} s ({ops_per_sec:.0} ops/s)");
    print_crdt_row("AW-ORSet", &rep.aworset);
    print_crdt_row("MV-Register", &rep.mvreg);
    print_crdt_row("LWW-Map", &rep.lwwmap);
    print_crdt_row("Fugue", &rep.fugue);
    print_crdt_row("DocMap", &rep.docmap);
    println!(
        "faults: malformed_rejected={} forged_reports={}/{} stranded_repaired={}/{} remaining_stranded={} cycles_joined={} spoofed_sync={} tampered_restarts={} torn_tail_recoveries={}",
        rep.malformed_deltas_rejected,
        rep.forged_reports_rejected,
        rep.forged_report_honest_row_unchanged,
        rep.stranded_nodes_repaired,
        rep.premature_gc_stranded_nodes,
        rep.remaining_stranded_nodes,
        rep.cycle_deltas_joined,
        rep.spoofed_sync_frames_rejected,
        rep.crash_restarts_with_tampered_storage,
        rep.torn_tail_recoveries
    );
    println!(
        "drain_to_empty: fugue=(tomb={} nodes={}) doc=(tomb={} text_nodes={})",
        rep.fugue_drain_tombstones,
        rep.fugue_drain_nodes,
        rep.doc_drain_tombstones,
        rep.doc_drain_text_nodes
    );
    println!("honest_all_converged: {}", rep.honest_all_converged);

    if rep.all_guards_passed() {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_lattice_fuzz(args: &[String]) -> Result<ExitCode, String> {
    let mut cfg = FuzzConfig::default();
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--trials" => cfg.semilattice_trials = parse_usize_arg(args, &mut idx, "--trials")?,
            "--wire-cases" => {
                cfg.wire_fuzz_cases = parse_usize_arg(args, &mut idx, "--wire-cases")?;
            }
            "--seed" => cfg.seed = parse_u64_arg(args, &mut idx, "--seed")?,
            other => return Err(format!("unknown option: {other}")),
        }
        idx += 1;
    }

    let t0 = Instant::now();
    let rep = run_lattice_fuzz(&cfg);
    println!(
        "=== delta-crdt-sim lattice-fuzz (seed={:#x}, elapsed={:.3} s) ===",
        cfg.seed,
        t0.elapsed().as_secs_f64()
    );
    println!("semilattice_trials_passed: {}", rep.semilattice_trials);
    println!(
        "wire_fuzz: total={} rejected_err={} accepted_valid={} roundtrip_verified={} panics=0",
        rep.wire_fuzz_cases,
        rep.wire_rejected_errors,
        rep.wire_accepted_valid,
        rep.wire_roundtrip_verified
    );
    println!("tag_accepted_14: {:?}", rep.tag_accepted);
    println!("tag_rejected_14: {:?}", rep.tag_rejected);
    if rep.is_non_vacuous() {
        Ok(ExitCode::SUCCESS)
    } else {
        eprintln!("FAIL: non-vacuity or roundtrip guard failed for lattice-fuzz");
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_bench_report(args: &[String]) -> Result<ExitCode, String> {
    let mut samples = 1_000usize;
    let mut scaling = false;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--samples" => samples = parse_usize_arg(args, &mut idx, "--samples")?,
            "--scaling" => scaling = true,
            other => return Err(format!("unknown option: {other}")),
        }
        idx += 1;
    }

    let rep = run_benchmarks(samples);
    println!(
        "=== delta-crdt-sim bench-report (CPU-only; GPU: not measured; samples={samples}) ==="
    );
    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>10}",
        "Benchmark", "p50 (ns)", "p95 (ns)", "p99 (ns)", "mean (ns)"
    );
    for row in &rep.latencies {
        println!(
            "{:<34} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            row.name, row.p50_ns, row.p95_ns, row.p99_ns, row.mean_ns
        );
    }
    println!();
    println!(
        "{:<12} {:>8} {:>12} {:>14} {:>12}",
        "CRDT", "N", "delta (B)", "full_state (B)", "ratio"
    );
    for row in &rep.compression {
        println!(
            "{:<12} {:>8} {:>12} {:>14} {:>11.1}x",
            row.crdt, row.live_items, row.delta_bytes, row.full_state_bytes, row.ratio
        );
    }
    if scaling {
        println!();
        println!("=== scaling throughput (N in {{1k, 10k, 50k}}; CPU-only; GPU: not measured) ===");
        println!(
            "{:<32} {:>8} {:>12} {:>14} {:>12}",
            "Operation", "N", "time (ms)", "ops/sec", "per-item ratio"
        );
        for row in run_scaling_benchmarks() {
            let ratio_str = match row.scale_factor_ratio {
                Some(r) => format!("{r:.2}x"),
                None => "-".to_string(),
            };
            println!(
                "{:<32} {:>8} {:>12.3} {:>14.0} {:>12}",
                row.operation, row.n, row.millis, row.ops_per_sec, ratio_str
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_adversarial_report() -> ExitCode {
    println!("=== delta-crdt-sim adversarial-report (CPU-only; one run each) ===");
    println!(
        "{:<50} {:>12} {:>12}",
        "Scenario", "payload (B)", "time (ms)"
    );
    for row in run_adversarial_report() {
        println!(
            "{:<50} {:>12} {:>12.3}",
            row.name, row.payload_bytes, row.millis
        );
    }
    ExitCode::SUCCESS
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0F)]));
    }
    out
}

fn cmd_wire_vectors() -> ExitCode {
    let mut s = AwOrSet::<String>::new();
    let _ = s.insert(1, "rust".to_string()).expect("aw");
    let mut r = MvRegister::<String>::new();
    let _ = r.write(2, "ok".to_string()).expect("mv");
    let mut m = LwwMap::<String, String>::new();
    let _ = m.put(3, "k".to_string(), "v".to_string(), 7).expect("lww");
    let mut f = Fugue::<char>::new();
    let _ = f.insert(1, 0, 'A').expect("fugue");

    let mut doc = DocMap::new();
    let _ = doc
        .put_lww(1, &["meta", "k"], b"v".to_vec(), 7)
        .expect("doc lww");
    let _ = doc.set_insert(1, &["tags"], "ok").expect("doc set");
    let _ = doc.text_insert(1, &["body"], 0, 'A').expect("doc txt");
    let doc_wire = doc.encode_to_vec().expect("enc");
    let doc_rep = doc.stability_report(1);
    let hello = SyncFrame::Hello {
        target: WireTag::DocMap,
        depth: 4,
        root_hash: [0x11; 32],
        max_chunk_bytes: 512 * 1024,
    };
    let insync = SyncFrame::InSync {
        target: WireTag::DocMap,
        root_hash: [0x22; 32],
    };
    let snap = Snapshot::capture(1, &doc).expect("snap");
    let mut dlog = DeltaLog::from_snapshot(&snap);
    let d_next = doc.text_insert(1, &["body"], 1, 'B').expect("doc txt2");
    let _ = dlog
        .append_delta(&d_next, &StorageLimits::default())
        .expect("dlog append");

    println!("aworset={}", to_hex(&s.encode_to_vec().expect("enc")));
    println!("mvreg={}", to_hex(&r.encode_to_vec().expect("enc")));
    println!("lwwmap={}", to_hex(&m.encode_to_vec().expect("enc")));
    println!("fugue={}", to_hex(&f.encode_to_vec().expect("enc")));
    println!("docmap={}", to_hex(&doc_wire));
    println!(
        "docreport={}",
        to_hex(&doc_rep.encode_to_vec().expect("enc"))
    );
    println!(
        "syncframe_hello={}",
        to_hex(&hello.encode_to_vec().expect("enc"))
    );
    println!(
        "syncframe_insync={}",
        to_hex(&insync.encode_to_vec().expect("enc"))
    );
    println!("snapshot={}", to_hex(&snap.encode_to_vec().expect("enc")));
    println!("deltalog={}", to_hex(&dlog.encode_to_vec().expect("enc")));
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some((cmd, rest)) = args.split_first() else {
        usage();
        return ExitCode::from(2);
    };

    let result = match cmd.as_str() {
        "chaos-proof" => cmd_chaos_proof(rest),
        "byzantine-proof" => cmd_byzantine_proof(rest),
        "lattice-fuzz" => cmd_lattice_fuzz(rest),
        "bench-report" => cmd_bench_report(rest),
        "adversarial-report" => Ok(cmd_adversarial_report()),
        "wire-vectors" => Ok(cmd_wire_vectors()),
        "-h" | "--help" => {
            usage();
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!("unknown subcommand: {other}")),
    };

    match result {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            usage();
            ExitCode::from(2)
        }
    }
}
