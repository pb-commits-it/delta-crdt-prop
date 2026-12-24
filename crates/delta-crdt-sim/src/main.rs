//! CLI entrypoint for `delta-crdt-sim`: deterministic 8-peer chaos proofs,
//! semilattice & wire fuzzing, CPU benchmarks, and canonical wire vectors.

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use delta_crdt::{AwOrSet, Fugue, LwwMap, MvRegister, WireEncode};
use delta_crdt_sim::{
    ChaosConfig, CrdtChaosSummary, FuzzConfig, run_adversarial_report, run_benchmarks,
    run_chaos_proof, run_lattice_fuzz,
};

fn usage() {
    eprintln!(
        "Usage: delta-crdt-sim <subcommand> [options]\n\n\
         Subcommands:\n  \
         chaos-proof   [--peers N] [--ops N] [--seed N] [--drop-pct N] [--dup-pct N] [--max-delay N]\n  \
         lattice-fuzz  [--trials N] [--wire-cases N] [--seed N]\n  \
         bench-report  [--samples N]\n  \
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
    if rep.wire_accepted_valid == rep.wire_roundtrip_verified {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_bench_report(args: &[String]) -> Result<ExitCode, String> {
    let mut samples = 1_000usize;
    let mut idx = 0usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "--samples" => samples = parse_usize_arg(args, &mut idx, "--samples")?,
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

    println!("aworset={}", to_hex(&s.encode_to_vec().expect("enc")));
    println!("mvreg={}", to_hex(&r.encode_to_vec().expect("enc")));
    println!("lwwmap={}", to_hex(&m.encode_to_vec().expect("enc")));
    println!("fugue={}", to_hex(&f.encode_to_vec().expect("enc")));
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
