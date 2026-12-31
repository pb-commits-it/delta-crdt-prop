//! CPU-only microbenchmarks, delta-vs-full-state wire compression
//! measurements, and `O(n log n)` scaling throughput measurements.

use std::hint::black_box;
use std::time::Instant;

use delta_crdt::{
    AwOrSet, CausalContext, ContextMerkle, DeltaLog, DocMap, Dot, Fugue, JoinSemilattice, LwwMap,
    MvRegister, Snapshot, StorageLimits, SyncableCrdt, WireDecode, WireEncode, WireTag,
};

/// Latency summary in nanoseconds over `samples` measured operations.
#[derive(Clone, Debug)]
pub struct LatencyStats {
    /// Benchmark name.
    pub name: &'static str,
    /// Number of measured samples.
    pub samples: usize,
    /// Median latency in nanoseconds.
    pub p50_ns: f64,
    /// 95th-percentile latency in nanoseconds.
    pub p95_ns: f64,
    /// 99th-percentile latency in nanoseconds.
    pub p99_ns: f64,
    /// Arithmetic mean latency in nanoseconds.
    pub mean_ns: f64,
}

/// Wire byte-size comparison between a single-op delta and full replica state.
#[derive(Clone, Debug)]
pub struct CompressionRow {
    /// CRDT name.
    pub crdt: &'static str,
    /// Live element/key/character count `N`.
    pub live_items: usize,
    /// Single-operation delta wire size in bytes.
    pub delta_bytes: usize,
    /// Full replica state wire size in bytes.
    pub full_state_bytes: usize,
    /// Compression factor `full_state_bytes / delta_bytes`.
    pub ratio: f64,
}

/// One throughput & scaling-ratio row at scale `N`.
#[derive(Clone, Debug)]
pub struct ScalingRow {
    /// Operation label.
    pub operation: &'static str,
    /// Problem size `N` (`1_000`, `10_000`, or `50_000`).
    pub n: usize,
    /// Wall-clock duration in milliseconds.
    pub millis: f64,
    /// Effective throughput (`N / seconds`).
    pub ops_per_sec: f64,
    /// Per-item scaling ratio relative to the previous scale (`t(N_k)/(factor * t(N_{k-1}))`;
    /// equals `t(10N) / (10 * t(N))` for `1,000 -> 10,000`).
    pub scale_factor_ratio: Option<f64>,
}

/// Full benchmark report produced by [`run_benchmarks`].
#[derive(Clone, Debug)]
pub struct BenchReport {
    /// Latency rows for delta-mutators, delta-joins, Merkle, and storage codecs.
    pub latencies: Vec<LatencyStats>,
    /// Wire size compression rows across scales `N ∈ {100, 1_000, 10_000}`.
    pub compression: Vec<CompressionRow>,
}

#[allow(clippy::cast_precision_loss)]
fn summarize_ns(name: &'static str, mut samples_ns: Vec<f64>) -> LatencyStats {
    samples_ns.sort_by(f64::total_cmp);
    let n = samples_ns.len();
    let idx = |pct: usize| -> usize { if n == 0 { 0 } else { ((n - 1) * pct) / 100 } };
    let sum: f64 = samples_ns.iter().sum();
    LatencyStats {
        name,
        samples: n,
        p50_ns: samples_ns[idx(50)],
        p95_ns: samples_ns[idx(95)],
        p99_ns: samples_ns[idx(99)],
        mean_ns: if n == 0 { 0.0 } else { sum / (n as f64) },
    }
}

/// Measures a fast operation in batches of `batch` iterations to avoid timer
/// resolution quantization while still recording per-batch latency spread.
#[allow(clippy::cast_precision_loss)]
fn measure_batched(
    name: &'static str,
    samples: usize,
    batch: usize,
    mut op: impl FnMut(usize),
) -> LatencyStats {
    let n = samples.max(10);
    let b = batch.max(1);
    let mut times = Vec::with_capacity(n);
    let mut counter = 0usize;
    for _ in 0..n {
        let t0 = Instant::now();
        for _ in 0..b {
            op(counter);
            counter += 1;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        times.push(elapsed_ns / (b as f64));
    }
    summarize_ns(name, times)
}

#[allow(clippy::cast_precision_loss)]
fn compression_row(
    crdt: &'static str,
    live_items: usize,
    delta_bytes: usize,
    full_state_bytes: usize,
) -> CompressionRow {
    let ratio = if delta_bytes == 0 {
        0.0
    } else {
        (full_state_bytes as f64) / (delta_bytes as f64)
    };
    CompressionRow {
        crdt,
        live_items,
        delta_bytes,
        full_state_bytes,
        ratio,
    }
}

fn run_compression_benchmarks() -> Vec<CompressionRow> {
    let mut compression = Vec::new();
    for &n in &[100usize, 1_000, 10_000] {
        let mut s = AwOrSet::<String>::new();
        let mut last_aw = AwOrSet::bottom();
        for i in 0..n {
            last_aw = s.insert(1, format!("item-{i:05}")).expect("aw");
        }
        compression.push(compression_row(
            "AW-ORSet",
            n,
            last_aw.encode_to_vec().expect("enc").len(),
            s.encode_to_vec().expect("enc").len(),
        ));

        let mut m = LwwMap::<String, String>::new();
        let mut last_lww = LwwMap::bottom();
        for i in 0..n {
            last_lww = m
                .put(
                    1,
                    format!("key-{i:05}"),
                    format!("val-{i:05}"),
                    i as u64 + 1,
                )
                .expect("lww");
        }
        compression.push(compression_row(
            "LWW-Map",
            n,
            last_lww.encode_to_vec().expect("enc").len(),
            m.encode_to_vec().expect("enc").len(),
        ));

        let mut f = Fugue::<char>::new();
        let mut last_f = Fugue::bottom();
        for i in 0..n {
            let ch = char::from(b'a' + u8::try_from(i % 26).unwrap_or(0));
            last_f = f.insert(1, i, ch).expect("fugue");
        }
        compression.push(compression_row(
            "Fugue",
            n,
            last_f.encode_to_vec().expect("enc").len(),
            f.encode_to_vec().expect("enc").len(),
        ));

        let mut dm = DocMap::new();
        let mut last_dm = DocMap::bottom();
        for i in 0..n {
            let key = format!("k{i:05}");
            let val = format!("v{i:05}").into_bytes();
            last_dm = dm
                .put_lww(1, &["items", key.as_str()], val, i as u64 + 1)
                .expect("doc");
        }
        compression.push(compression_row(
            "DocMap",
            n,
            last_dm.encode_to_vec().expect("enc").len(),
            dm.encode_to_vec().expect("enc").len(),
        ));
    }
    compression
}

/// Runs CPU-only latency and wire-compression benchmarks across all 5 CRDTs,
/// `ContextMerkle`, `Snapshot`, and `DeltaLog`.
#[allow(clippy::too_many_lines)]
pub fn run_benchmarks(samples: usize) -> BenchReport {
    let mut latencies = Vec::new();

    // 1. AW-ORSet insert + join on a 1,000-element set
    let mut aw_src = AwOrSet::<u64>::new();
    let mut aw_dst = AwOrSet::<u64>::new();
    for i in 0..1_000u64 {
        let d = aw_src.insert(1, i).expect("seed aw");
        aw_dst.join(&d);
    }
    let mut aw_deltas = Vec::with_capacity(samples * 32);
    latencies.push(measure_batched(
        "AW-ORSet insert (N=1,000)",
        samples,
        32,
        |i| {
            let d = aw_src
                .insert(1, 10_000 + (i as u64 % 512))
                .expect("aw insert");
            aw_deltas.push(black_box(d));
        },
    ));
    latencies.push(measure_batched(
        "AW-ORSet delta join (N=1,000)",
        samples,
        32,
        |i| {
            aw_dst.join(black_box(&aw_deltas[i]));
        },
    ));

    // 2. MV-Register write + join
    let mut mv_src = MvRegister::<u64>::new();
    let mut mv_dst = MvRegister::<u64>::new();
    let mut mv_deltas = Vec::with_capacity(samples * 64);
    latencies.push(measure_batched("MV-Register write", samples, 64, |i| {
        let d = mv_src.write(1, i as u64).expect("mv write");
        mv_deltas.push(black_box(d));
    }));
    latencies.push(measure_batched(
        "MV-Register delta join",
        samples,
        64,
        |i| {
            mv_dst.join(black_box(&mv_deltas[i]));
        },
    ));

    // 3. LWW-Map put + join on a 1,000-key map
    let mut lww_src = LwwMap::<u64, u64>::new();
    let mut lww_dst = LwwMap::<u64, u64>::new();
    for i in 0..1_000u64 {
        let d = lww_src.put(1, i, i * 3, i + 1).expect("seed lww");
        lww_dst.join(&d);
    }
    let mut lww_deltas = Vec::with_capacity(samples * 32);
    latencies.push(measure_batched("LWW-Map put (N=1,000)", samples, 32, |i| {
        let d = lww_src
            .put(1, i as u64 % 1_000, i as u64, 2_000 + i as u64)
            .expect("lww put");
        lww_deltas.push(black_box(d));
    }));
    latencies.push(measure_batched(
        "LWW-Map delta join (N=1,000)",
        samples,
        32,
        |i| {
            lww_dst.join(black_box(&lww_deltas[i]));
        },
    ));

    // 4. Fugue insert + join on a 500-char document
    let mut f_src = Fugue::<char>::new();
    let mut f_dst = Fugue::<char>::new();
    for i in 0..500usize {
        let d = f_src.insert(1, i, 'a').expect("seed fugue");
        f_dst.join(&d);
    }
    let mut f_deltas = Vec::with_capacity(samples * 4);
    latencies.push(measure_batched("Fugue insert (N=500)", samples, 4, |i| {
        let pos = f_src.len();
        let d = f_src.insert(1, pos, 'x').expect("fugue insert");
        let _ = black_box(i);
        f_deltas.push(black_box(d));
    }));
    latencies.push(measure_batched(
        "Fugue delta join (N=500)",
        samples,
        1,
        |i| {
            f_dst.join(black_box(&f_deltas[i % f_deltas.len()]));
        },
    ));

    // 5. DocMap put_lww + join on a 1,000-key document
    let mut doc_src = DocMap::new();
    let mut doc_dst = DocMap::new();
    let doc_keys: Vec<String> = (0..1_000).map(|i| format!("k{i:04}")).collect();
    for (i, key) in doc_keys.iter().enumerate() {
        let d = doc_src
            .put_lww(1, &["items", key.as_str()], b"seed".to_vec(), i as u64 + 1)
            .expect("seed doc");
        doc_dst.join(&d);
    }
    let mut doc_deltas = Vec::with_capacity(samples * 8);
    latencies.push(measure_batched(
        "DocMap put_lww (N=1,000)",
        samples,
        8,
        |i| {
            let key = &doc_keys[i % doc_keys.len()];
            let d = doc_src
                .put_lww(
                    1,
                    &["items", key.as_str()],
                    b"upd".to_vec(),
                    5_000 + i as u64,
                )
                .expect("doc put");
            doc_deltas.push(black_box(d));
        },
    ));
    latencies.push(measure_batched(
        "DocMap delta join (N=1,000)",
        samples,
        8,
        |i| {
            doc_dst.join(black_box(&doc_deltas[i % doc_deltas.len()]));
        },
    ));

    // 6. ContextMerkle build (1,000 replicas, depth=4)
    let mut m_set = AwOrSet::<u64>::new();
    for r in 1..=1_000u64 {
        let _ = m_set.insert(r, r % 64).expect("merkle seed");
    }
    let merkle_samples = samples.min(200);
    latencies.push(measure_batched(
        "ContextMerkle (1k rep, d=4)",
        merkle_samples,
        1,
        |_| {
            let tree = m_set.merkle_tree(4).expect("merkle");
            let _ = black_box(tree.root());
        },
    ));

    // 7. Snapshot capture + verify (100 DocMap keys)
    let mut snap_doc = DocMap::new();
    for i in 0..100u64 {
        let k = format!("k{i:03}");
        let _ = snap_doc
            .put_lww(1, &["snap", k.as_str()], b"payload-value".to_vec(), i + 1)
            .expect("snap seed");
    }
    let limits = StorageLimits::default();
    let storage_samples = samples.min(200);
    latencies.push(measure_batched(
        "Snapshot cap+verify (100 keys)",
        storage_samples,
        1,
        |i| {
            let wire = Snapshot::encode_in_place(i as u64 + 1, &snap_doc).expect("snap enc");
            let dec = Snapshot::decode_with_limits(black_box(&wire), &limits).expect("snap dec");
            let _ = black_box(dec.digest());
        },
    ));

    // 8. DeltaLog append (1 record, O(1) incremental frame)
    let (_, h0) = DeltaLog::encode_header(WireTag::DocMap, 0, [0u8; 32]).expect("hdr");
    let sample_delta = snap_doc
        .put_lww(1, &["snap", "inc"], b"v".to_vec(), 999)
        .expect("d")
        .encode_to_vec()
        .expect("enc");
    latencies.push(measure_batched(
        "DeltaLog encode_next_frame",
        storage_samples,
        4,
        |i| {
            let frame = DeltaLog::encode_next_frame(
                WireTag::DocMap,
                i as u64,
                h0,
                black_box(&sample_delta),
                &limits,
            )
            .expect("frame");
            let _ = black_box(frame.1);
        },
    ));

    BenchReport {
        latencies,
        compression: run_compression_benchmarks(),
    }
}

#[allow(clippy::cast_precision_loss)]
fn push_scaling_series(
    rows: &mut Vec<ScalingRow>,
    operation: &'static str,
    mut run_at_n: impl FnMut(usize) -> f64,
) {
    let scales = [1_000usize, 10_000, 50_000];
    let mut prev: Option<(usize, f64)> = None;
    for &n in &scales {
        let millis = run_at_n(n);
        let secs = millis / 1e3;
        let ops_per_sec = if secs > 0.0 { (n as f64) / secs } else { 0.0 };
        let ratio = prev.map(|(pn, pm)| {
            let factor = (n as f64) / (pn as f64);
            if pm > 0.0 {
                millis / (factor * pm)
            } else {
                0.0
            }
        });
        rows.push(ScalingRow {
            operation,
            n,
            millis,
            ops_per_sec,
            scale_factor_ratio: ratio,
        });
        prev = Some((n, millis));
    }
}

/// Runs `O(n log n)` scaling throughput measurements across
/// `N ∈ {1_000, 10_000, 50_000}` (CPU-only; GPU: not measured; no wall-clock
/// pass/fail ceilings).
pub fn run_scaling_benchmarks() -> Vec<ScalingRow> {
    let mut rows = Vec::new();
    let limits = StorageLimits::default();

    // 1. DocMap put_lww + wire roundtrip
    push_scaling_series(&mut rows, "DocMap put_lww + decode", |n| {
        let keys: Vec<String> = (0..n).map(|i| format!("k{i:06}")).collect();
        let t0 = Instant::now();
        let mut doc = DocMap::new();
        for (i, k) in keys.iter().enumerate() {
            let _ = doc
                .put_lww(1, &["items", k.as_str()], b"v".to_vec(), i as u64 + 1)
                .expect("put");
        }
        let wire = doc.encode_to_vec().expect("enc");
        let parsed = DocMap::decode_from_slice(black_box(&wire)).expect("dec");
        let _ = black_box(parsed.len());
        t0.elapsed().as_secs_f64() * 1e3
    });

    // 2. Fugue insert_slice + wire decode
    push_scaling_series(&mut rows, "Fugue insert_slice + decode", |n| {
        let chars = vec!['a'; n];
        let t0 = Instant::now();
        let mut f = Fugue::<char>::new();
        let _ = f.insert_slice(1, 0, &chars).expect("ins");
        let wire = f.encode_to_vec().expect("enc");
        let dec = Fugue::<char>::decode_from_slice(black_box(&wire)).expect("dec");
        let _ = black_box(dec.len());
        t0.elapsed().as_secs_f64() * 1e3
    });

    // 3. ContextMerkle build across N distinct replicas (depth=6)
    push_scaling_series(&mut rows, "ContextMerkle build (d=6)", |n| {
        let dots: Vec<Dot> = (1..=n as u64)
            .map(|r| Dot::new(r, 1).expect("dot"))
            .collect();
        let ctx = CausalContext::from_dots(dots).expect("unique");
        let t0 = Instant::now();
        let tree = ContextMerkle::from_contexts(WireTag::AwOrSet, 6, &[&ctx, &ctx]).expect("tree");
        let _ = black_box(tree.root());
        t0.elapsed().as_secs_f64() * 1e3
    });

    // 4. DeltaLog O(1) incremental frame encode + full decode verification
    push_scaling_series(&mut rows, "DeltaLog encode + verify", |n| {
        let mut s = AwOrSet::<u64>::new();
        let sample_delta = s.insert(1, 1).expect("ins").encode_to_vec().expect("enc");
        let t0 = Instant::now();
        let (mut raw, mut hash) =
            DeltaLog::encode_header(WireTag::AwOrSet, 0, [0u8; 32]).expect("hdr");
        let mut seq = 0u64;
        for _ in 0..n {
            let (ns, nh, frame) =
                DeltaLog::encode_next_frame(WireTag::AwOrSet, seq, hash, &sample_delta, &limits)
                    .expect("frame");
            raw.extend_from_slice(&frame);
            seq = ns;
            hash = nh;
        }
        let dec = DeltaLog::decode_with_limits(black_box(&raw), &limits).expect("dec");
        let _ = black_box(dec.head());
        t0.elapsed().as_secs_f64() * 1e3
    });

    rows
}
