//! Adversarial CPU-cost report: wall-clock time for known worst-case
//! payloads (each a single valid message) and editing-cost scenarios, at
//! full size, in a release build.

use std::time::Instant;

use delta_crdt::{
    AwOrSet, CausalContext, ContextMerkle, DeltaCrdt, DeltaLog, DocMap, Dot, Fugue,
    JoinSemilattice, StabilityTracker, StorageLimits, WireDecode, WireEncode, WireTag, WireWriter,
};

/// One adversarial scenario measurement.
#[derive(Clone, Debug)]
pub struct AdversarialRow {
    /// Scenario name.
    pub name: &'static str,
    /// Payload size in bytes (`0` when the scenario is not a single message).
    pub payload_bytes: usize,
    /// Wall-clock milliseconds.
    pub millis: f64,
}

fn dot(r: u64, s: u64) -> Dot {
    Dot::new(r, s).expect("seq >= 1")
}

fn split_replica_aworset(n: u64) -> Vec<u8> {
    let ctx = CausalContext::from_dots((1..=n).map(|r| dot(r, 1)).collect()).expect("unique");
    let mut w = WireWriter::begin(WireTag::AwOrSet).expect("header");
    ctx.encode_body(&mut w).expect("ctx");
    w.write_usize(2).expect("len");
    for (elem, range) in [(0u8, n / 2 + 1..=n), (1u8, 1..=n / 2)] {
        w.write_u8(elem).expect("elem");
        w.write_usize(range.clone().count()).expect("len");
        for r in range {
            w.write_dot(dot(r, 1)).expect("dot");
        }
    }
    w.into_bytes()
}

type RawNode = (Dot, Option<Dot>, bool, Option<Dot>);

fn fugue_message(mut nodes: Vec<RawNode>) -> Vec<u8> {
    nodes.sort_by_key(|n| n.0);
    let ctx = CausalContext::from_dots(nodes.iter().map(|n| n.0).collect()).expect("unique");
    let mut w = WireWriter::begin(WireTag::Fugue).expect("header");
    ctx.encode_body(&mut w).expect("ctx");
    for _ in 0..3 {
        CausalContext::new().encode_body(&mut w).expect("ctx");
    }
    w.write_usize(nodes.len()).expect("len");
    for (d, parent, right, ro) in nodes {
        w.write_dot(d).expect("dot");
        match parent {
            None => w.write_u8(0).expect("flag"),
            Some(p) => {
                w.write_u8(1).expect("flag");
                w.write_dot(p).expect("dot");
            }
        }
        w.write_u8(u8::from(right)).expect("side");
        match ro {
            None => w.write_u8(0).expect("flag"),
            Some(r) => {
                w.write_u8(1).expect("flag");
                w.write_dot(r).expect("dot");
            }
        }
        w.write_u8(1).expect("flag");
        w.write_char('x').expect("value");
    }
    w.into_bytes()
}

fn chain(len: u64, replica: u64) -> Vec<RawNode> {
    (1..=len)
        .map(|i| {
            let parent = (i > 1).then(|| dot(replica, i - 1));
            (dot(replica, i), parent, true, None)
        })
        .collect()
}

fn sibling_bomb(d: u64, k: u64) -> Vec<u8> {
    let mut nodes = chain(d, 1);
    let p = dot(2, 1);
    nodes.push((p, Some(dot(1, d)), true, None));
    for j in 1..=k {
        nodes.push((dot(3, j), Some(p), true, Some(dot(1, 1 + (j * 7919) % d))));
    }
    fugue_message(nodes)
}

fn recursive_pairs(pairs: u64) -> Vec<u8> {
    let mut nodes = chain(pairs, 1);
    for i in 1..=pairs {
        let (ro_a, ro_b) = if i == 1 {
            (None, Some(dot(1, 1)))
        } else {
            (Some(dot(3, i - 1)), Some(dot(2, i - 1)))
        };
        nodes.push((dot(2, i), Some(dot(1, i)), true, ro_a));
        nodes.push((dot(3, i), Some(dot(1, i)), true, ro_b));
    }
    fugue_message(nodes)
}

fn zigzag_chain(n: u64) -> Vec<u8> {
    let m = n / 2 + 1;
    let seq = |k: u64| {
        if k % 2 == 0 {
            m + k / 2
        } else {
            m - k.div_ceil(2)
        }
    };
    let nodes = (0..n)
        .map(|k| {
            let parent = (k > 0).then(|| dot(1, seq(k - 1)));
            (dot(1, seq(k)), parent, true, None)
        })
        .collect();
    fugue_message(nodes)
}

fn time<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed().as_secs_f64() * 1e3)
}

fn typed_doc(n: usize) -> Fugue<char> {
    let mut doc = Fugue::new();
    let text = vec!['a'; n];
    let _ = doc.insert_slice(1, 0, &text).expect("insert");
    doc
}

/// Runs every adversarial scenario once and returns the measurements.
pub fn run_adversarial_report() -> Vec<AdversarialRow> {
    let mut rows = Vec::new();
    let mut push = |name, payload_bytes, millis| {
        rows.push(AdversarialRow {
            name,
            payload_bytes,
            millis,
        });
    };

    let bytes = split_replica_aworset(1_000_000);
    let (set, ms) = time(|| AwOrSet::<u8>::decode_from_slice(&bytes).expect("valid"));
    push("AwOrSet decode, 1M split replicas", bytes.len(), ms);
    let (_, ms) = time(|| set.digest());
    push("AwOrSet digest of that state", 0, ms);

    let bytes = sibling_bomb(300_000, 100_000);
    let (_, ms) = time(|| Fugue::<char>::decode_from_slice(&bytes).expect("valid"));
    push(
        "Fugue decode, d=300k chain + k=100k siblings",
        bytes.len(),
        ms,
    );

    let bytes = recursive_pairs(100_000);
    let (_, ms) = time(|| Fugue::<char>::decode_from_slice(&bytes).expect("valid"));
    push("Fugue decode, 100k recursive ro pairs", bytes.len(), ms);

    let bytes = zigzag_chain(40_000);
    let (_, ms) = time(|| Fugue::<char>::decode_from_slice(&bytes).expect("valid"));
    push("Fugue decode, 40k zigzag chain", bytes.len(), ms);

    for n in [20_000usize, 80_000] {
        let mut a = typed_doc(n);
        let mut b = a.clone();
        let ((), ms) = time(|| {
            for i in 0..200 {
                let delta = b.insert(2, n / 2 + i, 'b').expect("insert");
                a.join(&delta);
            }
        });
        push(
            if n == 20_000 {
                "Per remote keystroke, 20k-char doc"
            } else {
                "Per remote keystroke, 80k-char doc"
            },
            0,
            ms / 200.0,
        );
    }

    let mut a = typed_doc(100_000);
    let mut b = a.clone();
    let paste = vec!['p'; 100_000];
    let (delta, ms) = time(|| b.insert_slice(2, 50_000, &paste).expect("paste"));
    push("Local 100k-char paste into 100k doc", 0, ms);
    let ((), ms) = time(|| a.join(&delta));
    push("Remote join of that paste", 0, ms);

    let mut doc = typed_doc(100_000);
    for _ in 0..100_000 {
        let _ = doc.delete(0).expect("delete");
    }
    let mut tracker = StabilityTracker::new([1]);
    tracker.observe_local(1, doc.context(), doc.deleted_context());
    let (_, ms) = time(|| doc.compact_tombstones(&tracker));
    push("GC of a fully deleted 100k-char run", 0, ms);

    // v0.2 worst-case scenarios
    let mut big_doc = DocMap::new();
    for i in 0..100_000usize {
        let k = format!("k{i:06}");
        let _ = big_doc
            .put_lww(1, &["items", k.as_str()], b"v".to_vec(), i as u64 + 1)
            .expect("doc put");
    }
    let doc_bytes = big_doc.encode_to_vec().expect("doc enc");
    let (_, ms) = time(|| DocMap::decode_from_slice(&doc_bytes).expect("doc dec"));
    push("DocMap decode, 100k nested keys", doc_bytes.len(), ms);

    let merkle_ctx =
        CausalContext::from_dots((1..=200_000u64).map(|r| dot(r, 1)).collect()).expect("unique");
    let (_, ms) = time(|| {
        ContextMerkle::from_contexts(WireTag::AwOrSet, 8, &[&merkle_ctx, &merkle_ctx])
            .expect("merkle")
    });
    push("ContextMerkle build, 200k replicas (depth=8)", 0, ms);

    let limits = StorageLimits::default();
    let mut s_one = AwOrSet::<u64>::new();
    let one_delta = s_one
        .insert(1, 1)
        .expect("ins")
        .encode_to_vec()
        .expect("enc");
    let (mut log_bytes, mut hash) =
        DeltaLog::encode_header(WireTag::AwOrSet, 0, [0u8; 32]).expect("hdr");
    let mut rec_seq = 0u64;
    for _ in 0..10_000usize {
        let (ns, nh, frame) =
            DeltaLog::encode_next_frame(WireTag::AwOrSet, rec_seq, hash, &one_delta, &limits)
                .expect("frame");
        log_bytes.extend_from_slice(&frame);
        rec_seq = ns;
        hash = nh;
    }
    let (_, ms) = time(|| DeltaLog::decode_with_limits(&log_bytes, &limits).expect("log dec"));
    push("DeltaLog decode + verify, 10k records", log_bytes.len(), ms);

    rows
}
