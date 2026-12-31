//! Semilattice property checker across all 5 CRDTs, `SyncSession` & storage
//! equivalence checks, and non-vacuous 14-tag adversarial wire parser fuzzer.

use delta_crdt::{
    AckSlice, AwOrSet, CausalContext, CausalDigest, DeltaCrdt, DeltaLog, DocDigest, DocMap,
    DocStabilityReport, DocStabilityTracker, Dot, Fugue, FugueDigest, JoinSemilattice, LwwMap,
    MvRegister, Snapshot, StabilityReport, StabilityTracker, StorageLimits, SyncConfig, SyncFrame,
    WIRE_MAGIC, WIRE_VERSION, WireDecode, WireEncode, WireTag, sync_bidirectional,
};

use crate::rng::SimRng;

/// Number of canonical `DCRD` v1 wire tags covered by the fuzzer (`0x01..=0x0E`).
pub const WIRE_TAG_COUNT: usize = 14;

/// Minimum wire fuzz cases required for a non-vacuous 14-tag pass.
pub const MIN_NON_VACUOUS_WIRE_CASES: usize = WIRE_TAG_COUNT * 10;

/// Configuration for [`run_lattice_fuzz`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Number of randomized 3-way semilattice, sync, and storage property trials.
    pub semilattice_trials: usize,
    /// Number of adversarial wire payloads fed across all 14 wire decoders.
    pub wire_fuzz_cases: usize,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            seed: 0xDEAD_BEEF_51A7,
            semilattice_trials: 250,
            wire_fuzz_cases: 20_000,
        }
    }
}

/// Summary report returned by [`run_lattice_fuzz`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzReport {
    /// Property trials passed across all 5 CRDTs, `SyncSession`, and storage codecs.
    pub semilattice_trials: usize,
    /// Total wire payloads tested across all 14 tags (`0x01..=0x0E`).
    pub wire_fuzz_cases: usize,
    /// Payloads rejected cleanly with `Err(...)` (zero panics).
    pub wire_rejected_errors: usize,
    /// Payloads that decoded as structurally valid `Ok(...)`.
    pub wire_accepted_valid: usize,
    /// Valid decoded payloads that re-encoded and round-tripped bit-identically.
    pub wire_roundtrip_verified: usize,
    /// Per-tag count of valid decoded payloads (`index = tag_u8 - 1`, `0..14`).
    pub tag_accepted: [usize; WIRE_TAG_COUNT],
    /// Per-tag count of fail-closed rejected payloads (`index = tag_u8 - 1`, `0..14`).
    pub tag_rejected: [usize; WIRE_TAG_COUNT],
}

impl FuzzReport {
    /// Returns `true` iff every non-vacuity and roundtrip invariant holds:
    /// `semilattice_trials > 0`, `wire_fuzz_cases >= 140`, every valid decode
    /// round-tripped cleanly, and every single one of the 14 tags saw both
    /// `tag_accepted[i] > 0` and `tag_rejected[i] > 0`.
    pub fn is_non_vacuous(&self) -> bool {
        if self.semilattice_trials == 0 || self.wire_fuzz_cases < MIN_NON_VACUOUS_WIRE_CASES {
            return false;
        }
        if self.wire_accepted_valid != self.wire_roundtrip_verified {
            return false;
        }
        for i in 0..WIRE_TAG_COUNT {
            if self.tag_accepted[i] == 0 || self.tag_rejected[i] == 0 {
                return false;
            }
        }
        true
    }
}

fn assert_semilattice_laws<T: JoinSemilattice + core::fmt::Debug>(a: &T, b: &T, c: &T) {
    assert_eq!(a.merged(b), b.merged(a), "commutativity violated");
    assert_eq!(
        a.merged(b).merged(c),
        a.merged(&b.merged(c)),
        "associativity violated"
    );
    assert_eq!(a.merged(a), *a, "idempotence violated");
    assert_eq!(a.merged(&T::bottom()), *a, "right bottom identity violated");
    assert_eq!(T::bottom().merged(a), *a, "left bottom identity violated");
}

fn assert_delta_since_sound<T: DeltaCrdt + WireDecode + core::fmt::Debug>(a: &T, b: &T) {
    let delta = a.delta_since(&b.digest());
    assert_eq!(a.merged(&delta), *a, "delta is not <= self");
    let wire = delta.encode_to_vec().expect("delta must encode");
    let decoded = T::decode_from_slice(&wire).expect("delta must wire-roundtrip");
    assert_eq!(decoded, delta, "delta wire roundtrip mismatch");
    assert_eq!(b.merged(&decoded), b.merged(a), "delta_since join mismatch");
}

#[allow(clippy::too_many_lines)]
fn run_single_semilattice_trial(rng: &mut SimRng) {
    let mut ctxs = [
        CausalContext::new(),
        CausalContext::new(),
        CausalContext::new(),
    ];
    let mut sets = [
        AwOrSet::<u64>::new(),
        AwOrSet::<u64>::new(),
        AwOrSet::<u64>::new(),
    ];
    let mut regs = [
        MvRegister::<u64>::new(),
        MvRegister::<u64>::new(),
        MvRegister::<u64>::new(),
    ];
    let mut maps = [
        LwwMap::<u64, u64>::new(),
        LwwMap::<u64, u64>::new(),
        LwwMap::<u64, u64>::new(),
    ];
    let mut fugues = [
        Fugue::<char>::new(),
        Fugue::<char>::new(),
        Fugue::<char>::new(),
    ];
    let mut docs = [DocMap::new(), DocMap::new(), DocMap::new()];
    let mut trackers = [
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
    ];
    let mut doc_trackers = [
        DocStabilityTracker::new([1, 2, 3]),
        DocStabilityTracker::new([1, 2, 3]),
        DocStabilityTracker::new([1, 2, 3]),
    ];

    let paths: [&[&str]; 4] = [&["meta", "k"], &["tags"], &["body"], &["sub", "note"]];

    for _ in 0..18 {
        let p = rng.range_usize(3);
        let rep = (p as u64) + 1;
        let k = rng.range_u64(6);
        let v = rng.range_u64(10);
        let ts = rng.range_u64(5);
        let path = paths[rng.range_usize(paths.len())];

        let d = Dot::new(rep, rng.range_u64(16) + 1).expect("non-zero");
        ctxs[p].insert_dot(d);

        match rng.range_u64(5) {
            0..=1 => {
                let ds = sets[p].insert(rep, k).expect("insert");
                assert_eq!(sets[p].merged(&ds), sets[p]);
                let dr = regs[p].write(rep, v).expect("write");
                assert_eq!(regs[p].merged(&dr), regs[p]);
                let dm = maps[p].put(rep, k, v, ts).expect("put");
                assert_eq!(maps[p].merged(&dm), maps[p]);
                let pos = rng.range_usize(fugues[p].len() + 1);
                let df = fugues[p]
                    .insert(rep, pos, rng.ascii_lower())
                    .expect("f ins");
                assert_eq!(fugues[p].merged(&df), fugues[p]);

                let dd = match rng.range_u64(3) {
                    0 => docs[p]
                        .put_lww(rep, path, format!("v{v}").into_bytes(), ts)
                        .expect("doc put"),
                    1 => docs[p]
                        .set_insert(rep, path, &format!("e{k}"))
                        .expect("doc set"),
                    _ => {
                        let cur_len = docs[p].text_string(path).map_or(0, |s| s.chars().count());
                        let tpos = rng.range_usize(cur_len + 1);
                        docs[p]
                            .text_insert(rep, path, tpos, rng.ascii_lower())
                            .expect("doc text")
                    }
                };
                assert_eq!(docs[p].merged(&dd), docs[p]);
            }
            2 => {
                let _ = sets[p].remove(&k);
                let _ = regs[p].clear();
                let _ = maps[p].remove(&k);
                if !fugues[p].is_empty() {
                    let pos = rng.range_usize(fugues[p].len());
                    let df = fugues[p].delete(pos).expect("f del");
                    if rng.chance_pct(50) {
                        fugues[(p + 1) % 3].join(&df);
                    }
                }
                if rng.chance_pct(50) {
                    let dd = docs[p].remove_path(path).expect("doc rem");
                    assert_eq!(docs[p].merged(&dd), docs[p]);
                } else if let Some(txt) = docs[p].text_string(path) {
                    let cnt = txt.chars().count();
                    if cnt > 0 {
                        let tpos = rng.range_usize(cnt);
                        let dd = docs[p].text_delete(path, tpos).expect("doc tdel");
                        if rng.chance_pct(50) {
                            docs[(p + 1) % 3].join(&dd);
                        }
                    }
                }
            }
            3 => {
                let dst = rng.range_usize(3);
                assert_delta_since_sound(&sets[p], &sets[dst]);
                assert_delta_since_sound(&regs[p], &regs[dst]);
                assert_delta_since_sound(&maps[p], &maps[dst]);
                assert_delta_since_sound(&fugues[p], &fugues[dst]);
                assert_delta_since_sound(&docs[p], &docs[dst]);

                let ds = sets[p].delta_since(&sets[dst].digest());
                sets[dst].join(&ds);
                let dr = regs[p].delta_since(&regs[dst].digest());
                regs[dst].join(&dr);
                let dm = maps[p].delta_since(&maps[dst].digest());
                maps[dst].join(&dm);
                let df = fugues[p].delta_since(&fugues[dst].digest());
                fugues[dst].join(&df);
                let dd = docs[p].delta_since(&docs[dst].digest());
                docs[dst].join(&dd);
            }
            _ => {
                let reports: Vec<StabilityReport> = (0..3)
                    .map(|idx| fugues[idx].stability_report((idx as u64) + 1))
                    .collect();
                let doc_reports: Vec<DocStabilityReport> = (0..3)
                    .map(|idx| docs[idx].stability_report((idx as u64) + 1))
                    .collect();
                for tr in &mut trackers {
                    for (sender, rep_msg) in (1u64..).zip(&reports) {
                        tr.observe_from(sender, rep_msg);
                    }
                }
                for (t_idx, dtr) in doc_trackers.iter_mut().enumerate() {
                    for (sender, rep_msg) in (1u64..).zip(&doc_reports) {
                        dtr.observe_from(sender, rep_msg, &docs[t_idx]);
                    }
                }
                let gc = fugues[p].compact_tombstones(&trackers[p]);
                assert_eq!(fugues[p].merged(&gc), fugues[p]);
                let dgc = docs[p].compact_tombstones(&doc_trackers[p]);
                assert_eq!(docs[p].merged(&dgc), docs[p]);
            }
        }
    }

    assert_semilattice_laws(&ctxs[0], &ctxs[1], &ctxs[2]);
    assert_semilattice_laws(&sets[0], &sets[1], &sets[2]);
    assert_semilattice_laws(&regs[0], &regs[1], &regs[2]);
    assert_semilattice_laws(&maps[0], &maps[1], &maps[2]);
    assert_semilattice_laws(&fugues[0], &fugues[1], &fugues[2]);
    assert_semilattice_laws(&docs[0], &docs[1], &docs[2]);

    // SyncSession equivalence check on DocMap and Fugue.
    let depth = u8::try_from(1 + rng.range_u64(5)).unwrap_or(4);
    let sync_cfg = SyncConfig {
        depth,
        max_chunk_bytes: 1024 + rng.range_usize(4096),
        ..SyncConfig::default()
    };
    let expected_doc = docs[0].merged(&docs[1]);
    let mut d0 = docs[0].clone();
    let mut d1 = docs[1].clone();
    let _ = sync_bidirectional(&mut d0, &mut d1, &sync_cfg).expect("doc sync");
    assert_eq!(d0, expected_doc, "DocMap SyncSession mismatch on peer 0");
    assert_eq!(d1, expected_doc, "DocMap SyncSession mismatch on peer 1");

    let expected_fugue = fugues[0].merged(&fugues[1]);
    let mut f0 = fugues[0].clone();
    let mut f1 = fugues[1].clone();
    let _ = sync_bidirectional(&mut f0, &mut f1, &sync_cfg).expect("fugue sync");
    assert_eq!(f0, expected_fugue, "Fugue SyncSession mismatch on peer 0");
    assert_eq!(f1, expected_fugue, "Fugue SyncSession mismatch on peer 1");

    // Snapshot + DeltaLog compaction equivalence check on DocMap.
    let limits = StorageLimits::default();
    let snap = Snapshot::capture(1, &docs[0]).expect("snap");
    let snap_wire = snap.encode_to_vec().expect("snap enc");
    let snap_dec = Snapshot::decode_with_limits(&snap_wire, &limits).expect("snap dec");
    snap_dec.verify_digest(&snap.digest()).expect("snap digest");

    let mut log = DeltaLog::from_snapshot(&snap);
    let delta_1 = docs[1].delta_since(&docs[0].digest());
    let _ = log.append_delta(&delta_1, &limits).expect("append 1");
    let delta_2 = docs[2].delta_since(&expected_doc.digest());
    let _ = log.append_delta(&delta_2, &limits).expect("append 2");
    let log_wire = log.encode_to_vec().expect("log enc");
    let log_dec = DeltaLog::decode_with_limits(&log_wire, &limits).expect("log dec");
    log_dec.verify_against(log.head()).expect("anchor verify");

    let mut restored: DocMap = snap_dec.restore().expect("restore");
    log_dec.replay_into(&mut restored).expect("replay");
    assert_eq!(
        restored,
        docs[0].merged(&docs[1]).merged(&docs[2]),
        "Snapshot+DeltaLog compaction mismatch"
    );
}

#[allow(clippy::too_many_lines)]
fn build_valid_message(tag_idx: usize, rng: &mut SimRng) -> Vec<u8> {
    let rep = 1 + rng.range_u64(8);
    let val_n = rng.range_u64(100);
    let limits = StorageLimits::default();

    match tag_idx % WIRE_TAG_COUNT {
        0 => {
            let mut ctx = CausalContext::new();
            let _ = ctx.next_dot(rep);
            let _ = ctx.next_dot(rep + 1);
            ctx.encode_to_vec().expect("enc ctx")
        }
        1 => {
            let mut s = AwOrSet::<String>::new();
            let _ = s.insert(rep, format!("item-{val_n}"));
            let _ = s.insert(rep + 1, "common".to_string());
            s.encode_to_vec().expect("enc aw")
        }
        2 => {
            let mut r = MvRegister::<String>::new();
            let _ = r.write(rep, format!("reg-{val_n}"));
            r.encode_to_vec().expect("enc mv")
        }
        3 => {
            let mut m = LwwMap::<String, String>::new();
            let _ = m.put(rep, format!("k-{val_n}"), format!("v-{val_n}"), val_n);
            m.encode_to_vec().expect("enc lww")
        }
        4 => {
            let mut f = Fugue::<char>::new();
            let _ = f.insert(rep, 0, rng.ascii_lower());
            let _ = f.insert(rep, 1, rng.ascii_lower());
            let _ = f.delete(0);
            f.encode_to_vec().expect("enc fugue")
        }
        5 => {
            let mut s = AwOrSet::<String>::new();
            let _ = s.insert(rep, format!("d-{val_n}"));
            s.digest().encode_to_vec().expect("enc cdig")
        }
        6 => {
            let mut f = Fugue::<char>::new();
            let _ = f.insert(rep, 0, 'x');
            let _ = f.delete(0);
            f.digest().encode_to_vec().expect("enc fdig")
        }
        7 => {
            let mut f = Fugue::<char>::new();
            let _ = f.insert(rep, 0, 'y');
            f.stability_report(rep).encode_to_vec().expect("enc srep")
        }
        8 => {
            let targets = [
                WireTag::AwOrSet,
                WireTag::MvRegister,
                WireTag::LwwMap,
                WireTag::Fugue,
                WireTag::DocMap,
            ];
            let target = targets[rng.range_usize(targets.len())];
            let hash = [u8::try_from(val_n & 0xFF).unwrap_or(1); 32];
            let frame = match rng.range_u64(8) {
                0 => SyncFrame::Hello {
                    target,
                    depth: 4,
                    root_hash: hash,
                    max_chunk_bytes: 4096,
                },
                1 => SyncFrame::InSync {
                    target,
                    root_hash: hash,
                },
                2 => SyncFrame::Probe {
                    target,
                    level: 2,
                    entries: vec![(0, hash), (3, [0x22; 32])],
                    max_chunk_bytes: if (val_n & 1) == 0 { Some(4096) } else { None },
                },
                3 => SyncFrame::RequestSlice {
                    target,
                    depth: 4,
                    buckets: vec![0, 5, 11],
                },
                4 => SyncFrame::DigestSlice {
                    target,
                    depth: 4,
                    root_hash: hash,
                    more_batches: false,
                    more_parts: false,
                    part: 0,
                    buckets: vec![2, 7],
                    digest_bytes: vec![1, 2, 3],
                },
                5 => SyncFrame::DeltaChunk {
                    target,
                    seq: 1 + (val_n % 10),
                    complete: (val_n & 1) == 0,
                    delta_bytes: vec![4, 5, 6],
                },
                6 => SyncFrame::Ack {
                    target,
                    seq: 1 + (val_n % 10),
                    root_hash: hash,
                    slice: if (val_n & 1) == 0 {
                        None
                    } else {
                        Some(AckSlice {
                            depth: 4,
                            more_batches: false,
                            more_parts: false,
                            buckets: vec![1],
                            digest_bytes: vec![7, 8],
                        })
                    },
                },
                _ => SyncFrame::PullSlice {
                    target,
                    next_part: val_n % 4,
                    root_hash: hash,
                },
            };
            frame.encode_to_vec().expect("enc syncframe")
        }
        9 => {
            let mut doc = DocMap::new();
            let _ = doc.put_lww(rep, &["meta", "k"], format!("v{val_n}").into_bytes(), val_n);
            let _ = doc.set_insert(rep, &["tags"], "ok");
            let _ = doc.text_insert(rep, &["body"], 0, rng.ascii_lower());
            doc.encode_to_vec().expect("enc docmap")
        }
        10 => {
            let mut doc = DocMap::new();
            let _ = doc.put_lww(rep, &["meta", "k"], b"v".to_vec(), 1);
            let _ = doc.text_insert(rep, &["body"], 0, 'A');
            doc.digest().encode_to_vec().expect("enc docdigest")
        }
        11 => {
            let mut doc = DocMap::new();
            let _ = doc.text_insert(rep, &["body"], 0, 'A');
            let _ = doc.text_delete(&["body"], 0);
            doc.stability_report(rep)
                .encode_to_vec()
                .expect("enc docrep")
        }
        12 => {
            let mut doc = DocMap::new();
            let _ = doc.put_lww(rep, &["snap", "k"], format!("s{val_n}").into_bytes(), val_n);
            let snap = Snapshot::capture(1 + val_n, &doc).expect("snap");
            snap.encode_to_vec().expect("enc snap")
        }
        _ => {
            let mut doc = DocMap::new();
            let d1 = doc
                .put_lww(rep, &["log", "k"], format!("l{val_n}").into_bytes(), val_n)
                .expect("doc put");
            let snap = Snapshot::capture(1, &DocMap::new()).expect("snap0");
            let mut log = DeltaLog::from_snapshot(&snap);
            let _ = log.append_delta(&d1, &limits).expect("append");
            log.encode_to_vec().expect("enc deltalog")
        }
    }
}

fn seed_corpus() -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(0x5EED_C0DE_0200);
    (0..WIRE_TAG_COUNT)
        .map(|idx| build_valid_message(idx, &mut rng))
        .collect()
}

fn probe_decode_and_roundtrip(tag_idx: usize, payload: &[u8]) -> (bool, bool) {
    match tag_idx % WIRE_TAG_COUNT {
        0 => check_roundtrip::<CausalContext>(payload),
        1 => check_roundtrip::<AwOrSet<String>>(payload),
        2 => check_roundtrip::<MvRegister<String>>(payload),
        3 => check_roundtrip::<LwwMap<String, String>>(payload),
        4 => check_roundtrip::<Fugue<char>>(payload),
        5 => check_roundtrip::<CausalDigest>(payload),
        6 => check_roundtrip::<FugueDigest>(payload),
        7 => check_roundtrip::<StabilityReport>(payload),
        8 => check_roundtrip::<SyncFrame>(payload),
        9 => check_roundtrip::<DocMap>(payload),
        10 => check_roundtrip::<DocDigest>(payload),
        11 => check_roundtrip::<DocStabilityReport>(payload),
        12 => check_roundtrip::<Snapshot>(payload),
        _ => check_roundtrip::<DeltaLog>(payload),
    }
}

fn check_roundtrip<T: WireDecode + PartialEq>(payload: &[u8]) -> (bool, bool) {
    if let Ok(val) = T::decode_from_slice(payload) {
        let reencoded = val
            .encode_to_vec()
            .expect("valid decoded value must re-encode");
        let redecoded =
            T::decode_from_slice(&reencoded).expect("re-encoded value must re-decode cleanly");
        (true, reencoded.as_slice() == payload && redecoded == val)
    } else {
        (false, false)
    }
}

/// Executes randomized 5-CRDT semilattice, `SyncSession`, and storage property
/// trials plus non-vacuous 14-tag adversarial wire parser fuzzing.
#[allow(clippy::too_many_lines)]
pub fn run_lattice_fuzz(cfg: &FuzzConfig) -> FuzzReport {
    let mut rng = SimRng::new(cfg.seed);

    for _ in 0..cfg.semilattice_trials {
        run_single_semilattice_trial(&mut rng);
    }

    let corpus = seed_corpus();
    let tags = [
        WireTag::CausalContext as u8,
        WireTag::AwOrSet as u8,
        WireTag::MvRegister as u8,
        WireTag::LwwMap as u8,
        WireTag::Fugue as u8,
        WireTag::CausalDigest as u8,
        WireTag::FugueDigest as u8,
        WireTag::StabilityReport as u8,
        WireTag::SyncFrame as u8,
        WireTag::DocMap as u8,
        WireTag::DocDigest as u8,
        WireTag::DocStabilityReport as u8,
        WireTag::Snapshot as u8,
        WireTag::DeltaLog as u8,
    ];

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    let mut verified = 0usize;
    let mut tag_accepted = [0usize; WIRE_TAG_COUNT];
    let mut tag_rejected = [0usize; WIRE_TAG_COUNT];

    for case in 0..cfg.wire_fuzz_cases {
        let tag_idx = case % WIRE_TAG_COUNT;
        let round = case / WIRE_TAG_COUNT;
        let payload: Vec<u8> = if round % 20 == 0 {
            // Semantically varied valid message: guarantees non-vacuous valid
            // roundtrip coverage on every single one of the 14 wire tags.
            build_valid_message(tag_idx, &mut rng)
        } else {
            match (round + tag_idx) % 5 {
                0 => {
                    // Bit-flip mutation on a real encoded corpus message
                    let mut buf = corpus[tag_idx].clone();
                    let flips = 1 + rng.range_usize(3);
                    for _ in 0..flips {
                        if !buf.is_empty() {
                            let pos = rng.range_usize(buf.len());
                            let shift = u8::try_from(rng.range_u64(8)).unwrap_or(0);
                            buf[pos] ^= 1u8 << shift;
                        }
                    }
                    buf
                }
                1 => {
                    // Strict prefix truncation or trailing byte injection
                    let mut buf = corpus[tag_idx].clone();
                    if rng.chance_pct(70) && !buf.is_empty() {
                        let cut = rng.range_usize(buf.len());
                        buf.truncate(cut);
                    } else {
                        buf.push(u8::try_from(rng.range_u64(256)).unwrap_or(0));
                    }
                    buf
                }
                2 => {
                    // Valid header + adversarial random bytes (tests parser body & OOM guards)
                    let body_len = rng.range_usize(64);
                    let mut buf = Vec::with_capacity(6 + body_len);
                    buf.extend_from_slice(&WIRE_MAGIC);
                    buf.push(WIRE_VERSION);
                    buf.push(tags[tag_idx]);
                    for _ in 0..body_len {
                        buf.push(u8::try_from(rng.range_u64(256)).unwrap_or(0));
                    }
                    buf
                }
                3 => {
                    // Huge LEB128 collection lengths & non-canonical overlong varints
                    let mut buf = Vec::with_capacity(20);
                    buf.extend_from_slice(&WIRE_MAGIC);
                    buf.push(WIRE_VERSION);
                    buf.push(tags[tag_idx]);
                    if rng.chance_pct(50) {
                        buf.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x01, 0x02]);
                    } else {
                        buf.extend_from_slice(&[0x80, 0x00, 0x81, 0x80, 0x00]);
                    }
                    buf
                }
                _ => {
                    // Completely random byte stream
                    let len = rng.range_usize(64);
                    let mut buf = Vec::with_capacity(len);
                    for _ in 0..len {
                        buf.push(u8::try_from(rng.range_u64(256)).unwrap_or(0));
                    }
                    buf
                }
            }
        };

        let (ok, rt_ok) = probe_decode_and_roundtrip(tag_idx, &payload);
        if ok {
            accepted += 1;
            tag_accepted[tag_idx] += 1;
            if rt_ok {
                verified += 1;
            }
        } else {
            rejected += 1;
            tag_rejected[tag_idx] += 1;
        }
    }

    FuzzReport {
        semilattice_trials: cfg.semilattice_trials,
        wire_fuzz_cases: cfg.wire_fuzz_cases,
        wire_rejected_errors: rejected,
        wire_accepted_valid: accepted,
        wire_roundtrip_verified: verified,
        tag_accepted,
        tag_rejected,
    }
}
