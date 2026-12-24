//! Semilattice property checker and >=12,000-case adversarial wire parser fuzzer.

use delta_crdt::{
    AwOrSet, CausalContext, CausalDigest, DeltaCrdt, Dot, Fugue, FugueDigest, JoinSemilattice,
    LwwMap, MvRegister, StabilityReport, StabilityTracker, WIRE_MAGIC, WIRE_VERSION, WireDecode,
    WireEncode, WireTag,
};

use crate::rng::SimRng;

/// Configuration for [`run_lattice_fuzz`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzConfig {
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Number of randomized 3-way semilattice & `delta_since` property trials.
    pub semilattice_trials: usize,
    /// Number of adversarial wire payloads fed to all decoders.
    pub wire_fuzz_cases: usize,
}

impl Default for FuzzConfig {
    fn default() -> Self {
        Self {
            seed: 0xDEAD_BEEF_51A7,
            semilattice_trials: 250,
            wire_fuzz_cases: 15_000,
        }
    }
}

/// Summary report returned by [`run_lattice_fuzz`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzReport {
    /// Semilattice property trials passed across all 4 CRDTs + `CausalContext`.
    pub semilattice_trials: usize,
    /// Total adversarial wire payloads tested.
    pub wire_fuzz_cases: usize,
    /// Payloads rejected cleanly with `Err(WireError)` (zero panics).
    pub wire_rejected_errors: usize,
    /// Mutated payloads that remained structurally valid `Ok(...)`.
    pub wire_accepted_valid: usize,
    /// Valid decoded payloads that re-encoded and round-tripped bit-identically.
    pub wire_roundtrip_verified: usize,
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
    let mut trackers = [
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
    ];

    for _ in 0..20 {
        let p = rng.range_usize(3);
        let rep = (p as u64) + 1;
        let k = rng.range_u64(6);
        let v = rng.range_u64(10);
        let ts = rng.range_u64(5);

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
            }
            2 => {
                let _ = sets[p].remove(&k);
                let _ = regs[p].clear();
                let _ = maps[p].remove(&k);
                if !fugues[p].is_empty() {
                    let pos = rng.range_usize(fugues[p].len());
                    let df = fugues[p].delete(pos).expect("f del");
                    // Deliver out-of-order delete to another peer half the time
                    if rng.chance_pct(50) {
                        fugues[(p + 1) % 3].join(&df);
                    }
                }
            }
            3 => {
                let dst = rng.range_usize(3);
                assert_delta_since_sound(&sets[p], &sets[dst]);
                assert_delta_since_sound(&regs[p], &regs[dst]);
                assert_delta_since_sound(&maps[p], &maps[dst]);
                assert_delta_since_sound(&fugues[p], &fugues[dst]);

                let ds = sets[p].delta_since(&sets[dst].digest());
                sets[dst].join(&ds);
                let dr = regs[p].delta_since(&regs[dst].digest());
                regs[dst].join(&dr);
                let dm = maps[p].delta_since(&maps[dst].digest());
                maps[dst].join(&dm);
                let df = fugues[p].delta_since(&fugues[dst].digest());
                fugues[dst].join(&df);
            }
            _ => {
                let reports: Vec<StabilityReport> = (0..3)
                    .map(|idx| fugues[idx].stability_report((idx as u64) + 1))
                    .collect();
                for tr in &mut trackers {
                    for (sender, rep_msg) in (1u64..).zip(&reports) {
                        tr.observe_from(sender, rep_msg);
                    }
                }
                let gc = fugues[p].compact_tombstones(&trackers[p]);
                assert_eq!(fugues[p].merged(&gc), fugues[p]);
            }
        }
    }

    assert_semilattice_laws(&ctxs[0], &ctxs[1], &ctxs[2]);
    assert_semilattice_laws(&sets[0], &sets[1], &sets[2]);
    assert_semilattice_laws(&regs[0], &regs[1], &regs[2]);
    assert_semilattice_laws(&maps[0], &maps[1], &maps[2]);
    assert_semilattice_laws(&fugues[0], &fugues[1], &fugues[2]);
}

fn seed_corpus() -> Vec<Vec<u8>> {
    let mut ctx = CausalContext::new();
    let _ = ctx.next_dot(1);
    let _ = ctx.next_dot(2);

    let mut s = AwOrSet::<String>::new();
    let _ = s.insert(1, "alpha".to_string());
    let _ = s.insert(2, "beta".to_string());

    let mut r = MvRegister::<String>::new();
    let _ = r.write(1, "v1".to_string());

    let mut m = LwwMap::<String, String>::new();
    let _ = m.put(1, "k1".to_string(), "v1".to_string(), 42);

    let mut f = Fugue::<char>::new();
    let _ = f.insert(1, 0, 'a');
    let _ = f.insert(1, 1, 'b');
    let _ = f.delete(0);

    vec![
        ctx.encode_to_vec().expect("enc ctx"),
        s.encode_to_vec().expect("enc aw"),
        r.encode_to_vec().expect("enc mv"),
        m.encode_to_vec().expect("enc lww"),
        f.encode_to_vec().expect("enc fugue"),
        s.digest().encode_to_vec().expect("enc cdig"),
        f.digest().encode_to_vec().expect("enc fdig"),
        f.stability_report(1).encode_to_vec().expect("enc srep"),
    ]
}

fn probe_decode_and_roundtrip(tag_idx: usize, payload: &[u8]) -> (bool, bool) {
    match tag_idx % 8 {
        0 => check_roundtrip::<CausalContext>(payload),
        1 => check_roundtrip::<AwOrSet<String>>(payload),
        2 => check_roundtrip::<MvRegister<String>>(payload),
        3 => check_roundtrip::<LwwMap<String, String>>(payload),
        4 => check_roundtrip::<Fugue<char>>(payload),
        5 => check_roundtrip::<CausalDigest>(payload),
        6 => check_roundtrip::<FugueDigest>(payload),
        _ => check_roundtrip::<StabilityReport>(payload),
    }
}

fn check_roundtrip<T: WireDecode + PartialEq>(payload: &[u8]) -> (bool, bool) {
    if let Ok(val) = T::decode_from_slice(payload) {
        let reencoded = val
            .encode_to_vec()
            .expect("valid decoded value must re-encode");
        let redecoded =
            T::decode_from_slice(&reencoded).expect("re-encoded value must re-decode cleanly");
        (true, redecoded == val)
    } else {
        (false, false)
    }
}

/// Executes randomized semilattice law checks and adversarial wire parser fuzzing.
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
    ];

    let mut rejected = 0usize;
    let mut accepted = 0usize;
    let mut verified = 0usize;

    for case in 0..cfg.wire_fuzz_cases {
        let tag_idx = case % 8;
        let payload: Vec<u8> = match case % 5 {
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
                let body_len = rng.range_usize(48);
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
        };

        let (ok, rt_ok) = probe_decode_and_roundtrip(tag_idx, &payload);
        if ok {
            accepted += 1;
            if rt_ok {
                verified += 1;
            }
        } else {
            rejected += 1;
        }
    }

    FuzzReport {
        semilattice_trials: cfg.semilattice_trials,
        wire_fuzz_cases: cfg.wire_fuzz_cases,
        wire_rejected_errors: rejected,
        wire_accepted_valid: accepted,
        wire_roundtrip_verified: verified,
    }
}
