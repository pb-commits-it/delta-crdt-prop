//! Integration tests for `AwOrSet`, `MvRegister`, and `LwwMap`.

use delta_crdt::{
    AwOrSet, CausalContext, DeltaCrdt, JoinSemilattice, LwwMap, MvRegister, WireDecode, WireEncode,
    WireError, WireTag, WireWriter,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn check_semilattice_laws<T: JoinSemilattice + core::fmt::Debug>(a: &T, b: &T, c: &T) {
    // Commutativity
    assert_eq!(a.merged(b), b.merged(a), "commutativity failed");
    // Associativity
    assert_eq!(
        a.merged(b).merged(c),
        a.merged(&b.merged(c)),
        "associativity failed"
    );
    // Idempotence
    assert_eq!(a.merged(a), *a, "idempotence failed");
    // Bottom identity
    assert_eq!(a.merged(&T::bottom()), *a, "bottom identity failed");
    assert_eq!(T::bottom().merged(a), *a, "left bottom identity failed");
}

#[test]
fn aworset_add_wins_dot_compaction_and_delta_since_deletion_soundness() {
    let mut a = AwOrSet::<String>::new();
    let mut b = AwOrSet::<String>::new();

    // Concurrent add + remove of same element: Add wins
    let d_init = a.insert(1, "alpha".to_string()).expect("insert");
    b.join(&d_init);
    assert!(b.contains(&"alpha".to_string()));

    let d_remove = a.remove(&"alpha".to_string());
    let d_readd = b.insert(2, "alpha".to_string()).expect("readd");

    a.join(&d_readd);
    b.join(&d_remove);
    assert_eq!(a, b);
    assert!(a.contains(&"alpha".to_string()));

    // Repeated re-inserts by same replica compact old dots (no multi-dot leak)
    for _ in 0..50 {
        let d = a.insert(1, "alpha".to_string()).expect("re-insert");
        b.join(&d);
    }
    assert_eq!(a, b);
    assert_eq!(a.live_dot_count(), 1);

    // H1 counterexample: deletion of a dot already observed by peer B
    let mut p1 = AwOrSet::<String>::new();
    let mut p2 = AwOrSet::<String>::new();
    let d1 = p1.insert(1, "x".to_string()).expect("insert x");
    p2.join(&d1);
    let _ = p1.remove(&"x".to_string()); // p1 drops d1; p2 still has d1 live in ctx={d1}

    // delta_since using CausalDigest MUST propagate the deletion!
    let delta = p1.delta_since(&p2.digest());
    assert_eq!(p1.merged(&delta), p1, "delta must be <= p1");
    let mut p2_via_digest = p2.clone();
    p2_via_digest.join(&delta);
    assert_eq!(p2_via_digest, p2.merged(&p1));
    assert!(!p2_via_digest.contains(&"x".to_string()));

    // Already-synced peers must emit bottom delta
    let synced_delta = p1.delta_since(&p2_via_digest.digest());
    assert!(synced_delta.is_bottom());

    // Convenience delta_since_context must also propagate deletion cleanly
    let delta_ctx = p1.delta_since_context(p2.context());
    assert_eq!(p1.merged(&delta_ctx), p1);
    let mut p2_via_ctx = p2.clone();
    p2_via_ctx.join(&delta_ctx);
    assert_eq!(p2_via_ctx, p2.merged(&p1));
    assert!(!p2_via_ctx.contains(&"x".to_string()));
}

#[test]
fn mvregister_concurrent_siblings_causal_overwrite_and_delta_since() {
    let mut r1 = MvRegister::<String>::new();
    let mut r2 = MvRegister::<String>::new();

    let d1 = r1.write(1, "v1".to_string()).expect("w1");
    let d2 = r2.write(2, "v2".to_string()).expect("w2");
    r1.join(&d2);
    r2.join(&d1);
    assert_eq!(r1, r2);
    let vals: Vec<&str> = r1.values().map(String::as_str).collect();
    assert_eq!(vals, vec!["v1", "v2"]);

    // Causal overwrite collapses concurrent siblings into a single value
    let d3 = r1.write(1, "resolved".to_string()).expect("w3");
    assert_eq!(r1.len(), 1);

    // Sync via delta_since (r2 already saw d1 and d2, r1 retired both)
    let delta = r1.delta_since(&r2.digest());
    assert_eq!(r1.merged(&delta), r1);
    r2.join(&delta);
    assert_eq!(r1, r2);
    assert_eq!(
        r2.values().map(String::as_str).collect::<Vec<_>>(),
        vec!["resolved"]
    );
    assert_eq!(d3.len(), 1);

    // Clear deletion of already-observed dot via delta_since
    let _ = r1.clear();
    let del_clear = r1.delta_since(&r2.digest());
    assert_eq!(r1.merged(&del_clear), r1);
    r2.join(&del_clear);
    assert_eq!(r1, r2);
    assert!(r2.is_empty());
    assert_eq!(r2.tombstone_count(), 0);
}

#[test]
fn lwwmap_concurrent_tiebreak_observed_remove_associativity_and_delta_since() {
    let mut m1 = LwwMap::<String, String>::new();
    let mut m2 = LwwMap::<String, String>::new();
    let mut m3 = LwwMap::<String, String>::new();

    // Concurrent writes with different timestamps -> higher timestamp wins
    let d1 = m1
        .put(1, "k".to_string(), "early".to_string(), 100)
        .expect("put1");
    let d2 = m2
        .put(2, "k".to_string(), "late".to_string(), 200)
        .expect("put2");

    // Replica 3 observes ONLY d2 and deletes "k" concurrently with d1!
    // Dropping losing dots eagerly would violate associativity here.
    m3.join(&d2);
    let d3_del = m3.remove(&"k".to_string());

    // Verify 3-way associativity: (d1 ⊔ d2) ⊔ d3_del == d1 ⊔ (d2 ⊔ d3_del)
    check_semilattice_laws(&d1, &d2, &d3_del);
    let merged = d1.merged(&d2).merged(&d3_del);
    // d2 was causally removed by d3_del, while concurrent d1 survived!
    assert_eq!(
        merged.get(&"k".to_string()).map(String::as_str),
        Some("early")
    );

    // Equal timestamp concurrent writes tie-break deterministically by higher replica id
    let mut t1 = LwwMap::<String, String>::new();
    let mut t2 = LwwMap::<String, String>::new();
    let dt1 = t1
        .put(1, "tie".to_string(), "from-1".to_string(), 500)
        .expect("t1");
    let dt2 = t2
        .put(9, "tie".to_string(), "from-9".to_string(), 500)
        .expect("t2");
    t1.join(&dt2);
    t2.join(&dt1);
    assert_eq!(t1, t2);
    assert_eq!(
        t1.get(&"tie".to_string()).map(String::as_str),
        Some("from-9")
    );

    // Causal-overwrite: subsequent put with lower local clock still supersedes observed dots
    let _ = t1
        .put(1, "tie".to_string(), "causal-next".to_string(), 10)
        .expect("causal put");
    let delta = t1.delta_since(&t2.digest());
    assert_eq!(t1.merged(&delta), t1);
    t2.join(&delta);
    assert_eq!(t1, t2);
    assert_eq!(
        t2.get(&"tie".to_string()).map(String::as_str),
        Some("causal-next")
    );
    assert_eq!(t2.concurrent_values(&"tie".to_string()).len(), 1);
}

#[test]
fn randomized_semilattice_laws_and_delta_since_equivalence() {
    let mut rng = Rng::new(0x51A7_E001);
    let keys = ["a", "b", "c", "d", "e"];
    let vals = ["x", "y", "z", "w"];

    for _ in 0..80 {
        let mut sets = [
            AwOrSet::<String>::new(),
            AwOrSet::<String>::new(),
            AwOrSet::<String>::new(),
        ];
        let mut regs = [
            MvRegister::<String>::new(),
            MvRegister::<String>::new(),
            MvRegister::<String>::new(),
        ];
        let mut maps = [
            LwwMap::<String, String>::new(),
            LwwMap::<String, String>::new(),
            LwwMap::<String, String>::new(),
        ];

        for _ in 0..25 {
            let peer = usize::try_from(rng.next_u64() % 3).unwrap();
            let rep = (peer as u64) + 1;
            let key = keys[usize::try_from(rng.next_u64() % 5).unwrap()].to_string();
            let val = vals[usize::try_from(rng.next_u64() % 4).unwrap()].to_string();
            let ts = rng.next_u64() % 10;

            match rng.next_u64() % 4 {
                0 => {
                    let delta = sets[peer].insert(rep, key.clone()).expect("s insert");
                    assert_eq!(sets[peer].merged(&delta), sets[peer]);
                    let delta = regs[peer].write(rep, val.clone()).expect("r write");
                    assert_eq!(regs[peer].merged(&delta), regs[peer]);
                    let delta = maps[peer].put(rep, key, val, ts).expect("m put");
                    assert_eq!(maps[peer].merged(&delta), maps[peer]);
                }
                1 => {
                    let delta = sets[peer].remove(&key);
                    assert_eq!(sets[peer].merged(&delta), sets[peer]);
                    let delta = regs[peer].clear();
                    assert_eq!(regs[peer].merged(&delta), regs[peer]);
                    let delta = maps[peer].remove(&key);
                    assert_eq!(maps[peer].merged(&delta), maps[peer]);
                }
                _ => {
                    let dst = usize::try_from(rng.next_u64() % 3).unwrap();
                    let ds = sets[peer].delta_since(&sets[dst].digest());
                    assert_eq!(sets[peer].merged(&ds), sets[peer]);
                    let expected_s = sets[dst].merged(&sets[peer]);
                    sets[dst].join(&ds);
                    assert_eq!(sets[dst], expected_s);

                    let dr = regs[peer].delta_since(&regs[dst].digest());
                    assert_eq!(regs[peer].merged(&dr), regs[peer]);
                    let expected_r = regs[dst].merged(&regs[peer]);
                    regs[dst].join(&dr);
                    assert_eq!(regs[dst], expected_r);

                    let dm = maps[peer].delta_since(&maps[dst].digest());
                    assert_eq!(maps[peer].merged(&dm), maps[peer]);
                    let expected_m = maps[dst].merged(&maps[peer]);
                    maps[dst].join(&dm);
                    assert_eq!(maps[dst], expected_m);
                }
            }
        }

        check_semilattice_laws(&sets[0], &sets[1], &sets[2]);
        check_semilattice_laws(&regs[0], &regs[1], &regs[2]);
        check_semilattice_laws(&maps[0], &maps[1], &maps[2]);

        // Canonical wire roundtrip
        for idx in 0..3 {
            let bs = sets[idx].encode_to_vec().expect("enc s");
            assert_eq!(
                AwOrSet::<String>::decode_from_slice(&bs).unwrap(),
                sets[idx]
            );
            let br = regs[idx].encode_to_vec().expect("enc r");
            assert_eq!(
                MvRegister::<String>::decode_from_slice(&br).unwrap(),
                regs[idx]
            );
            let bm = maps[idx].encode_to_vec().expect("enc m");
            assert_eq!(
                LwwMap::<String, String>::decode_from_slice(&bm).unwrap(),
                maps[idx]
            );
        }
    }
}

#[test]
fn dot_store_wire_rejects_broken_causal_invariants() {
    let mut ctx = CausalContext::new();
    let d1 = ctx.next_dot(1).expect("d1");
    let d2 = ctx.next_dot(1).expect("d2");
    let d_missing = delta_crdt::Dot::new(2, 9).unwrap();

    // 1. AwOrSet with live dot NOT in ctx -> InvalidData
    let mut w = WireWriter::new();
    w.write_header(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(1).unwrap();
    w.write_str("bad").unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d_missing).unwrap();
    assert_eq!(
        AwOrSet::<String>::decode_from_slice(&w.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 2. AwOrSet with empty inner dot set -> InvalidData
    let mut w = WireWriter::new();
    w.write_header(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(1).unwrap();
    w.write_str("empty").unwrap();
    w.write_usize(0).unwrap();
    assert_eq!(
        AwOrSet::<String>::decode_from_slice(&w.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 3. AwOrSet with duplicate live dot across two elements -> InvalidData
    let mut w = WireWriter::new();
    w.write_header(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(2).unwrap();
    w.write_str("a").unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d1).unwrap();
    w.write_str("b").unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d1).unwrap();
    assert_eq!(
        AwOrSet::<String>::decode_from_slice(&w.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 4. MvRegister with live dot NOT in ctx -> InvalidData
    let mut w = WireWriter::new();
    w.write_header(WireTag::MvRegister).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d_missing).unwrap();
    w.write_str("oops").unwrap();
    assert_eq!(
        MvRegister::<String>::decode_from_slice(&w.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 5. LwwMap with duplicate live dot across two keys -> InvalidData
    let mut w = WireWriter::new();
    w.write_header(WireTag::LwwMap).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(2).unwrap();
    w.write_str("k1").unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d2).unwrap();
    w.write_u64(10).unwrap();
    w.write_str("v1").unwrap();
    w.write_str("k2").unwrap();
    w.write_usize(1).unwrap();
    w.write_dot(d2).unwrap();
    w.write_u64(20).unwrap();
    w.write_str("v2").unwrap();
    assert_eq!(
        LwwMap::<String, String>::decode_from_slice(&w.into_bytes()),
        Err(WireError::InvalidData)
    );
}

#[test]
fn same_dot_adversarial_collision_remains_semilattice() {
    // Two distinct replicas fraudulently forge the same Dot (1, 1) with different values
    let mut a_reg = MvRegister::<String>::new();
    let mut b_reg = MvRegister::<String>::new();
    let mut c_reg = MvRegister::<String>::new();
    let _ = a_reg.write(1, "alpha".to_string()).unwrap();
    let _ = b_reg.write(1, "zeta".to_string()).unwrap();
    let _ = c_reg.write(1, "mid".to_string()).unwrap();
    check_semilattice_laws(&a_reg, &b_reg, &c_reg);

    let mut a_set = AwOrSet::<String>::new();
    let mut b_set = AwOrSet::<String>::new();
    let mut c_set = AwOrSet::<String>::new();
    let _ = a_set.insert(1, "e1".to_string()).unwrap();
    let _ = b_set.insert(1, "e2".to_string()).unwrap();
    let _ = c_set.insert(1, "e3".to_string()).unwrap();
    check_semilattice_laws(&a_set, &b_set, &c_set);

    let mut a_map = LwwMap::<String, String>::new();
    let mut b_map = LwwMap::<String, String>::new();
    let mut c_map = LwwMap::<String, String>::new();
    let _ = a_map.put(1, "k".to_string(), "v1".to_string(), 1).unwrap();
    let _ = b_map.put(1, "k".to_string(), "v2".to_string(), 2).unwrap();
    let _ = c_map.put(1, "k".to_string(), "v3".to_string(), 3).unwrap();
    check_semilattice_laws(&a_map, &b_map, &c_map);
}

#[test]
fn fifty_thousand_churn_keeps_zero_tombstones_and_constant_intervals() {
    let mut set = AwOrSet::<u64>::new();
    let mut map = LwwMap::<u64, u64>::new();

    for i in 0..50_000u64 {
        let replica = (i % 4) + 1;
        let key = i % 64;
        if i % 2 == 0 {
            let _ = set.insert(replica, key).unwrap();
            let _ = map.put(replica, key, i, i).unwrap();
        } else {
            let _ = set.remove(&key);
            let _ = map.remove(&key);
        }
    }

    assert_eq!(set.tombstone_count(), 0);
    assert_eq!(map.tombstone_count(), 0);
    assert!(
        set.context().interval_count() <= 4,
        "expected <= 4 intervals, got {}",
        set.context().interval_count()
    );
    assert!(
        map.context().interval_count() <= 4,
        "expected <= 4 intervals, got {}",
        map.context().interval_count()
    );
}
