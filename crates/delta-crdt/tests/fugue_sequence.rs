//! Integration tests for `Fugue` (`FugueMax`) sequence CRDT and 2-round tombstone GC.

use delta_crdt::{
    CausalContext, DeltaCrdt, Dot, Fugue, FugueError, JoinSemilattice, Side, StabilityReport,
    StabilityTracker, WireDecode, WireEncode, WireError, WireTag, WireWriter,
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

fn check_semilattice_laws(a: &Fugue<char>, b: &Fugue<char>, c: &Fugue<char>) {
    assert_eq!(a.merged(b), b.merged(a), "commutativity failed");
    assert_eq!(
        a.merged(b).merged(c),
        a.merged(&b.merged(c)),
        "associativity failed"
    );
    assert_eq!(a.merged(a), *a, "idempotence failed");
    assert_eq!(a.merged(&Fugue::bottom()), *a, "bottom identity failed");
}

fn sync_reports(peers: &[Fugue<char>], trackers: &mut [StabilityTracker]) {
    let reports: Vec<StabilityReport> = peers
        .iter()
        .enumerate()
        .map(|(idx, f)| f.stability_report((idx as u64) + 1))
        .collect();
    for tracker in trackers.iter_mut() {
        for (sender, rep) in (1u64..).zip(&reports) {
            tracker.observe_from(sender, rep);
        }
    }
}

#[test]
fn fugue_forward_and_backward_typing_zero_interleaving() {
    // 1. Concurrent forward typing at index 0
    let mut p1 = Fugue::<char>::new();
    let mut p2 = Fugue::<char>::new();
    let mut d1 = Fugue::<char>::bottom();
    for (idx, ch) in "hello".chars().enumerate() {
        d1.join(&p1.insert(1, idx, ch).unwrap());
    }
    let mut d2 = Fugue::<char>::bottom();
    for (idx, ch) in "world".chars().enumerate() {
        d2.join(&p2.insert(2, idx, ch).unwrap());
    }
    p1.join(&d2);
    p2.join(&d1);
    assert_eq!(p1, p2);
    let forward = p1.to_text();
    assert!(
        forward == "helloworld" || forward == "worldhello",
        "forward typing interleaved: {forward}"
    );

    // 2. Concurrent BACKWARD typing at index 0 (classic RGA failure case)
    let mut b1 = Fugue::<char>::new();
    let mut b2 = Fugue::<char>::new();
    let mut bd1 = Fugue::<char>::bottom();
    for ch in "hello".chars().rev() {
        bd1.join(&b1.insert(1, 0, ch).unwrap());
    }
    let mut bd2 = Fugue::<char>::bottom();
    for ch in "world".chars().rev() {
        bd2.join(&b2.insert(2, 0, ch).unwrap());
    }
    assert_eq!(b1.to_text(), "hello");
    assert_eq!(b2.to_text(), "world");
    b1.join(&bd2);
    b2.join(&bd1);
    assert_eq!(b1, b2);
    let backward = b1.to_text();
    assert!(
        backward == "helloworld" || backward == "worldhello",
        "backward typing interleaved: {backward}"
    );

    // 3. Concurrent forward vs backward typing at the same interior cursor
    let mut m1 = Fugue::<char>::new();
    let da = m1.insert(1, 0, '[').unwrap();
    let db = m1.insert(1, 1, ']').unwrap();
    let mut m2 = m1.clone();
    assert_eq!(m2.to_text(), "[]");
    let _ = (da, db);

    let mut md1 = Fugue::<char>::bottom();
    for (offset, ch) in "AAA".chars().enumerate() {
        md1.join(&m1.insert(1, 1 + offset, ch).unwrap());
    }
    let mut md2 = Fugue::<char>::bottom();
    for ch in "BBB".chars().rev() {
        md2.join(&m2.insert(2, 1, ch).unwrap());
    }
    m1.join(&md2);
    m2.join(&md1);
    assert_eq!(m1, m2);
    let mixed = m1.to_text();
    assert!(
        mixed == "[AAABBB]" || mixed == "[BBBAAA]",
        "mixed forward/backward interleaved: {mixed}"
    );
}

#[test]
fn fuguemax_reverse_right_origin_ordering() {
    // Peer 1 creates 'a' (ROOT/Right), Peer 2 concurrently creates 'b' (ROOT/Right)
    // and then types 'c' before 'b' (Left of 'b'), giving merged order "acb".
    let mut p1 = Fugue::<char>::new();
    let mut p2 = Fugue::<char>::new();
    let da = p1.insert(1, 0, 'a').unwrap();
    let db = p2.insert(2, 0, 'b').unwrap();
    let dc = p2.insert(2, 0, 'c').unwrap();

    // Peer 1 receives 'b' (not 'c') -> sees "ab", inserts 'x' between 'a' and 'b' (ro = b)
    p1.join(&db);
    assert_eq!(p1.to_text(), "ab");
    let dx = p1.insert(1, 1, 'x').unwrap();

    // Peer 3 receives 'a', 'b', 'c' -> sees "acb", inserts 'y' between 'a' and 'c' (ro = c)
    let mut p3 = Fugue::<char>::new();
    p3.join(&da);
    p3.join(&db);
    p3.join(&dc);
    assert_eq!(p3.to_text(), "acb");
    let dy = p3.insert(3, 1, 'y').unwrap();

    // Merge all: FugueMax orders right children of 'a' by DESCENDING right_origin,
    // so 'x' (ro = b) comes BEFORE 'y' (ro = c), keeping 'y' immediately adjacent to 'c'!
    p1.join(&dc);
    p1.join(&dy);
    p3.join(&dx);
    assert_eq!(p1, p3);
    assert_eq!(p1.to_text(), "axycb");
}

#[test]
fn fugue_out_of_order_orphans_and_delete_before_insert() {
    let mut p1 = Fugue::<char>::new();
    let d_a = p1.insert(1, 0, 'a').unwrap();
    let d_b = p1.insert(1, 1, 'b').unwrap();
    let d_c = p1.insert(1, 2, 'c').unwrap();
    let d_del_b = p1.delete(1).unwrap();
    assert_eq!(p1.to_text(), "ac");

    // Peer 2 receives delete(b) and insert(c) BEFORE insert(b) and insert(a)!
    let mut p2 = Fugue::<char>::new();
    p2.join(&d_del_b);
    p2.join(&d_c);
    assert_eq!(p2.to_text(), "");
    // Crucial H2 invariant: delete(b) must NOT have put 'b' into p2.ctx,
    // and the catch-up delta MUST wire-roundtrip cleanly even though 'b' is
    // already in p2.deleted!
    let delta_for_p2 = p1.delta_since(&p2.digest());
    assert_eq!(p1.merged(&delta_for_p2), p1);
    let delta_wire = delta_for_p2.encode_to_vec().unwrap();
    let delta_decoded = Fugue::<char>::decode_from_slice(&delta_wire).unwrap();
    assert_eq!(delta_decoded, delta_for_p2);
    p2.join(&delta_decoded);
    assert_eq!(p2, p1);
    assert_eq!(p2.to_text(), "ac");

    // Out-of-order missing right_origin must buffer cleanly without sorting panics
    let mut q1 = Fugue::<char>::new();
    let mut q2 = Fugue::<char>::new();
    let qa = q1.insert(1, 0, 'a').unwrap();
    let qb = q2.insert(2, 0, 'b').unwrap();
    q1.join(&qb);
    let qx = q1.insert(1, 1, 'x').unwrap(); // parent=a, side=Right, ro=Some(b)

    let mut q3 = Fugue::<char>::new();
    q3.join(&qa);
    q3.join(&qx); // 'b' (qx's right_origin) has NOT arrived yet!
    assert_eq!(q3.to_text(), "a");
    q3.join(&qb); // Now 'b' arrives -> 'x' becomes causally ready!
    assert_eq!(q3.to_text(), "axb");
    let _ = (d_a, d_b);
}

#[test]
fn fugue_adversarial_post_join_cycles_do_not_panic() {
    let d_a = Dot::new(1, 1).unwrap();
    let d_b = Dot::new(2, 1).unwrap();

    // Craft delta 1: A has parent=None, side=Right, ro=Some(B) (valid individually!)
    let mut w1 = WireWriter::new();
    w1.write_header(WireTag::Fugue).unwrap();
    CausalContext::from_dot(d_a).encode_body(&mut w1).unwrap(); // ctx
    CausalContext::new().encode_body(&mut w1).unwrap(); // deleted
    CausalContext::new().encode_body(&mut w1).unwrap(); // pruned
    CausalContext::new().encode_body(&mut w1).unwrap(); // cleared_ro
    w1.write_usize(1).unwrap();
    w1.write_dot(d_a).unwrap();
    w1.write_u8(0).unwrap(); // parent = None
    w1.write_u8(Side::Right as u8).unwrap();
    w1.write_u8(1).unwrap(); // ro = Some(B)
    w1.write_dot(d_b).unwrap();
    w1.write_u8(1).unwrap(); // live value
    w1.write_char('A').unwrap();
    let delta1 = Fugue::<char>::decode_from_slice(&w1.into_bytes()).unwrap();

    // Craft delta 2: B has parent=None, side=Right, ro=Some(A) (valid individually!)
    let mut w2 = WireWriter::new();
    w2.write_header(WireTag::Fugue).unwrap();
    CausalContext::from_dot(d_b).encode_body(&mut w2).unwrap();
    CausalContext::new().encode_body(&mut w2).unwrap();
    CausalContext::new().encode_body(&mut w2).unwrap();
    CausalContext::new().encode_body(&mut w2).unwrap();
    w2.write_usize(1).unwrap();
    w2.write_dot(d_b).unwrap();
    w2.write_u8(0).unwrap();
    w2.write_u8(Side::Right as u8).unwrap();
    w2.write_u8(1).unwrap();
    w2.write_dot(d_a).unwrap();
    w2.write_u8(1).unwrap();
    w2.write_char('B').unwrap();
    let delta2 = Fugue::<char>::decode_from_slice(&w2.into_bytes()).unwrap();

    // Joining creates a mutual right_origin cycle; Kahn combined-DAG must exclude
    // the cycle cleanly without panicking while keeping legitimate nodes intact!
    let mut doc = Fugue::<char>::new();
    let _ = doc.insert(3, 0, 'Z').unwrap();
    doc.join(&delta1);
    doc.join(&delta2);
    assert_eq!(doc.to_text(), "Z");

    // Self-parent in a single wire message is rejected outright
    let mut w_self = WireWriter::new();
    w_self.write_header(WireTag::Fugue).unwrap();
    CausalContext::from_dot(d_a)
        .encode_body(&mut w_self)
        .unwrap();
    CausalContext::new().encode_body(&mut w_self).unwrap();
    CausalContext::new().encode_body(&mut w_self).unwrap();
    CausalContext::new().encode_body(&mut w_self).unwrap();
    w_self.write_usize(1).unwrap();
    w_self.write_dot(d_a).unwrap();
    w_self.write_u8(1).unwrap();
    w_self.write_dot(d_a).unwrap(); // self-parent!
    w_self.write_u8(Side::Right as u8).unwrap();
    w_self.write_u8(0).unwrap();
    w_self.write_u8(1).unwrap();
    w_self.write_char('X').unwrap();
    assert_eq!(
        Fugue::<char>::decode_from_slice(&w_self.into_bytes()),
        Err(WireError::InvalidData)
    );
}

#[test]
fn fugue_gc_preserves_sibling_order_h3_counterexample_and_associativity() {
    // H3.1 counterexample:
    // P = (1,1) at ROOT/Right.
    // T = (1,2) at P/Right (ro=None) and Q = (2,1) at P/Right (ro=None) concurrently.
    // C = (3,1) at T/Right (ro=None).
    // Pre-GC order: P, T, C, Q -> delete T -> visible order is "PCQ".
    // Naively collapsing T would make C (3,1) a sibling of Q (2,1) under P/Right,
    // flipping order to "PQC"! Our zero-sibling collapse rule MUST preserve "PCQ".
    let mut p1 = Fugue::<char>::new();
    let mut p2 = Fugue::<char>::new();
    let mut p3 = Fugue::<char>::new();

    let dp = p1.insert(1, 0, 'P').unwrap();
    p2.join(&dp);
    p3.join(&dp);

    let dt = p1.insert(1, 1, 'T').unwrap();
    let dq = p2.insert(2, 1, 'Q').unwrap();
    p3.join(&dt);
    let dc = p3.insert(3, 2, 'C').unwrap();

    // Sync all 3 peers
    p1.join(&dq);
    p1.join(&dc);
    p2.join(&dt);
    p2.join(&dc);
    p3.join(&dq);
    assert_eq!(p1.to_text(), "PTCQ");

    // Delete 'T'
    let d_del_t = p1.delete(1).unwrap();
    p2.join(&d_del_t);
    p3.join(&d_del_t);
    assert_eq!(p1.to_text(), "PCQ");

    // Run full 2-round stability gossip & GC
    let mut peers = [p1, p2, p3];
    let mut trackers = [
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
        StabilityTracker::new([1, 2, 3]),
    ];
    sync_reports(&peers, &mut trackers);
    sync_reports(&peers, &mut trackers);

    for idx in 0..3 {
        let gc = peers[idx].compact_tombstones(&trackers[idx]);
        assert_eq!(peers[idx].merged(&gc), peers[idx]);
        assert_eq!(
            peers[idx].to_text(),
            "PCQ",
            "GC MUST NOT flip sibling order from PCQ to PQC"
        );
    }
    assert_eq!(peers[0], peers[1]);
    assert_eq!(peers[1], peers[2]);

    // Now test asymmetric degree-1 chain collapsing:
    // Chain: A -> T1 -> T2 -> B (0 siblings at T1 and T2).
    // Peer 1 collapses T1 first, Peer 2 collapses T2 first, then join -> bit-identical!
    let mut c1 = Fugue::<char>::new();
    for (idx, ch) in "A12B".chars().enumerate() {
        let _ = c1.insert(1, idx, ch).unwrap();
    }
    let _ = c1.delete(1).unwrap(); // delete '1' (T1)
    let mut c2 = c1.clone();
    let d_del_2 = c2.delete(1).unwrap(); // delete '2' (T2)
    c1.join(&d_del_2);
    assert_eq!(c1.to_text(), "AB");
    assert_eq!(c2.to_text(), "AB");

    let mut t1 = StabilityTracker::new([1, 2]);
    let mut t2 = StabilityTracker::new([1, 2]);
    // Give t1 a report showing ONLY T1 deleted; give t2 full report showing T1 & T2 deleted
    let rep_all_1 = c1.stability_report(1);
    let rep_all_2 = c2.stability_report(2);
    let mut only_t1_del = rep_all_1.clone();
    only_t1_del.deleted = CausalContext::from_dot(Dot::new(1, 2).unwrap());
    let mut only_t1_del_2 = rep_all_2.clone();
    only_t1_del_2.deleted = CausalContext::from_dot(Dot::new(1, 2).unwrap());

    t1.observe_from(1, &only_t1_del);
    t1.observe_from(2, &only_t1_del_2);

    let mut only_t2_del = rep_all_1.clone();
    only_t2_del.deleted = CausalContext::from_dot(Dot::new(1, 3).unwrap());
    let mut only_t2_del_2 = rep_all_2.clone();
    only_t2_del_2.deleted = CausalContext::from_dot(Dot::new(1, 3).unwrap());
    t2.observe_from(1, &only_t2_del);
    t2.observe_from(2, &only_t2_del_2);

    let pre_gc = c1.clone();
    let gc1 = c1.compact_tombstones(&t1); // collapses T1 only
    let gc2 = c2.compact_tombstones(&t2); // collapses T2 only
    assert_eq!(c1.tombstone_count(), 1);
    assert_eq!(c2.tombstone_count(), 1);

    // 3-way semilattice laws across pre_gc, c1, c2 AND their gc deltas!
    check_semilattice_laws(&pre_gc, &c1, &c2);
    check_semilattice_laws(&pre_gc, &gc1, &gc2);

    c1.join(&gc2);
    c2.join(&gc1);
    assert_eq!(c1, c2);
    assert_eq!(c1.to_text(), "AB");
    assert_eq!(c1.tombstone_count(), 0);
    assert_eq!(c1.node_count(), 2);

    // Out-of-bounds index errors fail closed
    assert_eq!(
        c1.insert(1, 99, 'z'),
        Err(FugueError::IndexOutOfBounds { index: 99, len: 2 })
    );
    assert_eq!(
        c1.delete(99),
        Err(FugueError::IndexOutOfBounds { index: 99, len: 2 })
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn fugue_50k_sliding_window_bounds_tombstones_and_drains_to_zero() {
    let mut rng = Rng::new(0xF006_0050);
    let mut peers = [
        Fugue::<char>::new(),
        Fugue::<char>::new(),
        Fugue::<char>::new(),
        Fugue::<char>::new(),
    ];
    let mut trackers = [
        StabilityTracker::new([1, 2, 3, 4]),
        StabilityTracker::new([1, 2, 3, 4]),
        StabilityTracker::new([1, 2, 3, 4]),
        StabilityTracker::new([1, 2, 3, 4]),
    ];

    for step in 0..50_000u64 {
        let p = usize::try_from(rng.next_u64() % 4).unwrap();
        let rep = (p as u64) + 1;
        let len = peers[p].len();
        let delta = if len < 40 || (len < 100 && rng.next_u64() % 2 == 0) {
            let pos = if len == 0 {
                0
            } else if rng.next_u64() % 3 == 0 {
                len // append (FIFO tail)
            } else {
                usize::try_from(rng.next_u64() % (len as u64 + 1)).unwrap()
            };
            let ch = char::from(b'a' + u8::try_from(rng.next_u64() % 26).unwrap());
            peers[p].insert(rep, pos, ch).unwrap()
        } else {
            let pos = if rng.next_u64() % 2 == 0 {
                0 // FIFO head delete (exercises chain collapsing!)
            } else {
                usize::try_from(rng.next_u64() % (len as u64)).unwrap()
            };
            peers[p].delete(pos).unwrap()
        };

        // Deliver delta to 2 other peers immediately; periodic anti-entropy catches the rest
        let dst1 = (p + 1) % 4;
        peers[dst1].join(&delta);
        if step % 3 == 0 {
            let dst2 = (p + 2) % 4;
            peers[dst2].join(&delta);
        }

        if step % 500 == 499 {
            for src in 0..4 {
                for dst in 0..4 {
                    if src != dst {
                        let d = peers[src].delta_since(&peers[dst].digest());
                        peers[dst].join(&d);
                    }
                }
            }
            sync_reports(&peers, &mut trackers);
            for idx in 0..4 {
                let _ = peers[idx].compact_tombstones(&trackers[idx]);
            }
        }
    }

    // Final decentralized sync + stability GC
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let d = peers[src].delta_since(&peers[dst].digest());
                peers[dst].join(&d);
            }
        }
    }
    sync_reports(&peers, &mut trackers);
    for idx in 0..4 {
        let gc = peers[idx].compact_tombstones(&trackers[idx]);
        for (other, peer) in peers.iter_mut().enumerate() {
            if other != idx {
                peer.join(&gc);
            }
        }
    }

    for idx in 1..4 {
        assert_eq!(peers[0], peers[idx]);
        assert_eq!(peers[0].to_text(), peers[idx].to_text());
    }

    let live = peers[0].len();
    let tombstones = peers[0].tombstone_count();
    assert!(
        tombstones <= 4 * live + 4,
        "tombstone bound exceeded: tombstones={tombstones}, live={live}"
    );

    // Wire roundtrip check on converged state
    let wire = peers[0].encode_to_vec().unwrap();
    let decoded = Fugue::<char>::decode_from_slice(&wire).unwrap();
    assert_eq!(decoded, peers[0]);
    assert_eq!(decoded.to_text(), peers[0].to_text());

    // Drain to empty -> GC MUST reclaim 100% of tombstones (0 nodes remaining!)
    while !peers[0].is_empty() {
        let d = peers[0].delete(0).unwrap();
        for peer in peers.iter_mut().skip(1) {
            peer.join(&d);
        }
    }
    sync_reports(&peers, &mut trackers);
    for idx in 0..4 {
        let _ = peers[idx].compact_tombstones(&trackers[idx]);
        assert_eq!(peers[idx].len(), 0);
        assert_eq!(peers[idx].tombstone_count(), 0);
        assert_eq!(peers[idx].node_count(), 0);
        assert!(peers[idx].cleared_ro_context().is_empty());
    }
}
