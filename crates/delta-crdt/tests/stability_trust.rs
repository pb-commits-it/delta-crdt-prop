//! Regression tests for stability-report trust: a forged report must not
//! trigger premature tombstone GC, a non-member writer must block GC, and even
//! a member lying about its own row must not cause permanent divergence.

#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use delta_crdt::{
    DeltaCrdt, Fugue, JoinSemilattice, StabilityReport, StabilityTracker, WireDecode, WireEncode,
};

fn wire_roundtrip(r: &StabilityReport) -> StabilityReport {
    StabilityReport::decode_from_slice(&r.encode_to_vec().unwrap()).unwrap()
}

fn anti_entropy(docs: &mut [Fugue<char>], rounds: usize) {
    for _ in 0..rounds {
        for a in 0..docs.len() {
            for b in 0..docs.len() {
                if a != b {
                    let delta = docs[a].delta_since(&docs[b].digest());
                    let delta =
                        Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap();
                    docs[b].join(&delta);
                }
            }
        }
    }
}

/// A (1) inserts `x`; B (2) and C (3) receive it. B deletes `x` while C
/// concurrently inserts `y` after `x`. Returns `[A, B, C]` and the deltas.
fn concurrent_delete_and_insert() -> (Vec<Fugue<char>>, Fugue<char>, Fugue<char>) {
    let mut a = Fugue::<char>::new();
    let dx = a.insert(1, 0, 'x').unwrap();
    let mut b = Fugue::<char>::new();
    let mut c = Fugue::<char>::new();
    b.join(&dx);
    c.join(&dx);
    let del_x = b.delete(0).unwrap();
    let ins_y = c.insert(3, 1, 'y').unwrap();
    (vec![a, b, c], del_x, ins_y)
}

#[test]
fn forged_reports_for_other_replicas_are_rejected() {
    let (mut docs, del_x, ins_y) = concurrent_delete_and_insert();
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    // An attacker (sender 3) relays reports claiming to be replicas 1, 2, 3,
    // each a copy of B's state (which has not seen `y`).
    for replica in [1, 2, 3] {
        let forged = wire_roundtrip(&docs[1].stability_report(replica));
        let accepted = tracker.observe_from(3, &forged);
        assert_eq!(accepted, replica == 3, "only sender 3's own row may change");
    }
    let gc = docs[1].compact_tombstones(&tracker);
    assert!(gc.is_bottom(), "forged reports must not make `x` stable");

    docs[0].join(&del_x);
    docs[2].join(&del_x);
    for d in &mut docs {
        d.join(&ins_y);
    }
    anti_entropy(&mut docs, 3);
    for d in &docs {
        assert_eq!(d.to_text(), "y");
        assert_eq!(d, &docs[0]);
    }
}

#[test]
fn writer_outside_membership_blocks_gc() {
    let mut a = Fugue::<char>::new();
    let dx = a.insert(1, 0, 'x').unwrap();
    let mut b = Fugue::<char>::new();
    b.join(&dx);
    // Replica 9 is not a member but has written into B's state.
    let mut outsider = b.clone();
    let d9 = outsider.insert(9, 1, 'z').unwrap();
    b.join(&d9);
    let _ = b.delete(0).unwrap();
    let mut tracker = StabilityTracker::new([1, 2]);
    for (sender, doc) in [(1, &b), (2, &b)] {
        assert!(tracker.observe_from(sender, &doc.stability_report(sender)));
    }
    assert!(!tracker.all_reports_absorbed(b.context()));
    assert!(b.compact_tombstones(&tracker).is_bottom());
}

#[test]
fn lying_member_cannot_cause_permanent_divergence() {
    let (mut docs, del_x, ins_y) = concurrent_delete_and_insert();
    // A sees the delete, then reports honestly.
    docs[0].join(&del_x);
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    assert!(tracker.observe_from(1, &wire_roundtrip(&docs[0].stability_report(1))));
    tracker.observe_local(2, docs[1].context(), docs[1].deleted_context());
    // C lies about its own row: it claims B's view (delete seen, no `y`).
    assert!(tracker.observe_from(3, &wire_roundtrip(&docs[1].stability_report(3))));
    let gc = docs[1].compact_tombstones(&tracker);
    assert!(!gc.is_bottom(), "the lie makes `x` look stable to B");

    // B now receives `y`, whose parent it already pruned.
    docs[1].join(&ins_y);
    docs[0].join(&ins_y);
    docs[0].join(&gc);
    docs[2].join(&del_x);
    docs[2].join(&gc);
    anti_entropy(&mut docs, 3);
    for d in &docs {
        assert_eq!(d.to_text(), "y", "replicas must re-converge");
        assert_eq!(d.encode_to_vec().unwrap(), docs[0].encode_to_vec().unwrap());
    }
}

/// The child's `cleared_ro` marker can reach the replica that pruned its
/// parent before the child itself; the stranded child must still be repaired.
#[test]
fn stranded_child_is_repaired_even_if_its_cleared_marker_arrived_first() {
    use delta_crdt::{CausalContext, Dot, WireTag, WireWriter};
    let (mut docs, del_x, ins_y) = concurrent_delete_and_insert();
    docs[0].join(&del_x);
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    assert!(tracker.observe_from(1, &wire_roundtrip(&docs[0].stability_report(1))));
    tracker.observe_local(2, docs[1].context(), docs[1].deleted_context());
    // Replica 3 lies about its own row, so B prunes `x` prematurely.
    assert!(tracker.observe_from(3, &wire_roundtrip(&docs[1].stability_report(3))));
    let gc = docs[1].compact_tombstones(&tracker);
    assert!(!gc.is_bottom());
    // A marker-only delta (cleared_ro = {y}) reaches B before `y` does.
    let y = Dot::new(3, 1).unwrap();
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    for ctx in [
        CausalContext::new(),
        CausalContext::new(),
        CausalContext::new(),
        CausalContext::from_dot(y),
    ] {
        ctx.encode_body(&mut w).unwrap();
    }
    w.write_usize(0).unwrap();
    let marker = Fugue::<char>::decode_from_slice(&w.into_bytes()).unwrap();
    docs[1].join(&marker);
    docs[1].join(&ins_y);
    assert!(docs[1].orphan_context().contains(y), "B holds `y` stranded");
    docs[0].join(&ins_y);
    docs[0].join(&gc);
    docs[2].join(&del_x);
    docs[2].join(&gc);
    anti_entropy(&mut docs, 3);
    for d in &docs {
        assert_eq!(d.to_text(), "y", "replicas must re-converge");
        assert!(d.orphan_context().is_empty());
        assert_eq!(d.encode_to_vec().unwrap(), docs[0].encode_to_vec().unwrap());
    }
}

/// `FugueDigest.orphans` is an optional trailing field: digests without
/// stranded nodes keep the original four-context bytes, four-context digests
/// still decode, and an explicitly empty fifth context is rejected.
#[test]
fn fugue_digest_orphans_field_is_backward_compatible() {
    use delta_crdt::{CausalContext, FugueDigest, WireTag, WireWriter};
    let mut doc = Fugue::<char>::new();
    let _ = doc.insert(1, 0, 'a').unwrap();
    let digest = doc.digest();
    assert!(digest.orphans.is_empty());
    let mut legacy = WireWriter::begin(WireTag::FugueDigest).unwrap();
    for ctx in [
        &digest.ctx,
        &digest.deleted,
        &digest.pruned,
        &digest.cleared_ro,
    ] {
        ctx.encode_body(&mut legacy).unwrap();
    }
    let legacy = legacy.into_bytes();
    assert_eq!(digest.encode_to_vec().unwrap(), legacy);
    assert_eq!(FugueDigest::decode_from_slice(&legacy).unwrap(), digest);
    let mut padded = legacy.clone();
    let mut w = WireWriter::new();
    CausalContext::new().encode_body(&mut w).unwrap();
    padded.extend_from_slice(&w.into_bytes());
    assert!(FugueDigest::decode_from_slice(&padded).is_err());
}

/// A peer that still holds the pruned parent must send the stranded child
/// re-attached past it, and chunked sync must make progress either way.
#[test]
fn stranded_child_is_repaired_by_a_peer_that_still_has_the_parent() {
    let (mut docs, del_x, ins_y) = concurrent_delete_and_insert();
    docs[0].join(&del_x);
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    assert!(tracker.observe_from(1, &wire_roundtrip(&docs[0].stability_report(1))));
    tracker.observe_local(2, docs[1].context(), docs[1].deleted_context());
    assert!(tracker.observe_from(3, &wire_roundtrip(&docs[1].stability_report(3))));
    let gc = docs[1].compact_tombstones(&tracker);
    assert!(!gc.is_bottom());
    // B gets `y` after pruning `x`; A gets `y` but not B's GC delta.
    docs[1].join(&ins_y);
    docs[0].join(&ins_y);
    assert!(!docs[1].orphan_context().is_empty());
    // Chunked A -> B sync, one node per chunk, must finish and repair B.
    let mut rounds = 0;
    loop {
        let (delta, complete) = docs[0].delta_since_bounded(&docs[1].digest(), 1, |_| 1);
        let delta = Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap();
        docs[1].join(&delta);
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 50, "chunked sync did not progress");
    }
    assert_eq!(docs[1].to_text(), "y");
    assert!(docs[1].orphan_context().is_empty());
    docs[2].join(&del_x);
    anti_entropy(&mut docs, 3);
    for d in &docs {
        assert_eq!(d.to_text(), "y");
        assert_eq!(d.encode_to_vec().unwrap(), docs[0].encode_to_vec().unwrap());
    }
}

/// Repair must also work when the peer pruned a long chain of ancestors.
#[test]
fn stranded_child_behind_a_long_pruned_chain_is_repaired() {
    let mut a = Fugue::<char>::new();
    let chain = a.insert_slice(1, 0, &['x'; 200]).unwrap();
    let mut b = Fugue::<char>::new();
    let mut c = Fugue::<char>::new();
    b.join(&chain);
    c.join(&chain);
    let mut dels = Fugue::<char>::new();
    for _ in 0..200 {
        dels.join(&b.delete(0).unwrap());
    }
    let ins_y = c.insert(3, 200, 'y').unwrap();
    a.join(&dels);
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    assert!(tracker.observe_from(1, &wire_roundtrip(&a.stability_report(1))));
    tracker.observe_local(2, b.context(), b.deleted_context());
    assert!(tracker.observe_from(3, &wire_roundtrip(&b.stability_report(3))));
    let _ = b.compact_tombstones(&tracker);
    assert_eq!(b.node_count(), 0, "B pruned the whole chain");
    b.join(&ins_y);
    a.join(&ins_y);
    assert!(!b.orphan_context().is_empty());
    let mut rounds = 0;
    loop {
        let (delta, complete) = a.delta_since_bounded(&b.digest(), 64, |_| 1);
        b.join(&Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap());
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 50);
    }
    assert_eq!(b.to_text(), "y");
    assert!(b.orphan_context().is_empty());
}

/// A child the peer has never seen, whose parent the peer already pruned,
/// arrives re-attached, so one completed sync shows it.
#[test]
fn unseen_child_of_a_peer_pruned_parent_arrives_attached() {
    let (mut docs, del_x, ins_y) = concurrent_delete_and_insert();
    docs[0].join(&del_x);
    let mut tracker = StabilityTracker::new([1, 2, 3]);
    assert!(tracker.observe_from(1, &wire_roundtrip(&docs[0].stability_report(1))));
    tracker.observe_local(2, docs[1].context(), docs[1].deleted_context());
    assert!(tracker.observe_from(3, &wire_roundtrip(&docs[1].stability_report(3))));
    assert!(!docs[1].compact_tombstones(&tracker).is_bottom());
    // Only A learns of `y`; B gets it solely through A's (chunked) sync.
    docs[0].join(&ins_y);
    let (delta, complete) = docs[0].delta_since_bounded(&docs[1].digest(), usize::MAX, |_| 1);
    assert!(complete);
    docs[1].join(&Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap());
    assert_eq!(docs[1].to_text(), "y");
    assert!(docs[1].orphan_context().is_empty());
    docs[2].join(&del_x);
    anti_entropy(&mut docs, 3);
    for d in &docs {
        assert_eq!(d.to_text(), "y");
        assert_eq!(d.encode_to_vec().unwrap(), docs[0].encode_to_vec().unwrap());
    }
}

/// A peer that holds a child but never received its parent must get the
/// re-parented child in the same sync that announces the parent's pruning.
#[test]
fn reparented_child_travels_with_the_prune_of_its_parent() {
    use delta_crdt::JoinSemilattice;
    let mut a = Fugue::<char>::new();
    let _ = a.insert(1, 0, 'x').unwrap();
    let dy = a.insert(1, 1, 'y').unwrap();
    let _ = a.delete(0).unwrap();
    // B (a reader outside the GC membership) only ever received `y`.
    let mut b = Fugue::<char>::new();
    b.join(&dy);
    assert_eq!(b.to_text(), "");
    let mut tracker = StabilityTracker::new([1]);
    tracker.observe_local(1, a.context(), a.deleted_context());
    assert!(!a.compact_tombstones(&tracker).is_bottom());
    assert_eq!(a.tombstone_count(), 0, "x was collapsed away");
    let mut rounds = 0;
    loop {
        let (delta, complete) = a.delta_since_bounded(&b.digest(), usize::MAX, |_| 1);
        b.join(&Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap());
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 10);
    }
    assert_eq!(b.to_text(), "y");
    assert_eq!(b, a);
}

/// Cleared-anchor markers for dots the peer already pruned must not be
/// re-sent forever: bounded sync has to complete.
#[test]
fn markers_for_peer_pruned_dots_do_not_block_bounded_sync() {
    use delta_crdt::{DeltaCrdt, JoinSemilattice};
    // `x` (replica 1) and `z` (replica 2) are concurrent root inserts; `y`
    // goes between them, anchored on the right neighbour.
    let mut a = Fugue::<char>::new();
    let dx = a.insert(1, 0, 'x').unwrap();
    let mut other = Fugue::<char>::new();
    let dz = other.insert(2, 0, 'z').unwrap();
    a.join(&dz);
    let dy = a.insert(1, 1, 'y').unwrap();
    let mut b = Fugue::<char>::new();
    for d in [&dx, &dz, &dy] {
        b.join(d);
    }
    // A clears `y`'s dead anchor (it is the only right child of its parent).
    let mut ta = StabilityTracker::new([1, 2]);
    for r in [1, 2] {
        ta.observe_local(r, a.context(), a.deleted_context());
    }
    let _ = a.compact_tombstones(&ta);
    // B deletes and prunes `y`; A never hears of the delete.
    let idx = b.to_vec().iter().position(|&c| c == 'y').unwrap();
    let _ = b.delete(idx).unwrap();
    let mut tb = StabilityTracker::new([1, 2]);
    for r in [1, 2] {
        tb.observe_local(r, b.context(), b.deleted_context());
    }
    let _ = b.compact_tombstones(&tb);
    let marked = a.cleared_ro_context().clone();
    assert!(!marked.is_empty(), "A holds a cleared-anchor marker");
    assert!(
        !marked.intersect(b.pruned_context()).is_empty(),
        "B pruned that dot"
    );
    let mut rounds = 0;
    loop {
        let (delta, complete) = a.delta_since_bounded(&b.digest(), 1, |_| 1);
        b.join(&Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap());
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 20, "bounded sync never completed");
    }
    let _ = a.delta_since(&b.digest());
}
