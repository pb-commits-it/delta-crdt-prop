//! Integration tests for `DocMap`, `DocDigest`, `DocStabilityReport`,
//! `DocStabilityTracker`, `DocMap` Merkle sync, and `Fugue::clear`.

use delta_crdt::{
    CausalContext, DeltaCrdt, DocDigest, DocError, DocKind, DocMap, DocStabilityReport,
    DocStabilityTracker, Dot, Fugue, FugueDigest, JoinSemilattice, MAX_DOC_DEPTH,
    MAX_DOC_PATH_BYTES, MAX_DOC_SET_ELEM_BYTES, MAX_DOC_TEXT_FIELDS, MAX_DOC_VALUE_BYTES,
    MIN_SYNC_CHUNK_BYTES, MerkleCache, Sha256, SyncConfig, SyncableCrdt, WireDecode, WireEncode,
    WireError, WireTag, WireWriter, bucket_of, sync_bidirectional,
};

#[test]
fn nested_crud_depth_bounds_escaping_and_single_entry_delta_under_one_mib() {
    let mut doc = DocMap::new();

    // Depth 16 works cleanly.
    let segs16: Vec<&str> = vec![
        "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13",
        "s14", "s15",
    ];
    assert_eq!(segs16.len(), MAX_DOC_DEPTH);
    let _ = doc.put_lww(1, &segs16, b"deep-ok".to_vec(), 10).unwrap();
    assert_eq!(doc.get_lww(&segs16), Some(b"deep-ok".as_slice()));

    // Depth 17 and empty path fail closed.
    let mut segs17 = segs16.clone();
    segs17.push("s16");
    assert_eq!(
        doc.put_lww(1, &segs17, b"too-deep".to_vec(), 11),
        Err(DocError::MaxDepthExceeded)
    );
    assert_eq!(
        doc.put_lww(1, &[], b"empty".to_vec(), 12),
        Err(DocError::EmptyPath)
    );

    // Oversized path, oversized set element, and oversized value fail closed locally.
    let huge_seg = "a".repeat(MAX_DOC_PATH_BYTES);
    assert_eq!(
        doc.put_lww(1, &[huge_seg.as_str()], b"v".to_vec(), 1),
        Err(DocError::KeyTooLarge)
    );
    let huge_elem = "e".repeat(MAX_DOC_SET_ELEM_BYTES + 1);
    assert_eq!(
        doc.set_insert(1, &["tags"], &huge_elem),
        Err(DocError::KeyTooLarge)
    );
    assert_eq!(
        doc.put_lww(1, &["blob"], vec![0x42; MAX_DOC_VALUE_BYTES + 1], 1),
        Err(DocError::ValueTooLarge)
    );

    // Embedded NUL and empty segments roundtrip and sort injectively without colliding.
    let _ = doc.put_lww(1, &[""], b"empty-seg".to_vec(), 1).unwrap();
    let _ = doc
        .put_lww(1, &["", "x"], b"empty-child".to_vec(), 2)
        .unwrap();
    let _ = doc.put_lww(1, &["\0"], b"nul-seg".to_vec(), 3).unwrap();
    let _ = doc
        .put_lww(1, &["a\0b", "c"], b"mid-nul".to_vec(), 4)
        .unwrap();
    assert_eq!(doc.get_lww(&["", "x"]), Some(b"empty-child".as_slice()));
    assert_eq!(doc.get_lww(&["\0"]), Some(b"nul-seg".as_slice()));
    assert_eq!(doc.get_lww(&["a\0b", "c"]), Some(b"mid-nul".as_slice()));

    let encoded = doc.encode_to_vec().unwrap();
    let decoded = DocMap::decode_from_slice(&encoded).unwrap();
    assert_eq!(doc, decoded);

    // Every max-sized single-entry insert delta encodes strictly under 1 MiB.
    let max_seg = "p".repeat(MAX_DOC_PATH_BYTES - 2);
    let mut fresh_lww = DocMap::new();
    let d_max_lww = fresh_lww
        .put_lww(1, &[max_seg.as_str()], vec![7u8; MAX_DOC_VALUE_BYTES], 99)
        .unwrap();
    let lww_wire = d_max_lww.encode_to_vec().unwrap();
    assert!(
        lww_wire.len() < 1024 * 1024,
        "max LWW delta was {} B",
        lww_wire.len()
    );
    assert_eq!(DocMap::decode_from_slice(&lww_wire).unwrap(), d_max_lww);

    let max_elem = "t".repeat(MAX_DOC_SET_ELEM_BYTES);
    let mut fresh_set = DocMap::new();
    let d_max_set = fresh_set
        .set_insert(1, &[max_seg.as_str()], &max_elem)
        .unwrap();
    let set_wire = d_max_set.encode_to_vec().unwrap();
    assert!(
        set_wire.len() < 1024 * 1024,
        "max Set delta was {} B",
        set_wire.len()
    );
    assert_eq!(DocMap::decode_from_slice(&set_wire).unwrap(), d_max_set);

    // Decode fails closed on oversized LWW value (> MAX_DOC_VALUE_BYTES).
    let mut bad_val = WireWriter::begin(WireTag::DocMap).unwrap();
    let sample_dot = Dot::new(1, 1).unwrap();
    CausalContext::from_dot(sample_dot)
        .encode_body(&mut bad_val)
        .unwrap();
    bad_val.write_usize(1).unwrap();
    bad_val.write_bytes(b"k\x00\x00\x01").unwrap();
    bad_val.write_usize(1).unwrap();
    bad_val.write_dot(sample_dot).unwrap();
    bad_val.write_u64(1).unwrap();
    bad_val
        .write_bytes(&vec![0u8; MAX_DOC_VALUE_BYTES + 1])
        .unwrap();
    bad_val.write_usize(0).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&bad_val.into_bytes()),
        Err(WireError::InvalidData)
    );
}

#[test]
fn dot_namespaces_fields_enforce_global_uniqueness_while_texts_are_independent() {
    let shared_dot = Dot::new(1, 1).unwrap();
    let shared_ctx = CausalContext::from_dot(shared_dot);

    // 1. Duplicate live dot across two different fields paths/kinds MUST be rejected.
    let mut w_dup = WireWriter::begin(WireTag::DocMap).unwrap();
    shared_ctx.encode_body(&mut w_dup).unwrap();
    w_dup.write_usize(2).unwrap();
    w_dup.write_bytes(b"a\x00\x00\x01").unwrap();
    w_dup.write_usize(1).unwrap();
    w_dup.write_dot(shared_dot).unwrap();
    w_dup.write_u64(1).unwrap();
    w_dup.write_bytes(b"v").unwrap();
    w_dup.write_bytes(b"b\x00\x00\x02tag").unwrap();
    w_dup.write_usize(1).unwrap();
    w_dup.write_dot(shared_dot).unwrap();
    w_dup.write_u64(0).unwrap();
    w_dup.write_bytes(b"").unwrap();
    w_dup.write_usize(0).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&w_dup.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 2. Identical (replica=1, seq=1) occurring in fields AND two distinct text paths is valid!
    let mut doc = DocMap::new();
    let _ = doc
        .put_lww(1, &["meta", "title"], b"doc".to_vec(), 1)
        .unwrap();
    let _ = doc.text_insert(1, &["body"], 0, 'A').unwrap();
    let _ = doc.text_insert(1, &["summary"], 0, 'B').unwrap();

    assert!(
        doc.text_entry(&["body"])
            .unwrap()
            .context()
            .contains(shared_dot)
    );
    assert!(
        doc.text_entry(&["summary"])
            .unwrap()
            .context()
            .contains(shared_dot)
    );

    let raw = doc.encode_to_vec().unwrap();
    let decoded = DocMap::decode_from_slice(&raw).unwrap();
    assert_eq!(doc, decoded);

    let mut peer = DocMap::new();
    let cfg = SyncConfig::default();
    let _ = sync_bidirectional(&mut doc, &mut peer, &cfg).unwrap();
    assert_eq!(doc, peer);
    assert_eq!(peer.text_string(&["body"]).as_deref(), Some("A"));
    assert_eq!(peer.text_string(&["summary"]).as_deref(), Some("B"));
}

#[test]
fn causal_overwrite_including_ancestors_vs_concurrent_conflict_and_associativity() {
    // Sequential writes of differing kinds at same path and child/parent leave zero conflict.
    let mut seq_doc = DocMap::new();
    let _ = seq_doc.put_lww(1, &["a"], b"scalar".to_vec(), 1).unwrap();
    assert_eq!(seq_doc.active_kinds(&["a"]), vec![DocKind::Lww]);
    assert!(!seq_doc.has_type_conflict(&["a"]));

    let _ = seq_doc.text_insert(1, &["a"], 0, 'T').unwrap();
    assert_eq!(seq_doc.active_kinds(&["a"]), vec![DocKind::Text]);
    assert!(!seq_doc.has_type_conflict(&["a"]));
    assert_eq!(seq_doc.get_lww(&["a"]), None);

    let _ = seq_doc.set_insert(1, &["a"], "elem").unwrap();
    assert_eq!(seq_doc.active_kinds(&["a"]), vec![DocKind::Set]);
    assert!(!seq_doc.has_type_conflict(&["a"]));
    assert_eq!(seq_doc.text_string(&["a"]), None);

    // Writing a descendant retires non-map entry at ancestor ["a"] so no sequential LWW/Set-vs-Map conflict lingers.
    let _ = seq_doc
        .put_lww(1, &["a", "b"], b"child".to_vec(), 2)
        .unwrap();
    assert_eq!(seq_doc.active_kinds(&["a"]), vec![DocKind::Map]);
    assert!(!seq_doc.has_type_conflict(&["a"]));
    assert_eq!(seq_doc.set_elements(&["a"]), Vec::<String>::new());

    // Writing a sibling ["a", "c"] keeps ["a", "b"] intact.
    let _ = seq_doc.put_lww(1, &["a", "c"], b"sib".to_vec(), 3).unwrap();
    assert_eq!(seq_doc.get_lww(&["a", "b"]), Some(b"child".as_slice()));
    assert_eq!(seq_doc.get_lww(&["a", "c"]), Some(b"sib".as_slice()));

    // Writing scalar back at ["a"] retires descendants ["a", "b"] and ["a", "c"].
    let _ = seq_doc.put_lww(1, &["a"], b"reset".to_vec(), 4).unwrap();
    assert_eq!(seq_doc.active_kinds(&["a"]), vec![DocKind::Lww]);
    assert_eq!(seq_doc.get_lww(&["a", "b"]), None);
    assert_eq!(seq_doc.get_lww(&["a", "c"]), None);

    // Concurrent cross-kind writes preserve all branches and satisfy 3-way associativity.
    let mut peer_a = DocMap::new();
    let _ = peer_a.put_lww(1, &["x"], b"lww".to_vec(), 10).unwrap();

    let mut peer_b = DocMap::new();
    let _ = peer_b.set_insert(2, &["x"], "tag").unwrap();

    let mut peer_c = DocMap::new();
    let _ = peer_c.text_insert(3, &["x"], 0, 'Z').unwrap();
    let _ = peer_c
        .put_lww(3, &["x", "sub"], b"nested".to_vec(), 1)
        .unwrap();

    let ab_c = peer_a.merged(&peer_b).merged(&peer_c);
    let a_bc = peer_a.merged(&peer_b.merged(&peer_c));
    assert_eq!(ab_c, a_bc);
    assert_eq!(ab_c.encode_to_vec().unwrap(), a_bc.encode_to_vec().unwrap());
    assert!(ab_c.has_type_conflict(&["x"]));
    assert_eq!(
        ab_c.active_kinds(&["x"]),
        vec![DocKind::Lww, DocKind::Set, DocKind::Map]
    );
}

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn next_idx(rng: &mut SplitMix, modulus: usize) -> usize {
    let m = u64::try_from(modulus).unwrap_or(1);
    usize::try_from(rng.next() % m).unwrap_or(0)
}

fn random_doc(rng: &mut SplitMix, replica: u64, ops: usize) -> DocMap {
    let paths: [&[&str]; 5] = [
        &["title"],
        &["tags"],
        &["body"],
        &["sec", "note"],
        &["sec", "sub", "k"],
    ];
    let mut doc = DocMap::new();
    for step in 0..ops {
        let p = paths[next_idx(rng, paths.len())];
        match rng.next() % 6 {
            0 => {
                let _ = doc.put_lww(replica, p, format!("v{step}").into_bytes(), rng.next() % 50);
            }
            1 => {
                let _ = doc.set_insert(replica, p, &format!("e{}", rng.next() % 4));
            }
            2 => {
                let _ = doc.set_remove(p, &format!("e{}", rng.next() % 4));
            }
            3 => {
                let cur_len = doc.text_entry(p).map_or(0, Fugue::len);
                let idx = if cur_len == 0 {
                    0
                } else {
                    next_idx(rng, cur_len + 1)
                };
                let ch = char::from(b'a' + (rng.next() % 26) as u8);
                let _ = doc.text_insert(replica, p, idx, ch);
            }
            4 => {
                let cur_len = doc.text_entry(p).map_or(0, Fugue::len);
                if cur_len > 0 {
                    let idx = next_idx(rng, cur_len);
                    let _ = doc.text_delete(p, idx);
                }
            }
            _ => {
                let _ = doc.remove_path(p);
            }
        }
    }
    doc
}

#[test]
fn randomized_semilattice_laws_and_delta_since_equivalence() {
    let mut rng = SplitMix(0x2026_1230_0002);
    for _ in 0..100 {
        let a = random_doc(&mut rng, 1, 14);
        let b = random_doc(&mut rng, 2, 14);
        let c = random_doc(&mut rng, 3, 14);

        // Commutativity, associativity, idempotence, bottom identity.
        assert_eq!(a.merged(&b), b.merged(&a));
        assert_eq!(a.merged(&b).merged(&c), a.merged(&b.merged(&c)));
        assert_eq!(a.merged(&a), a);
        assert_eq!(a.merged(&DocMap::bottom()), a);

        // delta_since soundness.
        let d_ab = a.delta_since(&b.digest());
        assert_eq!(b.merged(&d_ab), b.merged(&a));

        // delta_since_bounded convergence.
        let mut target = b.clone();
        let mut loops = 0usize;
        loop {
            let (chunk, complete) = a.delta_since_bounded(&target.digest(), 512);
            target.join(&chunk);
            loops += 1;
            if complete {
                break;
            }
            assert!(loops < 200);
        }
        assert_eq!(target, b.merged(&a));

        // Wire roundtrip.
        let raw = a.encode_to_vec().unwrap();
        assert_eq!(DocMap::decode_from_slice(&raw).unwrap(), a);
    }
}

#[test]
fn observed_remove_subtree_add_wins_sibling_untouched_and_pruned_shell_hidden() {
    let mut peer_a = DocMap::new();
    let d1 = peer_a
        .put_lww(1, &["section", "title"], b"Intro".to_vec(), 1)
        .unwrap();
    let d2 = peer_a.set_insert(1, &["section", "tags"], "draft").unwrap();
    let d3 = peer_a
        .text_insert_slice(1, &["section", "body"], 0, &['h', 'i'])
        .unwrap();
    let d4 = peer_a
        .put_lww(1, &["section2", "keep"], b"alive".to_vec(), 1)
        .unwrap();

    let mut peer_b = DocMap::new();
    peer_b.join(&d1);
    peer_b.join(&d2);
    peer_b.join(&d3);
    peer_b.join(&d4);

    // Concurrent: peer_a removes ["section"] subtree while peer_b adds a new descendant under ["section"].
    let rem_delta = peer_a.remove_path(&["section"]).unwrap();
    let add_delta = peer_b
        .put_lww(2, &["section", "extra"], b"wins".to_vec(), 2)
        .unwrap();

    peer_a.join(&add_delta);
    peer_b.join(&rem_delta);
    assert_eq!(peer_a, peer_b);
    assert_eq!(peer_a.get_lww(&["section", "title"]), None);
    assert_eq!(
        peer_a.set_elements(&["section", "tags"]),
        Vec::<String>::new()
    );
    assert_eq!(peer_a.text_string(&["section", "body"]), None);
    assert_eq!(
        peer_a.get_lww(&["section", "extra"]),
        Some(b"wins".as_slice())
    );
    // Sibling ["section2"] must be completely untouched.
    assert_eq!(
        peer_a.get_lww(&["section2", "keep"]),
        Some(b"alive".as_slice())
    );

    // GC the deleted text under ["section", "body"] to 0 tombstones & 0 nodes.
    let mut tracker = DocStabilityTracker::new([1, 2]);
    let r1 = peer_a.stability_report(1);
    let r2 = peer_b.stability_report(2);
    tracker.observe_from(1, &r1, &peer_a);
    tracker.observe_from(2, &r2, &peer_a);
    let gc = peer_a.compact_tombstones(&tracker);
    peer_b.join(&gc);
    assert_eq!(peer_a, peer_b);
    assert_eq!(peer_a.tombstone_count(), 0);
    assert_eq!(peer_a.text_node_count(), 0);

    // The pruned empty text shell MUST NOT appear in live queries.
    assert!(!peer_a.contains_path(&["section", "body"]));
    assert_eq!(
        peer_a.active_kinds(&["section", "body"]),
        Vec::<DocKind>::new()
    );
    assert_eq!(peer_a.text_string(&["section", "body"]), None);
    let keys = peer_a.live_keys();
    assert_eq!(
        keys,
        vec![
            vec!["section".to_string(), "extra".to_string()],
            vec!["section2".to_string(), "keep".to_string()],
        ]
    );
    assert_eq!(peer_a.len(), 2);

    // Removing remaining two scalar keys leaves is_empty() == true and len() == 0.
    let _ = peer_a.remove_path(&["section"]).unwrap();
    let _ = peer_a.remove_path(&["section2"]).unwrap();
    assert!(peer_a.is_empty());
    assert_eq!(peer_a.len(), 0);
}

#[test]
fn gc_hardening_forged_reports_non_member_and_junk_path_anti_starvation() {
    let mut doc_a = DocMap::new();
    let mut doc_b = DocMap::new();
    let d1 = doc_a
        .text_insert_slice(1, &["honest"], 0, &['o', 'k'])
        .unwrap();
    doc_b.join(&d1);
    let d2 = doc_a.remove_path(&["honest"]).unwrap();
    doc_b.join(&d2);
    assert_eq!(doc_a.tombstone_count(), 2);

    let mut tracker = DocStabilityTracker::new([1, 2]);

    // 1. Forged report (sender=2 claiming replica=1) must be rejected.
    let forged = doc_a.stability_report(1);
    assert!(!tracker.observe_from(2, &forged, &doc_a));
    assert_eq!(tracker.tracked_path_count(), 0);

    // 2. Lying member (sender=2) floods 4,096 junk paths absent from doc_a.
    let mut junk_doc = DocMap::new();
    for i in 0..MAX_DOC_TEXT_FIELDS {
        let name = format!("junk-{i:04}");
        let _ = junk_doc.text_insert(2, &[name.as_str()], 0, 'j').unwrap();
    }
    let junk_report = junk_doc.stability_report(2);
    assert_eq!(junk_report.fields.len(), MAX_DOC_TEXT_FIELDS);
    let raw_junk = junk_report.encode_to_vec().unwrap();
    let dec_junk = DocStabilityReport::decode_from_slice(&raw_junk).unwrap();
    assert_eq!(dec_junk, junk_report);

    assert!(!tracker.observe_from(2, &dec_junk, &doc_a));
    assert_eq!(tracker.tracked_path_count(), 0);

    // 3. Honest reports still compact ["honest"] cleanly to 0 tombstones & 0 nodes!
    let r1 = doc_a.stability_report(1);
    let r2 = doc_b.stability_report(2);
    assert!(tracker.observe_from(1, &r1, &doc_a));
    assert!(tracker.observe_from(2, &r2, &doc_a));
    assert_eq!(tracker.tracked_path_count(), 1);
    let gc = doc_a.compact_tombstones(&tracker);
    assert!(!gc.is_bottom());
    assert_eq!(doc_a.tombstone_count(), 0);
    assert_eq!(doc_a.text_node_count(), 0);

    // 4. Non-member writer (replica 99) blocks GC.
    let mut doc_c = DocMap::new();
    let _ = doc_c.text_insert(99, &["ext"], 0, 'x').unwrap();
    let _ = doc_c.text_delete(&["ext"], 0).unwrap();
    let mut tr_c = DocStabilityTracker::new([1, 2]);
    let rc1 = doc_c.stability_report(1);
    let rc2 = doc_c.stability_report(2);
    tr_c.observe_from(1, &rc1, &doc_c);
    tr_c.observe_from(2, &rc2, &doc_c);
    let gc_c = doc_c.compact_tombstones(&tr_c);
    assert!(gc_c.is_bottom());
    assert_eq!(doc_c.tombstone_count(), 1);
}

#[test]
fn stability_report_deterministic_subset_above_max_doc_text_fields() {
    let mut doc = DocMap::new();
    // Create MAX_DOC_TEXT_FIELDS + 8 texts; only the last 4 (highest paths) have tombstones!
    let total = MAX_DOC_TEXT_FIELDS + 8;
    for i in 0..total {
        let name = format!("t-{i:05}");
        let _ = doc.text_insert(1, &[name.as_str()], 0, 'a').unwrap();
        if i >= total - 4 {
            let _ = doc.text_delete(&[name.as_str()], 0).unwrap();
        }
    }
    assert_eq!(doc.text_field_count(), total);

    let rep_a = doc.stability_report(1);
    let rep_b = doc.stability_report(1);
    assert_eq!(rep_a, rep_b);
    assert_eq!(rep_a.fields.len(), MAX_DOC_TEXT_FIELDS);
    // Must be in strictly ascending canonical escaped-path order and wire-roundtrip cleanly.
    let wire = rep_a.encode_to_vec().unwrap();
    assert_eq!(DocStabilityReport::decode_from_slice(&wire).unwrap(), rep_a);
    // The 4 tombstoned high-path texts must have been prioritized over tombstone-free ones.
    let last_four: Vec<String> = ((total - 4)..total).map(|i| format!("t-{i:05}")).collect();
    for expected in &last_four {
        let needle = format!("{expected}\x00\x00");
        assert!(
            rep_a
                .fields
                .iter()
                .any(|(p, _, _)| p.as_slice() == needle.as_bytes()),
            "missing prioritized tombstoned path {expected}"
        );
    }
}

#[test]
fn doc_digest_non_final_text_entry_with_orphans_roundtrips_and_repairs_via_sync() {
    // Three text entries: "alpha", "middle", "zeta".
    // Make the NON-FINAL entry "alpha" hold a stranded orphan on peer_a!
    let mut peer_a = DocMap::new();
    let mut peer_b = DocMap::new();
    let mut peer_c = DocMap::new();

    for path in [&["alpha"][..], &["middle"][..], &["zeta"][..]] {
        let d = peer_a.text_insert(1, path, 0, 'P').unwrap();
        peer_b.join(&d);
        peer_c.join(&d);
    }

    // Replica 3 inserts child 'C' under 'P' at "alpha" while partitioned.
    let child_delta = peer_c.text_insert(3, &["alpha"], 1, 'C').unwrap();

    // Replica 1 deletes 'P' at "alpha" and compacts with lying replica 3's report.
    let del_p = peer_a.text_delete(&["alpha"], 0).unwrap();
    peer_b.join(&del_p);
    let mut tracker = DocStabilityTracker::new([1, 2, 3]);
    let r1 = peer_a.stability_report(1);
    let r2 = peer_b.stability_report(2);
    let mut lie3 = peer_a.stability_report(3);
    lie3.replica = 3;
    tracker.observe_from(1, &r1, &peer_a);
    tracker.observe_from(2, &r2, &peer_a);
    tracker.observe_from(3, &lie3, &peer_a);
    let gc = peer_a.compact_tombstones(&tracker);
    assert!(!gc.is_bottom());

    // Deliver child_delta to both peers: stranded on peer_a (parent pruned), live on peer_b.
    peer_a.join(&child_delta);
    peer_b.join(&child_delta);

    let dig_a = peer_a.digest();
    assert_eq!(dig_a.texts.len(), 3);
    assert!(!dig_a.texts[0].1.orphans.is_empty()); // "alpha" is non-final!
    assert!(dig_a.texts[1].1.orphans.is_empty());
    assert!(dig_a.texts[2].1.orphans.is_empty());

    // DocDigest explicit-flag framing must roundtrip cleanly with non-final orphans.
    let dig_wire = dig_a.encode_to_vec().unwrap();
    let dig_dec = DocDigest::decode_from_slice(&dig_wire).unwrap();
    assert_eq!(dig_dec, dig_a);

    // SyncSession repairs the stranded orphan on peer_a to bit-identical convergence.
    let cfg = SyncConfig::default();
    let (s1, _s2) = sync_bidirectional(&mut peer_a, &mut peer_b, &cfg).unwrap();
    assert!(!s1.in_sync);
    assert_eq!(peer_a, peer_b);
    assert_eq!(peer_a.text_string(&["alpha"]).as_deref(), Some("C"));
    assert!(
        peer_a
            .text_entry(&["alpha"])
            .unwrap()
            .orphan_context()
            .is_empty()
    );
}

#[test]
fn empty_text_shell_differences_are_not_in_sync_and_converge() {
    // Subcase A: Two DocMaps both with len() == 0, differing ONLY inside an empty text
    // shell (deleted tombstone vs pruned tombstone).
    let mut shell_a = DocMap::new();
    let d_ins = shell_a.text_insert(1, &["notes"], 0, 'x').unwrap();
    let d_del = shell_a.text_delete(&["notes"], 0).unwrap();

    let mut shell_b = DocMap::new();
    shell_b.join(&d_ins);
    shell_b.join(&d_del);
    let mut tr = DocStabilityTracker::new([1]);
    let rep = shell_b.stability_report(1);
    tr.observe_from(1, &rep, &shell_b);
    let _ = shell_b.compact_tombstones(&tr);

    assert!(shell_a.is_empty() && shell_b.is_empty());
    assert_eq!(shell_a.len(), 0);
    assert_eq!(shell_b.len(), 0);
    assert_ne!(
        shell_a.merkle_tree(4).unwrap().root(),
        shell_b.merkle_tree(4).unwrap().root()
    );

    let cfg = SyncConfig::default();
    let (s1, s2) = sync_bidirectional(&mut shell_a, &mut shell_b, &cfg).unwrap();
    assert!(!s1.in_sync);
    assert_eq!(shell_a, shell_b);
    assert_eq!(shell_a.tombstone_count(), 0);
    let _ = s2;

    // Subcase B: Stranded invisible live node inside an empty text!
    // Peer X has pruned parent (1,1) and stranded live child (3,1) -> visible len == 0!
    // Peer Y still holds deleted-not-pruned parent (1,1) and has NOT seen (3,1) -> visible len == 0!
    // Both appear completely empty (len() == 0), yet active_texts(b) MUST include empty shells
    // so Merkle detects the difference and SyncSession repairs (3,1) to visible "X" on both!
    let mut peer_x = DocMap::new();
    let mut peer_y = DocMap::new();
    let mut peer_z = DocMap::new();
    let dp = peer_x.text_insert(1, &["notes"], 0, 'P').unwrap();
    peer_y.join(&dp);
    peer_z.join(&dp);

    let dc = peer_z.text_insert(3, &["notes"], 1, 'X').unwrap();
    let d_del_p = peer_x.text_delete(&["notes"], 0).unwrap();
    peer_y.join(&d_del_p);

    let mut tr_xyz = DocStabilityTracker::new([1, 2, 3]);
    let rx = peer_x.stability_report(1);
    let mut ry = peer_x.stability_report(2);
    ry.replica = 2;
    let mut rz = peer_x.stability_report(3);
    rz.replica = 3;
    tr_xyz.observe_from(1, &rx, &peer_x);
    tr_xyz.observe_from(2, &ry, &peer_x);
    tr_xyz.observe_from(3, &rz, &peer_x);
    let _ = peer_x.compact_tombstones(&tr_xyz);
    peer_x.join(&dc);

    // BOTH peer_x and peer_y appear empty!
    assert!(peer_x.is_empty());
    assert!(peer_y.is_empty());
    assert_eq!(peer_x.text_string(&["notes"]), None);
    assert_eq!(peer_y.text_string(&["notes"]), None);
    assert!(
        !peer_x
            .text_entry(&["notes"])
            .unwrap()
            .orphan_context()
            .is_empty()
    );

    assert_ne!(
        peer_x.merkle_tree(4).unwrap().root(),
        peer_y.merkle_tree(4).unwrap().root()
    );

    let (st1, _st2) = sync_bidirectional(&mut peer_x, &mut peer_y, &cfg).unwrap();
    assert!(!st1.in_sync);
    assert_eq!(peer_x, peer_y);
    assert_eq!(peer_x.text_string(&["notes"]).as_deref(), Some("X"));
    assert_eq!(peer_y.text_string(&["notes"]).as_deref(), Some("X"));
}

#[test]
fn doc_merkle_leaf_matches_normative_preimage_byte_for_byte() {
    let mut doc = DocMap::new();
    let _ = doc.put_lww(1, &["meta"], b"v".to_vec(), 1).unwrap();
    let _ = doc.text_insert(2, &["a", "b"], 0, 'H').unwrap();
    let _ = doc.text_insert(3, &["empty"], 0, 'E').unwrap();
    let _ = doc.text_delete(&["empty"], 0).unwrap();

    let depth = 4u8;
    let tree = doc.merkle_tree(depth).unwrap();
    let dig = doc.digest();

    for b in 0u16..(1u16 << depth) {
        let mut h = Sha256::new();
        h.update(b"DCRD-M1-DOC-LEAF");
        h.update(&[WireTag::DocMap as u8, depth]);
        h.update(&b.to_le_bytes());

        let mut wf0 = WireWriter::new();
        dig.fields
            .ctx
            .filter_buckets(depth, &[b])
            .encode_body(&mut wf0)
            .unwrap();
        let mut wf1 = WireWriter::new();
        dig.fields
            .live
            .filter_buckets(depth, &[b])
            .encode_body(&mut wf1)
            .unwrap();
        h.update(&wf0.into_bytes());
        h.update(&wf1.into_bytes());

        let mut active: Vec<(&[&str], FugueDigest)> = Vec::new();
        let paths: [&[&str]; 2] = [&["a", "b"], &["empty"]];
        for (idx, segs) in paths.iter().enumerate() {
            let fd = Fugue::<char>::filter_digest_buckets(&dig.texts[idx].1, depth, &[b]);
            if !fd.is_empty() {
                active.push((*segs, fd));
            }
        }
        let mut wc = WireWriter::new();
        wc.write_usize(active.len()).unwrap();
        for (segs, fd) in &active {
            wc.write_usize(segs.len()).unwrap();
            for s in *segs {
                wc.write_str(s).unwrap();
            }
            fd.ctx.encode_body(&mut wc).unwrap();
            fd.deleted.encode_body(&mut wc).unwrap();
            fd.pruned.encode_body(&mut wc).unwrap();
            fd.cleared_ro.encode_body(&mut wc).unwrap();
            fd.orphans.encode_body(&mut wc).unwrap();
        }
        h.update(&wc.into_bytes());

        assert_eq!(tree.leaves()[usize::from(b)], h.finalize(), "bucket={b}");
    }
    let _ = bucket_of(1, depth);
}

#[test]
fn fugue_clear_forty_thousand_chars_resets_hint_and_matches_wire_rebuild() {
    let mut f = Fugue::<char>::new();
    let payload: Vec<char> = (0u32..40_000)
        .map(|i| char::from(b'a' + (i % 26) as u8))
        .collect();
    let _ = f.insert_slice(1, 0, &payload).unwrap();
    assert_eq!(f.len(), 40_000);

    let clear_delta = f.clear();
    assert!(f.is_empty());
    assert_eq!(f.tombstone_count(), 40_000);
    let rebuilt = Fugue::<char>::decode_from_slice(&f.encode_to_vec().unwrap()).unwrap();
    assert_eq!(f, rebuilt);
    assert_eq!(f.to_text(), rebuilt.to_text());

    // Subsequent insert, insert_slice, delete, and remote join must match wire rebuild every step.
    let _ = f.insert(1, 0, 'A').unwrap();
    let r1 = Fugue::<char>::decode_from_slice(&f.encode_to_vec().unwrap()).unwrap();
    assert_eq!(f.to_text(), r1.to_text());

    let _ = f.insert_slice(1, 1, &['B', 'C', 'D']).unwrap();
    let r2 = Fugue::<char>::decode_from_slice(&f.encode_to_vec().unwrap()).unwrap();
    assert_eq!(f.to_text(), r2.to_text());

    let _ = f.delete(1).unwrap();
    let r3 = Fugue::<char>::decode_from_slice(&f.encode_to_vec().unwrap()).unwrap();
    assert_eq!(f.to_text(), r3.to_text());
    assert_eq!(f.to_text(), "ACD");

    let mut remote = Fugue::<char>::new();
    let d_rem = remote.insert_slice(2, 0, &['X', 'Y']).unwrap();
    f.join(&d_rem);
    let r4 = Fugue::<char>::decode_from_slice(&f.encode_to_vec().unwrap()).unwrap();
    assert_eq!(f.to_text(), r4.to_text());

    // Applying clear_delta to a peer holding the original 40,000 chars clears it completely.
    let mut peer = Fugue::<char>::new();
    let _ = peer.insert_slice(1, 0, &payload).unwrap();
    peer.join(&clear_delta);
    assert!(peer.is_empty());
}

#[test]
fn docmap_multi_chunk_sync_and_adversarial_wire_rejection() {
    let mut a = DocMap::new();
    let mut b = DocMap::new();
    for i in 0u64..40 {
        let k = format!("k{i}");
        let _ = a
            .put_lww(1, &["kv", k.as_str()], vec![b'a'; 120], i)
            .unwrap();
        let _ = b.set_insert(2, &["tags"], &format!("tag-{i}")).unwrap();
    }
    let body: Vec<char> = vec!['m'; 200];
    let _ = a.text_insert_slice(1, &["body"], 0, &body).unwrap();
    let _ = b.text_insert_slice(2, &["notes"], 0, &['n'; 150]).unwrap();

    let cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
        ..SyncConfig::default()
    };
    let (s1, s2) = sync_bidirectional(&mut a, &mut b, &cfg).unwrap();
    assert!(s1.delta_chunks > 1);
    assert!(s2.delta_chunks > 1);
    assert_eq!(a, b);
    assert_eq!(a.encode_to_vec().unwrap(), b.encode_to_vec().unwrap());

    // Adversarial wire cases:
    let dot = Dot::new(1, 1).unwrap();
    let ctx = CausalContext::from_dot(dot);

    // 1. Set entry with non-zero timestamp rejected.
    let mut w_ts = WireWriter::begin(WireTag::DocMap).unwrap();
    ctx.encode_body(&mut w_ts).unwrap();
    w_ts.write_usize(1).unwrap();
    w_ts.write_bytes(b"s\x00\x00\x02elem").unwrap();
    w_ts.write_usize(1).unwrap();
    w_ts.write_dot(dot).unwrap();
    w_ts.write_u64(5).unwrap(); // invalid: Set timestamp must be 0
    w_ts.write_bytes(b"").unwrap();
    w_ts.write_usize(0).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&w_ts.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 2. Set entry with non-empty value rejected.
    let mut w_val = WireWriter::begin(WireTag::DocMap).unwrap();
    ctx.encode_body(&mut w_val).unwrap();
    w_val.write_usize(1).unwrap();
    w_val.write_bytes(b"s\x00\x00\x02elem").unwrap();
    w_val.write_usize(1).unwrap();
    w_val.write_dot(dot).unwrap();
    w_val.write_u64(0).unwrap();
    w_val.write_bytes(b"bad").unwrap(); // invalid: Set value must be empty
    w_val.write_usize(0).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&w_val.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 3. Invalid escape byte 0x00 0x02 in key rejected.
    let mut w_esc = WireWriter::begin(WireTag::DocMap).unwrap();
    ctx.encode_body(&mut w_esc).unwrap();
    w_esc.write_usize(1).unwrap();
    w_esc.write_bytes(b"a\x00\x02b\x00\x00\x01").unwrap();
    w_esc.write_usize(1).unwrap();
    w_esc.write_dot(dot).unwrap();
    w_esc.write_u64(1).unwrap();
    w_esc.write_bytes(b"v").unwrap();
    w_esc.write_usize(0).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&w_esc.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 4. Bottom text entry in DocMap rejected.
    let mut w_bot = WireWriter::begin(WireTag::DocMap).unwrap();
    CausalContext::new().encode_body(&mut w_bot).unwrap();
    w_bot.write_usize(0).unwrap();
    w_bot.write_usize(1).unwrap();
    w_bot.write_usize(1).unwrap();
    w_bot.write_str("t").unwrap();
    Fugue::<char>::bottom().encode_body(&mut w_bot).unwrap();
    assert_eq!(
        DocMap::decode_from_slice(&w_bot.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 5. DocDigest with invalid has_orphans == 2 or has_orphans == 1 with empty orphans rejected.
    for bad_flag in [2u8, 1u8] {
        let mut wd = WireWriter::begin(WireTag::DocDigest).unwrap();
        CausalContext::new().encode_body(&mut wd).unwrap();
        CausalContext::new().encode_body(&mut wd).unwrap();
        wd.write_usize(1).unwrap();
        wd.write_usize(1).unwrap();
        wd.write_str("t").unwrap();
        ctx.encode_body(&mut wd).unwrap();
        CausalContext::new().encode_body(&mut wd).unwrap();
        CausalContext::new().encode_body(&mut wd).unwrap();
        CausalContext::new().encode_body(&mut wd).unwrap();
        wd.write_u8(bad_flag).unwrap();
        if bad_flag == 1 {
            CausalContext::new().encode_body(&mut wd).unwrap(); // empty orphans!
        }
        assert_eq!(
            DocDigest::decode_from_slice(&wd.into_bytes()),
            Err(WireError::InvalidData)
        );
    }

    let _ = WireTag::DocStabilityReport;
}

#[test]
fn docmap_state_version_tracks_mutations_and_merkle_cache() {
    let mut doc = DocMap::new();
    let mut cache = MerkleCache::new();
    let v0 = doc.state_version();
    let _ = cache.get_or_build(&doc, 4).unwrap();
    let _ = cache.get_or_build(&doc, 4).unwrap();
    assert_eq!(cache.builds(), 1);
    assert_eq!(cache.hits(), 1);

    let _ = doc.put_lww(1, &["k"], b"v".to_vec(), 1).unwrap();
    let v1 = doc.state_version();
    assert_ne!(v0, v1);
    let _ = doc.set_insert(1, &["s"], "e").unwrap();
    let v2 = doc.state_version();
    assert_ne!(v1, v2);
    let _ = doc.set_remove(&["s"], "e").unwrap();
    let v3 = doc.state_version();
    assert_ne!(v2, v3);
    let _ = doc.text_insert(1, &["t"], 0, 'a').unwrap();
    let v4 = doc.state_version();
    assert_ne!(v3, v4);
    let _ = doc.text_delete(&["t"], 0).unwrap();
    let v5 = doc.state_version();
    assert_ne!(v4, v5);

    let mut tr = DocStabilityTracker::new([1]);
    let rep = doc.stability_report(1);
    tr.observe_from(1, &rep, &doc);
    let _ = doc.compact_tombstones(&tr);
    let v6 = doc.state_version();
    assert_ne!(v5, v6);

    let _ = cache.get_or_build(&doc, 4).unwrap();
    assert_eq!(cache.builds(), 2);

    let mut peer = DocMap::new();
    let d_peer = peer.put_lww(2, &["other"], b"x".to_vec(), 1).unwrap();
    doc.join(&d_peer);
    let v7 = doc.state_version();
    assert_ne!(v6, v7);
    let _ = doc.remove_path(&["other"]).unwrap();
    let v8 = doc.state_version();
    assert_ne!(v7, v8);
}

#[test]
fn docmap_set_add_wins_and_lww_tiebreak_across_nested_paths() {
    let mut peer_a = DocMap::new();
    let mut peer_b = DocMap::new();

    let d_init = peer_a.set_insert(1, &["app", "roles"], "admin").unwrap();
    peer_b.join(&d_init);

    // Concurrent remove vs add on ["app", "roles"] -> Add-Wins.
    let d_rem = peer_a.set_remove(&["app", "roles"], "admin").unwrap();
    let d_add = peer_b.set_insert(2, &["app", "roles"], "admin").unwrap();
    peer_a.join(&d_add);
    peer_b.join(&d_rem);
    assert_eq!(peer_a, peer_b);
    assert!(peer_a.set_contains(&["app", "roles"], "admin"));

    // Concurrent LWW writes with equal timestamp -> higher replica wins deterministically.
    let dl1 = peer_a
        .put_lww(1, &["app", "theme"], b"light".to_vec(), 50)
        .unwrap();
    let dl2 = peer_b
        .put_lww(2, &["app", "theme"], b"dark".to_vec(), 50)
        .unwrap();
    peer_a.join(&dl2);
    peer_b.join(&dl1);
    assert_eq!(peer_a, peer_b);
    assert_eq!(peer_a.get_lww(&["app", "theme"]), Some(b"dark".as_slice()));
}

#[test]
fn docmap_text_join_union_digests_and_reconstruct_are_linear_on_front_insert_order() {
    let n = 4_000usize;
    let mut base = DocMap::new();
    let mut front = DocMap::new();
    let mut back = DocMap::new();

    for i in 0..n {
        let p_base = format!("m_{i:05}");
        let p_front = format!("a_{i:05}");
        let p_back = format!("z_{i:05}");
        let _ = base.text_insert(1, &[&p_base], 0, 'x').unwrap();
        let _ = front.text_insert(2, &[&p_front], 0, 'a').unwrap();
        let _ = back.text_insert(3, &[&p_back], 0, 'z').unwrap();
    }

    // Join front-sorting texts vs append-sorting texts.
    let mut joined_front = base.clone();
    joined_front.join(&front);
    assert_eq!(joined_front.text_field_count(), 2 * n);
    assert_eq!(joined_front.text_string(&["a_00000"]).as_deref(), Some("a"));
    assert_eq!(joined_front.text_string(&["m_03999"]).as_deref(), Some("x"));

    let mut joined_back = base.clone();
    joined_back.join(&back);
    assert_eq!(joined_back.text_field_count(), 2 * n);
    assert_eq!(joined_back.text_string(&["z_03999"]).as_deref(), Some("z"));

    // Commutativity check: front.merged(&base) == base.merged(&front).
    let mut rev_join = front.clone();
    rev_join.join(&base);
    assert_eq!(joined_front, rev_join);

    // Linear union_digests with front-sorting paths matches full join digest.
    let d_base = base.digest();
    let d_front = front.digest();
    let u_ab = DocMap::union_digests(&d_base, &d_front);
    let u_ba = DocMap::union_digests(&d_front, &d_base);
    assert_eq!(u_ab, u_ba);
    assert_eq!(u_ab, joined_front.digest());

    // Linear reconstruct_peer_digest with front-sorting peer slice matches exact union.
    let depth = 4u8;
    let b2 = delta_crdt::bucket_of(2, depth);
    let slice = DocMap::filter_digest_buckets(&d_front, depth, &[b2]);
    let recon = base.reconstruct_peer_digest(depth, &[b2], slice.clone());
    let expected = DocMap::union_digests(
        &DocMap::exclude_digest_buckets(&d_base, depth, &[b2]),
        &slice,
    );
    assert_eq!(recon, expected);
    assert!(
        recon
            .texts
            .windows(2)
            .all(|w| w[0].0.as_slice() < w[1].0.as_slice()),
        "reconstructed text paths must remain strictly sorted"
    );
}

#[test]
fn escaped_mutators_reject_malformed_paths_and_invalid_utf8_without_mutation() {
    let mut doc = DocMap::new();
    let _ = doc.put_lww(1, &["live", "k"], b"v1".to_vec(), 1).unwrap();
    let _ = doc.set_insert(1, &["live", "s"], "ok").unwrap();
    let _ = doc.text_insert(1, &["live", "t"], 0, 'h').unwrap();

    let before = doc.clone();
    let before_ver = doc.state_version();

    // 17-segment escaped path (exceeds MAX_DOC_DEPTH = 16).
    let mut too_deep = Vec::new();
    for i in 0..17 {
        if i > 0 {
            too_deep.extend_from_slice(&[0x00, 0x01]);
        }
        too_deep.push(b'a');
    }
    too_deep.extend_from_slice(&[0x00, 0x00]);

    // 4097-byte escaped path (exceeds MAX_DOC_PATH_BYTES = 4096).
    let mut too_long = vec![b'a'; MAX_DOC_PATH_BYTES - 1];
    too_long.extend_from_slice(&[0x00, 0x00]);
    assert_eq!(too_long.len(), MAX_DOC_PATH_BYTES + 1);

    let malformed_paths: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("single nul", vec![0x00]),
        ("unterminated", b"ab".to_vec()),
        ("single byte unterminated", b"x".to_vec()),
        ("invalid escape", vec![b'a', 0x00, 0x02, 0x00, 0x00]),
        ("dangling escape", vec![b'a', 0x00]),
        ("trailing bytes", b"a\0\0extra".to_vec()),
        ("too deep", too_deep),
        ("too long", too_long),
        ("invalid utf8", vec![0xFF, 0x00, 0x00]),
        (
            "split multibyte around escaped nul",
            vec![0xC3, 0x00, 0xFF, 0xA9, 0x00, 0x00],
        ),
    ];

    for (label, bad) in &malformed_paths {
        assert!(
            doc.put_lww_escaped(2, bad, b"val".to_vec(), 2).is_err(),
            "put_lww_escaped accepted {label}"
        );
        assert!(
            doc.set_insert_escaped(2, bad, b"elem").is_err(),
            "set_insert_escaped accepted {label}"
        );
        assert!(
            doc.set_remove_escaped(bad, b"elem").is_err(),
            "set_remove_escaped accepted {label}"
        );
        assert!(
            doc.text_insert_escaped(2, bad.clone(), 0, &['a']).is_err(),
            "text_insert_escaped accepted {label}"
        );
        assert!(
            doc.text_delete_escaped(bad.clone(), 0).is_err(),
            "text_delete_escaped accepted {label}"
        );
        assert!(
            doc.remove_path_escaped(bad).is_err(),
            "remove_path_escaped accepted {label}"
        );
        assert_eq!(doc, before, "state mutated on {label}");
        assert_eq!(doc.state_version(), before_ver, "version bumped on {label}");
    }

    // Invalid UTF-8 Set elements rejected on valid escaped paths without mutation.
    assert_eq!(
        doc.set_insert_escaped(2, b"t\0\0", &[0xFF]),
        Err(DocError::InvalidUtf8)
    );
    assert_eq!(
        doc.set_remove_escaped(b"t\0\0", &[0x80, 0xFF]),
        Err(DocError::InvalidUtf8)
    );
    assert_eq!(doc, before);
    assert_eq!(doc.state_version(), before_ver);

    // Document remains wire-canonical and decodable.
    let enc = doc.encode_to_vec().unwrap();
    assert_eq!(DocMap::decode_from_slice(&enc).unwrap(), before);

    // Valid canonical escaped path with embedded NUL and UTF-8 succeeds and roundtrips.
    let valid_esc = b"a\0\xFFb\0\0";
    let _ = doc
        .put_lww_escaped(2, valid_esc, b"ok".to_vec(), 9)
        .unwrap();
    let _ = doc
        .set_insert_escaped(2, "€\0\0".as_bytes(), "λ".as_bytes())
        .unwrap();
    let enc2 = doc.encode_to_vec().unwrap();
    assert_eq!(DocMap::decode_from_slice(&enc2).unwrap(), doc);
    let _ = doc.remove_path_escaped(valid_esc).unwrap();
    assert!(doc.get_lww_escaped(valid_esc).is_none());
}
