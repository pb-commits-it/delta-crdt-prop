//! Integration tests for FIPS 180-4 SHA-256, injective `ContextMerkle` trees,
//! bounded dot-store sync, and the `SyncSession` wire protocol.

use delta_crdt::{
    AckSlice, AwOrSet, CausalContext, CausalDigest, DEFAULT_MAX_SESSION_SLICE_BYTES, DeltaCrdt,
    Dot, Fugue, FugueDigest, JoinSemilattice, LwwMap, MAX_NEGOTIATION_ROUNDS, MAX_WIRE_BYTES,
    MIN_SYNC_CHUNK_BYTES, MerkleCache, MvRegister, Sha256, Side, StabilityTracker, SyncConfig,
    SyncError, SyncFrame, SyncSession, SyncableCrdt, WireDecode, WireEncode, WireError, WireTag,
    WireWriter, bucket_of, route_key, sha256, sha256_hex, sync_bidirectional,
    sync_bidirectional_with_configs, sync_unidirectional, sync_unidirectional_with_configs,
};

#[test]
fn sha256_fips_180_4_vectors_and_streaming_equivalence() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        sha256_hex(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        ),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );

    let million_a = vec![b'a'; 1_000_000];
    assert_eq!(
        sha256_hex(&million_a),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );

    // Streaming updates across arbitrary block boundaries must match one-shot sha256.
    let sample: Vec<u8> = (0u16..300)
        .map(|i| (i.wrapping_mul(37) & 0xFF) as u8)
        .collect();
    let expected = sha256(&sample);
    for chunk_size in [1usize, 3, 7, 16, 55, 56, 63, 64, 65, 128, 300] {
        let mut h = Sha256::new();
        for piece in sample.chunks(chunk_size) {
            h.update(piece);
        }
        assert_eq!(h.finalize(), expected, "chunk_size={chunk_size}");
    }
}

#[test]
fn route_key_pinned_vectors_and_merkle_leaf_matches_encode_body() {
    // Pinned pure SplitMix64 finalizer (without state increment) vectors.
    assert_eq!(route_key(0), 0x0000_0000_0000_0000);
    assert_eq!(route_key(1), 0x5692_161d_100b_05e5);
    assert_eq!(route_key(2), 0xdbd2_3897_3a2b_148a);
    assert_eq!(route_key(42), 0xa759_ea27_d472_7622);
    assert_eq!(route_key(u64::MAX), 0xb4d0_55fc_f2cb_bd7b);

    assert_eq!(bucket_of(0, 8), 0);
    assert_eq!(bucket_of(1, 1), 0);
    assert_eq!(bucket_of(1, 4), 5);
    assert_eq!(bucket_of(1, 8), 0x56);
    assert_eq!(bucket_of(2, 1), 1);
    assert_eq!(bucket_of(2, 4), 13);
    assert_eq!(bucket_of(2, 8), 0xdb);
    assert_eq!(bucket_of(42, 8), 0xa7);
    assert_eq!(bucket_of(u64::MAX, 8), 0xb4);

    // Verify single-pass ContextMerkle leaf hashing matches explicit filter + WireWriter::encode_body.
    let mut set = AwOrSet::<String>::new();
    for r in 1u64..=64 {
        let _ = set.insert(r, format!("item-{r}")).unwrap();
    }
    let _ = set.remove("item-7");
    let _ = set.remove("item-33");

    let depth = 4u8;
    let tree = set.merkle_tree(depth).unwrap();
    let digest = set.digest();
    for b in 0u16..(1u16 << depth) {
        let c0 = digest.ctx.filter_buckets(depth, &[b]);
        let c1 = digest.live.filter_buckets(depth, &[b]);
        let mut w0 = WireWriter::new();
        c0.encode_body(&mut w0).unwrap();
        let mut w1 = WireWriter::new();
        c1.encode_body(&mut w1).unwrap();

        let mut h = Sha256::new();
        h.update(b"DCRD-M1-LEAF");
        h.update(&[WireTag::AwOrSet as u8, depth]);
        h.update(&b.to_le_bytes());
        h.update(&[2u8]);
        h.update(&w0.into_bytes());
        h.update(&w1.into_bytes());
        assert_eq!(tree.leaves()[usize::from(b)], h.finalize());
    }
}

#[test]
fn fugue_merkle_leaf_distinguishes_deleted_vs_cleared_ro_and_converges() {
    // Peer X holds dot (5, 1) in ctx & deleted with empty cleared_ro.
    // Peer Y holds dot (5, 1) in ctx & cleared_ro with empty deleted (still live).
    let dot = Dot::new(5, 1).unwrap();
    let ctx = CausalContext::from_dot(dot);

    let mut wx = WireWriter::begin(WireTag::Fugue).unwrap();
    ctx.encode_body(&mut wx).unwrap(); // ctx
    ctx.encode_body(&mut wx).unwrap(); // deleted
    CausalContext::new().encode_body(&mut wx).unwrap(); // pruned
    CausalContext::new().encode_body(&mut wx).unwrap(); // cleared_ro
    wx.write_usize(1).unwrap();
    wx.write_dot(dot).unwrap();
    wx.write_u8(0).unwrap(); // parent = None
    wx.write_u8(Side::Right as u8).unwrap();
    wx.write_u8(0).unwrap(); // right_origin = None
    wx.write_u8(0).unwrap(); // value = None (deleted)
    let mut peer_x = Fugue::<char>::decode_from_slice(&wx.into_bytes()).unwrap();

    let mut wy = WireWriter::begin(WireTag::Fugue).unwrap();
    ctx.encode_body(&mut wy).unwrap(); // ctx
    CausalContext::new().encode_body(&mut wy).unwrap(); // deleted
    CausalContext::new().encode_body(&mut wy).unwrap(); // pruned
    ctx.encode_body(&mut wy).unwrap(); // cleared_ro
    wy.write_usize(1).unwrap();
    wy.write_dot(dot).unwrap();
    wy.write_u8(0).unwrap(); // parent = None
    wy.write_u8(Side::Right as u8).unwrap();
    wy.write_u8(0).unwrap(); // right_origin = None
    wy.write_u8(1).unwrap(); // value = Some('a')
    wy.write_char('a').unwrap();
    let mut peer_y = Fugue::<char>::decode_from_slice(&wy.into_bytes()).unwrap();

    assert_eq!(peer_x.to_text(), "");
    assert_eq!(peer_y.to_text(), "a");

    let depth = 4;
    let mx = peer_x.merkle_tree(depth).unwrap();
    let my = peer_y.merkle_tree(depth).unwrap();
    let bucket = bucket_of(5, depth);
    assert_ne!(
        mx.leaves()[usize::from(bucket)],
        my.leaves()[usize::from(bucket)]
    );
    assert_ne!(mx.root(), my.root());

    let cfg = SyncConfig {
        depth,
        ..SyncConfig::default()
    };
    let (s1, _s2) = sync_bidirectional(&mut peer_x, &mut peer_y, &cfg).unwrap();
    assert!(!s1.in_sync);
    assert_eq!(peer_x, peer_y);
    assert_eq!(
        peer_x.encode_to_vec().unwrap(),
        peer_y.encode_to_vec().unwrap()
    );
    assert_eq!(peer_x.to_text(), "");
}

#[test]
fn fast_path_in_sync_ten_thousand_spread_replicas() {
    let mut a = AwOrSet::<String>::new();
    for i in 0u64..10_000 {
        let replica = route_key(i + 1);
        let _ = a.insert(replica, format!("k{i}")).unwrap();
    }
    let mut b = a.clone();

    let full_digest_len = a.digest().encode_to_vec().unwrap().len();
    assert!(
        full_digest_len > 100 * 1024,
        "full digest was {full_digest_len} B"
    );
    assert_eq!(full_digest_len, 249_936);

    let cfg = SyncConfig {
        depth: 8,
        max_chunk_bytes: 512 * 1024,
        ..SyncConfig::default()
    };
    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg).unwrap();
    let mut resp = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();

    let hello = init.start(&a).unwrap();
    let hello_bytes = hello.encode_to_vec().unwrap();
    assert!(hello_bytes.len() <= 48, "Hello was {} B", hello_bytes.len());
    assert_eq!(hello_bytes.len(), 44);

    let reply = resp
        .step(&mut b, &SyncFrame::decode_from_slice(&hello_bytes).unwrap())
        .unwrap()
        .unwrap();
    let reply_bytes = reply.encode_to_vec().unwrap();
    assert!(
        reply_bytes.len() <= 48,
        "InSync was {} B",
        reply_bytes.len()
    );
    assert_eq!(reply_bytes.len(), 40);

    let done = init
        .step_initiator(&a, &SyncFrame::decode_from_slice(&reply_bytes).unwrap())
        .unwrap();
    assert!(done.is_none());
    assert!(init.is_done() && resp.is_done());
    assert!(init.in_sync_fast_path() && resp.in_sync_fast_path());
}

#[test]
fn selective_four_ary_descent_exceeds_ninety_percent_wire_reduction() {
    let mut a = AwOrSet::<String>::new();
    for r in 1u64..=1_024 {
        let _ = a.insert(r, format!("e{r}")).unwrap();
    }
    let mut b = a.clone();
    // Diverge on a single replica.
    let _ = a.insert(42, "fresh-from-42".to_string()).unwrap();

    let full_digest_len = b.digest().encode_to_vec().unwrap().len();
    assert_eq!(full_digest_len, 9_996);

    let cfg = SyncConfig {
        depth: 8,
        max_chunk_bytes: 512 * 1024,
        ..SyncConfig::default()
    };
    let stats = sync_unidirectional(&a, &mut b, &cfg).unwrap();
    assert!(!stats.in_sync);
    assert_eq!(a, b);
    assert_eq!(stats.slice_frames, 1);
    // Total protocol wire bytes must achieve > 90% reduction vs full digest.
    assert!(
        stats.wire_bytes * 10 < full_digest_len,
        "wire_bytes={} vs full_digest={}",
        stats.wire_bytes,
        full_digest_len
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn bidirectional_sync_all_four_crdts_and_bounded_dot_store_deltas() {
    let cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        ..SyncConfig::default()
    };

    // 1. AwOrSet with concurrent adds + observed-remove deletions + bounded delta_since_bounded.
    let mut s_a = AwOrSet::<String>::new();
    let mut s_b = AwOrSet::<String>::new();
    for i in 0u64..60 {
        let d = s_a.insert(1, format!("a-{i}")).unwrap();
        if i % 2 == 0 {
            s_b.join(&d);
        }
    }
    let _ = s_a.remove("a-0");
    let _ = s_a.remove("a-4");
    for i in 0u64..40 {
        let _ = s_b.insert(2, format!("b-{i}")).unwrap();
    }
    // Direct bounded chunk test on AwOrSet::delta_since_bounded.
    let mut s_chunk_target = s_b.clone();
    let mut chunks = 0usize;
    loop {
        let (delta, complete) =
            s_a.delta_since_bounded(&s_chunk_target.digest(), 512, |e| e.len() + 96);
        s_chunk_target.join(&delta);
        chunks += 1;
        if complete {
            break;
        }
        assert!(chunks < 200);
    }
    assert!(chunks > 1);
    assert_eq!(s_chunk_target, s_a.merged(&s_b));

    let _ = sync_bidirectional(&mut s_a, &mut s_b, &cfg).unwrap();
    assert_eq!(s_a, s_b);
    assert!(!s_a.contains("a-0"));
    assert!(s_a.contains("a-1"));
    assert!(s_a.contains("b-39"));

    // 2. MvRegister with concurrent writes, clear, and bounded delta_since_bounded.
    let mut m_a = MvRegister::<String>::new();
    let mut m_b = MvRegister::<String>::new();
    for r in 1u64..=30 {
        let d = m_a.write(r, format!("val-a-{r}")).unwrap();
        if r <= 5 {
            m_b.join(&d);
        }
    }
    let _ = m_b.clear();
    for r in 31u64..=45 {
        let _ = m_b.write(r, format!("val-b-{r}")).unwrap();
    }
    let mut m_chunk_target = m_b.clone();
    let mut m_chunks = 0usize;
    loop {
        let (delta, complete) =
            m_a.delta_since_bounded(&m_chunk_target.digest(), 400, |v| v.len() + 96);
        m_chunk_target.join(&delta);
        m_chunks += 1;
        if complete {
            break;
        }
        assert!(m_chunks < 200);
    }
    assert!(m_chunks > 1);
    assert_eq!(m_chunk_target, m_a.merged(&m_b));

    let _ = sync_bidirectional(&mut m_a, &mut m_b, &cfg).unwrap();
    assert_eq!(m_a, m_b);

    // 3. LwwMap with concurrent ties + observed-remove.
    let mut l_a = LwwMap::<String, String>::new();
    let mut l_b = LwwMap::<String, String>::new();
    for i in 0u64..50 {
        let d = l_a
            .put(1, format!("k-{i}"), format!("va-{i}"), 100 + i)
            .unwrap();
        if i % 3 == 0 {
            l_b.join(&d);
        }
    }
    let _ = l_a.remove("k-0");
    for i in 0u64..50 {
        let _ = l_b
            .put(2, format!("k-{i}"), format!("vb-{i}"), 100 + i)
            .unwrap();
    }
    let _ = sync_bidirectional(&mut l_a, &mut l_b, &cfg).unwrap();
    assert_eq!(l_a, l_b);

    // 4. Fugue with asymmetric GC and stranded-orphan repair.
    let mut f_a = Fugue::<char>::new();
    let mut f_b = Fugue::<char>::new();
    let mut f_c = Fugue::<char>::new();
    for (idx, ch) in "hello".chars().enumerate() {
        let d = f_a.insert(1, idx, ch).unwrap();
        f_b.join(&d);
        f_c.join(&d);
    }
    // Replica 3 inserts child '!' after 'o' while partitioned from GC.
    let child_delta = f_c.insert(3, 5, '!').unwrap();
    // Replica 1 deletes 'o', gossips stability with replica 2 (and lying replica 3) to prune 'o'.
    let del_o = f_a.delete(4).unwrap();
    f_b.join(&del_o);
    let mut tr = StabilityTracker::new([1, 2, 3]);
    let rep1 = f_a.stability_report(1);
    let rep2 = f_b.stability_report(2);
    let mut lie3 = f_a.stability_report(3);
    lie3.replica = 3;
    tr.observe_from(1, &rep1);
    tr.observe_from(2, &rep2);
    tr.observe_from(3, &lie3);
    let gc_delta = f_a.compact_tombstones(&tr);
    assert!(!gc_delta.is_bottom());
    // Replica 1 receives child after pruning 'o', so '!' becomes stranded on f_a.
    f_a.join(&child_delta);
    assert!(!f_a.orphan_context().is_empty());
    // Replica 2 still holds 'o' and receives child_delta (not stranded on f_b).
    f_b.join(&child_delta);
    assert!(f_b.orphan_context().is_empty());

    let _ = sync_bidirectional(&mut f_a, &mut f_b, &cfg).unwrap();
    assert_eq!(f_a, f_b);
    assert!(f_a.orphan_context().is_empty());
    assert_eq!(f_a.to_text(), "hell!");
}

#[test]
fn large_fugue_multi_chunk_continuation_exceeds_negotiation_cap() {
    let mut sender = Fugue::<char>::new();
    let chars: Vec<char> = (0u32..3_500)
        .map(|i| char::from(b'a' + (i % 26) as u8))
        .collect();
    let _ = sender.insert_slice(1, 0, &chars).unwrap();

    let mut receiver = Fugue::<char>::new();
    let cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        ..SyncConfig::default()
    };

    let mut init = SyncSession::<Fugue<char>>::new_initiator(cfg).unwrap();
    let mut resp = SyncSession::<Fugue<char>>::new_responder(cfg).unwrap();
    let mut cur = init.start(&sender).unwrap();
    let mut to_resp = true;
    loop {
        let raw = cur.encode_to_vec().unwrap();
        assert!(
            raw.len() <= cfg.max_chunk_bytes,
            "frame exceeded max_chunk_bytes: {} > {}",
            raw.len(),
            cfg.max_chunk_bytes
        );
        let decoded = SyncFrame::decode_from_slice(&raw).unwrap();
        let next = if to_resp {
            resp.step(&mut receiver, &decoded).unwrap()
        } else {
            init.step_initiator(&sender, &decoded).unwrap()
        };
        to_resp = !to_resp;
        match next {
            Some(f) => cur = f,
            None => break,
        }
    }

    assert!(init.is_done() && resp.is_done());
    assert!(
        init.delta_chunks() > MAX_NEGOTIATION_ROUNDS as usize,
        "expected > {} chunks, got {}",
        MAX_NEGOTIATION_ROUNDS,
        init.delta_chunks()
    );
    assert!(init.delta_chunks() > 100);
    assert_eq!(sender, receiver);
    assert_eq!(
        sender.encode_to_vec().unwrap(),
        receiver.encode_to_vec().unwrap()
    );
}

#[test]
fn forged_ack_root_hash_and_stalled_peer_fail_closed() {
    let mut sender = Fugue::<char>::new();
    let chars: Vec<char> = vec!['x'; 200];
    let _ = sender.insert_slice(1, 0, &chars).unwrap();
    let mut receiver = Fugue::<char>::new();

    let cfg = SyncConfig {
        depth: 2,
        max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
        ..SyncConfig::default()
    };

    // Advance up to first DeltaChunk (complete == false) and Responder's Ack.
    let mut init = SyncSession::<Fugue<char>>::new_initiator(cfg).unwrap();
    let mut resp = SyncSession::<Fugue<char>>::new_responder(cfg).unwrap();
    let mut cur = init.start(&sender).unwrap();
    let mut to_resp = true;
    let ack_frame = loop {
        let next = if to_resp {
            resp.step(&mut receiver, &cur).unwrap()
        } else {
            init.step_initiator(&sender, &cur).unwrap()
        };
        to_resp = !to_resp;
        let frame = next.unwrap();
        if matches!(frame, SyncFrame::Ack { slice: Some(_), .. }) {
            break frame;
        }
        cur = frame;
    };

    // Case 1: Forged Ack.root_hash triggers DigestRootMismatch.
    let mut init_forged = init.clone();
    let mut forged = ack_frame.clone();
    if let SyncFrame::Ack {
        ref mut root_hash, ..
    } = forged
    {
        root_hash[0] ^= 0xFF;
    }
    assert_eq!(
        init_forged.step_initiator(&sender, &forged),
        Err(SyncError::DigestRootMismatch)
    );

    // Case 2: Stalled peer returning no slice on non-final chunk triggers NoProgress.
    let mut init_no_slice = init.clone();
    let stalled_empty = match &ack_frame {
        SyncFrame::Ack {
            target,
            seq,
            root_hash,
            ..
        } => SyncFrame::Ack {
            target: *target,
            seq: *seq,
            root_hash: *root_hash,
            slice: None,
        },
        _ => panic!("expected Ack"),
    };
    assert_eq!(
        init_no_slice.step_initiator(&sender, &stalled_empty),
        Err(SyncError::NoProgress)
    );

    // Case 3: Stalled peer returning unchanged digest slice triggers NoProgress.
    let mut init_same = init;
    let empty_digest_bytes = FugueDigest::default().encode_to_vec().unwrap();
    let stalled_same = match &ack_frame {
        SyncFrame::Ack {
            target,
            seq,
            root_hash,
            slice: Some(s),
        } => SyncFrame::Ack {
            target: *target,
            seq: *seq,
            root_hash: *root_hash,
            slice: Some(AckSlice {
                depth: s.depth,
                more_batches: false,
                more_parts: false,
                buckets: s.buckets.clone(),
                digest_bytes: empty_digest_bytes,
            }),
        },
        _ => panic!("expected Ack with slice"),
    };
    assert_eq!(
        init_same.step_initiator(&sender, &stalled_same),
        Err(SyncError::NoProgress)
    );
}

#[test]
fn multi_frame_digest_slice_over_one_mib_multi_bucket_and_single_bucket_multi_part() {
    // 100,000 live sequential replicas produce a full CausalDigest > 1.1 MiB (1,166,992 B).
    let ranges: Vec<Dot> = (1u64..=100_000).map(|r| Dot::new(r, 1).unwrap()).collect();
    let ctx = CausalContext::from_sorted_dots(&ranges).unwrap();
    let mut w = WireWriter::begin(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(1).unwrap();
    w.write_str("anchor").unwrap();
    w.write_usize(ranges.len()).unwrap();
    for &dot in &ranges {
        w.write_dot(dot).unwrap();
    }
    let base = AwOrSet::<String>::decode_from_slice(&w.into_bytes()).unwrap();
    let full_digest_len = base.digest().encode_to_vec().unwrap().len();
    assert_eq!(full_digest_len, 1_166_992);
    assert!(
        full_digest_len > 1_100_000,
        "expected > 1.1 MiB digest, got {full_digest_len}"
    );

    // Subtest A: multi-bucket split at depth = 4 with 256 KiB chunk cap.
    let mut sender_a = AwOrSet::<String>::new();
    let _ = sender_a.insert(999_999, "from-sender".to_string()).unwrap();
    let mut receiver_a = base.clone();
    let cfg_multi_bucket = SyncConfig {
        depth: 4,
        max_chunk_bytes: 256 * 1024,
        ..SyncConfig::default()
    };
    let stats_a = sync_unidirectional(&sender_a, &mut receiver_a, &cfg_multi_bucket).unwrap();
    assert!(stats_a.slice_frames > 1);
    assert_eq!(receiver_a, base.merged(&sender_a));

    // Subtest B: single-bucket multi-part split at depth = 1 with 256 KiB chunk cap
    // (each of the 2 buckets is ~580 KiB > 256 KiB).
    let mut sender_b = AwOrSet::<String>::new();
    let _ = sender_b.insert(999_999, "from-sender".to_string()).unwrap();
    let mut receiver_b = base.clone();
    let cfg_multi_part = SyncConfig {
        depth: 1,
        max_chunk_bytes: 256 * 1024,
        ..SyncConfig::default()
    };
    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg_multi_part).unwrap();
    let mut resp = SyncSession::<AwOrSet<String>>::new_responder(cfg_multi_part).unwrap();
    let mut cur = init.start(&sender_b).unwrap();
    let mut to_resp = true;
    let mut saw_multi_part = false;
    loop {
        let raw = cur.encode_to_vec().unwrap();
        assert!(raw.len() <= cfg_multi_part.max_chunk_bytes);
        if matches!(
            cur,
            SyncFrame::DigestSlice {
                more_parts: true,
                ..
            }
        ) {
            saw_multi_part = true;
        }
        let decoded = SyncFrame::decode_from_slice(&raw).unwrap();
        let next = if to_resp {
            resp.step(&mut receiver_b, &decoded).unwrap()
        } else {
            init.step_initiator(&sender_b, &decoded).unwrap()
        };
        to_resp = !to_resp;
        match next {
            Some(f) => cur = f,
            None => break,
        }
    }
    assert!(saw_multi_part);
    assert!(init.slice_frames() > 2);
    assert_eq!(receiver_b, base.merged(&sender_b));
}

#[test]
fn minimum_chunk_size_1024_multi_part_slice_converges_and_rejects_empty_non_final_part() {
    // Receiver has 10,000 replicas (~100 KiB digest) so at depth = 1 and max_chunk_bytes = 1024,
    // a single bucket splits into > 64 parts (exceeding MAX_NEGOTIATION_ROUNDS) and must still finish!
    let dots: Vec<Dot> = (1u64..=10_000).map(|r| Dot::new(r, 1).unwrap()).collect();
    let ctx = CausalContext::from_sorted_dots(&dots).unwrap();
    let mut w = WireWriter::begin(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(0).unwrap();
    let mut receiver = AwOrSet::<String>::decode_from_slice(&w.into_bytes()).unwrap();

    let mut sender = AwOrSet::<String>::new();
    for i in 0..30 {
        let _ = sender.insert(50_000, format!("msg-{i}")).unwrap();
    }

    let cfg = SyncConfig {
        depth: 1,
        max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
        ..SyncConfig::default()
    };
    let expected = receiver.merged(&sender);

    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg).unwrap();
    let mut resp = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
    let mut cur = init.start(&sender).unwrap();
    let mut to_resp = true;
    let mut saw_pull_slice = false;
    loop {
        let raw = cur.encode_to_vec().unwrap();
        assert!(
            raw.len() <= MIN_SYNC_CHUNK_BYTES,
            "frame {} B exceeded MIN_SYNC_CHUNK_BYTES (1024 B)",
            raw.len()
        );
        if matches!(cur, SyncFrame::PullSlice { .. }) {
            saw_pull_slice = true;
        }
        let decoded = SyncFrame::decode_from_slice(&raw).unwrap();
        let next = if to_resp {
            resp.step(&mut receiver, &decoded).unwrap()
        } else {
            init.step_initiator(&sender, &decoded).unwrap()
        };
        to_resp = !to_resp;
        match next {
            Some(f) => cur = f,
            None => break,
        }
    }
    assert!(saw_pull_slice);
    assert!(
        init.slice_frames() > MAX_NEGOTIATION_ROUNDS as usize,
        "expected > {} slice parts at 1024 B chunks, got {}",
        MAX_NEGOTIATION_ROUNDS,
        init.slice_frames()
    );
    assert_eq!(receiver, expected);

    // Non-final DigestSlice part with empty digest_bytes must fail closed as ProtocolViolation.
    let mut init2 = SyncSession::<AwOrSet<String>>::new_initiator(cfg).unwrap();
    let mut resp2 = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
    let mut recv2 = receiver.clone();
    let hello = init2.start(&sender).unwrap();
    let probe = resp2.step(&mut recv2, &hello).unwrap().unwrap();
    let _req = init2.step_initiator(&sender, &probe).unwrap().unwrap();
    let empty_part = SyncFrame::DigestSlice {
        target: WireTag::AwOrSet,
        depth: 1,
        root_hash: recv2.merkle_tree(1).unwrap().root(),
        more_batches: false,
        more_parts: true,
        part: 0,
        buckets: vec![0],
        digest_bytes: Vec::new(),
    };
    let wire = empty_part.encode_to_vec().unwrap();
    let decoded = SyncFrame::decode_from_slice(&wire).unwrap();
    assert_eq!(
        init2.step_initiator(&sender, &decoded),
        Err(SyncError::ProtocolViolation)
    );
}

#[test]
fn touched_buckets_includes_cross_bucket_newly_stranded_orphan_without_renegotiation() {
    // Pick two replicas in DISTINCT buckets at depth = 4.
    let depth = 4u8;
    let rep_parent = 1u64;
    let mut rep_child = 2u64;
    while bucket_of(rep_child, depth) == bucket_of(rep_parent, depth) {
        rep_child += 1;
    }
    assert_ne!(bucket_of(rep_parent, depth), bucket_of(rep_child, depth));

    // Origin doc has parent node P (from rep_parent) and child node C (from rep_child).
    let mut origin = Fugue::<char>::new();
    let d_parent = origin.insert(rep_parent, 0, 'P').unwrap();
    let d_child = origin.insert(rep_child, 1, 'C').unwrap();
    let mut sender = origin.clone();

    // Receiver has ONLY the buffered child C (has NOT received parent P yet, so C is not stranded yet!).
    let mut receiver = Fugue::<char>::new();
    receiver.join(&d_child);
    assert!(receiver.orphan_context().is_empty());

    // Sender deletes P and prunes P via 2-round stability (re-parenting C to root),
    // PLUS inserts enough extra characters from rep_parent to force multiple DeltaChunks at 1024 B!
    let _ = sender.delete(0).unwrap();
    let mut tr = StabilityTracker::new([rep_parent, rep_child]);
    let rep_p = sender.stability_report(rep_parent);
    let mut rep_c = sender.stability_report(rep_child);
    rep_c.replica = rep_child;
    tr.observe_from(rep_parent, &rep_p);
    tr.observe_from(rep_child, &rep_c);
    let gc = sender.compact_tombstones(&tr);
    assert!(!gc.is_bottom());
    assert!(
        sender
            .pruned_context()
            .contains(Dot::new(rep_parent, 1).unwrap())
    );
    assert!(sender.orphan_context().is_empty());
    // Add 40 extra chars from rep_parent so chunk 1 delivers pruned P first while C's re-parented
    // copy or later nodes spill into chunk 2 (forcing Ack with touched_buckets!).
    let pad: Vec<char> = vec!['z'; 40];
    let _ = sender.insert_slice(rep_parent, 1, &pad).unwrap();
    let _ = d_parent;

    // Run ONE single SyncSession at max_chunk_bytes = 1024; must converge with ZERO DigestRootMismatch!
    let cfg = SyncConfig {
        depth,
        max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
        ..SyncConfig::default()
    };
    let stats = sync_unidirectional(&sender, &mut receiver, &cfg).unwrap();
    assert!(stats.delta_chunks > 1, "expected multi-chunk transfer");
    assert_eq!(receiver, sender.merged(&receiver));
    assert_eq!(receiver, sender);
    assert!(receiver.orphan_context().is_empty());
    assert!(receiver.to_text().starts_with('C'));
}

#[test]
#[allow(clippy::too_many_lines)]
fn slice_validation_and_adversarial_frames_fail_closed_without_mutating_state() {
    let depth = 4u8;
    let cfg = SyncConfig {
        depth,
        max_chunk_bytes: 4096,
        ..SyncConfig::default()
    };
    let mut sender = AwOrSet::<String>::new();
    let _ = sender.insert(1, "s1".to_string()).unwrap();
    let mut receiver = AwOrSet::<String>::new();
    let _ = receiver.insert(2, "r2".to_string()).unwrap();
    let snapshot_before = receiver.clone();

    // 1. Out-of-bucket replica inside DigestSlice -> InvalidSlice.
    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg).unwrap();
    let mut resp = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
    let hello = init.start(&sender).unwrap();
    let p2 = resp.step(&mut receiver, &hello).unwrap().unwrap();
    let p4 = init.step_initiator(&sender, &p2).unwrap().unwrap();
    let _real_slice = resp.step(&mut receiver, &p4).unwrap().unwrap();

    // Pick a bucket b != bucket_of(2, depth), but place replica 2's digest inside it.
    let real_b = bucket_of(2, depth);
    let wrong_b = (real_b + 1) % (1u16 << depth);
    let mut init_bad_slice =
        SyncSession::<AwOrSet<String>>::new_initiator(SyncConfig { depth: 1, ..cfg }).unwrap();
    let mut resp_d1 =
        SyncSession::<AwOrSet<String>>::new_responder(SyncConfig { depth: 1, ..cfg }).unwrap();
    let h1 = init_bad_slice.start(&sender).unwrap();
    let pr1 = resp_d1.step(&mut receiver, &h1).unwrap().unwrap();
    let _rq1 = init_bad_slice
        .step_initiator(&sender, &pr1)
        .unwrap()
        .unwrap();
    let b_of_2_d1 = bucket_of(2, 1);
    let wrong_d1 = 1 - b_of_2_d1;
    let bad_slice = SyncFrame::DigestSlice {
        target: WireTag::AwOrSet,
        depth: 1,
        root_hash: receiver.merkle_tree(1).unwrap().root(),
        more_batches: false,
        more_parts: false,
        part: 0,
        buckets: vec![wrong_d1],
        digest_bytes: receiver.digest().encode_to_vec().unwrap(),
    };
    assert_eq!(
        init_bad_slice.step_initiator(&sender, &bad_slice),
        Err(SyncError::InvalidSlice)
    );
    let _ = wrong_b;

    // 2. Wrong target tag -> TagMismatch.
    let mut resp_tag = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
    let wrong_tag = SyncFrame::Hello {
        target: WireTag::Fugue,
        depth: 4,
        root_hash: [0u8; 32],
        max_chunk_bytes: 4096,
    };
    assert_eq!(
        resp_tag.step(&mut receiver, &wrong_tag),
        Err(SyncError::TagMismatch)
    );

    // 3. Invalid depths 0 and 9 and invalid chunk sizes fail closed on both decode and session.
    for bad_depth in [0u8, 9u8] {
        let f = SyncFrame::Hello {
            target: WireTag::AwOrSet,
            depth: bad_depth,
            root_hash: [0u8; 32],
            max_chunk_bytes: 4096,
        };
        assert_eq!(f.encode_to_vec(), Err(WireError::InvalidData));
        let mut r = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
        assert_eq!(r.step(&mut receiver, &f), Err(SyncError::InvalidDepth));
    }
    let bad_chunk = SyncFrame::Hello {
        target: WireTag::AwOrSet,
        depth: 4,
        root_hash: [0u8; 32],
        max_chunk_bytes: 512,
    };
    assert_eq!(bad_chunk.encode_to_vec(), Err(WireError::InvalidData));
    let mut r_chunk = SyncSession::<AwOrSet<String>>::new_responder(cfg).unwrap();
    assert_eq!(
        r_chunk.step(&mut receiver, &bad_chunk),
        Err(SyncError::InvalidChunkSize)
    );

    // 4. Duplicate / unsorted Probe entries and RequestSlice buckets fail decode.
    let mut w_dup_probe = WireWriter::begin(WireTag::SyncFrame).unwrap();
    w_dup_probe.write_u8(0x03).unwrap();
    w_dup_probe.write_u8(WireTag::AwOrSet as u8).unwrap();
    w_dup_probe.write_u8(2).unwrap();
    w_dup_probe.write_usize(2).unwrap();
    w_dup_probe.write_u64(1).unwrap();
    w_dup_probe.write_raw_bytes(&[0u8; 32]).unwrap();
    w_dup_probe.write_u64(1).unwrap();
    w_dup_probe.write_raw_bytes(&[0u8; 32]).unwrap();
    assert_eq!(
        SyncFrame::decode_from_slice(&w_dup_probe.into_bytes()),
        Err(WireError::InvalidData)
    );

    let mut w_unsorted_req = WireWriter::begin(WireTag::SyncFrame).unwrap();
    w_unsorted_req.write_u8(0x04).unwrap();
    w_unsorted_req.write_u8(WireTag::AwOrSet as u8).unwrap();
    w_unsorted_req.write_u8(2).unwrap();
    w_unsorted_req.write_usize(2).unwrap();
    w_unsorted_req.write_u64(2).unwrap();
    w_unsorted_req.write_u64(1).unwrap();
    assert_eq!(
        SyncFrame::decode_from_slice(&w_unsorted_req.into_bytes()),
        Err(WireError::InvalidData)
    );

    // 5. Out-of-order DeltaChunk seq and bottom non-final DeltaChunk fail closed leaving state untouched.
    let out_of_order = SyncFrame::DeltaChunk {
        target: WireTag::AwOrSet,
        seq: 2,
        complete: true,
        delta_bytes: sender.encode_to_vec().unwrap(),
    };
    assert_eq!(
        resp.step(&mut receiver, &out_of_order),
        Err(SyncError::ProtocolViolation)
    );
    let bottom_non_final = SyncFrame::DeltaChunk {
        target: WireTag::AwOrSet,
        seq: 1,
        complete: false,
        delta_bytes: AwOrSet::<String>::bottom().encode_to_vec().unwrap(),
    };
    assert_eq!(
        resp.step(&mut receiver, &bottom_non_final),
        Err(SyncError::ProtocolViolation)
    );
    assert_eq!(receiver, snapshot_before);
}

#[test]
fn merkle_cache_tracks_state_version_and_rate_limits_hello_and_negotiation() {
    // 1. Verify state_version bumps on insert, delete/remove, clear, GC, and join.
    let mut set = AwOrSet::<String>::new();
    let v0 = set.state_version();
    let d_ins = set.insert(1, "x".to_string()).unwrap();
    let v1 = set.state_version();
    assert_ne!(v0, v1);
    let _ = set.remove("x");
    let v2 = set.state_version();
    assert_ne!(v1, v2);
    let mut peer_set = AwOrSet::<String>::new();
    let d_peer = peer_set.insert(2, "y".to_string()).unwrap();
    set.join(&d_ins);
    set.join(&d_peer);
    let v3 = set.state_version();
    assert_ne!(v2, v3);
    let _ = set.clear();
    let v4 = set.state_version();
    assert_ne!(v3, v4);

    let mut fugue = Fugue::<char>::new();
    let fv0 = fugue.state_version();
    let _ = fugue.insert(1, 0, 'a').unwrap();
    let fv1 = fugue.state_version();
    let _ = fugue.delete(0).unwrap();
    let fv2 = fugue.state_version();
    let mut tr = StabilityTracker::new([1]);
    let stab_report = fugue.stability_report(1);
    tr.observe_from(1, &stab_report);
    let _ = fugue.compact_tombstones(&tr);
    let fv3 = fugue.state_version();
    assert!(fv0 != fv1 && fv1 != fv2 && fv2 != fv3);

    // 2. MerkleCache serves repeated Hellos without rebuilding until state mutates.
    let mut cache = MerkleCache::new();
    let cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        max_hellos_per_session: 3,
        ..SyncConfig::default()
    };
    let mut responder = SyncSession::<Fugue<char>>::new_responder(cfg).unwrap();
    let hello = SyncFrame::Hello {
        target: WireTag::Fugue,
        depth: 4,
        root_hash: fugue.merkle_tree(4).unwrap().root(),
        max_chunk_bytes: 4096,
    };
    for _ in 0..3 {
        let reply = responder
            .step_with_cache(&mut fugue, &hello, &mut cache)
            .unwrap();
        assert!(matches!(reply, Some(SyncFrame::InSync { .. })));
    }
    assert_eq!(cache.builds(), 1);
    assert_eq!(cache.hits(), 2);

    // 4th Hello trips RateLimited.
    assert_eq!(
        responder.step_with_cache(&mut fugue, &hello, &mut cache),
        Err(SyncError::RateLimited)
    );

    // Mutating state invalidates cache automatically on next get_or_build.
    let _ = fugue.insert(1, 0, 'b').unwrap();
    let _ = cache.get_or_build(&fugue, 4).unwrap();
    assert_eq!(cache.builds(), 2);

    // 3. Repeated renegotiation rounds exhaust MAX_NEGOTIATION_ROUNDS.
    let cfg_neg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        max_hellos_per_session: MAX_NEGOTIATION_ROUNDS + 10,
        ..SyncConfig::default()
    };
    let mut resp_neg = SyncSession::<Fugue<char>>::new_responder(cfg_neg).unwrap();
    for _ in 0..MAX_NEGOTIATION_ROUNDS {
        resp_neg
            .step_with_cache(&mut fugue, &hello, &mut cache)
            .unwrap();
    }
    assert_eq!(
        resp_neg.step_with_cache(&mut fugue, &hello, &mut cache),
        Err(SyncError::NegotiationLimitExceeded)
    );
}

#[test]
fn pull_slice_variant_wire_roundtrip_and_all_depths_one_through_eight() {
    let pull = SyncFrame::PullSlice {
        target: WireTag::LwwMap,
        next_part: 7,
        root_hash: [0xAB; 32],
    };
    let bytes = pull.encode_to_vec().unwrap();
    assert_eq!(bytes[5], WireTag::SyncFrame as u8);
    assert_eq!(bytes[6], 0x08);
    assert_eq!(SyncFrame::decode_from_slice(&bytes).unwrap(), pull);

    // Exercise every depth 1..=8 (both odd and even depths, Probe ending on Initiator or Responder).
    for depth in 1u8..=8 {
        let mut a = LwwMap::<String, String>::new();
        let mut b = LwwMap::<String, String>::new();
        for r in 1u64..=20 {
            let _ = a.put(r, format!("a-{r}"), "va".to_string(), r).unwrap();
            let _ = b
                .put(r + 100, format!("b-{r}"), "vb".to_string(), r)
                .unwrap();
        }
        let cfg = SyncConfig {
            depth,
            max_chunk_bytes: 2048,
            ..SyncConfig::default()
        };
        let _ = sync_bidirectional(&mut a, &mut b, &cfg).unwrap();
        assert_eq!(a, b, "failed at depth={depth}");
    }
}

#[test]
fn wire_tag_from_u8_fails_closed_on_unknown_bytes() {
    assert_eq!(WireTag::from_u8(0x01), Ok(WireTag::CausalContext));
    assert_eq!(WireTag::from_u8(0x09), Ok(WireTag::SyncFrame));
    assert_eq!(WireTag::from_u8(0x00), Err(WireError::InvalidData));
    assert_eq!(WireTag::from_u8(0xFF), Err(WireError::InvalidData));
    assert!(WireTag::AwOrSet.is_crdt_state());
    assert!(WireTag::Fugue.is_crdt_state());
    assert!(!WireTag::CausalDigest.is_crdt_state());
    assert!(!WireTag::SyncFrame.is_crdt_state());
}

#[test]
fn causal_context_bucket_helpers_partition_and_validate() {
    let mut ctx = CausalContext::new();
    for r in 1u64..=50 {
        ctx.insert_dot(Dot::new(r, 1).unwrap());
        ctx.insert_dot(Dot::new(r, 2).unwrap());
        ctx.insert_dot(Dot::new(r, 5).unwrap());
    }
    let depth = 4u8;
    let buckets = [0u16, 3, 7, 11, 15];
    let included = ctx.filter_buckets(depth, &buckets);
    let excluded = ctx.exclude_buckets(depth, &buckets);
    assert!(included.is_disjoint(&excluded));
    assert_eq!(included.union(&excluded), ctx);
    assert!(included.all_replicas_in_buckets(depth, &buckets));
    assert!(!ctx.all_replicas_in_buckets(depth, &buckets));
    assert!(!ctx.all_replicas_in_buckets(0, &buckets));
    assert!(!ctx.all_replicas_in_buckets(depth, &[3, 3]));
    assert!(!ctx.all_replicas_in_buckets(depth, &[16]));
    assert_eq!(CausalDigest::default().ctx, CausalContext::new());
}

fn find_replica_for_bucket(depth: u8, target_bucket: u16) -> u64 {
    for r in 1u64..100_000 {
        if bucket_of(r, depth) == target_bucket {
            return r;
        }
    }
    panic!("no replica found for bucket {target_bucket} at depth {depth}");
}

fn build_large_single_bucket_slice(depth: u8, bucket: u16, intervals: u64) -> Vec<u8> {
    let replica = find_replica_for_bucket(depth, bucket);
    let mut ctx = CausalContext::new();
    for i in 0..intervals {
        // Odd sequence numbers produce disjoint 1-dot intervals so wire size scales cleanly.
        ctx.insert_dot(Dot::new(replica, i * 2 + 1).unwrap());
    }
    let digest = CausalDigest {
        ctx: ctx.clone(),
        live: ctx,
    };
    digest.encode_to_vec().unwrap()
}

#[test]
fn session_slice_byte_cap_rejects_streaming_responder_and_merges_linearly() {
    assert_eq!(DEFAULT_MAX_SESSION_SLICE_BYTES, MAX_WIRE_BYTES);

    let mut sender = AwOrSet::<String>::new();
    let _ = sender.insert(1, "seed".to_string()).unwrap();

    // Configure an explicit 512 KiB cumulative session slice byte budget.
    let cap = 512 * 1024;
    let cfg = SyncConfig {
        depth: 8,
        max_chunk_bytes: 512 * 1024,
        max_session_slice_bytes: cap,
        ..SyncConfig::default()
    };
    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg).unwrap();
    let _hello = init.start(&sender).unwrap();

    // Steer initiator down to depth-8 leaf slices using all-differing probes at levels 2 and 6.
    let probe2 = SyncFrame::Probe {
        target: WireTag::AwOrSet,
        level: 2,
        entries: (0u16..4).map(|p| (p, [0xAA; 32])).collect(),
        max_chunk_bytes: Some(cfg.max_chunk_bytes),
    };
    let reply4 = init.step_initiator(&sender, &probe2).unwrap().unwrap();
    assert!(matches!(reply4, SyncFrame::Probe { level: 4, .. }));

    let probe6 = SyncFrame::Probe {
        target: WireTag::AwOrSet,
        level: 6,
        entries: (0u16..64).map(|p| (p, [0xBB; 32])).collect(),
        max_chunk_bytes: None,
    };
    let reply8 = init.step_initiator(&sender, &probe6).unwrap().unwrap();
    assert!(matches!(reply8, SyncFrame::Probe { level: 8, .. }));

    // Stream valid single-bucket slices (~150 KiB each); cap (512 KiB) must reject on the 4th slice.
    let mut rejected = false;
    let mut accepted = 0usize;
    for bucket in 0u16..16 {
        let slice_bytes = build_large_single_bucket_slice(8, bucket, 20_000);
        assert!(
            slice_bytes.len() > 100_000 && slice_bytes.len() < 300_000,
            "unexpected slice size: {}",
            slice_bytes.len()
        );
        let frame = SyncFrame::DigestSlice {
            target: WireTag::AwOrSet,
            depth: 8,
            root_hash: [0xCC; 32],
            more_batches: true,
            more_parts: false,
            part: 0,
            buckets: vec![bucket],
            digest_bytes: slice_bytes,
        };
        match init.step_initiator(&sender, &frame) {
            Ok(Some(SyncFrame::PullSlice { .. })) => {
                accepted += 1;
                assert!(init.slice_bytes_received() <= cap);
            }
            Err(SyncError::Wire(WireError::PayloadTooLarge)) => {
                rejected = true;
                assert!(init.slice_bytes_received() <= cap);
                break;
            }
            other => panic!("unexpected step result at bucket {bucket}: {other:?}"),
        }
    }
    assert!(rejected, "malicious responder must be rejected at cap");
    assert!((1..=4).contains(&accepted), "accepted={accepted}");

    // Verify Ack slice bytes also count against the same cumulative session cap.
    let mut big_sender = AwOrSet::<String>::new();
    for i in 0u64..80 {
        let _ = big_sender
            .insert(i + 1, format!("val-{i}-{}", "x".repeat(40)))
            .unwrap();
    }
    let mut small_recv = AwOrSet::<String>::new();
    let tiny_cap_cfg = SyncConfig {
        depth: 4,
        max_chunk_bytes: 1024,
        max_session_slice_bytes: 64,
        ..SyncConfig::default()
    };
    let res = sync_unidirectional(&big_sender, &mut small_recv, &tiny_cap_cfg);
    assert_eq!(res, Err(SyncError::Wire(WireError::PayloadTooLarge)));

    // Verify linear multi-batch digest merge across all 256 buckets completes quickly.
    let mut batches = Vec::with_capacity(256);
    for b in 0u16..256 {
        let raw = build_large_single_bucket_slice(8, b, 200);
        batches.push(CausalDigest::decode_from_slice(&raw).unwrap());
    }
    let merged = AwOrSet::<String>::merge_digests(batches).unwrap();
    assert_eq!(merged.ctx.interval_count(), 256 * 200);
    assert_eq!(merged.live.interval_count(), 256 * 200);
}

#[test]
#[allow(clippy::too_many_lines)]
fn asymmetric_max_chunk_bytes_converges_in_both_directions_with_strict_frame_cap() {
    // 1. Verify Probe roundtrip with both Some and None max_chunk_bytes and encoded_len parity.
    for mc in [None, Some(1024), Some(65_536)] {
        let frame = SyncFrame::Probe {
            target: WireTag::AwOrSet,
            level: 2,
            entries: vec![(0, [0x11; 32]), (3, [0x22; 32])],
            max_chunk_bytes: mc,
        };
        let enc = frame.encode_to_vec().unwrap();
        assert_eq!(frame.encoded_len(), enc.len());
        assert_eq!(SyncFrame::decode_from_slice(&enc).unwrap(), frame);
    }

    // 2. Bulk asymmetric sync across depth 4 and depth 8 in BOTH directions:
    //    (512 KiB initiator -> 1 KiB responder) AND (1 KiB initiator -> 512 KiB responder).
    let mut base_a = AwOrSet::<String>::new();
    for r in 1u64..=3_000 {
        let _ = base_a.insert(r, format!("e{r}")).unwrap();
    }
    let base_b = base_a.clone();
    for r in 3_001u64..=3_064 {
        let _ = base_a.insert(r, format!("extra-{r}")).unwrap();
    }

    for depth in [4u8, 8u8] {
        let cfg_big = SyncConfig {
            depth,
            max_chunk_bytes: 512 * 1024,
            ..SyncConfig::default()
        };
        let cfg_small = SyncConfig {
            depth,
            max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
            ..SyncConfig::default()
        };

        for (name, init_cfg, resp_cfg) in [
            ("512KiB->1KiB", cfg_big, cfg_small),
            ("1KiB->512KiB", cfg_small, cfg_big),
        ] {
            let mut recv = base_b.clone();
            let mut init = SyncSession::<AwOrSet<String>>::new_initiator(init_cfg).unwrap();
            let mut resp = SyncSession::<AwOrSet<String>>::new_responder(resp_cfg).unwrap();
            let mut cur = init.start(&base_a).unwrap();
            let mut to_resp = true;
            let mut max_seen = 0usize;
            let mut frame_count = 0usize;

            loop {
                let enc = cur.encode_to_vec().unwrap();
                assert_eq!(
                    cur.encoded_len(),
                    enc.len(),
                    "encoded_len mismatch for {name} d={depth}"
                );
                assert!(
                    enc.len() <= MIN_SYNC_CHUNK_BYTES,
                    "{name} d={depth} frame #{frame_count} exceeded 1024 B: {} B",
                    enc.len()
                );
                max_seen = max_seen.max(enc.len());
                frame_count += 1;
                let dec = SyncFrame::decode_from_slice(&enc).unwrap();
                let next = if to_resp {
                    resp.step(&mut recv, &dec).unwrap()
                } else {
                    init.step_initiator(&base_a, &dec).unwrap()
                };
                to_resp = !to_resp;
                match next {
                    Some(f) => cur = f,
                    None => break,
                }
            }
            assert!(init.is_done() && resp.is_done());
            assert_eq!(init.agreed_max_chunk_bytes(), MIN_SYNC_CHUNK_BYTES);
            assert_eq!(resp.agreed_max_chunk_bytes(), MIN_SYNC_CHUNK_BYTES);
            assert!(max_seen <= MIN_SYNC_CHUNK_BYTES);
            assert_eq!(recv, base_a, "{name} d={depth} did not converge");
        }
    }

    // 3. Asymmetric large-element case: 512 KiB initiator -> 4 KiB responder with 2 KiB elements.
    let mut big_a = AwOrSet::<String>::new();
    let mut big_b = AwOrSet::<String>::new();
    for i in 0..4u64 {
        let _ = big_a.insert(i + 1, "A".repeat(2_000)).unwrap();
        let _ = big_b.insert(i + 10, "B".repeat(2_000)).unwrap();
    }
    let cfg_512k = SyncConfig {
        depth: 4,
        max_chunk_bytes: 512 * 1024,
        ..SyncConfig::default()
    };
    let cfg_4k = SyncConfig {
        depth: 4,
        max_chunk_bytes: 4096,
        ..SyncConfig::default()
    };
    let _ = sync_bidirectional_with_configs(&mut big_a, &mut big_b, &cfg_512k, &cfg_4k).unwrap();
    assert_eq!(big_a, big_b);

    // 4. Atomic item larger than responder's 1 KiB cap fails closed with InvalidChunkSize (never delivers oversized frame).
    let mut huge_item = AwOrSet::<String>::new();
    let _ = huge_item.insert(1, "Z".repeat(4_096)).unwrap();
    let mut empty_recv = AwOrSet::<String>::new();
    let cfg_1k = SyncConfig {
        depth: 4,
        max_chunk_bytes: MIN_SYNC_CHUNK_BYTES,
        ..SyncConfig::default()
    };
    assert_eq!(
        sync_unidirectional_with_configs(&huge_item, &mut empty_recv, &cfg_512k, &cfg_1k),
        Err(SyncError::InvalidChunkSize)
    );
    assert!(empty_recv.is_empty());

    // 5. Reject missing/inflated max_chunk_bytes on first Probe and oversized inbound frames.
    let mut init = SyncSession::<AwOrSet<String>>::new_initiator(cfg_4k).unwrap();
    let _ = init.start(&big_a).unwrap();
    let missing_mc = SyncFrame::Probe {
        target: WireTag::AwOrSet,
        level: 2,
        entries: (0u16..4).map(|p| (p, [0x99; 32])).collect(),
        max_chunk_bytes: None,
    };
    assert_eq!(
        init.step_initiator(&big_a, &missing_mc),
        Err(SyncError::ProtocolViolation)
    );
    let inflated_mc = SyncFrame::Probe {
        target: WireTag::AwOrSet,
        level: 2,
        entries: (0u16..4).map(|p| (p, [0x99; 32])).collect(),
        max_chunk_bytes: Some(8192),
    };
    assert_eq!(
        init.step_initiator(&big_a, &inflated_mc),
        Err(SyncError::InvalidChunkSize)
    );

    let mut resp = SyncSession::<AwOrSet<String>>::new_responder(cfg_1k).unwrap();
    let hello = SyncFrame::Hello {
        target: WireTag::AwOrSet,
        depth: 1,
        root_hash: [0x11; 32],
        max_chunk_bytes: 512 * 1024,
    };
    let _ = resp.step(&mut empty_recv, &hello).unwrap();
    let oversized_delta = SyncFrame::DeltaChunk {
        target: WireTag::AwOrSet,
        seq: 1,
        complete: true,
        delta_bytes: vec![0u8; 2048],
    };
    assert_eq!(
        resp.step(&mut empty_recv, &oversized_delta),
        Err(SyncError::InvalidChunkSize)
    );
}
