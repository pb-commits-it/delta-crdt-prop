//! Integration tests for deterministic header-bound `Snapshot` (`0x0D`) and
//! frame-header-verified hash-chained `DeltaLog` (`0x0E`), including torn-tail
//! vs corrupted-length distinction, out-of-band anchoring, segment replay, and
//! atomic decode-before-join semantics.

use delta_crdt::{
    AwOrSet, DELTA_LOG_FRAME_HEADER_LEN, DELTA_LOG_FRAME_TRAILER_LEN, DELTA_LOG_HEADER_LEN,
    DeltaLog, DocMap, DocStabilityTracker, Fugue, LwwMap, MvRegister, Snapshot, StorageError,
    StorageLimits, WireDecode, WireEncode, WireError, WireTag,
};

#[test]
fn snapshot_capture_roundtrip_and_restore_across_all_five_crdts() {
    let limits = StorageLimits::default();

    let mut set = AwOrSet::<String>::new();
    let _ = set.insert(1, "alpha".to_string()).unwrap();
    let s1 = Snapshot::capture(0, &set).unwrap();
    let b1 = s1.encode_to_vec().unwrap();
    assert_eq!(b1, Snapshot::encode_in_place(0, &set).unwrap());
    let d1 = Snapshot::decode_with_limits(&b1, &limits).unwrap();
    assert_eq!(d1.restore::<AwOrSet<String>>().unwrap(), set);

    let mut reg = MvRegister::<String>::new();
    let _ = reg.write(2, "v1".to_string()).unwrap();
    let s2 = Snapshot::capture(1, &reg).unwrap();
    let b2 = s2.encode_to_vec().unwrap();
    assert_eq!(b2, Snapshot::encode_in_place(1, &reg).unwrap());
    assert_eq!(
        Snapshot::decode_with_limits(&b2, &limits)
            .unwrap()
            .restore::<MvRegister<String>>()
            .unwrap(),
        reg
    );

    let mut map = LwwMap::<String, String>::new();
    let _ = map.put(3, "k".to_string(), "val".to_string(), 42).unwrap();
    let s3 = Snapshot::capture(2, &map).unwrap();
    let b3 = s3.encode_to_vec().unwrap();
    assert_eq!(b3, Snapshot::encode_in_place(2, &map).unwrap());
    assert_eq!(
        Snapshot::decode_with_limits(&b3, &limits)
            .unwrap()
            .restore::<LwwMap<String, String>>()
            .unwrap(),
        map
    );

    let mut fugue = Fugue::<char>::new();
    let _ = fugue.insert_slice(4, 0, &['h', 'i', '!']).unwrap();
    let s4 = Snapshot::capture(3, &fugue).unwrap();
    let b4 = s4.encode_to_vec().unwrap();
    assert_eq!(b4, Snapshot::encode_in_place(3, &fugue).unwrap());
    assert_eq!(
        Snapshot::decode_with_limits(&b4, &limits)
            .unwrap()
            .restore::<Fugue<char>>()
            .unwrap(),
        fugue
    );

    let mut doc = DocMap::new();
    let _ = doc.put_lww(5, &["meta", "v"], b"1".to_vec(), 9).unwrap();
    let _ = doc.set_insert(5, &["tags"], "ok").unwrap();
    let _ = doc
        .text_insert_slice(5, &["body"], 0, &['d', 'o', 'c'])
        .unwrap();
    let s5 = Snapshot::capture(4, &doc).unwrap();
    let b5 = s5.encode_to_vec().unwrap();
    assert_eq!(b5, Snapshot::encode_in_place(4, &doc).unwrap());
    let d5 = Snapshot::decode_with_limits(&b5, &limits).unwrap();
    assert_eq!(d5.restore::<DocMap>().unwrap(), doc);
    assert_eq!(
        d5.restore::<AwOrSet<String>>(),
        Err(StorageError::TagMismatch {
            expected: WireTag::AwOrSet,
            found: WireTag::DocMap as u8,
        })
    );
}

#[test]
fn every_single_bit_flip_rejected_on_snapshot_empty_log_and_multi_frame_log() {
    let limits = StorageLimits::default();

    // (a) Snapshot: flip every bit of every byte offset, including payload_tag (0x02 <-> 0x03) and epoch.
    let mut set = AwOrSet::<String>::new();
    let _ = set.insert(1, "item".to_string()).unwrap();
    let snap = Snapshot::capture(3, &set).unwrap();
    let snap_bytes = snap.encode_to_vec().unwrap();
    assert_eq!(snap_bytes[6], WireTag::AwOrSet as u8);
    // Flip bit 0 of byte 6: 0x02 -> 0x03 (MvRegister, another valid CRDT tag!) -> MUST reject!
    let mut flipped_tag = snap_bytes.clone();
    flipped_tag[6] ^= 0x01;
    assert_eq!(flipped_tag[6], WireTag::MvRegister as u8);
    assert!(Snapshot::decode_with_limits(&flipped_tag, &limits).is_err());

    for offset in 0..snap_bytes.len() {
        for bit in 0..8u8 {
            let mut mutated = snap_bytes.clone();
            mutated[offset] ^= 1u8 << bit;
            assert!(
                Snapshot::decode_with_limits(&mutated, &limits).is_err(),
                "snapshot bit flip not rejected at byte {offset} bit {bit}"
            );
        }
    }

    // (b) 0-frame header-only DeltaLog: every single bit of all 55 bytes rejected!
    let empty_log = DeltaLog::from_snapshot(&snap);
    let empty_bytes = empty_log.encode_to_vec().unwrap();
    assert_eq!(empty_bytes.len(), DELTA_LOG_HEADER_LEN);
    for offset in 0..empty_bytes.len() {
        for bit in 0..8u8 {
            let mut mutated = empty_bytes.clone();
            mutated[offset] ^= 1u8 << bit;
            assert!(
                DeltaLog::decode_with_limits(&mutated, &limits).is_err(),
                "empty DeltaLog bit flip not rejected at byte {offset} bit {bit}"
            );
        }
    }

    // (c) Multi-frame DeltaLog: every single bit of every byte offset rejected!
    let mut log = DeltaLog::from_snapshot(&snap);
    let d1 = set.insert(1, "two".to_string()).unwrap();
    let d2 = set.insert(2, "three".to_string()).unwrap();
    let d3 = set.remove("item");
    let _ = log.append_delta(&d1, &limits).unwrap();
    let _ = log.append_delta(&d2, &limits).unwrap();
    let _ = log.append_delta(&d3, &limits).unwrap();
    let log_bytes = log.encode_to_vec().unwrap();
    for offset in 0..log_bytes.len() {
        for bit in 0..8u8 {
            let mut mutated = log_bytes.clone();
            mutated[offset] ^= 1u8 << bit;
            assert!(
                DeltaLog::decode_with_limits(&mutated, &limits).is_err(),
                "multi-frame DeltaLog bit flip not rejected at byte {offset} bit {bit}"
            );
        }
    }
}

#[test]
fn incremental_encode_next_frame_matches_full_log_and_checks_header_tag() {
    let limits = StorageLimits::default();
    let mut doc = DocMap::new();
    let base_snap = Snapshot::capture(0, &doc).unwrap();

    let mut log = DeltaLog::from_snapshot(&base_snap);
    let (mut incremental, mut cur_hash) =
        DeltaLog::encode_header(WireTag::DocMap, base_snap.epoch(), base_snap.digest()).unwrap();
    let mut cur_seq = 0u64;

    for i in 0u64..5 {
        let d = doc
            .put_lww(1, &["k", &format!("f{i}")], format!("v{i}").into_bytes(), i)
            .unwrap();
        let (s_log, h_log) = log.append_delta(&d, &limits).unwrap();
        let raw_d = d.encode_to_vec().unwrap();
        let (s_inc, h_inc, frame) =
            DeltaLog::encode_next_frame(WireTag::DocMap, cur_seq, cur_hash, &raw_d, &limits)
                .unwrap();
        assert_eq!((s_log, h_log), (s_inc, h_inc));
        cur_seq = s_inc;
        cur_hash = h_inc;
        incremental.extend_from_slice(&frame);
    }

    assert_eq!(incremental, log.encode_to_vec().unwrap());

    // Wrong CRDT type rejected by both append_delta and encode_next_frame.
    let mut wrong = AwOrSet::<String>::new();
    let wd = wrong.insert(1, "bad".to_string()).unwrap();
    assert_eq!(
        log.append_delta(&wd, &limits),
        Err(StorageError::TagMismatch {
            expected: WireTag::DocMap,
            found: WireTag::AwOrSet as u8,
        })
    );
    let wd_bytes = wd.encode_to_vec().unwrap();
    assert_eq!(
        DeltaLog::encode_next_frame(WireTag::DocMap, cur_seq, cur_hash, &wd_bytes, &limits),
        Err(StorageError::TagMismatch {
            expected: WireTag::DocMap,
            found: WireTag::AwOrSet as u8,
        })
    );
}

#[test]
fn multi_epoch_compaction_matches_direct_in_memory_joins() {
    let limits = StorageLimits::default();
    let mut direct = DocMap::new();
    let mut snap = Snapshot::capture(0, &direct).unwrap();

    // Epoch 0 -> 1: inserts.
    let mut log0 = DeltaLog::from_snapshot(&snap);
    let d1 = direct.put_lww(1, &["title"], b"v1".to_vec(), 1).unwrap();
    let d2 = direct
        .text_insert_slice(1, &["body"], 0, &['h', 'e', 'l', 'l', 'o'])
        .unwrap();
    let d3 = direct.set_insert(1, &["tags"], "a").unwrap();
    let _ = log0.append_delta(&d1, &limits).unwrap();
    let _ = log0.append_delta(&d2, &limits).unwrap();
    let _ = log0.append_delta(&d3, &limits).unwrap();
    snap = DeltaLog::compact_checkpoint::<DocMap>(&snap, &log0).unwrap();
    assert_eq!(snap.epoch(), 1);

    // Epoch 1 -> 2: deletes + overwrites.
    let mut log1 = DeltaLog::from_snapshot(&snap);
    let d4 = direct.text_delete(&["body"], 1).unwrap();
    let d5 = direct.set_remove(&["tags"], "a").unwrap();
    let d6 = direct.put_lww(1, &["title"], b"v2".to_vec(), 2).unwrap();
    let _ = log1.append_delta(&d4, &limits).unwrap();
    let _ = log1.append_delta(&d5, &limits).unwrap();
    let _ = log1.append_delta(&d6, &limits).unwrap();
    snap = DeltaLog::compact_checkpoint::<DocMap>(&snap, &log1).unwrap();
    assert_eq!(snap.epoch(), 2);

    // Epoch 2 -> 3: 2-round GC delta.
    let mut log2 = DeltaLog::from_snapshot(&snap);
    let mut tracker = DocStabilityTracker::new([1]);
    let rep = direct.stability_report(1);
    tracker.observe_from(1, &rep, &direct);
    let gc = direct.compact_tombstones(&tracker);
    let _ = log2.append_delta(&gc, &limits).unwrap();
    snap = DeltaLog::compact_checkpoint::<DocMap>(&snap, &log2).unwrap();
    assert_eq!(snap.epoch(), 3);

    let restored: DocMap = snap.restore().unwrap();
    assert_eq!(restored, direct);
    assert_eq!(
        restored.encode_to_vec().unwrap(),
        direct.encode_to_vec().unwrap()
    );
    assert_eq!(restored.tombstone_count(), 0);
}

#[test]
fn base_mismatch_reordering_and_mid_chain_deletion_fail_closed() {
    let limits = StorageLimits::default();
    let mut a = AwOrSet::<String>::new();
    let snap_a = Snapshot::capture(0, &a).unwrap();
    let _ = a.insert(1, "other".to_string()).unwrap();
    let snap_other = Snapshot::capture(0, &a).unwrap();

    let mut log = DeltaLog::from_snapshot(&snap_a);
    let d1 = a.insert(1, "x".to_string()).unwrap();
    let d2 = a.insert(1, "y".to_string()).unwrap();
    let d3 = a.insert(1, "z".to_string()).unwrap();
    let _ = log.append_delta(&d1, &limits).unwrap();
    let _ = log.append_delta(&d2, &limits).unwrap();
    let _ = log.append_delta(&d3, &limits).unwrap();

    // Cross-snapshot BaseMismatch.
    assert_eq!(
        DeltaLog::compact_checkpoint::<AwOrSet<String>>(&snap_other, &log),
        Err(StorageError::BaseMismatch)
    );

    // Extract raw header + 3 frames.
    let full = log.encode_to_vec().unwrap();
    let mut offsets = vec![DELTA_LOG_HEADER_LEN];
    let mut pos = DELTA_LOG_HEADER_LEN;
    for rec in log.records() {
        pos += DELTA_LOG_FRAME_HEADER_LEN + rec.delta_bytes.len() + DELTA_LOG_FRAME_TRAILER_LEN;
        offsets.push(pos);
    }
    let hdr = &full[..offsets[0]];
    let frame1 = &full[offsets[0]..offsets[1]];
    let frame2 = &full[offsets[1]..offsets[2]];
    let frame3 = &full[offsets[2]..offsets[3]];

    // Reordering frames [2, 1, 3] -> SequenceMismatch.
    let mut reordered = Vec::new();
    reordered.extend_from_slice(hdr);
    reordered.extend_from_slice(frame2);
    reordered.extend_from_slice(frame1);
    reordered.extend_from_slice(frame3);
    assert_eq!(
        DeltaLog::decode_with_limits(&reordered, &limits),
        Err(StorageError::SequenceMismatch {
            expected: 1,
            found: 2,
        })
    );

    // Deleting middle frame [1, 3] -> SequenceMismatch.
    let mut skipped = Vec::new();
    skipped.extend_from_slice(hdr);
    skipped.extend_from_slice(frame1);
    skipped.extend_from_slice(frame3);
    assert_eq!(
        DeltaLog::decode_with_limits(&skipped, &limits),
        Err(StorageError::SequenceMismatch {
            expected: 2,
            found: 3,
        })
    );

    // Forging seq=2 on frame3 without updating prev_hash -> ChecksumMismatch.
    let mut forged_mid = Vec::new();
    forged_mid.extend_from_slice(hdr);
    forged_mid.extend_from_slice(frame1);
    let mut frame3_as_2 = frame3.to_vec();
    frame3_as_2[1..9].copy_from_slice(&2u64.to_le_bytes());
    forged_mid.extend_from_slice(&frame3_as_2);
    assert_eq!(
        DeltaLog::decode_with_limits(&forged_mid, &limits),
        Err(StorageError::ChecksumMismatch)
    );
}

#[test]
fn torn_tail_recovers_cleanly_while_every_length_bit_flip_fails_closed_even_in_tolerant_mode() {
    let limits = StorageLimits::default();
    let mut set = AwOrSet::<String>::new();
    let snap = Snapshot::capture(0, &set).unwrap();
    let mut log = DeltaLog::from_snapshot(&snap);
    for i in 0..4 {
        let d = set.insert(1, format!("rec-{i}")).unwrap();
        let _ = log.append_delta(&d, &limits).unwrap();
    }
    let full = log.encode_to_vec().unwrap();

    // Locate every frame start offset.
    let mut frame_starts = Vec::new();
    let mut pos = DELTA_LOG_HEADER_LEN;
    for rec in log.records() {
        frame_starts.push(pos);
        pos += DELTA_LOG_FRAME_HEADER_LEN + rec.delta_bytes.len() + DELTA_LOG_FRAME_TRAILER_LEN;
    }
    let last_frame_start = *frame_starts.last().unwrap();

    // 1. Every strict truncation point strictly inside the final frame recovers records 1..=3
    //    in tolerant mode and fails closed in strict mode.
    for cut in (last_frame_start + 1)..full.len() {
        let truncated = &full[..cut];
        assert!(DeltaLog::decode_with_limits(truncated, &limits).is_err());
        let recov = DeltaLog::decode_prefix_tolerant(truncated, &limits).unwrap();
        assert_eq!(recov.log.len(), 3, "cut={cut}");
        assert_eq!(recov.discarded_tail_bytes, cut - last_frame_start);
    }

    // 2. Flipping EVERY single bit of the 4-byte delta_len field (bytes 9..13) in EVERY frame
    //    (frame 1, middle frames, and final frame) MUST fail closed EVEN in tolerant mode!
    for (frame_idx, &start) in frame_starts.iter().enumerate() {
        for byte_off in 9..13usize {
            for bit in 0..8u8 {
                let mut mutated = full.clone();
                mutated[start + byte_off] ^= 1u8 << bit;
                let res = DeltaLog::decode_prefix_tolerant(&mutated, &limits);
                assert!(
                    res.is_err(),
                    "corrupted delta_len silently accepted in tolerant mode: frame={frame_idx} off={byte_off} bit={bit}"
                );
            }
        }
    }

    // 3. Complete-frame body/hash tampering STILL fails closed in tolerant mode.
    let mut body_tampered = full.clone();
    let mid = frame_starts[1] + DELTA_LOG_FRAME_HEADER_LEN;
    body_tampered[mid] ^= 0x01;
    assert_eq!(
        DeltaLog::decode_prefix_tolerant(&body_tampered, &limits),
        Err(StorageError::ChecksumMismatch)
    );
}

#[test]
fn out_of_band_anchor_detects_tail_truncation_and_full_file_replacement() {
    let limits = StorageLimits::default();
    let mut set = AwOrSet::<String>::new();
    let snap = Snapshot::capture(0, &set).unwrap();
    let snap_anchor = snap.digest();

    let mut log = DeltaLog::from_snapshot(&snap);
    let d1 = set.insert(1, "one".to_string()).unwrap();
    let d2 = set.insert(1, "two".to_string()).unwrap();
    let d3 = set.insert(1, "three".to_string()).unwrap();
    let _ = log.append_delta(&d1, &limits).unwrap();
    let _ = log.append_delta(&d2, &limits).unwrap();
    let head_anchor = log.append_delta(&d3, &limits).unwrap();
    assert_eq!(log.head(), head_anchor);
    assert!(log.verify_against(head_anchor).is_ok());

    // 1. Truncating the last complete frame at a frame boundary produces a valid shorter log
    //    WITHOUT an anchor, and fails closed WITH the anchor!
    let full = log.encode_to_vec().unwrap();
    let last_len = DELTA_LOG_FRAME_HEADER_LEN
        + log.records()[2].delta_bytes.len()
        + DELTA_LOG_FRAME_TRAILER_LEN;
    let truncated = &full[..full.len() - last_len];
    let decoded_short = DeltaLog::decode_with_limits(truncated, &limits).unwrap();
    assert_eq!(decoded_short.len(), 2);
    assert_eq!(
        decoded_short.verify_against(head_anchor),
        Err(StorageError::HeadMismatch {
            expected_seq: 3,
            found_seq: 2,
        })
    );

    // 2. Replacing the entire file with a freshly hashed forged log of identical length (3 frames)
    //    passes unanchored decode and fails closed under verify_against!
    let mut forged_set = AwOrSet::<String>::new();
    let mut forged_log = DeltaLog::from_snapshot(&snap);
    for label in ["evil-1", "evil-2", "evil-3"] {
        let fd = forged_set.insert(9, label.to_string()).unwrap();
        let _ = forged_log.append_delta(&fd, &limits).unwrap();
    }
    let decoded_forged =
        DeltaLog::decode_with_limits(&forged_log.encode_to_vec().unwrap(), &limits).unwrap();
    assert_eq!(
        decoded_forged.verify_against(head_anchor),
        Err(StorageError::ChecksumMismatch)
    );

    // 3. Snapshot anchor check catches snapshot replacement.
    let forged_snap = Snapshot::capture(0, &forged_set).unwrap();
    assert!(snap.verify_digest(&snap_anchor).is_ok());
    assert_eq!(
        forged_snap.verify_digest(&snap_anchor),
        Err(StorageError::ChecksumMismatch)
    );
}

#[test]
fn segment_replay_handles_log_exceeding_one_mib_in_bounded_pieces() {
    // Build a > 1.2 MiB DeltaLog incrementally using O(1) encode_next_frame, then replay it
    // strictly in segments <= 256 KiB starting from verified head (seq, prev_hash)!
    let limits = StorageLimits {
        max_snapshot_bytes: 16 * 1024 * 1024,
        max_log_bytes: 16 * 1024 * 1024,
        max_log_records: 65_536,
        max_record_bytes: 1024 * 1024,
    };

    let mut expected = LwwMap::<String, String>::new();
    let base_snap = Snapshot::capture(0, &expected).unwrap();
    let (header, mut cur_hash) =
        DeltaLog::encode_header(WireTag::LwwMap, base_snap.epoch(), base_snap.digest()).unwrap();
    let mut cur_seq = 0u64;
    let mut raw_frames: Vec<Vec<u8>> = Vec::new();
    let mut total_bytes = header.len();

    let payload_val = "v".repeat(32 * 1024); // 32 KiB per delta -> 40 deltas > 1.28 MiB!
    for i in 0u64..40 {
        let d = expected
            .put(1, format!("key-{i:03}"), payload_val.clone(), i + 1)
            .unwrap();
        let raw_d = d.encode_to_vec().unwrap();
        let (ns, nh, frame) =
            DeltaLog::encode_next_frame(WireTag::LwwMap, cur_seq, cur_hash, &raw_d, &limits)
                .unwrap();
        cur_seq = ns;
        cur_hash = nh;
        total_bytes += frame.len();
        raw_frames.push(frame);
    }
    assert!(total_bytes > 1_200_000, "log was {total_bytes} B");
    let final_anchor = (cur_seq, cur_hash);

    // Replay in bounded segments <= 256 KiB (< 1 MiB).
    let seg_cap = 256 * 1024;
    let seg_limits = StorageLimits {
        max_log_bytes: seg_cap,
        ..limits
    };
    let parsed_hdr = DeltaLog::decode_header(&header).unwrap();
    let mut replay_state: LwwMap<String, String> = base_snap.restore().unwrap();
    let mut head = (0u64, parsed_hdr.genesis_hash);
    let mut seg_buf = Vec::new();
    let mut segments_replayed = 0usize;

    for frame in &raw_frames {
        if !seg_buf.is_empty() && seg_buf.len() + frame.len() > seg_cap {
            let seg = DeltaLog::decode_segment(
                parsed_hdr.payload_tag,
                head.0,
                head.1,
                &seg_buf,
                &seg_limits,
                false,
            )
            .unwrap();
            let _ = seg.replay_into(&mut replay_state).unwrap();
            head = seg.head;
            seg_buf.clear();
            segments_replayed += 1;
        }
        seg_buf.extend_from_slice(frame);
    }
    if !seg_buf.is_empty() {
        let seg = DeltaLog::decode_segment(
            parsed_hdr.payload_tag,
            head.0,
            head.1,
            &seg_buf,
            &seg_limits,
            false,
        )
        .unwrap();
        let _ = seg.replay_into(&mut replay_state).unwrap();
        head = seg.head;
        segments_replayed += 1;
    }

    assert!(segments_replayed >= 5);
    assert_eq!(head, final_anchor);
    assert_eq!(replay_state, expected);
}

#[test]
fn storage_limits_and_epoch_overflow_fail_closed_without_untrusted_allocation() {
    // 1. Epoch u64::MAX overflow in compact_checkpoint fails closed.
    let set = AwOrSet::<String>::new();
    let max_snap = Snapshot::capture(u64::MAX, &set).unwrap();
    let log = DeltaLog::from_snapshot(&max_snap);
    assert_eq!(
        DeltaLog::compact_checkpoint::<AwOrSet<String>>(&max_snap, &log),
        Err(StorageError::EpochOverflow)
    );

    // 2. Claimed huge payload_len in Snapshot fails SizeLimitExceeded immediately.
    let mut fake_snap = max_snap.encode_to_vec().unwrap();
    fake_snap[47..51].copy_from_slice(&u32::MAX.to_le_bytes());
    let tight = StorageLimits {
        max_snapshot_bytes: 64,
        max_log_bytes: 128,
        max_log_records: 2,
        max_record_bytes: 32,
    };
    assert_eq!(
        Snapshot::decode_with_limits(&fake_snap, &tight),
        Err(StorageError::SizeLimitExceeded {
            len: u32::MAX as usize,
            max: 64,
        })
    );

    // 3. RecordLimitExceeded and SizeLimitExceeded enforced on append and decode.
    let mut s = AwOrSet::<String>::new();
    let base = Snapshot::capture(0, &s).unwrap();
    let mut limited_log = DeltaLog::from_snapshot(&base);
    let big_d = s.insert(1, "a".repeat(64)).unwrap();
    assert!(matches!(
        limited_log.append_delta(&big_d, &tight),
        Err(StorageError::SizeLimitExceeded { .. })
    ));

    let d1 = s.insert(1, "1".to_string()).unwrap();
    let d2 = s.insert(1, "2".to_string()).unwrap();
    let d3 = s.insert(1, "3".to_string()).unwrap();
    let loose = StorageLimits::default();
    let _ = limited_log.append_delta(&d1, &loose).unwrap();
    let _ = limited_log.append_delta(&d2, &loose).unwrap();
    assert_eq!(
        limited_log.append_delta(&d3, &tight),
        Err(StorageError::RecordLimitExceeded { max: 2 })
    );
}

#[test]
fn replay_into_is_atomic_on_malformed_inner_delta_and_salvage_recovers_prefix() {
    let limits = StorageLimits::default();
    let mut set = AwOrSet::<String>::new();
    let snap = Snapshot::capture(0, &set).unwrap();

    // 1. Construct a hash-valid DeltaLog whose record 1 is valid and record 2 has a valid
    //    6-byte DCRD AwOrSet header followed by corrupt body bytes!
    let (mut raw_log, h0) =
        DeltaLog::encode_header(WireTag::AwOrSet, snap.epoch(), snap.digest()).unwrap();
    let d1 = set.insert(1, "good".to_string()).unwrap();
    let (s1, h1, f1) = DeltaLog::encode_next_frame(
        WireTag::AwOrSet,
        0,
        h0,
        &d1.encode_to_vec().unwrap(),
        &limits,
    )
    .unwrap();
    let corrupt_body = [
        b'D',
        b'C',
        b'R',
        b'D',
        0x01,
        WireTag::AwOrSet as u8,
        0xFF,
        0xFF,
    ];
    let (_s2, _h2, f2) =
        DeltaLog::encode_next_frame(WireTag::AwOrSet, s1, h1, &corrupt_body, &limits).unwrap();
    raw_log.extend_from_slice(&f1);
    raw_log.extend_from_slice(&f2);

    let decoded_log = DeltaLog::decode_with_limits(&raw_log, &limits).unwrap();
    let mut target = AwOrSet::<String>::new();
    let err = decoded_log.replay_into(&mut target).unwrap_err();
    assert!(matches!(err, StorageError::Wire(WireError::UnexpectedEof)));
    // Atomic decode-all-before-join: record 1 MUST NOT have been joined into target!
    assert!(target.is_empty());

    // 2. Salvage API recovers valid prefix when tail is zero-filled or has bad chain hash.
    let mut zero_tailed = Vec::new();
    zero_tailed.extend_from_slice(&raw_log[..DELTA_LOG_HEADER_LEN + f1.len()]);
    zero_tailed.extend_from_slice(&[0u8; 64]);
    assert!(DeltaLog::decode_prefix_tolerant(&zero_tailed, &limits).is_err());
    let salvage = DeltaLog::decode_salvage(&zero_tailed, &limits).unwrap();
    assert_eq!(salvage.log.len(), 1);
    assert_eq!(salvage.log.head(), (s1, h1));
    assert_eq!(salvage.error, Some(StorageError::InvalidFrameMagic(0x00)));
    assert_eq!(
        salvage.corrupted_offset,
        Some(DELTA_LOG_HEADER_LEN + f1.len())
    );

    // Out-of-order torn write: full-length final frame with corrupted chain hash.
    let mut bad_chain = raw_log.clone();
    let last = bad_chain.len() - 1;
    bad_chain[last] ^= 0x80;
    assert_eq!(
        DeltaLog::decode_prefix_tolerant(&bad_chain, &limits),
        Err(StorageError::ChecksumMismatch)
    );
    let salvage2 = DeltaLog::decode_salvage(&bad_chain, &limits).unwrap();
    assert_eq!(salvage2.log.len(), 1);
    assert_eq!(salvage2.error, Some(StorageError::ChecksumMismatch));
}

#[test]
fn wire_decode_trait_roundtrips_snapshot_and_deltalog() {
    let mut fugue = Fugue::<char>::new();
    let _ = fugue.insert_slice(1, 0, &['o', 'k']).unwrap();
    let snap = Snapshot::capture(7, &fugue).unwrap();
    let sb = snap.encode_to_vec().unwrap();
    assert_eq!(Snapshot::decode_from_slice(&sb).unwrap(), snap);

    let mut log = DeltaLog::from_snapshot(&snap);
    let d = fugue.insert(1, 2, '!').unwrap();
    let _ = log.append_delta(&d, &StorageLimits::default()).unwrap();
    let lb = log.encode_to_vec().unwrap();
    assert_eq!(DeltaLog::decode_from_slice(&lb).unwrap(), log);

    assert_eq!(WireTag::from_u8(0x0D), Ok(WireTag::Snapshot));
    assert_eq!(WireTag::from_u8(0x0E), Ok(WireTag::DeltaLog));
    assert!(!WireTag::Snapshot.is_crdt_state());
    assert!(!WireTag::DeltaLog.is_crdt_state());
}

#[test]
fn genesis_empty_log_and_zero_frame_replay_verify_cleanly() {
    let limits = StorageLimits::default();
    let log = DeltaLog::new(WireTag::MvRegister, 0, [0u8; 32]).unwrap();
    assert!(log.is_empty());
    let head0 = log.head();
    assert_eq!(head0.0, 0);
    assert!(log.verify_against(head0).is_ok());
    assert_eq!(
        log.verify_against((0, [0xAA; 32])),
        Err(StorageError::ChecksumMismatch)
    );

    let wire = log.encode_to_vec().unwrap();
    let decoded = DeltaLog::decode_with_limits(&wire, &limits).unwrap();
    assert_eq!(decoded, log);
    let mut reg = MvRegister::<String>::new();
    let _ = reg.write(1, "keep".to_string()).unwrap();
    assert_eq!(decoded.replay_into(&mut reg).unwrap(), 0);
    assert_eq!(reg.values().cloned().collect::<Vec<_>>(), vec!["keep"]);
}

#[test]
fn non_state_payload_tags_rejected_across_snapshot_and_deltalog_apis() {
    let limits = StorageLimits::default();
    for bad_tag in [
        WireTag::CausalContext,
        WireTag::CausalDigest,
        WireTag::FugueDigest,
        WireTag::StabilityReport,
        WireTag::SyncFrame,
        WireTag::DocDigest,
        WireTag::DocStabilityReport,
        WireTag::Snapshot,
        WireTag::DeltaLog,
    ] {
        assert_eq!(
            Snapshot::encode_in_place_with(bad_tag, 0, |_| Ok(())),
            Err(StorageError::UnsupportedPayloadTag(bad_tag as u8))
        );
        assert_eq!(
            DeltaLog::new(bad_tag, 0, [0u8; 32]),
            Err(StorageError::UnsupportedPayloadTag(bad_tag as u8))
        );
        assert_eq!(
            DeltaLog::encode_header(bad_tag, 0, [0u8; 32]),
            Err(StorageError::UnsupportedPayloadTag(bad_tag as u8))
        );
        assert_eq!(
            DeltaLog::encode_next_frame(bad_tag, 0, [0u8; 32], b"DCRD\x01\x01", &limits),
            Err(StorageError::UnsupportedPayloadTag(bad_tag as u8))
        );
        assert_eq!(
            DeltaLog::decode_segment(bad_tag, 0, [0u8; 32], &[], &limits, false),
            Err(StorageError::UnsupportedPayloadTag(bad_tag as u8))
        );
    }
}
