//! Integration tests for `Dot`, `CausalContext`, `DeltaBuffer`, and canonical wire codec.

use std::collections::BTreeSet;

use delta_crdt::{
    CausalContext, CausalDigest, ContextError, DeltaBuffer, Dot, JoinSemilattice, ReplicaId,
    WireDecode, WireEncode, WireError,
};

fn dot(r: ReplicaId, s: u64) -> Dot {
    Dot::new(r, s).expect("non-zero seq")
}

/// Naive oracle representing a dot set explicitly for small sequence ranges.
fn to_oracle(ctx: &CausalContext) -> BTreeSet<(ReplicaId, u64)> {
    let mut out = BTreeSet::new();
    for (r, intervals) in ctx.iter_intervals() {
        for &(lo, hi) in intervals {
            for s in lo..=hi {
                out.insert((r, s));
            }
        }
    }
    out
}

#[test]
fn dot_rejects_zero_sequence() {
    assert_eq!(Dot::new(1, 0), None);
    let d = dot(7, 42);
    assert_eq!(d.replica(), 7);
    assert_eq!(d.seq(), 42);
}

#[test]
fn causal_context_out_of_order_coalescing_and_semilattice_laws() {
    let mut a = CausalContext::new();
    a.insert_dot(dot(1, 5));
    a.insert_dot(dot(1, 3));
    a.insert_dot(dot(1, 4));
    assert_eq!(a.interval_count(), 1);
    assert_eq!(a.contiguous_prefix(1), 0);

    a.insert_dot(dot(1, 1));
    a.insert_dot(dot(1, 2));
    assert_eq!(a.interval_count(), 1);
    assert_eq!(a.contiguous_prefix(1), 5);
    assert_eq!(a.max_seq(1), 5);

    let mut b = CausalContext::new();
    b.insert_dot(dot(1, 4));
    b.insert_dot(dot(1, 7));
    b.insert_dot(dot(2, 2));

    let mut c = CausalContext::new();
    c.insert_dot(dot(1, 6));
    c.insert_dot(dot(2, 1));
    c.insert_dot(dot(3, 10));

    // Commutativity
    assert_eq!(a.merged(&b), b.merged(&a));
    // Associativity
    assert_eq!(a.merged(&b).merged(&c), a.merged(&b.merged(&c)));
    // Idempotence
    assert_eq!(a.merged(&a), a);
    // Bottom identity
    assert_eq!(a.merged(&CausalContext::bottom()), a);

    // Merged a|b|c coalesces replica 1 to 1..=7 and replica 2 to 1..=2
    let all = a.merged(&b).merged(&c);
    assert_eq!(all.contiguous_prefix(1), 7);
    assert_eq!(all.contiguous_prefix(2), 2);
    assert_eq!(all.interval_count(), 3);
}

#[test]
fn causal_context_u64_max_boundary_and_overflow_protection() {
    let mut ctx = CausalContext::new();
    ctx.insert_dot(dot(1, u64::MAX - 1));
    ctx.insert_dot(dot(1, u64::MAX));
    assert_eq!(ctx.interval_count(), 1);
    assert!(ctx.contains(dot(1, u64::MAX)));
    assert!(ctx.contains(dot(1, u64::MAX - 1)));
    assert!(!ctx.contains(dot(1, u64::MAX - 2)));

    // next_dot must fail closed, never saturate or wrap
    assert_eq!(ctx.next_dot(1), Err(ContextError::SequenceOverflow(1)));
    // Replica 2 still advances normally
    assert_eq!(ctx.next_dot(2), Ok(dot(2, 1)));

    // Difference at u64::MAX must not overflow when computing b1 + 1
    let mut sub = CausalContext::new();
    sub.insert_dot(dot(1, u64::MAX));
    let diff = ctx.difference(&sub);
    assert!(diff.contains(dot(1, u64::MAX - 1)));
    assert!(!diff.contains(dot(1, u64::MAX)));
    assert!(diff.contains(dot(2, 1)));
    assert_eq!(diff.interval_count(), 2);

    // Subtracting entire range removes the replica entry completely
    let empty = ctx.difference(&ctx);
    assert!(empty.is_empty());
    assert_eq!(empty.interval_count(), 0);
}

#[test]
fn causal_context_union_intersect_difference_match_oracle() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for _ in 0..300 {
        let mut a = CausalContext::new();
        let mut b = CausalContext::new();
        for _ in 0..18 {
            let r = (next_u64() % 4) + 1;
            let s = (next_u64() % 24) + 1;
            a.insert_dot(dot(r, s));
        }
        for _ in 0..18 {
            let r = (next_u64() % 4) + 1;
            let s = (next_u64() % 24) + 1;
            b.insert_dot(dot(r, s));
        }

        let oa = to_oracle(&a);
        let ob = to_oracle(&b);

        let u_expected: BTreeSet<_> = oa.union(&ob).copied().collect();
        let i_expected: BTreeSet<_> = oa.intersection(&ob).copied().collect();
        let d_expected: BTreeSet<_> = oa.difference(&ob).copied().collect();

        assert_eq!(to_oracle(&a.merged(&b)), u_expected);
        assert_eq!(to_oracle(&a.intersect(&b)), i_expected);
        assert_eq!(to_oracle(&a.difference(&b)), d_expected);
        assert_eq!(a.is_subset_of(&b), oa.is_subset(&ob));
    }
}

#[test]
fn delta_buffer_coalesces_under_cap_and_prunes_on_ack() {
    let mut buf: DeltaBuffer<CausalContext> = DeltaBuffer::with_max_entries(3);
    let mut d1 = CausalContext::new();
    d1.insert_dot(dot(1, 1));
    let mut d2 = CausalContext::new();
    d2.insert_dot(dot(1, 2));
    let mut d3 = CausalContext::new();
    d3.insert_dot(dot(1, 3));
    let mut d4 = CausalContext::new();
    d4.insert_dot(dot(1, 4));

    let s1 = buf.push(d1);
    let s2 = buf.push(d2);
    let s3 = buf.push(d3);
    assert_eq!(buf.len(), 3);
    // Pushing a 4th coalesces oldest two so buffer stays bounded at 3
    let s4 = buf.push(d4);
    assert_eq!(buf.len(), 3);
    assert!(s1 < s2 && s2 < s3 && s3 < s4);

    let full = buf.pending_group().expect("non-empty pending group");
    assert_eq!(full.contiguous_prefix(1), 4);

    buf.ack(s2);
    let after_ack = buf.pending_group().expect("still has s3 and s4");
    assert!(after_ack.contains(dot(1, 3)));
    assert!(after_ack.contains(dot(1, 4)));

    buf.ack(s4);
    assert!(buf.is_empty());
    assert!(buf.pending_group().is_none());
}

#[test]
fn wire_roundtrip_and_adversarial_rejection() {
    let mut ctx = CausalContext::new();
    ctx.insert_dot(dot(1, 1));
    ctx.insert_dot(dot(1, 2));
    ctx.insert_dot(dot(1, 10));
    ctx.insert_dot(dot(99, u64::MAX));

    let bytes = ctx.encode_to_vec().expect("encode context");
    let decoded = CausalContext::decode_from_slice(&bytes).expect("decode context");
    assert_eq!(ctx, decoded);

    // CausalDigest roundtrip
    let digest = CausalDigest {
        ctx: ctx.clone(),
        live: CausalContext::from_dot(dot(1, 10)),
    };
    let digest_bytes = digest.encode_to_vec().expect("encode digest");
    let decoded_digest = CausalDigest::decode_from_slice(&digest_bytes).expect("decode digest");
    assert_eq!(digest, decoded_digest);

    // Trailing garbage rejected
    let mut with_trailing = bytes.clone();
    with_trailing.push(0x00);
    assert_eq!(
        CausalContext::decode_from_slice(&with_trailing),
        Err(WireError::TrailingBytes)
    );

    // Truncation rejected for every strict prefix
    for prefix_len in 0..bytes.len() {
        assert!(
            CausalContext::decode_from_slice(&bytes[..prefix_len]).is_err(),
            "prefix of length {prefix_len} must be rejected"
        );
    }

    // Wrong magic rejected
    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        CausalContext::decode_from_slice(&bad_magic),
        Err(WireError::InvalidMagic)
    );

    // Non-canonical overlong LEB128 varint rejected (e.g., 0x80 0x00 encodes 0 non-canonically)
    let overlong = [b'D', b'C', b'R', b'D', 0x01, 0x01, 0x80, 0x00];
    assert_eq!(
        CausalContext::decode_from_slice(&overlong),
        Err(WireError::NonCanonicalVarint)
    );

    // Huge collection count (10_000_000 replicas) must fail fast without OOM
    let huge_len = [b'D', b'C', b'R', b'D', 0x01, 0x01, 0x80, 0xAD, 0xE2, 0x04];
    assert!(CausalContext::decode_from_slice(&huge_len).is_err());

    // Zero start sequence rejected: 1 replica (id=1), 1 interval (lo=0, hi=5)
    let zero_seq = [b'D', b'C', b'R', b'D', 0x01, 0x01, 1, 1, 1, 0, 5];
    assert_eq!(
        CausalContext::decode_from_slice(&zero_seq),
        Err(WireError::InvalidData)
    );

    // Adjacent non-coalesced intervals rejected: replica 1, [(1, 2), (3, 4)]
    let adjacent = [b'D', b'C', b'R', b'D', 0x01, 0x01, 1, 1, 2, 1, 2, 3, 4];
    assert_eq!(
        CausalContext::decode_from_slice(&adjacent),
        Err(WireError::InvalidData)
    );

    // Empty interval list for replica rejected: 1 replica (id=1), 0 intervals
    let empty_rep_short = [b'D', b'C', b'R', b'D', 0x01, 0x01, 1, 1, 0];
    assert!(CausalContext::decode_from_slice(&empty_rep_short).is_err());
    let empty_rep_padded = [b'D', b'C', b'R', b'D', 0x01, 0x01, 1, 1, 0, 0, 0];
    assert_eq!(
        CausalContext::decode_from_slice(&empty_rep_padded),
        Err(WireError::InvalidData)
    );

    // CausalDigest where live is not a subset of ctx must be rejected
    let invalid_digest = CausalDigest {
        ctx: CausalContext::from_dot(dot(1, 1)),
        live: CausalContext::from_dot(dot(1, 2)),
    };
    let bad_digest_bytes = invalid_digest.encode_to_vec().expect("encode");
    assert_eq!(
        CausalDigest::decode_from_slice(&bad_digest_bytes),
        Err(WireError::InvalidData)
    );

    // ZigZag signed i64 boundaries roundtrip cleanly
    let mut w = delta_crdt::WireWriter::new();
    let samples = [0i64, 1, -1, 42, -42, i64::MIN, i64::MAX, i64::MIN + 1];
    for &v in &samples {
        w.write_i64(v).expect("write i64");
    }
    let buf = w.into_bytes();
    let mut r = delta_crdt::WireReader::new(&buf).expect("reader");
    for &v in &samples {
        assert_eq!(r.read_i64().expect("read i64"), v);
    }
    r.finish().expect("no trailing bytes");
}
