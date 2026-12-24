//! Regression tests for CPU-exhaustion payloads: each valid message below used
//! to cost super-linear time (seconds to minutes for a few MB). Every case
//! must now finish well inside a generous wall-clock budget, even in debug
//! builds on a loaded host.

#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use std::time::{Duration, Instant};

use delta_crdt::{
    AwOrSet, CausalContext, DeltaCrdt, Dot, Fugue, JoinSemilattice, LwwMap, StabilityTracker,
    WireDecode, WireEncode, WireTag, WireWriter,
};

/// Budget for each adversarial operation (the pre-fix cost was 10x-1000x more).
const BUDGET: Duration = Duration::from_secs(20);

fn timed<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let start = Instant::now();
    let out = f();
    let took = start.elapsed();
    assert!(took < BUDGET, "{label} took {took:?} (budget {BUDGET:?})");
    out
}

fn dot(r: u64, s: u64) -> Dot {
    Dot::new(r, s).unwrap()
}

/// Element `0x00` holds dots of replicas `n/2+1..=n`, element `0x01`
/// holds `1..=n/2`, so naive per-dot interval insertion shifts the whole
/// interval vector on every dot.
fn split_replica_aworset(n: u64) -> Vec<u8> {
    let ctx = CausalContext::from_dots((1..=n).map(|r| dot(r, 1)).collect()).unwrap();
    let mut w = WireWriter::begin(WireTag::AwOrSet).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(2).unwrap();
    for (elem, range) in [(0u8, n / 2 + 1..=n), (1u8, 1..=n / 2)] {
        w.write_u8(elem).unwrap();
        w.write_usize(range.clone().count()).unwrap();
        for r in range {
            w.write_dot(dot(r, 1)).unwrap();
        }
    }
    w.into_bytes()
}

#[test]
fn dot_store_decode_and_digest_are_linear() {
    let bytes = split_replica_aworset(1_000_000);
    assert!(bytes.len() > 9_000_000);
    let set = timed("AwOrSet decode (1M replicas)", || {
        AwOrSet::<u8>::decode_from_slice(&bytes).unwrap()
    });
    // `live_context()` drives digest / delta_since / clear.
    let digest = timed("AwOrSet digest", || set.digest());
    assert_eq!(digest.live.interval_count(), 1_000_000);
    timed("AwOrSet delta_since", || set.delta_since(&digest));
    let mut copy = set.clone();
    timed("AwOrSet clear", || copy.clear());
}

#[test]
fn lwwmap_decode_is_linear() {
    let n = 1_000_000u64;
    let ctx = CausalContext::from_dots((1..=n).map(|r| dot(r, 1)).collect()).unwrap();
    let mut w = WireWriter::begin(WireTag::LwwMap).unwrap();
    ctx.encode_body(&mut w).unwrap();
    w.write_usize(2).unwrap();
    for (key, range) in [(0u8, n / 2 + 1..=n), (1u8, 1..=n / 2)] {
        w.write_u8(key).unwrap();
        w.write_usize(range.clone().count()).unwrap();
        for r in range {
            w.write_dot(dot(r, 1)).unwrap();
            w.write_u64(r).unwrap();
            w.write_u8(0).unwrap();
        }
    }
    let bytes = w.into_bytes();
    let map = timed("LwwMap decode (1M replicas)", || {
        LwwMap::<u8, u8>::decode_from_slice(&bytes).unwrap()
    });
    timed("LwwMap digest", || map.digest());
}

#[test]
fn dot_store_join_merges_per_element_dots_linearly() {
    // Self holds one element with the odd replicas' dots; the delta adds the
    // even replicas' dots to the same element (interleaved insertion points).
    let n = 1_000_000u64;
    let build = |parity: u64| {
        let dots: Vec<Dot> = (1..=n)
            .filter(|r| r % 2 == parity)
            .map(|r| dot(r, 1))
            .collect();
        let ctx = CausalContext::from_dots(dots.clone()).unwrap();
        let mut w = WireWriter::begin(WireTag::AwOrSet).unwrap();
        ctx.encode_body(&mut w).unwrap();
        w.write_usize(1).unwrap();
        w.write_u8(7).unwrap();
        w.write_usize(dots.len()).unwrap();
        for d in dots {
            w.write_dot(d).unwrap();
        }
        AwOrSet::<u8>::decode_from_slice(&w.into_bytes()).unwrap()
    };
    let mut odd = build(1);
    let even = build(0);
    timed("AwOrSet join of interleaved dots", || odd.join(&even));
    assert_eq!(odd.live_dot_count(), n as usize);
}

/// Writes one `Fugue<char>` node (`value` live).
fn write_node(w: &mut WireWriter, d: Dot, parent: Option<Dot>, right: bool, ro: Option<Dot>) {
    w.write_dot(d).unwrap();
    match parent {
        None => w.write_u8(0).unwrap(),
        Some(p) => {
            w.write_u8(1).unwrap();
            w.write_dot(p).unwrap();
        }
    }
    w.write_u8(u8::from(right)).unwrap();
    match ro {
        None => w.write_u8(0).unwrap(),
        Some(r) => {
            w.write_u8(1).unwrap();
            w.write_dot(r).unwrap();
        }
    }
    w.write_u8(1).unwrap();
    w.write_char('x').unwrap();
}

fn fugue_message(nodes: &[(Dot, Option<Dot>, bool, Option<Dot>)]) -> Vec<u8> {
    let ctx = CausalContext::from_dots(nodes.iter().map(|n| n.0).collect()).unwrap();
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    ctx.encode_body(&mut w).unwrap();
    for _ in 0..3 {
        CausalContext::new().encode_body(&mut w).unwrap();
    }
    w.write_usize(nodes.len()).unwrap();
    for &(d, p, right, ro) in nodes {
        write_node(&mut w, d, p, right, ro);
    }
    w.into_bytes()
}

#[test]
fn fugue_deep_chain_with_wide_sibling_group_rebuilds_fast() {
    // Chain A_1..A_d of right children, P under A_d, then k right children of P
    // whose right_origins point at distinct chain nodes (deep LCA walks).
    let (d, k) = (300_000u64, 100_000u64);
    let mut nodes = Vec::new();
    for i in 1..=d {
        let parent = if i == 1 { None } else { Some(dot(1, i - 1)) };
        nodes.push((dot(1, i), parent, true, None));
    }
    let p = dot(2, 1);
    nodes.push((p, Some(dot(1, d)), true, None));
    for j in 1..=k {
        nodes.push((dot(3, j), Some(p), true, Some(dot(1, 1 + (j * 7919) % d))));
    }
    nodes.sort_by_key(|n| n.0);
    let bytes = fugue_message(&nodes);
    let doc = timed("Fugue decode deep-chain sibling bomb", || {
        Fugue::<char>::decode_from_slice(&bytes).unwrap()
    });
    assert_eq!(doc.len() as u64, d + 1 + k);
    // Every later structural join used to pay the same cost again.
    let mut joined = doc.clone();
    let mut other = Fugue::<char>::new();
    other.join(&doc);
    let delta = other.insert(9, 5, 'y').unwrap();
    timed("structural join after bomb", || joined.join(&delta));
    assert_eq!(joined.to_vec(), other.to_vec());
}

#[test]
fn fugue_recursive_right_origin_pairs_rebuild_fast() {
    // Pairs (a_i, b_i) are right siblings under P_i with ro(a_i) = b_{i-1} and
    // ro(b_i) = a_{i-1}: comparing them recursed through every earlier pair.
    let pairs = 40_000u64;
    let mut nodes = Vec::new();
    for i in 1..=pairs {
        let p = dot(1, i);
        let parent = if i == 1 { None } else { Some(dot(1, i - 1)) };
        nodes.push((p, parent, true, None));
        let (ro_a, ro_b) = if i == 1 {
            (None, Some(dot(1, 1)))
        } else {
            (Some(dot(3, i - 1)), Some(dot(2, i - 1)))
        };
        nodes.push((dot(2, i), Some(p), true, ro_a));
        nodes.push((dot(3, i), Some(p), true, ro_b));
    }
    nodes.sort_by_key(|n| n.0);
    let bytes = fugue_message(&nodes);
    let doc = timed("Fugue decode recursive pair chain", || {
        Fugue::<char>::decode_from_slice(&bytes).unwrap()
    });
    assert_eq!(doc.len() as u64, 3 * pairs);
}

#[test]
fn join_through_long_pruned_chain_resolves_each_node_once() {
    // Message 1 prunes x_1..x_k; message 2 then carries the chain x_1..x_k
    // (now pruned) plus m live children of x_k. Each child used to walk the
    // whole pruned chain to find its new parent.
    let (k, m) = (100_000u64, 100_000u64);
    let xs = CausalContext::from_dots((1..=k).map(|i| dot(1, i)).collect()).unwrap();
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    for ctx in [&xs, &xs, &xs, &CausalContext::new()] {
        ctx.encode_body(&mut w).unwrap();
    }
    w.write_usize(0).unwrap();
    let prune_msg = w.into_bytes();

    let mut all: Vec<Dot> = (1..=k).map(|i| dot(1, i)).collect();
    all.extend((1..=m).map(|j| dot(2, j)));
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    CausalContext::from_dots(all)
        .unwrap()
        .encode_body(&mut w)
        .unwrap();
    xs.encode_body(&mut w).unwrap();
    CausalContext::new().encode_body(&mut w).unwrap();
    CausalContext::new().encode_body(&mut w).unwrap();
    w.write_usize((k + m) as usize).unwrap();
    for i in 1..=k {
        w.write_dot(dot(1, i)).unwrap();
        if i == 1 {
            w.write_u8(0).unwrap();
        } else {
            w.write_u8(1).unwrap();
            w.write_dot(dot(1, i - 1)).unwrap();
        }
        w.write_u8(1).unwrap();
        w.write_u8(0).unwrap();
        w.write_u8(0).unwrap();
    }
    for j in 1..=m {
        write_node(&mut w, dot(2, j), Some(dot(1, k)), true, None);
    }
    let nodes_msg = w.into_bytes();

    let mut doc = Fugue::<char>::decode_from_slice(&prune_msg).unwrap();
    let nodes = Fugue::<char>::decode_from_slice(&nodes_msg).unwrap();
    timed("join through 100k-long pruned chain", || doc.join(&nodes));
    assert_eq!(doc.len() as u64, m);
    assert_eq!(doc.node_count() as u64, m);
}

#[test]
fn remote_single_char_deltas_do_not_rebuild_the_document() {
    let n = 80_000usize;
    let mut a = Fugue::<char>::new();
    for i in 0..n {
        let _ = a.insert(1, i, 'a').unwrap();
    }
    let mut b = a.clone();
    // Peer B types 200 characters in the middle; A applies each delta.
    let start = Instant::now();
    for i in 0..200 {
        let delta = b.insert(2, n / 2 + i, 'b').unwrap();
        a.join(&delta);
    }
    let took = start.elapsed();
    assert_eq!(a.to_vec(), b.to_vec());
    assert!(
        took < Duration::from_secs(4),
        "200 remote keystrokes on an {n}-node doc took {took:?}"
    );
}

#[test]
fn local_paste_into_deep_document_is_not_quadratic() {
    // Forward-typed text is one deep right chain; pasting in the middle used
    // to walk to the root for every pasted character.
    let n = 60_000usize;
    let mut a = Fugue::<char>::new();
    for i in 0..n {
        let _ = a.insert(1, i, 'a').unwrap();
    }
    let start = Instant::now();
    for i in 0..5_000 {
        let _ = a.insert(1, n / 2 + i, 'p').unwrap();
    }
    let took = start.elapsed();
    assert!(
        took < Duration::from_secs(4),
        "5000-char paste took {took:?}"
    );
}

#[test]
fn bulk_paste_and_its_remote_join_are_linear() {
    let n = 100_000usize;
    let mut a = Fugue::<char>::new();
    let text: Vec<char> = vec!['a'; n];
    let _ = a.insert_slice(1, 0, &text).unwrap();
    let mut b = a.clone();
    let paste: Vec<char> = vec!['p'; 100_000];
    let delta = timed("100k-char paste", || {
        b.insert_slice(2, n / 2, &paste).unwrap()
    });
    timed("remote join of 100k-char paste", || a.join(&delta));
    assert_eq!(a.len(), 200_000);
    assert_eq!(a.to_vec(), b.to_vec());
}

#[test]
fn local_edits_with_a_fragmented_own_context_are_not_quadratic() {
    // The local replica's own dots arrive as 100k separate intervals
    // (seq 2, 4, 6, ...); every next-dot allocation used to scan them all.
    let n = 100_000u64;
    let nodes: Vec<_> = (1..=n).map(|i| (dot(1, 2 * i), None, true, None)).collect();
    let mut doc = Fugue::<char>::decode_from_slice(&fugue_message(&nodes)).unwrap();
    let text = vec!['y'; 50_000];
    timed("50k-char paste with 100k own intervals", || {
        doc.insert_slice(1, 0, &text).unwrap()
    });
    timed("5k single inserts with 100k own intervals", || {
        for i in 0..5_000 {
            let _ = doc.insert(1, i, 'z').unwrap();
        }
    });
}

#[test]
fn tombstone_gc_of_long_deleted_run_is_not_quadratic() {
    let n = 40_000usize;
    let mut a = Fugue::<char>::new();
    for i in 0..n {
        let _ = a.insert(1, i, 'a').unwrap();
    }
    for _ in 0..n {
        let _ = a.delete(0).unwrap();
    }
    let mut tracker = StabilityTracker::new([1]);
    tracker.observe_local(1, a.context(), a.deleted_context());
    let gc = timed("compact 40k-tombstone chain", || {
        a.compact_tombstones(&tracker)
    });
    assert_eq!(a.tombstone_count(), 0);
    let mut b = Fugue::<char>::new();
    timed("apply GC delta", || b.join(&gc));
}
