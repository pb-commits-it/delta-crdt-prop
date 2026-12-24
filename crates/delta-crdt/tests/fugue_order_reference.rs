//! Differential test: the `O(n log n)` order-maintenance rebuild must produce
//! exactly the visible order of the original depth-walking `FugueMax`
//! comparator on random structures, including orphans, missing
//! `right_origin`s, crowded sibling groups and cycles.

#![allow(clippy::cast_possible_truncation, clippy::too_many_lines)]

use delta_crdt::{CausalContext, Dot, Fugue, WireDecode, WireEncode, WireTag, WireWriter};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[derive(Clone, Copy)]
struct RawNode {
    dot: Dot,
    parent: Option<Dot>,
    right: bool,
    right_origin: Option<Dot>,
    live: bool,
}

/// Encodes a raw node list as a `Fugue<char>` wire message (values `a`..).
pub(crate) fn encode_raw(nodes: &[RawNode]) -> Vec<u8> {
    let dots: Vec<Dot> = nodes.iter().map(|n| n.dot).collect();
    let deleted: Vec<Dot> = nodes.iter().filter(|n| !n.live).map(|n| n.dot).collect();
    let ctx = CausalContext::from_dots(dots).unwrap();
    let deleted = CausalContext::from_dots(deleted).unwrap();
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    ctx.encode_body(&mut w).unwrap();
    deleted.encode_body(&mut w).unwrap();
    CausalContext::new().encode_body(&mut w).unwrap();
    CausalContext::new().encode_body(&mut w).unwrap();
    w.write_usize(nodes.len()).unwrap();
    for (i, n) in nodes.iter().enumerate() {
        w.write_dot(n.dot).unwrap();
        match n.parent {
            None => w.write_u8(0).unwrap(),
            Some(d) => {
                w.write_u8(1).unwrap();
                w.write_dot(d).unwrap();
            }
        }
        w.write_u8(u8::from(n.right)).unwrap();
        match n.right_origin.filter(|_| n.right) {
            None => w.write_u8(0).unwrap(),
            Some(d) => {
                w.write_u8(1).unwrap();
                w.write_dot(d).unwrap();
            }
        }
        if n.live {
            w.write_u8(1).unwrap();
            w.write_char(char::from_u32(0x4E00 + i as u32).unwrap())
                .unwrap();
        } else {
            w.write_u8(0).unwrap();
        }
    }
    w.into_bytes()
}

/// Reference: the original readiness + recursive depth-walking comparator.
fn reference_order(nodes: &[RawNode]) -> Vec<char> {
    let n = nodes.len();
    let root = n;
    let missing = n + 1;
    let find = |d: Option<Dot>, me: usize| match d {
        None => root,
        Some(d) => match nodes.binary_search_by_key(&d, |x| x.dot) {
            Ok(i) if i != me => i,
            _ => missing,
        },
    };
    let parent: Vec<usize> = (0..n).map(|i| find(nodes[i].parent, i)).collect();
    let ro: Vec<usize> = (0..n)
        .map(|i| {
            if nodes[i].right {
                find(nodes[i].right_origin, i)
            } else {
                root
            }
        })
        .collect();
    // Fixpoint readiness (quadratic, obviously correct).
    let mut depth = vec![0usize; n];
    loop {
        let mut progress = false;
        for i in 0..n {
            if depth[i] != 0 {
                continue;
            }
            let ok = |s: usize| s == root || (s < n && depth[s] != 0);
            if ok(parent[i]) && ok(ro[i]) {
                depth[i] = if parent[i] == root {
                    1
                } else {
                    depth[parent[i]] + 1
                };
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    let side = |i: usize| nodes[i].right;
    let cmp_tree = |mut x: usize, mut y: usize| -> std::cmp::Ordering {
        use std::cmp::Ordering;
        loop {
            if x == y {
                return Ordering::Equal;
            }
            let (mut cx, mut cy) = (x, y);
            while depth[cx] > depth[cy] {
                if parent[cx] == cy {
                    return if side(cx) {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                }
                cx = parent[cx];
            }
            while depth[cy] > depth[cx] {
                if parent[cy] == cx {
                    return if side(cy) {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    };
                }
                cy = parent[cy];
            }
            while parent[cx] != parent[cy] {
                cx = parent[cx];
                cy = parent[cy];
            }
            match (side(cx), side(cy)) {
                (false, true) => return Ordering::Less,
                (true, false) => return Ordering::Greater,
                (false, false) => return cx.cmp(&cy),
                (true, true) => {
                    let (rx, ry) = (ro[cx], ro[cy]);
                    if rx == ry {
                        return cx.cmp(&cy);
                    }
                    if rx == root {
                        return Ordering::Less;
                    }
                    if ry == root {
                        return Ordering::Greater;
                    }
                    x = ry;
                    y = rx;
                }
            }
        }
    };
    let mut out = Vec::new();
    let mut ready: Vec<usize> = (0..n).filter(|&i| depth[i] != 0).collect();
    ready.sort_by(|&a, &b| cmp_tree(a, b));
    for i in ready {
        if nodes[i].live {
            out.push(char::from_u32(0x4E00 + i as u32).unwrap());
        }
    }
    out
}

fn random_nodes(rng: &mut Rng, n: usize) -> Vec<RawNode> {
    let replicas = 1 + rng.below(3);
    let mut dots: Vec<Dot> = (0..n)
        .map(|i| Dot::new(1 + rng.below(replicas), 1 + i as u64).unwrap())
        .collect();
    dots.sort();
    dots.dedup();
    // Acyclic mode draws dependencies only from earlier dots so every node is
    // ready; chaotic mode allows cycles, self-free forward links and unknowns.
    let acyclic = rng.below(4) != 0;
    let pick = |rng: &mut Rng, dots: &[Dot], me: usize| -> Option<Dot> {
        if acyclic {
            return if me == 0 || rng.below(8) == 0 {
                None
            } else {
                Some(dots[rng.below(me as u64) as usize])
            };
        }
        match rng.below(10) {
            0 => None,
            1 => Some(Dot::new(99, 1 + rng.below(1000)).unwrap()),
            _ => Some(dots[rng.below(dots.len() as u64) as usize]),
        }
    };
    dots.iter()
        .enumerate()
        .map(|(me, &dot)| {
            let mut parent = pick(rng, &dots, me);
            if parent == Some(dot) {
                parent = None;
            }
            let right = rng.below(3) != 0;
            let mut right_origin = pick(rng, &dots, me);
            if right_origin == Some(dot) {
                right_origin = None;
            }
            RawNode {
                dot,
                parent,
                right,
                right_origin,
                live: rng.below(4) != 0,
            }
        })
        .collect()
}

#[test]
fn rebuild_matches_reference_comparator_on_random_structures() {
    let mut rng = Rng(0x00F0_6E0D_2026_1224);
    let mut visible_total = 0usize;
    for trial in 0..3000 {
        let n = 1 + (trial % 60);
        let nodes = random_nodes(&mut rng, n);
        let bytes = encode_raw(&nodes);
        let fugue = Fugue::<char>::decode_from_slice(&bytes).expect("valid structure");
        assert_eq!(
            fugue.to_vec(),
            reference_order(&nodes),
            "trial {trial}: order mismatch"
        );
        assert_eq!(fugue.encode_to_vec().unwrap(), bytes);
        visible_total += fugue.len();
    }
    assert!(
        visible_total > 30_000,
        "generator too sparse: {visible_total}"
    );
}

/// The incremental insert path (no rebuild) must always agree with a full
/// rebuild of the same state, across random concurrent editing, reordered and
/// duplicated delivery, orphans, and tombstone GC.
#[test]
fn incremental_placement_matches_full_rebuild() {
    use delta_crdt::{JoinSemilattice, StabilityTracker};
    let mut rng = Rng(0x1A7E_5EED_0000_0006);
    for trial in 0..25 {
        let peers = 3usize;
        let mut docs: Vec<Fugue<char>> = (0..peers).map(|_| Fugue::new()).collect();
        let mut inflight: Vec<(usize, Fugue<char>)> = Vec::new();
        for step in 0..400 {
            let p = rng.below(peers as u64) as usize;
            let doc = &mut docs[p];
            let delta = if doc.is_empty() || rng.below(4) != 0 {
                let idx = rng.below(doc.len() as u64 + 1) as usize;
                let ch = char::from_u32(0x61 + rng.below(26) as u32).unwrap();
                doc.insert(p as u64 + 1, idx, ch).unwrap()
            } else {
                let idx = rng.below(doc.len() as u64) as usize;
                doc.delete(idx).unwrap()
            };
            for q in 0..peers {
                if q != p {
                    inflight.push((q, delta.clone()));
                }
            }
            // Deliver a random in-flight delta (reordering creates orphans).
            for _ in 0..2 {
                if inflight.is_empty() {
                    break;
                }
                let k = rng.below(inflight.len() as u64) as usize;
                let (q, d) = if rng.below(8) == 0 {
                    inflight[k].clone()
                } else {
                    inflight.swap_remove(k)
                };
                docs[q].join(&d);
                let rebuilt =
                    Fugue::<char>::decode_from_slice(&docs[q].encode_to_vec().unwrap()).unwrap();
                assert_eq!(
                    docs[q].to_vec(),
                    rebuilt.to_vec(),
                    "trial {trial} step {step}: incremental order diverged"
                );
            }
        }
        for (q, d) in inflight.drain(..) {
            docs[q].join(&d);
        }
        // GC round, then keep editing so the post-GC caches are exercised.
        let mut tracker = StabilityTracker::new(1..=peers as u64);
        for (i, d) in docs.iter().enumerate() {
            tracker.observe_local(i as u64 + 1, d.context(), d.deleted_context());
        }
        let gc = docs[0].compact_tombstones(&tracker);
        for d in docs.iter_mut().skip(1) {
            d.join(&gc);
        }
        for _ in 0..50 {
            let idx = rng.below(docs[1].len() as u64 + 1) as usize;
            let delta = docs[1].insert(2, idx, 'z').unwrap();
            docs[0].join(&delta);
            let rebuilt =
                Fugue::<char>::decode_from_slice(&docs[0].encode_to_vec().unwrap()).unwrap();
            assert_eq!(docs[0].to_vec(), rebuilt.to_vec(), "trial {trial}: post-GC");
            assert_eq!(docs[0].to_vec(), docs[1].to_vec());
        }
    }
}

/// `insert_slice` must be indistinguishable from repeated `insert` calls.
#[test]
fn insert_slice_matches_repeated_insert() {
    use delta_crdt::JoinSemilattice;
    let mut rng = Rng(0x5EED_511C_E000_0001);
    for _ in 0..200 {
        let mut base = Fugue::<char>::new();
        for _ in 0..rng.below(30) {
            let idx = rng.below(base.len() as u64 + 1) as usize;
            let _ = base.insert(1, idx, 'b').unwrap();
            if rng.below(3) == 0 && !base.is_empty() {
                let del = rng.below(base.len() as u64) as usize;
                let _ = base.delete(del).unwrap();
            }
        }
        let text: Vec<char> = (0..=rng.below(12))
            .map(|i| char::from_u32(0x61 + i as u32).unwrap())
            .collect();
        let at = rng.below(base.len() as u64 + 1) as usize;
        let mut one = base.clone();
        let mut acc = Fugue::<char>::new();
        for (k, &ch) in text.iter().enumerate() {
            acc.join(&one.insert(2, at + k, ch).unwrap());
        }
        let mut bulk = base.clone();
        let delta = bulk.insert_slice(2, at, &text).unwrap();
        assert_eq!(bulk, one);
        assert_eq!(bulk.to_vec(), one.to_vec());
        assert_eq!(delta, acc);
        let mut remote = base.clone();
        remote.join(&delta);
        assert_eq!(remote.to_vec(), bulk.to_vec());
    }
    let mut f = Fugue::<char>::new();
    assert!(f.insert_slice(1, 1, &['x']).is_err());
    assert!(f.insert_slice(1, 0, &[]).unwrap().is_bottom());
}

/// Deltas returned by `insert` may hold an orphan; joining into a delta object
/// must order exactly like a full rebuild of the same state.
#[test]
fn joins_into_delta_objects_match_a_rebuild() {
    use delta_crdt::JoinSemilattice;
    // Child delta first, then its parent.
    let mut source = Fugue::<char>::new();
    let a = source.insert(1, 0, 'a').unwrap();
    let mut b = source.insert(1, 1, 'b').unwrap();
    b.join(&a);
    let rebuilt = Fugue::<char>::decode_from_slice(&b.encode_to_vec().unwrap()).unwrap();
    assert_eq!(b.to_text(), "ab");
    assert_eq!(b.to_vec(), rebuilt.to_vec());
    // Two concurrent root inserts joined into a delta object.
    let mut p = Fugue::<char>::new();
    let mut pd = p.insert(2, 0, 'B').unwrap();
    let mut q = Fugue::<char>::new();
    let qd = q.insert(1, 0, 'A').unwrap();
    pd.join(&qd);
    let rebuilt = Fugue::<char>::decode_from_slice(&pd.encode_to_vec().unwrap()).unwrap();
    assert_eq!(pd.to_text(), rebuilt.to_text());
    let mut merged = p.clone();
    merged.join(&q);
    assert_eq!(pd.to_text(), merged.to_text());
}

/// Two states that disagree on the structure of the same dot (only possible
/// with adversarial input) must still join commutatively.
#[test]
fn same_dot_structure_collision_joins_commutatively() {
    use delta_crdt::JoinSemilattice;
    let mut x = Fugue::<char>::new();
    let _ = x.insert(1, 0, 'a').unwrap();
    let _ = x.insert(2, 1, 'b').unwrap();
    let mut y = Fugue::<char>::new();
    let _ = y.insert(2, 0, 'b').unwrap();
    let xy = x.merged(&y);
    let yx = y.merged(&x);
    assert_eq!(xy, yx);
    assert_eq!(xy.encode_to_vec().unwrap(), yx.encode_to_vec().unwrap());
    assert_eq!(xy.to_vec(), yx.to_vec());
    assert_eq!(xy.merged(&xy), xy);
}

/// Chunked anti-entropy reaches exactly the state an unbounded delta reaches.
#[test]
fn bounded_delta_chunks_converge_like_one_delta() {
    use delta_crdt::{DeltaCrdt, JoinSemilattice, LwwMap};
    let mut rng = Rng(0x00C4_0000_5EED);
    for trial in 0..40usize {
        let mut a = Fugue::<char>::new();
        let mut b = Fugue::<char>::new();
        let mut ma = LwwMap::<u8, u8>::new();
        let mut mb = LwwMap::<u8, u8>::new();
        for _ in 0..300 {
            let (doc, map, rep) = if rng.below(2) == 0 {
                (&mut a, &mut ma, 1)
            } else {
                (&mut b, &mut mb, 2)
            };
            if doc.is_empty() || rng.below(4) != 0 {
                let idx = rng.below(doc.len() as u64 + 1) as usize;
                let _ = doc.insert(rep, idx, 'q').unwrap();
            } else {
                let idx = rng.below(doc.len() as u64) as usize;
                let _ = doc.delete(idx).unwrap();
            }
            let key = rng.below(40) as u8;
            if rng.below(5) == 0 {
                let _ = map.remove(&key);
            } else {
                let _ = map.put(rep, key, rng.below(9) as u8, rng.below(5)).unwrap();
            }
        }
        let want_doc = b.merged(&a);
        let want_map = mb.merged(&ma);
        let chunk = 1 + trial % 7;
        let (mut rounds, mut done) = (0, false);
        while !done {
            let (delta, complete) = a.delta_since_bounded(&b.digest(), chunk, |_| 1);
            let delta = Fugue::<char>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap();
            b.join(&delta);
            done = complete;
            rounds += 1;
            assert!(rounds < 10_000);
        }
        let mut done = false;
        while !done {
            let (delta, complete) = ma.delta_since_bounded(&mb.digest(), chunk, |_, _| 1);
            let delta =
                LwwMap::<u8, u8>::decode_from_slice(&delta.encode_to_vec().unwrap()).unwrap();
            mb.join(&delta);
            done = complete;
        }
        assert_eq!(b, want_doc, "trial {trial}: chunked Fugue sync diverged");
        assert_eq!(b.to_vec(), want_doc.to_vec());
        assert_eq!(mb, want_map, "trial {trial}: chunked LwwMap sync diverged");
    }
}

/// Byte-bounded chunks stay within budget even when the context differences
/// are heavily fragmented, and still converge.
#[test]
fn byte_bounded_chunks_cap_fragmented_contexts() {
    use delta_crdt::{DeltaCrdt, JoinSemilattice, LwwMap};
    let budget = 16 * 1024;
    // 30k scattered deletions of nodes the peer has never seen, plus text.
    let mut a = Fugue::<char>::new();
    let _ = a.insert_slice(1, 0, &vec!['t'; 5_000]).unwrap();
    let mut w = WireWriter::begin(WireTag::Fugue).unwrap();
    let scattered =
        CausalContext::from_dots((1..=30_000).map(|i| Dot::new(7, 2 * i).unwrap()).collect())
            .unwrap();
    for ctx in [
        &CausalContext::new(),
        &scattered,
        &CausalContext::new(),
        &CausalContext::new(),
    ] {
        ctx.encode_body(&mut w).unwrap();
    }
    w.write_usize(0).unwrap();
    a.join(&Fugue::<char>::decode_from_slice(&w.into_bytes()).unwrap());
    let mut b = Fugue::<char>::new();
    let mut rounds = 0;
    loop {
        let (delta, complete) = a.delta_since_bounded(&b.digest(), budget, |_| 48);
        let bytes = delta.encode_to_vec().unwrap();
        assert!(
            bytes.len() <= budget + 1024,
            "chunk of {} bytes",
            bytes.len()
        );
        b.join(&Fugue::<char>::decode_from_slice(&bytes).unwrap());
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 10_000);
    }
    assert!(rounds > 2);
    assert_eq!(b, a);
    // LwwMap whose removals are fragmented across 20k replicas.
    let mut m = LwwMap::<u8, u8>::new();
    for r in 1..=20_000u64 {
        let _ = m.put(r, (r % 200) as u8, 1, r).unwrap();
    }
    let mut peer = LwwMap::<u8, u8>::new();
    let mut rounds = 0;
    loop {
        let (delta, complete) = m.delta_since_bounded(&peer.digest(), budget, |_, _| 24);
        let bytes = delta.encode_to_vec().unwrap();
        assert!(
            bytes.len() <= budget + 1024,
            "map chunk of {} bytes",
            bytes.len()
        );
        peer.join(&LwwMap::<u8, u8>::decode_from_slice(&bytes).unwrap());
        rounds += 1;
        if complete {
            break;
        }
        assert!(rounds < 10_000);
    }
    assert!(rounds > 2);
    assert_eq!(peer, m);
}
