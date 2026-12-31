//! Causal Last-Writer-Wins Map (`LWW-Map`) delta-state CRDT.
//!
//! Modeled as a causal `DotMap<K, DotFun<LwwValue<V>>>`:
//! - **Causal-Overwrite:** a causally subsequent `put` supersedes all locally
//!   observed dots for that key regardless of local clock skew.
//! - **LWW Concurrent Resolution:** concurrent writes to the same key remain
//!   tracked until superseded and resolve deterministically on read by total
//!   order `(timestamp, dot.replica(), dot.seq(), value)`.
//! - **Observed-Remove with Zero Tombstones:** `remove(&k)` retires observed
//!   dots into the [`CausalContext`], guaranteeing strict join-semilattice
//!   associativity even under concurrent writes and deletions.

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;

use crate::context::{CausalContext, ContextError};
use crate::dot::{Dot, ReplicaId};
use crate::map::OrderedMap;
use crate::wire::{WireAtom, WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};
use crate::{CausalDigest, DeltaCrdt, JoinSemilattice};

/// Timestamped value stored inside an [`LwwMap`] dot entry.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LwwValue<V> {
    /// Logical or wall-clock timestamp used to break ties among concurrent writes.
    pub timestamp: u64,
    /// Stored value payload.
    pub value: V,
}

type DotValues<V> = Vec<(Dot, LwwValue<V>)>;

/// Causal Last-Writer-Wins Map with Observed-Remove semantics and zero tombstones.
#[derive(Clone, Debug)]
pub struct LwwMap<K: Ord, V> {
    entries: OrderedMap<K, DotValues<V>>,
    ctx: CausalContext,
    state_version: u64,
}

impl<K: Ord + PartialEq, V: PartialEq> PartialEq for LwwMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.ctx == other.ctx
    }
}

impl<K: Ord + Eq, V: Eq> Eq for LwwMap<K, V> {}

impl<K: Ord, V> Default for LwwMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<V: Ord + Clone> LwwMap<Vec<u8>, V> {
    /// Removes all keys falling inside any `[lo, hi)` byte range in
    /// `O(ranges * log n + m log n)` time without scanning unrelated keys.
    #[must_use]
    pub(crate) fn remove_byte_ranges(&mut self, ranges: &[(Vec<u8>, Vec<u8>)]) -> Self {
        let mut to_remove: Vec<Vec<u8>> = Vec::new();
        for (lo, hi) in ranges {
            self.entries
                .collect_range_keys(lo, hi, |_| true, &mut to_remove);
        }
        if to_remove.is_empty() {
            return Self::bottom();
        }
        let mut retired: Vec<Dot> = Vec::new();
        for key in &to_remove {
            if let Some(vals) = self.entries.remove(key.as_slice()) {
                for (dot, _) in vals {
                    retired.push(dot);
                }
            }
        }
        if retired.is_empty() {
            return Self::bottom();
        }
        let delta_ctx = CausalContext::from_dot_set(retired);
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            entries: OrderedMap::new(),
            ctx: delta_ctx,
            state_version: 0,
        }
    }
}

impl<K: Ord, V> LwwMap<K, V> {
    /// Creates an empty `LWW-Map` (bottom element).
    pub fn new() -> Self {
        Self {
            entries: OrderedMap::new(),
            ctx: CausalContext::new(),
            state_version: 0,
        }
    }

    /// Returns the monotonic state version counter, bumped on every mutation or join.
    pub const fn state_version(&self) -> u64 {
        self.state_version
    }

    /// Returns the number of live keys in the map.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the map has no live keys.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if `key` is currently present in the map.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.entries.contains_key(key)
    }

    /// Iterates over live keys in strictly ascending order.
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> + DoubleEndedIterator {
        self.entries.keys()
    }

    /// Returns all currently live concurrent `(Dot, LwwValue<V>)` entries for `key`.
    pub fn concurrent_values<Q>(&self, key: &Q) -> &[(Dot, LwwValue<V>)]
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.entries.get(key).map_or(&[], Vec::as_slice)
    }

    /// Iterates over raw `(key, concurrent_dot_values)` entries in ascending key order.
    pub fn raw_entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (&K, &[(Dot, LwwValue<V>)])> + DoubleEndedIterator {
        self.entries.iter().map(|(k, v)| (k, v.as_slice()))
    }

    /// Constructs an [`LwwMap`] from validated `(entries, ctx)` parts, enforcing
    /// all causal dot-store invariants (strictly ascending keys, non-empty
    /// ascending unique dot lists, every live dot in `ctx`, no dot duplicated
    /// across keys).
    pub fn from_parts(
        entries: Vec<(K, DotValues<V>)>,
        ctx: CausalContext,
    ) -> Result<Self, WireError> {
        let mut all_dots: Vec<Dot> = Vec::new();
        let mut prev_key: Option<&K> = None;
        for (key, vals) in &entries {
            if let Some(pk) = prev_key {
                if key <= pk {
                    return Err(WireError::InvalidData);
                }
            }
            prev_key = Some(key);
            if vals.is_empty() {
                return Err(WireError::InvalidData);
            }
            let mut prev_dot: Option<Dot> = None;
            for (dot, _) in vals {
                if let Some(pd) = prev_dot {
                    if *dot <= pd {
                        return Err(WireError::InvalidData);
                    }
                }
                if !ctx.contains(*dot) {
                    return Err(WireError::InvalidData);
                }
                prev_dot = Some(*dot);
                all_dots.push(*dot);
            }
        }
        // One sort + linear scan rejects a dot shared by two keys.
        if CausalContext::from_dots(all_dots).is_none() {
            return Err(WireError::InvalidData);
        }
        Ok(Self {
            entries: OrderedMap::from_sorted_unique(entries),
            ctx,
            state_version: 0,
        })
    }

    /// Returns a reference to the replica's observed [`CausalContext`].
    pub fn context(&self) -> &CausalContext {
        &self.ctx
    }

    /// Returns the number of tombstones stored (always `0` for `LWW-Map`).
    pub fn tombstone_count(&self) -> usize {
        0
    }

    /// Returns the interval-compressed [`CausalContext`] of all currently live dots.
    pub fn live_context(&self) -> CausalContext {
        let mut dots: Vec<Dot> = Vec::new();
        for vals in self.entries.values() {
            for &(d, _) in vals {
                dots.push(d);
            }
        }
        CausalContext::from_dot_set(dots)
    }
}

impl<K: Ord, V: Ord> LwwMap<K, V> {
    /// Returns the winning `(Dot, &LwwValue<V>)` entry for `key`, if present.
    pub fn get_entry<Q>(&self, key: &Q) -> Option<(Dot, &LwwValue<V>)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let vals = self.entries.get(key)?;
        select_lww_winner(vals)
    }

    /// Returns the winning value for `key`, if present.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.get_entry(key).map(|(_, lv)| &lv.value)
    }

    /// Iterates over `(key, winning_value)` pairs in strictly ascending key order.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K, &V)> {
        self.entries
            .iter()
            .filter_map(|(k, vals)| select_lww_winner(vals).map(|(_, lv)| (k, &lv.value)))
    }
}

impl<K: Ord + Clone, V: Ord + Clone> LwwMap<K, V> {
    /// Sets `key` to `value` with `timestamp` on behalf of `replica`, returning
    /// the minimal delta.
    ///
    /// Causally supersedes all locally observed dots for `key`.
    pub fn put(
        &mut self,
        replica: ReplicaId,
        key: K,
        value: V,
        timestamp: u64,
    ) -> Result<Self, ContextError> {
        let dot = self.ctx.next_dot(replica)?;
        let lv = LwwValue { timestamp, value };
        let mut retired: Vec<Dot> = self
            .entries
            .insert(key.clone(), vec![(dot, lv.clone())])
            .unwrap_or_default()
            .into_iter()
            .map(|(d, _)| d)
            .collect();
        retired.push(dot);
        let delta_ctx = CausalContext::from_dot_set(retired);
        let delta_entries = OrderedMap::from_sorted_unique(vec![(key, vec![(dot, lv)])]);
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            entries: delta_entries,
            ctx: delta_ctx,
            state_version: 0,
        })
    }

    /// Removes `key` by retiring all locally observed dots for `key`, returning
    /// the minimal delta (or bottom if `key` was absent).
    #[must_use]
    pub fn remove<Q>(&mut self, key: &Q) -> Self
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let Some(old_entries) = self.entries.remove(key) else {
            return Self::bottom();
        };
        let retired: Vec<Dot> = old_entries.into_iter().map(|(d, _)| d).collect();
        let delta_ctx = CausalContext::from_sorted_dots(&retired).unwrap_or_default();
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            entries: OrderedMap::new(),
            ctx: delta_ctx,
            state_version: 0,
        }
    }

    /// Removes all locally observed keys, returning the minimal delta.
    #[must_use]
    pub fn clear(&mut self) -> Self {
        if self.entries.is_empty() {
            return Self::bottom();
        }
        let delta_ctx = self.live_context();
        self.entries.clear();
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            entries: OrderedMap::new(),
            ctx: delta_ctx,
            state_version: 0,
        }
    }

    /// Removes all locally observed keys matching `predicate` in a single linear
    /// pass (`O(n log n)` worst case across all targets), returning the minimal
    /// retirement delta.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    #[inline(never)]
    pub(crate) fn remove_where(&mut self, predicate: &mut dyn FnMut(&K) -> bool) -> Self {
        let mut retired: Vec<Dot> = Vec::new();
        self.entries.retain(|k, vals| {
            if predicate(k) {
                for &(dot, _) in vals.iter() {
                    retired.push(dot);
                }
                false
            } else {
                true
            }
        });
        if retired.is_empty() {
            return Self::bottom();
        }
        let delta_ctx = CausalContext::from_dot_set(retired);
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            entries: OrderedMap::new(),
            ctx: delta_ctx,
            state_version: 0,
        }
    }

    /// Like [`DeltaCrdt::delta_since`], but carries `(dot, value)` entries
    /// only up to a total `weight` of `budget` (at least one entry),
    /// returning `(delta, complete)`. Use `|_, _| 1` to bound the entry count,
    /// or an encoded-size estimate to bound message bytes.
    ///
    /// Live dots left out of a chunk are also left out of its context, so the
    /// peer never mistakes them for removals; applying the chunk and asking
    /// again with the peer's new digest yields the next chunk.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn delta_since_bounded(
        &self,
        peer: &CausalDigest,
        budget: usize,
        weight: impl Fn(&K, &LwwValue<V>) -> usize,
    ) -> (Self, bool) {
        let my_live = self.live_context();
        let mut raw_entries = Vec::new();
        let mut included: Vec<Dot> = Vec::new();
        let mut complete = true;
        let mut used = 0usize;
        for (key, vals) in &self.entries {
            let mut unseen: DotValues<V> = Vec::new();
            for (d, lv) in vals {
                if peer.ctx.contains(*d) {
                    continue;
                }
                let w = weight(key, lv);
                if used > 0 && used.saturating_add(w) > budget {
                    complete = false;
                    break;
                }
                used = used.saturating_add(w);
                unseen.push((*d, lv.clone()));
                included.push(*d);
            }
            if !unseen.is_empty() {
                raw_entries.push((key.clone(), unseen));
            }
            if !complete {
                break;
            }
        }
        // The chunk's context: its own live dots, plus as many removal facts
        // (dots no longer live here) as the rest of the budget allows. Live
        // dots left out are never in the context, so the peer cannot mistake
        // them for removals.
        let full_ctx = crate::compute_causal_delta_ctx(&self.ctx, &my_live, peer);
        let removals = full_ctx.difference(&my_live);
        let allowance = budget.saturating_sub(used) / CausalContext::MAX_INTERVAL_WIRE_BYTES;
        // Force at least one removal interval only when no value was taken,
        // so a near-cap value always travels alone.
        let floor = usize::from(included.is_empty());
        let (removals, all_removals) = removals.take_intervals(allowance.max(floor));
        complete &= all_removals;
        let delta_ctx = CausalContext::from_dot_set(included).union(&removals);
        let delta = Self {
            entries: OrderedMap::from_sorted_unique(raw_entries),
            ctx: delta_ctx,
            state_version: 0,
        };
        (delta, complete)
    }

    /// Computes a sound delta given only a peer's observed [`CausalContext`].
    #[must_use]
    pub fn delta_since_context(&self, peer_ctx: &CausalContext) -> Self {
        let my_live = self.live_context();
        let mut delta_entries = OrderedMap::new();
        for (key, vals) in &self.entries {
            let unseen: Vec<(Dot, LwwValue<V>)> = vals
                .iter()
                .filter(|(d, _)| !peer_ctx.contains(*d))
                .cloned()
                .collect();
            if !unseen.is_empty() {
                delta_entries.insert(key.clone(), unseen);
            }
        }
        let shared_live = my_live.intersect(peer_ctx);
        Self {
            entries: delta_entries,
            ctx: self.ctx.difference(&shared_live),
            state_version: 0,
        }
    }
}

impl<K: Ord + Clone, V: Ord + Clone> JoinSemilattice for LwwMap<K, V> {
    fn bottom() -> Self {
        Self::new()
    }

    fn is_bottom(&self) -> bool {
        self.entries.is_empty() && self.ctx.is_empty()
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn join(&mut self, other: &Self) {
        if other.is_bottom() {
            return;
        }
        #[cfg(target_arch = "wasm32")]
        {
            let a = self.entries.as_slice();
            let b = other.entries.as_slice();
            let mut merged = Vec::new();
            let (mut ia, mut ib) = (0, 0);
            while ia < a.len() || ib < b.len() {
                let (key, va, vb) = if ib >= b.len() || (ia < a.len() && a[ia].0 < b[ib].0) {
                    let row = (&a[ia].0, a[ia].1.as_slice(), &[][..]);
                    ia += 1;
                    row
                } else if ia >= a.len() || b[ib].0 < a[ia].0 {
                    let row = (&b[ib].0, &[][..], b[ib].1.as_slice());
                    ib += 1;
                    row
                } else {
                    let row = (&a[ia].0, a[ia].1.as_slice(), b[ib].1.as_slice());
                    ia += 1;
                    ib += 1;
                    row
                };
                let kept = merge_dots(va, &self.ctx, vb, &other.ctx);
                if !kept.is_empty() {
                    merged.push((key.clone(), kept));
                }
            }
            self.entries = OrderedMap::from_sorted_unique(merged);
            self.ctx.join(&other.ctx);
            self.state_version = self.state_version.wrapping_add(1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let disjoint = self.ctx.is_disjoint(&other.ctx);
            if !disjoint {
                self.entries.retain(|key, self_vals| {
                    let other_vals = other.entries.get(key);
                    self_vals.retain_mut(|(d, self_lv)| {
                        if let Some(ov) = other_vals {
                            if let Ok(idx) = ov.binary_search_by_key(d, |&(od, _)| od) {
                                if ov[idx].1 > *self_lv {
                                    *self_lv = ov[idx].1.clone();
                                }
                                return true;
                            }
                        }
                        !other.ctx.contains(*d)
                    });
                    !self_vals.is_empty()
                });
            }

            for (key, other_vals) in &other.entries {
                if disjoint {
                    if let Some(self_vals) = self.entries.get_mut(key) {
                        merge_sorted_dot_values(self_vals, other_vals);
                    } else {
                        self.entries.insert(key.clone(), other_vals.clone());
                    }
                    continue;
                }
                let added: DotValues<V> = other_vals
                    .iter()
                    .filter(|(d, _)| !self.ctx.contains(*d))
                    .cloned()
                    .collect();
                if added.is_empty() {
                    continue;
                }
                if let Some(self_vals) = self.entries.get_mut(key) {
                    merge_sorted_dot_values(self_vals, &added);
                } else {
                    self.entries.insert(key.clone(), added);
                }
            }

            self.ctx.join(&other.ctx);
            self.state_version = self.state_version.wrapping_add(1);
        }
    }
}

impl<K: Ord + Clone, V: Ord + Clone> DeltaCrdt for LwwMap<K, V> {
    type Digest = CausalDigest;

    fn digest(&self) -> Self::Digest {
        CausalDigest {
            ctx: self.ctx.clone(),
            live: self.live_context(),
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn delta_since(&self, peer: &Self::Digest) -> Self {
        self.delta_since_bounded(peer, usize::MAX, |_, _| 1).0
    }
}

impl<K: Ord + WireAtom, V: WireAtom> WireEncode for LwwMap<K, V> {
    const WIRE_TAG: WireTag = WireTag::LwwMap;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        w.write_usize(self.entries.len())?;
        for (key, vals) in &self.entries {
            key.encode_atom(w)?;
            w.write_usize(vals.len())?;
            for (dot, lv) in vals {
                w.write_dot(*dot)?;
                w.write_u64(lv.timestamp)?;
                lv.value.encode_atom(w)?;
            }
        }
        Ok(())
    }
}

impl<K: Ord + WireAtom, V: WireAtom> WireDecode for LwwMap<K, V> {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        // Minimum per key: key(MIN) + val_len(1) + 1 entry(dot(2) + ts(1) + val(MIN)).
        let min_entry = K::MIN_WIRE_BYTES
            .saturating_add(4)
            .saturating_add(V::MIN_WIRE_BYTES);
        let key_count = r.read_len(min_entry)?;
        let mut raw_entries: Vec<(K, DotValues<V>)> = Vec::with_capacity(key_count);

        for _ in 0..key_count {
            let key = K::decode_atom(r)?;
            let val_count = r.read_len(V::MIN_WIRE_BYTES.saturating_add(3))?;
            if val_count == 0 {
                return Err(WireError::InvalidData);
            }
            let mut vals = Vec::with_capacity(val_count);
            for _ in 0..val_count {
                let dot = r.read_dot()?;
                let timestamp = r.read_u64()?;
                let value = V::decode_atom(r)?;
                vals.push((dot, LwwValue { timestamp, value }));
            }
            raw_entries.push((key, vals));
        }

        Self::from_parts(raw_entries, ctx)
    }
}

fn select_lww_winner<V: Ord>(vals: &[(Dot, LwwValue<V>)]) -> Option<(Dot, &LwwValue<V>)> {
    let mut iter = vals.iter();
    let first = iter.next()?;
    let (mut best_dot, mut best_lv) = (first.0, &first.1);
    for (dot, lv) in iter {
        let key_cur = (lv.timestamp, dot.replica(), dot.seq(), &lv.value);
        let key_best = (
            best_lv.timestamp,
            best_dot.replica(),
            best_dot.seq(),
            &best_lv.value,
        );
        if key_cur > key_best {
            best_dot = *dot;
            best_lv = lv;
        }
    }
    Some((best_dot, best_lv))
}

#[cfg(target_arch = "wasm32")]
#[inline(never)]
fn merge_dots<V: Ord + Clone>(
    va: &[(Dot, LwwValue<V>)],
    ctx_a: &CausalContext,
    vb: &[(Dot, LwwValue<V>)],
    ctx_b: &CausalContext,
) -> DotValues<V> {
    let mut out = Vec::new();
    let (mut ia, mut ib) = (0, 0);
    while ia < va.len() || ib < vb.len() {
        let pick_a = ib >= vb.len() || (ia < va.len() && va[ia].0 < vb[ib].0);
        let pick_b = ia >= va.len() || (ib < vb.len() && vb[ib].0 < va[ia].0);
        if pick_a {
            if !ctx_b.contains(va[ia].0) {
                out.push(va[ia].clone());
            }
            ia += 1;
        } else if pick_b {
            if !ctx_a.contains(vb[ib].0) {
                out.push(vb[ib].clone());
            }
            ib += 1;
        } else {
            let best = if vb[ib].1 > va[ia].1 {
                &vb[ib]
            } else {
                &va[ia]
            };
            out.push(best.clone());
            ia += 1;
            ib += 1;
        }
    }
    out
}

/// Linear-time merge of two strictly ascending `(Dot, value)` lists into
/// `dst`, keeping the larger value when both sides carry the same dot.
#[cfg(not(target_arch = "wasm32"))]
fn merge_sorted_dot_values<V: Ord + Clone>(
    dst: &mut Vec<(Dot, LwwValue<V>)>,
    src: &[(Dot, LwwValue<V>)],
) {
    if let (Some(last), Some(first)) = (dst.last(), src.first()) {
        if last.0 < first.0 {
            dst.extend_from_slice(src);
            return;
        }
    }
    let mut out = Vec::with_capacity(dst.len() + src.len());
    let mut rest = core::mem::take(dst).into_iter().peekable();
    for item in src {
        while let Some(head) = rest.next_if(|h| h.0 < item.0) {
            out.push(head);
        }
        match rest.next_if(|h| h.0 == item.0) {
            Some(head) if head.1 >= item.1 => out.push(head),
            _ => out.push(item.clone()),
        }
    }
    out.extend(rest);
    *dst = out;
}
