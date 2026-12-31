//! Add-Wins Observed-Remove Set (`AW-ORSet`) causal delta-state CRDT.
//!
//! Concurrent `insert(e)` and `remove(e)` converge with Add winning. Removals
//! retire only observed dots into the [`CausalContext`], leaving zero tombstones.

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;

use crate::context::{CausalContext, ContextError};
use crate::dot::{Dot, ReplicaId};
use crate::map::OrderedMap;
use crate::wire::{WireAtom, WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};
use crate::{CausalDigest, DeltaCrdt, JoinSemilattice};

/// Add-Wins Observed-Remove Set (`AW-ORSet`) with zero-tombstone causal removals.
#[derive(Clone, Debug)]
pub struct AwOrSet<T: Ord> {
    entries: OrderedMap<T, Vec<Dot>>,
    ctx: CausalContext,
    state_version: u64,
}

impl<T: Ord + PartialEq> PartialEq for AwOrSet<T> {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.ctx == other.ctx
    }
}

impl<T: Ord + Eq> Eq for AwOrSet<T> {}

impl<T: Ord> Default for AwOrSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Ord> AwOrSet<T> {
    /// Creates an empty `AW-ORSet` (bottom element).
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

    pub(crate) fn raw_entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (&T, &[Dot])> + DoubleEndedIterator {
        self.entries.iter().map(|(k, v)| (k, v.as_slice()))
    }

    /// Returns the number of live elements in the set.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the set contains no live elements.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if `elem` is currently in the set.
    pub fn contains<Q>(&self, elem: &Q) -> bool
    where
        T: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.entries.contains_key(elem)
    }

    /// Iterates over live elements in strictly ascending order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator {
        self.entries.keys()
    }

    /// Returns a reference to the replica's observed [`CausalContext`].
    pub fn context(&self) -> &CausalContext {
        &self.ctx
    }

    /// Returns the total number of active causal dots across all live elements.
    pub fn live_dot_count(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }

    /// Returns the number of tombstones stored (always `0` for `AW-ORSet`).
    pub fn tombstone_count(&self) -> usize {
        0
    }

    pub(crate) fn live_context(&self) -> CausalContext {
        let dots: Vec<Dot> = self.entries.values().flatten().copied().collect();
        CausalContext::from_dot_set(dots)
    }
}

impl<T: Ord + Clone> AwOrSet<T> {
    /// Inserts `elem` on behalf of `replica`, returning the minimal delta.
    ///
    /// Any previously observed dots for `elem` are retired into the delta's
    /// causal context so repeated inserts compact cleanly to a single dot.
    pub fn insert(&mut self, replica: ReplicaId, elem: T) -> Result<Self, ContextError> {
        let dot = self.ctx.next_dot(replica)?;
        let mut retired = self
            .entries
            .insert(elem.clone(), vec![dot])
            .unwrap_or_default();
        retired.push(dot);
        let delta_ctx = CausalContext::from_dot_set(retired);
        let mut delta_entries = OrderedMap::with_capacity(1);
        delta_entries.insert(elem, vec![dot]);
        self.state_version = self.state_version.wrapping_add(1);
        Ok(Self {
            entries: delta_entries,
            ctx: delta_ctx,
            state_version: 0,
        })
    }

    /// Removes `elem` by retiring all locally observed dots for `elem`,
    /// returning the minimal delta (or bottom if `elem` was absent).
    #[must_use]
    pub fn remove<Q>(&mut self, elem: &Q) -> Self
    where
        T: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let Some(old_dots) = self.entries.remove(elem) else {
            return Self::bottom();
        };
        let delta_ctx = CausalContext::from_sorted_dots(&old_dots).unwrap_or_default();
        self.state_version = self.state_version.wrapping_add(1);
        Self {
            entries: OrderedMap::new(),
            ctx: delta_ctx,
            state_version: 0,
        }
    }

    /// Removes all currently observed elements, returning the minimal delta.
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

    /// Like [`DeltaCrdt::delta_since`], but carries live dots only up to a total
    /// `weight` of `budget` (at least one unseen dot when any exist), returning
    /// `(delta, complete)`.
    ///
    /// Live dots omitted from a chunk are excluded from `delta.ctx` so the peer
    /// never mistakes them for removals; remaining budget pays for removal
    /// intervals in canonical order.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn delta_since_bounded(
        &self,
        peer: &CausalDigest,
        budget: usize,
        weight: impl Fn(&T) -> usize,
    ) -> (Self, bool) {
        let my_live = self.live_context();
        let mut raw_entries: Vec<(T, Vec<Dot>)> = Vec::new();
        let mut included: Vec<Dot> = Vec::new();
        let mut complete = true;
        let mut used = 0usize;
        for (elem, dots) in &self.entries {
            let mut unseen: Vec<Dot> = Vec::new();
            let item_w = weight(elem);
            for &d in dots {
                if peer.ctx.contains(d) {
                    continue;
                }
                if used > 0 && used.saturating_add(item_w) > budget {
                    complete = false;
                    break;
                }
                used = used.saturating_add(item_w);
                unseen.push(d);
                included.push(d);
            }
            if !unseen.is_empty() {
                raw_entries.push((elem.clone(), unseen));
            }
            if !complete {
                break;
            }
        }
        let full_ctx = crate::compute_causal_delta_ctx(&self.ctx, &my_live, peer);
        let removals = full_ctx.difference(&my_live);
        let allowance = budget.saturating_sub(used) / CausalContext::MAX_INTERVAL_WIRE_BYTES;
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
    ///
    /// Prefer [`DeltaCrdt::delta_since`] with [`CausalDigest`] for optimal wire
    /// size when peers hold many retired dots.
    #[must_use]
    pub fn delta_since_context(&self, peer_ctx: &CausalContext) -> Self {
        let my_live = self.live_context();
        let mut delta_entries = OrderedMap::new();
        for (elem, dots) in &self.entries {
            let unseen: Vec<Dot> = dots
                .iter()
                .copied()
                .filter(|d| !peer_ctx.contains(*d))
                .collect();
            if !unseen.is_empty() {
                delta_entries.insert(elem.clone(), unseen);
            }
        }
        let shared_live = my_live.intersect(peer_ctx);
        let delta_ctx = self.ctx.difference(&shared_live);
        Self {
            entries: delta_entries,
            ctx: delta_ctx,
            state_version: 0,
        }
    }
}

impl<T: Ord + Clone> JoinSemilattice for AwOrSet<T> {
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
        #[cfg(not(target_arch = "wasm32"))]
        let disjoint = self.ctx.is_disjoint(&other.ctx);
        #[cfg(target_arch = "wasm32")]
        let disjoint = false;

        if !disjoint {
            self.entries.retain(|elem, self_dots| {
                let other_dots = other.entries.get(elem);
                self_dots.retain(|d| {
                    !other.ctx.contains(*d)
                        || other_dots.is_some_and(|od| od.binary_search(d).is_ok())
                });
                !self_dots.is_empty()
            });
        }

        for (elem, other_dots) in &other.entries {
            #[cfg(not(target_arch = "wasm32"))]
            if disjoint {
                if let Some(self_dots) = self.entries.get_mut(elem) {
                    merge_sorted_dots(self_dots, other_dots);
                } else {
                    self.entries.insert(elem.clone(), other_dots.clone());
                }
                continue;
            }
            let mut added: Vec<Dot> = Vec::new();
            for &d in other_dots {
                if !self.ctx.contains(d) {
                    added.push(d);
                }
            }
            if !added.is_empty() {
                if let Some(self_dots) = self.entries.get_mut(elem) {
                    merge_sorted_dots(self_dots, &added);
                } else {
                    self.entries.insert(elem.clone(), added);
                }
            }
        }

        self.ctx.join(&other.ctx);
        self.state_version = self.state_version.wrapping_add(1);
    }
}

impl<T: Ord + Clone> DeltaCrdt for AwOrSet<T> {
    type Digest = CausalDigest;

    fn digest(&self) -> Self::Digest {
        CausalDigest {
            ctx: self.ctx.clone(),
            live: self.live_context(),
        }
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn delta_since(&self, peer: &Self::Digest) -> Self {
        let my_live = self.live_context();
        let mut delta_entries = OrderedMap::new();
        for (elem, dots) in &self.entries {
            let unseen: Vec<Dot> = dots
                .iter()
                .copied()
                .filter(|d| !peer.ctx.contains(*d))
                .collect();
            if !unseen.is_empty() {
                delta_entries.insert(elem.clone(), unseen);
            }
        }
        let delta_ctx = crate::compute_causal_delta_ctx(&self.ctx, &my_live, peer);
        Self {
            entries: delta_entries,
            ctx: delta_ctx,
            state_version: 0,
        }
    }
}

impl<T: Ord + WireAtom> WireEncode for AwOrSet<T> {
    const WIRE_TAG: WireTag = WireTag::AwOrSet;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        w.write_usize(self.entries.len())?;
        for (elem, dots) in &self.entries {
            elem.encode_atom(w)?;
            w.write_usize(dots.len())?;
            for &dot in dots {
                w.write_dot(dot)?;
            }
        }
        Ok(())
    }
}

impl<T: Ord + WireAtom> WireDecode for AwOrSet<T> {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        // Minimum per entry: elem(MIN_WIRE_BYTES) + dot_len(1) + 1 dot(2).
        let entry_count = r.read_len(T::MIN_WIRE_BYTES.saturating_add(3))?;
        let mut raw_entries: Vec<(T, Vec<Dot>)> = Vec::with_capacity(entry_count);
        let mut all_dots: Vec<Dot> = Vec::new();

        for _ in 0..entry_count {
            let elem = T::decode_atom(r)?;
            if let Some((prev_elem, _)) = raw_entries.last() {
                if &elem <= prev_elem {
                    return Err(WireError::InvalidData);
                }
            }
            let dot_count = r.read_len(2)?;
            if dot_count == 0 {
                return Err(WireError::InvalidData);
            }
            let mut dots = Vec::with_capacity(dot_count);
            let mut prev_dot: Option<Dot> = None;
            for _ in 0..dot_count {
                let dot = r.read_dot()?;
                if let Some(pd) = prev_dot {
                    if dot <= pd {
                        return Err(WireError::InvalidData);
                    }
                }
                if !ctx.contains(dot) {
                    return Err(WireError::InvalidData);
                }
                prev_dot = Some(dot);
                dots.push(dot);
            }
            all_dots.extend_from_slice(&dots);
            raw_entries.push((elem, dots));
        }
        // One sort + linear scan rejects a dot shared by two elements.
        if CausalContext::from_dots(all_dots).is_none() {
            return Err(WireError::InvalidData);
        }

        Ok(Self {
            entries: OrderedMap::from_sorted_unique(raw_entries),
            ctx,
            state_version: 0,
        })
    }
}

/// Linear-time union of two strictly ascending dot lists into `dst`.
fn merge_sorted_dots(dst: &mut Vec<Dot>, src: &[Dot]) {
    match (dst.last(), src.first()) {
        (_, None) => return,
        (Some(&last), Some(&first)) if last < first => {
            dst.extend_from_slice(src);
            return;
        }
        (None, _) => {
            dst.extend_from_slice(src);
            return;
        }
        _ => {}
    }
    let mut out = Vec::with_capacity(dst.len() + src.len());
    let (mut i, mut j) = (0, 0);
    while i < dst.len() && j < src.len() {
        match dst[i].cmp(&src[j]) {
            core::cmp::Ordering::Less => {
                out.push(dst[i]);
                i += 1;
            }
            core::cmp::Ordering::Greater => {
                out.push(src[j]);
                j += 1;
            }
            core::cmp::Ordering::Equal => {
                out.push(dst[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&dst[i..]);
    out.extend_from_slice(&src[j..]);
    *dst = out;
}
