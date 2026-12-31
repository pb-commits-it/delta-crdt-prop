//! Interval-set Dotted Version Vector (`CausalContext`).
//!
//! Represents an arbitrary finite set of [`Dot`]s in canonical disjoint,
//! non-adjacent interval normal form stored in a single flat sorted vector
//! `Vec<(ReplicaId, u64, u64)>` (`1 <= lo <= hi`, and for consecutive ranges of
//! the same replica `hi_i + 1 < lo_{i+1}`).
//!
//! Storing all ranges in one flat vector avoids per-replica heap allocations,
//! keeps contiguous prefixes `1..=N` to a single entry, and supports exact
//! O(|ranges|) union, intersection, and set difference without sequence
//! enumeration.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::num::NonZeroU64;

use crate::JoinSemilattice;
use crate::dot::{Dot, ReplicaId};
use crate::wire::{WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};

/// Error returned when a causal context operation cannot advance safely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextError {
    /// Generating the next sequence number for `replica` would overflow `u64::MAX`.
    SequenceOverflow(ReplicaId),
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SequenceOverflow(replica) => {
                write!(f, "causal sequence overflow for replica {replica}")
            }
        }
    }
}

impl core::error::Error for ContextError {}

/// Compact interval-set Dotted Version Vector tracking observed [`Dot`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct CausalContext {
    /// Strictly sorted `(replica, lo, hi)` intervals, disjoint & non-adjacent per replica.
    ranges: Vec<(ReplicaId, u64, u64)>,
}

impl CausalContext {
    /// Creates an empty causal context (the join-semilattice bottom element).
    pub const fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    /// Creates a causal context containing a single [`Dot`].
    pub fn from_dot(dot: Dot) -> Self {
        let s = dot.seq();
        Self {
            ranges: vec![(dot.replica(), s, s)],
        }
    }

    /// Builds a causal context from dots in strictly ascending order in one
    /// linear pass, returning `None` if the input is unsorted or has duplicates.
    ///
    /// Bulk construction never shifts or re-copies the interval vector, so its
    /// cost is `O(dots)` regardless of how the dots are spread across replicas.
    pub fn from_sorted_dots(dots: &[Dot]) -> Option<Self> {
        let mut ranges: Vec<(ReplicaId, u64, u64)> = Vec::new();
        let mut prev: Option<Dot> = None;
        for &dot in dots {
            if prev.is_some_and(|p| p >= dot) {
                return None;
            }
            prev = Some(dot);
            let (r, s) = (dot.replica(), dot.seq());
            match ranges.last_mut() {
                Some(last) if last.0 == r && last.2.checked_add(1) == Some(s) => last.2 = s,
                _ => ranges.push((r, s, s)),
            }
        }
        Some(Self { ranges })
    }

    /// Builds a causal context from dots in any order by sorting once.
    ///
    /// Returns `None` if `dots` contains a duplicate. Cost is
    /// `O(dots · log dots)`, independent of interval layout.
    pub fn from_dots(mut dots: Vec<Dot>) -> Option<Self> {
        crate::map::compact_sort_by(&mut dots, Dot::cmp);
        Self::from_sorted_dots(&dots)
    }

    /// Builds a causal context from dots in any order, ignoring duplicates.
    pub fn from_dot_set(mut dots: Vec<Dot>) -> Self {
        crate::map::compact_sort_by(&mut dots, Dot::cmp);
        dots.dedup();
        Self::from_sorted_dots(&dots).unwrap_or_default()
    }

    /// Returns `true` if no dots have been observed.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Returns the number of distinct replicas with at least one observed dot.
    pub fn replica_count(&self) -> usize {
        let mut count = 0usize;
        let mut prev: Option<ReplicaId> = None;
        for &(r, _, _) in &self.ranges {
            if prev != Some(r) {
                count += 1;
                prev = Some(r);
            }
        }
        count
    }

    /// Returns the total number of disjoint intervals across all replicas.
    pub fn interval_count(&self) -> usize {
        self.ranges.len()
    }

    /// Returns the total number of individual dots in this causal context,
    /// or `None` if the count overflows `u64::MAX`.
    pub fn dot_count(&self) -> Option<u64> {
        let mut total = 0u64;
        for &(_, lo, hi) in &self.ranges {
            let span = (hi - lo).checked_add(1)?;
            total = total.checked_add(span)?;
        }
        Some(total)
    }

    /// Upper bound on the encoded size of one interval (replica, `lo`, `hi`
    /// as LEB128 plus a count byte), used to budget bounded deltas.
    pub const MAX_INTERVAL_WIRE_BYTES: usize = 32;

    /// Splits off at most `max_intervals` leading intervals as a subset
    /// (still canonical), returning `(subset, everything_taken)`.
    pub fn take_intervals(&self, max_intervals: usize) -> (Self, bool) {
        if self.ranges.len() <= max_intervals {
            return (self.clone(), true);
        }
        let ranges = self.ranges[..max_intervals].to_vec();
        (Self { ranges }, false)
    }

    /// Returns all canonical `(replica, lo, hi)` intervals in ascending order.
    pub fn ranges(&self) -> &[(ReplicaId, u64, u64)] {
        &self.ranges
    }

    /// Returns the `[start, end)` index range of `replica`'s intervals in
    /// `O(log intervals)` (two binary searches, no scan over the replica).
    fn replica_bounds(&self, replica: ReplicaId) -> (usize, usize) {
        let start = self.ranges.partition_point(|&(r, _, _)| r < replica);
        let end = self.ranges.partition_point(|&(r, _, _)| r <= replica);
        (start, end)
    }

    /// Returns `true` if `dot` is contained in this causal context.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn contains(&self, dot: Dot) -> bool {
        let replica = dot.replica();
        let seq = dot.seq();
        let idx = self
            .ranges
            .partition_point(|&(r, _, hi)| r < replica || (r == replica && hi < seq));
        idx < self.ranges.len() && self.ranges[idx].0 == replica && self.ranges[idx].1 <= seq
    }

    /// Returns the contiguous observed prefix `N` (`1..=N` all present) for
    /// `replica`, or `0` if dot `(replica, 1)` is missing.
    pub fn contiguous_prefix(&self, replica: ReplicaId) -> u64 {
        let start = self.ranges.partition_point(|&(r, _, _)| r < replica);
        match self.ranges.get(start) {
            Some(&(r, 1, hi)) if r == replica => hi,
            _ => 0,
        }
    }

    /// Returns the highest observed sequence number for `replica`, or `0` if none.
    pub fn max_seq(&self, replica: ReplicaId) -> u64 {
        let (start, end) = self.replica_bounds(replica);
        if start == end {
            0
        } else {
            self.ranges[end - 1].2
        }
    }

    /// Inserts `dot` into the causal context, coalescing adjacent intervals.
    ///
    /// Returns `true` if `dot` was not previously present.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn insert_dot(&mut self, dot: Dot) -> bool {
        // In place on every target: `O(log intervals)` plus at most one
        // vector shift (never a full copy per dot).
        {
            let replica = dot.replica();
            let seq = dot.seq();
            let idx = self
                .ranges
                .partition_point(|&(r, _, hi)| r < replica || (r == replica && hi < seq));
            if idx < self.ranges.len() && self.ranges[idx].0 == replica && self.ranges[idx].1 <= seq
            {
                return false;
            }
            let merge_left =
                idx > 0 && self.ranges[idx - 1].0 == replica && self.ranges[idx - 1].2 == seq - 1;
            let merge_right = idx < self.ranges.len()
                && self.ranges[idx].0 == replica
                && self.ranges[idx].1 - 1 == seq;
            match (merge_left, merge_right) {
                (true, true) => {
                    self.ranges[idx - 1].2 = self.ranges[idx].2;
                    self.ranges.remove(idx);
                }
                (true, false) => {
                    self.ranges[idx - 1].2 = seq;
                }
                (false, true) => {
                    self.ranges[idx].1 = seq;
                }
                (false, false) => {
                    self.ranges.insert(idx, (replica, seq, seq));
                }
            }
            true
        }
    }

    /// Removes `dot` from the causal context, splitting an interval if needed.
    ///
    /// Returns `true` if `dot` was present.
    pub fn remove_dot(&mut self, dot: Dot) -> bool {
        let replica = dot.replica();
        let seq = dot.seq();
        let idx = self
            .ranges
            .partition_point(|&(r, _, hi)| r < replica || (r == replica && hi < seq));
        if idx >= self.ranges.len() || self.ranges[idx].0 != replica || self.ranges[idx].1 > seq {
            return false;
        }
        let (_, lo, hi) = self.ranges[idx];
        if lo == seq && hi == seq {
            self.ranges.remove(idx);
        } else if lo == seq {
            self.ranges[idx].1 = seq + 1;
        } else if hi == seq {
            self.ranges[idx].2 = seq - 1;
        } else {
            self.ranges[idx].2 = seq - 1;
            self.ranges.insert(idx + 1, (replica, seq + 1, hi));
        }
        true
    }

    /// Allocates and records the next unused [`Dot`] for `replica` (`max_seq + 1`).
    ///
    /// Returns [`ContextError::SequenceOverflow`] if `max_seq == u64::MAX`,
    /// never saturating or wrapping.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn next_dot(&mut self, replica: ReplicaId) -> Result<Dot, ContextError> {
        // Extends the replica's last interval in place (`O(log intervals)`).
        {
            let (start, end) = self.replica_bounds(replica);
            if start == end {
                self.ranges.insert(start, (replica, 1, 1));
                return Ok(Dot::from_non_zero(replica, NonZeroU64::MIN));
            }
            let last = &mut self.ranges[end - 1];
            let next = last
                .2
                .checked_add(1)
                .ok_or(ContextError::SequenceOverflow(replica))?;
            last.2 = next;
            let nz = NonZeroU64::new(next).ok_or(ContextError::SequenceOverflow(replica))?;
            Ok(Dot::from_non_zero(replica, nz))
        }
    }

    /// Computes the set union `self ∪ other` without mutating either input.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn union(&self, other: &Self) -> Self {
        let left = &self.ranges;
        let right = &other.ranges;
        let mut out: Vec<(ReplicaId, u64, u64)> = Vec::with_capacity(left.len().max(right.len()));
        let (mut idx_l, mut idx_r) = (0, 0);
        while idx_l < left.len() || idx_r < right.len() {
            let next = match (left.get(idx_l), right.get(idx_r)) {
                (Some(&iv_l), Some(&iv_r)) => {
                    if (iv_l.0, iv_l.1) <= (iv_r.0, iv_r.1) {
                        idx_l += 1;
                        iv_l
                    } else {
                        idx_r += 1;
                        iv_r
                    }
                }
                (Some(&iv_l), None) => {
                    idx_l += 1;
                    iv_l
                }
                (None, Some(&iv_r)) => {
                    idx_r += 1;
                    iv_r
                }
                (None, None) => break,
            };
            if let Some(last) = out.last_mut() {
                if last.0 == next.0 && next.1 <= last.2.saturating_add(1) {
                    if next.2 > last.2 {
                        last.2 = next.2;
                    }
                    continue;
                }
            }
            out.push(next);
        }
        Self { ranges: out }
    }

    /// Joins `other` into `self` in place and returns `true` iff `self` changed.
    pub fn join_changed(&mut self, other: &Self) -> bool {
        if other.is_empty() || other.is_subset_of(self) {
            return false;
        }
        *self = self.union(other);
        true
    }

    /// Merges multiple causal contexts in one allocation (`O(n log n)` worst case)
    /// without repeated quadratic re-copying across batches.
    pub(crate) fn union_many(ctxs: impl Iterator<Item = Self>) -> Self {
        let mut all: Vec<(ReplicaId, u64, u64)> = Vec::new();
        for c in ctxs {
            all.extend(c.ranges);
        }
        if all.is_empty() {
            return Self::new();
        }
        all.sort_unstable_by_key(|&(r, lo, _)| (r, lo));
        let mut write = 0usize;
        for read in 0..all.len() {
            let next = all[read];
            if write > 0 {
                let last = &mut all[write - 1];
                if last.0 == next.0 && next.1 <= last.2.saturating_add(1) {
                    if next.2 > last.2 {
                        last.2 = next.2;
                    }
                    continue;
                }
            }
            all[write] = next;
            write += 1;
        }
        all.truncate(write);
        Self { ranges: all }
    }

    /// Computes the set intersection `self ∩ other`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn intersect(&self, other: &Self) -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            self.difference(&self.difference(other))
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut out = Vec::new();
            let (mut ia, mut ib) = (0, 0);
            while ia < self.ranges.len() && ib < other.ranges.len() {
                let (ra, a0, a1) = self.ranges[ia];
                let (rb, b0, b1) = other.ranges[ib];
                match ra.cmp(&rb) {
                    Ordering::Less => ia += 1,
                    Ordering::Greater => ib += 1,
                    Ordering::Equal => {
                        let lo = a0.max(b0);
                        let hi = a1.min(b1);
                        if lo <= hi {
                            out.push((ra, lo, hi));
                        }
                        match a1.cmp(&b1) {
                            Ordering::Less => ia += 1,
                            Ordering::Greater => ib += 1,
                            Ordering::Equal => {
                                ia += 1;
                                ib += 1;
                            }
                        }
                    }
                }
            }
            Self { ranges: out }
        }
    }

    /// Computes the exact set difference `self \ other`.
    #[must_use]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn difference(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let mut ib = 0usize;
        for &(ra, orig_lo, orig_hi) in &self.ranges {
            let mut cur_lo = orig_lo;
            let mut covered = false;
            while ib < other.ranges.len()
                && (other.ranges[ib].0 < ra
                    || (other.ranges[ib].0 == ra && other.ranges[ib].2 < cur_lo))
            {
                ib += 1;
            }
            while ib < other.ranges.len()
                && other.ranges[ib].0 == ra
                && other.ranges[ib].1 <= orig_hi
            {
                let (_, b0, b1) = other.ranges[ib];
                if b0 > cur_lo {
                    out.push((ra, cur_lo, b0 - 1));
                }
                if b1 >= orig_hi {
                    covered = true;
                    break;
                }
                cur_lo = b1 + 1;
                ib += 1;
            }
            if !covered {
                out.push((ra, cur_lo, orig_hi));
            }
        }
        Self { ranges: out }
    }

    /// Returns `true` iff `self` and `other` share no dots (`self ∩ other == ∅`).
    pub fn is_disjoint(&self, other: &Self) -> bool {
        let (mut ia, mut ib) = (0, 0);
        while ia < self.ranges.len() && ib < other.ranges.len() {
            let (ra, a0, a1) = self.ranges[ia];
            let (rb, b0, b1) = other.ranges[ib];
            match ra.cmp(&rb) {
                Ordering::Less => ia += 1,
                Ordering::Greater => ib += 1,
                Ordering::Equal => {
                    if a1 < b0 {
                        ia += 1;
                    } else if b1 < a0 {
                        ib += 1;
                    } else {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Returns `true` iff every dot in `self` is also present in `other`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn is_subset_of(&self, other: &Self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.difference(other).is_empty()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut ib = 0usize;
            for &(ra, a0, a1) in &self.ranges {
                while ib < other.ranges.len()
                    && (other.ranges[ib].0 < ra
                        || (other.ranges[ib].0 == ra && other.ranges[ib].2 < a0))
                {
                    ib += 1;
                }
                if ib >= other.ranges.len()
                    || other.ranges[ib].0 != ra
                    || other.ranges[ib].1 > a0
                    || other.ranges[ib].2 < a1
                {
                    return false;
                }
            }
            true
        }
    }

    /// Returns `true` iff the interval set for `replica` in `other` is a subset
    /// of the interval set for `replica` in `self`.
    pub fn contains_replica_subset(&self, replica: ReplicaId, other: &Self) -> bool {
        // `O(log intervals + intervals of replica)` on every target.
        let (o_start, o_end) = other.replica_bounds(replica);
        if o_start == o_end {
            return true;
        }
        let (s_start, s_end) = self.replica_bounds(replica);
        if s_start == s_end {
            return false;
        }
        let mut si = s_start;
        for &(_, o0, o1) in &other.ranges[o_start..o_end] {
            while si < s_end && self.ranges[si].2 < o0 {
                si += 1;
            }
            if si >= s_end || self.ranges[si].1 > o0 || self.ranges[si].2 < o1 {
                return false;
            }
        }
        true
    }
    /// Decodes two consecutive [`CausalContext`] bodies.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub(crate) fn decode_pair(r: &mut WireReader<'_>) -> Result<(Self, Self), WireError> {
        let first = Self::decode_body(r)?;
        let second = Self::decode_body(r)?;
        Ok((first, second))
    }

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub(crate) fn select_buckets(&self, depth: u8, buckets: &[u16], exclude: bool) -> Self {
        let Some(mask) = bucket_bitset(depth, buckets) else {
            return if exclude { self.clone() } else { Self::new() };
        };
        let mut out = Vec::new();
        let mut last: Option<(ReplicaId, bool)> = None;
        for &(r, lo, hi) in &self.ranges {
            let in_set = match last {
                Some((lr, lk)) if lr == r => lk,
                _ => {
                    let b = crate::sync::bucket_of(r, depth);
                    let k = bucket_in_bitset(&mask, b);
                    last = Some((r, k));
                    k
                }
            };
            if in_set != exclude {
                out.push((r, lo, hi));
            }
        }
        Self { ranges: out }
    }

    /// Returns a new context containing only intervals whose replica routes into
    /// `buckets` at Merkle `depth` (`1..=8`).
    ///
    /// Runs in a single `O(intervals)` pass. Returns an empty context if `depth`
    /// is out of range or `buckets` is not strictly ascending and `< 2^depth`.
    #[must_use]
    pub fn filter_buckets(&self, depth: u8, buckets: &[u16]) -> Self {
        self.select_buckets(depth, buckets, false)
    }

    /// Returns a new context containing only intervals whose replica does NOT
    /// route into `buckets` at Merkle `depth` (`1..=8`).
    ///
    /// Runs in a single `O(intervals)` pass. Returns a clone of `self` if `depth`
    /// is out of range or `buckets` is not strictly ascending and `< 2^depth`.
    #[must_use]
    pub fn exclude_buckets(&self, depth: u8, buckets: &[u16]) -> Self {
        self.select_buckets(depth, buckets, true)
    }

    /// Returns `true` iff `depth` and `buckets` are valid (strictly ascending
    /// `< 2^depth`) and every replica present in `self` routes into `buckets`.
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    pub fn all_replicas_in_buckets(&self, depth: u8, buckets: &[u16]) -> bool {
        let Some(mask) = bucket_bitset(depth, buckets) else {
            return false;
        };
        let mut last_replica: Option<ReplicaId> = None;
        for &(r, _, _) in &self.ranges {
            if last_replica == Some(r) {
                continue;
            }
            last_replica = Some(r);
            let b = crate::sync::bucket_of(r, depth);
            if !bucket_in_bitset(&mask, b) {
                return false;
            }
        }
        true
    }
}

/// Validates `depth` (`1..=8`) and strictly ascending `buckets` (`< 2^depth`),
/// returning a 256-bit membership mask.
pub(crate) fn bucket_bitset(depth: u8, buckets: &[u16]) -> Option<[u64; 4]> {
    if depth == 0 || depth > crate::sync::MAX_MERKLE_DEPTH {
        return None;
    }
    let limit = 1u16 << depth;
    let mut mask = [0u64; 4];
    let mut prev: Option<u16> = None;
    for &b in buckets {
        if b >= limit {
            return None;
        }
        if let Some(p) = prev {
            if b <= p {
                return None;
            }
        }
        prev = Some(b);
        mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    Some(mask)
}

#[inline]
pub(crate) const fn bucket_in_bitset(mask: &[u64; 4], bucket: u16) -> bool {
    let idx = (bucket >> 6) as usize;
    if idx >= 4 {
        return false;
    }
    ((mask[idx] >> (bucket & 63)) & 1) != 0
}

impl JoinSemilattice for CausalContext {
    fn bottom() -> Self {
        Self::new()
    }

    fn is_bottom(&self) -> bool {
        self.is_empty()
    }

    fn join(&mut self, other: &Self) {
        let _ = self.join_changed(other);
    }
}

impl WireEncode for CausalContext {
    const WIRE_TAG: WireTag = WireTag::CausalContext;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_usize(self.replica_count())?;
        let mut idx = 0usize;
        while idx < self.ranges.len() {
            let replica = self.ranges[idx].0;
            let mut end = idx + 1;
            while end < self.ranges.len() && self.ranges[end].0 == replica {
                end += 1;
            }
            w.write_u64(replica)?;
            w.write_usize(end - idx)?;
            for &(_, lo, hi) in &self.ranges[idx..end] {
                w.write_u64(lo)?;
                w.write_u64(hi)?;
            }
            idx = end;
        }
        Ok(())
    }
}

impl WireDecode for CausalContext {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        // Each replica entry uses at least 4 bytes: replica(1) + len(1) + lo(1) + hi(1).
        let replica_count = r.read_len(4)?;
        let mut ranges = Vec::with_capacity(replica_count);
        let mut prev_replica: Option<ReplicaId> = None;

        for _ in 0..replica_count {
            let replica = r.read_u64()?;
            if let Some(prev) = prev_replica {
                if replica <= prev {
                    return Err(WireError::InvalidData);
                }
            }
            prev_replica = Some(replica);

            let iv_count = r.read_len(2)?;
            if iv_count == 0 {
                return Err(WireError::InvalidData);
            }
            let mut prev_hi: Option<u64> = None;
            for _ in 0..iv_count {
                let lo = r.read_u64()?;
                let hi = r.read_u64()?;
                if lo == 0 || lo > hi {
                    return Err(WireError::InvalidData);
                }
                if let Some(phi) = prev_hi {
                    if lo < 2 || phi >= lo - 1 {
                        return Err(WireError::InvalidData);
                    }
                }
                prev_hi = Some(hi);
                ranges.push((replica, lo, hi));
            }
        }

        Ok(Self { ranges })
    }
}
