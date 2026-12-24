//! Interval-set Dotted Version Vector (`CausalContext`).
//!
//! Represents an arbitrary finite set of [`Dot`]s in canonical disjoint,
//! non-adjacent interval normal form (`1 <= lo <= hi`, and for adjacent pairs
//! `hi_i + 1 < lo_{i+1}`). Contiguous version-vector prefixes `1..=N` occupy a
//! single `(1, N)` interval while out-of-order gaps remain exact and coalesce
//! automatically upon gap fill.

use alloc::vec;
use alloc::vec::Vec;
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
    entries: Vec<(ReplicaId, Vec<(u64, u64)>)>,
}

impl CausalContext {
    /// Creates an empty causal context (the join-semilattice bottom element).
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Creates a causal context containing a single [`Dot`].
    pub fn from_dot(dot: Dot) -> Self {
        let s = dot.seq();
        Self {
            entries: vec![(dot.replica(), vec![(s, s)])],
        }
    }

    /// Returns `true` if no dots have been observed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of distinct replicas with at least one observed dot.
    pub fn replica_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns the total number of disjoint intervals across all replicas.
    pub fn interval_count(&self) -> usize {
        self.entries.iter().map(|(_, ivs)| ivs.len()).sum()
    }

    /// Iterates over `(replica, intervals)` pairs in ascending replica order.
    pub fn iter_intervals(&self) -> impl ExactSizeIterator<Item = (ReplicaId, &[(u64, u64)])> {
        self.entries
            .iter()
            .map(|(replica, ivs)| (*replica, ivs.as_slice()))
    }

    /// Returns `true` if `dot` is contained in this causal context.
    pub fn contains(&self, dot: Dot) -> bool {
        let Ok(r_idx) = self
            .entries
            .binary_search_by_key(&dot.replica(), |&(r, _)| r)
        else {
            return false;
        };
        let ivs = &self.entries[r_idx].1;
        let seq = dot.seq();
        let idx = ivs.partition_point(|&(_, hi)| hi < seq);
        idx < ivs.len() && ivs[idx].0 <= seq
    }

    /// Returns the contiguous observed prefix `N` (meaning `1..=N` are all
    /// present) for `replica`, or `0` if dot `(replica, 1)` is missing.
    pub fn contiguous_prefix(&self, replica: ReplicaId) -> u64 {
        let Ok(r_idx) = self.entries.binary_search_by_key(&replica, |&(r, _)| r) else {
            return 0;
        };
        match self.entries[r_idx].1.first() {
            Some(&(1, hi)) => hi,
            _ => 0,
        }
    }

    /// Returns the highest observed sequence number for `replica`, or `0` if none.
    pub fn max_seq(&self, replica: ReplicaId) -> u64 {
        let Ok(r_idx) = self.entries.binary_search_by_key(&replica, |&(r, _)| r) else {
            return 0;
        };
        self.entries[r_idx].1.last().map_or(0, |&(_, hi)| hi)
    }

    /// Inserts `dot` into the causal context, coalescing adjacent intervals.
    ///
    /// Returns `true` if `dot` was not previously present.
    pub fn insert_dot(&mut self, dot: Dot) -> bool {
        let replica = dot.replica();
        let seq = dot.seq();
        match self.entries.binary_search_by_key(&replica, |&(r, _)| r) {
            Err(r_idx) => {
                self.entries.insert(r_idx, (replica, vec![(seq, seq)]));
                true
            }
            Ok(r_idx) => insert_seq_into_intervals(&mut self.entries[r_idx].1, seq),
        }
    }

    /// Removes `dot` from the causal context, splitting an interval if needed.
    ///
    /// Returns `true` if `dot` was present.
    pub fn remove_dot(&mut self, dot: Dot) -> bool {
        let replica = dot.replica();
        let seq = dot.seq();
        let Ok(r_idx) = self.entries.binary_search_by_key(&replica, |&(r, _)| r) else {
            return false;
        };
        let ivs = &mut self.entries[r_idx].1;
        let idx = ivs.partition_point(|&(_, hi)| hi < seq);
        if idx >= ivs.len() || ivs[idx].0 > seq {
            return false;
        }
        let (lo, hi) = ivs[idx];
        if lo == seq && hi == seq {
            ivs.remove(idx);
        } else if lo == seq {
            ivs[idx].0 = seq + 1;
        } else if hi == seq {
            ivs[idx].1 = seq - 1;
        } else {
            ivs[idx].1 = seq - 1;
            ivs.insert(idx + 1, (seq + 1, hi));
        }
        if ivs.is_empty() {
            self.entries.remove(r_idx);
        }
        true
    }

    /// Allocates and records the next unused [`Dot`] for `replica` (`max_seq + 1`).
    ///
    /// Returns [`ContextError::SequenceOverflow`] if `max_seq == u64::MAX`,
    /// never saturating or wrapping.
    pub fn next_dot(&mut self, replica: ReplicaId) -> Result<Dot, ContextError> {
        match self.entries.binary_search_by_key(&replica, |&(r, _)| r) {
            Err(r_idx) => {
                self.entries.insert(r_idx, (replica, vec![(1, 1)]));
                Ok(Dot::from_non_zero(replica, NonZeroU64::MIN))
            }
            Ok(r_idx) => {
                let ivs = &mut self.entries[r_idx].1;
                let Some(last) = ivs.last_mut() else {
                    ivs.push((1, 1));
                    return Ok(Dot::from_non_zero(replica, NonZeroU64::MIN));
                };
                let next = last
                    .1
                    .checked_add(1)
                    .ok_or(ContextError::SequenceOverflow(replica))?;
                last.1 = next;
                let nz = NonZeroU64::new(next).ok_or(ContextError::SequenceOverflow(replica))?;
                Ok(Dot::from_non_zero(replica, nz))
            }
        }
    }

    /// Computes the set union `self ∪ other` without mutating either input.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.entries.len().max(other.entries.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() && j < other.entries.len() {
            let (ra, ia) = &self.entries[i];
            let (rb, ib) = &other.entries[j];
            match ra.cmp(rb) {
                core::cmp::Ordering::Less => {
                    out.push((*ra, ia.clone()));
                    i += 1;
                }
                core::cmp::Ordering::Greater => {
                    out.push((*rb, ib.clone()));
                    j += 1;
                }
                core::cmp::Ordering::Equal => {
                    out.push((*ra, union_intervals(ia, ib)));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.entries.len() {
            out.push(self.entries[i].clone());
            i += 1;
        }
        while j < other.entries.len() {
            out.push(other.entries[j].clone());
            j += 1;
        }
        Self { entries: out }
    }

    /// Joins `other` into `self` in place and returns `true` iff `self` changed.
    pub fn join_changed(&mut self, other: &Self) -> bool {
        if other.is_empty() || other.is_subset_of(self) {
            return false;
        }
        *self = self.union(other);
        true
    }

    /// Computes the set intersection `self ∩ other`.
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() && j < other.entries.len() {
            let (ra, ia) = &self.entries[i];
            let (rb, ib) = &other.entries[j];
            match ra.cmp(rb) {
                core::cmp::Ordering::Less => i += 1,
                core::cmp::Ordering::Greater => j += 1,
                core::cmp::Ordering::Equal => {
                    let inter = intersect_intervals(ia, ib);
                    if !inter.is_empty() {
                        out.push((*ra, inter));
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        Self { entries: out }
    }

    /// Computes the exact set difference `self \ other`.
    #[must_use]
    pub fn difference(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() {
            let (ra, ia) = &self.entries[i];
            while j < other.entries.len() && other.entries[j].0 < *ra {
                j += 1;
            }
            if j < other.entries.len() && other.entries[j].0 == *ra {
                let diff = diff_intervals(ia, &other.entries[j].1);
                if !diff.is_empty() {
                    out.push((*ra, diff));
                }
                j += 1;
            } else {
                out.push((*ra, ia.clone()));
            }
            i += 1;
        }
        Self { entries: out }
    }

    /// Returns `true` iff `self` and `other` share no dots (`self ∩ other == ∅`).
    pub fn is_disjoint(&self, other: &Self) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() && j < other.entries.len() {
            let (ra, ia) = &self.entries[i];
            let (rb, ib) = &other.entries[j];
            match ra.cmp(rb) {
                core::cmp::Ordering::Less => i += 1,
                core::cmp::Ordering::Greater => j += 1,
                core::cmp::Ordering::Equal => {
                    if !intervals_disjoint(ia, ib) {
                        return false;
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        true
    }

    /// Returns `true` iff every dot in `self` is also present in `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < self.entries.len() {
            let (ra, ia) = &self.entries[i];
            while j < other.entries.len() && other.entries[j].0 < *ra {
                j += 1;
            }
            if j >= other.entries.len() || other.entries[j].0 != *ra {
                return false;
            }
            if !is_subset_intervals(ia, &other.entries[j].1) {
                return false;
            }
            i += 1;
            j += 1;
        }
        true
    }

    /// Returns `true` iff the interval set for `replica` in `other` is a subset
    /// of the interval set for `replica` in `self`.
    pub fn contains_replica_subset(&self, replica: ReplicaId, other: &Self) -> bool {
        let Ok(other_idx) = other.entries.binary_search_by_key(&replica, |&(r, _)| r) else {
            return true;
        };
        let Ok(self_idx) = self.entries.binary_search_by_key(&replica, |&(r, _)| r) else {
            return false;
        };
        is_subset_intervals(&other.entries[other_idx].1, &self.entries[self_idx].1)
    }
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

    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        w.write_usize(self.entries.len())?;
        for (replica, ivs) in &self.entries {
            w.write_u64(*replica)?;
            w.write_usize(ivs.len())?;
            for &(lo, hi) in ivs {
                w.write_u64(lo)?;
                w.write_u64(hi)?;
            }
        }
        Ok(())
    }
}

impl WireDecode for CausalContext {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        // Each replica entry uses at least 4 bytes: replica(1) + len(1) + lo(1) + hi(1).
        let replica_count = r.read_len(4)?;
        let mut entries = Vec::with_capacity(replica_count);
        let mut prev_replica: Option<ReplicaId> = None;

        for _ in 0..replica_count {
            let replica = r.read_u64()?;
            if let Some(prev) = prev_replica {
                if replica <= prev {
                    return Err(WireError::InvalidData);
                }
            }
            prev_replica = Some(replica);

            // Each interval uses at least 2 bytes: lo(1) + hi(1).
            let iv_count = r.read_len(2)?;
            if iv_count == 0 {
                return Err(WireError::InvalidData);
            }
            let mut ivs = Vec::with_capacity(iv_count);
            let mut prev_hi: Option<u64> = None;
            for _ in 0..iv_count {
                let lo = r.read_u64()?;
                let hi = r.read_u64()?;
                if lo == 0 || lo > hi {
                    return Err(WireError::InvalidData);
                }
                if let Some(phi) = prev_hi {
                    // Must be strictly disjoint AND non-adjacent: phi + 1 < lo.
                    if lo < 2 || phi >= lo - 1 {
                        return Err(WireError::InvalidData);
                    }
                }
                prev_hi = Some(hi);
                ivs.push((lo, hi));
            }
            entries.push((replica, ivs));
        }

        Ok(Self { entries })
    }
}

fn insert_seq_into_intervals(ivs: &mut Vec<(u64, u64)>, seq: u64) -> bool {
    let idx = ivs.partition_point(|&(_, hi)| hi < seq);
    if idx < ivs.len() && ivs[idx].0 <= seq {
        return false;
    }
    let merge_left = idx > 0 && ivs[idx - 1].1 == seq - 1;
    let merge_right = idx < ivs.len() && ivs[idx].0 - 1 == seq;
    match (merge_left, merge_right) {
        (true, true) => {
            ivs[idx - 1].1 = ivs[idx].1;
            ivs.remove(idx);
        }
        (true, false) => {
            ivs[idx - 1].1 = seq;
        }
        (false, true) => {
            ivs[idx].0 = seq;
        }
        (false, false) => {
            ivs.insert(idx, (seq, seq));
        }
    }
    true
}

fn union_intervals(left: &[(u64, u64)], right: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(left.len() + right.len());
    let (mut idx_l, mut idx_r) = (0, 0);
    while idx_l < left.len() || idx_r < right.len() {
        let next = match (left.get(idx_l), right.get(idx_r)) {
            (Some(&iv_l), Some(&iv_r)) => {
                if iv_l.0 <= iv_r.0 {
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
            if next.0 <= last.1.saturating_add(1) {
                if next.1 > last.1 {
                    last.1 = next.1;
                }
                continue;
            }
        }
        out.push(next);
    }
    out
}

fn intersect_intervals(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        match a[i].1.cmp(&b[j].1) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn diff_intervals(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut j = 0;
    for &(orig_lo, orig_hi) in a {
        let mut cur_lo = orig_lo;
        let mut covered = false;
        while j < b.len() && b[j].1 < cur_lo {
            j += 1;
        }
        while j < b.len() && b[j].0 <= orig_hi {
            if b[j].0 > cur_lo {
                out.push((cur_lo, b[j].0 - 1));
            }
            if b[j].1 >= orig_hi {
                covered = true;
                break;
            }
            // Safe: b[j].1 < orig_hi <= u64::MAX.
            cur_lo = b[j].1 + 1;
            j += 1;
        }
        if !covered {
            out.push((cur_lo, orig_hi));
        }
    }
    out
}

fn intervals_disjoint(left: &[(u64, u64)], right: &[(u64, u64)]) -> bool {
    let (mut idx_l, mut idx_r) = (0, 0);
    while idx_l < left.len() && idx_r < right.len() {
        if left[idx_l].1 < right[idx_r].0 {
            idx_l += 1;
        } else if right[idx_r].1 < left[idx_l].0 {
            idx_r += 1;
        } else {
            return false;
        }
    }
    true
}

fn is_subset_intervals(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let mut j = 0;
    for &(a_lo, a_hi) in a {
        while j < b.len() && b[j].1 < a_lo {
            j += 1;
        }
        if j >= b.len() || b[j].0 > a_lo || b[j].1 < a_hi {
            return false;
        }
    }
    true
}
