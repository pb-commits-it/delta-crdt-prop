//! Multi-Value Register (`MV-Register`) causal delta-state CRDT.
//!
//! Concurrent writes are preserved as siblings until causally superseded by a
//! subsequent `write` or `clear`. Stores zero tombstones.

use alloc::vec;
use alloc::vec::Vec;

use crate::context::{CausalContext, ContextError};
use crate::dot::{Dot, ReplicaId};
use crate::wire::{WireAtom, WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter};
use crate::{CausalDigest, DeltaCrdt, JoinSemilattice};

/// Multi-Value Register (`MV-Register`) preserving all causally concurrent values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MvRegister<T> {
    entries: Vec<(Dot, T)>,
    ctx: CausalContext,
}

impl<T> Default for MvRegister<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> MvRegister<T> {
    /// Creates an empty `MV-Register` (bottom element).
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            ctx: CausalContext::new(),
        }
    }

    /// Returns the number of currently live concurrent values.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no values are currently stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the slice of `(Dot, T)` entries in ascending [`Dot`] order.
    pub fn entries(&self) -> &[(Dot, T)] {
        &self.entries
    }

    /// Iterates over all live concurrent values in ascending [`Dot`] order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Returns a reference to the replica's observed [`CausalContext`].
    pub fn context(&self) -> &CausalContext {
        &self.ctx
    }

    /// Returns the number of tombstones stored (always `0` for `MV-Register`).
    pub fn tombstone_count(&self) -> usize {
        0
    }

    fn live_context(&self) -> CausalContext {
        let dots: Vec<Dot> = self.entries.iter().map(|(d, _)| *d).collect();
        CausalContext::from_sorted_dots(&dots).unwrap_or_default()
    }
}

impl<T: Ord + Clone> MvRegister<T> {
    /// Writes `value` on behalf of `replica`, causally superseding all locally
    /// observed concurrent values, and returns the minimal delta.
    pub fn write(&mut self, replica: ReplicaId, value: T) -> Result<Self, ContextError> {
        let dot = self.ctx.next_dot(replica)?;
        let mut retired: Vec<Dot> = self.entries.drain(..).map(|(d, _)| d).collect();
        retired.push(dot);
        let delta_ctx = CausalContext::from_dot_set(retired);
        self.entries.push((dot, value.clone()));
        Ok(Self {
            entries: vec![(dot, value)],
            ctx: delta_ctx,
        })
    }

    /// Clears all locally observed values, returning the minimal delta.
    #[must_use]
    pub fn clear(&mut self) -> Self {
        if self.entries.is_empty() {
            return Self::bottom();
        }
        let delta_ctx = self.live_context();
        self.entries.clear();
        Self {
            entries: Vec::new(),
            ctx: delta_ctx,
        }
    }

    /// Computes a sound delta given only a peer's observed [`CausalContext`].
    #[must_use]
    pub fn delta_since_context(&self, peer_ctx: &CausalContext) -> Self {
        let my_live = self.live_context();
        let unseen: Vec<(Dot, T)> = self
            .entries
            .iter()
            .filter(|(d, _)| !peer_ctx.contains(*d))
            .cloned()
            .collect();
        let shared_live = my_live.intersect(peer_ctx);
        Self {
            entries: unseen,
            ctx: self.ctx.difference(&shared_live),
        }
    }
}

impl<T: Ord + Clone> JoinSemilattice for MvRegister<T> {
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
        let mut merged = Vec::with_capacity(self.entries.len().max(other.entries.len()));
        let (mut idx_a, mut idx_b) = (0, 0);
        while idx_a < self.entries.len() && idx_b < other.entries.len() {
            let (da, va) = &self.entries[idx_a];
            let (db, vb) = &other.entries[idx_b];
            match da.cmp(db) {
                core::cmp::Ordering::Less => {
                    if !other.ctx.contains(*da) {
                        merged.push((*da, va.clone()));
                    }
                    idx_a += 1;
                }
                core::cmp::Ordering::Greater => {
                    if !self.ctx.contains(*db) {
                        merged.push((*db, vb.clone()));
                    }
                    idx_b += 1;
                }
                core::cmp::Ordering::Equal => {
                    let chosen = if va >= vb { va } else { vb };
                    merged.push((*da, chosen.clone()));
                    idx_a += 1;
                    idx_b += 1;
                }
            }
        }
        while idx_a < self.entries.len() {
            let (da, va) = &self.entries[idx_a];
            if !other.ctx.contains(*da) {
                merged.push((*da, va.clone()));
            }
            idx_a += 1;
        }
        while idx_b < other.entries.len() {
            let (db, vb) = &other.entries[idx_b];
            if !self.ctx.contains(*db) {
                merged.push((*db, vb.clone()));
            }
            idx_b += 1;
        }
        self.entries = merged;
        self.ctx.join(&other.ctx);
    }
}

impl<T: Ord + Clone> DeltaCrdt for MvRegister<T> {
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
        let unseen: Vec<(Dot, T)> = self
            .entries
            .iter()
            .filter(|(d, _)| !peer.ctx.contains(*d))
            .cloned()
            .collect();
        let delta_ctx = crate::compute_causal_delta_ctx(&self.ctx, &my_live, peer);
        Self {
            entries: unseen,
            ctx: delta_ctx,
        }
    }
}

impl<T: WireAtom> WireEncode for MvRegister<T> {
    const WIRE_TAG: WireTag = WireTag::MvRegister;

    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        w.write_usize(self.entries.len())?;
        for (dot, value) in &self.entries {
            w.write_dot(*dot)?;
            value.encode_atom(w)?;
        }
        Ok(())
    }
}

impl<T: WireAtom> WireDecode for MvRegister<T> {
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        let count = r.read_len(T::MIN_WIRE_BYTES.saturating_add(2))?;
        let mut entries: Vec<(Dot, T)> = Vec::with_capacity(count);
        let mut prev_dot: Option<Dot> = None;

        for _ in 0..count {
            let dot = r.read_dot()?;
            if let Some(pd) = prev_dot {
                if dot <= pd {
                    return Err(WireError::InvalidData);
                }
            }
            if !ctx.contains(dot) {
                return Err(WireError::InvalidData);
            }
            let value = T::decode_atom(r)?;
            prev_dot = Some(dot);
            entries.push((dot, value));
        }

        Ok(Self { entries, ctx })
    }
}
