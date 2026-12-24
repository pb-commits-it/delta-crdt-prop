//! Zero-dependency causal delta-state CRDT library (`#![no_std]` + `alloc`).
//!
//! Provides interval-set Dotted Version Vector causal contexts, bounded delta
//! anti-entropy buffers, causal delta-mutator join-semilattices (`AW-ORSet`,
//! `MV-Register`, `LWW-Map`, and `Fugue` maximal-non-interleaving sequence CRDT),
//! decentralized tombstone compaction, and a bounded canonical binary wire codec.
//!
//! ```
//! use delta_crdt::{CausalContext, Dot, JoinSemilattice};
//!
//! let mut a = CausalContext::new();
//! let d1 = a.next_dot(1).unwrap();
//! let mut b = CausalContext::from_dot(Dot::new(1, 3).unwrap());
//! b.insert_dot(Dot::new(1, 2).unwrap());
//! a.join(&b);
//! assert_eq!(d1.seq(), 1);
//! assert_eq!(a.contiguous_prefix(1), 3);
//! assert_eq!(a.interval_count(), 1);
//! ```

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod buffer;
pub mod context;
pub mod dot;
pub mod map;
pub mod wire;

pub use buffer::{DEFAULT_MAX_BUFFER_ENTRIES, DeltaBuffer};
pub use context::{CausalContext, ContextError};
pub use dot::{Dot, ReplicaId};
pub use map::OrderedMap;
pub use wire::{
    MAX_COLLECTION_LEN, MAX_STRING_BYTES, MAX_WIRE_BYTES, WIRE_MAGIC, WIRE_VERSION, WireAtom,
    WireDecode, WireEncode, WireError, WireReader, WireTag, WireWriter,
};

/// A bounded join-semilattice `(S, ⊔, ⊥)`.
///
/// Implementations must satisfy:
/// - **Commutativity:** `a.merged(&b) == b.merged(&a)`
/// - **Associativity:** `a.merged(&b).merged(&c) == a.merged(&b.merged(&c))`
/// - **Idempotence:** `a.merged(&a) == a`
/// - **Bottom identity:** `a.merged(&Self::bottom()) == a`
pub trait JoinSemilattice: Clone + PartialEq {
    /// Returns the least (empty) element `⊥`.
    fn bottom() -> Self;

    /// Returns `true` if `self` equals `⊥`.
    fn is_bottom(&self) -> bool;

    /// Replaces `self` with the least upper bound `self ⊔ other`.
    fn join(&mut self, other: &Self);

    /// Returns `self ⊔ other` without modifying either operand.
    #[must_use]
    fn merged(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.join(other);
        out
    }
}

/// A delta-state CRDT supporting compact peer-digest anti-entropy sync.
pub trait DeltaCrdt: JoinSemilattice {
    /// Compact synchronization digest exchanged between peers.
    type Digest: Clone + PartialEq;

    /// Produces a compact digest describing this replica's observed state.
    fn digest(&self) -> Self::Digest;

    /// Computes a minimal delta `δ ⊑ self` such that for any peer `B` whose
    /// digest is `peer`, `B ⊔ δ == B ⊔ self`.
    #[must_use]
    fn delta_since(&self, peer: &Self::Digest) -> Self;
}

/// Synchronization digest for causal dot-store CRDTs (`AW-ORSet`, `MV-Register`, `LWW-Map`).
///
/// Carries both the observed causal context `ctx` and the interval-compressed
/// set of currently live dots `live ⊆ ctx` so `delta_since` transmits exact
/// deletions for dots the peer already observed without shipping full state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CausalDigest {
    /// All causal dots observed by the replica (live and retired).
    pub ctx: CausalContext,
    /// Subset of `ctx` corresponding to dots currently alive in the dot-store.
    pub live: CausalContext,
}

impl WireEncode for CausalDigest {
    const WIRE_TAG: WireTag = WireTag::CausalDigest;

    fn encode_body(&self, w: &mut WireWriter) -> Result<(), WireError> {
        self.ctx.encode_body(w)?;
        self.live.encode_body(w)
    }
}

impl WireDecode for CausalDigest {
    fn decode_body(r: &mut WireReader<'_>) -> Result<Self, WireError> {
        let ctx = CausalContext::decode_body(r)?;
        let live = CausalContext::decode_body(r)?;
        if !live.is_subset_of(&ctx) {
            return Err(WireError::InvalidData);
        }
        Ok(Self { ctx, live })
    }
}
