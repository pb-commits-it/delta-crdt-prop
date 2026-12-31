//! Zero-dependency causal delta-state CRDT library (`#![no_std]` + `alloc`).
//!
//! Provides interval-set Dotted Version Vector causal contexts, bounded delta
//! anti-entropy buffers, causal delta-mutator join-semilattices (`AW-ORSet`,
//! `MV-Register`, `LWW-Map`, and `Fugue` maximal-non-interleaving sequence CRDT),
//! decentralized tombstone compaction, and a bounded canonical binary wire codec.
//!
//! ```
//! use delta_crdt::{AwOrSet, DeltaCrdt, Fugue, JoinSemilattice};
//!
//! let mut a = AwOrSet::<String>::new();
//! let mut b = AwOrSet::<String>::new();
//! let d1 = a.insert(1, "hello".to_string()).unwrap();
//! b.join(&d1);
//! let _ = a.remove("hello");
//! let delta = a.delta_since(&b.digest());
//! b.join(&delta);
//! assert_eq!(a, b);
//! assert!(b.is_empty());
//!
//! // Concurrent backward typing in Fugue converges without interleaving:
//! let mut f1 = Fugue::<char>::new();
//! let mut f2 = Fugue::<char>::new();
//! for ch in "hi".chars().rev() {
//!     let _ = f1.insert(1, 0, ch).unwrap();
//! }
//! for ch in "yo".chars().rev() {
//!     let _ = f2.insert(2, 0, ch).unwrap();
//! }
//! let merged = f1.merged(&f2);
//! assert!(merged.to_text() == "hiyo" || merged.to_text() == "yohi");
//! ```

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod aworset;
pub mod buffer;
pub mod context;
pub mod doc;
pub mod dot;
pub mod fugue;
pub mod hash;
pub mod lwwmap;
pub mod map;
pub mod mvreg;
mod order;
pub mod stability;
pub mod storage;
pub mod sync;
pub mod wire;

pub use aworset::AwOrSet;
pub use buffer::{DEFAULT_MAX_BUFFER_ENTRIES, DeltaBuffer};
pub use context::{CausalContext, ContextError};
pub use doc::{
    DocDigest, DocError, DocKind, DocMap, DocStabilityReport, DocStabilityTracker, MAX_DOC_DEPTH,
    MAX_DOC_KEY_BYTES, MAX_DOC_PATH_BYTES, MAX_DOC_SET_ELEM_BYTES, MAX_DOC_TEXT_FIELDS,
    MAX_DOC_VALUE_BYTES,
};
pub use dot::{Dot, ReplicaId};
pub use fugue::{Fugue, FugueDigest, FugueError, FugueNode, Side};
pub use hash::{Sha256, sha256, sha256_hex};
pub use lwwmap::{LwwMap, LwwValue};
pub use map::OrderedMap;
pub use mvreg::MvRegister;
pub use stability::{StabilityReport, StabilityTracker};
pub use storage::{
    DELTA_LOG_FRAME_HEADER_LEN, DELTA_LOG_FRAME_MAGIC, DELTA_LOG_FRAME_TRAILER_LEN,
    DELTA_LOG_HEADER_LEN, DeltaLog, DeltaLogHeader, DeltaLogRecord, DeltaLogRecovery,
    DeltaLogSalvage, DeltaLogSegment, SNAPSHOT_HEADER_LEN, Snapshot, StorageError, StorageLimits,
    delta_log_genesis_hash, snapshot_digest,
};
pub use sync::{
    AckSlice, ContextMerkle, DEFAULT_MAX_HELLOS_PER_SESSION, DEFAULT_MAX_SESSION_SLICE_BYTES,
    DEFAULT_MERKLE_DEPTH, MAX_MERKLE_DEPTH, MAX_NEGOTIATION_ROUNDS, MAX_SLICE_FRAME_OVERHEAD,
    MAX_SYNC_CHUNK_BYTES, MIN_SYNC_CHUNK_BYTES, MerkleCache, PROBE_STRIDE, SYNC_DOT_ITEM_OVERHEAD,
    SYNC_FUGUE_NODE_WEIGHT, SyncConfig, SyncError, SyncFrame, SyncSession, SyncStats, SyncWeight,
    SyncableCrdt, bucket_of, route_key, sync_bidirectional, sync_bidirectional_with_configs,
    sync_unidirectional, sync_unidirectional_with_configs,
};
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
        let (ctx, live) = CausalContext::decode_pair(r)?;
        if !live.is_subset_of(&ctx) {
            return Err(WireError::InvalidData);
        }
        Ok(Self { ctx, live })
    }
}

/// Shared minimal causal delta context computation for dot-store CRDTs:
/// `c_δ = (c_A \ c_B) ∪ (live_B ∩ (c_A \ live_A))`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub(crate) fn compute_causal_delta_ctx(
    self_ctx: &CausalContext,
    self_live: &CausalContext,
    peer: &CausalDigest,
) -> CausalContext {
    let retired_locally = self_ctx.difference(self_live);
    let peer_deletes = peer.live.intersect(&retired_locally);
    self_ctx.difference(&peer.ctx).union(&peer_deletes)
}
