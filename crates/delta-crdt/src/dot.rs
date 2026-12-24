//! Replica identifiers and globally unique causal event dots.

use core::num::NonZeroU64;

/// Globally unique identifier for a replica/actor in a CRDT cluster.
pub type ReplicaId = u64;

/// A globally unique causal event `(replica, seq)` with `seq >= 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Dot {
    replica: ReplicaId,
    seq: NonZeroU64,
}

impl Dot {
    /// Creates a new [`Dot`], returning `None` if `seq == 0`.
    pub const fn new(replica: ReplicaId, seq: u64) -> Option<Self> {
        match NonZeroU64::new(seq) {
            Some(seq) => Some(Self { replica, seq }),
            None => None,
        }
    }

    /// Creates a new [`Dot`] from a non-zero sequence number.
    pub const fn from_non_zero(replica: ReplicaId, seq: NonZeroU64) -> Self {
        Self { replica, seq }
    }

    /// Returns the replica identifier that generated this dot.
    pub const fn replica(self) -> ReplicaId {
        self.replica
    }

    /// Returns the 1-based sequence number of this dot.
    pub const fn seq(self) -> u64 {
        self.seq.get()
    }

    /// Returns the non-zero sequence number of this dot.
    pub const fn seq_non_zero(self) -> NonZeroU64 {
        self.seq
    }
}
